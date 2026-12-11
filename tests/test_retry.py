"""A run's failure, as a state of the run's page and never a box: what failed and when, what was saved and what was
lost, the error's message, and its kind and traceback when asked for; the health line of a training whose save
failed during its fit; the window's tries after the graphics card ran out of memory, their pauses, and when only
reopening PRISM can help; and "Continue from batch N" and "Resume the training" on the page of a failed or stopped
training.

A live run here is the stand-in run of tests/_runs.py, started through a real panel's own dispatch and failing with
the error a test hands it, the graphics card's lack of memory as an error chain the engine reads as one, and the
card's own errors, in the simulation, under the simulator's error as the simulation raises them; a training's
simulation set is a folder of the test's own whose state, written as the engine writes it, holds the batches the test
says, which may be fewer than the run's text counted, as the engine saves the set only every so many batches; the
window's clock is moved by hand, and a pause runs out when the test moves the clock past it and looks (``tick``),
never by a real wait.
"""
import gc
import warnings
import weakref
from datetime import datetime
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from core.gui.fields import fix_sentence
from core.gui.run import retry
from core.gui.run.model import SIMULATION_ROW, RunSpec
from core.refusals import Refusal
from tests._fixtures import all_asked, build_fit_record, build_run_host, choose, out_of_memory, qt_app
from tests import _runs
from tests._runs import (BUDGET as _BUDGET, ROTATING as _ROTATING, Clock, RunText, StandIn, at as _at,
                         controller_on as _controller_on, ended as _ended, epoch_line as _epoch, note as _note,
                         say as _say, start_run, to_the_fit as _to_the_fit,
                         to_the_simulation as _to_the_simulation, training_spec as _training, turn_until)

# the graphics card's own words for a failure that is no lack of memory, two lines of them; and the words the
# simulator's error gives before the card's
_ILLEGAL = ("CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be asynchronously reported "
            "at some other API call, so the stacktrace below might be incorrect.")
_SOLVER = ("NadrowskiSDE euler_compiled failed after 4500 steps (batch=2048, segs=1, device=cuda:0, "
           "dtype=torch.float32)")


def _set(tmp_path, batches, *, complete=False):
    """A simulation set's folder whose state, written as the engine writes it, holds ``batches`` saved batches."""
    import torch
    folder = tmp_path / "simulations" / "_unnamed__20261003T030211"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"batches_done": batches, "complete": complete}, folder / "state.pt")
    return folder


def _failure(view) -> str:
    """The failure's block as its page says it, beside its marker, under the page's sentence that says the run
    failed."""
    return view.failure_row.sentence.plain_text()


def _health(view) -> list:
    """The rows of the page's health table, as written in their cells."""
    table = view.health.view.model()
    return [tuple(table.index(row, column).data().strip() for column in range(3)) for row in range(table.rowCount())]


def _card(message):
    """The graphics card's library reporting a failure of the card itself, in ``message``."""
    import torch
    return torch.AcceleratorError(message)


def _simulated(card):
    """``card``, the graphics card's own error, as the simulation raises it: under the simulator's error, whose
    message gives the solver's words, then the card's error's kind and whole message."""
    from core.Simulator.simulator import SimulationError
    error = SimulationError(f"{_SOLVER}: {type(card).__name__}: {card}")
    error.__cause__ = card
    return error


def _device_failure(in_the_simulation=True):
    """The graphics card's library reporting a failure of the card that is no lack of memory, in its own two lines:
    as the simulation raises it, or, in the fit, as it is."""
    card = _card(_ILLEGAL)
    return _simulated(card) if in_the_simulation else card


def _start_with(host, stand_in, spec, *args, **kwargs) -> None:
    """Start ``stand_in`` through ``host``'s own dispatch with the positional arguments a page's call hands its
    stage, ``spec`` standing in for the host's run spec for this one start."""
    host.run_spec = lambda fn, *a, **k: spec
    try:
        assert host.dispatch(stand_in, *args, **kwargs), "the stand-in run was not started"
    finally:
        del host.run_spec


def _waiting(app, held) -> None:
    """Turn the event loop until the run waits to be tried again."""
    turn_until(app, lambda: held.status.state == "retrying")


def _tried(app, held, stand_in, calls) -> None:
    """Turn the event loop until the stand-in run has been called ``calls`` times and that try is running."""
    turn_until(app, lambda: len(stand_in.calls) == calls and held.status.state == "running")


def _waits(pause, which, batch, at=None) -> str:
    """What the page of a training that waits to be tried again says, the graphics card having run out of memory in
    its simulation at batch ``at`` (by default the one after the batches saved), ``batch`` batches saved."""
    return (f"The graphics card ran out of memory at batch {at or batch + 1}. Trying again in {pause}: the {which} of "
            f"three tries. The simulations up to batch {batch} are saved.")


# the opening of a page that only reopening PRISM can help: after tries that did not help, and after a failure of the
# graphics card that is no lack of memory, filled with the error's message's first line
_REOPEN = "Trying again here did not help: this copy of PRISM still holds the graphics card's memory."
_DEVICE = "The graphics card failed in a way only reopening PRISM can clear: {}."
# what a page says when its offer is pressed after its session came to hold another model or another prior
_CHANGED = "The model or its prior has changed since this run began; start it again from the form."


def _said_alone(view) -> str:
    """The command line the page of a run names, read off the page's words as a person copies it: from the tool's name
    to the end of the words it stands in; "" when the page names none."""
    said = [_failure(view)] + [label.text() for label in view.failure.findChildren(QLabel)
                               if label.isVisibleTo(view) and label.textFormat() == Qt.PlainText]
    return next((words[words.index("python -m core "):] for words in said if "python -m core " in words), "")


def test_a_failure_is_a_state_of_the_run_page_and_no_box(tmp_path):
    """A run that fails says so on its page, never in a box, and says it once: the page's sentence says the run
    failed, and beside the error's marker the failure's block says when and where, what was saved and what was lost,
    never the run's word and "failed" again; under it the error's own message, quoted in the fixed-width face, only
    where it adds to the block (a full disk's message is the block's cause word for word), and that the full error is
    in the run's file; the error's kind and traceback only behind "Show the full error", and in the run's text file.
    What the foot and Home are told keeps the run's word and "failed". A run of another kind says when it failed,
    with the error's message: the block quotes its first line alone, and the whole message stands beneath. A run
    that only loads a record has no page of its own: its failure is told in the box, as a failure at a click is."""
    from core.gui import fonts
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 236)
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_simulation(app, stand_in, text, held, folder, 236)
    clock.advance(600)                                  # 03:12
    stand_in.fail(OSError(28, "No space left on device"))
    _ended(app, held)
    assert (all_asked(), view.mode, held.status.outcome, view.failure.isVisibleTo(view),
            view.failure_row.marker.kind) == ([], "ended", "failed", True, "err"), (
        "the failure was told in a box, or its page does not say it")
    said = ("during simulation: [Errno 28] No space left on device. Saved: the simulations up to batch 236. Lost: "
            "nothing else.")
    assert (view.sentence.text(), _failure(view), held.status.sentence) == (
        "Training retrain_3 failed.", f"On Sat 3 Oct, 03:12, {said}", f"Training failed on Sat 3 Oct, 03:12, {said}"), (
        "the failure is said twice on its page, or the foot and Home are not told which run failed",
        view.sentence.text(), _failure(view), held.status.sentence)
    assert (view.failure_message.text(), view.failure_message.isVisibleTo(view), view.failure_message.font().family(),
            view.file_line.text(), view.file_line.isVisibleTo(view), view.full_error_button.text(),
            view.full_error.isVisibleTo(view)) == (
        "[Errno 28] No space left on device", False, fonts.fixed().family(), "The full error is in the run's file.",
        True, "Show the full error", False), "a full disk's message, the block's own words, is quoted beneath it"
    in_sight = [label.text() for label in view.findChildren(QLabel) if label.isVisibleTo(view)] + [_failure(view)]
    assert not any("OSError" in words for words in in_sight), "the error's kind is shown outside the full error"
    view.full_error_button.click()
    shown = view.full_error.toPlainText()
    assert (view.full_error.isVisibleTo(view), view.full_error_button.text(), shown.startswith("Traceback"),
            "OSError: [Errno 28] No space left on device" in shown) == (True, "Hide the full error", True, True), shown
    filed = (tmp_path / "runs" / f"{held.status.run}.txt").read_text(encoding="utf-8")
    assert "Traceback" in filed and "OSError: [Errno 28] No space left on device" in filed, filed

    check = StandIn(word="Check")
    start_run(host, check, spec=RunSpec("Check", ("inference", "checks"), name="Calibration",
                                        stop_button="Stop the calibration…"))
    assert not view.failure.isVisibleTo(view), "the earlier run's failure stayed on the page of the next"
    clock.advance(60)
    check.fail(ValueError("the coverage could not be computed.\n12 of 200 rows were not finite."))
    _ended(app, held)
    assert (all_asked(), view.sentence.text(), _failure(view), view.failure_message.text(),
            view.failure_message.isVisibleTo(view), view.full_error.isVisibleTo(view)) == (
        [], "Check Calibration failed.", "On Sat 3 Oct, 03:13: the coverage could not be computed.",
        "the coverage could not be computed.\n12 of 200 rows were not finite.", True, False), (
        "the block quotes more than the message's first line, or the message beneath, which adds its second line, "
        "is not whole or not in sight")

    loads = StandIn(word="Prior load")
    start_run(host, loads, spec=RunSpec("Prior load", ("inference", "prior"), stop_button="Stop loading",
                                        loads_only=True, keeps_files=False, stop_asks=False))
    loads.fail(ValueError("the prior's file could not be read"))
    _ended(app, held)
    assert [(box.kind, box.sentence) for box in all_asked()] == [("error", "the prior's file could not be read")], (
        "a run that only loads a record, which has no page of its own, did not tell its failure in the box")


def test_a_failed_save_of_the_training_shows_on_its_health_line(tmp_path):
    """A save of the training that fails during the fit never stops it: the page's health says that the last save
    failed and the epoch the kept training stands at, or that nothing is kept yet, its state "Look closer", and a
    message says why; the next save that holds clears the row."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 10_000, complete=True)
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_fit(app, stand_in, text, clock, folder, ())

    def saved():
        return next(row for row in _health(view) if row[0] == "Training saved")

    def said():
        return held.model.messages()[0].sentence

    _say(app, stand_in, text, "[fit] the last save failed: OSError: disk full; nothing is kept yet.", level="warning")
    assert (saved(), said()) == (
        ("Training saved", "nothing kept yet; the last save failed", "Look closer"),
        "The last save of the training failed (OSError: disk full); nothing of it is kept yet.")
    _say(app, stand_in, text, _epoch(1), "[fit] saved after pass 1.")
    assert saved() == ("Training saved", "after epoch 1", "Fine")
    _say(app, stand_in, text, _epoch(2, 1))
    _say(app, stand_in, text, "[fit] the last save failed: OSError: disk full; the kept training stands at pass 1.",
         level="warning")
    assert (saved(), said()) == (
        ("Training saved", "epoch 1; the last save failed", "Look closer"),
        "The last save of the training failed (OSError: disk full); the kept training stands at epoch 1.")
    assert view.message_rows()[0].sentence.plain_text().endswith(said()), "the message is not on the page"
    _say(app, stand_in, text, _epoch(3, 2), "[fit] saved after pass 3.")
    assert (saved(), held.is_live()) == (("Training saved", "after epoch 3", "Fine"), True), (
        "the next save did not clear the row, or the failed save stopped the fit")
    stand_in.release()
    _ended(app, held)


# ── the tries ──
def test_the_window_tries_again_three_times_after_the_cards_memory_ran_out(tmp_path, monkeypatch):
    """After the graphics card ran out of memory, the window tries the training again, the run waiting between the
    tries, live, with nothing computing and every panel's controls locked: after 1 minute, then, while each try keeps
    nothing more, after 3 minutes and 10 minutes, counted on the window's clock. Meanwhile the page says what failed,
    when it tries again and which of the three tries that is, and what is saved, and "Stop trying" stands in the stop
    button's place. The card's own lack of memory, as the simulation raises it, is tried again too. A try is the run's
    own call in a new worker, its keywords as they were but the set's policy that must continue, its result handed
    where the run's was, in the same text and history files, each try opened by its line in the text; a try that
    keeps a batch more in the simulation set starts the count again, one whose run's text counted batches the set
    does not hold does not. The page names the batch that was in progress, the one after the last its text counted,
    and says what is saved from the set. The history keeps each try: when it began and ended, how, and what the set
    and the kept training held before and after it. "Stop trying" ends the run failed, said last in its text, and its
    page then offers to continue from the batches the set holds. A run whose stop was asked for before it ran out of
    memory is not tried again."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder, results = _set(tmp_path, 236), []
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training(), name="retrain_3", num_runs=10_000, on_result=results.append)
    _to_the_simulation(app, stand_in, text, held, folder, 236)
    clock.advance(600)                                  # 03:12
    stand_in.fail(out_of_memory())
    _waiting(app, held)

    def page():
        return (held.status.state, held.status.state_word, held.is_live(), view.sentence.text(),
                view.stop_trying_button.isVisibleTo(view), view.stop_button.isVisibleTo(view),
                view.failure.isVisibleTo(view))

    def waits(pause, which, batch, at=None):
        return ("retrying", "trying again", True, _waits(pause, which, batch, at), True, False, False)

    assert (retry.TRIES, retry.PAUSES_S) == (3, (60.0, 180.0, 600.0)), (
        "the tries are not three, after 1, 3 and 10 minutes")
    assert (page(), all_asked(), view.stop_trying_button.text(), host.controls.isEnabled()) == (
        waits("1 minute", "first", 236), [], "Stop trying", False), (
        "the run does not wait to be tried again, or a panel's controls were unlocked while it waits")
    clock.advance(59)
    held.tick()
    assert (len(stand_in.calls), page()) == (1, waits("1 minute", "first", 236)), "a try began before its pause"
    clock.advance(1)
    held.tick()
    _tried(app, held, stand_in, 2)
    held.tick()
    assert (view.stop_button.isVisibleTo(view), view.stop_trying_button.isVisibleTo(view),
            [one.sentence for one in held.model.messages() if one.sentence.startswith("No output")]) == (
        True, False, []), "the try's start was not heard as the run's sign of life"
    stand_in.row(SIMULATION_ROW, 300, 10_000)
    turn_until(app, lambda: held.model.batches_done() == 300)
    _set(tmp_path, 300)                                 # the try saved batches up to 300, then ran out of memory
    stand_in.fail(out_of_memory("the simulation of batch 301"))
    _waiting(app, held)
    assert page() == waits("1 minute", "first", 300), "a try that kept a batch more did not start the count again"
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 3)
    stand_in.row(SIMULATION_ROW, 340, 10_000)           # the try simulated batches up to 340 and saved none of them
    turn_until(app, lambda: held.model.batches_done() == 340)
    stand_in.fail(_simulated(_card("CUDA error: out of memory")))       # the card's own lack of memory
    _waiting(app, held)
    assert page() == waits("3 minutes", "second", 300, 341), (
        "a try whose set holds no batch more started the count again, the card's own lack of memory was not tried "
        "again, or the page does not name the batch in progress")
    clock.advance(61)
    held.tick()
    assert page() == waits("2 minutes", "second", 300, 341), "the page did not count down to the next try"
    clock.advance(118)                                  # 179 s into the pause of 3 minutes
    held.tick()
    assert (len(stand_in.calls), page()) == (3, waits("1 minute", "second", 300, 341)), "a try began before its pause"
    clock.advance(1)                                    # 03:17
    held.tick()
    _tried(app, held, stand_in, 4)
    stand_in.row(SIMULATION_ROW, 300, 10_000)           # the try's bar, from the batches the set holds
    turn_until(app, lambda: held.model.batches_done() == 300)
    stand_in.fail(out_of_memory("the simulation of batch 301"))
    _waiting(app, held)
    assert page() == waits("10 minutes", "third", 300)
    base = {"name": "retrain_3", "num_runs": 10_000}
    assert stand_in.calls == [((), base)] + [((), {**base, "resume": "require"})] * 3, stand_in.calls

    view.stop_trying_button.click()
    _ended(app, held)
    assert (held.status.state, held.status.outcome, all_asked(), results) == ("ended", "failed", [], [])
    assert (_failure(view), view.failure_message.text(), view.failure_message.isVisibleTo(view),
            view.continue_button.isVisibleTo(view), view.continue_button.text(),
            view.stop_trying_button.isVisibleTo(view)) == (
        "On Sat 3 Oct, 03:17, during simulation: the graphics card ran out of memory at batch 301. Saved: the "
        "simulations up to batch 300. Lost: nothing else.", "the simulation of batch 301 failed", True, True,
        "Continue from batch 300", False)
    run = held.status.run
    said = [line for line in text.texts() if line.startswith("Try ")]
    filed = (tmp_path / "runs" / f"{run}.txt").read_text(encoding="utf-8").splitlines()
    assert said == ["Try 2 begins here.", "Try 3 begins here.", "Try 4 begins here."], said
    assert ([line[20:] for line in filed if " window Try " in line], filed[-1][20:]) == (
        [f"window {line}" for line in said], f"window {retry.STOPPED_TRYING_TEXT}"), filed[-3:]
    record = history.read(tmp_path / "runs" / f"{run}.json")
    assert [(datetime.fromisoformat(one["started"]), datetime.fromisoformat(one["ended"]), one["outcome"],
             one["failure"], one["batches_before"], one["batches_after"], one["epochs_before"], one["epochs_after"])
            for one in record["tries"]] == [
        (_at(3, 3, 2, 11), _at(3, 3, 12, 11), "failed", "RuntimeError", 0, 236, None, 0),
        (_at(3, 3, 13, 11), _at(3, 3, 13, 11), "failed", "RuntimeError", 236, 300, 0, 0),
        (_at(3, 3, 14, 11), _at(3, 3, 14, 11), "failed", "SimulationError", 300, 300, 0, 0),
        (_at(3, 3, 17, 11), _at(3, 3, 17, 11), "failed", "RuntimeError", 300, 300, 0, 0)], record["tries"]
    assert (record["outcome"], record["failure"]["kind"], record["failure"]["reopen"]) == (
        "failed", "out of memory", False)

    finishing = StandIn()
    start_run(host, finishing, spec=_training(), on_result=results.append)
    _to_the_simulation(app, finishing, text, held, folder, 300)
    finishing.fail(out_of_memory("the simulation of batch 301"))
    _waiting(app, held)
    clock.advance(60)                                   # 03:18
    held.tick()
    _tried(app, held, finishing, 2)
    finishing.release("the posterior")
    _ended(app, held)
    assert (held.status.outcome, results) == ("finished", ["the posterior"]), (
        "a try's result was not handed where the run's was")

    asked_to_stop, before = StandIn(takes_stops=False), len(text.statuses)
    start_run(host, asked_to_stop, spec=_training())
    _set(tmp_path, 200)                                 # the set holds 200 batches; the run's text counts 236
    _to_the_simulation(app, asked_to_stop, text, held, folder, 236)
    choose(monkeypatch, words="Stop and keep the simulations")
    view.stop_button.click()
    asked_to_stop.fail(out_of_memory())               # before the stop is taken
    _ended(app, held)
    assert ([status.state for status in text.statuses[before:] if status.state == "retrying"],
            len(asked_to_stop.calls), held.status.outcome, view.noted.isVisibleTo(view)) == ([], 1, "failed", True), (
        "a run whose stop was asked for was tried again after its failure")
    assert (_failure(view), view.continue_button.text()) == (
        "On Sat 3 Oct, 03:18, during simulation: the graphics card ran out of memory at batch 237. Saved: the "
        "simulations up to batch 200. Lost: nothing else.", "Continue from batch 200"), (
        "the cause does not name the batch in progress, or what is saved is not what the set holds")


def test_a_run_waiting_to_be_tried_again_keeps_the_computer_awake_and_shutting_down_anyway_ends_its_tries(
        tmp_path, windows_asked):
    """A run that waits to be tried again is live: the computer is kept awake, asked once as the run starts and let
    sleep only at its end, and the reason against ending the session stays registered, through each pause and the
    try after it, each asked from the window's thread. Windows' question meanwhile is answered that PRISM blocks the
    end. "Shut down anyway" ends the tries, as any stop asked while the run waits does: the window's wait returns, the
    run ends failed, its history says that Windows shut down and when the run ended, its text says the stop's reason
    and then that the tries stopped, and the computer is let sleep, the reason withdrawn."""
    from PySide6.QtCore import QTimer
    from core.gui.run import history
    from tests._fixtures import build_window
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held = _controller_on(tmp_path, clock)
    window, host = build_window(), build_run_host()
    text, stand_in, folder = RunText(held), StandIn(), _set(tmp_path, 236)
    simulating = ("Training retrain_3 is simulating. Shutting down stops it; the simulations done so far are saved "
                  "first.")

    def asked_of_windows():
        """Each request to keep the computer awake, and each reason registered (None: withdrawn), so far."""
        assert all(thread == "MainThread" for _name, _args, thread in windows_asked), windows_asked
        return ([args[0] for name, args, _thread in windows_asked if name == "keep_awake"],
                [args[1] for name, args, _thread in windows_asked if name == "block_shutdown"])

    def standing(when):
        awake, reasons = asked_of_windows()
        assert (awake, reasons[-1:], None in reasons) == ([True], [simulating], False), (
            f"{when}: the computer was let sleep, or the reason withdrawn: {awake}, {reasons}")

    start_run(host, stand_in, spec=_training())
    _to_the_simulation(app, stand_in, text, held, folder, 236)
    stand_in.fail(out_of_memory())
    _waiting(app, held)
    standing("the first pause")
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    standing("the second try")
    stand_in.fail(out_of_memory("the simulation of batch 237"))
    _waiting(app, held)
    standing("the second pause")

    cancelled = []
    window.session_asked(SimpleNamespace(cancel=lambda: cancelled.append(True)))
    assert cancelled == [True], "while the run waits to be tried again Windows was not answered that PRISM blocks"
    QTimer.singleShot(0, lambda: clock.advance(5))      # the tries end a moment after "shut down anyway"
    late = QTimer()                                      # were the tries not ended, the next try begins and ends it
    late.setSingleShot(True)
    late.timeout.connect(lambda: (clock.advance(600), held.tick()))
    late.start(10_000)
    try:
        window.session_ending(True)
    finally:
        late.stop()
    record = history.read(tmp_path / "runs" / f"{held.status.run}.json")
    assert (held.is_live(), held.status.outcome, len(stand_in.calls), record["outcome"], record["stop_reason"],
            datetime.fromisoformat(record["ended"])) == (False, "failed", 2, "failed", "Windows shut down", clock()), (
        "shutting down anyway during a pause did not end the tries, or the history did not say why and when")
    assert text.texts("window")[-2:] == ["A stop was asked for: Windows shut down.", retry.STOPPED_TRYING_TEXT]
    awake, reasons = asked_of_windows()
    assert (awake, reasons[-2:], reasons.count(None)) == ([True, False], [simulating, None], 1), (
        "the run's end did not let the computer sleep, or did not withdraw the reason")


def test_stop_trying_pressed_as_the_pause_runs_out_begins_no_try(tmp_path):
    """"Stop trying" pressed in the turn of the event loop in which the pause runs out, the window's look at its
    clock coming before the tries have ended, begins no try: the run ends failed, as a press earlier in the pause
    ends it."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_simulation(app, stand_in, text, held, _set(tmp_path, 236), 236)
    stand_in.fail(out_of_memory())
    _waiting(app, held)
    clock.advance(60)                                   # the pause has run out, and nothing has looked yet
    view.stop_trying_button.click()
    held.tick()                                         # the timer's look, in the turn of the press
    turn_until(app, lambda: not held.is_live() or len(stand_in.calls) == 2)
    if held.is_live():                                  # a try began after all: it is let end, as a later run needs
        stand_in.release()
        _ended(app, held)
    assert (len(stand_in.calls), held.status.outcome) == (1, "failed"), (
        "a try began though 'Stop trying' was pressed in the turn its pause ran out")


def test_a_try_that_ends_with_no_outcome_is_not_the_lack_of_memory_before_it(tmp_path):
    """A training whose graphics card ran out of memory is tried again, and its try ends with none of the three
    outcomes (an exception of a kind no clause of the run takes, or the capture's own exit, passed every handler). The
    run ends failed and is not tried again: that try left no failure to say it was a lack of memory. Its history says no
    lack of memory either, nor does Settings' sentence of the last run on this computer: the lack was the try before
    it's, which the history's tries keep."""
    from core.gui.run import ends, history
    from tests._runs import runs_that_end_unsaid
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text = RunText(held)
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_simulation(app, stand_in, text, held, _set(tmp_path, 236), 236)
    stand_in.fail(out_of_memory())
    _waiting(app, held)
    clock.advance(60)
    with runs_that_end_unsaid():
        held.tick()                                     # the next try begins, and ends with no outcome
        _ended(app, held)
    record = history.read(tmp_path / "runs" / f"{held.status.run}.json")
    assert (held.status.outcome, len(stand_in.calls), record["outcome"], record["failure"]) == (
        "failed", 1, "failed", None), record
    assert [(one["outcome"], one["failure"]) for one in record["tries"]] == [
        ("failed", "RuntimeError"), ("failed", None)], record["tries"]
    lacked = (record["health"] or {}).get("out_of_memory") is True
    assert (lacked, ends.ENDED_FOR_LACK_TEXT in ends.last_run_sentence(record)) == (False, False), (
        "a try with no outcome was taken for the lack of memory before it", record["health"])


def test_a_run_tried_again_reads_its_failed_simulations_alike_live_in_its_history_and_in_its_past_view(tmp_path):
    """A training tried again after the graphics card ran out of memory counts its failed simulations over every try,
    each try counting from nought as the engine does in each call, since the batch its first try resumed its set at:
    its page says so as it ends, its history keeps the sum, and its page drawn again from its two files, as Home and a
    reopened window draw it, reads its text file's tries and says the same."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 236)

    def resuming(batch):
        return f"[checkpoint] resuming at batch {batch}/10000 from {folder} (reusing the stored rotation V)"

    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _say(app, stand_in, text, _BUDGET, resuming(236), "[patho] batch 6149: 3 new pathological trajectorie(s) -- "
         "12,000 non-finite, 6,450 exactly constant, 0 over 1e+06 in magnitude, of 12,595,200 simulated")
    stand_in.fail(out_of_memory())
    _waiting(app, held)
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    _say(app, stand_in, text, resuming(300), "[patho] batch 320: 2 new pathological trajectorie(s) -- 1,000 "
         "non-finite, 50 exactly constant, 0 over 1e+06 in magnitude, of 409,600 simulated")
    stand_in.release()
    _ended(app, held)
    run = held.status.run
    record = history.read(tmp_path / "runs" / f"{run}.json")
    past = build_run_host().past_view
    past.show_past(record, tmp_path / "runs" / f"{run}.txt", clock=clock)
    counted = ("Failed simulations", "0.15 % since batch 236", "Fine")
    assert (_health(view)[0], _health(past)[0], record["health"]["failed"], record["health"]["simulated"]) == (
        counted, counted, 19_500, 13_004_800), "the live page, the past view and the history read the tries apart"


_REPORTED_AT_ONCE = {
    "a full disk": (lambda: OSError(28, "No space left on device"), "[Errno 28] No space left on device", False),
    "a programming error": (lambda: TypeError("unsupported operand type(s) for +: 'int' and 'NoneType'"),
                            "unsupported operand type(s) for +: 'int' and 'NoneType'", False),
    "a refusal after the spend": (lambda: Refusal("The read-back of the posterior was refused.", field="name"),
                                  f"The read-back of the posterior was refused. {fix_sentence('name')}", True),
    "the card's memory, in a check": (out_of_memory, "the simulation of batch 237 failed", False),
}


@pytest.mark.parametrize("failure", list(_REPORTED_AT_ONCE))
def test_any_other_failure_is_reported_at_once(failure, tmp_path):
    """A failure that the graphics card's lack of memory did not cause fails the same way again, so the window says
    it at once: no pause and no try, the run ended failed, its page saying what failed and offering to continue
    from the batches the simulation set holds; a refusal made once something was spent is quoted with where to fix
    it, as the window says a refusal. The error's message stands beneath only where it adds to what the failure's
    block says: a refusal's place to fix it does, a message the block quotes whole does not. A run that is no training
    is not tried again, whatever its failure."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    error, said, adds = _REPORTED_AT_ONCE[failure]
    stand_in = StandIn()
    if failure.endswith("in a check"):
        start_run(host, stand_in, spec=RunSpec("Check", ("inference", "checks"), name="Calibration"))
    else:
        start_run(host, stand_in, spec=_training())
        _to_the_simulation(app, stand_in, text, held, _set(tmp_path, 236), 236)
    stand_in.fail(error())
    _ended(app, held)
    assert ([status.state for status in text.statuses if status.state == "retrying"], len(stand_in.calls),
            held.status.outcome, all_asked(), view.failure.isVisibleTo(view), view.failure_message.text(),
            view.failure_message.isVisibleTo(view)) == ([], 1, "failed", [], True, said, adds), (
        "the failure was tried again, told in a box, or not said on its page, or its message is quoted beneath where "
        "it adds nothing, or not where it adds")
    if failure.endswith("in a check"):
        assert (_failure(view), view.continue_button.isVisibleTo(view)) == (f"On Sat 3 Oct, 03:02: {said}.", False)
        from core.SBI.pipeline import _is_oom
        assert [retry.is_tried_again(error(), spec, is_oom=_is_oom) for spec in (
            RunSpec("Check", ("inference", "checks"), name="Calibration"), _training())] == [False, True], (
            "the rule of the tries does not read the run's own word on whether it is tried again")
    else:
        assert (view.continue_button.isVisibleTo(view), view.continue_button.text()) == (
            True, "Continue from batch 236")


def _averaged_call(tmp_path, monkeypatch):
    """The run spec and the call's keywords of an averaged training as the Training step hands them to its run when
    its main button is pressed, for an average named ``dev_avg``: its spec, and its call's own keywords (none of the
    dispatch's)."""
    from tests._fixtures import recording_dispatch, training_of_the_typed_model
    with training_of_the_typed_model(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior):
        page.names.name.setText("dev_avg")
        page.read_facts()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        with pytest.MonkeyPatch.context() as patch:
            seen = recording_dispatch(patch)
            page.main_pressed()
    (_fn, _args, kwargs), = seen
    call = {key: value for key, value in kwargs.items()
            if key not in ("spec", "host", "on_result", "provide_fig_sink")}
    return kwargs["spec"], call


def _without(call: dict, *keys) -> dict:
    return {key: value for key, value in call.items() if key not in keys}


def _set_failure(tmp_path, monkeypatch, *, lines, kept=None, finished=None, error=None):
    """An averaged training of three started as its page starts it, seeded 7 as though typed, brought through
    ``lines`` and failed for lack of the graphics card's memory (or with ``error``), the training ``kept`` kept (a
    note) and the trainings ``finished`` finished, as its trainer's error names them: (app, held, view, stand_in, text,
    clock, the call)."""
    from core.SBI.pipeline import _is_oom
    app = qt_app()
    spec, call = _averaged_call(tmp_path, monkeypatch)
    call = {**call, "seed": 7}
    assert (spec.word, spec.members, spec.retries) == ("Training", call["trainings"], True), spec
    assert retry.is_tried_again(out_of_memory(), spec, is_oom=_is_oom), "the averaged training is not tried again"
    clock = Clock(_at(8, 13, 0))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    stand_in = StandIn()
    start_run(host, stand_in, spec=spec, **call)
    _say(app, stand_in, text, *lines)
    stand_in.kept_fit, stand_in.finished = kept, finished
    stand_in.fail(out_of_memory("a pass of the training") if error is None else error)
    return app, held, view, stand_in, text, clock, call


def _member_lines(trainings, *, done=1, passes=5):
    """The lines of an averaged training of ``trainings`` whose first ``done`` trainings ended after ten passes each,
    then the training after them begun and brought to its pass ``passes`` saved."""
    lines = []
    for member in range(1, done + 1):
        lines += [_runs.set_member(member, trainings), *_runs.set_passes(10), _runs.set_stopped(10)]
    return lines + [_runs.set_member(done + 1, trainings), *_runs.set_passes(passes)]


def test_an_averaged_training_that_ran_out_of_memory_inside_a_training_resumes_the_training_it_kept(
        tmp_path, monkeypatch):
    """An averaged training whose graphics card ran out of memory inside a training, which its trainer kept, waits to
    be tried again, its page saying where it failed, when it tries again and what it keeps; its try is its own call
    with that kept training named (``resume_fit``) and no seed, which the kept training's record holds: no training it
    finished is trained again."""
    kept = "20261208T140000"
    app, held, view, stand_in, text, clock, call = _set_failure(
        tmp_path, monkeypatch, lines=_member_lines(3), kept=_note(kept, 5), finished=("20261208T130000",))
    _waiting(app, held)
    assert view.sentence.text() == (
        "The graphics card ran out of memory in training 2 of 3, pass 6. Trying again in 1 minute: the first of three "
        "tries. Kept: training 1, finished, and training 2 to pass 5."), view.sentence.text()
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    assert stand_in.calls[1] == ((), {**_without(call, "seed"), "resume_fit": kept}), stand_in.calls[1]
    stand_in.release()
    _ended(app, held)


def test_an_averaged_training_that_ran_out_of_memory_between_two_trainings_continues_after_the_last_finished(
        tmp_path, monkeypatch):
    """An averaged training whose graphics card ran out of memory between two trainings, its next training having kept
    no pass, is tried again as its own call continued after the last training it finished (``continue_after``), with no
    seed: each training left is trained from its own; none it finished is trained again."""
    app, held, view, stand_in, text, clock, call = _set_failure(
        tmp_path, monkeypatch, lines=_member_lines(3, done=2, passes=0),
        finished=("20261208T130000", "20261208T133000"))
    _waiting(app, held)
    assert view.sentence.text() == (
        "The graphics card ran out of memory in training 3 of 3, pass 1. Trying again in 1 minute: the first of three "
        "tries. Kept: trainings 1 and 2, finished."), view.sentence.text()
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    assert stand_in.calls[1] == ((), {**_without(call, "seed"), "continue_after": "20261208T133000"}), (
        stand_in.calls[1])
    stand_in.release()
    _ended(app, held)


def test_an_averaged_training_that_ran_out_of_memory_before_it_kept_anything_is_tried_once_more(tmp_path,
                                                                                               monkeypatch):
    """An averaged training whose graphics card ran out of memory before it kept anything is tried once more, its own
    call as it was, its seed among it: nothing of it was finished, so nothing is trained again. When that try fails
    the same way, keeping nothing either, the page says only reopening PRISM can help, and how the training goes on
    after it: started again."""
    app, held, view, stand_in, text, clock, call = _set_failure(tmp_path, monkeypatch,
                                                                lines=[_runs.set_member(1, 3)])
    _waiting(app, held)
    assert view.sentence.text() == ("The graphics card ran out of memory in training 1 of 3, pass 1. Trying again in "
                                    "1 minute: its one try. Kept: nothing yet."), view.sentence.text()
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    assert stand_in.calls[1] == ((), call), stand_in.calls[1]
    stand_in.fail(out_of_memory("a pass of the training"))
    _ended(app, held)
    assert (len(stand_in.calls), held.status.outcome, held.status.reopen, _failure(view),
            view.continue_button.isVisibleTo(view), view.resume_button.isVisibleTo(view)) == (
        2, "failed", True, f"{_REOPEN} Close PRISM and open it again, then start the same training.", False, False)


def test_a_try_that_finished_the_training_it_resumed_continues_after_it_when_it_fails_again(tmp_path, monkeypatch):
    """An averaged training tried again by resuming the training it kept, a try that finishes that training before the
    next one runs out of the graphics card's memory with nothing of it kept, is tried again as its own call continued
    after the training the try finished: the kept training it resumed is kept no more, its posterior written in its
    place, so it is never resumed again."""
    kept = "20261208T140000"
    app, held, view, stand_in, text, clock, call = _set_failure(
        tmp_path, monkeypatch, lines=_member_lines(3), kept=_note(kept, 5), finished=("20261208T130000",))
    _waiting(app, held)
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    _say(app, stand_in, text, _runs.set_member(2, 3, seed=7), _runs.set_resuming(kept, 5),
         *_runs.set_passes(5, first=6), _runs.set_stopped(10), _runs.set_member(3, 3))
    stand_in.kept_fit, stand_in.finished = None, ("20261208T130000", "20261208T150000")
    stand_in.fail(out_of_memory("a pass of the training"))
    _waiting(app, held)
    assert view.sentence.text().endswith("Kept: trainings 1 and 2, finished."), view.sentence.text()
    clock.advance(600)
    held.tick()
    _tried(app, held, stand_in, 3)
    assert stand_in.calls[2] == ((), {**_without(call, "seed"), "continue_after": "20261208T150000"}), (
        stand_in.calls[2])
    stand_in.release()
    _ended(app, held)


def test_an_averaged_training_that_failed_otherwise_says_where_and_what_it_kept_and_offers_resume(tmp_path,
                                                                                                  monkeypatch):
    """An averaged training that failed for another reason than the graphics card's memory is not tried again: the
    failure's block on its page says when, in which training and at which pass it failed, the error, what it kept and
    what it lost, and the page offers "Resume the training" for the training it kept."""
    app, held, view, stand_in, text, clock, call = _set_failure(
        tmp_path, monkeypatch, lines=_member_lines(3), kept=_note("20261208T140000", 5),
        finished=("20261208T130000",), error=RuntimeError("the solver met a value that is not a number"))
    _ended(app, held)
    assert (len(stand_in.calls), held.status.outcome, _failure(view).startswith("On "),
            _failure(view).split(", in ", 1)[-1]) == (
        1, "failed", True, "training 2 of 3, pass 6: the solver met a value that is not a number. Kept: training 1, "
                           "finished, and training 2 to pass 5. Lost: the pass in progress, about 75 seconds of work. "
                           "Training 3 and the average are not made."), _failure(view)
    assert (view.resume_button.isVisibleTo(view), view.resume_button.text(),
            view.continue_button.isVisibleTo(view)) == (True, "Resume the training", False)


def test_resume_on_the_run_page_repeats_the_call_with_the_kept_training_named(tmp_path, monkeypatch):
    """An averaged training stopped inside a training it kept offers, until PRISM is closed, "Resume the training" on
    its page beside the question of keeping it, the pass kept said in passes; pressed, it starts the run's own call
    again with that training named (``resume_fit``) and no seed, as the run's next run. A narrowing round of an average
    offers neither Resume nor Continue on its page."""
    from core.gui.panels.inference.base import set_training_spec
    app = qt_app()
    spec, call = _averaged_call(tmp_path, monkeypatch)
    call = {**call, "seed": 7}
    choose(monkeypatch, words="Stop training")
    clock = Clock(_at(8, 13, 0))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    kept = "20261208T140000"
    stand_in = StandIn()
    start_run(host, stand_in, spec=spec, **call)
    _say(app, stand_in, text, *_member_lines(3, passes=4))
    stand_in.kept_fit, stand_in.finished = _note(kept, 4), ("20261208T130000",)
    view.stop_button.click()
    _ended(app, held)
    assert (held.status.outcome, view.keep_block.isVisibleTo(view), view.resume_button.isVisibleTo(view),
            view.resume_button.text(), view.continue_button.isVisibleTo(view), view.keep_beneath.text()) == (
        "stopped", True, True, "Resume the training", False,
        "It stopped after pass 4; the 4 passes are kept until you discard them."), view.keep_beneath.text()
    view.resume_button.click()
    turn_until(app, lambda: len(stand_in.calls) == 2)
    assert stand_in.calls[1] == ((), {**_without(call, "seed"), "resume_fit": kept}), stand_in.calls[1]
    stand_in.release()
    _ended(app, held)

    rounded = StandIn(word="Narrowing round")
    rounded.kept_fit, rounded.finished = _note(kept, 4), ("20261208T130000",)
    round_spec = set_training_spec("Narrowing round", ("inference", "training"), "", "Stop training…", trainings=3,
                                   wall_s=600.0, max_passes=100)
    start_run(host, rounded, spec=round_spec, continue_after="20261208T120000")
    _say(app, rounded, text, *_member_lines(3, passes=4))
    rounded.fail(out_of_memory("a pass of the round"))
    _ended(app, held)
    assert (held.status.outcome, view.resume_button.isVisibleTo(view), view.continue_button.isVisibleTo(view),
            len(rounded.calls)) == ("failed", False, False, 1), "a narrowing round of an average was offered or tried"


def test_a_stop_between_two_trainings_says_the_finished_ones_are_saved_and_offers_continue(tmp_path, monkeypatch):
    """An averaged training stopped between two trainings, its next having kept no pass, says on its page that it was
    stopped in that training before its first pass, that the trainings finished are saved and that the average can be
    continued after them, and offers "Continue", no Resume and no question of keeping a training; pressed, "Continue"
    starts the run's own call again continued after its last finished training (``continue_after``), with no seed."""
    app = qt_app()
    spec, call = _averaged_call(tmp_path, monkeypatch)
    call = {**call, "seed": 7}
    choose(monkeypatch, words="Stop training")
    clock = Clock(_at(8, 13, 0))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    stand_in = StandIn()
    start_run(host, stand_in, spec=spec, **call)
    _say(app, stand_in, text, *_member_lines(3, passes=0))
    stand_in.finished = ("20261208T130000",)
    view.stop_button.click()
    _ended(app, held)
    said = view.sentence.text()
    assert (held.status.outcome, said.startswith("Training was stopped on "), said.split(", ", 2)[-1],
            view.notice.text()) == (
        "stopped", True, "in training 2 of 3, before its first pass ended. Training 1 is saved; the average can be "
                         "continued after it.", ""), said
    assert (view.continue_button.isVisibleTo(view), view.continue_button.text(), view.resume_button.isVisibleTo(view),
            view.keep_block.isVisibleTo(view)) == (True, "Continue", False, False)
    view.continue_button.click()
    turn_until(app, lambda: len(stand_in.calls) == 2)
    assert stand_in.calls[1] == ((), {**_without(call, "seed"), "continue_after": "20261208T130000"}), (
        stand_in.calls[1])
    stand_in.release()
    _ended(app, held)


def test_when_only_reopening_can_help_the_page_says_so(tmp_path, store):
    """When trying again in this copy of PRISM cannot help, the page says so, the run ended failed with no more
    tries and nothing to press: after three tries in a row that kept nothing more, each out of memory again; and at
    once after a failure in which the graphics card failed in a way that is no lack of memory, a first failure as
    well as a try's, in the simulation, where the card's error comes under the simulator's own, as in the fit, which
    is never tried again, and whose history says the card failed. The page names the cause: that trying again did
    not help, or that the card failed, quoting the first line of its error. It says how the training goes on once PRISM
    is open again: Home offers to continue the simulation set from the batches it holds, for a training whose settings
    name the bounds file Home fills the forms from, and one of limits typed by hand is started again; Home and the
    Training step offer to resume a training kept in its fit, and no command line stands beneath the sentence. Neither
    "Continue from batch N" nor "Resume the training" is offered on the page: either would run in this copy of
    PRISM."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 236)
    named = {"model": "NADROWSKI", "bounds": "master.txt"}                 # the settings a training's page hands
    again = "Close PRISM and open it again; Home will offer 'Continue from batch 236'."
    simulated = f"{_SOLVER}: AcceleratorError: {_ILLEGAL}"
    device_opening = _DEVICE.format(simulated.splitlines()[0])

    def reopened(message, opening=_REOPEN):
        return (held.status.state, held.status.outcome, held.status.reopen, all_asked(), _failure(view),
                view.failure_message.text(), view.failure_message.isVisibleTo(view),
                view.continue_button.isVisibleTo(view), view.resume_button.isVisibleTo(view),
                view.stop_trying_button.isVisibleTo(view)) == (
            "ended", "failed", True, [], f"{opening} {again}", message, True, False, False, False)

    stand_in = StandIn()
    start_run(host, stand_in, spec=_training(settings=named))
    _to_the_simulation(app, stand_in, text, held, folder, 236)
    stand_in.fail(out_of_memory())
    for pause, calls in ((60, 2), (180, 3), (600, 4)):  # three tries in a row that keep nothing more
        _waiting(app, held)
        clock.advance(pause)
        held.tick()
        _tried(app, held, stand_in, calls)
        stand_in.fail(out_of_memory())
    _ended(app, held)
    assert reopened("the simulation of batch 237 failed"), (_failure(view), held.status)
    record = history.read(tmp_path / "runs" / f"{held.status.run}.json")
    assert (record["failure"]["reopen"], len(record["tries"])) == (True, 4)

    device = StandIn()
    start_run(host, device, spec=_training(settings=named))
    _to_the_simulation(app, device, text, held, folder, 236)
    device.fail(out_of_memory())
    _waiting(app, held)
    clock.advance(60)
    held.tick()
    _tried(app, held, device, 2)
    device.fail(_device_failure())
    _ended(app, held)
    assert (len(device.calls), reopened(simulated, device_opening)) == (2, True), _failure(view)

    first = StandIn()
    start_run(host, first, spec=_training(settings=named))
    _to_the_simulation(app, first, text, held, folder, 236)
    first.fail(_device_failure())
    _ended(app, held)
    assert (len(first.calls), reopened(simulated, device_opening)) == (1, True), (
        "a first failure of the graphics card that is no lack of memory was tried again, offered to continue, or its "
        "page named another cause", _failure(view))
    assert history.read(tmp_path / "runs" / f"{held.status.run}.json")["failure"]["kind"] == "device", (
        "the history does not say the graphics card failed")

    typed = StandIn()                                   # limits typed by hand: no bounds file for Home to fill from
    start_run(host, typed, spec=_training(settings={**named, "bounds": ""}))
    _to_the_simulation(app, typed, text, held, folder, 236)
    typed.fail(_device_failure())
    _ended(app, held)
    assert _failure(view) == (f"{device_opening} Close PRISM and open it again, then start the same training: it "
                              f"continues the saved simulations from batch 236."), _failure(view)

    kept = build_fit_record(store, passes=2)
    in_the_fit = StandIn()
    in_the_fit.kept_fit = _note(kept, 2)
    start_run(host, in_the_fit, spec=_training())
    _to_the_fit(app, in_the_fit, text, clock, _set(tmp_path, 10_000, complete=True), [(1, 0), (2, 1)])
    in_the_fit.fail(_device_failure(in_the_simulation=False))
    _ended(app, held)
    assert (len(in_the_fit.calls), held.status.reopen, _failure(view), _said_alone(view),
            view.resume_button.isVisibleTo(view), view.continue_button.isVisibleTo(view)) == (
        1, True, f"{_DEVICE.format(_ILLEGAL.splitlines()[0])} Close PRISM and open it again; Home and the Training step "
                 f"will offer to resume the training, kept up to epoch 2.", "", False, False), _failure(view)


def _laid_out(label):
    """A label's words laid out at the width inside its margins, as they may break: inside a word that is wider than a
    line, as a long path is, and nowhere else but between words; the lines one under the other from the top left
    inside its margins, in the label's own coordinates."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QTextLayout, QTextOption
    layout = QTextLayout(label.text().replace("\n", chr(0x2028)), label.font())
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    layout.beginLayout()
    room = label.contentsRect()
    top = float(room.top())
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(room.width())
        line.setPosition(QPointF(room.left(), top))
        top += line.height()
    layout.endLayout()
    return layout


def _lines_needed(label) -> tuple:
    """How many lines a label's words take at its width, and how high they stand, laid out as ``_laid_out`` lays
    them."""
    layout = _laid_out(label)
    return layout.lineCount(), sum(layout.lineAt(index).height() for index in range(layout.lineCount()))


def _at_the_end_of(layout, index):
    """The point at the end of the words of a line of ``layout``, and the place in the words it is nearest, counted
    as the layout counts them."""
    from PySide6.QtCore import QPoint
    line = layout.lineAt(index)
    x = line.x() + line.naturalTextWidth() + 1
    return QPoint(round(x), round(line.y() + line.height() / 2)), line.xToCursor(x)


def _menu_of(label) -> tuple:
    """The right button's menu of ``label``, opened as a person opens it, then closed: each entry's words, whether it
    is a line, and whether it can be pressed; whether it stands in sight, is modal, and is deleted when it closes;
    whether it ran a loop of its own, inside which a timer closes it; whether the label kept its selection while the
    menu was open; and whether any menu is left once it has closed."""
    from PySide6.QtCore import QEvent, QPoint, QTimer
    from PySide6.QtGui import QContextMenuEvent
    from PySide6.QtWidgets import QApplication, QMenu
    looped = []

    def close_inside():
        looped.append(True)
        for menu in label.findChildren(QMenu):
            menu.close()

    closer = QTimer()
    closer.setSingleShot(True)
    closer.timeout.connect(close_inside)
    closer.start(0)                          # turned only by a loop the menu runs before the event returns
    point = QPoint(2, 2)
    QApplication.sendEvent(label, QContextMenuEvent(QContextMenuEvent.Mouse, point, label.mapToGlobal(point)))
    closer.stop()
    menus = label.findChildren(QMenu)
    entries = [(action.text(), action.isSeparator(), action.isEnabled()) for menu in menus for action in menu.actions()]
    kind = [(menu.isVisible(), menu.isModal(), menu.testAttribute(Qt.WA_DeleteOnClose)) for menu in menus]
    kept = label.hasSelectedText()
    for menu in menus:
        menu.close()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    return entries, kind, bool(looped), kept, bool(label.findChildren(QMenu))


def test_a_long_failure_message_wraps_within_a_narrow_page_and_is_copied_as_it_is_highlighted(tmp_path):
    """On a run page 326 px wide, as at the window's least size, a failure's own message, a long path among its words
    and in it a character outside the Basic Multilingual Plane, takes as many lines as it needs, broken inside the path
    where it must: it stands as tall as those lines and no wider than the page. A drag across that character highlights
    it whole, and the keyboard's copy copies exactly what is highlighted; the right button's menu is the toolkit's own
    for a selectable label; a double click highlights the message to its end; and with no words the menu is the
    toolkit's for none. The clipboard is put back as it was."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from tests._look_helpers import _settle
    from tests._window_helpers import in_front, shown_off_screen
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    view.setFixedWidth(326)
    shown_off_screen(host, 1300, 1000)
    path = (f"C:/Users/J/PRISM/Artifacts/simulations/_unnamed__20261003T030211/{chr(0x1F4C1)}"
            f"{'very_long_batch_name_' * 3}6150.pt")
    unwritten = StandIn()
    start_run(host, unwritten, spec=_training())
    _to_the_simulation(app, unwritten, text, held, _set(tmp_path, 236), 236)
    unwritten.fail(RuntimeError(f"the batch could not be written to its file\n{path}"))    # the path adds to it
    _ended(app, held)
    _settle()
    message = view.failure_message
    lines, needed = _lines_needed(message)
    assert path in message.text() and lines > 1 and message.width() <= view.width(), (lines, message.text())
    assert message.height() >= needed - 1, ("the message is not wrapped within the page", lines, message.height(),
                                            needed)
    words = message.text().encode("utf-16-le")
    units = words.find(chr(0x1F4C1).encode("utf-16-le")) // 2                       # where the character is
    layout = _laid_out(message)
    holds = next(index for index in range(layout.lineCount())
                 if layout.lineAt(index).textStart() + layout.lineAt(index).textLength() > units)
    last, end = _at_the_end_of(layout, holds + 1)               # the end of the line after the character's
    assert units + 2 <= end < len(words) // 2, ("the drag does not cross the character, or takes it all", units, end,
                                                 len(words) // 2)
    clipboard = QApplication.clipboard()
    was = clipboard.text()
    toolkit = QLabel(host)                                   # the toolkit's own selectable label, for its menu
    toolkit.setTextInteractionFlags(Qt.TextSelectableByMouse)
    toolkit.show()
    try:
        with in_front(host):
            QTest.mousePress(message, Qt.LeftButton, Qt.NoModifier, QPoint(1, round(layout.lineAt(0).height() / 2)))
            QTest.mouseMove(message, last)
            QTest.mouseRelease(message, Qt.LeftButton, Qt.NoModifier, last)
            marked = [(shown.start, shown.length) for shown in message._marked()]
            clipboard.clear()
            QTest.keyClick(QApplication.focusWidget(), Qt.Key_C, Qt.ControlModifier)
            highlighted = words[:2 * end].decode("utf-16-le")
            assert (marked, clipboard.text()) == ([(0, end)], highlighted), (
                "the copy is not what is highlighted", marked, end, repr(clipboard.text()), repr(highlighted))
            toolkit.setText(message.text())
            toolkit.setSelection(0, 3)
            assert _menu_of(message) == _menu_of(toolkit), "the right button's menu is not the toolkit's"
            QTest.mouseDClick(message, Qt.LeftButton, Qt.NoModifier, last)
            marked = [(shown.start, shown.length) for shown in message._marked()]
            assert marked == [(0, len(words) // 2)], ("the whole message is not highlighted", marked, len(words) // 2)
        message.setText("")
        toolkit.setText("")
        assert _menu_of(message)[:3] == _menu_of(toolkit)[:3], "the menu for no words"
    finally:
        clipboard.setText(was)
        toolkit.deleteLater()


def test_continue_from_batch_n_repeats_the_runs_own_call_with_the_must_continue_policy(tmp_path, monkeypatch):
    """"Continue from batch N" stands on the page of a training that failed, and of one that was stopped, while its
    simulation set is unfinished and holds a batch, N the batches the set holds as read from it once the run has
    ended, which may be fewer than the run's text counted, and the page says that the simulations up to N are
    saved; a load from the same page meanwhile, which is handed no page, leaves the offer and its call as they are.
    Pressed, it starts the run's own call again as the page's next run, with files of its own: its keywords
    as they were, the policy that must continue (``resume="require"``) the one new argument and N in none of them,
    its result handed where the first run's was; the page, which held the failed run's figure, keeps no frame for the
    new run's none from the moment it takes the run. A run stopped before its set held a batch offers nothing; neither
    does a page drawn from a run's files alone; and while another run is live, the press starts nothing and the page
    says so."""
    from core.gui.run import history
    from core.gui.run.controller import LIVE_TEXT
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder, results = _set(tmp_path, 200), []          # the set holds 200 batches; the run's text counted 236
    base = {"name": "retrain_3", "note": "the retrain", "num_runs": 10_000}
    failed = StandIn()
    start_run(host, failed, spec=_training(), on_result=results.append, **base)
    host.figure_stack.add_figure("retrain_3's loss", b"")
    _to_the_simulation(app, failed, text, held, folder, 236)
    failed.fail(OSError(28, "No space left on device"))
    _ended(app, held)
    first = held.status.run
    assert (view.continue_button.isVisibleTo(view), view.continue_button.text(), view.resume_button.isVisibleTo(view),
            _failure(view).endswith("Saved: the simulations up to batch 200. Lost: nothing else.")) == (
        True, "Continue from batch 200", False, True), ("N is not the batches the set holds", _failure(view))
    record, path = history.read(tmp_path / "runs" / f"{first}.json"), tmp_path / "runs" / f"{first}.txt"
    loads = StandIn(word="Posterior load")                # a load from the same page, which is handed no page
    start_run(host, loads, spec=RunSpec("Posterior load", ("inference", "training"), stop_button="Stop loading",
                                        loads_only=True, keeps_files=False, stop_asks=False))
    loads.release()
    _ended(app, held)
    assert (view.continue_button.isVisibleTo(view), view.notice.text(), view.figures.isVisibleTo(view)) == (
        True, "", True), "a load from the page took its offer away, or said something on it, or hid the run's figure"
    shown, framed = host.show_run, []
    # the page read as it takes the new run, before the run's controller draws it
    monkeypatch.setattr(host, "show_run", lambda: (shown(), framed.append(view.figures.isVisibleTo(view))))
    view.continue_button.click()
    assert framed == [False], "the page, holding the figures already, kept their frame for a run that has made none"
    turn_until(app, lambda: len(failed.calls) == 2)
    assert (held.is_live(), held.status.run != first, held.status.name, view.mode,
            view.continue_button.isVisibleTo(view)) == (True, True, "retrain_3", "live", False)
    assert failed.calls == [((), base), ((), {**base, "resume": "require"})], failed.calls
    assert "200" not in repr(failed.calls[1]), "the batch the set holds was handed to the stage"
    failed.release("the posterior")
    _ended(app, held)
    assert (results, held.status.outcome, sorted(p.name for p in (tmp_path / "runs").glob("*.json"))) == (
        ["the posterior"], "finished", sorted([f"{first}.json", f"{held.status.run}.json"]))

    _set(tmp_path, 6_150)
    stopped = StandIn()
    start_run(host, stopped, spec=_training(), **base)
    _to_the_simulation(app, stopped, text, held, folder, 6_150)
    choose(monkeypatch, words="Stop and keep the simulations")
    view.stop_button.click()
    _ended(app, held)
    assert (held.status.outcome, view.continue_button.isVisibleTo(view), view.continue_button.text()) == (
        "stopped", True, "Continue from batch 6,150")
    other, elsewhere = StandIn(word="Check"), build_run_host()
    start_run(elsewhere, other, spec=RunSpec("Check", ("inference", "checks"), keeps_files=False))
    view.continue_button.click()
    assert (len(stopped.calls), view.notice.text(), view.continue_button.isVisibleTo(view)) == (1, LIVE_TEXT, True), (
        "a continue started while another run was live, or the page did not say why it did not")
    other.release()
    _ended(app, held)
    view.continue_button.click()
    turn_until(app, lambda: len(stopped.calls) == 2)
    assert stopped.calls[1] == ((), {**base, "resume": "require"}), stopped.calls
    stopped.release()
    _ended(app, held)

    early = StandIn()
    start_run(host, early, spec=_training(), **base)
    _say(app, early, text, _BUDGET, _ROTATING)
    choose(monkeypatch, words="Stop training")
    view.stop_button.click()
    _ended(app, held)
    assert (held.status.outcome, view.continue_button.isVisibleTo(view), view.resume_button.isVisibleTo(view)) == (
        "stopped", False, False), "a run stopped before its set held a batch offered to continue"

    view.show_past(record, path)
    assert (view.mode, view.continue_button.isVisibleTo(view), view.resume_button.isVisibleTo(view)) == (
        "past", False, False), "a page drawn from a run's files offered to continue it"


def test_resume_the_training_repeats_the_runs_own_call_with_the_kept_training_named(tmp_path, monkeypatch, store):
    """"Resume the training" stands on the page of a training stopped in its fit whose stop kept the training, beside
    the question of keeping it, as a secondary button, "Keep" being the main one (pressed, it is the answer Keep: the
    training stays kept), the main button once the question is answered, and on the page of one that failed during
    its fit. Pressed, it starts the run's own call again as the page's next run: its keywords as they
    were, the kept training named (``resume_fit``) the one new argument; a narrowing round's call names no number of
    directions and no HPD level, which it resumes with from the kept training's own record. A resume the stage
    refuses before anything is spent, for a reason the kept training gives, is said on the run's page, with "Back to
    the form", in no box; once back at the form, that run has ended, and a figure that comes then is none of its own,
    which "How the run went" does not show. Once Discard has deleted the kept training, nothing is offered to
    resume."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 10_000, complete=True)
    base = {"name": "retrain_3", "num_runs": 10_000}
    choose(monkeypatch, words="Stop training")
    kept = build_fit_record(store, passes=3)
    stand_in = StandIn()
    stand_in.kept_fit = _note(kept, 3)
    start_run(host, stand_in, spec=_training(), **base)
    _to_the_fit(app, stand_in, text, clock, folder, [(1, 0), (2, 1), (3, 2)])
    view.stop_button.click()
    _ended(app, held)
    assert (held.status.outcome, view.keep_block.isVisibleTo(view), view.resume_button.isVisibleTo(view),
            view.resume_button.text(), view.continue_button.isVisibleTo(view)) == (
        "stopped", True, True, "Resume the training", False)
    assert (view.keep_button.property("cls"), view.resume_button.property("cls")) == ("primary", ""), (
        "while Keep is asked, Keep is not the one main button")
    view.resume_button.click()
    turn_until(app, lambda: len(stand_in.calls) == 2)
    assert (stand_in.calls[1], [summary.id for summary in store.list("fit")]) == (
        ((), {**base, "resume_fit": kept}), [kept]), "the resume's call, or the kept training, is not as it was"
    stand_in.fail(Refusal(f"The kept training {kept} cannot be resumed: the code that builds or trains the network "
                          f"has changed since.", field="resume_fit"))
    _ended(app, held)
    assert (all_asked(), view.mode, view.sentence.text(), view.back_button.isVisibleTo(view),
            view.failure.isVisibleTo(view), host.results.currentWidget() is view) == (
        [box for box in all_asked() if box.title == "Stop training?"], "ended",
        f"The kept training {kept} cannot be resumed: the code that builds or trains the network has changed since. "
        f"{fix_sentence('resume_fit')}", True, False, True), "a refused resume was told in a box, or not on its page"
    assert fix_sentence("resume_fit") == "Look at the kept trainings in step 3, Training."
    view.back_button.click()
    assert host.results.currentWidget() is host.figures
    host.figure_stack.add_figure("opened after the refusal", b"")       # a figure of no run: a saved record's
    view.how_link.click()
    assert (view.figures.isVisibleTo(view), host.figure_stack.in_sight()) == (False, 0), (
        "a figure that came after the refused resume shows on that run's page as its own")
    view.back_button.click()

    narrowing = StandIn(word="Narrowing round")
    narrowed = {**base, "n_directions": 4, "level": 0.95}
    narrowing.kept_fit = _note(kept, 2)
    start_run(host, narrowing, spec=_training("Narrowing round"), **narrowed)
    _to_the_fit(app, narrowing, text, clock, folder, [(1, 0), (2, 1)])
    narrowing.fail(TypeError("unsupported operand type(s) for +: 'int' and 'NoneType'"))
    _ended(app, held)
    assert (view.resume_button.isVisibleTo(view), view.keep_block.isVisibleTo(view)) == (True, False)
    view.resume_button.click()
    turn_until(app, lambda: len(narrowing.calls) == 2)
    assert narrowing.calls[1] == ((), {**narrowed, "n_directions": None, "level": None, "resume_fit": kept}), (
        narrowing.calls)
    narrowing.release()
    _ended(app, held)

    answered = StandIn()
    answered.kept_fit = _note(kept, 3)
    start_run(host, answered, spec=_training(), **base)
    _to_the_fit(app, answered, text, clock, folder, [(1, 0), (2, 1), (3, 2)])
    view.stop_button.click()
    _ended(app, held)
    view.keep_button.click()
    assert (view.keep_block.isVisibleTo(view), view.resume_button.isVisibleTo(view),
            view.resume_button.property("cls")) == (False, True, "primary"), (
        "once Keep is answered, Resume is not the main button")

    discarded = StandIn()
    discarded.kept_fit = _note(kept, 3)
    start_run(host, discarded, spec=_training(), **base)
    _to_the_fit(app, discarded, text, clock, folder, [(1, 0), (2, 1), (3, 2)])
    view.stop_button.click()
    _ended(app, held)
    view.discard_button.click()
    assert (store.list("fit"), view.resume_button.isVisibleTo(view), held.resume_training(held.status.run)) == (
        [], False, False), "a training Discard deleted was still offered to resume"


def test_a_discard_leaves_the_page_offering_to_continue_from_the_batches_its_set_holds(tmp_path, monkeypatch,
                                                                                       store):
    """A training stopped in its fit with its training kept and its simulation set unfinished offers to continue from
    the batches its set holds, and to resume the training. Discard deletes the training: the page then offers to
    continue still, the run's own call kept for that, and to resume no more."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    choose(monkeypatch, words="Stop training")
    folder = _set(tmp_path, 236)
    stand_in = StandIn()
    stand_in.kept_fit = _note(build_fit_record(store, passes=3), 3)
    start_run(host, stand_in, spec=_training())
    _to_the_fit(app, stand_in, text, clock, folder, [(1, 0), (2, 1), (3, 2)])
    view.stop_button.click()
    _ended(app, held)
    run = held.status.run
    assert (held.offered(run), view.continue_button.text()) == (True, "Continue from batch 236")
    view.discard_button.click()
    assert (store.list("fit"), held.offered(run), view.continue_button.isVisibleTo(view),
            view.resume_button.isVisibleTo(view)) == ([], True, True, False), (
        "the Discard took the offer to continue with it, or the page still offers to resume")


def test_continue_and_resume_start_nothing_once_the_page_holds_another_model_or_prior(tmp_path, monkeypatch, store):
    """"Continue from batch N" and "Resume the training" repeat the run's own call, made with the model and the prior
    its page's session held then. While the session still holds them, the press starts the run; once it holds another
    model (one applied in step 1) or another prior (one built or loaded), the press starts nothing: the page says why
    and offers it no more, and the question it asks of the training a stop kept stays asked."""
    from core.gui.session import ConfigDraft, SbiSession
    from tests._fixtures import build_inference
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    cfg, prior = SimpleNamespace(model="NADROWSKI"), SimpleNamespace(kind="prior", id="20261001T150211",
                                                                     name="retrain_prior")
    screen = build_inference(session=SbiSession(cfg=cfg, inf_prior=prior))
    held, host = _controller_on(tmp_path, clock), screen.posterior_panel
    text, view = RunText(held), host.run_view
    failed, folder = StandIn(), _set(tmp_path, 236)
    _start_with(host, failed, _training(), cfg, prior, None, True)
    _to_the_simulation(app, failed, text, held, folder, 236)
    failed.fail(OSError(28, "No space left on device"))
    _ended(app, held)
    view.continue_button.click()                        # the session holds the model and the prior of the call
    turn_until(app, lambda: len(failed.calls) == 2)
    _to_the_simulation(app, failed, text, held, folder, 236)
    failed.fail(OSError(28, "No space left on device"))
    _ended(app, held)
    assert view.continue_button.isVisibleTo(view), "the continued run's page does not offer to continue it"
    screen.new_draft(ConfigDraft(model="NADROWSKI", experiment=""))     # a model applied again
    view.continue_button.click()
    assert (held.is_live(), len(failed.calls), view.notice.text(), view.continue_button.isVisibleTo(view)) == (
        False, 2, _CHANGED, False), "a continue ran in a session that holds another model"

    choose(monkeypatch, words="Stop training")
    stopped = StandIn()
    stopped.kept_fit = _note(build_fit_record(store, passes=3), 3)
    screen.session.cfg, screen.session.inf_prior = cfg, prior
    _start_with(host, stopped, _training(), cfg, prior, None, True)
    _to_the_fit(app, stopped, text, clock, _set(tmp_path, 10_000, complete=True), [(1, 0), (2, 1), (3, 2)])
    view.stop_button.click()
    _ended(app, held)
    screen.session.inf_prior = SimpleNamespace(kind="prior", id="20261002T150211", name="another_prior")
    view.resume_button.click()
    assert (held.is_live(), len(stopped.calls), view.notice.text(), view.resume_button.isVisibleTo(view),
            view.keep_block.isVisibleTo(view)) == (False, 1, _CHANGED, False, True), (
        "a resume ran in a session that holds another prior, or the question of keeping the training went")


def test_a_failure_during_the_fit_offers_resume_and_says_what_was_saved(tmp_path, store):
    """A training that fails during its fit says so, at the epoch the training it kept stands at (the note's, never
    the records the run said, one of which may be an epoch whose save did not hold), that the simulations and the
    training up to that epoch are saved and that at most the epoch in progress is lost, and offers to resume it; the
    history's fit says the same epochs, and its try, the one the run ended with, what the kept training and the set
    held after it, as a try that was tried again says them. One whose fit is not saved as it goes says the fit is
    lost; one whose fit had kept no epoch yet says so; neither offers anything."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 10_000, complete=True)
    kept = build_fit_record(store, passes=41)
    error = "unsupported operand type(s) for +: 'int' and 'NoneType'"
    for note, saved, epochs, when, said, resumes in (
            (_note(kept, 41), True, [(n, 0) for n in range(1, 43)], "04:05",
             f"during the fit, at epoch 41: {error}. Saved: the simulations, and the training up to epoch 41. Lost: at "
             f"most the epoch in progress.", True),
            (None, False, [(1, 0)], "05:08",
             f"during the fit: {error}. Saved: the simulations. Lost: the fit, which is not saved as it goes.", False),
            (None, True, (), "06:11",
             f"during the fit: {error}. Saved: the simulations. Lost: the epoch in progress; no epoch of the fit was "
             f"kept.", False)):
        stand_in = StandIn()
        stand_in.kept_fit = note
        start_run(host, stand_in, spec=_training())
        _to_the_fit(app, stand_in, text, clock, folder, epochs, saved=saved)
        stand_in.fail(TypeError(error))
        _ended(app, held)
        assert (all_asked(), _failure(view), view.resume_button.isVisibleTo(view),
                view.continue_button.isVisibleTo(view)) == ([], f"On Sat 3 Oct, {when}, {said}", resumes, False), (
            _failure(view))
    record = history.read(tmp_path / "runs" / f"20261003T030211-training.json")
    assert (record["fit"]["epochs"], record["tries"][-1]["epochs_after"], record["tries"][-1]["batches_after"]) == (
        41, 41, 10_000), "the history's fit or its last try holds the records seen, not the kept training and the set"


def test_a_failed_runs_history_keeps_its_failure_once_its_end_is_seen_or_set_aside(tmp_path, store):
    """Once a run has ended, every later write of its history reads the file back and changes only what that write
    is for. A failed training's history keeps its failure -- its kind, its message, whether only reopening PRISM
    helps -- and each try's failure, once its end is seen, its page keeping its failure and the command it names;
    and the past view drawn from that history names the cause: so for a training out of memory in its fit after the
    tries that did not help, and for one that failed with an error of its own. The same once a run that started
    while the failure waited to be seen sets it aside. A history spoiled after the run's end is written whole
    again, from what its end wrote, once its end is seen."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 10_000, complete=True)
    kept = build_fit_record(store, passes=2)
    own = "unsupported operand type(s) for +: 'int' and 'NoneType'"

    def out_of_memory_in_the_fit():
        stand_in = StandIn()
        stand_in.kept_fit = _note(kept, 2)
        start_run(host, stand_in, spec=_training())
        _to_the_fit(app, stand_in, text, clock, folder, [(1, 0), (2, 1)])
        stand_in.fail(out_of_memory("the fit's epoch 3"))
        stand_in.kept_fit = None                        # three tries in a row that keep nothing more
        for pause, calls in ((60, 2), (180, 3), (600, 4)):
            _waiting(app, held)
            clock.advance(pause)
            held.tick()
            _tried(app, held, stand_in, calls)
            stand_in.fail(out_of_memory("the fit's epoch 3"))
        _ended(app, held)

    def an_error_of_its_own():
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training())
        _to_the_fit(app, stand_in, text, clock, folder, [(1, 0)])
        stand_in.fail(TypeError(own))
        _ended(app, held)

    def ended():
        """The run that ended: its id, its history file, what that file says, and what its page says."""
        run = held.status.run
        path = tmp_path / "runs" / f"{run}.json"
        return run, path, history.read(path), (_failure(view), _said_alone(view), view.failure.isVisibleTo(view))

    for fail, cause, failure in ((out_of_memory_in_the_fit, "the graphics card ran out of memory",
                                  {"type": "RuntimeError", "message": "the fit's epoch 3 failed",
                                   "kind": "out of memory", "reopen": True}),
                                 (an_error_of_its_own, own,
                                  {"type": "TypeError", "message": own, "kind": "other", "reopen": False})):
        fail()
        run, path, at_the_end, page = ended()
        assert (at_the_end["failure"], at_the_end["tries"][-1]["failure"], page[2]) == (
            failure, failure["type"], True), at_the_end
        held.acknowledge(run)
        assert history.read(path) == {**at_the_end, "acknowledged": True}, (
            "seeing the end changed its history", history.read(path))
        assert ended()[3] == page, "seeing the end changed the failure its page says"
        past = build_run_host().past_view
        past.show_past(history.read(path), tmp_path / "runs" / f"{run}.txt", clock=held.now)
        assert f"during the fit: {cause}." in past.sentence.text(), past.sentence.text()

    an_error_of_its_own()                               # its end waits to be seen as the next run starts
    run, path, at_the_end, _page = ended()
    later = StandIn()
    start_run(host, later, spec=_training())
    later.release()
    _ended(app, held)
    assert (held.status.run != run, history.read(path)) == (True, {**at_the_end, "acknowledged": True}), (
        "setting the end aside changed its history", history.read(path))

    an_error_of_its_own()
    run, path, at_the_end, _page = ended()
    path.write_text("not a run's history", encoding="utf-8")       # spoiled after the run's end
    held.acknowledge(run)
    assert history.read(path) == {**at_the_end, "acknowledged": True}, (
        "a history spoiled after the run's end was not written again from what its end wrote")


def test_a_failure_while_the_posterior_is_saved_says_the_training_is_kept_with_its_fit_complete(tmp_path, store):
    """A training whose fit finished but whose posterior could not be written says so, and that the training is kept
    with its fit complete, so that resuming it writes the posterior without training again, and offers to resume it;
    one whose training was not saved as it went says that none was kept, and offers nothing. One that ran out of the
    graphics card's memory as its posterior was saved says, while it waits to be tried again, that the training is
    kept with its fit complete."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 10_000, complete=True)
    kept = build_fit_record(store, passes=2, complete=True)
    for saved, note, said in ((True, _note(kept, 2), "The fit finished but its record could not be written. The "
                                                     "training is kept with its fit complete: resuming it writes the "
                                                     "posterior without training again."),
                              (False, None, "The fit finished but its record could not be written; the training was "
                                            "not kept.")):
        stand_in = StandIn()
        stand_in.kept_fit = note
        start_run(host, stand_in, spec=_training())
        _to_the_fit(app, stand_in, text, clock, folder, [(1, 0), (2, 20)], saved=saved)   # the fit has ended
        assert held.model.stage == "Saving"
        stand_in.fail(OSError(13, "Permission denied"))
        _ended(app, held)
        assert (all_asked(), _failure(view), view.failure_message.text(), view.failure_message.isVisibleTo(view),
                view.resume_button.isVisibleTo(view), view.continue_button.isVisibleTo(view)) == (
            [], said, "[Errno 13] Permission denied", True, saved, False), saved
    stand_in = StandIn()
    stand_in.kept_fit = _note(kept, 2)
    start_run(host, stand_in, spec=_training())
    _to_the_fit(app, stand_in, text, clock, folder, [(1, 0), (2, 20)])
    assert held.model.stage == "Saving"
    stand_in.fail(out_of_memory("the posterior's save"))
    _waiting(app, held)
    assert view.sentence.text() == ("The graphics card ran out of memory as the posterior was being saved. Trying "
                                    "again in 1 minute: the first of three tries. The training is kept with its fit "
                                    "complete."), view.sentence.text()
    view.stop_trying_button.click()
    _ended(app, held)


def test_a_try_after_the_fit_ran_out_of_memory_resumes_the_kept_training(tmp_path, store):
    """After the graphics card ran out of memory during the fit, a try is the run's own call with the training it
    kept named (``resume_fit``), as Resume is, and nothing else new: neither the set's policy nor anything of a
    narrowing round's region; meanwhile the page and the history's fit say the epochs kept, the note's. The try
    resumes the kept training from its kept epoch: an epoch an earlier try recorded past it, whose save did not
    hold, leaves the curve, and the best epoch is counted again from the kept one. A try that keeps more epochs and
    then runs out of memory again starts a new count; a try that fails before it names the kept training keeps the
    one named before; when three tries in a row keep none, the page says only reopening PRISM helps, and how the run
    goes on after it: a training's kept training offered by Home and the Training step, a narrowing round's by the
    Narrowing round step, to which Home leads. No command line is shown."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    folder = _set(tmp_path, 10_000, complete=True)
    kept = build_fit_record(store, passes=2)
    base = {"name": "retrain_3", "num_runs": 10_000}
    cfg = SimpleNamespace(sources={"bounds": "Resources/Models/nadrowski/bounds/master.txt"}, chi_mode=True,
                          hw=SimpleNamespace(device=SimpleNamespace(type="cuda")))
    prior = SimpleNamespace(kind="prior", id="20261001T150211", name="retrain_prior")
    stand_in = StandIn()
    stand_in.kept_fit = _note(kept, 2)
    _start_with(host, stand_in, _training(), cfg, prior, None, True, **base)
    _to_the_fit(app, stand_in, text, clock, folder, [(1, 1), (2, 0), (3, 0)])    # epoch 3's save did not hold
    stand_in.fail(out_of_memory("the fit's epoch 4"))
    _waiting(app, held)

    def waits(pause, which, epoch):
        return (f"The graphics card ran out of memory during the fit, at epoch {epoch}. Trying again in {pause}: the "
                f"{which} of three tries. The epochs up to {epoch} are kept.")

    assert (view.sentence.text(), history.read(tmp_path / "runs" / f"{held.status.run}.json")["fit"]["epochs"]) == (
        waits("1 minute", "first", 2), 2), "while the run waits, the page or its history names the records' epochs"
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    called = (cfg, prior, None, True)
    assert stand_in.calls[1] == (called, {**base, "resume_fit": kept}), stand_in.calls
    _say(app, stand_in, text, f"[fit] resuming the kept training {kept} after pass 2 (best validation loss -3.1, 0 "
                              f"passes since the best); its simulation set is read back first.")
    assert ([record.epoch for record in held.model.epochs()], held.model.best_epoch(),
            [record.epoch for record in view.loss.plot.records], view.loss.plot.best) == ([1, 2], 2, [1, 2], 2), (
        "an epoch whose save did not hold stayed on the curve, or the best was counted from it")
    _say(app, stand_in, text, _epoch(3, 1), _epoch(4, 2))
    stand_in.kept_fit = _note(kept, 4, resumed=True, processes=2)
    stand_in.fail(out_of_memory("the fit's epoch 5"))
    _waiting(app, held)
    assert view.sentence.text() == waits("1 minute", "first", 4), "a try that kept more epochs did not start again"
    stand_in.kept_fit = None                            # each try below fails as the kept training is read back
    for pause, calls, after in ((60, 3, ("3 minutes", "second")), (180, 4, ("10 minutes", "third")), (600, 5, None)):
        clock.advance(pause)
        held.tick()
        _tried(app, held, stand_in, calls)
        stand_in.fail(out_of_memory("the fit's epoch 5"))
        if after is not None:
            _waiting(app, held)
            assert view.sentence.text() == waits(*after, 4)
    _ended(app, held)
    assert (held.status.reopen, _failure(view), _said_alone(view), view.resume_button.isVisibleTo(view)) == (
        True, f"{_REOPEN} Close PRISM and open it again; Home and the Training step will offer to resume the training, "
              f"kept up to epoch 4.", "", False), _failure(view)
    assert stand_in.calls[1:] == [(called, {**base, "resume_fit": kept})] * 4, stand_in.calls

    narrowing = StandIn(word="Narrowing round")
    narrowed = {**base, "n_directions": 4, "level": 0.95}
    narrowing.kept_fit = _note(kept, 2)
    typed = SimpleNamespace(sources={}, chi_mode=True, hw=None)          # bounds typed in by hand: no file to name
    parent, observation = SimpleNamespace(name="retrain_3", id="p1"), SimpleNamespace(name="", id="o1")
    _start_with(host, narrowing, _training("Narrowing round"), typed, parent, prior, observation, **narrowed)
    _to_the_fit(app, narrowing, text, clock, folder, [(1, 0), (2, 1)])
    narrowing.fail(out_of_memory("the fit's epoch 3"))
    _waiting(app, held)
    clock.advance(60)
    held.tick()
    _tried(app, held, narrowing, 2)
    assert narrowing.calls[1] == ((typed, parent, prior, observation),
                                  {**narrowed, "n_directions": None, "level": None, "resume_fit": kept})
    narrowing.fail(_device_failure(in_the_simulation=False))
    _ended(app, held)
    assert (_failure(view), _said_alone(view)) == (
        f"{_DEVICE.format(_ILLEGAL.splitlines()[0])} Close PRISM and open it again; the Narrowing round step will "
        f"offer 'Resume', and Home will lead there.", ""), _failure(view)
    assert not hasattr(retry, "resume_command") and not hasattr(retry, "reopen_command")


def test_a_runs_call_is_kept_only_while_its_page_offers_to_continue_or_resume_it(tmp_path):
    """A run's own call -- the configuration, the prior and the tensors its arguments hold -- is let go at its end,
    but for a training whose page offers to continue or resume it: that call is kept until the page starts its next
    run, or goes. A finished training, a training whose failure only reopening can help, and a run of another kind let
    go of it at their end."""
    from PySide6.QtCore import QCoreApplication, QEvent
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text = RunText(held)
    folder = _set(tmp_path, 236)

    class Payload:
        """What a run's arguments hold, for the test to see when it is let go."""

    def ended(spec, end, on=host):
        payload = Payload()
        kept = weakref.ref(payload)
        stand_in = StandIn(word=spec.word)
        start_run(on, stand_in, spec=spec, payload=payload)
        del payload
        if spec.simulation_set:
            _to_the_simulation(app, stand_in, text, held, folder, 236)
        end(stand_in)
        _ended(app, held)
        stand_in.calls.clear()                          # the stand-in's own record of what it was handed
        gc.collect()
        return kept

    def tries_to_the_end(stand_in):
        stand_in.fail(out_of_memory())
        for pause, calls in ((60, 2), (180, 3), (600, 4)):
            _waiting(app, held)
            clock.advance(pause)
            held.tick()
            _tried(app, held, stand_in, calls)
            stand_in.fail(out_of_memory())

    offered = ended(_training(), lambda stand_in: stand_in.fail(OSError(28, "No space left on device")))
    assert offered() is not None, "the call of a run its page offers to continue was let go"
    gone = build_run_host()
    left = ended(_training(), lambda stand_in: stand_in.fail(OSError(28, "No space left on device")), gone)
    assert left() is not None, "the call of a run its page offers to continue was let go"
    gone.deleteLater()                                  # the page goes, its offer with it
    QCoreApplication.sendPostedEvents(gone, QEvent.DeferredDelete)
    del gone
    gc.collect()
    assert left() is None, "the call of a run whose page went was kept"
    let_go = [ended(_training(), lambda stand_in: stand_in.release()),
              ended(_training(), tries_to_the_end),
              ended(RunSpec("Check", ("inference", "checks")), lambda stand_in: stand_in.fail(OSError("x")))]
    gc.collect()
    assert ([one() is None for one in let_go], offered()) == ([True, True, True], None), (
        "a run's call was kept at its end with nothing to offer, or kept past its page's next run")


def test_closing_the_window_during_a_pause_ends_the_tries_and_then_closes_it(tmp_path, monkeypatch):
    """While a training waits to be tried again, the rail's foot, its step in the rail and Home say that it waits to
    try again, not that it runs. Closing the window meanwhile asks first, in the words of the pause, and a question
    nobody answers keeps the window, the one-PRISM claim and the run's tries. "Stop the run and close" ends the tries:
    the run ends failed, its history says so, and only then is the claim let go and the window closed."""
    from core.artifacts import default_store
    from core.gui import one_instance
    from core.gui.run import history
    from core.gui.widgets.page import Sentence
    from tests._fixtures import asked, whole_program
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    clock = Clock(_at(3, 3, 2, 11))
    with whole_program() as (_app, window):
        held = _controller_on(tmp_path, clock)
        claim = one_instance.current()
        build_fit_record(default_store())               # a record: Home states its next step, not its first page
        shown_off_screen(window)
        host, text = window.part("inference").posterior_panel, RunText(held)
        foot, home, step = window.shell.rail.foot, window.part("home"), window.shell.rail.row("training")
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training())
        _to_the_simulation(app, stand_in, text, held, _set(tmp_path, 236), 236)
        stand_in.fail(out_of_memory())
        _waiting(app, held)
        window.go_to("home")
        assert (foot._title, foot._words, step.accessibleName()) == (
            "Training is waiting to try again", "Nothing runs until the next try. Settings are locked.",
            "Step 3, Training. Now: waiting to try again"), (
            "the foot or the rail does not say the run waits to try again", foot._title, foot._words)
        assert ("Training retrain_3 is waiting to try again, and no other run can start until it ends. You can still "
                "move around and read results. Keep PRISM open; you can minimise it.") in [
            label.plain_text() for label in home.findChildren(Sentence) if label.isVisibleTo(home)], (
            "Home does not say the run waits to try again")
        window.close()
        question = asked()
        assert (question.title, question.sentence, question.beneath, question.answers, question.default,
                question.loses_work) == (
            "Close PRISM?", "Training retrain_3 is waiting to try again.", _waits("1 minute", "first", 236),
            ("Stop the run and close", "Keep running"), "Keep running", False)
        assert (window.isVisible(), held.status.state, one_instance.current() is claim) == (True, "retrying", True), (
            "a close nobody answered closed the window, ended the tries or let go of the claim")
        run, released = held.status.run, []
        real = one_instance.release

        def release():
            if not released:
                record = history.read(tmp_path / "runs" / f"{run}.json")
                released.append((None if record is None else record["outcome"], host.run_view.notice.text()))
            real()

        monkeypatch.setattr(one_instance, "release", release)
        choose(monkeypatch, words="Stop the run and close")
        window.close()
        turn_until(app, lambda: not window.isVisible(), 10)
        assert (released, one_instance.current(), held.is_live(), len(stand_in.calls)) == (
            [("failed", "")], None, False, 1), (
            "the claim was let go before the run's history said how it ended, a try began, or the page said PRISM "
            "stayed open as it closed")


# ── what a reopened window can offer ──
_ROOT = "C:/records/here"
_SETTINGS = {"model": "NADROWSKI", "chi_mode": True, "bounds": "master.txt", "prior": "20261002T101500",
             "options": {"chi_mode": True}, "rows": []}


def _history(run, day, outcome, *, root=_ROOT, word="Training", folder="eda5c2a1e468", batches=10_000,
             settings=_SETTINGS, kept=None, **more):
    """A run's history as the window writes it, of the records folder ``root``, started on ``day`` of October 2026 at
    noon and ended an hour later, its simulation set ``folder`` of ``batches`` in all, named as the run's own line
    names it, by its whole path in the store's folder of sets; its two counts of the set left at numbers no reading
    should take for the set's own (the set's count at the start and at the end)."""
    return {"id": run, "word": word, "name": f"{word.lower()}_{day}", "records_root": root, "outcome": outcome,
            "started": _at(day, 12, 0).isoformat(), "ended": _at(day, 13, 0).isoformat(),
            "simulation_set": {"folder": f"{root}/simulations/{folder}", "batches": batches, "at_start": 7,
                               "at_end": 9},
            "settings": settings, "fit": None if kept is None else {"kept_id": kept}, **more}


def _kept(ident, *, state="stopped unexpectedly", can_resume=True, why_not=None, simulation="eda5c2a1e468",
          region=None, saved="2026-10-04T10:00:00+00:00", passes=41, name="retrain_3", on_purpose=None, reason=None,
          prior="20261002T101500", config=None, inputs=None, parents=None):
    """A kept training as the store's listing hands it (``fit_state.KeptFit``), saved at ``saved``."""
    from pathlib import Path
    from core.SBI.fit_state import KeptFit
    return KeptFit(id=ident, path=Path("kept") / ident, created="2026-10-03T08:00:00+00:00", posterior_name=name,
                   note="", state=state, passes=passes, best_validation_loss=-3.1, passes_since_best=2, saved_at=saved,
                   parents=parents or {"prior": prior, "simulation": simulation}, inputs=inputs or {}, identity={},
                   region=region, config=config or {"chi_mode": True, "device": "cuda"}, can_resume=can_resume,
                   why_not=why_not, stopped_on_purpose=on_purpose, stopped_at=None, stop_reason=reason)


def _round_history(run, day, outcome, **more):
    """A narrowing round's history as the window writes it (``_history``), its settings naming what its Continue loads
    and fills unless ``more`` says otherwise."""
    return _history(run, day, outcome, word="Narrowing round", **{"settings": _ROUND_SETTINGS, **more})


def _offered(histories=(), kept=(), *, sets=None, root=_ROOT, set_rows=()):
    """The offers of ``histories``, ``kept`` and the kept trainings on sets of recordings ``set_rows``, each set holding
    what ``sets`` says by its folder's name (none: no set), the prior, the parent posterior and the observation of a
    kept round named as Records would; and the folders' names whose count was read."""
    import os
    from core.gui import continuing
    read, sets = [], sets or {}

    def counted(folder):
        name = os.path.basename(folder)
        read.append(name)
        return sets.get(name)

    names = {("prior", "20261002T101500"): "the prior retrain_prior",
             ("posterior", "20261002T120000"): "the posterior retrain_posterior",
             ("observation", "20261002T130000"): "the observation cell_b"}
    found = continuing.offers(histories, kept, records_root=root, set_batches=counted,
                              prior_label=lambda ident: names.get(("prior", ident)),
                              label=lambda kind, ident: names.get((kind, ident)), set_rows=set_rows)
    return found, read


@pytest.mark.parametrize("case, want", [
    ("failed", ("continue", 6150)), ("not seen to end", ("continue", 6150)), ("stopped", ("stopped", 6150)),
    ("finished", None), ("running", None), ("a later round", None), ("a later round of another folder", ("continue", 6150)),
    ("a later prior build", ("continue", 6150)), ("complete with no kept round", ("fit_again", 10_000)),
    ("complete with a kept round on it", ("round", None)),
    ("complete with a kept round on another set", ("fit_again", 10_000)),
    ("complete with a kept round on it that cannot be resumed", ("fit_again", 10_000)),
    ("complete, stopped", None), ("set gone", None),
    ("set empty", None), ("another records folder", None), ("no settings", None), ("settings not a dict", None),
    ("settings naming no bounds file", None), ("a training of today's design", None)])
def test_the_offers_follow_the_rule_of_each_end(case, want):
    """The newest narrowing round of the records folder in use offers, by how it ended and what its simulation set holds
    now: failed or not seen to end with its set unfinished and its settings recorded, "Continue from batch N" at the
    set's own count, whatever the history's two counts say; its set whole and no kept round to resume on it, "Fit
    again"; stopped with its set unfinished, what only the steps say. A later round of that folder leaves it nothing; a
    later run of another kind or another folder does not count. A history with no settings, or settings that name no
    bounds file, a set gone or empty and another records folder offer nothing to press, nor does a training of today's
    design, which the window no longer trains. A kept round on another set, or one on that set that cannot be resumed,
    leaves "Fit again" standing."""
    outcome = case if case in ("failed", "not seen to end", "stopped", "finished", "running") else "failed"
    sets = {"eda5c2a1e468": 6150}
    histories = [_round_history("20261003T120000-narrowing-round", 3, outcome)]
    kept = []

    def a_kept_round(saved, simulation="eda5c2a1e468", **more):
        return _kept("20261003T130500", saved=saved, region={"lo": [0.0]},
                     parents={**_ROUND_PARENTS, "simulation": simulation}, **more)

    if case == "a later round":
        histories.append(_round_history("20261005T120000-narrowing-round", 5, "finished", folder="0a1b2c3d4e5f"))
    elif case == "a later round of another folder":
        histories.append(_round_history("20261005T120000-narrowing-round", 5, "running", root="C:/records/elsewhere"))
    elif case == "a later prior build":
        histories.append(_history("20261005T120000-prior-build", 5, "finished", word="Prior build"))
    elif case.startswith("complete"):
        sets = {"eda5c2a1e468": 10_000}
        if case == "complete, stopped":
            histories = [_round_history("20261003T120000-narrowing-round", 3, "stopped")]
        if case == "complete with a kept round on it":
            kept = [a_kept_round("2026-10-03T19:30:00+00:00")]           # kept during the run, before its end
        elif case == "complete with a kept round on another set":
            kept = [a_kept_round("2026-10-03T12:30:00+00:00", simulation="0a1b2c3d4e5f")]
        elif case == "complete with a kept round on it that cannot be resumed":
            kept = [a_kept_round("2026-10-03T12:30:00+00:00", can_resume=False,
                                 why_not="its simulation set eda5c2a1e468 has 9 committed batches, not 10")]
    elif case == "set gone":
        sets = {}
    elif case == "set empty":
        sets = {"eda5c2a1e468": 0}
    elif case == "another records folder":
        histories = [_round_history("20261003T120000-narrowing-round", 3, "failed", root="C:/records/elsewhere")]
    elif case == "no settings":
        histories = [_round_history("20261003T120000-narrowing-round", 3, "failed", settings=None)]
    elif case == "settings not a dict":
        histories = [_round_history("20261003T120000-narrowing-round", 3, "failed", settings="master.txt")]
    elif case == "settings naming no bounds file":
        histories = [_round_history("20261003T120000-narrowing-round", 3, "failed",
                                    settings={**_ROUND_SETTINGS, "bounds": ""})]
    elif case == "a training of today's design":
        histories = [_history("20261003T120000-training", 3, "failed")]
    found, _read = _offered(histories, kept, sets=sets)
    pressable = [(offer.kind, offer.batch) for offer in found if not offer.why_not]
    assert (pressable[0] if pressable else None) == want, found


def test_the_offers_read_only_the_newest_rounds_set_and_name_it_by_its_end():
    """Only the set of the newest narrowing round of the folder in use is read, and only for an end that can offer
    something; the offer names that run, its batch is the set's own count, and its sentence says how and when it ended
    and what is saved, at the set's count. A training of today's design, which the window no longer trains, has its set
    read for nothing."""
    histories = [_round_history("20261003T120000-narrowing-round", 3, "failed", folder="older"),
                 _round_history("20261004T120000-narrowing-round", 4, "not seen to end"),
                 _round_history("20261005T120000-narrowing-round", 5, "running", root="C:/records/elsewhere",
                                folder="other")]
    found, read = _offered(histories, sets={"eda5c2a1e468": 236, "older": 5})
    assert read == ["eda5c2a1e468"], read
    offer, = found
    assert (offer.kind, offer.run, offer.batch, offer.button, offer.how) == (
        "continue", "20261004T120000-narrowing-round", 236, "Continue from batch 236", "was not seen to end")
    assert offer.sentence == ("The narrowing round narrowing round_4 was not seen to end on 4 Oct 2026, 13:00. The "
                              "simulations up to batch 236 are saved."), offer.sentence
    _found, read = _offered([_round_history("20261004T120000-narrowing-round", 4, "finished")],
                            sets={"eda5c2a1e468": 236})
    assert read == [], "a set was read for an end that offers nothing"
    found, read = _offered([_history("20261004T120000-training", 4, "failed")], sets={"eda5c2a1e468": 236})
    assert (found, read) == ((), []), "a training of today's design offered something, or had its set read"


def test_a_kept_training_of_todays_design_is_listed_saying_how_and_offers_no_resume():
    """Every kept training is listed, newest first, whether it was stopped unexpectedly, kept when stopped, or stopped
    by an error, which is quoted as its record words it; its sentence says after which epoch and when it was last
    saved, its best loss and how long ago, and the set and the prior it trains on. One of today's design, which the
    window no longer trains, offers no button whatever its record says of a resume, says why in one sentence, and its
    own sentence says nothing of what a resume does; Home and the Training step name none of them. The run that kept it
    is named when a history says so."""
    from core.gui import continuing
    kept = [_kept("20261003T130500", state="kept when stopped", on_purpose=True, reason="KeyboardInterrupt",
                  saved="2026-10-04T10:00:00+00:00"),
            _kept("20261003T140500", reason="RuntimeError: the card ran out of memory", on_purpose=False,
                  saved="2026-10-05T10:00:00+00:00", name=""),
            _kept("20261003T150500", state="finished", saved="2026-10-03T10:00:00+00:00", prior="gone"),
            _kept("20261003T160500", can_resume=False, why_not="its simulation set eda5c2a1e468 is not in the store",
                  saved="2026-10-06T10:00:00+00:00")]
    histories = [_history("20261003T120000-training", 3, "stopped", kept="20261003T130500")]
    found, _read = _offered(histories, kept, sets={"eda5c2a1e468": 10_000})
    assert [offer.kept for offer in found] == ["20261003T160500", "20261003T140500", "20261003T130500",
                                               "20261003T150500"], found
    gone, error, purpose, finished = found
    assert [(offer.why_not, offer.button) for offer in found] == [(continuing.TODAYS_DESIGN_TEXT, "")] * 4, found
    assert (continuing.for_home(found), continuing.for_the_steps(found)) == (None, None)
    assert all("resum" not in offer.sentence.lower() for offer in found), [offer.sentence for offer in found]
    assert gone.sentence.startswith("It stopped unexpectedly after epoch 41"), gone.sentence
    assert purpose.how == "kept when stopped" and purpose.run == "20261003T120000-training"
    assert purpose.sentence.startswith("It was kept when stopped after epoch 41, last saved "), purpose.sentence
    assert error.how == "stopped unexpectedly after the error 'RuntimeError: the card ran out of memory'"
    assert error.label.startswith("Unnamed unfinished training, ") and error.sentence.endswith(
        ", after the error 'RuntimeError: the card ran out of memory'. Best validation loss -3.10, 2 epochs ago. It "
        "trains on the simulation set eda5c2a1e468 and the prior retrain_prior."), error.sentence
    assert finished.sentence.endswith("It trains on the simulation set eda5c2a1e468 and a prior no longer in Records."), (
        finished.sentence)


#: A kept narrowing round's parents, as its record names them.
_ROUND_PARENTS = {"prior": "20261002T101500", "simulation": "7c1e09aa2f31", "parent_posterior": "20261002T120000",
                  "observation": "20261002T130000"}
#: A narrowing round's settings as its run hands its history: what its Continue loads and fills.
_ROUND_SETTINGS = {**_SETTINGS, "parent_posterior": "20261002T120000", "observation": "20261002T130000",
                   "level": 0.99, "directions": 3,
                   "rows": [{"step": "narrowing", "name": "num_runs", "label": "Batches", "value": 400,
                             "origin": "changed from the usual", "plan": None, "usual": 5000}]}


def test_a_kept_round_is_offered_with_resume_and_no_command():
    """A kept narrowing round is offered on its own step, the Narrowing round's, with "Resume", as a kept training is,
    and no command line anywhere: its sentence in a round's words names how it stopped and when, its best loss, the
    observation it trains around, the posterior it was narrowed from, its simulation set and its prior, and that a
    resume reads the set back first. The steps' state of Training says nothing of it; the round's says it, and Home
    names it."""
    from datetime import datetime
    from core.gui import continuing
    from core.gui.texts import date_text
    kept = _kept("20261003T130500", region={"lo": [0.0]}, config={"chi_mode": False, "device": "cpu"},
                 saved="2026-10-03T10:12:00+00:00", passes=41, name="retrain_round1",
                 inputs={"bounds": {"path": "Models/nadrowski/bounds/master weak.txt", "sha256": "0" * 64}},
                 parents=_ROUND_PARENTS)
    found, _read = _offered((), [kept])
    offer, = found
    assert (offer.kind, offer.step, offer.button, offer.why_not) == ("round", "narrowing", "Resume", "")
    assert (continuing.for_home(found), continuing.for_the_steps(found), continuing.for_the_round(found)) == (
        offer, None, offer)
    saved = date_text(datetime.fromisoformat("2026-10-03T10:12:00+00:00").astimezone())
    assert offer.sentence == (
        f"It stopped unexpectedly after epoch 41, last saved {saved}. Best validation loss -3.10, 2 epochs ago. It "
        "trains around the observation cell_b, narrowed from the posterior retrain_posterior, on the simulation set "
        "7c1e09aa2f31 and the prior retrain_prior. Resuming first reads the simulation set back, about four minutes at "
        "full size."), offer.sentence
    assert not hasattr(offer, "command") and not hasattr(continuing, "round_command")
    assert "--resume-fit" not in repr(found)
    gone, _read = _offered((), [_kept("20261003T130500", region={"lo": [0.0]},
                                      parents={**_ROUND_PARENTS, "observation": "o9", "parent_posterior": "p9"})])
    assert "around an observation no longer in Records, narrowed from a posterior no longer in Records" in (
        gone[0].sentence), gone[0].sentence


def test_the_records_a_resume_loads_are_found_gone_by_the_presses_own_rule():
    """The records a kept training's Resume loads, found gone by the one rule its press and the reading of what is
    offered both read (``present`` is ``store.get``, or a reading of it, which raises for a record not in Records): a
    kept training's prior; a kept round's prior, then the posterior it narrows and its observation, or that its record
    names neither; each in the sentence the press refuses with. Nothing else is looked at: no file, no model and no
    device."""
    from core.gui.panels.inference import resume
    held, asked = {("prior", "20261002T101500"), ("posterior", "20261002T120000"),
                   ("observation", "20261002T130000")}, []

    def present(kind, ident):
        asked.append((kind, ident))
        if (kind, ident) not in held:
            raise LookupError(ident)
        return object()

    moved = _kept("k1", inputs={"bounds": {"path": "nowhere/gone.txt", "sha256": "0" * 64}},
                  config={"model": "GONE", "device": "cuda"})
    assert (resume.records_gone(moved, present), asked) == ((), [("prior", "20261002T101500")])
    assert resume.records_gone(_kept("k2", prior="p9"), present) == (resume.PRIOR_GONE_TEXT,)
    assert resume.records_gone(_kept("k3", region={"lo": [0.0]}, parents=_ROUND_PARENTS), present) == ()
    gone = {"prior": "p9", "simulation": "s", "parent_posterior": "q9", "observation": "o9"}
    assert resume.records_gone(_kept("k4", region={"lo": [0.0]}, parents=gone), present) == (
        "The prior it was trained with is no longer in Records.",
        "The posterior it narrows, q9, is no longer in Records.",
        "The observation it was trained around is no longer in Records.")
    assert resume.records_gone(_kept("k5", region={"lo": [0.0]}, parents={"prior": "20261002T101500"}), present) == (
        "Its record names no posterior it narrows.", "Its record names no observation it was trained around.")


def test_a_kept_training_whose_records_are_gone_offers_no_resume_and_says_why():
    """What the reading finds gone of the records a kept narrowing round's Resume loads (``gone``) is its offer's
    reason, its sentences joined: no button, and Home, the Training step and the Narrowing round step pass it over. A
    record that cannot be resumed for a reason of its own says that reason alone, as its press does."""
    from core.gui import continuing
    said = {"k1": ("The prior it was trained with is no longer in Records.",),
            "k2": ("The posterior it narrows, 20261002T120000, is no longer in Records.",
                   "The observation it was trained around is no longer in Records."),
            "k3": ("The prior it was trained with is no longer in Records.",)}
    kept = [_kept("k1", region={"lo": [0.0]}, parents=_ROUND_PARENTS, saved="2026-10-04T10:00:00+00:00"),
            _kept("k2", region={"lo": [0.0]}, parents=_ROUND_PARENTS, saved="2026-10-05T10:00:00+00:00"),
            _kept("k3", region={"lo": [0.0]}, parents=_ROUND_PARENTS, can_resume=False,
                  why_not="its simulation set eda5c2a1e468 is not in the store", saved="2026-10-06T10:00:00+00:00")]
    found = continuing.offers((), kept, records_root=_ROOT, set_batches=lambda _folder: None,
                              gone=lambda row: said[row.id])
    assert [(offer.kept, offer.why_not, offer.button) for offer in found] == [
        ("k3", "Its simulation set eda5c2a1e468 is not in the store.", ""),
        ("k2", "The posterior it narrows, 20261002T120000, is no longer in Records. The observation it was trained "
               "around is no longer in Records.", ""),
        ("k1", "The prior it was trained with is no longer in Records.", "")], found
    assert (continuing.for_home(found), continuing.for_the_steps(found), continuing.for_the_round(found)) == (
        None, None, None)
    held = continuing.offers((), kept[:2], records_root=_ROOT, set_batches=lambda _folder: None)
    assert [offer.why_not for offer in held] == ["", ""], "a record found nowhere gone is said to be"


def test_a_rounds_history_offers_continue_from_batch_n():
    """A narrowing round that failed, or was not seen to end, with its set unfinished and settings that name its bounds
    file, the posterior it narrows and its observation, offers "Continue from batch N" on its own step, N the set's own
    count whatever the history's counts say; its set whole, "Fit again"; Home names it in a round's words."""
    from core.gui import continuing
    for outcome in ("failed", "not seen to end"):
        found, read = _offered([_history("20261003T120000-narrowing-round", 3, outcome, word="Narrowing round",
                                         settings=_ROUND_SETTINGS)], sets={"eda5c2a1e468": 236})
        offer, = found
        assert (offer.kind, offer.step, offer.batch, offer.button) == (
            "continue", "narrowing", 236, "Continue from batch 236"), outcome
        assert offer.sentence.startswith("The narrowing round narrowing round_3 ") and offer.sentence.endswith(
            "The simulations up to batch 236 are saved."), offer.sentence
        assert continuing.for_the_round(found) is offer and continuing.for_the_steps(found) is None
        assert read == ["eda5c2a1e468"]
    whole, _read = _offered([_history("20261003T120000-narrowing-round", 3, "failed", word="Narrowing round",
                                      settings=_ROUND_SETTINGS)], sets={"eda5c2a1e468": 10_000})
    assert [(offer.kind, offer.step, offer.button) for offer in whole] == [
        ("fit_again", "narrowing", "Fit again on the saved simulations")]


@pytest.mark.parametrize("settings", [None, {key: value for key, value in _ROUND_SETTINGS.items()
                                             if key != "parent_posterior"},
                                      {key: value for key, value in _ROUND_SETTINGS.items() if key != "observation"}],
                         ids=["no settings", "no parent posterior", "no observation"])
def test_a_round_run_before_its_settings_were_kept_is_offered_no_continue(settings):
    """A narrowing round whose history keeps no settings, or settings that name no parent posterior or no observation,
    as a round run before its page handed them, is offered nothing to press: Home says how it ended."""
    found, _read = _offered([_history("20261003T120000-narrowing-round", 3, "failed", word="Narrowing round",
                                      settings=settings)], sets={"eda5c2a1e468": 236})
    assert found == ()


def test_a_training_after_a_round_leaves_the_rounds_offer_standing():
    """A narrowing round offers by its own newest run: a training of today's design started after a round that failed
    offers nothing and leaves the round's offer standing, which the Training step's state never says; a later round
    leaves the earlier nothing."""
    from core.gui import continuing
    round_ = _round_history("20261003T120000-narrowing-round", 3, "failed")
    training = _history("20261005T120000-training", 5, "failed", folder="0a1b2c3d4e5f")
    found, _read = _offered([round_, training], sets={"eda5c2a1e468": 236, "0a1b2c3d4e5f": 700})
    assert [(offer.kind, offer.step, offer.batch) for offer in found] == [("continue", "narrowing", 236)]
    assert (continuing.for_the_steps(found), continuing.for_the_round(found).step) == (None, "narrowing")
    later = _round_history("20261006T120000-narrowing-round", 6, "finished")
    found, _read = _offered([round_, training, later], sets={"eda5c2a1e468": 236, "0a1b2c3d4e5f": 700})
    assert found == ()


def test_of_two_rounds_started_in_one_second_the_later_is_the_newest():
    """Two narrowing rounds of one records folder started in one second: the second's id carries its count ("-2"), and
    it is the newest, whatever order their files are listed in, so a stop of the second is said and the first's
    finished end offers nothing."""
    first = _round_history("20261003T120000-narrowing-round", 3, "finished")
    second = {**_round_history("20261003T120000-narrowing-round-2", 3, "stopped"), "started": first["started"]}
    for histories in ([first, second], [second, first]):
        found, _read = _offered(histories, sets={"eda5c2a1e468": 300})
        assert [(offer.kind, offer.run) for offer in found] == [("stopped", "20261003T120000-narrowing-round-2")], (
            found)


#: The configurations a kept training is rebuilt from in the test of its rebuild: its model, its bounds (a file of the
#: model's folder, or "typed" for the limits of master.txt typed by hand with no forcing section), and its options.
_REBUILT = {
    "Nadrowski master.txt with the frequency response": ("NADROWSKI", "master.txt",
                                                         dict(chi_mode=True, chi_k_pad=12, chi_max_cycles=8.0,
                                                              reparam_rotate=True)),
    "Nadrowski master.txt without it": ("NADROWSKI", "master.txt", dict(chi_mode=False, reparam_rotate=False)),
    "Nadrowski master_tier1.txt, typed units": ("NADROWSKI", "master_tier1.txt",
                                                dict(chi_mode=True, chi_k_pad=14, chi_max_cycles=6.5,
                                                     units_override=("nm", "ms", "pN", "kHz"))),
    "Hopf's first file": ("HOPF", None, dict(chi_mode=False)),
    "limits typed by hand with no forcing section": ("NADROWSKI", "typed", dict(chi_mode=False)),
    "Nadrowski master.txt, a width of its own": ("NADROWSKI", "master.txt", dict(chi_mode=False)),
    "Nadrowski master.txt, a units file of its own": ("NADROWSKI", "master.txt",
                                                      dict(chi_mode=False, units_override="a file of its own")),
}


@pytest.mark.parametrize("case", list(_REBUILT))
def test_a_kept_training_is_rebuilt_as_its_set_was_made(case, store, monkeypatch, tmp_path):
    """A kept training's configuration is rebuilt from its record alone as its simulation set was made: the identity
    the training stage reads off it, the fingerprint of its units and its width among it, is the one the configuration
    it was made with gives, for each configuration (the model's units file, a units file of its own whose bytes are not
    the model's, or units typed; a bounds file or limits typed by hand with no forcing section; Nadrowski's and
    Hopf's), on the device it was kept on whatever the device check says now, and its batch as wide as its set's."""
    from pathlib import Path
    from types import SimpleNamespace as held
    import torch
    from core import cli, config, registry
    from core.artifacts import write_fit_manifest
    from core.artifacts.identity import SimulationIdentity
    from core.artifacts.manifest import config_from_cfg
    from core.Helpers import file_manager
    from core.SBI import fit_state
    from core.gui.panels.inference.resume import resume_config, resume_draft
    from tests._fixtures import _fit_body
    model, bounds, options = _REBUILT[case]
    if options.get("units_override") == "a file of its own":    # the model's units, a line of its own added
        own = tmp_path / "units of its own.txt"
        own.write_bytes(Path(cli.resolve_units_file(model)).read_bytes() + b"\n# the units of the lab's own rig\n")
        options = {**options, "units_override": str(own)}
    folder = config.bounds_folder(model)
    labels, drift = config.VALID_LABELS[config.VALID_MODELS.index(model)], registry.state_dep_drift(model)
    if bounds == "typed":
        params, rescale, _forcing, _ = file_manager.parse_bounds_file(str(folder / "master.txt"))
        cfg = cli.make_sim_config(model, labels, drift, bounds_dicts=(params, rescale, {}), hw=config.cpu_device(),
                                  **options)
    else:
        path = folder / bounds if bounds else sorted(folder.glob("*.txt"))[0]
        cfg = cli.make_sim_config(model, labels, drift, str(path), hw=config.cpu_device(), **options)
    width = 8 if case.endswith("a width of its own") else cfg.hw.batch_size
    block = {**config_from_cfg(cfg), "num_runs": 4, "run_size": width, "run_size_cap": 0}
    path = store.new_fit_dir()
    path.mkdir(parents=True)
    write_fit_manifest(path, body=_fit_body(), cfg=cfg, config=block, parents={"prior": "p", "simulation": "s"},
                       hw=cfg.hw)
    kept = next(row for row in fit_state.kept_fits(store) if Path(row.path) == path)
    card = config.DeviceConfig(device=torch.device("cuda"), dtype=cfg.hw.dtype, batch_size=2 ** 11)
    monkeypatch.setattr(config, "detect_device", lambda: card)
    again, prior = resume_config(kept), held(fingerprint="0" * 16)
    assert (again.hw.device.type, again.hw.batch_size) == ("cpu", width)
    made = SimulationIdentity.from_cfg(cfg, prior, width, 4).to_dict()
    rebuilt = SimulationIdentity.from_cfg(again, prior, again.hw.batch_size, 4).to_dict()
    assert rebuilt == made, {key: (made[key], rebuilt.get(key)) for key in made if made[key] != rebuilt.get(key)}
    units = options.get("units_override")
    assert resume_draft(kept).units_override == (units if isinstance(units, str) else tuple(units) if units else None)


def test_a_kept_training_whose_record_holds_no_rotation_resumes_with_the_usual_one(store):
    """A kept training of today's design whose record holds no rotation, as a record an older build kept may, resumes
    with core/config.py's rotation, as it was trained, whichever way its draft is made: from its record for its Resume
    and its configuration rebuilt, or applied by its chain on step 1, which hands the record's value as it stands. The
    two agree."""
    from pathlib import Path
    from core import cli, config, registry
    from core.artifacts import write_fit_manifest
    from core.artifacts.manifest import config_from_cfg
    from core.SBI import fit_state
    from core.gui.panels.inference.resume import resume_config, resume_draft
    from tests._fixtures import _fit_body, build_inference
    model = "NADROWSKI"
    labels, drift = config.VALID_LABELS[config.VALID_MODELS.index(model)], registry.state_dep_drift(model)
    cfg = cli.make_sim_config(model, labels, drift, str(config.bounds_folder(model) / "master.txt"),
                              hw=config.cpu_device())
    block = {**config_from_cfg(cfg), "num_runs": 4, "run_size": cfg.hw.batch_size, "run_size_cap": 0}
    del block["reparam_rotate"]
    path = store.new_fit_dir()
    path.mkdir(parents=True)
    write_fit_manifest(path, body=_fit_body(), cfg=cfg, config=block, parents={"prior": "p", "simulation": "s"},
                       hw=cfg.hw)
    kept = next(row for row in fit_state.kept_fits(store) if Path(row.path) == path)
    assert "reparam_rotate" not in kept.config
    usual = bool(config.REPARAM_ROTATE)
    assert (resume_draft(kept).reparam_rotate, resume_config(kept).reparam_rotate) == (usual, usual)
    qt_app()
    screen = build_inference()
    assert screen.config_panel.apply_quietly(model, {"chi_mode": False,
                                                     "reparam_rotate": kept.config.get("reparam_rotate")}) is True
    assert screen.session.draft.reparam_rotate == resume_draft(kept).reparam_rotate == usual


def test_the_reopening_page_says_what_home_will_offer(tmp_path, store):
    """A narrowing round that only reopening PRISM can help says what the reopened window will offer, its own step's
    "Resume" and Home leading there, and shows no command line: its run's page holds no command and no stop of the Tab
    key for one, the failure's own message still a stop of its own."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    kept = build_fit_record(store, passes=2)
    narrowing = StandIn(word="Narrowing round")
    narrowing.kept_fit = _note(kept, 2)
    typed = SimpleNamespace(sources={}, chi_mode=True, hw=None)
    parent, observation = SimpleNamespace(name="retrain_3", id="p1"), SimpleNamespace(name="", id="o1")
    prior = SimpleNamespace(kind="prior", id="20261001T150211", name="retrain_prior")
    _start_with(host, narrowing, _training("Narrowing round", place=("inference", "narrowing")), typed, parent, prior,
                observation)
    _to_the_fit(app, narrowing, text, clock, _set(tmp_path, 10_000, complete=True), [(1, 0), (2, 1)])
    narrowing.fail(_device_failure(in_the_simulation=False))
    _ended(app, held)
    assert _failure(view) == (f"{_DEVICE.format(_ILLEGAL.splitlines()[0])} Close PRISM and open it again; the "
                              "Narrowing round step will offer 'Resume', and Home will lead there."), _failure(view)
    stops = view.stops()
    assert "--resume-fit" not in _failure(view)
    assert view.failure_message.isVisibleTo(view) and view.failure_message in stops


def test_home_and_the_steps_take_the_newest_offer_each_can_say():
    """Home names the newest offer that can be taken, passing over a narrowing round stopped with its set unfinished
    and a kept training of today's design, which offers no Resume; the Training step's state says the newest kept
    training on sets of recordings to resume, never a round's set to fit again, a round stopped or a kept round."""
    from core.gui import continuing
    from tests._fixtures import averaging_block
    stopped = _round_history("20261005T120000-narrowing-round", 5, "stopped")
    member = _kept("20261004T090000", saved="2026-10-04T10:00:00+00:00", config={"averaging": averaging_block(2, 3)})
    found, _read = _offered([stopped], [_kept("20261003T130500", saved="2026-10-03T10:00:00+00:00")],
                            sets={"eda5c2a1e468": 300}, set_rows=[member])
    assert [(offer.kind, offer.step) for offer in found] == [("stopped", "narrowing"), ("resume", "training"),
                                                             ("resume", "training")], found
    assert (continuing.for_home(found).kept, continuing.for_the_steps(found).kept) == ("20261004T090000",) * 2
    assert found[1].sets and found[1].headline == "Training 2 of 3 of 'tier1_avg', stopped unexpectedly after pass 41"
    again, _read = _offered([_round_history("20261005T120000-narrowing-round", 5, "failed")],
                            sets={"eda5c2a1e468": 10_000})
    assert (continuing.for_home(again).kind, continuing.for_the_steps(again)) == ("fit_again", None)


class _Unsaid(RuntimeError):
    """An error whose message cannot be had: asked for its words, it raises."""

    def __str__(self):
        raise ValueError("this error's message cannot be had")


# ── a kept narrowing round's Resume, after a reopening ──
def _a_kept_round(store, tmp_path, monkeypatch, *, name="retrain_round1", cfg=None, config=None, parent=True):
    """What a launch before this one left (``tests/test_shell.py``'s ``_a_launch_before``), a kept narrowing round of its
    prior among it, narrowed from its posterior around an observation of the test's store (its record naming no
    posterior it narrows when ``parent`` is False), on Nadrowski's master.txt unless ``cfg`` says otherwise; and the
    window of this launch, on the test's own clock and folder of runs. (the launch's records, the round's id, the
    observation's id, the window, its Parameter inference)."""
    from tests._fixtures import _nad_cfg, region_dict, write_observation
    from tests.test_shell import _a_kept_training, _a_launch_before, _home_of_last_time
    held = _a_launch_before(store, tmp_path, monkeypatch)
    observed = write_observation(store, _nad_cfg(), name="cell_b")
    parents = {"parent_posterior": held.posterior, "observation": observed} if parent else {"observation": observed}
    kept = _a_kept_training(store, held, name=name, cfg=cfg, config=config, region=region_dict(), parents=parents)
    window, _home = _home_of_last_time(tmp_path)
    return held, kept, observed, window, window.part("inference")


def _nothing_started(monkeypatch) -> list:
    """Every chain of loads and every run asked for from now on, none of them started: what was asked."""
    from core.gui.run.controller import RunController
    from core.gui.screens.inference_screen import InferenceScreen
    asked = []
    monkeypatch.setattr(InferenceScreen, "load_chain", lambda self, *args, **kwargs: asked.append(("chain", args)))
    monkeypatch.setattr(RunController, "dispatch", lambda self, *args, **kwargs: asked.append(("run", args)) or False)
    return asked


@pytest.mark.parametrize("cause", ["parent posterior gone", "prior gone", "observation gone", "bounds file changed",
                                   "card gone", "no parent posterior named", "a bounds line its reader refuses"])
def test_a_kept_round_whose_records_have_moved_says_why_before_anything_is_read(cause, store, tmp_path, monkeypatch):
    """A kept narrowing round whose world has moved since it was kept, each cause alone: its Resume says why on its row
    of the round's page, as the row draws it, the page shown with its form, and nothing is read, applied, loaded or
    started, and the store is as it was; nothing raises. A record that names no posterior it narrows says so in a
    sentence of its own. A bounds file unchanged since the round was kept, holding a line its reader refuses, is read as
    the configuration's builder reads it, and the reader's own sentence is said."""
    import shutil
    from core import cli, config, registry
    cfg = None
    if cause in ("bounds file changed", "a bounds line its reader refuses"):
        copy = tmp_path / "bounds" / "master copy.txt"
        copy.parent.mkdir()
        shutil.copyfile(config.bounds_folder("nadrowski") / "master.txt", copy)
        cfg = cli.make_sim_config("NADROWSKI", config.VALID_LABELS[config.VALID_MODELS.index("NADROWSKI")],
                                  registry.state_dep_drift("NADROWSKI"), str(copy), hw=config.cpu_device())
    if cause == "a bounds line its reader refuses":
        # Before the record is written, so the record holds this file's hash: the file reads as unchanged.
        copy.write_bytes(copy.read_bytes().replace(b"k in (0.01, 5)", b"k 0.01 5"))
    held, kept, observed, window, inference = _a_kept_round(store, tmp_path, monkeypatch, cfg=cfg,
                                                            config={"device": "cuda"} if cause == "card gone" else None,
                                                            parent=cause != "no parent posterior named")
    if cause == "parent posterior gone":
        store.delete("posterior", held.posterior, force=True)
    elif cause == "prior gone":
        store.delete("prior", held.prior, force=True)
    elif cause == "observation gone":
        store.delete("observation", observed, force=True)
    elif cause == "bounds file changed":
        copy.write_bytes(copy.read_bytes() + b"\n")
    elif cause == "card gone":
        monkeypatch.setattr(config, "detect_device", config.cpu_device)
    said = {"parent posterior gone": f"The posterior it narrows, {held.posterior}, is no longer in Records.",
            "prior gone": "The prior it was trained with is no longer in Records.",
            "observation gone": "The observation it was trained around is no longer in Records.",
            "bounds file changed": "The bounds file master copy.txt has changed since this training began.",
            "card gone": "It was trained on the graphics card; this computer has none now.",
            "no parent posterior named": "Its record names no posterior it narrows.",
            "a bounds line its reader refuses": ("The bounds file 'master copy.txt' cannot be read at line 2: "
                                                 "'k 0.01 5' is not a parameter with its two limits, written as "
                                                 "'name in (lower, upper)'.")}[cause]
    asked = _nothing_started(monkeypatch)
    kinds = ("prior", "simulation", "posterior", "observation", "fit")
    records = {kind: sorted(s.id for s in store.list(kind)) for kind in kinds}
    assert inference.resume_round(kept) is None
    page = inference.tsnpe_panel
    assert page.said_on_row(kept) == said, page.said_on_row(kept)
    (offer, parts), = page._kept_rows
    assert offer.kept == kept and parts["why"].text() == said, parts["why"].text()
    assert parts["why"].isVisibleTo(page.kept_block) and not parts["resume"].isVisibleTo(page.kept_block)
    assert asked == [] and inference.current_step() == "narrowing"
    assert inference.session.draft is None, "something was applied"
    assert {kind: sorted(s.id for s in store.list(kind)) for kind in kinds} == records, "the store changed"


def test_a_kept_round_whose_name_was_taken_asks_for_a_name(store, tmp_path, monkeypatch):
    """The same round started again from zero meanwhile takes the kept round's name for its posterior: the Resume asks
    for another, "Name this narrowing round" with why; "Cancel" starts nothing; a name typed is handed to the round as
    its name, and the Resume goes on."""
    from core.gui.load_chain import LoadChain
    from core.gui.screens.inference_screen import InferenceScreen
    from tests._dialogs import answer_in_turn, forget_asked
    from tests._fixtures import _nad_cfg, _posterior_artifact
    held, kept, _observed, _window, inference = _a_kept_round(store, tmp_path, monkeypatch)
    _posterior_artifact(store, _nad_cfg(), name="retrain_round1", parents={"prior": held.prior})
    chains, resumed = [], []
    monkeypatch.setattr(InferenceScreen, "load_chain",
                        lambda self, *args, **kwargs: chains.append((args, kwargs)) or LoadChain(self))
    monkeypatch.setattr(inference.tsnpe_panel, "resume", lambda record, name=None: resumed.append((record.id, name)))
    forget_asked()
    assert inference.resume_round(kept) is None and chains == []
    asked, = all_asked()
    assert (asked.title, asked.sentence) == (
        "Name this narrowing round", "Its name, retrain_round1, has been taken by another posterior since it was kept. "
        "The posterior it makes needs another.")
    answer_in_turn(monkeypatch, ("Resume", "retrain_round1b"))
    loads = inference.resume_round(kept)
    assert loads is not None and len(chains) == 1
    loads.finished.emit()
    assert resumed == [(kept, "retrain_round1b")]


def test_a_rounds_resume_goes_through_the_narrowing_round_alone(store, tmp_path, monkeypatch):
    """A kept round's Resume starts the narrowing round on the records it put in use, handing it the kept round named
    and the policy for a taken name, the figures' sink asked for with the dispatch, and nothing the round compares with
    its record; the training stage is never started for it, its loads aside. A kept round handed to a training's
    Resume goes the round's way."""
    from core import orchestrator
    from core.artifacts import ArtifactStore
    from core.gui.run.controller import controller
    from core.gui.screens.inference_screen import InferenceScreen
    from tests._runs import StandIn, turn_until
    from tests.test_shell import _the_loads
    held, kept, observed, _window, inference = _a_kept_round(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: SimpleNamespace(
        kind="observation", id=ref, name="cell_b", manifest=None))
    page, dispatched = inference.tsnpe_panel, []
    real = page.dispatch
    monkeypatch.setattr(page, "dispatch", lambda fn, *args, **kwargs: (
        dispatched.append((fn, kwargs)), real(fn, *args, **kwargs))[1])
    app = qt_app()
    rounds = StandIn(word="Narrowing round")
    rounds.release(SimpleNamespace(kind="posterior", id="20261008T150000", name="retrain_round1", manifest=None))
    monkeypatch.setattr(orchestrator, "tsnpe_round", rounds)
    loads = inference.resume_round(kept)
    assert loads is not None
    turn_until(app, lambda: not loads.is_going() and rounds.started.is_set() and not controller().is_live(), 10.0)
    (args, kwargs), = rounds.calls
    session = inference.session
    assert (args[0], args[2]) == (session.cfg, session.inf_prior), "the round was not handed what was put in use"
    assert (args[1].id, args[3].id) == (held.posterior, observed), (args[1], args[3])
    assert set(kwargs) == {"resume_fit", "if_name_taken"}, kwargs
    assert (kwargs["resume_fit"], kwargs["if_name_taken"]) == (kept, "unnamed")
    handed = [given for fn, given in dispatched if fn is rounds]
    assert len(handed) == 1 and handed[0]["provide_fig_sink"] is True, handed
    assert all(call_args[3] is False for call_args, _kwargs in posterior_load.calls), "a Resume trained a posterior"
    assert page._resumed_row is None, "the row of a Resume whose run has ended is still held"
    # Its name taken by another posterior since, with records held: the name is asked first, then what is held is let
    # go, and the name typed is handed to the round, with the kept round named, the policy and nothing else.
    from tests._dialogs import answer_in_turn, forget_asked
    from tests._fixtures import _nad_cfg, _posterior_artifact
    _posterior_artifact(store, _nad_cfg(), name="retrain_round1", parents={"prior": held.prior})
    prior_load.release(SimpleNamespace(kind="prior", id=held.prior, name="retrain_prior",
                                       manifest=store.get("prior", held.prior)))
    posterior_load.release(SimpleNamespace(kind="posterior", id=held.posterior, name="zz_trained",
                                           manifest=store.get("posterior", held.posterior),
                                           posterior=SimpleNamespace(truncation=None)))
    rounds.release(SimpleNamespace(kind="posterior", id="20261008T150001", name="retrain_round1b", manifest=None))
    answer_in_turn(monkeypatch, ("Resume", "retrain_round1b"), ("Resume and start a new session", None))
    forget_asked()
    loads = inference.resume_round(kept)
    assert [one.title for one in all_asked()] == ["Name this narrowing round", "Resume this narrowing round?"], (
        all_asked())
    assert loads is not None
    turn_until(app, lambda: not loads.is_going() and len(rounds.calls) == 2 and not controller().is_live(), 10.0)
    _args, kwargs = rounds.calls[-1]
    assert set(kwargs) == {"resume_fit", "if_name_taken", "name"}, kwargs
    assert (kwargs["resume_fit"], kwargs["if_name_taken"], kwargs["name"]) == (kept, "unnamed", "retrain_round1b")
    handed = [given for fn, given in dispatched if fn is rounds]
    assert len(handed) == 2 and handed[-1]["provide_fig_sink"] is True, handed
    trained = len(posterior_load.calls)
    routed = []
    monkeypatch.setattr(InferenceScreen, "resume_round", lambda self, ident: routed.append(ident))
    inference.resume_kept(kept)
    assert routed == [kept] and len(posterior_load.calls) == trained, "a kept round went the way of a training"


def test_a_resume_the_round_refuses_is_said_on_its_row_once_its_run_has_ended(store, tmp_path, monkeypatch):
    """A kept round's Resume that the round refuses before anything is spent, for that kept round: its run ends, and
    the refusal, which comes after the end, is said on the row that was pressed alone, beside its "Delete", with no
    box and nothing at the head; the page holds that row no longer."""
    from core import orchestrator
    from core.artifacts import ArtifactStore
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from tests._dialogs import forget_asked
    from tests._runs import StandIn, turn_until
    from tests.test_shell import _the_loads
    held, kept, _observed, _window, inference = _a_kept_round(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: SimpleNamespace(
        kind="observation", id=ref, name="cell_b", manifest=None))
    said = "The kept training is being trained by another process."
    rounds = StandIn(word="Narrowing round")
    rounds.fail(Refusal(said, field="resume_fit"))
    monkeypatch.setattr(orchestrator, "tsnpe_round", rounds)
    app = qt_app()
    forget_asked()
    loads = inference.resume_round(kept)
    turn_until(app, lambda: not loads.is_going() and rounds.started.is_set() and not controller().is_live(), 10.0)
    page = inference.tsnpe_panel
    turn_until(app, lambda: page.said_on_row(kept) != "", 5.0)
    (_offer, parts), = page._kept_rows
    assert parts["why"].text() == said and not parts["resume"].isVisibleTo(page.kept_block)
    assert parts["delete"].isVisibleTo(page.kept_block)
    assert all_asked() == [] and page._head_fact is None, (all_asked(), page._head_fact)
    assert page._resumed_row is None


def test_resume_loads_the_parent_the_prior_and_the_observation_by_their_ids_first(store, tmp_path, monkeypatch):
    """A kept round's Resume puts in use, by a chain of loads, its model and options, its bounds file and, by the ids
    its record names, its prior, the posterior it narrows and its observation, the prior on the configuration its
    record rebuilds; and only then starts the round."""
    from core.gui.load_chain import LoadChain
    from core.gui.screens.inference_screen import InferenceScreen
    held, kept, observed, _window, inference = _a_kept_round(store, tmp_path, monkeypatch)
    chains, resumed = [], []
    monkeypatch.setattr(InferenceScreen, "load_chain",
                        lambda self, *args, **kwargs: chains.append((args, kwargs)) or LoadChain(self))
    monkeypatch.setattr(inference.tsnpe_panel, "resume", lambda record, name=None: resumed.append(record.id))
    loads = inference.resume_round(kept)
    (args, kwargs), = chains
    assert (args[0], args[2], args[3]) == ("NADROWSKI", "master.txt", held.prior)
    assert (kwargs["posterior"], kwargs["observation"], kwargs["where"]) == (held.posterior, observed, "narrowing")
    assert kwargs["candidate"].model == "NADROWSKI" and resumed == []
    loads.finished.emit()
    assert resumed == [kept]


def test_resume_asks_before_it_lets_go_of_what_is_held(store, tmp_path, monkeypatch):
    """With a record held in the session, a kept round's Resume asks first, naming what it lets go, "Keep this session"
    preselected: kept, nothing starts; the other answer goes on."""
    from core.gui.load_chain import LoadChain
    from core.gui.screens.inference_screen import InferenceScreen
    from tests._dialogs import forget_asked
    _held, kept, _observed, _window, inference = _a_kept_round(store, tmp_path, monkeypatch)
    inference.session.inf_prior = SimpleNamespace(kind="prior", id="p", name="held_prior", manifest=None)
    chains = []
    monkeypatch.setattr(InferenceScreen, "load_chain",
                        lambda self, *args, **kwargs: chains.append(args) or LoadChain(self))
    forget_asked()
    assert inference.resume_round(kept) is None and chains == []
    asked, = all_asked()
    assert (asked.title, asked.sentence, asked.answers, asked.default) == (
        "Resume this narrowing round?", "This lets go of the prior held_prior. Nothing is deleted: each stays in "
        "Records.", ("Resume and start a new session", "Keep this session"), "Keep this session")
    choose(monkeypatch, other=True)
    assert inference.resume_round(kept) is not None and len(chains) == 1


# The last test of the file: a run whose end is held up stays live, and no run after it in this process could start.
def test_an_error_whose_message_cannot_be_had_still_ends_its_run(tmp_path):
    """A training that fails with an error whose message cannot be had -- which the engine's rule of the graphics
    card's memory cannot read either -- still ends, failed, and its page says that the error gave no message."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_simulation(app, stand_in, text, held, _set(tmp_path, 236), 236)
    stand_in.fail(_Unsaid())
    _ended(app, held)
    assert (held.status.outcome, view.failure.isVisibleTo(view), view.failure_message.text()) == (
        "failed", True, retry.NO_ERROR_MESSAGE), "the run's end was held up, or its page does not say its failure"
