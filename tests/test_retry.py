"""A run's failure, as a state of the run's page and never a box: what failed and when, what was kept and what was
lost, the error's message, and its kind and traceback when asked for; the window's try after the graphics card ran
out of memory, its pause, and when only reopening PRISM can help; and "Continue" and "Resume the training" on the page
of a failed or stopped training on sets of recordings.

A live run here is the stand-in run of tests/_runs.py, started through a real panel's own dispatch and failing with
the error a test hands it, the graphics card's lack of memory as an error chain the engine reads as one, and the
card's own errors, under the simulator's error as the simulation raises them; the window's clock is moved by hand, and
a pause runs out when the test moves the clock past it and looks (``tick``), never by a real wait.
"""
import gc
import weakref
from datetime import datetime
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from core.gui.fields import fix_sentence
from core.gui.run import retry
from core.gui.run.model import RunSpec
from core.refusals import Refusal
from tests._fixtures import all_asked, build_fit_record, build_run_host, choose, out_of_memory, qt_app
from tests import _runs
from tests._runs import (Clock, RunText, StandIn, at as _at,
                         controller_on as _controller_on, ended as _ended, note as _note,
                         say as _say, set_spec as _training, start_run, turn_until)

# the graphics card's own words for a failure that is no lack of memory, two lines of them; and the words the
# simulator's error gives before the card's
_ILLEGAL = ("CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be asynchronously reported "
            "at some other API call, so the stacktrace below might be incorrect.")
_SOLVER = ("NadrowskiSDE euler_compiled failed after 4500 steps (batch=2048, segs=1, device=cuda:0, "
           "dtype=torch.float32)")


def _to_the_sets(app, stand_in, text, passes=2) -> None:
    """A training on sets of recordings brought to its pass ``passes``, each saved: its lines heard, also when an
    earlier run of the test said them."""
    _say(app, stand_in, text, _runs.SETS_START, *_runs.set_passes(passes))


def _failure(view) -> str:
    """The failure's block as its page says it, beside its marker, under the page's sentence that says the run
    failed."""
    return view.failure_row.sentence.plain_text()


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


def _waiting(app, held) -> None:
    """Turn the event loop until the run waits to be tried again."""
    turn_until(app, lambda: held.status.state == "retrying")


def _tried(app, held, stand_in, calls) -> None:
    """Turn the event loop until the stand-in run has been called ``calls`` times and that try is running."""
    turn_until(app, lambda: len(stand_in.calls) == calls and held.status.state == "running")


# the opening of a page that only reopening PRISM can help: after tries that did not help, and after a failure of the
# graphics card that is no lack of memory, filled with the error's message's first line
_REOPEN = "Trying again here did not help: this copy of PRISM still holds the graphics card's memory."
_DEVICE = "The graphics card failed in a way only reopening PRISM can clear: {}."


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
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_sets(app, stand_in, text)
    clock.advance(600)                                  # 03:12
    stand_in.fail(OSError(28, "No space left on device"))
    _ended(app, held)
    assert (all_asked(), view.mode, held.status.outcome, view.failure.isVisibleTo(view),
            view.failure_row.marker.kind) == ([], "ended", "failed", True, "err"), (
        "the failure was told in a box, or its page does not say it")
    said = ("in training, pass 3: [Errno 28] No space left on device. Kept: nothing yet. Lost: the pass in progress, "
            "about 78 seconds of work. The posterior is not made.")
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


# ── the tries ──


def test_a_run_waiting_to_be_tried_again_keeps_the_computer_awake_and_shutting_down_anyway_ends_its_tries(
        tmp_path, windows_asked):
    """A run that waits to be tried again is live: the computer is kept awake, asked once as the run starts and let
    sleep only at its end, and the reason against ending the session stays registered through its pause, each asked
    from the window's thread: a training on sets of recordings, which is tried once more. Windows' question meanwhile is answered that PRISM blocks the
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
    text, stand_in = RunText(held), StandIn()
    simulating = ("Training retrain_3 is running. Shutting down stops it. Kept. The training to pass 2. Resume trains on "
                  "from there. Lost. The pass in progress, about 78 seconds of work. The posterior is not made.")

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
    _to_the_sets(app, stand_in, text)
    stand_in.fail(out_of_memory())
    _waiting(app, held)
    standing("the pause")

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
            datetime.fromisoformat(record["ended"])) == (False, "failed", 1, "failed", "Windows shut down", clock()), (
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
    _to_the_sets(app, stand_in, text)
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
    _to_the_sets(app, stand_in, text)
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


_REPORTED_AT_ONCE = {
    "a full disk": (lambda: OSError(28, "No space left on device"), "[Errno 28] No space left on device", False),
    "a programming error": (lambda: TypeError("unsupported operand type(s) for +: 'int' and 'NoneType'"),
                            "unsupported operand type(s) for +: 'int' and 'NoneType'", False),
    "a refusal after the spend": (lambda: Refusal("The read-back of the posterior was refused.", field="name"),
                                  f"The read-back of the posterior was refused. {fix_sentence('name')}", True),
    "the card's memory, in a check": (out_of_memory, "the simulation of batch 237 failed", False),
}


@pytest.mark.parametrize("failure", list(_REPORTED_AT_ONCE))
def test_any_other_failure_is_reported_at_once(failure, tmp_path, store):
    """A failure that the graphics card's lack of memory did not cause fails the same way again, so the window says
    it at once: no pause and no try, the run ended failed, its page saying what failed, and offering neither Continue
    nor Resume for a training on sets of recordings that kept nothing; a refusal made once something was spent is
    quoted with where to fix it, as the window says a refusal. The error's message stands beneath only where it adds
    to what the failure's block says: a refusal's place to fix it does, a message the block quotes whole does not. A
    run that is no training is not tried again, whatever its failure."""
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
        _to_the_sets(app, stand_in, text)
        build_fit_record(store, passes=2)     # the record a saved pass makes: something was spent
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
        assert (view.continue_button.isVisibleTo(view), view.resume_button.isVisibleTo(view)) == (False, False)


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
    that failed in a training it kept is never tried again, and offers "Resume the training" on its page, not
    "Continue": pressed, it starts the round's own call again with that training named and no seed, the seeds being its
    record's."""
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
            len(rounded.calls)) == ("failed", True, False, 1), "a narrowing round of an average was tried again"
    view.resume_button.click()
    turn_until(app, lambda: len(rounded.calls) == 2)
    assert rounded.calls[1] == ((), {"seed": None, "resume_fit": kept}), rounded.calls[1]
    rounded.release()
    _ended(app, held)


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


def test_when_only_reopening_can_help_a_set_trainings_page_says_so(tmp_path, store):
    """When trying again in this copy of PRISM cannot help a training on sets of recordings, its page says so, the run
    ended failed with no more tries and nothing to press: after its one try, out of memory again; and at once after a
    failure in which the graphics card failed in a way that is no lack of memory, whose history says the card failed.
    The page names the cause and how the training goes on once PRISM is open again. Neither "Continue" nor "Resume
    the training" is offered on the page: either would run in this copy of PRISM."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view

    def reopened():
        return (held.status.state, held.status.outcome, held.status.reopen, all_asked(),
                view.continue_button.isVisibleTo(view), view.resume_button.isVisibleTo(view),
                view.stop_trying_button.isVisibleTo(view)) == ("ended", "failed", True, [], False, False, False)

    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    _to_the_sets(app, stand_in, text)
    stand_in.fail(out_of_memory())
    _waiting(app, held)
    clock.advance(60)
    held.tick()
    _tried(app, held, stand_in, 2)
    stand_in.fail(out_of_memory())
    _ended(app, held)
    assert (reopened(), _failure(view)) == (
        True, f"{_REOPEN} Close PRISM and open it again, then start the same training."), (_failure(view), held.status)

    device = StandIn()
    device.kept_fit = _note(build_fit_record(store, passes=2), 2)
    start_run(host, device, spec=_training())
    _to_the_sets(app, device, text)
    device.fail(_device_failure(in_the_simulation=False))
    _ended(app, held)
    assert (len(device.calls), reopened(), _failure(view), _said_alone(view)) == (
        1, True, f"{_DEVICE.format(_ILLEGAL.splitlines()[0])} Close PRISM and open it again; the Training step will "
                 f"offer to resume the training kept up to pass 2.", ""), _failure(view)
    assert history.read(tmp_path / "runs" / f"{held.status.run}.json")["failure"]["kind"] == "device", (
        "the history does not say the graphics card failed")


def test_when_only_reopening_can_help_a_narrowing_rounds_page_names_its_own_step(tmp_path, store):
    """A narrowing round on sets of recordings that only reopening PRISM can help, its graphics card failed in a way
    that is no lack of memory, names how it goes on once PRISM is open again on its own step, the Narrowing round step,
    which lists the kept rounds: its kept training resumed there, the round's average continued there after its last
    finished training, or with nothing kept the same narrowing round started again; never the Training step."""
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    opening = f"{_DEVICE.format(_ILLEGAL.splitlines()[0])} Close PRISM and open it again"
    cases = ((_note(build_fit_record(store, passes=2), 2), 1, [_runs.SETS_START, *_runs.set_passes(2)],
              f"{opening}; the Narrowing round step will offer to resume the training kept up to pass 2."),
             (None, 3, _member_lines(3, done=1, passes=0),
              f"{opening}; the Narrowing round step will offer to continue the average after its last training."),
             (None, 1, [_runs.SETS_START], f"{opening}, then start the same narrowing round."))
    for kept, trainings, lines, said in cases:
        stand_in = StandIn(word="Narrowing round")
        stand_in.kept_fit = kept
        start_run(host, stand_in, spec=_training("Narrowing round", members=trainings))
        _say(app, stand_in, text, *lines)
        stand_in.fail(_device_failure(in_the_simulation=False))
        _ended(app, held)
        assert (held.status.outcome, held.status.reopen, _failure(view)) == ("failed", True, said), (
            _failure(view), held.status)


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
    _to_the_sets(app, unwritten, text)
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


def test_a_failed_runs_history_keeps_its_failure_once_its_end_is_seen_or_set_aside(tmp_path, store):
    """Once a run has ended, every later write of its history reads the file back and changes only what that write
    is for. A failed training's history keeps its failure -- its kind, its message, whether only reopening PRISM
    helps -- and each try's failure, once its end is seen, its page keeping its failure and the command it names;
    and the past view drawn from that history names the cause: so for a training on sets of recordings out of memory
    after the try that did not help, and for one that failed with an error of its own. The same once a run that started
    while the failure waited to be seen sets it aside. A history spoiled after the run's end is written whole
    again, from what its end wrote, once its end is seen."""
    from core.gui.run import history
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text, view = RunText(held), host.run_view
    kept = build_fit_record(store, passes=2)
    own = "unsupported operand type(s) for +: 'int' and 'NoneType'"

    def out_of_memory_in_the_fit():
        stand_in = StandIn()
        stand_in.kept_fit = _note(kept, 2)
        start_run(host, stand_in, spec=_training())
        _to_the_sets(app, stand_in, text)
        stand_in.fail(out_of_memory("pass 3"))
        stand_in.kept_fit = None                        # its one try, which keeps nothing more
        _waiting(app, held)
        clock.advance(60)
        held.tick()
        _tried(app, held, stand_in, 2)
        stand_in.fail(out_of_memory("pass 3"))
        _ended(app, held)

    def an_error_of_its_own():
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training())
        _to_the_sets(app, stand_in, text, 1)
        stand_in.fail(TypeError(own))
        _ended(app, held)

    def ended():
        """The run that ended: its id, its history file, what that file says, and what its page says."""
        run = held.status.run
        path = tmp_path / "runs" / f"{run}.json"
        return run, path, history.read(path), (_failure(view), _said_alone(view), view.failure.isVisibleTo(view))

    for fail, cause, failure, passes in ((out_of_memory_in_the_fit, "the graphics card ran out of memory",
                                          {"type": "RuntimeError", "message": "pass 3 failed",
                                           "kind": "out of memory", "reopen": True}, 2),
                                         (an_error_of_its_own, own,
                                          {"type": "TypeError", "message": own, "kind": "other", "reopen": False}, 1)):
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
        assert f"after pass {passes}: {cause}." in past.sentence.text(), past.sentence.text()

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


def test_a_runs_call_is_kept_only_while_its_page_offers_to_continue_or_resume_it(tmp_path, store):
    """A run's own call -- the configuration, the prior and the tensors its arguments hold -- is let go at its end,
    but for a training whose page offers to resume it: that call is kept until the page starts its next run, or goes.
    A finished training, a training whose failure only reopening can help, and a run of another kind let go of it at
    their end. Trainings on sets of recordings."""
    from PySide6.QtCore import QCoreApplication, QEvent
    app = qt_app()
    clock = Clock(_at(3, 3, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    text = RunText(held)

    class Payload:
        """What a run's arguments hold, for the test to see when it is let go."""

    def ended(spec, end, on=host, offers=False):
        payload = Payload()
        kept = weakref.ref(payload)
        stand_in = StandIn(word=spec.word)
        if offers:                                      # it kept a training, which its page offers to resume
            stand_in.kept_fit = _note(build_fit_record(store, passes=2), 2)
        start_run(on, stand_in, spec=spec, payload=payload)
        del payload
        if spec.word == "Training":
            _to_the_sets(app, stand_in, text)
        end(stand_in)
        _ended(app, held)
        stand_in.calls.clear()                          # the stand-in's own record of what it was handed
        gc.collect()
        return kept

    def tries_to_the_end(stand_in):
        stand_in.fail(out_of_memory())
        _waiting(app, held)
        clock.advance(60)
        held.tick()
        _tried(app, held, stand_in, 2)
        stand_in.fail(out_of_memory())

    offered = ended(_training(), lambda stand_in: stand_in.fail(OSError(28, "No space left on device")), offers=True)
    assert offered() is not None, "the call of a run its page offers to resume was let go"
    gone = build_run_host()
    left = ended(_training(), lambda stand_in: stand_in.fail(OSError(28, "No space left on device")), gone,
                 offers=True)
    assert left() is not None, "the call of a run its page offers to resume was let go"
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
        _to_the_sets(app, stand_in, text)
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
            "Close PRISM?", "Training retrain_3 is waiting to try again.",
            "The graphics card ran out of memory in training, pass 3. Trying again in 1 minute: its one try. Kept: "
            "nothing yet.",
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


def _offered(histories=(), kept=(), *, root=_ROOT, set_rows=()):
    """The offers of ``histories``, ``kept`` and the kept trainings on sets of recordings ``set_rows``, the prior, the
    parent posterior and the observation of a kept round named as Records would."""
    from core.gui import continuing
    names = {("prior", "20261002T101500"): "the prior retrain_prior",
             ("posterior", "20261002T120000"): "the posterior retrain_posterior",
             ("observation", "20261002T130000"): "the observation cell_b"}
    return continuing.offers(histories, kept, records_root=root,
                             prior_label=lambda ident: names.get(("prior", ident)),
                             label=lambda kind, ident: names.get((kind, ident)), set_rows=set_rows)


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
    found = _offered(histories, kept)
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


def test_home_and_the_steps_take_the_newest_offer_each_can_say():
    """Home names the newest offer that can be taken, passing over a kept training of today's design, which offers no
    Resume, and a narrowing round of today's design stopped with its set unfinished, which offers nothing; the Training
    step's state says the newest kept training on sets of recordings to resume."""
    from core.gui import continuing
    from tests._fixtures import averaging_block
    stopped = _round_history("20261005T120000-narrowing-round", 5, "stopped")
    member = _kept("20261004T090000", saved="2026-10-04T10:00:00+00:00", config={"averaging": averaging_block(2, 3)})
    found = _offered([stopped], [_kept("20261003T130500", saved="2026-10-03T10:00:00+00:00")], set_rows=[member])
    assert [(offer.kind, offer.step, offer.button) for offer in found] == [("resume", "training", "Resume"),
                                                                           ("resume", "training", "")], found
    assert (continuing.for_home(found).kept, continuing.for_the_steps(found).kept) == ("20261004T090000",) * 2
    assert found[0].sets and found[0].headline == "Training 2 of 3 of 'tier1_avg', stopped unexpectedly after pass 41"


class _Unsaid(RuntimeError):
    """An error whose message cannot be had: asked for its words, it raises."""

    def __str__(self):
        raise ValueError("this error's message cannot be had")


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
    _to_the_sets(app, stand_in, text)
    stand_in.fail(_Unsaid())
    _ended(app, held)
    assert (held.status.outcome, view.failure.isVisibleTo(view), view.failure_message.text()) == (
        "failed", True, retry.NO_ERROR_MESSAGE), "the run's end was held up, or its page does not say its failure"
