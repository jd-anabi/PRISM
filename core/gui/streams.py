"""Route worker-thread stdout/stderr + warnings + the ``core`` logger's records to Qt signals, so the
CLI-first pipeline's tqdm bars, print() diagnostics, warnings and log records render in the GUI's
progress/log widgets instead of a console.

Three layers:
  * core.gui.vt.StreamRouter turns each write() chunk into structured events (a progress row upsert,
    a row retirement, or a completed log line). It is Qt-free and does no I/O.
  * _PumpLogHandler feeds the ``core`` logger's records to the same sink at the record's OWN level:
    a print is what a library says, a record is what the pipeline says.
  * _Pump coalesces those events on a daemon thread and emits them to Qt at PUMP_HZ.

Every finished line the pump receives can also go, as it arrives and on the thread that wrote it, to a line sink
handed to redirect_streams: the run's dated text file (core/gui/run/textfile.py).

The pump is load-bearing, not a nicety. tqdm's own `mininterval` does NOT bound the redraw rate here:
set_description() (tqdm/std.py:1382) and reset() (:1360) both call refresh() -> display() with no time
gate at all, and core/SBI/Priors/{bp,hopf,nadrowski}_prior.py call both on EVERY sweep iteration. Left
unthrottled, that floods the GUI's event queue with cross-thread queued signals.
"""
import logging
import sys
import threading
import time
import traceback
import warnings
from contextlib import contextmanager

import tqdm.std

from core import logging_root, runs  # runs also sets the ``core`` logger to INFO at import

from .vt import StreamRouter

# tqdm's monitor thread stays off: no bar made after this line starts one. The monitor wakes every ten seconds
# and takes tqdm's write lock, which a stop raised inside a redraw leaves held (see reset_tqdm_lock); a monitor
# that woke before the reset waits on the old lock for good, and tqdm's handler at the interpreter's exit joins
# it, so the process never ends. Set here, in the module whose writes raise inside a redraw, because it is
# imported before any bar is made: by the run's controller and its worker, before any run starts in the window,
# and while the suite collects, before any test runs. The monitor repaints a bar gone quiet, and lowers that bar's
# miniters, the iterations between two redraws, which tqdm raises while a bar runs fast, to 1; with it off, a bar
# that slows sharply redraws, and so writes and takes a stop raised in its writes, only at its next miniters mark.
# Nothing PRISM computes depends on it, and the run's progress readers (core/progress.py) do not read tqdm's frames.
tqdm.std.tqdm.monitor_interval = 0

PUMP_HZ = 15.0
_TICK = 1.0 / PUMP_HZ

# redirect_streams swaps sys.stdout/stderr PROCESS-WIDE. The run controller lets one run go at a time, and
# every step dispatches onto the same QThreadPool -- two concurrent redirects would nest, and the
# inner one's restore would leave sys.stdout pointing at the outer worker's dead stream forever.
# Second and later redirects decline and let their output go to the real console.
_REDIRECT = threading.Lock()

# Said, at warning, by a run whose redirect is declined because another run owns the process's streams.
DECLINED_TEXT = "Another task already owns the console; this run's output is not captured."


class WorkerCancelled(BaseException):
    """Unwinds a cooperatively-cancelled worker run.

    Derived from BaseException, NOT Exception, ON PURPOSE: the pipeline is full of `except Exception`
    (in sbi, in the engine's own loops, in Worker.run itself) and a cancel must sail straight
    through all of them to reach Worker.run, which catches it by name. Verified: a BaseException
    subclass is not caught by `except Exception`.
    """


class CancelToken:
    """The cancel flag for one run, shared by the run's stdout and stderr streams.

    `requested` is set from the GUI thread (the run page's stop button, or the window's close); `fired` is the
    LATCH -- once the raise has happened once, later writes pass through normally. The latch matters because
    tqdm's __iter__ does `finally: self.close()`, which re-enters write() DURING the unwind; raising again there
    would replace the clean traceback with a chained one and abort the teardown writes that carry a leave=True
    bar's final frame into the log. One raise, then quiet.

    The raise is restricted to the OWNER (worker) thread. The redirect is process-wide, so a write from any
    other thread reaches check() too: a print on the window's own thread, say. tqdm's monitor thread, which
    force-refreshed a bar gone quiet from a thread of its own, was one such writer; it is now off (the top of
    this module says why), and the guard stays for every other. Without it, such a write would consume the
    latch, raise WorkerCancelled where nobody catches it, and leave the worker thread to sail past a fired
    latch -- silently losing the cancel for the whole run.

    A stop asked for can be WITHDRAWN until it is taken (``withdraw``). The lock makes the two one decision:
    ``check`` reads ``requested`` again under it before it fires, so a withdraw that came between its first,
    lock-free reading and its firing wins, and a withdraw that comes after the firing is refused.
    """

    def __init__(self):
        self.requested = threading.Event()
        self.fired = False
        self._owner: int | None = None
        self._lock = threading.Lock()

    def arm(self) -> None:
        """Bind the token to the calling thread as the only one allowed to raise. Called from
        redirect_streams, which runs on the worker thread."""
        self._owner = threading.get_ident()

    def check(self) -> None:
        if not self.requested.is_set() or self.fired:
            return
        if self._owner is not None and threading.get_ident() != self._owner:
            return                            # a non-worker writer (the window's thread) -- do not consume
        with self._lock:
            if not self.requested.is_set():   # withdrawn since the reading above: the run goes on
                return
            self.fired = True
        raise WorkerCancelled()

    def withdraw(self) -> bool:
        """Withdraw the stop asked for, on the window's thread: True when it had not been taken, and the run goes
        on; False when the run has already begun to stop."""
        with self._lock:
            if self.fired:
                return False
            self.requested.clear()
            return True


def reset_tqdm_lock() -> None:
    """Recover tqdm's global write lock after a cancel unwound through a bar's redraw.

    tqdm's refresh() (tqdm/std.py:1346-1349) does a MANUAL acquire/display/release, not a `with`:
        self._lock.acquire(); self.display(); self._lock.release()
    Our cancel raises from inside display()'s write(), so the release is skipped and the lock leaks --
    after which the NEXT tqdm.__new__ (which acquires that lock) deadlocks. We can't release a lock we
    may not own, so we ABANDON it: drop the class-level sub-locks and install a fresh write lock. Safe
    because only one run happens at a time (the app-wide guard) and this runs after the run unwound, so
    no bar is live. Verified to clear the deadlock.

    A thread already waiting on the abandoned lock is never released: the fresh lock is not the one it
    waits on. That is why tqdm's monitor thread must stay off (the top of this module turns it off): it
    takes this lock each time it wakes, a monitor that woke between the raise and this reset would wait
    for good, and tqdm's handler at the interpreter's exit joins it, so the process would never end.
    """
    try:
        from tqdm import tqdm
        from tqdm.std import TRLock, TqdmDefaultWriteLock
        TqdmDefaultWriteLock.mp_lock = None
        TqdmDefaultWriteLock.th_lock = TRLock()
        tqdm.set_lock(TqdmDefaultWriteLock())
    except Exception:                     # noqa: BLE001 -- best-effort recovery, never mask the cancel
        pass


class _Pump:
    """Collect router events; emit them to Qt at PUMP_HZ from a daemon thread.

    Progress rows are last-wins (a dict): intermediate frames within a tick are dropped, not queued --
    progress is idempotent state, not a log. Log lines are order-preserving and never dropped.

    ``line_sink(text, level)``, when given, receives every finished line as it arrives, on the thread that
    wrote it and still under the pump's lock, so it gets the lines in the order the pump keeps them. It
    must never raise, print, log or take a requested stop: it is reached while the engine writes inside a
    save that must not be interrupted, and a line it printed or logged would come back into this sink,
    under this lock. It returns None, or once a sentence of the window's own saying it can write no more,
    which the pump queues at warning. Once the pump has stopped on a dead signal (the window is gone), it
    keeps no line for the window; the line sink still gets every one, until ``stop``, which lets go of it.
    """

    def __init__(self, signals, line_sink=None):
        self._signals = signals
        self._line_sink = line_sink
        self._lock = threading.Lock()
        self._rows: dict[tuple, object] = {}
        self._logs: list[tuple[str, str]] = []
        self._dirty = False
        self._dead = False                    # stopped on a dead signal: nothing is kept for the window
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gui-progress-pump", daemon=True)
        self._thread.start()

    def sink(self, kind, payload):
        """Called synchronously on the WRITER thread. Does no Qt work and never blocks on Qt."""
        with self._lock:
            if kind == "row":
                self._rows[payload.key] = payload
            elif kind == "retire":
                self._rows.pop(payload, None)
            elif kind == "log":
                if not self._dead:
                    self._logs.append(payload)
                if self._line_sink is not None:
                    said = self._line_sink(*payload)
                    if said is not None and not self._dead:
                        self._logs.append((said, "warning"))
            self._dirty = True

    def _take(self):
        with self._lock:
            if not self._dirty:
                return None, None
            self._dirty = False
            rows = tuple(sorted(self._rows.values(), key=lambda s: (s.key[0], s.row)))
            logs, self._logs = self._logs, []
            return rows, logs

    def _publish(self):
        rows, logs = self._take()
        if rows is None:
            return
        # Emitted OUTSIDE the lock. redirect_streams is process-wide, so a GUI-thread print() also
        # lands in write(); emitting under the lock would let Qt pick a DirectConnection and run
        # widget code while we hold it.
        try:
            if logs:
                self._signals.log_batch.emit(logs)
            self._signals.rows.emit(rows)
        except RuntimeError:
            # "Signal source has been deleted" -- the window was closed while this run was still going,
            # so the QApplication (and our WorkerSignals) are gone. There is nobody left to tell, and no
            # line is kept for anybody from now on: it would pile up unread for the rest of the run.
            with self._lock:
                self._dead = True
            self._stop.set()

    def _loop(self):
        while True:
            stopping = self._stop.wait(_TICK)
            self._publish()
            if stopping:
                return

    def stop(self):
        """Publish whatever is left, then shut down, and let go of the line sink.

        The final publish runs ON THE PUMP THREAD (we set the flag and join) rather than inline on the
        caller's thread. That matters: if the caller is the GUI thread, Qt resolves a same-thread emit
        as a DirectConnection and its slots run IMMEDIATELY -- ahead of every tick still sitting in the
        event queue -- which silently scrambles the log into teardown-first order.

        The line sink goes last: redirect_streams settles both routers before it stops the pump, so every
        line of the run has reached the sink by then. A line written to the run's streams after the run (a
        handler a library made during it, a bar the collector closes later) is not the run's, and does not
        reach its text file after the outcome.
        """
        self._stop.set()
        self._thread.join(timeout=5.0)
        with self._lock:
            self._line_sink = None


class _SignalStream:
    """File-like stdout/stderr replacement. Feeds a StreamRouter; the pump does all the Qt work.

    DO NOT add a `fileno()` or an `encoding` attribute -- tqdm probes for them, and finding them
    re-enables the screen-shape probe (ncols/nrows) and flips `ascii`, which changes the frame format
    core.gui.vt parses. See the invariant note in that module.
    """

    def __init__(self, pump, name: str, level: str = "info", cancel: "CancelToken | None" = None):
        self._pump = pump
        self._level = level
        self._cancel = cancel
        self.router = StreamRouter(name, pump.sink, level=level)
        self._broken = False

    def write(self, text: str):
        if not text:
            return 0
        # The cancel check sits BEFORE the try below: WorkerCancelled is a BaseException, so that
        # `except Exception` would not catch it anyway, but keeping it outside makes the intent explicit
        # -- a cancel is not a "parser broke" degradation. Every print() and every tqdm redraw funnels
        # through here, so this is the pipeline's cancellation checkpoint, reaching even inside sbi's
        # fit loop (it prints an epoch counter every epoch).
        # ...except inside a runs.cancel_deferred() section, where raising would land between two
        # writes that must both happen, OR while this thread is handling an exception
        # (runs.cancel_is_deferred() also reads sys.exc_info()), where raising would REPLACE
        # whatever is unwinding with a false stop. The token is NOT cleared either way:
        # it stays requested and the next write in normal flow raises.
        if self._cancel is not None and not runs.cancel_is_deferred():
            self._cancel.check()
        if self._broken:                      # degraded: dumb line split, but never lose output
            self._pump.sink("log", (text.rstrip(), self._level))
            return len(text)
        try:
            self.router.feed(text)
        except Exception:                     # noqa: BLE001
            # tqdm calls fp.write() from inside a 4-deep loop and does NOT catch (its
            # DisableOnWriteError only swallows OSError(errno=5)/ValueError('closed')), so a raise
            # here would kill a multi-hour run. Degrade instead.
            self._broken = True
            self._pump.sink("log", ("[progress parser disabled after an internal error]", "warning"))
        return len(text)

    def record(self, text: str, level: str) -> None:
        """A library's log record, handed to the run whole at its own level: the window's root sink calls this
        during a run in place of writing the record's text, which would read at this stream's own level. A
        point where a requested stop is taken, as ``write`` is."""
        if self._cancel is not None and not runs.cancel_is_deferred():
            self._cancel.check()
        self._pump.sink("log", (text, level))

    def flush(self):
        pass

    def isatty(self):
        return False


class _PumpLogHandler(logging.Handler):
    """The ``core`` logger's handler for one run: a record lands in the log pane at ITS level.

    BESIDE the two _SignalStreams, not instead of them: the streams keep carrying the library's own
    prints, the progress bars and sbi's epoch counter; a record is the pipeline's own voice. Both
    feed the same pump, so records and prints stay in the order they happened.

    It is the cancel checkpoint too, exactly as _SignalStream.write is -- a run that only logs must
    still stop at its next message, and the token's latch (one raise, then quiet) holds here as
    well. That is why training_checkpoint's ordering rule reads "do not print() or log between steps
    1 and 3". That rule is also a MECHANISM: the commit runs inside runs.cancel_deferred(), a
    deferred-cancel section, and every checkpoint consults it before raising (a stream's write, a
    library's record the stream hands on, and this handler's record), so a record emitted
    between a shard's fsync and the state replace is carried rather than fatal. And a record reached
    while this thread is handling an exception (any ``except``, any ``finally`` or ``__exit__`` an
    exception entered, any generator teardown) is carried the same way, with no section needed --
    see runs.cancel_is_deferred -- so a crash unwinding through a record-emitting ``finally``
    (core/Solvers/sdeint.py's bar teardown, notably) reaches Worker.run as the crash it is rather
    than being replaced by a cancel.

    It hears its own run's records alone: those logged on the thread that set it up, the run's own, the
    records the run's log.txt keeps too. A record logged on another thread while the run is live -- the
    window's own word, a part that could not be opened among them -- is not the run's: it goes to the
    console the run's redirect stands in front of, as the root's sink writes a record between runs; a console
    that cannot take it is reported on that console's own error stream (``handleError``), never on the run's,
    and nothing is raised where it was logged.
    """

    def __init__(self, pump, cancel: "CancelToken | None", console=(None, None)):
        super().__init__()
        self._pump = pump
        self._cancel = cancel
        self._owner = threading.get_ident()          # the run's own thread: redirect_streams runs on it
        self._console = console                      # the output and error streams in force before the run

    def emit(self, record):
        if threading.get_ident() != self._owner:
            try:
                _to_console(record, self._console)
            except Exception:                 # noqa: BLE001 -- logging's contract: emit never raises
                self.handleError(record)
            return
        if self._cancel is not None and not runs.cancel_is_deferred():
            self._cancel.check()
        level = {"WARNING": "warning", "ERROR": "error", "CRITICAL": "error"}.get(record.levelname, "info")
        try:
            self._pump.sink("log", (record.getMessage(), level))
        except Exception:                     # noqa: BLE001 -- logging's contract: emit never raises
            self.handleError(record)

    def handleError(self, record):
        """Report a record this handler could not write on the error stream in force before the run, never on
        the run's own. Logging's own report goes to ``sys.stderr``, which during the run is the run's stream: it
        would land in the run's text from whatever thread failed, and pass a point where a requested stop is
        taken. With no such stream (a start with no console) the report is dropped, as logging drops one when
        the process has no error stream. The record's words are written escaped, so a console that could not
        take them can take the report. Never raises."""
        err = self._console[1]
        if err is None or not logging.raiseExceptions:
            return
        try:
            err.write("--- Logging error ---\n")
            traceback.print_exc(file=err)
            err.write(f"Message: {ascii(record.msg)}\nArguments: {ascii(record.args)}\n")
            err.flush()
        except Exception:                     # noqa: BLE001 -- a report that cannot be written is dropped
            pass


def _to_console(record, console) -> None:
    """Write ``record`` to ``console``, the output and error streams in force before a run's redirect, as the
    root's sink writes a record between runs: at WARNING and above to the error stream, else to the output
    stream. A stream that is None (no console at all) is passed over."""
    out, err = console
    stream = err if record.levelno >= logging.WARNING else out
    if stream is not None:
        stream.write(logging_root.render(record) + "\n")
        stream.flush()


@contextmanager
def redirect_streams(signals, cancel: "CancelToken | None" = None, line_sink=None):
    """Swap sys.stdout/stderr for signal-emitting streams, route warnings.warn to the log, and feed the
    ``core`` logger's records of this run's own thread to the same pane at their own level.

    `cancel`, when given, is shared by both streams AND the logging handler: a set-and-not-yet-fired
    token makes the next write() (i.e. the next print or tqdm redraw) or the next record raise
    WorkerCancelled. Yields the _Pump (or None if another redirect already owns the process's streams)
    so the caller can drain() it before emitting its result. The logger's LEVEL is never touched here:
    core/runs.py set it once at import.

    `line_sink(text, level)`, when given, gets every finished line the pump gets (see _Pump), and the
    line said when the redirect is declined, before it is said. A print on the error stream reads at
    level ``err``: what a library writes there, a bar's last frame among it, is no warning (a library's
    log RECORD reaches the run at its own level, through _SignalStream.record).
    """
    if not _REDIRECT.acquire(blocking=False):
        if line_sink is not None:
            line_sink(DECLINED_TEXT, "warning")
        signals.log.emit(DECLINED_TEXT, "warning")
        yield None
        return

    # Everything from here to the release is inside the try: _Pump() starts a thread, and a failure to
    # do so (thread exhaustion in a torch/BLAS process, or interpreter shutdown) would otherwise leave
    # _REDIRECT held for the rest of the process -- after which EVERY later run takes the decline branch
    # above and silently loses all of its GUI output.
    pump = out = err = handler = None
    old_out, old_err, old_showwarning = sys.stdout, sys.stderr, warnings.showwarning
    if cancel is not None:
        cancel.arm()                          # this runs on the worker thread -> the only one that raises
    try:
        pump = _Pump(signals, line_sink)
        out = _SignalStream(pump, "out", "info", cancel)
        err = _SignalStream(pump, "err", "err", cancel)
        sys.stdout, sys.stderr = out, err
        # The third channel. Installed AFTER the streams and removed FIRST in the finally below, so a
        # record can never reach a pump that has stopped.
        handler = _PumpLogHandler(pump, cancel, (old_out, old_err))
        logging.getLogger("core").addHandler(handler)

        def _showwarning(message, category, filename, lineno, file=None, line=None):
            pump.sink("log", (f"{getattr(category, '__name__', 'Warning')}: {message}", "warning"))

        warnings.showwarning = _showwarning
        yield pump
    finally:
        if handler is not None:
            logging.getLogger("core").removeHandler(handler)
        # Settle both routers (retiring live rows and flushing partial lines) while the streams are
        # still ours, then stop the pump -- so nothing a late/GC'd tqdm writes can reach a dead widget.
        for stream in (out, err):
            if stream is None:
                continue
            try:
                stream.router.close()
            except Exception:                 # noqa: BLE001 -- teardown must not mask a worker error
                pass
        sys.stdout, sys.stderr = old_out, old_err
        warnings.showwarning = old_showwarning
        if pump is not None:
            pump.stop()
        # If the cancel fired, it raised from inside a tqdm redraw and may have leaked tqdm's write
        # lock; recover it here on the worker thread so the NEXT run's first bar does not deadlock.
        if cancel is not None and cancel.fired:
            reset_tqdm_lock()
        _REDIRECT.release()
