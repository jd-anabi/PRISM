"""The run boundary of the core: torch-free, imported by every public entry point and by both front
ends.

Three jobs. The first two are one decorator, `public_entry`, which wraps every public function that
takes a SimConfig and may write to it or to an artifact; the third is a context manager the front
ends' cancel checkpoints consult:

- THE PRIVATE COPY. The window builds ONE SimConfig at Build/Load prior, and every later run
  used to write onto that same object -- the observation length, the loaded cell's truth, a
  recording's drive values and probe count -- and nothing cleared them: a bench chi inference with
  three probes made the next simulated chi inference simulate three, and an amortized training
  after an inference anchored its Fisher rotation on the leaked truth. The decorator replaces the
  config argument with `cfg.copy_for_run()`, so the stage works on a copy and the caller's object
  is exactly what it was, whether the run succeeds, is refused or crashes. Duck-typed
  (`hasattr(cfg, "copy_for_run")`) so this module never imports torch, and so a stub or an
  `object()` sentinel passes through untouched.
- THE RUN LOG. Records emitted since the OUTERMOST public entry began are buffered per thread,
  formatted `HH:MM:SS level message`, together with every Python warning raised meanwhile
  (PreflightWarning judgements included); ArtifactWriter._commit writes the buffer so far to
  `log.txt` in every artifact the entry commits. A composition and the stages it calls share one
  buffer: `capture_run` pushes only when none is active on this thread.
- THE DEFERRED CANCEL. `cancel_is_deferred()` is true in TWO cases, either sufficient on its own:
  inside the named critical section `cancel_deferred()` opens (COUNTED, explicit -- the checkpoint
  commit and the completion write, and the training rescue save's own section), OR while THIS thread
  is handling an exception
  (`sys.exc_info()[1] is not None` -- inside every `except`, every `finally` a propagating exception
  entered, every `__exit__` leaving by one, and every generator teardown). A Cancel that would
  otherwise land where a raise skips a write that must happen, or REPLACES a crash that is still
  unwinding with a clean stop, is deferred rather than taken either way. The token stays
  requested and the next check outside both is what raises.

The `core` logger's level is set to INFO here, ONCE, at import. Python's root logger sits at
WARNING, so without this the window's handler and the artifact file would drop every information
record while `caplog` hid it in the suites. Nothing else touches the level: the window's handler
and the tool's `main` install and remove handlers only.
"""
import datetime
import functools
import logging
import sys
import threading
import warnings
from contextlib import contextmanager

LOGGER = logging.getLogger("core")
LOGGER.setLevel(logging.INFO)


def _stamp() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


class _RunLogHandler(logging.Handler):
    """Appends every record the `core` logger passes at INFO and above to one RunLog -- but only when
    it arrives on the THREAD that attached this handler (RunLog.attach records it); a record from any
    other thread is dropped from this buffer, never appended anywhere else.

    `emits_nowhere` is read by `core.logging_root._already_emitted`, which drops a record some
    handler below the root has already shown somebody. This one shows nobody anything: it fills an
    artifact's log.txt. Without the marker, attaching a run log silenced the root sink for every
    `core` record of that run -- right while the pane or the console also had a handler, wrong when
    neither did (a declined console redirect showed nothing live, and an off-thread record, which
    `emit` below drops, reached nothing at all)."""

    emits_nowhere = True

    def __init__(self, log: "RunLog"):
        super().__init__(level=logging.INFO)
        self._log = log

    def emit(self, record: logging.LogRecord) -> None:
        if threading.get_ident() != self._log._owner_thread:
            return
        try:
            self._log.lines.append(f"{_stamp()} {record.levelname.lower()} {record.getMessage()}")
        except Exception:                      # noqa: BLE001 -- a bad format string must not kill a run
            self.handleError(record)


class RunLog:
    """Lines of one outermost public entry: `HH:MM:SS level message`, plus every Python warning.

    PER THREAD IN FACT, not only in name: `attach` records the attaching thread
    (`threading.get_ident()`), and both `_RunLogHandler.emit` and `_showwarning` below check it before
    appending. Without that check, the handler sits on the process-wide `core` logger and the tee
    replaces the process-wide `warnings.showwarning`, so a record or a warning raised from ANY other
    thread while this run is active -- a stray daemon, a callback fired off the worker thread -- would
    land in a buffer that is supposed to hold this run's own lines alone.

    Detaching relies on there being only ONE RunLog attached to the process at a time -- not on any
    thread-safety of its own. That is the one-run-at-a-time rule the front ends already enforce (the
    window's run controller, `gui.run.controller.RunController`, which starts no run while one is
    live, and `gui.streams._REDIRECT`), so a non-nested `attach`/`detach` pair never races a second
    one on another thread.
    """

    def __init__(self):
        self.lines: list[str] = []
        self._handler = _RunLogHandler(self)
        self._prev_showwarning = None
        self._owner_thread: "int | None" = None
        self._attached = False                 # the tee is installed: attach ran and detach has not

    def attach(self) -> None:
        self._owner_thread = threading.get_ident()
        LOGGER.addHandler(self._handler)
        self._prev_showwarning = warnings.showwarning
        warnings.showwarning = self._showwarning
        self._attached = True

    def detach(self) -> None:
        """Remove the handler and put back the hook ``attach`` found. With no ``attach`` before it, or a second
        time, there is no hook to put back, and the process's hook is left as it is."""
        LOGGER.removeHandler(self._handler)
        if self._attached:
            warnings.showwarning = self._prev_showwarning
            self._attached = False

    def _showwarning(self, message, category, filename, lineno, file=None, line=None):
        """The tee: record the warning ON THE OWNER THREAD ONLY, then hand it to whatever hook was
        installed before -- the window's log-pane hook under a run, pytest's recorder under
        `pytest.warns`, Python's own stderr printer otherwise -- REGARDLESS of which thread called (a
        warning from another thread must still reach that hook; it is only this buffer it must miss).
        detach restores that hook, so the tee nests cleanly inside any of them."""
        if threading.get_ident() == self._owner_thread:
            self.lines.append(f"{_stamp()} warning {getattr(category, '__name__', 'Warning')}: {message}")
        if self._prev_showwarning is not None:
            self._prev_showwarning(message, category, filename, lineno, file, line)

    def text(self) -> str:
        return "\n".join(self.lines) + ("\n" if self.lines else "")


_active = threading.local()                    # _active.log: RunLog | None


def current_run_log() -> "RunLog | None":
    """The buffer of the outermost public entry running on THIS thread; None outside one."""
    return getattr(_active, "log", None)


@contextmanager
def capture_run():
    """Push a RunLog if none is active on this thread; else yield the active one and pop nothing.

    So a composition and the public stages it calls share one buffer, and each artifact they commit
    carries the records since the COMPOSITION began (the inference's file is a superset of the
    observation's). Popped -- handler removed, warnings hook restored -- on every exit, an
    exception's included, so a refused or crashed run leaves nothing installed on the process.
    """
    active = current_run_log()
    if active is not None:
        yield active
        return
    log = RunLog()
    log.attach()
    _active.log = log
    try:
        yield log
    finally:
        _active.log = None
        log.detach()


_deferred = threading.local()                  # _deferred.depth: how many sections are open here


def cancel_is_deferred() -> bool:
    """True inside a ``cancel_deferred()`` block ON THIS THREAD, OR while this thread is handling an
    exception. Read by the window's three cancel checkpoints (``gui.streams._SignalStream.write``,
    ``_SignalStream.record`` and ``_PumpLogHandler.emit``) before they call
    ``CancelToken.check()``.

    THE SECOND HALF: ``sys.exc_info()[1] is not None`` is true inside every ``except`` clause, every
    ``finally`` a propagating exception entered (even before any ``except`` has matched it), every
    ``__exit__`` leaving a ``with`` block by one, and every generator's teardown (a ``finally`` run by
    ``GeneratorExit``, e.g. tqdm's ``__iter__``: ``finally: self.close()``) -- and it is None again the
    moment such a block exits normally (an ``except`` that RECOVERED and fell off the end, in
    particular), so normal flow is untouched. Verified against CPython's actual behaviour, per shape,
    in tests/test_worker_dispatch.py.

    A checkpoint reached this way used to fire mid-unwind and REPLACE whatever was propagating with a
    clean stop -- the residual race the explicit section alone left open, and not a rare
    one: a progress bar's ``try ... finally: bar.close()`` around a call on the card sits on the
    likeliest crash site. This rule defers there too, so the ORIGINAL failure reaches
    ``Worker.run``'s generic handler and is reported as the crash it is, with the cancel noted rather
    than substituted.

    Only a raise is deferred, never discarded: nothing here silences a record or a print, and the
    token stays REQUESTED -- the first check once every handler on the stack has exited (normal flow
    again) is what raises. THE FIRST HALF (the explicit section) still matters on its own: a checkpoint
    commit and a completion write are NOT exception handlers -- they run in normal flow -- so this
    second rule does not reach them, and `cancel_deferred()` is what protects a write that must not be
    interrupted mid-sequence.
    """
    return getattr(_deferred, "depth", 0) > 0 or sys.exc_info()[1] is not None


@contextmanager
def cancel_deferred():
    """Inside this block a front end's cancel checkpoint does not fire: records still flow, the token
    stays REQUESTED, and the next check outside the block raises as usual.

    It exists for the checkpoint commit and the completion write, and (belt and suspenders, alongside
    the raise-time rule below) the training rescue save's own section -- the places where a raise
    would skip a write that must happen: the state replace after the shards' fsync, the manifest
    refresh after state.pt moves, the rescue save that commits a crashed run's completed batches. It
    defers a cancel; it never discards one.

    ``cancel_is_deferred()`` also defers whenever THIS thread is handling an
    exception (``sys.exc_info()[1] is not None``), with no section needed -- see that
    function's docstring. The checkpoint commit and the completion write still need THIS
    explicit section: they are normal-flow writes, not exception handlers, so the
    raise-time rule does not reach them.

    PER THREAD and COUNTED. Per thread, because the token only ever raises on the armed (worker)
    thread and a GUI-thread print must not be silenced by a worker's section. Counted, because the
    sections nest: a kept training's ``FitSession.save_pass`` opens one and the ``fit_state.save_state`` it
    calls opens another, and a boolean would leave the rest of the outer block unprotected.
    """
    _deferred.depth = getattr(_deferred, "depth", 0) + 1
    try:
        yield
    finally:
        _deferred.depth -= 1


def _for_run(cfg, given: dict):
    """The run's own copy of ``cfg``, which names, among the files the run is made from, those of the experiments it is
    ``given`` beside it (``SimConfig.keeping``), so that every record it writes keeps them. ``given`` is by argument, named
    or by its place; a prior or a posterior among it that was made with another model than the one of its name now is
    refused first, before anything is spent (``artifacts.copies.refuse_in_use``)."""
    from core.artifacts import copies               # here and not above: the store imports torch, and this module does not
    copies.refuse_in_use(cfg, given)
    made = cfg.copy_for_run()
    return made.keeping(*given.values()) if hasattr(made, "keeping") else made


def public_entry(fn):
    """Decorate a public entry point: the config argument (the first positional, or the `cfg`
    keyword) is replaced by its `copy_for_run()` when it has one, naming the files of the experiments
    the entry is handed (`_for_run`, which refuses a prior or a posterior of a model that has changed
    since), and the call runs inside `capture_run()`.

    `functools.wraps`, so `inspect.signature` follows `__wrapped__` and `inspect.getsource` returns
    the original's source with the decorator in its `decorator_list`: the AST pins on the stages
    keep finding their needles. A composition looks its stages up in module globals at call time,
    so a monkeypatched stage name still takes effect inside it.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if "cfg" in kwargs:
            if hasattr(kwargs["cfg"], "copy_for_run"):
                given = {**dict(enumerate(args)), **{name: one for name, one in kwargs.items() if name != "cfg"}}
                kwargs = {**kwargs, "cfg": _for_run(kwargs["cfg"], given)}
        elif args and hasattr(args[0], "copy_for_run"):
            args = (_for_run(args[0], {**dict(enumerate(args[1:], start=1)), **kwargs}), *args[1:])
        with capture_run():
            return fn(*args, **kwargs)
    return wrapper
