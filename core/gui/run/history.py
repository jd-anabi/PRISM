"""The run history: one JSON file per run of the window, ``<run id>.json``, beside the run's text file
``<run id>.txt``, in the folder ``runs`` beside the settings file.

The window alone writes these files, each whole: to ``<run id>.json.tmp`` first, then renamed over the file it
replaces, so a reader meets the last whole file, never half of one, and a temporary file a failed write left is
never read as a run. The engine and the command line never read them.

A file holds every name of ``FIELDS``, in that order, None where its run has nothing:

- ``id``, ``word``, ``name``, ``place``, ``records_root``: which run (``run_id``), the word for it ("Training"), its
  name, the part and page that show it, and the records folder it wrote to: the latest runs and the run a failed
  training can be continued from are read for the records folder in use.
- ``started``, ``ended``, ``last_heard``: local times, written with their offset (a time with no zone is refused).
  ``last_heard`` is the last write of a run that was not seen to end.
- ``outcome`` ("running" until the end, then "finished", "stopped", "failed" or "not seen to end"; "stopped" from
  the moment a stop with a reason of its own is asked, Windows ending the session, so that a process Windows ends
  first leaves it said), ``stop_reason`` (that reason, "Windows shut down"; None for a stop the person asked for, for
  none, and once the run has finished), ``stage`` (the name of the stage the run was in last), ``stages`` (the run's
  stages, each its name, the readings that begin it and what counts it, so that its page in the past view draws them
  from its text), ``acknowledged``.
- ``tries``: one entry per try, each of ``TRY_FIELDS``: its start and end, how it ended, the kind of failure, and
  the passes the run's kept training held before the try began and after it ended (``epochs_before`` and
  ``epochs_after``; ``batches_before`` and ``batches_after`` are held only by a file written when a training kept a
  simulation set). The try a run is in as Windows ends the session is written "stopped" with the run, from the moment
  that stop is asked.
- ``plan``, ``settings``, ``stop_keeps``, ``memory_limit``: what the run was started with. ``plan`` and ``settings``
  are what its page hands, made plain (``plain``), None until it hands them; ``settings`` is for every argument, enough
  to start the same run again. ``stop_keeps`` is what its stop's question says a stop keeps, where its page handed
  words of its own (an inference on recordings, a check whose stop keeps other than every check's), so that the run's
  end says the same; None for a run whose stop says its kind's words, and in every file written before it was kept.
  ``memory_limit`` is ``{"gib", "source", "computer"}``: the limit in force for each batch of simulations (None for
  none), where it was set ("setting", "environment" or "none") and the computer the run ran on. A file written before
  these were kept holds a bare number or None, which names no computer.
- ``simulation_set`` (of ``SET_FIELDS``) and ``health``: None in every file the window writes now. A file written
  when a training kept a simulation set holds that set's folder and batches there, and what the run's page measured
  of its simulations and its memory in ``health``; the names are kept so that such a file can still be read and
  written again, and no reader asks for either.
- ``sets``, of ``SETS_FIELDS``, an averaged training's on sets of recordings, which keeps no simulation set: its
  trainings in all, the one it was in last, how many were finished (those before the run among them), the passes the
  one it was in had ended, its best pass and its seconds per pass; None for any other run, and in every file written
  before such a training kept it.
- ``fit``, ``check``, ``result``, ``failure``, ``text``: the training a stop or a failure kept, a check's own result,
  the record the run wrote (its kind, its id, its name and the name it was asked to have, which differ when another
  record took the name while the run was going), how it failed, and its text file's name.
  ``check``, of ``CHECK_FIELDS``, is a check's run's: which check (its key) and at what sizes, as its page handed
  them, how long it took in seconds (None while it runs), the seconds of each stage it began, by the stage's name,
  and the check's own result, names and numbers only; None for a run that is no check's, and in every file written
  before checks kept it. A name a reader finds missing or None, in a file of any age, is no information.

``fit``, of ``FIT_FIELDS``, is written for a run that kept a training: its id, the passes it holds, whether it was
resumed, the processes that trained it, its wall time in seconds, the last save that failed, and whether it was
discarded since; None for a run that kept none. Its other names (the epochs, the best epoch and its validation loss,
the seconds per epoch, what ended the fit, the network, the simulations, the epochs expected) are held only by a file
written when a training fitted on a simulation set, and are kept so that such a file can still be written again.

A file that cannot be read whole, that holds a name in a shape no run's history holds it (``SHAPES``), or that is a
training's or a narrowing round's of the design the window trained before it trained on sets of recordings (its word
one of theirs and no ``sets`` entry, which the window has written for every such run since), is no run's history the
window can read: every reader passes it over, as though it were not there, and the window's log says which file,
once.

No torch: what a kept training holds is read by the window's reading of what a reopened window can offer, never
here.
"""
import copy
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from .. import settings
from ..continuing import repeat_count
from .questions import TRAINING_WORDS

log = logging.getLogger(__name__)

FIELDS = ("id", "word", "name", "place", "records_root", "started", "ended", "last_heard", "outcome", "stop_reason",
          "stage", "stages", "acknowledged", "tries", "plan", "settings", "stop_keeps", "memory_limit",
          "simulation_set", "sets", "health", "fit", "check", "result", "failure", "text")
#: What ``simulation_set`` holds.
SET_FIELDS = ("folder", "batches", "at_start", "at_end", "per_batch", "seconds_per_batch")
#: What ``sets`` holds.
SETS_FIELDS = ("trainings", "member", "finished", "passes", "best_pass", "seconds_per_pass")
#: What ``fit`` holds.
FIT_FIELDS = ("epochs", "best_epoch", "best_validation_loss", "seconds_per_epoch", "ended_by", "network",
              "simulations", "kept_id", "passes", "resumed", "processes", "wall_seconds", "save_error", "expected",
              "discarded")
#: What each entry of ``tries`` holds.
TRY_FIELDS = ("started", "ended", "outcome", "failure", "batches_before", "batches_after", "epochs_before",
              "epochs_after")
#: What ``check`` holds.
CHECK_FIELDS = ("key", "sizes", "seconds", "stages", "result")
#: How many times in all, and how many seconds apart, a rename refused while another program holds the file open is
#: tried before the refusal is raised.
REPLACE_TRIES = 5
REPLACE_PAUSE_S = 0.2
#: How deep ``plain`` follows a value before it says the rest in words: this bounds how deep, not how much. Nothing a
#: page hands goes so deep, and a value that holds itself goes on for ever.
PLAIN_DEPTH = 16
#: What a name of a history holds when it holds anything but None, as the window writes it, for each name a reader
#: takes as such; a place's two parts and each try are of their own shape too.
SHAPES = {"id": str, "place": list, "records_root": str, "outcome": str, "stage": str, "stages": list,
          "acknowledged": bool, "tries": list, "stop_keeps": str, "simulation_set": dict, "sets": dict,
          "health": dict, "fit": dict, "check": dict}
#: The window's log, the first time a file in the folder of runs is passed over as no run's history it can read:
#: the file's path and why.
PASSED_OVER_TEXT = "The file %s is no run's history the window can read (%s); it is passed over."
#: Why a training's page of the design before sets of recordings is passed over, as that log says it.
EARLIER_DESIGN_TEXT = "it is a training of the design before sets of recordings, which the window no longer shows"

#: The pause between two tries of a refused rename.
_pause = time.sleep
#: The files already said to be passed over, each by its path, its size and when it was last written: a file written
#: again is said again.
_said: set = set()


def runs_folder() -> Path:
    """The folder ``runs`` beside the settings file. Naming it makes nothing: the first file written makes it."""
    return Path(settings.settings().fileName()).parent / "runs"


def run_id(word: str, started: datetime, folder: Path | None) -> str:
    """A run's id, the stem of its two files: its local start and its word, lower-cased with its spaces as hyphens,
    ``20261008T190211-training``; ``-2``, ``-3`` and on when a file of that stem is in ``folder`` already. With no
    folder (None), the stem alone, no folder read: the id of a run that writes no file, when its folder cannot be
    read."""
    stem = f"{started.astimezone():%Y%m%dT%H%M%S}-{word.lower().replace(' ', '-')}"
    if folder is None:
        return stem
    folder, candidate, n = Path(folder), stem, 1
    while (folder / f"{candidate}.json").exists() or (folder / f"{candidate}.txt").exists():
        n += 1
        candidate = f"{stem}-{n}"
    return candidate


def write(folder: Path, record: dict) -> Path:
    """Write ``record`` as its run's history file in ``folder``, which is made when missing, and return the file's
    path. Every name of ``FIELDS`` is written, in that order; a time with its offset. Written whole: to a temporary
    file, made to reach the disk, then renamed over the old file (``_replace``). A character no encoding can hold, a
    lone surrogate, is written as its escape, and reads back as it was. Raises ValueError, writing nothing, for a record
    with no id, a name the history does not keep, or a time with no zone; an error of the disk is raised as it comes,
    the temporary file removed."""
    _check(record)
    text = json.dumps({name: record.get(name) for name in FIELDS}, default=_time_text, ensure_ascii=False,
                      indent=1)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['id']}.json"
    temporary = folder / f"{record['id']}.json.tmp"
    try:
        with open(temporary, "w", encoding="utf-8", errors="backslashreplace") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        _replace(temporary, path)
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def plain(value, depth: int = 0):
    """``value`` as a history can hold it: what JSON holds as it is; a mapping with text for its keys; a sequence or a
    set as a list; an array or an array's number as plain numbers; a time as its text; anything else in words, a whole
    number too long to write among it. A new value each time, none of it the one handed, and plain of plain is the same.
    ``write`` raises for a whole record over one value it cannot hold, so what a page hands a run for its history comes
    through here at the run's start, and nothing here raises: what cannot be gone through is said in words."""
    if value is None or isinstance(value, (bool, float, str)):
        return value
    try:
        if isinstance(value, int):
            int.__repr__(value)                  # what the writer asks of a whole number, which past a limit raises
            return value
        if depth < PLAIN_DEPTH:
            if isinstance(value, dict):
                return {_words(key): plain(held, depth + 1) for key, held in value.items()}
            if isinstance(value, (list, tuple, set, frozenset)):
                return [plain(held, depth + 1) for held in value]
            if hasattr(value, "tolist"):
                return plain(value.tolist(), depth + 1)
        if isinstance(value, datetime):
            return value.isoformat()
    except Exception:                            # noqa: BLE001 -- a run's start never fails over its history
        pass
    return _words(value)


def _words(value) -> str:
    """``value`` in words, or by its kind when it cannot say what it is."""
    try:
        return str(value)
    except Exception:                            # noqa: BLE001 -- a run's start never fails over its history
        return "a whole number too long to write" if isinstance(value, int) else f"a {type(value).__name__}"


def read(path: Path) -> dict | None:
    """The record a history file holds; None for a file that is not there, for one that cannot be read whole as one,
    for one that holds a name in a shape no run's history holds it (``SHAPES``), and for a training's of the design
    before sets of recordings, so that every reader passes such a file over as though it were not there; the window's
    log names such a file, once for each time it was written."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        _passed_over(path, f"{type(error).__name__}: {error}")
        return None
    wrong = _misshapen(record)
    if wrong:
        _passed_over(path, wrong)
        return None
    return record


def _misshapen(record) -> str:
    """What makes ``record`` no run's history the window can read, in words; "" when nothing does."""
    if not isinstance(record, dict):
        return "it holds no record"
    for name, shape in SHAPES.items():
        value = record.get(name)
        if value is not None and not isinstance(value, shape):
            return f"its {name} should hold {shape.__name__}, not {type(value).__name__}"
    if any(part is not None and not isinstance(part, str) for part in record.get("place") or ()):
        return "its place holds what is no name"
    if any(not isinstance(one, dict) for one in record.get("tries") or ()):
        return "a try is not a record"
    if record.get("word") in TRAINING_WORDS and record.get("sets") is None:
        return EARLIER_DESIGN_TEXT
    return ""


def _passed_over(path: Path, why: str) -> None:
    """The window's log says that the file at ``path`` is passed over, and why: once for each time it was written."""
    try:
        written = path.stat()
        key = (str(path), written.st_size, written.st_mtime_ns)
    except OSError:
        key = (str(path), None, None)
    if key not in _said:
        _said.add(key)
        log.warning(PASSED_OVER_TEXT, path, why)


def latest(folder: Path, *, records_root: str, n: int) -> list[dict]:
    """The ``n`` newest runs of the records folder ``records_root``, newest first. A run of another records folder
    is not counted, however new."""
    return [record for record in reversed(_records(folder))
            if _same_folder(record.get("records_root"), records_root)][:n]


def newest_unseen(folder: Path, *, records_root: str) -> dict | None:
    """The newest run of the records folder ``records_root`` that has ended (or was not seen to end) and whose end
    nobody has seen, or None. A run still marked "running" has not ended, and is passed over."""
    for record in reversed(_records(folder)):
        if (_same_folder(record.get("records_root"), records_root) and not record.get("acknowledged")
                and record.get("outcome") in ("finished", "stopped", "failed", "not seen to end")):
            return record
    return None


def runs_of(folder: Path, *, records_root: str) -> list[dict]:
    """Every run of the records folder ``records_root``, oldest start first: what a reopened window can offer is worked
    out from them (``core/gui/continuing.py``). A run of another records folder is not counted."""
    return [record for record in _records(folder) if _same_folder(record.get("records_root"), records_root)]


def duration(folder: Path, word: str, *, model: "str | None" = None) -> tuple[float, str] | None:
    """How long the newest finished run of ``word`` took, in seconds, and its name ("" for none), with ``model`` the newest
    whose settings name that model; None when no such run says both its times. Every run in ``folder`` counts, whichever
    records it wrote to: this says what this computer took."""
    for record, seconds in _timed(folder, word):
        if model is None or _model_of(record) == model:
            return seconds, str(record.get("name") or "")
    return None


def model_of_last(folder: Path, word: str) -> "str | None":
    """The model the settings of the newest finished run of ``word`` name, the run ``duration`` times with no model asked;
    "" for one that names none, as one written before runs named theirs, and None for no run."""
    return next((_model_of(record) for record, _seconds in _timed(folder, word)), None)


def _timed(folder: Path, word: str):
    """Every finished run of ``word`` that says both its times, the newest first, with the seconds between them."""
    for record in reversed(_records(folder)):
        started, ended = _time(record.get("started")), _time(record.get("ended"))
        if record.get("word") == word and record.get("outcome") == "finished" and started and ended:
            yield record, (ended - started).total_seconds()


def _model_of(record: dict) -> str:
    held = record.get("settings")
    model = held.get("model") if isinstance(held, dict) else None
    return model if isinstance(model, str) else ""


def last_on(folder: Path, computer: str) -> dict | None:
    """The newest run in ``folder`` whose memory limit names the computer ``computer``, or None. A file that names no
    computer, as one written before runs named theirs, is passed over, and every file is when ``computer`` is ""."""
    if not computer:
        return None
    for record in reversed(_records(folder)):
        limit = record.get("memory_limit")
        if isinstance(limit, dict) and limit.get("computer") == computer:
            return record
    return None


def amend(folder: Path, run: str, change) -> dict | None:
    """The history file of the run ``run`` in ``folder``, read back, ``change`` made to a copy of its record (a function
    handed the record, which it changes in place), and written whole by replace, as ``write`` writes: the record now in
    the file is handed back, the one read when the write fails or changes nothing. None, and nothing written, for a file
    that is gone, cannot be read, or holds another run, and for a change that raises. Never raises."""
    try:
        record = read(Path(folder) / f"{run}.json")
        if record is None or record.get("id") != run:
            return None
        changed = copy.deepcopy(record)
        change(changed)
    except Exception:                            # noqa: BLE001 -- an amendment never stops what asked for it
        return None
    if changed == record:
        return record
    try:
        write(folder, changed)
    except Exception:                            # noqa: BLE001 -- a file that cannot be written stays as it was
        return record
    return changed


def close_unseen(folder: Path) -> tuple[str, ...]:
    """Rewrite each history file in ``folder`` that still says "running" as a run not seen to end, heard last when
    its file was last written, and return their ids. Only one PRISM runs at a time, so such a file is a run that
    ended unseen; who may call this, and when, is the window's to decide. A run that ended is left as it is, and so is
    a file that cannot be read or written again, which the window's log names."""
    closed = []
    for path in sorted(Path(folder).glob("*.json")):
        record = read(path)
        if record is None or record.get("outcome") != "running" or record.get("id") != path.stem:
            continue
        try:
            heard = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
            write(folder, {**record, "outcome": "not seen to end", "last_heard": heard})
        except (OSError, ValueError) as error:
            _passed_over(path, f"{type(error).__name__}: {error}")
            continue
        closed.append(record["id"])
    return tuple(closed)


def _replace(source: Path, target: Path) -> None:
    """Rename ``source`` over ``target``. Windows refuses the rename (``PermissionError``) while another program, a
    scanner, an indexer or an editor, holds ``target`` open, mostly for a moment: such a refusal is tried again,
    ``REPLACE_TRIES`` times in all, ``REPLACE_PAUSE_S`` seconds apart, and the last one raised. Any other error is
    raised at once."""
    for tried in range(1, REPLACE_TRIES + 1):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if tried == REPLACE_TRIES:
                raise
            _pause(REPLACE_PAUSE_S)


def _records(folder: Path) -> list[dict]:
    """Every run's record in ``folder``, oldest start first; of runs whose starts are one moment, the first started
    first, by the count its id ends in (``run_id``; ``continuing.repeat_count``), whatever the order of their files'
    names. A file that is not a whole record with a start is passed over, and a temporary one is never looked at."""
    found = []
    for path in sorted(Path(folder).glob("*.json")):
        record = read(path)
        started = _time(record.get("started")) if record is not None else None
        if started is not None:
            found.append((started, repeat_count(record.get("id")), record))
    return [record for _started, _count, record in sorted(found, key=lambda one: one[:2])]


def _check(record: dict) -> None:
    """Refuse, before anything is written, a record with no id or with a name the history does not keep."""
    if not record.get("id"):
        raise ValueError("a run's history file needs the run's id")
    parts = [("the record", FIELDS, record), ("simulation_set", SET_FIELDS, record.get("simulation_set")),
             ("sets", SETS_FIELDS, record.get("sets")),
             ("fit", FIT_FIELDS, record.get("fit")), ("check", CHECK_FIELDS, record.get("check"))]
    parts += [("a try", TRY_FIELDS, one) for one in record.get("tries") or ()]
    for what, kept, held in parts:
        unknown = sorted(set(held) - set(kept)) if isinstance(held, dict) else []
        if unknown:
            raise ValueError(f"{what} holds what a run's history does not keep: {unknown}")


def _time_text(value):
    """A time as the history writes it: local, with its offset. A time with no zone is refused."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError(f"a time with no zone cannot go into a run's history: {value!r}")
        return value.isoformat()
    raise TypeError(f"a {type(value).__name__} cannot go into a run's history")


def _time(value) -> datetime | None:
    """A time of a record, as the history wrote it (text) or as it was handed to ``write`` (a time); None for
    anything else, a time with no zone among it."""
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            moment = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
    return moment if moment.tzinfo is not None else None


def _same_folder(one, other) -> bool:
    """Whether two spellings name the same folder."""
    if not one or not other:
        return False
    return os.path.normcase(os.path.abspath(one)) == os.path.normcase(os.path.abspath(other))
