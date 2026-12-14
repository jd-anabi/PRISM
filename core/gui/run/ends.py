"""How a run ended, in words, and the foot of the rail in each state of a run.

Once a run has ended, its page, the foot of the rail and Home say how and when it ended, and what it kept, until
someone has seen it: ``words`` reads both from the run's history (``core/gui/run/history.py``) and the moment now,
never from the run's text, so that a run of an earlier launch is said as one of this launch is. ``status_of`` is the
status such a history file gives, which the foot and Home read after PRISM is opened again, and ``foot`` the foot's
marker, title and words for any status, read from the status alone. No sentence says "finished" after a stop or a
failure.

Words only: no toolkit, no engine and none of the engine's settings are imported here, so the words are read and
tested with no window.
"""
from datetime import datetime

from ..check_readings import stop_kept_text
from ..texts import date_text, duration_text, is_size, number_text
from .model import OUTCOMES, RunStatus, _gib
from .questions import TRAINING_WORDS, what_a_stop_keeps
from .retry import NO_ERROR_MESSAGE, OUT_OF_MEMORY, WAITING_LINE, WAITING_TITLE

#: Said after the sentence of a run that finished with a stop asked of it too late to stop anything; the run's text
#: says it too, as the run ends.
TOO_LATE_TEXT = "A stop was asked for, but the run had already finished."
#: What the foot says while nothing runs and no end waits to be seen.
IDLE_TITLE = "Nothing is running"
IDLE_WORDS = "Only one run at a time."
#: The foot's title while a run only loads a record.
LOADING_TITLE = "Loading…"
#: What the foot's words end with while a run is live.
LOCKED_TEXT = "Settings are locked."
#: What a stopped run kept when PRISM closed before the run's end was written, and what a run that was not seen to
#: end kept.
SAVED_BY_THEN_TEXT = "What it had saved by then is kept."
#: Said at the end of an averaged training that kept nothing: no pass of it had been saved.
SET_NOT_KEPT_TEXT = "No training was kept: no pass had been saved."
#: What Settings says of this computer's last run when the history holds none, and of one that ran out of memory.
NO_LAST_RUN_TEXT = "No run on this computer has been recorded yet."
ENDED_FOR_LACK_TEXT = "It ended for lack of graphics-card memory."
#: How a run ended, as Home's "Last runs" marks it and says it in a word, by the outcome its history holds; a run
#: still running is said so.
HOW = {"finished": ("done", "Finished"), "stopped": ("half", "Stopped"), "failed": ("err", "Failed"),
       "not seen to end": ("err", "Not seen to end"), "running": ("now", "Running")}

# The word for the record a run wrote, by the store's kind, as the end's sentence names it.
_RECORDS = {"prior": "prior", "posterior": "posterior", "observation": "observation", "calibration": "calibration",
            "inference": "inference", "diagnostic": "check", "fdt": "record", "simulation": "simulation set"}


def words(record: dict, now: datetime, *, too_late: bool = False) -> tuple[str, str]:
    """How the run of the history ``record`` ended, as its page says it once it has ended, and what it kept, as the
    foot says it after the date ("" when the foot says the date alone). ``now`` is the moment the date is written
    against: within seven days a date carries its weekday. ``too_late``: a stop was asked of a run that had already
    finished, which its sentence then says.

    Finished: when, after how long, and the record it saved (and that it was saved without the name asked for, when
    another record took that name while the run was going). Stopped: when, and where the run was, or that Windows shut
    down, then what the stop kept. Failed: when, where, the error's message, then what was kept. Not seen to end: when
    the run was last heard, and where it was. A training on sets of recordings (its history's ``sets``) says where it
    was by its training and its pass, and what it kept by its trainings finished and the training it kept."""
    word = str(record.get("word") or "Run")
    sets = record.get("sets") if isinstance(record.get("sets"), dict) else None
    outcome = record.get("outcome")
    ended, started = _moment(record.get("ended")), _moment(record.get("started"))
    date = date_text(ended, now) if ended is not None else "a moment not known"
    if outcome == "finished":
        took = (f", after {duration_text((ended - started).total_seconds())}"
                if ended is not None and started is not None else "")
        said = [f"{word} finished on {date}{took}."] + _saved(record)
        if too_late:
            said.append(TOO_LATE_TEXT)
        return " ".join(said), ""
    if outcome == "stopped":
        kept = _set_kept(record, sets) if sets is not None else _stop_kept(record)
        if record.get("stop_reason"):
            how = ", when Windows shut down."
        elif sets is not None:
            how = f", {_set_at(sets)}."
        else:
            how = "."
        return " ".join(part for part in (f"{word} was stopped on {date}{how}", kept) if part), kept
    if outcome == "failed":
        kept = _set_kept(record, sets) if sets is not None else ""
        where = f", {_set_at(sets)}" if sets is not None else ""
        said = f"{word} failed on {date}{where}: {_cause(record)}."
        return " ".join(part for part in (said, kept) if part), kept
    heard = _moment(record.get("last_heard"))
    when = date_text(heard, now) if heard is not None else "at a moment not known"
    at = f", {_set_at(sets)}" if sets is not None else _last_heard_at(record)
    kept = SAVED_BY_THEN_TEXT if word in TRAINING_WORDS else ""
    return f"PRISM closed while this {word.lower()} was running; last heard {when}{at}.", kept


def last_run_sentence(record: dict | None, measured: dict | None = None) -> str:
    """What the history ``record`` says of the last run on this computer, for Settings and "Before you start": its name
    and when it ended, or was last heard, the limit it ran with and, when it measured one, its largest batch, and that
    it ended for lack of memory when it did; for no record, that none has been recorded. What a file does not hold is
    left out. When the run measured no batch, ``measured``, the last run that did, says what it measured: a run that
    only reads a record, or draws from a posterior, says none."""
    if record is None:
        return NO_LAST_RUN_TEXT
    limit = record.get("memory_limit") if isinstance(record.get("memory_limit"), dict) else {}
    gib, health = limit.get("gib"), record.get("health") if isinstance(record.get("health"), dict) else {}
    said = [f"The last run on this computer{_which_run(record)} ran with "
            f"{f'a limit of {gib:g} GiB' if is_size(gib) else 'no limit'}."]
    if is_size(health.get("memory_peak")):
        said.append(f"Its largest batch held {_gib(health['memory_peak'])} GiB.")
    if health.get("out_of_memory"):
        said.append(ENDED_FOR_LACK_TEXT)
    other = None if measured is None else (measured.get("health") or {}).get("memory_peak")
    if is_size(other) and not is_size(health.get("memory_peak")):
        said.append(f"The last run that measured its batches{_which_run(measured)}: the largest held "
                    f"{_gib(other)} GiB.")
    return " ".join(said)


def _which_run(record: dict) -> str:
    """A run's name and when it ended or was last heard, as far as its file holds them, in brackets after a space;
    nothing when it holds neither. The date is written whole, as a sentence writes one."""
    ended, heard = _moment(record.get("ended")), _moment(record.get("last_heard"))
    when = (f"ended {date_text(ended)}" if ended is not None
            else f"last heard {date_text(heard)}" if heard is not None else "")
    about = ", ".join(part for part in (str(record.get("name") or ""), when) if part)
    return f" ({about})" if about else ""


def status_of(record: dict, now: datetime) -> RunStatus:
    """The status the history ``record`` of an ended run gives, as the foot and Home read it after PRISM is opened
    again: ended, or not seen to end, with how and when, what it kept and its words written against ``now``."""
    outcome = record.get("outcome") if record.get("outcome") in OUTCOMES else "not seen to end"
    sentence, kept = words({**record, "outcome": outcome}, now)
    place = record.get("place")
    return RunStatus(state="not_seen" if outcome == "not seen to end" else "ended",
                     word=str(record.get("word") or ""), name=str(record.get("name") or ""),
                     run=record.get("id") if isinstance(record.get("id"), str) else None,
                     place=tuple(place) if isinstance(place, (list, tuple)) and len(place) == 2 else None,
                     stage=record.get("stage") if isinstance(record.get("stage"), str) else None,
                     outcome=outcome, started=_moment(record.get("started")), ended=_moment(record.get("ended")),
                     last_heard=_moment(record.get("last_heard")), kept=kept, sentence=sentence,
                     acknowledged=bool(record.get("acknowledged")))


def foot(status: RunStatus, now: datetime) -> tuple[str, str, str]:
    """The foot's marker, title and words for ``status``, read from the status alone, ``now`` the moment a date is
    written against: nothing running; a run live (loading, waiting to be tried again, needing someone, stopping, or
    running with the stage in a few words); an end not yet seen (finished, stopped, or failed, a run not seen to end
    among the failed, dated when it was last heard); and nothing running again once the end has been seen."""
    word = status.word or "Run"
    if status.live:
        if status.loading:
            return "now", LOADING_TITLE, ""
        if status.state == "retrying":
            return "now", WAITING_TITLE.format(word), WAITING_LINE
        if status.needs_you:
            return "warn", f"{word} needs you", status.needs_you
        if status.state == "stopping":
            return "now", f"{word} is stopping", status.stage_words
        return "now", f"{word} is running", f"{status.stage_words or 'Running'}. {LOCKED_TEXT}"
    if status.unacknowledged_end:
        if status.outcome == "finished":
            return "done", f"{word} finished", f"{date_text(status.ended, now)}." if status.ended else ""
        when = status.last_heard if status.outcome == "not seen to end" else status.ended
        said = " ".join(part for part in ((f"{date_text(when, now)}." if when else ""), status.kept) if part)
        if status.outcome == "stopped":
            return "half", f"{word} stopped", said
        return "err", f"{word} failed", said
    return "none", IDLE_TITLE, IDLE_WORDS


# ── the parts ──
def _saved(record: dict) -> list[str]:
    """The record a finished run saved, by its kind and its name, and that it was saved without its name when
    another record took the name asked for while the run was going."""
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    kind, name, asked = result.get("kind"), result.get("name") or "", result.get("asked") or ""
    if not kind:
        return []
    thing = _RECORDS.get(kind, "record")
    said = [f"The {thing} {name} is saved." if name else f"The {thing} is saved."]
    if asked and name != asked:
        said.append(f"It was saved without its name: '{asked}' was taken while the run was going.")
    return said


def _stop_kept(record: dict) -> str:
    """What a stopped run that is no training on sets of recordings kept: what its stop's question said it keeps, the
    words its page handed it, which its history keeps (``stop_keeps``), else, in a file written before those were
    kept, a check's by its key where its stop keeps other than every check's, else its kind's."""
    word = str(record.get("word") or "")
    handed = record.get("stop_keeps")
    if isinstance(handed, str) and handed:
        return handed
    check = record.get("check") if isinstance(record.get("check"), dict) else {}
    own = stop_kept_text(check.get("key")) if word == "Check" else None
    return own or what_a_stop_keeps(word, str(record.get("name") or ""))


def _set_at(sets: dict) -> str:
    """Where an averaged training was: in which of its trainings, after which pass ("in training 2 of 3, after pass
    40"); one training by its pass alone."""
    trainings, member, passes = sets.get("trainings"), sets.get("member"), sets.get("passes")
    after = f"after pass {number_text(passes)}" if _count(passes) else "before its first pass ended"
    if _count(trainings) and trainings > 1 and _count(member):
        return f"in training {number_text(member)} of {number_text(trainings)}, {after}"
    return after


def _set_kept(record: dict, sets: dict) -> str:
    """What an averaged training kept as it stopped or failed: its trainings finished, and the training it kept to its
    pass (or that it was discarded, as asked); that nothing was kept; or, for a training whose end PRISM did not write,
    what it had saved by then."""
    if not _end_written(record):
        return SAVED_BY_THEN_TEXT
    fit = record.get("fit") if isinstance(record.get("fit"), dict) else {}
    trainings, member, finished = sets.get("trainings"), sets.get("member"), sets.get("finished")
    one = not (_count(trainings) and trainings > 1)
    which = "the training" if one or not _count(member) else f"training {number_text(member)}"
    said = []
    if _count(finished) and finished:
        whole = _count(trainings) and finished >= trainings
        said.append("Every training is saved" if whole else
                    "Training 1 is saved" if finished == 1 else
                    "Trainings 1 and 2 are saved" if finished == 2 else
                    f"Trainings 1 to {number_text(finished)} are saved")
    if fit.get("kept_id") and _count(fit.get("passes")) and fit.get("discarded"):
        said.append(f"{which} was discarded, as you asked")
    elif fit.get("kept_id") and _count(fit.get("passes")):
        said.append(f"{which} is kept up to pass {number_text(fit['passes'])}, so you can resume it")
    if not said:
        return SET_NOT_KEPT_TEXT
    joined = ", and ".join(said) if len(said) == 2 else said[0]
    joined = joined[:1].upper() + joined[1:]
    if len(said) == 1 and _count(finished) and finished and not fit.get("kept_id"):
        whole = _count(trainings) and finished >= trainings
        after = "it" if finished == 1 else "them"
        return joined + ("; the average is not written." if whole else f"; the average can be continued after {after}.")
    return joined + "."


def _cause(record: dict) -> str:
    """Why a run failed, as a clause: the graphics card running out of memory, or the first line of the error's
    message."""
    failure = record.get("failure") if isinstance(record.get("failure"), dict) else {}
    if failure.get("kind") == "out of memory":
        return OUT_OF_MEMORY
    said = str(failure.get("message") or "").strip().splitlines()
    said = said[0].strip() if said else ""
    if said.endswith(".") and not said.endswith(".."):
        said = said[:-1]
    return said or NO_ERROR_MESSAGE


def _last_heard_at(record: dict) -> str:
    """Where a run not seen to end was when it was last heard, after a comma: its stage by its name; nothing when none
    had begun."""
    stage = record.get("stage")
    if not isinstance(stage, str) or not stage:
        return ""
    return f", {stage[:1].lower()}{stage[1:]}"


def _end_written(record: dict) -> bool:
    """Whether the run's own end was written into its history: a run stopped when Windows shut down is written as
    stopped from that moment, with the moment it was last heard at each write, until its own end is written; a
    history that still holds that moment was left by a PRISM Windows ended first."""
    return record.get("last_heard") is None


def _count(value) -> bool:
    """Whether ``value`` is a whole number above nought, as a count the history holds is."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _moment(value) -> datetime | None:
    """A moment of a history, as the history writes it (text with its offset) or as it was handed to the writer (a
    time with its zone); None for anything else."""
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            moment = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
    return moment if moment.tzinfo is not None else None
