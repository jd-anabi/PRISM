"""A run as the window reads it: its state, its sentence, its stage line, when it should end and its messages, all
read from the lines and the progress rows the run writes, with no window and no thread.

The model is fed what the run's streams carry (``feed`` with its lines, ``rows`` with its progress rows), and is
asked to look at the time (``tick``); every moment it holds is read from the clock it is handed, which gives local
time with its zone, so nothing here waits and a test drives a run of days in a moment. It imports neither the
toolkit nor the engine nor the engine's settings: a progress row is read by its attributes.

What the page knows and the run does not (its word and name, its stages, the patience and the most passes it was
started with) is the run's ``RunSpec``; what the shell reads of a run is its ``RunStatus``. A stage counts itself by
the progress row its spec names, and a run with no stages by the row that measures it (``driving_row``).

A training on sets of recordings (``RunSpec.members`` above nought) says no stage: it is read by its own lines, each
training of an average in turn (``members``), each pass of the training in progress (``passes``), and the averaging
last (``averaging``).
"""
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from ..texts import date_text, duration_text, number_text
from . import readings

#: The steps a count's pace is measured over, the newest of this try.
PACE_BATCHES = 200
#: The steps a count times before its own pace is taken.
TIMED_BATCHES = 20
#: Any other count is timed over its total divided by SHORT_COUNT_PARTS when that is fewer than TIMED_BATCHES, and
#: over SHORT_COUNT_LEAST steps at the least: a study of eight points gets its end time from its third.
SHORT_COUNT_PARTS = 4
SHORT_COUNT_LEAST = 2
#: The passes whose median time is a training's pace.
FIT_PACE_RECORDS = 10
#: Seconds with no line and no progress row after which the run says so.
SILENCE_ATTENTION_S = 45.0
#: Seconds of such a silence, outside a training's passes, after which the run needs someone.
SILENCE_NEEDS_YOU_S = 600.0
#: The messages the page keeps, the newest.
MESSAGES_KEPT = 50
#: How long the average of an averaged training takes once its last training is written, as its axis allows for
#: it: a few minutes; and how its strip says it.
AVERAGING_S = 300.0
AVERAGING_TEXT = "a few minutes"
#: What an averaged training is doing once its trainings are being averaged, as the foot of the rail says it.
AVERAGING_DOING = "Averaging the trainings"
#: What stopped a training on sets of recordings, as its strip says it, by the trainer's own word for it, the
#: patience filled in; a word not here is said as the trainer wrote it.
SET_STOPPED_ON = {"patience": "{} passes with no improvement", "wall_clock": "its time limit",
                  "max_passes": "its pass limit"}
#: The word of a training's strip, or of the averaging's, by its state, with its marker.
MEMBER_MARKERS = {"Done": "done", "Now": "now", "To come": "later", "Stopped": "half", "Failed": "err",
                  "Not seen to end": "half", "Not made": "none"}

STATES = ("idle", "starting", "running", "stopping", "retrying", "ended", "not_seen", "acknowledged")
OUTCOMES = ("finished", "stopped", "failed", "not seen to end")
#: The opening word of a message of each kind.
LEADS = {"warn": "Attention", "err": "Error", "info": "Information"}

_ENDED_WORDS = {"stopped": "Stopped", "failed": "Failed", "not seen to end": "Not seen to end"}
_ENDED_SENTENCES = {"finished": "{who} finished.", "stopped": "{who} was stopped.", "failed": "{who} failed.",
                    "not seen to end": "{who} was not seen to end."}
_SINCE = re.compile(r"(\d+) passes since the best")      # in a resumed training's line, when a loss was finite
_DONE_OF = re.compile(r"\s*(\d+)/(\d+)")
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_OWN = "own"        # the samples of a run counted by its driving row, not by a stage


@dataclass(frozen=True)
class Stage:
    """One stage of a run: its name ("Measuring"), the readings that begin it (none: it begins with the run), and the
    description of the progress row that counts it (None for none)."""
    name: str
    begins: tuple[str, ...] = ()
    counts: str | None = None


@dataclass(frozen=True)
class RunSpec:
    """What a page knows of the run it starts and the run does not say: its word and name, its place, its stages,
    whether it only loads a record, what it writes, the patience and the most passes it was started with, how it
    stops, and the call itself, for a try again.
    ``plan`` and ``settings`` are what its history keeps of what it was started with, as its page hands them (None
    until a page hands them), made plain at its start; ``check``, for a check's run, which check and at what sizes
    (``{"key", "sizes"}``, names and numbers), which its history keeps with how long it took and each of its stages,
    made plain at its start too. ``facts`` are what is known before the run says it ("memory_limit": the graphics
    card's limit in GiB; "memory_source": where that limit was set, as the history keeps it; "computer": this computer's
    name; "trainings" and "wall_s": an averaged training's trainings and the time limit of each; "stop_keeps" and
    "stop_answer": what a stop of a check keeps and the words of its stop's other answer, where its page knows them to
    differ from every check's (the pass rule's checks write their records as each finishes). ``members``: the
    trainings an averaged training on sets of recordings trains in turn, 0 for any other run."""
    word: str
    place: tuple[str, str | None]
    name: str = ""
    stop_button: str = ""
    stages: tuple[Stage, ...] = ()
    loads_only: bool = False
    keeps_files: bool = True
    kinds: tuple[str, ...] = ()
    records: tuple[str, ...] = ()
    patience: int | None = None
    epoch_limit: int | None = None
    retries: bool = False
    stop_asks: bool = True
    plan: dict | None = None
    settings: dict | None = None
    check: dict | None = None
    facts: dict = field(default_factory=dict)
    fn: Callable | None = None
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    members: int = 0

    def with_call(self, fn, args: tuple, kwargs: dict) -> "RunSpec":
        """The same run, with the call that starts it."""
        return replace(self, fn=fn, args=tuple(args), kwargs=dict(kwargs))


@dataclass(frozen=True)
class RunStatus:
    """What the shell reads of the run: its state and the words for it, where it is, how it ended and what it
    kept. One of ``STATES``; an ended run's ``outcome`` is one of ``OUTCOMES``. While the run waits to be tried again
    ("retrying"), ``trying`` is which of the tries in a row comes next, from 1, and ``try_at`` when it begins;
    ``reopen`` says that only closing PRISM and opening it again can help the failure it ended with. While a run is
    live, ``stage_words`` is the stage it is in, in a few words (the line that says when its stop is taken, while it
    is stopping); once it has ended, ``sentence`` says how and when, and ``kept`` what it kept ("" for nothing to
    say), as ``core/gui/run/ends.py`` words them."""
    state: str = "idle"
    word: str = ""
    name: str = ""
    run: str | None = None
    place: tuple[str, str | None] | None = None
    loading: bool = False
    state_word: str = ""
    stage: str | None = None
    stage_words: str = ""
    needs_you: str | None = None
    outcome: str | None = None
    started: datetime | None = None
    ended: datetime | None = None
    last_heard: datetime | None = None
    kept: str = ""
    acknowledged: bool = False
    kept_fit: object | None = None
    stop_requested: bool = False
    closing: bool = False
    kinds: tuple[str, ...] = ()
    records: tuple[str, ...] = ()
    trying: int = 0
    try_at: datetime | None = None
    reopen: bool = False
    sentence: str = ""

    @property
    def live(self) -> bool:
        """The run is starting, running, stopping or waiting to try again."""
        return self.state in ("starting", "running", "stopping", "retrying")

    @property
    def unacknowledged_end(self) -> bool:
        """The run has ended, or was not seen to end, and nobody has seen how yet."""
        return self.state in ("ended", "not_seen") and not self.acknowledged


IDLE = RunStatus()


@dataclass(frozen=True)
class StageWord:
    """A stage on the stage line: its name, its marker ("done", "now", "later", "none", "half") and its words."""
    name: str
    marker: str
    word: str


@dataclass(frozen=True)
class AxisTimes:
    """The time axis of the stage running: its start, the present, the earliest and the latest end (the latest None
    when no end is known, the earliest then the moment it cannot end before, or None), the words said when no end
    is known, and the line under the axis that names what follows."""
    start: datetime
    now: datetime
    end_from: datetime | None
    end_by: datetime | None
    unknown: str
    follows: str


@dataclass(frozen=True)
class Message:
    """One message: its kind (a marker: "warn", "err", "info"), its sentence, when it was last said, and how many lines
    it stands for (one for a pass's, whose number says how many passes there were)."""
    kind: str
    sentence: str
    when: datetime
    count: int


@dataclass(frozen=True)
class PassRecord:
    """The record of one pass of a training on sets of recordings, as its line says it, and when the window read it:
    its number, its training and its validation loss, the best validation loss so far, the minutes the training had
    run, and whether its validation loss was the best so far, the pass the best then is."""
    number: int
    training_loss: float
    validation_loss: float
    best: float
    minutes: float
    at: datetime
    improved: bool


@dataclass(frozen=True)
class MemberStrip:
    """One training of an averaged training on sets of recordings, as its strip on the run's page shows it: its number,
    from one; its word, one of ``MEMBER_MARKERS`` ("Done", "Now", "To come" while the run is live); the passes it has
    ended (None for a training finished before this run, whose passes this run did not read); when it began and
    ended on the run's clock (None while not known); the seconds a pass takes (None before a pace is known); what
    stopped it, in words ("its time limit"; None while it runs, and when its line was not read); the earliest and the
    latest moment it should end (None when not known; the latest alone for an end that is firm); and its words as its
    strip says them, and the line under them ("" for none)."""
    number: int
    word: str
    passes: int | None
    started: datetime | None
    ended: datetime | None
    seconds_a_pass: float | None
    stopped_on: str | None
    due_from: datetime | None = None
    due_by: datetime | None = None
    words: str = ""
    due: str = ""


@dataclass(frozen=True)
class EpochRecord:
    """The record of one epoch of the fit, and when the window read it."""
    epoch: int
    training_loss: float
    validation_loss: float
    seconds: float
    since_best: int
    at: datetime


def driving_row(rows) -> object | None:
    """The progress row that measures the run: the largest total among the rows that can measure anything, a tie
    going to the deeper row. None when no row can measure."""
    return max((row for row in rows if row.informative),
               key=lambda row: (row.total, row.row), default=None)


class RunModel:
    """One run, as its lines and rows tell it. Fed on the window's thread; every moment from ``clock``."""

    def __init__(self, spec: RunSpec, *, clock: Callable[[], datetime]) -> None:
        self.spec = spec
        self._clock = clock
        self.started = clock()
        self.kept_fit = None
        self._state, self._outcome = "starting", None
        self._heard = self.started
        self._stages = list(spec.stages)
        self._began: dict[int, datetime] = {}
        self._done: set[int] = set()
        self._current: int | None = None
        self._rows: tuple = ()
        self._samples: dict = {}            # a counted stage's index, or _OWN: [(when, done)]
        self._totals: dict = {}             # the same keys: the total counted to
        self._kept: list[tuple[str, Message]] = []
        self._silence: Message | None = None
        self._silence_needs_you = False
        # A training on sets of recordings: the training in progress, counted from one, and the first this run trained
        # (an average continued or resumed begins after its first); each training's passes read, when it began and
        # ended, what stopped it, the pass it was resumed after with its count since the best, its last saved pass;
        # when the averaging began, and whether the average was written.
        self._member = 1 if spec.members else 0
        self._first_member: int | None = None
        self._passes: dict[int, list[PassRecord]] = {}
        self._member_began: dict[int, datetime] = {}
        self._member_ended: dict[int, datetime] = {}
        self._member_stop: dict[int, str] = {}
        self._member_resumed: dict[int, tuple[int, int | None]] = {}
        self._member_saved: dict[int, int] = {}
        self._averaging: datetime | None = None
        self._averaged = False

    # ── feeds ──
    def feed(self, lines: Iterable[tuple[str, str]]) -> None:
        """The run's lines, each ``(text, level)``, as its streams carry them."""
        for text, level in lines:
            self._hear()
            reading = readings.read(text, level)
            if reading is not None:
                self._take(reading)
            self._say(text, level, reading)

    def rows(self, rows: Sequence) -> None:
        """The run's live progress rows, each read by its attributes (``desc``, ``stats``, ``total``, ``row``,
        ``informative``)."""
        self._rows = tuple(rows)
        self._hear()
        descs = {row.desc.strip(): row for row in self._rows}
        counted = self._counted_by(lambda stage: stage.counts in descs)
        if counted is not None:
            self._count_row(counted, descs[self._stages[counted].counts])
        elif not self._stages and driving_row(self._rows) is not None:
            self._count_row(_OWN, driving_row(self._rows))

    def tick(self) -> None:
        """Look at the time: a silence is said, and grows, from here."""
        self._silence_needs_you = False
        if self._state not in ("starting", "running", "stopping"):
            self._silence = None
            return
        now = self._clock()
        quiet = (now - self._heard).total_seconds()
        if quiet < SILENCE_ATTENTION_S:
            self._silence = None
            return
        words = _quiet_words(quiet)
        if self.spec.members and self._averaging is None:
            pace = self._pass_seconds(self._member)
            if pace is not None and quiet >= 2 * pace:
                kind, sentence = "warn", f"No output for {words}, twice as long as the last pass took."
                self._silence_needs_you = True
            else:
                kind, sentence = "info", f"No output for {words}. This is normal during a pass."
        else:
            kind, sentence = "warn", f"No output for {words}."
            self._silence_needs_you = quiet >= SILENCE_NEEDS_YOU_S
        when = self._silence.when if self._silence is not None and self._silence.kind == kind else now
        self._silence = Message(kind, sentence, when, 1)

    def set_stage(self, name: str) -> None:
        """A run that says its stages itself begins the one of that name (a name its spec does not hold is added
        after the others)."""
        self._hear()
        index = next((i for i, stage in enumerate(self._stages) if stage.name == name), None)
        if index is None:
            self._stages.append(Stage(name))
            index = len(self._stages) - 1
        self._begin(index)

    def stopping(self, on: bool) -> None:
        """A stop was asked for (True), or withdrawn (False)."""
        if self._state in ("starting", "running", "stopping"):
            self._state = "stopping" if on else "running"

    def trying(self, on: bool) -> None:
        """The run failed and waits to be tried again (True), or its next try has begun (False). While it waits
        nothing computes, so no silence is said; its next try is heard from the moment it begins."""
        if on and self._state in ("starting", "running", "stopping"):
            self._state = "retrying"
            self._silence, self._silence_needs_you = None, False
        elif not on and self._state == "retrying":
            self._state = "running"
            self._heard = self._clock()

    def ended(self, outcome: str, *, kept_fit=None) -> None:
        """The run has ended: one of ``OUTCOMES``, with the kept training's note when the run kept one. A finished
        run's stages are all done but those passed over; after any end nothing begins or moves a stage."""
        if outcome not in OUTCOMES:
            raise ValueError(f"{outcome!r} is not how a run ends: {OUTCOMES}")
        self._state, self._outcome, self.kept_fit = "ended", outcome, kept_fit
        self._silence, self._silence_needs_you = None, False
        if outcome == "finished":
            latest = max(self._began, default=-1)
            self._done.update(index for index in range(len(self._stages)) if index in self._began or index > latest)

    # ── read-outs ──
    @property
    def state(self) -> str:
        """"starting" until the run's first line or row, then "running", "stopping" while a stop is asked for,
        "retrying" while it waits to be tried again, and "ended"."""
        return self._state

    @property
    def outcome(self) -> str | None:
        """How the run ended, one of ``OUTCOMES``, or None while it runs."""
        return self._outcome

    @property
    def stage(self) -> str | None:
        """The name of the stage the run is in, or None before its first."""
        return None if self._current is None else self._stages[self._current].name

    def now(self) -> datetime:
        """The moment now, on the run's clock."""
        return self._clock()

    def stop_bound(self) -> str | None:
        """How long a stop asked for may take to be taken, in words ("74 seconds"): for a training on sets of
        recordings, the pace of its passes, a stop being taken as the pass in progress ends; None while no pace is
        known, and for any other run."""
        if not self.spec.members:
            return None
        pace = self._pass_seconds(self._member)
        return None if pace is None else pass_pace_words(pace)

    def sentence(self) -> str:
        """The one sentence that says where the run stands."""
        who = f"{self.spec.word} {self.spec.name}".strip()
        if self._state == "ended":
            return _ENDED_SENTENCES[self._outcome].format(who=who)
        if self.spec.members:
            return self._set_sentence(who)
        if self._state == "stopping":
            return "Stopping: takes effect at the run's next line of output."
        if self._current is not None:
            return f"{who} is running: {self._stages[self._current].name}."
        if _OWN in self._samples:
            return f"{who} is running: {self._own_count()}."
        return f"{who} is starting." if self._stages or self._state == "starting" else f"{who} is running."

    def stage_line(self) -> tuple[StageWord, ...]:
        """The run's stages with their markers and words; for a training on sets of recordings, each training, named
        by its number when it is one of an average, and the averaging last, the training in progress said with its
        pass."""
        if self.spec.members:
            return self._set_stage_line()
        out = []
        latest = max(self._began, default=-1)
        for index, stage in enumerate(self._stages):
            if index not in self._began and latest > index:
                out.append(StageWord(stage.name, "none", "Off"))
            elif index not in self._began and index not in self._done:
                out.append(StageWord(stage.name, "later", "To come"))
            elif index in self._done or index < latest:
                out.append(StageWord(stage.name, "done", "Done"))
            elif self._state == "ended":
                out.append(StageWord(stage.name, "half", _ENDED_WORDS.get(self._outcome, "Done")))
            else:
                out.append(StageWord(stage.name, "now", "Now"))
        return tuple(out)

    def axis(self) -> AxisTimes | None:
        """The time axis of the stage running, or of the count of a run with no stages, from the run's start; None
        when there is none (the stage counts nothing, it is done, or the run has ended)."""
        if self._state == "ended":
            return None
        now = self._clock()
        if self.spec.members:
            return self._set_axis(now)
        if self._current is None:
            if self._stages or _OWN not in self._samples:
                return None
            return self._counted_axis(_OWN, self.started, now)
        if self._current in self._done or self._stages[self._current].counts is None:
            return None
        return self._counted_axis(self._current, self._began[self._current], now)

    def messages(self) -> tuple[Message, ...]:
        """The messages, newest first: a silence while it lasts, then the newest of the rest."""
        return ((self._silence,) if self._silence is not None else ()) + tuple(m for _, m in self._kept)

    def needs_you(self) -> str | None:
        """Why the run needs someone now, or None: a silence long past its pace."""
        if self._silence_needs_you and self._silence is not None:
            return self._silence.sentence
        return None

    def passes(self) -> tuple[PassRecord, ...]:
        """The passes read so far of the training in progress, of a training on sets of recordings, in order (of the
        last training once the averaging has begun); none for any other run."""
        return tuple(self._passes.get(self._member, ()))

    def passes_read(self) -> int:
        """How many passes of a training on sets of recordings this run has read, over all its trainings."""
        return sum(len(records) for records in self._passes.values())

    def best_pass(self) -> int | None:
        """The best pass so far of the training in progress: the newest whose validation loss was the best so far, or,
        before any here, the pass its resume names as its best; None when none is known."""
        for record in reversed(self._passes.get(self._member) or ()):
            if record.improved:
                return record.number
        resumed = self._member_resumed.get(self._member)
        if resumed is not None and resumed[1] is not None:
            return resumed[0] - resumed[1]
        return None

    def member(self) -> int:
        """The training of an average in progress, counted from one (the last once the averaging has begun); 0 for a
        run that is no training on sets of recordings."""
        return self._member

    def pass_reached(self) -> int | None:
        """The last pass the training in progress ended: its newest pass read, or, before any here, the pass its
        resume began after; None before either."""
        records = self._passes.get(self._member)
        if records:
            return records[-1].number
        return self._resumed_after(self._member) or None

    def saved_pass(self) -> int | None:
        """The last saved pass of the training in progress: the one a stop keeps it to; None before its first."""
        return self._member_saved.get(self._member)

    def earlier_best(self) -> tuple[int, float] | None:
        """The training of this run before the one in progress that reached the lowest best validation loss, and that
        loss, as its passes said them; None when no earlier training's pass was read."""
        bests = [(records[-1].best, number) for number, records in self._passes.items()
                 if number < self._member and records and math.isfinite(records[-1].best)]
        if not bests:
            return None
        loss, number = min(bests)
        return number, loss

    def members(self) -> tuple[MemberStrip, ...]:
        """Each training of an averaged training on sets of recordings, in order, as its strip shows it
        (``MemberStrip``): those before the training in progress done, the one in progress now, those after it to come;
        once the run has ended, the one it ended in by how it ended (all done when it finished) and those after it not
        made. Empty for any other run."""
        count = self.spec.members
        if not count:
            return ()
        now, out = self._clock(), []
        dues = self._dues(now)
        for number, (due_from, due_by) in zip(range(1, count + 1), dues):
            records = self._passes.get(number) or []
            word = self._member_word(number)
            pace = self._pass_seconds(number) if word != "To come" else None
            passes = (records[-1].number if records else
                      self._resumed_after(number) if number in self._member_began else None)
            stopped = self._member_stop.get(number)
            stopped_on = None if stopped is None else SET_STOPPED_ON.get(stopped, stopped).format(
                number_text(self.spec.patience or 0))
            strip = MemberStrip(number, word, passes, self._member_began.get(number),
                                self._member_ended.get(number), pace, stopped_on,
                                due_from if word in ("Now", "To come") else None,
                                due_by if word in ("Now", "To come") else None)
            out.append(replace(strip, **self._strip_words(strip, now, dues[number - 2][1] if number > 1 else None)))
        return tuple(out)

    def averaging(self) -> tuple[str, str, str] | None:
        """The averaging of an averaged training, as its strip shows it after the trainings: its word (one of
        ``MEMBER_MARKERS``), its words ("a few minutes" while it is to come or in progress), and the line under them,
        what it makes and, until it is made, when the average should be saved; None for one training, which writes its
        own posterior, and for any other run."""
        count = self.spec.members
        if count < 2:
            return None
        trainings = f"The {number_text(count)} trainings"
        if self._averaged or self._outcome == "finished":
            return "Done", "", f"{trainings} are averaged into one posterior."
        if self._state == "ended":
            return "Not made", "", f"The average of the {number_text(count)} trainings is not made."
        now = self._clock()
        begins = self._averaging if self._averaging is not None else self._dues(now)[-1][1]
        saved = "" if begins is None else f", saved by about {date_text(begins + timedelta(seconds=AVERAGING_S), now)}"
        if self._averaging is not None:
            return "Now", AVERAGING_TEXT, f"{trainings} are being averaged into one posterior{saved}."
        return "To come", AVERAGING_TEXT, f"{trainings} are averaged into one posterior{saved}."

    def now_line(self) -> str:
        """The line above an averaged training's strips while it runs: the moment, how long the run has run and where it
        is ("Now: Tue 8 Dec, 14:02, running 6 hours 52 minutes; training 2 of 3, pass 41"); "" for any other run, and
        once the run has ended."""
        if not self.spec.members or self._state == "ended":
            return ""
        now = self._clock()
        said = f"Now: {date_text(now, now)}, running {duration_text((now - self.started).total_seconds())}"
        doing = self._set_doing()
        return said if doing == "Running" else f"{said}; {doing[:1].lower()}{doing[1:]}"

    def doing(self) -> str:
        """The stage the run is in, in a few words, as the foot of the rail says it: the name of its stage, the count
        of a run with no stage as its sentence says it ("12 of 25", "1,200 of 4,000 samples"), or "Running" while the
        sentence says no more than that the run is running; a training on sets of recordings by the training in
        progress and its pass ("Training 2 of 3, pass 41"), or "Averaging the trainings"."""
        if self.spec.members:
            return self._set_doing()
        if self._current is not None:
            return self._stages[self._current].name
        if _OWN in self._samples:
            return self._own_count()
        return "Running"

    def stages_begun(self) -> tuple[tuple[str, datetime], ...]:
        """Each stage the run has begun, by its name, with the moment it began, in the order they began."""
        return tuple((self._stages[index].name, moment)
                     for index, moment in sorted(self._began.items(), key=lambda pair: pair[1]))

    def began_after_first(self) -> bool:
        """Whether a stage after the run's first has begun."""
        return any(index > 0 for index in self._began)

    # ── reading a line ──
    def _take(self, reading: readings.Reading) -> None:
        name, values = reading.name, reading.values
        for index, stage in enumerate(self._stages):
            if name in stage.begins and index not in self._began and (self._current is None
                                                                       or index > self._current):
                self._begin(index)
                break
        if self.spec.members or name.startswith("sets_"):
            self._take_set(name, values)

    def _take_set(self, name: str, values: dict) -> None:
        """A line of a training on sets of recordings: a training of an average begun, the one before it then ended;
        a training's start, a pass, its resume, its end; a pass saved; the averaging begun, and the average written."""
        now = self._clock()
        member = self._member or 1
        if name == "sets_member":
            if member in self._member_began and member not in self._member_ended and values["member"] != member:
                self._member_ended[member] = now
            self._member = values["member"]
            self._first_member = self._first_member or self._member
            self._member_began.setdefault(self._member, now)
        elif name in ("sets_training", "sets_training_resumed"):
            self._member = member
            self._first_member = self._first_member or member
            self._member_began.setdefault(member, now)
        elif name == "sets_pass":
            self._first_member = self._first_member or member
            self._member_began.setdefault(member, now)
            records = self._passes.setdefault(member, [])
            if records and records[-1].number >= values["passes"]:
                del records[:]                       # a try resumed from an earlier pass: the passes after it go
            earlier = records[-1].best if records else None
            improved = (values["best"] < earlier) if earlier is not None else (
                values["validation_loss"] == values["best"])
            records.append(PassRecord(values["passes"], values["training_loss"], values["validation_loss"],
                                      values["best"], values["minutes"], now, improved))
        elif name == "sets_resuming":
            since = _SINCE.search(values["progress"])
            self._member_resumed[member] = (values["passes"], None if since is None else int(since.group(1)))
            self._member_saved[member] = values["passes"]
            records = self._passes.get(member)
            if records:
                records[:] = [record for record in records if record.number <= values["passes"]]
        elif name == "sets_stopped":
            self._member_stop[member] = values["how"]
            self._member_ended.setdefault(member, now)
        elif name in ("fit_saved", "fit_stopped_kept", "fit_stopped_not_saved_here"):
            self._member_saved[member] = values["passes"]
        elif name in ("sets_averaging", "sets_averaging_unnamed"):
            if member in self._member_began:
                self._member_ended.setdefault(member, now)
            self._averaging = now
        elif name == "sets_average_written":
            self._averaged = True

    def _say(self, text: str, level: str, reading) -> None:
        """A message, when the line is one: a warning or an error, in the window's own words where its row has
        them and from the engine as written where it has none, or a line of information its row makes one."""
        row = None if reading is None else next(r for r in readings.ROWS if r.name == reading.name)
        if level in ("warning", "error"):
            kind = "err" if level == "error" else "warn"
        elif level == "info" and row is not None and row.message == "information":
            kind = "info"
        else:
            return
        if reading is not None and reading.name == "sets_pass":
            key, count = "sets_pass", 1   # one message, the newest pass's: its number says how many
            best = self.best_pass()
            sentence = (readings.sentence(reading, given={"best_pass": best}) if best is not None
                        else f"Pass {number_text(reading.values['passes'])} ended.")
        else:
            sentence = None if row is None else readings.sentence(reading)
            if sentence is None:
                line = text.strip()
                sentence = f"From the engine: {line}" + ("" if line.endswith((".", "!", "?", "…")) else ".")
            key = _DIGITS.sub("#", sentence)   # differing only in their numbers: one message, counted
            if row is not None and row.name.startswith("sets_"):
                key = sentence                     # each training's lines its own: only the same words are counted
            count = 1 + next((m.count for k, m in self._kept if k == key), 0)
        self._kept = [(key, Message(kind, sentence, self._clock(), count))] + [(k, m) for k, m in self._kept
                                                                                 if k != key]
        del self._kept[MESSAGES_KEPT:]

    # ── the stages ──
    def _begin(self, index: int) -> None:
        if index in self._began or self._state == "ended":
            return
        for earlier in self._began:
            if earlier < index:
                self._done.add(earlier)
        self._began[index] = self._clock()
        if self._current is None or index > self._current:
            self._current = index
        if self._state == "starting":
            self._state = "running"

    def _close(self, index: int | None, *, begin: bool = False) -> None:
        """A stage is done, begun first when ``begin``; once the run has ended nothing moves."""
        if index is None or self._state == "ended":
            return
        if begin:
            self._begin(index)
        self._done.add(index)

    def _hear(self) -> None:
        self._heard = self._clock()
        self._silence, self._silence_needs_you = None, False
        if self._state == "starting":
            self._state = "running"
        if (self._state in ("running", "stopping", "retrying") and not self._began and self._stages
                and not self._stages[0].begins):
            self._begin(0)                  # with the run's first output, a stop already asked for or not

    def _counted_by(self, counts) -> int | None:
        """The stage a count belongs to: the stage running, when it is counted so; else the first stage after it,
        not yet begun, that is. Two stages counted alike are counted in turn."""
        if self._current is not None and counts(self._stages[self._current]):
            return self._current
        return next((i for i, stage in enumerate(self._stages) if counts(stage) and i not in self._began
                     and (self._current is None or i > self._current)), None)

    # ── counts, paces and ends ──
    def _count_row(self, key, row) -> None:
        found = _DONE_OF.match(row.stats or "")
        if found is None:
            return
        if key != _OWN:
            self._begin(key)
        self._add_sample(key, int(found.group(1)), int(found.group(2)))

    def _add_sample(self, key, done: int, total: int) -> None:
        self._totals[key] = total
        samples = self._samples.setdefault(key, [])
        if not samples or samples[-1][1] != done:
            samples.append((self._clock(), done))

    def _own_count(self) -> str:
        """How far a run that counts itself is, as its sentence says it after "is running: ": "12 of 25"."""
        done, total = self._numbers(_OWN)
        return f"{number_text(done)} of {number_text(total)}"

    def _numbers(self, key) -> tuple[int, int | None]:
        """``(done, total)`` of a counted stage, or of the run's own count, from its row."""
        samples = self._samples.get(key) or []
        return (samples[-1][1] if samples else 0), self._totals.get(key)

    def _pace(self, key) -> float | None:
        """Seconds per count over the newest ``PACE_BATCHES`` once enough are timed (``_timed``); None before."""
        samples = self._samples.get(key) or []
        if samples and samples[-1][1] - samples[0][1] >= self._timed(key):
            last_at, last = samples[-1]
            first_at, first = next((at, done) for at, done in samples if done >= last - PACE_BATCHES)
            if last > first:
                return (last_at - first_at).total_seconds() / (last - first)
        return None

    def _timed(self, key) -> int:
        """The steps a count times before its own pace is taken: ``TIMED_BATCHES``, or the count's total divided by
        ``SHORT_COUNT_PARTS`` when that is fewer, ``SHORT_COUNT_LEAST`` at the least."""
        total = self._totals.get(key)
        if not total:
            return TIMED_BATCHES
        return min(TIMED_BATCHES, max(SHORT_COUNT_LEAST, total // SHORT_COUNT_PARTS))

    def _counted_axis(self, key, start: datetime, now: datetime) -> AxisTimes:
        """The axis of a count: firm, now plus what is left at its own pace, or no end while too few of its steps are
        timed."""
        done, total = self._numbers(key)
        pace = self._pace(key)
        if total is None or pace is None:
            return AxisTimes(start, now, None, None, "No end time yet: the first steps are being timed.", "")
        end = now + timedelta(seconds=(total - done) * pace)
        return AxisTimes(start, now, end, end, "", "")

    # ── a training on sets of recordings ──
    def pass_seconds(self) -> float | None:
        """The seconds a pass of the training in progress takes, as its page says it and its history keeps it; None
        when none is known."""
        return self._pass_seconds(self._member)

    def _pass_seconds(self, member: int) -> float | None:
        """The seconds a pass of the training ``member`` takes, from the minutes its lines say it had run, which the
        trainer counts from its pass 0 over every process that trained it and writes to a tenth: over its newest
        ``FIT_PACE_RECORDS`` passes once this run has read more than that many, else from its pass 0, so that a tenth
        of a minute weighs least; before its first, the pace of the training before it in this run; None when none is
        known."""
        records = self._passes.get(member) or []
        if len(records) > FIT_PACE_RECORDS:
            first, last = records[-FIT_PACE_RECORDS - 1], records[-1]
            if last.number > first.number and last.minutes > first.minutes:
                return (last.minutes - first.minutes) * 60.0 / (last.number - first.number)
        if records and records[-1].minutes > 0 and records[-1].number > 0:
            return records[-1].minutes * 60.0 / records[-1].number
        earlier = [number for number, held in self._passes.items() if number < member and held]
        return self._pass_seconds(max(earlier)) if earlier else None

    def _member_word(self, number: int) -> str:
        """The word of the strip of the training ``number``: done before the training in progress, or once the run
        finished; the one in progress now, or, once the run has ended, by how it ended; those after it to come, and once
        the run has ended without finishing, not made."""
        if self._outcome == "finished" or number < self._member:
            return "Done"
        if number > self._member:
            return "Not made" if self._state == "ended" else "To come"
        if self._averaging is not None:
            return "Done"
        return _ENDED_WORDS.get(self._outcome, "Done") if self._state == "ended" else "Now"

    def _dues(self, now: datetime) -> list:
        """The earliest and the latest end of each training, in order: a training done has none; the training in
        progress ends at the latest at its time limit (the pass that crosses it ended) or at its pass limit, at the
        earliest once its patience runs out from its best pass, both at its pace; each training after it takes at
        most its time limit, at least its patience's passes. None where not known."""
        out, before_from, before_by = [], None, None
        wall = self.spec.facts.get("wall_s")
        wall = float(wall) if isinstance(wall, (int, float)) and not isinstance(wall, bool) and wall > 0 else None
        patience, limit = self.spec.patience or 0, self.spec.epoch_limit
        pace = self._pass_seconds(self._member)
        for number in range(1, self.spec.members + 1):
            word = self._member_word(number)
            if word not in ("Now", "To come"):
                out.append((None, None))
                continue
            if word == "Now":
                records = self._passes.get(number) or []
                if records:
                    newest = records[-1]
                    began = newest.at - timedelta(minutes=newest.minutes)
                    best = self.best_pass() or newest.number
                    due_by = None if wall is None else began + timedelta(seconds=wall + (pace or 0))
                    if limit is not None and pace is not None:
                        capped = newest.at + timedelta(seconds=max(0, limit - newest.number) * pace)
                        due_by = capped if due_by is None else min(due_by, capped)
                    due_from = (None if pace is None else
                                newest.at + timedelta(seconds=max(0, patience - (newest.number - best)) * pace))
                else:
                    began = self._member_began.get(number, self.started)
                    due_by = None if wall is None else began + timedelta(seconds=wall + (pace or 0))
                    due_from = None if pace is None else began + timedelta(seconds=(patience + 1) * pace)
            else:
                due_by = (None if wall is None or before_by is None else
                          before_by + timedelta(seconds=wall + (pace or 0)))
                due_from = (None if pace is None or before_from is None else
                            before_from + timedelta(seconds=(patience + 1) * pace))
            if due_from is not None and due_by is not None:
                due_from = min(due_from, due_by)
            out.append((due_from, due_by))
            before_from, before_by = due_from, due_by
        return out

    def _strip_words(self, strip: MemberStrip, now: datetime, before: datetime | None = None) -> dict:
        """What the strip of a training says: a training done its passes and what stopped it, or that it finished
        before this run; the one in progress its pass, how long it has run and its pace, and when it should end; one
        to come how long it may take, and when it begins (as the training before it ends, at the latest ``before``) and
        should end; one the run's end left as it was, its passes."""
        if strip.word == "Done":
            if strip.passes is None:
                return {"words": "Finished before this run"}
            said = f"{_counted(strip.passes, 'pass')}"
            if strip.stopped_on is not None:
                said += f"; stopped {'after' if 'passes with' in strip.stopped_on else 'at'} {strip.stopped_on}"
            return {"words": said}
        if strip.word == "To come":
            wall = self.spec.facts.get("wall_s")
            due = (f"when training {number_text(strip.number - 1)} ends, about {date_text(before, now)}; should end by "
                   f"about {date_text(strip.due_by, now)}" if before is not None and strip.due_by is not None
                   else _due_words(strip.due_from, strip.due_by, now))
            return {"words": (f"up to {duration_text(float(wall))}, from its own seed" if isinstance(wall, (int, float))
                              and not isinstance(wall, bool) and wall > 0 else "from its own seed"), "due": due}
        if strip.word == "Now":
            records = self._passes.get(strip.number) or []
            said = f"pass {number_text((records[-1].number if records else self._resumed_after(strip.number)) + 1)}"
            if records:
                ran = records[-1].minutes * 60.0 + (now - records[-1].at).total_seconds()
                said += f", {duration_text(ran)} in"
            if strip.seconds_a_pass is not None:
                said += f", about {pass_pace_words(strip.seconds_a_pass)} a pass"
            return {"words": said, "due": _due_words(strip.due_from, strip.due_by, now)}
        if strip.word == "Not made":
            return {"words": "not made"}
        return {"words": "no pass ended" if not strip.passes else f"{_counted(strip.passes, 'pass')} ended"}

    def _resumed_after(self, number: int) -> int:
        resumed = self._member_resumed.get(number)
        return 0 if resumed is None else resumed[0]

    def _who_trains(self) -> str:
        """The training in progress as a sentence names it: "Training 2 of 3", or "The training" alone."""
        if self.spec.members > 1:
            return f"Training {number_text(self._member)} of {number_text(self.spec.members)}"
        return "The training"

    def _pass_now(self) -> int:
        """The pass in progress of the training in progress: the one after its last ended."""
        records = self._passes.get(self._member) or []
        return (records[-1].number if records else self._resumed_after(self._member)) + 1

    def _set_sentence(self, who: str) -> str:
        if self._state == "stopping":
            if self._averaging is not None:
                return "Stopping: takes effect at the run's next line of output."
            bound = self.stop_bound()
            return "Stopping: takes effect when this pass ends" + (f", up to about {bound}." if bound else ".")
        if self._averaging is not None:
            return f"The {number_text(self.spec.members)} trainings are being averaged into one posterior."
        if self._first_member is None:
            return f"{who} is starting."
        if not self._passes.get(self._member):
            return f"{self._who_trains()} has begun; its pass {number_text(self._pass_now())} has not ended."
        patience = number_text(self.spec.patience or 0)
        return (f"{self._who_trains()} is in its pass {number_text(self._pass_now())}; it stops at its time limit or "
                f"when {patience} passes bring no improvement.")

    def _set_stage_line(self) -> tuple[StageWord, ...]:
        out = []
        for strip in self.members():
            name = f"Training {number_text(strip.number)}" if self.spec.members > 1 else "Training"
            if strip.word == "Done":
                word = "Done" if strip.passes is None else f"Done, {_counted(strip.passes, 'pass')}"
            elif strip.word == "Now":
                word = f"Now, pass {number_text(self._pass_now())}" + (
                    f", about {pass_pace_words(strip.seconds_a_pass)} a pass" if strip.seconds_a_pass is not None
                    else "")
            else:
                word = strip.word
            out.append(StageWord(name, MEMBER_MARKERS.get(strip.word, "half"), word))
        averaging = self.averaging()
        if averaging is not None:
            out.append(StageWord("Averaging", MEMBER_MARKERS.get(averaging[0], "half"), averaging[0]))
        return tuple(out)

    def _set_doing(self) -> str:
        if self._averaging is not None:
            return AVERAGING_DOING
        if self._first_member is None:
            return "Running"
        who = (f"Training {number_text(self._member)} of {number_text(self.spec.members)}"
               if self.spec.members > 1 else "Training")
        return f"{who}, pass {number_text(self._pass_now())}"

    def _set_axis(self, now: datetime) -> AxisTimes:
        """The axis of a training on sets of recordings: from the run's start to the average's due time, or the one
        training's, its earliest the last training's earliest end."""
        due_from, due_by = self._dues(now)[-1]
        if self.spec.members > 1:
            due_by = None if due_by is None else due_by + timedelta(seconds=AVERAGING_S)
        if self._averaging is not None:
            due_from, due_by = None, self._averaging + timedelta(seconds=AVERAGING_S)
        unknown = "" if due_by is not None else "No end time yet: no time limit was given."
        return AxisTimes(self.started, now, due_from, due_by, unknown, "")

def pass_pace_words(seconds: float) -> str:
    """A pass's time: whole seconds under ten minutes ("74 seconds"), else as an epoch's is written ("63 minutes")."""
    if seconds < 600:
        count = max(1, round(seconds))
        return f"{count} second{'' if count == 1 else 's'}"
    return _pace_words(seconds)


def _counted(count: int, unit: str) -> str:
    """``count`` of ``unit``: "1 pass", "300 passes"."""
    return f"{number_text(count)} {unit}{'' if count == 1 else 'es' if unit.endswith('s') else 's'}"


def _due_words(due_from: datetime | None, due_by: datetime | None, now: datetime) -> str:
    """When a training should end, as its strip says it: between two moments, by one, or nothing when none is
    known."""
    if due_by is None:
        return ""
    if due_from is None or due_from >= due_by:
        return f"should end by {date_text(due_by, now)}"
    return f"should end between {date_text(due_from, now)} and {date_text(due_by, now)}"


def _pace_words(seconds: float) -> str:
    """A pace's time: whole seconds under a minute, else whole minutes ("63 minutes")."""
    if seconds < 59.5:
        count, unit = max(1, round(seconds)), "second"
    else:
        count, unit = round(seconds / 60), "minute"
    return f"{count} {unit}{'' if count == 1 else 's'}"


def _quiet_words(seconds: float) -> str:
    """A silence's length: whole minutes under an hour, one at the least and 59 at the most; as a length is written
    above."""
    if seconds < 3600:
        minutes = min(59, max(1, round(seconds / 60)))
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    return duration_text(seconds)
