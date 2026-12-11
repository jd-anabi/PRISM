"""A run as the window reads it: its state, its sentence, its stage line, when it should end, its health and its
messages, all read from the lines and the progress rows the run writes, with no window and no thread.

The model is fed what the run's streams carry (``feed`` with its lines, ``rows`` with its progress rows) and the
solver's step count (``solver``), and is asked to look at the time (``tick``); every moment it holds is read from
the clock it is handed, which gives local time with its zone, so nothing here waits and a test drives a run of days
in a moment. It imports neither the toolkit nor the engine nor the engine's settings: a progress row is read by its
attributes, and the solver's count is handed in.

What the page knows and the run does not (its word and name, its stages, the patience and the epoch limit it was
started with) is the run's ``RunSpec``; what the shell reads of a run is its ``RunStatus``.

A training on sets of recordings (``RunSpec.members`` above nought) says no stage: it is read by its own lines, each
training of an average in turn (``members``), each pass of the training in progress (``passes``), never as an epoch,
and the averaging last (``averaging``).
"""
import math
import re
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from .. import check_readings
from ..texts import date_text, duration_text, number_text
from . import readings
from .questions import TRAINING_WORDS

#: The batches the simulation's pace is measured over, the newest of this try.
PACE_BATCHES = 200
#: The batches a simulation times before its own pace is taken over the history's estimate.
TIMED_BATCHES = 20
#: Any other count is timed over its total divided by SHORT_COUNT_PARTS when that is fewer than TIMED_BATCHES, and
#: over SHORT_COUNT_LEAST steps at the least: a study of eight points gets its end time from its third.
SHORT_COUNT_PARTS = 4
SHORT_COUNT_LEAST = 2
#: The epochs whose median time is the fit's pace.
FIT_PACE_RECORDS = 10
#: Seconds with no line and no step of the solver after which the run says so.
SILENCE_ATTENTION_S = 45.0
#: Seconds of such a silence, outside the fit, after which the run needs someone.
SILENCE_NEEDS_YOU_S = 600.0
#: The messages the page keeps, the newest.
MESSAGES_KEPT = 50
#: The share of failed simulations up to which their count reads "Fine".
FAILED_FINE = 0.01
#: Where the fit's expected epochs come from when its page was given the number; filled with the number.
TYPED_EPOCHS_TEXT = "about {0} epochs: the number given on the Training page"
#: How long the average of an averaged training takes once its last training is written, as its axis allows for
#: it: a few minutes; and how its strip says it.
AVERAGING_S = 300.0
AVERAGING_TEXT = "a few minutes"
#: What stopped a training on sets of recordings, as its strip says it, by the trainer's own word for it, the
#: patience filled in; a word not here is said as the trainer wrote it.
SET_STOPPED_ON = {"patience": "{} passes with no improvement", "wall_clock": "its time limit",
                  "max_passes": "its pass limit"}
#: The word of a training's strip, or of the averaging's, by its state, with its marker.
MEMBER_MARKERS = {"Done": "done", "Now": "now", "To come": "later", "Stopped": "half", "Failed": "err",
                  "Not seen to end": "half", "Not made": "none"}
#: The health table's row of the unusable driven recordings, and why the run needs someone while the comparison with
#: the audit is beyond its last band and unanswered.
UNUSABLE_MEASURE = "Unusable driven recordings"
COMPARISON_NEEDS_YOU = "The comparison with the audit needs an answer."
#: The two answers to that comparison.
ANSWERS = ("accepted", "keep_training")

STATES = ("idle", "starting", "running", "stopping", "retrying", "ended", "not_seen", "acknowledged")
OUTCOMES = ("finished", "stopped", "failed", "not seen to end")
#: The progress row that counts a training's simulation.
SIMULATION_ROW = "Generating training data"
#: What the model itself says when a record of the fit shows that the fit has ended: its count since the best
#: has reached the patience, or its epoch is the limit plus one. A stage may begin with it.
FIT_ENDED = "fit_ended"
#: The opening word of a message of each kind.
LEADS = {"warn": "Attention", "err": "Error", "info": "Information"}

_ENDED_WORDS = {"stopped": "Stopped", "failed": "Failed", "not seen to end": "Not seen to end"}
_ENDED_SENTENCES = {"finished": "{who} finished.", "stopped": "{who} was stopped.", "failed": "{who} failed.",
                    "not seen to end": "{who} was not seen to end."}
_ROTATION_WORDS = {"reused": "Reused from the saved simulation set", "parent": "The parent posterior's"}
_COUNTER = re.compile(r"Training neural network\. Epochs trained: (\d+)")
_SINCE = re.compile(r"(\d+) passes since the best")      # in a resumed training's line, when a loss was finite
_DONE_OF = re.compile(r"\s*(\d+)/(\d+)")
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_OWN = "own"        # the samples of a run counted by its driving row, not by a stage


@dataclass(frozen=True)
class Said:
    """What a stage says in place of its name between two of its run's lines: from each line the reading ``after``
    reads to the next the reading ``until`` reads, ``words``, with ``{done}`` how many lines ``after`` reads have come
    so far and ``{of}`` the size its check's run was handed under the name ``of`` (its stage's name is said while that
    size is no whole number)."""
    after: str
    until: str
    words: str
    of: str


@dataclass(frozen=True)
class Stage:
    """One stage of a run: its name ("Simulation"), the readings that begin it (none: it begins with the run), what
    counts it, a progress row's description or a reading's name ("Generating training data", "fit_epoch"), and what it
    says in place of its name between two of its run's lines (None for nothing)."""
    name: str
    begins: tuple[str, ...] = ()
    counts: str | None = None
    said: Said | None = None


@dataclass(frozen=True)
class RunSpec:
    """What a page knows of the run it starts and the run does not say: its word and name, its place, its stages,
    whether it only loads a record, what it writes, whether it has a simulation set to continue, the patience, the
    epoch limit and the expected epochs it was started with, how it stops, and the call itself, for a try again.
    ``plan`` and ``settings`` are what its history keeps of what it was started with, as its page hands them (None
    until a page hands them), made plain at its start; ``check``, for a check's run, which check and at what sizes
    (``{"key", "sizes"}``, names and numbers), which its history keeps with how long it took and each of its stages,
    made plain at its start too. ``facts`` are what a pace and the expected epochs are looked up
    by ("model", "observation": the kind of observation, "narrowed", "network": hidden features and transforms), and
    what is known before the run says it ("rotated": False for a training with no rotation; "memory_limit": the graphics
    card's limit in GiB; "memory_source": where that limit was set, as the history keeps it; "computer": this computer's
    name; "cadence": the batches between two saves of a simulation set the run continues; "keeps_nothing": True for a
    check that keeps nothing but its result, whose training is never kept and is not said to be; "stop_keeps" and
    "stop_answer": what a stop of a check keeps and the words of its stop's other answer, where its page knows them to
    differ from every check's (the pass rule's checks write their records as each finishes); "uncompared": True for
    a run read back from a history that kept no comparison with the audit, as every history written before runs kept
    one: its total is said, not compared). ``members``: the trainings an averaged training on sets of recordings trains
    in turn, 0 for any other run."""
    word: str
    place: tuple[str, str | None]
    name: str = ""
    stop_button: str = ""
    stages: tuple[Stage, ...] = ()
    loads_only: bool = False
    keeps_files: bool = True
    kinds: tuple[str, ...] = ()
    records: tuple[str, ...] = ()
    simulation_set: bool = False
    patience: int | None = None
    epoch_limit: int | None = None
    expected_epochs: int | None = None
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
    continue_from: int | None = None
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
class HealthRow:
    """One line of the training's health: what is measured, its number now, and its state."""
    measure: str
    now: str
    state: str


@dataclass(frozen=True)
class Message:
    """One message: its kind (a marker: "warn", "err", "info"), its sentence, when it was last said, how many lines
    it stands for, and whether its sentence says that count itself, so that nothing else says it again."""
    kind: str
    sentence: str
    when: datetime
    count: int
    count_said: bool = False


@dataclass(frozen=True)
class Masked:
    """The first total of unusable driven recordings a training or a narrowing round says, as the engine counts it:
    the ``unusable`` of the ``total`` driven recordings, over ``batches`` batches, of the ``scope`` it names (whole
    as written, a semicolon of its own among it), and the share across its batches, the lowest, the highest and the
    median, in per cent (None for a total that counted none); a total that counted none, nought of nought over nought
    batches."""
    unusable: int
    total: int
    batches: int
    scope: str
    low: float | None = None
    high: float | None = None
    median: float | None = None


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
    """The progress row that measures the run: the largest total among the rows that can measure anything, the
    solver's own row left out (its total is in the tens of thousands and would win every time), a tie going to the
    deeper row. None when no row can measure."""
    return max((row for row in rows if row.informative and not row.is_solver),
               key=lambda row: (row.total, row.row), default=None)


def fit_counter(rows) -> int | None:
    """The epochs the training library's own counter row says it has trained, or None when no row is that
    counter. Its counter row is the fit's only sign when the library writes no record per epoch."""
    for row in rows:
        found = _COUNTER.fullmatch(row.desc.strip())
        if found is not None:
            return int(found.group(1))
    return None


def moved(before: int, after: int) -> bool:
    """Whether the solver's step count moved between two readings: a sign of life, printing or not."""
    return after > before


class RunModel:
    """One run, as its lines and rows tell it. Fed on the window's thread; every moment from ``clock``."""

    def __init__(self, spec: RunSpec, *, clock: Callable[[], datetime],
                 estimate: Callable[[str, dict], tuple[float, str] | None] | None = None,
                 expected: tuple[int, str] | None = None) -> None:
        self.spec = spec
        self._clock = clock
        self._estimate = estimate
        self._estimates: dict = {}
        if spec.expected_epochs:                    # a number typed on the page wins over the last training's
            expected = (spec.expected_epochs, TYPED_EPOCHS_TEXT.format(spec.expected_epochs))
        self._expected = expected
        self.started = clock()
        self.kept_fit = None
        self._state, self._outcome = "starting", None
        self._heard = self.started
        self._steps: int | None = None
        self._stages = list(spec.stages)
        self._began: dict[int, datetime] = {}
        self._done: set[int] = set()
        self._current: int | None = None
        self._rows: tuple = ()
        self._samples: dict = {}            # a counted stage's index, or _OWN: [(when, done)]
        self._totals: dict = {}             # the same keys: the total counted to
        self._budget: dict | None = None
        self._folder: str | None = None
        self._every: int | None = None
        self._resumed_at: int | None = None
        self._rotation: str | None = None
        self._not_needed = False
        self._records: dict[int, EpochRecord] = {}
        self._counter: list[tuple[datetime, int]] = []
        self._resumed_fit: tuple[int, int | None] | None = None     # the pass resumed after, its count since the best
        self._fit_ended_after: int | None = None
        self._fit_ended_by: str | None = None
        self._failed: tuple[int, int] | None = None
        # Each try of a run counts its failed simulations from nought, as the engine does in each of its calls: the
        # counts of the tries before the one in progress, summed; whether a try after the first has begun; and the
        # batch the run's first try resumed its simulation set at, which the run's count is since.
        self._tries_failed: tuple[int, int] | None = None
        self._again = False
        self._first_resumed_at: int | None = None
        self._earlier: tuple[tuple[int, int], ...] | None = None
        self._masked: Masked | None = None
        self._compared = None                # the comparison with the audit, made once at the first total
        self._answers: dict = {}             # each answer to it, by its name, with when it was given
        self._chi_seen = False
        self._heard_lines: dict[str, int] = {}   # how many lines each reading has read
        self._saying = False                 # the stage in progress says its words in place of its name
        self._peak: float | None = None
        self._card: float | None = None
        self._memory_trouble = False
        self._split: set[int] = set()
        self._saved: int | None = None
        self._save_failed = False
        self._saving_shown = False
        self._not_saved = False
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
    def set_earlier(self, earlier: tuple[tuple[int, int], ...]) -> None:
        """The failed and the simulated counts of every earlier run of this run's simulation set, oldest first:
        the failed simulations are then counted over all of them."""
        self._earlier = tuple((int(bad), int(rows)) for bad, rows in earlier)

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
        ``informative``, ``is_solver``)."""
        self._rows = tuple(rows)
        self._hear()
        descs = {row.desc.strip(): row for row in self._rows}
        counted = self._counted_by(lambda stage: stage.counts in descs)
        if counted is not None:
            self._count_row(counted, descs[self._stages[counted].counts])
        elif not self._stages and driving_row(self._rows) is not None:
            self._count_row(_OWN, driving_row(self._rows))
        epochs = fit_counter(self._rows)
        if epochs is not None:
            fit = self._kind_index("fit")
            if fit is not None:
                self._begin(fit)
            if not self._counter or self._counter[-1][1] != epochs:
                self._counter.append((self._clock(), epochs))
        for row in self._rows:
            reading = readings.read(row.desc, "info")
            if reading is not None and reading.name == "sbi_converged":
                self._take(reading)

    def solver(self, steps: int) -> None:
        """The solver's step count now; a count that moved is a sign of life."""
        if self._steps is not None and moved(self._steps, steps):
            self._hear()
        self._steps = steps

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
        elif self._in_fit():
            epoch = self._epoch_seconds()
            if epoch is not None and quiet >= 2 * epoch:
                kind, sentence = "warn", f"No output for {words}, twice as long as the last epoch took."
                self._silence_needs_you = True
            else:
                kind, sentence = "info", f"No output for {words}. This is normal during an epoch."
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
        nothing computes, so no silence is said; its next try is heard from the moment it begins, and counts its failed
        simulations from nought, the run's count kept over every try (``failed``)."""
        if on and self._state in ("starting", "running", "stopping"):
            self._state = "retrying"
            self._silence, self._silence_needs_you = None, False
        elif not on and self._state == "retrying":
            self._state = "running"
            self._heard = self._clock()
            if not self._again:
                self._again, self._first_resumed_at = True, self._resumed_at
            if self._failed is not None:
                bad, made = self._tries_failed or (0, 0)
                self._tries_failed, self._failed = (bad + self._failed[0], made + self._failed[1]), None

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

    def stage_kind(self) -> str | None:
        """What the stage the run is in is: "rotation", "simulation", "fit" or "saving" (the saving of the
        posterior), read off what begins and counts it; None before the run's first stage and for a stage of another
        kind of run."""
        return self._kind_of(self._current)

    def now(self) -> datetime:
        """The moment now, on the run's clock."""
        return self._clock()

    def stop_bound(self) -> str | None:
        """How long a stop asked for during the fit may take to be taken, in words ("63 minutes"): the fit's pace, as
        the stage line says it; for a training on sets of recordings, the pace of its passes, a stop being taken as
        the pass in progress ends; None while no pace is known."""
        if self.spec.members:
            pace = self._pass_seconds(self._member)
            return None if pace is None else pass_pace_words(pace)
        pace = self._epoch_pace()
        return None if pace is None else _pace_words(pace)

    def last_epoch_ends(self) -> datetime | None:
        """When the fit ends by itself if validation does not improve, while the epoch in progress may be its last:
        the newest epoch's count since the best is one short of the patience. None otherwise, and while no pace of
        the fit is known."""
        patience = self.spec.patience
        if not self._in_fit() or not self._records or not patience:
            return None
        newest, pace = self._records[max(self._records)], self._epoch_pace()
        if newest.since_best != patience - 1 or pace is None:
            return None
        return newest.at + timedelta(seconds=pace)

    def sentence(self) -> str:
        """The one sentence that says where the run stands."""
        who = f"{self.spec.word} {self.spec.name}".strip()
        if self._state == "ended":
            return _ENDED_SENTENCES[self._outcome].format(who=who)
        if self.spec.members:
            return self._set_sentence(who)
        kind = self._kind_of(self._current)
        if self._state == "stopping":
            if kind == "simulation":
                return "Stopping: the finished batches are being saved."
            if kind == "fit":
                bound = self.stop_bound()
                return "Stopping: takes effect when this epoch ends" + (f", up to about {bound}." if bound else ".")
            return "Stopping: takes effect at the run's next line of output."
        now = self._clock()
        if kind == "rotation":
            if self._rotation == "computing":
                return "The rotation is being computed before any simulation."
            return f"{who} is starting."
        if kind == "simulation":
            done, total = self._numbers(self._current)
            pace = self._pace(self._current)
            if total is None:
                return f"{who} is starting."
            if pace is None:
                return f"Simulating: batch {number_text(done)} of {number_text(total)}."
            end = now + timedelta(seconds=(total - done) * pace)
            return (f"Simulating: batch {number_text(done)} of {number_text(total)}, {pace:.1f} s per batch; the "
                    f"simulations should be done by {date_text(end, now)}.")
        if kind == "fit":
            return self._fit_sentence(now)
        if kind == "saving":
            return (f"The fit ended after {number_text(self._fit_ended_after or self._last_epoch())} epochs. The "
                    f"posterior is being saved.")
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
            kind = self._kind_of(index)
            passed = index not in self._began and latest > index
            if passed or (kind == "rotation" and self.spec.facts.get("rotated") is False):
                out.append(StageWord(stage.name, "none", "Off"))
            elif index not in self._began and index not in self._done:
                out.append(StageWord(stage.name, "later", "To come"))
            elif index in self._done or index < latest:
                out.append(StageWord(stage.name, "done", self._done_word(index, kind)))
            elif self._state == "ended":
                out.append(StageWord(stage.name, "half", _ENDED_WORDS.get(self._outcome, "Done")))
            else:
                pace = self._epoch_pace() if kind == "fit" else None
                out.append(StageWord(stage.name, "now",
                                     f"Now, about {_pace_words(pace)} per epoch" if pace is not None else "Now"))
        return tuple(out)

    def axis(self) -> AxisTimes | None:
        """The time axis of the stage running, or of the count of a run with no stages, from the run's start; None
        when there is none (the stage counts nothing and is not the fit, it is done, or the run has ended)."""
        if self._state == "ended":
            return None
        now = self._clock()
        if self.spec.members:
            return self._set_axis(now)
        if self._current is None:
            if self._stages or _OWN not in self._samples:
                return None
            return self._counted_axis(_OWN, self.started, now, "")
        if self._current in self._done:
            return None
        kind = self._kind_of(self._current)
        if kind == "fit":
            return self._fit_axis(now)
        if kind != "simulation" and self._stages[self._current].counts is None:
            return None
        return self._counted_axis(self._current, self._began[self._current], now,
                                  self._follows() if kind == "simulation" else "")

    def health(self) -> tuple[HealthRow, ...]:
        """The training's health, for a training or a narrowing round, which simulate training rows; nothing for any
        other run, a check's among them, whatever its lines say. The unusable driven recordings read as the comparison
        with the audit does, its sentence beside the measure ("Fine" where the comparison passes)."""
        if self.spec.word not in TRAINING_WORDS or not any(stage.counts == SIMULATION_ROW for stage in self._stages):
            return ()
        out = [self._failed_row()]
        if self.spec.facts.get("observation") == "chi" or self._chi_seen:
            compared, masked = self.comparison(), self._masked
            if compared is None and masked is not None:      # read back from a history that kept no comparison
                said = (f"{number_text(round(100.0 * masked.unusable / masked.total, 1))} %" if masked.total
                        else "None counted")
                out.append(HealthRow(UNUSABLE_MEASURE, said, "Not compared"))
            elif compared is None:
                out.append(HealthRow(UNUSABLE_MEASURE, "Counted when simulation ends", ""))
            else:
                said = compared.sentence.removeprefix(f"{UNUSABLE_MEASURE} ")
                out.append(HealthRow(UNUSABLE_MEASURE, said, "Fine" if compared.state == "Passed" else compared.state))
        out.append(self._memory_row())
        if self._saving_shown and not self._not_saved:
            if not self._save_failed:
                out.append(HealthRow("Training saved", f"after epoch {number_text(self._saved)}", "Fine"))
            elif self._saved is not None:
                out.append(HealthRow("Training saved", f"epoch {number_text(self._saved)}; the last save failed",
                                     "Look closer"))
            else:
                out.append(HealthRow("Training saved", "nothing kept yet; the last save failed", "Look closer"))
        return tuple(out)

    def messages(self) -> tuple[Message, ...]:
        """The messages, newest first: a silence while it lasts, then the newest of the rest."""
        return ((self._silence,) if self._silence is not None else ()) + tuple(m for _, m in self._kept)

    def needs_you(self) -> str | None:
        """Why the run needs someone now, or None: a silence long past its pace, or a comparison with the audit beyond
        its last band that has had no answer, while the run goes on and no stop is asked for. The window never stops
        the fit itself."""
        if self._silence_needs_you and self._silence is not None:
            return self._silence.sentence
        if self.comparison_asks():
            return COMPARISON_NEEDS_YOU
        return None

    def masked(self) -> Masked | None:
        """The first total of unusable driven recordings of a training or a narrowing round; None before it, and for
        any other run."""
        return self._masked

    def comparison(self) -> "check_readings.Comparison | None":
        """The first total of unusable driven recordings against the audit the run was handed as it started (its
        share; None for none that counted), made once, at that total, with the difference accepted when it was;
        whether the simulation set is kept, which the advice to stop says, from the run's own settings. None before
        the total."""
        if self._masked is None or self.spec.facts.get("uncompared"):
            return None
        if self._compared is None or ("accepted" in self._answers) != self._compared[0]:
            masked, audit = self._masked, self.spec.facts.get("audit")
            fraction = audit.get("fraction") if isinstance(audit, dict) else None
            accepted = self._answers.get("accepted")
            made = check_readings.compare(
                unusable=masked.unusable, total=masked.total, scope=masked.scope, audit_fraction=fraction,
                accepted=None if accepted is None else {"at": accepted}, batches=masked.batches,
                prior_words=self.spec.facts.get("prior_words") or "the prior in use",
                kept_set=bool(self.spec.simulation_set and self.spec.facts.get("cadence")))
            self._compared = ("accepted" in self._answers, made)
        return self._compared[1]

    def comparison_asks(self) -> bool:
        """Whether the comparison with the audit asks for an answer now: beyond its last band, with neither answer
        given, while the run is live and no stop is asked for."""
        compared = self.comparison()
        return (compared is not None and compared.state == "Failed" and not self._answers
                and self._state in ("starting", "running"))

    def answer(self, answer: str, when: datetime) -> None:
        """The answer ``answer`` ("accepted" or "keep_training") to the comparison, given at ``when``: held once, the
        first answer of each kind standing. ValueError for another word."""
        if answer not in ANSWERS:
            raise ValueError(f"{answer!r} is no answer to the comparison: {ANSWERS}")
        self._answers.setdefault(answer, when)

    def answers(self) -> dict:
        """Each answer given to the comparison, by its name, with when it was given."""
        return dict(self._answers)

    def epochs(self) -> tuple[EpochRecord, ...]:
        """The records of the fit's epochs read so far, in order."""
        return tuple(self._records[epoch] for epoch in sorted(self._records))

    def best_epoch(self) -> int | None:
        """The fit's best epoch so far, as its newest record counts it (a resumed fit's earlier epochs included)."""
        if not self._records:
            return None
        newest = self._records[max(self._records)]
        return newest.epoch - newest.since_best

    def passes(self) -> tuple[PassRecord, ...]:
        """The passes read so far of the training in progress, of a training on sets of recordings, in order (of the
        last training once the averaging has begun); none for any other run, whose epochs are ``epochs``."""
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

    def fit_ended_by(self) -> str | None:
        """What ended the fit by itself: "patience" when validation had not improved for the patience (or the
        training library said so), "limit" when its epoch limit was reached first; None while it has not ended by
        itself."""
        return self._fit_ended_by

    def expected_epochs(self) -> int | None:
        """The epochs the fit is expected to run, the estimate its axis is drawn from; None when there is none."""
        return None if self._expected is None else self._expected[0]

    def doing(self) -> str:
        """The stage the run is in, in a few words, as the foot of the rail says it: "Simulating, batch 6,150 of
        10,000", "Fitting, epoch 62 of about 130", "Computing the rotation", "Saving the posterior", the name of
        another run's stage, the count of a run with no stage as its sentence says it ("12 of 25", "1,200 of 4,000
        samples"), or "Running" while the sentence says no more than that the run is running; a training on sets of
        recordings by the training in progress and its pass ("Training 2 of 3, pass 41"), or "Averaging the
        trainings"."""
        if self.spec.members:
            return self._set_doing()
        kind = self._kind_of(self._current)
        if kind == "rotation":
            return "Computing the rotation"
        if kind == "simulation":
            done, total = self._numbers(self._current)
            return f"Simulating, batch {number_text(done)} of {number_text(total)}" if total else "Simulating"
        if kind == "fit":
            epoch = self._last_epoch()
            if not epoch:
                return "Fitting"
            of = f" of about {number_text(self._expected[0])}" if self._expected is not None else ""
            return f"Fitting, epoch {number_text(epoch)}{of}"
        if kind == "saving":
            return "Saving the posterior"
        if self._current is not None:
            return self._said_words() or self._stages[self._current].name
        if _OWN in self._samples:
            return self._own_count()
        return "Running"

    def _said_words(self) -> str:
        """The words the stage in progress says in place of its name now, "" for none."""
        said = self._stages[self._current].said
        if said is None or not self._saying:
            return ""
        sizes = (self.spec.check or {}).get("sizes") if isinstance(self.spec.check, dict) else None
        of = sizes.get(said.of) if isinstance(sizes, dict) else None
        if not isinstance(of, int) or isinstance(of, bool):
            return ""
        return said.words.format(done=number_text(self._heard_lines.get(said.after, 0)), of=number_text(of))

    def stages_begun(self) -> tuple[tuple[str, datetime], ...]:
        """Each stage the run has begun, by its name, with the moment it began, in the order they began."""
        return tuple((self._stages[index].name, moment)
                     for index, moment in sorted(self._began.items(), key=lambda pair: pair[1]))

    def batches_done(self) -> int | None:
        """The batches of the simulation set done so far, or None before the simulation."""
        simulation = self._kind_index("simulation")
        samples = self._samples.get(simulation) if simulation is not None else None
        return samples[-1][1] if samples else self._resumed_at

    def simulation_folder(self) -> str | None:
        """The simulation set's folder, as the run names it, or None."""
        return self._folder

    def began_after_first(self) -> bool:
        """Whether a stage after the run's first has begun."""
        return any(index > 0 for index in self._began)

    def fit_not_saved(self) -> bool:
        """Whether the run said its fit is not saved as it goes."""
        return self._not_saved

    def saves_passed(self) -> int:
        """The saves of the simulation set this run has passed: how many multiples of the set's cadence the
        batches done have reached since the run began. For display only: the engine may put a save off."""
        every = self._every or self.spec.facts.get("cadence")
        done = self.batches_done()
        if not every or done is None:
            return 0
        return done // every - (self._resumed_at or 0) // every

    def budget(self) -> dict | None:
        """The run's budget as its line gave it: ``"batches"``, ``"rows"`` (simulations per batch) and
        ``"simulations"`` in all; None before the line."""
        return None if self._budget is None else dict(self._budget)

    def failed(self) -> tuple[int, int] | None:
        """The failed simulations and the simulations made, as this run has counted them so far over every try it has
        made, each try's last count added to those of the tries before it; None before its first count. A batch a
        later try simulates again is counted again, as it was simulated again."""
        if self._tries_failed is None:
            return self._failed
        bad, made = self._failed or (0, 0)
        return self._tries_failed[0] + bad, self._tries_failed[1] + made

    def memory_peak(self) -> float | None:
        """The largest memory peak the run's lines have said so far, in GiB; None before the first."""
        return self._peak

    def batches_split(self) -> int:
        """The batches the run's lines say were split for lack of memory, each once however often it was halved."""
        return len(self._split)

    def seconds_per_batch(self) -> float | None:
        """The simulation's own pace, in seconds per batch, once its first ``TIMED_BATCHES`` are timed; None before,
        and for a run with no simulation. Never the history's estimate."""
        simulation = self._kind_index("simulation")
        samples = self._samples.get(simulation) if simulation is not None else None
        if not samples or samples[-1][1] - samples[0][1] < self._timed(simulation):
            return None
        return self._pace(simulation)

    # ── reading a line ──
    def _take(self, reading: readings.Reading) -> None:
        name, values = reading.name, reading.values
        self._heard_lines[name] = self._heard_lines.get(name, 0) + 1
        for index, stage in enumerate(self._stages):
            if name in stage.begins and index not in self._began and (self._current is None
                                                                       or index > self._current):
                self._begin(index)
                break
        said = self._stages[self._current].said if self._current is not None else None
        if said is not None and name in (said.after, said.until):
            self._saying = name == said.after
        if name == "budget":
            self._budget = values
        elif name == "rotation_begins":
            self._rotation = "computing"
        elif name in ("rotation_done", "rotation_reused", "rotation_parent"):
            self._rotation = {"rotation_done": "done", "rotation_reused": "reused",
                              "rotation_parent": "parent"}[name]
            self._close(self._kind_index("rotation"), begin=True)
            if name == "rotation_reused" and values["complete"]:
                self._not_needed = True
        elif name == "simulation_writing":
            self._folder, self._every = values["dir"], values["every"]
        elif name == "simulation_resuming":
            self._folder, self._resumed_at = values["dir"], values["k"]
            self._not_needed = self._not_needed or values["k"] >= values["n"]
        elif name == "simulation_complete":
            self._close(self._kind_index("simulation"))
        elif name == "fit_epoch":
            self._record(values)
        elif name == "sbi_converged":
            self._fit_ended_after, self._fit_ended_by = values["n"], "patience"
            self._end_fit()
        elif name == "patho_batch":
            self._failed = (values["nonfinite"] + values["constant"] + values["overflow"], values["rows"])
        elif name == "patho_total":
            self._failed = (values["bad"], values["rows"])
        elif name in ("chi_batch", "chi_total", "chi_none"):
            self._chi_seen = True
            if name != "chi_batch" and self._masked is None and self.spec.word in TRAINING_WORDS:
                # the first total alone: a later one (a calibration's, a resumed fit's) changes nothing
                self._masked = (Masked(values["masked"], values["total"], values["batches"], values["scope"],
                                       values["low"], values["high"], values["median"])
                                if name == "chi_total" else Masked(0, 0, 0, values["scope"]))
                compared = self.comparison()
                if compared is not None and compared.message:
                    self._kept = [("comparison", Message("warn", compared.message, self._clock(), 1, True))] + [
                        (key, message) for key, message in self._kept if key != "comparison"]
                    del self._kept[MESSAGES_KEPT:]
        elif name == "mem":
            self._peak = max(self._peak or 0.0, values["peak"])
            self._card = values["card"]
        elif name in ("oom_split_simulation", "oom_split_rows", "batch_failed"):
            self._memory_trouble = True
            if name != "batch_failed":
                self._split.add(values["batch"])
        elif name in ("fit_saving_off", "fit_not_kept"):
            self._not_saved = True
        elif name in ("fit_saved", "fit_resuming"):
            self._saved, self._save_failed, self._saving_shown = values["passes"], False, True
            if name == "fit_resuming":
                since = _SINCE.search(values["progress"])
                self._resumed_fit = (values["passes"], None if since is None else int(since.group(1)))
                # The kept training goes on from its kept epoch: an epoch an earlier try of this run recorded past
                # it, whose save did not hold, is no epoch of the training, and its record goes from the curve and
                # from the count of the best.
                self._records = {epoch: record for epoch, record in self._records.items()
                                 if epoch <= values["passes"]}
        elif name in ("fit_stopped_kept", "fit_stopped_not_saved_here"):
            self._saved, self._saving_shown = values["passes"], True
        elif name == "fit_save_failed":
            self._saved, self._save_failed, self._saving_shown = values["passes"], True, True
        elif name == "fit_save_failed_nothing_kept":
            self._save_failed, self._saving_shown = True, True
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

    def _record(self, values: dict) -> None:
        record = EpochRecord(values["epoch"], values["training_loss"], values["validation_loss"], values["seconds"],
                             values["since"], self._clock())
        self._records[record.epoch] = record
        fit = self._kind_index("fit")
        if fit is not None:
            self._begin(fit)
        patience, limit = self.spec.patience, self.spec.epoch_limit
        if ((patience is not None and record.since_best >= patience)
                or (limit is not None and record.epoch >= limit + 1)):
            self._fit_ended_after = record.epoch
            self._fit_ended_by = "patience" if patience is not None and record.since_best >= patience else "limit"
            self._end_fit()

    def _end_fit(self) -> None:
        for index, stage in enumerate(self._stages):
            if (FIT_ENDED in stage.begins or "sbi_converged" in stage.begins) and index not in self._began:
                self._begin(index)
                return

    def _say(self, text: str, level: str, reading) -> None:
        """A message, when the line is one: a warning or an error, in the window's own words where its row has
        them and from the engine as written where it has none, or a line of information its row makes one."""
        row = None if reading is None else next(r for r in readings.ROWS if r.name == reading.name)
        if row is not None and row.name in ("fit_saving_off", "fit_not_kept") and self.spec.facts.get("keeps_nothing"):
            return                           # a check that keeps nothing keeps no training: there is nothing to say
        if level in ("warning", "error"):
            kind = "err" if level == "error" else "warn"
        elif level == "info" and row is not None and row.message == "information":
            kind = "info"
        else:
            return
        if reading is not None and reading.name == "chi_batch":
            key, said = "chi_batch", True            # one message, its count in its sentence: never summed
            count = 1 + next((m.count for k, m in self._kept if k == key), 0)
            sentence = readings.sentence(reading, count=count)
        elif reading is not None and reading.name == "sets_pass":
            key, said, count = "sets_pass", True, 1   # one message, the newest pass's: its number says how many
            best = self.best_pass()
            sentence = (readings.sentence(reading, given={"best_pass": best}) if best is not None
                        else f"Pass {number_text(reading.values['passes'])} ended.")
        else:
            sentence = None if row is None else readings.sentence(reading)
            if sentence is None:
                line = text.strip()
                sentence = f"From the engine: {line}" + ("" if line.endswith((".", "!", "?", "…")) else ".")
            key, said = _DIGITS.sub("#", sentence), False   # differing only in their numbers: one message, counted
            if row is not None and row.name.startswith("sets_"):
                key = sentence                     # each training's lines its own: only the same words are counted
            count = 1 + next((m.count for k, m in self._kept if k == key), 0)
        self._kept = [(key, Message(kind, sentence, self._clock(), count, said))] + [(k, m) for k, m in self._kept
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

    def _kind_of(self, index) -> str | None:
        """What a stage is, read off what begins and counts it: the rotation, the simulation, the fit, the saving
        of the posterior, or None for a stage of another run."""
        if index is None or index == _OWN:
            return None
        stage = self._stages[index]
        if "rotation_begins" in stage.begins:
            return "rotation"
        if stage.counts == SIMULATION_ROW:
            return "simulation"
        if stage.counts == "fit_epoch":
            return "fit"
        if FIT_ENDED in stage.begins or "sbi_converged" in stage.begins:
            return "saving"
        return None

    def _kind_index(self, kind: str) -> int | None:
        return next((i for i in range(len(self._stages)) if self._kind_of(i) == kind), None)

    def _counted_by(self, counts) -> int | None:
        """The stage a count belongs to: the stage running, when it is counted so; else the first stage after it,
        not yet begun, that is. Two stages counted alike are counted in turn."""
        if self._current is not None and counts(self._stages[self._current]):
            return self._current
        return next((i for i, stage in enumerate(self._stages) if counts(stage) and i not in self._began
                     and (self._current is None or i > self._current)), None)

    def _done_word(self, index: int, kind: str | None) -> str:
        if kind == "rotation":
            return _ROTATION_WORDS.get(self._rotation, "Done")
        if kind == "simulation" and self._not_needed:
            return "Not needed: the saved simulations are used"
        if kind == "simulation" and self._budget is not None:
            return f"Done, {number_text(self._budget['simulations'])} simulations"
        return "Done"

    def _in_fit(self) -> bool:
        return self._kind_of(self._current) == "fit" and self._current not in self._done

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
        """``(done, total)`` of a counted stage, or of the run's own count: the simulation's from its row, its
        resume or its budget before the row's first frame."""
        samples = self._samples.get(key) or []
        total = self._totals.get(key)
        if self._kind_of(key) == "simulation":
            total = total or (self._budget or {}).get("batches")
            return (samples[-1][1] if samples else self._resumed_at or 0), total
        return (samples[-1][1] if samples else 0), total

    def _pace(self, key) -> float | None:
        """Seconds per count over the newest ``PACE_BATCHES`` once enough are timed (``_timed``); before that, for
        the simulation, the history's estimate."""
        samples = self._samples.get(key) or []
        if samples and samples[-1][1] - samples[0][1] >= self._timed(key):
            last_at, last = samples[-1]
            first_at, first = next((at, done) for at, done in samples if done >= last - PACE_BATCHES)
            if last > first:
                return (last_at - first_at).total_seconds() / (last - first)
        if self._kind_of(key) == "simulation":
            estimated = self._estimated("batch")
            return None if estimated is None else estimated[0]
        return None

    def _timed(self, key) -> int:
        """The steps a count times before its own pace is taken: the simulation's ``TIMED_BATCHES``; any other
        count's total divided by ``SHORT_COUNT_PARTS`` when that is fewer, ``SHORT_COUNT_LEAST`` at the least."""
        total = self._totals.get(key)
        if self._kind_of(key) == "simulation" or not total:
            return TIMED_BATCHES
        return min(TIMED_BATCHES, max(SHORT_COUNT_LEAST, total // SHORT_COUNT_PARTS))

    def _counted_axis(self, key, start: datetime, now: datetime, follows: str) -> AxisTimes:
        """The axis of a count by the simulation's rule: firm, now plus what is left at its own pace, or no end while
        too few of its steps are timed."""
        done, total = self._numbers(key)
        pace = self._pace(key)
        if total is None or pace is None:
            unknown = ("No end time yet: the first batches are being timed." if self._kind_of(key) == "simulation"
                       else "No end time yet: the first steps are being timed.")
            return AxisTimes(start, now, None, None, unknown, follows)
        end = now + timedelta(seconds=(total - done) * pace)
        return AxisTimes(start, now, end, end, "", follows)

    def _size(self) -> dict:
        budget = self._budget or {}
        return {"per_batch": budget.get("rows"), "simulations": budget.get("simulations"),
                "network": self.spec.facts.get("network")}

    def _estimated(self, per: str) -> tuple[float, str] | None:
        """The history's pace of a batch or an epoch at this run's size, asked once for each size."""
        size = self._size()
        known = (size["per_batch"],) if per == "batch" else (size["simulations"], size["network"])
        if self._estimate is None or any(value is None for value in known):
            return None
        key = (per, repr(sorted(size.items())))
        if key not in self._estimates:
            self._estimates[key] = self._estimate(per, size)
        return self._estimates[key]

    def _last_epoch(self) -> int:
        if self._records:
            return max(self._records)
        if self._counter:
            return self._counter[-1][1]
        return self._resumed_fit[0] if self._resumed_fit is not None else 0

    def _epoch_seconds(self) -> float | None:
        """The last epoch's time, or the history's pace before the first."""
        if self._records:
            return self._records[max(self._records)].seconds
        if len(self._counter) >= 2:
            return (self._counter[-1][0] - self._counter[-2][0]).total_seconds()
        estimated = self._estimated("epoch")
        return None if estimated is None else estimated[0]

    def _epoch_pace(self) -> float | None:
        """The median time of the newest ``FIT_PACE_RECORDS`` epochs, or the history's pace before the first."""
        if self._records:
            newest = [self._records[e].seconds for e in sorted(self._records)[-FIT_PACE_RECORDS:]]
            return float(statistics.median(newest))
        if len(self._counter) >= 2:
            gaps = [(b[0] - a[0]).total_seconds() for a, b in zip(self._counter, self._counter[1:])]
            return float(statistics.median(gaps[-FIT_PACE_RECORDS:]))
        estimated = self._estimated("epoch")
        return None if estimated is None else estimated[0]

    def _fit_numbers(self):
        """``(n, since, newest, start)``: the epochs finished, the epochs since the best (None before the first, or
        when no loss of a resumed fit was finite), when the newest epoch was read, and when the fit began in this
        process: the first record's time less its own, else when the stage began. Before its first record here, a
        resumed fit counts from the pass it resumed after."""
        began = self._began[self._kind_index("fit")]
        if self._records:
            first, newest = self._records[min(self._records)], self._records[max(self._records)]
            return newest.epoch, newest.since_best, newest.at, first.at - timedelta(seconds=first.seconds)
        if self._counter:
            return self._counter[-1][1], 0, self._counter[-1][0], began
        if self._resumed_fit is not None:
            return *self._resumed_fit, began, began
        return 0, None, began, began

    def _fit_ends(self):
        """``(cannot, earliest, latest)``: when the fit cannot end before, and the earliest and the latest end of the
        expected range (None without the expected epochs; once the fit has run past the range, both the moment it
        was due, so that the axis is late). All None when no pace is known."""
        pace = self._epoch_pace()
        if pace is None:
            return None, None, None
        n, since, newest, start = self._fit_numbers()
        patience, limit = self.spec.patience or 0, self.spec.epoch_limit

        def at(epochs):
            return newest + timedelta(seconds=epochs * pace)

        cap = None if limit is None else limit + 1 - n                 # the epochs left before the limit stops it
        left = patience + 1 if since is None else patience - since    # the first epoch only sets the best
        if cap is not None:
            left = min(left, cap)
        left = max(left, 0)
        if self._expected is None:
            return at(left), None, None
        expected = self._expected[0]
        if n > expected + patience:                                    # due when the range ran out
            closed = self._records.get(expected + patience)            # not read here: no earlier than the start
            due = closed.at if closed is not None else max(at(expected + patience - n), start)
            return at(left), due, due
        earliest, latest = max(left, expected - patience - n), expected + patience - n
        if cap is not None:
            earliest, latest = min(earliest, cap), min(latest, cap)
        return at(left), at(earliest), at(max(latest, earliest))

    def _fit_axis(self, now) -> AxisTimes:
        start = self._fit_numbers()[3]
        follows = ""
        if self._expected is not None:
            words = self._expected[1]
            follows = words[:1].upper() + words[1:] + "."
        cannot, earliest, latest = self._fit_ends()
        if cannot is None:
            return AxisTimes(start, now, None, None, "No end time yet: the first epoch has not finished.", follows)
        if latest is None:
            return AxisTimes(start, now, cannot, None,
                             f"Cannot end before {date_text(cannot, now)}. No expected number of epochs was given, "
                             f"and there is no earlier training of this kind.", follows)
        return AxisTimes(start, now, earliest, latest, "", follows)

    def _fit_sentence(self, now) -> str:
        n = self._last_epoch()
        if n == 0:
            said = "The simulations are done. The fit has started; its first epoch has not finished."
            estimated = self._estimated("epoch")
            if estimated is not None:
                said += f" At this size an epoch last took about {_pace_words(estimated[0])}."
            return said
        cannot = self._fit_ends()[0]
        if self._expected is not None and n > self._expected[0] and cannot is not None:     # past the estimate
            return (f"Epoch {number_text(n)}. The estimate was about {number_text(self._expected[0])}. The fit ends "
                    f"by itself {number_text(self.spec.patience or 0)} epochs after its last improvement: not "
                    f"before {date_text(cannot, now)}.")
        of = f" of about {number_text(self._expected[0])}" if self._expected is not None else ""
        return f"Now: {date_text(now, now)}, running {_running_words(now - self.started)}, epoch {number_text(n)}{of}."

    def _follows(self) -> str:
        """While the simulation runs: how long the fit after it should take, from the history's pace of an epoch
        and the expected epochs, or nothing."""
        estimated = self._estimated("epoch")
        if estimated is None or self._expected is None:
            return ""
        expected, patience, limit = self._expected[0], self.spec.patience or 0, self.spec.epoch_limit
        least, most = max(expected - patience, patience + 1), expected + patience
        if limit is not None:
            least, most = min(least, limit + 1), min(most, limit + 1)
        return f"Then the fit: about {_span_words(least * estimated[0], most * estimated[0])}."

    # ── a training on sets of recordings ──
    def _pass_seconds(self, member: int) -> float | None:
        """The seconds a pass of the training ``member`` takes: over its newest ``FIT_PACE_RECORDS`` passes, from the
        minutes its lines say it had run (the trainer counts them over every process that trained it); from its one
        pass, those minutes over its passes; before its first, the pace of the training before it in this run; None
        when none is known."""
        records = self._passes.get(member) or []
        if len(records) >= 2:
            first, last = records[-min(len(records), FIT_PACE_RECORDS + 1)], records[-1]
            if last.number > first.number and last.minutes > first.minutes:
                return (last.minutes - first.minutes) * 60.0 / (last.number - first.number)
        if records and records[-1].minutes > 0:
            return records[-1].minutes * 60.0 / max(1, records[-1].number)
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
            return "Averaging the trainings"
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

    # ── health ──
    def _failed_row(self) -> HealthRow:
        bad, rows = self.failed() or (0, 0)
        since = self._first_resumed_at if self._again else self._resumed_at
        over = ""
        if self._earlier is not None:
            bad += sum(b for b, _ in self._earlier)
            rows += sum(r for _, r in self._earlier)
            over = f" over {len(self._earlier) + 1} runs"
        elif since:
            over = f" since batch {number_text(since)}"
        if not rows:
            return HealthRow("Failed simulations", "None so far", "Fine")
        share = bad / rows
        return HealthRow("Failed simulations", f"{number_text(round(100.0 * share, 2))} %{over}",
                         "Fine" if share <= FAILED_FINE else "Look closer")

    def _memory_row(self) -> HealthRow:
        state = "Look closer" if self._memory_trouble else ""
        if self._peak is None:
            return HealthRow("Graphics-card memory", "Not measured yet", state)
        limit = self.spec.facts.get("memory_limit")
        said = f"{_gib(self._peak)} of {_gib(self._card)} GiB" + (f", limit {_gib(limit)} GiB" if limit else "")
        fit = self._kind_index("fit")
        if fit is not None and fit in self._began:
            said += ", during simulation"
        return HealthRow("Graphics-card memory", said, state or "Fine")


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


def _gib(value: float) -> str:
    """A size in GiB to one decimal, a whole one written whole: "10.4", "16"."""
    rounded = round(float(value), 1)
    return number_text(int(rounded)) if rounded == int(rounded) else number_text(rounded)


def _pace_words(seconds: float) -> str:
    """A pace's time: whole seconds under a minute, else whole minutes ("63 minutes")."""
    if seconds < 59.5:
        count, unit = max(1, round(seconds)), "second"
    else:
        count, unit = round(seconds / 60), "minute"
    return f"{count} {unit}{'' if count == 1 else 's'}"


def _running_words(elapsed: timedelta) -> str:
    """How long the run has run: whole hours from one hour ("65 hours"), as a shorter length is written below."""
    seconds = elapsed.total_seconds()
    if seconds >= 3600:
        hours = math.floor(seconds / 3600)
        return f"{hours} hour{'' if hours == 1 else 's'}"
    return duration_text(seconds)


def _quiet_words(seconds: float) -> str:
    """A silence's length: whole minutes under an hour, one at the least and 59 at the most; as a length is written
    above."""
    if seconds < 3600:
        minutes = min(59, max(1, round(seconds / 60)))
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    return duration_text(seconds)


def _span_words(least: float, most: float) -> str:
    """A range of lengths in the unit of the shorter: "5 to 7 days", "3 to 4 hours", "40 to 55 minutes"; one number
    when both come to it."""
    unit, size = next((unit, size) for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60))
                      if least >= size or unit == "minute")
    low, high = max(1, round(least / size)), max(1, round(most / size))
    plural = "" if high == 1 else "s"
    return f"{low} {unit}{plural}" if low == high else f"{low} to {high} {unit}{plural}"
