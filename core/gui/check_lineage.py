"""Which records count for what is in use, the state each check's row of a posterior trained on sets of recordings
reads, the headline over its designs and the summary the chain of steps and Home read: as values.

A record counts only for the record it was made for, matched by id and never by name: a record can be renamed in Records
and keeps its id. Of several, the newest that counts decides, and the row says when an earlier one came out
differently. What is in use reaches here as plain values (``SetHeld``), worked out by the screen: nothing here reads the
session, and nothing here imports the toolkit, torch or the engine's settings.

The one reading of the disk here is the one the screen makes, with no run live: every check record's manifest, each read
once by its folder, never through the store's lookup by id, which reads every manifest of its kind again for each record
looked up.
"""
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from . import check_readings, set_readings
from .check_catalogue import DESIGN_KEY, DESIGNS, SET_DECIDING, set_entry
from .texts import date_text

#: The file a record's manifest is in, under its folder.
MANIFEST = "manifest.json"
#: A record whose moment cannot be read is the oldest.
_EARLIEST = datetime.min.replace(tzinfo=timezone.utc)

#: What a row says when the check cannot run or cannot apply, before or beside its state.
NEEDS_PRIOR_TEXT = "Needs a prior: build or load one in step 2."
NEEDS_POSTERIOR_TEXT = "Needs a posterior: train one in step 3, or load a saved one."
#: How a row says an earlier record that counts came out differently from the one that decides.
EARLIER_TEXT = "An earlier run {} ({})."
EARLIER_WORDS = {"Passed": "passed", "Failed": "failed", "Look closer": "needed a closer look"}
#: What a design's row says after its state of a verdict read under the name of another design of the same recordings;
#: and, for a design not run yet, of the newest reading of its name that is not of its recordings now, or that does not
#: tell which it was of.
READ_THERE_TEXT = "Read at '{}', whose recordings are the same."
OTHER_RECORDINGS_TEXT = "A reading of {} was made at other recordings than this set holds now: {}."
RECORDINGS_UNKNOWN_TEXT = ("A reading of {} does not count: its record does not tell which recordings it was read at, "
                           "so it cannot be compared with this set.")

#: The sentence under the headline while nothing is in use, and once a design failed.
NOTHING_YET_TEXT = "Nothing can be checked yet. Build or load a prior in step 2."
FAILED_TEXT = "Failed: {}."
#: A check's name inside a sentence that names it, set off as the window sets off a name in a sentence; two or more are
#: joined by commas, and before the last the word of the sentence: "or" where no run can pass any of them, "and" where
#: each failed, or each needs a closer look.
NAMED_IN_PASSING = "'{}'"
EITHER_WORD, EACH_WORD = "or", "and"
#: The summary's second line.
FAILED_COUNT_TEXT = "{} failed"
ONE_WAITS_TEXT = "1 waits for step 3"
SEVERAL_WAIT_TEXT = "{} wait for step 3"
NOT_RUN_COUNT_TEXT = "{} not run yet"


@dataclass(frozen=True)
class RecordRead:
    """One check record as the reading found it: its ``folder``, and its ``manifest`` as the store wrote it, or an
    empty one for a record whose manifest could not be read, which is passed over and can be said."""
    folder: str
    manifest: Mapping


@dataclass(frozen=True)
class CheckRow:
    """One check's row: its ``key``, the ``state`` it reads (one of ``check_readings.SET_STATES``), its state ``line`` as
    its page says it, ``when`` the record that decides was made (or the set completed, or the run started; None for
    none), the ``record`` that decides (None for none), the ids of its ``earlier`` records, newest first, and the
    ``reason`` the check cannot run or cannot apply now ("" for none); and, for a design of the pass rule, the name the
    record that decides holds its verdict under (``read_as``), its own or another design's of the same recordings."""
    key: str
    state: str
    line: str
    when: datetime | None
    record: RecordRead | None
    earlier: tuple[str, ...]
    reason: str
    read_as: str = ""


@dataclass(frozen=True)
class ChecksSummary:
    """What the chain of steps and Home read of the checks: how many designs ``passed``, ``of`` how many (the pass rule's
    three, or the one a narrowed posterior is decided at); whether one ``failed`` or reads ``look_closer`` (which no
    design reads); whether one is still ``open``; whether anything ``can_check`` yet (a prior or a posterior is in
    use); the ``second_line``, the first of what failed, what waits for step 3 and what is not run yet ("" for none);
    the ``headline`` and the ``sentence`` under it; ``cannot_pass``, how many no run can pass for the posterior in use
    (none of a set posterior's designs); and ``count_words``, the count the rail says, "2 of 3 sets passed"."""
    passed: int
    of: int
    failed: bool
    look_closer: bool
    open: bool
    can_check: bool
    second_line: str
    headline: str
    sentence: str
    cannot_pass: int = 0
    count_words: str = ""


# ── the reading ──
def read_records(store, kinds: Sequence[str] = ("diagnostic", "calibration")) -> tuple[RecordRead, ...]:
    """Every record of ``kinds`` in ``store``, each manifest read once from the folder the store's listing hands back. A
    record whose manifest cannot be read, or whose folder holds none, is kept with an empty manifest, so that it can be
    said and is never counted; a kind the store cannot list gives nothing. Never raises on what the disk holds."""
    found = []
    for kind in kinds:
        try:
            listed = store.list(kind)
        except Exception:                        # noqa: BLE001 -- a store that cannot be listed holds no record
            continue
        for summary in listed:
            folder, manifest = Path(summary.path), {}
            try:
                held = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
                manifest = held if isinstance(held, dict) else {}
            except (OSError, ValueError):
                pass
            found.append(RecordRead(str(folder), manifest))
    return tuple(found)


# ── which records count ──
def _ident(record: RecordRead) -> str:
    ident = record.manifest.get("id")
    return ident if isinstance(ident, str) else Path(record.folder).name


def _moment(record: RecordRead) -> datetime | None:
    """When the record was made, as its manifest says, with its zone; None when it does not say."""
    try:
        moment = datetime.fromisoformat(record.manifest.get("created"))
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo is not None else None


def _newest_first(record: RecordRead) -> tuple:
    """The order of records, newest first once reversed: by the moment each was made, then, for two made in the same
    moment, by its id, whose number after the moment the store raises for a record made in a moment already taken."""
    moment = _moment(record)
    stem, _, number = _ident(record).partition("-")
    return moment is not None, moment or _EARLIEST, stem, int(number) if number.isdigit() else 1


def _local(record: RecordRead | None) -> datetime | None:
    moment = None if record is None else _moment(record)
    return None if moment is None else moment.astimezone()


def _body(record: RecordRead) -> Mapping:
    body = record.manifest.get("body")
    return body if isinstance(body, Mapping) else {}


def _parent(record: RecordRead, kind: str):
    parents = record.manifest.get("parents")
    return parents.get(kind) if isinstance(parents, Mapping) else None


def _of_check(one, records: Sequence[RecordRead]) -> list[RecordRead]:
    """The records of the check ``one``: of its kind, and for a check record of its check and its form."""
    found = []
    for record in records:
        manifest = record.manifest
        if not manifest or manifest.get("kind") != one.kind:
            continue
        body = _body(record)
        if one.diagnostic is not None and body.get("diagnostic") != one.diagnostic:
            continue
        if one.variant is not None and body.get("variant") != one.variant:
            continue
        found.append(record)
    return found


def _date(moment: datetime | None) -> str:
    return "" if moment is None else date_text(moment)


def _line(state: str, when: datetime | None, then: str = "") -> str:
    said = f"{state}, {_date(when)}." if when is not None else f"{state}."
    return f"{said} {then}" if then else said


def _row(key: str, state: str, then: str = "", *, reason: str = "") -> CheckRow:
    """A row no record decides."""
    return CheckRow(key, state, _line(state, None, then), None, None, (), reason)


# ── the headline and the summary ──
def _in_passing(names: Sequence[str], last: str = EITHER_WORD) -> str:
    """Checks' ``names`` as a sentence names them: each set off, the last joined by ``last``; "" for none."""
    quoted = [NAMED_IN_PASSING.format(name) for name in names]
    return f" {last} ".join([", ".join(quoted[:-1]), quoted[-1]]) if len(quoted) > 1 else "".join(quoted)


# ── the checks of a posterior trained on sets of recordings ──
# The pass rule decides a row a design: each design reads Passed or Failed from the newest record of the rule read at
# the checks' full sizes at the recordings the design holds now, whatever name they were read under
# (``set_readings.pass_rule_of``); a record read smaller is reported and decides nothing, and one read at other
# recordings is no reading of the design. A narrowed posterior is decided at its round's design alone, and the rule's
# three designs do not apply to it.
# The step check, the use of each part of the input and the timing inform, and never pass or fail; the card test is a
# tool. The headline counts the designs passed.

#: What a design's row says that does not apply to a narrowed posterior.
ROUND_ONLY_TEXT = "A narrowed posterior is checked at its round's set alone."
#: The pass rule's headline, for an amortized posterior and for a narrowed one, and the sentences under it.
RULE_HEADLINE_TEXT = "The pass rule: passed at {} of {} sets"
ROUND_PASSED_TEXT = "The pass rule: passed at its round's set"
ROUND_NOT_PASSED_TEXT = "The pass rule: not passed at its round's set"
RULE_NEEDS_POSTERIOR_TEXT = "The pass rule reads a posterior: train one in step 3, or load a saved one."
RULE_ONE_OPEN_TEXT = "Inference can be run now; 1 set is still to pass."
RULE_OPEN_TEXT = "Inference can be run now; {} sets are still to pass."
ROUND_OPEN_TEXT = "Inference can be run now; its round's set is still to pass."
#: How those three open, left out where no step can go on from what is in use.
_CAN_BE_RUN = "Inference can be run now; "
RULE_ALL_PASSED_TEXT = "This posterior has passed the pass rule at every set."
ROUND_ALL_PASSED_TEXT = "This posterior has passed the pass rule at its round's set."
#: What follows any of them for a posterior whose largest set holds no drive, so that a pass is not read as more than
#: it is.
NEVER_DRIVEN_TEXT = "It was trained on spontaneous recordings alone, so it was never checked on driven ones."
#: And for one trained on several drives, of a drive none of its sets holds.
NEVER_ON_TEXT = "It was never checked on recordings driven on {}, which it was trained on."
#: What follows any of them for a posterior no bar on its narrowing was measured for; and for one of the parameters the
#: bar was measured on, but on other recordings.
LEARNED_TEXT = "No bar on its narrowing was measured for this model, so it was held to having learned something."
LEARNED_ELSEWHERE_TEXT = ("The bar of {:g} on its narrowing was measured on two spontaneous recordings of {:g} s, "
                          "which this posterior's are not, so it was held to having learned something.")
#: The count the rail says.
DESIGNS_COUNT_TEXT = "{} of {} sets passed"
ROUND_COUNT_PASSED_TEXT = "its round's set passed"
ROUND_COUNT_OPEN_TEXT = "its round's set not passed"


@dataclass(frozen=True)
class SetHeld:
    """What is in use for the checks of a set posterior, as plain values the screen worked out: the ids of the prior and
    of the set posterior in use (None for none); whether the posterior was narrowed in a round; how many trainings it
    averages (0 for one training); the experiment the Training step names, the one a timing is made for ("" for any);
    whether the largest set of the experiment the posterior was trained for holds a drive; the recordings each design of
    the rule holds for it now (``sets``, as ``set_readings.sets_of`` gives them; none for a narrowed one); whether the
    experiment the Training step names records several variables; the drives the posterior was trained on that none of
    those sets holds (none for a narrowed one, which reads recordings of its round's design alone); and the ``digest`` a
    record would name the Training step's experiment by, as it is now ("" where its file was not read)."""
    prior: str | None
    posterior: str | None
    narrowed: bool = False
    members: int = 0
    experiment: str = ""
    driven: bool = True
    sets: tuple = ()
    several: bool = False
    never_driven: tuple = ()
    digest: str = ""


def _as_manifest(record: RecordRead) -> SimpleNamespace:
    """A record as ``set_readings`` reads a manifest: by its attributes."""
    manifest = record.manifest
    body, parents = manifest.get("body"), manifest.get("parents")
    return SimpleNamespace(body=dict(body) if isinstance(body, Mapping) else {},
                           parents=dict(parents) if isinstance(parents, Mapping) else {},
                           created=manifest.get("created") or "", id=_ident(record))


def rule_entry(record: "RecordRead | None", name: str) -> "Mapping | None":
    """The entry the pass rule's ``record`` holds under the design's name ``name``; None for none."""
    results = _body(record).get("results") if record is not None else None
    for held in (results.get("designs") if isinstance(results, Mapping) else None) or ():
        if isinstance(held, Mapping) and held.get("name") == name:
            return held
    return None


def _full_size(record: RecordRead) -> bool:
    results = _body(record).get("results")
    return isinstance(results, Mapping) and results.get("full_size") is True


def _rule_of_posterior(held: SetHeld, records: Sequence[RecordRead]) -> list[RecordRead]:
    """The pass rule's records of the posterior in use, of every size, newest first."""
    one = set_entry(DESIGN_KEY.format(DESIGNS[0]))
    own = [record for record in _of_check(one, records) if _parent(record, "posterior") == held.posterior]
    return sorted(own, key=_newest_first, reverse=True)


def design_readings(held: SetHeld, records: Sequence[RecordRead],
                    files: "Mapping | None" = None) -> "set_readings.PassRuleReading | None":
    """What the pass rule has said of the posterior in use, design by design, from its full-size records alone; None
    with no posterior in use. ``files`` are the experiments of its model's folder, by their digests, which tell what a
    record of an earlier build was read at. Reads nothing."""
    if held.posterior is None:
        return None
    manifests = [_as_manifest(record) for record in _rule_of_posterior(held, records)]
    return set_readings.pass_rule_of(manifests, held.posterior, narrowed=held.narrowed, sets=held.sets, files=files)


def _design_rows(held: SetHeld, records: Sequence[RecordRead], files: "Mapping | None") -> list[CheckRow]:
    """Each design's row: the state the newest full-size record that holds a verdict, True or False, of the recordings
    the design holds now gives it, the other design's name said when it was read under one, and an earlier full-size one
    of theirs that came out otherwise; with none, "Not run yet", saying that a full-size record's verdict of it cannot
    be read when one holds it with a verdict of another kind or none, else that it was read smaller when a record was,
    and, of the newest full-size reading of its name at other recordings, when it was made and at which."""
    reading = design_readings(held, records, files)
    own = _rule_of_posterior(held, records)
    by_id = {_ident(record): record for record in own}

    def entry_of(record, design: str):
        return set_readings.entry_at(_as_manifest(record), design, held.sets, files)

    found = []
    for design in reading.designs:
        key = DESIGN_KEY.format(design.design)
        if design.state == set_readings.DOES_NOT_APPLY:
            found.append(_row(key, "Does not apply", ROUND_ONLY_TEXT, reason=ROUND_ONLY_TEXT))
            continue
        holding = [(record, entry) for record in own if (entry := entry_of(record, design.design)) is not None]
        record = by_id.get(design.record) if design.record is not None else None
        earlier = tuple(_ident(other) for other, _entry in holding if other is not record)
        if record is None:
            reduced = any(not _full_size(other) for other, _entry in holding)
            then = [check_readings.UNREADABLE_TEXT if design.unread
                    else check_readings.REDUCED_RULE_TEXT if reduced else "", _elsewhere_said(design.elsewhere, by_id)]
            found.append(CheckRow(key, "Not run yet", _line("Not run yet", None, " ".join(filter(None, then))), None,
                                  None, earlier, ""))
            continue
        when, then = _local(record), []
        if design.read_as != design.design:
            then.append(READ_THERE_TEXT.format(check_readings.design_words(design.read_as)))
        for other, entry in holding:
            verdict = entry.get("passes")
            if (other is record or not _full_size(other) or not isinstance(verdict, bool)
                    or _newest_first(other) >= _newest_first(record)):
                continue
            state = "Passed" if verdict else "Failed"
            if state != design.state:
                then.append(EARLIER_TEXT.format(EARLIER_WORDS[state], _date(_local(other))))
                break
        found.append(CheckRow(key, design.state, _line(design.state, when, " ".join(then)), when, record, earlier, "",
                              design.read_as))
    return found


def _elsewhere_said(elsewhere: "tuple[str, str] | None", by_id: Mapping) -> str:
    """What a design not run yet says of the reading of its name ``elsewhere`` (``set_readings.DesignReading``)."""
    if elsewhere is None:
        return ""
    ident, recordings = elsewhere
    day = made_on(by_id[ident])
    return OTHER_RECORDINGS_TEXT.format(day, recordings) if recordings else RECORDINGS_UNKNOWN_TEXT.format(day)


def _decided_set(one, belonging: Sequence[RecordRead], *, before: str) -> CheckRow:
    """The row of an informing check of a set posterior from its own records: the newest that can be read says its
    state and its figures; with none, "Not run yet" and ``before``, what the check does, or what the newest that cannot
    be read says."""
    newest = sorted(belonging, key=_newest_first, reverse=True)
    read = [(record, check_readings.read_set(one.key, record.manifest)) for record in newest]
    counting = [(record, reading) for record, reading in read if reading.counts]
    if not counting:
        said = next((reading.words for _record, reading in read if reading.words), "")
        return CheckRow(one.key, "Not run yet", _line("Not run yet", None, said or before), None, None,
                        tuple(_ident(record) for record in newest), "")
    record, reading = counting[0]
    when = _local(record)
    return CheckRow(one.key, reading.state, _line(reading.state, when, reading.words), when, record,
                    tuple(_ident(other) for other in newest if other is not record), "")


def _informing_of_posterior(one, held: SetHeld, records, *, before: str) -> CheckRow:
    if held.posterior is None:
        return _row(one.key, "Waiting for a posterior", reason=NEEDS_POSTERIOR_TEXT)
    own = [record for record in _of_check(one, records) if _parent(record, "posterior") == held.posterior]
    return _decided_set(one, own, before=before)


#: What the timing's row says of one made for the experiment as it was before a change of it: a timing keeps no experiment as
#: it is, so a person may change one that was timed, under the same name.
TIMED_BEFORE_TEXT = "The one of {} was made before the experiment changed, so it is not shown."


def _timed_experiment(record: RecordRead) -> tuple[str, str]:
    """The experiment a timing's ``record`` was made for: its name, and the digest it is named by, each "" where the record
    does not say."""
    results = _body(record).get("results")
    experiment = results.get("experiment") if isinstance(results, Mapping) else None
    said = [experiment.get(key) if isinstance(experiment, Mapping) else None for key in ("name", "sha256")]
    return tuple(one if isinstance(one, str) else "" for one in said)


def _timing_row(one, held: SetHeld, records) -> CheckRow:
    """The timing of a short fit, made for the prior in use and the experiment the Training step names, as that is now: with
    none, the newest made of it before it changed is said to be there. A record that names its experiment by nothing but
    its name is taken by that."""
    if held.prior is None:
        return _row(one.key, "Waiting for a prior", reason=NEEDS_PRIOR_TEXT)
    own, before = [], []
    for record in _of_check(one, records):
        name, digest = _timed_experiment(record)
        if _parent(record, "prior") == held.prior and (not held.experiment or name == held.experiment):
            (before if held.digest and digest and digest != held.digest else own).append(record)
    then = [TIMED_BEFORE_TEXT.format(made_on(max(before, key=_newest_first)))] if before else []
    return _decided_set(one, own, before=" ".join((*then, check_readings.TIMING_RUNS_TEXT)))


def _tool_row(one, held: SetHeld, histories: Sequence[Mapping]) -> CheckRow:
    """The card test, a tool: it says what it does, what it leaves out for the experiment ``held``, and when its newest run
    in the history finished."""
    then = check_readings.CARD_TOOL_TEXT + (f" {check_readings.CARD_SEVERAL_TEXT}" if held.several else "")
    for record in reversed(tuple(histories)):
        check = record.get("check") if isinstance(record, Mapping) else None
        if isinstance(check, Mapping) and check.get("key") == one.key and record.get("outcome") == "finished":
            try:
                when = datetime.fromisoformat(record.get("started")).astimezone()
            except (TypeError, ValueError):
                break
            return CheckRow(one.key, "A tool", _line("A tool", None, f"{then} {CARD_LAST_TEXT.format(_date(when))}"),
                            when, None, (), "")
    return _row(one.key, "A tool", then)


# ── what the data can tell ──
# A record of the identifiability report or of the local map is current for the posterior it was made of, by its id, and
# only while every design it was read at holds the recordings it was read at (``check_sets.recorded_at``, ``equal``),
# whatever is said of them: the same comparison a verdict of the pass rule is counted by. A posterior that confirms a
# report's claims reads the report's own recordings, so what it was read at is compared with the same design. One read
# at other recordings is said, and never shown as current; so is one that does not tell its recordings, the file it
# names by its digest being another now, or gone. A design no reading has looked at since is not judged: the files are
# read with no run live, so a record that ends out of sight, with another run started after it, stands as the latest
# with words that say it is not compared yet.

#: What a row and a page say of a record read at a design whose file has changed since, or is gone, with its day; and of
#: one read at other recordings than the design named holds now.
CHANGED_SINCE_TEXT = ("The one of {} was read at a set whose file has changed since, or can no longer be read, so it "
                      "is not shown.")
READ_ELSEWHERE_TEXT = "The one of {} was read at other recordings than the set '{}' holds now, so it is not shown."
#: What a row and a page say of a record shown before its designs were looked at.
NOT_COMPARED_TEXT = ("The recordings it was read at have not been compared with its sets' yet: that is read once "
                     "the run in hand is over.")


@dataclass(frozen=True)
class ToldRecords:
    """The records of one check for what it is asked of: the ``current`` one, the newest that counts (None for none);
    the newest ``stale`` one made after it at what is no longer so (None for none); whether what the ``current`` one was
    made at was ``compared``, or a part of it has not been looked at yet; and ``elsewhere``, the design, as the window
    names it, whose recordings now are not those the stale one was read at, "" for one stale for any other reason."""
    current: RecordRead | None
    stale: RecordRead | None
    compared: bool = True
    elsewhere: str = ""


def _results(record: RecordRead) -> Mapping:
    results = _body(record).get("results")
    return results if isinstance(results, Mapping) else {}


def _designs_read(record: RecordRead) -> list:
    """What ``record`` keeps of each design it was read at, by the design's name: a map's one, a report's each, and each
    a posterior confirming its claims was read at, under the same name. None of one that does not say them."""
    results = _results(record)
    try:
        read = [results["design"]] if "design" in results else [
            *results["designs"], *(one for confirming in results["confirming"] for one in confirming["designs"])]
        return [(one["name"], one) for one in read]
    except (KeyError, TypeError):
        return []


def told_records(key: str, records: Sequence[RecordRead], counts, current) -> ToldRecords:
    """The records of the check ``key`` among ``records`` that ``counts`` says were made for what is asked of and that
    can be read: the newest that ``current`` says was made from what is so now (True), or cannot say (None: a part of it
    has not been looked at), and the newest made since it that ``current`` says was not (False, or, where a design's
    recordings are others now, that design as the window names it)."""
    own = sorted((record for record in _of_check(set_entry(key), records) if counts(record)
                  and check_readings.read_set(key, record.manifest).counts), key=_newest_first, reverse=True)
    stale, elsewhere = None, ""
    for record in own:
        holds = current(record)
        if holds is True or holds is None:
            return ToldRecords(record, stale, compared=holds is True, elsewhere=elsewhere)
        if stale is None:
            stale, elsewhere = record, holds or ""
    return ToldRecords(None, stale, elsewhere=elsewhere)


def designs_told(held: SetHeld, records: Sequence[RecordRead]) -> tuple:
    """The designs the reports and the maps of the posterior in use were read at, by their names, whose recordings now
    decide whether each is current."""
    if held.posterior is None:
        return ()
    return tuple(sorted({name for key in ("report", "local_map") for record in _of_check(set_entry(key), records)
                         if _parent(record, "posterior") == held.posterior for name, _entry in _designs_read(record)
                         if isinstance(name, str)}))


def _still_holds(name: str, entry: Mapping, now: Mapping, files: "Mapping | None") -> "bool | str | None":
    """Whether what a record keeps of its design ``name`` (``entry``) is of the design as it is ``now``
    (``told_of_posterior``): True where it is, None where the design was not looked at; where it is not, the design as
    the window names it, its recordings being others now, or False, those it was read at being not known."""
    if not isinstance(entry.get("sha256"), str):
        return False
    if name not in now:
        return None
    if now[name] is None:
        return False
    same, recordings = set_readings.held_at(entry, now[name], (now[name],), files)
    return True if same else check_readings.design_words(name) if recordings else False


def told_of_posterior(key: str, held: SetHeld, records: Sequence[RecordRead], now: Mapping,
                      files: "Mapping | None" = None) -> ToldRecords:
    """The records of the report or of the map (``key``) of the posterior in use. ``now`` holds each design the last
    reading looked at, by its name, the experiment the posterior is read at there now, None for one that could not be
    read; ``files`` the experiments of the model's folder, by their digests, which tell what a record that keeps no text
    was read at. A design that is not in ``now`` was not looked at and is not judged, unless another of the record's
    settles it. A narrowed posterior is read at its round's design, which no file holds, so its records are current by
    the posterior alone."""
    def current(record) -> "bool | str | None":
        if held.narrowed:
            return True
        said = [_still_holds(name, entry, now, files) for name, entry in _designs_read(record)]
        settled = [one for one in said if one is not None and one is not True]
        return settled[0] if settled else None if None in said else bool(said)

    if held.posterior is None:
        return ToldRecords(None, None)
    return told_records(key, records, lambda record: _parent(record, "posterior") == held.posterior, current)


def told_rough(records: Sequence[RecordRead], *, model: str, experiment: tuple, bounds: tuple,
               units: tuple | None) -> ToldRecords:
    """The records of the rough report of ``model`` at an ``experiment`` on a ``bounds`` file, each by its name (the file
    by its path) and the sha256 of what it holds now: the current one was read from both as they are, in the same
    ``units``. One whose points were drawn from a prior is measured against that prior and not against the box, and
    counts for nothing here."""
    path = str(bounds[0]).replace("\\", "/")

    def settings_of(record) -> Mapping:
        settings = _body(record).get("settings")
        return settings if isinstance(settings, Mapping) else {}

    def named(record) -> tuple:
        settings = settings_of(record)
        read = [settings.get(key) if isinstance(settings.get(key), Mapping) else {} for key in ("experiment", "bounds")]
        return *read, record.manifest.get("config") if isinstance(record.manifest.get("config"), Mapping) else {}

    def counts(record) -> bool:
        of, file, config = named(record)
        written = str(file.get("path") or "").replace("\\", "/")
        return (of.get("name") == experiment[0] and config.get("model") == model and bool(written)
                and PurePosixPath(written).name == PurePosixPath(path).name and settings_of(record).get("prior") is None)

    def current(record) -> bool:
        of, file, config = named(record)
        written = config.get("units")
        read = (of.get("sha256"), file.get("sha256"))
        return (None not in read and read == (experiment[1], bounds[1])
                and (tuple(written) if isinstance(written, list) else None) == units)

    return told_records("rough", records, counts, current)


def told_row(key: str, held: SetHeld, records: Sequence[RecordRead], now: Mapping,
             files: "Mapping | None" = None) -> CheckRow:
    """The row of the report or of the map (``key``) at the Checks step: what its current record says, or that it is not
    run yet, with what it reads, or that there is one read at other recordings than its design's now, or at a file
    changed since. One whose designs have not been looked at yet says so after what it says."""
    if held.posterior is None:
        return (_row(key, "Waiting for a posterior", reason=NEEDS_POSTERIOR_TEXT) if held.prior is not None
                else _row(key, "Waiting for a prior", reason=NEEDS_PRIOR_TEXT))
    told = told_of_posterior(key, held, records, now, files)
    if told.current is None:
        then = (stale_text(told) if told.stale is not None else
                check_readings.REPORT_RUNS_TEXT if key == "report" else check_readings.MAP_RUNS_TEXT)
        return _row(key, "Not run yet", then)
    when = _local(told.current)
    reading = check_readings.read_set(key, told.current.manifest)
    words = reading.words if told.compared else f"{reading.words} {NOT_COMPARED_TEXT}"
    return CheckRow(key, reading.state, _line(reading.state, when, words), when, told.current, (), "")


#: What has become of a cell's file since a point was read at it: other values in it, or no file.
CELL_CHANGED, CELL_GONE = "changed", "gone"


def cells_since(record: "RecordRead | None", cells: Mapping) -> dict:
    """The cells the points of ``record``, a map or a rough report, were read at whose files no longer hold the values
    each point holds, ``CELL_CHANGED`` or ``CELL_GONE`` by the cell's name; ``cells`` is what each cell file of the
    model holds now, its values by their parameters (None for one that cannot be read), by its name. None of a record
    whose points cannot be read, which shows none."""
    found: dict = {}
    try:
        for point in () if record is None else _results(record)["points"]:
            for name in point["cells"]:
                if name not in cells:
                    found[name] = CELL_GONE
                elif any((cells[name] or {}).get(one) != value for one, value in point["values"].items()):
                    found[name] = CELL_CHANGED
    except (KeyError, TypeError, AttributeError):
        return {}
    return found


def stale_text(told: ToldRecords, changed: str = CHANGED_SINCE_TEXT) -> str:
    """That the stale record of ``told`` is not shown and why, with its day: read at other recordings than a design's
    now, else in the words ``changed``."""
    day = made_on(told.stale)
    return READ_ELSEWHERE_TEXT.format(day, told.elsewhere) if told.elsewhere else changed.format(day)


def made_on(record: RecordRead) -> str:
    """The day ``record`` was made, in the window's words, or its id where it does not say."""
    return _date(_local(record)) or _ident(record)


#: When the card test last finished, said after what it does.
CARD_LAST_TEXT = "It last finished on {}."


def set_rows(held: SetHeld, records: Sequence[RecordRead], histories: Sequence[Mapping],
             files: "Mapping | None" = None) -> tuple[CheckRow, ...]:
    """Every row of a set posterior's checks, in the list's order, for what is ``held``, from the check ``records`` and
    the run ``histories`` of the records folder in use, oldest first, and the model's experiment ``files`` by their
    digests: the rule's three designs, and a narrowed posterior's round's design after them; then the informing checks
    and the tool. With no posterior in use the designs and the checks of a posterior wait for one, or for a prior while
    none is in use either."""
    found: list = []
    if held.posterior is None:
        waiting, reason = (("Waiting for a posterior", NEEDS_POSTERIOR_TEXT) if held.prior is not None
                           else ("Waiting for a prior", NEEDS_PRIOR_TEXT))
        found.extend(_row(DESIGN_KEY.format(design), waiting, reason=reason) for design in DESIGNS)
    else:
        found.extend(_design_rows(held, records, files))
    narrowed = held.posterior is not None and held.narrowed
    waits = held.posterior is None and held.prior is None
    step = check_readings.STEP_RUNS_NARROWED_TEXT if narrowed else check_readings.STEP_RUNS_TEXT
    for key, before in (("step", step),
                        ("input_use", check_readings.INPUT_USE_RUNS_EACH_TEXT.format(held.members) if held.members
                         else check_readings.INPUT_USE_RUNS_ONE_TEXT)):
        one = set_entry(key)
        found.append(_row(key, "Waiting for a prior", reason=NEEDS_PRIOR_TEXT) if waits
                     else _informing_of_posterior(one, held, records, before=before))
    found.append(_timing_row(set_entry("timing"), held, records))
    found.append(_tool_row(set_entry("card_test"), held, histories))
    return tuple(found)


def _set_second_line(deciding) -> str:
    for states, one, several in ((("Failed",), FAILED_COUNT_TEXT, FAILED_COUNT_TEXT),
                                 (("Waiting for a posterior",), ONE_WAITS_TEXT, SEVERAL_WAIT_TEXT),
                                 (("Not run yet", "Waiting for a prior"), NOT_RUN_COUNT_TEXT, NOT_RUN_COUNT_TEXT)):
        count = sum(row.state in states for row in deciding)
        if count:
            return (one if count == 1 else several).format(count)
    return ""


def _held_to_learning(row: CheckRow) -> str:
    """What the headline says of a design's ``row`` whose deciding record of the pass rule held the posterior to having
    learned something: that no bar on its narrowing was measured, or that it was on other recordings; "" for any
    other."""
    entry = rule_entry(row.record, row.read_as)
    floor = entry.get("floor") if entry is not None else None
    if not isinstance(floor, Mapping) or floor.get("rule") != set_readings.LEARNED_RULE:
        return ""
    elsewhere = set_readings.measured_elsewhere(floor)
    return LEARNED_TEXT if elsewhere is None else LEARNED_ELSEWHERE_TEXT.format(*elsewhere)


def set_summary(found: Sequence[CheckRow], *, held: SetHeld, goes_on: bool = True) -> ChecksSummary:
    """What the chain of steps and Home read of a set posterior's checks: the designs passed, of the three, or of the
    one a narrowed posterior is decided at; whether one failed; whether one is still open; the headline and the
    sentence under it, which says that an inference can be run only where what is in use can be gone on from
    (``goes_on``). The informing checks never fail the posterior, nor hold the checks open."""
    deciding = [row for row in found if row.key in SET_DECIDING and row.state != "Does not apply"]
    passed, of = sum(row.state == "Passed" for row in deciding), len(deciding)
    failed = [row for row in deciding if row.state == "Failed"]
    still = [row for row in deciding if row.state != "Passed"]
    narrowed = held.posterior is not None and held.narrowed
    if narrowed:
        said = ROUND_PASSED_TEXT if deciding and not still else ROUND_NOT_PASSED_TEXT
        count = ROUND_COUNT_PASSED_TEXT if deciding and not still else ROUND_COUNT_OPEN_TEXT
    else:
        said, count = RULE_HEADLINE_TEXT.format(passed, of), DESIGNS_COUNT_TEXT.format(passed, of)
    if held.prior is None and held.posterior is None:
        sentence = NOTHING_YET_TEXT
    elif held.posterior is None:
        sentence = RULE_NEEDS_POSTERIOR_TEXT
    elif failed:
        sentence = FAILED_TEXT.format(_in_passing([set_entry(row.key).name for row in failed], EACH_WORD))
    elif still:
        sentence = (ROUND_OPEN_TEXT if narrowed else RULE_ONE_OPEN_TEXT if len(still) == 1
                    else RULE_OPEN_TEXT.format(len(still)))
        if not goes_on:
            left = sentence.removeprefix(_CAN_BE_RUN)
            sentence = left[:1].upper() + left[1:]
    else:
        sentence = ROUND_ALL_PASSED_TEXT if narrowed else RULE_ALL_PASSED_TEXT
    learned = next(filter(None, map(_held_to_learning, deciding)), "")
    if held.posterior is not None and learned:
        sentence = f"{sentence} {learned}"
    if held.posterior is not None and not held.driven:
        sentence = f"{sentence} {NEVER_DRIVEN_TEXT}"
    if held.posterior is not None and held.never_driven:
        sentence = f"{sentence} {NEVER_ON_TEXT.format(f' {EITHER_WORD} '.join(held.never_driven))}"
    return ChecksSummary(passed, of, bool(failed), False, bool(still),
                         held.prior is not None or held.posterior is not None, _set_second_line(deciding), said,
                         sentence, 0, count)
