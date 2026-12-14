"""How a check's record is read, as values: the comparison of the share of unusable driven recordings a training's
simulation set holds with the audit of its prior, which a run's page still reads; the marker each state is drawn with;
and the checks of a posterior trained on sets of recordings: the figures of each design of the pass rule, the records
of the checks that inform, and what a stop of the pass rule or of the card test keeps.

The comparison and the use of each part of the input are judged by rules that live here, each number a named constant
with its reason; they are science numbers that live outside the engine.

Nothing here imports the toolkit, torch or the engine's settings: only the checks' keys, the window's words for a date
and a number, beside the standard library.
"""
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from .check_catalogue import ALL_DESIGNS_KEY, DESIGN_KEY
from .texts import date_text, duration_text, number_text


#: How far the simulation set's share may lie from the audit's, in points, and still be fine; and beyond how many points
#: the advice is to stop the fit. Between the two it is a reason to look closer. The owner's limits.
COMPARISON_FINE_POINTS = 3.0
COMPARISON_FAILED_POINTS = 5.0
#: The scopes of a training's total of unusable driven recordings that cover the whole simulation set: every batch of a
#: kept set, or a set that is not kept and was simulated whole by the one process. Any other covers part of it.
WHOLE_SET_SCOPES = ("every committed batch of the simulation cache", "this process only (no simulation cache)")
#: How a part's scope names the batches that were saved without their counts.
FIRST_UNCOUNTED = re.compile(r"the cache's first (?P<first>\d[\d,]*) batches")
#: The most decimals a difference is said to: past this it is said as it rounds.
MOST_DECIMALS = 6

#: What a record says when its check's deciding field cannot be read.
UNREADABLE_TEXT = "Its record cannot be read, so it does not count."

#: The comparison's sentences and messages.
NO_AUDIT_TEXT = ("There is no audit of {} to compare with. The simulation set holds {} % unusable driven recordings. "
                 "Run the audit in step 4, Checks, when this run has ended.")
NONE_COUNTED_TEXT = "Not compared: no driven recordings were counted."
PART_TEXT = "Not compared: the count covers {} batches, not the whole simulation set."
PART_FIRST_TEXT = ("Not compared: the count covers {} batches, not the whole simulation set; the first {} were saved "
                   "without their counts.")
FINE_TEXT = "Unusable driven recordings {} %. The audit read {} %; within 3 points is fine."
CLOSER_TEXT = ("Unusable driven recordings {} %. The audit read {} %; they differ by {} points; up to 5 is a reason to "
               "look closer.")
FAILED_TEXT = ("Unusable driven recordings {} %. The audit read {} %; they differ by {} points; beyond 5 the advice is "
               "to stop.")
ACCEPTED_TEXT = "A difference of {} points was accepted on {}."
CLOSER_MESSAGE = ("The simulation set and the audit differ by {} points. Look closer before leaving the fit to run: "
                  "step 4, Checks, shows the per-batch figures of both.")
STOP_KEPT_MESSAGE = ("The advice is to stop the fit and find out why. The fit is saved after every epoch, so a stop "
                     "keeps it and loses at most the epoch in progress; the training can be resumed later.")
STOP_NOT_KEPT_MESSAGE = ("The advice is to stop the fit and find out why. This training keeps no simulation set, so a "
                         "stop loses its simulations and its fit.")


@dataclass(frozen=True)
class Reading:
    """What one record of a check reads: its ``state``, one of ``SET_STATES``; ``words`` said after the state ("" for
    none); and whether it ``counts``: a record that does not count never decides, and its row reads "Not run yet"."""
    state: str
    words: str = ""
    counts: bool = True


@dataclass(frozen=True)
class Comparison:
    """The share of unusable driven recordings in a training's simulation set against its prior's audit: the
    ``difference`` in points (None when nothing is compared), the ``state`` it reads, the ``sentence`` the run's
    health row and the check say, and the ``message`` its page says with it ("" for none)."""
    difference: float | None
    state: str
    sentence: str
    message: str


def _real(value) -> float:
    """A real number a record holds; ValueError for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"not a number: {value!r}")
    return float(value)


def _share(fraction: float) -> str:
    """A share as the comparison says it: per cent, to one decimal."""
    return f"{fraction * 100:.1f}"


def _points(difference: float, limit: float) -> str:
    """A difference in points as the comparison says it: to one decimal, or as many more as it takes for a difference
    above ``limit`` not to read as ``limit`` itself."""
    decimals = 1
    while float(f"{difference:.{decimals}f}") <= limit < difference and decimals < MOST_DECIMALS:
        decimals += 1
    return f"{difference:.{decimals}f}"


def _when(moment) -> str:
    """A moment handed as a time or as its text, in the window's words, in local time; "" for neither."""
    if isinstance(moment, str):
        try:
            moment = datetime.fromisoformat(moment)
        except ValueError:
            return ""
    if not isinstance(moment, datetime):
        return ""
    return date_text(moment.astimezone() if moment.tzinfo is not None else moment)


def compare(*, unusable: int, total: int, scope: str, audit_fraction: float | None, accepted: Mapping | None = None,
            batches: int | None = None, prior_words: str = "the prior in use", kept_set: bool = True) -> Comparison:
    """The simulation set's ``unusable`` of ``total`` driven recordings, over ``batches`` batches and of the ``scope``
    the engine's total names, against ``audit_fraction``, the audit's share of its prior (``prior_words``, as a
    sentence names it), None when no audit counts. The difference is taken from the two counts, never the rounded share,
    in points and unrounded. The first that holds decides: nothing counted; a count of part of the set; no audit; then
    the bands. ``accepted``, the acceptance of a difference to look closer at (its moment under "at"), turns that band
    into a pass. ``kept_set`` says whether the training keeps its simulation set, which the advice to stop says. Never
    raises, and never divides by nought."""
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0 or not isinstance(unusable, int):
        return Comparison(None, "Not compared", NONE_COUNTED_TEXT, NONE_COUNTED_TEXT)
    if scope not in WHOLE_SET_SCOPES:
        found = FIRST_UNCOUNTED.search(scope) if isinstance(scope, str) else None
        counted = number_text(batches) if isinstance(batches, int) else "some"
        sentence = (PART_FIRST_TEXT.format(counted, found["first"]) if found is not None
                    else PART_TEXT.format(counted))
        return Comparison(None, "Not compared", sentence, sentence)
    share = unusable / total
    if not isinstance(audit_fraction, (int, float)) or isinstance(audit_fraction, bool):
        sentence = NO_AUDIT_TEXT.format(prior_words, _share(share))
        return Comparison(None, "Waiting for the audit", sentence, sentence)
    difference = abs(share - audit_fraction) * 100
    ours, theirs = _share(share), _share(audit_fraction)
    if difference <= COMPARISON_FINE_POINTS:
        return Comparison(difference, "Passed", FINE_TEXT.format(ours, theirs), "")
    if difference <= COMPARISON_FAILED_POINTS:
        said = _points(difference, COMPARISON_FINE_POINTS)
        sentence = CLOSER_TEXT.format(ours, theirs, said)
        moment = _when(accepted.get("at")) if isinstance(accepted, Mapping) else ""
        if moment:
            return Comparison(difference, "Passed", f"{sentence} {ACCEPTED_TEXT.format(said, moment)}", "")
        return Comparison(difference, "Look closer", sentence, CLOSER_MESSAGE.format(said))
    said = _points(difference, COMPARISON_FAILED_POINTS)
    return Comparison(difference, "Failed", FAILED_TEXT.format(ours, theirs, said),
                      STOP_KEPT_MESSAGE if kept_set else STOP_NOT_KEPT_MESSAGE)


# ── what a record says, in the window's words ──
#: The marker each state is drawn with: waiting or not run yet, running, passed, to look closer at or not compared,
#: failed, not applying, and an informing check's or a tool's done.
STATE_MARKERS = {"Not run yet": "later", "Running": "now", "Passed": "fine", "Look closer": "warn", "Failed": "err",
                 "Waiting for a prior": "later", "Waiting for a posterior": "later",
                 "Waiting for the simulations": "later", "Waiting for the audit": "later", "Not compared": "warn",
                 "Does not apply": "none", "Done": "done"}


#: The one-run rule, as a check's run says it.
ONE_AT_A_TIME_TEXT = "Nothing else can run until it ends."
#: The checks that keep nothing but their result, which their run's history holds.
KEEPS_NOTHING = ("timing", "card_test")


def _is_whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


#: The seconds of a minute, as a length of time is said in them.
MINUTE_S = 60


def _number(value) -> "float | None":
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ── the checks of a posterior trained on sets of recordings ──
# The pass rule decides, a row a design, from its records read at the checks' full sizes alone
# (``core.gui.set_readings``). The step check, the use of each part of the input and the timing of a short fit inform:
# each record of theirs reads "Done", or for the step check "Look closer", never "Passed" or "Failed", since no bar of
# theirs says whether a posterior can be trusted. The card test is a tool and keeps nothing but its run's result.

#: Every state a row of a set posterior's checks can read.
SET_STATES = ("Not run yet", "Running", "Passed", "Failed", "Look closer", "Done", "Does not apply",
              "Waiting for a prior", "Waiting for a posterior", "A tool")
#: The marker beside each of those states: a tool's is the marker of no state, as a check that does not apply.
SET_STATE_MARKERS = {**{state: STATE_MARKERS[state] for state in SET_STATES if state in STATE_MARKERS},
                     "A tool": "none"}
#: The share of its observations the predictive check may flag and still pass: the set path's own, written here as a
#: number because the module that holds it loads torch; a test holds the two equal.
PREDICTIVE_SHARE = 0.04
#: How many standard errors the step check's paired difference may lie from nought before it asks for a closer look:
#: the set path's own, held equal by a test.
STEP_ERRORS = 3
#: The design whose floor is judged for an amortized posterior, as the pass rule's record names it.
FLOOR_DESIGN = "spontaneous-pair"
#: The design a narrowed posterior is checked at, as the pass rule's record names it.
ROUND_DESIGN = "round"

#: What the one button that runs the pass rule at every design does, said beside it: the designs that passed are read
#: again with the others.
ALL_THREE_TEXT = "The three designs run one after another, in about 50 minutes."
ALL_THREE_AGAIN_TEXT = ("The three designs run one after another, in about 50 minutes; the {} that passed are read "
                        "again.")
ALL_THREE_ONE_AGAIN_TEXT = ("The three designs run one after another, in about 50 minutes; the one that passed is "
                            "read again.")
#: What a stop of the pass rule keeps, as its stop's question, the close's question, the reason Windows is given at the
#: end of a session and its run's end say it: each design's calibration and its predictive check write their records
#: as each finishes, and the rule's own record, the one that decides, is written last; at every design, and at one.
#: And the other answer of its stop, which stops the rule and discards none of the records already written.
PASS_RULE_DECIDES_TEXT = ("The pass rule's own record, which alone decides, is written only when it finishes: a stopped "
                          "rule decides no design, and must be run again to decide.")
PASS_RULE_STOP_TEXT = ("The calibration and the predictive check of each design already finished stay in Records. "
                       + PASS_RULE_DECIDES_TEXT)
PASS_RULE_ONE_STOP_TEXT = ("A calibration or a predictive check already finished at this design stays in Records. "
                           + PASS_RULE_DECIDES_TEXT)
PASS_RULE_STOP_ANSWER = "Stop the pass rule"
#: What a stop of the card test keeps: it works in a scratch store that goes when it ends, and only a finished test
#: keeps its result, in its run's history.
CARD_STOP_TEXT = ("The card test works in a scratch store that goes with it, and only a finished test keeps its "
                  "result, in the run's history: nothing of this one is kept.")


def stop_kept_text(key) -> "str | None":
    """What a stop of the check ``key`` keeps, where it is not what every check's stop keeps (a check writes its record
    only when it finishes): the pass rule's, at every design or at one, and the card test's; None for any other."""
    if key == ALL_DESIGNS_KEY:
        return PASS_RULE_STOP_TEXT
    if isinstance(key, str) and key.startswith(DESIGN_KEY.format("")):
        return PASS_RULE_ONE_STOP_TEXT
    return CARD_STOP_TEXT if key == "card_test" else None


#: What the result page of a design says of its predictive check, which is not sharp, and of its references.
NOT_SHARP_TEXT = ("This check is not sharp. In development it never flagged white noise or cells outside the box, and "
                  "a pure tone only sometimes.")
REFERENCES_TEXT = "Its references are reported, not judged."
#: What a design's row says of a pass-rule record read at less than the checks' full sizes.
REDUCED_RULE_TEXT = "Read only at a reduced size, which does not decide; its figures are reported."

#: A design's figures, a row each: what is read, how, the reading, and what it is held against.
CALIBRATION_WORDS = "Calibration"
FLOOR_WORDS = "Floor"
PREDICTIVE_WORDS = "Predictive check"
LEAST_COVERAGE_WORDS = "least coverage at {:g}"
LINE_WORDS = "line {:.3f}"
NO_READING_WORDS = "no reading"
NARROWING_WORDS = "narrowing"
FLOOR_HELD_WORDS = "at most {:g}"
FLOOR_OVER_WORDS = "over {:g}"
FLOOR_REPORTED_WORDS = "narrowing, reported: judged at two recordings"
FLOOR_ELSEWHERE_WORDS = "judged at two recordings"
FLOOR_NARROWED_WORDS = "not judged for a narrowed posterior"
FLAGGED_WORDS = "cells flagged of {:,}"
FLAGGED_NOTHING_WORDS = "cells flagged"
AT_MOST_WORDS = "at most {:,}"
#: The level a design's least coverage is said at.
LEAST_LEVEL = 0.95

#: What the step check's record says, and what its row says before one exists.
STEP_CHANCE_TEXT = "The classifier is {} chance ({:.2f}, line {:.3f})"
PAST_WORDS, AT_WORDS = "past", "at"
#: What it says with no classifier trained, and of its paired difference.
STEP_UNTRAINED_TEXT = "The classifier was not trained: too few observations were read at both steps"
STEP_DENSITY_TEXT = "the same cells read {} in log density at half the step, {:.1f} errors, {} {}"
STEP_DENSITY_ALONE_TEXT = "the same cells read {} in log density at half the step"
STEP_NO_DENSITY_TEXT = "the log densities at the two steps could not be compared"
BEYOND_WORDS, WITHIN_WORDS = "beyond", "within"
#: What the step check's row says before a record of it exists, at the bench design or at a round's.
STEP_RUNS_TEXT = "Simulates observations at the bench design, at the step and at half the step."
STEP_RUNS_NARROWED_TEXT = "Simulates observations at its round's design, at the step and at half the step."
#: What the record of the use of each part of the input says, and what its row says before one exists.
INPUT_USE_ONE_TEXT = "The loss rises most with the part '{}' replaced by its mean: {}."
INPUT_USE_EACH_TEXT = "Read on each of the average's {} trainings; the loss rises most with {}."
INPUT_USE_MEMBER_TEXT = "'{}' in training {} ({})"
INPUT_USE_NONE_TEXT = "No part's rise could be read."
INPUT_USE_RUNS_EACH_TEXT = "Runs on each of the average's {} trainings."
INPUT_USE_RUNS_ONE_TEXT = "Runs on the posterior's one training."
#: What the timing's record says, and what its row says before one exists.
TIMING_TEXT = "One pass {:,} s; the training would run about {}."
TIMING_RUNS_TEXT = "Times one pass for the experiment the Training step names, with its settings."
#: What the card test's row says.
CARD_TOOL_TEXT = "Trains, checks and infers at a small size on the graphics card."


def _signed(value: float, spec: str) -> str:
    """A signed number as a reading says it, its minus a minus sign."""
    return format(value, "+" + spec).replace("-", "−")


def flagged_at_most(read: int) -> int:
    """The most of ``read`` observations the predictive check may flag and still pass: the engine passes a count of at
    most the share times the observations read, so the whole part of that product."""
    return math.floor(PREDICTIVE_SHARE * read)


def design_figures(design: str, least, floor, flagged, read) -> tuple[tuple[str, str, str, str], ...]:
    """A design's three figures as its block says them, a row each of what is read, how, the reading and what it is held
    against: the calibration's least coverage at 0.95 against its line (``least``, as the pass rule's record holds it);
    the floor's narrowing (``floor``) against its bar where it is judged, reported where it is not; and the cells the
    predictive check ``flagged`` of those it ``read`` against the most it may. "no reading" for each the design holds
    none of; a design whose floor is judged elsewhere says where."""
    coverage, line = (least or {}).get("coverage"), (least or {}).get("line")
    if _number(coverage) is None:
        calibration = (CALIBRATION_WORDS, LEAST_COVERAGE_WORDS.format(LEAST_LEVEL), NO_READING_WORDS, "")
    else:
        level = _number((least or {}).get("level")) or LEAST_LEVEL
        calibration = (CALIBRATION_WORDS, LEAST_COVERAGE_WORDS.format(level), f"{coverage:.3f}",
                       LINE_WORDS.format(line) if _number(line) is not None else "")
    spread = _number((floor or {}).get("spread"))
    if floor is None or (spread is None and not floor.get("judged")):
        if design == ROUND_DESIGN:
            held = (FLOOR_WORDS, FLOOR_NARROWED_WORDS, "", "")
        elif design == FLOOR_DESIGN:
            held = (FLOOR_WORDS, NARROWING_WORDS, NO_READING_WORDS, "")
        else:
            held = (FLOOR_WORDS, FLOOR_ELSEWHERE_WORDS, "", "")
    elif floor.get("judged") is True:
        bar = _number(floor.get("bar"))
        words = FLOOR_HELD_WORDS if floor.get("holds") is True else FLOOR_OVER_WORDS
        against = "" if bar is None else words.format(bar)
        held = (FLOOR_WORDS, NARROWING_WORDS, NO_READING_WORDS if spread is None else f"{spread:.3f}", against)
    else:
        held = (FLOOR_WORDS, FLOOR_NARROWED_WORDS if design == ROUND_DESIGN else FLOOR_REPORTED_WORDS,
                f"{spread:.3f}", "")
    if _is_whole(flagged) and _is_whole(read):
        predictive = (PREDICTIVE_WORDS, FLAGGED_WORDS.format(read), f"{flagged:,}",
                      AT_MOST_WORDS.format(flagged_at_most(read)))
    else:
        predictive = (PREDICTIVE_WORDS, FLAGGED_NOTHING_WORDS, NO_READING_WORDS, "")
    return calibration, held, predictive


def all_three_text(passed: int) -> str:
    """What is said beside the button that runs the pass rule at every design, when ``passed`` of them have passed."""
    if passed <= 0:
        return ALL_THREE_TEXT
    return ALL_THREE_ONE_AGAIN_TEXT if passed == 1 else ALL_THREE_AGAIN_TEXT.format(passed)


def _step_reading(results: Mapping) -> Reading:
    """The step check's record: "Look closer" when its classifier tells the two steps apart past chance or its paired
    difference lies beyond ``STEP_ERRORS`` standard errors, else "Done"; its figures after."""
    told, density = results["classifier"], results["log_density"]
    if told is None:
        said, past = STEP_UNTRAINED_TEXT, False
    else:
        past = told["past_chance"] is True
        said = STEP_CHANCE_TEXT.format(PAST_WORDS if past else AT_WORDS, _real(told["accuracy"]), _real(told["line"]))
    mean, errors, beyond = density.get("mean"), density.get("errors"), density.get("beyond") is True
    if _number(mean) is None:
        then = STEP_NO_DENSITY_TEXT
    elif _number(errors) is None:
        then = STEP_DENSITY_ALONE_TEXT.format(_signed(mean, ".2f"))
    else:
        then = STEP_DENSITY_TEXT.format(_signed(mean, ".2f"), abs(errors), BEYOND_WORDS if beyond else WITHIN_WORDS,
                                        STEP_ERRORS)
    return Reading("Look closer" if past or beyond else "Done", f"{said}; {then}.")


def _most_risen(parts) -> "tuple[str, float] | None":
    """The part whose replacement raises the loss most, with its rise; None when no part's rise was read."""
    read = [(entry["part"], _real(entry["rise"])) for entry in parts if _number(entry.get("rise")) is not None]
    return max(read, key=lambda one: one[1]) if read else None


def _input_use_reading(results: Mapping) -> Reading:
    """The use of each part of the input: "Done", for one training or for each member of an average, with the part
    whose replacement raises the loss most."""
    members = results.get("members")
    if isinstance(members, list):
        if not members:
            raise ValueError("an average's record names no member")
        most = [(entry["member"], _most_risen(entry["parts"])) for entry in members]
        said = [INPUT_USE_MEMBER_TEXT.format(found[0], member, _signed(found[1], ".4f"))
                for member, found in most if found is not None]
        return Reading("Done", INPUT_USE_EACH_TEXT.format(len(members), ", ".join(said)) if said
                       else INPUT_USE_NONE_TEXT)
    found = _most_risen(results["parts"])
    return Reading("Done", INPUT_USE_NONE_TEXT if found is None
                   else INPUT_USE_ONE_TEXT.format(found[0], _signed(found[1], ".4f")))


def _timing_reading(results: Mapping) -> Reading:
    """The timing of a short fit: "Done", with one pass's seconds and how long the training would run."""
    seconds, minutes = _real(results["seconds"]["pass"]), _real(results["estimate"]["minutes"])
    return Reading("Done", TIMING_TEXT.format(round(seconds), duration_text(minutes * MINUTE_S)))


#: How each informing check's record is read, by its key.
_SET_READERS = {"step": _step_reading, "input_use": _input_use_reading, "timing": _timing_reading}


def read_set(key: str, manifest: Mapping) -> Reading:
    """The reading of one record of the informing check ``key`` of a set posterior (the step check, the use of each
    part of the input, the timing), from its manifest as the store wrote it. Never "Passed" or "Failed"; never raises
    on what a manifest holds: one whose figures cannot be read does not count. KeyError for a key of no such check."""
    reader = _SET_READERS[key]
    try:
        return reader(manifest["body"]["results"])
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return Reading("Not run yet", UNREADABLE_TEXT, counts=False)


