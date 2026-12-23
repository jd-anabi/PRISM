"""How a check's record is read, as values: the marker each state is drawn with, and the checks of a posterior
trained on sets of recordings: the figures of each design of the pass rule, the records of the checks that inform, and
what a stop of the pass rule or of the card test keeps.

Where a reading is judged against a number, the number is a named constant here, with its reason: how many standard
errors the step check's paired difference may lie from nought (``STEP_ERRORS``), and the share of its observations
the predictive check may flag (``PREDICTIVE_SHARE``). Each is the set path's own, written here as a number because the
module that holds it loads torch; a test holds each equal to the set path's.

Nothing here imports the toolkit, torch or the engine's settings: only the checks' keys and the window's words, for a
duration and for several names, beside the standard library.
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass

from .check_catalogue import ALL_DESIGNS_KEY, DESIGN_KEY, DESIGNS, ROUND, set_entry
from .set_readings import LEARNED_RULE
from .step_facts import variables_words
from .texts import duration_text


#: What a record says when its check's deciding field cannot be read.
UNREADABLE_TEXT = "Its record cannot be read, so it does not count."


@dataclass(frozen=True)
class Reading:
    """What one record of a check reads: its ``state``, one of ``SET_STATES``; ``words`` said after the state ("" for
    none); and whether it ``counts``: a record that does not count never decides, and its row reads "Not run yet"."""
    state: str
    words: str = ""
    counts: bool = True


def _real(value) -> float:
    """A real number a record holds; ValueError for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"not a number: {value!r}")
    return float(value)


# ── what a record says, in the window's words ──
#: The marker each state is drawn with: waiting or not run yet, running, passed, to look closer at, failed, not
#: applying, and an informing check's or a tool's done.
STATE_MARKERS = {"Not run yet": "later", "Running": "now", "Passed": "fine", "Look closer": "warn", "Failed": "err",
                 "Waiting for a prior": "later", "Waiting for a posterior": "later",
                 "Waiting for the simulations": "later", "Does not apply": "none", "Done": "done"}


#: The one-run rule, as a check's run says it.
ONE_AT_A_TIME_TEXT = "Nothing else can run until it ends."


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
#: The design whose floor is judged for an amortized posterior the bar was measured for, as the pass rule's record names
#: it.
FLOOR_DESIGN = "spontaneous-pair"
#: The design a narrowed posterior is checked at, as the pass rule's record names it.
ROUND_DESIGN = "round"

#: What the one button that runs the pass rule at every design does, said beside it: the designs that passed are read
#: again with the others. The time is that of a posterior of so many variables, each design read with every set of them
#: the training drew; none is said for a count no time was measured of.
ALL_THREE_TIMES = {1: ", in about 50 minutes", 2: ", in about three and a half hours"}
#: What those times were measured on: the hair bundle's typed model, its largest set so many recordings of so many seconds
#: in all. The largest set takes nearly the whole of the time, so of the three it alone is compared (``timed``).
TIMED_MODEL, TIMED_LARGEST = "HAIRBUNDLEGATINGSPRING3D", (32, 320.0)
#: How many sets run, then their time or what they record, then what is read again.
ALL_THREE_TEXT = "{}{}."
ALL_THREE_AGAIN_TEXT = "{}{}; the {} that passed are read again."
ALL_THREE_ONE_AGAIN_TEXT = "{}{}; the one that passed is read again."
#: How many sets run, by their count, a set whose recordings are those of one before it being read once; and, where no time
#: was measured, what they record in all, which the time follows.
ALL_RUN = "The three sets run one after another"
SETS_RUN = {2: "Two of the three sets hold the same recordings, so two run, one after another",
            1: "The three sets hold the same recordings, so one runs"}
SETS_RECORD, ONE_SET_RECORDS = ": sets of {} recordings, {} s recorded in all", ": {} recording{}, {} s recorded in all"
#: After it, since nothing in what they record says how long the rule takes on another model.
NO_TIME_KNOWN_TEXT = "How long that takes is not known."
#: The seconds recorded in all from which they are said whole, where six figures are whole seconds. Under it they are said
#: in six figures: a recording is a whole number of frames, so at an interval of no short decimal its length is a hair off
#: the one a person typed.
WHOLE_SECONDS_FROM = 1e5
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


#: What the result page of a design says of its predictive check, which is not sharp, and of its references: what was
#: found of the hair bundle's typed model, and, of any other, where to read how sharp it is.
NOT_SHARP_TEXT = ("This check is not sharp. In development it never flagged white noise or cells outside the box, and "
                  "a pure tone only sometimes.")
NOT_SHARP_HERE_TEXT = ("This check may not be sharp: its references say how many recordings unlike the model's it flagged "
                       "here.")
REFERENCES_TEXT = "Its references are reported, not judged."
#: What a design's row says of a pass-rule record read at less than the checks' full sizes; the row shows none of its
#: figures, so it says no more than that.
REDUCED_RULE_TEXT = "Read only at a reduced size, which does not decide."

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
#: The same for a posterior with no measured bar, judged at another design by the parameter that narrowed most.
FLOOR_REPORTED_AT_WORDS = "narrowing, reported: judged at {}"
FLOOR_ELSEWHERE_AT_WORDS = "judged at {}"
BEST_WORDS = "narrowing of {}, the narrowest"
BEST_BUT_WORDS = "narrowing of {}, the narrowest, {} not counted"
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
#: What the step check's row says before a record of it exists, at the usual set or at a round's design.
STEP_RUNS_TEXT = "Simulates observations at your usual set, at the step and at half the step."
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
#: And of an experiment of several variables, which a narrowing round does not take.
CARD_SEVERAL_TEXT = "The experiment records several variables, so it leaves out the narrowing round."


def _signed(value: float, spec: str) -> str:
    """A signed number as a reading says it, its minus a minus sign."""
    return format(value, "+" + spec).replace("-", "−")


def flagged_at_most(read: int) -> int:
    """The most of ``read`` observations the predictive check may flag and still pass: the engine passes a count of at
    most the share times the observations read, so the whole part of that product."""
    return math.floor(PREDICTIVE_SHARE * read)


def best_narrowing(floor) -> tuple:
    """The parameter a ``floor`` says narrowed most and its narrowing; None and None for one that names none."""
    best = floor.get("best") if isinstance(floor, Mapping) else None
    if not isinstance(best, Mapping):
        return None, None
    parameter, narrowing = best.get("parameter"), _number(best.get("narrowing"))
    return (parameter, narrowing) if isinstance(parameter, str) and narrowing is not None else (None, None)


def left_out(floor) -> tuple:
    """The parameters a ``floor`` says were not looked at for the one that narrowed most, by name: a temperature. None for
    a floor that names none, as every one of a record made before they were named."""
    held = floor.get("left_out") if isinstance(floor, Mapping) else None
    return tuple(map(str, held)) if isinstance(held, list) else ()


def time_scale_drawn_again(floor) -> "tuple[str, float, float | None] | None":
    """The time scale a ``floor`` says was drawn again, its recordings too long for a part of its range: its name, that
    part as a share, and its narrowing read against the rest (None when it could not be read). None for a floor that
    names none, as every one of a record made before one was named."""
    held = floor.get("time_scale") if isinstance(floor, Mapping) else None
    if not isinstance(held, Mapping):
        return None
    parameter, share = held.get("parameter"), _number(held.get("drawn_again"))
    return (parameter, share, _number(held.get("narrowing"))) if isinstance(parameter, str) and share else None


def in_a_sentence(name: str) -> str:
    """A set's name inside a sentence."""
    return name[:1].lower() + name[1:]


def design_figures(design: str, least, floor, flagged, read,
                   judged_at: "str | None" = None) -> tuple[tuple[str, str, str, str], ...]:
    """A design's three figures as its block says them, a row each of what is read, how, the reading and what it is held
    against: the calibration's least coverage at 0.95 against its line (``least``, as the pass rule's record holds it);
    the floor's narrowing (``floor``) against its bar where it is judged, reported where it is not, and for a posterior
    no bar was measured for the narrowing of the parameter that narrowed most against that; and the cells the predictive
    check ``flagged`` of those it ``read`` against the most it may. "no reading" for each the design holds none of; a
    design whose floor is judged elsewhere says where: at the design its floor names, or, with no floor, at
    ``judged_at`` (two spontaneous recordings where neither says)."""
    coverage, line = (least or {}).get("coverage"), (least or {}).get("line")
    if _number(coverage) is None:
        calibration = (CALIBRATION_WORDS, LEAST_COVERAGE_WORDS.format(LEAST_LEVEL), NO_READING_WORDS, "")
    else:
        level = _number((least or {}).get("level")) or LEAST_LEVEL
        calibration = (CALIBRATION_WORDS, LEAST_COVERAGE_WORDS.format(level), f"{coverage:.3f}",
                       LINE_WORDS.format(line) if _number(line) is not None else "")
    spread = _number((floor or {}).get("spread"))
    where = (floor.get("judged_at") if floor is not None else judged_at) or FLOOR_DESIGN
    at_two = where == FLOOR_DESIGN
    if floor is None or (spread is None and not floor.get("judged")):
        if design == ROUND_DESIGN:
            held = (FLOOR_WORDS, FLOOR_NARROWED_WORDS, "", "")
        elif design == where:
            held = (FLOOR_WORDS, NARROWING_WORDS, NO_READING_WORDS, "")
        else:
            held = (FLOOR_WORDS, FLOOR_ELSEWHERE_WORDS if at_two else
                    FLOOR_ELSEWHERE_AT_WORDS.format(in_a_sentence(design_words(where))), "", "")
    elif floor.get("judged") is True:
        bar = _number(floor.get("bar"))
        words = FLOOR_HELD_WORDS if floor.get("holds") is True else FLOOR_OVER_WORDS
        against = "" if bar is None else words.format(bar)
        how = NARROWING_WORDS
        if floor.get("rule") == LEARNED_RULE:
            parameter, spread = best_narrowing(floor)
            left = left_out(floor)
            how = (NARROWING_WORDS if parameter is None else
                   BEST_BUT_WORDS.format(parameter, variables_words(left)) if left else BEST_WORDS.format(parameter))
        held = (FLOOR_WORDS, how, NO_READING_WORDS if spread is None else f"{spread:.3f}", against)
    else:
        held = (FLOOR_WORDS, FLOOR_NARROWED_WORDS if design == ROUND_DESIGN else FLOOR_REPORTED_WORDS if at_two else
                FLOOR_REPORTED_AT_WORDS.format(in_a_sentence(design_words(where))), f"{spread:.3f}", "")
    if _is_whole(flagged) and _is_whole(read):
        predictive = (PREDICTIVE_WORDS, FLAGGED_WORDS.format(read), f"{flagged:,}",
                      AT_MOST_WORDS.format(flagged_at_most(read)))
    else:
        predictive = (PREDICTIVE_WORDS, FLAGGED_NOTHING_WORDS, NO_READING_WORDS, "")
    return calibration, held, predictive


def timed(model: str, sets) -> bool:
    """Whether the times of the pass rule were measured on ``model`` at such ``sets``, each a count of recordings with the
    seconds they last in all, the largest last."""
    return model == TIMED_MODEL and bool(sets) and tuple(sets[-1]) == TIMED_LARGEST


def _in_all(seconds: float) -> str:
    """So many seconds recorded, as a sentence gives them (``WHOLE_SECONDS_FROM``)."""
    return f"{seconds:,.0f}" if seconds >= WHOLE_SECONDS_FROM else f"{seconds:,.6g}"


def all_three_text(passed: int, variables: "int | None", sets=()) -> str:
    """What is said beside the button that runs the pass rule at every design, when ``passed`` of them have passed, for a
    posterior of ``variables`` variables, or None where no time was measured on its model at its sets (``timed``). With no
    time to say, how many of ``sets`` run and what they record in all, and that the time is not known; nothing of them
    where they could not be read."""
    said, then = ALL_THREE_TIMES.get(variables, ""), ""
    runs = ALL_RUN if said else SETS_RUN.get(len(sets), ALL_RUN)
    if sets and not said:
        counts, seconds = [f"{count:,}" for count, _seconds in sets], _in_all(sum(length for _count, length in sets))
        said = (ONE_SET_RECORDS.format(counts[0], "" if counts[0] == "1" else "s", seconds) if len(sets) == 1 else
                SETS_RECORD.format(f"{', '.join(counts[:-1])} and {counts[-1]}", seconds))
        then = f" {NO_TIME_KNOWN_TEXT}"
    text = ALL_THREE_TEXT if passed <= 0 else ALL_THREE_ONE_AGAIN_TEXT if passed == 1 else ALL_THREE_AGAIN_TEXT
    return text.format(runs, said, passed) + then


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


#: What a record of the identifiability report says in its row: the designs it read, and at a threshold how many claims
#: it makes and how each stands, or that none can be judged.
REPORT_ONE_TEXT = "Read at {}."
REPORT_SEVERAL_TEXT = "Read at {:,} designs."
REPORT_CLAIMS_TEXT = "At a threshold of {:g} it makes {} that a parameter needs a variable: {}."
REPORT_NO_CLAIM_TEXT = "At a threshold of {:g} it makes no claim that a parameter needs a variable."
REPORT_UNJUDGED_TEXT = "At a threshold of {:g} nothing can be judged: every set of variables read holds every variable."
ONE_CLAIM_WORDS, CLAIMS_WORDS = "1 claim", "{:,} claims"
#: How many of a report's claims stand how: one that no other posterior was asked of, or whose confirming posterior could
#: not be read, is not confirmed.
CONFIRMED_CLAIMS_WORDS, UNCONFIRMED_CLAIMS_WORDS = "{:,} confirmed", "{:,} not confirmed"
#: And how many the confirming posterior speaks against, with why.
REFUTED_CLAIMS_WORDS = "{:,} refuted, since a posterior trained without the variable reaches the threshold too"
#: A map's or a rough report's design and points, and what the rows of the report and of the map say before a record.
POINTS_TEXT = "Read at {}: {:,} of {:,} points read."
REPORT_RUNS_TEXT = "Reads how much the posterior narrows each parameter."
MAP_RUNS_TEXT = "Reads what a design's recordings tell of each parameter near a point."


def design_words(name) -> str:
    """What the window calls the design a record names ``name``: the pass rule's by their rows' names, any other by its
    own."""
    name = str(name)
    return set_entry(DESIGN_KEY.format(name)).name if name in (*DESIGNS, ROUND) else name


def _claims_words(results: Mapping) -> str:
    """What a report given a threshold claims: how many claims that a parameter needs a variable, and how many of them a
    posterior trained without the variable confirmed, left unconfirmed or refuted, never that the variable is needed,
    which one posterior alone does not settle; that it makes none; or that none can be judged, where every set of
    variables read holds every variable."""
    threshold, claims = _real(results["threshold"]), results["claims"]
    if not claims:
        read = {name for one in results["designs"] for subset in one["subsets"] for name in subset["variables"]}
        unjudged = {entry["variable"] for entry in results.get("not_judged") or () if "parameter" not in entry}
        return (REPORT_UNJUDGED_TEXT if read and read <= unjudged else REPORT_NO_CLAIM_TEXT).format(threshold)
    confirmed = sum(claim["status"] == "confirmed" for claim in claims)
    refuted = sum(claim["status"] == "not confirmed" for claim in claims)       # the record's word for a refuted one
    stand = ", ".join(words.format(count) for words, count in (
        (CONFIRMED_CLAIMS_WORDS, confirmed), (UNCONFIRMED_CLAIMS_WORDS, len(claims) - confirmed - refuted),
        (REFUTED_CLAIMS_WORDS, refuted)) if count)
    return REPORT_CLAIMS_TEXT.format(threshold, ONE_CLAIM_WORDS if len(claims) == 1 else CLAIMS_WORDS.format(len(claims)),
                                     stand)


def _report_reading(results: Mapping) -> Reading:
    """The identifiability report: "Done", with the designs it read, and with a threshold what it claims
    (``_claims_words``)."""
    names = [one["name"] for one in results["designs"]]
    said = REPORT_ONE_TEXT.format(f"'{design_words(names[0])}'") if len(names) == 1 else (
        REPORT_SEVERAL_TEXT.format(len(names)))
    return Reading("Done", said if results.get("threshold") is None else f"{said} {_claims_words(results)}")


def _points_reading(results: Mapping) -> Reading:
    """A map's or a rough report's record: "Done", with its design and how many of its points were read."""
    points = results["points"]
    return Reading("Done", POINTS_TEXT.format(f"'{design_words(results['design']['name'])}'",
                                              sum("unread" not in point for point in points), len(points)))


#: How each informing check's record is read, by its key.
_SET_READERS = {"step": _step_reading, "input_use": _input_use_reading, "timing": _timing_reading,
                "report": _report_reading, "local_map": _points_reading, "rough": _points_reading}


def read_set(key: str, manifest: Mapping) -> Reading:
    """The reading of one record of the informing check ``key`` of a set posterior (the step check, the use of each
    part of the input, the timing, the identifiability report, the local map, or step 1's rough report), from its
    manifest as the store wrote it. Never "Passed" or "Failed"; never raises on what a manifest holds: one whose
    figures cannot be read does not count. KeyError for a key of no such check."""
    reader = _SET_READERS[key]
    try:
        return reader(manifest["body"]["results"])
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return Reading("Not run yet", UNREADABLE_TEXT, counts=False)


