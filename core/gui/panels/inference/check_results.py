"""What the result page of a design says, as words with no widget: from the pass rule's record of the posterior in use,
its entry for the design, and the two records the rule wrote there, the calibration's and the predictive check's. The
calibration's coverage of each parameter at its four levels, each against its line, and its narrowing; the floor,
judged at two spontaneous recordings where its bar was measured, else at the experiment's own recordings by what the
posterior must have learned, and reported at every other design; the predictive check's flagged count, its
references reported and never judged, and the figures it drew of two of its cells.

A design of a posterior of several variables is decided for each set of them its training drew, and a line for each says
how it went and which of them decided the design: the first that fails, or every variable when none does. The sections
are that one's.

The words are made from the records' manifests alone, which the page's reading holds: nothing here reads the disk but
the figures' files, which the page shows once a reading has found them.
"""
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from ... import check_readings
from ...set_readings import LEARNED_RULE, measured_elsewhere
from ...step_facts import TableWords, variables_words

#: The section of each of the design's checks, by its title, with the state it reads.
CALIBRATION_TITLE = "Calibration"
FLOOR_TITLE = "The floor"
PREDICTIVE_TITLE = "Predictive check"
SECTION_TEXT = "{}: {}."
#: The states a section reads: a deciding check's, and the floor's where it is reported, not judged; and, where the
#: rule's entry holds its verdict as neither True nor False, the state of a record that cannot be read, which says so.
REPORTED = "Reported"
UNREAD = "Not run yet"
#: The coverage table: its columns, a coverage with its line, and the caption above it.
COVERAGE_COLUMNS = ("Parameter", "Coverage at {:g}", "at {:g}", "at {:g}", "at {:g}", "Narrowing")
COVERAGE_CELL = "{:.3f} ({:.3f})"
NARROWING_CELL = "{:.2f}"
NO_FIGURE = "-"
COVERAGE_CAPTION = ("Coverage, its line in brackets. Each line lies four binomial errors under its level, and a "
                    "coverage under its line fails the calibration. Narrowing is the posterior's spread as a share of "
                    "the prior's.")
#: The calibration's sentence: its least coverage at the highest level, against its line.
LEAST_TEXT = "The least coverage at {:g} is {:.3f}, against its line of {:.3f}."
NO_CALIBRATION_TEXT = "Its calibration's record is not among the records read."
#: The floor's sentences: judged at two spontaneous recordings, reported at any other design; and for a posterior no
#: bar was measured for, what it is held to, the parameter that narrowed most, and where else it is judged.
FLOOR_READ_TEXT = "Narrowing averaged over the {} parameters but {}: {:.3f}."
FLOOR_READ_ALL_TEXT = "Narrowing averaged over the {} parameters: {:.3f}."
FLOOR_JUDGED_TEXT = "It is judged here, where it must be at most {:g}."
FLOOR_REPORTED_TEXT = "It is judged at two spontaneous recordings; here it is reported, not judged."
FLOOR_NO_BAR_TEXT = "No bar was measured for this model."
FLOOR_ELSEWHERE_TEXT = ("The bar of {:g} was measured on two spontaneous recordings of {:g} s, which this "
                        "posterior's are not.")
FLOOR_LEARNED_TEXT = ("It must have learned something: at least one parameter's answers narrower than {:g} of its "
                      "range.")
FLOOR_BEST_TEXT = "{} narrowed most, to {:.3f} of {}."
#: What opens that sentence where a parameter, a temperature, was not looked at: it may have narrowed further.
FLOOR_BUT_TEXT = "Of the parameters but {}, {}"
FLOOR_NONE_NARROWED_TEXT = "No parameter's narrowing could be read."
FLOOR_REPORTED_AT_TEXT = "It is judged at {}; here it is reported, not judged."
FLOOR_ROUND_TEXT = "A narrowed posterior's floor is reported, not judged."
FLOOR_NONE_TEXT = "Its narrowing could not be read."
#: What a parameter's narrowing is a share of: its range, or, for a time scale some of whose range the recordings are
#: too long for, the rest of it. And the sentence that says so of that time scale: where the bar on having learned
#: something is judged, with the number so read and the table's, which is the calibration's own; at any other design,
#: that the table's reads low.
ITS_RANGE_WORDS = "its range"
THE_REST_WORDS = "the range these recordings leave it"
TOO_LONG_TEXT = "These recordings are too long for {:.3g} % of the range of {}, so its narrowing {}."
AGAINST_THE_REST_WORDS = "is read against the rest"
READ_AS_WORDS = ": {:.3f}"
IN_THE_TABLE_WORDS = ", where the table has {}"
READS_LOW_WORDS = "reads low here, whatever was learned of it"
#: What a design says that was not checked again, its recordings being those of another, named as its row is.
SAME_AS_TEXT = "Its recordings are those of '{}', so it was not checked again: what follows was read there."
#: A line for each set of variables a design was decided for: the variables by name, the state, whether the design's
#: own state and the sections under the lines are this one's, its least coverage (``LEAST_TEXT``) and its floor.
ALONE_TEXT = "{} alone"
SUBSET_TEXT = "{}: {}."
SUBSET_DECIDED_TEXT = "{}: {}, decided here."
SUBSET_FLOOR_TEXT = "Its floor is {:.3f}, reported, not judged."
SUBSET_FLOOR_JUDGED_TEXT = "Its floor is {:.3f}, where it must be at most {:g}."
SUBSET_LEARNED_TEXT = "{} narrowed most, to {:.3f} of {}, where one must be at most {:g}."
#: The predictive check's sentence, its references' table and the words of each reference.
FLAGGED_TEXT = "{:,} of {:,} simulated cells flagged (at most {:,} pass)."
NO_PREDICTIVE_TEXT = "Its predictive check's record is not among the records read."
REFERENCES_COLUMNS = ("Reference, reported, not judged", "Flagged")
REFERENCE_WORDS = {"white_noise": "White noise", "pure_tone": "A pure tone", "outside_the_box": "Cells outside the box"}
REFERENCE_CELL = "{:,} of {:,}"
#: The figures of the predictive check: each by the cell it shows and what it shows of it, and the caption under both.
FIRST_CELL = "The first cell"
MOST_FLAGGED_CELL = "The most flagged cell"
FIRST_AND_MOST_CELL = "The first cell, also the most flagged"
FIGURE_CAPTION = "{}: its {}. The draws' 5 to 95 % band against the observed."
#: A figure of the predictive check's record, as the store names its file from its title: "observation_3_spectrum".
_FIGURE = re.compile(r"^observation_(\d+)_([a-z]+)(?:-\d+)?$")


def _results(manifest: "Mapping | None") -> Mapping:
    body = manifest.get("body") if isinstance(manifest, Mapping) else None
    results = body.get("results") if isinstance(body, Mapping) else None
    return results if isinstance(results, Mapping) else {}


def _real(value) -> "float | None":
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _whole(value) -> "int | None":
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _state(passes) -> str:
    """A section's state from the verdict the rule's entry holds: "Passed" for True, "Failed" for False, and for
    anything else, or none, the state of a record that cannot be read."""
    return "Passed" if passes is True else "Failed" if passes is False else UNREAD


def _said(state: str, said: str) -> str:
    """A section's sentence, led, for a verdict that cannot be read, by the page's words for such a record."""
    return " ".join(part for part in (check_readings.UNREADABLE_TEXT if state == UNREAD else "", said) if part)


def _least_said(entry: Mapping) -> str:
    """The least coverage the rule's entry holds, against its line; "" for none it can be read from."""
    least = entry.get("least_coverage") if isinstance(entry.get("least_coverage"), Mapping) else {}
    level, coverage, line = (_real(least.get(name)) for name in ("level", "coverage", "line"))
    return LEAST_TEXT.format(level, coverage, line) if None not in (level, coverage, line) else ""


def _flagged_said(entry: Mapping) -> str:
    """How many simulated cells the rule's entry says were flagged of those read, against the most that pass; "" for
    none it can be read from."""
    flagged, read = _whole(entry.get("flagged")), _whole(entry.get("predictive_read"))
    return (FLAGGED_TEXT.format(flagged, read, check_readings.flagged_at_most(read)) if None not in (flagged, read)
            else "")


def same_as_said(design: str, entry: "Mapping | None") -> str:
    """The sentence of the design ``design`` whose ``entry`` was read under the name of another design of the same
    recordings, or names an earlier one it holds the recordings of; "" for any other, as for every design of a record
    made before one was named."""
    if entry is None:
        return ""
    there = entry.get("name") if entry.get("name") != design else entry.get("same_as")
    return SAME_AS_TEXT.format(check_readings.design_words(there)) if isinstance(there, str) and there else ""


def _share_of(floor: Mapping, parameter: str) -> str:
    """What the narrowing the ``floor`` holds of ``parameter``, which narrowed most, is a share of."""
    again = check_readings.time_scale_drawn_again(floor)
    return THE_REST_WORDS if again is not None and again[0] == parameter and again[2] is not None else ITS_RANGE_WORDS


def _but(left, said: str) -> str:
    """``said``, of the parameter that narrowed most, opened with the parameters ``left`` that were not looked at, if
    any."""
    return FLOOR_BUT_TEXT.format(variables_words(left), said) if left else said


def _too_long_said(floor: Mapping, learned: bool, parameters) -> str:
    """The sentence of a time scale the recordings are too long for a part of, as the ``floor`` holds it: read against
    the rest where the bar on having learned something is judged (``learned``), beside its number in the table of the
    calibration's ``parameters``, else reading low. "" where no time scale was drawn again."""
    again = check_readings.time_scale_drawn_again(floor)
    if again is None:
        return ""
    name, share, narrowing = again
    how = AGAINST_THE_REST_WORDS if learned else READS_LOW_WORDS
    if learned and narrowing is not None:
        own = next((_real(one.get("narrowing")) for one in parameters if one.get("name") == name), None)
        how += READ_AS_WORDS.format(narrowing) + (
            "" if own is None else IN_THE_TABLE_WORDS.format(NARROWING_CELL.format(own)))
    return TOO_LONG_TEXT.format(100 * share, name, how)


def subset_lines(entry: Mapping) -> tuple[tuple[str, str], ...]:
    """A line for each set of variables the design of ``entry`` was decided for, as its state and its sentence, in the
    record's order: the variables by name ("x alone", "x and p"), the state, whether it decided the design, its least
    coverage against its line and its floor, and, where its predictive check did not pass, how many cells that flagged.
    None for a design decided once, as every posterior's of one variable is."""
    held = entry.get("subsets")
    subsets = [one for one in held if isinstance(one, Mapping)] if isinstance(held, list) else []
    deciding = next((one for one in subsets if one.get("variables") == entry.get("variables")), None)
    lines = []
    for one in subsets:
        names = one.get("variables") if isinstance(one.get("variables"), list) else []
        variables = ALONE_TEXT.format(names[0]) if len(names) == 1 else variables_words(names)
        state = _state(one.get("passes"))
        floor = one.get("floor") if isinstance(one.get("floor"), Mapping) else {}
        spread, bar = _real(floor.get("spread")), _real(floor.get("bar"))
        parameter, best = check_readings.best_narrowing(floor)
        learned = floor.get("rule") == LEARNED_RULE and bar is not None
        read = (FLOOR_NONE_NARROWED_TEXT if learned and best is None else
                _but(check_readings.left_out(floor),
                     SUBSET_LEARNED_TEXT.format(parameter, best, _share_of(floor, parameter), bar)) if learned else
                FLOOR_NONE_TEXT if spread is None else
                SUBSET_FLOOR_JUDGED_TEXT.format(spread, bar) if floor.get("judged") is True and bar is not None else
                SUBSET_FLOOR_TEXT.format(spread))
        flagged = _flagged_said(one) if one.get("predictive_passes") is False else ""
        opening = (SUBSET_DECIDED_TEXT if one is deciding else SUBSET_TEXT).format(variables, state)
        lines.append((state, " ".join(part for part in (opening, _said(state, _least_said(one)), read, flagged)
                                      if part)))
    return tuple(lines)


def calibration_section(entry: Mapping, manifest: "Mapping | None") -> tuple[str, str, "TableWords | None"]:
    """The calibration's section: its state (the rule's entry's word on its coverage), its sentence, and the coverage of
    each parameter at each level against its line, with its narrowing, from the calibration's record (``manifest``,
    None when it was not read)."""
    state = _state(entry.get("coverage_holds"))
    said = _said(state, _least_said(entry))
    parameters = _results(manifest).get("parameters")
    if not isinstance(parameters, list) or not parameters:
        return state, " ".join(part for part in (said, NO_CALIBRATION_TEXT) if part), None
    levels = [one.get("level") for one in parameters[0].get("coverage") or () if isinstance(one, Mapping)]
    rows = []
    for parameter in parameters:
        cells = [str(parameter.get("name", ""))]
        by_level = {one.get("level"): one for one in parameter.get("coverage") or () if isinstance(one, Mapping)}
        for at in levels:
            held = by_level.get(at, {})
            share, its_line = _real(held.get("coverage")), _real(held.get("line"))
            cells.append(COVERAGE_CELL.format(share, its_line) if None not in (share, its_line) else NO_FIGURE)
        narrowing = _real(parameter.get("narrowing"))
        cells.append(NO_FIGURE if narrowing is None else NARROWING_CELL.format(narrowing))
        rows.append(tuple(cells))
    columns = (COVERAGE_COLUMNS[0], *(title.format(at) for title, at in zip(COVERAGE_COLUMNS[1:], levels)),
               COVERAGE_COLUMNS[-1])
    table = TableWords(columns, tuple(rows), right=frozenset(range(1, len(columns))), caption=COVERAGE_CAPTION)
    return state, said, table


def floor_section(design: str, entry: Mapping, manifest: "Mapping | None") -> tuple[str, str]:
    """The floor's section: its state (Passed or Failed where it is judged, a verdict that cannot be read said as such,
    else Reported) and its sentence, its narrowing averaged over every parameter but a temperature; for a posterior no
    bar was measured for, judged, what it is held to and the parameter that narrowed most, with those that were not
    looked at, from the calibration's record where the floor does not name them; and, where a time scale was drawn
    again, how its narrowing is to be read."""
    floor = entry.get("floor") if isinstance(entry.get("floor"), Mapping) else {}
    spread = _real(floor.get("spread"))
    held = _results(manifest).get("floor")
    held = held if isinstance(held, Mapping) else {}
    counted = held.get("parameters") if isinstance(held.get("parameters"), list) else []
    parameters = [one for one in _results(manifest).get("parameters") or () if isinstance(one, Mapping)]
    left = [one.get("name") for one in parameters if one.get("name") not in counted]
    learned = floor.get("judged") is True and floor.get("rule") == LEARNED_RULE and _real(floor.get("bar")) is not None
    too_long = _too_long_said(floor, learned, parameters)
    if spread is None:
        read = ""
    elif not counted:                        # the calibration's record, which names them, is not there to be read
        read = f"{spread:.3f}."
    elif left:
        read = FLOOR_READ_TEXT.format(len(counted), ", ".join(map(str, left)), spread)
    else:                                    # a model that takes no temperature
        read = FLOOR_READ_ALL_TEXT.format(len(counted), spread)
    if floor.get("judged") is True:
        bar = _real(floor.get("bar"))
        state = _state(floor.get("holds"))
        if learned:
            parameter, best = check_readings.best_narrowing(floor)
            narrowest = (FLOOR_NONE_NARROWED_TEXT if parameter is None else
                         _but(check_readings.left_out(floor) or (left if counted else ()),
                              FLOOR_BEST_TEXT.format(parameter, best, _share_of(floor, parameter))))
            elsewhere = measured_elsewhere(floor)
            why = FLOOR_NO_BAR_TEXT if elsewhere is None else FLOOR_ELSEWHERE_TEXT.format(*elsewhere)
            return state, _said(state, " ".join(part for part in (why, FLOOR_LEARNED_TEXT.format(bar), too_long,
                                                                  narrowest) if part))
        judged = FLOOR_JUDGED_TEXT.format(bar) if bar is not None else ""
        return state, _said(state, " ".join(part for part in (read or FLOOR_NONE_TEXT, judged, too_long) if part))
    where = floor.get("judged_at")
    elsewhere = isinstance(where, str) and where not in ("", check_readings.FLOOR_DESIGN, design)
    reported = (FLOOR_ROUND_TEXT if design == check_readings.ROUND_DESIGN else
                FLOOR_REPORTED_AT_TEXT.format(check_readings.in_a_sentence(check_readings.design_words(where))) if elsewhere else
                FLOOR_REPORTED_TEXT)
    return REPORTED, " ".join(part for part in (read or FLOOR_NONE_TEXT, reported, too_long) if part)


def predictive_section(entry: Mapping, manifest: "Mapping | None") -> tuple[str, str, "TableWords | None"]:
    """The predictive check's section: its state (the rule's entry's word on it), how many simulated cells it flagged
    of those it read against the most that pass, and its references, each flagged of those read, reported and never
    judged (None for a record that holds none)."""
    state = _state(entry.get("predictive_passes"))
    said = _said(state, _flagged_said(entry))
    if manifest is None:
        return state, " ".join(part for part in (said, NO_PREDICTIVE_TEXT) if part), None
    references = _results(manifest).get("references")
    if not isinstance(references, Mapping) or not references:
        return state, said, None
    rows = []
    for key, words in REFERENCE_WORDS.items():
        held = references.get(key)
        if not isinstance(held, Mapping):
            continue
        hit, of = _whole(held.get("flagged")), _whole(held.get("read"))
        rows.append((words, REFERENCE_CELL.format(hit, of) if None not in (hit, of) else NO_FIGURE))
    table = TableWords(REFERENCES_COLUMNS, tuple(rows), right=frozenset({1})) if rows else None
    return state, said, table


def predictive_figures(manifest: "Mapping | None", folder: "Path | str | None") -> list:
    """Each figure of the predictive check's record, as ``(its caption, its path)``, in the record's order: each names
    the cell it shows, the first or the most flagged, and what it shows of it."""
    if manifest is None or folder is None:
        return []
    shown = _results(manifest).get("figures")
    shown = shown if isinstance(shown, Mapping) else {}
    first, most = _whole(shown.get("first")), _whole(shown.get("most_flagged"))
    found = []
    for name in manifest.get("figures") or ():
        if not isinstance(name, str):
            continue
        matched = _FIGURE.match(Path(name).stem)
        if matched is None:
            continue
        number, kind = int(matched.group(1)), matched.group(2)
        cell = (FIRST_AND_MOST_CELL if number == first and number == most else FIRST_CELL if number == first
                else MOST_FLAGGED_CELL if number == most else f"Cell {number}")
        found.append((FIGURE_CAPTION.format(cell, kind), Path(folder) / name))
    return found


def record_of(records: Sequence, ident: "str | None"):
    """The calibration record read whose id is ``ident``, as its manifest says it, or None: the calibration's and the
    predictive check's records are both of that kind, and an id is one kind's alone, so the pass rule's own record,
    made in the same second, may carry the same id."""
    if not isinstance(ident, str) or not ident:
        return None
    return next((record for record in records if isinstance(record.manifest, Mapping)
                 and record.manifest.get("kind") == "calibration" and record.manifest.get("id") == ident), None)


def section_text(title: str, state: str) -> str:
    """A section's opening: its title and its state."""
    return SECTION_TEXT.format(title, state)
