"""What the data can tell of each parameter, as a page shows a record of it: the identifiability report of a posterior,
the local map of a design, or the rough report read before any training.

A report is a table, a row for each design and set of variables and a column for each parameter, each cell how much the
posterior narrows the parameter there, with the row's least coverage and its log ratio last, and under it what makes a
figure of it read otherwise than it looks: a coverage below its line, a log ratio that left observations out, a time scale
drawn again; then each row's principal directions, the weakest first; then, for a report given a threshold, which variable
each parameter needs, and what a posterior trained without the variable says of that. With no threshold nothing here says
that a variable is needed.

A map, and a rough report, is a block for each point: each parameter's information with its error, and its parts from
the recordings' mean and from their scatter; the directions the recordings tell least of; and what was left out of the
reading, with whether its figures are biased or a lower bound. What a record could not read is said so with the record's
reason, and never shown as a number; a point read by an average shows the average first and each of its trainings under
it. The angles a record holds between its points are not shown: they compare the points' weakest directions whether or
not each was read with its scatter. A rough report read without a prior is measured against the box of limits, drawn
between them evenly, or evenly in the logarithm for a parameter the model reads so, and its page shows no other.

The limits a record holds stand behind a link, word for word.

The view reads a record's results and nothing else. The page that holds it hands it the sentence of what the record was
made from, of one made since from files that have changed, which is said and never shown, and the cells whose files no
longer hold what a map's points were read at. A record whose figures cannot be read says so. It stands inside a page,
which orders its keys again when ``joined`` says a stop came or went.
"""
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .. import design, fonts, style
from ..check_lineage import CELL_CHANGED, CELL_GONE
from ..check_readings import LEAST_LEVEL, UNREADABLE_TEXT, design_words
from ..step_facts import TableWords, variables_words
from .message_row import MessageRow
from .page import Sentence
from .result_region import ResultRegion

#: The view's headings: a report's, and a map's and a rough report's by what their records say they are.
REPORT_HEAD = "The latest report"
MAP_HEADS = {"local map": "The latest map", "rough report": "The latest rough report"}
#: What stands for a figure a record could not read, and for one a record made by an earlier engine does not hold.
NOT_READ_WORDS = "not read"
NOT_RECORDED_WORDS = "not recorded"
#: What an error reads that has no bound.
UNBOUNDED_WORDS = "unbounded"

# ── a report's words ──
#: A row of a report: its design and its variables, one variable of several alone, and the mark of a row drawn rarely.
ROW_TEXT = "{}, {}"
ALONE_WORDS = "{} alone"
RARELY_TEXT = "{} (rarely drawn)"
ROW_COLUMN = "Recordings and variables"
COVERAGE_COLUMN = "Least coverage at {:g}"
RATIO_COLUMN = "Log ratio"
NARROWING_CAPTION = ("How far the posterior narrows each parameter: its spread as a share of the prior's. 1 tells nothing "
                     "new; the smaller, the more was learned.")
COVERAGE_FOOTNOTE = "The line a coverage is held to stands after it."
RATIO_FOOTNOTE = "The log ratio is how much was learned of all the parameters together, in nats{}."
#: How that sentence ends: where no row left an observation out of its log ratio, where some did, and where every one did.
AT_THE_LEAST_WORDS = ", at the least"
AT_THE_LEAST_OF_SOME_WORDS = ": at the least in a row that left no observation out of it"
NOT_AT_THE_LEAST_WORDS = ""
RARELY_FOOTNOTE = ("Rarely drawn: under 1 % of the sets of recordings the training drew were like it, so it is read less "
                   "reliably.")
#: What makes a row's figures read otherwise than they look, the rows named: a coverage below its line, with each
#: parameter and the levels it falls short at; one not read; a log ratio that left out observations, or every one; and time
#: scales drawn again.
BELOW_LINE_TEXT = "Coverage falls below its line at {}: the posterior is too sure of itself there, and its narrowing with it."
BELOW_ROW_TEXT, BELOW_LEVELS_TEXT = "{} ({})", "{} at {}"
COVERAGE_UNREAD_TEXT = "Coverage is not read at {}, so nothing says whether the posterior is too sure of itself there."
RATIO_LEFT_OUT_TEXT = ("The log ratio leaves out observations whose own value was not finite, and its figure is then too "
                       "high: {}.")
COUNT_OF_TEXT, COUNT_TEXT = "{:,} of {:,} at {}", "{:,} at {}"
RATIO_UNREAD_TEXT = "No log ratio is read at {}: no observation's own value was finite."
REDRAWN_TEXT = ("Time scales that would take the longest recording past the simulator's limit were drawn again: {}. "
                "t_scale reads low there for that reason, whatever was learned of it.")
NEVER_DRAWN_TEXT = "Not read with {}: the training never drew such a set of variables."
#: The principal directions of each row.
DIRECTION_COLUMNS = ("Direction", "Narrowing")
DIRECTIONS_CAPTION = ("The combinations of parameters each row tells apart, the weakest first: a product of powers of the "
                      "parameters, and how far the posterior narrows it.")
#: Said where the record holds no spread to weigh a power by.
DIRECTIONS_FOOTNOTE = ("A power says how strongly a parameter enters, not how much of the direction is its own: one whose "
                       "prior is narrow takes a large power.")
EVERY_DIRECTION_WORDS = "Show every direction"
WEAKEST_ALONE_WORDS = "Show the weakest alone"
#: How many directions of a row are shown until every one is asked for; how many parameters a direction names, and the
#: share of the first one's part under which one is left out, where the record holds the spreads that tell the parts;
#: and what stands for those left out.
DIRECTIONS_SHOWN = 3
POWERS_SHOWN = 4
LEAST_PART = 0.1
AND_WEAKER = " · …"
#: Which variable each parameter needs, for a report given a threshold.
VARIABLE_TEXT = "Variable {}"
CLAIM_COLUMNS = ("Parameter", "Narrowing with it", "Without it", "At this threshold", "Confirmed")
CLAIMS_CAPTION = ("Which variable each parameter needs, at a threshold of {:g}: a variable is needed for a parameter that "
                  "this posterior narrows to the threshold with it and never without it. A posterior trained without the "
                  "variable confirms or refutes it.")
NEEDED_WORDS = "needed"
NEEDED_RARELY_WORDS = "needed, at a set of recordings rarely drawn"
#: The same of a claim the confirming posterior refutes, which the report's own posterior alone makes.
NEEDED_HERE_WORDS = "needed, for this posterior alone"
NEEDED_HERE_RARELY_WORDS = "needed, for this posterior alone, at a set of recordings rarely drawn"
NOT_NEEDED_WORDS = "not needed"
NOT_REACHED_WORDS = "not needed: no set of variables reaches the threshold"
UNJUDGED_WORDS = "cannot be judged: every set of variables read holds it"
UNJUDGED_PARAMETER_WORDS = "cannot be judged: nothing read without it reads this parameter"
UNREAD_PARAMETER_WORDS = "cannot be judged: nothing read with it reads this parameter"
EVERY_PARAMETER_WORDS = "every parameter"
CONFIRMED_WORDS = "confirmed"
REFUTED_TEXT = "not confirmed: a posterior trained without it narrows it to {} at {}"
NONE_WITHOUT_WORDS = "not confirmed: no posterior trained without it"
UNREAD_CONFIRMING_WORDS = "not confirmed: a set of recordings could not be read"

# ── a map's words ──
MAP_LEAD_TEXT = "Read at {}, with {}. Each point is simulated {:,} times, and as many times again at each of the {}."
STEPS_WORDS = "{:,} steps about it, two for each parameter"
OFFSETS_WORDS = "{:,} offsets about it"
#: What an information is measured against: a map's prior, and, with no prior, the box a rough report is read in.
MAP_CAPTION = ("An information of 1 tells as much of a parameter as its prior does; one of 100 would narrow it, the others "
               "known, to a tenth of its prior's spread. One below 0, or no larger than its error, cannot be told "
               "from none.")
ROUGH_CAPTION = ("No prior is in it: an information of 1 tells as much of a parameter as its limits do, drawn between them "
                 "evenly, or evenly in the logarithm for a parameter the model reads so; one of 100 would narrow it, the "
                 "others known, to a tenth of that spread. One below 0, or no larger than its error, cannot be told "
                 "from none.")
DRAW_TEXT = "Draw {}"
#: A cell's name where its file has moved on from the point read at it.
CELL_SINCE_TEXTS = {CELL_CHANGED: "{} (its cell file has changed since)", CELL_GONE: "{} (its cell file is gone)"}
NOT_READ_TEXT = "{}: not read. {}"
INFORMATION_COLUMNS = ("Parameter", "Information", "Error", "From the mean", "From the scatter")
MEAN_COLUMNS = ("Parameter", "Information", "From the mean", "From the scatter")
WEAKEST_COLUMNS = ("Weakest directions", "Eigenvalue", "Noise angle (°)")
WEAKEST_FOOTNOTE = ("The noise angle is how far apart the two halves of the simulations put a direction and those before "
                    "it: a large one says the direction is not settled.")
SCATTER_UNREAD_TEXT = "The scatter is not read, so the information is the mean's alone: {}."
#: What a reading is worth: one whose covariance was shrunk, an average's of such trainings, and one of the mean alone.
SHRUNK_TEXT = ("The replicates were too few for the numbers, so their covariance was shrunk, and every figure here is "
               "biased by an unknown factor.")
SHRUNK_TRAININGS_TEXT = ("The covariance of {} was shrunk, so every figure of the average is biased by an unknown factor.")
ONE_TRAINING_WORDS, TRAININGS_WORDS = "training {}", "trainings {}"
LOWER_BOUND_TEXT = "It is a lower bound: what the scatter tells is not in it."
NO_REPLICATE_LEFT_OUT_TEXT = "No replicate left out."
REPLICATES_LEFT_OUT_TEXT = "{:,} replicates left out."
ONE_REPLICATE_LEFT_OUT_TEXT = "1 replicate left out."
NO_NUMBER_LEFT_OUT_TEXT = "All {:,} numbers read."
NUMBERS_LEFT_OUT_TEXT = "{:,} of the {:,} numbers left out: {:,} did not vary, {:,} repeated others."
NUMBERS_STILL_TEXT = "{:,} of the {:,} numbers left out, which did not vary; how many repeated others is not recorded."
AVERAGE_TEXT = "The average of {} trainings; each training's own reading holds its errors."
TRAINING_TEXT = "Training {}"
#: How the engine's reason names one training of an average, and how the window does.
MEMBER_TEXT, MEMBER_WORDS = "the member {}", "training {}"
#: How the record of a point an average could not read opens its reason, and how the page says it of a training no other
#: point of the record numbers.
_MEMBERS_NUMBERS = re.compile(MEMBER_TEXT.format(r"(\S+)") + r"'s numbers")
A_TRAININGS_NUMBERS_WORDS = "the numbers of one of its trainings"
EACH_TRAINING_WORDS = "Show each training's reading"
AVERAGE_ALONE_WORDS = "Show the average alone"

#: The link over the limits a record holds, by what the record is.
SHOW_LIMITS_TEXT, HIDE_LIMITS_TEXT = "Show the limits of this {}", "Hide the limits of this {}"
LIMITS_OF = {"identifiability report": "report", "local map": "map", "rough report": "rough report"}


# ── figures and words ──
def figure(value, spec: str = ".3g") -> str:
    """A figure as the view says it: "not read" for one a record could not read, whole with its thousands set off from
    1,000 on, its minus a minus sign."""
    if value is None:
        return NOT_READ_WORDS
    value = float(value)
    return (f"{value:,.0f}" if abs(float(format(value, spec))) >= 1000 else format(value, spec)).replace("-", "−")


def two_figures(value) -> str:
    """A number to two figures, written out and never with a power of ten, its minus a minus sign: "0.75", "−1,200"."""
    return format(Decimal(f"{float(value):.2g}"), ",f").replace("-", "−")


def error_figure(value) -> str:
    """An error, to two figures and never with a power of ten: "± 0.75", "± 230"."""
    return f"± {two_figures(value)}"


def powers_words(loadings: Sequence[Mapping], coordinates: Mapping) -> str:
    """A direction as the product it is: its leading parameters, each raised to its power, one read on its own scale
    (``coordinates``' "linear") an exponent; "k^1 · tau^−0.4 · exp(0.3 s)". Where ``coordinates`` hold each parameter's
    spread, a parameter's part of the direction is its power times its spread: the largest part leads, at the power 1,
    and one under ``LEAST_PART`` of it is left out. With no spreads the largest powers lead, as the record has them."""
    spread, linear, loadings = coordinates.get("spread"), coordinates["linear"], list(loadings)
    if spread and loadings:
        def part(one) -> float:
            return abs(one["power"]) * spread[one["name"]]
        loadings.sort(key=part, reverse=True)
        lead = loadings[0]
        kept = [{"name": one["name"], "power": one["power"] / lead["power"]} for one in loadings[:POWERS_SHOWN]
                if part(one) >= LEAST_PART * part(lead)] if lead["power"] else loadings[:POWERS_SHOWN]
    else:
        kept = loadings[:POWERS_SHOWN]
    said = " · ".join(f"exp({two_figures(one['power'])} {one['name']})" if one["name"] in linear
                      else f"{one['name']}^{two_figures(one['power'])}" for one in kept)
    return said + (AND_WEAKER if len(kept) < len(loadings) else "")


def _sentence_of(reason: str) -> str:
    """A record's reason as a sentence of its own."""
    reason = str(reason).strip().rstrip(".")
    return f"{reason[:1].upper()}{reason[1:]}."


def _unread_words(point: Mapping, results: Mapping) -> str:
    """Why ``point`` of the map ``results`` was not read, as a sentence of its own: the training of an average whose
    numbers could not be by its number among those another point of the map lists, or as one of them where none lists
    any, and never by its record's id."""
    listed = next((one["members"] for one in results["points"] if one.get("members")), ())
    numbers = {str(one["member"]): at for at, one in enumerate(listed, start=1)}

    def said(found) -> str:
        at = numbers.get(found[1])
        return A_TRAININGS_NUMBERS_WORDS if at is None else f"{MEMBER_WORDS.format(at)}'s numbers"

    return _sentence_of(_MEMBERS_NUMBERS.sub(said, str(point["unread"])))


def subset_words(names: Sequence[str], several: bool) -> str:
    """A set of variables as a row says it: "x and p", "x alone" of several, or "x" where there is no other."""
    return ALONE_WORDS.format(names[0]) if several and len(names) == 1 else variables_words(names)


def _rows_of(results: Mapping, held: Mapping) -> list:
    """Each set of variables the report read at its design ``held``: ``(its words, its entry)``, in the record's order."""
    several = len(_variables(results)) > 1
    return [(ROW_TEXT.format(design_words(held["name"]), subset_words(one["variables"], several)), one)
            for one in held["subsets"] if one["readable"]]


def _report_rows(results: Mapping) -> list:
    """Each design and set of variables the report read: ``(its words, its entry)``, in the record's order."""
    return [row for held in results["designs"] for row in _rows_of(results, held)]


def _variables(results: Mapping) -> list:
    """Every variable the report's sets hold, in their order."""
    found: dict = {}
    for held in results["designs"]:
        for one in held["subsets"]:
            found.update(dict.fromkeys(one["variables"]))
    return list(found)


def _least_coverage(entry: Mapping) -> str:
    """The least coverage of a row's parameters at the level the checks say it at, with the line it is held to."""
    read = [level for one in entry["parameters"] for level in one["coverage"]
            if level["level"] == LEAST_LEVEL and level["coverage"] is not None]
    if not read:
        return NOT_READ_WORDS
    least = min(read, key=lambda level: level["coverage"])
    return f"{least['coverage']:.3f} ({least['line']:.3f})"


def _ratio(held: Mapping) -> str:
    if held.get("mean") is None:
        return NOT_READ_WORDS
    said, error = figure(held["mean"], ".2f"), held.get("standard_error")
    return said if error is None else f"{said} ± {error:.2f}"


def _share(value) -> str:
    return NOT_READ_WORDS if value is None else f"{value:.3f}"


def narrowing_table(results: Mapping) -> TableWords:
    """A report's table: a row for each design and set of variables read, a column for each parameter."""
    rows = _report_rows(results)
    names = [one["name"] for one in rows[0][1]["parameters"]] if rows else []
    cells = []
    for words, entry in rows:
        held = {one["name"]: one["narrowing"] for one in entry["parameters"]}
        cells.append((RARELY_TEXT.format(words) if entry["rarely_drawn"] else words,
                      *(_share(held.get(name)) for name in names), _least_coverage(entry), _ratio(entry["log_ratio"])))
    columns = (ROW_COLUMN, *names, COVERAGE_COLUMN.format(LEAST_LEVEL), RATIO_COLUMN)
    ratios = [entry["log_ratio"] for _words, entry in rows]
    some, every = any(one["left_out"] for one in ratios), all(one["left_out"] for one in ratios)
    notes = [COVERAGE_FOOTNOTE, RATIO_FOOTNOTE.format(AT_THE_LEAST_WORDS if not some else NOT_AT_THE_LEAST_WORDS if every
                                                      else AT_THE_LEAST_OF_SOME_WORDS)]
    if any(entry["rarely_drawn"] for _words, entry in rows):
        notes.append(RARELY_FOOTNOTE)
    return TableWords(columns, tuple(cells), right=frozenset(range(1, len(columns))), caption=NARROWING_CAPTION,
                      footnote=" ".join(notes))


def _below_line(entry: Mapping) -> str:
    """The parameters of a row whose coverage falls below its line, each with the levels it does at: "k at 0.5 and 0.95;
    tau at 0.9"; "" for none. A level whose coverage was not read falls below nothing."""
    found = []
    for one in entry["parameters"]:
        levels = [f"{level['level']:g}" for level in one["coverage"]
                  if level["coverage"] is not None and not level["holds"]]
        if levels:
            found.append(BELOW_LEVELS_TEXT.format(one["name"], variables_words(levels)))
    return "; ".join(found)


def _drawn_again(entry: Mapping) -> int:
    """How many of a row's observations had their time scale drawn again: a narrowed posterior's record counts them as the
    rows drawn again, each for its time scale."""
    held = entry["observations"]
    return held["time_scales_redrawn"] if "time_scales_redrawn" in held else held["rows_redrawn"]


def report_remarks(results: Mapping) -> list:
    """What a report's table needs said beside it, each ``(marker, sentence)``: the rows whose coverage falls below its
    line, with the parameters and the levels, or was not read; those whose log ratio left observations out, and is then
    too high, or every one; those whose time scales were drawn again; and the sets of variables the training never
    drew."""
    rows = _report_rows(results)
    below = [BELOW_ROW_TEXT.format(words, short) for words, entry in rows for short in [_below_line(entry)] if short]
    uncovered = [words for words, entry in rows if any(level["coverage"] is None for one in entry["parameters"]
                                                       for level in one["coverage"])]
    high, unread = [], []
    for words, entry in rows:
        ratio = entry["log_ratio"]
        if ratio["left_out"] and ratio["mean"] is None:
            unread.append(words)
        elif ratio["left_out"]:
            high.append(COUNT_OF_TEXT.format(ratio["left_out"], ratio["left_out"] + ratio["observations"], words))
    again = [COUNT_TEXT.format(_drawn_again(entry), words) for words, entry in rows if _drawn_again(entry)]
    several = len(_variables(results)) > 1
    never = list(dict.fromkeys(subset_words(one["variables"], several) for held in results["designs"]
                               for one in held["subsets"] if not one["readable"]))
    return [(marker, text.format(joined.join(found))) for marker, text, joined, found in (
        ("warn", BELOW_LINE_TEXT, "; ", below), ("info", COVERAGE_UNREAD_TEXT, "; ", uncovered),
        ("warn", RATIO_LEFT_OUT_TEXT, "; ", high), ("info", RATIO_UNREAD_TEXT, "; ", unread),
        ("warn", REDRAWN_TEXT, "; ", again), ("info", NEVER_DRAWN_TEXT, " or with ", never)) if found]


def directions_table(results: Mapping, *, every: bool) -> TableWords:
    """The principal directions of each design and set of variables, under its name, the weakest first: the
    ``DIRECTIONS_SHOWN`` weakest, or ``every`` one. A design that holds spreads of its own is read by them."""
    coordinates, cells, headings = results["coordinates"], [], []
    for held in results["designs"]:
        own = {**coordinates, "spread": held["spread"]} if "spread" in held else coordinates
        for words, entry in _rows_of(results, held):
            headings.append(len(cells))
            cells.append((words, ""))
            weakest = list(reversed(entry["directions"]))
            cells.extend((powers_words(one["loadings"], own), _share(one["narrowing"]))
                         for one in (weakest if every else weakest[:DIRECTIONS_SHOWN]))
    return TableWords(DIRECTION_COLUMNS, tuple(cells), right=frozenset({1}), headings=frozenset(headings),
                      caption=DIRECTIONS_CAPTION, footnote="" if coordinates.get("spread") else DIRECTIONS_FOOTNOTE)


def _refuted(variable, parameter, results: Mapping) -> str:
    """What refutes the claim that ``parameter`` needs ``variable``: the least a posterior trained without the variable
    narrows it to, and the design it does at."""
    read = [(one["narrowing"], held["name"]) for confirming in results["confirming"]
            if confirming["variable"] == variable for held in confirming["designs"] for one in held["parameters"]
            if one["name"] == parameter and one["narrowing"] is not None]
    least, at = min(read, key=lambda one: one[0])
    return REFUTED_TEXT.format(_share(least), design_words(at))


def claims_table(results: Mapping) -> "TableWords | None":
    """Which variable each parameter needs at the report's threshold, a row a parameter under each variable; None for a
    report given none, which claims nothing."""
    threshold = results.get("threshold")
    if threshold is None:
        return None
    read = [entry for _words, entry in _report_rows(results)]
    names = [one["name"] for one in read[0]["parameters"]] if read else []
    claims = {(one["variable"], one["parameter"]): one for one in results["claims"]}
    unjudged = {(one["variable"], one.get("parameter")) for one in results["not_judged"]}
    confirming = {one["variable"] for one in results["confirming"]}

    def least(name, variable, holding: bool):
        found = [one["narrowing"] for entry in read if (variable in entry["variables"]) is holding
                 for one in entry["parameters"] if one["name"] == name and one["narrowing"] is not None]
        return min(found, default=None)

    cells, headings = [], []
    for variable in _variables(results):
        headings.append(len(cells))
        cells.append((VARIABLE_TEXT.format(variable), "", "", "", ""))
        if (variable, None) in unjudged:
            cells.append((EVERY_PARAMETER_WORDS, "", "", UNJUDGED_WORDS, ""))
            continue
        for name in names:
            held, without = least(name, variable, True), least(name, variable, False)
            claim, confirmed = claims.get((variable, name)), ""
            if claim is not None:
                rarely, refuted = all(one["rarely_drawn"] for one in claim["by"]), claim["status"] == "not confirmed"
                said = ((NEEDED_HERE_RARELY_WORDS if rarely else NEEDED_HERE_WORDS) if refuted else
                        NEEDED_RARELY_WORDS if rarely else NEEDED_WORDS)
                confirmed = (CONFIRMED_WORDS if claim["status"] == "confirmed" else
                             _refuted(variable, name, results) if refuted else
                             UNREAD_CONFIRMING_WORDS if variable in confirming else NONE_WITHOUT_WORDS)
            elif (variable, name) in unjudged:
                said = UNJUDGED_PARAMETER_WORDS
            else:
                reached = any(one is not None and one <= threshold for one in (held, without))
                said = (NOT_NEEDED_WORDS if reached else UNREAD_PARAMETER_WORDS if held is None else
                        NOT_REACHED_WORDS)
            cells.append((name, _share(held), _share(without), said, confirmed))
    return TableWords(CLAIM_COLUMNS, tuple(cells), right=frozenset({1, 2}), headings=frozenset(headings),
                      caption=CLAIMS_CAPTION.format(threshold))


def lead_words(results: Mapping) -> str:
    """What a map or a rough report was read at, and how often each point was simulated: the record's count is of one
    call, the point's own, and each step about it, or each of a cloud's offsets, has a call of its own."""
    about = (STEPS_WORDS.format(2 * len(results["parameters"])) if results["route"] == "differences" else
             OFFSETS_WORDS.format(results["cloud"]["calls"]))
    return MAP_LEAD_TEXT.format(design_words(results["design"]["name"]), variables_words(results["variables"]),
                                results["replicates"], about)


def point_words(point: Mapping, moved: Mapping = {}) -> str:
    """A point as the view names it: its cells' names, or the number of its draw. A cell in ``moved`` says that its file
    has changed since, or is gone."""
    if not point["cells"]:
        return DRAW_TEXT.format(point["draw"])
    return ", ".join(CELL_SINCE_TEXTS[moved[name]].format(name) if name in moved else name for name in point["cells"])


def _part(reading: Mapping, part: str, name: str) -> str:
    """One part of a parameter's information: "not read" where the record could not read it, "not recorded" for a record
    made before the parts were kept."""
    if part not in reading:
        return NOT_RECORDED_WORDS
    return NOT_READ_WORDS if reading[part] is None else figure(reading[part][name])


def _error(reading: Mapping, name: str, differences: bool) -> str:
    """A parameter's error: one the engine could not bound has none by differences; by a cloud none is read."""
    value = reading["error"][name]
    if value is None:
        return UNBOUNDED_WORDS if differences else NOT_READ_WORDS
    return error_figure(value)


def information_table(reading: Mapping, results: Mapping) -> TableWords:
    """A reading's table: each parameter's information, its error, and its parts from the mean and from the scatter; an
    average's own reading, the total of its own matrix and no error, which its trainings' readings hold."""
    names, averaged = results["parameters"], "information" not in reading
    cells = []
    for at, name in enumerate(names):
        total = reading["fisher"][at][at] if averaged else reading["information"][name]
        error = () if averaged else (_error(reading, name, results["route"] == "differences"),)
        cells.append((name, figure(total), *error, _part(reading, "information_mean", name),
                      _part(reading, "information_scatter", name)))
    columns = MEAN_COLUMNS if averaged else INFORMATION_COLUMNS
    return TableWords(columns, tuple(cells), right=frozenset(range(1, len(columns))))


def weakest_table(reading: Mapping, results: Mapping) -> TableWords:
    """A reading's weakest directions, each with its eigenvalue and how far the replicates' halves put it apart."""
    coordinates, angles = results["coordinates"], reading["noise_angles"]
    cells = tuple((powers_words(one["loadings"], coordinates), figure(one["eigenvalue"]),
                   figure(angles[at] if angles is not None and at < len(angles) else None))
                  for at, one in enumerate(reading["weakest"]))
    return TableWords(WEAKEST_COLUMNS, cells, right=frozenset({1, 2}), footnote=WEAKEST_FOOTNOTE)


def reading_remarks(reading: Mapping, members: Sequence[Mapping] = ()) -> list:
    """What a reading needs said under its tables: why its scatter was not read, a training of an average named by its
    number and never by its record's id; that its figures are biased, where its covariance was shrunk, or, where the
    mean's part alone was read, that it is a lower bound; and the numbers left out. ``members`` are the trainings an
    average's own reading is the average of, whose covariances are theirs; none for one training's reading."""
    said = []
    why = reading.get("scatter_unread")
    if reading.get("information_scatter") is None and why:
        for at, one in enumerate(members, start=1):
            why = why.replace(MEMBER_TEXT.format(one["member"]), MEMBER_WORDS.format(at))
        said.append(SCATTER_UNREAD_TEXT.format(str(why).rstrip(".")))
    shrunk = [str(at) for at, one in enumerate(members or (reading,), start=1) if one["shrinkage"] > 0]
    if shrunk:
        said.append(SHRUNK_TEXT if not members else SHRUNK_TRAININGS_TEXT.format(
            (ONE_TRAINING_WORDS if len(shrunk) == 1 else TRAININGS_WORDS).format(variables_words(shrunk))))
    elif why:
        said.append(LOWER_BOUND_TEXT)
    if "width" in reading:
        width, dropped, repeated = reading["width"], reading["columns_dropped"], reading.get("columns_repeated")
        said.append(NUMBERS_STILL_TEXT.format(dropped, width) if repeated is None else
                    NUMBERS_LEFT_OUT_TEXT.format(dropped + repeated, width, dropped, repeated) if dropped + repeated else
                    NO_NUMBER_LEFT_OUT_TEXT.format(width))
    return said


def replicates_words(count: int) -> str:
    return (NO_REPLICATE_LEFT_OUT_TEXT if not count else ONE_REPLICATE_LEFT_OUT_TEXT if count == 1
            else REPLICATES_LEFT_OUT_TEXT.format(count))


# ── what is drawn ──
def _column(parent: QWidget, gap: str) -> QVBoxLayout:
    box = QVBoxLayout(parent)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(design.scaled(design.GAP[gap]))
    return box


def _heading(parent: QWidget) -> QLabel:
    label = style.set_class(QLabel("", parent), cls="strong")
    label.setTextFormat(Qt.PlainText)
    label.setFont(fonts.inter("strong"))
    label.setWordWrap(True)
    label.setVisible(False)
    return label


def _link(words: str, parent: QWidget) -> QPushButton:
    button = style.set_class(QPushButton(words, parent), cls="link")
    button.setCursor(Qt.PointingHandCursor)
    button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    button.setVisible(False)
    return button


def _region_words(region: ResultRegion) -> list:
    """Every word a region says, in its order: its verdict, its table's caption, cells and footnote."""
    said = [region.verdict.sentence.plain_text()] if region.verdict is not None else []
    table = region.table_words()
    if table is not None:
        said += [table.caption, *table.columns, *(cell for row in table.rows for cell in row), table.footnote]
    return [words for words in said if words]


class _Said(QWidget):
    """Sentences, one under another; off the page while there are none."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.box = _column(self, "field_message")
        self.sentences: list = []
        self.setVisible(False)

    def say(self, sentences: Sequence[str]) -> None:
        for held in self.sentences:
            self.box.removeWidget(held)
            held.hide()
            held.deleteLater()
        self.sentences = [Sentence(words, quiet=True) for words in sentences]
        for held in self.sentences:
            self.box.addWidget(held)
        self.setVisible(bool(self.sentences))

    def words(self) -> list:
        return [held.plain_text() for held in self.sentences]


class _Limits(QWidget):
    """The limits a record holds, word for word, behind a link of their own, ``button``, which shows or hides them; off the
    page for a record that holds none. ``joined`` says a stop of the Tab key came or went."""

    joined = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        box = _column(self, "field_message")
        self._of, self._limits, self._open = "", (), False
        self.button = _link("", self)
        self.button.clicked.connect(self._toggled)
        box.addWidget(self.button, 0, Qt.AlignLeft)
        self.said = _Said(self)
        box.addWidget(self.said)

    def set_limits(self, of: str, limits: Sequence[str]) -> None:
        """Offer ``limits``, those of ``of`` ("report"), hidden until they are asked for."""
        self._of, self._limits, self._open = of, tuple(limits), False
        self._draw()

    def _toggled(self) -> None:
        self._open = not self._open
        self._draw()
        self.joined.emit()

    def _draw(self) -> None:
        self.button.setText((HIDE_LIMITS_TEXT if self._open else SHOW_LIMITS_TEXT).format(self._of))
        self.button.setVisible(bool(self._limits))
        self.said.say(self._limits if self._open else ())
        self.setVisible(bool(self._limits))

    def words(self) -> list:
        return self.said.words()

    def stops(self) -> list:
        return [self.button] if self._limits else []


class _Reading(QWidget):
    """One reading of a point: its name, its table (``region``), its weakest ``directions`` and what is said under
    them (``said``)."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        box = _column(self, "head_table")
        self.region, self.directions, self.said = ResultRegion(self), ResultRegion(self), _Said(self)
        for part in (self.region, self.directions, self.said):
            box.addWidget(part)

    def show_reading(self, name: str, reading: Mapping, results: Mapping, *, remarks: Sequence[str],
                     marker: str = "done") -> None:
        self.region.set_verdict(marker, name)
        self.region.set_table(information_table(reading, results))
        self.directions.set_table(weakest_table(reading, results))
        self.said.say(remarks)

    def words(self) -> list:
        return [*_region_words(self.region), *_region_words(self.directions), *self.said.words()]

    def stops(self) -> list:
        return [*self.region.stops(), *self.directions.stops()]


class PointBlock(QWidget):
    """A map's point: its reading, whose table is ``region`` and whose weakest directions are ``directions``, or, for one
    not read, its reason alone. A point of an average shows the average's, and ``more`` shows or hides each training's,
    ``trainings``, made the first time they are asked for. A cell of the point in ``moved`` says beside its name that
    its file has changed since, or is gone. ``joined`` says a stop of the Tab key came or went."""

    joined = Signal()

    def __init__(self, point: Mapping, results: Mapping, parent: QWidget, *, moved: Mapping = {}) -> None:
        super().__init__(parent)
        self._point, self._results = point, results
        self._box = _column(self, "head_table")
        self.reading = _Reading(self)
        self._box.addWidget(self.reading)
        self.region, self.directions = self.reading.region, self.reading.directions
        self.trainings: list = []
        self.more = _link(EACH_TRAINING_WORDS, self)
        self.more.clicked.connect(self._toggled)
        self._box.addWidget(self.more, 0, Qt.AlignLeft)
        self._open = False
        name, marker = point_words(point, moved), "warn" if any(one in moved for one in point["cells"]) else "done"
        if "unread" in point:
            self.region.set_verdict("warn", NOT_READ_TEXT.format(name, _unread_words(point, results)))
            return
        left_out = replicates_words(point["replicates_left_out"])
        members, mean = point.get("members"), point.get("mean")
        if mean is not None:
            self.reading.show_reading(name, mean, results, marker=marker, remarks=[
                AVERAGE_TEXT.format(len(members)), *reading_remarks(mean, members), left_out])
            self.more.setVisible(True)
        else:
            reading = members[0] if members else point
            self.reading.show_reading(name, reading, results, marker=marker, remarks=[
                *reading_remarks(reading), left_out])

    def _toggled(self) -> None:
        self._open = not self._open
        if self._open and not self.trainings:
            for at, one in enumerate(self._point["members"], start=1):
                held = _Reading(self)
                held.show_reading(TRAINING_TEXT.format(at), one, self._results, remarks=reading_remarks(one))
                self._box.addWidget(held)
                self.trainings.append(held)
        for held in self.trainings:
            held.setVisible(self._open)
        self.more.setText(AVERAGE_ALONE_WORDS if self._open else EACH_TRAINING_WORDS)
        self.joined.emit()

    def words(self) -> list:
        return [*self.reading.words(), *(words for held in self.trainings if self._open for words in held.words())]

    def stops(self) -> list:
        return [*self.reading.stops(), *([self.more] if not self.more.isHidden() else []),
                *(stop for held in self.trainings if self._open for stop in held.stops())]


class IdentifiabilityView(QWidget):
    """What a page shows of the latest report and of the latest map or rough report, each from its record's results.

    The report: ``narrowing``, its table; ``directions``, its principal directions, with ``every_direction`` to show all
    of them or the weakest alone; ``claims``, with a threshold. The map: ``points``, a ``PointBlock`` each. Over each,
    what its record was made from (``made_from``), and a warning (``stale``) of one made since from files that have
    changed, or that its own files have not been compared yet, either said with no record as well; and the link of the limits its record holds (``report_limits``,
    ``map_limits``). ``joined`` says a stop of the Tab key came or went."""

    joined = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        box = _column(self, "block")
        self.report_head, self.report_from = _heading(self), _Said(self)
        self.report_limits, self.map_limits = _Limits(self), _Limits(self)
        for limits in (self.report_limits, self.map_limits):
            limits.joined.connect(self.joined)
        self.report_stale, self.report_remarks = self._message(), QWidget(self)
        self._remarks = _column(self.report_remarks, "field_message")
        self._remark_rows: list = []
        self.narrowing, self.directions = ResultRegion(self), ResultRegion(self)
        self.every_direction = _link(EVERY_DIRECTION_WORDS, self)
        self.every_direction.clicked.connect(self._every_toggled)
        self.claims = ResultRegion(self)
        self.map_head, self.map_from, self.map_stale = _heading(self), _Said(self), self._message()
        self.point_box = QWidget(self)
        self._points = _column(self.point_box, "block")
        self.points: list = []
        for part in (self.report_head, self.report_from, self.report_limits, self.report_stale, self.narrowing,
                     self.report_remarks, self.directions):
            box.addWidget(part)
        box.addWidget(self.every_direction, 0, Qt.AlignLeft)
        for part in (self.claims, self.map_head, self.map_from, self.map_limits, self.map_stale, self.point_box):
            box.addWidget(part)
        self._every, self._results = False, None
        self.clear()

    def _message(self) -> MessageRow:
        row = MessageRow("warn", "")
        row.setParent(self)
        row.setVisible(False)
        return row

    # ── the report ──
    def show_report(self, results: "Mapping | None", *, made_from: str = "", stale: str = "") -> None:
        """Show the report whose record's results are ``results``, ``made_from`` said over it, and ``stale``, a warning of
        one made since or of its own files; None shows no table, and what is said alone."""
        self._every, self._results = False, results
        table = rows = claims = None
        remarks: list = []
        limits: Sequence[str] = ()
        try:
            if results is not None:
                table, claims = narrowing_table(results), claims_table(results)
                rows, remarks = directions_table(results, every=False), report_remarks(results)
                limits = results["limits"]
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            self._results = table = rows = claims = None
            remarks = [("warn", UNREADABLE_TEXT)]
        self.report_limits.set_limits(LIMITS_OF["identifiability report"], limits)
        self.narrowing.set_table(table)
        self.directions.set_table(rows)
        self.every_direction.setText(EVERY_DIRECTION_WORDS)
        self.every_direction.setVisible(rows is not None and any(
            len(entry["directions"]) > DIRECTIONS_SHOWN for _words, entry in _report_rows(results)))
        self.claims.set_table(claims)
        for row in self._remark_rows:
            self._remarks.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._remark_rows = [MessageRow(kind, sentence) for kind, sentence in remarks]
        for row in self._remark_rows:
            self._remarks.addWidget(row)
        self.report_remarks.setVisible(bool(remarks))
        self._head(self.report_head, REPORT_HEAD, self.report_from, [made_from], self.report_stale, stale)
        self.joined.emit()

    def _every_toggled(self) -> None:
        """Every direction of each row, or its weakest alone again."""
        self._every = not self._every
        self.directions.set_table(directions_table(self._results, every=self._every))
        self.every_direction.setText(WEAKEST_ALONE_WORDS if self._every else EVERY_DIRECTION_WORDS)
        self.joined.emit()

    # ── the map ──
    def show_map(self, results: "Mapping | None", *, made_from: str = "", stale: str = "", moved: Mapping = {}) -> None:
        """Show the map, or the rough report, whose record's results are ``results``: a block for each of its points.
        ``moved`` holds the cells whose files no longer hold what the points were read at (``CELL_CHANGED``) or are gone
        (``CELL_GONE``), by their names."""
        for block in self.points:
            self._points.removeWidget(block)
            block.hide()
            block.deleteLater()
        self.points = []
        head, lead, what = MAP_HEADS["local map"], [], "local map"
        limits: Sequence[str] = ()
        if results is not None:
            try:
                what = results["what"]
                head, limits = MAP_HEADS[what], results["limits"]
                lead = [lead_words(results), ROUGH_CAPTION if what == "rough report" else MAP_CAPTION]
                for point in results["points"]:
                    block = PointBlock(point, results, self.point_box, moved=moved)
                    block.joined.connect(self.joined)
                    self._points.addWidget(block)
                    self.points.append(block)
            except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                for block in self.points:
                    block.hide()
                    block.deleteLater()
                self.points, lead, limits, what = [], [UNREADABLE_TEXT], (), "local map"
        self.map_limits.set_limits(LIMITS_OF[what], limits)
        self.point_box.setVisible(bool(self.points))
        self._head(self.map_head, head, self.map_from, [made_from, *lead], self.map_stale, stale)
        self.joined.emit()

    def _head(self, head: QLabel, words: str, said: _Said, sentences: Sequence[str], warned: MessageRow,
              stale: str) -> None:
        sentences = [sentence for sentence in sentences if sentence]
        said.say(sentences)
        warned.set_sentence(stale)
        warned.setVisible(bool(stale))
        head.setText(words if sentences or stale else "")
        head.setVisible(bool(sentences or stale))

    # ── the view ──
    def clear(self) -> None:
        """Nothing shown and nothing said."""
        self.show_report(None)
        self.show_map(None)

    def words(self) -> list:
        """Every word the view says, in its order, its tables' cells among them."""
        said = [self.report_head.text(), *self.report_from.words(), *self.report_limits.words(),
                self.report_stale.sentence.plain_text(),
                *_region_words(self.narrowing), *(row.sentence.plain_text() for row in self._remark_rows),
                *_region_words(self.directions), *_region_words(self.claims), self.map_head.text(),
                *self.map_from.words(), *self.map_limits.words(), self.map_stale.sentence.plain_text(),
                *(words for block in self.points for words in block.words())]
        return [words for words in said if words]

    def stops(self) -> list:
        """What the Tab key stops at, in its order."""
        return [*self.report_limits.stops(), *self.narrowing.stops(), *self.directions.stops(),
                *([self.every_direction] if not self.every_direction.isHidden() else []), *self.claims.stops(),
                *self.map_limits.stops(), *(stop for block in self.points for stop in block.stops())]
