"""The Checks step's form and its runs: the two sizes a person may set (the observations the step check simulates at
each step, and the rows the use of each part of the input reads), each held to its stage's own rule; and the run each press starts, as the page describes it to the run's controller.

The pass rule's sizes are no row: only a reading at its full sizes decides a design, so the window always runs it at
them. Nothing on the form is remembered between launches: each row opens at its stage's own size, and a plan fills them
only when a press asks it to.

The set path's own sizes are written here as numbers, because the module that holds them loads torch;
``tests/test_checks.py`` holds the two equal.
"""
from collections.abc import Mapping
from dataclasses import dataclass

from core.refusals import Refusal, default_clause, default_text, require_at_least

from ...check_catalogue import ALL_DESIGNS_KEY, DESIGN_KEY, set_entry
from ...check_readings import KEEPS_NOTHING, PASS_RULE_STOP_ANSWER, stop_kept_text
from ...run.model import RunSpec, Stage
from ...widgets.form import Form
from ...widgets.labeled_inputs import IntField

#: Where the window shows a check's runs, and the one stage a check of sets of recordings says.
PLACE = ("inference", "checks")
MEASURING = "Measuring"
#: The step check's observations at each step, and the fewest it takes; the use of each part of the input's rows, and
#: the fewest it takes: the set path's own.
STEP_OBSERVATIONS = 2000
STEP_FEWEST = 4
INPUT_USE_ROWS = 8192
INPUT_USE_FEWEST = 2
#: The line under a size that breaks its rule.
AT_LEAST_TEXT = "{} must be at least {}."
#: The kinds of record each check writes: the pass rule a calibration and a predictive check at each design, and its
#: own record; the others a record of their own; the card test nothing that outlives it.
_PASS_RULE_KINDS = ("calibration", "diagnostic")


@dataclass(frozen=True)
class FormRow:
    """One row of the form: the ``setting`` it hands its check's stage, under the key the stage refuses it by and
    labelled as the window's table of controls names it; the ``check`` whose stage takes it, the ``usual`` value it
    opens at and the ``least`` its stage takes."""
    setting: str
    check: str
    usual: int
    least: int


#: The form's rows, in its order.
ROWS: tuple[FormRow, ...] = (FormRow("observations", "step", STEP_OBSERVATIONS, STEP_FEWEST),
                             FormRow("rows", "input_use", INPUT_USE_ROWS, INPUT_USE_FEWEST))
#: The rows a plan fills, by the check whose stage takes them.
PLAN_ROWS = tuple(row.setting for row in ROWS)


def build_form(form: Form) -> Form:
    """The rows of the Checks step added to ``form``, each at its usual value."""
    for row in ROWS:
        form.add(row.setting, IntField(row.usual, grouped=True), usual=row.usual)
    return form


def _rule(row: FormRow, value) -> int:
    """``value`` held to the row's least, refused as its check's stage refuses it: the registry's sentence with the
    check's own default, the value the row opens at."""
    try:
        return require_at_least(row.setting, value, row.least)
    except Refusal as error:
        said, clause = str(error), default_clause(row.setting)
        if clause and said.endswith(clause + "."):
            said = said[:-len(clause) - 1] + default_text(str(row.usual)) + "."
        raise Refusal(said, field=row.setting) from None


def problems(form: Form) -> dict:
    """Every rule the form breaks now, by field key in its order: the line under the field, in the window's words from
    its row's label, and what a press is refused with, the stage's own sentence."""
    found = {}
    for one in ROWS:
        row = form.rows[one.setting]
        said = row.reading()
        if said is not None:
            found[one.setting] = (said, said)
            continue
        try:
            _rule(one, row.value())
        except Refusal as refused:
            found[one.setting] = (AT_LEAST_TEXT.format(row.label_text(), one.least), refused.message)
    return found


def call_arguments(form: Form, key: str) -> dict:
    """What the form hands the stage of the check ``key``, by the stage's own names, read through its rules: the first
    rule broken among its rows is refused, and nothing is handed."""
    mine = [one for one in ROWS if one.check == key]
    found = problems(form)
    for one in mine:
        if one.setting in found:
            raise Refusal(found[one.setting][1], field=one.setting)
    return {one.setting: int(form.rows[one.setting].value()) for one in mine}


def check_spec(key: str, *, sizes: Mapping, plan: "dict | None" = None) -> RunSpec:
    """The run of the check ``key`` at ``sizes``, as the page describes it: a check, at Checks, named for the check (the
    pass rule at every design by the rule's own name), stopped by its stop button, in its one stage, writing what it
    writes, its run keeping the ``plan`` in use and its key and sizes. A check that keeps nothing but its result says
    so to its run, which then says nothing of a training not kept. A check whose stop keeps other than every check's
    stop (the pass rule, whose checks write their records as each finishes, and the card test) hands its run the words
    of what a stop keeps, and the pass rule the words of its stop's answer, which discards none of those records."""
    one = set_entry(DESIGN_KEY.format("bench") if key == ALL_DESIGNS_KEY else key)
    name = PASS_RULE_NAME if key == ALL_DESIGNS_KEY else one.name
    kinds = (_PASS_RULE_KINDS if one.role == "Decides" else (one.kind,) if one.kind else ())
    facts = {"keeps_nothing": True} if key in KEEPS_NOTHING else {}
    kept = stop_kept_text(key)
    if kept is not None:
        facts["stop_keeps"] = kept
    if one.role == "Decides":
        facts["stop_answer"] = PASS_RULE_STOP_ANSWER
    return RunSpec("Check", PLACE, name=name, stop_button=one.stop_words, stages=(Stage(MEASURING),), kinds=kinds,
                   facts=facts, plan=plan, check={"key": key, "sizes": dict(sizes)})


#: The name of a run of the pass rule at every design.
PASS_RULE_NAME = "The pass rule"
