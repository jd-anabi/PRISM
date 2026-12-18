"""Plans in the window: a model's plans listed, one read with the checks its reader cannot make, one saved, the
forms of every step filled from one, where each field's value came from, and what "Before you start" says of the plan
in use.

The engine reads a plan and writes its text (``core/plans.py``); the window lists the folder, checks a plan against the
model's own folders, writes the file, fills the forms and says what is in use. Every function here that lists, reads or
writes takes its folder as an argument: the window hands the folder of the model shown on step 1 under ``PLAN_FOLDER``,
and a test hands a folder of its own, so that no test lists or writes the real one.

Filling is the only thing a plan does. It never starts a run, never applies a step, never changes which record is
picked, and never replaces the session: the forms change, and what the steps hold reads "Changed, not applied" where
they now differ from it. The source of what was filled, a plan's name, path and hash and the values as filled, is kept
by the inference screen, which outlives the session a step 1 applied replaces.

A page hands the plan code its rows through ``plan_fields``, each with ``value``, ``set_value``, ``usual``,
``set_origin``, ``label_text`` and ``kept``, and ``usual_beside`` where its usual value follows another setting of the
page (``usual_beside`` here asks either), and says through ``plan_read`` what its run reads: the values of its own
form, or, for a step the page's run follows, what that step holds. What "Before you start" says of the plan is worked
out from plain values (``departures_from``), the pages read into them once. Nothing here reads the disk but
``list_plans``, ``read_checked``, ``save_plan``, ``taken`` and ``file_sha``, and ``plan_path``, ``bounds_key``,
``window_problems`` and ``_in_another_case``, which only those, the page's readings and the save's press call, the
press reaching ``bounds_key`` through ``window_problems``; a page calls them only at its readings and its presses,
never while a run is live.
"""
import functools
import hashlib
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QComboBox, QLineEdit

from core import cli, config
from core import plans as engine_plans
from core.artifacts.provenance import file_ref
from core.Helpers import file_manager
from core.refusals import Refusal

from . import texts
from .run.controller import controller
from .session import USUAL_EXPERIMENT
from .step_facts import Fact, origin_words
from .widgets.form import TickedField

#: The folder of the models' folders, in each of which the folder ``plans`` holds that model's plans
#: (``model_folder``): the folder of every model's inputs. A test hands the screen a folder of its own, and the suites'
#: session binds this one to a folder of their own.
PLAN_FOLDER: Path = config.MODELS_PATH
#: The heading of a plan each step's form takes its values from, by the step's key: the checks' form a plan fills holds
#: the sizes of the step check and of the use of each part of the input.
HEADING_OF = {"model": "Model and options", "prior": "Prior", "training": "Training", "checks": "Checks",
              "infer": "Inference", "narrowing": "Narrowing round"}
#: The headings a fill reaches, in their order: every heading of settings a plan holds.
FILLED = tuple(HEADING_OF.values())
#: The headings each step's run reads, by the step's key: what the earlier steps it follows hold, then its own form.
#: A check, an inference and a narrowing round follow the model and the prior, never Training's form: a posterior is in
#: use whatever trained it.
READS: dict[str, tuple[str, ...]] = {
    "model": ("Model and options",),
    "prior": ("Model and options", "Prior"),
    "training": ("Model and options", "Prior", "Training"),
    "checks": ("Model and options", "Prior", "Checks"),
    "infer": ("Model and options", "Prior", "Inference"),
    "narrowing": ("Model and options", "Prior", "Narrowing round"),
}
#: A plan's name: what the file's name may be when the window saves one.
NAME_RULE = re.compile(r"[A-Za-z0-9_-]{1,40}")
NAME_TEXT = "A plan's name is the letters a to z in either case, digits, _ and -, at most 40 characters."
NOT_IN_FOLDER_TEXT = "The bounds file {} is not in this model's bounds folder."
OTHER_CASE_TEXT = ("The bounds file {} is not in this model's bounds folder; {} is. A plan names its file with the "
                   "same capitals.")
UNITS_TEXT = "The units are not usable: {}"
NO_EXPERIMENT_TEXT = "The experiment {} is not at the top of this model's folder of experiments."
SETS_TEXT = "The statistic sets cannot be read: {}."
#: What the plan line under each heading says.
NO_PLAN = "No plan"
PLAN_LINE = "Plan: {}"
SOURCE_LINE = "Settings from {} {}"
ONE_CHANGE = "{}, 1 change"
CHANGES = "{}, {} changes"
#: What "Before you start" says of the plan in use, the source's head first.
PLAN_HEAD = "Plan {}"
SOURCE_HEAD = "Settings from {} {}"
NO_PLAN_USUAL_TEXT = "No plan. Every setting is at its usual value."
NO_PLAN_ONE_TEXT = "No plan. 1 setting differs from the usual: {}."
NO_PLAN_DIFFER_TEXT = "No plan. {} settings differ from the usual: {}."
AS_WRITTEN_ONE_TEXT = "{}. Its 1 setting is in use as written."
AS_WRITTEN_TEXT = "{}. Its {} settings are in use as written."
NONE_READ_TEXT = "{}. This step reads none of its settings."
ONE_CHANGE_TEXT = "{}, with 1 change: {}."
CHANGES_TEXT = "{}, with {} changes: {}."
DEPARTURE = "{} {} ({} {})"
CHANGED_FILE_TEXT = ("{} has been changed since its settings were filled in on {}. The forms hold the earlier values; "
                     "fill again to take the changes.")
GONE_FILE_TEXT = "{} is no longer in the plans folder. The forms hold the values filled from it on {}."
#: The two, for a source that keeps no moment of its fill.
CHANGED_UNDATED_TEXT = ("{} has been changed since its settings were filled in. The forms hold the earlier values; "
                        "fill again to take the changes.")
GONE_UNDATED_TEXT = "{} is no longer in the plans folder. The forms hold the values filled from it."
#: How a value that has none of its own is said.
BLANK = "blank"
NONE_WORDS = "none"
TYPED_WORDS = "limits typed by hand"
#: A bounds file named with the folder of the model it stands in.
FILE_IN_WORDS = "{} in {}"


class _Typed:
    """The bounds a form or a configuration holds when its limits were typed by hand: no file, and no file's name."""

    def __repr__(self) -> str:
        return "TYPED"


#: The value of the bounds row while its limits are typed by hand.
TYPED = _Typed()


class _Unread:
    """What the screen knows of the plan file in use before a reading has looked at it."""

    def __repr__(self) -> str:
        return "UNREAD"


#: The state of the plan file in use while no reading has looked at it.
UNREAD = _Unread()
#: What a plan's absence of a value is told apart from: a plan never holds None.
_MISSING = object()
#: The rows a fill leaves as they are when the plan holds nothing for them: a bounds file has no usual value.
LEFT_ALONE = ("bounds",)


@dataclass(frozen=True)
class PlanSource:
    """Where what the forms were filled with came from: ``kind`` "plan", "record", "run", or "usual" for the press that
    returns the forms to their usual values, which leaves no source in use; ``name``; for a plan its file and that
    file's ``sha256`` as it was filled; ``at``, when; ``values``, keyed as a plan's are, by heading and name, as filled;
    ``ident``, a record's or a run's own id."""
    kind: str
    name: str
    path: "Path | None"
    sha256: str
    at: "datetime | None"
    values: dict
    ident: str = ""


# ── the folder and the file ──
def model_folder(root, model: str) -> Path:
    """The folder of ``model``'s plans under ``root``, a folder of models' folders: where ``config.plans_folder`` puts
    it under the folder of every model's inputs, the folder ``plans`` in the model's own, named in lower case."""
    return Path(root) / config.plans_folder(model).relative_to(config.MODELS_PATH)


def _plan_files(folder: Path) -> dict:
    """Every plan of ``folder``, by its name, the file's own: each ``.txt`` file, its suffix read without case."""
    try:
        files = [entry for entry in Path(folder).iterdir() if entry.suffix.lower() == ".txt" and entry.is_file()]
    except OSError:
        return {}
    return {entry.stem: entry for entry in files}


@dataclass(frozen=True)
class FileIn:
    """A bounds file named with the folder of the model it stands in: what step 2's build reads while a plan's file
    waits for another model. It equals no plan's value, a plan naming its file by its name alone, and is said with its
    folder, so that two files of one name in two models' folders read apart."""
    name: str
    folder: str

    def __str__(self) -> str:
        return FILE_IN_WORDS.format(self.name, self.folder)


def list_plans(folder) -> tuple[str, ...]:
    """The names of the plans in ``folder``, in the order of the alphabet without regard to case: every ``.txt`` file,
    a hand-named one too, whatever it holds; none while the folder does not exist."""
    return tuple(sorted(_plan_files(Path(folder)), key=lambda name: (name.casefold(), name)))


def plan_path(folder, name: str) -> Path:
    """The file of the plan ``name`` in ``folder``, as the folder names it; the name with ``.txt`` when none is
    there."""
    return _plan_files(Path(folder)).get(name, Path(folder) / f"{name}.txt")


def _refused(path: Path, problems: list) -> engine_plans.PlanRefusal:
    count = f"{len(problems)} problem{'' if len(problems) == 1 else 's'}"
    return engine_plans.PlanRefusal(f"This plan cannot be used: {count} in {path.name}", tuple(problems))


def bounds_key(name: str, folder) -> "str | None":
    """The entry of the bounds list that a plan's bounds name stands for, as the list keeps it, with the system's own
    separators; None when the folder's listing holds no file of exactly that name. Judged against the listing, never by
    asking the file system for the name: Windows finds MASTER.TXT for master.txt, and the list would select neither."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    return next((entry for entry in file_manager.list_dir(str(folder)) if entry.replace("\\", "/") == name), None)


def _in_another_case(name: str, folder) -> "str | None":
    """The one file of the folder's listing whose name differs from ``name`` only in case, with forward slashes; None
    when there is none, or more than one."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    found = [entry.replace("\\", "/") for entry in file_manager.list_dir(str(folder))
             if entry.replace("\\", "/").casefold() == name.casefold()]
    return found[0] if len(found) == 1 else None


def window_problems(values: dict, *, bounds_folder, experiments_folder=None) -> list:
    """The checks that take more than a plan's text, on its ``values``: its bounds file stands in ``bounds_folder``,
    the model's own; its experiment stands at the top of ``experiments_folder``, the model's own; its units resolve;
    each statistic set it names is a set the window knows, holding the groups and numbers named; and its experiment's
    recordings can be read by them (``_pairs_trouble``). Each problem in the reader's form, in that order. With no
    ``experiments_folder``, an experiment is not looked for."""
    from .remembered import experiment_names
    problems = []
    bounds = values.get(("Prior", "bounds"))
    if bounds is not None and bounds_key(bounds, bounds_folder) is None:
        other = _in_another_case(bounds, bounds_folder)
        said = NOT_IN_FOLDER_TEXT.format(bounds) if other is None else OTHER_CASE_TEXT.format(bounds, other)
        problems.append(engine_plans.PlanProblem(None, "Prior", "bounds", said))
    experiment = values.get(("Model and options", "experiment"))
    if experiment is not None and experiments_folder is not None and experiment not in experiment_names(
            experiments_folder):
        problems.append(engine_plans.PlanProblem(None, "Model and options", "experiment",
                                                 NO_EXPERIMENT_TEXT.format(experiment)))
    units = values.get(("Model and options", "units"))
    if units is not None:
        try:
            cli.units_to_factors(tuple(units.split()))
        except Refusal as refused:
            problems.append(engine_plans.PlanProblem(None, "Model and options", "units",
                                                     UNITS_TEXT.format(refused.message)))
        except Exception as error:           # noqa: BLE001 -- what a units library raises on a word it cannot read
            problems.append(engine_plans.PlanProblem(None, "Model and options", "units", UNITS_TEXT.format(error)))
    sets = values.get(("Model and options", "sets"))
    if sets is not None:
        from core.SBI import statistic_sets
        try:
            named = engine_plans.read_sets(sets)
            for name, only in named:
                statistic_sets.choose(name, only)
        except (Refusal, ValueError) as error:
            said = getattr(error, "message", None) or str(error)
            problems.append(engine_plans.PlanProblem(None, "Model and options", "sets",
                                                     SETS_TEXT.format(said.rstrip("."))))
        else:
            said = "" if experiments_folder is None else _pairs_trouble(named, experiment or USUAL_EXPERIMENT,
                                                                        experiments_folder)
            if said:
                problems.append(engine_plans.PlanProblem(None, "Model and options", "sets", said))
    return problems


def _pairs_trouble(named: tuple, experiment: str, experiments_folder) -> str:
    """Why the statistic sets ``named`` cannot read the recordings of ``experiment``, in the trainer's own words: a set
    of pairs of variables for an experiment that records one. "" where they can, and for an experiment that is not there
    or cannot be read, which is a problem of its own. The trainer is imported for its words alone, so never as the
    window opens."""
    from core import experiments
    from core.SBI import statistic_sets
    if not any(statistic_sets.SETS[name].pairs for name, _only in named):
        return ""
    try:
        variables = len(experiments.read_experiment(Path(experiments_folder) / f"{experiment}.json").channels)
    except Exception:                        # noqa: BLE001 -- a file that cannot be read is its own trouble
        return ""
    if variables > 1:
        return ""
    from core.SBI import set_training
    try:
        set_training.chosen_sets(named, variables=variables)
    except Refusal as refused:
        return refused.message
    return ""


def read_checked(path, *, bounds_folder, experiments_folder=None) -> engine_plans.Plan:
    """The plan at ``path``, read whole by the engine's reader, then held to the window's checks (``window_problems``).
    A ``PlanRefusal``, its field ``plan``, for every problem at once: the reader's, or else the window's, in one list in
    the reader's form."""
    path = Path(path)
    plan = engine_plans.read_plan(path)
    problems = window_problems(plan.values, bounds_folder=bounds_folder, experiments_folder=experiments_folder)
    if problems:
        raise _refused(path, problems)
    return plan


def taken(folder, name: str) -> "Path | None":
    """The plan a save under ``name`` would replace: one of the folder's, its name matched without regard to case, for
    Windows keeps one file for both; None when there is none."""
    wanted = name.casefold()
    return next((path for stem, path in _plan_files(Path(folder)).items() if stem.casefold() == wanted), None)


def save_plan(folder, name: str, text: str) -> Path:
    """Write ``text`` as the plan ``name`` in ``folder``, made when it is not there: into a file beside it first,
    which is then moved into place, so that a plan is never left half written. The plan's file, as the folder now names
    it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}.txt"
    handle, beside = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        os.replace(beside, target)
    except BaseException:
        Path(beside).unlink(missing_ok=True)
        raise
    return target


def _hash_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_sha(path, cache: dict) -> "str | None":
    """The sha256 of the plan file at ``path``, None when it is no longer there. Read once and kept in ``cache`` until
    the file's moment of writing or its size changes: a page reads the plan in use at each of its readings."""
    path = Path(path)
    try:
        held = os.stat(path)
    except OSError:
        cache.pop(path, None)
        return None
    key = (held.st_mtime_ns, held.st_size)
    kept = cache.get(path)
    if kept is not None and kept[0] == key:
        return kept[1]
    try:
        sha = _hash_of(path)
    except OSError:
        cache.pop(path, None)
        return None
    cache[path] = (key, sha)
    return sha


def open_folder(folder) -> None:
    """Show ``folder`` in Windows' own file window."""
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


# ── values and their words ──
def source_of(plan: engine_plans.Plan, at: datetime) -> PlanSource:
    """The source a fill from ``plan`` leaves in use: the plan's name and file, its file's hash as the plan was read,
    the moment ``at``, and its values of every heading a fill reaches. Every fill from a plan takes its source from
    here."""
    values = {pair: value for pair, value in plan.values.items() if pair[0] in FILLED}
    return PlanSource("plan", plan.name, plan.path, plan.sha256, at, values)


def plan_value(source: "PlanSource | None", heading: str, name: str):
    """The value the source in use holds for ``name`` under ``heading``, or None when it holds none."""
    return None if source is None else source.values.get((heading, name))


def same(one, other) -> bool:
    """Whether two values of a setting are the same value: units by their words, a whole number and a number by what
    they count, and nothing else by anything but equality. A truth value is never a number here."""
    if isinstance(one, str) and isinstance(other, str):
        return one.split() == other.split()
    if isinstance(one, bool) or isinstance(other, bool):
        return one is other
    if one is TYPED or other is TYPED:
        return one is other
    try:
        return bool(one == other)
    except Exception:                        # noqa: BLE001 -- a value no comparison can be made with is another one
        return False


def _lowered(words: str) -> str:
    return words[:1].lower() + words[1:]


def _number(value) -> str:
    """A number as a sentence says it, whole: grouped, or in the shortest form that is exactly it."""
    if isinstance(value, int):
        return f"{value:,}"
    said = repr(value)
    return said[:-2] if said.endswith(".0") else said


def typed_words(row) -> str:
    """What stands in a row's field as a person typed it, "" for a list, a tick, an empty field or a row with none."""
    widget = getattr(row, "widget", None)
    if isinstance(widget, TickedField):
        return "" if widget.is_ticked() else widget.field.text().strip()
    return widget.text().strip() if isinstance(widget, QLineEdit) else ""


def value_words(row, value) -> str:
    """``value`` of ``row`` as a sentence says it: a row's own words when it has a way of saying its values; a tick's
    words for the value it stands for; a list's item for its value, the first letter small; a number grouped, or
    exactly; nothing as "blank"."""
    said = getattr(row, "words_of", None)
    if callable(said):
        return said(value)
    widget = getattr(row, "widget", None)
    if isinstance(widget, TickedField) and value == widget.stands_for:
        return _lowered(widget.ticked_box.text())
    if isinstance(widget, QComboBox):
        found = widget.findData(value)
        if found >= 0:
            return _lowered(widget.itemText(found))
    if value is None:
        return BLANK
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)):
        return _number(value)
    return str(value)


def shown_words(row, value) -> "str | None":
    """The words the form shows for ``value`` where they differ from the file's: a list's item, a tick's words for the
    value it stands for; None where the file writes what the form shows. A saved plan's remark carries them."""
    widget = getattr(row, "widget", None)
    if isinstance(widget, TickedField) and value == widget.stands_for:
        return widget.ticked_box.text()
    if isinstance(widget, QComboBox):
        found = widget.findData(value)
        written = "on" if value is True else "off" if value is False else str(value)
        if found >= 0 and widget.itemText(found).lower() != written.lower():
            return widget.itemText(found)
    return None


def origin(row, source: "PlanSource | None", *, kept: bool, heading: str) -> str:
    """Where ``row``'s value came from, as the words beside it say: the source in use holds the setting and the form has
    its value, or has another; else put back from the settings file and not touched since; else the form has the usual
    value, or another. A bounds file has no usual value: one the source does not hold and nothing put back says
    nothing."""
    held = plan_value(source, heading, row.key)
    if held is None and row.key in LEFT_ALONE and not kept:
        return ""
    return origin_words(held=held is not None, at_source=held is not None and same(row.value(), held),
                        at_usual=same(row.value(), row.usual()), kept=kept,
                        source=getattr(source, "kind", "plan"), name=getattr(source, "name", ""))


def usual_beside(row, held: Mapping[str, object]):
    """The usual value of ``row`` beside the values ``held`` of its page's settings, by their names: a row whose usual
    value follows another setting of its page answers for the one held there, not for the one the form shows; any other
    row, its usual value."""
    ask = getattr(row, "usual_beside", None)
    return ask(held) if callable(ask) else row.usual()


# ── filling ──
def fill_forms(screen, values: dict, source: PlanSource, keep_remembered: bool = False) -> bool:
    """Fill the forms of every step: every row each page hands through ``plan_fields`` takes the value ``values`` holds
    for it under the page's heading, else its usual value; a bounds file the values do not name is left as it is. With
    ``keep_remembered`` a row put back from the settings file and not touched since is left as it is. Nothing is asked,
    nothing applied, nothing started, no record's pick changed, and no session replaced: the source is kept by the
    screen, and the pages are drawn again. While a run is live nothing changes: False."""
    if controller().is_live():
        return False
    for page in screen.step_pages():
        heading = HEADING_OF.get(page.step)
        for name, row in page.plan_fields().items():
            if keep_remembered and row.kept:
                continue
            value = values.get((heading, name), _MISSING)
            if value is _MISSING:
                if name in LEFT_ALONE:
                    continue
                value = row.usual()
            row.set_value(value)
            row.kept = False
    screen.take_plan(None if source.kind == "usual" else source)
    return True


def would_replace(screen, values: dict, *, steps=None, keep_remembered: bool = False,
                  source_kept: bool = True) -> tuple[str, ...]:
    """What a fill with ``values`` would change that a person typed or that was put back: each row of every step (of
    ``steps`` alone, when named) whose value is neither its usual one nor the source's in use, and that the fill would
    set to another, as "Batches: 9,500 becomes 10,000", in the steps' order; with ``keep_remembered``, a value put back
    from last time and not touched since is kept by the fill, so it is not counted. With ``source_kept`` False, a value
    the source in use filled is counted as a person's choice too: the fill sets it whatever that source holds."""
    source, changed = screen.plan_source, []
    for page in screen.step_pages():
        if steps is not None and page.step not in steps:
            continue
        heading, filled = HEADING_OF.get(page.step), {}
        for name, row in page.plan_fields().items():
            now = row.value()
            if keep_remembered and getattr(row, "kept", False):
                filled[name] = now
                continue
            new = values.get((heading, name), _MISSING)
            if new is _MISSING:
                if name in LEFT_ALONE:
                    continue
                new = usual_beside(row, filled)
            filled[name] = new
            held = plan_value(source, heading, name) if source_kept else None
            if same(now, new) or same(now, row.usual()) or (held is not None and same(now, held)):
                continue
            said = typed_words(row) if now is None else ""
            changed.append(f"{row.label_text()}: {said or value_words(row, now)} becomes {value_words(row, new)}")
    return tuple(changed)


# ── what is said ──
def headings_to(step: str) -> tuple[str, ...]:
    """The headings a step's run reads, in their order (``READS``): none for a place that is no step a plan fills."""
    return READS.get(step, ())


def departures_from(source: "PlanSource | None", read: Mapping[tuple[str, str], object],
                    usual: Mapping[tuple[str, str], object], labels: Mapping[tuple[str, str], str], *,
                    words: "Mapping[tuple[str, str], Callable[[object], str]] | None" = None) -> tuple[str, ...]:
    """Every departure among the settings a run reads, worked out from plain values alone, in the order of ``read``:
    each setting, keyed by its heading and its name, against the value ``source`` holds for it where it holds one, else
    against its value in ``usual``; a setting with no usual value there that the source does not hold, a bounds file,
    departs from nothing. Each is said by its label in ``labels``, and its values by its own way of saying them in
    ``words`` where one is handed, else as a sentence says a plain value."""
    words = words or {}
    found = []
    for pair, value in read.items():
        held = None if source is None else source.values.get(pair)
        if held is None and pair not in usual:
            continue
        against = held if held is not None else usual[pair]
        if same(value, against):
            continue
        say = words.get(pair) or _plain_words
        found.append(DEPARTURE.format(labels.get(pair, pair[1]), say(value), "usual" if held is None else source.kind,
                                      say(against)))
    return tuple(found)


def _plain_words(value) -> str:
    return value_words(None, value)


def _read_for(screen, headings: Sequence[str]) -> tuple[dict, dict, dict, dict]:
    """What a run that reads ``headings`` reads of the pages, read once into plain mappings keyed by heading and name:
    each value read, each usual value (none for a bounds file, which has none), each label, and each setting's own way
    of saying its values. The last heading is the page's own, read from its form, where a row in error is said by its
    own line and is no departure; the others are what their steps hold."""
    pages = {HEADING_OF.get(page.step): page for page in screen.step_pages()}
    read, usual, labels, words = {}, {}, {}, {}
    for heading in headings:
        page = pages.get(heading)
        if page is None:
            continue
        fields, own = page.plan_fields(), heading == headings[-1]
        held = page.plan_read(applied=not own)
        for name, value in held.items():
            row = fields.get(name)
            if row is None or (own and _in_error(row)):
                continue
            pair = (heading, name)
            read[pair], labels[pair], words[pair] = value, row.label_text(), functools.partial(value_words, row)
            if name not in LEFT_ALONE:
                usual[pair] = usual_beside(row, held)
    return read, usual, labels, words


def _departures(screen, headings: Sequence[str]) -> tuple[int, tuple]:
    """How many of the settings the run reads the source in use holds, and every departure among them, in the steps'
    order, from the pages read once."""
    source = screen.plan_source
    read, usual, labels, words = _read_for(screen, headings)
    held = 0 if source is None else sum(source.values.get(pair) is not None for pair in read)
    return held, departures_from(source, read, usual, labels, words=words)


def _in_error(row) -> bool:
    """Whether the form's row breaks its rule: its own line says so, and it is no departure."""
    ask = getattr(row, "in_error", None)
    return bool(ask()) if callable(ask) else False


def _head(source: PlanSource) -> str:
    return PLAN_HEAD.format(source.name) if source.kind == "plan" else SOURCE_HEAD.format(source.kind, source.name)


def plan_facts(screen, headings: Sequence[str]) -> tuple[Fact, ...]:
    """What "Before you start" says of the plan in use for a run that reads ``headings``: the source, and every
    departure among the settings the run reads, each named, worked out by ``departures_from`` from the pages read once;
    and, for a plan, that its file has been changed or removed since the fill, as the last reading found it. Reads
    nothing."""
    source = screen.plan_source
    held, departures = _departures(screen, headings)
    listed = "; ".join(departures)
    if source is None:
        sentence = (NO_PLAN_USUAL_TEXT if not departures else NO_PLAN_ONE_TEXT.format(listed) if len(departures) == 1
                    else NO_PLAN_DIFFER_TEXT.format(len(departures), listed))
        return (Fact("info", sentence),)
    head = _head(source)
    if departures:
        sentence = (ONE_CHANGE_TEXT.format(head, listed) if len(departures) == 1
                    else CHANGES_TEXT.format(head, len(departures), listed))
    else:
        sentence = (NONE_READ_TEXT.format(head) if held == 0 else AS_WRITTEN_ONE_TEXT.format(head) if held == 1
                    else AS_WRITTEN_TEXT.format(head, held))
    facts = [Fact("info", sentence)]
    state = getattr(screen, "plan_file", UNREAD)
    if source.kind == "plan" and state is not UNREAD and source.path is not None:
        when, name = (texts.date_text(source.at) if source.at is not None else None), source.path.name
        if state is None:
            facts.append(Fact("warn", GONE_UNDATED_TEXT.format(name) if when is None
                              else GONE_FILE_TEXT.format(name, when)))
        elif state != source.sha256:
            facts.append(Fact("warn", CHANGED_UNDATED_TEXT.format(name) if when is None
                              else CHANGED_FILE_TEXT.format(name, when)))
    return tuple(facts)


def plan_line(screen, headings: Sequence[str]) -> str:
    """The quiet line under a step's heading: "No plan", "Plan: retrain", or with the departures its "Before you start"
    names, "Plan: retrain, 2 changes"."""
    source = screen.plan_source
    if source is None:
        return NO_PLAN
    head = PLAN_LINE.format(source.name) if source.kind == "plan" else SOURCE_LINE.format(source.kind, source.name)
    count = len(_departures(screen, headings)[1])
    return head if count == 0 else ONE_CHANGE.format(head) if count == 1 else CHANGES.format(head, count)
