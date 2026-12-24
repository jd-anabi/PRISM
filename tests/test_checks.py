"""The checks. The scratch store of the card test, which keeps nothing but its result. Then the checks of a posterior
trained on sets of recordings: what each is, how the pass rule's record decides a design and how the informing checks
read, the headline over the designs and the summary the chain and Home read, the card test in a scratch store; and the
Checks step's page, its dispatch of each check, a design's result page and its form.

The rules are pure functions over plain values, handed records as the store writes them, either read back from the
test's own store or written out here as the engine writes them; the page is read in the inference screen, built off the
screen, over records written in the test's own store.
"""
import ast
import contextlib
import inspect
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.gui import check_catalogue, check_lineage, check_readings, set_readings
from core.gui.check_lineage import RecordRead
from core.gui.texts import date_text

REPO = Path(__file__).resolve().parents[1]



def _at(day, hour=12, minute=0):
    """A local moment of October 2026."""
    return datetime(2026, 10, day, hour, minute).astimezone()


# ── what is read, and how ──
def test_every_reading_rule_is_a_named_constant_with_its_reason():
    """No number a deciding check is judged by stands bare in a rule: inside the module's functions no number is
    written but 0, 1 and 100; and every constant of the module, named in capitals, has a line beginning "#:" above it,
    or above the constants written with it."""
    path = REPO / "core" / "gui" / "check_readings.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    numbers = [(node.lineno, node.value) for function in ast.walk(tree)
               if isinstance(function, (ast.FunctionDef, ast.Lambda))
               for node in ast.walk(function)
               if isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
               and not isinstance(node.value, bool) and node.value not in (0, 1, 100)]
    assert numbers == [], f"a bare number in a reading rule: {numbers}"
    lines = source.splitlines()
    constant = {node.lineno for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                if isinstance(target, ast.Name) and target.id.lstrip("_").isupper()}
    spans = {line for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.lineno in constant
             for line in range(node.lineno, node.end_lineno + 1)}
    bare = []
    for number in sorted(constant):
        above = number - 1
        while above in spans:
            above -= 1
        if not lines[above - 1].startswith("#:"):
            bare.append(lines[number - 1])
    assert bare == [], f"a constant with no reason above it: {bare}"
    assert len(constant) > 20, "the scan found the constants"


_FRESH = """
import importlib
import sys
importlib.import_module(sys.argv[1])
from datetime import datetime, timezone
from core.gui import check_catalogue, check_lineage, check_readings
manifest = {"kind": "calibration", "id": "20261003T120000", "created": datetime(2026, 10, 3, tzinfo=timezone.utc).isoformat(),
            "parents": {"posterior": "q", "prior": "p"},
            "body": {"results": {"n_cal": 40, "cal_n_scales": 200, "num_posterior_samples": 1000,
                                 "verdict": {"passed": True}}}}
records = (check_lineage.RecordRead("x", manifest), check_lineage.RecordRead("y", {}))
history = ({"word": "Training", "check": {"key": "timing"}, "outcome": "finished", "started": "2026-10-03T12:00:00+00:00"},)
check_lineage.read_records(None)
rule = {"kind": "diagnostic", "id": "20261003T120001", "created": manifest["created"], "parents": {"posterior": "q"},
        "body": {"diagnostic": "sets", "variant": "pass rule",
                 "results": {"full_size": True, "designs": [{"name": "bench", "passes": True}]}}}
records += (check_lineage.RecordRead("z", rule),)
for one in (check_lineage.SetHeld(prior="p", posterior="q", members=3, experiment="development"),
            check_lineage.SetHeld(prior="p", posterior="q", narrowed=True),
            check_lineage.SetHeld(prior=None, posterior=None)):
    rows = check_lineage.set_rows(one, records, history)
    check_lineage.set_summary(rows, held=one)
    check_lineage.design_readings(one, records)
for key in ("step", "input_use", "timing"):
    check_readings.read_set(key, {"body": {}})
check_readings.design_figures("bench", None, None, None, None)
check_catalogue.set_entry("step")
roots = ("PySide6", "torch", "core.config", "core.SBI", "core.artifacts", "core.gui.record_words", "core.gui.design")
bad = sorted(name for name in sys.modules if any(name == root or name.startswith(root + ".") for root in roots))
sys.exit(repr(bad) if bad else 0)
"""


@pytest.mark.parametrize("module", ["core.gui.check_catalogue", "core.gui.check_readings", "core.gui.check_lineage"])
def test_the_checks_rules_import_neither_the_toolkit_nor_torch(module):
    """The three modules of the checks' rules load neither the toolkit, nor torch, nor the engine's settings, nor the
    store, the engine's training code or the window's record words (which draw through the toolkit): each module's
    import statements name only the standard library and the window's own modules of rules and words; and a fresh
    interpreter that imports one of them first, alone, then the others, and calls every rule down its branches, holds
    none of them."""
    allowed = {"collections.abc", "dataclasses", "datetime", "json", "math", "pathlib", "re", "statistics", "types",
               ".", ".check_catalogue", ".check_readings", ".run", ".set_readings", ".step_facts", ".texts"}
    path = REPO / (module.replace(".", "/") + ".py")
    named = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            named |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            named.add("." * node.level + (node.module or ""))
    assert named <= allowed, named - allowed
    r = subprocess.run([sys.executable, "-c", _FRESH, module], cwd=str(REPO), capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


# ── the forms and runs of the checks ──


def test_a_drafts_configuration_is_made_for_the_device_handed_and_else_as_before(monkeypatch):
    """The settings of step 1 make a configuration for the device a caller hands, as a check's own is made on the
    session configuration's; a caller that hands none, as every other does, leaves the device to the builder's own
    choice, as before. The model is the typed one, registered for the block as the window registers it."""
    from core import cli
    from core.gui.session import ConfigDraft
    from tests._fixtures import TYPED_MODEL, models_of_your_own
    handed = []
    monkeypatch.setattr(cli, "make_sim_config", lambda *args, **kwargs: handed.append(kwargs.get("hw", "none")))
    with models_of_your_own():
        draft = ConfigDraft(model=TYPED_MODEL, experiment="")
        draft.make_config("bounds.txt")
        draft.make_config(bounds_dicts=({}, {}, {}))
        draft.make_config("bounds.txt", hw="the card")
    assert handed == [None, None, "the card"], handed


# ── the scratch store of the card test, which keeps nothing but its result ──
@pytest.mark.parametrize("ending", ["finished", "failed", "stopped", "refused once", "never goes"])
def test_the_scratch_folder_is_removed_however_the_check_ends(ending, tmp_path, monkeypatch, caplog):
    """A scratch store is a folder of its own among the computer's temporary files, and goes however its block ends:
    finished, failed, or stopped as a run is stopped; a removal Windows refuses once is tried again after its pause
    and the folder goes; one that never goes is tried as often as the rule says, then said once, as a warning that
    names the folder, and the block's own end passes on unchanged."""
    import shutil
    import tempfile
    from core.gui import check_scratch
    from core.gui.streams import WorkerCancelled
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    real, tries, pauses = shutil.rmtree, [], []

    def rmtree(path, *args, **kwargs):
        tries.append(Path(path))
        if ending == "never goes" or (ending == "refused once" and len(tries) == 1):
            raise PermissionError(13, "held open by another program", str(path))
        real(path, *args, **kwargs)
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    raised = {"failed": RuntimeError("the fit broke"), "stopped": WorkerCancelled()}.get(ending)
    seen = {}
    with caplog.at_level("WARNING", logger="core.gui.check_scratch"):
        try:
            with check_scratch.scratch_store(pause=pauses.append) as store:
                seen["folder"] = folder = Path(store.root)
                assert folder.parent == tmp_path and folder.name.startswith(check_scratch.SCRATCH_PREFIX), folder
                (folder / "posteriors").mkdir()
                (folder / "posteriors" / "posterior.pt").write_bytes(b"held")
                if raised is not None:
                    raise raised
        except (RuntimeError, WorkerCancelled) as caught:
            assert caught is raised
    folder = seen["folder"]
    said = [record for record in caplog.records if record.name == "core.gui.check_scratch"]
    if ending == "never goes":
        assert folder.exists() and len(tries) == check_scratch.RMTREE_TRIES, tries
        assert pauses == [check_scratch.RMTREE_PAUSE_S] * (check_scratch.RMTREE_TRIES - 1), pauses
        assert [record.levelname for record in said] == ["WARNING"] and str(folder) in said[0].getMessage()
        real(folder)
    else:
        assert not folder.exists() and said == [], said
        assert (len(tries), pauses) == ((2, [check_scratch.RMTREE_PAUSE_S]) if ending == "refused once" else (1, []))


# ── the checks of a posterior trained on sets of recordings ──
_SET_PRIOR, _SET_POSTERIOR, _OTHER_SET_POSTERIOR = "20261208T080000", "20261208T090000", "20261208T090001"


def _set_held(**changed):
    """What is in use: a set posterior trained for the typed model's usual experiment, with the sets it is checked
    on."""
    from core.gui import set_readings
    from tests._fixtures import experiment_trained_for
    return check_lineage.SetHeld(**{"prior": _SET_PRIOR, "posterior": _SET_POSTERIOR,
                                    "sets": set_readings.sets_of(experiment_trained_for()), **changed})


def _set_rows(store, held=None, histories=()):
    held = _set_held() if held is None else held
    return {row.key: row for row in check_lineage.set_rows(held, check_lineage.read_records(store), histories)}


def test_the_checks_are_the_pass_rule_by_design_then_the_informing_checks_and_the_tool():
    """The checks of a set posterior are the pass rule, a row a design, the rule's three and a narrowed posterior's
    round's, each deciding and each read from the pass rule's record; then the step check, the use of each part of the
    input and the timing of a short fit, which inform, each read from its own record; then the card test, a tool that
    writes none; then what the data can tell, the identifiability report, the local map and step 1's rough report, which
    inform, each read from its own record. The designs are named as the engine names them, the predictive check's
    allowance and the step check's errors are the engine's own, and one button runs the rule at all three designs."""
    from core.gui import set_readings
    from core.SBI import set_checks, set_pass_rule, set_predictive
    listed = check_catalogue.SET_CHECKS
    assert [(one.key, one.number, one.name, one.group, one.role) for one in listed] == [
        ("pass_rule:spontaneous-pair", 1, "Two spontaneous recordings", "The pass rule", "Decides"),
        ("pass_rule:bench", 2, "Your usual set", "The pass rule", "Decides"),
        ("pass_rule:largest", 3, "The largest set", "The pass rule", "Decides"),
        ("pass_rule:round", 4, "At its round's set", "The pass rule", "Decides"),
        ("step", 5, "Step check", "Informs, and a tool", "Informs"),
        ("input_use", 6, "Use of each part of the input", "Informs, and a tool", "Informs"),
        ("timing", 7, "Timing of a short fit", "Informs, and a tool", "Informs"),
        ("card_test", 8, "The card test", "Informs, and a tool", "Tool"),
        ("report", 9, "The identifiability report", "What the data can tell", "Informs"),
        ("local_map", 10, "The local map", "What the data can tell", "Informs"),
        ("rough", 11, "The rough report", "What the data can tell", "Informs")]
    asks = ("Is the posterior honest about its uncertainty, and do its draws simulate recordings like the observation's, at "
            "{}?")
    assert [one.sentence for one in listed[:3]] == [asks.format(at) for at in (
        "two spontaneous recordings, or the nearest to them the ranges hold", "the experiment's own recordings",
        "the largest set the ranges hold")]
    assert check_readings.STEP_RUNS_TEXT == "Simulates observations at your usual set, at the step and at half the step."
    assert check_catalogue.SET_GROUPS == tuple(dict.fromkeys(one.group for one in listed))
    assert check_catalogue.SET_DECIDING == ("pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest",
                                            "pass_rule:round")
    assert [(one.kind, one.diagnostic, one.variant) for one in listed] == [
        *[("diagnostic", "sets", "pass rule")] * 4, ("diagnostic", "sets", "step"), ("diagnostic", "sets", "input use"),
        ("diagnostic", "sets", "timing"), ("", None, None), ("diagnostic", "sets", "identifiability report"),
        ("diagnostic", "sets", "local map"), ("diagnostic", "sets", "rough report")]
    assert [one.button for one in listed] == ["Run at this set"] * 4 + ["Run"] * 4 + [
        "Run the report", "Map at this set", "Run the rough report"]
    assert (check_catalogue.AGAIN_AT_THIS_DESIGN_WORDS, check_catalogue.ALL_THREE_WORDS,
            check_catalogue.OPEN_PAGE_WORDS) == (
        "Run again at this set", "Run the pass rule at all three sets", "Open its page")
    assert [check_catalogue.design_of(one.key) for one in listed] == [
        "spontaneous-pair", "bench", "largest", "round", None, None, None, None, None, None, None]
    assert check_catalogue.design_of("pass_rule:other") is None and check_catalogue.design_of("band") is None
    assert check_catalogue.set_entry("step") is listed[4]
    with pytest.raises(KeyError, match="'band'"):
        check_catalogue.set_entry("band")
    assert check_catalogue.DESIGNS == set_readings.DESIGNS == set_pass_rule.DESIGNS
    assert check_catalogue.ROUND == set_readings.ROUND == set_pass_rule.ROUND == check_readings.ROUND_DESIGN
    assert check_readings.FLOOR_DESIGN == set_pass_rule.FLOOR_DESIGN
    assert check_readings.PREDICTIVE_SHARE == set_predictive.PASS_SHARE
    assert check_readings.STEP_ERRORS == set_checks.ERRORS


def test_a_design_reads_passed_only_from_a_full_size_pass_rule_record_that_says_so(tmp_path):
    """A design reads Passed or Failed from the newest record of the pass rule read at the checks' full sizes that holds
    it, for the posterior in use alone, and never from a record read smaller, whatever it says: that one is said as
    reported, and the design is not run yet. A later full-size record decides over an earlier one, which the row says
    when it came out otherwise; a record that holds no verdict of a design, True or False, neither passes nor fails it:
    it does not count, and with no other the row says its record cannot be read; nor is it an earlier run that came out
    otherwise."""
    from core.artifacts import ArtifactStore
    from tests._fixtures import build_pass_rule_record
    store = ArtifactStore(tmp_path / "Artifacts")
    first = build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR,
                                   designs={"spontaneous-pair": True, "bench": False}, created=_at(8, 12, 41))
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": True},
                           full_size=False, created=_at(8, 13, 0))
    build_pass_rule_record(store, None, posterior=_OTHER_SET_POSTERIOR, prior=_SET_PRIOR,
                           designs={"largest": True, "bench": True}, created=_at(8, 13, 5))
    rows = _set_rows(store)
    assert list(rows) == ["pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest", "step", "input_use",
                          "timing", "card_test"]
    pair, bench, largest = (rows[f"pass_rule:{design}"] for design in check_catalogue.DESIGNS)
    assert (pair.state, pair.line, pair.record.manifest["id"]) == (
        "Passed", f"Passed, {date_text(_at(8, 12, 41).astimezone())}.", first)
    assert (bench.state, bench.record.manifest["id"]) == ("Failed", first)
    assert (largest.state, largest.record, largest.line) == (
        "Not run yet", None, "Not run yet. Read only at a reduced size, which does not decide.")
    assert len(largest.earlier) == 1
    # a later full-size reading decides, and says the earlier one came out otherwise
    later = build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"bench": True},
                                   created=_at(8, 14, 0))
    rows = _set_rows(store)
    bench = rows["pass_rule:bench"]
    assert (bench.state, bench.record.manifest["id"], bench.earlier) == ("Passed", later, (first,))
    assert bench.line == (f"Passed, {date_text(_at(8, 14, 0).astimezone())}. An earlier run failed "
                          f"({date_text(_at(8, 12, 41).astimezone())}).")
    assert rows["pass_rule:spontaneous-pair"].record.manifest["id"] == first
    # a full-size record that states no verdict of a design neither passes nor fails it: it cannot be read for it
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": None},
                           created=_at(8, 15, 0))
    largest = _set_rows(store)["pass_rule:largest"]
    assert (largest.state, largest.record, largest.line) == (
        "Not run yet", None, f"Not run yet. {check_readings.UNREADABLE_TEXT}"), largest
    # nor is an earlier full-size record that states none a run that came out otherwise
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"bench": None},
                           created=_at(8, 13, 30))
    bench = _set_rows(store)["pass_rule:bench"]
    assert (bench.state, bench.record.manifest["id"]) == ("Passed", later)
    assert bench.line == (f"Passed, {date_text(_at(8, 14, 0).astimezone())}. An earlier run failed "
                          f"({date_text(_at(8, 12, 41).astimezone())}).")
    # with no posterior in use the designs wait for one, and with no prior either, for a prior
    waiting = _set_rows(store, _set_held(posterior=None))
    assert [waiting[key].state for key in check_catalogue.SET_DECIDING[:3]] == ["Waiting for a posterior"] * 3
    assert {waiting[key].reason for key in check_catalogue.SET_DECIDING[:3]} == {check_lineage.NEEDS_POSTERIOR_TEXT}
    nothing = _set_rows(store, _set_held(posterior=None, prior=None))
    assert {nothing[key].state for key in nothing if key != "card_test"} == {"Waiting for a prior"}


def test_a_result_pages_section_reads_passed_or_failed_only_from_true_or_false():
    """Each section of a design's result page, the calibration, the floor where it is judged and the predictive check,
    reads "Passed" only where the rule's entry holds True and "Failed" only where it holds False; a verdict the entry
    holds as anything else, or not at all, is said as a record that cannot be read, never as failed, and its section
    is marked as one not run yet."""
    from core.gui.panels.inference import check_page, check_results
    unread = check_readings.UNREADABLE_TEXT
    least = {"level": 0.95, "parameter": "k_gs", "coverage": 0.953, "line": 0.92}
    for verdict, state in ((True, "Passed"), (False, "Failed"), (None, "Not run yet"), (1, "Not run yet"),
                           ("passed", "Not run yet")):
        entry = {"coverage_holds": verdict, "least_coverage": least, "flagged": 0, "predictive_read": 100,
                 "floor": {"spread": 0.645, "temperature": 0.97, "judged": True, "bar": 0.69, "holds": verdict},
                 "predictive_passes": verdict}
        lead = f"{unread} " if state == "Not run yet" else ""
        calibration = check_results.calibration_section(entry, None)
        floor = check_results.floor_section("spontaneous-pair", entry, None)
        predictive = check_results.predictive_section(entry, None)
        assert calibration[:2] == (state, f"{lead}The least coverage at 0.95 is 0.953, against its line of 0.920. "
                                          f"{check_results.NO_CALIBRATION_TEXT}"), (verdict, calibration)
        assert floor == (state, f"{lead}0.645. It is judged here, where it must be at most 0.69."), (verdict, floor)
        assert predictive[:2] == (state, f"{lead}0 of 100 simulated cells flagged (at most 4 pass). "
                                         f"{check_results.NO_PREDICTIVE_TEXT}"), (verdict, predictive)
        assert check_page.SECTION_MARKERS[state] == check_readings.STATE_MARKERS[state], state
    missing = {"least_coverage": least, "floor": {"spread": 0.645, "judged": True, "bar": 0.69}}
    assert [section[0] for section in (check_results.calibration_section(missing, None),
                                       check_results.floor_section("spontaneous-pair", missing, None),
                                       check_results.predictive_section(missing, None))] == ["Not run yet"] * 3


def test_a_designs_figures_say_its_calibration_its_floor_and_its_predictive_check():
    """Each design's block says three figures: the calibration's least coverage at 0.95 against its line; the floor's
    narrowing against its bar where it is judged, reported where it is not, and where it is judged for a design read
    elsewhere; and the cells its predictive check flagged against the most it may flag and pass."""
    from core.gui import set_readings
    least = {"level": 0.95, "parameter": "k_gs", "coverage": 0.948, "line": 0.922}
    judged = {"spread": 0.655, "temperature": 1.0, "judged": True, "bar": 0.69, "holds": True}
    assert check_readings.design_figures("spontaneous-pair", least, judged, 0, 100) == (
        ("Calibration", "least coverage at 0.95", "0.948", "line 0.922"), ("Floor", "narrowing", "0.655", "at most 0.69"),
        ("Predictive check", "cells flagged of 100", "0", "at most 4"))
    over = {**judged, "spread": 0.72, "holds": False}
    assert check_readings.design_figures("spontaneous-pair", least, over, 5, 100)[1:] == (
        ("Floor", "narrowing", "0.720", "over 0.69"), ("Predictive check", "cells flagged of 100", "5", "at most 4"))
    reported = {**judged, "spread": 0.645, "judged": False, "holds": None}
    assert check_readings.design_figures("bench", least, reported, 0, 100)[1] == (
        "Floor", "narrowing, reported: judged at two recordings", "0.645", "")
    assert check_readings.design_figures("largest", None, None, None, None) == (
        ("Calibration", "least coverage at 0.95", "no reading", ""), ("Floor", "judged at two recordings", "", ""),
        ("Predictive check", "cells flagged", "no reading", ""))
    assert check_readings.design_figures("spontaneous-pair", None, None, None, None)[1] == (
        "Floor", "narrowing", "no reading", "")
    assert check_readings.design_figures("round", None, None, None, None)[1] == (
        "Floor", "not judged for a narrowed posterior", "", "")
    assert [check_readings.flagged_at_most(read) for read in (100, 50, 24, 0)] == [4, 2, 0, 0]
    # a reading of the pass rule hands its figures as the block reads them
    reading = set_readings.DesignReading("bench", "Passed", "x", least, reported, 0, 100)
    assert check_readings.design_figures(reading.design, reading.least, reading.floor, reading.flagged,
                                         reading.read)[0] == ("Calibration", "least coverage at 0.95", "0.948",
                                                              "line 0.922")
    assert [check_readings.all_three_text(passed, 1) for passed in (0, 1, 2)] == [
        "The three sets run one after another, in about 50 minutes.",
        "The three sets run one after another, in about 50 minutes; the one that passed is read again.",
        "The three sets run one after another, in about 50 minutes; the 2 that passed are read again."]


def test_the_time_of_the_three_designs_is_that_of_the_posteriors_variables(tmp_path, monkeypatch):
    """The pass rule reads each design with every set of variables the training drew, so it takes longer for a posterior
    of several: "Before you start" says about three and a half hours with a posterior of two in use, or with none while
    step 1 holds an experiment of two, and about 50 minutes for one. For more than two no time was measured, and none is
    said. The three sentences each say it."""
    def said(page) -> list:
        page.read_facts()
        facts = [row.sentence.plain_text() for row in page.foot.facts.rows()]
        return [words.removeprefix("Information. ") for words in facts if "The three sets" in words]

    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    with _checks_of_two_variables(tmp_path / "two", monkeypatch) as (screen, page, _cfg, _prior, _posterior):
        assert said(page) == ["The three sets run one after another, in about three and a half hours."]
        screen.session.posterior = None
        screen.refresh_gates()
        assert said(page) == ["The three sets run one after another, in about three and a half hours."]
    with _checks_of_a_set_posterior(tmp_path / "one", monkeypatch) as (_screen, page, _cfg, _prior, _posterior):
        assert said(page) == ["The three sets run one after another, in about 50 minutes."]
    for variables, time in ((2, ", in about three and a half hours"), (3, ""), (4, "")):
        assert [check_readings.all_three_text(passed, variables) for passed in (0, 1, 2)] == [
            f"The three sets run one after another{time}.",
            f"The three sets run one after another{time}; the one that passed is read again.",
            f"The three sets run one after another{time}; the 2 that passed are read again."], variables


def test_the_headline_counts_the_designs_passed(tmp_path):
    """The headline says the designs passed of the three, and the rail the same count; a failed design fails the checks
    and is named; one still open holds them open; all three passed, none is. The informing checks never fail the
    posterior or ask for a closer look in the summary, whatever they read."""
    from core.artifacts import ArtifactStore
    from core.gui.chain import _counted
    from tests._fixtures import build_pass_rule_record, build_step_record
    store = ArtifactStore(tmp_path / "Artifacts")

    def summary(held=None):
        held = _set_held() if held is None else held
        return check_lineage.set_summary(tuple(_set_rows(store, held).values()), held=held)

    none = summary()
    assert (none.passed, none.of, none.failed, none.look_closer, none.open, none.can_check) == (
        0, 3, False, False, True, True)
    assert (none.headline, none.sentence, none.second_line, none.count_words) == (
        "The pass rule: passed at 0 of 3 sets", "Inference can be run now; 3 sets are still to pass.",
        "3 not run yet", "0 of 3 sets passed")
    build_step_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, accuracy=0.9, mean=-0.5)
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR,
                           designs={"spontaneous-pair": True, "bench": True}, created=_at(8, 12, 0))
    two = summary()
    assert (two.passed, two.of, two.failed, two.look_closer, two.open) == (2, 3, False, False, True)
    assert (two.headline, two.sentence, two.second_line) == (
        "The pass rule: passed at 2 of 3 sets", "Inference can be run now; 1 set is still to pass.",
        "1 not run yet")
    assert _counted(two)[1] == "To come: 2 of 3 sets passed" and _counted(two)[3] == "2 of 3 sets passed"
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": False},
                           created=_at(8, 13, 0))
    failed = summary()
    assert (failed.passed, failed.failed, failed.sentence, failed.second_line) == (
        2, True, "Failed: 'The largest set'.", "1 failed")
    assert _counted(failed)[1] == "Error: 2 of 3 sets passed"
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": True},
                           created=_at(8, 14, 0))
    passed = summary()
    assert (passed.passed, passed.of, passed.failed, passed.open, passed.headline, passed.sentence) == (
        3, 3, False, False, "The pass rule: passed at 3 of 3 sets",
        "This posterior has passed the pass rule at every set.")
    assert _counted(passed)[1] == "Done: 3 of 3 sets passed"
    waiting = summary(_set_held(posterior=None))
    assert (waiting.headline, waiting.sentence, waiting.second_line, waiting.can_check) == (
        "The pass rule: passed at 0 of 3 sets", check_lineage.RULE_NEEDS_POSTERIOR_TEXT, "3 wait for step 3", True)
    nothing = summary(_set_held(posterior=None, prior=None))
    assert (nothing.sentence, nothing.can_check) == (check_lineage.NOTHING_YET_TEXT, False)


def test_a_narrowed_posterior_is_decided_at_its_rounds_design(tmp_path):
    """A narrowed posterior is checked at its round's set alone: the rule's three designs do not apply to it, even
    where a record of its holds them, and the row at its round's design decides; the headline says whether it passed
    there, and the step check is made at that design. An amortized posterior lists no row at a round's design."""
    from core.artifacts import ArtifactStore
    from tests._fixtures import build_pass_rule_record
    store = ArtifactStore(tmp_path / "Artifacts")
    narrowed = _set_held(narrowed=True)

    def read():
        rows = _set_rows(store, narrowed)
        return rows, check_lineage.set_summary(tuple(rows.values()), held=narrowed)

    rows, said = read()
    assert list(rows) == ["pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest", "pass_rule:round",
                          "step", "input_use", "timing", "card_test"]
    assert [rows[key].state for key in check_catalogue.SET_DECIDING] == ["Does not apply"] * 3 + ["Not run yet"]
    assert {rows[key].line for key in check_catalogue.SET_DECIDING[:3]} == {
        "Does not apply. A narrowed posterior is checked at its round's set alone."}
    assert rows["step"].line == f"Not run yet. {check_readings.STEP_RUNS_NARROWED_TEXT}"
    assert (said.passed, said.of, said.open, said.headline, said.sentence, said.count_words) == (
        0, 1, True, "The pass rule: not passed at its round's set",
        "Inference can be run now; its round's set is still to pass.", "its round's set not passed")
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR,
                           designs={"bench": True, "largest": True, "spontaneous-pair": True}, created=_at(8, 12, 0))
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"round": False},
                           created=_at(8, 13, 0))
    rows, said = read()
    assert [rows[key].state for key in check_catalogue.SET_DECIDING] == ["Does not apply"] * 3 + ["Failed"]
    assert (said.failed, said.headline, said.sentence) == (
        True, "The pass rule: not passed at its round's set", "Failed: 'At its round's set'.")
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"round": True},
                           created=_at(8, 14, 0))
    rows, said = read()
    assert rows["pass_rule:round"].state == "Passed"
    assert (said.passed, said.of, said.failed, said.open, said.headline, said.sentence, said.count_words) == (
        1, 1, False, False, "The pass rule: passed at its round's set",
        "This posterior has passed the pass rule at its round's set.", "its round's set passed")
    amortized = _set_rows(store)
    assert "pass_rule:round" not in amortized and amortized["pass_rule:bench"].state == "Passed"
    assert amortized["step"].line == f"Not run yet. {check_readings.STEP_RUNS_TEXT}"


def test_informing_checks_read_done_or_look_closer_never_passed(tmp_path):
    """The step check reads "Done", or "Look closer" when its classifier tells the two steps apart past chance or the
    paired difference lies beyond three standard errors, with its figures; the use of each part of the input reads
    "Done" for the posterior's one training or for each member of its average; the timing reads "Done" for the prior in
    use and the experiment the Training step names, with one pass's seconds and the training's length; the card test is
    a tool. None ever reads "Passed" or "Failed", a record whose figures cannot be read does not count, and no word of
    the checks' rules says that more recordings or the drive sharpen the answer."""
    from core.artifacts import ArtifactStore
    from tests._fixtures import build_input_use_record, build_step_record, build_timing_record, write_diagnostic
    store = ArtifactStore(tmp_path / "Artifacts")
    rows = _set_rows(store, _set_held(members=3))
    assert [rows[key].line for key in ("step", "input_use", "timing", "card_test")] == [
        f"Not run yet. {check_readings.STEP_RUNS_TEXT}", "Not run yet. Runs on each of the average's 3 trainings.",
        f"Not run yet. {check_readings.TIMING_RUNS_TEXT}",
        "A tool. Trains, checks and infers at a small size on the graphics card."]
    assert _set_rows(store)["input_use"].line == "Not run yet. Runs on the posterior's one training."
    states = set()
    for accuracy, mean, error, state, said in (
            (0.5, -0.05, 0.04, "Done", "The classifier is at chance (0.50, line 0.515); the same cells read −0.05 "
                                       "in log density at half the step, 1.2 errors, within 3."),
            (0.9, -0.05, 0.04, "Look closer", "The classifier is past chance (0.90, line 0.515); the same cells read "
                                              "−0.05 in log density at half the step, 1.2 errors, within 3."),
            (0.5, -0.12, 0.035, "Look closer", "The classifier is at chance (0.50, line 0.515); the same cells read "
                                               "−0.12 in log density at half the step, 3.4 errors, beyond 3."),
            (None, 0.02, None, "Done", f"{check_readings.STEP_UNTRAINED_TEXT}; the same cells read +0.02 in log "
                                       f"density at half the step.")):
        made = build_step_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, accuracy=accuracy, mean=mean,
                                 standard_error=error)
        row = _set_rows(store)["step"]
        assert (row.state, row.record.manifest["id"]) == (state, made), said
        assert row.line.endswith(f". {said}"), row.line
        states.add(row.state)
    build_input_use_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR)
    row = _set_rows(store)["input_use"]
    assert row.state == "Done" and row.line.endswith(
        ". The loss rises most with the part 'spontaneous' replaced by its mean: +0.1200."), row.line
    build_input_use_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, rises={"driven": 0.3, "rest": 0.1},
                           members=("20261208T085000", "20261208T085001", "20261208T085002"))
    row = _set_rows(store, _set_held(members=3))["input_use"]
    assert row.state == "Done" and row.line.endswith(
        ". Read on each of the average's 3 trainings; the loss rises most with 'driven' in training 1 (+0.3000), "
        "'driven' in training 2 (+0.3000), 'driven' in training 3 (+0.3000)."), row.line
    states.add(row.state)
    build_timing_record(store, None, prior=_OTHER_SET_POSTERIOR)
    build_timing_record(store, None, prior=_SET_PRIOR, experiment="largest", pass_s=200.0)
    assert _set_rows(store, _set_held(experiment="development"))["timing"].state == "Not run yet"
    build_timing_record(store, None, prior=_SET_PRIOR, pass_s=74.2, minutes=360.4)
    row = _set_rows(store, _set_held(experiment="development"))["timing"]
    assert row.state == "Done" and row.line.endswith(". One pass 74 s; the training would run about 6 hours."), row.line
    states.add(row.state)
    histories = ({"word": "Card test", "check": {"key": "card_test"}, "outcome": "finished",
                  "started": _at(8, 10, 0).isoformat()},)
    tool = _set_rows(store, histories=histories)["card_test"]
    assert (tool.state, tool.line) == ("A tool", "A tool. Trains, checks and infers at a small size on the graphics "
                                                 f"card. It last finished on {date_text(_at(8, 10, 0).astimezone())}.")
    # a torn record of an informing check does not count, and says so
    write_diagnostic(store, None, diagnostic="sets", variant="step", parents={"posterior": _OTHER_SET_POSTERIOR},
                     results={"mode": "sets"})
    torn = _set_rows(store, _set_held(posterior=_OTHER_SET_POSTERIOR))["step"]
    assert (torn.state, torn.line) == ("Not run yet", f"Not run yet. {check_readings.UNREADABLE_TEXT}")
    for key in ("step", "input_use", "timing"):
        assert check_readings.read_set(key, {"body": {"results": {}}}).counts is False
    with pytest.raises(KeyError):
        check_readings.read_set("pass_rule:bench", {})
    assert states == {"Done", "Look closer"} and states <= set(check_readings.SET_STATES)
    assert not {"Passed", "Failed"} & {row.state for row in _set_rows(store).values() if row.key in ("step",
                                                                                                    "input_use",
                                                                                                    "timing",
                                                                                                    "card_test")}
    for module in (check_catalogue, check_readings, check_lineage):
        said = inspect.getsource(module).lower()
        assert "sharpen" not in said and "more recordings" not in said, module.__name__


def test_the_card_test_runs_in_a_scratch_store_and_leaves_nothing(tmp_path, monkeypatch):
    """The card test of sets of recordings is the command line's, run on the configuration and the experiment in use, in a
    scratch store of its own that is gone when the run ends, finished or failed: nothing it writes reaches the store in
    use. Its result is its stages' seconds. The set path is loaded as the run starts, never as the window's module of
    scratch stores is imported."""
    from core.artifacts import default_store
    from core.gui import check_scratch
    from core.tool import sets
    from tests._fixtures import models_of_your_own, typed_cfg, write_diagnostic
    held = []

    def smoke(cfg, experiment, *, seed, device, store, **more):
        held.append((cfg, seed, device, store.root, {"experiment": experiment, **more}))
        write_diagnostic(store, None, diagnostic="sets", variant="step", parents={"posterior": _SET_POSTERIOR})
        assert store.list("diagnostic"), "the stand-in wrote nothing"
        if seed == 13:
            raise RuntimeError("the card failed")
        return SimpleNamespace(seconds={"prior": 1.5, "train": 2.25, "bad": None}, records=[1], digest="d")

    monkeypatch.setattr(sets, "smoke_sets", smoke)
    before = list(default_store().list("diagnostic"))
    with models_of_your_own():
        cfg = typed_cfg()
        done = check_scratch.set_card_check(cfg, "THE EXPERIMENT", seed=7)
        assert done == check_scratch.CardCheck({"seconds": {"prior": 1.5, "train": 2.25},
                                                "stages_run": ["prior", "train"]})
        (given, seed, device, root, more), = held
        assert (given is cfg, seed, device, more) == (True, 7, "cpu", {"experiment": "THE EXPERIMENT"})
        assert not Path(root).exists(), root
        with pytest.raises(RuntimeError, match="the card failed"):
            check_scratch.set_card_check(cfg, "THE EXPERIMENT", seed=13)
        assert not Path(held[-1][3]).exists()
    assert list(default_store().list("diagnostic")) == before
    code = ("import sys, core.gui.check_scratch; "
            "print(sorted(name for name in sys.modules if name.startswith(('core.tool', 'core.SBI.set_'))))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, timeout=120)
    assert (r.returncode, r.stdout.strip()) == (0, "[]"), r.stdout + r.stderr

# ── the Checks step's page on the new design ──
@contextlib.contextmanager
def _checks_of_a_set_posterior(tmp_path, monkeypatch, *, narrowed=False, members=0, experiment="development"):
    """The Checks step of the inference screen on its own store, the typed model's draft and configuration held, a
    prior made for it and a set posterior trained from it for the experiment ``experiment`` held as a load holds one
    (narrowed in a round with ``narrowed``; the average of ``members`` trainings when it says so), then read: (screen,
    page, cfg, prior, posterior)."""
    from core.artifacts import default_store
    from tests._fixtures import (averaged_record, experiment_trained_for, set_posterior_record,
                                 training_of_the_typed_model)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, _training, cfg, prior):
        store = default_store()
        if narrowed:
            from tests._fixtures import set_region_dict
            shape = {"amortized": False, "region": set_region_dict(level=0.9)}
        else:
            shape = {}
        if members:
            trainings = [set_posterior_record(store, cfg, prior=prior.id, name=f"dev_avg_{at}",
                                              experiment=experiment).id for at in range(1, members + 1)]
            ident = averaged_record(store, cfg, prior=prior.id, members=trainings, experiment=experiment,
                                    name="dev_avg").id
        else:
            ident = set_posterior_record(store, cfg, prior=prior.id, name="dev_long", experiment=experiment, **shape).id
        posterior = SimpleNamespace(kind="posterior", id=ident, name="dev_avg" if members else "dev_long",
                                    manifest=store.get("posterior", ident),
                                    experiment=experiment_trained_for(experiment))
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.validate_panel
        page.read_facts()
        yield screen, page, cfg, prior, posterior


@contextlib.contextmanager
def _checks_of_two_variables(tmp_path, monkeypatch):
    """The Checks step of the inference screen on its own store, as ``_checks_of_a_set_posterior`` hands it, with a
    posterior of the development experiment of two variables, x and p, held: a real one, its networks fresh."""
    from core.artifacts import default_store
    from tests._fixtures import training_of_the_typed_model, two_variable_set_posterior
    with training_of_the_typed_model(tmp_path, monkeypatch, experiment="development-two") as (
            screen, _training, cfg, prior):
        posterior, _experiment = two_variable_set_posterior(default_store(), cfg, prior)
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.validate_panel
        page.read_facts()
        yield screen, page, cfg, prior, posterior


def _the_calls(seen) -> list:
    """Each run asked for, as its stage's name, its arguments and the keywords a check's press hands it, with the key its
    run's description keeps."""
    handed = []
    for fn, args, kwargs in seen:
        own = {key: value for key, value in kwargs.items() if key not in ("spec", "host", "on_result",
                                                                          "provide_fig_sink")}
        handed.append((fn.__name__, args, own, kwargs["spec"].check["key"]))
    return handed


def test_each_row_and_the_all_three_button_dispatch_their_stage(tmp_path, monkeypatch):
    """Each design's button runs the pass rule of the posterior in use at that design, and the foot's button at every
    design, one run; a narrowed posterior's round's button and the foot's both run it with no design named, which is its
    round's. The step check runs at the bench design (a narrowed posterior's at its round's), the use of each part of the
    input on the posterior, each at the form's size; the timing on the prior and the experiment step 1 holds with the
    Training step's settings and a seed; the card test on the configuration in use and that experiment. Every check runs
    on the card, and a press of a check of the posterior remembers it as the posterior last checked."""
    from core import experiments
    from core.gui import remembered, settings as st
    from core.SBI import set_checks, set_pass_rule, set_training
    from tests._fixtures import recording_dispatch
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        seen = recording_dispatch(monkeypatch)
        assert [key for key, block in page.blocks.items() if block.isVisibleTo(page)] == [
            "pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest"]
        for key in ("pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest"):
            assert page.blocks[key].button.isEnabled(), key
            page.blocks[key].button.click()
        assert page.foot.main_button.text().replace("&", "") == check_catalogue.ALL_THREE_WORDS
        page._main_clicked()
        for key in ("step", "input_use", "timing", "card_test"):
            assert page.informing[key].button.isEnabled(), key
            page.informing[key].button.click()
        calls = _the_calls(seen)
        rule = [(name, args, own, key) for name, args, own, key in calls if name == "pass_rule_sets"]
        assert rule == [("pass_rule_sets", (cfg, posterior), {"design": name, "device": "cuda"}, f"pass_rule:{name}")
                        for name in ("spontaneous-pair", "bench", "largest")] + [
            ("pass_rule_sets", (cfg, posterior), {"design": None, "device": "cuda"}, "pass_rule")]
        assert all(fn is set_pass_rule.pass_rule_sets for fn, _args, _kwargs in seen[:4])
        (step_fn, step_args, step_kwargs), (use_fn, use_args, use_kwargs) = seen[4], seen[5]
        assert (step_fn, step_args[:2], _the_calls([seen[4]])[0][2]) == (
            set_checks.step_check_sets, (cfg, posterior), {"observations": 2000, "device": "cuda"})
        bench = step_args[2]
        assert isinstance(bench, experiments.Experiment) and bench.name == "bench"
        assert (use_fn, use_args, _the_calls([seen[5]])[0][2]) == (
            set_checks.input_use_sets, (cfg, posterior), {"rows": 8192, "device": "cuda"})
        timing_fn, timing_args, _kwargs = seen[6]
        timed = _the_calls([seen[6]])[0][2]
        draft = screen.session.draft
        rows = screen.posterior_panel.form.rows
        assert (timing_fn, timing_args[:2], timing_args[2].name) == (set_training.time_sets, (cfg, prior),
                                                                      "development")
        assert {key: timed[key] for key in ("sets", "learned", "device", "wall_s", "pass_rows", "validation_rows",
                                            "max_passes")} == {
            "sets": draft.sets, "learned": draft.learned, "device": "cuda",
            **{key: rows[key].value() for key in ("wall_s", "pass_rows", "validation_rows", "max_passes")}}
        assert isinstance(timed["seed"], int) and 0 <= timed["seed"] < 2 ** 31
        card_fn, card_args, _kwargs = seen[7]
        assert (card_fn.__name__, card_args, sorted(_the_calls([seen[7]])[0][2])) == (
            "set_card_check", (cfg, draft.read_experiment()), ["seed"])
        assert [key for *_rest, key in calls[4:]] == ["step", "input_use", "timing", "card_test"]
        specs = [kwargs["spec"] for _fn, _args, kwargs in seen]
        assert [(spec.word, spec.place, spec.name, spec.check["sizes"]) for spec in specs] == [
            ("Check", ("inference", "checks"), name, sizes) for name, sizes in (
                ("Two spontaneous recordings", {}), ("Your usual set", {}), ("The largest set", {}),
                ("The pass rule", {}), ("Step check", {"observations": 2000}),
                ("Use of each part of the input", {"rows": 8192}), ("Timing of a short fit", {}),
                ("The card test", {}))]
        assert [spec.kinds for spec in specs[:5]] == [("calibration", "diagnostic")] * 4 + [("diagnostic",)]
        assert st.settings().value(remembered.SETS_POSTERIOR_KEY) == posterior.id
    with _checks_of_a_set_posterior(tmp_path / "narrowed", monkeypatch, narrowed=True) as (
            screen, page, cfg, _prior, posterior):
        seen = recording_dispatch(monkeypatch)
        round_design = SimpleNamespace(name="round")
        monkeypatch.setattr(set_pass_rule, "round_design", lambda held: round_design if held is posterior else None)
        shown = [key for key, block in page.blocks.items() if block.isVisibleTo(page)]
        assert shown == ["pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest", "pass_rule:round"]
        assert [page.blocks[key].button.isVisibleTo(page) for key in shown] == [False, False, False, True]
        assert [page.blocks[key].state_line.sentence.plain_text() for key in shown[:3]] == [
            f"Does not apply. {check_lineage.ROUND_ONLY_TEXT}"] * 3
        page.blocks["pass_rule:round"].button.click()
        assert page.foot.main_button.text().replace("&", "") == "Run the pass rule at its round's set"
        page._main_clicked()
        page.informing["step"].button.click()
        calls = _the_calls(seen)
        assert calls[:2] == [("pass_rule_sets", (cfg, posterior), {"design": None, "device": "cuda"},
                              "pass_rule:round")] * 2
        assert calls[2] == ("step_check_sets", (cfg, posterior, round_design), {"observations": 2000, "device": "cuda"},
                            "step")


def test_a_narrowed_posterior_of_several_variables_is_checked_with_its_rounds_variables(tmp_path, monkeypatch):
    """A posterior of x and p narrowed around an observation of x alone is checked at its round's set as one of a single
    variable is: the pass rule and the step check are run with nothing said of the variables, and the design the step
    check and the map are handed keeps, read by the engine, x alone. The report's page offers no design, no threshold
    and no confirming posterior, and calls it a posterior of x alone."""
    from types import SimpleNamespace
    from core.artifacts import default_store
    from core.gui import check_lineage
    from core.gui.step_facts import variables_words
    from core.SBI import set_calibration
    from tests._fixtures import (narrowed_two_variable_posterior, recording_dispatch, training_of_the_typed_model)
    with training_of_the_typed_model(tmp_path, monkeypatch, experiment="development-two") as (
            screen, _training, cfg, prior):
        posterior, _parent = narrowed_two_variable_posterior(default_store(), cfg, prior, variables=("x",))
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.validate_panel
        page.read_facts()
        seen = recording_dispatch(monkeypatch)
        assert page.blocks["pass_rule:round"].button.isVisibleTo(page)
        page.blocks["pass_rule:round"].button.click()
        page.informing["step"].button.click()
        page.open_check("report")
        held = page.report_page
        assert [key for key, row in held.report_form.rows.items() if row.is_shown()] == []
        held.map_button.click()
        rule, stepped, mapped = _the_calls(seen)
        assert rule == ("pass_rule_sets", (cfg, posterior), {"design": None, "device": "cuda"}, "pass_rule:round")
        assert (stepped[0], stepped[2]) == ("step_check_sets", {"observations": 2000, "device": "cuda"})
        assert mapped[0] == "map_sets" and "variables" not in mapped[2]
        for _name, (_cfg, _posterior, design), _handed, _key in (stepped, mapped):
            assert set_calibration.design_of(cfg, posterior, design).kept.tolist() == [[True, False]]
        made, said = SimpleNamespace(folder="kept", manifest={"body": {"results": {}}}), []
        monkeypatch.setattr(check_lineage, "told_of_posterior", lambda *_asked: check_lineage.ToldRecords(made, None))
        monkeypatch.setattr(check_lineage, "made_on", lambda _record: "24 December")
        monkeypatch.setattr(check_lineage, "cells_since", lambda *_asked: {})
        for shown in ("show_report", "show_map"):
            monkeypatch.setattr(held.view, shown, lambda _results, *, made_from, **_rest: said.append(made_from))
        page._show_told()
        assert said == [f"The {what} of '{posterior.name}', a posterior of {variables_words(('x',))}, made on 24 December."
                        for what in ("report", "map")]


def test_the_timing_is_of_the_experiments_frames(tmp_path, monkeypatch):
    """The timing of a short fit is handed the configuration at the frame interval of the experiment it trains on, as
    its file stands at the press, when step 2 made its configuration for another; the one in use stays as it is."""
    import dataclasses
    from core.SBI import set_training
    from tests._fixtures import recording_dispatch
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, _prior, _posterior):
        seen = recording_dispatch(monkeypatch)
        slower = dataclasses.replace(screen.session.draft.read_experiment(), frame_interval=0.01)
        monkeypatch.setattr(type(screen.session.draft), "read_experiment", lambda draft: slower)
        page.informing["timing"].button.click()
        ((timed, args, _kwargs),) = seen
        assert timed is set_training.time_sets and args[2] is slower
        assert args[0].frame_interval == 0.01 and (args[0].dt_exp, args[0].model) == (10.0, cfg.model)
        assert screen.session.cfg is cfg and cfg.frame_interval == 0.001


def test_the_training_and_the_timing_hand_the_drafts_sets(tmp_path, monkeypatch):
    """With the experiment of two variables chosen and applied on step 1, its statistic sets as they open, the averaged
    training of step 3 and the timing of a short fit on the Checks step are both handed the generic and the between
    set; with the experiment of one variable, the generic set alone."""
    from core.SBI import set_average, set_training
    from tests._dialogs import choose
    from tests._fixtures import install_config, recording_dispatch, training_of_the_typed_model
    from tests._window_helpers import _apply, _pick
    both = (("generic", None), ("between", None))
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, training, cfg, prior):
        seen = recording_dispatch(monkeypatch)
        step_one = screen.config_panel
        choose(monkeypatch, words="Apply and start a new session")
        for name, sets in (("development-two", both), ("development", (("generic", None),))):
            step_one.read_facts()
            _pick(step_one.experiment_choice, name)
            _apply(step_one)
            install_config(screen, cfg)
            screen.session.inf_prior = prior
            screen.refresh_gates()
            training.read_facts()
            training.main_pressed()
            screen.validate_panel.read_facts()
            screen.validate_panel.informing["timing"].button.click()
            trained, timed = seen
            assert (trained[0], timed[0]) == (set_average.train_averaged_sets, set_training.time_sets)
            for _fn, args, kwargs in (trained, timed):
                assert args[0] is cfg and args[1] is prior and args[2].name == name
                assert (kwargs["sets"], kwargs["learned"]) == (sets, True), name
            seen.clear()


def _read_designs_seen(monkeypatch) -> list:
    """Every design read from now on as the checks read one, as the design asked for and the experiment read."""
    from core.SBI import set_pass_rule
    real, seen = set_pass_rule.read_design, []

    def read(cfg, posterior, name, **given):
        experiment = real(cfg, posterior, name, **given)
        seen.append((name, experiment.name))
        return experiment

    monkeypatch.setattr(set_pass_rule, "read_design", read)
    return seen


@pytest.mark.parametrize("held, ending", [(_checks_of_a_set_posterior, ""), (_checks_of_two_variables, "-two")],
                         ids=["one variable", "two variables"])
def test_the_checks_read_a_two_variable_posteriors_twin(held, ending, tmp_path, monkeypatch):
    """Each design the Checks step and the Inference step read for the posterior in use is read as the pass rule reads
    it: for a posterior of two variables its twin of two, for one of one variable the design's own file. The designs'
    sentences, the folder's other experiments, which the report's page offers and is told current by, the step check's
    design, the designs a simulated cell may be made at and the one it is made at."""
    from core import config, experiments
    from core.SBI import set_checks, set_inference
    from tests._fixtures import TYPED_MODEL, recording_dispatch
    folder = config.experiments_folder(TYPED_MODEL)
    files = {name: experiments.read_experiment(folder / f"{name}{ending}.json")
             for name in ("spontaneous-pair", "bench", "largest")}
    every = [(name, f"{name}{ending}") for name in files]
    with held(tmp_path, monkeypatch) as (screen, page, cfg, _prior, posterior):
        read, seen = _read_designs_seen(monkeypatch), recording_dispatch(monkeypatch)
        page.read_facts()
        others = read[len(every):]
        assert read[:len(every)] == every and "development" in dict(others)
        assert others == [(name, f"{name.removesuffix('-two')}{ending}") for name in dict(others)]
        assert {name: page.blocks[f"pass_rule:{name}"].about.plain_text() for name in files} == {
            name: one.about for name, one in files.items()}
        read.clear()
        page.informing["step"].button.click()
        assert read == [("bench", f"bench{ending}")]
        (fn, args, _kwargs), = seen
        assert fn is set_checks.step_check_sets and args[0] is cfg and args[1] is posterior
        assert args[2] == files["bench"]
        seen.clear()
        infer = screen.infer_panel
        infer.modes.set_value("cell")
        infer.cell_picker.restore_key("master_spont_tier1.txt")
        infer.read_facts()
        read.clear()
        infer.read_facts()
        assert read == every
        assert infer.design_said.plain_text().startswith(files["bench"].about)
        read.clear()
        infer.main_pressed()
        assert read == [("bench", f"bench{ending}")]
        (fn, args, _kwargs), = seen
        assert fn is set_inference.infer_cell_sets and args[0] is cfg and args[1] is posterior
        assert args[2] == files["bench"]


def _said_of_the_design(page) -> list:
    """What "Before you start" of ``page`` says is wrong with a design, each sentence whole."""
    said = [row.sentence.plain_text() for row in page.foot.facts.rows() if row.kind == "err"]
    return [words for words in said if "The design '" in words or "Your usual set cannot be read" in words]


def test_a_design_no_file_gives_is_made_from_the_posteriors_experiment(tmp_path, monkeypatch):
    """A posterior of two variables, and a model's folder of experiments that holds no file of the three designs, or the
    bench design's of one variable alone, or one that holds no experiment: nothing is refused. Each block says what the
    design made from the posterior's own experiment is, and the step check and a simulated cell are handed the bench
    design so made, never the file of one variable."""
    import shutil
    from core import config
    from core.SBI import check_sets, set_checks, set_inference
    from tests._fixtures import TYPED_MODEL, recording_dispatch
    one_variable = config.experiments_folder(TYPED_MODEL) / "bench.json"
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, posterior):
        folder = tmp_path / TYPED_MODEL / "experiments"     # an experiment is read from its own model's folder alone
        folder.mkdir(parents=True)
        monkeypatch.setattr(config, "experiments_folder", lambda _model: folder)
        made = {name: check_sets.made(name, posterior.experiment) for name in check_sets.NAMES}
        seen, infer = recording_dispatch(monkeypatch), screen.infer_panel
        for held in ("nothing", "one variable", "no experiment"):
            if held == "one variable":
                shutil.copyfile(one_variable, folder / "bench.json")
            elif held == "no experiment":
                (folder / "bench.json").write_text("{ not an experiment", encoding="utf-8")
            page.read_facts()
            assert {name: page.blocks[f"pass_rule:{name}"].about.plain_text() for name in made} == {
                name: one.about for name, one in made.items()}, held
            page.informing["step"].button.click()
            infer.modes.set_value("cell")
            infer.cell_picker.restore_key("master_spont_tier1.txt")
            infer.read_facts()
            assert _said_of_the_design(infer) == [], held
            infer.main_pressed()
            (step, step_args, _), (cell, cell_args, _) = seen
            assert (step, cell) == (set_checks.step_check_sets, set_inference.infer_cell_sets), held
            assert step_args[2] == cell_args[2] == made["bench"], held
            seen.clear()


def test_a_design_of_an_earlier_ones_recordings_says_so_and_a_posterior_never_driven_says_what_it_was_not_checked_on(
        tmp_path, monkeypatch):
    """A posterior trained for two spontaneous recordings, over ranges that draw no drive: the block of its own
    experiment's design says that its recordings are the pair's, so that they are checked once, and its result page that
    it was not checked again; the headline over the designs says that the posterior was never checked on driven
    recordings. A posterior whose ranges draw a drive says none of it."""
    from core.artifacts import default_store
    from core.SBI import check_sets
    from tests._fixtures import design_read, write_diagnostic
    from tests.test_check_sets import _quiet

    def entry(name, same_as):
        return {**design_read(name, _quiet()), "same_as": same_as, "calibration": "", "predictive": "",
                "coverage_holds": True, "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953,
                                                           "line": 0.92},
                "floor": {"spread": 0.6, "temperature": 0.97, "judged": True, "bar": 0.69, "holds": True},
                "flagged": 0, "predictive_read": 100, "predictive_passes": True, "passes": True}

    same = "The same recordings as 'Two spontaneous recordings', so the pass rule checks them once."
    again = ("Its recordings are those of 'Two spontaneous recordings', so it was not checked again: what follows was "
             "read there.")
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        assert check_lineage.NEVER_DRIVEN_TEXT not in page.headline_sentence.plain_text()
        assert not any("same recordings" in block.about.plain_text() for block in page.blocks.values())
        experiment = _quiet()
        posterior.experiment, posterior.family = experiment, experiment.family
        write_diagnostic(default_store(), cfg, diagnostic="sets", variant="pass rule",
                         parents={"posterior": posterior.id, "prior": prior.id},
                         results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1, "passes": True,
                                  "designs": [entry("spontaneous-pair", None), entry("bench", "spontaneous-pair"),
                                              entry("largest", None)]})
        page.read_facts()
        assert page.headline.text() == "The pass rule: passed at 3 of 3 sets"
        assert page.headline_sentence.plain_text().endswith(
            "It was trained on spontaneous recordings alone, so it was never checked on driven ones.")
        made = {name: check_sets.made(name, experiment).about for name in check_sets.NAMES}
        assert {name: page.blocks[f"pass_rule:{name}"].about.plain_text() for name in made} == {
            **made, "bench": f"{made['bench']} {same}"}
        for name in made:
            page.blocks[f"pass_rule:{name}"].name_link.click()
            lead = page.design_page.lead.plain_text()
            assert lead.startswith(made[name]) and lead.endswith(again) is (name == "bench") and same not in lead, name
            page.back.click()


def test_a_posterior_trained_on_a_drive_no_set_holds_says_which(tmp_path, monkeypatch):
    """A posterior trained on drives on F and on G, one at most in a set, so that every set it is checked on drives F
    alone: the headline over the designs says that it was never checked on recordings driven on G, whether the rule was
    read or not, after what it says of the designs. One whose sets reach both drives says nothing of it, nor does one
    narrowed in a round, which reads recordings of its round's design alone."""
    from tests.test_check_sets import _one_drive_a_set
    said = "It was never checked on recordings driven on G, which it was trained on."
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, posterior):
        page.read_facts()
        assert "never checked" not in page.headline_sentence.plain_text()
        alone = _one_drive_a_set()
        for most, last in ((1, True), (2, False)):
            experiment = replace(alone, family=replace(alone.family, conditions=(0, most)))
            posterior.experiment, posterior.family = experiment, experiment.family
            page.read_facts()
            line = page.headline_sentence.plain_text()
            assert line.endswith(f"sets are still to pass. {said}") is last, line
            assert ("never checked" in line) is last, line
        posterior.experiment, posterior.family = alone, alone.family
        monkeypatch.setattr(set_readings, "is_narrowed", lambda _manifest: True)
        assert screen.set_in_use().never_driven == ()


#: When the readings below were made, as the window says it.
_DAY = "8 Oct 2026, 12:00"


def _read_everywhere(screen, page, posterior) -> dict:
    """What every place that counts the designs passed says of the posterior in use, each read now: the Checks step's
    headline and its designs' lines, the chain of steps' count, Home's facts, and the saved posteriors' column with the
    sentence of the one selected."""
    page.read_facts()
    summary = screen.checks_summary()
    lines = {name: page.blocks[f"pass_rule:{name}"].state_line.sentence.plain_text()
             for name in check_catalogue.DESIGNS}
    saved = screen.posterior_panel
    saved.show_view("load")
    saved.read_facts()
    at = [one.id for one in saved._saved].index(posterior.id)
    saved.saved_table.select_row(at)
    saved.read_facts()
    column = saved.saved_table.view.model().item(at, 4).text()
    said = [row.sentence.plain_text() for row in saved.foot.facts.rows() if "pass rule" in row.sentence.plain_text()]
    step = next(state for state in screen.step_states() if state.key == "checks")
    return {"headline": page.headline.text(), "lines": lines, "count": summary.count_words, "passed": summary.passed,
            "step": step, "column": column, "said": said}


def test_a_pass_counts_only_at_the_recordings_a_design_holds_now(tmp_path, monkeypatch):
    """A verdict is of the recordings it was read at. A posterior trained for an experiment of longer recordings, with a
    record of an earlier build, which read every posterior at the model's own files and kept no text of them: the two
    designs whose recordings are its sets' still count; the largest, now 32 recordings of 60 s, was read at 32 of 10 s,
    so it is not run yet, its row says when and at what it was read, and nowhere is it counted: not in the headline, the
    chain of steps, Home, the saved posteriors' column or the sentence of the one selected. The same record of a
    posterior trained for the experiment those files were written for counts at all three, as it always did."""
    from core.artifacts import default_store
    from tests._fixtures import build_pass_rule_record
    for experiment, passed in (("acceptance", 2), ("development", 3)):
        with _checks_of_a_set_posterior(tmp_path / experiment, monkeypatch, experiment=experiment) as (
                screen, page, cfg, prior, posterior):
            build_pass_rule_record(default_store(), cfg, posterior=posterior.id, prior=prior.id, text=False,
                                   designs=dict.fromkeys(check_catalogue.DESIGNS, True), created=_at(8, 12, 0))
            said = _read_everywhere(screen, page, posterior)
            assert said["headline"] == f"The pass rule: passed at {passed} of 3 sets"
            assert (said["passed"], said["count"], said["column"]) == (
                passed, f"{passed} of 3 sets passed", f"Passed at {passed} of 3 sets")
            assert said["lines"]["spontaneous-pair"] == said["lines"]["bench"] == f"Passed, {_DAY}."
            block = page.blocks["pass_rule:largest"]
            if experiment == "development":
                assert said["lines"]["largest"] == f"Passed, {_DAY}."
                assert said["said"] == [f"Information. It passed the pass rule at all 3 sets, read last on {_DAY}."]
                continue
            assert said["lines"]["largest"] == (
                f"Not run yet. A reading of {_DAY} was made at other recordings than this set holds now: 32 recordings "
                "of 10 s, 8 spontaneous and 24 driven.")
            assert "32 recordings of 60 s" in block.about.plain_text()
            assert not block.decided and block.button.text() == "Run at this set"
            assert said["said"][0].startswith("Information. It passed the pass rule at 2 of 3 sets"), said["said"]


def _averaged_by_the_engine(store, cfg, prior):
    """An average of three trainings, each and the average written by the set path's own code: its trainings and it."""
    from core.SBI import set_average
    from tests._fixtures import one_variable_set_posterior
    trainings = [one_variable_set_posterior(store, cfg, prior, name=f"avg_{seed}", seed=seed) for seed in (1, 2, 3)]
    return trainings, set_average.average_sets(cfg, [one.id for one in trainings], name="avg", store=store)


def test_a_saved_average_counts_the_designs_it_passed_as_the_checks_step_does(tmp_path, monkeypatch):
    """An average of trainings keeps no experiment of its own beside its record, which holds copies of the model's file,
    the bounds and the units alone: the experiment stands with the trainings it averages. Its verdicts are counted all the
    same, in the saved posteriors' column and in the sentence of the one selected, as on the Checks step: here an average
    the set path itself made, passed at all three designs. One whose first training is gone says that the experiment it
    was trained for could not be read, and so does a training whose own file of it cannot be read; neither blames the
    record of the check."""
    import shutil
    from core.artifacts import default_store
    from tests._fixtures import averaged_record, build_pass_rule_record, training_of_the_typed_model
    unread = ("Its experiment could not be read",
              ["Information. The experiment it was trained for could not be read, so what the pass rule read of it "
               "cannot be compared with its sets, and none of them counts as passed."])
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, _training, cfg, prior):
        store, page = default_store(), screen.validate_panel
        trainings, average = _averaged_by_the_engine(store, cfg, prior)
        stand_in = averaged_record(store, cfg, prior=prior.id, members=[one.id for one in trainings], name="stand_in")
        held = [{file.name for file in store.path("posterior", one.id).iterdir()} - {"log.txt"}
                for one in (average, stand_in)]
        assert held == [{"manifest.json", "HAIRBUNDLEGATINGSPRING3D.json", "master.txt", "units.txt"}] * 2, held
        for posterior in (average, trainings[1]):
            build_pass_rule_record(store, cfg, posterior=posterior.id, prior=prior.id,
                                   designs=dict.fromkeys(check_catalogue.DESIGNS, True), created=_at(8, 12, 0))
            screen.session.posterior = posterior
            screen.refresh_gates()
            said = _read_everywhere(screen, page, posterior)
            assert said["headline"] == "The pass rule: passed at 3 of 3 sets", posterior.name
            assert said["column"] == "Passed at 3 of 3 sets", posterior.name
            assert said["said"] == [f"Information. It passed the pass rule at all 3 sets, read last on {_DAY}."]
        (store.path("posterior", trainings[1].id) / "experiment.json").write_text("{ torn", encoding="utf-8")
        said = _read_everywhere(screen, page, trainings[1])
        assert (said["column"], said["said"]) == unread
        assert _read_everywhere(screen, page, average)["column"] == "Passed at 3 of 3 sets", "the first is whole"
        shutil.rmtree(store.path("posterior", trainings[0].id))
        said = _read_everywhere(screen, page, average)
        assert (said["column"], said["said"]) == unread


def test_two_equal_designs_follow_the_newest_reading_of_their_recordings(tmp_path, monkeypatch):
    """A posterior never driven, whose own recordings are the pair's: the rule passed whole; the pair run again alone
    fails, and the design of its own recordings fails with it, its row and its page saying where it was read; run again
    alone, and passed, that design passes the pair with it. The earlier reading that came out otherwise is said of both.
    A reading at a reduced size of either decides neither."""
    from core.artifacts import default_store
    from tests._fixtures import build_pass_rule_record
    from tests.test_check_sets import _quiet
    pair, bench, largest = check_catalogue.DESIGNS
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        experiment = _quiet()
        posterior.experiment, posterior.family = experiment, experiment.family

        def run(designs, day, **how):
            build_pass_rule_record(default_store(), cfg, posterior=posterior.id, prior=prior.id, designs=designs,
                                   trained_for=experiment, created=_at(day, 12, 0), **how)
            page.read_facts()
            return {name: page.blocks[f"pass_rule:{name}"].state_line.sentence.plain_text() for name in (pair, bench)}

        assert run(dict.fromkeys(check_catalogue.DESIGNS, True), 8) == {pair: f"Passed, {_DAY}.",
                                                                       bench: f"Passed, {_DAY}."}
        assert page.headline.text() == "The pass rule: passed at 3 of 3 sets"
        assert run({pair: False}, 9) == {
            pair: "Failed, 9 Oct 2026, 12:00. An earlier run passed (8 Oct 2026, 12:00).",
            bench: "Failed, 9 Oct 2026, 12:00. Read at 'Two spontaneous recordings', whose recordings are the same. An "
                   "earlier run passed (8 Oct 2026, 12:00)."}
        assert page.headline.text() == "The pass rule: passed at 1 of 3 sets"
        assert (screen.checks_summary().passed, screen.checks_summary().failed) == (1, True)
        page.blocks[f"pass_rule:{bench}"].name_link.click()
        assert page.design_page.title.text().endswith(": Failed")
        assert page.design_page.lead.plain_text().endswith(
            "Its recordings are those of 'Two spontaneous recordings', so it was not checked again: what follows was "
            "read there.")
        page.back.click()
        assert run({bench: True}, 10, full_size=False) == {
            pair: "Failed, 9 Oct 2026, 12:00. An earlier run passed (8 Oct 2026, 12:00).",
            bench: "Failed, 9 Oct 2026, 12:00. Read at 'Two spontaneous recordings', whose recordings are the same. An "
                   "earlier run passed (8 Oct 2026, 12:00)."}
        after = run({bench: True}, 11)
        assert after[bench] == "Passed, 11 Oct 2026, 12:00. An earlier run failed (9 Oct 2026, 12:00)."
        assert after[pair] == ("Passed, 11 Oct 2026, 12:00. Read at 'Your usual set', whose recordings are the same. "
                               "An earlier run failed (9 Oct 2026, 12:00).")
        assert page.headline.text() == "The pass rule: passed at 3 of 3 sets"


def test_a_reading_that_cannot_be_compared_is_not_counted(tmp_path, monkeypatch):
    """A record of an earlier build that names a design by a digest that is neither today's set's nor any file's of the
    model's folder, as after its file was changed: which recordings it was read at cannot be told, so the design is not
    run yet and its row says why; the saved posteriors' column and the sentence of the one selected say so too, and not
    that the rule was never read of it."""
    from core.artifacts import default_store
    from tests import _fixtures
    real = _fixtures.design_read
    monkeypatch.setattr(_fixtures, "design_read", lambda name, *_given, **_how: {**real(name, text=False),
                                                                                "sha256": "a" * 64})
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        _fixtures.build_pass_rule_record(default_store(), cfg, posterior=posterior.id, prior=prior.id,
                                         designs=dict.fromkeys(check_catalogue.DESIGNS, True), created=_at(8, 12, 0))
        said = _read_everywhere(screen, page, posterior)
        assert set(said["lines"].values()) == {
            f"Not run yet. A reading of {_DAY} does not count: its record does not tell which recordings it was read "
            "at, so it cannot be compared with this set."}
        assert (said["headline"], said["passed"]) == ("The pass rule: passed at 0 of 3 sets", 0)
        assert said["column"] == "Read at recordings not known"
        assert said["said"] == ["Information. The pass rule was read of it at recordings its records do not tell, so "
                                "none of its sets counts as passed."]


def test_with_no_posterior_in_use_the_designs_are_those_of_the_experiment_in_step_1(tmp_path, monkeypatch):
    """With no posterior in use the Checks step and a simulated cell on the Inference step say the three sets of the
    experiment step 1 holds, the ones a posterior trained now would be checked on: the files written for its ranges,
    else the sets made from it; none while no experiment is chosen, and none for one whose file cannot be read, which
    the Inference step says."""
    from core import config, experiments
    from core.SBI import check_sets
    from tests._fixtures import TYPED_MODEL
    suites = config.experiments_folder(TYPED_MODEL)
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, _posterior):
        folder = tmp_path / TYPED_MODEL / "experiments"
        folder.mkdir(parents=True)
        for name in ("development", *check_sets.NAMES):
            (folder / f"{name}.json").write_text((suites / f"{name}.json").read_text(encoding="utf-8"),
                                                 encoding="utf-8")
        development = experiments.read_experiment(folder / "development.json")
        fewer = replace(development, family=replace(development.family, spontaneous=(1, 3)))
        (folder / "fewer.json").write_text(experiments.experiment_text(fewer), encoding="utf-8")
        (folder / "broken.json").write_text("{ not an experiment", encoding="utf-8")
        monkeypatch.setattr(config, "experiments_folder", lambda _model: folder)
        screen.session.posterior = None
        infer = screen.infer_panel
        infer.modes.set_value("cell")
        files = {name: experiments.read_experiment(folder / f"{name}.json").about for name in check_sets.NAMES}
        made = {name: check_sets.made(name, fewer).about for name in check_sets.NAMES}
        assert files != made
        for held, said in (("development", files), ("fewer", made), ("", {}), ("broken", {})):
            screen.session.draft = replace(screen.session.draft, experiment=held)
            assert page._abouts_in_use() == {}, held        # what was read was another experiment's
            page.read_facts()
            infer.read_facts()
            assert {name: page.blocks[f"pass_rule:{name}"].about.plain_text() for name in check_sets.NAMES} == {
                name: said.get(name, "") for name in check_sets.NAMES}, held
            assert infer.design_said.plain_text().startswith(said.get("bench", "Also ")), held
            assert (len(_said_of_the_design(infer)) == 1) is (held == "broken"), held


def _refusing_designs(monkeypatch, refusal) -> None:
    """Every design refused from now on with ``refusal``, as the checks read one."""
    from core.SBI import set_pass_rule

    def refuse(_cfg, _posterior, _name, **_given):
        raise refusal

    monkeypatch.setattr(set_pass_rule, "read_design", refuse)


def test_a_refused_design_is_refused_under_the_design(tmp_path, monkeypatch):
    """A design the pass rule refuses in words that name it: the step check pressed is refused under the design in those
    words, with where to correct it, and so is a simulated cell on the Inference step, under its design's row. Both
    pages say the words alone, and neither says that the file cannot be read. Nothing starts, and the page says nothing
    of the designs it cannot read."""
    from core.refusals import Refusal
    from tests._dialogs import asked, forget_asked
    from tests._fixtures import recording_dispatch
    from tests._window_helpers import _line
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, _posterior):
        words = "The design 'bench' is read from the experiment whose observed variables are the posterior's (x, p)."
        _refusing_designs(monkeypatch, Refusal(words, field="design"))
        seen = recording_dispatch(monkeypatch)
        page.read_facts()
        assert [page.blocks[f"pass_rule:{name}"].about.plain_text() for name in ("spontaneous-pair", "bench", "largest")
                ] == ["", "", ""]
        forget_asked()
        page.informing["step"].button.click()
        told = asked()
        assert (told.title, told.sentence) == ("Check your inputs", words)
        fix = "Correct the set's file in the model's folder of experiments."
        first = page.foot.facts.rows()[0]
        assert (first.kind, first.sentence.plain_text()) == ("err", f"Error. {words} {fix}")
        infer = screen.infer_panel
        infer.modes.set_value("cell")
        infer.cell_picker.restore_key("master_spont_tier1.txt")
        infer.read_facts()
        assert _said_of_the_design(infer) == [f"Error. {words}"]
        assert not infer.foot.main_button.isEnabled()
        infer.main_pressed()
        assert asked().sentence == words and _line(infer, "design") == ("err", words)
        assert seen == []


def test_a_design_refused_in_words_that_name_none_is_said_to_be_unreadable(tmp_path, monkeypatch):
    """A design refused in a file reader's own words, which name no design, or in words of its ranges: the step check's
    press says that sentence, and the Inference step says that the design cannot be read, and then that sentence."""
    from core import experiments
    from core.refusals import Refusal
    from tests._dialogs import asked, forget_asked
    from tests._fixtures import recording_dispatch
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, _posterior):
        seen = recording_dispatch(monkeypatch)
        infer = screen.infer_panel
        for refusal in (experiments.ExperimentRefusal("This experiment cannot be used: it is not JSON.", ()),
                        Refusal("The ranges hold no set of recordings.", field="design")):
            _refusing_designs(monkeypatch, refusal)
            words = str(refusal)
            page.read_facts()
            forget_asked()
            page.informing["step"].button.click()
            assert asked().sentence == words
            infer.modes.set_value("cell")
            infer.cell_picker.restore_key("master_spont_tier1.txt")
            infer.read_facts()
            assert _said_of_the_design(infer) == [f"Error. Your usual set cannot be read: {words}"]
        assert seen == []


def test_a_press_with_no_set_posterior_runs_nothing_and_says_why(tmp_path, monkeypatch):
    """With no posterior in use, or one not trained on sets of recordings, the foot's button is greyed with the reason,
    every check of the posterior is greyed, and a press starts nothing; the timing and the card test, which read no
    posterior, stay pressable. A size of the form that breaks its rule is said under its field and refuses its own
    check's press under its own key, and the pass rule's button is not greyed for it."""
    from core.refusals import Refusal
    from tests._fixtures import recording_dispatch
    from core.gui import fields as gui_fields
    from core.SBI import set_checks
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, posterior):
        seen = recording_dispatch(monkeypatch)
        refused = []
        monkeypatch.setattr(type(page), "_refusal", lambda self, error: refused.append(error))
        for key, typed, line, check in (
                ("observations", "3", "Observations at each step must be at least 4.", "step"),
                ("observations", "", "Observations at each step is blank.", "step"),
                ("rows", "1", "Held-out rows must be at least 2.", "input_use")):
            row = page.form.rows[key]
            row.widget.setText(typed)
            page.redraw()
            assert (row.line.kind, row.line.words) == ("err", line), (key, typed)
            assert page.foot.main_button.isEnabled(), "a size of another check greyed the pass rule"
            refused.clear()
            page.informing[check].button.click()
            assert seen == [] and [(type(one), one.field) for one in refused] == [(Refusal, key)], (key, typed)
            if typed:
                with pytest.raises(Refusal) as stage:
                    set_checks._at_least(key, int(typed), *{"observations": (4, 2000), "rows": (2, 8192)}[key])
                assert refused[0].message == stage.value.message, "the press did not refuse as the stage does"
            else:
                assert refused[0].message == line
            assert gui_fields.fix_sentence(key) == f"Set it in the '{gui_fields.label(key)}' box in step 4, Checks."
            row.set_value(row.usual())
        page.redraw()
        assert [row.line.kind for row in page.form.rows.values()] == ["", ""]
        screen.session.posterior = None
        screen.refresh_gates()
        page.redraw()
        assert not page.foot.main_button.isEnabled()
        assert any(check_lineage.RULE_NEEDS_POSTERIOR_TEXT in row.sentence.plain_text()
                   for row in page.foot.facts.rows())
        assert [block.button.isEnabled() for block in page.blocks.values()] == [False] * 4
        assert [page.informing[key].button.isEnabled() for key in ("step", "input_use", "timing", "card_test")] == [
            False, False, True, True]
        page.main_pressed()
        assert seen == []
        screen.session.posterior = SimpleNamespace(kind="posterior", id="20261003T031200", name="todays",
                                                   manifest=SimpleNamespace(body={"amortized": True}, parents={},
                                                                            created="2026-10-03T03:12:00+00:00"))
        screen.refresh_gates()
        page.redraw()
        assert not page.foot.main_button.isEnabled()
        from core.gui.panels.inference.validate_tab import NOT_ON_SETS_POSTERIOR_TEXT
        assert any(NOT_ON_SETS_POSTERIOR_TEXT in row.sentence.plain_text() for row in page.foot.facts.rows())
        page.main_pressed()
        page.informing["input_use"].button.click()
        assert seen == []


def test_the_result_page_reports_the_references_and_says_the_check_is_not_sharp(tmp_path, monkeypatch):
    """A design's name opens its result page in the page's place, once a full-size record decides it: its state in the
    heading, its experiment's sentence and when it was read for the posterior in use; the calibration's coverage of each
    parameter at its four levels against its line, with its narrowing; the floor, reported at any design but two
    spontaneous recordings; and the predictive check's flagged count against what passes, its references reported and
    never judged, the sentence that the check is not sharp, and the figures of its first and its most flagged cell.
    "All checks" goes back. A design no record decides opens nothing. The three records are made in one second, as the
    rule makes them, so the rule's own record carries the calibration's id: each is found by its kind too."""
    from core.artifacts import default_store
    from tests._fixtures import (build_set_calibration_record, build_set_predictive_record, design_read,
                                 write_diagnostic)
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        store = default_store()
        made = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)
        calibration = build_set_calibration_record(store, cfg, posterior=posterior.id, prior=prior.id, created=made)
        predictive = build_set_predictive_record(store, cfg, posterior=posterior.id, prior=prior.id, flagged=0,
                                                 read=100, created=made)
        entry = {**design_read("bench"), "calibration": calibration, "predictive": predictive,
                 "coverage_holds": True,
                 "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953, "line": 0.92},
                 "floor": {"spread": 0.645, "temperature": 0.97, "judged": False, "bar": 0.69, "holds": None},
                 "flagged": 0, "predictive_read": 100, "predictive_passes": True, "passes": True}
        rule = write_diagnostic(store, cfg, diagnostic="sets", variant="pass rule",
                                parents={"posterior": posterior.id, "prior": prior.id, "calibration_bench": calibration,
                                         "predictive_bench": predictive},
                                results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1,
                                         "designs": [entry], "passes": True}, created=made)
        assert rule == calibration and predictive == f"{calibration}-2", (rule, calibration, predictive)
        page.read_facts()
        bench, largest = page.blocks["pass_rule:bench"], page.blocks["pass_rule:largest"]
        assert bench.name_link.isVisibleTo(page) and not largest.name_link.isVisibleTo(page)
        assert bench.about.plain_text().startswith("A design of the development family, the typical bench design")
        bench.name_link.click()
        assert page.open_key == "pass_rule:bench"
        assert page.design_page.isVisibleTo(page) and not page.overview.isVisibleTo(page)
        assert page.back.isVisibleTo(page) and page.back.text() == "All checks"
        said = page.design_page.words()
        assert said[0] == "Your usual set: Passed"
        assert said[1].startswith(bench.about.plain_text()) and "Read for dev_long on " in said[1]
        assert "Calibration: Passed. The least coverage at 0.95 is 0.953, against its line of 0.920." in said
        assert ["Parameter", "Coverage at 0.5", "at 0.8", "at 0.9", "at 0.95", "Narrowing"] == [
            words for words in said if words in ("Parameter", "Coverage at 0.5", "at 0.8", "at 0.9", "at 0.95",
                                                  "Narrowing")]
        table = page.design_page.calibration.table_words()
        assert table.rows[0] == ("k_gs", "0.503 (0.470)", "0.803 (0.770)", "0.903 (0.870)", "0.953 (0.920)", "0.60")
        assert [row[0] for row in table.rows] == ["k_gs", "x_c", "temp"]
        assert ("The floor: Reported. Narrowing averaged over the 2 parameters but temp: 0.645. It is judged at two "
                "spontaneous recordings; here it is reported, not judged.") in said
        assert "Predictive check: Passed. 0 of 100 simulated cells flagged (at most 4 pass)." in said
        references = page.design_page.predictive.table_words()
        assert (references.columns, references.rows) == (
            ("Reference, reported, not judged", "Flagged"),
            (("White noise", "0 of 100"), ("A pure tone", "3 of 100"), ("Cells outside the box", "0 of 100")))
        facts = page.design_page.predictive.sentences()
        assert [(fact.kind, fact.sentence) for fact in facts] == [
            ("info", "Its references are reported, not judged."),
            ("warn", "This check is not sharp. In development it never flagged white noise or cells outside the box, "
                     "and a pure tone only sometimes.")]
        captions = [caption.text() for caption, _picture in page.design_page.predictive.pictures]
        assert captions == [f"{cell}: its {kind}. The draws' 5 to 95 % band against the observed."
                            for cell in ("The first cell", "The most flagged cell")
                            for kind in ("spectrum", "amplitude", "increments")]
        assert not any("sharpen" in words.lower() or "more recordings" in words.lower() for words in said)
        page.back.click()
        assert page.open_key is None and page.overview.isVisibleTo(page) and not page.design_page.isVisibleTo(page)
        assert not page.blocks["pass_rule:largest"].name_link.isVisibleTo(page)


def _subset_entry(variables, *, passes, coverage, spread, flagged=0, judged=False, records=("", "")) -> dict:
    """What a pass rule's record holds of a design with the subset ``variables``: its least coverage against its line
    of 0.92, its floor, judged against 0.69 with ``judged``, and its predictive check, of 100 cells read."""
    from tests._fixtures import design_read
    return {**design_read("bench"), "calibration": records[0], "predictive": records[1],
            "coverage_holds": coverage >= 0.92,
            "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": coverage, "line": 0.92},
            "floor": {"spread": spread, "temperature": 0.97, "judged": judged, "bar": 0.69,
                      "holds": spread <= 0.69 if judged else None},
            "flagged": flagged, "predictive_read": 100, "predictive_passes": flagged <= 4, "passes": passes,
            "variables": list(variables)}


def test_the_design_page_names_each_subsets_verdict(tmp_path, monkeypatch):
    """A design's result page of a posterior of several variables says, in a line for each set of variables its
    training drew, the variables by name, whether the design passes with them, the least coverage against its line and
    the floor, and which of them decided the design: the first that fails. The page's other sections are read with that
    one. The page of a design whose record holds no such sets, as every posterior's of one variable, says none of it."""
    from core.artifacts import default_store
    from tests._fixtures import (build_set_calibration_record, build_set_predictive_record, design_read,
                                 write_diagnostic)
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        store = default_store()
        of = {"posterior": posterior.id, "prior": prior.id}
        records = {held: (build_set_calibration_record(store, cfg, passes=passes, **of),
                          build_set_predictive_record(store, cfg, **of))
                   for held, passes in (("both", True), ("alone", False))}
        both = _subset_entry(("x", "p"), passes=True, coverage=0.953, spread=0.645, records=records["both"])
        alone = _subset_entry(("x",), passes=False, coverage=0.81, spread=0.812, records=records["alone"])
        entry = {**alone, "experiment": "bench-two", "subsets": [both, alone], "passes": False}
        plain = {key: value for key, value in both.items() if key != "variables"}
        write_diagnostic(store, cfg, diagnostic="sets", variant="pass rule",
                         parents={"posterior": posterior.id, "prior": prior.id},
                         results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1,
                                  "designs": [entry, {**plain, **design_read("largest")}], "passes": False})
        page.read_facts()
        page.blocks["pass_rule:bench"].name_link.click()
        shown = page.design_page
        said = shown.words()
        assert said[0] == "Your usual set: Failed"
        assert said[2:4] == [
            "x and p: Passed. The least coverage at 0.95 is 0.953, against its line of 0.920. Its floor is 0.645, "
            "reported, not judged.",
            "x alone: Failed, decided here. The least coverage at 0.95 is 0.810, against its line of 0.920. Its floor "
            "is 0.812, reported, not judged."]
        assert shown.subsets.isVisibleTo(shown) and [row.kind for row in shown.subsets.rows] == ["fine", "err"]
        assert said[4] == "Calibration: Failed. The least coverage at 0.95 is 0.810, against its line of 0.920."
        assert shown.calibration.table_words().rows[0][4] == "0.810 (0.920)", "not the deciding one's calibration"
        page.back.click()
        page.blocks["pass_rule:largest"].name_link.click()
        assert shown.words()[0] == "The largest set: Passed" and not shown.subsets.isVisibleTo(shown)
        assert shown.words()[2].startswith("Calibration: Passed.")
        assert not any("x alone" in words or "x and p" in words for words in shown.words())


def test_each_subsets_line_says_what_decided_it():
    """A line for each subset of a design's entry: with every one passing, the whole set decides; a floor that is
    judged is said against its bar; a subset its predictive check fails says how many cells it flagged; and a verdict
    that is neither passed nor failed reads as a record that cannot be read. An entry with no subsets has no line."""
    from core.gui.panels.inference import check_results
    both = _subset_entry(("x", "p"), passes=True, coverage=0.953, spread=0.645, judged=True)
    alone = _subset_entry(("x",), passes=True, coverage=0.94, spread=0.65, judged=True)
    assert check_results.subset_lines({**both, "subsets": [both, alone], "passes": True}) == (
        ("Passed", "x and p: Passed, decided here. The least coverage at 0.95 is 0.953, against its line of 0.920. Its "
                   "floor is 0.645, where it must be at most 0.69."),
        ("Passed", "x alone: Passed. The least coverage at 0.95 is 0.940, against its line of 0.920. Its floor is "
                   "0.650, where it must be at most 0.69."))
    flagged = {**alone, "flagged": 9, "predictive_passes": False, "passes": False}
    lines = check_results.subset_lines({**flagged, "subsets": [both, flagged], "passes": False})
    assert "decided here" not in lines[0][1] and lines[1] == (
        "Failed", "x alone: Failed, decided here. The least coverage at 0.95 is 0.940, against its line of 0.920. Its "
                  "floor is 0.650, where it must be at most 0.69. 9 of 100 simulated cells flagged (at most 4 pass).")
    unread = {**alone, "passes": None, "floor": {}, "least_coverage": {}}
    assert check_results.subset_lines({**both, "subsets": [both, unread], "passes": True})[1] == (
        check_results.UNREAD, f"x alone: {check_results.UNREAD}. {check_readings.UNREADABLE_TEXT} Its narrowing could "
                              "not be read.")
    three = _subset_entry(("x", "p", "q"), passes=True, coverage=0.953, spread=0.645)
    assert check_results.subset_lines({**three, "subsets": [three]})[0][1].startswith("x, p and q: Passed")
    for held in (_subset_entry(("x",), passes=True, coverage=0.95, spread=0.6), {"subsets": None}, {"subsets": "x"}):
        assert check_results.subset_lines(held) == ()


def test_all_checks_hands_the_keyboard_back_to_the_designs_link(tmp_path, monkeypatch):
    """On the live Checks page a design's result page takes the keyboard on "All checks", and "All checks" pressed
    hands it back to the link of the design that page showed, so that the keyboard goes on from where it was."""
    from PySide6.QtWidgets import QApplication
    from core.artifacts import default_store
    from tests._fixtures import build_pass_rule_record
    from tests._window_helpers import in_front, shown_off_screen
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, prior, posterior):
        build_pass_rule_record(default_store(), None, posterior=posterior.id, prior=prior.id, designs={"bench": True})
        page.read_facts()
        window = screen.window()
        shown_off_screen(window, 1400, 900)
        screen.show_step("checks")
        QApplication.processEvents()
        try:
            with in_front(window):
                assert page.isVisible()
                link = page.blocks["pass_rule:bench"].name_link
                link.click()
                QApplication.processEvents()
                assert page.open_key == "pass_rule:bench" and page.back.hasFocus()
                page.back.click()
                QApplication.processEvents()
                assert page.open_key is None and link.hasFocus(), QApplication.focusWidget()
        finally:
            window.hide()


def test_a_designs_own_sentence_passes_over_a_file_the_reader_refuses_and_nothing_else(tmp_path, monkeypatch):
    """A design whose experiment file the reader refuses says what the design made in its place is, never the file's own
    sentence; any other error in the reading is no such file's, and is raised, never passed over in silence."""
    from core import experiments
    from core.SBI import check_sets
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior, posterior):
        def refused(path):
            raise experiments.ExperimentRefusal(f"This experiment cannot be used in {path}.", ())

        def broken(_path):
            raise TypeError("a fault of the reading's own")

        monkeypatch.setattr(experiments, "read_experiment", refused)
        assert page._read_abouts() == {name: check_sets.made(name, posterior.experiment).about
                                       for name in check_sets.NAMES}
        monkeypatch.setattr(experiments, "read_experiment", broken)
        with pytest.raises(TypeError):
            page._read_abouts()


def test_the_page_says_the_headline_the_blocks_and_the_informing_rows(tmp_path, monkeypatch):
    """The page says the pass rule's headline over the designs with the rule under it, the posterior in use as the
    Training step names it, each design's state and figures, and each check that informs with its state and its
    reading, the card test a tool with the marker of no state; and beside the foot's button what it runs, the memory
    limit and that nothing else can run meanwhile. No word on the page says that more recordings or the drive sharpen
    the answer."""
    from core.artifacts import default_store
    from tests._fixtures import build_pass_rule_record
    with _checks_of_a_set_posterior(tmp_path, monkeypatch, members=3) as (screen, page, cfg, prior, posterior):
        build_pass_rule_record(default_store(), cfg, posterior=posterior.id, prior=prior.id,
                               designs={"spontaneous-pair": True, "bench": True})
        page.read_facts()
        assert page.headline.text() == "The pass rule: passed at 2 of 3 sets"
        assert page.headline_sentence.plain_text() == "Inference can be run now; 1 set is still to pass."
        assert page.verdict_marker.kind == "half"
        label, sentence = page.in_use_words()
        assert (label, sentence) == screen.posterior_panel.in_use_words() and "dev_avg" in label
        assert "Average of 3" in sentence and "development" in sentence and "tier1_prior" in sentence, sentence
        assert (page.in_use.line_text(), page.in_use.sentence.plain_text()) == (f"In use: {label}", sentence)
        states = {key: block.state_line.sentence.plain_text().split(",")[0].split(".")[0]
                  for key, block in page.blocks.items() if block.isVisibleTo(page)}
        assert states == {"pass_rule:spontaneous-pair": "Passed", "pass_rule:bench": "Passed",
                          "pass_rule:largest": "Not run yet"}
        assert page.blocks["pass_rule:bench"].button.text() == "Run again at this set"
        assert page.blocks["pass_rule:largest"].button.text() == "Run at this set"
        lines = {key: (line.state.text(), line.reading.plain_text(), line.marker.kind)
                 for key, line in page.informing.items()}
        assert lines == {
            "step": ("Not run yet", check_readings.STEP_RUNS_TEXT, "later"),
            "input_use": ("Not run yet", "Runs on each of the average's 3 trainings.", "later"),
            "timing": ("Not run yet", check_readings.TIMING_RUNS_TEXT, "later"),
            "card_test": ("A tool", check_readings.CARD_TOOL_TEXT, "none")}
        facts = [row.sentence.plain_text() for row in page.foot.facts.rows()]
        assert any(check_readings.all_three_text(2, 1) in fact for fact in facts)
        assert any(check_readings.ONE_AT_A_TIME_TEXT in fact for fact in facts)
        from PySide6.QtWidgets import QAbstractButton, QLabel
        shown = " ".join([label.text() for label in page.findChildren(QLabel)]
                         + [button.text() for button in page.findChildren(QAbstractButton)]).lower()
        assert "sharpen" not in shown and "more recordings" not in shown


def test_the_pass_rules_records_are_read_once_a_drawing(tmp_path, monkeypatch):
    """A drawing of the page reads what the pass rule's records say of the posterior in use once, for every design's
    block together, not once a block; and the blocks say what that one reading says."""
    from core.artifacts import default_store
    from core.gui import check_lineage
    from tests._fixtures import build_pass_rule_record
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        build_pass_rule_record(default_store(), cfg, posterior=posterior.id, prior=prior.id,
                               designs={"spontaneous-pair": True, "bench": False})
        page.read_facts()
        read = []
        real = check_lineage.design_readings

        def counted(held, records, files):
            read.append(held.posterior)
            return real(held, records, files)

        monkeypatch.setattr(check_lineage, "design_readings", counted)
        page.refresh_local_gates()
        assert read == [posterior.id], read
        states = {key: block.state_line.sentence.plain_text().split(",")[0].split(".")[0]
                  for key, block in page.blocks.items() if block.isVisibleTo(page)}
        assert states == {"pass_rule:spontaneous-pair": "Passed", "pass_rule:bench": "Failed",
                          "pass_rule:largest": "Not run yet"}, states


def test_the_checks_sizes_are_the_set_paths_own():
    """The two sizes the Checks step's form opens at, and the fewest each takes, are the set path's own, which the form
    and the plan reader write as numbers because that module loads torch."""
    from core import plans
    from core.gui.panels.inference import check_forms
    from core.SBI import set_checks
    assert (check_forms.STEP_OBSERVATIONS, check_forms.STEP_FEWEST, check_forms.INPUT_USE_ROWS,
            check_forms.INPUT_USE_FEWEST) == (set_checks.OBSERVATIONS, set_checks.FEWEST_PAIRS, set_checks.ROWS,
                                              set_checks.FEWEST_ROWS)
    assert (plans._FLOORS["observations"], plans._FLOORS["rows"]) == (set_checks.FEWEST_PAIRS, set_checks.FEWEST_ROWS)
    assert [(one.setting, one.check, one.usual, one.least) for one in check_forms.ROWS] == [
        ("observations", "step", set_checks.OBSERVATIONS, set_checks.FEWEST_PAIRS),
        ("rows", "input_use", set_checks.ROWS, set_checks.FEWEST_ROWS)]


def test_the_designs_and_their_result_page_are_made_inside_the_page_out_of_sight_and_reading_nothing(monkeypatch):
    """A design's block, each of the four, and the result page are made with the Checks page, each inside it from the
    start; the round's block and the result page are out of sight until a narrowed posterior or an opening shows them;
    and building the page reads nothing and starts no timer."""
    from PySide6.QtCore import QTimer
    from core.gui.panels.inference.check_page import DesignBlock, DesignPage
    from core.gui.panels.inference.validate_tab import ValidatePanel
    from tests._fixtures import build_step_page, build_window, qt_app, readings_of_a_run
    from tests._look_helpers import _settle
    qt_app()
    window = build_window()
    window.part("inference")
    calls = readings_of_a_run(monkeypatch)
    page = build_step_page(ValidatePanel, window=window, step="checks")
    _settle()
    assert calls == [] and not [timer for timer in page.findChildren(QTimer) if timer.isActive()]
    assert list(page.blocks) == [check_catalogue.DESIGN_KEY.format(name)
                                 for name in (*check_catalogue.DESIGNS, check_catalogue.ROUND)]
    for key, block in page.blocks.items():
        assert isinstance(block, DesignBlock) and page.isAncestorOf(block) and block.key == key, key
    assert page.blocks["pass_rule:round"].isHidden()
    assert isinstance(page.design_page, DesignPage) and page.design_page.parent() is page.overview.parent()
    assert page.isAncestorOf(page.design_page) and page.design_page.isHidden() and page.back.isHidden()


#: The walk of the Checks page with a design's result page open, at the larger size, run alone in a process of its own.
CHECKS_WALKED_ALONE = ("tests/test_pages.py::test_tab_walks_the_page_in_view_at_every_size"
                       "[(1300, 820)-1.0-checks-a design open-fold shut]")


def test_the_checks_walk_run_alone_ends_its_process_cleanly(tmp_path):
    """The walk of the Checks page with a design's result page open in its place, run alone in a process of its own,
    ends that process as a test run ends. A page made with no parent and never shown, standing while the program's
    style sheet was changed and put back and let go after its window, once corrupted the process's memory as the test
    ended (the exit 0xC0000374). The process sees the card as the run that starts it does. It is a canary of that crash
    and no more: it does not make the crash happen, and the rule that a design's result page is made inside the page
    is held by the test of how the page is made."""
    import os
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "KMP_DUPLICATE_LIB_OK": "TRUE",
                   "PRISM_ARTIFACTS": str(tmp_path / "Artifacts")}
    for name in ("PRISM_VRAM_CEILING_GIB", "PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS"):
        environment.pop(name, None)
    (tmp_path / "Artifacts").mkdir()
    child = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", CHECKS_WALKED_ALONE],
                           cwd=root, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=300)
    code = child.returncode & 0xFFFFFFFF
    assert code == 0, (f"the process ended with 0x{code:08X}" + (", a corrupted heap" if code == 0xC0000374 else ""),
                       child.stdout[-2000:], child.stderr[-2000:])
    assert "1 passed" in child.stdout, child.stdout[-2000:]
