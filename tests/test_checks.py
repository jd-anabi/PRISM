"""The checks. Today's twelve, which the Checks step no longer lists but whose rules the narrowing round of today's design
still reads (the frequency band and the audit it says before it starts) and the run of today's training compares (the
unusable driven recordings with its prior's audit): what each is, how a record of a deciding check is read, which
records count for what is in use, the headline over the six deciding checks and the summary, the comparison, and the
line "Before you start" says of the two checks made before a training; the scratch store of the checks that keep
nothing. Then the checks of a posterior trained on sets of recordings: what each is, how the pass rule's record decides
a design and how the informing checks read, the headline over the designs and the summary the chain and Home read, the
card test in a scratch store; and the Checks step's page, its dispatch of each check, a design's result page and its
form.

The rules are pure functions over plain values, handed records as the store writes them, either read back from the
test's own store or written out here as the engine writes them; the page is read in the inference screen, built off the
screen, over records written in the test's own store.
"""
import ast
import contextlib
import inspect
import itertools
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.gui import check_catalogue, check_lineage, check_readings
from core.gui.check_lineage import CheckRow, Held, RecordRead
from core.gui.check_readings import Reading
from core.gui.texts import date_text
from tests._runs import SCOPE_PROCESS as PROCESS
from tests._runs import SCOPE_WHOLE as WHOLE

REPO = Path(__file__).resolve().parents[1]

PRIOR, OTHER_PRIOR = "20261001T222935", "20261001T222936"
POSTERIOR, OTHER_POSTERIOR = "20261003T031200", "20261003T031201"
SET = "eda5c2a1e468"
#: The configuration block a record made on the configuration in use holds, the fields the rules compare.
CONFIG = {"model": "NADROWSKI", "param_keys": ["k", "lam", "f_max", "x_scale", "t_scale", "T"],
          "nd_lows": [0.01, 0.1, 0.05], "nd_highs": [5.0, 50.0, 30.0], "rescale_lows": [10.0, 1.0, 280.0],
          "rescale_highs": [100.0, 40.0, 310.0]}
#: The settings of the frequency response a probe check's record states, as the engine writes them.
CONFIGURED = {"chi_f0": 0.15, "chi_freq_bounds": [0.03, 0.3], "chi_k_pad": 12, "chi_min_cycles": 2.0,
              "chi_max_cycles": 64.0, "probe_count": 6}


def _at(day, hour=12, minute=0):
    """A local moment of October 2026."""
    return datetime(2026, 10, day, hour, minute).astimezone()


def _said(moment) -> str:
    return date_text(moment.astimezone())


def _held(**over) -> Held:
    """What is in use: a posterior trained with the frequency response on the prior in use, its set's counts whole, the
    rotation on; each field changed by ``over``."""
    fields = dict(prior=PRIOR, posterior=POSTERIOR, posterior_prior=PRIOR, simulation=SET, chi=True, config=CONFIG,
                  configured=CONFIGURED, rotated=True, narrowed=False, nadrowski=True, forcing=True, pair_refused="",
                  set_counts=(8_390, 22_144, 100, WHOLE), set_done=True, prior_words="the prior retrain_prior",
                  posterior_words="the posterior retrain", set_when=_at(3, 9, 0))
    fields.update(over)
    return Held(**fields)


def _record(check: str, *, created=None, ident=None, parents=None, config=None, cell="Models/nadrowski/cells/a.txt",
            body=None, **given) -> RecordRead:
    """One record of the check ``check`` as the store writes its manifest: its kind, its check and its form, its
    parents (the posterior and the prior in use for a record of a posterior, the prior for an audit), the configuration
    block, the input cell file, and the body ``check_results`` gives with ``given``; ``created`` a local moment."""
    from tests._fixtures import check_results
    one = check_catalogue.entry(check)
    created = created or _at(3, 14, 2)
    stamp = f"{created.astimezone(timezone.utc):%Y%m%dT%H%M%S}"
    if parents is None:
        parents = ({"prior": PRIOR} if check == "audit" else {"posterior": POSTERIOR, "prior": PRIOR}
                   if one.kind == "calibration" or check in ("input_use", "identifiability", "fixed_number",
                                                             "across_prior") else {})
    held = dict(check_results(check, **given)) if body is None else dict(body)
    if one.kind == "diagnostic":
        variant = one.variant if one.variant is not None else ("pooled" if check == "fixed_number" else None)
        held = {"diagnostic": one.diagnostic, "variant": variant, **held}
    manifest = {"kind": one.kind, "id": ident or stamp, "name": "", "created": created.astimezone(timezone.utc).isoformat(),
                "parents": parents, "config": dict(CONFIG if config is None else config),
                "inputs": {"cell": None if cell is None else {"path": cell, "sha256": "ab" * 32}}, "body": held}
    return RecordRead(f"/records/{check}/{ident or stamp}", manifest)


def _row(rows, key) -> CheckRow:
    return next(row for row in rows if row.key == key)


# ── the twelve ──
def test_the_twelve_checks_stand_in_their_order_with_their_words():
    """Twelve checks in the list's order, each under its key, its number, the name and sentence the window gives it,
    its group, its role, its button's and its stop button's words, the kind of record it writes and which check record
    it is; the groups and the roles in their order, the six that decide, and the words once a record exists."""
    checks = check_catalogue.CHECKS
    assert [(one.key, one.number) for one in checks] == list(zip(
        ("band", "audit", "comparison", "calibration", "input_use", "identifiability", "pin_down", "timing",
         "fixed_number", "card_test", "drive_study", "across_prior"), range(1, 13)))
    assert [(one.name, one.sentence) for one in checks] == [
        ("Frequency band", "Can driven recordings across the frequency band, at the set drive amplitude, be measured on "
                           "this cell without the drive taking over the cell's own oscillation?"),
        ("Unusable driven recordings: audit", "What share of the driven recordings that training will simulate from "
                                              "this prior is unusable, and is that share in the expected range?"),
        ("Unusable driven recordings: simulation set against the audit",
         "Does the share of unusable driven recordings in the finished simulation set agree with the audit?"),
        ("Calibration", "Is the posterior honest about its uncertainty?"),
        ("Use of each part of the input", "Does the network respond to every part of an observation?"),
        ("Identifiability of the posterior",
         "Is it on record how strongly the posterior pins down each direction in parameter space?"),
        ("What the observations can pin down", "At this cell and recording length, which parameters do the "
                                               "observations pin down, and which move an observation alike?"),
        ("Timing of a short fit",
         "How long does one epoch of the fit take on this computer, and so how long should the full fit take?"),
        ("Calibration repeated at fixed numbers of driven recordings",
         "Does the rank test still pass when every observation holds the same number of driven recordings?"),
        ("Card test", "Does every stage run end to end on this graphics card?"),
        ("Drive study", "How hard can this cell be driven before the drive takes over its own oscillation?"),
        ("Identifiability across the prior",
         "Could recordings pin each parameter down at points across the prior, whatever the posterior learned?")]
    assert [(one.group, one.role) for one in checks] == (
        [("Before the run", "Decides")] * 2 + [("After simulating", "Decides")] + [("After the fit", "Decides")] * 3
        + [("Before the run", "Informs")] * 2 + [("After the fit", "Informs")] + [("Tools", "Tool")] * 3)
    assert [one.button for one in checks] == [
        "Run the frequency-band check", "Run the audit", "", "Run the calibration", "Run the input-use check",
        "Run the identifiability check"] + ["Run this check"] * 6
    assert [one.stop_words for one in checks] == [
        "Stop this check…", "Stop the audit…", "Stop this check…", "Stop the calibration…"] + ["Stop this check…"] * 8
    assert [(one.kind, one.diagnostic, one.variant) for one in checks] == [
        ("diagnostic", "probes", "band"), ("diagnostic", "probes", "mask"), ("", None, None),
        ("calibration", None, None), ("diagnostic", "ablation", None), ("diagnostic", "identifiability", "rotation"),
        ("diagnostic", "identifiability", "jacobian"), ("", None, None), ("diagnostic", "sbc", None), ("", None, None),
        ("diagnostic", "probes", "drive"), ("diagnostic", "identifiability", "laplace")]
    assert check_catalogue.GROUPS == ("Before the run", "After simulating", "After the fit", "Tools")
    assert check_catalogue.ROLES == ("Decides", "Informs", "Tool")
    assert check_catalogue.DECIDING == ("band", "audit", "comparison", "calibration", "input_use", "identifiability")
    assert check_catalogue.AGAIN_WORDS == "Run again"
    assert all(check_catalogue.entry(one.key) is one for one in checks)
    with pytest.raises(KeyError, match="calibrate"):
        check_catalogue.entry("calibrate")


# ── reading a deciding check ──
_READ_CASES = {
    "band, both hold": ("band", {}, "Passed"),
    "band, the band not judged": ("band", {"band_holds": None}, "Look closer"),
    "band, the drive not judged": ("band", {"drive_holds": None}, "Look closer"),
    "band, neither judged": ("band", {"band_holds": None, "drive_holds": None}, "Look closer"),
    "band, the band fails": ("band", {"band_holds": False}, "Failed"),
    "band, the drive fails": ("band", {"drive_holds": False}, "Failed"),
    "band, one fails and one not judged": ("band", {"band_holds": False, "drive_holds": None}, "Failed"),
    "audit at 37.9 per cent": ("audit", {"masked_fraction": 0.379}, "Passed"),
    "audit 7 points over": ("audit", {"masked_fraction": 0.44}, "Passed"),
    "audit 7 points under": ("audit", {"masked_fraction": 0.30}, "Passed"),
    "audit 9 points over": ("audit", {"masked_fraction": 0.46}, "Look closer"),
    "audit at 47.1 per cent": ("audit", {"masked_fraction": 0.471}, "Look closer"),
    "audit 10 points under": ("audit", {"masked_fraction": 0.27}, "Look closer"),
    "audit 11 points over": ("audit", {"masked_fraction": 0.48}, "Look closer"),
    "audit at 50 per cent": ("audit", {"masked_fraction": 0.50}, "Failed"),
    "audit 13 points under": ("audit", {"masked_fraction": 0.24}, "Failed"),
    "audit with non-finite lock-ins": ("audit", {"masked_fraction": 0.379, "nonfinite": 3}, "Look closer"),
    "audit far and with lock-ins": ("audit", {"masked_fraction": 0.50, "nonfinite": 3}, "Failed"),
    "audit whose invariants fail": ("audit", {"invariants_hold": False}, "Failed"),
    "audit whose attribution fails": ("audit", {"attribution_holds": False}, "Failed"),
    "audit whose cross-check fails": ("audit", {"cross_check_holds": False}, "Failed"),
    "calibration that passed": ("calibration", {"passed": True}, "Passed"),
    "calibration that failed": ("calibration", {"passed": False}, "Failed"),
    "input use, both healthy": ("input_use", {}, "Passed"),
    "input use, the first named part compressed": ("input_use", {"a1": "compressed"}, "Failed"),
    "input use, the second named part invisible": (
        "input_use", {"d3": "*** INVISIBLE -- the whole physical range does nothing ***"}, "Failed"),
    "input use, the first named part non-finite": (
        "input_use", {"a1": "NON-FINITE -- this perturbation drove the network to a NaN/Inf output"}, "Failed"),
    "input use, a third part invisible": ("input_use", {"invisible": 1}, "Look closer"),
    "input use, a third part non-finite": ("input_use", {"nonfinite": 1}, "Look closer"),
    "the rotation's directions on record": ("identifiability", {}, "Passed"),
    "the rotation's directions not kept": ("identifiability", {"eigenvalues": None}, "Failed"),
    "what the observations pin down": ("pin_down", {}, "Done"),
    "calibration at a fixed number": ("fixed_number", {}, "Done"),
    "the drive study": ("drive_study", {}, "Done"),
    "identifiability across the prior": ("across_prior", {}, "Done"),
}


@pytest.mark.parametrize("check, given, state", list(_READ_CASES.values()), ids=list(_READ_CASES))
def test_each_deciding_reading_follows_its_rule(check, given, state):
    """Each deciding check's record reads its state by its rule: the band by its two verdicts, the audit by its share
    against 37 % (within 8 points fine, beyond 12 failed), its three consistency records and its non-finite lock-ins,
    the calibration by its verdict, the use of each part of the input by its two named parts and the parts invisible or
    non-finite, and the identifiability of the posterior by its directions being on record; an informing check's or a
    tool's record reads "Done". Each record is at its usual size and counts."""
    from tests._fixtures import check_results
    assert check_readings.read(check, {"body": check_results(check, **given)}) == Reading(state)


def test_a_record_that_cannot_be_read_never_counts_and_raises_nothing():
    """A record whose deciding field is missing, of another shape or of no true-or-false, reads "Not run yet", says its
    record cannot be read and does not count; the comparison and the two checks that keep nothing write no record."""
    from tests._fixtures import check_results
    unread = Reading("Not run yet", "Its record cannot be read, so it does not count.", counts=False)
    band, audit = check_results("band"), check_results("audit")
    sizeless = {key: value for key, value in audit["settings"].items() if key != "run_size"}
    for check, manifest in (("band", {}), ("band", {"body": None}),
                            ("band", {"body": {**band, "results": {"band_holds": "yes", "drive_holds": True}}}),
                            ("audit", {"body": {"settings": {"num_runs": "100"}, "results": {}}}),
                            ("audit", {"body": {**audit, "settings": sizeless}}),
                            ("calibration", {"body": {"results": {"n_cal": 2000, "cal_n_scales": 200,
                                                                  "num_posterior_samples": 1000, "verdict": {}}}}),
                            ("input_use", {"body": {**check_results("input_use"), "results": {"channels": []}}}),
                            ("identifiability", {"body": {"results": {"eigenvalues": "none"}}})):
        assert check_readings.read(check, manifest) == unread, (check, manifest)
    for check in ("comparison", "timing", "card_test"):
        with pytest.raises(KeyError):
            check_readings.read(check, {"body": {}})


_REDUCED = {
    "a calibration of 40 test datasets": ("calibration", {"n_cal": 40},
                                          "Run only at a reduced size (40 test datasets; the usual is 2,000), which does "
                                          "not count."),
    "a calibration at 150 operating points": ("calibration", {"cal_n_scales": 150},
                                              "Run only at a reduced size (150 operating points; the usual is 200), "
                                              "which does not count."),
    "a calibration of 500 samples": ("calibration", {"samples": 500},
                                     "Run only at a reduced size (500 samples per dataset; the usual is 1,000), which "
                                     "does not count."),
    "an audit of 12 batches": ("audit", {"num_runs": 12},
                               "Run only at a reduced size (12 batches; the usual is 100), which does not count."),
    "an audit of 1 batch": ("audit", {"num_runs": 1},
                            "Run only at a reduced size (1 batch; the usual is 100), which does not count."),
    "an audit of 100 batches of 8": ("audit", {"run_size": 8},
                                     "Run only at a reduced size (100 batches of 8 simulations; the usual is 100 of "
                                     "32), which does not count."),
    "an audit of 100 batches of 31": ("audit", {"run_size": 31},
                                      "Run only at a reduced size (100 batches of 31 simulations; the usual is 100 of "
                                      "32), which does not count."),
    "an audit of 99 batches": ("audit", {"num_runs": 99},
                               "Run only at a reduced size (99 batches; the usual is 100), which does not count."),
    "a band of 23 simulations per point": ("band", {"repeats": 23},
                                           "Run only at a reduced size (23 simulations per point; the usual is 24), "
                                           "which does not count."),
    "a calibration of 1,999 test datasets": ("calibration", {"n_cal": 1_999},
                                             "Run only at a reduced size (1,999 test datasets; the usual is 2,000), "
                                             "which does not count."),
    "a calibration at 199 operating points": ("calibration", {"cal_n_scales": 199},
                                              "Run only at a reduced size (199 operating points; the usual is 200), "
                                              "which does not count."),
    "a calibration of 999 samples": ("calibration", {"samples": 999},
                                     "Run only at a reduced size (999 samples per dataset; the usual is 1,000), which "
                                     "does not count."),
    "an input use of 199,999 simulations": ("input_use", {"rows": 199_999},
                                            "Run only at a reduced size (199,999 simulations read; the usual is "
                                            "200,000), which does not count."),
    "an input use of 32 points per sweep": ("input_use", {"n_sweep": 32},
                                            "Run only at a reduced size (32 points per sweep; the usual is 33), which "
                                            "does not count."),
    "an audit of 1 batch of 1": ("audit", {"num_runs": 1, "run_size": 1},
                                 "Run only at a reduced size (1 batch of 1 simulation; the usual is 100 of 32), which "
                                 "does not count."),
    "a band of 8 simulations per point": ("band", {"repeats": 8},
                                          "Run only at a reduced size (8 simulations per point; the usual is 24), which "
                                          "does not count."),
    "an input use of 1,000 simulations": ("input_use", {"rows": 1_000},
                                          "Run only at a reduced size (1,000 simulations read; the usual is 200,000), "
                                          "which does not count."),
    "an input use of 9 points per sweep": ("input_use", {"n_sweep": 9},
                                           "Run only at a reduced size (9 points per sweep; the usual is 33), which does "
                                           "not count."),
}
#: For each check, the keyword that makes its record come out failed.
_FAILS = {"calibration": {"passed": False}, "audit": {"masked_fraction": 0.5}, "band": {"band_holds": False},
          "input_use": {"a1": "compressed"}}


@pytest.mark.parametrize("check, smaller, words", list(_REDUCED.values()), ids=list(_REDUCED))
def test_a_record_made_at_reduced_size_never_decides(check, smaller, words):
    """A record made at less than its check's usual size reads "Not run yet", says its size beside the usual one, and
    never counts, whichever way it came out. Its row says so while no other record counts; beside an older record that
    counts, the older decides, newest or not, and the headline counts what that one read."""
    from tests._fixtures import check_results
    for outcome in ({}, _FAILS[check]):
        reading = check_readings.read(check, {"body": check_results(check, **smaller, **outcome)})
        assert reading == Reading("Not run yet", words, counts=False), (outcome, reading)
    small = _record(check, created=_at(12, 14, 5), **smaller)
    rows = check_lineage.rows(_held(), [small], ())
    assert (_row(rows, check).state, _row(rows, check).line, _row(rows, check).record) == (
        "Not run yet", f"Not run yet. {words}", None)
    older = _record(check, created=_at(11, 9, 30), **_FAILS[check])
    rows = check_lineage.rows(_held(), [small, older], ())
    assert (_row(rows, check).state, _row(rows, check).record) == ("Failed", older)
    assert check_lineage.summary(rows, held=_held()).failed is True
    usual = {"calibration": {"n_cal": 2000, "cal_n_scales": 200, "samples": 1000},
             "audit": {"num_runs": 100, "run_size": 32},
             "band": {"repeats": 24}, "input_use": {"rows": 200_000, "n_sweep": 33}}[check]
    assert check_readings.read(check, {"body": check_results(check, **usual)}).counts, "the usual size did not count"


def test_a_band_made_with_other_thresholds_or_an_audit_at_a_fixed_number_does_not_count():
    """A frequency-band record judged with thresholds other than the usual ones, or with the phase judged, measured
    something else, and an audit made at one fixed number of driven recordings is not the reference: neither counts."""
    from tests._fixtures import check_results
    band = check_results("band")
    for name, value in (("cv_max", 0.3), ("snr_min", 2.0), ("sup_min", 0.4), ("peak_window", 0.2), ("phase_max", 0.5)):
        held = {**band, "settings": {**band["settings"], name: value}}
        assert check_readings.read("band", {"body": held}) == Reading(
            "Not run yet", "Run with other thresholds than the usual ones, which does not count.", counts=False), name
    audit = check_results("audit")
    fixed = {**audit, "settings": {**audit["settings"], "chi_k_fixed": 4}}
    assert check_readings.read("audit", {"body": fixed}) == Reading(
        "Not run yet", "Run at a fixed number of driven recordings, which does not count.", counts=False)


def test_a_record_counts_only_for_the_record_it_was_made_for(tmp_path):
    """A record counts only for the record it was made for, by id and never by name: a calibration of another posterior
    counts for nothing, even named as the posterior in use is; a calibration renamed in Records still counts, its id
    kept; an audit of another prior counts for nothing, and an audit of the prior the posterior was trained on counts
    though another prior is in use; a frequency-band record of another configuration, or of other settings of the
    frequency response, counts for nothing."""
    from core.artifacts import ArtifactStore
    from tests._fixtures import write_calibration, write_diagnostic, check_results
    store = ArtifactStore(tmp_path / "Artifacts")
    held = _held()
    write_calibration(store, None, posterior=OTHER_POSTERIOR, prior=PRIOR, name="retrain")
    write_diagnostic(store, None, diagnostic="probes", variant="mask", parents={"prior": OTHER_PRIOR},
                     name="retrain_prior", **check_results("audit"))
    rows = check_lineage.rows(held, check_lineage.read_records(store), ())
    assert (_row(rows, "calibration").state, _row(rows, "audit").state) == ("Not run yet", "Not run yet"), rows
    ours = write_calibration(store, None, posterior=POSTERIOR, prior=PRIOR, name="first_try")
    store.rename("calibration", ours, "renamed_since")
    rows = check_lineage.rows(held, check_lineage.read_records(store), ())
    assert _row(rows, "calibration").state == "Passed", "a renamed record no longer counted"
    assert _row(rows, "calibration").record.manifest["name"] == "renamed_since"
    write_diagnostic(store, None, diagnostic="probes", variant="mask", parents={"prior": PRIOR},
                     **check_results("audit", masked_fraction=0.5))
    for in_use, trained_on, state in ((PRIOR, PRIOR, "Failed"), (OTHER_PRIOR, PRIOR, "Failed"),
                                      (PRIOR, OTHER_PRIOR, "Passed")):
        found = _row(check_lineage.rows(_held(prior=in_use, posterior_prior=trained_on),
                                        check_lineage.read_records(store), ()), "audit")
        assert found.state == state, (in_use, trained_on, found)
    found = _row(check_lineage.rows(_held(posterior=None, prior=OTHER_PRIOR), check_lineage.read_records(store), ()),
                 "audit")
    assert found.state == "Passed", "with no posterior the audit of the prior in use did not count"
    audit = check_results("audit")
    drive = {**audit, "settings": {**audit["settings"],
                                   "configured": {**audit["settings"]["configured"], "chi_f0": 0.2}}}
    assert _row(check_lineage.rows(held, [_record("audit", body=drive)], ()), "audit").state == "Not run yet", (
        "an audit at another drive amplitude counted")
    assert _row(check_lineage.rows(held, [_record("audit")], ()), "audit").state == "Passed"
    other = {**CONFIG, "nd_highs": [5.0, 50.0, 31.0]}
    band = [_record("band", config=other), _record("band", body=_with_configured({**CONFIGURED, "chi_f0": 0.2}))]
    assert _row(check_lineage.rows(held, band, ()), "band").state == "Not run yet"
    assert _row(check_lineage.rows(held, [_record("band")], ()), "band").state == "Passed"


def _with_configured(configured) -> dict:
    from tests._fixtures import check_results
    band = check_results("band")
    return {**band, "settings": {**band["settings"], "configured": configured}}


def test_the_newest_record_decides_and_says_when_an_earlier_one_differed():
    """Of several records that count, the newest decides, and its line says when the newest earlier one that counts came
    out otherwise; one made at a reduced size is no earlier run. Two made in the same second are told apart by the id
    the store gives the later one, whatever order they are listed in and whatever they are named; the others are named,
    newest first, by their ids."""
    failed = _record("calibration", created=_at(11, 9, 30), passed=False)
    passed = _record("calibration", created=_at(12, 14, 5))
    small = _record("calibration", created=_at(13, 8, 0), n_cal=40, passed=False)
    for listed in ([failed, passed, small], [small, passed, failed]):
        row = _row(check_lineage.rows(_held(), listed, ()), "calibration")
        assert (row.state, row.line, row.record, row.when) == (
            "Passed", f"Passed, {_said(_at(12, 14, 5))}. An earlier run failed ({_said(_at(11, 9, 30))}).", passed,
            _at(12, 14, 5)), listed
        assert row.earlier == (small.manifest["id"], failed.manifest["id"])
    alike = _record("calibration", created=_at(12, 15, 0), passed=False)
    row = _row(check_lineage.rows(_held(), [failed, passed, alike], ()), "calibration")
    assert row.line == f"Failed, {_said(_at(12, 15, 0))}. An earlier run passed ({_said(_at(12, 14, 5))}).", row
    same = _at(14, 10, 0)
    first = _record("calibration", created=same, ident="20261014T170000", passed=False)
    second = _record("calibration", created=same, ident="20261014T170000-2")
    tenth = _record("calibration", created=same, ident="20261014T170000-10", passed=False)
    for listed in ([first, second], [second, first]):
        assert _row(check_lineage.rows(_held(), listed, ()), "calibration").record is second, listed
    for listed in ([first, second, tenth], [tenth, second, first]):
        assert _row(check_lineage.rows(_held(), listed, ()), "calibration").record is tenth, listed
    named = [RecordRead(one.folder, {**one.manifest, "name": name}) for one, name in ((first, "z_first"),
                                                                                      (second, "a_second"))]
    for listed in (named, named[::-1]):
        row = _row(check_lineage.rows(_held(), listed, ()), "calibration")
        assert (row.record, row.earlier) == (named[1], ("20261014T170000",)), "a record was told by its name"
    look = _record("audit", created=_at(12, 14, 5), masked_fraction=0.46)
    plain = _record("audit", created=_at(11, 9, 30))
    assert _row(check_lineage.rows(_held(), [plain, look], ()), "audit").line == (
        f"Look closer, {_said(_at(12, 14, 5))}. An earlier run passed ({_said(_at(11, 9, 30))}).")
    assert _row(check_lineage.rows(_held(), [look, _record("audit", created=_at(13, 9, 0))], ()), "audit").line == (
        f"Passed, {_said(_at(13, 9, 0))}. An earlier run needed a closer look ({_said(_at(12, 14, 5))}).")


def test_the_band_is_judged_by_its_worst_cell():
    """The frequency band is judged on each cell by that cell's newest record that counts, and reads the worst of the
    cells, dated by the record that decides it: a newer record of the same cell replaces an older one, and a cell's
    record never stands for another cell's. A record written before each model's inputs moved into the model's own
    folder names its cell where it stood then, and is a record of that cell all the same."""
    a_passed = _record("band", created=_at(12, 9, 0), cell="Models/nadrowski/cells/a.txt")
    b_failed = _record("band", created=_at(11, 9, 0), cell="Models/nadrowski/cells/b.txt", band_holds=False)
    row = _row(check_lineage.rows(_held(), [a_passed, b_failed], ()), "band")
    assert (row.state, row.record, row.when) == ("Failed", b_failed, _at(11, 9, 0))
    b_passed = _record("band", created=_at(13, 9, 0), cell="Models/nadrowski/cells/b.txt")
    row = _row(check_lineage.rows(_held(), [a_passed, b_failed, b_passed], ()), "band")
    assert (row.state, row.record) == ("Passed", b_passed), row
    row = _row(check_lineage.rows(_held(), [b_failed, a_passed, b_passed], ()), "band")
    assert row.earlier == (a_passed.manifest["id"], b_failed.manifest["id"]), "the earlier records not newest first"
    a_look = _record("band", created=_at(14, 9, 0), cell="Models/nadrowski/cells/a.txt", drive_holds=None)
    row = _row(check_lineage.rows(_held(), [a_passed, b_failed, b_passed, a_look], ()), "band")
    assert (row.state, row.record) == ("Look closer", a_look), row
    small = _record("band", created=_at(15, 9, 0), cell="Models/nadrowski/cells/c.txt", repeats=8, band_holds=False)
    row = _row(check_lineage.rows(_held(), [a_passed, small], ()), "band")
    assert (row.state, row.record) == ("Passed", a_passed), "a cell with no record that counts was judged"
    earlier = _record("band", created=_at(11, 9, 0), cell="Cells/nadrowski/b.txt", band_holds=False)
    row = _row(check_lineage.rows(_held(), [a_passed, earlier, b_passed], ()), "band")
    assert (row.state, row.record) == ("Passed", b_passed), "a record from before the move stood for a cell of its own"


# ── the headline ──
_OPEN_STATES = ("Passed", "Look closer", "Failed", "Not run yet")


def _rows_of(states) -> tuple:
    """The twelve rows with the six deciding ones in ``states`` and the others not run."""
    states = list(states) + ["Not run yet"] * 6
    return tuple(CheckRow(one.key, state, f"{state}.", None, None, (), "")
                 for one, state in zip(check_catalogue.CHECKS, states))


def _expected(states, *, posterior: bool, chi: bool) -> dict:
    """What the headline, its sentence and the summary say of six deciding states, worked out here from the states
    alone."""
    names = [one.name for one in check_catalogue.CHECKS[:6]]
    applies = [state != "Does not apply" for state in states]
    passed = states.count("Passed")
    trained_without = posterior and not chi
    of = sum(applies) if trained_without else 6
    head = (f"{passed} of {of} deciding checks passed; {6 - of} do not apply to this posterior" if trained_without
            else f"{passed} of 6 deciding checks passed")
    failed = [name for name, state in zip(names, states) if state == "Failed"]
    closer = [name for name, state in zip(names, states) if state == "Look closer"]
    still = sum(1 for state, apply in zip(states, applies) if apply and state != "Passed")
    if failed:
        sentence = f"Failed: {_set_off(failed, 'and')}."
    elif closer:
        sentence = f"Look closer: {_set_off(closer, 'and')}."
    elif not posterior:
        sentence = ("Three of the six do not apply to a posterior trained without the frequency response." if not chi
                    else "The other four are made after simulating and after the fit.")
    elif still:
        sentence = (f"Inference can be run now; {still} deciding checks are still open." if still > 1
                    else "Inference can be run now; 1 deciding check is still open.")
    else:
        sentence = ("This posterior has passed every deciding check that applies to it." if trained_without
                    else "This posterior has passed every deciding check.")
    waiting = sum(state in ("Waiting for a posterior", "Waiting for the simulations") for state in states)
    second = (f"{len(failed)} failed" if failed else f"{len(closer)} to look closer at" if closer
              else ("1 waits for step 3" if waiting == 1 else f"{waiting} wait for step 3") if waiting
              else f"{states.count('Not run yet')} not run yet" if "Not run yet" in states else "")
    return {"headline": head, "sentence": sentence, "passed": passed, "of": of, "failed": bool(failed),
            "look_closer": bool(closer), "open": bool(still), "can_check": True, "second_line": second}


def _set_off(names, last: str) -> str:
    """Checks' ``names`` as the headline's sentence names them: each set off in quotes, joined by commas and ``last``
    ("and", or "or") before the last."""
    quoted = [f"'{name}'" for name in names]
    return f"{', '.join(quoted[:-1])} {last} {quoted[-1]}" if len(quoted) > 1 else "".join(quoted)


def _with_never(states):
    """``_rows_of`` with the rows no run can pass for the posterior in use given their reasons: the comparison not
    compared, and the input use and the identifiability not run as a posterior trained without what they read."""
    reasons = {"input_use": check_lineage.NO_SIMULATIONS_TEXT, "identifiability": check_lineage.NO_ROTATION_TEXT}
    made = []
    for row in _rows_of([state if state != "never" else "Not run yet" for state in states]):
        never = row.key in check_catalogue.DECIDING and states[check_catalogue.DECIDING.index(row.key)] == "never"
        unread = row.key == "comparison" and states[check_catalogue.DECIDING.index(row.key)] == "unread"
        if (never or unread) and row.key == "comparison":
            row = CheckRow(row.key, "Not compared", "Not compared.", None, None, (), "")
        elif never:
            row = CheckRow(row.key, row.state, row.line, None, None, (), reasons[row.key])
        made.append(row)
    return tuple(made)


def _never_cases():
    """Every combination of the deciding states a posterior with the frequency response can hold, a check no run can
    pass among the comparison's, the input use's and the identifiability's states."""
    open_ = _OPEN_STATES
    for states in itertools.product(open_, open_, (*open_, "never"), open_, (*open_, "never"), (*open_, "never")):
        yield list(states)


def _expected_never(states) -> dict:
    """What the headline, its sentence and the summary say of six deciding states of a posterior trained with the
    frequency response, among them "never" for a check no run can pass for it, worked out here from the states alone:
    such a check is not passed, counts in the six, holds nothing open, is named in the sentence once nothing failed or
    needs a closer look, and is counted last on the second line."""
    names = [one.name for one in check_catalogue.CHECKS[:6]]
    passed = states.count("Passed")
    failed = [name for name, state in zip(names, states) if state == "Failed"]
    closer = [name for name, state in zip(names, states) if state == "Look closer"]
    never = [name for name, state in zip(names, states) if state == "never"]
    still = sum(1 for state in states if state not in ("Passed", "never"))
    opened = ("" if not still else "Inference can be run now; 1 deciding check is still open." if still == 1
              else f"Inference can be run now; {still} deciding checks are still open.")
    named = _set_off(never, "or")
    if failed:
        sentence = f"Failed: {_set_off(failed, 'and')}."
    elif closer:
        sentence = f"Look closer: {_set_off(closer, 'and')}."
    elif opened and never:
        sentence = f"{opened} No run can pass {named} for this posterior."
    elif opened:
        sentence = opened
    elif never:
        sentence = f"Inference can be run now; no run can pass {named} for this posterior."
    else:
        sentence = "This posterior has passed every deciding check."
    second = (f"{len(failed)} failed" if failed else f"{len(closer)} to look closer at" if closer
              else f"{states.count('Not run yet')} not run yet" if "Not run yet" in states
              else f"{len(never)} that no run can pass" if never else "")
    return {"headline": f"{passed} of 6 deciding checks passed", "sentence": sentence, "passed": passed, "of": 6,
            "failed": bool(failed), "look_closer": bool(closer), "open": bool(still), "can_check": True,
            "second_line": second, "cannot_pass": len(never)}


def _cases():
    """Every combination of the deciding states a posterior can hold, with the frequency response and without, and the
    ones with no posterior."""
    for states in itertools.product(_OPEN_STATES, repeat=6):
        yield list(states), True, True
    for states in itertools.product(_OPEN_STATES, repeat=3):
        yield ["Does not apply"] * 3 + list(states), True, False
    for states in itertools.product(_OPEN_STATES, repeat=2):
        yield list(states) + ["Waiting for the simulations"] + ["Waiting for a posterior"] * 3, False, True
    yield ["Does not apply"] * 3 + ["Waiting for a posterior"] * 3, False, False


def test_the_headline_over_every_combination_of_states():
    """For every combination of the six deciding states, with a posterior trained with the frequency response, one
    trained without it, and with none, and for every combination with a check no run can pass among them, or with the
    comparison not compared because its counts could not be read, which holds the step open, the headline,
    its sentence and every field of the summary are what the rules give from the states alone: n of 6, or n of 3 with
    the three that do not apply said for a posterior trained without it; the first sentence that applies; and the first
    count of the second line."""
    seen = 0
    for states, posterior, chi in _cases():
        held = _held(posterior=POSTERIOR if posterior else None, chi=chi)
        rows = _rows_of(states)
        want = _expected(states, posterior=posterior, chi=chi)
        said = check_lineage.summary(rows, held=held)
        assert check_lineage.headline(rows, held=held) == (want["headline"], want["sentence"]), (states, posterior, chi)
        assert {name: getattr(said, name) for name in want} == want, (states, posterior, chi)
        seen += 1
    for states in _never_cases():
        rows, held, want = _with_never(states), _held(), _expected_never(states)
        said = check_lineage.summary(rows, held=held)
        assert check_lineage.headline(rows, held=held) == (want["headline"], want["sentence"]), states
        assert {name: getattr(said, name) for name in want} == want, states
        seen += 1
        if states[2] != "never":
            continue
        # The same comparison not compared because the set's counts could not be read: a reading may lift that, so it
        # holds the step open, as a check still to pass.
        unread = [*states[:2], "unread", *states[3:]]
        rows, held, want = _with_never(unread), _held(set_counts=None), _expected_never(unread)
        said = check_lineage.summary(rows, held=held)
        assert check_lineage.headline(rows, held=held) == (want["headline"], want["sentence"]), unread
        assert {name: getattr(said, name) for name in want} == want, unread
        seen += 1
    assert seen == 4 ** 6 + 4 ** 3 + 4 ** 2 + 1 + 4 * 4 * 5 * 4 * 5 * 5 + 4 * 4 * 4 * 5 * 5
    nothing = check_lineage.rows(_held(prior=None), (), ())
    said = check_lineage.summary(nothing, held=_held(prior=None))
    assert {row.state for row in nothing} == {"Waiting for a prior"}
    assert (said.headline, said.sentence, said.can_check, said.second_line) == (
        "0 of 6 deciding checks passed", "Nothing can be checked yet. Build or load a prior in step 2.", False, "")


def test_the_headlines_sentence_is_the_first_that_applies():
    """The seven sentences under the headline, each where it is the first that applies: with no prior, any failed
    (named in the list's order, each set off in quotes, "and" before the last), any to look closer at (the same way),
    three that do not apply with no posterior, no posterior, a check still open (one, and several), and every one that
    applies passed (of six, and of three)."""
    def sentence(states, **over):
        held = _held(**over)
        return check_lineage.headline(_rows_of(states), held=held)[1]

    six = ["Passed"] * 6
    assert sentence(six, prior=None) == "Nothing can be checked yet. Build or load a prior in step 2."
    assert sentence(["Failed", "Passed", "Passed", "Failed", "Look closer", "Passed"]) == (
        "Failed: 'Frequency band' and 'Calibration'.")
    assert sentence(["Failed", "Failed", "Passed", "Failed", "Passed", "Passed"]) == (
        "Failed: 'Frequency band', 'Unusable driven recordings: audit' and 'Calibration'.")
    assert sentence(["Passed", "Look closer", "Passed", "Passed", "Passed", "Not run yet"]) == (
        "Look closer: 'Unusable driven recordings: audit'.")
    assert sentence(["Passed", "Passed", "Look closer", "Passed", "Passed", "Not run yet"]) == (
        "Look closer: 'Unusable driven recordings: simulation set against the audit'.")
    assert sentence(["Does not apply"] * 3 + ["Waiting for a posterior"] * 3, posterior=None, chi=False) == (
        "Three of the six do not apply to a posterior trained without the frequency response.")
    assert sentence(["Passed", "Not run yet", "Waiting for the simulations"] + ["Waiting for a posterior"] * 3,
                    posterior=None) == "The other four are made after simulating and after the fit."
    assert sentence(["Passed"] * 5 + ["Not run yet"]) == "Inference can be run now; 1 deciding check is still open."
    assert sentence(["Passed"] * 4 + ["Not compared", "Not run yet"]) == (
        "Inference can be run now; 2 deciding checks are still open.")
    assert sentence(six) == "This posterior has passed every deciding check."
    assert sentence(["Does not apply"] * 3 + ["Passed"] * 3, chi=False) == (
        "This posterior has passed every deciding check that applies to it.")


def test_a_check_no_run_can_pass_is_set_off_in_quotes_where_the_sentence_names_it():
    """The headline's sentence names a deciding check that no run can pass for the posterior in use in passing, set off
    in quotes as the window sets off a name inside a sentence, so that the sentence reads: one alone, two joined by
    "or", three with commas and "or" before the last. The checks that failed or need a closer look are set off the same
    way, "and" before the last."""
    def sentence(states):
        return check_lineage.headline(_with_never(states), held=_held())[1]

    assert sentence(["Passed", "Passed", "Passed", "Passed", "never", "Not run yet"]) == (
        "Inference can be run now; 1 deciding check is still open. No run can pass 'Use of each part of the input' "
        "for this posterior.")
    assert sentence(["Passed", "Passed", "Passed", "Passed", "never", "never"]) == (
        "Inference can be run now; no run can pass 'Use of each part of the input' or 'Identifiability of the "
        "posterior' for this posterior.")
    assert sentence(["Passed", "Passed", "never", "Passed", "never", "never"]) == (
        "Inference can be run now; no run can pass 'Unusable driven recordings: simulation set against the audit', "
        "'Use of each part of the input' or 'Identifiability of the posterior' for this posterior.")
    assert sentence(["Failed", "Passed", "never", "Failed", "never", "Passed"]) == (
        "Failed: 'Frequency band' and 'Calibration'.")


def test_the_summarys_second_line_counts_the_first_that_applies():
    """The second line says the first of what failed, what to look closer at, what waits for step 3 and what is not run
    yet, counted; a check waiting for the audit is not run yet, one not compared is none of them; and none, nothing."""
    def second(states, **over):
        return check_lineage.summary(_rows_of(states), held=_held(**over)).second_line

    assert second(["Failed", "Look closer", "Failed", "Not run yet", "Passed", "Passed"]) == "2 failed"
    assert second(["Look closer", "Passed", "Passed", "Not run yet", "Passed", "Passed"]) == "1 to look closer at"
    assert second(["Passed", "Not run yet", "Waiting for the simulations"] + ["Waiting for a posterior"] * 3,
                  posterior=None) == "4 wait for step 3"
    assert second(["Does not apply"] * 3 + ["Waiting for a posterior"] * 3, posterior=None, chi=False) == (
        "3 wait for step 3")
    assert second(["Passed", "Passed", "Waiting for the audit", "Not run yet", "Passed", "Passed"]) == "2 not run yet"
    assert second(["Passed", "Passed", "Not compared", "Passed", "Passed", "Passed"]) == "1 that no run can pass"
    assert second(["Passed"] * 6) == ""


# ── the comparison after simulating ──
_UNUSABLE, _TOTAL = 57_703_562, 143_831_040
_SHARE = _UNUSABLE / _TOTAL


@pytest.mark.parametrize("points, state", [(2.2, "Passed"), (2.99, "Passed"), (3.01, "Look closer"),
                                           (3.8, "Look closer"), (4.99, "Look closer"), (5.01, "Failed"),
                                           (5.2, "Failed"), (-3.8, "Look closer"), (-5.2, "Failed")])
def test_the_comparison_bands_from_the_counts(points, state):
    """The simulation set's share is taken from its two counts, never from the share rounded to one decimal: within 3
    points of the audit is fine, up to 5 a reason to look closer, beyond 5 the advice is to stop, on either side."""
    compared = check_readings.compare(unusable=_UNUSABLE, total=_TOTAL, scope=WHOLE, audit_fraction=_SHARE - points / 100,
                                      batches=10_000)
    assert compared.state == state
    assert compared.difference == pytest.approx(abs(points), abs=1e-9)
    assert check_readings.compare(unusable=_UNUSABLE, total=_TOTAL, scope=PROCESS, audit_fraction=_SHARE - points / 100,
                                  batches=10_000).state == state, "the scope of a set that is not kept is the whole set"


def test_the_comparisons_sentences_and_messages_are_the_windows():
    """Each band's sentence for the run's health row and the check, and its message: none within 3 points; to look
    closer at, the difference; beyond 5, the advice to stop, in the words of a fit saved after every epoch, or of a
    training that keeps no simulation set. A difference just above a limit is never said as the limit."""
    def at(points, **more):
        return check_readings.compare(unusable=_UNUSABLE, total=_TOTAL, scope=WHOLE,
                                      audit_fraction=_SHARE - points / 100, batches=10_000, **more)

    assert (at(2.2).sentence, at(2.2).message) == (
        "Unusable driven recordings 40.1 %. The audit read 37.9 %; within 3 points is fine.", "")
    assert (at(3.8).sentence, at(3.8).message) == (
        "Unusable driven recordings 40.1 %. The audit read 36.3 %; they differ by 3.8 points; up to 5 is a reason to "
        "look closer.",
        "The simulation set and the audit differ by 3.8 points. Look closer before leaving the fit to run: step 4, "
        "Checks, shows the per-batch figures of both.")
    assert (at(5.2).sentence, at(5.2).message) == (
        "Unusable driven recordings 40.1 %. The audit read 34.9 %; they differ by 5.2 points; beyond 5 the advice is to "
        "stop.",
        "The advice is to stop the fit and find out why. The fit is saved after every epoch, so a stop keeps it and "
        "loses at most the epoch in progress; the training can be resumed later.")
    assert at(5.2, kept_set=False).message == (
        "The advice is to stop the fit and find out why. This training keeps no simulation set, so a stop loses its "
        "simulations and its fit.")
    assert "differ by 3.01 points" in at(3.01).sentence and "differ by 5.01 points" in at(5.01).sentence
    assert "differ by 3.04 points" in at(3.04).sentence


def test_the_comparison_at_the_edges_of_its_counts():
    """Nothing counted, a total of nought or one that reads "none counted", says so and compares nothing; a count of
    part of the set says which batches it covers and which were saved without their counts; no audit says there is
    none to compare with; an audit made at fewer than its usual batches counts for nothing, so the check waits for the
    audit; and nothing handed in raises, nor divides by nought."""
    none = check_readings.compare(unusable=0, total=0, scope=WHOLE, audit_fraction=0.379)
    assert (none.state, none.sentence, none.message, none.difference) == (
        "Not compared", "Not compared: no driven recordings were counted.",
        "Not compared: no driven recordings were counted.", None)
    from tests._runs import masked_line, masked_none, scope_part
    text = f"10:01:02 info [chi] something else\n10:01:03 info {masked_none(WHOLE)}\n"
    assert check_readings.first_masked(text) == (0, 0, 0, WHOLE)
    unusable, total, batches, scope = check_readings.first_masked(
        f"10:01:03 info {masked_line(9_600, 24_000, 240, scope_part(760))}\n10:05:00 info "
        f"{masked_line(1, 10, 1, PROCESS)}\n")
    part = check_readings.compare(unusable=unusable, total=total, scope=scope, audit_fraction=0.379, batches=batches)
    assert (part.state, part.sentence) == (
        "Not compared", "Not compared: the count covers 240 batches, not the whole simulation set; the first 760 were "
        "saved without their counts.")
    for counted in ((0, 0, 0, WHOLE), (unusable, total, batches, scope)):
        alone = check_readings.compare(unusable=counted[0], total=counted[1], scope=counted[3], audit_fraction=None,
                                       batches=counted[2])
        assert alone.state == "Not compared", f"no audit was said of counts that compare nothing: {alone}"
    waiting = check_readings.compare(unusable=_UNUSABLE, total=_TOTAL, scope=WHOLE, audit_fraction=None,
                                     prior_words="the prior retrain_prior")
    assert (waiting.state, waiting.sentence, waiting.difference) == (
        "Waiting for the audit", "There is no audit of the prior retrain_prior to compare with. The simulation set holds "
        "40.1 % unusable driven recordings. Run the audit in step 4, Checks, when this run has ended.", None)
    small = _record("audit", num_runs=12)
    rows = check_lineage.rows(_held(set_counts=(_UNUSABLE, _TOTAL, 10_000, WHOLE)), [small], ())
    assert (_row(rows, "audit").state, _row(rows, "comparison").state) == ("Not run yet", "Waiting for the audit")
    for odd in (dict(unusable=None, total=None, scope=None, audit_fraction=None),
                dict(unusable=1, total=-5, scope=WHOLE, audit_fraction=0.3),
                dict(unusable=True, total=True, scope=WHOLE, audit_fraction=True),
                dict(unusable=3, total=10, scope=7, audit_fraction="0.3"),
                dict(unusable=3, total=10, scope="", audit_fraction=0.3, batches=None)):
        assert check_readings.compare(**odd).state in check_readings.STATES, odd
    assert check_readings.first_masked(None) is None and check_readings.first_masked("no total here") is None


def test_an_accepted_difference_reads_passed_with_its_words():
    """A difference to look closer at that was accepted reads "Passed", its sentence saying what was accepted and when,
    with no message; an acceptance with no moment is none, and a difference beyond 5 is never turned by one."""
    when = datetime(2026, 10, 3, 9, 14).astimezone()

    def at(points, accepted):
        return check_readings.compare(unusable=_UNUSABLE, total=_TOTAL, scope=WHOLE, audit_fraction=_SHARE - points / 100,
                                      accepted=accepted)

    for moment in (when, when.isoformat()):
        taken = at(3.8, {"at": moment})
        assert (taken.state, taken.sentence, taken.message) == (
            "Passed", "Unusable driven recordings 40.1 %. The audit read 36.3 %; they differ by 3.8 points; up to 5 is a "
            "reason to look closer. A difference of 3.8 points was accepted on 3 Oct 2026, 09:14.", ""), moment
    assert at(3.8, {}).state == at(3.8, {"at": "not a moment"}).state == "Look closer"
    assert at(5.2, {"at": when}).state == "Failed"


def test_check_three_reads_only_the_counts_that_are_there():
    """The comparison after simulating, before a training has written it: with no posterior in use it waits for the
    simulations unless the newest training of the prior in use says how it compared; with a posterior it compares the
    counts the reading found against the audit that counts, says it could not read them when none were found, says a
    count of part of the set is not compared, and does not apply without the frequency response. No "Passed" or
    "Failed" comes from counts that are not there."""
    audit = _record("audit")
    rows = check_lineage.rows(_held(posterior=None), [audit], ({"word": "Training", "health": {"failed": 0}},))
    assert _row(rows, "comparison").state == "Waiting for the simulations"
    written = {"word": "Training", "settings": {"prior": PRIOR}, "health": {"comparison": {"state": "Look closer"}}}
    other = {"word": "Training", "settings": {"prior": OTHER_PRIOR}, "health": {"comparison": {"state": "Passed"}}}
    assert _row(check_lineage.rows(_held(posterior=None), [audit], (written, other)), "comparison").state == (
        "Look closer"), "the newest training of another prior was read"
    found = _row(check_lineage.rows(_held(set_counts=(8_412, 22_144, 100, WHOLE)), [audit], ()), "comparison")
    assert (found.state, found.when, found.line) == ("Passed", _at(3, 9, 0), f"Passed, {_said(_at(3, 9, 0))}.")
    found = _row(check_lineage.rows(_held(set_counts=(9_700, 22_144, 100, WHOLE)), [audit], ()), "comparison")
    assert found.state == "Failed"
    for counts, line in ((None, "Not compared: the counts of unusable driven recordings could not be read."),
                         ((0, 0, 0, WHOLE), "Not compared: no driven recordings were counted."),
                         ((900, 2_200, 10, check_readings_part()), "Not compared: the count covers 10 batches, not the "
                          "whole simulation set; the first 90 were saved without their counts.")):
        found = _row(check_lineage.rows(_held(set_counts=counts), [audit], ()), "comparison")
        assert (found.state, found.line, found.when) == ("Not compared", line, None), counts
    waiting = _row(check_lineage.rows(_held(set_counts=(8_412, 22_144, 100, WHOLE)), [], ()), "comparison")
    assert (waiting.state, waiting.when, waiting.line) == ("Waiting for the audit", None, "Waiting for the audit."), (
        "the comparison after simulating was dated while it waits for the audit")
    assert _row(check_lineage.rows(_held(chi=False), [audit], ()), "comparison").state == "Does not apply"
    for counts in (None, (0, 0, 0, WHOLE), (900, 2_200, 10, check_readings_part())):
        for records in ([audit], [], [_record("audit", masked_fraction=0.5)]):
            state = _row(check_lineage.rows(_held(set_counts=counts), records, ()), "comparison").state
            assert state not in ("Passed", "Failed"), (counts, records)


def check_readings_part() -> str:
    from tests._runs import scope_part
    return scope_part(90)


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


def test_the_least_sizes_are_the_engines_usual_sizes():
    """Each least size and threshold a record is judged by is the engine's own usual value: the calibration's datasets
    and operating points, which the stage takes from the settings when its argument is left at None, and its samples,
    the frequency band's simulations per point and thresholds, the audit's simulations in each batch, and the
    input-use check's simulations and points, each the default of its stage's argument."""
    from core import config, orchestrator
    from core.diagnostics.ablation import channel_ablation
    from core.diagnostics.probes import probe_band, probe_mask
    from tests._fixtures import code_only
    calibration = inspect.signature(orchestrator.validate_calibration.__wrapped__
                                    if hasattr(orchestrator.validate_calibration, "__wrapped__")
                                    else orchestrator.validate_calibration).parameters
    assert (calibration["n_cal"].default, calibration["cal_n_scales"].default) == (None, None)
    code = code_only(orchestrator.validate_calibration)
    assert "SBC_N_CAL if n_cal is None else n_cal" in code and "CAL_N_SCALES if cal_n_scales is None" in code
    assert (check_readings.CALIBRATION_LEAST_DATASETS, check_readings.CALIBRATION_LEAST_POINTS) == (
        config.SBC_N_CAL, config.CAL_N_SCALES) == (2000, 200)
    assert check_readings.CALIBRATION_LEAST_SAMPLES == calibration["num_posterior_samples"].default == 1000
    band = inspect.signature(probe_band).parameters
    assert (check_readings.BAND_LEAST_REPEATS, check_readings.BAND_CV_MAX, check_readings.BAND_SNR_MIN,
            check_readings.BAND_SUP_MIN, check_readings.BAND_PEAK_WINDOW) == tuple(
        band[name].default for name in ("repeats", "cv_max", "snr_min", "sup_min", "peak_window")) == (
        24, 0.2, 3.0, 0.5, 0.1)
    assert band["phase_max"].default is None
    assert check_readings.AUDIT_LEAST_PER_BATCH == inspect.signature(probe_mask).parameters["run_size"].default == 32
    ablation = inspect.signature(channel_ablation).parameters
    assert (check_readings.INPUT_USE_LEAST_ROWS, check_readings.INPUT_USE_LEAST_SWEEP) == (
        ablation["rows"].default, ablation["n_sweep"].default) == (200_000, 33)


_FRESH = """
import importlib
import sys
importlib.import_module(sys.argv[1])
from datetime import datetime, timezone
from core.gui import check_catalogue, check_lineage, check_readings
whole = check_readings.WHOLE_SET_SCOPES[0]
held = check_lineage.Held(prior="p", posterior="q", posterior_prior="p", simulation="s", chi=True, config=None,
                          configured=None, rotated=False, narrowed=False, nadrowski=True, forcing=False,
                          pair_refused="no", set_counts=(1, 4, 1, whole), set_done=True, prior_words="the prior p",
                          posterior_words="the posterior q")
manifest = {"kind": "calibration", "id": "20261003T120000", "created": datetime(2026, 10, 3, tzinfo=timezone.utc).isoformat(),
            "parents": {"posterior": "q", "prior": "p"},
            "body": {"results": {"n_cal": 40, "cal_n_scales": 200, "num_posterior_samples": 1000,
                                 "verdict": {"passed": True}}}}
records = (check_lineage.RecordRead("x", manifest), check_lineage.RecordRead("y", {}))
history = ({"word": "Training", "check": {"key": "timing"}, "outcome": "finished", "started": "2026-10-03T12:00:00+00:00"},)
for one in (held, check_lineage.Held(**{**held.__dict__, "prior": None}),
            check_lineage.Held(**{**held.__dict__, "posterior": None, "chi": False})):
    rows = check_lineage.rows(one, records, history)
    check_lineage.summary(rows, held=one)
    check_lineage.pre_run_fact(rows)
    check_lineage.pre_run_question(rows)
for key in ("band", "audit", "calibration", "input_use", "identifiability", "pin_down"):
    check_readings.read(key, {"body": {}})
for scope in (whole, "part"):
    for fraction in (None, 0.2, 0.3, 0.9):
        check_readings.compare(unusable=1, total=4, scope=scope, audit_fraction=fraction, accepted={"at": "x"})
check_readings.first_masked("10:00:00 info [chi] masked probes: none counted, " + whole)
check_lineage.read_records(None)
check_lineage.read_text("no folder here")
check_catalogue.entry("band")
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


def test_a_manifest_that_cannot_be_read_is_passed_over_and_said(tmp_path):
    """Every check record of the store is read, each manifest once by its folder: one torn, and one whose folder holds
    no manifest, are kept by their folders with nothing read, so that they can be said, and never count; the others are
    read whole; the rows raise nothing. A record's text is read by its folder, and one that is not there is None."""
    from core.artifacts import ArtifactStore
    from tests._fixtures import check_results, write_calibration, write_diagnostic
    store = ArtifactStore(tmp_path / "Artifacts")
    good = write_calibration(store, None, posterior=POSTERIOR, prior=PRIOR)
    write_diagnostic(store, None, diagnostic="probes", variant="mask", parents={"prior": PRIOR},
                     **check_results("audit"))
    torn = write_calibration(store, None, posterior=POSTERIOR, prior=PRIOR,
                             results=check_results("calibration", passed=False)["results"])
    torn_folder = store.path("calibration", torn)
    (torn_folder / "manifest.json").write_bytes(b'{"kind": "calibration", "id": ')
    (store.kind_dir("diagnostic") / "an_empty_folder").mkdir()
    records = check_lineage.read_records(store)
    assert len(records) == 4
    read = [record for record in records if record.manifest]
    assert sorted(record.manifest["kind"] for record in read) == ["calibration", "diagnostic"]
    said = sorted(Path(record.folder).name for record in records if not record.manifest)
    assert said == sorted(["an_empty_folder", torn_folder.name]), said
    rows = check_lineage.rows(_held(), records, ())
    assert _row(rows, "calibration").state == "Passed" and _row(rows, "calibration").record.manifest["id"] == good
    assert check_lineage.read_text(str(tmp_path / "nowhere")) is None
    assert json.loads(check_lineage.read_text(str(store.path("calibration", good)), "manifest.json"))["id"] == good
    assert check_lineage.read_records(store, kinds=("not a kind",)) == ()


def test_each_check_that_cannot_apply_or_run_says_why():
    """A check that cannot apply reads "Does not apply" with its reason, and one that waits says what for: the first
    three without the frequency response; what the observations pin down for another model and, without the frequency
    response, without a forcing section; the drive study without one; identifiability across the prior with the
    frequency response; the checks of a posterior with none; the input use of a posterior trained without its
    simulations and the identifiability of one trained without the rotation, which read "Not run yet"; and with no
    prior every row waits for one."""
    rows = check_lineage.rows(_held(chi=False, forcing=True), (), ())
    assert [(row.state, row.reason) for row in rows[:3]] == [("Does not apply",
                                                              "Applies only with the frequency response.")] * 3
    rows = check_lineage.rows(_held(nadrowski=False), (), ())
    assert (_row(rows, "pin_down").state, _row(rows, "pin_down").reason) == (
        "Does not apply", "Applies only to the Nadrowski model.")
    rows = check_lineage.rows(_held(chi=False, forcing=False), (), ())
    assert [(_row(rows, key).state, _row(rows, key).reason) for key in ("pin_down", "drive_study", "across_prior")] == [
        ("Does not apply", "Needs a bounds file with a forcing section.")] * 3
    assert _row(check_lineage.rows(_held(), (), ()), "across_prior").reason == "Does not apply with the frequency response."
    rows = check_lineage.rows(_held(posterior=None, chi=False), (), ())
    assert [(_row(rows, key).state, _row(rows, key).reason) for key in ("calibration", "input_use", "identifiability",
                                                                         "fixed_number", "across_prior")] == [
        ("Waiting for a posterior", "Needs a posterior: train one in step 3, or load a saved one.")] * 5
    rows = check_lineage.rows(_held(simulation=None, rotated=False), (), ())
    assert (_row(rows, "input_use").state, _row(rows, "input_use").line) == (
        "Not run yet", "Not run yet. This posterior was trained without keeping its simulations, and this check reads "
                       "them.")
    assert (_row(rows, "identifiability").state, _row(rows, "identifiability").line) == (
        "Not run yet", "Not run yet. This posterior was trained without the rotation, so there are no directions to "
                       "read.")
    assert _row(check_lineage.rows(_held(pair_refused="the engine's sentence"), (), ()), "calibration").reason == (
        "The prior in use is not the one this posterior was trained on, and that prior is no longer in Records.")
    assert {(row.state, row.reason) for row in check_lineage.rows(_held(prior=None), (), ())} == {
        ("Waiting for a prior", "Needs a prior: build or load one in step 2.")}


def test_the_informing_checks_and_the_tools_read_done_from_their_own_records():
    """What the observations pin down and the drive study count by the configuration in use, the calibration at fixed
    numbers and identifiability across the prior by the posterior; the timing and the card test read "Done" from the
    newest run of each in the history that finished, dated by its start; each else reads "Not run yet", and none ever
    reads "Passed" or "Failed"."""
    records = [_record("pin_down", created=_at(5)), _record("drive_study", created=_at(6)),
               _record("fixed_number", created=_at(7)), _record("across_prior", created=_at(8))]
    histories = ({"word": "Check", "check": {"key": "timing"}, "outcome": "finished", "started": _at(9).isoformat()},
                 {"word": "Check", "check": {"key": "card_test"}, "outcome": "failed", "started": _at(10).isoformat()},
                 {"word": "Check", "check": None, "outcome": "finished", "started": _at(11).isoformat()})
    rows = check_lineage.rows(_held(chi=False), records, histories)
    assert [(_row(rows, key).state, _row(rows, key).when) for key in
            ("pin_down", "timing", "fixed_number", "card_test", "drive_study", "across_prior")] == [
        ("Done", _at(5)), ("Done", _at(9)), ("Done", _at(7)), ("Not run yet", None), ("Done", _at(6)), ("Done", _at(8))]
    twice = (histories[0], {"word": "Check", "check": {"key": "timing"}, "outcome": "finished",
                            "started": _at(12).isoformat()})
    assert _row(check_lineage.rows(_held(chi=False), records, twice), "timing").when == _at(12), "an older run decided"
    elsewhere = check_lineage.rows(_held(chi=False, config={**CONFIG, "model": "HOPF"}, posterior=OTHER_POSTERIOR),
                                   records, ())
    assert [_row(elsewhere, key).state for key in ("pin_down", "fixed_number", "drive_study", "across_prior")] == [
        "Not run yet"] * 4


def test_each_earlier_run_says_its_cell_its_number_and_why_it_does_not_count():
    """A check's earlier runs, newest first, each say what it read and when: a frequency band its cell, so that the runs
    of two cells are told apart; one judged with other thresholds, and an audit at a fixed number of driven recordings,
    that it does not count; a calibration repeated at fixed numbers how many driven recordings it held, or that they
    were mixed as in training. Each is looked for among its own check's records: a record of another kind with the same
    id is not read for it."""
    from tests._fixtures import check_results
    band, audit = check_results("band"), check_results("audit")
    other = {**band, "settings": {**band["settings"], "cv_max": 0.3}}
    fixed = {**audit, "settings": {**audit["settings"], "chi_k_fixed": 4}}
    records = [_record("band", created=_at(13, 9, 0), cell="Models/nadrowski/cells/a.txt"),
               _record("band", created=_at(12, 9, 0), cell="Models/nadrowski/cells/b.txt"),
               _record("band", created=_at(11, 9, 0), cell="Models/nadrowski/cells/a.txt", body=other),
               _record("audit", created=_at(13, 9, 0)), _record("audit", created=_at(12, 9, 0), body=fixed),
               _record("fixed_number", created=_at(13, 9, 0)),
               _record("fixed_number", created=_at(12, 9, 0), chi_k_fixed=4)]
    rows = {row.key: row for row in check_lineage.rows(_held(), records, ())}

    def lines(key):
        return check_lineage.earlier_lines(rows[key], records)

    assert lines("band") == (f"Passed, {_said(_at(12, 9, 0))}; cell b",
                             f"Run with other thresholds, {_said(_at(11, 9, 0))}; does not count; cell a"), lines("band")
    assert lines("audit") == (f"Run at a fixed number of driven recordings, {_said(_at(12, 9, 0))}; does not count",)
    assert lines("fixed_number") == (f"Done, {_said(_at(12, 9, 0))}; with 4 driven recordings",), lines("fixed_number")
    use = [_record("input_use", created=_at(13, 9, 0)), _record("input_use", created=_at(12, 9, 0), ident="shared"),
           _record("calibration", created=_at(12, 9, 0), ident="shared", passed=False)]
    row = _row(check_lineage.rows(_held(), use, ()), "input_use")
    assert check_lineage.earlier_lines(row, use) == (f"Passed, {_said(_at(12, 9, 0))}",), "another kind's record was read"


# ── before a training ──
def test_the_pre_run_fact_for_each_state():
    """"Before you start" says "Fine." when the frequency band and the audit both passed, with their dates;
    "Information." when neither applies; else "Attention.", naming each that has not passed in the list's order, and
    after one failed that starting will ask first. It never blocks. The question a start asks is there only after one
    failed: its title and its other answer from the button's words, its text naming each that failed."""
    def rows(band, audit, *, band_at=_at(3, 14, 2), audit_at=_at(3, 14, 40)):
        made = []
        for key, state, when in (("band", band, band_at), ("audit", audit, audit_at)):
            made.append(CheckRow(key, state, "", when if state in ("Passed", "Look closer", "Failed") else None, None,
                                 (), ""))
        return tuple(made) + tuple(CheckRow(one.key, "Not run yet", "", None, None, (), "")
                                   for one in check_catalogue.CHECKS[2:])

    from core.gui.step_facts import Fact
    band_at, audit_at = _said(_at(3, 14, 2)), _said(_at(3, 14, 40))
    assert check_lineage.pre_run_fact(rows("Passed", "Passed")) == Fact(
        "fine", f"Frequency band: Passed, {band_at}. Unusable driven recordings: audit: Passed, {audit_at}.")
    assert check_lineage.pre_run_fact(rows("Does not apply", "Does not apply")) == Fact(
        "info", "The two pre-run checks do not apply: they need the frequency response.")
    assert check_lineage.pre_run_fact(rows("Passed", "Not run yet")) == Fact(
        "warn", "Unusable driven recordings: audit: Not run yet.")
    assert check_lineage.pre_run_fact(rows("Not run yet", "Not run yet")) == Fact(
        "warn", "Frequency band: Not run yet. Unusable driven recordings: audit: Not run yet.")
    assert check_lineage.pre_run_fact(rows("Failed", "Not run yet")) == Fact(
        "warn", f"Frequency band: Failed, {band_at}. Unusable driven recordings: audit: Not run yet. Starting will ask "
                "first.")
    assert check_lineage.pre_run_fact(rows("Look closer", "Passed")) == Fact(
        "warn", f"Frequency band: Look closer, {band_at}.")
    for band, audit in itertools.product(_OPEN_STATES + ("Does not apply", "Waiting for a prior"), repeat=2):
        assert check_lineage.pre_run_fact(rows(band, audit)).kind in ("fine", "info", "warn"), (band, audit)
        failed = "Failed" in (band, audit)
        assert (check_lineage.pre_run_question(rows(band, audit)) is not None) == failed, (band, audit)
    assert check_lineage.pre_run_question(rows("Failed", "Passed")) == (
        "Start training although a check failed?",
        f"Frequency band: Failed, {band_at}. Step 4, Checks, says why.", "Start training anyway")
    assert check_lineage.pre_run_question(rows("Failed", "Failed"), start="Continue from batch 236") == (
        "Continue from batch 236 although a check failed?",
        f"Frequency band: Failed, {band_at}. Unusable driven recordings: audit: Failed, {audit_at}. Step 4, Checks, "
        "says why.", "Continue from batch 236 anyway")


# ── the Checks list and a check's page ──


#: Each check's greyed button, as values: the check, what is in use that holds it there, the facts that grey it and
#: the words beside it.
_GREYED = {
    "the calibration with no posterior": (
        "calibration", dict(posterior=None), [("lock", "Needs a posterior: train one in step 3, or load a saved one.")],
        "Cannot start yet: needs a posterior."),
    "the calibration with the prior of another": (
        "calibration", dict(pair_refused="refused", posterior_prior_words="older_prior"),
        [("lock", "The prior in use is not the one this posterior was trained on (older_prior). Load it in step 2.")],
        "Cannot start yet: the prior in use is not the posterior's own."),
    "the calibration with the prior of another, its record gone": (
        "calibration", dict(pair_refused="refused"),
        [("lock", "The prior in use is not the one this posterior was trained on, and that prior is no longer in "
                  "Records.")],
        "Cannot start yet: the prior in use is not the posterior's own."),
    "the calibration with no prior": (
        "calibration", dict(prior=None), [("lock", "Needs a prior: build or load one in step 2, Prior.")],
        "Cannot start yet: needs a prior."),
    "the input use, trained without its simulations": (
        "input_use", dict(simulation=None),
        [("lock", "This posterior was trained without keeping its simulations, and this check reads them.")],
        "Cannot start: the posterior was trained without keeping its simulations."),
    "the identifiability, trained without the rotation": (
        "identifiability", dict(rotated=False),
        [("lock", "This posterior was trained without the rotation, so there are no directions to read.")],
        "Cannot start: the posterior was trained without the rotation."),
    "the frequency band without the frequency response": (
        "band", dict(chi=False), [("lock", "Applies only with the frequency response.")],
        "Cannot start: it applies only with the frequency response."),
    "the audit without the frequency response": (
        "audit", dict(chi=False), [("lock", "Applies only with the frequency response.")],
        "Cannot start: it applies only with the frequency response."),
    "what the observations pin down, of another model": (
        "pin_down", dict(nadrowski=False), [("lock", "Applies only to the Nadrowski model.")],
        "Cannot start: it applies only to the Nadrowski model."),
    "what the observations pin down, with no forcing and no frequency response": (
        "pin_down", dict(chi=False, forcing=False), [("lock", "Needs a bounds file with a forcing section.")],
        "Cannot start: the bounds file has no forcing section."),
    "the drive study with no forcing section": (
        "drive_study", dict(forcing=False), [("lock", "Needs a bounds file with a forcing section.")],
        "Cannot start: the bounds file has no forcing section."),
    "identifiability across the prior with the frequency response": (
        "across_prior", dict(), [("lock", "Does not apply with the frequency response.")],
        "Cannot start: it does not apply with the frequency response."),
    "identifiability across the prior with no forcing section": (
        "across_prior", dict(chi=False, forcing=False), [("lock", "Needs a bounds file with a forcing section.")],
        "Cannot start: the bounds file has no forcing section."),
    "the calibration repeated, with the prior of another": (
        "fixed_number", dict(pair_refused="refused", posterior_prior_words="older_prior"),
        [("lock", "The prior in use is not the one this posterior was trained on (older_prior). Load it in step 2.")],
        "Cannot start yet: the prior in use is not the posterior's own."),
    "the calibration, free to run": ("calibration", dict(), [], ""),
}


#: The words beside a check's greyed button for each reason, by the start of its sentence, and the lead they read alone:
#: a load lifts the first three; waiting lifts none of the others.
_BLOCK_WORDS = (("Needs a prior", "needs a prior", "Cannot start yet:"),
                ("Needs a posterior", "needs a posterior", "Cannot start yet:"),
                ("The prior in use is not", "the prior in use is not the posterior's own", "Cannot start yet:"),
                ("This posterior was trained without keeping", "the posterior was trained without keeping its simulations",
                 "Cannot start:"),
                ("This posterior was trained without the rotation", "the posterior was trained without the rotation",
                 "Cannot start:"),
                ("Applies only with", "it applies only with the frequency response", "Cannot start:"),
                ("Applies only to the Nadrowski", "it applies only to the Nadrowski model", "Cannot start:"),
                ("Needs a bounds file", "the bounds file has no forcing section", "Cannot start:"),
                ("Does not apply with", "it does not apply with the frequency response", "Cannot start:"))


@pytest.mark.parametrize("case", list(_GREYED))
def test_each_checks_button_is_greyed_with_the_reason_of_its_table(case):
    """Each check's button is greyed by the reason its row gives, each in its table's exact words: a block a load lifts,
    the prior, the posterior or the posterior's own prior, says "Cannot start yet:"; one that waiting will not lift, a
    posterior trained without what the check reads, a model, a kind of observation or a bounds file the check does not
    apply to, says "Cannot start:". The prior a posterior was trained on is named
    when the reading found its record, and said without its name when it is gone. Each reason has its own words beside
    the button, read alone after their lead. A live run is said first."""
    from core.gui.step_facts import reason_beside
    key, given, facts, beside = _GREYED[case]
    row = _row(check_lineage.rows(_held(**given), (), ()), key)
    made = check_lineage.button_facts(row)
    assert [(fact.kind, fact.sentence) for fact in made] == facts, made
    assert reason_beside(made, live=False, nothing_to_apply=False) == beside
    for fact in made:
        _start, words, lead = next(one for one in _BLOCK_WORDS if fact.sentence.startswith(one[0]))
        assert fact.blocks == words, (fact.sentence, fact.blocks)
        assert reason_beside((fact,), live=False, nothing_to_apply=False) == f"{lead} {words}.", fact
    assert reason_beside(made, live=True, nothing_to_apply=False) == "A run is live. Only one runs at a time."


def test_no_sentence_says_a_posterior_passed_below_every_check_that_applies():
    """STANDING. Over every combination of the deciding states, a check no run can pass among them: the headline's
    sentence says the posterior passed only when every deciding check that applies passed, and nothing below that
    says it, a check no run can pass included."""
    seen = 0
    for states in _never_cases():
        rows = _with_never(states)
        held = _held()
        _head, sentence = check_lineage.headline(rows, held=held)
        every = all(row.state in ("Passed", "Does not apply") for row in rows if row.key in check_catalogue.DECIDING)
        assert ("passed every deciding check" in sentence) == every, (states, sentence)
        seen += 1
    assert seen == 4 * 4 * 5 * 4 * 5 * 5
    for states, posterior, chi in _cases():
        rows = _rows_of(states)
        held = _held(posterior=POSTERIOR if posterior else None, chi=chi)
        _head, sentence = check_lineage.headline(rows, held=held)
        every = posterior and all(state in ("Passed", "Does not apply") for state in states)
        assert ("passed every deciding check" in sentence) == every, (states, posterior, chi, sentence)


# ── the forms and runs of the checks ──


def test_a_drafts_configuration_is_made_for_the_device_handed_and_else_as_before(monkeypatch):
    """The settings of step 1 make a configuration for the device a caller hands, as a check's own is made on the
    session configuration's; a caller that hands none, as every other does, leaves the device to the builder's own
    choice, as before."""
    from core import cli
    from core.gui.session import ConfigDraft
    handed = []
    monkeypatch.setattr(cli, "make_sim_config", lambda *args, **kwargs: handed.append(kwargs.get("hw", "none")))
    draft = ConfigDraft(model="NADROWSKI", experiment="")
    draft.make_config("bounds.txt")
    draft.make_config(bounds_dicts=({}, {}, {}))
    draft.make_config("bounds.txt", hw="the card")
    assert handed == [None, None, "the card"], handed


# ── the forms and runs of the informing checks and the tools ──


# ── the forms' rules, the audit's greying and the result's width ──


# ── the two checks that keep nothing but their result ──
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


def _a_posterior(created="2026-10-08T19:11:14+00:00", epochs=10):
    """What the training stage hands back, as a short fit reads it: the moment its record was made and its epochs."""
    return SimpleNamespace(manifest=SimpleNamespace(created=created, body={"training": {"epochs_trained": epochs}}))


def _said_at(text, moment) -> None:
    """``text`` said by the engine's logger as a record made at ``moment``, seconds since the epoch."""
    import logging
    logger = logging.getLogger("core")
    record = logger.makeRecord("core.SBI.pipeline", logging.INFO, __file__, 0, text, (), None)
    record.created = moment
    logger.handle(record)


@contextlib.contextmanager
def _a_store_of_its_own(tmp_path, made):
    """A store standing in for the scratch store, which ``made`` keeps."""
    from core.artifacts import ArtifactStore
    store = ArtifactStore(tmp_path / f"scratch_{len(made)}")
    made.append(store)
    yield store


def test_the_short_fit_hands_build_posterior_exactly_these_arguments(tmp_path, monkeypatch):
    """A short fit makes one call of the training stage, in the store it is handed: the configuration, the prior in use
    handed as the object, no record named and a new training; the batches, the simulations per batch and the network as
    handed, an epoch limit one less than its epochs, its simulations not kept, so that no saved set is read or written
    and no training is kept as it goes, and the figures' sink; nothing else. It hands back its result alone, with the
    press that started it, and names no record."""
    from core import orchestrator
    from core.gui import check_scratch
    seen, made = [], []
    monkeypatch.setattr(orchestrator, "build_posterior", lambda *args, **kwargs: (seen.append((args, kwargs)),
                                                                                  _a_posterior())[1])
    cfg, prior, sink = object(), object(), object()
    fit = check_scratch.short_fit(cfg, prior, num_runs=20, run_size_cap=512, epochs=10, hidden_features=256,
                                  num_transforms=10, press="a1b2", fig_sink=sink,
                                  store_factory=lambda: _a_store_of_its_own(tmp_path, made))
    (args, kwargs), = seen
    assert args == (cfg, prior, None, True) and args[1] is prior, args
    assert kwargs == {"store": made[0], "num_runs": 20, "run_size_cap": 512, "hidden_features": 256,
                      "num_transforms": 10, "max_num_epochs": 9, "checkpoint_every": 0, "resume": "auto",
                      "fig_sink": sink}, kwargs
    assert fit.check_result["press"] == "a1b2" and fit.check_result["network"] == [256, 10]
    assert [getattr(fit, part, None) for part in ("kind", "id", "name")] == [None, None, None]


def test_the_short_fits_span_runs_from_the_end_of_generation_to_the_posteriors_created(tmp_path, monkeypatch):
    """The span runs from the first record that ends the generation of the training's rows (the total of failed
    simulations, or of unusable driven recordings) to the moment the posterior's record was made; seconds per epoch is
    the span over the epochs trained, and the median epoch the median of the epochs' own seconds; the simulations are
    the budget's. A record not made gives no span, and no epoch trained no seconds per epoch: None, and nothing
    raises."""
    from core import orchestrator
    from core.gui import check_scratch
    from tests._runs import BUDGET, epoch_line, masked_line
    began = datetime(2026, 10, 8, 19, 10, 0, tzinfo=timezone.utc).timestamp()
    handed = {}

    def build(*_args, **_kwargs):
        _said_at(BUDGET, began - 600)
        _said_at("[patho] run total: 0 pathological of 40,960 simulated trajectories (0.0000%) -- 0 non-finite, 0 "
                 "exactly constant, 0 over 1e+15", began)
        _said_at(masked_line(410, 1000, 20, WHOLE), began + 1)
        for epoch, took in enumerate((7.0, 7.4, 9.0), start=1):
            _said_at(epoch_line(epoch, took=took), began + 10 * epoch)
        return handed["posterior"]
    monkeypatch.setattr(orchestrator, "build_posterior", build)

    def fit(**changed):
        handed["posterior"] = _a_posterior(**changed)
        return check_scratch.short_fit(None, None, num_runs=20, run_size_cap=512, epochs=10, hidden_features=256,
                                       num_transforms=10, store_factory=lambda: _a_store_of_its_own(tmp_path, []))
    made = fit(created="2026-10-08T19:11:14+00:00", epochs=10).check_result
    assert made == {"network": [256, 10], "simulations": 20_480_000, "epochs": 10, "span": pytest.approx(74.0),
                    "per_epoch": pytest.approx(7.4), "median_epoch": 7.4, "press": ""}, made
    assert fit(created=None, epochs=10).check_result | {"press": ""} == {
        **made, "span": None, "per_epoch": None}
    assert fit(created="2026-10-08T19:11:14+00:00", epochs=0).check_result["per_epoch"] is None


def _a_card_result(**seconds):
    """What the engine's card test hands back, as a card test reads it: each stage's seconds and the stages run."""
    seconds = seconds or {"prior": 118.0, "posterior": 150.0, "validate": 40.0, "infer": 28.0}
    return SimpleNamespace(seconds=seconds, stages_run=tuple(seconds), prior=object(), posterior=object())


def _card_run(at, outcome, *, seconds=None, stage=None, stages=None, unusable=None, split=0):
    """A card test's run as its history holds it."""
    result = {} if seconds is None else {"seconds": seconds, "stages_run": list(seconds), "unusable": unusable,
                                         "split": split}
    return {"id": f"2026100812{at:02d}00-check", "word": "Check", "outcome": outcome, "stage": stage,
            "started": _at(8, 12, at).isoformat(), "check": {"key": "card_test", "seconds": 340.0,
                                                             "stages": stages or {}, "result": result}}


def test_the_card_tests_own_reading_of_its_training(tmp_path, monkeypatch):
    """The card test reads its training's share of unusable driven recordings from the first total its run says, a
    later one (its calibration's) changing nothing, and counts each batch run in smaller pieces once, however often and
    by either way it was halved; its sentence of the share is said from the two named numbers it is read against."""
    from core import diagnostics
    from core.gui import check_scratch
    from tests._runs import masked_line
    tag = "training batch {}/4 [t_scale=0.8, T=1.0, n_fine=4096, N_points=2048, rows=32]"
    split = (f"{tag.format(3)}: OOM at simulation batch 32; retrying in chunks of 16, 3.71 GiB reported free "
             f"(optimistic on Windows). Original: CUDA out of memory",
             f"{tag.format(3)}: OOM with 32 rows OUTSIDE the simulator retry; re-running this batch in halves of 16. "
             f"Original: CUDA out of memory",
             f"{tag.format(4)}: OOM at simulation batch 32; retrying in chunks of 16. Original: CUDA out of memory")

    def card_test(*_args, **_kwargs):
        for line in (masked_line(412, 1000, 4, WHOLE), *split, masked_line(5, 1000, 1, WHOLE)):
            _said_at(line, 0.0)
        return _a_card_result()
    monkeypatch.setattr(diagnostics, "card_test", card_test)
    made = check_scratch.card_check(object(), cell="c.txt", t_obs_s=1.0, seed=0, num_runs=4, run_size_cap=32, n_cal=40,
                                    epochs=6, hidden_features=128, num_transforms=8, on_stage=print,
                                    store_factory=lambda: _a_store_of_its_own(tmp_path, []))
    assert (made.check_result["unusable"], made.check_result["split"]) == (0.412, 2), made.check_result
    run = _card_run(1, "finished", seconds={"prior": 1.0}, unusable=0.412)
    monkeypatch.setattr(check_readings, "CARD_SAYS_NOTHING_POINTS", 10)
    assert check_readings.card_words(run)[3][0] == ("Unusable driven recordings in its training: 41.2 %. At this size a "
                                                   "share within about 10 points of 37 % says nothing either way.")


# ── the comparison after simulating: its answers ──


# ── the checks of a posterior trained on sets of recordings ──
_SET_PRIOR, _SET_POSTERIOR, _OTHER_SET_POSTERIOR = "20261208T080000", "20261208T090000", "20261208T090001"


def _set_held(**changed):
    return check_lineage.SetHeld(**{"prior": _SET_PRIOR, "posterior": _SET_POSTERIOR, **changed})


def _set_rows(store, held=None, histories=()):
    held = _set_held() if held is None else held
    return {row.key: row for row in check_lineage.set_rows(held, check_lineage.read_records(store), histories)}


def test_the_checks_are_the_pass_rule_by_design_then_the_informing_checks_and_the_tool():
    """The checks of a set posterior are the pass rule, a row a design, the rule's three and a narrowed posterior's
    round's, each deciding and each read from the pass rule's record; then the step check, the use of each part of the
    input and the timing of a short fit, which inform, each read from its own record; then the card test, a tool that
    writes none. The designs are named as the engine names them, the predictive check's allowance and the step check's
    errors are the engine's own, and one button runs the rule at all three designs."""
    from core.gui import set_readings
    from core.SBI import set_checks, set_pass_rule, set_predictive
    listed = check_catalogue.SET_CHECKS
    assert [(one.key, one.number, one.name, one.group, one.role) for one in listed] == [
        ("pass_rule:spontaneous-pair", 1, "Two spontaneous recordings", "The pass rule", "Decides"),
        ("pass_rule:bench", 2, "The bench design", "The pass rule", "Decides"),
        ("pass_rule:largest", 3, "The largest design", "The pass rule", "Decides"),
        ("pass_rule:round", 4, "At its round's design", "The pass rule", "Decides"),
        ("step", 5, "Step check", "Informs, and a tool", "Informs"),
        ("input_use", 6, "Use of each part of the input", "Informs, and a tool", "Informs"),
        ("timing", 7, "Timing of a short fit", "Informs, and a tool", "Informs"),
        ("card_test", 8, "The card test", "Informs, and a tool", "Tool")]
    assert check_catalogue.SET_GROUPS == tuple(dict.fromkeys(one.group for one in listed))
    assert check_catalogue.SET_DECIDING == ("pass_rule:spontaneous-pair", "pass_rule:bench", "pass_rule:largest",
                                            "pass_rule:round")
    assert [(one.kind, one.diagnostic, one.variant) for one in listed] == [
        *[("diagnostic", "sets", "pass rule")] * 4, ("diagnostic", "sets", "step"), ("diagnostic", "sets", "input use"),
        ("diagnostic", "sets", "timing"), ("", None, None)]
    assert [one.button for one in listed] == ["Run at this design"] * 4 + ["Run"] * 4
    assert (check_catalogue.AGAIN_AT_THIS_DESIGN_WORDS, check_catalogue.ALL_THREE_WORDS) == (
        "Run again at this design", "Run the pass rule at all three designs")
    assert [check_catalogue.design_of(one.key) for one in listed] == [
        "spontaneous-pair", "bench", "largest", "round", None, None, None, None]
    assert check_catalogue.design_of("pass_rule:other") is None and check_catalogue.design_of("band") is None
    assert check_catalogue.set_entry("step") is listed[4]
    with pytest.raises(KeyError, match="'band'"):
        check_catalogue.set_entry("band")
    assert check_catalogue.DESIGNS == set_readings.DESIGNS == set_pass_rule.DESIGNS
    assert check_catalogue.ROUND == set_readings.ROUND == set_pass_rule.ROUND == check_readings.ROUND_DESIGN
    assert check_readings.FLOOR_DESIGN == set_pass_rule.FLOOR_DESIGN
    assert check_readings.PREDICTIVE_SHARE == set_predictive.PASS_SHARE
    assert check_readings.STEP_ERRORS == set_checks.ERRORS
    # what the list names stays apart from today's twelve, whose keys three of its rows share
    assert check_catalogue.entry("input_use").variant is None and len(check_catalogue.CHECKS) == 12


def test_a_design_reads_passed_only_from_a_full_size_pass_rule_record_that_says_so(tmp_path):
    """A design reads Passed or Failed from the newest record of the pass rule read at the checks' full sizes that holds
    it, for the posterior in use alone, and never from a record read smaller, whatever it says: that one is said as
    reported, and the design is not run yet. A later full-size record decides over an earlier one, which the row says
    when it came out otherwise; a design a record holds no verdict of does not pass."""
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
        "Not run yet", None, f"Not run yet. {check_readings.REDUCED_RULE_TEXT}")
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
    # a full-size record that states no verdict of a design does not pass it
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": None},
                           created=_at(8, 15, 0))
    assert _set_rows(store)["pass_rule:largest"].state == "Failed"
    # with no posterior in use the designs wait for one, and with no prior either, for a prior
    waiting = _set_rows(store, _set_held(posterior=None))
    assert [waiting[key].state for key in check_catalogue.SET_DECIDING[:3]] == ["Waiting for a posterior"] * 3
    assert {waiting[key].reason for key in check_catalogue.SET_DECIDING[:3]} == {check_lineage.NEEDS_POSTERIOR_TEXT}
    nothing = _set_rows(store, _set_held(posterior=None, prior=None))
    assert {nothing[key].state for key in nothing if key != "card_test"} == {"Waiting for a prior"}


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
    assert [check_readings.all_three_text(passed) for passed in (0, 1, 2)] == [
        "The three designs run one after another, in about 50 minutes.",
        "The three designs run one after another, in about 50 minutes; the one that passed is read again.",
        "The three designs run one after another, in about 50 minutes; the 2 that passed are read again."]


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
        "The pass rule: passed at 0 of 3 designs", "Inference can be run now; 3 designs are still to pass.",
        "3 not run yet", "0 of 3 designs passed")
    build_step_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, accuracy=0.9, mean=-0.5)
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR,
                           designs={"spontaneous-pair": True, "bench": True}, created=_at(8, 12, 0))
    two = summary()
    assert (two.passed, two.of, two.failed, two.look_closer, two.open) == (2, 3, False, False, True)
    assert (two.headline, two.sentence, two.second_line) == (
        "The pass rule: passed at 2 of 3 designs", "Inference can be run now; 1 design is still to pass.",
        "1 not run yet")
    assert _counted(two)[1] == "To come: 2 of 3 designs passed" and _counted(two)[3] == "2 of 3 designs passed"
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": False},
                           created=_at(8, 13, 0))
    failed = summary()
    assert (failed.passed, failed.failed, failed.sentence, failed.second_line) == (
        2, True, "Failed: 'The largest design'.", "1 failed")
    assert _counted(failed)[1] == "Error: 2 of 3 designs passed"
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"largest": True},
                           created=_at(8, 14, 0))
    passed = summary()
    assert (passed.passed, passed.of, passed.failed, passed.open, passed.headline, passed.sentence) == (
        3, 3, False, False, "The pass rule: passed at 3 of 3 designs",
        "This posterior has passed the pass rule at every design.")
    assert _counted(passed)[1] == "Done: 3 of 3 designs passed"
    waiting = summary(_set_held(posterior=None))
    assert (waiting.headline, waiting.sentence, waiting.second_line, waiting.can_check) == (
        "The pass rule: passed at 0 of 3 designs", check_lineage.RULE_NEEDS_POSTERIOR_TEXT, "3 wait for step 3", True)
    nothing = summary(_set_held(posterior=None, prior=None))
    assert (nothing.sentence, nothing.can_check) == (check_lineage.NOTHING_YET_TEXT, False)


def test_a_narrowed_posterior_is_decided_at_its_rounds_design(tmp_path):
    """A narrowed posterior is checked at its round's design alone: the rule's three designs do not apply to it, even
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
        "Does not apply. A narrowed posterior is checked at its round's design alone."}
    assert rows["step"].line == f"Not run yet. {check_readings.STEP_RUNS_NARROWED_TEXT}"
    assert (said.passed, said.of, said.open, said.headline, said.sentence, said.count_words) == (
        0, 1, True, "The pass rule: not passed at its round's design",
        "Inference can be run now; its round's design is still to pass.", "its round's design not passed")
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR,
                           designs={"bench": True, "largest": True, "spontaneous-pair": True}, created=_at(8, 12, 0))
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"round": False},
                           created=_at(8, 13, 0))
    rows, said = read()
    assert [rows[key].state for key in check_catalogue.SET_DECIDING] == ["Does not apply"] * 3 + ["Failed"]
    assert (said.failed, said.headline, said.sentence) == (
        True, "The pass rule: not passed at its round's design", "Failed: 'At its round's design'.")
    build_pass_rule_record(store, None, posterior=_SET_POSTERIOR, prior=_SET_PRIOR, designs={"round": True},
                           created=_at(8, 14, 0))
    rows, said = read()
    assert rows["pass_rule:round"].state == "Passed"
    assert (said.passed, said.of, said.failed, said.open, said.headline, said.sentence, said.count_words) == (
        1, 1, False, False, "The pass rule: passed at its round's design",
        "This posterior has passed the pass rule at its round's design.", "its round's design passed")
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
    """The card test of sets of recordings is the command line's, run on the configuration in use and its twin's, in a
    scratch store of its own that is gone when the run ends, finished or failed: nothing it writes reaches the store in
    use. Its result is its stages' seconds. The set path is loaded as the run starts, never as the window's module of
    scratch stores is imported."""
    from core.artifacts import default_store
    from core.gui import check_scratch
    from core.tool import sets
    from tests._fixtures import models_of_your_own, typed_cfg, write_diagnostic
    held = []

    def smoke(cfg, twin, *, seed, device, store, **more):
        held.append((cfg, twin, seed, device, store.root, more))
        write_diagnostic(store, None, diagnostic="sets", variant="step", parents={"posterior": _SET_POSTERIOR})
        assert store.list("diagnostic"), "the stand-in wrote nothing"
        if seed == 13:
            raise RuntimeError("the card failed")
        return SimpleNamespace(seconds={"prior": 1.5, "train": 2.25, "bad": None}, records=[1], digest="d")

    monkeypatch.setattr(sets, "smoke_sets", smoke)
    before = list(default_store().list("diagnostic"))
    with models_of_your_own():
        cfg = typed_cfg()
        done = check_scratch.set_card_check(cfg, seed=7)
        assert done == check_scratch.CardCheck({"seconds": {"prior": 1.5, "train": 2.25},
                                                "stages_run": ["prior", "train"]})
        (given, twin, seed, device, root, more), = held
        assert (given is cfg, twin.model, seed, device, more) == (True, "NADROWSKI", 7, "cpu", {})
        assert not Path(root).exists(), root
        with pytest.raises(RuntimeError, match="the card failed"):
            check_scratch.set_card_check(cfg, seed=13)
        assert not Path(held[-1][4]).exists()
    assert list(default_store().list("diagnostic")) == before
    code = ("import sys, core.gui.check_scratch; "
            "print(sorted(name for name in sys.modules if name.startswith(('core.tool', 'core.SBI.set_'))))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, timeout=120)
    assert (r.returncode, r.stdout.strip()) == (0, "[]"), r.stdout + r.stderr

# ── the Checks step's page on the new design ──
@contextlib.contextmanager
def _checks_of_a_set_posterior(tmp_path, monkeypatch, *, narrowed=False, members=()):
    """The Checks step of the inference screen on its own store, the typed model's draft and configuration held, a
    prior made for its twin and a set posterior trained from it held as a load holds one (narrowed in a round with
    ``narrowed``; an average of ``members`` when they are named), then read: (screen, page, cfg, prior, posterior)."""
    from core.artifacts import default_store
    from tests._fixtures import averaged_record, set_posterior_record, training_of_the_typed_model
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, _training, cfg, prior):
        store = default_store()
        if narrowed:
            from core.SBI.truncate import TruncationRegion
            shape = {"amortized": False, "region": TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.9,
                                                                    n_latent=4, x_obs_digest="0123456789abcdef")}
        else:
            shape = {}
        if members:
            ident = averaged_record(store, cfg, prior=prior.id, members=members, name="dev_avg").id
        else:
            ident = set_posterior_record(store, cfg, prior=prior.id, name="dev_long", **shape).id
        posterior = SimpleNamespace(kind="posterior", id=ident, name="dev_avg" if members else "dev_long",
                                    manifest=store.get("posterior", ident))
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
    Training step's settings and a seed; the card test on the configuration in use. Every check runs on the card, and
    a press of a check of the posterior remembers it as the posterior last checked."""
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
        assert (card_fn.__name__, card_args, sorted(_the_calls([seen[7]])[0][2])) == ("set_card_check", (cfg,),
                                                                                       ["seed"])
        assert [key for *_rest, key in calls[4:]] == ["step", "input_use", "timing", "card_test"]
        specs = [kwargs["spec"] for _fn, _args, kwargs in seen]
        assert [(spec.word, spec.place, spec.name, spec.check["sizes"]) for spec in specs] == [
            ("Check", ("inference", "checks"), name, sizes) for name, sizes in (
                ("Two spontaneous recordings", {}), ("The bench design", {}), ("The largest design", {}),
                ("The pass rule", {}), ("Step check", {"observations": 2000}),
                ("Use of each part of the input", {"rows": 8192}), ("Timing of a short fit", {}),
                ("The card test", {}))]
        assert [spec.kinds for spec in specs[:5]] == [("calibration", "diagnostic")] * 4 + [("diagnostic",)]
        assert [bool(spec.facts.get("keeps_nothing")) for spec in specs] == [False] * 6 + [True, True]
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
        assert page.foot.main_button.text().replace("&", "") == "Run the pass rule at its round's design"
        page._main_clicked()
        page.informing["step"].button.click()
        calls = _the_calls(seen)
        assert calls[:2] == [("pass_rule_sets", (cfg, posterior), {"design": None, "device": "cuda"},
                              "pass_rule:round")] * 2
        assert calls[2] == ("step_check_sets", (cfg, posterior, round_design), {"observations": 2000, "device": "cuda"},
                            "step")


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
        from core.gui.panels.inference.validate_tab import TODAYS_POSTERIOR_TEXT
        assert any(TODAYS_POSTERIOR_TEXT in row.sentence.plain_text() for row in page.foot.facts.rows())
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
    from tests._fixtures import build_set_calibration_record, build_set_predictive_record, write_diagnostic
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        store = default_store()
        made = datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc)
        calibration = build_set_calibration_record(store, cfg, posterior=posterior.id, prior=prior.id, created=made)
        predictive = build_set_predictive_record(store, cfg, posterior=posterior.id, prior=prior.id, flagged=0,
                                                 read=100, created=made)
        entry = {"name": "bench", "sha256": "0" * 64, "calibration": calibration, "predictive": predictive,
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
        assert said[0] == "The bench design: Passed"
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


def test_the_page_says_the_headline_the_blocks_and_the_informing_rows(tmp_path, monkeypatch):
    """The page says the pass rule's headline over the designs with the rule under it, the posterior in use as the
    Training step names it, each design's state and figures, and each check that informs with its state and its
    reading, the card test a tool with the marker of no state; and beside the foot's button what it runs, the memory
    limit and that nothing else can run meanwhile. No word on the page says that more recordings or the drive sharpen
    the answer."""
    from core.artifacts import default_store
    from tests._fixtures import build_pass_rule_record
    with _checks_of_a_set_posterior(tmp_path, monkeypatch, members=("20261208T070000", "20261208T070001",
                                                                    "20261208T070002")) as (
            screen, page, cfg, prior, posterior):
        build_pass_rule_record(default_store(), cfg, posterior=posterior.id, prior=prior.id,
                               designs={"spontaneous-pair": True, "bench": True})
        page.read_facts()
        assert page.headline.text() == "The pass rule: passed at 2 of 3 designs"
        assert page.headline_sentence.plain_text() == "Inference can be run now; 1 design is still to pass."
        assert page.verdict_marker.kind == "half"
        label, sentence = page.in_use_words()
        assert (label, sentence) == screen.posterior_panel.in_use_words() and "dev_avg" in label
        assert "Average of 3" in sentence and "development" in sentence and "tier1_prior" in sentence, sentence
        assert (page.in_use.line_text(), page.in_use.sentence.plain_text()) == (f"In use: {label}", sentence)
        states = {key: block.state_line.sentence.plain_text().split(",")[0].split(".")[0]
                  for key, block in page.blocks.items() if block.isVisibleTo(page)}
        assert states == {"pass_rule:spontaneous-pair": "Passed", "pass_rule:bench": "Passed",
                          "pass_rule:largest": "Not run yet"}
        assert page.blocks["pass_rule:bench"].button.text() == "Run again at this design"
        assert page.blocks["pass_rule:largest"].button.text() == "Run at this design"
        lines = {key: (line.state.text(), line.reading.plain_text(), line.marker.kind)
                 for key, line in page.informing.items()}
        assert lines == {
            "step": ("Not run yet", check_readings.STEP_RUNS_TEXT, "later"),
            "input_use": ("Not run yet", "Runs on each of the average's 3 trainings.", "later"),
            "timing": ("Not run yet", check_readings.TIMING_RUNS_TEXT, "later"),
            "card_test": ("A tool", check_readings.CARD_TOOL_TEXT, "none")}
        facts = [row.sentence.plain_text() for row in page.foot.facts.rows()]
        assert any(check_readings.ALL_THREE_AGAIN_TEXT.format(2) in fact for fact in facts)
        assert any(check_readings.ONE_AT_A_TIME_TEXT in fact for fact in facts)
        from PySide6.QtWidgets import QAbstractButton, QLabel
        shown = " ".join([label.text() for label in page.findChildren(QLabel)]
                         + [button.text() for button in page.findChildren(QAbstractButton)]).lower()
        assert "sharpen" not in shown and "more recordings" not in shown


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
