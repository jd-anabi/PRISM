"""The identifiability report in the window: the Checks step's page of the report and the local map, step 1's page of the
rough report, and the view both show a record in.

THE VIEW
    * a report's table has a row a design and set of variables and a column a parameter, marks a row its training drew
      rarely, and lists each row's directions weakest first; with no threshold nothing says a variable is needed;
    * a map's point is a block: its information with its error, "unbounded" where the engine gave none, its mean's
      part and its scatter's, "not read" with the reason, an average's own reading before its trainings', and nothing
      of the angles between points.

THE PAGES
    * each opens in the place of its step's form and goes back, computing nothing and touching no card;
    * each hands its stage what it shows, and leaves out what the stage's own default says;
    * a rule of the page broken is refused under the page's own row, and nothing starts;
    * a record of another posterior, or of a file edited since, is never shown as the current one, and the page says
      there is one;
    * a choice is put back only with a word on the page, and nothing but step 2's bounds file is remembered.
"""
import contextlib
import json
import shutil
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from core.gui import check_catalogue
from tests._dialogs import asked, forget_asked
from tests._fixtures import (TYPED_MODEL, build_part, one_variable_set_posterior, qt_app, recording_dispatch,
                             training_of_the_typed_model, two_variable_set_posterior, typed_cfg, write_diagnostic)
from tests.test_checks import _checks_of_a_set_posterior, _checks_of_two_variables, _the_calls

_THREE = ("spontaneous-pair", "bench", "largest")


# ── records, as the engine writes them ──
def _subset(variables, narrowing: dict, *, rarely: bool = False, coverage: float = 0.953) -> dict:
    """One set of variables read at a design, as a report's record holds it: each parameter of ``narrowing`` with its
    narrowing and its coverage, a direction a parameter, narrowest first, and the log ratio."""
    names = list(narrowing)
    directions = [{"narrowing": 0.1 * at, "loadings": [{"name": name, "power": 1.0}]
                   + [{"name": other, "power": -0.4} for other in names if other != name]}
                  for at, name in enumerate(names, start=1)]
    return {"variables": list(variables), "readable": True, "drawn_share": 0.0088 if rarely else 0.31,
            "drawn_share_of": "family", "rarely_drawn": rarely,
            "parameters": [{"name": name, "narrowing": value, "holds": True,
                            "coverage": [{"level": 0.5, "coverage": 0.52, "line": 0.437, "holds": True},
                                         {"level": 0.95, "coverage": coverage, "line": 0.922, "holds": True}]}
                           for name, value in narrowing.items()],
            "directions": directions,
            "log_ratio": {"mean": 14.33, "standard_error": 0.112, "observations": 996, "left_out": 0},
            "observations": {"simulated": 1000, "read": 996, "left_out": 4, "time_scales_redrawn": 0},
            "non_finite_draws": 0}


def _unread(variables) -> dict:
    return {"variables": list(variables), "readable": False}


def _report(designs: dict, *, digests=None, threshold=None, claims=(), not_judged=(), confirming=(),
            linear=("s",)) -> dict:
    """A report's results over ``designs``, each name its subsets, its digest ``digests``' own."""
    names = [one["name"] for one in next(one for held in designs.values() for one in held
                                         if one["readable"])["parameters"]]
    return {"mode": "sets", "what": "identifiability report", "seed": 1, "observations": 1000, "n_samples": 1000,
            "threshold": threshold,
            "coordinates": {"logged": [name for name in names if name not in linear],
                            "linear": [name for name in names if name in linear]},
            "designs": [{"name": name, "sha256": (digests or {}).get(name, "0" * 64), "subsets": held}
                        for name, held in designs.items()],
            "claims": list(claims), "not_judged": list(not_judged), "confirming": list(confirming), "limits": []}


def _claim(variable, parameter, *, status="unconfirmed", narrowing=0.4, design="bench") -> dict:
    return {"variable": variable, "parameter": parameter, "status": status, "unread": [],
            "by": [{"design": design, "variables": ["x", "p"], "narrowing": narrowing, "rarely_drawn": False}]}


def _reading(names, *, error=None, scatter: bool = True, why=None) -> dict:
    """One reader's reading of a point, as a map's record holds it."""
    size = len(names)
    return {"width": 40, "columns_dropped": 2, "columns_repeated": 3, "shrinkage": 0.0, "whitening_factor": 1.0,
            "whitening_error": 0.1, "halves_freedom": 20, "information": {n: 12.5 for n in names},
            "error": {n: 0.75 for n in names} | (error or {}),
            "information_mean": {n: 10.0 for n in names},
            "information_scatter": {n: 2.5 for n in names} if scatter else None,
            "scatter_unread": None if scatter else why, "noise_taken_off": {n: 0.1 for n in names},
            "fisher": (np.eye(size) * 12.5).tolist(), "fisher_mean": (np.eye(size) * 10).tolist(),
            "fisher_scatter": (np.eye(size) * 2.5).tolist() if scatter else None,
            "eigenvalues": [0.25 * (at + 1) for at in range(size)],
            "weakest": [{"eigenvalue": 0.25 * (at + 1), "loadings": [{"name": names[at], "power": 1.0}]}
                        for at in range(min(3, size))],
            "noise_angles": [4.5, 12.0, 30.0]}


def _point(cells=(), draw=None, **held) -> dict:
    return {"source": "cells" if cells else "prior", "cells": list(cells), "draw": draw, "values": {}, "redrawn": 0,
            "replicates_left_out": 0, "stride": 4, **held}


def _map(points, names, *, what="local map", route="differences", design="bench-two", digest="0" * 64) -> dict:
    return {"mode": "sets", "what": what, "design": {"name": design, "sha256": digest}, "variables": ["x", "p"],
            "parameters": list(names), "route": route, "replicates": 1024, "seed": 1,
            "coordinates": {"logged": [n for n in names if n != "s"], "linear": [n for n in names if n == "s"],
                            "spread": {n: 1.0 for n in names}},
            "points": list(points), "angles": {"a / b": [81.5, 85.0, 89.0]}, "limits": []}


def _view():
    from core.gui.widgets.identifiability_view import IdentifiabilityView
    qt_app()
    return build_part(IdentifiabilityView)


def _digests(cfg, posterior, names=_THREE) -> dict:
    from core.SBI import set_calibration, set_pass_rule
    return {name: set_calibration.design_digest(set_pass_rule.read_design(cfg, posterior, name)) for name in names}


def _box(cfg) -> list:
    return list(cfg.params_dict) + list(cfg.rescale_params)


def _write_report(store, cfg, posterior, prior, results, *, created=None) -> str:
    return write_diagnostic(store, cfg, diagnostic="sets", variant="identifiability report",
                            parents={"posterior": posterior.id, "prior": prior.id}, created=created, results=results)


def _at(hour: int) -> datetime:
    return datetime(2026, 12, 18, hour, 0, tzinfo=timezone.utc)


@contextlib.contextmanager
def _step_1(tmp_path, monkeypatch, *, experiment: str = "development-two"):
    """Step 1 of the inference screen on a store of its own, the typed model and ``experiment`` applied and shown on
    the form."""
    from core.gui import remembered
    remembered.put_many([(remembered.SETS_MODEL_KEY, TYPED_MODEL), (remembered.EXPERIMENT_KEY, experiment),
                         (remembered.SETS_BOUNDS_KEY, "master_tier1.txt")])
    with training_of_the_typed_model(tmp_path, monkeypatch, experiment=experiment) as (screen, _page, cfg, prior):
        page = screen.config_panel
        page.read_facts()
        assert page.experiment_choice.currentData() == experiment
        yield screen, page, cfg, prior


# ── the catalogue ──
def test_the_catalogue_holds_the_three_identifiability_checks():
    """The report, the local map and the rough report inform, each read from its own record of sets of recordings, in a
    third group of the list, its last; each stage is known for its check's key, so each runs as a check runs."""
    from core.gui.panels.inference.validate_tab import ValidatePanel
    from core.SBI import local_map, set_report
    held = [(one.key, one.name, one.role, one.kind, one.diagnostic, one.variant)
            for one in check_catalogue.SET_CHECKS if one.group == check_catalogue.SET_GROUPS[-1]]
    assert check_catalogue.SET_GROUPS[-1] == "What the data can tell"
    assert held == [
        ("report", "The identifiability report", "Informs", "diagnostic", "sets", "identifiability report"),
        ("local_map", "The local map", "Informs", "diagnostic", "sets", "local map"),
        ("rough", "The rough report", "Informs", "diagnostic", "sets", "rough report")]
    assert (set_report.VARIANT, local_map.VARIANT_MAP, local_map.VARIANT_ROUGH) == tuple(one[-1] for one in held)
    stages = {"report": set_report.report_sets, "local_map": local_map.map_sets, "rough": local_map.rough_sets}
    assert {key: ValidatePanel._check_of(stage, (), {}) for key, stage in stages.items()} == {key: key for key in stages}


# ── the view ──
def test_no_threshold_says_no_needed_word():
    """A report read with no threshold makes no claim: no word of the view says a variable is needed, and no table of
    claims stands."""
    view = _view()
    view.show_report(_report({"bench": [_subset(("x", "p"), {"k": 0.31, "tau": 0.52, "s": 0.9}),
                                        _subset(("x",), {"k": 0.6, "tau": 0.95, "s": 0.97}), _unread(("p",))]}))
    said = view.words()
    assert any("The bench design, x and p" in words for words in said), said
    assert not [words for words in said if "needed" in words.lower()], said
    assert not view.claims.isVisibleTo(view)


def test_the_view_says_each_row_its_directions_and_what_was_never_drawn():
    """A report's table: a row a design and set of variables read, the variables by name; a column a parameter; the
    least coverage against its line and the log ratio with its error last. Its directions are weakest first, the three
    weakest of each row until every one is asked for, as powers, a parameter read on its own scale as an exponent. A
    set of variables its training never drew is said once, in words, and is no row."""
    view = _view()
    view.show_report(_report({"bench": [_subset(("x", "p"), {"k": 0.31, "tau": 0.52, "s": 0.9, "n": 0.4}),
                                        _unread(("p",))],
                              "development-two": [_subset(("x", "p"), {"k": 0.2, "tau": 0.3, "s": 0.4, "n": None}),
                                                  _unread(("p",))]}))
    table = view.narrowing.table_words()
    assert table.columns == ("Design and variables", "k", "tau", "s", "n", "Least coverage at 0.95", "Log ratio")
    assert table.rows == (
        ("The bench design, x and p", "0.310", "0.520", "0.900", "0.400", "0.953 (0.922)", "14.33 ± 0.11"),
        ("development-two, x and p", "0.200", "0.300", "0.400", "not read", "0.953 (0.922)", "14.33 ± 0.11"))
    assert sum("p alone" in words for words in view.words()) == 1, view.words()
    shown = view.directions.table_words()
    assert shown.columns == ("Direction", "Narrowing") and shown.headings == {0, 4}
    assert [row[1] for row in shown.rows] == ["", "0.400", "0.300", "0.200"] * 2
    assert (shown.rows[0][0], shown.rows[4][0]) == ("The bench design, x and p", "development-two, x and p")
    assert shown.rows[2][0] == "exp(1 s) · k^-0.4 · tau^-0.4 · n^-0.4", shown.rows[2]
    assert shown.rows[3][0] == "tau^1 · k^-0.4 · exp(-0.4 s) · n^-0.4", shown.rows[3]
    view.every_direction.click()
    assert len(view.directions.table_words().rows) == 10
    view.every_direction.click()
    assert len(view.directions.table_words().rows) == 8


def test_a_direction_leads_with_the_parameters_that_carry_it():
    """A power says how strongly a parameter enters a direction, not how much of the direction is its own: one whose
    prior is narrow takes a large power and may be hardly any of it. Where the record holds each parameter's spread, as
    a map's does, a direction leads with the parameters that carry it, the first of them to the power 1, and leaves out
    those that are under a tenth of its largest; a report's holds none, so its largest powers are said whatever they
    are, and the table says what a large power means."""
    loadings = [{"name": "T", "power": 1.0}, {"name": "tau", "power": -0.2}, {"name": "s", "power": 0.1},
                {"name": "k", "power": 0.004}, {"name": "n", "power": 0.002}]
    names = ["k", "tau", "s", "T", "n"]
    read = _reading(names)
    read["weakest"] = [{"eigenvalue": 0.25, "loadings": loadings}]
    held = _map([_point(("one",), members=[{"member": "one", **read}])], names)
    held["coordinates"]["spread"] = {"k": 1.0, "tau": 1.0, "s": 4.0, "T": 0.03, "n": 1.0}
    view = _view()
    view.show_map(held)
    assert view.points[0].directions.table_words().rows[0][0] == "exp(1 s) · tau^-2 · …"
    subset = _subset(("x", "p"), {"k": 0.31, "tau": 0.52, "s": 0.9, "T": 1.0, "n": 0.5})
    subset["directions"] = [{"narrowing": 0.9, "loadings": loadings}]
    view.show_report(_report({"bench": [subset]}))
    table = view.directions.table_words()
    assert table.rows[1][0] == "T^1 · tau^-0.2 · exp(0.1 s) · k^0.004 · …"
    assert "narrow" in table.footnote and "power" in table.footnote


def test_a_large_error_is_a_plain_number_and_one_as_large_as_its_reading_is_explained():
    """An error of 100 or more is written out, never with a power of ten; and the map says what a reading below 0, or no
    larger than its error, means."""
    names = ["k", "tau"]
    read = _reading(names, error={"k": 234.0, "tau": 1234.0})
    read["information"] = {"k": -81.0, "tau": 273.4}
    view = _view()
    view.show_map(_map([_point(("one",), members=[{"member": "one", **read}])], names))
    rows = view.points[0].region.table_words().rows
    assert [row[1:3] for row in rows] == [("−81", "± 230"), ("273", "± 1,200")], rows
    assert any("error" in words and "below 0" in words for words in view.words()), view.words()


def test_the_view_marks_a_rarely_drawn_row():
    """A row whose design its training drew rarely says so beside its name, and the table says what that means; a
    report with none says neither."""
    view = _view()
    both = {"k": 0.31, "tau": 0.52}
    view.show_report(_report({"spontaneous-pair": [_subset(("x", "p"), both, rarely=True)],
                              "bench": [_subset(("x", "p"), both)]}))
    table = view.narrowing.table_words()
    assert [row[0] for row in table.rows] == ["Two spontaneous recordings, x and p (rarely drawn)",
                                              "The bench design, x and p"]
    assert "rarely drawn" in table.footnote.lower() and "1 %" in table.footnote
    view.show_report(_report({"bench": [_subset(("x", "p"), both)]}))
    assert not [words for words in view.words() if "rarely" in words.lower()]


def test_a_claim_with_no_confirming_posterior_reads_not_confirmed():
    """With a threshold each variable and parameter reads needed, not needed or cannot be judged, with the narrowest the
    sets holding the variable reach beside the narrowest of those without it. A claim no posterior trained without the
    variable was read for is not confirmed, and the table says why; one read for it reads as the record has it, and a
    claim whose confirming posterior a design could not read is not confirmed for that."""
    view = _view()
    both, alone = _subset(("x", "p"), {"k": 0.4, "tau": 0.9, "n": 0.3}), _subset(("x",), {"k": 0.8, "tau": 0.95,
                                                                                          "n": 0.5})
    designs = {"bench": [both, alone, _unread(("p",))]}
    not_judged = [{"variable": "x", "reason": "no readable pair leaves it out"}]
    claim = _claim("p", "k")
    view.show_report(_report(designs, threshold=0.7, claims=[claim], not_judged=not_judged))
    table = view.claims.table_words()
    assert table.columns[0] == "Parameter" and [table.rows[at][0] for at in sorted(table.headings)] == [
        "Variable x", "Variable p"]

    def by_variable(table):
        found, variable = {}, ""
        for at, row in enumerate(table.rows):
            if at in table.headings:
                variable = row[0].split()[-1]
            else:
                found[variable, row[0]] = row[1:]
        return found
    rows = by_variable(table)
    assert rows[("p", "k")] == ("0.400", "0.800", "needed", "not confirmed: no posterior trained without it")
    assert rows[("p", "n")][:3] == ("0.300", "0.500", "not needed")
    assert rows[("p", "tau")][2] == "not needed: no set of variables reaches the threshold"
    assert rows[("x", "every parameter")][2].startswith("cannot be judged")
    confirming = [{"variable": "p", "posterior": "20261218T000000", "designs": []}]
    for status, words in (("confirmed", "confirmed"), ("not confirmed", "not confirmed"),
                          ("unconfirmed", "not confirmed: a design could not be read")):
        view.show_report(_report(designs, threshold=0.7, claims=[{**claim, "status": status}], not_judged=not_judged,
                                 confirming=confirming))
        assert by_variable(view.claims.table_words())[("p", "k")][3] == words


def test_the_map_view_shows_parts_and_an_unbounded_error():
    """A map's points, each a block: one read shows each parameter's information with its error, "unbounded" where the
    engine could not bound it, and the mean's part and the scatter's beside it; its weakest directions with their
    eigenvalues and the halves' angle; the replicates and the numbers left out, with how many repeated others. One not
    read says so with its reason, and has no table."""
    view = _view()
    names = ["k", "tau", "s"]
    read = _point(("master_spont_tier1",), members=[{"member": "one", **_reading(names, error={"tau": None})}])
    read["replicates_left_out"] = 7
    view.show_map(_map([read, _point(draw=2, unread="no number varied, so nothing is read")], names))
    first, second = view.points
    assert first.region.verdict.sentence.plain_text() == "master_spont_tier1"
    table = first.region.table_words()
    assert table.columns == ("Parameter", "Information", "Error", "From the mean", "From the scatter")
    assert table.rows == (("k", "12.5", "± 0.75", "10", "2.5"), ("tau", "12.5", "unbounded", "10", "2.5"),
                          ("s", "12.5", "± 0.75", "10", "2.5"))
    assert first.directions.table_words().rows[0] == ("k^1", "0.25", "4.5")
    assert first.directions.table_words().rows[2][0] == "exp(1 s)"
    said = " ".join(first.words())
    assert "7 replicates left out" in said and "5 of the 40 numbers" in said and "3 repeated others" in said
    assert second.words() == ["Draw 2: not read. No number varied, so nothing is read."]
    assert second.region.table_words() is None
    assert not [words for words in view.words() if "81.5" in words or " / " in words], "an angle between points"


def test_a_scatter_not_read_says_why_and_an_older_record_says_not_recorded():
    """Where the scatter was not read its column says "not read" and a sentence says the record's reason, never a 0 or a
    blank; a record made before the parts were kept says they are not recorded; a cloud's record, which bounds no error,
    says its error not read, never unbounded. No cell of any of them reads None."""
    names, why = ["k", "tau"], "the whitening's covariance was shrunk, its 8 replicates too few for its 12 numbers"
    view = _view()
    alone = _point(draw=1, members=[{"member": "one", **_reading(names, scatter=False, why=why)}])
    view.show_map(_map([alone], names))
    (block,) = view.points
    assert [row[4] for row in block.region.table_words().rows] == ["not read"] * 2
    assert any(words.endswith(f"{why}.") and "scatter" in words for words in block.words()), block.words()
    older = {key: value for key, value in _reading(names).items()
             if key not in ("columns_repeated", "information_mean", "information_scatter", "scatter_unread",
                            "fisher_mean", "fisher_scatter")}
    view.show_map(_map([_point(draw=1, **older)], names, what="rough report"))
    (block,) = view.points
    assert [row[3:] for row in block.region.table_words().rows] == [("not recorded", "not recorded")] * 2
    cloud = _reading(names, error=dict.fromkeys(names), scatter=False, why="a cloud reads the mean alone")
    view.show_map(_map([_point(draw=1, **cloud)], names, what="rough report", route="cloud"))
    (block,) = view.points
    assert [row[2] for row in block.region.table_words().rows] == ["not read"] * 2
    assert not [words for words in view.words() if "None" in words or "unbounded" in words]


def test_an_averages_map_shows_the_average_first_and_its_trainings_under_it():
    """A map of an average shows, at each point, the trainings' average first, its information the total of its own
    matrix and its errors left to the trainings', then, once asked for, each training's reading, numbered; a reason that
    names a training by its record's id names it by its number."""
    names = ["k", "tau"]
    first, second = "20261216T214900", "20261217T010203"
    why = "the whitening's covariance was shrunk"
    members = [{"member": first, **_reading(names, scatter=False, why=why)}, {"member": second, **_reading(names)}]
    mean = {key: value for key, value in _reading(names, scatter=False, why=f"for the member {first}, {why}").items()
            if key in ("information_mean", "information_scatter", "fisher_mean", "fisher_scatter", "scatter_unread",
                       "eigenvalues", "weakest", "fisher", "noise_angles")}
    view = _view()
    view.show_map(_map([_point(draw=1, members=members, mean=mean)], names))
    (block,) = view.points
    table = block.region.table_words()
    assert table.columns == ("Parameter", "Information", "From the mean", "From the scatter")
    assert table.rows[0] == ("k", "12.5", "10", "not read")
    said = " ".join(block.words())
    assert "average of 2 trainings" in said and "training 1" in said and first not in said
    assert not block.trainings
    block.more.click()
    assert [one.region.verdict.sentence.plain_text() for one in block.trainings] == ["Training 1", "Training 2"]
    assert [one.region.table_words().rows[0][4] for one in block.trainings] == ["not read", "2.5"]
    block.more.click()
    assert not [one for one in block.trainings if one.isVisibleTo(view)]
    view.clear()
    assert view.words() == [] and not view.points


# ── the report's page ──
def test_the_report_page_opens_from_the_checks_and_back(tmp_path, monkeypatch):
    """The third table of the Checks step lists the report and the map, not the rough report; a row's button opens the
    report's page in the place of the list and of the form, its way back the list again. Opening it starts nothing and
    asks nothing of the card. The page names the posterior and stands at its usual choices: the three designs ticked,
    another experiment of the posterior's variables not, every cell of the model that holds the box ticked, eight draws,
    the bench design for the map, and a threshold that is blank."""
    import torch
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, _prior, posterior):
        seen = recording_dispatch(monkeypatch)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("the card was asked of"))
        assert list(page.telling) == ["report", "local_map"]
        for key in page.telling:
            assert page.telling[key].button.text() == "Open its page"
            page.telling[key].button.click()
            assert page.open_key == key and page.report_page.isVisibleTo(page)
            assert not page.overview.isVisibleTo(page) and not page.form.isVisibleTo(page)
            assert page.back.text() == "Back to the checks"
            page.back.click()
            assert page.open_key is None and page.overview.isVisibleTo(page) and page.form.isVisibleTo(page)
            assert not page.report_page.isVisibleTo(page) and not page.back.isVisibleTo(page)
        page.open_check("report")
        held = page.report_page
        assert held.title.text() == "The identifiability report of 'two'"
        designs = held.report_form.rows["design"].widget
        assert list(designs.boxes) == [*_THREE, "development-two"]
        assert [box.text() for box in designs.boxes.values()] == [
            "Two spontaneous recordings", "The bench design", "The largest design", "development-two"]
        assert designs.value_or_none() == _THREE
        cells = held.map_form.rows["cell"].widget
        assert "master_spont" in cells.boxes and cells.value_or_none() == tuple(cells.boxes)
        assert held.map_form.rows["prior_draws"].value() == 8 and held.map_form.rows["design"].value() == "bench"
        assert held.report_form.rows["threshold"].value() is None
        assert not held.report_form.rows["confirm"].is_shown()
        assert seen == []
        with pytest.raises(KeyError):
            page.open_check("rough")


def test_the_report_runs_with_the_pages_settings(tmp_path, monkeypatch):
    """Press "Run the report" with two designs' ticks moved, and it is handed the designs ticked, in the page's order;
    with a threshold and a posterior trained without p picked for p it is handed both, the posterior loaded; with the
    threshold blank neither, whatever stands picked. The run is a check's, on the Checks step, under the report's name,
    and remembers the posterior as the one last checked."""
    from core.artifacts import default_store
    from core.gui import remembered, settings as st
    from core.SBI import set_report
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        one = one_variable_set_posterior(default_store(), cfg, prior, name="one")
        page.read_facts()
        page.open_check("report")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        held.run_button.click()
        assert _the_calls(seen) == [("report_sets", (cfg, posterior), {"designs": _THREE, "device": "cuda"}, "report")]
        assert seen[0][0] is set_report.report_sets
        spec = seen[0][2]["spec"]
        assert (spec.word, spec.place, spec.name, spec.kinds) == (
            "Check", ("inference", "checks"), "The identifiability report", ("diagnostic",))
        assert st.settings().value(remembered.SETS_POSTERIOR_KEY) == posterior.id
        held.report_form.rows["threshold"].widget.setText("0.7")
        confirm = held.report_form.rows["confirm"]
        assert confirm.is_shown() and list(confirm.widget.lists) == ["x", "p"]
        picker = confirm.widget.lists["p"]
        assert [picker.itemText(at) for at in range(picker.count())] == ["None", "one"]
        picker.setCurrentIndex(picker.findData(one.id))
        held.run_button.click()
        _name, _args, own, _key = _the_calls(seen)[1]
        (confirming,) = own.pop("confirming")
        assert own == {"designs": _THREE, "threshold": 0.7, "device": "cuda"}
        assert confirming.id == one.id and [each.name for each in confirming.experiment.channels] == ["x"]
        held.report_form.rows["threshold"].widget.setText("")
        assert not confirm.is_shown()
        held.report_form.rows["design"].widget.boxes["bench"].setChecked(False)
        held.report_form.rows["design"].widget.boxes["development-two"].setChecked(True)
        held.run_button.click()
        assert _the_calls(seen)[2][2] == {"designs": ("spontaneous-pair", "largest", "development-two"),
                                          "device": "cuda"}


@pytest.mark.parametrize("threshold, said", [("0", "must be between 0 and 1 (exclusive); got 0"),
                                             ("1", "must be between 0 and 1 (exclusive); got 1"),
                                             ("1.5", "must be between 0 and 1 (exclusive); got 1.5"),
                                             ("half", "must be a number; got 'half'")])
def test_a_threshold_that_is_no_share_is_refused_under_its_row(threshold, said, tmp_path, monkeypatch):
    """A threshold of 0, of 1, above 1 or in words is refused under the threshold before anything starts, the sentence
    under the page's own row and in the question, which says where to set it."""
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior, _posterior):
        seen = recording_dispatch(monkeypatch)
        page.open_check("report")
        held = page.report_page
        row = held.report_form.rows["threshold"]
        row.widget.setText(threshold)
        assert row.line.kind == "err"
        forget_asked()
        held.run_button.click()
        told = asked()
        assert said in told.sentence and told.beneath == "Set it in 'Threshold' on this page."
        assert (row.line.kind, row.line.words) == ("err", told.sentence) and seen == []


def test_what_the_pages_presses_cannot_read_is_refused_under_the_pages_own_rows(tmp_path, monkeypatch):
    """No design ticked is refused under the designs; no cell ticked with no draw, under the points; draws that are
    blank, under the draws; a confirming posterior picked for a variable it was trained on, or trained on the same
    variables, under the confirming posterior, saying which to pick. Each stands under the page's own row, none asks for
    a correction of a file, and nothing starts. No cell ticked with draws left is a run at the draws alone."""
    from core.artifacts import default_store
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, _posterior):
        store = default_store()
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        same, _experiment = two_variable_set_posterior(store, cfg, prior, name="same", seed=9)
        page.read_facts()
        page.open_check("report")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        report, mapped = held.report_form.rows, held.map_form.rows
        refused = lambda row: (row.line.kind, row.line.words)
        for box in report["design"].widget.boxes.values():
            box.setChecked(False)
        forget_asked()
        held.run_button.click()
        assert asked().sentence == "Tick at least one design." and not asked().beneath
        assert refused(report["design"]) == ("err", "Tick at least one design.")
        report["design"].widget.boxes["bench"].setChecked(True)
        report["threshold"].widget.setText("0.7")
        for variable, picked, words in (("x", one, "'one' was trained on x, so it cannot confirm that x is needed"),
                                        ("p", same, "'same' was trained on x and p, so it cannot confirm that p is "
                                                    "needed")):
            lists = report["confirm"].widget.lists
            for picker in lists.values():
                picker.setCurrentIndex(0)
            lists[variable].setCurrentIndex(lists[variable].findData(picked.id))
            forget_asked()
            held.run_button.click()
            assert asked().sentence.startswith(words), asked().sentence
            assert refused(report["confirm"]) == ("err", asked().sentence)
        for box in mapped["cell"].widget.boxes.values():
            box.setChecked(False)
        mapped["prior_draws"].widget.setText("0")
        forget_asked()
        held.map_button.click()
        assert refused(mapped["cell"]) == ("err", asked().sentence) and "point" in asked().sentence
        mapped["prior_draws"].widget.setText("")
        forget_asked()
        held.map_button.click()
        assert refused(mapped["prior_draws"]) == ("err", asked().sentence)
        assert asked().beneath == "Set it in 'Draws from the prior' on this page."
        assert seen == []
        mapped["prior_draws"].widget.setText("2")
        held.map_button.click()
        (_name, _args, own, key), = _the_calls(seen)
        assert (own, key) == ({"cells": (), "prior_draws": 2, "device": "cuda"}, "local_map")


def test_the_map_runs_at_the_chosen_design_through_read_design(tmp_path, monkeypatch):
    """"Map at this design" hands the map the experiment the checks read the design from for this posterior, the bench
    design's twin of two variables, with eight draws and no cells named while all are ticked; with one unticked, those
    left, by name. A design that cannot be read is refused under the page's own row."""
    from core import config
    from core.SBI import local_map
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, _prior, posterior):
        page.open_check("local_map")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        held.map_button.click()
        (fn, args, _kwargs), = seen
        assert fn is local_map.map_sets and args[:2] == (cfg, posterior) and args[2].name == "bench-two"
        assert _the_calls(seen)[0][2:] == ({"prior_draws": 8, "device": "cuda"}, "local_map")
        cells = held.map_form.rows["cell"].widget
        cells.boxes["master_weak"].setChecked(False)
        held.map_form.rows["design"].set_value("development-two")
        held.map_button.click()
        assert seen[1][1][2].name == "development-two"
        left = tuple(name for name in cells.boxes if name != "master_weak")
        assert _the_calls(seen)[1][2] == {"prior_draws": 8, "cells": left, "device": "cuda"}
        held.map_form.rows["design"].set_value("bench")
        alone = tmp_path / TYPED_MODEL / "experiments"
        alone.mkdir(parents=True)
        shutil.copyfile(config.experiments_folder(TYPED_MODEL) / "bench.json", alone / "bench.json")
        monkeypatch.setattr(config, "experiments_folder", lambda _model: alone)
        forget_asked()
        held.map_button.click()
        row = held.map_form.rows["design"]
        assert asked().sentence.startswith("The design 'bench' is read from ")
        assert "file in the model's folder of experiments" in asked().beneath
        assert (row.line.kind, row.line.words) == ("err", asked().sentence) and len(seen) == 2


def test_the_cells_offered_are_those_the_engine_reads(tmp_path, monkeypatch):
    """The page offers the cells the engine's own rule takes for the box, over a folder that holds one of every kind: a
    cell of every parameter, one that leaves a parameter out, and one that does not parse."""
    from core import config
    from core.gui.panels.inference.report_page import cells_holding
    from core.SBI import local_map
    cfg = typed_cfg("master_tier1.txt")
    folder = tmp_path / "cells"
    shutil.copytree(config.cells_folder(TYPED_MODEL), folder)
    whole = (folder / "master_spont_tier1.txt").read_text(encoding="utf-8")
    kept = [line for line in whole.splitlines() if not line.replace(" ", "").startswith("tau_c=")]
    assert len(kept) < len(whole.splitlines())
    (folder / "no_tau_c.txt").write_text("\n".join(kept), encoding="utf-8")
    (folder / "broken.txt").write_text("# Parameters\nk = = 3\n", encoding="utf-8")
    monkeypatch.setattr(config, "cells_folder", lambda _model: folder)
    engine = tuple(path.stem for path in sorted(folder.glob("*.txt")) if local_map._holds_the_box(cfg, path))
    offered = cells_holding(cfg)
    assert offered == engine and "master_spont_tier1" in offered and not {"no_tau_c", "broken"} & set(offered)


def test_a_record_of_another_posterior_or_of_a_design_edited_since_is_never_the_current_one(tmp_path, monkeypatch):
    """The page shows the newest report of the posterior in use whose every design's file is as it was read, and names
    what it was made from; a report of another posterior is never shown. Once a design's file is edited the report is no
    longer shown: the page says there is one and why, the row of the list reads not run yet and says the same; a later
    report of the file as it stands is shown again."""
    from core import config
    from core.artifacts import default_store
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        store = default_store()
        folder = tmp_path / TYPED_MODEL / "experiments"
        shutil.copytree(config.experiments_folder(TYPED_MODEL), folder)
        monkeypatch.setattr(config, "experiments_folder", lambda _model: folder)
        names = _box(cfg)
        other, _experiment = two_variable_set_posterior(store, cfg, prior, name="other", seed=11)
        digests = _digests(cfg, posterior)
        held = {"bench": [_subset(("x", "p"), dict.fromkeys(names, 0.31)), _unread(("p",))]}
        _write_report(store, cfg, other, prior, _report({"bench": [_subset(("x", "p"), dict.fromkeys(names, 0.77))]},
                                                        digests=digests), created=_at(9))
        page.read_facts()
        page.open_check("report")
        view = page.report_page.view
        assert not view.narrowing.isVisibleTo(view) and not any("0.770" in words for words in view.words())
        _write_report(store, cfg, posterior, prior, _report(held, digests=digests), created=_at(8))
        page.read_facts()
        assert view.narrowing.table_words().rows[0][1] == "0.310"
        assert any("'two'" in words and "18 Dec 2026" in words for words in view.words()), view.words()
        assert page.telling["report"].state.text().startswith("Done")
        twin = folder / "bench-two.json"
        text = json.loads(twin.read_text(encoding="utf-8"))
        text["recordings"] = text["recordings"][:-1]
        twin.write_text(json.dumps(text), encoding="utf-8")
        page.read_facts()
        assert not view.narrowing.isVisibleTo(view)
        assert any("18 Dec 2026" in words and "changed since" in words for words in view.words()), view.words()
        row = page.telling["report"]
        assert row.state.text() == "Not run yet" and "changed since" in row.reading.plain_text()
        again = {"bench": [_subset(("x", "p"), dict.fromkeys(names, 0.29))]}
        _write_report(store, cfg, posterior, prior, _report(again, digests=_digests(cfg, posterior)), created=_at(10))
        page.read_facts()
        assert view.narrowing.table_words().rows[0][1] == "0.290"
        assert not any("changed since" in words for words in view.words())


def test_a_record_that_names_no_digest_is_never_the_current_one():
    """A report that holds no digest of a design it read, or a rough report none of its experiment or bounds file, cannot
    be told to be of the files as they are: it is not current, not even where the file now gives no digest either."""
    import copy
    from core.gui import check_lineage
    results = _report({"bench": [_subset(("x",), {"k": 0.3})]})
    manifest = {"kind": "diagnostic", "id": "20261218T080000", "created": _at(8).isoformat(),
                "parents": {"posterior": "q"}, "config": {"model": TYPED_MODEL},
                "body": {"diagnostic": "sets", "variant": "identifiability report", "results": results}}
    held = check_lineage.SetHeld(prior="p", posterior="q")

    def told(manifest):
        return check_lineage.told_of_posterior("report", held, [check_lineage.RecordRead("x", manifest)], {})
    results["designs"][0]["sha256"] = None
    assert told(manifest).current is None and told(manifest).stale is not None
    rough = copy.deepcopy(manifest)
    rough["body"] = {"diagnostic": "sets", "variant": "rough report",
                     "settings": {"experiment": {"name": "bench"}, "bounds": {"path": "bounds/a.txt", "sha256": "aa"}},
                     "results": _map([_point(("one",), members=[{"member": "one", **_reading(["k"])}])], ["k"],
                                     what="rough report")}

    def told_rough(digest, record):
        return check_lineage.told_rough([check_lineage.RecordRead("x", record)], model=TYPED_MODEL,
                                        experiment=("bench", digest), bounds=("C:/x/bounds/a.txt", "aa"), units=None)
    assert told_rough(None, rough).current is None and told_rough(None, rough).stale is not None
    rough["body"]["settings"]["experiment"]["sha256"] = "ee"
    assert told_rough("ee", rough).current is not None


def test_the_posterior_changed_under_the_page_puts_its_rows_back_and_says_so(tmp_path, monkeypatch):
    """Another posterior taken into use while the page is open: the rows that were about the last one are drawn again
    for it at their usual choices, and the page says so; the threshold, which is about neither, stands. The last one's
    report goes with it. With nothing chosen nothing is said, and with no posterior in use the page says one is needed
    and starts nothing."""
    from core.artifacts import default_store
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior):
        store = default_store()
        _write_report(store, cfg, posterior, prior, _report(
            {"bench": [_subset(("x", "p"), dict.fromkeys(_box(cfg), 0.31))]}, digests=_digests(cfg, posterior)))
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        page.read_facts()
        page.open_check("report")
        held = page.report_page
        assert held.view.narrowing.isVisibleTo(held.view) and not held.notice.isVisibleTo(held)
        held.report_form.rows["design"].widget.boxes["largest"].setChecked(False)
        held.report_form.rows["threshold"].widget.setText("0.6")
        screen.session.posterior = one
        screen.refresh_gates()
        assert not held.view.narrowing.isVisibleTo(held.view), "the last posterior's report"
        page.read_facts()
        assert held.title.text() == "The identifiability report of 'one'"
        designs = held.report_form.rows["design"].widget
        assert designs.value_or_none() == _THREE and "development" in designs.boxes
        assert "development-two" not in designs.boxes
        assert held.notice.isVisibleTo(held) and "'one'" in held.notice.sentence.plain_text()
        assert held.report_form.rows["threshold"].value() == 0.6
        assert not held.report_form.rows["confirm"].is_shown(), "one variable has no other to confirm"
        screen.session.posterior = posterior
        screen.refresh_gates()
        page.read_facts()
        assert not held.notice.isVisibleTo(held), "nothing had been chosen"
        screen.session.posterior = None
        screen.refresh_gates()
        page.read_facts()
        seen = recording_dispatch(monkeypatch)
        assert not held.run_button.isEnabled() and not held.map_button.isEnabled()
        assert "posterior" in held.lead.plain_text() and held.view.words() == [] and seen == []
        assert not page.telling["report"].button.isEnabled()


def test_a_narrowed_posteriors_page_reads_its_rounds_design_alone(tmp_path, monkeypatch):
    """A narrowed posterior is read at its round's design, with every variable: its page offers no design, no threshold
    and no confirming posterior, and says why; the report is run with none of them, and the map at the round's
    design."""
    from core.SBI import set_pass_rule
    with _checks_of_a_set_posterior(tmp_path, monkeypatch, narrowed=True) as (_screen, page, cfg, _prior, posterior):
        round_design = SimpleNamespace(name="round")
        monkeypatch.setattr(set_pass_rule, "round_design", lambda held: round_design if held is posterior else None)
        page.open_check("report")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        assert [key for key, row in held.report_form.rows.items() if row.is_shown()] == []
        assert "round" in held.lead.plain_text()
        assert held.map_form.rows["design"].words() == "At its round's design"
        held.run_button.click()
        held.map_button.click()
        calls = _the_calls(seen)
        assert calls[0] == ("report_sets", (cfg, posterior), {"device": "cuda"}, "report")
        assert calls[1] == ("map_sets", (cfg, posterior, round_design), {"prior_draws": 8, "device": "cuda"},
                            "local_map")


def test_a_run_locks_the_page_and_its_stop_leaves_the_last_record(tmp_path, monkeypatch):
    """While a run is live the page's fields and its two run buttons are locked, what it shows stays, and nothing is
    read; once the run is over they are given back."""
    from core.artifacts import default_store
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        _write_report(default_store(), cfg, posterior, prior, _report(
            {"bench": [_subset(("x", "p"), dict.fromkeys(_box(cfg), 0.31))]}, digests=_digests(cfg, posterior)))
        page.read_facts()
        page.open_check("report")
        held = page.report_page
        page.set_controls_enabled(False)
        assert not held.report_form.isEnabled() and not held.map_form.isEnabled()
        assert held.view.isEnabled() and held.view.narrowing.table_words() is not None
        page.set_controls_enabled(True)
        assert held.report_form.isEnabled() and held.run_button.isEnabled() and held.map_button.isEnabled()


def test_the_keyboard_goes_to_the_pages_way_back_and_returns_to_its_row(tmp_path, monkeypatch):
    """On the live Checks page the report's page takes the keyboard on its way back, which hands it back to the row it
    was opened from; the Tab key's order holds every control of the page in the order it is read."""
    from PySide6.QtWidgets import QApplication
    from tests._window_helpers import in_front, shown_off_screen
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, _posterior):
        window = screen.window()
        shown_off_screen(window, 1400, 900)
        screen.show_step("checks")
        QApplication.processEvents()
        try:
            with in_front(window):
                page.telling["local_map"].button.click()
                QApplication.processEvents()
                held = page.report_page
                assert page.open_key == "local_map" and page.back.hasFocus(), QApplication.focusWidget()
                stops = page.region_stops()
                wanted = [page.back, *held.report_form.stops(), held.run_button, *held.map_form.stops(), held.map_button]
                assert stops[:len(wanted)] == wanted
                page.back.click()
                QApplication.processEvents()
                assert page.telling["local_map"].button.hasFocus(), QApplication.focusWidget()
        finally:
            window.hide()


# ── step 1's rough report ──
def _tiny_rough(monkeypatch, store, cfg, experiment, *, prior_draws: int = 1, created=None, **named):
    """A rough report written by the engine itself, its simulation standing in: the record as the engine lays it out."""
    from core.SBI import local_map
    from tests._fixtures import _store_dated
    from tests.test_local_map import _Told, _Unsimulated
    calls = 1 + 2 * len(_box(cfg))
    reader = _Told(lambda point, call, rows: (
        np.random.default_rng(1000 * point + call).normal(size=(rows, 6)), np.ones(rows, dtype=bool)), calls)
    with monkeypatch.context() as patched:
        patched.setattr(local_map, "SetSimulator", _Unsimulated)
        patched.setattr(local_map, "StatisticsReader", lambda: reader)
        patched.setattr(local_map.torch.cuda, "is_available", lambda: True)
        with _store_dated(store, created):
            return local_map.rough_sets(cfg, experiment, prior_draws=prior_draws, cells=(), seed=3, replicates=64,
                                        store=store, **named)


def test_the_rough_report_runs_from_step_1_on_the_box(tmp_path, monkeypatch):
    """"The rough report…", under step 1's experiment, opens the page in the place of the form, at the bounds file step 2
    remembers, both variables ticked, every cell that holds the box and eight draws; it says that no prior is in use and
    the draws are of the box. Opening it starts nothing and asks nothing of the card. "Run the rough report" hands the
    stage the experiment shown on step 1 and a configuration of the bounds file chosen, made as the Prior step makes it,
    with no prior; a variable or a cell unticked leaves those ticked named. Nothing of step 2 or of the session
    changes."""
    from core import cli, config
    from core.gui import remembered, settings as st
    from core.SBI import local_map
    with _step_1(tmp_path, monkeypatch) as (screen, page, cfg, _prior):
        seen = recording_dispatch(monkeypatch)
        on_step_2, in_use = screen.prior_panel.bounds_picker.key(), screen.session.cfg
        monkeypatch.setattr(cli, "detect_device", lambda: pytest.fail("the card was asked of"))
        assert page.rough_button.text() == "The rough report…"
        page.rough_button.click()
        held = page.rough_page
        assert held.isVisibleTo(page) and not page.form.isVisibleTo(page)
        rows = held.form.rows
        assert rows["bounds"].value() == "master_tier1.txt"
        assert rows["variables"].is_shown() and rows["variables"].value() == ("x", "p")
        assert rows["cell"].value() == tuple(rows["cell"].widget.boxes) and "master_spont_tier1" in rows["cell"].value()
        assert rows["prior_draws"].value() == 8 and rows["prior_draws"].label_text() == "Draws from the box"
        assert "no prior" in " ".join(one.plain_text() for one in rows["prior_draws"].under).lower()
        assert seen == []
        monkeypatch.setattr(cli, "detect_device", config.cpu_device)
        held.run_button.click()
        (fn, args, kwargs), = seen
        made, experiment = args
        assert fn is local_map.rough_sets and experiment.name == "development-two"
        assert made.sources["bounds"].replace("\\", "/").endswith("bounds/master_tier1.txt")
        assert list(made.params_dict) == list(typed_cfg("master_tier1.txt").params_dict)
        assert _the_calls(seen)[0][2:] == ({"prior_draws": 8, "device": "cuda"}, "rough")
        spec = kwargs["spec"]
        assert (spec.word, spec.place, spec.name) == ("Check", ("inference", "model"), "The rough report")
        rows["variables"].widget.boxes["p"].setChecked(False)
        rows["cell"].widget.boxes["master_spont_tier1"].setChecked(False)
        held.run_button.click()
        own = _the_calls(seen)[1][2]
        left = tuple(name for name in rows["cell"].widget.boxes if name != "master_spont_tier1")
        assert own == {"variables": ("x",), "cells": left, "prior_draws": 8, "device": "cuda"}
        assert (screen.prior_panel.bounds_picker.key(), screen.session.cfg) == (on_step_2, in_use)
        assert st.settings().value(remembered.SETS_BOUNDS_KEY) == "master_tier1.txt"
        page.back.click()
        assert page.form.isVisibleTo(page) and not held.isVisibleTo(page)
        assert screen.config_panel.form.rows["experiment"].value() == "development-two"


def test_the_rough_page_shows_the_latest_record_of_its_experiment_and_bounds_file(tmp_path, monkeypatch):
    """The page shows the newest rough report of the experiment and the bounds file it stands at, matched by what the
    files hold, and says what it was made from; with another bounds file chosen it is not shown. Once the bounds file is
    edited the record of it is no longer shown, and the page says there is one."""
    from core import config
    from core.artifacts import default_store
    from core.experiments import read_experiment
    with _step_1(tmp_path, monkeypatch) as (screen, page, _cfg, _prior):
        folder = tmp_path / TYPED_MODEL / "bounds"
        shutil.copytree(config.bounds_folder(TYPED_MODEL), folder)
        monkeypatch.setattr(config, "bounds_folder", lambda _model: folder)
        cfg = screen.session.draft.make_config(str(folder / "master_tier1.txt"), hw=config.cpu_device())
        experiment = read_experiment(config.experiments_folder(TYPED_MODEL) / "development-two.json")
        store = default_store()
        _tiny_rough(monkeypatch, store, cfg, experiment, created=_at(8))
        page.rough_button.click()
        held = page.rough_page
        view = held.view
        (block,) = view.points
        assert block.region.table_words().rows[0][0] == _box(cfg)[0]
        said = " ".join(view.words())
        for words in ("development-two", "master_tier1.txt", "x and p", "18 Dec 2026"):
            assert words in said, (words, said)
        held.form.rows["bounds"].widget.setCurrentIndex(held.form.rows["bounds"].widget.findData("master.txt"))
        page.read_facts()
        assert view.points == [] and "18 Dec 2026" not in " ".join(view.words())
        held.form.rows["bounds"].widget.setCurrentIndex(held.form.rows["bounds"].widget.findData("master_tier1.txt"))
        page.read_facts()
        assert len(view.points) == 1
        edited = folder / "master_tier1.txt"
        edited.write_text(edited.read_text(encoding="utf-8") + "\n# a remark\n", encoding="utf-8")
        page.read_facts()
        said = " ".join(view.words())
        assert view.points == [] and "18 Dec 2026" in said and "changed since" in said, said


def test_the_rough_page_refuses_under_its_own_rows_and_says_a_box_it_cannot_read(tmp_path, monkeypatch):
    """With nothing remembered no bounds file is chosen, and the press is refused under the page's bounds file; a file
    that cannot be read says why under it and is refused the same; no variable ticked is refused under the variables; no
    cell and no draw under the points. A model with no bounds file says so. Each tells where to mend it on this page,
    and nothing starts."""
    from core import config
    from core.gui import remembered
    with _step_1(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior):
        folder = tmp_path / TYPED_MODEL / "bounds"
        shutil.copytree(config.bounds_folder(TYPED_MODEL), folder)
        (folder / "broken.txt").write_text("# Parameters\nk = not a range\n", encoding="utf-8")
        monkeypatch.setattr(config, "bounds_folder", lambda _model: folder)
        remembered.put_many([(remembered.SETS_BOUNDS_KEY, "")])
        seen = recording_dispatch(monkeypatch)
        page.rough_button.click()
        held = page.rough_page
        rows = held.form.rows
        assert rows["bounds"].widget.currentIndex() == -1

        def press() -> tuple:
            forget_asked()
            held.run_button.click()
            return asked().sentence, asked().beneath

        sentence, beneath = press()
        assert (rows["bounds"].line.kind, rows["bounds"].line.words) == ("err", sentence)
        assert "bounds file" in sentence and "on this page" in beneath
        rows["bounds"].widget.setCurrentIndex(rows["bounds"].widget.findData("broken.txt"))
        page.read_facts()
        assert rows["bounds"].line.kind == "err" and rows["bounds"].line.words
        sentence, _beneath = press()
        assert (rows["bounds"].line.kind, rows["bounds"].line.words) == ("err", sentence)
        rows["bounds"].widget.setCurrentIndex(rows["bounds"].widget.findData("master_tier1.txt"))
        page.read_facts()
        assert rows["bounds"].line.kind != "err"
        for box in rows["variables"].widget.boxes.values():
            box.setChecked(False)
        sentence, beneath = press()
        assert sentence == "Tick at least one variable." and rows["variables"].line.words == sentence
        assert "step 5" not in beneath
        rows["variables"].widget.boxes["x"].setChecked(True)
        for box in rows["cell"].widget.boxes.values():
            box.setChecked(False)
        rows["prior_draws"].widget.setText("0")
        sentence, _beneath = press()
        assert rows["cell"].line.words == sentence and "point" in sentence
        rows["prior_draws"].widget.setText("-1")
        sentence, beneath = press()
        assert rows["prior_draws"].line.words == sentence
        assert beneath == "Set it in 'Draws from the box' on this page."
        assert seen == []
        page.back.click()
        for path in folder.glob("*.txt"):
            path.unlink()
        page.rough_button.click()
        assert "no bounds file" in " ".join(one.plain_text() for one in rows["bounds"].under).lower()


def test_what_moved_under_the_rough_page_is_said_and_starts_nothing(tmp_path, monkeypatch):
    """A press reads the files again first. A bounds file that has gone is named and no other is taken for it; an
    experiment that has gone leaves another shown on the form, which the page names; each starts nothing, and the next
    press runs, or is refused, on what the page then shows. What was wrong with one bounds file is not said of the next
    one chosen. While the page stands in the form's place no line speaks of a choice below it."""
    from core import config
    with _step_1(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior):
        for kind in ("bounds", "experiments"):
            folder = getattr(config, f"{kind}_folder")(TYPED_MODEL)
            shutil.copytree(folder, tmp_path / "held" / TYPED_MODEL / kind)
            monkeypatch.setattr(config, f"{kind}_folder", lambda _model, at=tmp_path / "held" / TYPED_MODEL / kind: at)
        (tmp_path / "held" / TYPED_MODEL / "bounds" / "broken.txt").write_text("# Parameters\nk = no\n", encoding="utf-8")
        page.experiment_choice.setCurrentIndex(page.experiment_choice.findData("bench-two"))
        page.read_facts()
        assert page.in_use.pending.isVisibleTo(page)
        seen = recording_dispatch(monkeypatch)
        page.rough_button.click()
        held, rows = page.rough_page, page.rough_page.form.rows
        assert held.title.text() == "The rough report of 'bench-two'"
        assert not page.in_use.pending.isVisibleTo(page)
        chosen = rows["bounds"].widget
        chosen.setCurrentIndex(chosen.findData("broken.txt"))
        page.read_facts()
        assert rows["bounds"].line.kind == "err"
        chosen.setCurrentIndex(chosen.findData("master_tier1.txt"))
        assert rows["bounds"].line.kind != "err", "said of another file"
        page.read_facts()
        rows["variables"].widget.boxes["p"].setChecked(False)
        (tmp_path / "held" / TYPED_MODEL / "experiments" / "bench-two.json").unlink()
        held.run_button.click()
        now = page.experiment_choice.currentData()
        assert now != "bench-two" and held.title.text() == f"The rough report of '{now}'"
        assert now in held.notice.sentence.plain_text() and held.notice.isVisibleTo(held)
        assert seen == []
        (tmp_path / "held" / TYPED_MODEL / "bounds" / "master_tier1.txt").unlink()
        held.run_button.click()
        assert "'master_tier1.txt'" in held.notice.sentence.plain_text() and seen == []
        assert chosen.currentIndex() == -1
        forget_asked()
        held.run_button.click()
        assert "bounds file" in asked().sentence and seen == []
        page.back.click()
        assert page.in_use.pending.isVisibleTo(page)


def test_an_experiment_of_one_variable_offers_none_and_an_experiment_refused_opens_nothing(tmp_path, monkeypatch):
    """For an experiment of one variable the page shows no row of variables and names none to the stage. With step 1's
    own form refused, as with an experiment whose file cannot be read, the page does not open: the form's own row keeps
    the refusal."""
    from core import config
    with _step_1(tmp_path, monkeypatch, experiment="development") as (_screen, page, _cfg, _prior):
        seen = recording_dispatch(monkeypatch)
        page.rough_button.click()
        held = page.rough_page
        assert not held.form.rows["variables"].is_shown()
        held.run_button.click()
        assert seen[0][1][1].name == "development" and "variables" not in _the_calls(seen)[0][2]
        page.back.click()
        folder = tmp_path / TYPED_MODEL / "experiments"
        folder.mkdir(parents=True)
        (folder / "development.json").write_text("{ not an experiment", encoding="utf-8")
        monkeypatch.setattr(config, "experiments_folder", lambda _model: folder)
        page.read_facts()
        forget_asked()
        page.rough_button.click()
        assert page.form.isVisibleTo(page) and not held.isVisibleTo(page)
        assert page.form.rows["experiment"].line.kind == "err" and asked().sentence
        assert len(seen) == 1


def test_the_threshold_and_points_are_never_remembered(tmp_path, monkeypatch):
    """After a report, a map and a rough report started at choices of a person's own, and a relaunch, the threshold is
    blank, the draws are eight, the designs and the points are ticked as they open and no confirming posterior is
    picked; the rough report opens at the bounds file step 2 remembers, which its own choice did not move."""
    from core.artifacts import default_store
    from core.gui import remembered, settings as st
    from tests._fixtures import build_inference, install_config
    with _step_1(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        store = default_store()
        two, _experiment = two_variable_set_posterior(store, cfg, prior, name="two")
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        seen = recording_dispatch(monkeypatch)
        page.rough_button.click()
        rough = page.rough_page.form.rows
        rough["bounds"].widget.setCurrentIndex(rough["bounds"].widget.findData("master.txt"))
        page.read_facts()
        rough["prior_draws"].widget.setText("3")
        page.rough_page.run_button.click()

        def checks(inference):
            inference.session.posterior = two
            inference.refresh_gates()
            panel = inference.validate_panel
            panel.read_facts()
            panel.open_check("report")
            return panel.report_page

        held = checks(screen)
        report, mapped = held.report_form.rows, held.map_form.rows
        report["threshold"].widget.setText("0.7")
        report["design"].widget.boxes["largest"].setChecked(False)
        picker = report["confirm"].widget.lists["p"]
        picker.setCurrentIndex(picker.findData(one.id))
        mapped["prior_draws"].widget.setText("2")
        mapped["cell"].widget.boxes["master_weak"].setChecked(False)
        held.run_button.click()
        held.map_button.click()
        assert len(seen) == 3
        assert st.settings().value(remembered.SETS_BOUNDS_KEY) == "master_tier1.txt"
        draft, again = screen.session.draft, build_inference()
        again.session.draft, again.session.inf_prior = draft, prior
        install_config(again, cfg)
        held = checks(again)
        report, mapped = held.report_form.rows, held.map_form.rows
        assert report["threshold"].value() is None and report["confirm"].value() == {}
        assert report["design"].value() == _THREE and mapped["prior_draws"].value() == 8
        assert mapped["cell"].value() == tuple(mapped["cell"].widget.boxes)
        page = again.config_panel
        page.read_facts()
        page.rough_button.click()
        rough = page.rough_page.form.rows
        assert rough["bounds"].value() == "master_tier1.txt" and rough["prior_draws"].value() == 8
