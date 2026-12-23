"""The identifiability report in the window: the Checks step's page of the report and the local map, step 1's page of the
rough report, and the view both show a record in.

THE VIEW
    * a report's table has a row a design and set of variables and a column a parameter, marks a row its training drew
      rarely, and lists each row's directions weakest first; with no threshold nothing says a variable is needed;
    * a map's point is a block: its information with its error, "unbounded" where the engine gave none, its mean's
      part and its scatter's, "not read" with the reason, an average's own reading before its trainings', and nothing
      of the angles between points;
    * what a record does not say is not concluded from it: a claim its confirming posterior refutes says the figure that
      does; a log ratio that left observations out, a coverage below its line or not read, a time scale drawn again, a
      reading that is biased or a lower bound, and what an information is measured against, are each said, and a
      record's limits stand word for word behind a link.

THE PAGES
    * each opens in the place of its step's form and goes back, computing nothing and touching no card;
    * each hands its stage what it shows, and leaves out what the stage's own default says;
    * a rule of the page broken is refused under the page's own row, and nothing starts;
    * a record of another posterior, or one read at other recordings than its designs hold now or at a file that has
      changed since, a confirming posterior's designs among them, is never shown as the current one, and the page says
      there is one and why; a point whose cell's file has moved on says so beside its name; and a rough report drawn
      from a prior is not the page's own;
    * a design is offered by the name every posterior of the model reads it by, and a posterior to confirm is asked for
      only of a variable the training left out of some designs;
    * a posterior brought into use while a run is live is never shown as the last one: neither the last one's name, nor
      its rows, nor its designs' sentences;
    * a choice is put back only with a word on the page, a thing left unticked stays so when it goes and returns, and
      nothing but step 2's bounds file is remembered;
    * nothing read is not nothing there: opened while a run is live, the page offers what the last reading found, with
      every choice as it stood, and a record whose designs no reading has looked at since it was made is shown with
      words that say so, never as one of changed files.
"""
import contextlib
import json
import shutil
from dataclasses import replace
from datetime import datetime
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
def _subset(variables, narrowing: dict, *, rarely: bool = False, coverage: float = 0.953, left_out: int = 0,
            redrawn: int = 0) -> dict:
    """One set of variables read at a design, as a report's record holds it: each parameter of ``narrowing`` with its
    narrowing and its coverage, a direction a parameter, narrowest first, the log ratio, with the differences it left
    out of the observations read, and the time scales drawn again."""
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
            "log_ratio": {"mean": 14.33, "standard_error": 0.112, "observations": 996 - left_out, "left_out": left_out},
            "observations": {"simulated": 1000, "read": 996, "left_out": 4, "time_scales_redrawn": redrawn},
            "non_finite_draws": 0}


def _nothing_ranked(entry: dict) -> dict:
    """``entry`` as the engine writes a set of variables none of whose observations gave a draw to rank: no coverage, no
    line and no narrowing, every level said not to hold, and no log ratio."""
    return {**entry, "parameters": [{"name": one["name"], "narrowing": None, "holds": False,
                                     "coverage": [{"level": level["level"], "coverage": None, "line": None,
                                                   "holds": False} for level in one["coverage"]]}
                                    for one in entry["parameters"]],
            "log_ratio": {"mean": None, "standard_error": None, "observations": 0, "left_out": 996}}


def _unread(variables) -> dict:
    return {"variables": list(variables), "readable": False}


def _report(designs: dict, *, digests=None, threshold=None, claims=(), not_judged=(), confirming=(),
            linear=("s",)) -> dict:
    """A report's results over ``designs``, each name its subsets, and what it keeps of the design ``digests``' own: its
    digest alone, as an earlier build wrote it, or the whole of what a record keeps of one."""
    from core.SBI import set_report
    names = [one["name"] for one in next(one for held in designs.values() for one in held
                                         if one["readable"])["parameters"]]
    return {"mode": "sets", "what": "identifiability report", "seed": 1, "observations": 1000, "n_samples": 1000,
            "threshold": threshold,
            "coordinates": {"logged": [name for name in names if name not in linear],
                            "linear": [name for name in names if name in linear]},
            "designs": [{**_kept(name, digests), "subsets": held} for name, held in designs.items()],
            "claims": list(claims), "not_judged": list(not_judged), "confirming": list(confirming),
            "limits": list(set_report.LIMITS)}


def _kept(name: str, digests) -> dict:
    """What a record keeps of the design ``name``: ``digests``' own of it, its digest alone or all of it."""
    held = (digests or {}).get(name, "0" * 64)
    return {**held, "name": name} if isinstance(held, dict) else {"name": name, "sha256": held}


def _claim(variable, parameter, *, status="unconfirmed", narrowing=0.4, design="bench") -> dict:
    return {"variable": variable, "parameter": parameter, "status": status, "unread": [],
            "by": [{"design": design, "variables": ["x", "p"], "narrowing": narrowing, "rarely_drawn": False}]}


def _confirmed(variable, narrowing: dict, *, posterior="20261218T000000", digests=None) -> dict:
    """What a posterior trained without ``variable`` was read to, as a report's record holds it: at each design of
    ``narrowing`` each parameter's, and the digest, ``digests``' own, of the design's file of the variables it reads."""
    return {"variable": variable, "posterior": posterior,
            "designs": [{**_kept(name, digests),
                         "parameters": [{"name": one, "narrowing": value} for one, value in held.items()]}
                        for name, held in narrowing.items()]}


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
    from core.SBI import local_map
    read_by = {"step": 0.03} if route == "differences" else {"cloud": {"calls": 32, "spread": 0.05}}
    limits = [local_map.MAP_LIMIT if what == "local map" else local_map.ROUGH_LIMIT]
    return {"mode": "sets", "what": what, "design": {"name": design, "sha256": digest}, "variables": ["x", "p"],
            "parameters": list(names), "route": route, **read_by, "replicates": 1024, "seed": 1,
            "coordinates": {"logged": [n for n in names if n != "s"], "linear": [n for n in names if n == "s"],
                            "spread": {n: 1.0 for n in names}},
            "points": list(points), "angles": {"a / b": [81.5, 85.0, 89.0]},
            "limits": limits + ([local_map.CLOUD_LIMIT] if route == "cloud" else [local_map.NO_HALVES_LIMIT])}


def _view():
    from core.gui.widgets.identifiability_view import IdentifiabilityView
    qt_app()
    return build_part(IdentifiabilityView)


def _digests(cfg, posterior, names=_THREE) -> dict:
    from core.SBI import set_calibration, set_pass_rule
    return {name: set_calibration.design_digest(set_pass_rule.read_design(cfg, posterior, name)) for name in names}


def _read_at(cfg, posterior, names=_THREE) -> dict:
    """The experiment ``posterior`` is read at now at each design of ``names``."""
    from core.SBI import set_pass_rule
    return {name: set_pass_rule.read_design(cfg, posterior, name) for name in names}


def _box(cfg) -> list:
    return list(cfg.params_dict) + list(cfg.rescale_params)


def _write_report(store, cfg, posterior, prior, results, *, created=None) -> str:
    return write_diagnostic(store, cfg, diagnostic="sets", variant="identifiability report",
                            parents={"posterior": posterior.id, "prior": prior.id}, created=created, results=results)


def _write_map(store, cfg, posterior, prior, results, *, created=None) -> str:
    return write_diagnostic(store, cfg, diagnostic="sets", variant="local map",
                            parents={"posterior": posterior.id, "prior": prior.id}, created=created, results=results)


def _cell(cfg, folder, name: str) -> dict:
    """The values of the cell ``name`` of ``folder`` as a point's record holds them, read as the engine reads a cell."""
    from core.SBI import local_map
    return {one: float(value) for one, value in zip(_box(cfg), local_map._cell_values(
        cfg, folder / f"{name}.txt", (folder / f"{name}.txt").read_bytes()))}


def _with_another(text: str, name: str, value: float) -> str:
    """The text of a cell's file with the value of the parameter ``name``, ``value``, moved by a hundredth of it."""
    lines = text.splitlines()
    at, = [at for at, line in enumerate(lines) if line.replace(" ", "").startswith(f"{name}=")]
    lines[at] = f"{name} = {value * 1.01!r}"
    return "\n".join(lines) + "\n"


def _folder_of(monkeypatch, tmp_path, kind: str):
    """The model's folder of ``kind``, copied, the copy taken for it from here on."""
    from core import config
    folder = tmp_path / "copied" / TYPED_MODEL / kind
    shutil.copytree(getattr(config, f"{kind}_folder")(TYPED_MODEL), folder)
    monkeypatch.setattr(config, f"{kind}_folder", lambda _model: folder)
    return folder


def _counted(monkeypatch) -> list:
    """The names of the cell files read from here on, one a reading."""
    from core.Helpers import file_manager
    real, read = file_manager.parse_values_file, []

    def parse(path, **how):
        read.append(str(path).replace("\\", "/").rsplit("/", 1)[-1])
        return real(path, **how)

    monkeypatch.setattr(file_manager, "parse_values_file", parse)
    return read


def _at(hour: int) -> datetime:
    """The hour of 18 December 2026 where the computer is, the day the window says of a record made then."""
    return datetime(2026, 12, 18, hour).astimezone()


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
    assert any("Your usual set, x and p" in words for words in said), said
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
    assert table.columns == ("Recordings and variables", "k", "tau", "s", "n", "Least coverage at 0.95", "Log ratio")
    assert table.rows == (
        ("Your usual set, x and p", "0.310", "0.520", "0.900", "0.400", "0.953 (0.922)", "14.33 ± 0.11"),
        ("development-two, x and p", "0.200", "0.300", "0.400", "not read", "0.953 (0.922)", "14.33 ± 0.11"))
    assert sum("p alone" in words for words in view.words()) == 1, view.words()
    shown = view.directions.table_words()
    assert shown.columns == ("Direction", "Narrowing") and shown.headings == {0, 4}
    assert [row[1] for row in shown.rows] == ["", "0.400", "0.300", "0.200"] * 2
    assert (shown.rows[0][0], shown.rows[4][0]) == ("Your usual set, x and p", "development-two, x and p")
    assert shown.rows[2][0] == "exp(1 s) · k^−0.4 · tau^−0.4 · n^−0.4", shown.rows[2]
    assert shown.rows[3][0] == "tau^1 · k^−0.4 · exp(−0.4 s) · n^−0.4", shown.rows[3]
    view.every_direction.click()
    assert len(view.directions.table_words().rows) == 10
    view.every_direction.click()
    assert len(view.directions.table_words().rows) == 8


def test_a_direction_leads_with_the_parameters_that_carry_it():
    """A power says how strongly a parameter enters a direction, not how much of the direction is its own: one whose
    prior is narrow takes a large power and may be hardly any of it. Where the record holds each parameter's spread, as
    a map's does, a direction leads with the parameters that carry it, the first of them to the power 1, and leaves out
    those that are under a tenth of its largest; a report made before its records held any has its largest powers said
    whatever they are, and the table says what a large power means."""
    loadings = [{"name": "T", "power": 1.0}, {"name": "tau", "power": -0.2}, {"name": "s", "power": 0.1},
                {"name": "k", "power": 0.004}, {"name": "n", "power": 0.002}]
    names = ["k", "tau", "s", "T", "n"]
    read = _reading(names)
    read["weakest"] = [{"eigenvalue": 0.25, "loadings": loadings}]
    held = _map([_point(("one",), members=[{"member": "one", **read}])], names)
    held["coordinates"]["spread"] = {"k": 1.0, "tau": 1.0, "s": 4.0, "T": 0.03, "n": 1.0}
    view = _view()
    view.show_map(held)
    assert view.points[0].directions.table_words().rows[0][0] == "exp(1 s) · tau^−2 · …"
    subset = _subset(("x", "p"), {"k": 0.31, "tau": 0.52, "s": 0.9, "T": 1.0, "n": 0.5})
    subset["directions"] = [{"narrowing": 0.9, "loadings": loadings}]
    view.show_report(_report({"bench": [subset]}))
    table = view.directions.table_words()
    assert table.rows[1][0] == "T^1 · tau^−0.2 · exp(0.1 s) · k^0.004 · …"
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
                                              "Your usual set, x and p"]
    assert "rarely drawn" in table.footnote.lower() and "1 %" in table.footnote
    view.show_report(_report({"bench": [_subset(("x", "p"), both)]}))
    assert not [words for words in view.words() if "rarely" in words.lower()]


def test_a_claim_with_no_confirming_posterior_reads_not_confirmed():
    """With a threshold each variable and parameter reads needed, not needed or cannot be judged, with the narrowest the
    sets holding the variable reach beside the narrowest of those without it. A claim no posterior trained without the
    variable was read for is not confirmed, and the table says why; one read for it is confirmed where the record has it
    so, and a claim whose confirming posterior a design could not read is not confirmed for that."""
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
    for status, read, words in (("confirmed", 0.8, "confirmed"),
                                ("unconfirmed", None, "not confirmed: a set of recordings could not be read")):
        view.show_report(_report(designs, threshold=0.7, claims=[{**claim, "status": status}], not_judged=not_judged,
                                 confirming=[_confirmed("p", {"bench": {"k": read, "tau": 0.9, "n": 0.5}})]))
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


def test_an_averages_point_not_read_names_a_training_by_its_number_and_never_by_its_record():
    """The engine says which training of an average a point could not be read for by its record's id. Where another
    point of the map lists the trainings, the view gives the training's number among them; where none does, as with one
    point and that one not read, it says that it is one of the average's trainings."""
    names, first, second = ["k", "tau"], "20261216T214900", "20261217T010203-2"
    why = f"the member {second}'s numbers: no number varied, so nothing is read"
    read = _reading(names)
    mean = {key: value for key, value in read.items() if key in (
        "information_mean", "information_scatter", "fisher_mean", "fisher_scatter", "scatter_unread", "eigenvalues",
        "weakest", "fisher", "noise_angles")}
    whole = _point(draw=2, members=[{"member": first, **read}, {"member": second, **read}], mean=mean)
    view = _view()
    for points, said in (
            ([_point(draw=1, unread=why), whole],
             "Draw 1: not read. Training 2's numbers: no number varied, so nothing is read."),
            ([_point(draw=1, unread=why)],
             "Draw 1: not read. The numbers of one of its trainings: no number varied, so nothing is read.")):
        view.show_map(_map(points, names))
        assert view.points[0].words() == [said]
        assert second not in " ".join(view.words())


# ── what a record does not say is not concluded ──
def test_a_claim_the_confirming_posterior_refutes_says_the_figure_that_does():
    """A claim whose confirming posterior reaches the threshold without the variable says so with the least narrowing it
    reads and the design it reads it at, and beside it that the variable is needed for this posterior alone; the row of
    the list counts that claim apart from the others, and says why. A claim that posterior confirms, and one a design of
    it could not read, read as they did."""
    from core.gui import check_readings
    from core.gui.panels.inference import report_page
    read = {"k": 0.4, "tau": 0.5, "n": 0.6}
    designs = {name: [_subset(("x", "p"), read), _subset(("x",), dict.fromkeys(read, 0.8)), _unread(("p",))]
               for name in _THREE}
    without = {"spontaneous-pair": {"k": 0.679, "tau": 0.71, "n": None}, "bench": {"k": 0.674, "tau": 0.72, "n": 0.9},
               "largest": {"k": 0.665, "tau": 0.73, "n": 0.9}}
    claims = [_claim("p", "k", status="not confirmed"), _claim("p", "tau", status="confirmed"), _claim("p", "n")]
    results = _report(designs, threshold=0.7, claims=claims, confirming=[_confirmed("p", without)],
                      not_judged=[{"variable": "x", "reason": "no readable pair leaves it out"}])
    view = _view()
    view.show_report(results)
    table = view.claims.table_words()
    said = {row[0]: row[4] for row in table.rows}
    assert said["k"] == "not confirmed: a posterior trained without it narrows it to 0.665 at The largest set"
    assert said["tau"] == "confirmed" and said["n"] == "not confirmed: a set of recordings could not be read"
    needed = {row[0]: row[3] for row in table.rows}
    assert (needed["k"], needed["tau"], needed["n"]) == ("needed, for this posterior alone", "needed", "needed")
    claims[0]["by"][0]["rarely_drawn"] = claims[1]["by"][0]["rarely_drawn"] = True
    view.show_report(results)
    needed = {row[0]: row[3] for row in view.claims.table_words().rows}
    assert needed["k"] == "needed, for this posterior alone, at a set of recordings rarely drawn"
    assert needed["tau"] == "needed, at a set of recordings rarely drawn"
    assert "confirms or refutes" in table.caption and "confirms or refutes" in report_page.CONFIRMING_HINT
    manifest = {"kind": "diagnostic", "body": {"diagnostic": "sets", "variant": "identifiability report",
                                               "results": results}}
    words = check_readings.read_set("report", manifest).words
    assert words == ("Read at 3 sets of recordings. At a threshold of 0.7 it makes 3 claims that a parameter needs a variable: "
                     "1 confirmed, 1 not confirmed, 1 refuted, since a posterior trained without the variable reaches "
                     "the threshold too."), words
    results["claims"] = claims[1:]
    words = check_readings.read_set("report", manifest).words
    assert words.endswith("it makes 2 claims that a parameter needs a variable: 1 confirmed, 1 not confirmed."), words


def test_the_row_never_says_a_variable_is_needed_where_nobody_confirmed_it_or_none_can_be_judged():
    """The row of the list reads the claims as the engine makes them. With no posterior to confirm them they are claims,
    not confirmed, and no word says that a variable is needed; where every set of variables read holds every variable, as
    for a posterior of one variable or of two kept in every design, nothing can be judged, and the row says so and not
    that nothing is needed; and where a variable could be judged and no claim is made, it says that."""
    from core.gui import check_readings
    from core.SBI import set_report

    def said(narrowing: dict, variables) -> str:
        names = ("k", "tau")
        claims, not_judged = set_report.needed_claims(narrowing, variables, names, 0.7)
        held = _report({"bench": [_subset(subset, values) for (_design, subset), values in narrowing.items()]},
                       threshold=0.7, claims=claims, not_judged=not_judged)
        manifest = {"kind": "diagnostic", "body": {"diagnostic": "sets", "variant": "identifiability report",
                                                   "results": held}}
        return check_readings.read_set("report", manifest).words.removeprefix("Read at 'Your usual set'. ")

    both, alone = ("bench", ("x", "p")), ("bench", ("x",))
    low, high = {"k": 0.4, "tau": 0.5}, {"k": 0.9, "tau": 0.9}
    assert said({both: low, alone: high}, ("x", "p")) == (
        "At a threshold of 0.7 it makes 2 claims that a parameter needs a variable: 2 not confirmed.")
    assert said({both: {"k": 0.4, "tau": 0.9}, alone: high}, ("x", "p")) == (
        "At a threshold of 0.7 it makes 1 claim that a parameter needs a variable: 1 not confirmed.")
    unjudged = "At a threshold of 0.7 nothing can be judged: every set of variables read holds every variable."
    assert said({alone: low}, ("x",)) == unjudged and said({both: low}, ("x", "p")) == unjudged
    assert said({both: high, alone: high}, ("x", "p")) == (
        "At a threshold of 0.7 it makes no claim that a parameter needs a variable.")


def test_a_log_ratio_that_left_differences_out_is_said_to_be_too_high():
    """A row whose log ratio left out observations whose difference was not finite says how many of how many, and that
    its figure is then too high; "at the least" is said of the rows that left none out, and of none where every row
    did. A row that left out every one has no figure, and says that."""
    view, narrowing = _view(), {"k": 0.31, "tau": 0.52}
    whole, short = _subset(("x", "p"), narrowing), _subset(("x",), narrowing, left_out=400)
    view.show_report(_report({"bench": [whole, short]}))
    said = [words for words in view.words() if "too high" in words]
    assert len(said) == 1 and "400 of 996 at Your usual set, x alone" in said[0], view.words()
    assert "x and p" not in said[0]
    assert "at the least in a row that left no observation out" in view.narrowing.table_words().footnote
    view.show_report(_report({"bench": [short]}))
    assert not [words for words in view.words() if "at the least" in words], view.words()
    view.show_report(_report({"bench": [whole]}))
    assert "at the least." in view.narrowing.table_words().footnote
    assert not [words for words in view.words() if "too high" in words]
    view.show_report(_report({"bench": [whole, _nothing_ranked(short)]}))
    assert not [words for words in view.words() if "too high" in words]
    assert any("No log ratio is read at Your usual set, x alone" in words for words in view.words()), view.words()


def test_a_coverage_not_read_is_never_too_sure_and_one_that_falls_short_is_named():
    """A row none of whose observations could be ranked is not read: nothing says the posterior is too sure of itself
    there, and a sentence says its coverage is not read. Where a parameter's coverage falls below its line the warning
    names the parameter and each level it falls short at, though the table shows another level that holds."""
    view, narrowing = _view(), {"k": 0.31, "tau": 0.52}
    view.show_report(_report({"bench": [_subset(("x", "p"), narrowing),
                                        _nothing_ranked(_subset(("x",), narrowing))]}))
    table = view.narrowing.table_words()
    assert table.rows[1] == ("Your usual set, x alone", "not read", "not read", "not read", "not read")
    assert not [words for words in view.words() if "below its line" in words], view.words()
    assert any("Coverage is not read at Your usual set, x alone" in words for words in view.words()), view.words()
    short = _subset(("x", "p"), narrowing)
    k, tau = short["parameters"]
    for one in (k, tau):
        one["holds"] = False
        one["coverage"][0].update(coverage=0.41, holds=False)
    view.show_report(_report({"bench": [short]}))
    assert view.narrowing.table_words().rows[0][3] == "0.953 (0.922)", "the level shown holds"
    said = [words for words in view.words() if "below its line" in words]
    assert len(said) == 1 and "Your usual set, x and p (k at 0.5; tau at 0.5)" in said[0], said
    tau["coverage"][1].update(coverage=0.9, holds=False)
    view.show_report(_report({"bench": [short]}))
    assert any("(k at 0.5; tau at 0.5 and 0.95)" in words for words in view.words()), view.words()


def test_the_limits_a_record_holds_are_shown_as_it_holds_them():
    """The limits of a report, of a map and of a rough report stand behind a link of their own, word for word, a limit a
    sentence, until they are asked for; a record that holds none has no link. The link is a stop of the Tab key."""
    view = _view()
    report = _report({"bench": [_subset(("x", "p"), {"k": 0.31, "tau": 0.52})]})
    names = ["k", "tau"]
    local = _map([_point(("one",), members=[{"member": "one", **_reading(names)}])], names)
    rough = _map([_point(draw=1, **_reading(names))], names, what="rough report")
    for which, shown, results, words in (("report_limits", view.show_report, report, "report"),
                                         ("map_limits", view.show_map, local, "map"),
                                         ("map_limits", view.show_map, rough, "rough report")):
        shown(results)
        limits = getattr(view, which)

        def said() -> list:
            return [one for one in view.words() if one in results["limits"]]

        assert results["limits"] and limits.button.isVisibleTo(view) and limits.button in view.stops()
        assert limits.button.text() == f"Show the limits of this {words}" and said() == []
        limits.button.click()
        assert said() == results["limits"] and limits.button.text() == f"Hide the limits of this {words}"
        limits.button.click()
        assert said() == []
        limits.button.click()
        shown({**results, "limits": []})
        assert not limits.button.isVisibleTo(view) and limits.button not in view.stops() and said() == []


def test_a_reading_that_is_biased_or_a_lower_bound_says_so():
    """A reading whose covariance was shrunk says its figures are biased by an unknown factor, and never that it is a
    lower bound; one of the mean's part alone whose covariance was not shrunk says it is a lower bound; one that read
    its scatter says neither. An average says which of its trainings' covariances were shrunk, and each of those says it
    of its own."""
    names, why = ["k", "tau"], "the whitening's covariance was shrunk, its 8 replicates too few for its 12 numbers"
    shrunk = {**_reading(names, scatter=False, why=why), "shrinkage": 0.34, "whitening_error": None}
    short = _reading(names, scatter=False, why="the halves of the whitening's 64 replicates leave freedoms of 1 and 1")
    view = _view()

    def said(**point) -> tuple:
        view.show_map(_map([_point(draw=1, **point)], names))
        words = " ".join(view.points[0].words())
        return "biased by an unknown factor" in words, "lower bound" in words

    assert said(members=[{"member": "one", **shrunk}]) == (True, False)
    assert said(members=[{"member": "one", **short}]) == (False, True)
    assert said(members=[{"member": "one", **_reading(names)}]) == (False, False)
    mean = {key: value for key, value in short.items() if key in (
        "information_mean", "information_scatter", "fisher_mean", "fisher_scatter", "scatter_unread", "eigenvalues",
        "weakest", "fisher", "noise_angles")}
    members = [{"member": "a", **_reading(names)}, {"member": "b", **shrunk}, {"member": "c", **shrunk}]
    assert said(members=members, mean=mean) == (True, False)
    assert any("trainings 2 and 3" in words for words in view.points[0].words()), view.points[0].words()
    view.points[0].more.click()
    assert ["biased by an unknown factor" in " ".join(one.words()) for one in view.points[0].trainings] == [
        False, True, True]
    assert said(members=[{"member": "a", **short}, {"member": "b", **short}], mean=mean) == (False, True)


def test_the_rough_report_is_measured_against_the_box_and_the_map_against_the_prior():
    """A rough report's information is measured against the box drawn between its limits, evenly or evenly in the
    logarithm as the model reads each parameter, and it says so and speaks of no prior's spread; a map's is measured
    against the prior, and says that."""
    view, names = _view(), ["k", "tau"]
    view.show_map(_map([_point(draw=1, **_reading(names))], names, what="rough report"))
    said = " ".join(view.map_from.words())
    assert "evenly, or evenly in the logarithm" in said and "its prior" not in said, said
    view.show_map(_map([_point(draw=1, members=[{"member": "one", **_reading(names)}])], names))
    said = " ".join(view.map_from.words())
    assert "its prior" in said and "evenly" not in said, said


def test_a_rough_report_says_how_its_draws_lie_in_the_box():
    """The draws of a rough report lie between the limits of the bounds file, evenly, and evenly in the logarithm for a
    parameter the model reads so, which the page says where they are asked for, as the view says of what it shows; and no
    prior is read, whatever prior is in use."""
    from core.gui.panels.inference import rough_page
    from core.gui.widgets import identifiability_view
    for words in (rough_page.BOX_HINT, identifiability_view.ROUGH_CAPTION):
        assert "evenly, or evenly in the logarithm for a parameter the model reads so" in words, words
    assert rough_page.BOX_HINT.startswith("No prior is read, whatever prior is in use: ")
    assert "before step 2" not in rough_page.BOX_HINT


def test_a_row_whose_time_scales_were_drawn_again_says_its_t_scale_reads_low():
    """Where a row's observations had time scales drawn again past the simulator's limit, the view says how many and
    that t_scale reads low there for that reason; a row of none is not named, and with none nothing is said. A narrowed
    posterior's record counts the rows drawn again, which are said the same."""
    view, narrowing = _view(), {"k": 0.31, "t_scale": 0.52}
    view.show_report(_report({"bench": [_subset(("x", "p"), narrowing)],
                              "largest": [_subset(("x", "p"), narrowing, redrawn=61)]}))
    said = [words for words in view.words() if "drawn again" in words]
    assert len(said) == 1 and "61 at The largest set, x and p" in said[0] and "t_scale reads low" in said[0], said
    assert "bench" not in said[0]
    narrowed = _subset(("x", "p"), narrowing)
    del narrowed["observations"]["time_scales_redrawn"]
    narrowed["observations"]["rows_redrawn"] = 1234
    view.show_report(_report({"round": [narrowed]}))
    assert any("1,234 at" in words and "t_scale reads low" in words for words in view.words()), view.words()
    view.show_report(_report({"bench": [_subset(("x", "p"), narrowing)]}))
    assert not [words for words in view.words() if "drawn again" in words]


def test_a_report_that_holds_the_spreads_ranks_its_directions_as_a_map_does():
    """Where a report's record holds each parameter's prior spread, its directions lead with the parameters that carry
    them, as a map's do, and the line that explains a large power is gone; a design whose truths were spread otherwise
    is ranked by its own spreads."""
    loadings = [{"name": "T", "power": 1.0}, {"name": "tau", "power": -0.2}, {"name": "s", "power": 0.1},
                {"name": "k", "power": 0.004}, {"name": "n", "power": 0.002}]
    subset = _subset(("x", "p"), {"k": 0.31, "tau": 0.52, "s": 0.9, "T": 1.0, "n": 0.5})
    subset["directions"] = [{"narrowing": 0.9, "loadings": loadings}]
    results = _report({"bench": [subset], "largest": [subset]})
    results["coordinates"]["spread"] = {"k": 1.0, "tau": 1.0, "s": 4.0, "T": 0.03, "n": 1.0}
    view = _view()
    view.show_report(results)
    table = view.directions.table_words()
    assert [table.rows[at][0] for at in (1, 3)] == ["exp(1 s) · tau^−2 · …"] * 2 and table.footnote == ""
    results["designs"][1]["spread"] = {**results["coordinates"]["spread"], "tau": 4.0}
    view.show_report(results)
    table = view.directions.table_words()
    assert [table.rows[at][0] for at in (1, 3)] == ["exp(1 s) · tau^−2 · …", "tau^1 · exp(−0.5 s) · …"]


def test_a_map_says_how_often_it_simulated_each_point():
    """The count a map's record holds is of one call: each point is simulated that often, and as often again at each of
    the steps about it, two a parameter, or at each of a cloud's offsets."""
    view, names = _view(), ["k", "tau", "s"]
    view.show_map(_map([_point(draw=1, members=[{"member": "one", **_reading(names)}])], names))
    lead = view.map_from.words()[0]
    assert "1,024 times" in lead and "as many times again at each of the 6 steps" in lead, lead
    cloud = _reading(names, error=dict.fromkeys(names), scatter=False, why="a cloud reads the mean alone")
    view.show_map(_map([_point(draw=1, members=[{"member": "one", **cloud}])], names, route="cloud"))
    lead = view.map_from.words()[0]
    assert "1,024 times" in lead and "as many times again at each of the 32 offsets" in lead, lead


def test_a_parameter_nothing_read_with_the_variable_cannot_be_judged():
    """A parameter that every set holding the variable left unread, with no set without it at the threshold, cannot be
    judged, and is not said not to need the variable; one a set without it brings to the threshold does not need it,
    whatever the others read."""
    view = _view()
    both, alone = _subset(("x", "p"), {"k": None, "tau": None, "n": 0.9}), _subset(("x",), {"k": 0.8, "tau": 0.6,
                                                                                          "n": 0.9})
    view.show_report(_report({"bench": [both, alone]}, threshold=0.7,
                             not_judged=[{"variable": "x", "reason": "no readable pair leaves it out"}]))
    said = {row[0]: row[3] for row in view.claims.table_words().rows}
    assert said["k"] == "cannot be judged: nothing read with it reads this parameter"
    assert said["tau"] == "not needed"
    assert said["n"] == "not needed: no set of variables reaches the threshold"


def test_a_power_is_a_plain_number_with_a_minus_sign():
    """A power of 100 or more is written out, never with a power of ten, and a power's minus is a minus sign, as every
    other figure's is."""
    view, names = _view(), ["T", "k", "tau", "s"]
    read = _reading(names)
    read["weakest"] = [{"eigenvalue": 0.25, "loadings": [{"name": "T", "power": -113.0}, {"name": "k", "power": 1720.0},
                                                         {"name": "tau", "power": -0.42}, {"name": "s", "power": -170.0}]}]
    held = _map([_point(draw=1, members=[{"member": "one", **read}])], names)
    del held["coordinates"]["spread"]
    view.show_map(held)
    (block,) = view.points
    assert block.directions.table_words().rows[0][0] == "T^−110 · k^1,700 · tau^−0.42 · exp(−170 s)"


# ── the report's page ──
def test_the_report_page_opens_from_the_checks_and_back(tmp_path, monkeypatch):
    """The third table of the Checks step lists the report and the map, not the rough report; a row's button opens the
    report's page in the place of the list and of the form, its way back the list again. Opening it starts nothing and
    asks nothing of the card. The page names the posterior and stands at its usual choices: the three designs ticked,
    another experiment of the model not, by the name each posterior of the model reads it by, every cell of the model
    that holds the box ticked, eight draws, the bench design for the map, and a threshold that is blank."""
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
        assert list(designs.boxes) == [*_THREE, "development"]
        assert [box.text() for box in designs.boxes.values()] == [
            "Two spontaneous recordings", "Your usual set", "The largest set", "development"]
        assert designs.value_or_none() == _THREE
        cells = held.map_form.rows["cell"].widget
        assert "master_spont" in cells.boxes and cells.value_or_none() == tuple(cells.boxes)
        assert held.map_form.rows["prior_draws"].value() == 8 and held.map_form.rows["design"].value() == "bench"
        assert held.report_form.rows["threshold"].value() is None
        assert not held.report_form.rows["confirm"].is_shown()
        assert seen == []
        with pytest.raises(KeyError):
            page.open_check("rough")


def test_every_design_the_page_offers_is_read_by_the_posterior_that_confirms(tmp_path, monkeypatch):
    """A claim is confirmed at the designs of the report, each read by the posterior trained without the variable from a
    file of its own variables, so a design is offered by a name both posteriors read: every one offered for the posterior
    of x and p is read by the posterior of x alone, the development experiment among them, which each reads from a file
    of its own. An experiment whose file has no other of a shorter name is offered by its own, and one whose twin is a
    design's of the pass rule is not offered beside that design."""
    from core.artifacts import default_store
    from core.refusals import Refusal
    from core.SBI import set_pass_rule
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        folder = _folder_of(monkeypatch, tmp_path, "experiments")
        one = one_variable_set_posterior(default_store(), cfg, prior, name="one")
        page.read_facts()
        page.open_check("report")
        held = page.report_page
        offered = tuple(held.designs.boxes)
        assert len(offered) > len(_THREE), "only the rule's three are offered: nothing is tested"
        read = {}
        for name in offered:
            try:
                read[name] = [set_pass_rule.read_design(cfg, each, name).name for each in (posterior, one)]
            except Refusal as refused:
                read[name] = refused.message
        assert read == {**{name: [f"{name}-two", name] for name in (*_THREE, "development")}}, read
        assert [held.map_at.itemData(at) for at in range(held.map_at.count())] == list(offered)
        shutil.copyfile(folder / "development-two.json", folder / "another-two.json")
        shutil.copyfile(folder / "development.json", folder / "spontaneous.json")     # its twin is the pair's, offered
        page.read_facts()
        assert tuple(held.designs.boxes) == (*_THREE, "another-two", "development")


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
        assert confirm.is_shown() and list(confirm.widget.lists) == ["p"], "x is in every design its training drew"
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
        held.report_form.rows["design"].widget.boxes["development"].setChecked(True)
        held.run_button.click()
        assert _the_calls(seen)[2][2] == {"designs": ("spontaneous-pair", "largest", "development"),
                                          "device": "cuda"}


def test_a_posterior_to_confirm_is_asked_for_only_where_one_could_answer(tmp_path, monkeypatch):
    """A report judges whether a variable is needed only against the sets of variables that leave it out, so a posterior
    to confirm is asked for only of a variable its training left out of some designs. Of x, kept in every design, the
    page says so with the threshold, typed or not, and offers no list; with both variables kept in every design there is
    no list at all, a threshold typed or not, and the words beside the threshold say that nothing can be judged. For a
    posterior of one variable nothing changes."""
    from core.gui.panels.inference.report_page import ONE_VARIABLE_HINT
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, posterior):
        assert dict(posterior.family.keep) == {"x": 1.0, "p": 0.5}
        page.open_check("report")
        held = page.report_page
        confirm, threshold = held.report_form.rows["confirm"], held.report_form.rows["threshold"].widget
        kept = "The training kept x in every set of recordings, so no report can judge whether it is needed."
        assert held.threshold_hint.plain_text().startswith("Blank makes no claim")
        assert held.threshold_hint.plain_text().endswith(kept)
        threshold.setText("0.7")
        assert confirm.is_shown() and list(confirm.widget.lists) == ["p"]
        family = replace(posterior.family, keep={"x": 1.0, "p": 1.0})
        screen.session.posterior = replace(posterior, family=family,
                                           experiment=replace(posterior.experiment, family=family))
        screen.refresh_gates()
        page.read_facts()
        assert held.report_form.rows["threshold"].value() == 0.7
        assert not confirm.is_shown() and not confirm.widget.lists
        assert held.threshold_hint.plain_text() == (
            "The training kept x and p in every set of recordings, so nothing can be read without them: at a "
            "threshold their need cannot be judged.")
    (tmp_path / "one").mkdir()
    with _checks_of_a_set_posterior(tmp_path / "one", monkeypatch) as (_screen, page, _cfg, _prior, _posterior):
        page.open_check("report")
        held = page.report_page
        held.report_form.rows["threshold"].widget.setText("0.7")
        assert held.threshold_hint.plain_text() == ONE_VARIABLE_HINT
        assert not held.report_form.rows["confirm"].is_shown()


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
    blank, under the draws; a confirming posterior trained on the same variables, under the confirming posterior, saying
    which to pick. Each stands under the page's own row, none asks for a correction of a file, and nothing starts. No
    cell ticked with draws left is a run at the draws alone."""
    from core.artifacts import default_store
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, _posterior):
        same, _experiment = two_variable_set_posterior(default_store(), cfg, prior, name="same", seed=9)
        page.read_facts()
        page.open_check("report")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        report, mapped = held.report_form.rows, held.map_form.rows
        refused = lambda row: (row.line.kind, row.line.words)
        for box in report["design"].widget.boxes.values():
            box.setChecked(False)
        forget_asked()
        held.run_button.click()
        assert asked().sentence == "Tick at least one set of recordings." and not asked().beneath
        assert refused(report["design"]) == ("err", "Tick at least one set of recordings.")
        report["design"].widget.boxes["bench"].setChecked(True)
        report["threshold"].widget.setText("0.7")
        picker = report["confirm"].widget.lists["p"]
        picker.setCurrentIndex(picker.findData(same.id))
        forget_asked()
        held.run_button.click()
        assert asked().sentence == ("'same' was trained on x and p, so it cannot confirm that p is needed: pick one "
                                    "trained on x.")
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
    left, by name. A design that is refused is refused under the page's own row."""
    from core.refusals import Refusal
    from core.SBI import local_map, set_pass_rule
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, _prior, posterior):
        page.open_check("local_map")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        held.map_button.click()
        (fn, args, _kwargs), = seen
        assert fn is local_map.map_sets and args[:2] == (cfg, posterior) and args[2].name == "bench-two"
        assert _the_calls(seen)[0][2:] == ({"prior_draws": 8, "device": "cuda"}, "local_map")
        cells = held.map_form.rows["cell"].widget
        cells.boxes["master_weak"].setChecked(False)
        held.map_form.rows["design"].set_value("development")
        held.map_button.click()
        assert seen[1][1][2].name == "development-two"
        left = tuple(name for name in cells.boxes if name != "master_weak")
        assert _the_calls(seen)[1][2] == {"prior_draws": 8, "cells": left, "device": "cuda"}
        held.map_form.rows["design"].set_value("bench")

        def refuse(_cfg, _posterior, name, **_given):
            raise Refusal(f"The design '{name}' is read from no file of these variables.", field="design")

        monkeypatch.setattr(set_pass_rule, "read_design", refuse)
        forget_asked()
        held.map_button.click()
        row = held.map_form.rows["design"]
        assert asked().sentence.startswith("The design 'bench' is read from ")
        assert "file in the model's folder of experiments" in asked().beneath
        assert (row.line.kind, row.line.words) == ("err", asked().sentence) and len(seen) == 2


def test_an_experiment_whose_text_cannot_be_written_as_utf_8_stops_no_reading(tmp_path, monkeypatch):
    """A file of the model's folder that reads as an experiment and whose text cannot be written back as UTF-8, half of
    a pair of codes in its words, names no digest, as one that cannot be written at all; the step reads on beside it and
    offers what it offered."""
    from core import experiments
    from core.SBI import check_sets
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior, _posterior):
        folder = _folder_of(monkeypatch, tmp_path, "experiments")
        held = json.loads((folder / "development-two.json").read_text(encoding="utf-8"))
        held["about"] = "half a pair: \ud800"
        (folder / "odd-two.json").write_text(json.dumps(held), encoding="utf-8")
        odd = experiments.read_experiment(folder / "odd-two.json")
        assert odd.about.endswith("\ud800")
        page.read_facts()
        page.open_check("report")
        assert set(_THREE) < set(page.report_page.designs.boxes)
        assert check_sets.digest(odd) is None


def test_the_cells_offered_are_those_the_engine_reads(tmp_path, monkeypatch):
    """The page offers the cells the engine's own rule takes for the box, over a folder that holds one of every kind: a
    cell of every parameter, one that leaves a parameter out, and one that does not parse."""
    from core import config
    from core.gui.panels.inference.report_page import cells_holding, cells_read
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
    engine = tuple(path.stem for path in sorted(folder.glob("*.txt")) if local_map._read_as_a_cell(cfg, path) is not None)
    offered = cells_holding(cfg, cells_read(cfg))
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


def test_a_report_confirmed_at_a_design_edited_since_is_never_the_current_one(tmp_path, monkeypatch):
    """A report of an earlier build is current only while what its confirming posteriors read can be told too. The
    posterior of x alone read the bench design from another file than the report did, and the report keeps that file's
    digest alone: once the file is edited, or gone, the report is shown no longer, on its page or in the list, and both
    say why; and with the file as it was it is shown again. A confirming posterior's design that names no digest is
    never current."""
    from core.artifacts import default_store
    from core.gui import check_lineage
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        folder, store, names = _folder_of(monkeypatch, tmp_path, "experiments"), default_store(), _box(cfg)
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        own, without = _digests(cfg, posterior), _digests(cfg, one)
        assert not set(own.values()) & set(without.values())
        read = {name: dict.fromkeys(names, 0.8) for name in _THREE}
        designs = {name: [_subset(("x", "p"), dict.fromkeys(names, 0.31)), _subset(("x",), dict.fromkeys(names, 0.8))]
                   for name in _THREE}
        results = _report(designs, digests=own, threshold=0.7, claims=[_claim("p", names[0], status="confirmed")],
                          confirming=[_confirmed("p", read, posterior=one.id, digests=without)])
        _write_report(store, cfg, posterior, prior, results, created=_at(8))
        page.read_facts()
        row = page.telling["report"]
        assert row.state.text().startswith("Done"), row.reading.plain_text()
        page.open_check("report")
        view = page.report_page.view
        assert view.narrowing.isVisibleTo(view)
        bench, text = folder / "bench.json", (folder / "bench.json").read_text(encoding="utf-8")
        edited = json.loads(text)
        edited["recordings"] = edited["recordings"][:-1]
        for now in (json.dumps(edited), None):
            if now is None:
                bench.unlink()
            else:
                bench.write_text(now, encoding="utf-8")
            page.read_facts()
            assert not view.narrowing.isVisibleTo(view) and view.claims.table_words() is None
            assert any("18 Dec 2026" in words and "changed since" in words for words in view.words()), view.words()
            assert row.state.text() == "Not run yet" and "changed since" in row.reading.plain_text()
            bench.write_text(text, encoding="utf-8")
            page.read_facts()
            assert view.narrowing.isVisibleTo(view) and row.state.text().startswith("Done")
        page.back.click()
        bench.write_text(json.dumps(edited), encoding="utf-8")
        page.read_facts()
        assert row.state.text() == "Not run yet", "judged with the page closed too"
        results["confirming"][0]["designs"][0]["sha256"] = None
        manifest = {"kind": "diagnostic", "id": "20261218T080000", "created": _at(8).isoformat(),
                    "parents": {"posterior": posterior.id}, "config": {"model": TYPED_MODEL},
                    "body": {"diagnostic": "sets", "variant": "identifiability report", "results": results}}
        told = check_lineage.told_of_posterior("report", check_lineage.SetHeld(prior=prior.id, posterior=posterior.id),
                                               [check_lineage.RecordRead("x", manifest)], _read_at(cfg, posterior))
        assert told.current is None and told.stale is not None


def test_a_point_whose_cell_has_changed_since_or_is_gone_says_so_beside_its_label(tmp_path, monkeypatch):
    """A point read at a cell keeps the values it was read at. Once the cell's file holds another value, or is gone, the
    point says so beside its label, each cell of it its own; an edit that moves no value says nothing, and the point is
    shown as it was read. Each cell's file is read once a reading of the page."""
    from core.artifacts import default_store
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        folder, names = _folder_of(monkeypatch, tmp_path, "cells"), _box(cfg)
        shutil.copyfile(folder / "master_weak.txt", folder / "the_same.txt")
        values = _cell(cfg, folder, "master_weak")
        read = {"members": [{"member": posterior.id, **_reading(names)}]}
        results = _map([_point(("master_weak", "the_same"), values=values, **read),
                        _point(draw=1, values=values, **read),
                        _point(("master_spont",), values={**values, names[0]: 2 * values[names[0]]},
                               unread="no number varied, so nothing is read")],
                       names, digest=_digests(cfg, posterior)["bench"])
        results["design"]["name"] = "bench"
        _write_map(default_store(), cfg, posterior, prior, results)
        page.read_facts()
        page.open_check("local_map")
        view = page.report_page.view

        def labels() -> list:
            return [one.region.verdict.sentence.plain_text() for one in view.points]

        since, gone = "(its cell file has changed since)", "(its cell file is gone)"
        assert labels() == ["master_weak, the_same", "Draw 1",
                            f"master_spont {since}: not read. No number varied, so nothing is read."]
        cell = folder / "master_weak.txt"
        text = cell.read_text(encoding="utf-8")
        cell.write_text(text + "\n# a remark\n", encoding="utf-8")
        page.read_facts()
        assert labels()[0] == "master_weak, the_same"
        cell.write_text(_with_another(text, names[0], values[names[0]]), encoding="utf-8")
        page.read_facts()
        assert labels()[:2] == [f"master_weak {since}, the_same", "Draw 1"]
        assert view.points[0].region.verdict.kind == "warn" and view.points[1].region.verdict.kind == "done"
        assert view.points[0].region.table_words() is not None
        (folder / "the_same.txt").unlink()
        cell.write_text("# Parameters\nk = = 3\n", encoding="utf-8")
        counted = _counted(monkeypatch)
        page.read_facts()
        assert labels()[0] == f"master_weak {since}, the_same {gone}"
        assert sorted(counted) == sorted(path.name for path in folder.glob("*.txt")), counted


def test_a_point_unticked_stays_unticked_when_its_cell_goes_and_returns(tmp_path, monkeypatch):
    """On the report's page a cell a person unticked stays unticked when its file goes and returns, and while it is gone
    the map is handed the others by name, a cell that comes meanwhile left for the person. A list with nothing in it is
    not every cell: the map is handed none, and the cells that come while nothing was unticked are ticked."""
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior, _posterior):
        folder = _folder_of(monkeypatch, tmp_path, "cells")
        page.read_facts()
        page.open_check("local_map")
        seen, held = recording_dispatch(monkeypatch), page.report_page
        cells = held.map_form.rows["cell"].widget
        every = tuple(cells.boxes)
        assert len(every) >= 3 and cells.value_or_none() == every
        away = folder / f"{every[0]}.txt"
        text = away.read_text(encoding="utf-8")
        cells.boxes[every[0]].setChecked(False)
        away.unlink()
        page.read_facts()
        assert cells.value_or_none() == tuple(cells.boxes) == every[1:]
        held.map_button.click()
        assert _the_calls(seen)[0][2] == {"prior_draws": 8, "cells": every[1:], "device": "cuda"}
        (folder / "a_new_one.txt").write_text(text, encoding="utf-8")
        away.write_text(text, encoding="utf-8")
        page.read_facts()
        assert cells.value_or_none() == every[1:] and {every[0], "a_new_one"} <= set(cells.boxes)
        cells.boxes[every[0]].setChecked(True)
        cells.boxes["a_new_one"].setChecked(True)
        texts = {path: path.read_text(encoding="utf-8") for path in folder.glob("*.txt")}
        for path in texts:
            path.unlink()
        page.read_facts()
        assert not cells.boxes and not cells.every_ticked()
        held.map_button.click()
        assert _the_calls(seen)[1][2] == {"prior_draws": 8, "cells": (), "device": "cuda"}
        for path, words in texts.items():
            path.write_text(words, encoding="utf-8")
        page.read_facts()
        assert cells.value_or_none() == tuple(cells.boxes) and len(cells.boxes) == len(every) + 1


def test_a_thing_unticked_is_remembered_past_the_list_it_stood_in():
    """What was unticked stays so through any list it is not in, for the variables, the designs and the points alike, and
    nothing is then every one; ticked again it is forgotten; and a list offered afresh, as for another posterior or
    another experiment, remembers nothing of it. An empty list is not every one, though nothing was unticked."""
    from core.gui.widgets.tick_list import TickList
    qt_app()
    ticks = build_part(TickList)

    def offer(*names, **named) -> tuple:
        return ticks.offer([(name, name) for name in names], **named)

    offer("x", "p")
    assert ticks.every_ticked()
    ticks.boxes["p"].setChecked(False)
    assert offer("x") == () and ticks.value_or_none() == ("x",) and not ticks.every_ticked()
    offer("x", "p")
    assert ticks.value_or_none() == ("x",)
    ticks.boxes["p"].setChecked(True)
    assert offer("x") == ("p",) and ticks.every_ticked()
    offer("x", "p")
    assert ticks.value_or_none() == ("x", "p")
    ticks.boxes["p"].setChecked(False)
    offer("x")
    offer("x", "p", again=True)
    assert ticks.value_or_none() == ("x", "p") and ticks.every_ticked()
    offer()
    assert not ticks.every_ticked() and ticks.none_unticked()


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
        assert held.map_form.rows["design"].words() == "At its round's set"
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


# ── while a run is live, when nothing is read ──
@contextlib.contextmanager
def _in_sight(screen, step: str = "checks"):
    """The window of ``screen`` shown where no screen shows it, at ``step``, so that a page in sight reads as it is shown
    and as a run ends, and one out of sight does not."""
    from tests._window_helpers import shown_off_screen
    window = screen.window()
    shown_off_screen(window, 1400, 900)
    screen.show_step(step)
    qt_app().processEvents()
    try:
        yield
    finally:
        window.hide()


def _a_training(screen):
    """A training live for the block, started through the Training step's own dispatch, its stage standing in."""
    from tests._runs import StandIn, running, set_spec
    return running(screen.posterior_panel, StandIn(), spec=set_spec())


def _once_read(screen, *variants) -> None:
    """The event loop turned until the run in hand is over and the screen has read the records it left, one of each of
    ``variants``."""
    from core.gui.run.controller import controller
    from tests._runs import ended, turn_until
    ended(qt_app(), controller())
    turn_until(qt_app(), lambda: set(variants) <= {one.manifest["body"].get("variant")
                                                   for one in screen.checks_held.records})


#: What a record whose files no reading has looked at says of them, and what one of changed files does.
_WAITS, _CHANGED = "not been compared", "changed since"
#: What one read at other recordings than its design's now says.
_ELSEWHERE = "was read at other recordings than the set"


def test_the_page_opened_while_a_run_is_live_keeps_every_choice_and_says_no_file_is_gone(tmp_path, monkeypatch):
    """The page opened, choices made on it, left again and the step read with it closed; then a run, and the page opened
    while it is live. Nothing is read then, and nothing read is not nothing there: the page offers the cells, the
    designs and the posteriors that could confirm as the last reading found them, every choice stands, during the run
    and after it, and no word says that one is gone. A cell's file and a design's that a reading found gone are said to
    be gone, with a run live too, and nothing else is."""
    from core.artifacts import default_store
    from core.gui.panels.inference.report_page import POINTS_HINT
    from core.gui.run.controller import controller
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, prior, _posterior), _in_sight(screen):
        cells_folder = _folder_of(monkeypatch, tmp_path, "cells")
        experiments_folder = _folder_of(monkeypatch, tmp_path, "experiments")
        one = one_variable_set_posterior(default_store(), cfg, prior, name="one")
        page.read_facts()
        page.open_check("report")
        held = page.report_page
        designs, confirming = held.designs, held.confirming
        cells = held.map_form.rows["cell"].widget
        every = tuple(cells.boxes)
        cells.boxes[every[0]].setChecked(False)
        designs.boxes["largest"].setChecked(False)
        designs.boxes["development"].setChecked(True)
        held.report_form.rows["threshold"].widget.setText("0.6")
        picks = confirming.lists["p"]
        picks.setCurrentIndex(picks.findData(one.id))

        def chosen() -> tuple:
            return cells.value_or_none(), designs.value_or_none(), confirming.value_or_none()

        stood = chosen()
        assert len(every) >= 3 and stood == (every[1:], ("spontaneous-pair", "bench", "development"), {"p": one.id})
        page.back.click()
        page.read_facts()
        with _a_training(screen):
            page.open_check("report")
            assert controller().is_live() and held.isVisible()
            assert not held.notice.isVisible(), held.notice.sentence.plain_text()
            assert chosen() == stood and tuple(cells.boxes) == every
            assert held.points_said.plain_text() == POINTS_HINT
            page.back.click()
        assert chosen() == stood and not held.notice.isVisibleTo(held)
        (cells_folder / f"{every[1]}.txt").unlink()
        (experiments_folder / "development-two.json").unlink()
        page.read_facts()
        with _a_training(screen):
            page.open_check("report")
            said = held.notice.sentence.plain_text()
            assert held.notice.isVisible() and f"'{every[1]}'" in said and "'development'" in said, said
            assert not any(f"'{name}'" in said for name in (*every[2:], "bench", "one")), said
            assert chosen() == (every[2:], ("spontaneous-pair", "bench"), {"p": one.id})


def test_a_posterior_brought_into_use_while_a_run_is_live_is_never_shown_as_the_last_one(tmp_path, monkeypatch):
    """The report's page left open at the posterior of x and p, another step opened, the posterior of x alone brought into
    use and a run started: nothing is read of it until the run is over. Its report, which stands in the last reading of
    the records, is said to be there, its files not compared yet, never "Not run yet". The page names no posterior,
    offers nothing of the last one's, shows no record and says that it waits; and no design says the last posterior's
    sentence, in the list or on a design's page. Once the run is over all of it is the posterior in use's, and the page
    says what it put back."""
    from core import config
    from core.artifacts import default_store
    from core.experiments import read_experiment
    from core.gui.panels.inference.report_page import WAITS_LEAD
    from core.gui.run.controller import controller
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior), _in_sight(screen):
        store, names = default_store(), _box(cfg)
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        for each, value in ((posterior, 0.31), (one, 0.77)):
            variables = tuple(channel.name for channel in each.experiment.channels)
            _write_report(store, cfg, each, prior, _report(
                {"bench": [_subset(variables, dict.fromkeys(names, value))]}, digests=_digests(cfg, each)), created=_at(8))
        page.read_facts()
        page.open_check("report")
        held, row = page.report_page, page.telling["report"]
        folder = config.experiments_folder(TYPED_MODEL)
        abouts = {name: {ending: read_experiment(folder / f"{name}{ending}.json").about for ending in ("", "-two")}
                  for name in _THREE}

        def said_of_designs() -> dict:
            return {name: page.blocks[f"pass_rule:{name}"].about.plain_text() for name in _THREE}

        assert said_of_designs() == {name: held_by["-two"] for name, held_by in abouts.items()}
        held.designs.boxes["largest"].setChecked(False)
        screen.show_step("training")
        screen.session.posterior = one
        screen.refresh_gates()
        with _a_training(screen):
            screen.show_step("checks")
            assert controller().is_live() and held.isVisible()
            assert held.title.text() == "The identifiability report", held.title.text()
            assert held.lead.plain_text() == WAITS_LEAD and held.view.words() == []
            assert not held.report_form.isVisible() and not held.map_form.isVisible()
            assert not held.run_button.isVisible() and not held.map_button.isVisible()
            assert row.state.text().startswith("Done") and _WAITS in row.reading.plain_text(), row.reading.plain_text()
            page.back.click()
            assert said_of_designs() == dict.fromkeys(_THREE, "")
            page.open_check("pass_rule:bench")
            assert abouts["bench"]["-two"] not in page.design_page.lead.plain_text()
            page.open_check("report")
            assert held.lead.plain_text() == WAITS_LEAD and held.title.text() == "The identifiability report"
        assert held.title.text() == "The identifiability report of 'one'" and held.report_form.isVisible()
        assert held.notice.isVisible() and "'one'" in held.notice.sentence.plain_text()
        assert held.view.narrowing.table_words().rows[0][1] == "0.770"
        assert row.state.text().startswith("Done") and _WAITS not in row.reading.plain_text()
        assert said_of_designs() == {name: held_by[""] for name, held_by in abouts.items()}


def test_a_confirmed_report_that_ended_out_of_sight_is_not_said_to_be_of_changed_files(tmp_path, monkeypatch):
    """A report with a confirming posterior ends while another step is in sight, and the next run starts before the Checks
    step is seen again: no file was read since, so none is said to have changed. Its designs, which the confirming
    posterior was read at too, are the rule's three, which the last reading looked at: the report stands as the current
    one, in the list and on its page, and neither says that it waits to be compared, during the run or after it. A file
    the confirming posterior read, really edited, is then said to have changed, with a run live too."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from core.SBI import set_report
    from tests._runs import StandIn
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior), _in_sight(screen):
        folder, store, names = _folder_of(monkeypatch, tmp_path, "experiments"), default_store(), _box(cfg)
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        page.read_facts()
        page.open_check("report")
        held, row = page.report_page, page.telling["report"]
        held.report_form.rows["threshold"].widget.setText("0.7")
        picks = held.confirming.lists["p"]
        picks.setCurrentIndex(picks.findData(one.id))
        stage = StandIn(word="Report")
        monkeypatch.setattr(set_report, "report_sets", stage)
        held.run_button.click()
        assert controller().is_live(), held.notice.sentence.plain_text()
        page.back.click()
        screen.show_step("training")
        read = {name: dict.fromkeys(names, 0.8) for name in _THREE}
        designs = {name: [_subset(("x", "p"), dict.fromkeys(names, 0.31)), _subset(("x",), dict.fromkeys(names, 0.8))]
                   for name in _THREE}
        _write_report(store, cfg, posterior, prior, _report(
            designs, digests=_digests(cfg, posterior), threshold=0.7, claims=[_claim("p", names[0], status="confirmed")],
            confirming=[_confirmed("p", read, posterior=one.id, digests=_digests(cfg, one))]), created=_at(8))
        stage.release()
        _once_read(screen, "identifiability report")
        assert [tuple(one.id for one in call["confirming"]) for _args, call in stage.calls] == [(one.id,)]
        with _a_training(screen):
            screen.show_step("checks")
            listed = (row.state.text(), row.reading.plain_text())
            row.button.click()
            said = held.view.words()
            assert controller().is_live() and held.isVisible()
            assert not any(_CHANGED in words for words in (*listed, *said)), (listed, said)
            assert listed[0].startswith("Done"), listed
            assert held.view.narrowing.isVisible() and held.view.claims.isVisible()
            assert not any(_WAITS in words for words in (*listed, *said)), (listed, said)
        words, said = row.reading.plain_text(), " ".join(held.view.words())
        assert row.state.text().startswith("Done") and _WAITS not in words and _CHANGED not in words, words
        assert held.view.narrowing.isVisible() and _WAITS not in said and _CHANGED not in said, said
        bench = folder / "bench.json"
        edited = json.loads(bench.read_text(encoding="utf-8"))
        edited["recordings"] = edited["recordings"][:-1]
        bench.write_text(json.dumps(edited), encoding="utf-8")
        page.read_facts()
        with _a_training(screen):
            for said in (row.reading.plain_text(), " ".join(held.view.words())):
                assert _CHANGED in said and _WAITS not in said, said
            assert row.state.text() == "Not run yet" and not held.view.narrowing.isVisible()


def test_a_record_written_out_of_sight_is_judged_by_what_the_last_reading_looked_at(tmp_path, monkeypatch):
    """With the report's page never opened, a map at an experiment that is none of the rule's three is written while a run
    is live, and another run follows: its design's file was looked at, so the map is the current one and nothing is said
    to wait; the page opened then offers its rows. A report at a design whose file came after that reading waits to be
    compared, and at the next reading is current; its file gone, it is said so and no longer shown."""
    from core import config
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    with _checks_of_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, prior, posterior), _in_sight(screen):
        folder, store, names = _folder_of(monkeypatch, tmp_path, "experiments"), default_store(), _box(cfg)
        page.read_facts()
        assert page.open_key is None
        screen.show_step("training")
        with _a_training(screen):
            shutil.copyfile(folder / "development-two.json", folder / "another-two.json")
            digests = _digests(cfg, posterior, ("development-two", "another-two"))
            values = _cell(cfg, config.cells_folder(TYPED_MODEL), "master_weak")
            _write_map(store, cfg, posterior, prior, _map(
                [_point(("master_weak",), values=values, members=[{"member": posterior.id, **_reading(names)}])], names,
                design="development-two", digest=digests["development-two"]))
            _write_report(store, cfg, posterior, prior, _report(
                {"another-two": [_subset(("x", "p"), dict.fromkeys(names, 0.31))]}, digests=digests))
        _once_read(screen, "identifiability report", "local map")
        view = page.report_page.view
        with _a_training(screen):
            screen.show_step("checks")
            mapped, reported = page.telling["local_map"], page.telling["report"]
            listed = [(row.state.text(), row.reading.plain_text()) for row in (mapped, reported)]
            mapped.button.click()
            assert not any(_CHANGED in words for words in (*listed[0], *listed[1], *view.words())), (listed, view.words())
            assert controller().is_live() and page.report_page.map_form.isVisible()
            assert listed[0][0].startswith("Done") and _WAITS not in listed[0][1], listed
            assert listed[1][0].startswith("Done") and _WAITS in listed[1][1], listed
            assert view.narrowing.isVisible() and sum(_WAITS in words for words in view.words()) == 1
            assert [one.region.verdict.sentence.plain_text() for one in view.points] == ["master_weak"]
        assert reported.state.text().startswith("Done") and _WAITS not in reported.reading.plain_text()
        assert view.narrowing.isVisible() and not any(_WAITS in words for words in view.words())
        (folder / "another-two.json").unlink()
        page.read_facts()
        assert reported.state.text() == "Not run yet" and _CHANGED in reported.reading.plain_text()
        assert not view.narrowing.isVisible() and mapped.state.text().startswith("Done")


def test_a_design_not_looked_at_is_not_judged():
    """Whether a report is current is told by the designs a reading looked at: with one of its designs not among them it
    is the latest and is not compared yet, unless one that was looked at holds other recordings or could not be read,
    which settles it. What a posterior confirming it was read at is held to the design of the same name. A newer report
    at other recordings is said beside one that waits."""
    import copy
    from core.gui import check_lineage
    from core.SBI import check_sets
    from tests._fixtures import design_read, experiment_trained_for
    trained = experiment_trained_for()
    kept = {name: design_read(name) for name in ("bench", "largest")}
    results = _report({name: [_subset(("x", "p"), {"k": 0.3})] for name in ("bench", "largest")}, digests=kept,
                      confirming=[_confirmed("p", {"bench": {"k": 0.8}}, digests=kept)])
    manifest = {"kind": "diagnostic", "id": "20261218T080000", "created": _at(8).isoformat(),
                "parents": {"posterior": "q"}, "config": {"model": TYPED_MODEL},
                "body": {"diagnostic": "sets", "variant": "identifiability report", "results": results}}
    record, held = check_lineage.RecordRead("x", manifest), check_lineage.SetHeld(prior="p", posterior="q")
    whole = {name: check_sets.made(name, trained) for name in ("bench", "largest")}
    pair = check_sets.made("spontaneous-pair", trained)
    for now, current, compared, why in (
            (whole, True, True, ""), ({}, True, False, ""), ({"bench": whole["bench"]}, True, False, ""),
            ({**whole, "largest": None}, False, True, _CHANGED), ({"largest": None}, False, True, _CHANGED),
            ({"bench": pair}, False, True, _ELSEWHERE), ({**whole, "largest": pair}, False, True, _ELSEWHERE)):
        told = check_lineage.told_of_posterior("report", held, [record], now)
        assert (told.current is record, told.stale is None) == (current, current), now
        assert told.compared is compared, now
        row = check_lineage.told_row("report", held, [record], now)
        assert row.state == ("Done" if current else "Not run yet"), now
        assert (_WAITS in row.line, _CHANGED in row.line, _ELSEWHERE in row.line) == (
            not compared, why == _CHANGED, why == _ELSEWHERE), now
    newer = copy.deepcopy(manifest)
    newer.update(id="20261218T090000", created=_at(9).isoformat())
    for at in ("designs", "confirming"):
        of = copy.deepcopy(newer)
        entry = of["body"]["results"][at][0]
        (entry if at == "designs" else entry["designs"][0]).update(design_read("spontaneous-pair"), name="bench")
        told = check_lineage.told_of_posterior("report", held, [record, check_lineage.RecordRead("y", of)],
                                               {"bench": whole["bench"]})
        assert told.current is record and told.stale.folder == "y" and not told.compared, at
        assert _ELSEWHERE in check_lineage.stale_text(told), at


def test_a_report_is_current_while_its_designs_hold_its_recordings(tmp_path, monkeypatch):
    """Whether a report and a map are shown is told by the recordings they were read at, never by the words of a file. A
    posterior trained for an experiment of longer recordings, with a report and a map of an earlier build, which read it
    at the model's own files: those at the pair and the bench design are shown, their sets being the same recordings,
    though no digest is today's; the report at the largest is not, and says that it was read at other recordings than
    that design holds now, and of no file that it changed. A report that keeps its texts is shown still when a file it
    read from is reworded, broken or gone."""
    from core import config
    from core.artifacts import default_store
    from tests._fixtures import design_read, experiment_trained_for
    with _checks_of_a_set_posterior(tmp_path / "earlier", monkeypatch, experiment="acceptance") as (
            _screen, page, cfg, prior, posterior):
        store, names = default_store(), _box(cfg)
        earlier = {name: design_read(name, text=False)["sha256"] for name in _THREE}
        for at, (designs, value) in enumerate(((_THREE[:2], 0.31), (_THREE, 0.29)), start=8):
            _write_report(store, cfg, posterior, prior, _report(
                {name: [_subset(("x",), dict.fromkeys(names, value))] for name in designs}, digests=earlier),
                created=_at(at))
        values = _cell(cfg, config.cells_folder(TYPED_MODEL), "master_weak")
        _write_map(store, cfg, posterior, prior, _map(
            [_point(("master_weak",), values=values, members=[{"member": posterior.id, **_reading(names)}])], names,
            design="bench", digest=earlier["bench"]))
        page.read_facts()
        page.open_check("report")
        view = page.report_page.view
        assert view.narrowing.table_words().rows[0][1] == "0.310" and len(view.points) == 1
        said = " ".join(view.words())
        assert ("The one of 18 Dec 2026, 09:00 was read at other recordings than the set 'The largest set' holds "
                "now, so it is not shown.") in said and _CHANGED not in said, said
        assert page.telling["report"].state.text().startswith("Done")
        assert page.telling["local_map"].state.text().startswith("Done")
    with _checks_of_a_set_posterior(tmp_path / "kept", monkeypatch) as (_screen, page, cfg, prior, posterior):
        store, names = default_store(), _box(cfg)
        kept = {name: design_read(name, experiment_trained_for()) for name in _THREE}
        _write_report(store, cfg, posterior, prior, _report(
            {name: [_subset(("x",), dict.fromkeys(names, 0.31))] for name in _THREE}, digests=kept), created=_at(8))
        folder = _folder_of(monkeypatch, tmp_path / "kept", "experiments")
        bench, row = folder / "bench.json", page.telling["report"]
        reworded = json.loads(bench.read_text(encoding="utf-8"))
        for now in (json.dumps({**reworded, "about": "Said in other words."}), "{ no experiment", None):
            bench.unlink() if now is None else bench.write_text(now, encoding="utf-8")
            page.read_facts()
            said = row.reading.plain_text()
            assert row.state.text().startswith("Done") and _CHANGED not in said and _ELSEWHERE not in said, (now, said)


def test_a_design_whose_name_holds_braces_is_named_as_it_is(tmp_path, monkeypatch):
    """An experiment's name may hold braces. A report read at one that holds other recordings now names it as it is, in
    the list and on its page, and the step is drawn."""
    from core import experiments
    from core.artifacts import default_store
    from core.SBI import set_calibration
    from tests._fixtures import experiment_trained_for
    name, trained = "a{b}", experiment_trained_for()
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        folder = _folder_of(monkeypatch, tmp_path, "experiments")
        kept = set_calibration.design_record(replace(trained, name=name), name)
        shorter = replace(trained, name=name, recordings=tuple(replace(one, length=5.0) for one in trained.recordings))
        (folder / f"{name}.json").write_text(experiments.experiment_text(shorter), encoding="utf-8")
        _write_report(default_store(), cfg, posterior, prior, _report(
            {name: [_subset(("x",), dict.fromkeys(_box(cfg), 0.31))]}, digests={name: kept}), created=_at(8))
        page.read_facts()
        said = ("The one of 18 Dec 2026, 08:00 was read at other recordings than the set 'a{b}' holds now, so it is "
                "not shown.")
        assert page.telling["report"].reading.plain_text() == said
        page.open_check("report")
        assert said in " ".join(page.report_page.view.words())


def test_what_a_confirming_posterior_read_is_held_to_the_reports_own_design(tmp_path, monkeypatch):
    """A report just made is current whatever its confirming posterior's own experiment says beside the recordings: one
    trained with another measurement noise, whose text of the set is another than the one the page could work out from
    the report's posterior; and a report made at a design by its twin's own name, which no design of the rule is read
    under for the posterior that confirms."""
    from core.artifacts import default_store
    from core.SBI import set_calibration, set_pass_rule
    with _checks_of_two_variables(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior):
        folder, store, names = _folder_of(monkeypatch, tmp_path, "experiments"), default_store(), _box(cfg)
        one = one_variable_set_posterior(store, cfg, prior, name="one")
        (x,) = one.experiment.channels
        noisy = SimpleNamespace(id=one.id, name="one", family=one.family, experiment=replace(
            one.experiment, channels=(replace(x, noise=3.0),)))
        for file in ("bench.json", "largest.json", "spontaneous-pair.json"):
            (folder / file).unlink()                         # so that the confirming posterior's sets are made
        page.read_facts()
        row = page.telling["report"]
        for at, design in enumerate(("bench", "bench-two"), start=8):
            read = set_pass_rule.read_design(cfg, posterior, design)
            confirms = set_pass_rule.confirming_design(cfg, noisy, design, read)
            assert confirms.channels[0].noise == 3.0 or confirms.name == "bench-two", confirms
            _write_report(store, cfg, posterior, prior, _report(
                {design: [_subset(("x", "p"), dict.fromkeys(names, 0.31)), _subset(("x",), dict.fromkeys(names, 0.8))]},
                digests={design: set_calibration.design_record(read, design)}, threshold=0.7,
                claims=[_claim("p", names[0], status="confirmed", design=design)],
                confirming=[_confirmed("p", {design: dict.fromkeys(names, 0.8)}, posterior=one.id, digests={
                    design: set_calibration.design_record(confirms, design)})]), created=_at(at))
            page.read_facts()
            said = row.reading.plain_text()
            assert row.state.text().startswith("Done") and _CHANGED not in said and _WAITS not in said, (design, said)
        assert "bench-two" not in page._others


# ── step 1's rough report ──
def _tiny_rough(monkeypatch, store, cfg, experiment, *, prior_draws: int = 1, cells=(), created=None, **named):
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
            return local_map.rough_sets(cfg, experiment, prior_draws=prior_draws, cells=cells, seed=3, replicates=64,
                                        store=store, **named)


def test_the_rough_report_runs_from_step_1_on_the_box(tmp_path, monkeypatch):
    """"The rough report…", under step 1's experiment, opens the page in the place of the form, at the bounds file step 2
    remembers, both variables ticked, every cell that holds the box and eight draws; it says that no prior is read,
    though one is in use, how the draws lie in the box, and that the usual statistic sets are read whatever the form has
    ticked. Opening it starts nothing and asks nothing of the card. "Run the rough report" hands the
    stage the experiment shown on step 1 and a configuration of the bounds file chosen, made as the Prior step makes it,
    with no prior; a variable or a cell unticked leaves those ticked named. Nothing of step 2 or of the session
    changes."""
    from core import cli, config
    from core.gui import remembered, settings as st
    from core.gui.widgets.page import Sentence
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
        assert screen.session.inf_prior is not None
        assert " ".join(one.plain_text() for one in rows["prior_draws"].under) == (
            "No prior is read, whatever prior is in use: these are drawn between the limits of the bounds file, evenly, "
            "or evenly in the logarithm for a parameter the model reads so.")
        assert any("reads the usual statistic sets, whatever is ticked on the form" in one.plain_text()
                   for one in held.findChildren(Sentence))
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


def test_the_rough_page_takes_no_record_made_with_a_prior_for_its_own(tmp_path, monkeypatch):
    """The page says its draws are of the box between the limits, so a rough report whose points were drawn from a
    prior, whose spread is then its measure, is not its current one: alone it is not shown, nor said to be of files that
    have changed; made after one drawn from the box, that one is shown. What is shown is measured against the box."""
    from core import config
    from core.artifacts import default_store
    from core.experiments import read_experiment
    with _step_1(tmp_path, monkeypatch) as (screen, page, _cfg, prior):
        cfg = screen.session.draft.make_config(str(config.bounds_folder(TYPED_MODEL) / "master_tier1.txt"),
                                               hw=config.cpu_device())
        experiment = read_experiment(config.experiments_folder(TYPED_MODEL) / "development-two.json")
        store = default_store()
        drawn = _tiny_rough(monkeypatch, store, cfg, experiment, prior=prior, created=_at(9))
        assert drawn.manifest.body["settings"]["prior"] == prior.id
        page.rough_button.click()
        view = page.rough_page.view
        assert view.points == [] and view.words() == [], view.words()
        own = _tiny_rough(monkeypatch, store, cfg, experiment, prior_draws=2, created=_at(8))
        assert own.manifest.body["settings"]["prior"] is None
        page.read_facts()
        said = " ".join(view.words())
        assert len(view.points) == 2 and "changed since" not in said
        assert "evenly, or evenly in the logarithm" in said and "its prior" not in said


def test_a_point_of_the_rough_report_whose_cell_has_changed_says_so(tmp_path, monkeypatch):
    """A rough report's point read at a cell, as the engine writes it, says beside its label once the cell's file holds
    other values than it was read at, and once the file is gone; each cell's file is read once a reading."""
    from core import config
    from core.artifacts import default_store
    from core.experiments import read_experiment
    with _step_1(tmp_path, monkeypatch) as (screen, page, _cfg, _prior):
        folder = _folder_of(monkeypatch, tmp_path, "cells")
        cfg = screen.session.draft.make_config(str(config.bounds_folder(TYPED_MODEL) / "master_tier1.txt"),
                                               hw=config.cpu_device())
        experiment = read_experiment(config.experiments_folder(TYPED_MODEL) / "development-two.json")
        _tiny_rough(monkeypatch, default_store(), cfg, experiment, cells=("master_spont_tier1",))
        page.rough_button.click()
        view = page.rough_page.view

        def label() -> str:
            return view.points[0].region.verdict.sentence.plain_text()

        assert label() == "master_spont_tier1" and len(view.points) == 2
        cell = folder / "master_spont_tier1.txt"
        name, value = next(iter(_cell(cfg, folder, "master_spont_tier1").items()))
        cell.write_text(_with_another(cell.read_text(encoding="utf-8"), name, value), encoding="utf-8")
        counted = _counted(monkeypatch)
        page.read_facts()
        assert label() == "master_spont_tier1 (its cell file has changed since)"
        assert sorted(counted) == sorted(path.name for path in folder.glob("*.txt")), counted
        cell.unlink()
        page.read_facts()
        assert label() == "master_spont_tier1 (its cell file is gone)"


def test_a_point_unticked_on_the_rough_page_stays_so_through_another_box(tmp_path, monkeypatch):
    """A cell a person unticked that another bounds file does not take is unticked still when the first is chosen again,
    and meanwhile the stage is handed the points shown, by name; for another experiment what was left so is forgotten."""
    with _step_1(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior):
        seen = recording_dispatch(monkeypatch)
        page.rough_button.click()
        held = page.rough_page
        chosen, cells = held.form.rows["bounds"].widget, held.form.rows["cell"].widget

        def choose(name: str) -> None:
            chosen.setCurrentIndex(chosen.findData(name))
            page.read_facts()

        choose("master_spont.txt")
        assert "master_spont_tier1" in cells.boxes and cells.every_ticked()
        cells.boxes["master_spont_tier1"].setChecked(False)
        choose("master.txt")
        assert cells.boxes and "master_spont_tier1" not in cells.boxes
        shown = cells.value_or_none()
        choose("master_spont.txt")
        assert not cells.boxes["master_spont_tier1"].isChecked()
        choose("master.txt")
        assert cells.value_or_none() == shown
        page.experiment_choice.setCurrentIndex(page.experiment_choice.findData("bench-two"))
        page.read_facts()
        assert held.title.text() == "The rough report of 'bench-two'" and cells.every_ticked()
        choose("master_spont.txt")
        assert cells.boxes["master_spont_tier1"].isChecked()
        assert seen == []


def test_a_rough_report_is_handed_the_points_shown_while_one_is_unticked_out_of_sight(tmp_path, monkeypatch):
    """With a cell unticked that the box chosen now does not take, the stage is handed the cells shown, by name, and so
    reads none the person did not see ticked."""
    from core import cli, config
    with _step_1(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior):
        seen = recording_dispatch(monkeypatch)
        monkeypatch.setattr(cli, "detect_device", config.cpu_device)
        page.rough_button.click()
        held = page.rough_page
        chosen, cells = held.form.rows["bounds"].widget, held.form.rows["cell"].widget
        for name in ("master_spont.txt", "master.txt"):
            chosen.setCurrentIndex(chosen.findData(name))
            page.read_facts()
            if "master_spont_tier1" in cells.boxes:
                cells.boxes["master_spont_tier1"].setChecked(False)
        held.run_button.click()
        assert _the_calls(seen)[0][2]["cells"] == cells.value_or_none() == tuple(cells.boxes)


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
