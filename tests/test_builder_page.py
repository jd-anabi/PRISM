"""The page a model is typed on (core/gui/screens/model_builder_screen.py): equations at the left, what PRISM found in them
at the right, and what a save would do under both.

WHAT THESE LOCK DOWN
    * The tables follow the equations as they are typed: a reading comes a moment after the last key, on a thread of its
      own, and one that was overtaken is dropped. An equation that does not read leaves the tables as they were.
    * Every part of a model has its control: the owner's hair-bundle model, typed through the controls alone, is the model
      of its file.
    * What is wrong stands under its own row and before the save, and a save that is refused changes no file.
    * A model that a record was made with opens closed, saying why, and leaves two ways on: a copy, and ranges of a new
      name. One whose file holds what no control shows opens closed with neither.
    * Nothing is cut and nothing scrolls sideways at the window's opening size and at its least; the keyboard runs down the
      page; every control has a name.

Each test saves in a folder of models and a store of records of its own; the real models are copied there, never written.
"""
import json
import re
import shutil
import threading

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QLineEdit, QPushButton, QWidget

from core import config, drives, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.Helpers import file_manager, input_files, model_draft, model_store
from tests._fixtures import (all_asked, asked, build_part, build_set_fit_record, build_window, choose, forget_asked,
                             qt_app, small_typed_model)
from tests._window_helpers import shown_off_screen

HAIR = "HAIRBUNDLEGATINGSPRING3D"
#: The hair bundle's folder, among the inputs every suite reads: read and copied, never written.
REAL = config.model_folder(HAIR)


@pytest.fixture
def models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that is not there yet, with a store of records of its own; the
    models a test registers are taken out again as it ends."""
    qt_app()
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    before = set(registry.user_model_names())
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        yield config.MODELS_PATH
    for name in set(registry.user_model_names()) - before:
        registry.unregister(name)


@pytest.fixture
def page(models):
    """The page on a new model, with what a save tells its caller kept in ``page.told``."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    told, back = [], []
    made = build_part(ModelBuilderScreen, on_saved=told.append, on_back=lambda: back.append(True))
    made.told, made.went_back = told, back
    made.reset()
    return made


def _held(folder) -> dict:
    """Every file under ``folder``, by its path in it, with its bytes."""
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def _owners(models):
    """The owner's model copied into the test's own folder of models; its folder there."""
    shutil.copytree(REAL, models / HAIR.lower())
    return models / HAIR.lower()


def _small(page, *, name="TYPEDONE", rate="mu*x - x^3", noise="d0"):
    """A small model typed on the page, and read."""
    page.name_edit.setText(name)
    row = page.variables[0]
    row.name.setText("x")
    row.rate.setText(rate)
    row.noise.setText(noise)
    page.read_now()
    return row


def _said(page, kind=None) -> str:
    """What the page says before a save, the lines of ``kind`` alone when it is given, one a line."""
    return "\n".join(row.sentence.plain_text() for row in page.lines if kind in (None, row.kind))


def _type(field, text) -> None:
    """``text`` in ``field`` as a person leaves it there: typed over what it held, the editing ended."""
    field.setFocus()
    field.selectAll()
    field.insert(str(text))
    field.editingFinished.emit()


def _choose(box, words) -> None:
    """The item ``words`` of a drop-down, chosen as a person chooses it."""
    at = box.findText(words)
    assert at >= 0, (words, [box.itemText(n) for n in range(box.count())])
    box.setCurrentIndex(at)
    box.activated.emit(at)


def _limits(table) -> dict:
    """What a table of numbers shows: each row's usual value and its two limits, as text."""
    return {name: (row.value.text(), row.lo.text(), row.hi.text()) for name, row in table.rows.items()}


def _turn_until(done, seconds=20.0):
    """The window's events handled until ``done()``."""
    import time
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "it did not come about"
        QApplication.processEvents()
        time.sleep(0.005)


# ── reading as typed ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_parameters_follow_the_equations(page):
    """An equation typed gives, one reading later, a row a parameter, with PRISM's proposal in it, and the two scales every
    model has. No button is pressed: the reading comes by itself a moment after the last key."""
    assert not page.parameters.rows
    row = page.variables[0]
    _type(row.name, "x")
    _type(row.rate, "mu*x - x^3")
    assert not page.parameters.rows, "the tables changed before the typing ended"
    _turn_until(lambda: page.parameters.rows)
    assert _limits(page.parameters) == {"mu": ("1", "0", "2")}
    assert _limits(page.scales) == {"x_scale": ("10", "5", "20"), "t_scale": ("10", "5", "20")}
    assert page.found_head.label.text() == "Parameters found (1)"
    _type(row.noise, "d0*x")
    page.read_now()
    assert list(page.parameters.rows) == ["mu", "d0"]


def test_a_parameter_that_goes_and_comes_back_has_its_numbers(page):
    """Its row leaves with the equation that named it, and comes back as it was left, for as long as the page is open."""
    row = _small(page)
    _type(page.parameters.rows["mu"].value, "3")
    _type(page.parameters.rows["mu"].lo, "2.5")
    _type(page.parameters.rows["mu"].hi, "4.25")
    _choose(page.parameters.rows["mu"].read_as, "on a log scale")
    page.read_now()
    _type(row.rate, "-x^3")
    page.read_now()
    assert list(page.parameters.rows) == ["d0"]
    _type(row.rate, "mu*x - x^3")
    page.read_now()
    held = page.parameters.rows["mu"]
    assert _limits(page.parameters)["mu"] == ("3", "2.5", "4.25") and held.read_as.currentText() == "on a log scale"


def test_an_equation_that_does_not_read_leaves_the_tables_as_they_were(page):
    """A bracket left open is said under the equation it stands in, and the tables keep the rows and the numbers they
    had."""
    row = _small(page)
    _type(page.parameters.rows["mu"].hi, "7")
    before = _limits(page.parameters)
    _type(row.rate, "mu*x - (x^3")
    page.read_now()
    assert row.line.says() and "cannot be read" in row.line.words and row.rate.property("state") == "error"
    assert (_limits(page.parameters), list(page.scales.rows)) == (before, ["x_scale", "t_scale"])
    _type(row.rate, "mu*x - x^3")
    page.read_now()
    assert not row.line.says() and row.rate.property("state") != "error"


def test_typing_never_waits_for_a_reading_and_an_overtaken_one_is_dropped(page, monkeypatch):
    """A reading runs on a thread of its own. What it found is dropped when something was typed since: the reading of what
    stands there then is the one shown."""
    row, real = _small(page), model_draft.read_draft
    held, begun, where = threading.Event(), threading.Event(), []

    def slow(draft):
        where.append(threading.current_thread())
        begun.set()
        if len(where) == 1:
            held.wait(20)
        return real(draft)

    monkeypatch.setattr(model_draft, "read_draft", slow)
    _type(row.rate, "first*x - x^3")
    _turn_until(begun.is_set)
    _type(row.rate, "second*x - x^3")                      # the page answers while the first reading still stands
    held.set()
    seen = []
    _turn_until(lambda: seen.append(tuple(page.parameters.rows)) or "second" in page.parameters.rows)
    assert not any("first" in names for names in seen), "a reading that was overtaken was shown"
    assert threading.main_thread() not in where


def test_a_range_nobody_gave_follows_its_value_and_is_said_until_it_is_changed(page):
    """PRISM's own range moves with the usual value typed, and is named under Attention until a person gives one."""
    _small(page)
    assert "mu, d0, x_scale and t_scale still have the ranges PRISM proposed" in _said(page, "warn")
    mu = page.parameters.rows["mu"]
    _type(mu.value, "4")
    assert (mu.lo.text(), mu.hi.text()) == ("0", "8")
    _type(mu.hi, "9")
    page.read_now()
    assert "d0, x_scale and t_scale still have the ranges" in _said(page, "warn")
    _type(mu.value, "5")
    assert (mu.lo.text(), mu.hi.text()) == ("0", "9"), "a range a person gave was moved"


# ── every part of a model ────────────────────────────────────────────────────────────────────────────────────────────
def _type_the_hair_bundle(page) -> dict:
    """The owner's model typed through the page's controls alone, with the ranges of its tier-1 bounds file; the document
    of its file."""
    doc = json.loads((REAL / f"{HAIR}.json").read_text(encoding="utf-8"))
    nd, scales, _drives, _units = file_manager.parse_bounds_file(str(REAL / "bounds" / "master_tier1.txt"))
    _type(page.name_edit, HAIR)
    _type(page.ranges_edit, "typed")
    for at, held in enumerate(doc["variables"]):
        if at:
            page.add_variable.click()
        row = page.variables[at]
        _type(row.name, held["name"])
        _type(row.rate, held["drift"])
        _type(row.noise, held["D"])
        if isinstance(held["init"], dict):
            _choose(row.start.kind, "a whole number from")
            _type(row.start.lo, held["init"]["lo"])
            _type(row.start.hi, held["init"]["hi"])
        else:
            _type(row.start.value, held["init"])
    for at, held in enumerate(doc["intermediates"]):
        if at:
            page.add_expression.click()
        _type(page.expressions[at].name, held["name"])
        _type(page.expressions[at].text, held["expr"])
    page.add_drive.click()
    drive, (held,) = page.drives[0], doc["entry_points"]
    _type(drive.name, held["name"])
    _choose(drive.unit, held["unit"])
    _choose(drive.divided, "an expression")
    assert drive.scale.text() == "f_scale"
    _type(drive.expression, held["derived"]["expr"])
    page.read_now()
    for name, given in doc["params"].items():
        row = page.parameters.rows[name]
        for field, number in zip((row.value, row.lo, row.hi), (given["value"], *nd[name][1])):
            _type(field, number)
    for name, value in (("x_scale", 62.14), ("t_scale", 3.73), ("T", 295.0)):
        row = page.scales.rows[name]
        for field, number in zip((row.value, row.lo, row.hi), (value, *scales[name][1])):
            _type(field, number)
    page.read_now()
    return doc


def test_typing_the_hair_bundle_on_the_page_gives_its_draft(page):
    """Three equations, three named expressions, a drive divided by an expression, starts drawn as whole numbers, ten
    parameters and three scales: each through its own control. Boltzmann's constant is known, and the temperature is a
    scale asked for in kelvin."""
    doc = _type_the_hair_bundle(page)
    draft = page.draft
    assert (draft.name, draft.ranges, draft.units) == (HAIR, "typed", ("nm", "ms", "pN"))
    assert draft.variables == doc["variables"] and draft.intermediates == doc["intermediates"]
    assert draft.entry_points == doc["entry_points"] and draft.constants == {}
    assert list(page.parameters.rows) == list(doc["params"])
    assert {name: held["value"] for name, held in draft.params.items()} == {
        name: held["value"] for name, held in doc["params"].items()}
    assert list(page.scales.rows) == ["x_scale", "t_scale", "T"]
    assert page.scales.rows["T"].about.text() == "a temperature, in K"
    assert not _said(page, "err"), _said(page, "err")
    page.save_button.click()
    assert page.told == [HAIR]
    saved = model_store.load_user_model(config.model_file(HAIR))
    assert all(saved[part] == doc[part] for part in ("variables", "intermediates", "entry_points", "constants"))


def test_a_drive_is_divided_in_three_ways(page):
    """By the model's own scale it asks nothing more, and says the unit it is then given in; by a scale of its own, a unit
    and a name; by an expression, that too. What was typed for one way is there when it is chosen again."""
    _small(page, rate="mu*x - x^3 + F")
    page.add_drive.click()
    drive = page.drives[0]
    _type(drive.name, "F")
    assert [drive.divided.itemText(n) for n in range(drive.divided.count())] == [
        "the model's own scale", "a scale of its own", "an expression"]
    assert (drive.divided.currentText(), drive.scale.text(), drive.unit.unit()) == ("a scale of its own", "f_scale", "pN")
    page.read_now()
    assert list(page.scales.rows) == ["x_scale", "t_scale", "f_scale"]
    assert page.scales.rows["f_scale"].about.text() == "what F is divided by, in pN"
    _type(drive.scale, "force_scale")
    _choose(drive.divided, "the model's own scale")
    page.read_now()
    assert page.draft.entry_points == [{"name": "F"}] and drive.unit.isHidden() and drive.scale.isHidden()
    assert drive.note.text() == "F is then given in m/s." and list(page.scales.rows) == ["x_scale", "t_scale"]
    _choose(drive.divided, "a scale of its own")
    page.read_now()
    assert page.draft.entry_points == [{"name": "F", "unit": "pN", "scale": "force_scale"}]


def test_a_name_an_expression_reads_is_a_scale_or_a_constant(page):
    """Each name a drive's expression reads that is no parameter and no known constant is asked about: a scale with a
    range, in a unit, or a constant, which is typed in a table of its own."""
    _small(page, rate="mu*x - x^3 + F")
    page.add_drive.click()
    drive = page.drives[0]
    _type(drive.name, "F")
    _choose(drive.divided, "an expression")
    _type(drive.expression, "mu*k_B*T*gain/x_scale")
    page.read_now()
    assert list(drive.asked) == ["T", "gain"], "Boltzmann's constant is known, and mu is a parameter"
    assert drive.asked["T"].unit.unit() == "K" and "Boltzmann" in drive.note.text()
    assert not page.constants and page.constants_box.isHidden()
    _choose(drive.asked["gain"].kind, "a constant")
    page.read_now()
    assert list(page.constants) == ["gain"] and not page.constants_box.isHidden()
    assert "The constant gain has no value." in _said(page, "err")
    _type(page.constants["gain"].value, "2")
    page.constants["gain"].unit.setEditText("nm/nm")
    page.read_now()
    assert page.draft.constants == {"gain": {"value": 2.0, "unit": "nm/nm"}}
    assert list(page.scales.rows) == ["x_scale", "t_scale", "T"]
    _choose(drive.asked["gain"].kind, "a scale with a range")
    page.read_now()
    assert page.draft.constants == {} and "gain" in page.scales.rows and page.constants_box.isHidden()


def test_a_unit_can_be_typed_and_one_the_model_cannot_hold_is_said_under_its_drive(page):
    """A unit is chosen or typed. A model with no unit of force shows "none" for it, and a drive given in a force is then
    refused under the drive."""
    _small(page, rate="mu*x - x^3 + F")
    page.add_drive.click()
    drive = page.drives[0]
    _type(drive.name, "F")
    drive.unit.setEditText("flurbs")
    page.read_now()
    assert "flurbs, which is no unit" in drive.line.words
    drive.unit.setEditText("nN")
    page.read_now()
    assert not drive.line.says()
    _choose(page.unit_boxes[2], "none")
    page.read_now()
    assert page.draft.units == ("nm", "ms", "") and "no unit of force" in drive.line.words


def test_a_start_is_a_number_or_drawn_from_a_range(page):
    """The three ways a variable starts, each held as a model file holds it."""
    row = _small(page)
    kinds = [row.start.kind.itemText(n) for n in range(row.start.kind.count())]
    assert kinds == ["a number", "a whole number from", "any number from"]
    _type(row.start.value, "-0.5")
    assert page.draft.variables[0]["init"] == -0.5
    _choose(row.start.kind, "any number from")
    _type(row.start.lo, "-1")
    _type(row.start.hi, "1.5")
    assert page.draft.variables[0]["init"] == {"draw": "uniform", "lo": -1.0, "hi": 1.5}
    _choose(row.start.kind, "a whole number from")
    page.read_now()
    assert "whole numbers too" in row.line.words
    _type(row.start.hi, "2")
    page.read_now()
    assert page.draft.variables[0]["init"] == {"draw": "whole", "lo": -1, "hi": 2} and not row.line.says()


def test_a_row_is_taken_away_after_a_question_when_something_is_typed_in_it(page, monkeypatch):
    """A blank row goes at once. One that holds something asks first, and keeps what it holds by the safe answer."""
    _small(page)
    page.add_variable.click()
    assert len(page.variables) == 2 and page.focusWidget() is page.variables[1].name
    page.variables[1].remove.click()
    assert len(page.variables) == 1
    page.add_variable.click()
    _type(page.variables[1].name, "y")
    choose(monkeypatch, other=False)
    page.variables[1].remove.click()
    assert asked().title == "Remove this variable?" and len(page.variables) == 2
    choose(monkeypatch, other=True)
    page.variables[1].remove.click()
    page.read_now()
    assert len(page.variables) == 1 and page.draft.variables[0]["name"] == "x"


# ── what is wrong, and the save ──────────────────────────────────────────────────────────────────────────────────────
def test_a_refusal_stands_under_its_own_row(page):
    """Each error is said before the save and under the row it is about, that row's field outlined, and goes when the field
    is mended."""
    _small(page)
    mu, scale = page.parameters.rows["mu"], page.scales.rows["t_scale"]
    _type(mu.value, "9")
    _type(mu.lo, "0")
    _type(mu.hi, "3")
    _type(scale.lo, "0")
    page.read_now()
    assert "outside its range" in mu.line.words and mu.value.error() and not mu.lo.error()
    assert "above 0" in scale.line.words and not page.parameters.rows["d0"].line.says()
    assert mu.line.words in _said(page, "err") and scale.line.words in _said(page, "err")
    _type(mu.value, "2")
    _type(scale.lo, "4")
    page.read_now()
    assert not mu.line.says() and not mu.value.error() and not scale.line.says() and not _said(page, "err")


def test_a_blank_limit_is_refused_and_never_read_as_zero(page, models):
    """A limit wiped out is told as missing under its row: 0 is a number a person could have meant, and a range from it
    would be searched for days before anyone saw it."""
    _small(page)
    k = page.parameters.rows["mu"]
    _type(k.value, "1")
    _type(k.lo, "0.5")
    _type(k.hi, "2")
    _type(k.lo, "")
    page.read_now()
    assert k.line.words == "The range of mu has no lower limit." and k.lo.error() and not k.hi.error()
    page.save_button.click()
    assert not models.exists() and page.focusWidget() is k.lo


def test_a_log_scale_needs_a_lower_limit_above_0(page, models):
    """The range PRISM proposes starts at or below 0, so "on a log scale" chosen beside it is refused under that row, with
    what to do about it, and a lower limit above 0 is all it takes."""
    _small(page)
    k = page.parameters.rows["mu"]
    _choose(k.read_as, "on a log scale")
    page.read_now()
    assert "above 0" in k.line.words and k.lo.error() and not page.parameters.rows["d0"].line.says(), k.line.words
    _type(k.lo, "0.1")
    page.read_now()
    assert not k.line.says() and not _said(page, "err")


def test_a_time_scale_too_slow_to_simulate_is_said_and_saved(page, models):
    """A time scale whose upper limit is past what a simulation can settle for at the frames of the model's experiments is
    said before a save, in seconds, whatever unit it is typed in, and stops none: an experiment of longer frames takes it."""
    _small(page)
    slow = page.scales.rows["t_scale"]
    _type(slow.hi, 3000)
    page.read_now()
    assert "the upper limit of t_scale must be below 3 s" in _said(page, "warn"), _said(page)
    assert not slow.line.says() and not _said(page, "err") and page.save_button.isEnabled()
    _type(slow.hi, 2999)
    page.read_now()
    assert "must be below" not in _said(page, "warn") and not _said(page, "err")


def test_a_save_that_is_refused_shows_its_first_error_and_writes_nothing(page, models):
    """Save judges the page as it stands, a key just typed among it: with an error it writes nothing, says how many things
    stop it, and gives the keyboard to the first."""
    _small(page)
    _type(page.parameters.rows["mu"].lo, "5")
    page.save_button.click()
    assert not models.exists() and page.told == []
    assert page.said.words.startswith("One thing stops the save.")
    assert page.focusWidget() is page.parameters.rows["mu"].lo
    _type(page.name_edit, "")
    page.save_button.click()
    assert page.said.words.startswith("2 things stop the save.") and page.focusWidget() is page.name_edit
    _type(page.name_edit, "TYPEDONE")
    assert not page.said.says(), "what the last press said outlived the next key"


def test_a_save_writes_the_model_and_the_page_goes_on_with_it(page, models):
    """A new model is saved, registered and told; the page then holds it as opened, so that a second save changes it, and
    another name makes a copy."""
    row = _small(page)
    page.save_button.click()
    assert page.told == ["TYPEDONE"] and "TYPEDONE" in registry.user_model_names()
    assert page.said.words == "Saved TYPEDONE. It is in every list of models now."
    assert page.draft.original == "TYPEDONE" and "Nothing has changed" in _said(page, "fine")
    row = page.variables[0]
    _type(row.rate, "mu*x - x^3 + 0.1")
    page.save_button.click()
    assert page.told == ["TYPEDONE"] * 2
    _type(page.name_edit, "TYPEDTWO")
    page.read_now()
    assert "a copy of TYPEDONE" in _said(page, "fine")
    page.save_button.click()
    assert page.told[-1] == "TYPEDTWO" and sorted(path.name for path in models.iterdir()) == ["typedone", "typedtwo"]


def test_a_model_comes_back_from_its_files_as_it_was_typed(page, models):
    """Every part typed, saved, and opened again is the part that was typed: the equations, the noise, the starts, the
    order of the variables, and each parameter's value, range and reading, a log scale among them."""
    row = _small(page, name="TYPEDBACK", rate="v")
    _type(row.start.value, "0.25")
    page.add_variable.click()
    second = page.variables[1]
    _type(second.name, "v")
    _type(second.rate, "-k*x - g*v^3")
    _type(second.noise, "d1*x^2")
    _choose(second.start.kind, "any number from")
    _type(second.start.lo, "-1.5")
    _type(second.start.hi, "2")
    page.read_now()
    given = {"d0": (0.05, 0.01, 0.1), "k": (3, 0.5, 40), "g": (1, 0.25, 4), "d1": (0.2, 0.1, 0.4)}
    assert list(page.parameters.rows) == list(given)
    for name, (value, lo, hi) in given.items():
        held = page.parameters.rows[name]
        for field, number in zip((held.value, held.lo, held.hi), (value, lo, hi)):
            _type(field, number)
    _choose(page.parameters.rows["k"].read_as, "on a log scale")
    page.read_now()
    typed = page.draft
    page.save_button.click()
    assert page.told == ["TYPEDBACK"], page.said.words
    page.reset()
    page.load_existing("TYPEDBACK")
    back = page.draft
    assert (back.variables, back.scales) == (typed.variables, typed.scales)
    assert back.params == {name: typed.params[name] for name in given}
    assert [one.name.text() for one in page.variables] == ["x", "v"]
    assert page.parameters.rows["k"].read_as.currentText() == "on a log scale"
    assert page.parameters.rows["g"].read_as.currentText() == "plain"
    assert page.variables[1].start.kind.currentText() == "any number from"


def test_a_file_an_earlier_prism_wrote_is_left_as_it_is_until_a_save(page, models):
    """Opening the shipped model, whose file is of an earlier version, writes nothing; saved, it is of today's, and gives
    every scale a range and a unit."""
    folder = _owners(models)
    file = folder / f"{HAIR}.json"
    before = _held(folder)
    assert json.loads(file.read_text(encoding="utf-8"))["schema_version"] == 4
    page.load_existing(HAIR)
    page.read_now()
    assert _held(folder) == before and page.save_button.isEnabled()
    _type(page.ranges_edit, "typed")
    _type(page.scales.rows["x_scale"].value, "60")
    page.save_button.click()
    assert page.told == [HAIR], (page.said.words, _said(page, "err"))
    now = json.loads(file.read_text(encoding="utf-8"))
    assert now["schema_version"] == model_store.SCHEMA_VERSION == 5
    assert all(set(held) == {"value", "lo", "hi", "unit"} for held in now["rescale"].values())
    after = _held(folder)
    assert {path for path in before if after.get(path) != before[path]} == {f"{HAIR}.json"}


def test_a_taken_name_is_refused_under_the_name(page, models):
    """A new model under the name of one that is there is refused before anything is written, in any case, and the field
    that answers is the one the sentence stands under."""
    small_typed_model(models, "SPRINGTEST")
    registry.load_user_models()
    before = _held(models)
    _small(page, name="springtest")
    page.save_button.click()
    assert "already there" in page.name_line.words and page.told == [] and _held(models) == before


def test_a_save_is_refused_while_a_run_is_live(page, models, monkeypatch):
    """The run may be reading the models: the press is told so, and nothing is written."""
    from tests._runs import running
    _small(page)
    forget_asked()
    with running():
        page.save_button.click()
        told = asked()
        assert (told.title, told.sentence) == ("A task is running", "Wait for the running task to finish before saving a "
                                                                    "model.")
        assert not models.exists() and page.told == []
    page.save_button.click()
    assert page.told == ["TYPEDONE"]


def test_a_save_that_fails_is_told_and_the_page_keeps_what_it_holds(page, monkeypatch):
    """A disk that refuses is told in its own words; the page stands as it was."""
    _small(page)
    monkeypatch.setattr(model_draft, "saved", lambda draft: (_ for _ in ()).throw(OSError("the disk is full")))
    forget_asked()
    choose(monkeypatch, other=False)
    page.save_button.click()
    told = asked()
    assert told.title == "Model not saved" and "the disk is full" in told.sentence
    assert page.told == [] and page.variables[0].rate.text() == "mu*x - x^3"


def test_a_save_another_program_stops_names_the_file(page, models, monkeypatch):
    """A file held open by another program is told by its name in the model's folder, with what may hold it and that nothing
    was saved: none of the system's words, and no path of a file PRISM writes on the way."""
    _small(page)
    page.save_button.click()
    before = _held(models)
    write = file_manager._atomic_write

    def held(path, writer, **settings):
        if path.name == "TYPEDONE.json":
            raise PermissionError(13, "Access is denied", f"{path}.tmp", 5, str(path))
        return write(path, writer, **settings)

    monkeypatch.setattr(file_manager, "_atomic_write", held)
    _type(page.variables[0].rate, "mu*x - 2*x^3")
    forget_asked()
    page.save_button.click()
    told = asked()
    assert (told.title, told.sentence) == ("Model not saved", (
        "TYPEDONE.json could not be written. Nothing was saved. Another program may hold it open."))
    assert _held(models) == before and page.variables[0].rate.text() == "mu*x - 2*x^3"


def test_a_model_with_no_parameter_is_not_said_to_be_in_every_list(page):
    """Step 1 lists no model without a parameter: the foot says that it is saved, and the lines why it is not listed."""
    _small(page, rate="x - x^3", noise="0.1")
    assert "nothing to infer" in _said(page, "warn")
    page.save_button.click()
    assert page.told == ["TYPEDONE"] and page.said.words == "Saved TYPEDONE."


def test_a_blank_drive_row_is_nothing_typed_and_a_save_that_writes_nothing_says_so(page, models):
    """A drive added and left blank is nothing a person typed, so nothing is asked before another model is shown; and a save
    in which nothing changed says that no file was written, never that the model was saved, and tells nobody."""
    _small(page)
    page.save_button.click()
    assert page.said.words.startswith("Saved TYPEDONE.") and page.told == ["TYPEDONE"]
    before = _held(models)
    page.save_button.click()
    assert page.said.words == "Nothing has changed, so no file was written." and _held(models) == before
    assert page.told == ["TYPEDONE"]
    page.reset()
    page._drives.add_button.click()
    page.read_now()
    assert page.unsaved() == ""


def test_a_copy_just_saved_shows_no_error(page, models):
    """A copy takes the cell a person wrote as it is, and PRISM writes over no file of a person's: with nothing typed since
    the save that is no error, and the page says that a save writes nothing. What is typed next is told in words that say
    which file, why, and which of the two names to change, under that name."""
    _owners(models)
    page.load_existing(HAIR)
    _choose(page.ranges_box, "master_spont")
    assert not _said(page, "err") and not page.ranges_line.says() and page.unsaved() == ""
    _type(page.name_edit, "HAIR_C")
    assert page.unsaved() == "HAIR_C"
    page.save_button.click()
    assert page.said.words.startswith("Saved HAIR_C.") and not _said(page, "err") and page.unsaved() == ""
    assert "Nothing has changed, so a save writes no file." in _said(page, "fine")
    _type(page.parameters.rows["k"].value, "0.7")
    page.read_now()
    said = ("The cell master_spont.txt holds other usual values than this page, and PRISM does not write over a text file. "
            "Give the ranges another name.")
    assert page.ranges_line.words == said and said in _said(page, "err")
    assert page._ranges_note.text() == (
        "The ranges are saved under this name as a bounds file, the usual values as a cell of the same name. The Prior step "
        "lists them under it.")


def test_the_mark_at_the_foot_stands_beside_its_sentence(models):
    """What the last press did stands at the foot in one line, its marker level with it, in the window's own look."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from tests._look_helpers import _the_look
    with _the_look(False):
        page = build_part(ModelBuilderScreen)
        page.reset()
        shown_off_screen(page, 1300, 820)
        try:
            page.save_button.click()
            QApplication.processEvents()
            line = page.said
            assert line.says() and page.save_button.height() > line.label.sizeHint().height(), "the look is not in force"
            marker, words = (part.mapTo(line, QPoint(0, part.height() // 2)).y() for part in (line.marker, line.label))
            assert abs(marker - words) <= 2, (marker, words)
        finally:
            page.hide()


# ── a model that is there ────────────────────────────────────────────────────────────────────────────────────────────
def test_an_opened_model_is_shown_with_every_part(page, models):
    """The owner's model opened: every part in its control, the numbers in the units its units file names, the other files
    of ranges a choice away."""
    _owners(models)
    page.load_existing(HAIR)
    doc = json.loads((REAL / f"{HAIR}.json").read_text(encoding="utf-8"))
    assert page.name_edit.text() == HAIR and [row.rate.text() for row in page.variables] == [
        held["drift"] for held in doc["variables"]]
    start = page.variables[0].start
    assert (start.kind.currentText(), start.lo.text(), start.hi.text()) == ("a whole number from", "0", "9")
    assert page.drives[0].divided.currentText() == "an expression" and page.drives[0].unit.unit() == "N"
    held = sorted({path.stem for path in (REAL / "bounds").iterdir()})
    assert [page.ranges_box.itemText(n) for n in range(page.ranges_box.count())] == held
    assert page.ranges_edit.text() == page.ranges_box.currentText()
    limits = file_manager.parse_bounds_file(str(REAL / "bounds" / "master_tier1.txt"))
    choose_at = "master_tier1"
    _choose(page.ranges_box, choose_at)
    assert page.ranges_edit.text() == choose_at
    row = page.scales.rows["T"]
    assert (float(row.lo.text()), float(row.hi.text())) == limits[1]["T"][1]


def test_a_scale_the_ranges_do_not_give_is_blank_and_said(page, models):
    """A bounds file with no temperature leaves its row blank, "not in this file"."""
    _owners(models)
    page.load_existing(HAIR)
    without = next(name for name in model_draft.ranges_of(HAIR)
                   if model_draft.open_draft(HAIR, name).scales.get("T", {"lo": 0.0})["lo"] is None)
    _choose(page.ranges_box, without)
    row = page.scales.rows["T"]
    assert _limits(page.scales)["T"] == ("", "", "") and row.about.text() == "a temperature, in K; not in this file"


def _used(models, name="USEDONE"):
    """A small model of the test's own that a training in Records was made with; its folder."""
    model_draft.save_draft(model_draft.Draft(name=name, variables=[
        {"name": "x", "drift": "mu*x - k*x^3", "D": "d0", "init": 0.1}]))
    registry.load_user_models()
    build_set_fit_record(default_store(), model=name, posterior_name="first_try")
    return config.model_folder(name)


def _open_controls(page) -> list:
    """The controls of the page that a person can type in or choose with, those of the page itself."""
    return [part for kind in (QLineEdit, QComboBox) for part in page.findChildren(kind)
            if part.isEnabled() and part.isVisibleTo(page) and not isinstance(part.parent(), QComboBox)]


def test_a_used_model_opens_closed_and_says_why(page, models):
    """A model that a training was made with is shown as saved with every field closed; a line names the training, and two
    buttons say what can be done. Nothing can be saved."""
    folder = _used(models)
    before = _held(folder)
    page.load_existing("USEDONE")
    assert not page.used_box.isHidden() and "so it stays as it is." in page.used_line.sentence.plain_text()
    assert "Used by the " in page.used_line.sentence.plain_text()
    assert [box for box in _open_controls(page) if box is not page.ranges_box] == []
    assert not page.save_button.isEnabled() and not page.add_variable.isEnabled()
    assert (page.copy_button.text(), page.ranges_button.text()) == ("Save a copy…", "Add ranges…")
    assert page.first_focus() is page.copy_button and _said(page, "err") == ""
    page.save_button.click()
    assert _held(folder) == before and page.told == []


def test_a_copy_of_a_used_model_opens_its_fields_under_another_name(page, models, monkeypatch):
    """"Save a copy…" asks for the name, refusing one that is taken, and opens every field: the save makes the copy and the
    used model stays byte for byte."""
    folder = _used(models)
    before = _held(folder)
    page.load_existing("USEDONE")
    choose(monkeypatch, other=True, text="testcopy")
    page.copy_button.click()
    wording = asked()
    assert wording.title == "Save a copy" and page.name_edit.text() == "TESTCOPY"
    assert page.used_box.isHidden() and page.save_button.isEnabled() and page.variables[0].rate.isEnabled()
    _type(page.variables[0].rate, "-k*x - mu*x^3")
    page.save_button.click()
    assert page.told == ["TESTCOPY"], _said(page, "err")
    assert _held(folder) == before and config.model_file("TESTCOPY").is_file()


def test_ranges_added_to_a_used_model_write_one_file(page, models, monkeypatch):
    """"Add ranges…" asks for their name and opens the ranges alone. The save writes that one bounds file, no other byte of
    the model's folder changes, and the page is closed again on the new ranges."""
    folder = _used(models)
    before = _held(folder)
    page.load_existing("USEDONE")
    name, row = next(iter(page.parameters.rows.items()))
    choose(monkeypatch, other=True, text="narrow")
    page.ranges_button.click()
    assert asked().title == "Add ranges" and page.ranges_edit.text() == "narrow"
    row = page.parameters.rows[name]
    assert row.lo.isEnabled() and row.hi.isEnabled() and not row.value.isEnabled() and not row.read_as.isEnabled()
    assert page._ranges_note.text() == ("The ranges are saved under this name as a bounds file. The Prior step lists them "
                                        "under it.")
    assert not page.variables[0].rate.isEnabled() and not page.name_edit.isEnabled() and page.save_button.isEnabled()
    lo, hi = float(row.lo.text()), float(row.hi.text())
    _type(row.hi, repr(hi + (hi - lo)))
    page.save_button.click()
    assert page.told == ["USEDONE"], _said(page, "err")
    after = _held(folder)
    assert {file for file in after if after[file] != before.get(file)} == {"bounds/narrow.json"}
    assert page.said.words == "Saved the ranges narrow of USEDONE."
    assert not page.used_box.isHidden() and page.ranges_edit.text() == "narrow" and not page.save_button.isEnabled()


def test_the_name_asked_for_is_judged_in_the_question(page, models, monkeypatch):
    """The two questions refuse a name that cannot be used while it is typed: a model's that is there, a name of ranges
    that a file has already."""
    from core.gui.screens import model_builder_screen
    _used(models)
    page.load_existing("USEDONE")
    checks = []
    monkeypatch.setattr(model_builder_screen, "ask_text", lambda *said, check, **more: checks.append(check))
    page.copy_button.click()
    page.ranges_button.click()
    copy, ranges = checks
    assert "already there" in copy("usedone") and copy("TESTCOPY") is None
    assert "is there already" in ranges("DEFAULT") and "cannot name" in ranges("a/b") and ranges("narrow") is None
    assert page.used_box.isVisibleTo(page), "a question left without an answer changed the page"


def _fresh(name=None):
    """Another page, that nothing was opened on before: on the model ``name``, or on a new one."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    made = build_part(ModelBuilderScreen)
    made.load_existing(name) if name else made.reset()
    return made


def _as_it_stands(page) -> tuple:
    """What a page shows and lets be changed: its model, what it says, and each control in sight, its name, its words and
    whether it is open."""
    controls = [(type(part).__name__, part.accessibleName(), part.currentText() if isinstance(part, QComboBox) else
                 part.text(), part.isEnabled(), part.toolTip())
                for kind in (QLineEdit, QComboBox, QPushButton) for part in page.findChildren(kind)
                if part.isVisibleTo(page)]
    words = [label.text() for label in page.findChildren(QLabel) if label.isVisibleTo(page)]
    return page.draft, page.draft.proposed, _said(page), page.said.words, sorted(controls), sorted(words)


def test_a_model_opened_after_a_used_one_is_open(page, models):
    """The page closed for one model opens again for the next, and for a new one, with nothing of the last left on it."""
    _used(models)
    small_typed_model(models, "SPRINGTEST2")
    registry.load_user_models()
    page.load_existing("USEDONE")
    page.load_existing("SPRINGTEST2")
    assert _as_it_stands(page) == _as_it_stands(_fresh("SPRINGTEST2"))
    assert page.name_edit.text() == "SPRINGTEST2" and page.variables[0].rate.isEnabled()
    page.load_existing("USEDONE")
    page.reset()
    assert _as_it_stands(page) == _as_it_stands(_fresh())
    assert page.used_box.isHidden() and page.name_edit.isEnabled() and page.name_edit.text() == ""
    assert not page.parameters.rows and not page.scales.rows and page.ranges_edit.text() == "default"
    assert [row.rate.text() for row in page.variables] == [""] and not page.drives
    assert page.draft.original is None and not page.said.says()


def test_a_model_the_page_cannot_show_opens_closed(page, models, monkeypatch):
    """A file that holds what no control shows is opened with every field closed and the reason said, and offers neither a
    copy nor ranges: a save would drop it."""
    folder = _owners(models)
    file = folder / f"{HAIR}.json"
    doc = json.loads(file.read_text(encoding="utf-8"))
    doc["constants"]["unread"] = {"value": 2.0, "unit": "nm"}
    file.write_text(json.dumps(doc), encoding="utf-8")
    page.load_existing(HAIR)
    if not page.draft.not_shown:                            # the reader of the model file may refuse it before the page
        pytest.fail("the page would drop this constant and says nothing of it")
    assert "would drop it" in page.used_line.sentence.plain_text() and page.copy_button.isHidden()
    assert "Change it in the file, or leave the model as it is." in page.used_line.sentence.plain_text()
    assert page.ranges_button.isHidden() and not page.save_button.isEnabled()
    assert page.first_focus() is page.back_button


def test_units_are_closed_while_other_files_are_in_them(page, models):
    """Two files of ranges and a cell hold numbers in the model's units: the three units are closed, and the line under them
    says how many files hold them there. A copy under another name may have others."""
    _owners(models)
    page.load_existing(HAIR)
    _choose(page.ranges_box, next(name for name in model_draft.ranges_of(HAIR)
                                  if not model_draft.open_draft(HAIR, name).drives))
    others = len(model_store.other_files(HAIR, page.draft.ranges))
    assert others > 1 and not any(box.isEnabled() for box in page.unit_boxes)
    assert page.units_line.words.startswith(f"{others} files hold numbers in these units, so they stay.")
    _type(page.name_edit, "COPYOFIT")
    page.read_now()
    assert all(box.isEnabled() for box in page.unit_boxes)


def test_other_ranges_do_not_replace_typed_ones_unasked(page, models, monkeypatch):
    """The ranges of another file take the place of the ones shown; where a limit was typed, a question comes first, and
    its safe answer keeps them."""
    _owners(models)
    page.load_existing(HAIR)
    first, other = page.ranges_box.currentText(), next(
        page.ranges_box.itemText(n) for n in range(page.ranges_box.count())
        if page.ranges_box.itemText(n) != page.ranges_box.currentText())
    forget_asked()
    choose(monkeypatch, other=False)
    _type(page.parameters.rows["k"].hi, "77")
    _choose(page.ranges_box, other)
    assert asked().title == f"Show the ranges {other}?"
    assert page.ranges_box.currentText() == first and page.parameters.rows["k"].hi.text() == "77"
    choose(monkeypatch, other=True)
    _choose(page.ranges_box, other)
    assert page.ranges_edit.text() == other and page.parameters.rows["k"].hi.text() != "77"


# ── what stays as it was typed ───────────────────────────────────────────────────────────────────────────────────────
def _rest(page) -> None:
    """A pause in the typing: the reading that follows the last key has come and is shown."""
    _turn_until(lambda: not page._after.isActive() and page._thread is None)


@pytest.mark.parametrize("table, name", [("parameters", "mu"), ("scales", "x_scale")])
@pytest.mark.parametrize("first, rest, number", [("-", "3", -3.0), ("1e-", "3", 0.001), (".", "5", 0.5)])
def test_a_number_half_typed_as_a_reading_comes_is_finished_as_typed(page, table, name, first, rest, number):
    """A sign, an exponent or a point typed, a pause, and the rest: the reading that came between leaves the field and its
    caret alone, and what is saved is the number that was typed. A scale below 0 is refused as one, not saved above it."""
    _small(page)
    field = getattr(page, table).rows[name].lo
    field.selectAll()
    QTest.keyClicks(field, first)
    _rest(page)
    assert (field.text(), field.cursorPosition()) == (first, len(first)), "the reading wiped what was being typed"
    QTest.keyClicks(field, rest)
    _rest(page)
    assert field.text() == first + rest
    page.save_button.click()
    if table == "scales" and number < 0:
        assert page.told == [] and "above 0: it is -3" in page.scales.rows[name].line.words
        return
    assert page.told == ["TYPEDONE"], _said(page, "err")
    held = file_manager.parse_bounds_file(config.bounds_folder("TYPEDONE") / "default.json")
    assert held[0 if table == "parameters" else 1][name][1][0] == number


@pytest.mark.parametrize("table, name", [("parameters", "mu"), ("scales", "x_scale"), ("scales", "T")])
def test_a_comma_typed_for_a_point_keeps_its_text_and_its_sentence(page, models, table, name):
    """6,5 is no number: the field keeps it, says so itself, and goes on saying it through a reading and through Save,
    which is refused under that row; so also in the row of a scale that a model can do without."""
    _small(page, rate="mu*x - x^3 + F")
    page.add_drive.click()
    _type(page.drives[0].name, "F")
    _choose(page.drives[0].divided, "an expression")
    _type(page.drives[0].expression, "mu*k_B*T/x_scale")
    page.read_now()
    row = getattr(page, table).rows[name]
    if name == "T":                                          # nothing else is given of it
        _type(row.value, "")
        _type(row.hi, "")
    row.lo.selectAll()
    QTest.keyClicks(row.lo, "6,5")
    row.lo.editingFinished.emit()
    _rest(page)
    page.save_button.click()
    assert row.lo.text() == "6,5" and row.lo.error() == "Use a point as the decimal sign."
    assert row.line.words == "Use a point as the decimal sign.", row.line.words
    assert page.told == [] and not models.exists() and page.said.words.startswith("One thing stops the save.")
    assert page.focusWidget() is row.lo
    _type(row.lo, "0.5")
    page.read_now()
    assert row.line.words != "Use a point as the decimal sign." and not row.lo.error()


def test_a_typed_value_stays_when_a_unit_is_changed(page):
    """The line under the units says that a change there leaves the numbers as they were typed, and it does: the value and
    the range that follows it. A scale nobody typed a value for is proposed afresh."""
    _small(page, rate="mu*x - x^3 + F")
    page.add_drive.click()
    _type(page.drives[0].name, "F")
    page.read_now()
    _type(page.scales.rows["x_scale"].value, "62.14")
    _type(page.scales.rows["f_scale"].value, "55")
    page.read_now()
    _choose(page.unit_boxes[0], "um")
    _choose(page.unit_boxes[1], "s")
    _choose(page.unit_boxes[2], "nN")
    page.read_now()
    assert _limits(page.scales) == {"x_scale": ("62.14", "31.07", "124.28"), "t_scale": ("0.01", "0.005", "0.02"),
                                    "f_scale": ("55", "27.5", "110")}


def _keys(page, field, *typed) -> None:
    """Each of ``typed`` by keys into ``field``, over what it held, with a pause after each."""
    field.selectAll()
    for keys in typed:
        QTest.keyClicks(field, keys)
        _rest(page)


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("name, first, box, unit, then", [
    ("x_scale", "62.14", 0, "um", ("10",)), ("x_scale", "62.14", 0, "um", ("10", "0")),
    ("t_scale", "3.7", 1, "us", ("10",)), ("x_scale", "10", 0, "um", ())])
def test_a_number_a_person_typed_is_never_proposed_afresh(page, name, first, box, unit, then, saved):
    """A scale's value typed, the unit changed, and a value typed again: what is on the page and in the files is what was
    typed last, though it is the very number PRISM first proposed in the old unit; also when a save came between."""
    _small(page, rate="mu")                                  # finite at any time scale
    _keys(page, page.scales.rows[name].value, first)
    if saved:
        page.save_button.click()
        assert page.told == ["TYPEDONE"], _said(page, "err")
    _choose(page.unit_boxes[box], unit)
    _rest(page)
    assert page.scales.rows[name].value.text() == first
    if then:
        _keys(page, page.scales.rows[name].value, *then)
    typed = "".join(then) or first
    value = float(typed)
    row = page.scales.rows[name]
    assert (row.value.text(), float(row.lo.text()), float(row.hi.text())) == (typed, value / 2, value * 2)
    page.save_button.click()
    assert page.told[-1:] == ["TYPEDONE"] and len(page.told) == 1 + saved, _said(page, "err")
    assert file_manager.parse_values_file(config.cells_folder("TYPEDONE") / "default.json")[2][name] == value
    held = file_manager.parse_bounds_file(config.bounds_folder("TYPEDONE") / "default.json")[1]
    assert held[name][1] == (value / 2, value * 2)
    assert file_manager.parse_units_file(config.units_file("TYPEDONE"))[box] == unit


def test_a_scale_nobody_typed_follows_the_unit_after_a_save_too(page):
    """What PRISM proposed is its own still: 10 nm is 0.01 um, before a save and after one; a limit typed ends that."""
    _small(page)
    page.save_button.click()
    _choose(page.unit_boxes[0], "um")
    _rest(page)
    assert _limits(page.scales)["x_scale"] == ("0.01", "0.005", "0.02")
    _keys(page, page.scales.rows["x_scale"].hi, "0.02")
    _choose(page.unit_boxes[0], "nm")
    _rest(page)
    assert _limits(page.scales)["x_scale"] == ("0.01", "0.005", "0.02")


def _with_wide(name="TYPEDONE") -> str:
    """A small model saved, and beside its ranges a bounds file ``wide`` with an x_scale of 30 to 90 nm."""
    model_draft.save_draft(model_draft.Draft(name=name, variables=[
        {"name": "x", "drift": "mu*x - k*x^3", "D": "d0", "init": 0.1}]))
    limits = {"mu": (0.0, 2.0), "k": (0.0, 2.0), "d0": (0.0, 2.0)}
    (config.bounds_folder(name) / "wide.json").write_text(
        input_files.bounds_text(limits, {"x_scale": (30.0, 90.0), "t_scale": (5.0, 20.0)}, {}), encoding="utf-8")
    return name


def test_a_typed_number_is_remembered_through_other_ranges(page, monkeypatch):
    """A limit of a drive's scale typed as the number PRISM proposed is a typed one: other ranges ask before they take the
    place of the ones shown, and with them shown the range still does not follow the value typed next."""
    page.load_existing(_with_wide())
    _type(page.name_edit, "COPYONE")
    _type(page.variables[0].rate, "mu*x - k*x^3 + F")
    page.add_drive.click()
    _type(page.drives[0].name, "F")
    _rest(page)
    _keys(page, page.scales.rows["f_scale"].hi, "2")
    forget_asked()
    choose(monkeypatch, other=True)
    _choose(page.ranges_box, "wide")
    assert asked().title == "Show the ranges wide?"
    _rest(page)
    _keys(page, page.scales.rows["f_scale"].value, "1.5")
    assert _limits(page.scales)["f_scale"] == ("1.5", "0.5", "2")


def test_other_ranges_are_not_shown_in_other_units(page):
    """A copy whose length is in um does not take another file's 30 to 90 nm: the foot of the page names the file, both units
    and the way out, nothing is asked, the list is back on the ranges shown, and no file of the copy has those numbers.
    With the units put back, that way out works."""
    page.load_existing(_with_wide())
    _type(page.name_edit, "COPYONE")
    _rest(page)
    _keys(page, page.parameters.rows["mu"].hi, "3")
    _choose(page.unit_boxes[0], "um")
    _rest(page)
    before = (_limits(page.parameters), _limits(page.scales), page.ranges_edit.text())
    forget_asked()
    _choose(page.ranges_box, "wide")
    said = page.said.words
    for word in ("The ranges wide cannot be shown.", "nm ms pN", "um ms pN", "Put the units back"):
        assert word in said, (word, said)
    assert page.ranges_box.currentText() == "default" and not all_asked()
    assert (_limits(page.parameters), _limits(page.scales), page.ranges_edit.text()) == before
    page.save_button.click()
    assert page.told == ["COPYONE"], _said(page, "err")
    held = [path for path in config.model_folder("COPYONE").rglob("*") if path.is_file()]
    assert not [path for path in held if re.search(r"\b(30|90)(\.0)?\b", path.read_text(encoding="utf-8"))], held

    page.load_existing("TYPEDONE")
    _type(page.name_edit, "COPYTWO")
    _choose(page.unit_boxes[0], "um")
    _choose(page.unit_boxes[0], "nm")
    _choose(page.ranges_box, "wide")
    assert _limits(page.scales)["x_scale"][1:] == ("30", "90")


@pytest.mark.parametrize("table, name", [("parameters", "mu"), ("scales", "x_scale")])
def test_a_comma_is_told_when_the_reading_comes_before_the_field_is_left(page, table, name):
    """The reading that follows 6,5 says what is wrong with it, not that there is no number; so do leaving the field and a
    Save after it; and with a point in its place the sentence is gone."""
    _small(page)
    row = getattr(page, table).rows[name]
    comma = "Use a point as the decimal sign."
    _keys(page, row.value, "6,5")
    assert (row.value.text(), row.line.words, row.value.error()) == ("6,5", comma, comma)
    row.value.editingFinished.emit()
    page.save_button.click()
    assert (row.value.text(), row.line.words, row.value.error()) == ("6,5", comma, comma) and page.told == []
    said = _said(page, "err")
    assert f"The usual value of {name} is typed as 6,5. {comma}" in said and "no usual value" not in said, said
    _type(row.lo, "0,5")
    page.read_now()
    _keys(page, row.value, "6.5")
    page.read_now()
    assert f"The lower limit of {name} is typed as 0,5. {comma}" in _said(page, "err")
    _keys(page, row.lo, "0.5")
    _keys(page, row.value, "6.5")
    assert not row.line.words and not row.value.error()


def test_a_comma_in_a_start_is_told_before_the_save_too(page):
    """A start typed with a comma is no number to the model, and is not said to be missing."""
    row = _small(page)
    _keys(page, row.start.shown()[0], "0,5")
    page.read_now()
    assert "The start of x is typed as 0,5. Use a point as the decimal sign." in _said(page, "err")
    assert "is no number" not in _said(page, "err")


def test_the_unit_of_a_drive_on_the_models_own_scale_is_the_one_a_run_reads_it_in(page):
    """The page names the unit such a drive is given in, and an amplitude in it is what a simulation takes: 5 of the unit
    named is 5 of it in the units of the cell too."""
    from core.Helpers import units
    _small(page, rate="mu*x - x^3 + F")
    page.add_drive.click()
    drive = page.drives[0]
    _type(drive.name, "F")
    _choose(drive.divided, "the model's own scale")
    page.read_now()
    said = re.fullmatch(r"F is then given in (\S+)\.", drive.note.text().replace("\u200b", ""))
    assert said, drive.note.text()
    entry = model_store.compile_model({"variables": page.draft.variables,
                                       "entry_points": page.draft.entry_points}).entry_points[0]
    told = drives.component_in_cell_units(drives.Component("F", "step", {"amp": 5.0, "onset": 0.0}), entry, ("nm", "ms"))
    assert told.settings["amp"] == pytest.approx(units.to_cell(5.0, said.group(1), ("nm", "ms")))


def test_what_prism_proposed_is_said_after_a_save_too(page):
    """A save changes nothing of what was typed and what was not: the ranges nobody gave are still named, and still follow
    their values."""
    _small(page)
    _type(page.parameters.rows["d0"].hi, "5")
    page.save_button.click()
    assert page.told == ["TYPEDONE"]
    assert "mu, x_scale and t_scale still have the ranges PRISM proposed" in _said(page, "warn")
    mu = page.parameters.rows["mu"]
    _type(mu.value, "4")
    assert (mu.lo.text(), mu.hi.text()) == ("0", "8")


def test_a_value_the_model_file_cannot_hold_stays_on_the_page_after_a_save(page, models):
    """A temperature typed under ranges that give it, while the model file gives the drive's scale itself, goes to the
    bounds file and the cell alone. The page still shows it after the save, so a second save writes it again."""
    _owners(models)
    page.load_existing(HAIR)
    _type(page.parameters.rows["k"].value, "0.7")
    page.save_button.click()
    assert page.told == [HAIR], _said(page, "err")
    _choose(page.ranges_box, "master_tier1")
    _type(page.scales.rows["T"].value, "301.5")
    page.save_button.click()
    assert page.scales.rows["T"].value.text() == "301.5"
    _type(page.parameters.rows["k"].value, "0.6")
    page.save_button.click()
    assert page.told == [HAIR] * 3, _said(page, "err")
    assert file_manager.parse_values_file(config.cells_folder(HAIR) / "master_tier1.json")[2]["T"] == 301.5


# ── words that hold where they stand ─────────────────────────────────────────────────────────────────────────────────
def test_a_closed_page_says_nothing_of_a_save(page, models):
    """A used model's page tells what its files hold and what a run cannot do with them, and no word of what a save would
    write, leave out or keep: nothing can be saved there."""
    folder = _owners(models)
    file = folder / f"{HAIR}.json"
    doc = json.loads(file.read_text(encoding="utf-8"))
    doc["params"]["unread"] = {"value": 1.0, "lo": 0.0, "hi": 2.0, "box": "linear"}
    file.write_text(json.dumps(doc), encoding="utf-8")
    build_set_fit_record(default_store(), model=HAIR, posterior_name="first_try")
    page.load_existing(HAIR)
    for ranges in model_draft.ranges_of(HAIR):
        _choose(page.ranges_box, ranges)
        said = _said(page).lower()
        assert not page.save_button.isEnabled() and "save" not in said and "proposed" not in said, (ranges, said)
        assert ranges == "master_spont" or "the middle of the range is shown" in said, (ranges, said)


def test_ranges_of_the_old_name_get_advice_that_can_be_followed(page, models, monkeypatch):
    """With the ranges alone open, the old name typed back is refused under their name, with nothing said of the model's
    name, which is closed there."""
    _used(models)
    page.load_existing("USEDONE")
    choose(monkeypatch, other=True, text="narrow")
    page.ranges_button.click()
    _type(page.ranges_edit, "default")
    page.read_now()
    assert "another name" in page.ranges_line.words and not page.name_line.says()
    assert "Save it under" not in _said(page, "err") + page.ranges_line.words


def test_the_line_under_the_units_says_what_they_are_the_units_of(page, models):
    """A drive is given in a unit of its own, as the owner's is in newtons while the model's force is in piconewtons."""
    from core.gui.screens import model_builder_screen
    _owners(models)
    page.load_existing(HAIR)
    assert (page.drives[0].unit.unit(), page.unit_boxes[2].unit()) == ("N", "pN")
    assert "drives are in these" not in model_builder_screen.UNITS_NOTE
    assert "A drive has a unit of its own" in model_builder_screen.UNITS_NOTE


@pytest.mark.parametrize("how", ["gone", "broken units"])
def test_other_ranges_that_cannot_be_shown_leave_the_page_as_it_was(page, models, how):
    """A bounds file that went since the model was opened, or a units file that no longer reads, is told at the foot of the
    page; what was shown stays shown."""
    folder = _owners(models)
    page.load_existing(HAIR)
    _type(page.parameters.rows["k"].value, "0.7")
    page.read_now()
    before = (_limits(page.parameters), _limits(page.scales), page.ranges_edit.text())
    if how == "gone":
        (folder / "bounds" / "master_tier1.txt").unlink()
    else:
        (folder / "units.json").write_text("not json", encoding="utf-8")
    _choose(page.ranges_box, "master_tier1")
    assert page.said.words.startswith("The ranges master_tier1 cannot be shown."), page.said.words
    assert page.ranges_box.currentText() == "master"
    assert (_limits(page.parameters), _limits(page.scales), page.ranges_edit.text()) == before


def test_a_reading_that_fails_is_told_without_the_exceptions_words(page, monkeypatch, caplog):
    """What Python says of a failure goes to the log; the page says that it could not read the model, and goes on."""
    monkeypatch.setattr(model_draft, "read_draft", lambda draft: (_ for _ in ()).throw(TypeError("'NoneType' object")))
    page.read_now()
    said = _said(page, "err")
    assert "could not read" in said and "NoneType" not in said and "log" in said, said
    assert any(record.exc_info for record in caplog.records)


def test_an_older_file_with_a_drive_opens_with_that_drive(page, models):
    """A version-3 file gives a variable its drive beside its equation. It opens with the drive as a row of its own, on the
    model's own scale, named in the equation, every field open, and the file is not written."""
    folder = config.model_folder("OLDER")
    folder.mkdir(parents=True)
    drive = {"kind": "sin", "params": {"amp": 1.0, "freq": 2.0, "phase": 0.0, "offset": 0.0}}
    doc = {"schema_version": 3, "name": "OLDER", "rescale": {"x_scale": 10.0, "t_scale": 0.01},
           "params": {"k": {"value": 1.0, "lo": 0.5, "hi": 2.0, "box": "log"}},
           "variables": [{"name": "x", "drift": "-k*x", "D": 0.05, "init": 0.1, "forcing": drive}]}
    (folder / "OLDER.json").write_text(json.dumps(doc), encoding="utf-8")
    before = _held(models)
    page.load_existing("OLDER")
    (row,), (drive,) = page.variables, page.drives
    assert (row.rate.text(), row.noise.text()) == ("(-k*x) + F_x", "0.05") and row.rate.isEnabled()
    assert (drive.name.text(), drive.divided.currentText()) == ("F_x", "the model's own scale")
    assert page.used_box.isHidden() and page.parameters.rows["k"].read_as.currentText() == "on a log scale"
    assert not _said(page, "err") and _held(models) == before


# ── the page as it stands ────────────────────────────────────────────────────────────────────────────────────────────
def _overlong(models):
    """The owner's model in the test's own folder, its first parameter under a name far longer than a column."""
    folder = _owners(models)
    long = "a_parameter_with_a_name_far_longer_than_its_column"
    for path in (folder / f"{HAIR}.json", *(folder / "bounds").iterdir()):
        path.write_text(path.read_text(encoding="utf-8").replace("delta_E", long), encoding="utf-8")


@pytest.mark.parametrize("factor, sizes", ((1.0, ((1300, 820), (900, 600))), (1.5, ((1950, 1230), (1350, 900)))))
def test_no_control_is_cut_at_the_least_size(models, factor, sizes):
    """At the window's opening size and at its least, at the ordinary text size and a larger one, empty and with the owner's
    model: the page scrolls down and never sideways, every control stands whole inside it, no word of a button or of a
    list is cut, and no words overlap a control."""
    from tests._look_helpers import _the_look, text_size
    _overlong(models)
    with text_size(factor), _the_look(False):
        window = build_window()
        try:
            window.go_to("models", "builder")
            page = window.part("models").builder
            for opened in (False, True):
                page.load_existing(HAIR) if opened else page.reset()
                for size in sizes:
                    shown_off_screen(window, *size)
                    QApplication.processEvents()
                    view = page.scroller.viewport()
                    assert page.scroller.widget().width() <= view.width(), (opened, size)
                    for part in page.findChildren(QWidget):
                        if not part.isVisibleTo(page) or not isinstance(part, (QPushButton, QLineEdit, QComboBox)):
                            continue
                        left = part.mapTo(page, QPoint(0, 0)).x()
                        assert left >= 0 and left + part.width() <= page.width(), (opened, size, part.accessibleName())
                        if isinstance(part, QLineEdit):
                            if isinstance(part.parent(), QComboBox):       # a unit typed in its list's box
                                assert part.width() >= part.fontMetrics().horizontalAdvance(part.text()) + 4
                        elif isinstance(part, QComboBox) or part.text():   # words, not an icon alone
                            assert part.width() >= part.minimumSizeHint().width(), (opened, size, part.accessibleName())
        finally:
            window.hide()


def test_the_columns_of_fields_line_up(models):
    """The numbers of every parameter stand under one another, and so do the scales'."""
    _owners(models)
    window = build_window()
    try:
        window.go_to("models", "builder")
        page = window.part("models").builder
        page.load_existing(HAIR)
        shown_off_screen(window, 1300, 820)
        for table in (page.parameters, page.scales):
            for part in ("value", "lo", "hi"):
                fields = [getattr(row, part) for row in table.rows.values()]
                assert len({(field.mapTo(page, QPoint(0, 0)).x(), field.width()) for field in fields}) == 1, part
        for part in ("rate", "noise"):
            assert len({getattr(row, part).mapTo(page, QPoint(0, 0)).x() for row in page.variables}) == 1
        assert page.columns.stacked() is False
        shown_off_screen(window, 900, 600)
        assert page.columns.stacked() is True
    finally:
        window.hide()


def test_the_keyboard_runs_down_the_page_and_every_control_has_a_name(models):
    """The Tab key goes down the left column, then down the right, then to the buttons at the foot; no control is stopped at
    twice or passed over, and each has a name of its own that a screen reader can say."""
    _owners(models)
    window = build_window()
    try:
        window.go_to("models", "builder")
        page = window.part("models").builder
        page.load_existing(HAIR)
        shown_off_screen(window, 1300, 820)
        stops, at = [], page.name_edit
        while at is not page.save_button:
            stops.append(at)
            at = at.nextInFocusChain()
            while not (at.focusPolicy() & Qt.TabFocus and at.isVisibleTo(window) and at.isEnabled()):
                at = at.nextInFocusChain()
            assert at not in stops, f"the keyboard goes round without the save button, from {stops[-1].accessibleName()}"
        inside = [part for part in stops if part is not page.scroller and page.isAncestorOf(part)]
        assert len(inside) == len(stops) - 1, "the keyboard leaves the page on its way down it"
        columns = {column: [part for part in inside if column.isAncestorOf(part)] for column in (page.left, page.right)}
        order = [*columns[page.left], *columns[page.right]]
        assert [part for part in inside if part in order] == order
        for column, parts in columns.items():
            tops = [part.mapTo(column, QPoint(0, part.height() // 2)).y() for part in parts]
            assert all(after >= before - 40 for before, after in zip(tops, tops[1:])), "the keyboard goes back up a column"
        named = [part.accessibleName() or getattr(part, "text", lambda: "")() for part in inside]
        assert all(named) and len(set(named)) == len(named), [name for name in named if named.count(name) > 1 or not name]
    finally:
        window.hide()


def test_the_page_opens_on_the_models_name(models):
    """A new model's first control is its name; the list's button leads there with the page blank."""
    window = build_window()
    try:
        window.go_to("models")
        part = window.part("models")
        part.type_button.click()
        assert part.current_page() == "builder" and part.first_focus() is part.builder.name_edit
        assert part.builder.variables[0].rate.text() == ""
    finally:
        window.hide()


def test_the_way_back_asks_nothing_and_keeps_what_is_typed(page):
    """"Back to your models" goes to the list at once, and the page still holds what was typed until another model is opened
    or a new one begun."""
    _small(page)
    page.back_button.click()
    assert page.went_back == [True] and page.variables[0].rate.text() == "mu*x - x^3"


def test_the_page_says_what_an_equation_may_hold_and_what_its_noise_does(page):
    """What the page says beside the equations is what the model's reader takes and what a simulation does: each function
    named reads, each step's noise is scaled by the square root of 2D, and no solver is named, which a simulation is
    not. The hint in the empty rate cannot be taken for an entry: it is worded as an example, and the box is empty."""
    from core.gui.screens import model_builder_screen
    from core.gui.widgets.help_badge import HelpBadge
    row = page.variables[0]
    assert (row.rate.text(), row.rate.placeholderText()) == ("", "such as mu*x - x^3")
    said = [badge.toolTip() for badge in page.findChildren(HelpBadge) if "holds the variables" in badge.toolTip()]
    assert said == [model_builder_screen.EQUATION_HELP]
    row = _small(page, rate=" + ".join(f"{name}(x)" for name in model_builder_screen.FUNCTIONS) + " + pi*k")
    assert not row.line.says() and list(page.parameters.rows) == ["k", "d0"], row.line.words
    assert all(name in said[0] for name in model_builder_screen.FUNCTIONS)
    words = " ".join(label.text() for label in page.findChildren(QLabel))
    assert "each step of a simulation scales its noise by the square root of 2D" in words
    assert "solver" not in words.lower() + said[0].lower() + model_builder_screen.__doc__.lower()


def test_an_equation_is_read_by_the_models_own_reader_alone(page):
    """What is typed never runs: a call that is no function of the model's language is refused as text."""
    row = _small(page, rate="__import__('os').system('echo ran')")
    assert row.line.says() and not page.parameters.rows
