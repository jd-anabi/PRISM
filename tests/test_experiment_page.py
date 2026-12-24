"""The page an experiment is typed on (core/gui/screens/experiment_screen.py), and the ways to it: from the list of Your own
models, and from the first step of Parameter inference.

WHAT THESE LOCK DOWN
    * Every part of an experiment has its control: the owner's ``development``, typed through the controls alone by keys,
      is the experiment of its file.
    * The ranges follow the usual set until a person types one; a number half typed stays as it stands, whatever the page
      reads meanwhile, and is never saved as a blank.
    * What is wrong stands under its own row and before the save, in the same words; a save that is refused writes nothing.
    * An experiment a training was made for opens closed, and a copy of it open; so does one of a name PRISM keeps. One
      whose file holds what no field shows opens closed with no copy.
    * Step 1 lists every typed model, and one with no experiment offers to make it; its Open and New… lead to the page,
      whose way back returns there with the saved experiment chosen.
    * Nothing is cut and nothing scrolls sideways at the window's opening size and at its least; the keyboard runs down the
      page; every control has a name.

Each test saves in a folder of models and a store of records of its own; the real model is copied there, never written.
"""
import json
import re
import shutil
import threading
from dataclasses import replace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel, QLineEdit, QPushButton, QWidget

from core import config, experiments, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.Helpers import experiment_draft
from core.SBI import set_models
from tests._fixtures import (all_asked, asked, build_part, build_window, choose, forget_asked, given_in, qt_app,
                             set_posterior_record, small_typed_model, two_drives_model, typed_cfg)
from tests._window_helpers import shown_off_screen

HAIR = "HAIRBUNDLEGATINGSPRING3D"
#: The hair bundle's folder, among the inputs every suite reads: read and copied, never written.
REAL = config.model_folder(HAIR)


@pytest.fixture
def models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that holds a copy of the owner's model, registered, with a store
    of records of its own; the models a test registers are taken out again as it ends."""
    qt_app()
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    shutil.copytree(REAL, config.model_folder(HAIR))
    before = set(registry.user_model_names())
    registry.load_user_models()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        yield config.MODELS_PATH
    for name in set(registry.user_model_names()) - before:
        registry.unregister(name)


@pytest.fixture
def page(models):
    """The page on a new experiment of the owner's model, with what a save tells its caller kept in ``page.told``."""
    from core.gui.screens.experiment_screen import ExperimentScreen
    told, back = [], []
    made = build_part(ExperimentScreen, on_saved=lambda model, name: told.append((model, name)),
                      on_back=lambda: back.append(True))
    made.told, made.went_back = told, back
    made.begin(HAIR)
    return made


def _file(name, model=HAIR):
    return config.experiments_folder(model) / f"{name}.json"


def _held(name, model=HAIR):
    return experiments.read_experiment(_file(name, model))


def _files(folder) -> dict:
    """Every file under ``folder``, by its path in it, with its bytes."""
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def _said(page, kind=None) -> str:
    """What the page says before a save, the lines of ``kind`` alone when it is given, one a line."""
    return "\n".join(row.sentence.plain_text() for row in page.lines if kind in (None, row.kind)).replace("\u200b", "")


def _type(field, text) -> None:
    """``text`` in ``field`` as a person leaves it there: typed over what it held, the editing ended."""
    field.setFocus()
    field.selectAll()
    field.insert(str(text))
    field.editingFinished.emit()


def _keys(field, text) -> None:
    """``text`` by keys into ``field``, over what it held."""
    field.selectAll()
    QTest.keyClicks(field, str(text))


def _turn_until(done, seconds=20.0) -> None:
    """The window's events handled until ``done()``."""
    import time
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "it did not come about"
        QApplication.processEvents()
        time.sleep(0.005)


def _rest(page) -> None:
    """The typing rests until the page has read what stands on it."""
    _turn_until(lambda: not page._after.isActive() and page._thread is None)


def _usual(page, *, freq="31.64", amp="2e-12", name="typedone") -> object:
    """The owner's usual set typed on a new experiment: two spontaneous recordings and two driven, and the page read; the
    drive's row."""
    _type(page.name_edit, name)
    page.usual.add_button.click()
    drive = page.drives[-1]
    _type(drive.freq, freq)
    _type(drive.amp, amp)
    page.read_now()
    return drive


def _ends(row) -> tuple:
    return row.lo.text(), row.hi.text()


def _trained(**over) -> str:
    """A posterior trained for the hair bundle's ``development`` in the test's own store; its id."""
    return set_posterior_record(default_store(), typed_cfg(), prior="20261201T000000", name="first_try", **over).id


# ── every part of an experiment ──────────────────────────────────────────────────────────────────────────────────────
def test_development_typed_by_keys_is_the_experiment_of_its_file(page):
    """Every control in sight takes keys, and those of the owner's experiment make it: its name, the frame interval, the
    variable, the usual set, each range, what is rarely changed and the description. What is saved is what its file
    holds."""
    want = _held("development")
    page.fold.set_open(True)
    page.usual.add_button.click()
    page.read_now()
    (variable,), (drive,) = page.variables, page.drives
    typed = {page.name_edit: "development-new", page.interval_edit: "1", variable.name: "x", variable.expr: "x",
             variable.noise: "0", page.spontaneous.count: "2", page.spontaneous.length: "10", drive.freq: "31.64",
             drive.amp: "2e-12", drive.count: "2", drive.length: "10", variable.share.share: "1", page.about_edit: want.about}
    ranges = {"spontaneous": ("0", "8"), "conditions": ("0", "12"), "repeats": ("1", "6"), "recordings": ("1", "32"),
              "length": ("1", "10"), "freq": ("2.26", "226"), "amp": ("1e-13", "6e-12"), "components": ("1", "2"),
              "phase": ("0", "6.283185307179586"), "offset": ("0", "0")}
    for key, (lo, hi) in ranges.items():
        typed.update({page.ranges[key].lo: lo, page.ranges[key].hi: hi})
    controls = {part for part in page.left.findChildren(QLineEdit) if part.isVisibleTo(page) and part.isEnabled()}
    assert controls == set(typed), [part.accessibleName() for part in controls ^ set(typed)]
    for field, text in typed.items():
        field.selectAll()
        QTest.keyClick(field, Qt.Key_Delete)
        _keys(field, text)
        assert field.text() == text, field.accessibleName()
    boxes = [part for part in page.left.findChildren(QComboBox) if part.isVisibleTo(page) and part is not page.shown_box]
    assert boxes == [variable.scale]
    QTest.keyClick(variable.scale, Qt.Key_End)
    assert variable.value()["scale"] is None, "the last of the list is no unit"
    QTest.keyClick(variable.scale, Qt.Key_Home)
    _rest(page)
    assert not _said(page, "err"), _said(page, "err")
    assert page._reading.experiment == replace(want, name="development-new")
    page.save_button.click()
    assert page.told == [(HAIR, "development-new")] and _held("development-new") == replace(want, name="development-new")


def test_two_variables_and_two_drives_make_their_experiment(page, models):
    """A second variable is recorded in half of the sets until a person says otherwise, in no unit when that is chosen; a
    drive says which of the model's it is where there are several, and its amplitude is in that one's own unit."""
    model = two_drives_model("pN")
    page.begin(model)
    assert [title.text() for title in page.head.findChildren(QLabel)][0] == f"Experiment for {model}"
    page.recorded.add_button.click()
    second = page.variables[1]
    assert (second.name.text(), second.expr.text(), second.scale.currentIndex()) == ("y", "y", -1)
    assert second.share.share.text() == "0.5" and "How often y is recorded" in second.share.about.text()
    second.scale.setCurrentIndex(second.scale.count() - 1)
    drive = _usual(page)
    assert drive.entry.isVisibleTo(page) and [drive.entry.itemText(at) for at in range(2)] == ["Driven by F", "Driven by G"]
    assert drive.unit.text() == "N"
    drive.entry.setCurrentIndex(1)
    page.read_now()
    assert drive.unit.text() == "pN" == page.ranges["amp"].unit.text()
    assert page.ranges["entries"].held() == ["G"]
    page.save_button.click()
    made = _held("typedone", model)
    assert [(one.name, one.scale) for one in made.channels] == [("x", "x_scale"), ("y", None)]
    assert made.family.keep == {"x": 1.0, "y": 0.5} and made.family.entry_points == ("G",)
    assert made.conditions[0].components[0].entry_point == "G"


def test_every_owners_experiment_opens_with_its_numbers_and_saves_nothing(page, models):
    """Each opens as its file holds it, with nothing typed: a save says so and writes no file."""
    before = _files(models)
    for name in experiment_draft.experiments_of(HAIR):
        page.load(HAIR, name)
        assert page.shown_box.currentText() == name == page.name_edit.text() and not page.unsaved(), name
        assert not _said(page, "err"), (name, _said(page, "err"))
        assert len(page.drives) == len(_held(name).conditions)
        if page.save_button.isEnabled():
            page.save_button.click()
            assert page.said.words == "Nothing has changed, so no file was written."
    page.load(HAIR, "development")
    assert _ends(page.ranges["freq"]) == ("2.26", "226") and _ends(page.ranges["phase"]) == ("0", "6.28319")
    assert page.ranges["phase"].comes_to.text() == "any phase" and page.ranges["offset"].comes_to.text() == "none"
    assert _files(models) == before and page.told == []


# ── the ranges, and a number half typed ──────────────────────────────────────────────────────────────────────────────
def test_the_ranges_follow_the_usual_set_until_one_is_typed(page):
    """PRISM's proposals come with each reading; a range one end of which was typed stays whatever the usual set does."""
    assert page.ranges["freq"].isHidden() and not page.ranges["length"].isHidden()
    drive = _usual(page)
    assert _ends(page.ranges["freq"]) == ("3.164", "316.4") and _ends(page.ranges["amp"]) == ("1e-13", "6e-12")
    _type(page.ranges["freq"].lo, "2")
    _type(drive.freq, "20")
    _type(drive.amp, "4e-12")
    _rest(page)
    assert _ends(page.ranges["freq"]) == ("2", "316.4") and _ends(page.ranges["amp"]) == ("2e-13", "1.2e-11")
    drive.remove.click()                                     # asked about, and kept
    assert page.drives == [drive] and asked().title == "Remove this drive?"


def test_a_drive_that_goes_takes_its_ranges_out_of_sight_and_brings_them_back(page, monkeypatch):
    """With no drive in the usual set every set is spontaneous, and nothing of drives stands on the page; a range typed for
    them is there again with the next one. A drive just added goes with no question."""
    drive = _usual(page)
    _type(page.ranges["freq"].hi, "100")
    page.read_now()
    choose(monkeypatch, other=True)
    drive.remove.click()
    page.read_now()
    assert all(page.ranges[key].isHidden() for key in ("conditions", "repeats", "freq", "amp", "components", "phase", "offset"))
    assert not _said(page, "err") and page._reading.experiment.family.conditions == (0, 0)
    forget_asked()
    page.usual.add_button.click()
    page.drives[0].remove.click()
    assert page.drives == [] and all_asked() == []
    _usual(page)
    assert page.ranges["freq"].hi.text() == "100"


@pytest.mark.parametrize("text", ("-", "1e-", ".", "6,5"))
def test_a_number_half_typed_stays_through_a_reading(page, text):
    """A person may stop in the middle of a number: what the page reads meanwhile changes no field that holds one, is
    said under its own row, and a save writes no file with a blank in its place."""
    before = _files(config.MODELS_PATH)
    drive = _usual(page)
    page.fold.set_open(True)
    variable, = page.variables
    fields = (page.interval_edit, variable.noise, page.spontaneous.length, drive.freq, drive.amp, drive.length,
              page.ranges["freq"].lo, page.ranges["amp"].hi, page.ranges["length"].lo, variable.share.share)
    for field in fields:
        was = field.text()
        field.setFocus()
        _keys(field, text)
        _rest(page)
        assert field.text() == text, (field.accessibleName(), field.text())
        assert _said(page, "err"), field.accessibleName()
        row = next(row for row, held in page._places().values() if field in ([held, *row.wrong()] if hasattr(row, "wrong")
                                                                            else [held]))
        assert row.line.says() and field.property("state") == "error", field.accessibleName()
        assert "No noise" not in _said(page) or field is not variable.noise, "what is typed there is said not to be there"
        if "," in text:
            assert "point" in row.line.words and text in _said(page, "err"), row.line.words
        page.save_button.click()
        assert _files(config.MODELS_PATH) == before and page.told == [] and field.text() == text
        _type(field, was)
        page.read_now()
        assert not _said(page, "err"), (field.accessibleName(), _said(page, "err"))


def test_a_number_half_typed_goes_with_the_experiment_it_was_typed_in(page):
    """A number left half typed stands while its experiment does. Another experiment shown in its place, a new one or one of
    a file, holds nothing of it, on any field."""
    for shown in (lambda: page.begin(HAIR), lambda: page.load(HAIR, "acceptance")):
        page.begin(HAIR)
        _usual(page)
        page.fold.set_open(True)
        for field in (page.interval_edit, page.spontaneous.length, page.ranges["freq"].lo, page.ranges["amp"].hi,
                      page.ranges["length"].lo, page.ranges["offset"].lo):
            field.setFocus()
            _keys(field, "1e-")
        _rest(page)
        shown()
        _rest(page)
        left = [one.accessibleName() for one in page.left.findChildren(QLineEdit) if one.text() == "1e-"]
        assert left == [] and not page.unsaved(), left
    assert not _said(page, "err"), _said(page, "err")


def test_a_noise_typed_in_one_unit_and_shown_in_another_is_said(page, models):
    """The instrument's noise is in the unit its variable is shown in. One typed for one unit, and the variable shown in
    another since, or in none, is said before the save with both, until it is typed again; nothing is said while none is
    chosen, of no noise, or of what an opened file holds. It stops no save."""
    from core.gui.screens.experiment_rows import NO_UNIT
    row = page.variables[0]

    def told() -> list:
        page.read_now()
        return [said.removeprefix("Attention. ") for said in _said(page, "warn").split("\n") if "was typed" in said]

    _type(row.name, "x")
    row.scale.setCurrentIndex(0)
    first = row.unit.text()
    other = next(at for at in range(row.scale.count()) if row._units[at][1] not in ("", first))
    second = row._units[other][1]
    none = row.scale.findText(NO_UNIT)
    assert told() == []
    _type(row.noise, "2")
    assert told() == []
    row.scale.setCurrentIndex(other)
    assert told() == [f"The noise 2 of x was typed in {first}, and x is shown in {second} now: the number stands as it was "
                      "typed."]
    assert not any("noise 2" in said for said in _said(page, "err").split("\n"))
    row.scale.setCurrentIndex(none)
    assert told() == [f"The noise 2 of x was typed in {first}, and x is shown with no unit now: the number stands as it was "
                      "typed."]
    row.scale.setCurrentIndex(0)
    assert told() == []
    row.scale.setCurrentIndex(other)
    _type(row.noise, "3")
    assert told() == []                                                  # typed again, in the unit it stands in
    row.scale.setCurrentIndex(0)
    _type(row.noise, "0")
    row.scale.setCurrentIndex(other)
    assert told() == []                                                  # nothing is nothing in any unit
    page.load(HAIR, "development")
    assert told() == []


def test_a_number_typed_in_one_unit_and_read_in_another_is_said(page, models):
    """An amplitude and its range typed under a drive in newtons are the same numbers under one in piconewtons. Each is said
    before the save, with the number, until it is typed again, one end of the range alone where the other was; neither
    stops the save. A range PRISM proposes follows the usual set, and is said nothing of; nor is the amplitude of an
    experiment opened from its file."""
    model = two_drives_model("pN")
    page.begin(model)
    drive = _usual(page, amp="2")
    _type(page.ranges["amp"].hi, "50")
    page.read_now()

    def told() -> list:
        page.read_now()
        return [said.removeprefix("Attention. ") for said in _said(page, "warn").split("\n") if "typed in" in said]

    assert told() == []
    drive.entry.setCurrentIndex(1)
    amplitude = "The amplitude 2 was typed in N, and G is given in pN: the number stands as it was typed."
    range_ = ("The range of the drive amplitude, 0.1 to 50, was typed in N, and is in pN now: its numbers stand as they were "
              "typed.")
    assert told() == [amplitude, range_] and page.save_button.isEnabled() and not _said(page, "err")
    _type(drive.amp, "3")
    assert told() == [range_]
    drive.entry.setCurrentIndex(0)
    page.read_now()
    _type(page.ranges["amp"].hi, "")
    _type(drive.amp, "2e-")
    drive.entry.setCurrentIndex(1)
    assert told() == []                                                  # a half-typed number and half a range are none yet
    drive.entry.setCurrentIndex(0)
    page.read_now()
    _type(page.ranges["amp"].hi, "50")
    drive.entry.setCurrentIndex(1)
    assert range_ in told()
    _type(drive.amp, "3")
    _type(page.ranges["amp"].lo, "0.15")
    assert told() == ["The upper end of the range of the drive amplitude, 50, was typed in N, and is in pN now: it stands as "
                      "it was typed."]
    assert page.save_button.isEnabled() and not _said(page, "err")
    _type(page.ranges["amp"].hi, "50")
    assert told() == []
    _type(page.ranges["amp"].lo, "0.1")
    page.save_button.click()
    assert page.told == [(model, "typedone")]
    page.load(model, "typedone")
    assert told() == []
    page.drives[0].entry.setCurrentIndex(0)
    assert [said.split(",")[0] for said in told()] == ["The amplitude 3 was typed in pN", "The range of the drive amplitude"]


def test_each_end_of_a_range_is_in_the_unit_it_was_typed_in(page, models):
    """The two ends of the range of a drive's constant part, typed in one unit and read in another, are said together, and
    each alone once the other is typed again; an end of zero is zero in any unit, so nothing is said of it alone. An end the
    page proposed beside the one typed is in the unit that stood there then."""
    model = two_drives_model("pN")
    page.begin(model)
    page.fold.set_open(True)
    drive, row = _usual(page, amp="2"), page.ranges["offset"]

    def told() -> list:
        page.read_now()
        return [said.removeprefix("Attention. ") for said in _said(page, "warn").split("\n")
                if "typed in" in said and "constant" in said]

    name = row.label.text()[:1].lower() + row.label.text()[1:]
    end = "The {} end of the range of the {}, {}, was typed in N, and is in pN now: it stands as it was typed."
    _type(row.hi, "7")
    assert row.lo.text() == "0" and told() == []
    drive.entry.setCurrentIndex(1)
    assert told() == [f"The range of the {name}, 0 to 7, was typed in N, and is in pN now: its numbers stand as they were "
                      "typed."]
    _type(row.hi, "8")
    assert told() == [], "an end of zero"
    drive.entry.setCurrentIndex(0)
    page.read_now()
    _type(row.lo, "1")
    _type(row.hi, "9")
    drive.entry.setCurrentIndex(1)
    page.read_now()
    _type(row.hi, "10")
    assert told() == [end.format("lower", name, "1")]
    _type(row.lo, "2")
    assert told() == []
    drive.entry.setCurrentIndex(0)
    page.read_now()
    _type(row.hi, "11")
    drive.entry.setCurrentIndex(1)
    assert told() == [end.format("upper", name, "11")], "the lower end was typed in the unit it is read in"


def test_an_end_the_page_proposes_again_is_in_the_unit_shown_then(page, models):
    """An amplitude's range the page proposed while the drive was in newtons is proposed again, in the same figures, once it
    is in piconewtons: the lower end, not zero, is then in piconewtons, so an upper end typed beside it leaves nothing to
    say of either."""
    model = two_drives_model("pN")
    page.begin(model)
    drive, row = _usual(page, amp="2"), page.ranges["amp"]
    page.read_now()
    proposed = row.lo.text()
    assert proposed not in ("", "0"), proposed
    drive.entry.setCurrentIndex(1)
    page.read_now()
    assert row.lo.text() == proposed and row.unit.text() == "pN"
    _type(row.hi, "50")
    page.read_now()
    assert "range of the drive amplitude" not in _said(page, "warn"), _said(page, "warn")


def test_an_amplitude_range_that_outlives_its_drive_says_the_unit_it_was_typed_in(page, models, monkeypatch):
    """The drive an amplitude range was typed for is taken away, and the range that stands is of the other drive, in its own
    unit: that is said."""
    model = two_drives_model("pN")
    page.begin(model)
    _usual(page, amp="2")
    _type(page.ranges["amp"].hi, "50")
    page.read_now()
    choose(monkeypatch, other=True)
    page.drives[0].remove.click()
    page.usual.add_button.click()
    page.drives[0].entry.setCurrentIndex(1)
    _type(page.drives[0].freq, "30")
    _type(page.drives[0].amp, "2")
    page.read_now()
    said = _said(page, "warn")
    assert "The range of the drive amplitude, 0.1 to 50, was typed in N, and is in pN now" in said, said
    assert "The amplitude 2 was typed" not in said


def test_a_long_interval_is_shown_short_and_kept_whole(page):
    """An interval of 1/2400 s is shown in six figures and stays that interval; one typed as those figures is the one the
    Inference step's table of recordings makes of them, so that a recording of it is taken."""
    held = replace(_held("development"), frame_interval=1 / 2400, name="fast")
    held = replace(held, recordings=tuple(replace(one, length=10.0) for one in held.recordings))
    _file("fast").write_text(experiments.experiment_text(held), encoding="utf-8")
    page.load(HAIR, "fast")
    assert page.interval_edit.text() == "0.416667" and page.draft.interval == 1 / 2400
    assert page.frames_note.text() == "2,400 frames a second"
    _type(page.about_edit, "a fast camera")
    page.save_button.click()
    assert _held("fast").frame_interval == 1 / 2400
    page.begin(HAIR)
    _type(page.interval_edit, "0.416667")
    _usual(page)
    assert not _said(page, "err"), _said(page, "err")
    assert page.draft.interval == 0.416667 / 1000.0
    page.save_button.click()
    assert page.told[-1] == (HAIR, "typedone") and _held("typedone").frame_interval == pytest.approx(0.416667e-3, rel=1e-12)


def test_typing_never_waits_for_a_reading_and_an_overtaken_one_is_dropped(page, monkeypatch):
    """A reading runs on a thread of its own, on a copy of what stands on the page. What it found is dropped when something
    was typed since: the reading of what stands there then is the one shown."""
    drive, real = _usual(page), experiment_draft.read_experiment_draft
    held, begun, where = threading.Event(), threading.Event(), []

    def slow(draft):
        where.append(threading.current_thread())
        begun.set()
        if len(where) == 1:
            held.wait(20)
        return real(draft)

    monkeypatch.setattr(experiment_draft, "read_experiment_draft", slow)
    _type(drive.freq, "50")
    _turn_until(begun.is_set)
    _type(drive.freq, "20")                                  # the page answers while the first reading still stands
    held.set()
    seen = []
    _turn_until(lambda: seen.append(page.ranges["freq"].lo.text()) or seen[-1] == "2")
    assert "5" not in seen, "a reading that was overtaken was shown"
    assert threading.main_thread() not in where


# ── what is wrong ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_each_refusal_stands_under_its_own_row_and_before_the_save(page):
    """What is wrong is said once under the row it is about, whose field is outlined, and in the same words before the
    save; no other row says anything. Mended, it is gone from both."""
    drive = _usual(page)
    page.recorded.add_button.click()
    second = page.variables[1]
    second.scale.setCurrentIndex(0)
    page.read_now()
    assert not _said(page, "err"), _said(page, "err")
    cases = ((page.name_row, page.name_edit, "a b", "no space"), (page.name_row, page.name_edit, "bench", "checks"),
             (page.name_row, page.name_edit, "development", "already"), (page.interval_row, page.interval_edit, "0", "above 0"),
             (second, second.name, "x", "above already"), (second, second.expr, "nothere", "does not have"),
             (second, second.noise, "-1", "0 or more"), (second.share, second.share.share, "2", "1 at the most"),
             (page.spontaneous, page.spontaneous.length, "0.1", "513 frames"), (drive, drive.freq, "900", "half their rate"),
             (drive, drive.amp, "0", "above 0"), (drive, drive.count, "0", "1 or more"),
             (page.ranges["length"], page.ranges["length"].lo, "0.1", "513 frames"),
             (page.ranges["freq"], page.ranges["freq"].lo, "50", "outside this range"),
             (page.ranges["repeats"], page.ranges["repeats"].hi, "1", "outside this range"),
             (page.ranges["components"], page.ranges["components"].lo, "2", "outside this range"))
    rows = {row for row, _field in page._places().values()}
    for row, field, text, words in cases:
        was = field.text()
        _type(field, text)
        page.read_now()
        assert words in row.line.words and field.property("state") == "error", (field.accessibleName(), row.line.words)
        assert row.line.words in _said(page, "err"), field.accessibleName()
        assert [one for one in rows if one is not row and one.line.says()] == [], field.accessibleName()
        _type(field, was)
        page.read_now()
        assert not _said(page, "err") and not row.line.says() and field.property("state") != "error", field.accessibleName()


def test_a_count_typed_far_too_large_stops_the_save_and_nothing_else(page):
    """On the experiment every new model is given, whose ranges of the counts are typed ones: a count of a thousand million
    is an error under its row, shown and refused as fast as any other, and nothing is written."""
    _file("wide").write_text(experiments.experiment_text(replace(
        _held("development"), family=replace(_held("development").family, spontaneous=(0, 9), recordings=(1, 33),
                                             repeats=(1, 7)))), encoding="utf-8")
    page.load(HAIR, "wide")
    before = _file("wide").read_bytes()
    for row, field in ((page.spontaneous, page.spontaneous.count), (page.drives[0], page.drives[0].count)):
        was = field.text()
        _type(field, 10 ** 9)
        page.save_button.click()
        assert "1,000 recordings at the most" in row.line.words and not page._reading.drawn, field.accessibleName()
        _type(field, was)
    page.read_now()
    assert not _said(page, "err") and _file("wide").read_bytes() == before and page.told == []


def test_how_often_a_variable_is_recorded_is_said_in_words(page):
    """The line of what is rarely changed says how often each variable is recorded as a person says it: in every set, in half
    the sets, in so many of a hundred."""
    page.recorded.add_button.click()
    second = page.variables[1]
    for typed, said in (("1", "x and y"), ("0.5", ""), ("0.25", "25 % of the sets"), ("0.333", "33.3 % of the sets")):
        _type(second.share.share, typed)
        page.read_now()
        summary = page.fold.summary.text().replace("\u200b", "")
        name = second.name.text()
        want = {"1": f"Recorded: x in every set, {name} in every set.",
                "0.5": f"Recorded: x in every set, {name} in half the sets."}.get(typed, f"{name} in {said}.")
        assert want in summary, summary


def test_an_error_of_what_is_rarely_changed_opens_it(page):
    """The fold opens on a row in error, and cannot be shut while it stands."""
    _usual(page)
    assert not page.fold.is_open()
    assert "Tones at once: 1 to 2. Phase: any. Constant force: none. Recorded: x in every set." in page.fold.summary.text()
    page.ranges["components"].lo.setText("2")
    page.read_now()
    assert page.fold.is_open() and page.ranges["components"].line.says()
    page.fold.button.click()
    assert page.fold.is_open()


def test_what_is_only_blank_is_said_before_the_save_and_under_its_row_once_it_was_pressed(page):
    """A row just added is not outlined in red for what nobody has typed yet. A save says how many things stop it, puts the
    keyboard in the first, and then each row says its own."""
    page.usual.add_button.click()
    page.read_now()
    drive = page.drives[0]
    assert "no name yet" in _said(page, "err") and "Type the drive's frequency" in _said(page, "err")
    assert not page.name_row.line.says() and not drive.line.says()
    page.save_button.click()
    assert page.said.words == '3 things stop the save. See "Before you save".' and page.told == []
    assert "no name yet" in page.name_row.line.words and "frequency" in drive.line.words


def test_drives_of_two_units_are_refused_under_the_second(page, models):
    """One range holds every drive's amplitude, so two units cannot stand in it: said under the drive that brings the second
    one, in the words an import and step 1 use."""
    page.begin(two_drives_model(None))
    _usual(page)
    second = _usual(page)
    second.entry.setCurrentIndex(1)
    page.read_now()
    assert "F in N and G in" in second.line.words and "must share one unit" in second.line.words
    assert not page.drives[0].line.says() and page.ranges["amp"].unit.text() == ""
    page.save_button.click()
    assert page.told == []


def test_a_drive_given_as_a_speed_has_a_constant_speed(page, models):
    """The row of what is constant in a drive is called by the drive's own unit, on the page, to a screen reader and in the
    line of what is rarely changed."""
    page.begin(two_drives_model(None))
    drive = _usual(page)
    row = page.ranges["offset"]
    assert row.label.text() == "Constant force" and "Constant force: none." in page.fold.summary.text()
    drive.entry.setCurrentIndex(1)
    page.read_now()
    assert row.unit.text() == "m/s" and row.label.text() == "Constant speed"
    assert (row.lo.accessibleName(), row.hi.accessibleName()) == ("Lower end of constant speed",
                                                                  "Upper end of constant speed")
    assert "Constant speed: none." in page.fold.summary.text()


def test_attention_and_what_a_save_writes_are_said(page):
    """No noise typed, what the ranges mean and the file a save writes are said before it, and nothing of a file that will
    not be written."""
    _usual(page)
    assert "No noise of the instrument is typed for x" in _said(page, "warn")
    assert "reads any set inside these ranges" in _said(page, "info")
    assert "A save writes experiments/typedone.json." in _said(page, "fine")
    _type(page.variables[0].noise, "0.5")
    page.read_now()
    assert not _said(page, "warn")
    _type(page.name_edit, "bench")
    page.read_now()
    assert "A save writes" not in _said(page)


# ── the sets beside the ranges ───────────────────────────────────────────────────────────────────────────────────────
def test_three_sets_are_drawn_and_drawn_again(page):
    """Three sets from the training's own code stand beside the ranges, in words and as a bar a recording, and "Draw again"
    draws three others, which is nothing typed; the three sets of the checks stand under them."""
    page.load(HAIR, "development")
    drawn = page._reading.drawn
    assert [len(row.bars._bars) for row in page.drawn] == [len(one.recordings) for one in drawn]
    first = [row.words.text() for row in page.drawn]
    assert all(first) and not page.key.isHidden() and page.none_drawn.isHidden()
    page.again_button.click()
    assert [row.words.text() for row in page.drawn] != first and not page.unsaved()
    assert [(row.name.text(), row.words.text()) for row in page.checked] == [
        ("Two spontaneous recordings", "2 of 10 s"), ("Your usual set", "2 spontaneous, 2 at 31.64 Hz"),
        ("The largest set", "32 recordings, 12 drives")]
    _type(page.ranges["length"].hi, "")
    page.read_now()
    assert all(row.isHidden() for row in page.drawn) and not page.none_drawn.isHidden() and page.checked_box.isHidden()


def test_the_bars_of_a_set_are_of_one_measure_and_never_overrun(page):
    """Sets under one another are drawn to the measure of the largest: a recording twice as long is twice as wide, and
    thirty-two of them stand inside the row."""
    from core.gui.screens.experiment_rows import SetBars
    bars = SetBars()
    bars.resize(340, bars.height())
    bars.show_set(((1.0, False), (2.0, True)), (30.0, 8))
    one, two = bars.widths()
    assert two == pytest.approx(2 * one) and one > 3
    bars.show_set(((10.0, True), *((0.6, False),) * 31), (28.6, 32))
    assert sum(bars.widths()) + 31 * 4 <= 340 + 1e-6 and min(bars.widths()) > 0


# ── one that stays as it is ──────────────────────────────────────────────────────────────────────────────────────────
def test_a_used_experiment_opens_closed_and_its_copy_open(page, models, monkeypatch):
    """One that a posterior was trained for opens as it was saved, naming the training; "Save a copy…" alone opens every
    field, under another name, and the first stays as it was."""
    _trained()
    before = _file("development").read_bytes()
    page.load(HAIR, "development")
    assert "first_try" in page.used_line.sentence.plain_text() and not page.used_box.isHidden()
    fields = [part for part in page.left.findChildren(QLineEdit) if part.isVisibleTo(page)]
    assert fields and not any(part.isEnabled() for part in fields)
    assert not page.save_button.isEnabled() and not page.recorded.add_button.isEnabled()
    assert page.shown_box.isEnabled() and page.new_button.isEnabled() and page.again_button.isEnabled()
    assert page.first_focus() is page.copy_button and not _said(page, "info")
    page.name_edit.setText("sneaked")                        # typed nowhere, and no save is offered
    page.name_edit.setText("development")
    checks = []
    monkeypatch.setattr("core.gui.screens.experiment_screen.ask_text", lambda *said, check, **more: checks.append(check) or "mine")
    page.copy_button.click()
    assert "already" in checks[0]("development") and checks[0]("mine") is None
    assert page.name_edit.text() == "mine" and page.name_edit.isEnabled() and page.used_box.isHidden()
    _type(page.spontaneous.count, "3")
    page.read_now()
    assert "a copy of development. development stays as it is" in _said(page, "fine")
    page.save_button.click()
    assert page.told == [(HAIR, "mine")] and _file("development").read_bytes() == before
    assert sum(one.condition is None for one in _held("mine").recordings) == 3
    page.load(HAIR, "development")
    page.load(HAIR, "development-two")                       # one opened after a closed one is open
    assert page.used_box.isHidden() and page.save_button.isEnabled() and page.variables[1].name.isEnabled()


def test_a_copy_in_which_nothing_differs_yet_is_not_saved(page, monkeypatch):
    """The copy of an experiment a training was made for holds, until something is typed, what that one holds: a save would
    write a file that opens closed too. It is said before the save, which writes nothing, and gone with the first change."""
    _trained()
    page.load(HAIR, "development")
    before = _files(config.experiments_folder(HAIR))
    monkeypatch.setattr("core.gui.screens.experiment_screen.ask_text", lambda *_said, **_more: "mine")
    page.copy_button.click()
    assert "Nothing in this copy differs from development yet" in _said(page, "err") and page.save_button.isEnabled()
    assert not [row for row, _field in page._places().values() if row.line.says()], "it is about no one row"
    page.save_button.click()
    assert _files(config.experiments_folder(HAIR)) == before and page.told == [] and not page.is_closed()
    assert "One thing stops the save" in page.said.words
    _type(page.spontaneous.count, "3")
    page.read_now()
    assert not _said(page, "err")
    page.save_button.click()
    assert page.told == [(HAIR, "mine")] and not page.is_closed()


def test_a_copys_name_typed_through_the_originals_leaves_it_open(page, monkeypatch):
    """Every key of a name on its way to another one leaves the copy open and the keyboard where it is; the original's own
    name is an error under Name, and no save writes over it."""
    _trained()
    page.load(HAIR, "development")
    monkeypatch.setattr("core.gui.screens.experiment_screen.ask_text", lambda *_said, **_more: "mine")
    page.copy_button.click()
    _type(page.spontaneous.count, "3")
    for name in ("developmen", "development", "Development"):
        page.name_edit.setText(name)
        page.read_now()
        assert not page.is_closed() and page.name_edit.isEnabled() and page.used_box.isHidden(), name
        assert page.name_row.line.says() == (name.lower() == "development"), name
        assert page.unsaved(), name
    assert "already" in page.name_row.line.words
    before = _file("development").read_bytes()
    page.save_button.click()
    assert _file("development").read_bytes() == before and page.told == [] and not page.is_closed()
    page.name_edit.setText("development-b")
    page.save_button.click()
    assert page.told == [(HAIR, "development-b")] and _file("development").read_bytes() == before


def test_one_renamed_before_its_original_was_trained_on_is_a_copy_too(page):
    """An experiment nothing was made for is given another name, and a training of it ends: a save finds that, and from then
    on what is typed is a copy, open under any name."""
    page.load(HAIR, "development")
    page.name_edit.setText("a b")
    _trained()
    page.save_button.click()
    assert "no space" in page.name_row.line.words and "Nothing in this copy" in _said(page, "err") and not page.is_closed()
    page.name_edit.setText("development")
    page.read_now()
    assert not page.is_closed() and "already" in page.name_row.line.words


def test_an_experiment_of_a_checks_name_opens_closed_with_a_copy(page):
    page.load(HAIR, "bench")
    assert "checks a training on" in page.used_line.sentence.plain_text() and not page.copy_button.isHidden()


def test_an_experiment_of_another_kind_of_drive_opens_closed_and_says_which(page):
    """What no field shows is said, its sets in words, and no copy is offered: a copy would drop it."""
    held = _held("development")
    boxes = {"sin": held.family.boxes["sin"], "step": {"amp": experiments.Box(1e-13, 6e-12, "log"),
                                                      "onset": experiments.Box(0.1, 0.9, "linear")}}
    held = replace(held, name="steps", family=replace(held.family, kinds={"sin": 1.0, "step": 1.0}, boxes=boxes))
    _file("steps").write_text(experiments.experiment_text(held), encoding="utf-8")
    page.load(HAIR, "steps")
    said = page.used_line.sentence.plain_text()
    assert "holds steps" in said and "Its sets: " in said and page.copy_button.isHidden()
    assert "No noise" in _said(page, "warn") and "Type its" not in _said(page), "nothing can be typed there"
    assert not page.save_button.isEnabled() and len(page._reading.drawn) == 3


def test_an_experiment_trained_on_while_it_was_open_is_not_written_over(page):
    """A training that ended since the page was opened is found by the save, which closes the page and writes nothing."""
    page.load(HAIR, "development")
    before = _file("development").read_bytes()
    _type(page.spontaneous.count, "3")
    _trained()
    forget_asked()
    page.save_button.click()
    assert _file("development").read_bytes() == before and page.told == []
    assert "first_try" in page.used_line.sentence.plain_text()
    assert "first_try" in asked().sentence and asked().sentence.endswith("Save a copy to change it."), asked().sentence


# ── the save ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_save_is_refused_while_a_run_is_live(page, models):
    from tests._runs import running
    _usual(page)
    before = _files(models)
    forget_asked()
    with running():
        page.save_button.click()
        told = asked()
        assert (told.title, told.sentence) == ("A task is running", "Wait for the running task to finish before saving an "
                                                                    "experiment.")
        assert _files(models) == before and page.told == []
    page.save_button.click()
    assert page.told == [(HAIR, "typedone")] and page.said.words == "Saved typedone."


def test_a_save_is_held_to_the_model_as_it_is_now(page, models):
    """What the model's files say at the save is what counts: a variable that went from it since is refused under its row,
    and nothing brings back the folder of a model that was deleted."""
    model = two_drives_model("N")
    page.begin(model)
    page.recorded.add_button.click()
    page.variables[1].scale.setCurrentIndex(0)
    _usual(page)
    assert not _said(page, "err"), _said(page, "err")
    file = config.model_file(model)
    whole = file.read_text(encoding="utf-8")
    file.write_text(whole.replace('"y"', '"z"').replace("x - y + G", "x - z + G"), encoding="utf-8")
    page.save_button.click()
    assert page.told == [] and "does not have" in page.variables[1].line.words
    shutil.rmtree(config.model_folder(model))
    forget_asked()
    page.save_button.click()
    told = asked()
    assert (told.title, told.sentence) == ("Experiment not saved", f"The model {model} is not here any more: its file was "
                                                                   f"moved or deleted.")
    assert not config.model_folder(model).exists() and page.told == []


def test_a_unit_changed_while_an_experiment_is_typed_stops_the_save_and_is_shown(page, models):
    """The model's force is given in newtons while an amplitude is typed, and in piconewtons by the save: the save says so
    and writes nothing, the tables show the new units, and what was typed stands letter for letter, the half typed too. A
    second save writes the same numbers."""
    model = two_drives_model("N")
    page.begin(model)
    drive = _usual(page, amp="3.50e-12", name="one")
    page.usual.add_button.click()
    second = page.drives[1]
    second.entry.setCurrentIndex(1)
    _type(second.freq, "1.")
    page.recorded.add_button.click()
    page.variables[1].scale.setCurrentIndex(0)
    _type(page.variables[0].noise, "0.250")
    _type(page.variables[1].noise, "1e-")
    _type(page.variables[1].share.share, "0.70")
    _type(page.spontaneous.length, "10.0")
    _type(page.ranges["amp"].lo, "1.0e-13")
    _type(page.ranges["amp"].hi, "8e-12")
    page.ranges["entries"].ticks["G"].setChecked(False)

    def typed() -> list:
        fields = [field for row in (page.spontaneous, *page.variables, *page.drives, *(row.share for row in page.variables),
                                    *(page.ranges[key] for key in ("amp", "freq", "length"))) for field in row._fields()]
        return [field.text() for field in fields] + [row.scale.currentIndex() for row in page.variables] + [
            row.entry.currentIndex() for row in page.drives] + [page.ranges["entries"].held()]

    page.read_now()                                          # the ranges nobody typed follow the usual set
    before, stood = typed(), page.drives
    assert drive.unit.text() == "N" and page.variables[0].unit.text() == "nm" and page.ranges["amp"].unit.text() == "N"
    given_in(model, F="pN", G="pN", x_scale="um")
    files = _files(models)
    forget_asked()
    page.save_button.click()
    told = asked()
    assert told.title == "Experiment not saved" and told.sentence.startswith(
        f"The units of {model} have changed since this was typed: F from N to pN, G from N to pN and x_scale from nm to um."), \
        told.sentence
    assert _files(models) == files and page.told == [] and page.drives != stood
    assert typed() == before
    assert [row.unit.text() for row in page.drives] == ["pN", "pN"] and page.ranges["amp"].unit.text() == "pN"
    assert [row.unit.text() for row in page.variables] == ["um", "um"] and "um (x_scale)" == page.variables[0].scale.currentText()
    assert "standard deviation" in page.variables[1].line.words and page.unsaved() == "the experiment one"
    assert page.drives[1].is_typed() and page.recorded.stops()[0].isVisibleTo(page)

    _type(page.variables[1].noise, "0")
    _type(page.drives[1].amp, "2")
    page.ranges["entries"].ticks["G"].setChecked(True)
    forget_asked()
    page.save_button.click()
    _type(page.ranges["amp"].hi, "9")
    page.save_button.click()
    assert page.told == [(model, "one")] and all_asked() == [], _said(page, "err")
    made = _held("one", model)
    assert [one.components[0].settings["amp"] for one in made.conditions] == [3.5e-12, 2.0]
    assert made.channels[0].noise == 0.25 and made.family.keep == {"x": 1.0, "y": 0.7}


def test_a_drive_that_came_or_went_while_an_experiment_is_typed_is_shown_too(page, models):
    """A model that has another drive by the save, none of its units another, is shown as it is now without a word of units,
    and the save goes on."""
    model = two_drives_model("N")
    page.begin(model)
    _usual(page, name="one")
    file = config.model_file(model)
    doc = json.loads(file.read_text(encoding="utf-8"))
    doc["variables"][1]["drift"], doc["entry_points"], doc["rescale"] = "x - y", doc["entry_points"][:1], {
        key: held for key, held in doc["rescale"].items() if key != "g_scale"}
    file.write_text(json.dumps(doc), encoding="utf-8")
    forget_asked()
    page.save_button.click()
    assert page.told == [(model, "one")] and all_asked() == [], _said(page, "err")
    assert "entries" not in page.ranges and len(page.drives) == 1 and page.drives[0].entry.isHidden()


def _loses(model: str, *names) -> None:
    """The file of ``model`` on the disk as if its drives ``names`` were taken out of it."""
    file = config.model_file(model)
    doc = json.loads(file.read_text(encoding="utf-8"))
    gone = {entry["scale"]: entry["name"] for entry in doc["entry_points"] if entry["name"] in names}
    for one in doc["variables"]:
        for name in names:
            one["drift"] = one["drift"].replace(f" + {name}", "")
    doc["entry_points"] = [entry for entry in doc["entry_points"] if entry["name"] not in names]
    doc["rescale"] = {key: held for key, held in doc["rescale"].items() if key not in gone}
    file.write_text(json.dumps(doc), encoding="utf-8")


def _gone(name: str) -> str:
    return f"{name} (the model has no such drive)"


def test_a_drive_the_model_no_longer_has_can_be_taken_out_of_the_ranges(page, models, monkeypatch):
    """A saved experiment of two drives, one of which its model has lost: once the row of that drive is taken out of the
    usual set, the drive stands ticked among those a set may have, told as one the model has not, with the error under it;
    unticked, the experiment saves with the other drive alone."""
    model = two_drives_model("N")
    page.begin(model)
    _usual(page, name="both")
    _usual(page, name="both").entry.setCurrentIndex(1)
    page.read_now()
    page.save_button.click()
    assert page.told == [(model, "both")], _said(page, "err")
    _loses(model, "G")
    page.load(model, "both")
    ticks = page.ranges["entries"].ticks
    assert {name: (tick.text(), tick.isChecked()) for name, tick in ticks.items()} == {
        "F": ("F", True), "G": (_gone("G"), True)}
    choose(monkeypatch, other=True)
    page.drives[1].remove.click()
    page.read_now()
    entries = page.ranges["entries"]
    assert len(page.drives) == 1 and entries.line.words == f"{model} has no drive G." and entries.isVisibleTo(page)
    ticks["G"].setChecked(False)
    page.read_now()
    assert page.ranges["entries"].line.words == "" and not _said(page, "err")
    assert page.ranges["entries"].ticks["G"].isVisibleTo(page), "a control went from under the hand"
    page.save_button.click()
    assert page.told[1:] == [(model, "both")] and _held("both", model).family.entry_points == ("F",)
    assert "entries" not in page.ranges


def test_a_drive_ticked_before_the_model_lost_it_can_be_unticked(page, models):
    """A drive a person ticked while an experiment was typed, which the model has no longer when it is saved: it stands
    ticked, and the save goes on once it is not."""
    model = two_drives_model("N")
    page.begin(model)
    _usual(page, name="one")
    page.read_now()
    page.ranges["entries"].ticks["G"].setChecked(True)
    _loses(model, "G")
    page.save_button.click()
    assert page.told == [] and page.ranges["entries"].line.words == f"{model} has no drive G."
    tick = page.ranges["entries"].ticks["G"]
    assert (tick.text(), tick.isChecked(), tick.isVisibleTo(page)) == (_gone("G"), True, True)
    tick.setChecked(False)
    page.save_button.click()
    assert page.told == [(model, "one")], _said(page, "err")
    assert _held("one", model).family.entry_points == ("F",)


def test_an_experiment_of_a_model_that_lost_its_only_drive_is_saved_without_one(page, models):
    """Where the model has no drive any more and only the ranges have one, no drive drawn is the way on, and it is said."""
    model = two_drives_model("N")
    page.begin(model)
    _usual(page, name="driven")
    page.save_button.click()
    held = _held("driven", model)
    alone = replace(held, name="alone", conditions=(), recordings=held.recordings[:2])
    _file("alone", model).write_text(experiments.experiment_text(alone), encoding="utf-8")
    _loses(model, "F", "G")
    page.load(model, "alone")
    row = page.ranges["entries"]
    assert row.line.words == f"{model} has no drive F." and row.ticks["F"].text() == _gone("F")
    row.ticks["F"].setChecked(False)
    page.read_now()
    assert row.line.words == f"{model} has no drive any more: type 0 to 0 under Different drives."
    _type(page.ranges["conditions"].lo, "0")
    _type(page.ranges["conditions"].hi, "0")
    page.save_button.click()
    assert page.told[1:] == [(model, "alone")], _said(page, "err")
    assert _held("alone", model).family.driven == ()


def test_a_file_prism_did_not_write_is_not_written_over(page):
    """One a person laid out by hand is said to be theirs under the name; nothing is written, and another name saves."""
    text = _file("development").read_text(encoding="utf-8")
    _file("byhand").write_text("\n" + text, encoding="utf-8")
    page.load(HAIR, "byhand")
    _type(page.spontaneous.count, "3")
    page.save_button.click()
    assert "a person" in page.name_row.line.words and page.told == []
    assert _file("byhand").read_text(encoding="utf-8") == "\n" + text
    _type(page.name_edit, "mine")
    page.save_button.click()
    assert page.told == [(HAIR, "mine")]


def test_a_save_goes_on_with_what_it_saved(page):
    """After a save the page holds the file it wrote, with nothing unsaved and the sets it showed: a second save changes
    it."""
    _usual(page)
    page.again_button.click()
    drawn = [row.words.text() for row in page.drawn]
    page.save_button.click()
    assert not page.unsaved() and page.shown_box.currentText() == "typedone"
    assert [row.words.text() for row in page.drawn] == drawn
    _type(page.spontaneous.count, "4")
    page.save_button.click()
    assert page.told == [(HAIR, "typedone")] * 2
    assert sum(one.condition is None for one in _held("typedone").recordings) == 4


# ── from one to another ──────────────────────────────────────────────────────────────────────────────────────────────
def test_what_is_typed_is_asked_about_before_another_is_shown(page, monkeypatch):
    """The page's own list and its "New experiment" ask first where something was typed; the safe answer keeps it."""
    page.load(HAIR, "development")
    page.new_button.click()
    assert page.name_edit.text() == "" and page.shown_box.currentIndex() == -1 and all_asked() == []
    page.load(HAIR, "development")
    _type(page.spontaneous.count, "5")
    at = page.shown_box.findText("development-two")
    page.shown_box.setCurrentIndex(at)
    page.shown_box.activated.emit(at)
    told = asked()
    assert told.title == "Not saved yet" and "the experiment development" in told.sentence
    assert page.shown_box.currentText() == "development" and page.spontaneous.count.text() == "5"
    choose(monkeypatch, other=True)
    page.shown_box.setCurrentIndex(at)
    page.shown_box.activated.emit(at)
    assert page.name_edit.text() == "development-two" and len(page.variables) == 2


def test_a_new_one_of_a_model_that_is_gone_is_said_and_the_page_stays(page, models, monkeypatch):
    """The model of the experiment on the page is deleted while it is open: "New experiment" says at the foot that the model is
    not there any more, and what was typed stands."""
    model = two_drives_model("pN")
    page.begin(model)
    _type(page.name_edit, "typed")
    shutil.rmtree(config.model_folder(model))
    choose(monkeypatch, other=True)
    page.new_button.click()
    assert f"The model {model} is not here any more" in page.said.words, page.said.words
    assert page.name_edit.text() == "typed" and page.draft.model == model


def test_an_experiment_of_a_model_that_is_gone_says_so_before_the_save(page, models):
    """What is typed for a model that is deleted meanwhile cannot be saved: "Before you save" says so, and how it can be, in
    the place of what a save writes, and what is typed stays. With the model back it can be saved."""
    model = two_drives_model("N")
    page.begin(model)
    _usual(page)
    assert "A save writes experiments/typedone.json." in _said(page, "fine")
    folder, kept = config.model_folder(model), models.parent / "kept"
    shutil.move(str(folder), str(kept))
    page.read_now()
    said = (f"The model {model} is no longer in PRISM, so nothing can be saved: import it again, under Your own models. What is "
            f"typed here stays.")
    assert said in _said(page, "err") and "A save writes" not in _said(page), _said(page)
    assert page.name_edit.text() == "typedone"
    shutil.move(str(kept), str(folder))
    page.read_now()
    assert not _said(page, "err") and "A save writes experiments/typedone.json." in _said(page, "fine")


def test_one_that_cannot_be_opened_is_said_and_the_page_stays(page):
    _file("broken").write_text("{", encoding="utf-8")
    page.load(HAIR, "development")
    at = page.shown_box.findText("broken")
    page.shown_box.setCurrentIndex(at)
    page.shown_box.activated.emit(at)
    assert "The experiment broken cannot be opened." in page.said.words
    assert page.shown_box.currentText() == "development" == page.name_edit.text()


# ── the ways in and back ─────────────────────────────────────────────────────────────────────────────────────────────
def _button(widget, words) -> QPushButton:
    """The button in sight in ``widget`` that says ``words``."""
    found, = [one for one in widget.findChildren(QPushButton) if one.text() == words and not one.isHidden()]
    return found


def _row_of(models_part, name):
    return next(row for row in models_part._model_rows if getattr(row, "name", None) is not None and row.name.text() == name)


def test_a_models_row_opens_its_experiments_and_the_way_back_the_list(models):
    """"Experiments" on a model's row opens the one a person most likely wants, and a new one where there is none."""
    small_typed_model(models, "SPRINGTEST2")
    registry.load_user_models()
    window = build_window()
    try:
        window.go_to("models")
        part = window.part("models")
        _button(_row_of(part, HAIR), "Experiments").click()
        page = part.experiment
        assert window.current_place() == ("models", "experiment") and page.name_edit.text() == "development"
        assert page.back_button.text() == "Back to your models"
        page.back_button.click()
        assert window.current_place() == ("models", "list")
        _button(_row_of(part, "SPRINGTEST2"), "Experiments").click()
        assert page.draft.model == "SPRINGTEST2" and page.name_edit.text() == "" and page.draft.original is None
        assert page.usual.add_button.isHidden(), "a model with no drive offers none"
        _type(page.name_edit, "half")
        page.back_button.click()
        _button(_row_of(part, HAIR), "Experiments").click()
        assert asked().title == "Not saved yet" and window.current_place() == ("models", "experiment")
        assert page.name_edit.text() == "half"
    finally:
        window.hide()


def test_step_1_opens_the_experiment_shown_and_takes_the_saved_one(models):
    """Open shows the experiment of step 1's list, New… a new one; the way back says where it leads and returns there, with
    the experiment that was saved chosen and nothing applied."""
    window = build_window()
    try:
        window.go_to("inference", "model")
        step = window.part("inference").config_panel
        assert step.experiment_choice.currentText() == "development"
        assert (step.open_experiment_button.text(), step.new_experiment_button.text()) == ("Open", "New…")
        step.open_experiment_button.click()
        page = window.part("models").experiment
        assert window.current_place() == ("models", "experiment") and page.name_edit.text() == "development"
        assert page.back_button.text() == "Back to the model and options"
        page.back_button.click()
        assert window.current_place() == ("inference", "model") and step.experiment_choice.currentText() == "development"
        step.new_experiment_button.click()
        assert page.name_edit.text() == "" and page.draft.model == HAIR
        _usual(page, name="fresh")
        page.save_button.click()
        page.back_button.click()
        assert window.current_place() == ("inference", "model") and step.experiment_choice.currentText() == "fresh"
        assert step._draft() is None and not step.problems()
        window.go_to("models")
        _button(_row_of(window.part("models"), HAIR), "Experiments").click()
        assert page.back_button.text() == "Back to your models", "the way back is the one of the last way in"
    finally:
        window.hide()


def test_step_1_lists_a_model_with_no_experiment_and_offers_to_make_one(models):
    """Every typed model is listed. One with no experiment that can be used says so, greys the main button and offers one,
    and once it is saved the model can be applied."""
    small_typed_model(models, "SPRINGTEST2")
    registry.load_user_models()
    assert dict(set_models.typed_models())["SPRINGTEST2"] and set_models.trainable_models() == (HAIR,)
    window = build_window()
    try:
        window.go_to("inference", "model")
        step = window.part("inference").config_panel
        listed = [step.model_combo.itemData(at) for at in range(step.model_combo.count())]
        assert listed == [HAIR, "SPRINGTEST2"]
        step.model_combo.setCurrentText("SPRINGTEST2")
        row = step.form.rows["experiment"]
        assert row.is_shown() and "SPRINGTEST2 has no experiment yet" in row.line.words
        assert step.new_experiment_button.text() == "New experiment" and step.open_experiment_button.isHidden()
        assert not step.foot.main_button.isEnabled() and "experiment" in step.foot.reason.text()
        assert "no experiment" in step.cannot_take("SPRINGTEST2")
        step.new_experiment_button.click()
        page = window.part("models").experiment
        assert page.draft.model == "SPRINGTEST2"
        _type(page.name_edit, "first")
        page.save_button.click()
        assert page.said.words == "Saved first."
        page.back_button.click()
        assert step.model_combo.currentText() == "SPRINGTEST2" and step.experiment_choice.currentText() == "first"
        assert not step.problems() and step.foot.main_button.isEnabled(), step.foot.reason.text()
        assert step.open_experiment_button.isVisibleTo(window) and step.new_experiment_button.text() == "New…"
    finally:
        window.hide()


def test_a_model_with_no_experiment_is_not_put_back_at_a_launch(models):
    """The model applied last is put back only while a training can be made of it: one whose experiments went since is
    listed, and step 1 opens on the first."""
    from core.gui import settings
    from core.gui.remembered import SETS_MODEL_KEY
    small_typed_model(models, "SPRINGTEST2")
    registry.load_user_models()
    settings.settings().setValue(SETS_MODEL_KEY, "SPRINGTEST2")
    window = build_window()
    try:
        window.go_to("inference", "model")
        step = window.part("inference").config_panel
        assert step.model_combo.findData("SPRINGTEST2") >= 0 and step.model_combo.currentText() == HAIR
        assert not step.form.rows["model"].kept
    finally:
        window.hide()


def test_step_1_opens_one_it_cannot_use_and_says_why_one_cannot_be_opened(models):
    """An experiment of drives of two units is refused by step 1 and opens in the page, where it can be mended; a file that
    does not read is told, and step 1 stays."""
    model = two_drives_model(None)
    folder = config.experiments_folder(model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "broken.json").write_text("{", encoding="utf-8")
    window = build_window()
    try:
        window.go_to("inference", "model")
        step = window.part("inference").config_panel
        step.model_combo.setCurrentText(model)
        assert step.experiment_choice.currentText() == "broken" and step.form.rows["experiment"].line.kind == "err"
        forget_asked()
        step.open_experiment_button.click()
        told = asked()
        assert told.sentence.startswith("The experiment broken cannot be opened. ") and "Errno" not in told.sentence
        assert window.current_place() == ("inference", "model")
        config.model_file(model).unlink()
        step.new_experiment_button.click()
        assert asked().sentence == f"The model {model} is not here any more: its file was moved or deleted."
        assert window.current_place() == ("inference", "model")
    finally:
        window.hide()


def test_step_1_says_the_fault_of_the_experiment_it_shows(models):
    """Of a model none of whose experiments can be used, the row of the experiment says why the one shown cannot, not the
    first by name, and the foot says so too."""
    model = two_drives_model(None)
    folder = config.experiments_folder(model)
    (folder / "default.json").unlink()                         # the one a model is saved with, which can be used
    (folder / "broken.json").write_text("{", encoding="utf-8")
    mixed = replace(experiments.default_experiment(model, "x"), name="mixed", family=_held("development").family)
    mixed = replace(mixed, family=replace(mixed.family, entry_points=("F", "G")))
    (folder / "mixed.json").write_text(experiments.experiment_text(mixed), encoding="utf-8")
    window = build_window()
    try:
        window.go_to("inference", "model")
        step = window.part("inference").config_panel
        step.model_combo.setCurrentText(model)
        for name, word in (("mixed", "must share one unit"), ("broken", "cannot be read"), ("mixed", "must share one unit")):
            step.experiment_choice.setCurrentIndex(step.experiment_choice.findData(name))
            step.read_facts()
            words = step.form.rows["experiment"].line.words
            assert words.startswith(f"No experiment of {model} can be used. The experiment {name} ") and word in words, words
            said = [fact.sentence for fact in step.facts_from_form() if fact.kind == "err"]
            assert said == [words]
            assert not step.foot.main_button.isEnabled()
    finally:
        window.hide()


def test_step_1_reads_each_experiment_once_as_it_lists_the_models(models, monkeypatch):
    """Which models can be trained and why the others cannot are one reading of their experiments."""
    window = build_window()
    try:
        window.go_to("inference", "model")
        step, read, real = window.part("inference").config_panel, [], experiments.read_experiment
        monkeypatch.setattr(experiments, "read_experiment", lambda path: (read.append(path), real(path))[1])
        step.list_models()
        assert read and len(read) == len(set(read)), read
    finally:
        window.hide()


def test_the_page_with_nothing_open_says_where_to_begin(models):
    window = build_window()
    try:
        window.go_to("models", "experiment")
        page = window.part("models").experiment
        assert not page.nothing_open.isHidden() and page.columns.isHidden() and not page.save_button.isEnabled()
        assert page.first_focus() is page.back_button
        page.back_button.click()
        assert window.current_place() == ("models", "list")
    finally:
        window.hide()


# ── the page as it stands ────────────────────────────────────────────────────────────────────────────────────────────
def _long_names(models) -> str:
    """A model of two variables and two drives whose names are far longer than their columns."""
    model = two_drives_model("N", name="TWODRIVES", first="a_drive_with_a_name_far_longer_than_its_column")
    return model


def _states(page, models):
    """The page in each of the states its sizes are held in, by name."""
    model = _long_names(models)
    page.begin(HAIR)
    yield "new"
    page.load(HAIR, "development-two")
    page.fold.set_open(True)
    yield "two variables"
    page.begin(model)
    page.recorded.add_button.click()
    for at in range(3):
        drive = _usual(page, freq="31.6401" if at else "31.64")
        drive.entry.setCurrentIndex(at % 2)
    page.fold.set_open(True)
    _type(page.ranges["freq"].lo, "50")
    page.save_button.click()
    yield "refused"
    _trained()
    page.load(HAIR, "development")
    yield "closed"


@pytest.mark.parametrize("factor, sizes", ((1.0, ((1300, 820), (900, 600))), (1.5, ((1950, 1230), (1350, 900)))))
def test_no_control_is_cut_at_the_least_size(models, factor, sizes):
    """At the window's opening size and at its least, at the ordinary text size and a larger one, in each of its states: the
    page scrolls down and never sideways, every control stands whole inside it, and no word of a button, of a list, of a
    title or of a unit is cut."""
    from tests._look_helpers import _the_look, text_size
    with text_size(factor), _the_look(False):
        window = build_window()
        try:
            window.go_to("models", "experiment")
            page = window.part("models").experiment
            for state in _states(page, models):
                for size in sizes:
                    shown_off_screen(window, *size)
                    QApplication.processEvents()
                    view = page.scroller.viewport()
                    assert page.scroller.widget().width() <= view.width(), (state, size)
                    for part in page.findChildren(QWidget):
                        if not part.isVisibleTo(page):
                            continue
                        left = part.mapTo(page, QPoint(0, 0)).x()
                        if isinstance(part, (QPushButton, QLineEdit, QComboBox, QCheckBox, QLabel)):
                            assert left >= 0 and left + part.width() <= page.width(), (state, size, part.accessibleName())
                        if isinstance(part, QLabel) and not part.wordWrap() and part.text() and not part.text().startswith("<"):
                            assert part.width() >= part.minimumSizeHint().width(), (state, size, part.text())
                        elif isinstance(part, (QPushButton, QCheckBox)) and part.text():
                            assert part.width() >= part.minimumSizeHint().width(), (state, size, part.text())
                    for row in (page.spontaneous, *page.variables, *page.drives, *page.ranges.values()):
                        shown = [part for part in row.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
                                 if part.isVisibleTo(page) and part is not row.line]
                        for one in shown:
                            for other in shown:
                                assert one is other or not one.geometry().intersects(other.geometry()), (state, size)
        finally:
            window.hide()


def test_the_columns_of_fields_line_up(models):
    """The usual set's numbers stand under one another and under their titles, the spontaneous recordings' among them, and so
    do the ends of the ranges; the page has two columns at the opening size and one at the least."""
    window = build_window()
    try:
        window.go_to("models", "experiment")
        page = window.part("models").experiment
        page.begin(two_drives_model("N"))
        for _at in range(3):
            _usual(page)
        page.recorded.add_button.click()
        page.read_now()
        shown_off_screen(window, 1300, 820)

        def at(part):
            return part.mapTo(page, QPoint(0, 0)).x(), part.width()

        for part in ("count", "length"):
            assert len({at(getattr(row, part)) for row in (page.spontaneous, *page.drives)}) == 1, part
        for part in ("freq", "amp", "entry"):
            assert len({at(getattr(row, part)) for row in page.drives}) == 1, part
        for part in ("name", "expr", "scale", "noise"):
            assert len({at(getattr(row, part)) for row in page.variables}) == 1, part
        titles = {label.text(): at(label)[0] for label in page.left.findChildren(QLabel)}
        drive, variable = page.drives[0], page.variables[0]
        for words, field in (("Frequency", drive.freq), ("Amplitude", drive.amp), ("How many", drive.count),
                             ("Length of each", drive.length), ("Variable", variable.name), ("What it is", variable.expr),
                             ("Shown in", variable.scale), ("Noise of the instrument", variable.noise)):
            assert titles[words] == at(field)[0], words
        ranges = [row for key, row in page.ranges.items() if key != "entries" and not row.isHidden()]
        assert len({at(row.lo) for row in ranges}) == len({at(row.hi) for row in ranges}) == 1
        assert page.columns.stacked() is False
        shown_off_screen(window, 900, 600)
        assert page.columns.stacked() is True
    finally:
        window.hide()


def test_the_keyboard_runs_down_the_page_and_every_control_has_a_name(models):
    """The Tab key goes down the left column, then down the right, then to the buttons at the foot; no control is stopped at
    twice or passed over, and each has a name of its own that a screen reader can say."""
    window = build_window()
    try:
        window.go_to("models", "experiment")
        page = window.part("models").experiment
        page.begin(two_drives_model("N"))
        for _at in range(2):
            _usual(page)
        page.recorded.add_button.click()
        page.fold.set_open(True)
        page.read_now()
        shown_off_screen(window, 1300, 820)
        stops, at = [], page.shown_box
        while at is not page.save_button:
            stops.append(at)
            at = at.nextInFocusChain()
            while not (at.focusPolicy() & Qt.TabFocus and at.isVisibleTo(window) and at.isEnabled()):
                at = at.nextInFocusChain()
            assert at not in stops, f"the keyboard goes round without the save button, from {stops[-1].accessibleName()}"
        inside = [part for part in stops if part is not page.scroller and page.isAncestorOf(part)]
        assert len(inside) == len(stops) - 1, "the keyboard leaves the page on its way down it"
        every = {part for part in page.findChildren(QWidget) if isinstance(part, (QPushButton, QLineEdit, QComboBox, QCheckBox))
                 and part.focusPolicy() & Qt.TabFocus and part.isVisibleTo(page) and part.isEnabled()}
        assert every - {page.save_button} == set(inside), [part.accessibleName() for part in every ^ set(inside)]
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


def test_no_part_of_the_page_shows_as_a_window_of_its_own(page, models):
    """A part shown before it has its place would stand on the screen for a moment as a small window of its own."""
    from core.gui.screens.experiment_screen import ExperimentScreen

    class Windows(QObject):
        seen: list = []

        def eventFilter(self, part, event):
            if event.type() == QEvent.Show and part.isWidgetType() and part.isWindow():
                self.seen.append(type(part).__name__)
            return False

    heard = Windows()
    QApplication.instance().installEventFilter(heard)
    try:
        made = build_part(ExperimentScreen)
        made.load(HAIR, "development-two")
        made.begin(two_drives_model("N"))
        made.usual.add_button.click()
        made.recorded.add_button.click()
        made.fold.set_open(True)
    finally:
        QApplication.instance().removeEventFilter(heard)
    assert heard.seen == []


def test_the_page_speaks_of_no_key_of_the_file(page):
    """What a person reads names no part of the file and none of the program's words: a variable goes by its own name."""
    page.load(HAIR, "development-two")
    page.fold.set_open(True)
    words = " ".join([*(label.text() for label in page.findChildren(QLabel)), _said(page),
                      *(button.text() for button in page.findChildren(QPushButton))]).lower()
    for word in ("channel", "condition", "component", "entry point", "entry_point", "family", "conditioning", "seed", "x_hat"):
        assert not re.search(rf"\b{word}s?\b", words), word
