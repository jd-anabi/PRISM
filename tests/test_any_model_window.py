"""The window's steps, and the card test, on a typed model that is not the hair bundle: each page speaks of the model and
of the experiment in use, whichever they are.

WHAT THESE LOCK DOWN.
    * step 5's table of recordings gives a drive's amplitude in the unit that drive is given in, a length per time for one
      on the scale of every model; with two drives it says which one a recording was driven by, and a tone reaches the
      observation's experiment on that drive; with none it offers no drive;
    * a drive typed under one posterior, or remembered, is of that drive of that model, in that unit: with a posterior that
      reads another it asks which it is, and starts nothing until that is said;
    * a number no set of the training had, of a tone, of a recording or of how many of each there are, is said in the
      page's words, under its drive where it is of one;
    * each row of the table stands whole at the size the window opens at and at its least;
    * a table filled from a saved experiment leaves out a drive it cannot show, with its recordings, one at another phase
      among them, and says which and why;
    * the box of every recording's frame interval follows the posterior in use as soon as no row holds a file;
    * step 4 says what each design's set holds, one read from a file with no description among them, how long the sets are
      in all in the digits a person types, and what a narrowing is averaged over;
    * steps 1 and 2 say a frame that is a coarse step for the model, and step 2 that a drive's scale changes nothing only
      where the experiment draws no such drive; how long a prior takes to build is said from a build of the same model;
    * step 6 opens at no more directions than the model has parameters;
    * the card test runs on the model, its ranges and the experiment in use, at the pair and the usual set made from that
      experiment; for one of several variables it leaves out its narrowing round, and says so.

The models are typed here, small, and saved in a folder of each test's own with a store of its own.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from core import cli, config, experiments, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.experiments import Box, ComponentSpec, Condition, Fixed, Recording
from core.Helpers import model_store
from core.SBI import set_records
from tests._dialogs import asked, forget_asked
from tests._fixtures import (_prior_artifact, build_timing_record, build_window, install_config, install_draft, qt_app, recording_dispatch,
                             set_posterior_record, sets_draft, two_drives_model)
from tests._runs import turn_until

_UNITS = ("nm", "ms", "pN")


# ── the models, and what is in use of one ────────────────────────────────────────────────────────────────────────────
def _parameter(value: float, lo: float, hi: float) -> dict:
    return {"value": value, "lo": lo, "hi": hi, "box": "linear"}


def _scale(value: float, lo: float, hi: float, unit: str) -> dict:
    return {"value": value, "lo": lo, "hi": hi, "unit": unit}


def _saved(name: str, drives=(), *, time=(10.0, 5.0, 20.0)) -> str:
    """A model of one variable that decays, pushed by each of ``drives``, a drive's name with its unit and its scale, or
    with None for the scale of every model; saved in the folder of every model's and registered. Its name."""
    entries = [{"name": drive} if given is None else {"name": drive, "unit": given[0], "scale": given[1]}
               for drive, given in drives]
    scales = {given[1]: _scale(1.0, 0.5, 2.0, given[0]) for _drive, given in drives if given is not None}
    doc = {"schema_version": 5, "name": name,
           "variables": [{"name": "x", "drift": " + ".join(["-k*x", *(drive for drive, _given in drives)]), "D": "d",
                          "init": 1.0}],
           "params": {"k": _parameter(1.0, 0.5, 2.0), "d": _parameter(0.1, 0.01, 1.0)},
           "rescale": {"x_scale": _scale(10.0, 1.0, 100.0, "nm"), "t_scale": _scale(*time, "ms"), **scales},
           **({"entry_points": entries} if entries else {})}
    model_store.save_user_model(doc, units=_UNITS)
    registry.load_user_models()
    assert name in registry.user_model_names(), registry.load_errors
    return name


def _experiment(model: str, drives=(), *, first: str = "x", name: str = "bench-set", interval: float = 0.001):
    """An experiment of ``model``, saved: two spontaneous recordings of 10 s, one more at 30 Hz on each of ``drives``,
    and ranges that hold them, drawn on those drives."""
    made = experiments.default_experiment(model, first)
    sine = {"amp": Box(1e-9, 1e-6, "log"), "freq": Box(1.0, 200.0, "log"), "phase": Box(0.0, 6.0, "linear"),
            "offset": Fixed(0.0)}
    family = made.family if not drives else replace(
        made.family, conditions=(0, 4), repeats=(1, 3), components=(1, 2), recordings=(1, 16), kinds={"sin": 1.0},
        entry_points=tuple(drives), boxes={"sin": sine})
    conditions = tuple(Condition(f"on_{drive}", (ComponentSpec("sin", drive, {
        "amp": 1e-7, "freq": 30.0, "phase": 0.0, "offset": 0.0}),)) for drive in drives)
    made = replace(made, name=name, frame_interval=interval, family=family, conditions=conditions,
                   recordings=(Recording(None, 10.0), Recording(None, 10.0),
                               *(Recording(one.name, 10.0) for one in conditions)))
    folder = config.experiments_folder(model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(experiments.experiment_text(made), encoding="utf-8")
    return made


@pytest.fixture
def models(tmp_path, monkeypatch):
    """The folder of every model's, an empty one of the test's own, with a store of records of its own; the models a test
    registers are taken out again as it ends."""
    qt_app()
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    config.MODELS_PATH.mkdir()
    before = set(registry.user_model_names())
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        yield config.MODELS_PATH
    for name in set(registry.user_model_names()) - before:
        registry.unregister(name)


def _posterior(cfg, experiment, prior, name: str = ""):
    """A posterior trained for ``experiment``, as a load holds one: its record in the store, named after its model where no
    name is given, and no networks."""
    name = name or f"trained_{cfg.model.lower()}"
    made = set_posterior_record(default_store(), cfg, prior=prior, experiment=experiment, name=name)
    return SimpleNamespace(kind="posterior", id=made.id, name=name, manifest=default_store().get("posterior", made.id),
                           experiment=experiment, family=experiment.family, region=None)


def _in_use(model: str, experiment, *, posterior: bool = True):
    """The whole window with ``model`` and ``experiment`` held as step 1 holds them, the configuration of the model's own
    ranges, a prior made for it, and with ``posterior`` a posterior trained for the experiment: the window, its screen of
    steps, the configuration, the prior and the posterior."""
    window = build_window()
    window._on_user_models_changed()
    screen = window.part("inference")
    install_draft(screen, sets_draft(model, experiment.name))
    cfg = screen.session.draft.make_config(str(config.bounds_folder(model) / "default.json"), hw=config.cpu_device())
    install_config(screen, cfg)
    ident = _prior_artifact(default_store(), cfg, name=f"prior_{model.lower()}").id
    screen.session.inf_prior = set_records.load_training_prior(default_store(), cfg, ident)
    held = _posterior(cfg, experiment, ident) if posterior else None
    screen.session.posterior = held
    screen.refresh_gates()
    return SimpleNamespace(window=window, screen=screen, cfg=cfg, posterior=held, prior=ident)


def _step5(used):
    """Step 5 of what is in use, on recordings, read."""
    page = used.screen.infer_panel
    page.modes.set_value("recordings")
    page.read_facts()
    return page


def _recording(folder, name: str, frames: int = 2000) -> str:
    import numpy as np
    path = folder / f"{name}.npy"
    np.save(path, 3.0 + np.random.default_rng(len(name)).normal(0.0, 0.5, frames))
    return str(path)


def _read(page) -> None:
    """``page`` read, its table's files with it."""
    page.read_facts()
    turn_until(qt_app(), lambda: not page.groups.being_read() and page._frames_key is None, 10.0)


def _words(part) -> list:
    """Every word on ``part`` as a person meets it: what its labels, its buttons and its boxes say, the items of its
    lists, the hints of its fields, and what is shown over them; of what is on the page alone."""
    from PySide6.QtGui import QTextDocument
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QLineEdit, QPlainTextEdit, QTextEdit, QWidget

    def plain(text):
        held = QTextDocument()
        held.setHtml(text) if "<" in text else held.setPlainText(text)
        return held.toPlainText()

    said = []
    for one in (part, *part.findChildren(QWidget)):
        if not one.isVisibleTo(part):
            continue
        said += [one.toolTip(), one.accessibleName(), one.accessibleDescription()]
        if isinstance(one, (QLabel, QAbstractButton)):
            said.append(one.text())
        elif isinstance(one, QComboBox):
            said += [one.itemText(at) for at in range(one.count())] + [one.placeholderText()]
        elif isinstance(one, QLineEdit):
            said += [one.text(), one.placeholderText()]
        elif isinstance(one, (QTextEdit, QPlainTextEdit)):
            said += [one.toPlainText(), one.placeholderText()]
    return [plain(text).replace("\u200b", "") for text in said if text]


def _line(page, key: str) -> tuple:
    line = page.form.rows[key].line
    return line.kind, line.words


# ── step 5's drives ──────────────────────────────────────────────────────────────────────────────────────────────────
def _newtons(words) -> list:
    """Those of ``words`` that give something in newtons."""
    return [said for said in words if "newton" in said.lower() or said.split()[-1:] == ["N"] or " N " in f" {said} "]


def test_a_drive_on_the_scale_of_every_model_is_given_in_its_own_unit(models, monkeypatch):
    """A drive with no scale of its own is a length per time: the table asks for its amplitude in m/s, and nothing step 5
    says, with the table blank, half typed, and whole, is in newtons."""
    model = _saved("PUSHED", (("v", None),))
    used = _in_use(model, _experiment(model, ("v",)))
    page = _step5(used)
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()
    assert "m/s" in _words(drive), _words(drive)
    assert _newtons(_words(page)) == []
    drive.frequencies[0].setText("30")
    page.read_facts()
    assert _newtons(_words(page)) == []
    drive.amplitudes[0].setText("1e-7")
    page.groups.spontaneous.table.rows()[0].path.set_value(_recording(models, "alone"))
    drive.table.rows()[0].path.set_value(_recording(models, "driven"))
    page._names.other_name.setText("pushed_1")
    _read(page)
    assert _newtons(_words(page)) == []
    seen = recording_dispatch(monkeypatch)
    page.main_pressed()
    (_fn, args, _kwargs), = seen
    condition, = args[2].conditions
    assert [(one.entry_point, one.settings["amp"], one.settings["freq"]) for one in condition.components] == [
        ("v", 1e-7, 30.0)]


def test_the_first_experiment_prism_wrote_says_so_where_the_model_has_a_drive(models):
    """PRISM writes a model its first experiment, of spontaneous recordings alone. Under the list of step 1 it says that it
    did, naming the drives no recording of it has, while the file stands as it was written; of one a person changed, of any
    other, and of a model with no drive, which has nothing else to be recorded by, nothing is said."""
    from tests._fixtures import two_drives_model
    alone, driven, both = _saved("QUIET"), _saved("PUSHED", (("v", None),)), two_drives_model("N")
    window = build_window()
    window._on_user_models_changed()
    page = window.part("inference").config_panel
    for model, drives in ((alone, ""), (driven, "v"), (both, "F and G")):
        folder = config.experiments_folder(model)
        folder.mkdir(parents=True, exist_ok=True)
        first = experiments.default_experiment(model, registry.get(model).compiled.var_names[0])
        (folder / "default.json").write_text(experiments.experiment_text(first), encoding="utf-8")
        _experiment(model, tuple(drives.split(" and ")) if drives else ())
        said = (f"PRISM wrote it, for a start, and its recordings are all spontaneous: to train on recordings driven by {drives}, "
                f"type an experiment of your own.")
        page.model_combo.setCurrentText(model)
        page.choose_experiment(model, "default")
        assert (said in page.family_line.plain_text()) == bool(drives), page.family_line.plain_text()
        page.choose_experiment(model, "bench-set")
        assert "PRISM wrote it" not in page.family_line.plain_text()
        changed = replace(first, recordings=(Recording(None, 5.0),))
        (folder / "default.json").write_text(experiments.experiment_text(changed), encoding="utf-8")
        page.choose_experiment(model, "default")
        assert "PRISM wrote it" not in page.family_line.plain_text()


def test_a_model_with_no_drive_is_offered_none(models):
    """A posterior trained on spontaneous recordings alone reads no driven one, so the table has no "Add a drive", no
    word on a drive of two tones, and no stop of the Tab key for either; its spontaneous recordings are as before."""
    from core.gui.widgets import recording_groups
    model = _saved("QUIET")
    page = _step5(_in_use(model, _experiment(model)))
    words = _words(page)
    assert recording_groups.ADD_DRIVE_WORDS not in words and recording_groups.FOOT_TEXT not in words
    assert page.groups.add_drive_button not in page.groups.stops()
    assert recording_groups.SPONTANEOUS_WORDS in words and recording_groups.ADD_FILE_WORDS in words
    assert not page.form.rows["drive_phase"].is_shown(), "the phase of a drive no recording has"


def test_a_model_with_no_drive_fills_its_table_from_a_saved_experiment(models):
    """Each inference writes the experiment of its table, one of spontaneous recordings alone too: a saved one fills the
    rows and their interval again."""
    model = _saved("QUIET")
    experiment = _experiment(model)
    page = _step5(_in_use(model, experiment))
    assert page.fill_button.isVisibleTo(page) and page.bench_picker.combo.isVisibleTo(page)
    folder = config.bench_experiments_folder(model)
    folder.mkdir(parents=True)
    made = replace(experiment, name="earlier", recordings=(Recording(None, 2.0),) * 3)
    (folder / "earlier.json").write_text(experiments.experiment_text(made), encoding="utf-8")
    page.read_facts()
    page.bench_picker.restore_key("earlier.json")
    page.every.setText("")
    page.fill_button.click()
    assert [entry.interval for entry in page.groups.entries()] == [1.0] * 3 and _line(page, "bench")[1] == ""


def test_a_model_with_a_drive_its_posterior_never_drew_is_offered_none(models):
    """What the table offers is what the posterior in use was trained on: with one trained on spontaneous recordings alone
    a model's drive is not offered; with one of its other experiment, trained on that drive, it is."""
    model = _saved("PUSHED", (("v", None),))
    alone, driven = _experiment(model, name="alone"), _experiment(model, ("v",), name="driven")
    used = _in_use(model, alone)
    page = _step5(used)
    assert not page.groups.add_drive_button.isVisibleTo(page)
    used.screen.session.posterior = _posterior(used.cfg, driven, used.prior, name="second")
    used.screen.refresh_gates()
    assert page.groups.add_drive_button.isVisibleTo(page)


def test_a_drive_typed_before_the_posterior_that_has_none_stops_the_start(models):
    """A drive that stands in the table when a posterior trained on none comes into use is neither taken away, its files
    with it, nor handed to an inference: it is said, and how to go on."""
    model = _saved("PUSHED", (("v", None),))
    alone, driven = _experiment(model, name="alone"), _experiment(model, ("v",), name="driven")
    used = _in_use(model, driven)
    page = _step5(used)
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()
    drive.frequencies[0].setText("30")
    drive.amplitudes[0].setText("1e-7")
    used.screen.session.posterior = _posterior(used.cfg, alone, used.prior, name="second")
    used.screen.refresh_gates()
    page.read_facts()
    assert page.groups.drives() == [drive]
    assert drive.said() == ("The tone at 30 Hz: the posterior in use was trained on spontaneous recordings alone, and "
                            "reads no driven one. Remove this drive.")
    assert drive.said() in [fact.sentence for fact in page.facts_from_form() if fact.kind == "err"]


def test_with_two_drives_a_tone_reaches_the_drive_chosen(models, monkeypatch):
    """With two drives each drive of the table says which one it is, the second chosen for one of them, and the
    observation's experiment holds each tone on the drive chosen for it."""
    model = two_drives_model("N")
    experiment = _experiment(model, ("F", "G"))
    page = _step5(_in_use(model, experiment))
    groups = page.groups
    for _drive in range(2):
        groups.add_drive_button.click()
    first, second = groups.drives()
    for drive in (first, second):
        assert [drive.which.itemText(at) for at in range(drive.which.count())] == ["Driven by F", "Driven by G"]
        assert drive.which.isVisibleTo(page) and "N" in _words(drive)
        drive.frequencies[0].setText("30")
        drive.amplitudes[0].setText("1e-7")
        drive.table.rows()[0].path.set_value(_recording(models, f"file{groups.drives().index(drive)}"))
    second.which.setCurrentIndex(1)
    assert [entry.entry_point for entry in groups.entries()] == [None, "F", "G"]
    groups.spontaneous.table.rows()[0].path.set_value(_recording(models, "alone"))
    page._names.other_name.setText("both_1")
    _read(page)
    seen = recording_dispatch(monkeypatch)
    page.main_pressed()
    (_fn, args, _kwargs), = seen
    made, given = args[2], args[3]
    held = {one.name: [(tone.entry_point, tone.settings["freq"]) for tone in one.components] for one in made.conditions}
    assert [held.get(one.condition) for one in given] == [None, [("F", 30.0)], [("G", 30.0)]]
    first.amplitudes[0].setText("")
    second.frequencies[0].setText("")
    page.read_facts()
    assert first.said() == "The tone at 30 Hz on F: its amplitude is blank."
    assert second.said() == "Drive 2: its frequency is blank."


def test_with_one_drive_nothing_asks_which(models):
    """One drive is the one there is: no list of drives stands on the page or in the Tab key's order, nothing names it, and
    a recording under it is of that drive by its name."""
    model = _saved("PUSHED", (("v", None),))
    page = _step5(_in_use(model, _experiment(model, ("v",))))
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()
    assert not drive.which.isVisibleTo(page) and drive.which not in drive.stops()
    assert not [said for said in _words(page) if "Driven by" in said]
    assert [entry.entry_point for entry in page.groups.entries()] == [None, "v"]


def _one_drive(page, folder, *, frequency: str = "30", amplitude: str = "1e-7"):
    """The table of ``page`` with one file driven by a tone, everything in it typed but the spontaneous row, which goes."""
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()
    drive.frequencies[0].setText(frequency)
    drive.amplitudes[0].setText(amplitude)
    drive.table.rows()[0].path.set_value(_recording(folder, "driven"))
    page.groups.spontaneous.table.rows()[0].path.set_value(_recording(folder, "alone"))
    page._names.other_name.setText("observed_1")
    return drive


def _drives_handed(page, monkeypatch) -> list:
    """The drives an inference started now is handed, each its tones' drives; none where the press starts nothing."""
    seen = recording_dispatch(monkeypatch)
    page.main_pressed()
    return [[one.entry_point for one in condition.components] for _fn, args, _kwargs in seen
            for condition in args[2].conditions]


def test_a_drive_typed_under_one_posterior_is_not_the_next_ones(models, monkeypatch):
    """A drive typed while the posterior in use reads one drive of a model is of that drive. With a posterior of the
    model's other drive it asks which it is, and starts nothing until it is said; with the first in use again it is as it
    was."""
    model = two_drives_model("N")
    on_f, on_g = _experiment(model, ("F",), name="on_f"), _experiment(model, ("G",), name="on_g")
    used = _in_use(model, on_f)
    page = _step5(used)
    drive = _one_drive(page, models)
    first, second = used.posterior, _posterior(used.cfg, on_g, used.prior, name="second")
    asks = "The tone at 30 Hz: say which drive it is on."
    for held, said in ((first, ""), (second, asks), (first, ""), (second, asks)):
        used.screen.session.posterior = held
        used.screen.refresh_gates()
        _read(page)
        assert (drive.said(), drive.asks_which()) == (said, bool(said)), held.name
        assert drive.which.isVisibleTo(page) is bool(said), held.name
        assert _drives_handed(page, monkeypatch) == ([] if said else [["F"]]), held.name
    drive.which.setCurrentIndex(drive.which.findData("G"))
    page._names.other_name.setText("observed_2")                        # the first name's experiment is written, on F
    _read(page)
    assert drive.said() == "" and _drives_handed(page, monkeypatch) == [["G"]]


def test_a_drive_of_the_same_name_in_another_unit_or_of_another_model_is_another(models):
    """What makes a drive the one typed is its name, its model and the unit its amplitude was typed in: one of the same name
    that is another model's, or that is given in another unit now, asks which it is. Until that is said its amplitude
    stands beside the unit it was typed in."""
    from core.gui.widgets.recording_groups import RecordingGroups
    groups = RecordingGroups()
    groups.set_drives({"F": "N"}, model="ONE")
    groups.add_drive_button.click()
    drive, = groups.drives()
    drive.amplitudes[0].setText("1e-7")
    for drives, model, asks in (({"F": "N"}, "ONE", False), ({"F": "N"}, "OTHER", True), ({"F": "m/s"}, "ONE", True),
                                ({"v": "m/s"}, "OTHER", True), ({"F": "N"}, "one", False)):
        groups.set_drives(drives, model=model)
        assert drive.asks_which() is asks, (drives, model)
        words = _words(drive)
        assert "N" in words and "m/s" not in words, (drives, words)
    groups.set_drives({"v": "m/s"}, model="OTHER")
    drive.which.setCurrentIndex(0)
    assert not drive.asks_which() and "m/s" in _words(drive) and "N" not in _words(drive)
    assert groups.entries()[1].entry_point == "v"


def test_a_model_of_several_drives_says_which_though_its_posterior_reads_one(models):
    """Where the model has two drives, the page and the result say which one a recording was driven by, though the posterior
    in use reads one of them alone and nothing has to be chosen."""
    model = two_drives_model("N")
    used = _in_use(model, _experiment(model, ("G",)))
    page = _step5(used)
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()
    assert "Driven by G" in _words(drive) and not drive.which.isVisibleTo(page) and drive.which not in drive.stops()
    drive.frequencies[0].setText("30")
    page.read_facts()
    assert drive.said() == "The tone at 30 Hz on G: its amplitude is blank."
    used.screen.session.observation = SimpleNamespace(
        kind="observation", id="o1", name="obs_1", digest="ab" * 8,
        manifest=SimpleNamespace(body={"mode": "sets"}, created=None, parents={}),
        recordings=(SimpleNamespace(condition=Condition("tone_30", (_tone("G"),)), length=2.0),))
    page._say_the_result(SimpleNamespace(
        kind="inference", id="i1", name="", results={"recordings": [{"recording": 1, "outside": False, "past_range": []}]},
        manifest=SimpleNamespace(parents={"observation": "o1"}, created=None)), asked="")
    assert page.result.sentences()[0].sentence == "Recording 1 (driven at 30 Hz on G, 2 s): inside what the training saw."


def test_a_remembered_drive_is_of_the_model_it_was_remembered_with(models):
    """What the table is remembered by says which drive each was and of which model, one alone too. One remembered with no
    word of it, by an earlier PRISM, is the one drive of a model that has one, and asks where the model has two."""
    from core.gui.widgets.recording_groups import RecordingGroups
    groups = RecordingGroups()
    groups.set_drives({"F": "N"}, model="ONE")
    groups.add_drive_button.click()
    groups.drives()[0].frequencies[0].setText("30")
    held = groups.remembered()
    bare = {"drives": held["drives"], "files": held["files"]}
    for given, model, several, remembered, asks in (
            ({"F": "N"}, "ONE", False, held, False), ({"F": "N"}, "OTHER", False, held, True),
            ({"v": "m/s"}, "OTHER", False, held, True), ({"F": "N"}, "ONE", False, bare, False),
            ({"F": "N"}, "ONE", True, bare, True)):
        again = RecordingGroups()
        again.restore(remembered)
        again.set_drives(given, model=model, several=several)
        drive, = again.drives()
        assert drive.asks_which() is asks, (given, model, several)
        assert drive.tone_values() == ((30.0, None),)


def test_the_experiments_are_not_read_as_the_gates_are_refreshed(models, monkeypatch):
    """While step 1 holds no model the table speaks of the one it opens on, whose name takes a reading of the models'
    experiments: the page's own reading asks, and no refresh of the gates does."""
    from core.SBI import set_models
    pushed = _saved("PUSHED", (("v", None),))
    _experiment(pushed, ("v",))
    screen = build_window().part("inference")
    asked_for = []
    known = set_models.trainable_models
    monkeypatch.setattr(set_models, "trainable_models", lambda: asked_for.append(1) or known())
    for _time in range(3):
        screen.infer_panel.refresh_local_gates()
    assert asked_for == []
    screen.infer_panel.read_facts()
    assert len(asked_for) == 1


def _cut_or_covered(table) -> list:
    """The words and controls of ``table`` that are cut, stand over another or run past its edge."""
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit, QPushButton
    parts = [one for kind in (QComboBox, QLabel, QLineEdit, QPushButton) for one in table.findChildren(kind)
             if one.isVisibleTo(table) and not isinstance(one.parentWidget(), QComboBox)]
    places = [QRect(one.mapTo(table, QPoint(0, 0)), one.size()) for one in parts]
    found = []
    for at, (part, place) in enumerate(zip(parts, places)):
        words = part.text() if hasattr(part, "text") else part.currentText()
        if place.right() >= table.width():
            found.append(f"{words!r} past the edge")
        if isinstance(part, (QLabel, QPushButton)) and not getattr(part, "wordWrap", bool)() and (
                place.width() < part.sizeHint().width()):
            found.append(f"{words!r} is cut")
        found += [f"{words!r} over another" for other in places[at + 1:] if place.intersects(other)]
    return found


@pytest.mark.parametrize("size", [(1300, 820), (900, 600)])
def test_every_row_of_the_table_stands_whole(models, size):
    """At the size the window opens at and at its least, each file's row and each drive's lines stand whole beside one
    another, and the box of a file's path has room for its name."""
    from tests._look_helpers import _the_look
    from tests._window_helpers import shown_off_screen
    model = two_drives_model("N")
    used = _in_use(model, _experiment(model, ("F", "G")))
    page = _step5(used)
    page.groups.add_drive_button.click()
    page.groups.add_drive(2)
    with _the_look(False):
        used.window.go_to("inference", "infer")
        shown_off_screen(used.window, *size)
        for _turn in range(5):
            qt_app().processEvents()
        assert _cut_or_covered(page.groups) == []
        assert min(row.path.edit.width() for row, _group in page.groups.rows()) >= 160
        used.window.hide()


def test_which_drive_is_remembered_and_never_guessed(models):
    """What the table is remembered by says which drive each was, of two; one of a table remembered with no word of it, or
    of a drive the posterior in use never drew, asks which, and stops the start until it is said."""
    model = two_drives_model("N")
    page = _step5(_in_use(model, _experiment(model, ("F", "G"))))
    groups = page.groups
    groups.add_drive_button.click()
    groups.drives()[0].which.setCurrentIndex(1)
    groups.drives()[0].frequencies[0].setText("30")
    held = groups.remembered()
    groups.restore(held)
    drive, = groups.drives()
    assert drive.which.currentText() == "Driven by G"
    for old in ({"drives": held["drives"], "files": held["files"]}, {**held, "which": ["H"]}):
        groups.restore(old)
        drive, = groups.drives()
        assert drive.which.currentIndex() == -1
        drive.amplitudes[0].setText("1e-7")
        page.read_facts()
        assert drive.said() == "The tone at 30 Hz: say which drive it is on."
        assert drive.said() in [fact.sentence for fact in page.facts_from_form() if fact.kind == "err"]
        drive.which.setCurrentIndex(0)
        page.read_facts()
        assert "which" not in drive.said()


def test_the_table_before_any_posterior_speaks_of_the_model_step_1_holds(models):
    """Until a posterior is in use the table offers the drives the model held by step 1 has, in their units, and none for a
    model with none."""
    pushed, quiet = _saved("PUSHED", (("v", None),)), _saved("QUIET")
    page = _step5(_in_use(pushed, _experiment(pushed, ("v",)), posterior=False))
    page.groups.add_drive_button.click()
    assert "m/s" in _words(page.groups.drives()[0])
    other = _step5(_in_use(quiet, _experiment(quiet), posterior=False))
    assert not other.groups.add_drive_button.isVisibleTo(other)


def test_the_table_before_step_1_holds_a_model_speaks_of_the_one_it_opens_on(models, monkeypatch):
    """As its lists of files do. The two lists of a drive show the arrow every list has."""
    from core.gui.widgets.choice import Choice
    for name in registry.user_model_names():                   # those an earlier test left, which step 1 would list
        monkeypatch.delitem(registry._SPECS, name)
    pushed = _saved("PUSHED", (("v", None),))
    _experiment(pushed, ("v",))
    page = build_window().part("inference").infer_panel
    page.modes.set_value("recordings")
    page.read_facts()
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()
    assert "m/s" in _words(drive)
    assert isinstance(drive.which, Choice) and isinstance(drive.kind, Choice)


# ── a number no design of the training had ───────────────────────────────────────────────────────────────────────────
def _keys_of_a_file(words) -> list:
    """Those of ``words`` that speak in the keys of an experiment's file."""
    return [said for said in words if any(key in said for key in ("conditions[", "recordings[", "family", "boxes", ".amp",
                                                                  "components", "cannot be written"))]


def _stopped_by(page) -> list:
    """The sentences that stop ``page``, read with its files, none of them in a file's keys."""
    _read(page)
    said = [fact.sentence for fact in page.facts_from_form() if fact.kind == "err"]
    assert _keys_of_a_file([*said, *_words(page)]) == []
    return said


@pytest.mark.parametrize("frequency, amplitude, phase, said", [
    ("30", "2", "0", "its amplitude, 2 N, is outside 1e-09 to 1e-06 N, the range the posterior was trained on."),
    ("30", "-1e-7", "0", "its amplitude, -1e-07 N, is outside 1e-09 to 1e-06 N, the range the posterior was trained on."),
    ("3000", "1e-7", "0", "its frequency, 3000 Hz, is outside 1 to 200 Hz, the range the posterior was trained on."),
    ("30", "1e-7", "6.2", "its phase, 6.2 rad, is outside 0 to 6 rad, the range the posterior was trained on.")])
def test_a_tone_outside_the_training_is_said_under_its_drive(models, monkeypatch, frequency, amplitude, phase, said):
    """A tone no design of the training had is said under its drive, in the page's words, with the number, its unit and the
    range; and starts nothing."""
    model = two_drives_model("N")
    page = _step5(_in_use(model, _experiment(model, ("F", "G"))))
    drive = _one_drive(page, models, frequency=frequency, amplitude=amplitude)
    page.form.rows["drive_phase"].set_value(phase)
    stopped = _stopped_by(page)
    assert stopped == [f"The tone at {frequency} Hz on F: {said}"] and drive.said() == stopped[0]
    assert not page.foot.main_button.isEnabled() and _drives_handed(page, monkeypatch) == []


def test_a_tone_of_two_outside_the_training_is_said_in_the_drives_own_unit(models):
    """Of two tones the one outside is told by its number; and of a drive in m/s, in m/s."""
    model = _saved("PUSHED", (("v", None),))
    page = _step5(_in_use(model, _experiment(model, ("v",))))
    drive = _one_drive(page, models)
    drive.set_tones(2)
    drive.frequencies[1].setText("40")
    drive.amplitudes[1].setText("3e-3")
    assert _stopped_by(page) == ["The tones at 30 and 40 Hz: an amplitude, 0.003 m/s, is outside 1e-09 to 1e-06 m/s, the "
                                 "range the posterior was trained on."]


def _trained_on(experiment, **family):
    """``experiment`` as if its family were another in ``family``: what a posterior was trained on."""
    return replace(experiment, family=replace(experiment.family, **family))


@pytest.mark.parametrize("family, said", [
    ({"spontaneous": (2, 8)}, "The table holds 1 spontaneous recording, and each set the posterior was trained on holds 2 "
                              "to 8."),
    ({"spontaneous": (0, 0)}, "The table holds 1 spontaneous recording, and each set the posterior was trained on holds "
                              "none."),
    ({"conditions": (2, 4)}, "The table holds 1 drive, and each set the posterior was trained on holds 2 to 4 different "
                             "ones."),
    ({"repeats": (2, 3)}, "The tone at 30 Hz: it has 1 recording, and each drive the posterior was trained on has 2 to 3."),
    ({"recordings": (3, 16)}, "The table holds 2 recordings in all, and each set the posterior was trained on holds 3 to "
                              "16."),
    ({"components": (2, 2)}, "The tone at 30 Hz: it has 1 tone, and each drive the posterior was trained on has 2."),
    ({"length": Box(5.0, 60.0, "log")}, "Recording 1: its length, 2 s, is outside 5 to 60 s, the range the posterior was "
                                        "trained on. Only a longer recording will do."),
    ({"length": Fixed(4.0)}, "Recording 1: its length, 2 s, is not 4 s, the one the posterior was trained on. Only a longer "
                             "recording will do.")])
def test_a_set_outside_the_training_is_said_in_the_pages_words(models, monkeypatch, family, said):
    """The recordings of a table are counted and measured against the sets the training drew, and what is outside is said
    in the page's words: how many there are, spontaneous, of a drive and in all, how many drives there are, how many tones
    one has, and how long a recording is."""
    model = _saved("PUSHED", (("v", None),))
    used = _in_use(model, _experiment(model, ("v",)))
    used.posterior.experiment = _trained_on(used.posterior.experiment, **family)
    page = _step5(used)
    _one_drive(page, models)
    assert _stopped_by(page)[:1] == [said]
    assert _drives_handed(page, monkeypatch) == []


@pytest.mark.parametrize("interval, frames, length, most", [
    (0.001, 10001, "10.001", "10,000"), (0.002, 6000, "12", "5,000"), (1 / 2400, 24001, "10.00041667", "24,000")])
def test_a_recording_too_long_says_how_many_of_its_frames_to_keep(models, monkeypatch, interval, frames, length, most):
    """A recording a frame longer than the range the posterior was trained on, one saved with both its ends say, is refused
    with what to do: to cut its file to its first frames, as many as the range takes. The file so cut is taken."""
    model = _saved("PUSHED", (("v", None),))
    used = _in_use(model, _experiment(model, ("v",), interval=interval))
    used.posterior.experiment = _trained_on(used.posterior.experiment, length=Box(1.0, 10.0, "log"))
    page = _step5(used)
    row, = page.groups.spontaneous.table.rows()
    page._names.other_name.setText("cut")
    row.path.set_value(_recording(models, "whole", frames))
    said = (f"Recording 1: its length, {length} s, is outside 1 to 10 s, the range the posterior was trained on. Cut its file "
            f"to its first {most} frames, the most that range takes.")
    assert _stopped_by(page) == [said] and page.groups.reading(1) == ("err", f"Error. {said}")
    assert _drives_handed(page, monkeypatch) == []
    row.path.set_value(_recording(models, "short", int(most.replace(",", ""))))
    assert _stopped_by(page) == []


@pytest.mark.parametrize("length", [Box(0.23, 2.3, "log"), Fixed(2.3)])
def test_a_recording_exactly_as_long_as_the_usual_one_is_taken(models, monkeypatch, length):
    """A recording of 2,300 frames of 1 ms is as long as the longest the posterior was trained on, 2.3 s, and is taken,
    though its frames times their interval are a rounding more; so it is where that is the one length it was trained on.
    One frame more is refused, and the frames to keep are those 2,300."""
    model = _saved("PUSHED", (("v", None),))
    used = _in_use(model, _experiment(model, ("v",)))
    used.posterior.experiment = _trained_on(used.posterior.experiment, length=length)
    page = _step5(used)
    row, = page.groups.spontaneous.table.rows()
    page._names.other_name.setText("usual")
    row.path.set_value(_recording(models, "longer", 2_301))
    said, = _stopped_by(page)
    assert said.startswith("Recording 1: its length, 2.301 s, is "), said
    assert said.endswith("trained on. Cut its file to its first 2,300 frames, the most that range takes."), said
    assert _drives_handed(page, monkeypatch) == []
    row.path.set_value(_recording(models, "as_long", 2_300))
    assert _stopped_by(page) == []


def test_a_length_the_range_holds_no_whole_frames_of_says_nothing_of_a_cut():
    """A cut is spoken of only where one would do: at frames 3 s apart, no recording is as long as a range of 10 to 11 s, or
    of 10 s alone, asks for."""
    from core.gui.step_facts import length_outside
    family = SimpleNamespace(length=Box(10.0, 11.0, "log"))
    assert length_outside(1, 12.0, family, 3.0) == ("Recording 1: its length, 12 s, is outside 10 to 11 s, the range the "
                                                    "posterior was trained on.")
    assert length_outside(2, 9.0, family, 3.0).endswith("trained on. Only a longer recording will do.")
    assert length_outside(1, 12.0, SimpleNamespace(length=Fixed(10.0)), 3.0).endswith("the posterior was trained on.")
    assert length_outside(1, 12.0, SimpleNamespace(length=Fixed(10.0)), 2.0).endswith(
        "trained on. Cut its file to its first 5 frames, the most that range takes.")
    assert length_outside(1, 10.5, family, 3.0) == ""


def test_two_groups_of_one_drive_are_counted_as_one(models):
    """Two groups of the table that hold the same tones are one drive, as the experiment written of them has it: their
    recordings are counted together, and they are not two different drives."""
    model = _saved("PUSHED", (("v", None),))
    used = _in_use(model, _experiment(model, ("v",)))
    used.posterior.experiment = _trained_on(used.posterior.experiment, conditions=(0, 1), repeats=(1, 1))
    page = _step5(used)
    _one_drive(page, models)
    twin = page.groups.add_drive()
    twin.set_tone_values([(30.0, 1e-7)])
    twin.table.rows()[0].path.set_value(_recording(models, "driven_too"))
    assert _stopped_by(page) == ["The tone at 30 Hz: it has 2 recordings, and each drive the posterior was trained on has "
                                 "1."]


# ── the table filled from a saved experiment ─────────────────────────────────────────────────────────────────────────
def _tone(entry: str, freq: float = 30.0, *, kind: str = "sin", offset: float = 0.0) -> ComponentSpec:
    settings = {"sin": {"amp": 1e-7, "freq": freq, "phase": 0.0, "offset": offset}, "step": {"amp": 1e-7, "onset": 0.5}}
    return ComponentSpec(kind, entry, settings[kind])


def _bench(page, experiment, conditions: dict, name: str = "earlier") -> None:
    """A bench experiment saved beside the model's others: one spontaneous recording and two under each condition, and
    chosen on ``page``, which is asked to fill its table from it."""
    folder = config.bench_experiments_folder(experiment.model)
    folder.mkdir(parents=True, exist_ok=True)
    made = replace(experiment, name=name, conditions=tuple(Condition(one, parts) for one, parts in conditions.items()),
                   recordings=(Recording(None, 2.0), *(Recording(one, 2.0) for one in conditions for _at in range(2))),
                   family=replace(experiment.family, spontaneous=(0, 9), conditions=(0, 9), components=(1, 4),
                                  recordings=(1, 32), entry_points=("F", "G"),
                                  kinds={"sin": 1.0, "step": 1.0},
                                  boxes={**experiment.family.boxes,
                                         "sin": {**experiment.family.boxes["sin"], "offset": Box(0.0, 1e-6, "linear")},
                                         "step": {"amp": Box(1e-9, 1e-6, "log"), "onset": Box(0.1, 0.9, "linear")}}))
    (folder / f"{name}.json").write_text(experiments.experiment_text(made), encoding="utf-8")
    page.read_facts()
    page.bench_picker.restore_key(f"{name}.json")
    page.fill_button.click()


def test_a_fill_leaves_a_drive_the_table_cannot_show_and_says_which(models):
    """A saved experiment's drives of one tone or two on one drive fill the table; one of more tones, one that is no tone,
    one with a constant part and one of two drives at once are left out, their recordings with them, and each is named
    with why."""
    model = two_drives_model("N")
    experiment = _experiment(model, ("F", "G"))
    page = _step5(_in_use(model, experiment))
    _bench(page, experiment, {
        "kept": (_tone("G", 12.0),), "three": (_tone("F", 10.0), _tone("F", 20.0), _tone("F", 40.0)),
        "stepped": (_tone("F", kind="step"),), "pushed": (_tone("F", 50.0, offset=1e-8),),
        "across": (_tone("F", 5.0), _tone("G", 6.0)), "pair": (_tone("F", 7.0), _tone("F", 8.0))})
    kept, pair = page.groups.drives()
    assert (kept.which.currentText(), kept.tone_values()) == ("Driven by G", ((12.0, 1e-7),))
    assert (pair.which.currentText(), pair.tone_values()) == ("Driven by F", ((7.0, 1e-7), (8.0, 1e-7)))
    assert [entry.drive for entry in page.groups.entries()] == [0, 1, 1, 2, 2], "a recording under another's drive"
    kind, said = _line(page, "bench")
    assert kind == "warn"
    assert said == ("4 drives of earlier are left out, with their recordings: the drive at 10, 20 and 40 Hz on F has 3 tones, "
                    "and a drive here has one or two; a drive on F is not of tones alone; the drive at 50 Hz on F has a "
                    "constant part, which a drive here has not; the drive at 5 and 6 Hz is on F and G at once.")


def test_a_fill_takes_the_phase_of_the_drives_it_fills(models):
    """The table has one phase for every tone. It takes that of the first drive that fills it, whatever a drive left out
    was at; a drive at another phase, or of two tones at two, is left out and said."""
    model = two_drives_model("N")
    experiment = _experiment(model, ("F", "G"))
    page = _step5(_in_use(model, experiment))
    phase = page.form.rows["drive_phase"]

    def at(phase, freq=30.0):
        tone = _tone("F", freq)
        return replace(tone, settings={**tone.settings, "phase": phase})

    _bench(page, experiment, {"stepped": (_tone("F", kind="step"),), "one": (at(1.0),)}, name="beside")
    assert phase.value() == 1.0 and len(page.groups.drives()) == 1
    assert _line(page, "bench") == ("warn", "One drive of beside is left out, with its recordings: a drive on F is not of "
                                            "tones alone.")
    _bench(page, experiment, {"a": (at(2.0),), "b": (at(1.0, 31.0),), "c": (at(2.0, 32.0),),
                              "d": (at(2.0, 33.0), at(1.0, 34.0))}, name="two")
    assert phase.value() == 2.0 and [drive.tone_values()[0][0] for drive in page.groups.drives()] == [30.0, 32.0]
    assert _line(page, "bench") == ("warn", "2 drives of two are left out, with their recordings: the drive at 31 Hz on F "
                                            "is at another phase, and the table has one for every tone; the drive at 33 and "
                                            "34 Hz on F has tones at two phases, and the table has one for every tone.")
    _bench(page, experiment, {"stepped": (_tone("F", kind="step"),)}, name="none")
    assert phase.value() == 2.0, "a fill of no drive moved the phase"


def test_a_fill_that_leaves_nothing_out_says_nothing(models):
    """A saved experiment the table shows whole fills it and says nothing under its list, and what was said of the one
    before goes."""
    model = two_drives_model("N")
    experiment = _experiment(model, ("F", "G"))
    page = _step5(_in_use(model, experiment))
    _bench(page, experiment, {"stepped": (_tone("F", kind="step"),)})
    assert _line(page, "bench") == ("warn", "One drive of earlier is left out, with its recordings: a drive on F is not of "
                                            "tones alone.")
    _bench(page, experiment, {"kept": (_tone("G", 12.0),)}, name="whole")
    assert _line(page, "bench")[1] == ""


def test_a_fill_leaves_a_drive_the_posterior_never_drew(models):
    """A saved experiment that drives what the posterior in use was never trained on: its driven recordings are left out,
    and are not taken for ones of the drive the posterior knows."""
    model = two_drives_model("N")
    trained = _experiment(model, ("F",))
    page = _step5(_in_use(model, trained))
    _bench(page, trained, {"mine": (_tone("F", 12.0),), "other": (_tone("G", 13.0),)})
    drive, = page.groups.drives()
    assert drive.tone_values() == ((12.0, 1e-7),)
    assert _line(page, "bench") == ("warn", "One drive of earlier is left out, with its recordings: the drive at 13 Hz is "
                                            "on G, which the posterior in use was not trained on.")


def test_a_fill_with_no_posterior_leaves_out_a_drive_the_model_has_not(models):
    """With no posterior in use the drives of the table are the model's, and a drive of the saved experiment that is none of
    them is said to be none of the model's; nothing is said of a posterior there is not."""
    model = _saved("PUSHED", (("F", ("N", "f_scale")),))
    experiment = _experiment(model, ("F",))
    page = _step5(_in_use(model, experiment, posterior=False))
    _bench(page, experiment, {"mine": (_tone("F", 12.0),), "other": (_tone("G", 13.0),)})
    assert _line(page, "bench") == ("warn", "One drive of earlier is left out, with its recordings: the drive at 13 Hz is "
                                            "on G, which this model has not.")


def test_a_fill_writes_every_digit_of_its_numbers(models):
    """A tone at the very top of the range the posterior was trained on fills the table as itself, and not as the nearest of
    six digits, which may be a hair over the range: its frequency, its amplitude and its phase; so nothing is refused."""
    model = _saved("PUSHED", (("F", ("N", "f_scale")),))
    used = _in_use(model, _experiment(model, ("F",)))
    top = {"freq": 226.194671, "amp": 1.23456789e-7, "phase": 6.28318530718, "offset": 0.0}
    sine = {key: Box(value / 100, value, "log") for key, value in top.items() if key in ("freq", "amp")}
    trained = _trained_on(used.posterior.experiment, boxes={"sin": {**used.posterior.experiment.family.boxes["sin"], **sine,
                                                                   "phase": Box(0.0, top["phase"], "linear")}})
    used.posterior.experiment = trained
    page = _step5(used)
    _bench(page, trained, {"top": (ComponentSpec("sin", "F", top),)})
    drive, = page.groups.drives()
    assert drive.tone_values() == ((top["freq"], top["amp"]),)
    assert page.form.rows["drive_phase"].value() == top["phase"]
    page._names.other_name.setText("filled")
    for row, _group in page.groups.rows():
        row.path.set_value(_recording(models, "filled"))
    assert _stopped_by(page) == []


def test_an_amplitude_typed_in_one_unit_and_read_in_another_is_said(models):
    """Two drives of two units: an amplitude typed under the one in pN stands as the same number under the one in N. That is
    said under the drive until the amplitude is typed again; under two tones, until each is. An amplitude that is blank, or
    typed before anybody said which drive it is of, or one a fill wrote, says nothing."""
    model = _saved("PUSHED", (("F", ("pN", "f_scale")), ("G", ("N", "g_scale"))))
    experiment = _experiment(model, ("F",))
    page = _step5(_in_use(model, experiment, posterior=False))
    page.groups.add_drive_button.click()
    drive, = page.groups.drives()

    def told() -> str:
        page.read_facts()
        return drive.elsewhere.sentence.plain_text() if drive.elsewhere.isVisibleTo(page) else ""

    def on(name: str) -> None:
        drive.which.setCurrentIndex(drive.which.findData(name))

    said = "Attention. Typed in {}; {} is given in {}: the number stands as it was typed."
    on("F")
    on("G")
    assert told() == ""                                                  # nothing is typed yet
    on("F")
    drive.amplitudes[0].setText("2e-7")
    assert told() == ""
    on("G")
    assert told() == said.format("pN", "G", "N") and drive.unit() == "N"
    drive.amplitudes[0].setText("2e-19")
    assert told() == ""
    drive.set_tones(2)
    drive.amplitudes[1].setText("3e-19")
    on("F")
    assert told() == said.format("N", "F", "pN")
    drive.amplitudes[1].setText("3e-7")
    assert told() == said.format("N", "F", "pN")
    drive.amplitudes[0].setText("2e-7")
    assert told() == ""
    _bench(page, experiment, {"mine": (_tone("G", 12.0),)})
    drive, = page.groups.drives()
    assert told() == ""


@pytest.mark.parametrize("family, said", [
    ({"kinds": {"step": 1.0}, "boxes": {"step": {"amp": Box(1e-9, 1e-6, "log"), "onset": Box(0.1, 0.9, "linear")}}},
     "The tone at 30 Hz: the posterior in use was trained on drives of other kinds, and reads no tone. Remove this drive."),
    ({"boxes": {"sin": {"amp": Box(1e-9, 1e-6, "log"), "freq": Box(1.0, 200.0, "log"), "phase": Box(0.0, 6.0, "linear"),
                        "offset": Box(1e-9, 1e-6, "linear")}}},
     "The tone at 30 Hz: the posterior in use was trained on drives with a constant part, which a drive here has not. Remove "
     "this drive.")])
def test_a_posterior_trained_on_no_tone_or_on_a_constant_part_takes_no_drive(models, monkeypatch, family, said):
    """A drive of the table is of tones with no constant part. A posterior trained on drives of another kind alone reads none,
    and one trained on tones about a constant part reads none without it: each is said under the drive, and nothing starts."""
    model = _saved("PUSHED", (("F", ("N", "f_scale")),))
    used = _in_use(model, _experiment(model, ("F",)))
    used.posterior.experiment = _trained_on(used.posterior.experiment, **family)
    page = _step5(used)
    drive = _one_drive(page, models)
    assert _stopped_by(page)[:1] == [said] and drive.said() == said
    assert _drives_handed(page, monkeypatch) == []


# ── the frame interval, once no file is there ────────────────────────────────────────────────────────────────────────
def test_the_interval_follows_the_posterior_as_the_last_file_goes(models, monkeypatch):
    """With a file in the table another posterior moves no frame interval. Once the row of the last file is taken away the
    box takes the interval of the posterior in use at once, and not at an edit of a path."""
    from tests._fixtures import choose
    model = _saved("QUIET")
    slow = _experiment(model, name="slow", interval=0.004)
    used = _in_use(model, _experiment(model))
    page = _step5(used)
    assert page.every.text() == "1"
    row = page.groups.spontaneous.table.rows()[0]
    row.path.set_value(_recording(models, "alone"))
    used.screen.session.posterior = _posterior(used.cfg, slow, used.prior, name="second")
    used.screen.refresh_gates()
    assert page.every.text() == "1", "a recording's own interval moved with the posterior"
    row.path.edit.setText("")
    assert page.every.text() == "1", "an edit of a path moved the interval"
    row.path.set_value(_recording(models, "alone"))
    page.groups.add_file()
    choose(monkeypatch, words="Remove it")
    page.groups.spontaneous.table.remove(row)
    assert page.every.text() == "4"
    assert [entry.interval for entry in page.groups.entries()] == [4.0]


# ── steps 1 and 2 ────────────────────────────────────────────────────────────────────────────────────────────────────
def _warned(page) -> list:
    """What ``page``, read, says a person should know."""
    page.read_facts()
    return [fact.sentence for fact in page.facts_from_form() if fact.kind == "warn"]


def test_a_step_coarse_for_the_model_is_said_at_the_first_two_steps(models):
    """A frame of half the model's longest time scale is said at step 1, of the experiment shown, and at step 2, of the
    ranges chosen there and of a prior in use, blocking neither; a frame short for the model is said at neither."""
    model = _saved("QUIET")
    slow, fine = _experiment(model, name="slow", interval=0.01), _experiment(model, name="fine")
    used = _in_use(model, slow, posterior=False)
    first, second = used.screen.config_panel, used.screen.prior_panel
    coarse = ("One frame, 10 ms, is 0.5 of the model's longest time scale, 20 ms, and a simulation's longest step is one "
              "frame")
    first.model_combo.setCurrentText(model)
    first.experiment_choice.setCurrentIndex(first.experiment_choice.findData("slow"))
    assert [said.startswith(coarse) for said in _warned(first)] == [True]
    assert all(not fact.blocks for fact in first.facts_from_form() if fact.kind == "warn")
    first.experiment_choice.setCurrentIndex(first.experiment_choice.findData("fine"))
    assert _warned(first) == []
    for view in ("build", "saved"):
        second.show_view(view)
        second.bounds_picker.restore_key("default.json")
        assert sum(said.startswith(coarse) for said in _warned(second)) == 1, view
    install_draft(used.screen, sets_draft(model, fine.name))
    install_config(used.screen, used.screen.session.draft.make_config(
        str(config.bounds_folder(model) / "default.json"), hw=config.cpu_device()))
    assert not any("longest time scale" in said for said in _warned(second))


def test_step_3_says_what_the_experiments_frames_do_with_the_prior(models, monkeypatch):
    """A prior screened at frames 1 ms apart, and an experiment saved again at 2 ms: the training step says that the prior was
    screened at another interval, as step 2 says it, and blocks nothing. At 0.5 ms the model, whose time scale reaches 2 s, is
    too slow for its frames, for which a run is refused at once: that is an error, and the press starts nothing. At the frames
    the prior was screened at it says neither, and nor does the view that loads a posterior."""
    from core.SBI import frame_steps
    model = _saved("CREEPING", time=(1000.0, 500.0, 2000.0))
    used = _in_use(model, _experiment(model, name="mine"), posterior=False)
    page = used.screen.posterior_panel
    page.show_view("training")

    def told() -> dict:
        page._names.name.setText("trained")
        page.read_facts()
        return {kind: [fact.sentence for fact in page.facts_from_form() if fact.kind == kind and "frames" in fact.sentence]
                for kind in ("warn", "err")}

    assert told() == {"warn": [], "err": []}
    _experiment(model, name="mine", interval=0.002)
    other = frame_steps.other_interval(0.001, 0.002, "The prior in use")
    assert other and told() == {"warn": [other], "err": []} and page.foot.main_button.isEnabled()
    _experiment(model, name="mine", interval=0.0005)
    slow = frame_steps.too_slow(2.0, 0.0005)
    assert slow and told() == {"warn": [frame_steps.other_interval(0.001, 0.0005, "The prior in use")], "err": [slow]}
    seen = recording_dispatch(monkeypatch)
    assert not page.foot.main_button.isEnabled()
    page.foot.main_button.click()
    assert seen == []
    page.show_view("load")
    assert told() == {"warn": [], "err": []}


def test_the_rough_report_says_a_model_too_slow_for_its_experiments_frames(models, monkeypatch):
    """Step 1's rough report on ranges whose longest time scale is past what a run takes in a frame of the experiment says
    so, with the longest it could be, and no press of its button starts it."""
    from core.SBI import frame_steps
    model = _saved("CREEPING", time=(500.0, 300.0, 4000.0))
    _experiment(model)
    window = build_window()
    window._on_user_models_changed()
    page = window.part("inference").config_panel
    page.model_combo.setCurrentText(model)
    page.read_facts()
    page.rough_button.click()
    rough = page.rough_page
    files = rough.picker.combo
    files.setCurrentIndex(files.findData("default.json"))
    page.read_facts()
    said = frame_steps.too_slow(4.0, 0.001)
    assert "below 3 s, and it is 4 s" in said
    line = rough.form.rows["bounds"].line
    assert page.rough_open and (line.kind, line.words) == ("err", said)
    seen = recording_dispatch(monkeypatch)
    forget_asked()
    rough.run_button.click()
    assert seen == [] and asked().sentence == said


def test_a_drives_scale_is_said_to_change_nothing_only_where_no_recording_is_driven(models):
    """The ranges give each drive a scale. A posterior trained for an experiment that drives neither learns neither, one
    for an experiment of one learns that one, and one of both has nothing said."""
    model = two_drives_model("N")
    quiet, one, both = (_experiment(model, drives, name=name) for name, drives in (
        ("quiet", ()), ("one", ("F",)), ("both", ("F", "G"))))
    page = _in_use(model, both, posterior=False)
    second = page.screen.prior_panel
    second.show_view("build")
    second.bounds_picker.restore_key("default.json")
    ends = ("cannot change what is observed, so its estimate will be the prior's. Choose a bounds file that does not list "
            "it, or an experiment that draws {}.")
    told = {
        "quiet": ["This bounds file lists f_scale, but a posterior trained on it reads spontaneous recordings only, where "
                  "no drive acts: f_scale " + ends.format("drives"),
                  "This bounds file lists g_scale, but a posterior trained on it reads spontaneous recordings only, where "
                  "no drive acts: g_scale " + ends.format("drives")],
        "one": ["This bounds file lists g_scale, but a posterior trained on it reads no recording driven by G: g_scale "
                + ends.format("that drive")],
        "both": []}
    for experiment in (quiet, one, both):
        install_draft(page.screen, sets_draft(model, experiment.name))
        assert [said for said in _warned(second) if "_scale" in said] == told[experiment.name], experiment.name


def test_a_models_own_ranges_are_not_said_to_lack_a_forcing_section(models):
    """A model of one's own gives its drives in its own file, and no part of its ranges is of them: what step 2 says of the
    ranges chosen does not speak of one it lacks."""
    model = _saved("PUSHED", (("F", ("N", "f_scale")),))
    page = _in_use(model, _experiment(model, ("F",)), posterior=False).screen.prior_panel
    page.show_view("build")
    page.bounds_picker.restore_key("default.json")
    page.read_facts()
    _kind, words = _line(page, "bounds")
    assert "5 parameters: 2 of the model (k, d) and 3 scales (x_scale, t_scale, f_scale)." in " ".join(_words(page)), words
    assert not any("forcing" in said for said in _words(page))


def test_how_long_a_prior_takes_is_said_from_a_build_of_the_same_model(models):
    """The button and "Before you start" give a time from the newest build of the model applied. Where the last build was
    another model's, or says of none, its time is told as that, and none is promised for this one."""
    from datetime import datetime, timedelta, timezone
    from core.gui.run.controller import controller
    from tests._fixtures import write_history
    model = _saved("QUIET")
    page = _in_use(model, _experiment(model), posterior=False).screen.prior_panel
    page.show_view("build")

    def built(at: int, seconds: int, of) -> tuple:
        """A build of ``of`` finished; what the page says of the time, and its button."""
        start = datetime(2026, 10, 8, 12, at, tzinfo=timezone.utc)
        write_history(controller().folder(), id=f"20261008T12{at:02d}00-prior-build", word="Prior build", name="",
                      outcome="finished", started=start, ended=start + timedelta(seconds=seconds),
                      settings=None if of is None else {"model": of})
        page.read_facts()
        page.redraw()
        said, = (fact.sentence for fact in page.facts_from_form() if "last build" in fact.sentence)
        return said, page.main_words()

    assert built(1, 92, None) == ("The last build on this computer took 1 min 32 s, and does not say of which model, so the "
                                  "time is not known for this one.", "Build a new prior")
    assert built(2, 45, "OTHERONE") == ("The last build on this computer took 45 s, of the model OTHERONE, so the time is "
                                        "not known for this one.", "Build a new prior")
    words = "Build a new prior (about a minute and a half)"
    assert built(3, 92, model) == ("About a minute and a half: the last build on this computer took 1 min 32 s.", words)
    assert built(4, 45, "OTHERONE") == (
        "About a minute and a half: the last build of this model on this computer took 1 min 32 s.", words)


def test_a_build_says_of_which_model_it_is(models, monkeypatch):
    """The run of a prior's build is kept with the model it builds for."""
    model = _saved("QUIET")
    page = _in_use(model, _experiment(model), posterior=False).screen.prior_panel
    from core.SBI import set_prior
    assert page.run_spec(set_prior.build_set_prior, name="one").settings == {"model": model}


# ── what every page says of the model in use ─────────────────────────────────────────────────────────────────────────
def test_no_page_names_the_hair_bundle_for_another_model(models, monkeypatch):
    """Home before anything is made, each step's page with a model of another kind in use, and the pages the model and its
    experiment are typed on say nothing of the hair bundle, nor of its tone."""
    for name in registry.user_model_names():                   # those an earlier test left, which step 1 would list
        monkeypatch.delitem(registry._SPECS, name)
    window = build_window()
    pages = {"Home": window.part("home")}
    model = _saved("QUIET")
    used = _in_use(model, _experiment(model))
    screen, typed = used.screen, used.window.part("models")
    typed.builder.load_existing(model)
    typed.experiment.load(model, "bench-set")
    screen.config_panel.model_combo.setCurrentText(model)
    pages |= {"step 1": screen.config_panel, "step 2": screen.prior_panel, "step 3": screen.posterior_panel,
              "step 4": screen.validate_panel, "step 5": _step5(used), "step 6": screen.tsnpe_panel,
              "the page a model is typed on": typed.builder, "the page of its experiment": typed.experiment}
    for name, page in pages.items():
        if hasattr(page, "read_facts"):
            page.read_facts()
        said = _words(page)
        assert said, name
        for word in ("hair", "bundle", "31.64", "stereocilia"):
            assert not [text for text in said if word in text.lower()], (name, word)


def test_what_the_three_sets_record_is_said_where_no_time_is_known(models):
    """No time of the pass rule is known for a model it was not read on: "Before you start" says how many sets run, a set
    that is another's once, and what they record in all, so that a long one is no surprise."""
    model = _saved("QUIET")
    page = _in_use(model, _experiment(model)).screen.validate_panel
    page.read_facts()
    said, = (fact.sentence for fact in page.facts_from_form() if "three sets" in fact.sentence)
    assert said == ("Two of the three sets hold the same recordings, so two run, one after another: sets of 2 and 8 "
                    "recordings, 500 s recorded in all. How long that takes is not known.")
    pushed = _saved("PUSHED", (("F", ("N", "f_scale")),))
    page = _in_use(pushed, _experiment(pushed, ("F",))).screen.validate_panel
    page.read_facts()
    said, = (fact.sentence for fact in page.facts_from_form() if "three sets" in fact.sentence)
    assert said == ("The three sets run one after another: sets of 2, 3 and 16 recordings, 1,010 s recorded in all. "
                    "How long that takes is not known.")


def test_a_timing_made_before_the_experiment_changed_is_not_this_ones(models):
    """A timing is of the experiment as it was then. A person may change that experiment afterwards, for a timing holds none, and
    the row then says that the timing was made before, and shows none of its figures; one made since stands. A timing whose
    record tells no more of its experiment than the name stands by that, as it did."""
    from datetime import datetime
    from core.SBI import check_sets
    model = _saved("QUIET")
    first = _experiment(model, name="mine")
    used = _in_use(model, first, posterior=False)
    page = used.screen.validate_panel

    def row() -> tuple:
        page.read_facts()
        return page.informing["timing"].state.text(), page.informing["timing"].reading.plain_text()

    def timed(digest, seconds):
        build_timing_record(default_store(), used.cfg, prior=used.prior, experiment="mine", pass_s=seconds, minutes=100.0,
                            digest=digest)

    timed(check_sets.digest(first), 20.0)
    done, reading = row()
    assert done.startswith("Done") and reading == "One pass 20 s; the training would run about 1 hour 40 minutes."
    changed = _experiment(model, name="mine", interval=0.002)
    state, reading = row()
    assert state == "Not run yet" and reading.startswith(f"The one of {datetime.now().day} "), reading
    assert reading.endswith(" was made before the experiment changed, so it is not shown. Times one pass for the experiment "
                            "the Training step names, with its settings."), reading
    timed(check_sets.digest(changed), 31.0)
    assert row()[1].startswith("One pass 31 s;")
    _experiment(model, name="mine")
    assert row()[1].startswith("One pass 20 s;")                         # changed back: the first is this one's again
    _experiment(model, name="mine", interval=0.004)
    timed(None, 47.0)
    assert row()[1].startswith("One pass 47 s;")


def test_the_words_of_the_checks_time_follow_what_it_was_read_on():
    """A time is said for the hair bundle's own sets alone; one set for all three designs, and designs that passed, are
    said as such."""
    from core.gui import check_readings
    sets = ((2, 20.0), (4, 40.0), (32, 320.0))
    assert check_readings.timed("HAIRBUNDLEGATINGSPRING3D", sets)
    assert not check_readings.timed("QUIET", sets)
    assert not check_readings.timed("HAIRBUNDLEGATINGSPRING3D", ((2, 120.0), (4, 40.0), (32, 1920.0)))
    assert not check_readings.timed("HAIRBUNDLEGATINGSPRING3D", ())
    said = check_readings.all_three_text
    assert said(0, None, ((2, 20.0),)) == ("The three sets hold the same recordings, so one runs: 2 recordings, 20 s "
                                           "recorded in all. How long that takes is not known.")
    assert said(1, None, ((2, 120.0), (4, 40.0), (32, 1920.0))) == (
        "The three sets run one after another: sets of 2, 4 and 32 recordings, 2,080 s recorded in all; the one that "
        "passed is read again. How long that takes is not known.")
    assert said(0, None, ()) == "The three sets run one after another."


def test_the_seconds_recorded_in_all_are_said_in_the_digits_a_person_types():
    """At 2,400 frames a second a recording typed as half a second is 1,200 frames of an interval typed to six digits, a
    hair more than half a second: eleven of them are said to be 5.5 s, and a long time keeps its thousands apart."""
    from core.gui import check_readings
    half = 1200 * 0.416667e-3
    assert half != 0.5
    said = check_readings.all_three_text(0, None, ((2, 2 * half), (4, 4 * half), (5, 5 * half)))
    assert ": sets of 2, 4 and 5 recordings, 5.5 s recorded in all." in said, said
    for seconds, words in ((1_234_567.0, "1,234,567"), (999_999.6, "1,000,000"), (100_000.4, "100,000"), (99_999.5, "99,999.5")):
        said = check_readings.all_three_text(0, None, ((2, seconds),))
        assert f": 2 recordings, {words} s recorded in all." in said, said


def test_a_set_read_from_a_file_with_no_description_still_says_what_it_holds(models):
    """An experiment named bench-day, of the very recordings of the bench design, is the file that design is read from. It
    gives no description: the design's block, its page and step 5, which can simulate a cell at it, say what the set
    holds, and the block that another set is the same."""
    model = _saved("QUIET")
    experiment = replace(_experiment(model, name="bench-day"), about="")
    (config.experiments_folder(model) / "bench-day.json").write_text(experiments.experiment_text(experiment),
                                                                    encoding="utf-8")
    screen = _in_use(model, experiment).screen
    page = screen.validate_panel
    page.read_facts()
    holds = "2 spontaneous recordings of 10 s."
    said = " ".join(_words(page.blocks["pass_rule:bench"]))
    assert holds in said and "The same recordings as 'Two spontaneous recordings'" in said, said
    page.open_check("pass_rule:bench")
    assert holds in " ".join(_words(page.design_page))
    infer = screen.infer_panel
    infer.modes.set_value("cell")
    infer.read_facts()
    assert infer.design_list.currentData() == "bench" and holds in infer.design_said.text(), infer.design_said.text()


def test_how_sharp_the_predictive_check_is_is_said_of_the_model_it_was_read_on(models):
    """What was found of the check in development is of the hair bundle's own model, and the page of a set says it of that
    model alone; of any other it says where to read how sharp it is."""
    from core.gui import check_readings
    model = _saved("QUIET")
    page = _in_use(model, _experiment(model)).screen.validate_panel
    page.read_facts()
    page.open_check("pass_rule:bench")
    shown = page.design_page
    row = page._by_key()["pass_rule:bench"]
    for of, said, other in ((model, check_readings.NOT_SHARP_HERE_TEXT, check_readings.NOT_SHARP_TEXT),
                            (check_readings.TIMED_MODEL, check_readings.NOT_SHARP_TEXT, check_readings.NOT_SHARP_HERE_TEXT)):
        entry = {"name": "bench", "calibration": "c", "predictive": "p", "passes": True}
        record = SimpleNamespace(manifest={"id": "r", "created": "2026-12-18T09:00:00+00:00",
                                           "body": {"results": {"designs": [entry], "full_size": True}}})
        shown.show_design("pass_rule:bench", replace(row, state="Passed", record=record, read_as="bench"), about="",
                          posterior="held", records=(), model=of)
        words = " ".join(_words(shown))
        assert said in words and other not in words, of


def test_a_narrowing_averaged_over_every_parameter_says_so():
    """A model that takes no temperature has its narrowing averaged over all of its parameters: a design's page says that
    of the number, as it says of the hair bundle's which one is left out."""
    from core.gui.panels.inference import check_results
    entry = {"floor": {"spread": 1.012, "judged": False, "judged_at": "bench"}}
    results = {"floor": {"parameters": ["k", "d"]}, "parameters": [{"name": "k"}, {"name": "d"}]}
    state, said = check_results.floor_section("largest", entry, {"body": {"results": results}})
    assert state == "Reported" and said.startswith("Narrowing averaged over the 2 parameters: 1.012. It is judged at "), said


def test_the_family_names_its_drives_where_the_model_has_several(models):
    """Step 1's line of an experiment says which drives it draws, for a model that has more than one."""
    model = two_drives_model("N")
    page = _in_use(model, _experiment(model, ("G",), name="one"), posterior=False).screen.config_panel
    _experiment(model, ("F", "G"), name="both")
    page.model_combo.setCurrentText(model)
    page.read_facts()
    for name, named in (("one", "driven on G at one or two tones"), ("both", "driven on F and G at one or two tones")):
        page.experiment_choice.setCurrentIndex(page.experiment_choice.findData(name))
        assert named in page.family_line.text(), name


def test_a_recording_under_a_step_is_said_by_its_drives_name():
    """A drive with no frequency has no number of hertz: a recording under it is said by the drive's name."""
    from core.gui.step_facts import recording_kind
    step = Condition("pushed", (ComponentSpec("step", "F", {"amp": 1e-7, "onset": 1.0}),))
    held = SimpleNamespace(length=10.0, condition=step)
    assert recording_kind(held) == "driven by pushed, 10 s"
    assert recording_kind(held, several=True) == "driven by pushed on F, 10 s"


def test_a_scales_unit_is_the_one_its_drive_is_given_in(models):
    """The unit beside an estimate of a drive's scale is the drive's own, in the units of the model's file, whatever the
    scale is called; and so is the one in its label."""
    model = _saved("SPED", (("v", ("m/s", "v_scale")), ("F", ("N", "push"))))
    used = _in_use(model, _experiment(model, ("F",)))
    assert used.screen.infer_panel._units() == {"x_scale": "nm", "t_scale": "ms", "v_scale": "nm / ms", "push": "pN"}
    assert used.cfg.inferred_labels[-4:] == [
        r"$x_{\mathrm{scale}}$ (nm/ND)", r"$t_{\mathrm{scale}}$ (ms/ND)", r"$v\_scale$ (nm / ms per ND)",
        r"$push$ (pN/ND)"]


def test_the_usual_experiment_is_the_one_step_1_opens_on(models):
    """A model with no experiment named development is not told that its own is changed from a usual one it has not: the
    usual one is the first of its list, which step 1 opens on, and another of the model's is changed from that."""
    model = _saved("QUIET")
    screen = _in_use(model, _experiment(model)).screen
    for name, differs in (("bench-set", False), ("wider", True)):
        _experiment(model, name=name)
        install_draft(screen, sets_draft(model, name))
        screen.config_panel.list_models()
        screen.prior_panel.read_facts()
        said = " ".join(_words(screen.prior_panel))
        assert "development" not in said, said
        assert ("Experiment for training wider (usual bench-set)" in said) is differs, said


def test_why_a_model_cannot_be_taken_is_never_that_it_has_a_drive(models, monkeypatch):
    """A model with nothing to infer says so, with a drive or without one."""
    model = _saved("PUSHED", (("F", ("N", "f_scale")),))
    page = _in_use(model, _experiment(model, ("F",)), posterior=False).screen.config_panel
    page.read_facts()
    assert page.cannot_take(model) == ""
    spec = registry.get(model)
    bare = replace(spec, name="BARE", compiled=replace(spec.compiled, param_names=()))
    monkeypatch.setitem(registry._SPECS, "BARE", bare)
    page.read_facts()
    assert page.cannot_take("BARE") == ("the model BARE has no free parameters to infer, so parameter inference cannot use "
                                        "it")


# ── step 6's directions ─────────────────────────────────────────────────────────────────────────────────────────────
def test_the_directions_narrowed_open_at_no_more_than_the_model_has(models):
    """A region narrows at most as many directions as the model has parameters, so the number the step opens at is that
    where it is fewer than its own five, marked usual, and is no error nobody typed. A number a person typed stays,
    whatever comes into use, and is judged."""
    small, large = _saved("QUIET"), two_drives_model("N")                 # of 4 parameters, and of 6
    used = _in_use(small, _experiment(small))
    page = used.screen.tsnpe_panel
    row = page.form.rows["n_directions"]
    page.read_facts()
    assert (row.widget.text(), row.usual(), row.at_usual()) == ("4", 4, True)
    assert not row.line.says() and page.directions_line.isVisibleTo(page)

    def hold(model, experiment):
        install_draft(used.screen, sets_draft(model, experiment.name))
        install_config(used.screen, used.screen.session.draft.make_config(
            str(config.bounds_folder(model) / "default.json"), hw=config.cpu_device()))
        used.screen.refresh_gates()
        page.read_facts()

    both = _experiment(large, ("F", "G"))
    hold(large, both)
    assert (row.widget.text(), row.usual(), row.at_usual()) == ("5", 5, True)
    row.widget.setText("4")
    hold(small, _experiment(small))
    assert (row.widget.text(), row.usual()) == ("4", 4)
    hold(large, both)
    assert (row.widget.text(), row.at_usual()) == ("4", False), "a number typed moved"
    row.widget.setText("6")
    hold(small, _experiment(small))
    assert row.widget.text() == "6" and (row.line.kind, row.line.words) == ("err", "At most 4: the model has 4 parameters.")
    row.widget.setText("4")                                             # back at the usual one, it follows again
    hold(large, both)
    assert row.widget.text() == "5"


# ── the card test ────────────────────────────────────────────────────────────────────────────────────────────────────
def _two_variables(model: str) -> object:
    """An experiment of ``model``, a model of the variables x and y, that records both, saved."""
    made = _experiment(model, ("F",))
    first, = made.channels
    made = replace(made, channels=(first, replace(first, name="y", expr="y")),
                   family=replace(made.family, keep={"x": 1.0, "y": 0.5}))
    (config.experiments_folder(model) / f"{made.name}.json").write_text(experiments.experiment_text(made), encoding="utf-8")
    return made


@pytest.fixture
def stages(monkeypatch):
    """Every stage of the card test a stand-in that notes its name, what it was handed beside the configuration and its
    keywords, with a card that is there; the list they are noted in."""
    import torch
    from core.SBI import set_calibration, set_checks, set_inference, set_predictive, set_prior, set_rounds, set_training
    from core.tool import sets
    ran = []

    def stage(name, made):
        def called(cfg, *given, **kwargs):
            ran.append((name, given, kwargs))
            return made
        return called

    def record(kind, **more):
        return SimpleNamespace(kind=kind, id=f"the_{kind}", path=f"/{kind}", **more)

    inferred = record("inference", manifest=SimpleNamespace(parents={"observation": "obs"}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sets, "report", lambda *_made: None)
    monkeypatch.setattr(set_records, "load_training_prior", lambda _store, _cfg, ref: record("prior", ref=ref))
    monkeypatch.setattr(set_records, "load_set_posterior", lambda _store, _cfg, ref, **_consents: record("posterior"))
    monkeypatch.setattr(set_inference, "load_set_observation", lambda *_given: record("observation", digest="same"))
    monkeypatch.setattr(set_inference, "recordings_digest", lambda _written: "same")
    monkeypatch.setattr(sets, "_simulated_recordings", lambda cfg, posterior, prior, design, **_more: (
        ran.append(("simulated", (design,), {})) or ([], [])))
    for module, function, name, made in (
            (set_prior, "build_set_prior", "prior", record("prior")), (set_training, "train_sets", "train",
                                                                       record("posterior")),
            (set_calibration, "calibrate_sets", "sbc", record("calibration")),
            (set_checks, "step_check_sets", "step", record("diagnostic")),
            (set_checks, "input_use_sets", "input-use", record("diagnostic")),
            (set_inference, "infer_sets", "infer", inferred),
            (set_predictive, "predictive_check_sets", "ppc", record("calibration")),
            (set_rounds, "round_sets", "round", record("posterior"))):
        monkeypatch.setattr(module, function, stage(name, made))
    return ran


def _tested(model: str, experiment, folder, **more):
    """The card test run on ``model``'s own ranges for ``experiment``, its stages stood in for, with a stand-in for its store
    that writes in ``folder``."""
    from core.tool import sets
    cfg = sets_draft(model, experiment.name).make_config(str(config.bounds_folder(model) / "default.json"),
                                                         hw=config.cpu_device())
    store = SimpleNamespace(root=folder, path=lambda kind, ref: folder / kind / ref)
    return sets.smoke_sets(cfg, experiment, device="cuda", store=store, **more)


def test_the_card_test_runs_every_stage_for_a_model_of_one_variable(models, stages, tmp_path):
    """The training is of the experiment given, the calibration at the pair made from it and every other design its usual
    set, with no file of either among the model's experiments. Its round narrows no more directions than the model has
    parameters, and each stage has a seed of its own."""
    from core.SBI import check_sets
    model = _saved("QUIET")
    experiment = _experiment(model, name="plain")
    done = _tested(model, experiment, tmp_path, seed=5)
    assert list(done.seconds) == ["prior", "train", "sbc", "step", "input-use", "infer", "ppc", "round", "infer narrowed"]
    assert [name for name, _given, _more in stages] == ["prior", "train", "sbc", "step", "input-use", "simulated", "infer",
                                                        "ppc", "round", "infer"]
    held = {name: given for name, given, _more in stages}
    pair, usual = check_sets.made("spontaneous-pair", experiment), check_sets.made("bench", experiment)
    assert held["train"][1] == experiment and held["sbc"][1] == pair and held["step"][1] == usual
    assert held["simulated"] == (usual,) and held["infer"][1] == usual
    more = {name: kwargs for name, _given, kwargs in stages}
    assert more["round"]["n_directions"] == 4                           # k, d, x_scale and t_scale
    assert [more[name]["seed"] for name in ("prior", "train", "sbc", "step", "input-use", "ppc", "round")] == [
        5, 6, 7, 8, 9, 11, 12]


def test_the_card_test_leaves_out_its_round_for_several_variables_and_says_so(models, stages, tmp_path, caplog):
    """A narrowing round narrows a posterior of one variable alone, so the card test of an experiment of several runs every
    other stage, each from the seed it has among them all, and says what it leaves out."""
    import logging
    model = two_drives_model()
    with caplog.at_level(logging.INFO, logger="core"):
        done = _tested(model, _two_variables(model), tmp_path, seed=5)
    assert list(done.seconds) == ["prior", "train", "sbc", "step", "input-use", "infer", "ppc"]
    assert "round" not in [name for name, _given, _more in stages]
    assert [more["seed"] for name, _given, more in stages if name == "ppc"] == [11]
    said, = (record.getMessage() for record in caplog.records if "leaves out" in record.getMessage())
    assert "'bench-set' records several variables (x, y)" in said and "narrowing round" in said, said


def test_the_card_test_of_the_window_is_of_the_experiment_step_1_holds(models, monkeypatch):
    """A press hands the card test the configuration in use and the experiment step 1 holds; its row says that it leaves out
    the narrowing round for an experiment of several variables, and only for one."""
    from core.gui import check_readings, check_scratch
    left_out = check_readings.CARD_SEVERAL_TEXT
    assert "narrowing round" in left_out
    seen = recording_dispatch(monkeypatch)
    quiet, both = _saved("QUIET"), two_drives_model()
    for model, experiment, said in ((quiet, _experiment(quiet), check_readings.CARD_TOOL_TEXT),
                                    (both, _two_variables(both), f"{check_readings.CARD_TOOL_TEXT} {left_out}")):
        used = _in_use(model, experiment, posterior=False)
        page = used.screen.validate_panel
        page.read_facts()
        line = page.informing["card_test"]
        assert line.reading.plain_text() == said, model
        line.button.click()
        stage, given, _more = seen.pop()
        assert stage is check_scratch.set_card_check and given == (used.cfg, experiment), model


def test_the_card_tests_row_follows_the_experiment_applied_while_another_step_is_shown(models):
    """Another experiment applied in step 1 is the one the row speaks of once the Checks step is shown again."""
    from core.gui import check_readings
    both = two_drives_model()
    _experiment(both, name="alone")
    several = _two_variables(both)
    window = build_window()
    screen = window.part("inference")
    page = screen.validate_panel
    window.show()
    for name, left_out in (("alone", False), (several.name, True), ("alone", False)):
        window.go_to("inference", "model")
        install_draft(screen, sets_draft(both, name))
        window.go_to("inference", "checks")
        said = page.informing["card_test"].reading.plain_text()
        assert (check_readings.CARD_SEVERAL_TEXT in said) is left_out, (name, said)
    window.hide()


def test_the_command_line_refuses_drives_of_two_units_before_anything_is_spent(models, stages, tmp_path, monkeypatch, capsys):
    """A training draws the amplitude of every drive from one range, so an experiment written by hand over a drive in N and
    one in m/s is refused by whatever trains or simulates for it from the command line, in the words step 1 says of it, under
    the experiment, before anything is simulated: a training and an average of several, the timing of
    a short one, the rough report and the card test. The same over the first drive alone is taken."""
    from core import tool
    from core.refusals import Refusal
    from core.SBI import local_map, set_average, set_models, set_training
    model = two_drives_model(None)
    both, alone = _experiment(model, ("F", "G"), name="both"), _experiment(model, ("F",), name="alone")
    why = set_models.experiment_trouble(model, config.experiments_folder(model) / "both.json")
    assert "F in N" in why and "G in m/s" in why and "share one unit" in why
    cfg = sets_draft(model, "alone").make_config(str(config.bounds_folder(model) / "default.json"), hw=config.cpu_device())
    timed = []
    monkeypatch.setattr(set_training, "time_sets", lambda _cfg, _prior, experiment, **_more: timed.append(experiment.name)
                        or SimpleNamespace(kind="diagnostic", id="t", path="/t"))
    monkeypatch.setattr(local_map, "BoxDraws", lambda *_given: pytest.fail("the rough report drew its points"))
    prior = SimpleNamespace(manifest=None)
    for refused_by in (lambda: set_average.train_averaged_sets(cfg, prior, both, seed=1, name="t"),
                       lambda: set_average.train_averaged_sets(cfg, prior, both, trainings=3, name="t"),
                       lambda: local_map.rough_sets(cfg, both), lambda: _tested(model, both, tmp_path)):
        with pytest.raises(Refusal) as refused:
            refused_by()
        assert (refused.value.field, str(refused.value)) == ("experiment", why)
    line = ["sets", "timing", "--model", model, "--bounds", str(config.bounds_folder(model) / "default.json"), "--device",
            "cpu", "--prior", "p", "--experiment"]
    capsys.readouterr()
    assert tool.main([*line, "both"]) == 1
    assert f"{why} (--experiment)" in capsys.readouterr().err and stages == [] and timed == []
    assert tool.main([*line, "alone"]) == 0 and timed == ["alone"]
    set_average.train_averaged_sets(cfg, prior, alone, seed=1, name="t")
    assert [name for name, _given, _more in stages] == ["train"]


def test_the_card_test_says_the_experiment_it_cannot_be_run_on(models, stages, tmp_path):
    """Ranges that hold no set of recordings are refused under the experiment, before any stage runs."""
    from core.refusals import Refusal
    model = _saved("QUIET")
    experiment = _experiment(model)
    experiment = replace(experiment, family=replace(experiment.family, length=Fixed(0.00015)))
    with pytest.raises(Refusal) as refused:
        _tested(model, experiment, tmp_path)
    assert refused.value.field == "experiment" and stages == []
