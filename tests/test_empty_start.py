"""PRISM with no model of its own: what each part says, and the way from there to a training.

WHAT THESE LOCK DOWN.
    * Home with no model offers the two ways to give PRISM one, and the way from there to a first result; it says which
      folders among the models it cannot read a model in, and lists the records that stay when their model has gone;
    * a model that comes in by a save, an import or by hand brings the usual Home at its next reading, and the last one
      deleted takes it away; with no experiment a training can be made for, Home offers to type one;
    * the first step offers the same two ways, and every step after it says that it needs a model;
    * Records says what it will hold, and Help where to begin, whether or not there is a model;
    * from nothing to the start of a training by keys alone;
    * a model deleted or changed while a prior or a posterior made with it is in use is said on every step before a press,
      with the record and what differs, and choosing another, or changing the model back to what it was, lifts it; so are the
      units of its file, which applying the first step again takes;
    * a plan that names no experiment is held to the one the model's list opens on;
    * the sets of recordings a check is read at are called sets in every word of the window;
    * closing PRISM asks about what was typed and not saved, once, and never as Windows ends the session;
    * nothing is cut or lies over anything else at the size the window opens at and at its least.

Every folder is the test's own: the models', the records' and the settings'. No run starts: what a press would run is
stood in for.
"""
import ast
import json
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QLabel

from core import cli, config, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.gui.screens.artifact_screen import NONE_YET
from core.gui.widgets.ways_in import WAYS_IN
from core.Helpers.model_draft import Draft, save_draft
from core.refusals import Refusal
from tests import test_any_model_window as typed_models
from tests._dialogs import all_asked, answer_chooser, asked, choose, forget_asked
from tests._fixtures import build_window, qt_app
from tests._runs import StandIn, turn_until
from tests._window_helpers import in_front, press, shown_off_screen

_LEAD = re.compile(r"^(Blocked|Attention|Error|Information|Fine)\. ")
STEPS = ("model", "prior", "training", "checks", "infer", "narrowing")
TYPE, IMPORT = (words for words, _sentence, _asks in WAYS_IN)


@pytest.fixture
def empty(tmp_path, monkeypatch):
    """PRISM as it comes: no folder of models, no record and no model registered. Yields where the models' folder goes; what
    was registered before is put back."""
    qt_app()
    monkeypatch.setattr(config, "RESOURCES_ROOT", tmp_path / "Resources")
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Resources" / "Models")
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    held, errors = [registry.get(name) for name in registry.user_model_names()], list(registry.load_errors)
    for spec in held:
        registry.unregister(spec.name)
    try:
        registry.load_user_models()
        with use_store(ArtifactStore(tmp_path / "Artifacts")):
            yield config.MODELS_PATH
    finally:
        for name in registry.user_model_names():
            registry.unregister(name)
        for spec in held:
            registry.register(spec)
        registry.load_errors[:] = errors


def _model(name: str = "FIRSTCELL", *, experiments: bool = True, rate: str = "mu*x - x^3 + F",
           driven: bool = True) -> str:
    """A model of one variable saved as the window saves one, with no experiment where ``experiments`` is False and no drive
    where ``driven`` is; not told to any window."""
    drives = [{"name": "F", "unit": "pN", "scale": "f_scale"}] if driven else []
    made = save_draft(Draft(name=name, variables=[{"name": "x", "drift": rate, "D": "d0", "init": 0.1}],
                            entry_points=drives))
    if not experiments:
        shutil.rmtree(config.experiments_folder(made))
    registry.load_user_models()
    return made


def _delete(window, monkeypatch, name: str, bin_: Path) -> Path:
    """The model ``name`` deleted as a person deletes one, from its row in Your own models, the question answered; its
    folder then stands in ``bin_``, in the Recycle Bin's place, and is returned."""
    from core.gui import recycle_bin
    bin_.mkdir(exist_ok=True)
    kept = bin_ / name.lower()
    monkeypatch.setattr(recycle_bin, "move_to_recycle_bin", lambda path: (shutil.move(str(path), str(kept)), True)[1])
    choose(monkeypatch, other=True)
    window.part("models")._delete_user_model(name)
    forget_asked()
    assert registry.get(name) is None and kept.is_dir()
    return kept


def _home(window):
    """Home as it stands once it is read again."""
    window.go_to("home")
    home = window.part("home")
    home._fill(home._read())
    return home


def _words(widget) -> str:
    """Every word in sight on ``widget``, a line a label or a button."""
    found = [part.text().replace("&", "").replace("\u200b", "") for kind in (QLabel, QAbstractButton)
             for part in widget.findChildren(kind) if part.isVisibleTo(widget) and part.text()]
    return re.sub(r"<[^>]+>", "", "\n".join(found))


def _facts(page) -> list:
    page.read_facts()
    return [(row.kind, _LEAD.sub("", row.sentence.plain_text().replace("\u200b", ""))) for row in page.foot.facts.rows()]


def _steps(screen) -> dict:
    """The six steps' pages, by their keys."""
    return dict(zip(STEPS, screen.step_pages()))


def _shown(app, window, size=(1300, 820)) -> None:
    shown_off_screen(window, *size)
    for _turn in range(4):
        app.processEvents()


# ── Home ──
def test_an_empty_prism_opens_on_the_two_ways_in(empty):
    """Home with no model: "Start with a model", its two ways, each with its sentence, the first the main button where the
    keyboard starts; the way from there to a first result; and no records yet. Nothing of the usual page stands beside it."""
    window = build_window()
    home = window.part("home")
    assert home.is_empty() and not home.is_first_time()
    assert home._head.title.text() == "Start with a model"
    assert [button.text().replace("&", "") for button in home.ways_in] == [TYPE, IMPORT] == ["Type a model", "Import a model…"]
    assert home.first_focus() is home.ways_in[0] and home.ways_in[0].property("cls") == "primary"
    assert home.ways_in[1].property("cls") != "primary"
    said = _words(home)
    for words in ("Its equations, its parameters and the range of each.", "A model folder from another computer",
                  "From here to a first result", "An experiment", "Needs a model", "Needs an experiment", "No records yet."):
        assert words in said, (words, said)
    for words in ("What do you want to do?", "Begin parameter inference", "The parts of PRISM", "Next:"):
        assert words not in said, (words, said)


def test_each_way_in_is_the_one_of_your_own_models(empty, monkeypatch):
    """"Type a model" of Home opens the builder on a blank form, and asks first where a model typed there is not saved;
    "Import a model…" asks for a folder and, with none chosen, leaves Home as it was."""
    window = build_window()
    home, models = window.part("home"), window.part("models")
    window.go_to("home")
    home.ways_in[0].click()
    assert window.current_place() == ("models", "builder")
    models.builder.name_edit.setText("HALFTYPED")
    window.go_to("home")
    home.ways_in[0].click()
    assert asked().title == "Not saved yet" and models.builder.name_edit.text() == "HALFTYPED"
    forget_asked()
    window.go_to("home")
    answer_chooser(monkeypatch, "")
    home.ways_in[1].click()
    assert window.current_place()[0] == "home" and home.is_empty()


def test_importing_the_first_model_brings_the_usual_home(empty, monkeypatch, tmp_path):
    """The first model imported from Home: the list says what came in, and Home at its next reading is the usual one."""
    _model()
    folder = tmp_path / "elsewhere" / "firstcell"
    shutil.copytree(config.model_folder("FIRSTCELL"), folder)
    shutil.rmtree(empty)
    registry.unregister("FIRSTCELL")
    window = build_window()
    home = window.part("home")
    assert home.is_empty()
    answer_chooser(monkeypatch, str(folder))
    home.ways_in[1].click()
    assert registry.user_model_names() == ["FIRSTCELL"]
    assert window.current_place()[0] == "models" and "FIRSTCELL came in" in _words(window.part("models"))
    home = _home(window)
    assert home.is_first_time() and not home.is_empty() and "What do you want to do?" in _words(home)


def test_a_model_put_there_by_hand_is_read_as_home_is_opened(empty, monkeypatch, tmp_path):
    """A model's folder copied among the models while PRISM is open: the next place opened finds it, with nothing pressed
    for it."""
    window = build_window()
    _model()
    kept = _delete(window, monkeypatch, "FIRSTCELL", tmp_path / "bin")
    assert _home(window).is_empty()
    shutil.copytree(kept, empty / "firstcell")
    window.go_to("records")
    home = _home(window)
    assert registry.user_model_names() == ["FIRSTCELL"] and not home.is_empty()
    window.go_to("inference", "model")
    assert window.part("inference").config_panel.model_combo.currentText() == "FIRSTCELL"


def test_a_folder_prism_cannot_read_a_model_in_is_said_and_led_to(empty):
    """A folder with a model's file that does not load, and one whose file has another name, are no models: Home is the empty
    one, names them, and leads to Your own models, where each stands with why."""
    for folder, name, text in (("torn", "TORN.json", "{"), ("mymodel copy", "MYMODEL.json", "{}")):
        (empty / folder).mkdir(parents=True)
        (empty / folder / name).write_text(text, encoding="utf-8")
    registry.load_user_models()
    window = build_window()
    home = _home(window)
    assert home.is_empty() and "2 folders stand among your models in which PRISM cannot read a model" in _words(home)
    assert "torn" in _words(home) and "mymodel copy" in _words(home)
    home.unread_link.click()
    assert window.current_place() == ("models", "list")
    said = _words(window.part("models"))
    assert "Failed to load TORN.json" in said and "a model's file has the name of its folder" in said


def test_a_model_put_there_beside_another_is_found(empty, monkeypatch, tmp_path):
    """A second model's folder copied in by hand while one is registered: PRISM holds both as the window comes to the front,
    on the list, already made, and in step 1's. The first one then deleted, it holds the second, on its list and on Home."""
    app = qt_app()
    window = build_window()
    window.go_to("inference", "model")
    _shown(app, window)
    _model("BSECOND")
    _model("AFIRST")
    kept = _delete(window, monkeypatch, "BSECOND", tmp_path / "bin")
    assert registry.user_model_names() == ["AFIRST"]
    held = registry.get("AFIRST")
    shutil.copytree(kept, empty / "bsecond")
    with in_front(window):
        app.processEvents()
    assert sorted(registry.user_model_names()) == ["AFIRST", "BSECOND"] and registry.get("AFIRST") is held
    assert "BSECOND" in _words(window.part("models"))
    assert window.part("inference").config_panel.model_combo.findText("BSECOND") >= 0
    window.go_to("models", "list")
    _delete(window, monkeypatch, "AFIRST", tmp_path / "bin")
    assert registry.user_model_names() == ["BSECOND"]
    app.processEvents()                                # a row added to a page in sight is shown on the next turn
    assert "BSECOND" in _words(window.part("models")) and not _home(window).is_empty()


def test_the_last_model_put_back_after_its_delete_is_found(empty, monkeypatch, tmp_path):
    """The last model deleted, and its folder put back as it was, from the Recycle Bin, before PRISM is touched again: it is
    found as the window comes to the front. So it is put back a second time, and after another place was opened."""
    app = qt_app()
    window = build_window()
    _shown(app, window)
    _model("ONLYONE")
    window._on_user_models_changed()
    window.go_to("models", "list")
    for moves in ((), ("records",), ()):
        kept = _delete(window, monkeypatch, "ONLYONE", tmp_path / "bin")
        for part in moves:
            window.go_to(part)
        shutil.move(str(kept), str(empty / "onlyone"))
        with in_front(window):
            app.processEvents()
        assert registry.user_model_names() == ["ONLYONE"], moves
        assert not _home(window).is_empty()


def test_a_model_in_use_deleted_beside_another_and_put_back_is_gone_on_from(empty, monkeypatch, tmp_path):
    """Of two models the one in use, with its prior and its posterior, is deleted. Every step says that it is no longer in
    PRISM and names both ways on, step 1 as a warning, since another can be applied there; no step says that anything was
    changed, though step 1's form shows the other model now. Its folder put back, as from the Recycle Bin, and the window
    brought to the front: the form shows it again with the experiment it had, step 2 its bounds file, nothing waits to be
    applied, and what is in use can be gone on from. An import of the same folder is refused only while it stands there."""
    app = qt_app()
    typed_models._experiment(typed_models._saved("ANOTHER"))
    model = typed_models._saved("MYCELL")
    typed_models._experiment(model, name="aside")                       # which the list opens on
    used = typed_models._in_use(model, typed_models._experiment(model))
    window, screen = used.window, used.screen
    form, prior = screen.config_panel, screen.prior_panel
    form.model_combo.setCurrentText(model)
    form.choose_experiment(model, "bench-set")
    form.read_facts()
    prior.on_draft_set(screen.session.draft)
    prior.bounds_picker.restore_key("default.json")
    prior.read_facts()
    _shown(app, window)
    screen.recompute_states()
    assert screen.pending() == frozenset() and form.experiment_choice.currentData() == "bench-set"
    kept = _delete(window, monkeypatch, model, tmp_path / "bin")
    gone = ("The model MYCELL is no longer in PRISM. Import it again, under Your own models, to go on from what is in use, "
            "or apply another in step 1, Model and options.")
    for step in STEPS:
        page = _steps(screen)[step]
        said = _facts(page)
        assert [kind for kind, sentence in said if sentence == gone] == ["warn" if step == "model" else "lock"], (step, said)
        assert not any("not among the models" in sentence for _kind, sentence in said), (step, said)
        assert "Changed, not applied" not in _words(page) and "not applied" not in " ".join(s for _k, s in said), step
        assert page.foot.main_button.isEnabled() == (step == "model"), step
        assert not page.in_use.pending.isVisibleTo(page), step
    assert form.model_combo.currentText() == "ANOTHER" and "In use: MYCELL" in _words(form)
    assert gone in _words(_home(window)), _words(_home(window))
    shutil.move(str(kept), str(empty / "mycell"))
    with in_front(window):
        app.processEvents()
    assert sorted(registry.user_model_names()) == ["ANOTHER", "MYCELL"] and screen.outdated() == {}
    assert (form.model_combo.currentText(), form.experiment_choice.currentData()) == (model, "bench-set")
    assert prior.bounds_picker.key() == "default.json" and screen.pending() == frozenset()
    for step in STEPS:
        page = _steps(screen)[step]
        said = " ".join(sentence for _kind, sentence in _facts(page))
        assert "no longer in PRISM" not in said and "not applied" not in said, (step, said)
        assert "Changed, not applied" not in _words(page), step
    assert not prior.next_button.isHidden() and "no longer in PRISM" not in _words(_home(window))


def test_limits_typed_by_hand_stay_as_their_model_comes_back(empty, monkeypatch, tmp_path):
    """Step 2's limits typed by hand, a prior in use built on them, and the model deleted beside another: no file holds those
    limits, so they stand while it is gone, and as its folder is put back and step 2's list selects its bounds file again.
    Nothing was changed by a person meanwhile, so neither the steps nor the rail say of any that it is not applied."""
    from core.SBI import set_records
    from tests._fixtures import _prior_artifact, install_config
    app = qt_app()
    typed_models._experiment(typed_models._saved("ANOTHER"))
    model = typed_models._saved("MYCELL")
    used = typed_models._in_use(model, typed_models._experiment(model), posterior=False)
    window, screen, prior = used.window, used.screen, used.screen.prior_panel
    screen.config_panel.model_combo.setCurrentText(model)
    screen.config_panel.read_facts()
    prior.on_draft_set(screen.session.draft)
    prior.show_view("build")
    prior.bounds_picker.restore_key("default.json")
    prior.typed_tick.setChecked(True)
    prior.bounds_grid._rows[("PARAM", "k")].lo.setText("0.625")
    prior.read_facts()
    cfg = prior._candidate
    assert cfg.params_dict["k"][1] == (0.625, 2.0), cfg.params_dict
    ident = _prior_artifact(default_store(), cfg, name="on_typed_limits").id
    install_config(screen, cfg)
    screen.session.inf_prior = set_records.load_training_prior(default_store(), cfg, ident)
    screen.refresh_gates()
    _shown(app, window)

    def stands(when: str) -> None:
        row = prior.bounds_grid._rows[("PARAM", "k")]
        assert (row.lo.value_or_none(), row.hi.value_or_none(), prior.typed_tick.isChecked()) == (0.625, 2.0, True), when
        assert screen.pending() == frozenset(), when
        for step in STEPS:
            page = _steps(screen)[step]
            said = " ".join(sentence for _kind, sentence in _facts(page))
            assert "not applied" not in said and "not applied" not in _words(page), (when, step, said)
        assert not any("not applied" in state.rail_words for state in screen.step_states()), when

    stands("typed")
    kept = _delete(window, monkeypatch, model, tmp_path / "bin")
    stands("the model gone")
    shutil.move(str(kept), str(empty / "mycell"))
    with in_front(window):
        app.processEvents()
    assert registry.get(model) is not None and prior.bounds_picker.key() == "default.json"
    stands("the model back")


def test_limits_typed_for_one_model_do_not_stand_for_another(empty):
    """Step 2's limits typed by hand for one model, and step 1 applied with another whose folder holds no bounds file: the
    first one's limits go, so that no build reads them, and the page says that there are none. A model with a file of its
    own brings that file's."""
    import dataclasses
    typed_models._experiment(typed_models._saved("OTHERCELL"))
    bare = typed_models._saved("BARECELL")
    typed_models._experiment(bare)
    for file in config.bounds_folder(bare).glob("*"):
        file.unlink()
    model = typed_models._saved("MYCELL")
    used = typed_models._in_use(model, typed_models._experiment(model), posterior=False)
    prior, session = used.screen.prior_panel, used.screen.session
    prior.on_draft_set(session.draft)
    prior.show_view("build")
    prior.bounds_picker.restore_key("default.json")
    prior.typed_tick.setChecked(True)
    prior.bounds_grid._rows[("PARAM", "k")].lo.setText("0.625")
    session.draft = dataclasses.replace(session.draft, model=bare)
    prior.on_draft_set(session.draft)
    prior.read_facts()
    assert not prior.bounds_grid.is_loaded() and prior.typed_tick.isChecked() and prior._candidate is None
    assert not prior.foot.main_button.isEnabled()
    session.draft = dataclasses.replace(session.draft, model="OTHERCELL")
    prior.on_draft_set(session.draft)
    prior.bounds_picker.restore_key("default.json")
    prior._load_the_grid()
    assert prior.bounds_grid._rows[("PARAM", "k")].lo.value_or_none() != 0.625


def test_with_its_model_gone_a_step_says_that_once(empty, monkeypatch, tmp_path):
    """A model with a prior in use on typed limits, deleted beside another: step 2 says that it is gone and nothing more
    of its limits, or of how step 1's form, which shows the other model now, differs from the usual."""
    app = qt_app()
    typed_models._experiment(typed_models._saved("ANOTHER"))
    model = typed_models._saved("MYCELL")
    typed_models._experiment(model, name="aside")
    used = typed_models._in_use(model, typed_models._experiment(model), posterior=False)
    window, screen, prior = used.window, used.screen, used.screen.prior_panel
    prior.on_draft_set(screen.session.draft)
    prior.show_view("build")
    prior.bounds_picker.restore_key("default.json")
    prior.typed_tick.setChecked(True)
    _shown(app, window)
    _delete(window, monkeypatch, model, tmp_path / "bin")
    prior.read_facts()
    said = _facts(prior)
    assert sum("MYCELL" in sentence for _kind, sentence in said) == 1, said
    assert not any("No plan" in sentence for _kind, sentence in said), said
    assert not prior.form.rows["bounds_typed"].in_error(), said


def test_a_model_file_another_program_holds_is_read_once_it_is_let_go(empty, monkeypatch):
    """A model's file that cannot be opened as PRISM reads the folder is said to be unread; let go again, with nothing in
    the folder changed, it is read as the window next comes to the front."""
    typed_models._saved("BESIDE")
    folder = typed_models._saved("HELDCELL")
    file = config.model_folder(folder) / "HELDCELL.json"
    held, real = [file], Path.read_bytes

    def reads(self):
        if self in held:
            raise PermissionError(13, "Permission denied")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", reads)
    registry.unregister("HELDCELL")
    registry.load_user_models()
    assert "HELDCELL" not in registry.user_model_names() and [path for path, _why in registry.load_errors] == [file]
    assert not registry.load_what_came()                    # held still: nothing changed
    held.clear()
    assert registry.load_what_came() and "HELDCELL" in registry.user_model_names() and not registry.load_errors


def test_a_model_with_no_parameter_alone_is_said_to_leave_nothing_to_infer(empty, monkeypatch):
    """The one model PRISM holds has no parameter: step 1 cannot list it, and neither the rail nor Home, past its first
    opening, asks to choose a model; Home asks for one with a parameter to infer."""
    from core.gui import chain
    from core.SBI import set_models
    monkeypatch.setattr(chain, "first_time", lambda **_held: False)
    typed_models._saved("NOTHINGTOINFER")
    monkeypatch.setattr(set_models, "is_typed", lambda _model: False)
    window = build_window()
    window.go_to("inference", "model")
    window.go_to("home")
    assert "Next: type or import a model with a parameter to infer" in _words(_home(window)), _words(_home(window))
    assert window.part("inference").step_states()[0].rail_words == "Now: type or import one"


def test_what_a_person_changed_since_a_model_went_stays_as_its_model_comes_back(empty, monkeypatch, tmp_path):
    """The model in use is deleted, step 1's form moves to another, and there a person chooses another experiment: that is a
    change, said as one, and stands when the model comes back. So does the form of another model applied in its place."""
    app = qt_app()
    typed_models._experiment(typed_models._saved("ANOTHER"))
    typed_models._experiment("ANOTHER", name="aside")
    model = typed_models._saved("MYCELL")
    used = typed_models._in_use(model, typed_models._experiment(model))
    window, screen, form = used.window, used.screen, used.screen.config_panel
    _shown(app, window)
    for applied in (False, True):
        form.model_combo.setCurrentText(model)
        form.choose_experiment(model, "bench-set")
        form.read_facts()
        kept = _delete(window, monkeypatch, model, tmp_path / "bin")
        assert form.model_combo.currentText() == "ANOTHER" and "Changed, not applied" not in _words(form)
        if applied:
            choose(monkeypatch, other=True)
            form.foot.main_button.click()
            forget_asked()
            assert screen.session.draft.model == "ANOTHER"
        else:
            other = next(at for at in range(form.experiment_choice.count()) if at != form.experiment_choice.currentIndex())
            form.experiment_choice.setCurrentIndex(other)
            chosen = form.experiment_choice.currentData()
            assert "Changed, not applied" in _words(form)
        shutil.move(str(kept), str(empty / "mycell"))
        with in_front(window):
            app.processEvents()
        assert registry.get(model) is not None and form.model_combo.currentText() == "ANOTHER", applied
        assert applied or form.experiment_choice.currentData() == chosen


def test_a_models_file_broken_by_hand_is_said_in_its_own_row(empty, monkeypatch, tmp_path):
    """The file of a model PRISM holds is broken by hand while PRISM is open: the list holds the model once, saying why its
    file cannot be read and that the model goes as PRISM is started again; the model stays as it was read, for what is in
    use was made with it. Mended, the row says it no longer; and a delete leaves no row behind. The keyboard stays on the
    button of the row it was on as the list is made again, and goes to the first stop where that row is gone."""
    app = qt_app()
    window = build_window()
    _model("BSECOND")
    _model()
    window.go_to("models", "list")
    models = window.part("models")
    _shown(app, window)
    held, file = registry.get("FIRSTCELL"), config.model_folder("FIRSTCELL") / "FIRSTCELL.json"
    was = file.read_bytes()

    def back() -> str:
        with in_front(window):
            app.processEvents()
        return _words(models)

    def on_the_row(name: str) -> "QAbstractButton":
        return next(button for row in models._model_rows for button in row.findChildren(QAbstractButton)
                    if button.accessibleName() == f"Open the folder of {name}")

    back()
    on_the_row("FIRSTCELL").setFocus()
    file.write_text("{", encoding="utf-8")
    said = back()
    assert len(models._model_rows) == 2 and "Failed to load" not in said, said
    assert "Its file cannot be read as it stands now, and the model will be gone when PRISM is started again:" in said, said
    assert registry.get("FIRSTCELL") is held and window.focusWidget() is on_the_row("FIRSTCELL")
    file.write_bytes(was)
    assert "cannot be read" not in back() and registry.get("FIRSTCELL") is held
    file.unlink()
    assert "Its file cannot be read as it stands now" in back() and len(models._model_rows) == 2
    _delete(window, monkeypatch, "FIRSTCELL", tmp_path / "bin")
    app.processEvents()
    assert len(models._model_rows) == 1 and "FIRSTCELL" not in _words(models), _words(models)
    (empty / "torn").mkdir()
    (empty / "torn" / "TORN.json").write_text("{", encoding="utf-8")
    assert "Failed to load TORN.json" in back(), "a folder that came by hand beside a model is told late"
    on_the_row("TORN").setFocus()
    shutil.rmtree(empty / "torn")
    back()
    assert window.focusWidget() is models.first_focus()


def test_home_offers_what_was_in_use_last_time_as_its_model_comes_back(empty, monkeypatch, tmp_path):
    """The model of what was in use last time comes back by hand with Home in sight: Home offers to go on with it, as when it
    is opened again."""
    from core.gui import remembered
    app = qt_app()
    model = typed_models._saved("ONLYONE")
    used = typed_models._in_use(model, typed_models._experiment(model))
    remembered.put_many([(remembered.SETS_MODEL_KEY, model), (remembered.EXPERIMENT_KEY, "bench-set"),
                         (remembered.SETS_BOUNDS_KEY, "default.json"), (remembered.SETS_PRIOR_KEY, used.prior)])
    window = build_window()
    assert "last time" in _words(_home(window)), _words(window.part("home"))
    _shown(app, window)
    kept = _delete(window, monkeypatch, model, tmp_path / "bin")
    home = _home(window)
    assert home.is_empty()
    shutil.move(str(kept), str(empty / "onlyone"))
    with in_front(window):
        app.processEvents()
    assert not home.is_empty() and "last time" in _words(home), _words(home)


def test_home_and_the_list_say_the_same_of_a_folder_that_comes_changes_and_goes(empty):
    """With no model, a folder PRISM cannot read a model in is copied in by hand, changed there, and taken away, the window
    brought to the front after each: Home and the list of Your own models, built before any of it, say the same of it, each
    time what is so now. Home says it without being opened again."""
    app = qt_app()
    window = build_window()
    window.go_to("models", "list")
    window.go_to("home")
    _shown(app, window)
    home, models = window.part("home"), window.part("models")

    def back() -> tuple:
        with in_front(window):
            app.processEvents()
        assert window.current_place()[0] == "home"
        return home.unread.sentence.plain_text().replace("\u200b", "") if home.unread.isVisibleTo(home) else "", _words(models)

    assert back()[0] == "" and "No model here." in back()[1]
    torn, other = empty / "torn", empty / "mymodel copy"
    torn.mkdir(parents=True)
    (torn / "TORN.json").write_text("{", encoding="utf-8")
    said, listed = back()
    assert "The folder torn stands among your models" in said and "Failed to load TORN.json" in listed, listed
    home.unread_link.click()
    assert window.current_place() == ("models", "list")
    window.go_to("home")
    (torn / "TORN.json").write_text('{"name": "TORN"}', encoding="utf-8")
    assert "torn" in back()[0] and back()[1] != listed and "Failed to load TORN.json" in back()[1]
    other.mkdir()
    (other / "MYMODEL.json").write_text("{}", encoding="utf-8")
    said, listed = back()
    assert "2 folders stand among your models" in said and "name the folder mymodel" in listed, (said, listed)
    shutil.rmtree(torn)
    said, listed = back()
    assert "The folder mymodel copy stands" in said and "TORN" not in listed, (said, listed)
    shutil.rmtree(other)
    said, listed = back()
    assert said == "" and "No model here." in listed, (said, listed)


def _refuses(monkeypatch, folder, error) -> list:
    """The system answers every listing of ``folder`` with ``error`` until the list returned is emptied."""
    import os
    refused = [os.path.normcase(folder)]
    for name in ("listdir", "scandir"):
        real = getattr(os, name)

        def lists(path=".", *, real=real):
            if os.path.normcase(path) in refused:
                raise error
            return real(path)

        monkeypatch.setattr(os, name, lists)
    return refused


@pytest.mark.parametrize("error", [PermissionError(13, "Access is denied"),
                                   OSError(22, "The cloud file provider is not running")], ids=["denied", "not there now"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside a model"])
def test_a_folder_the_system_will_not_list_is_said_and_takes_no_page_away(empty, monkeypatch, error, beside):
    """A folder among the models that Windows will not let PRISM look in: every part opens, Your own models lists it with
    what Windows said, and with no model Home names it. A model beside it is read as ever."""
    (empty / "locked").mkdir(parents=True)
    if beside:
        _model()
    _refuses(monkeypatch, empty / "locked", error)
    registry.load_user_models()
    window = build_window()
    home = _home(window)
    assert home.is_empty() == (not beside) and registry.user_model_names() == ["FIRSTCELL"] * beside
    assert ("The folder locked stands among your models" in _words(home)) == (not beside)
    for part in ("inference", "records", "models", "settings", "help"):
        window.go_to(part)
        assert "could not be opened" not in _words(window.part(part)), part
    said = _words(window.part("models"))
    assert f"Failed to load LOCKED.json: the folder locked cannot be looked in: {error.strerror}." in said, said


def test_the_models_folder_itself_refused_a_file_in_its_place_or_a_folder_just_gone_take_no_page_away(empty, monkeypatch):
    """The folder of every model's, which Windows will not let PRISM look in: Home and Your own models open and say so. A file
    in its place holds no model; a folder gone between the listing and its reading, or a file by then, is no folder."""
    (empty / "gone").mkdir(parents=True)
    refused = _refuses(monkeypatch, empty, PermissionError(13, "Access is denied"))
    registry.load_user_models()
    window = build_window()
    assert _home(window).is_empty() and "PRISM cannot look in the folder of your models." in _words(window.part("home"))
    window.go_to("models")
    assert "the folder of your models cannot be looked in: Access is denied." in _words(window.part("models"))
    refused.clear()
    for error in (FileNotFoundError(2, "gone"), NotADirectoryError(20, "a file")):
        refused = _refuses(monkeypatch, empty / "gone", error)
        registry.load_user_models()
        assert "Start with a model" in _words(_home(build_window())), error
        refused.clear()
    shutil.rmtree(empty)
    empty.write_text("not a folder", encoding="utf-8")
    registry.load_user_models()
    home = _home(build_window())
    assert home.is_empty() and not home.unread.isVisibleTo(home)


def test_the_last_model_deleted_brings_the_empty_home(empty, monkeypatch):
    """The last model deleted from its row: Home is the empty one again, and lists the records that stay, not that there are
    none; Home and the steps that would go on with the model say it is gone, and Records opens the prior made with it, which
    names the model and what it was made from."""
    used = typed_models._in_use(typed_models._saved("ONLYONE"), typed_models._experiment("ONLYONE"))
    window, models = used.window, used.window.part("models")
    assert not _home(window).is_empty()
    from core.gui import recycle_bin
    monkeypatch.setattr(recycle_bin, "move_to_recycle_bin", lambda path: (shutil.rmtree(path), True)[1])
    choose(monkeypatch, other=True)
    models._delete_user_model("ONLYONE")
    forget_asked()
    home = _home(window)
    said = _words(home)
    assert home.is_empty() and "No records yet." not in said and home.records_table.isVisibleTo(home)
    here = "The model ONLYONE is no longer in PRISM. Import it again to go on from what is in use."
    assert here in said and "yet" not in home._head.sentence.text(), said
    window.go_to("inference", "model")
    step1 = used.screen.config_panel
    assert _facts(step1) == [("lock", "Needs a model: type one, or import one."), ("warn", here)]
    assert step1.none_block.isVisibleTo(step1) and not step1.form.isVisibleTo(step1)
    assert not step1.in_use.pending.isVisibleTo(step1), "choices below are counted, and none is below"
    for step in STEPS[1:]:
        page = _steps(used.screen)[step]
        facts = _facts(page)
        assert facts == [("lock", "The model ONLYONE is no longer in PRISM, which holds no other. Import it again to go on "
                                  "from what is in use, or type one, in step 1, Model and options.")], (step, facts)
        assert not page.foot.main_button.isEnabled(), step
        assert page.next_button.isHidden(), step
    window.go_to("records")
    records = window.part("records")
    records.refresh()
    assert records.status.text() != NONE_YET["prior"] and records.table.topLevelItemCount() >= 1
    assert "can be read here without its model" in records.detail.placeholderText() and not records.detail.toPlainText()
    records.table.setCurrentItem(records.table.topLevelItem(0))
    told = records.detail.toPlainText()
    assert "ONLYONE" in told and "ONLYONE.json" in told and "default.json" in told, told


def test_home_offers_an_experiment_to_a_model_that_has_none(empty):
    """A model with no experiment a training can be made for: Home keeps its two choices under "Type an experiment", which
    opens the page of a new one of that model; with one saved, the two alone are back."""
    model = _model(experiments=False)
    window = build_window()
    home = _home(window)
    assert home.is_first_time() and home.experiment_button.isVisibleTo(home)
    assert home.first_focus() is home.experiment_button and home.experiment_button.property("cls") == "primary"
    assert home.choices[0].property("cls") != "primary" and f"{model} has none to train for yet" in _words(home)
    home.experiment_button.click()
    models = window.part("models")
    assert window.current_place() == ("models", "experiment")
    models.experiment.name_edit.setText("first")
    models.experiment.read_now()
    models.experiment.save_button.click()
    assert (config.experiments_folder(model) / "first.json").is_file(), _words(models.experiment)
    home = _home(window)
    assert not home.experiment_button.isVisibleTo(home) and home.first_focus() is home.choices[0]
    assert home.choices[0].property("cls") == "primary"


def test_home_does_not_ask_for_an_experiment_that_came_by_hand(empty):
    """Home offers to type an experiment, one comes by hand before it is pressed, and the press opens no page for a model
    that needs none: Home is read again, and offers it no longer."""
    model = _model(experiments=False)
    window = build_window()
    _shown(qt_app(), window)
    home = _home(window)
    assert home.experiment_button.isVisibleTo(home)
    typed_models._experiment(model)
    forget_asked()
    home.experiment_button.click()
    assert window.current_place()[0] == "home" and all_asked() == [], all_asked()
    assert not home.experiment_button.isVisibleTo(home) and home.first_focus() is home.choices[0]


# ── the steps ──
def test_step_1_offers_both_ways_and_the_steps_after_say_they_need_a_model(empty):
    """With no model the first step holds the two ways in the place of its form and cannot be applied; each step after it
    says one thing, that it needs a model, on its page and in the rail. A model saved lifts it."""
    window = build_window()
    window.go_to("inference", "model")
    screen = window.part("inference")
    page = screen.config_panel
    assert _facts(page) == [("lock", "Needs a model: type one, or import one.")]
    assert [button.text().replace("&", "") for button in page.ways_in.buttons] == [TYPE, IMPORT]
    assert page.none_block.isVisibleTo(page) and not page.form.isVisibleTo(page) and not page.foot.main_button.isEnabled()
    assert page.first_focus() is page.ways_in.buttons[0]
    for step in STEPS[1:]:
        after = _steps(screen)[step]
        assert _facts(after) == [("lock", "Needs a model: PRISM holds none. Type or import one in step 1, Model and "
                                          "options.")], step
        assert not after.foot.main_button.isEnabled(), step
    assert [(state.key, state.detail) for state in screen._states][1:] == [(step, "Needs a model") for step in STEPS[1:]]
    prior = screen.prior_panel
    assert prior.switch_button.isHidden()                  # no prior to load or to build yet
    assert prior.in_use_words() == ("", "Apply a model in step 1, then load a saved prior or build a new one.")
    page.ways_in.buttons[0].click()
    assert window.current_place() == ("models", "builder")
    _model()
    window._on_user_models_changed()
    window.go_to("inference", "model")
    assert page.none_block.isHidden() and page.form.isVisibleTo(page) and page.model_combo.currentText() == "FIRSTCELL"
    assert page.foot.main_button.isEnabled(), page.foot.reason.text()
    window.go_to("inference", "prior")
    assert not prior.switch_button.isHidden()


@pytest.mark.parametrize("driven", [True, False], ids=["a drive", "no drive"])
def test_step_5_asks_for_the_drives_phase_only_of_a_model_that_has_one(empty, driven):
    """With no model applied, step 5 reads its drives from the model step 1 opens on, one that came while PRISM was open
    too: with none, the row of the drive's phase is off the page, and there with one."""
    window = build_window()
    page = window.part("inference").infer_panel
    row = page.form.rows["drive_phase"]
    page.modes.set_value("recordings")
    row.set_shown(not driven)                  # as the page stood before the model came
    _model(rate="mu*x - x^3 + F" if driven else "mu*x - x^3", driven=driven)
    window._on_user_models_changed()
    window.go_to("inference", "infer")
    page.read_facts()
    assert row.is_shown() is driven


def test_the_rough_reports_page_closes_as_the_last_model_goes(empty, monkeypatch, tmp_path):
    """The rough report's page stands in step 1's place as the last model is deleted: step 1 then shows the two ways in, that
    page closed, with nothing raised; reading it again changes nothing, and a model that comes brings step 1's form back."""
    app = qt_app()
    used = typed_models._in_use(typed_models._saved("ONLYONE"), typed_models._experiment("ONLYONE"))
    window, page = used.window, used.screen.config_panel
    _shown(app, window)
    window.go_to("inference", "model")
    page.read_facts()
    page.rough_button.click()
    assert page.rough_open and page.rough_page.isVisibleTo(page)
    window.go_to("models", "list")
    _delete(window, monkeypatch, "ONLYONE", tmp_path / "bin")
    window.go_to("inference", "model")
    for _reading in range(2):
        page.read_facts()
        assert not page.rough_open and page.rough_page.isHidden() and page.back.isHidden()
        assert page.none_block.isVisibleTo(page) and page.form.isHidden()
        assert not page.foot.main_button.isEnabled() and page.first_focus() is page.ways_in.buttons[0]
        assert page.ways_in.buttons[0] in page.region_stops() and page.back not in page.region_stops()
    page._rough_asked = True                   # a run of its report refused once the model is gone: said, no page opened
    page._marked_elsewhere(Refusal("No such model.", field=next(iter(page.rough_page.form.rows))))
    assert not page.rough_open and page.rough_page.isHidden() and page.none_block.isVisibleTo(page)
    _model("ANOTHER")
    window._on_user_models_changed()
    window.go_to("inference", "model")
    page.read_facts()
    assert not page.rough_open and page.form.isVisibleTo(page) and page.none_block.isHidden()
    assert page.model_combo.currentText() == "ANOTHER" and page.rough_page.isHidden()


def test_from_nothing_to_the_start_of_a_training(empty, monkeypatch):
    """By keys alone, from an empty PRISM: the builder from Home, a model typed and saved, an experiment typed and saved, the
    first step applied, a prior built and a training started, whose own work is stood in for."""
    from core.gui.run.controller import controller
    from core.SBI import set_average, set_prior
    from tests._fixtures import _prior_artifact
    app = qt_app()
    window = build_window()
    _shown(app, window)
    with in_front(window):
        window.part("home").first_focus().setFocus()
        press(window, "Space")
        models = window.part("models")
        assert models.current_page() == "builder"
        builder = models.builder
        row = builder.variables[0]
        for field, text in ((builder.name_edit, "BYKEYS"), (row.name, "x"), (row.rate, "-k*x"), (row.noise, "d")):
            field.setFocus()
            field.selectAll()
            QTest.keyClicks(field, text)
        builder.read_now()
        builder.save_button.setFocus()
        press(window, "Space")
        assert registry.user_model_names() == ["BYKEYS"], _words(builder)
        forget_asked()
        builder.back_button.setFocus()
        press(window, "Space")
        assert models.current_page() == "list"
        next(button for button in models.findChildren(QAbstractButton)
             if button.accessibleName() == "Open the experiments of BYKEYS").setFocus()
        press(window, "Space")
        page = models.experiment
        assert models.current_page() == "experiment", _words(models)
        page.new_button.setFocus()
        press(window, "Space")
        assert page.draft.original is None and page.draft.model == "BYKEYS"
        page.name_edit.setFocus()
        page.name_edit.selectAll()
        QTest.keyClicks(page.name_edit, "firstset")
        page.read_now()
        page.save_button.setFocus()
        press(window, "Space")
        assert (config.experiments_folder("BYKEYS") / "firstset.json").is_file(), _words(page)
        press(window, "Alt+1")
        screen = window.part("inference")
        step1 = screen.config_panel
        assert window.current_place()[0] == "inference" and step1.model_combo.currentText() == "BYKEYS"
        step1.read_facts()
        step1.foot.main_button.setFocus()
        press(window, "Space")
        assert screen.session.draft is not None and screen.session.draft.model == "BYKEYS", _facts(step1)
        press(window, "Alt+2")
        step2 = screen.prior_panel
        step2.read_facts()
        build = StandIn(word="Prior build")
        monkeypatch.setattr(set_prior, "build_set_prior", build)
        step2.bounds_picker.combo.setFocus()
        press(window, "Down")
        step2.names.name.setFocus()
        QTest.keyClicks(step2.names.name, "bykeys")
        step2.read_facts()
        assert step2.foot.main_button.isEnabled(), _facts(step2)
        step2.foot.main_button.setFocus()
        press(window, "Space")
        assert build.started.wait(5)
        (cfg,), _settings = build.calls[-1]
        made = _prior_artifact(default_store(), cfg, name="bykeys").id
        build.release(default_store().load_prior(cfg, made))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert screen.session.inf_prior.id == made
        press(window, "Alt+3")
        step3 = screen.posterior_panel
        step3.read_facts()
        train = StandIn(word="Training")
        monkeypatch.setattr(set_average, "train_averaged_sets", train)
        step3.names.name.setFocus()
        QTest.keyClicks(step3.names.name, "bykeys_post")
        step3.read_facts()
        assert step3.foot.main_button.isEnabled(), _facts(step3)
        step3.foot.main_button.setFocus()
        press(window, "Space")
        assert train.started.wait(5), (_facts(step3), [one.sentence for one in all_asked()])
        (of, prior, _experiment), _settings = train.calls[-1]
        assert (of.model, prior.id) == ("BYKEYS", made)
        train.release(None)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        forget_asked()


# ── every part ──
@pytest.mark.parametrize("folder", ["none", "unreadable"])
def test_every_part_opens_with_no_models_folder(empty, folder):
    """With no folder of models at all, and with one that holds only what cannot be read, every part and every step opens;
    nothing is written where the models go."""
    if folder == "unreadable":
        (empty / "torn").mkdir(parents=True)
        (empty / "torn" / "TORN.json").write_text("{", encoding="utf-8")
        registry.load_user_models()
    def stands() -> "list | None":
        return sorted((str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in empty.rglob("*")) if (
            empty.exists()) else None

    before, window = stands(), build_window()
    for part, page in (("home", None), *(("inference", step) for step in STEPS), ("records", None), ("models", "list"),
                       ("models", "builder"), ("models", "experiment"), ("settings", None), ("help", None)):
        window.go_to(part, page) if page else window.go_to(part)
        assert window.current_place()[0] == part, (part, page)
    assert all_asked() == [] and stands() == before and (before is None) == (folder == "none")


def test_records_and_help_say_what_they_are_for_before_there_is_anything(empty):
    """Records with nothing in it says what each kind will hold and that a record is read without its model; Help opens with
    where to begin, and names each setting as its page does, with no field name of the program."""
    window = build_window()
    window.go_to("records")
    records = window.part("records")
    records.refresh()
    assert records.status.text() == ("No priors yet: each one built in step 2 of Parameter inference is kept here.")
    assert "It can be read here without its model." in records.detail.placeholderText()
    from core.artifacts import KIND_DIRS
    assert set(NONE_YET) == set(KIND_DIRS)
    text = window.part("help").viewer.toPlainText()
    assert text.startswith("Where to begin") and "PRISM comes with no model" in text
    assert "a record can be read there without its model" in text
    for word in ("SbiSession", "InferenceScreen", "tsnpe_obs", "n_samples", "sweep_iters", "bounds_source", "n_components"):
        assert word not in text, word
    for label in ("Experiment for training", "Statistic sets", "Bounds file, chosen or typed"):
        assert label in text, label


# ── a model that is not what it was ──
def test_a_changed_model_is_said_on_every_step_before_a_press(empty):
    """A model saved again with other equations while a prior and a posterior made with it are in use: steps 2 and 3 say it of
    their own record and can start; step 4 and the steps after it cannot, name the posterior and what differs; the way on
    from steps 2 and 3 is gone, Home does not offer to go on, and the rail marks the step. The model changed back
    to what it was lifts it all."""
    from core.artifacts.store import Loaded
    model = typed_models._saved("CHANGES")
    used = typed_models._in_use(model, typed_models._experiment(model))
    window, screen, record = used.window, used.screen, used.posterior.manifest
    folder = next(one.path for one in default_store().list("posterior"))

    class Held(Loaded):
        """The posterior as the store's loader holds one, its networks aside."""
        experiment, family, region = used.posterior.experiment, used.posterior.family, None

    screen.session.posterior = Held("posterior", record.id, record.name, record, folder)
    screen.refresh_gates()
    file = config.model_folder(model) / f"{model}.json"
    was = file.read_bytes()
    for page in (screen.prior_panel, screen.posterior_panel, screen.validate_panel):
        page.read_facts()
    assert not screen.outdated() and not screen.prior_panel.next_button.isHidden()
    doc = json.loads(was)
    doc["variables"][0]["drift"] = "-2*k*x"
    file.write_text(json.dumps(doc), encoding="utf-8")
    registry.load_user_models()
    window._on_user_models_changed()
    label = used.posterior.manifest.name or used.posterior.id
    for step, page in (("prior", screen.prior_panel), ("training", screen.posterior_panel)):
        said = [sentence for kind, sentence in _facts(page) if kind == "warn" and "is another one now" in sentence]
        assert len(said) == 1, (step, _facts(page))
        assert page.next_button.isHidden(), step
    for step in ("checks", "infer", "narrowing"):
        facts = _facts(_steps(screen)[step])
        stops = [sentence for kind, sentence in facts if kind == "lock" and label in sentence]
        assert len(stops) == 1 and "x" in stops[0] and "posterior" in stops[0], (step, facts)
        assert not _steps(screen)[step].foot.main_button.isEnabled(), step
    assert "3 sets are still to pass." in _words(screen.validate_panel)
    assert "Inference can be run now" not in _words(screen.validate_panel)
    states = {state.key: state for state in screen._states}
    assert states["training"].word.startswith("Attention") or states["training"].marker == "warn", states["training"]
    home = _home(window)
    assert "is another one now" in _words(home), _words(home)
    file.write_bytes(was)
    registry.load_user_models()
    window._on_user_models_changed()
    for page in (screen.prior_panel, screen.posterior_panel, screen.validate_panel):
        assert not any("is another one now" in sentence for _kind, sentence in _facts(page))
    assert screen.outdated() == {} and not screen.prior_panel.next_button.isHidden()
    assert screen.validate_panel.foot.main_button.isEnabled(), _facts(screen.validate_panel)
    assert "Inference can be run now; 3 sets are still to pass." in _words(screen.validate_panel)


def test_changed_units_are_said_until_step_1_is_applied_again(empty, monkeypatch):
    """The units of the model's file changed while a prior and a posterior are in use: every step says it, with which
    changed, and those after the first cannot start; step 1 can be applied again, which takes them."""
    model = typed_models._saved("INUNITS")
    used = typed_models._in_use(model, typed_models._experiment(model))
    window, screen = used.window, used.screen
    units = config.units_file(model)
    units.write_text(units.read_text(encoding="utf-8").replace("nm", "um"), encoding="utf-8")
    window.go_to("inference", "prior")
    for step in STEPS[1:]:
        page = _steps(screen)[step]
        stops = [sentence for kind, sentence in _facts(page) if kind == "lock" and "The units of the model INUNITS have changed"
                 in sentence]
        assert len(stops) == 1 and "um" in stops[0] and "nm" in stops[0], (step, _facts(page))
        assert not page.foot.main_button.isEnabled(), step
    step1 = screen.config_panel
    assert [kind for kind, sentence in _facts(step1) if "The units of the model INUNITS have changed" in sentence] == ["warn"]
    assert step1.foot.main_button.isEnabled(), step1.foot.reason.text()
    assert "Next: apply the model and options again" in _words(_home(window))
    choose(monkeypatch, other=True)
    step1.foot.main_button.click()
    forget_asked()
    assert screen.outdated() == {} and screen.session.posterior is None
    assert not any("have changed" in sentence for _kind, sentence in _facts(step1))


def test_trainings_are_not_averaged_with_a_model_that_is_another_one_now(empty, monkeypatch):
    """Two trainings ticked to average: the press is offered while the model in use is the one step 1 applied, and not once
    its units have changed, when the average could only be refused."""
    model = typed_models._saved("AVERAGED")
    screen = typed_models._in_use(model, typed_models._experiment(model)).screen
    page = screen.posterior_panel
    monkeypatch.setattr(page, "ticked", lambda: ["one", "other"])
    page.refresh_local_gates()
    assert page.average_button.isEnabled()
    units = config.units_file(model)
    units.write_text(units.read_text(encoding="utf-8").replace("nm", "um"), encoding="utf-8")
    screen.read_the_model()
    page.refresh_local_gates()
    assert "model" in screen.outdated() and not page.average_button.isEnabled()


# ── what a plan leaves out ──
def test_a_plan_with_no_experiment_is_held_to_the_one_the_list_opens_on(empty, tmp_path):
    """A model with no experiment named development: a plan that names statistic sets and no experiment is held to the
    experiment step 1 opens on, the first by name. That one records one variable, so a plan that reads the numbers between
    variables cannot be used, and says so before it fills anything."""
    model = typed_models._saved("NODEV")
    typed_models._experiment(model, name="alpha")
    names = [path.stem for path in sorted(config.experiments_folder(model).glob("*.json"))]
    assert "development" not in names
    from core.gui.session import opens_on
    assert opens_on(names) == names[0] and opens_on(["a", "development"]) == "development" and opens_on([]) == "development"
    window = build_window()
    window._on_user_models_changed()
    window.go_to("inference", "model")
    page = window.part("inference").config_panel
    assert page.model_combo.currentText() == model and page.experiment_choice.currentData() == names[0]
    page._screen.plans_folder = tmp_path / "plans"
    folder = page._plans_folder()
    folder.mkdir(parents=True)
    (folder / "one.txt").write_text("# Model and options\nsets = generic\n", encoding="utf-8")
    (folder / "pairs.txt").write_text("# Model and options\nsets = generic between\n", encoding="utf-8")
    for plan, problems in (("one", 0), ("pairs", 1)):
        page.plan_choice.before_opening()
        assert page.plan_choice.findData(plan) > 0
        page.plan_choice.setCurrentIndex(page.plan_choice.findData(plan))
        said = [line.text() for line in page.plan_problems if not line.isHidden()]
        assert len(said) == problems and not any("development" in one for one in said), (plan, said)


# ── closing with something typed ──
def _typed_on_both(window) -> tuple:
    """A name typed on the builder and, for a model there is, on the page of an experiment: the two pages."""
    models = window.part("models")
    models.builder.reset()
    models.builder.name_edit.setText("halftyped")
    models.experiment.begin("FIRSTCELL")
    models.experiment.name_edit.setText("halfset")
    return models.builder, models.experiment


def test_closing_with_something_typed_asks(empty, monkeypatch):
    """The window closed with something typed and not saved in the builder, on the page of an experiment, or on both, asks
    once, in the words the pages themselves ask with, naming what is there. The safe answer keeps PRISM open on the page
    that holds it; the other closes. With nothing typed, or as Windows ends the session, nothing is asked."""
    app = qt_app()
    _model()
    window = build_window()
    _shown(app, window)
    window.go_to("models", "builder")
    builder, experiment = _typed_on_both(window)
    experiment.begin("FIRSTCELL")
    window.go_to("home")
    assert not window.close() and window.isVisible()
    question = asked()
    assert (question.title, question.answers) == ("Not saved yet", ("Close without saving", "Go on with it"))
    assert question.sentence.replace("\u200b", "") == (
        "Your own models holds what you typed for HALFTYPED, which is not saved and goes if you close PRISM.")
    assert window.current_place() == ("models", "builder") and builder.name_edit.text() == "halftyped"
    forget_asked()
    _typed_on_both(window)
    assert not window.close()
    question, = all_asked()
    assert question.sentence.replace("\u200b", "") == (
        "Your own models holds what you typed for HALFTYPED and for the experiment halfset, neither of which is saved: both "
        "go if you close PRISM.")
    forget_asked()
    choose(monkeypatch, other=True)
    assert window.close() and not window.isVisible() and len(all_asked()) == 1
    forget_asked()
    for ending in (False, True):
        other = build_window()
        _shown(app, other)
        other.go_to("models", "builder")
        if ending:
            _typed_on_both(other)
        other._session_ending = ending
        assert other.close() and all_asked() == [], ending


# ── the words ──
def _window_words():
    """Every string of the window's code that is no docstring, as (file, line, words)."""
    root = Path(__file__).resolve().parents[1] / "core" / "gui"
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = {id(node.body[0].value) for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                yield path.name, node.lineno, node.value


def test_the_window_calls_a_set_of_recordings_a_set():
    """No sentence and no title of the window says design, but the one that tells an earlier PRISM's training, and the opening
    of the engine's own refusal, by which it is told from others; a word alone in lower case is a key of a record. No sentence says that PRISM ships a model, or names one it once did."""
    said = [(name, line, words) for name, line, words in _window_words()
            if re.search(r"\b[Dd]esigns?\b", words) and (" " in words.strip() or words[:1].isupper())]
    assert [(name, words) for name, _line, words in said] == [
        ("history.py", "it is a training of the design before sets of recordings, which the window no longer shows"),
        ("step_facts.py", "The design '{}'")], said
    named = [(name, line, words) for name, line, words in _window_words()
             if re.search(r"\bship(s|ped)?\b|hair ?bundle|nadrowski|\bhopf\b", words, re.I)]
    from core.gui.check_readings import TIMED_MODEL                # the model its times were measured on
    assert {(name, words) for name, _line, words in named} == {("check_readings.py", TIMED_MODEL)}, named


def test_the_three_sets_have_one_name_each():
    """The page of an experiment, the rows of step 4, its record's column in Records and step 5's list call the three sets
    of the pass rule by the same names."""
    from core.gui.check_catalogue import DESIGN_KEY, DESIGNS, set_entry
    from core.gui.widgets.artifact_table import _DESIGN_WORDS
    from core.Helpers import experiment_draft
    names = {name: set_entry(DESIGN_KEY.format(name)).name for name in DESIGNS}
    assert names == {"spontaneous-pair": "Two spontaneous recordings", "bench": "Your usual set", "largest": "The largest set"}
    assert {name: _DESIGN_WORDS[name] for name in DESIGNS} == names
    text = Path(experiment_draft.__file__).read_text(encoding="utf-8")
    assert all(f'"{words}"' in text for words in names.values())


# ── nothing is cut ──
def _overlaps(widget) -> list:
    """The labels and buttons in sight on ``widget`` that lie over one another, or whose words do not fit in them."""
    parts = [part for kind in (QLabel, QAbstractButton) for part in widget.findChildren(kind)
             if part.isVisible() and re.search(r"[A-Za-z0-9]", part.text()) and not part.visibleRegion().isEmpty()]
    boxes = [(part, part.visibleRegion().boundingRect().translated(part.mapTo(widget, QPoint(0, 0)))) for part in parts]
    wrong = []
    for at, (one, box) in enumerate(boxes):
        if isinstance(one, QLabel) and one.wordWrap():
            if one.heightForWidth(one.width()) > one.height() + 1:
                wrong.append(("cut", one.text()))
        elif one.sizeHint().width() > one.width() + 1:
            wrong.append(("cut", one.text()))
        for other, its in boxes[at + 1:]:
            if not one.isAncestorOf(other) and not other.isAncestorOf(one) and box.intersects(its):
                wrong.append(("over", one.text(), other.text()))
    return wrong


@pytest.mark.parametrize("size", [(1300, 820), (900, 600)])
def test_nothing_is_cut_on_the_pages_of_an_empty_prism(empty, size):
    """Home, the first two steps, Your own models and Home with a folder that cannot be read, at the size the window opens
    at and at its least: no word is cut and none lies over another."""
    app = qt_app()
    (empty / "a folder of a rather long name").mkdir(parents=True)
    (empty / "a folder of a rather long name" / "OTHER.json").write_text("{}", encoding="utf-8")
    window = build_window()
    for part, page in (("home", None), ("inference", "model"), ("inference", "prior"), ("models", "list")):
        window.go_to(part, page) if page else window.go_to(part)
        _shown(app, window, size)
        held = window.part(part) if part != "inference" else _steps(window.part(part))[page]
        assert _overlaps(held) == [], (part, page, _overlaps(held))
    window.hide()
