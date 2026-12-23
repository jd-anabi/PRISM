"""QSettings round-trips, layout geometry, and the hardware fields the old Config tab held. Split from
test_gui_progress.py; run directly: pytest tests/test_settings_persistence.py"""
"""Progress-rendering regression tests for the GUI.

THE BUG THESE LOCK DOWN
    tqdm redraws a bar at pos>0 as three writes -- '\\n'*pos, then '\\r'+frame, then '\\x1b[A'*pos
    (tqdm/std.py:1493-1497). The old stream reader split on terminators, so the frame (which is never
    terminated) stranded in its buffer and was flushed by the NEXT redraw's leading '\\n' -- i.e. as a
    LOG LINE. Every nested-bar redraw appended one row, so a training run buried the log pane under
    hundreds of bar snapshots.

    Today's training nested bars four deep (its rounds, its batches, the simulator's and the solver's),
    so this fired constantly.

Run:  pytest tests/test_settings_persistence.py
"""
import os
import tempfile
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # must precede any PySide6 import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")                                            # match the app (core/gui/__main__.py forces it)

import torch                                                      # noqa: E402
from tqdm import tqdm                                             # noqa: E402

from tests._fixtures import (build_inference, build_part, build_run_host, code_only,  # noqa: E402
                             experiment_trained_for, qt_app)
import contextlib                                                  # noqa: E402
import pytest                                                      # noqa: E402


def test_missing_picker_key_restores_to_default_not_blank():
    """A saved selection whose file is gone must leave the picker at its default, never blank it via
    setCurrentIndex(-1)."""
    from core.config import cells_folder
    from core.gui.widgets.artifact_picker import ArtifactPicker

    qt_app()
    picker = ArtifactPicker(cells_folder("HAIRBUNDLEGATINGSPRING3D"))
    picker.restore_key("hairbundlegatingspring3d/does_not_exist.txt")
    assert picker.combo.currentIndex() >= 0, "a stale key blanked the combo"
    picker.deleteLater()


def test_forms_grow_their_fields_and_numeric_boxes_have_a_floor():
    """Pins both halves of the 'input boxes are cut off' fix, across every form in every panel.

    Qt's Windows default is FieldsStayAtSizeHint: the field takes its size hint and stops, so numeric
    boxes rendered 3-6 characters wide and typing "0.033333" scrolled inside the box. Repo-wide there
    were ZERO setFieldGrowthPolicy calls over 18 QFormLayout sites. Asserting over discovered forms
    (not a fixed list) means a newly added form is covered too. The rebuilt pages lay their rows out in a form of
    their own and hold no QFormLayout; their numeric fields are held to the floor all the same.
    """
    from PySide6.QtWidgets import QFormLayout, QLineEdit
    from core.gui.widgets.labeled_inputs import FloatField, IntField

    qt_app()
    inference = build_inference()
    panels = [inference.infer_panel, inference.tsnpe_panel]
    forms = [f for p in panels for f in p.findChildren(QFormLayout)]
    bad = [f for f in forms
           if f.fieldGrowthPolicy() != QFormLayout.AllNonFixedFieldsGrow]
    assert not bad, f"{len(bad)}/{len(forms)} forms do not grow their fields"

    numbers = [w for p in panels for w in p.findChildren(QLineEdit) if isinstance(w, (FloatField, IntField))]
    assert numbers, "no numeric fields discovered — the test is not exercising anything"
    narrow = [w for w in numbers if w.minimumWidth() < 80]
    assert not narrow, \
        f"{len(narrow)} numeric field(s) have no usable minimum width (e.g. " \
        f"{narrow[0].minimumWidth()}px)"

def test_long_diagnostics_are_readable_without_horizontal_scrolling():
    """Panels emit long single-line diagnostics; the log pane must wrap them."""
    from PySide6.QtWidgets import QPlainTextEdit
    from core.gui.widgets.log_pane import LogPane

    qt_app()
    assert LogPane().lineWrapMode() == QPlainTextEdit.WidgetWidth, \
        "log pane still truncates long lines instead of wrapping them"

def test_the_memory_limit_is_remembered_per_computer_and_still_read_live(monkeypatch):
    """The memory limit is set in Settings and remembered for this computer, as text, when a change of it is accepted,
    and it comes back at the next launch: it belongs to the card, and a limit forgotten at every launch let a
    full-size generation die at batch 237.

    A PLAIN ASSIGNMENT IS ENOUGH, unlike every other knob the window offers. The sweep and flow fields had to become
    ARGUMENTS threaded into the stages, because a stage does `from .config import ...` and binds them at import, so
    writing to the constant is a silent no-op (an imported name is a snapshot).
    memory.vram_ceiling_gib() reads the module each time the planner asks, so this one takes effect, with no plumbing,
    and this test would catch it if that ever changed."""
    import socket
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from core import config as _cfg
    from core.SBI import memory as _memory
    from core.gui import memory_limit, settings as st
    from core.gui.screens.settings_screen import SettingsScreen

    monkeypatch.delenv(_memory.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    assert _cfg.SIM_VRAM_CEILING_GIB == 0.0, "it must default to no limit"
    screen = build_part(SettingsScreen, on_mode=lambda _mode: None)
    assert (screen.no_limit.isChecked(), screen.limit_field.text()) == (True, "")

    screen.limited.click()
    QTest.keyClicks(screen.limit_field, "6")
    assert _cfg.SIM_VRAM_CEILING_GIB == 0.0, "judged when editing ends, never on a keystroke"
    QTest.keyClick(screen.limit_field, Qt.Key_Return)
    assert _cfg.SIM_VRAM_CEILING_GIB == 6.0, "the field must assign the config constant"
    assert st.settings().value("computer/LAB-PC/memory_limit_gib") == "6"
    assert _memory.vram_ceiling_gib() == 6.0, "and the planner must read it live"
    # 2 GiB, not 6: the budget is a min() and the CPU branch of memory_budget_elements caps at 4 GiB, so a ceiling
    # above that would not bind and the assertion would prove nothing.
    memory_limit.set_memory_limit(2.0)
    saved_cap = _memory._BUDGET_CAP_ELEMENTS
    monkeypatch.setattr(_memory, "_BUDGET_CAP_ELEMENTS", None)        # the other term in the same min()
    assert _memory.sim_memory_budget_elements(torch.device("cpu"), torch.float32) == (2 * 2 ** 30) // 4, (
        "the ceiling must bind the budget the planner actually uses")
    monkeypatch.setattr(_memory, "_BUDGET_CAP_ELEMENTS", saved_cap)

    memory_limit.set_memory_limit(6.0)
    _cfg.SIM_VRAM_CEILING_GIB = 0.0                                 # as the next launch finds it
    memory_limit.apply_remembered()
    assert _cfg.SIM_VRAM_CEILING_GIB == 6.0, "the remembered limit did not come back"
    screen.no_limit.click()
    assert (_cfg.SIM_VRAM_CEILING_GIB, st.settings().value("computer/LAB-PC/memory_limit_gib")) == (0.0, "none")
    memory_limit.apply_remembered()
    assert _cfg.SIM_VRAM_CEILING_GIB == 0.0, "no limit is a choice remembered too"


@pytest.mark.parametrize("constant", (0.0, 4.0))
@pytest.mark.parametrize("raw, a_number", ((None, False), ("", False), (" ", False), ("6", True), ("6.5", True),
                                           ("6,5", False), ("abc", False), ("0", True), ("-2", True), ("nan", False),
                                           ("NaN", False), ("inf", False), ("-inf", False), ("Infinity", False),
                                           ("1e999", False), ("1e300", False), ("1e299", True)))
def test_the_limit_in_force_is_the_planners_own_answer_over_a_table_of_texts(constant, raw, a_number, monkeypatch):
    """What the window says is in force is what the planner will plan with, whatever the variable of the environment
    holds, and it says where that limit was set by the planner's own test of the variable: a number there counts, one
    the planner reads as no limit among them, and anything else is passed over, an infinity, a NaN and a number of GiB
    too large to count in bytes as a word is. Reading it logs nothing, though it is read at every draw of a page and
    the planner logs a warning at each call for a variable that is no number."""
    from core import config
    from core.SBI import memory
    from core.gui import memory_limit
    if raw is None:
        monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    else:
        monkeypatch.setenv(memory.VRAM_CEILING_ENV, raw)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", constant)
    said = []
    monkeypatch.setattr(memory.log, "warning", lambda *args, **kwargs: said.append(args))
    force = memory_limit.memory_limit_in_force()
    assert said == [], "reading the limit logged"
    planner = memory.vram_ceiling_gib()
    assert len(said) == (bool(raw and raw.strip()) and not a_number), (
        "the planner's own warning is what the reading must not repeat")
    assert force.gib == (planner if planner > 0 else None), (raw, constant)
    assert force.source == ("environment" if a_number else "setting" if constant > 0 else "none"), (raw, constant)
    assert force.raw == (raw or "")


def test_one_module_of_the_window_assigns_the_memory_limit():
    """The memory limit is the one setting a run reads from the configuration while it runs, and the window writes it
    in one place: no other file under the window's folder assigns the constant, imports it by name or names it in a
    string."""
    import ast
    gui = Path(__file__).resolve().parents[1] / "core" / "gui"
    found = []
    for path in sorted(gui.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            assigned = (isinstance(node, ast.Attribute) and node.attr == "SIM_VRAM_CEILING_GIB"
                        and isinstance(node.ctx, ast.Store))
            named = isinstance(node, ast.Constant) and node.value == "SIM_VRAM_CEILING_GIB"
            imported = isinstance(node, ast.alias) and node.name == "SIM_VRAM_CEILING_GIB"
            if assigned or named or imported:
                found.append(path.relative_to(gui).as_posix())
    assert sorted(set(found)) == ["memory_limit.py"], found


def test_a_limit_remembered_for_another_computer_is_not_applied(monkeypatch):
    """A settings file carried to another computer applies no limit there: the key holds the name of the computer it
    was set on. A computer with no name to give keeps its limit under a key of its own, and that key is no other
    computer's."""
    import socket
    from core import config
    from core.gui import memory_limit, settings as st

    def no_name():
        raise OSError("this computer has no name")

    written = st.settings()
    written.setValue("computer/OTHER-PC/memory_limit_gib", "6")
    written.setValue("computer/unnamed/memory_limit_gib", "3")
    written.sync()
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 0.0)
    assert memory_limit.stored_limit() == (None, True)
    memory_limit.apply_remembered()
    assert config.SIM_VRAM_CEILING_GIB == 0.0, "the limit of another computer was applied"
    memory_limit.set_memory_limit(2.5)
    assert memory_limit.stored_limit() == (2.5, True)
    kept = st.settings()
    assert (kept.value("computer/LAB-PC/memory_limit_gib"), kept.value("computer/OTHER-PC/memory_limit_gib"),
            kept.value("computer/unnamed/memory_limit_gib")) == ("2.5", "6", "3"), "the limit went under another key"
    monkeypatch.setattr(socket, "gethostname", no_name)
    assert memory_limit.computer() == ""
    assert memory_limit.stored_limit() == (3.0, True), "a computer with no name reads the key of no name"
    memory_limit.set_memory_limit(1.5)
    assert st.settings().value("computer/unnamed/memory_limit_gib") == "1.5"


@pytest.mark.parametrize("written", ("6,5", "abc", "", "0", "-2", "inf", "nan", "1e999", "1e300", "2e299"))
def test_a_remembered_limit_that_cannot_be_read_is_no_limit_and_says_so(written, monkeypatch):
    """A remembered limit edited by hand into what is no limit one can set is no limit: nothing is assigned, and
    Settings says so where it says what is in force. The file is written as a person writes it, so that the settings
    library reads the value as it reads such a line. Nothing is rewritten by reading it."""
    import socket
    from core import config
    from core.SBI import memory
    from core.gui import memory_limit, settings as st
    from core.gui.screens.settings_screen import SettingsScreen
    monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    path = Path(st.settings().fileName())
    held = f"[computer]\nLAB-PC\\memory_limit_gib={written}\n".encode("utf-8")
    path.write_bytes(held)
    assert memory_limit.stored_limit() == (None, False)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 2.5)
    memory_limit.apply_remembered()
    assert config.SIM_VRAM_CEILING_GIB == 2.5, "nothing is assigned"
    screen = build_part(SettingsScreen, on_mode=lambda _mode: None)
    assert screen.in_force.plain_text() == "In force: 2.5 GiB.", "the line says what is in force, whatever is held"
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 0.0)
    screen = build_part(SettingsScreen, on_mode=lambda _mode: None)
    assert screen.in_force.plain_text() == "The remembered limit could not be read; no limit is in force."
    assert screen.no_limit.isChecked(), "no limit is what is in force"
    monkeypatch.setenv(memory.VRAM_CEILING_ENV, "6.5")
    assert build_part(SettingsScreen, on_mode=lambda _mode: None).in_force.plain_text() == (
        "Set outside PRISM by PRISM_VRAM_CEILING_GIB = 6.5. It takes precedence; the remembered limit could not be read.")
    monkeypatch.delenv(memory.VRAM_CEILING_ENV)
    assert path.read_bytes() == held, "reading the limit wrote the file"
    memory_limit.set_memory_limit(6.0)
    assert memory_limit.stored_limit() == (6.0, True), "a new limit puts the file right"


def test_a_remembered_limit_of_none_and_no_key_at_all_are_no_limit_read(monkeypatch):
    """No key, and the word for no limit, are both no limit and neither is a limit that could not be read. Neither
    assigns anything as the program starts."""
    from core import config
    from core.gui import memory_limit, settings as st
    assert memory_limit.stored_limit() == (None, True)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 2.5)
    memory_limit.set_memory_limit(None)
    assert config.SIM_VRAM_CEILING_GIB == 0.0
    assert st.settings().value(f"computer/{memory_limit.computer()}/memory_limit_gib") == "none"
    assert memory_limit.stored_limit() == (None, True)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 2.5)
    memory_limit.apply_remembered()
    assert config.SIM_VRAM_CEILING_GIB == 2.5, "no limit assigns nothing"


def test_a_limit_as_large_as_the_planner_can_read_is_accepted(monkeypatch):
    """A value is too large when the planner cannot turn it into a count of bytes, and no sooner: what it can is a limit,
    in the field and in the file, and the planner takes it."""
    from core.SBI import memory
    from core.gui import memory_limit
    monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    assert memory_limit.judged("1e299", memory_limit.memory_limit_in_force()) == (1e299, "")
    memory_limit.set_memory_limit(1e299)
    assert memory_limit.stored_limit() == (1e299, True)
    assert memory.sim_memory_budget_elements(torch.device("cpu"), torch.float32) > 0


def test_put_many_writes_every_pair_and_answers_for_the_file(monkeypatch):
    """Every pair goes in one write. Pairs that cannot be gone through, or a file that refuses them, answer False and
    are said in the window's log; nothing is raised into what was being done."""
    import stat
    from core.gui import remembered, settings as st
    said = []
    monkeypatch.setattr(remembered.log, "warning", lambda *args: said.append(args))
    assert remembered.put_many([("here/one", "1"), ("here/two", "2")]) is True
    kept = st.settings()
    assert (kept.value("here/one"), kept.value("here/two"), said) == ("1", "2", [])

    def pairs():
        yield "here/three", "3"
        raise OSError("the pairs ran out")

    assert remembered.put_many(pairs()) is False
    assert len(said) == 1 and "the pairs ran out" in said[0][-1], said
    path = Path(st.settings().fileName())
    os.chmod(path, stat.S_IREAD)
    try:
        assert remembered.put_many([("here/four", "4")]) is False
        assert remembered.put("here/five", "5") is False
    finally:
        os.chmod(path, stat.S_IWRITE)
    assert len(said) == 3, said


@pytest.mark.parametrize("constant", ("not-a-number", None, -1.0))
def test_a_constant_that_is_no_limit_is_read_as_the_planner_reads_it(constant, monkeypatch):
    """The constant is read here as the planner reads it, and quietly: what is no number, nothing and a negative are no
    limit, and nothing is raised at a draw."""
    from core import config
    from core.SBI import memory
    from core.gui import memory_limit
    monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", constant)
    force = memory_limit.memory_limit_in_force()
    assert (force.gib, force.source, memory_limit.chosen()) == (None, "none", None), constant
    assert memory.vram_ceiling_gib() == 0.0


def test_the_free_vram_readout_does_not_use_mem_get_info():
    """⚠ The readout beside the ceiling must come from nvidia-smi, never torch.cuda.mem_get_info.

    That reading overstates free VRAM on Windows by roughly the size of the desktop -- measured
    15037 MiB against nvidia-smi's 5814 at the same instant -- and it is the number that
    green-lit the batch which killed the first chi retrain. Printing it next to a field whose entire
    purpose is to bound VRAM would hand the user the exact lie the field defends against."""
    from core.gui.panels import inference_tabs as it
    src = code_only(it._nvidia_smi_free_gib)
    assert "mem_get_info" not in src, "the readout must not use the optimistic driver reading"
    assert "nvidia-smi" in src, "the readout must come from nvidia-smi"
    got = it._nvidia_smi_free_gib()
    assert got is None or got >= 0.0, f"unexpected reading {got!r}"

def test_what_a_page_this_window_no_longer_has_wrote_is_read_by_nothing_and_left_as_it_was(monkeypatch):
    """A settings file an older PRISM wrote holds the groups of pages this window no longer has -- the effective
    temperature's two pages, the reduction map, the live simulation -- and their panels' layouts. The window opens over
    it, and every part is opened, as over a file without them: no box of any page shows a value of theirs; and closing
    the window, which writes what the parts opened remember, writes none of their keys and deletes none: each is in
    the file as it was, value for value."""
    from PySide6.QtCore import QByteArray, QSettings
    from PySide6.QtWidgets import QLineEdit
    from core.gui import keys
    from core.gui import settings as st
    from tests._fixtures import build_window
    qt_app()
    old = {"fdt/cell": "nadrowski/aaa_left_by_an_older_prism.txt", "fdt/n_freqs": "7731", "fdt/seed": "4242",
           "crossval/preset": "production", "crossval/s_lo": "0.5125",
           "reduction/cell": "nadrowski/aaa_left_by_an_older_prism.txt", "reduction/f0": "0.0731",
           "simulate/cell": "nadrowski/aaa_left_by_an_older_prism.txt", "simulate/t_obs": "12.75",
           "simulate/fps": "24", "layout/ReductionPanel/splitter": QByteArray(b"\x00\x00\x00\xff kept"),
           "layout/SimulatePanel/results": QByteArray(b"\x00\x00\x00\xff kept too")}
    held = st.settings()
    for key, value in old.items():
        held.setValue(key, value)
    held.sync()
    path = held.fileName()
    written = []
    kept = QSettings.setValue
    monkeypatch.setattr(QSettings, "setValue", lambda qs, key, value: (
        written.append(f"{qs.group()}/{key}" if qs.group() else key), kept(qs, key, value))[1])
    window = build_window()
    for place in keys.PARTS:
        window.go_to(place.key)
    shown = {box.text() for box in window.findChildren(QLineEdit)}
    assert not shown & {"7731", "4242", "0.5125", "0.0731", "12.75"}, "a page shows what a removed page wrote"
    window.close()
    assert not set(written) & set(old), f"the close wrote a removed page's key: {sorted(set(written) & set(old))}"
    after = QSettings(path, QSettings.IniFormat)
    assert {key: after.value(key) for key in old} == old, "a removed page's key was deleted or changed"


def test_the_written_keys_are_exactly_the_remembered_table(tmp_path, monkeypatch, typed_listed):
    """What the window writes of steps 1 to 3 into the settings file, each key at its moment and at no other: the model
    and the experiment for training as step 1 is applied; the bounds file and the prior as a prior's run returns it;
    the trainings to average and the time for each as a training starts, as the text of their numbers; the posterior
    as a training's run returns it; the mode, the posterior, and a simulated cell's file with its model and the design
    as an inference on a simulated cell starts, or the table of recordings as one on recordings starts, with the
    variables recorded for a posterior of several; the observation as its run returns it; the observation and the time
    for each of its trainings as a narrowing round starts, the time as the text of its number, and its posterior as
    its run returns it; and at each of these moments the plan last used with the model and when, blank with no plan in
    use. An identifiability report and a map write the posterior last checked, as every check of it does, and nothing of
    the choices they are run at; step 1's rough report writes nothing. Nothing is written as a choice is made or a
    button is pressed before a run starts, nor as a plan is filled; and closing writes the window's size and place and
    what Records keeps, never a key of the steps nor of the plans."""
    from types import SimpleNamespace
    from PySide6.QtCore import QSettings
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.gui import settings as st
    from core.gui.run.controller import controller
    from core.SBI import set_average, set_prior, set_records
    from tests._fixtures import TYPED_MODEL, build_run_host, build_window, typed_cfg, write_set_observation
    from tests._runs import Clock, StandIn, at, controller_on, running, turn_until
    app = qt_app()
    written = []
    kept = QSettings.setValue
    monkeypatch.setattr(QSettings, "setValue", lambda qs, key, value: (
        written.append(f"{qs.group()}/{key}" if qs.group() else key), kept(qs, key, value))[1])

    def at_the_moment():
        moment = sorted(set(written))
        written.clear()
        return moment

    typed = [f"plans/last_used/{TYPED_MODEL.lower()}", f"plans/last_used_at/{TYPED_MODEL.lower()}"]
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        controller_on(tmp_path, Clock(at(8, 12, 4)))
        window = build_window()
        for part in ("records", "inference"):
            window.part(part)
        screen = window.part("inference")
        first, prior_page, page = screen.config_panel, screen.prior_panel, screen.posterior_panel
        first.experiment_choice.setCurrentIndex(first.experiment_choice.findData("largest"))
        first.sets_choice.features_box.setChecked(True)
        assert at_the_moment() == [], "a choice of step 1 was written"
        first.fill_button.click()
        assert at_the_moment() == [], "a fill was written"
        first.foot.main_button.click()
        assert at_the_moment() == ["inference_sets/experiment", "inference_sets/model", *typed]
        assert [st.settings().value(key) for key in typed] == ["", ""], "a plan was remembered with none in use"
        prior_page.show_view("build")
        prior_page.bounds_picker.restore_key("master.txt")
        prior_page.names.name.setText("own_prior")
        prior_page.read_facts()
        built = StandIn(word="Prior build")
        monkeypatch.setattr(set_prior, "build_set_prior", built)
        monkeypatch.setattr(set_records, "load_training_prior", lambda _store, _cfg, ref: SimpleNamespace(
            kind="prior", id=ref, name="own_prior", manifest=None))
        prior_page.main_pressed()
        assert built.started.wait(5) and at_the_moment() == [], "a prior's build wrote as it started"
        built.release(SimpleNamespace(kind="prior", id="20261008T120000", name="own_prior", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == ["inference_sets/bounds", "inference_sets/prior", *typed]
        assert st.settings().value("inference_sets/prior") == "20261008T120000"
        with running(build_run_host()):
            page.names.name.setText("refused_while_live")
            page.main_pressed()                      # another run is live: nothing starts, and nothing is written
            assert at_the_moment() == [], "a training that did not start wrote its boxes"
        page.names.name.setText("retrain")
        page.form.rows["trainings"].widget.setText("4")
        page.read_facts()
        assert at_the_moment() == [], "the training's boxes were written as they were typed"
        trained = StandIn(word="Training")
        monkeypatch.setattr(set_average, "train_averaged_sets", trained)
        page._main_clicked()
        assert trained.started.wait(5), page.foot.reason.text()
        assert at_the_moment() == ["inference_sets/trainings", "inference_sets/wall_s", *typed]
        held = st.settings()
        assert (held.value("inference_sets/trainings"), held.value("inference_sets/wall_s")) == (
            "4", "21600.0"), "the training's numbers were not written as their text"
        trained.release(SimpleNamespace(kind="posterior", id="20261008T125000", name="retrain", region=None,
                                        experiment=experiment_trained_for(),
                                        manifest=SimpleNamespace(body={"mode": "sets"}, parents={}, created=None)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == ["inference_sets/posterior", *typed]
        # an inference on a simulated cell, with a posterior on sets of recordings in use
        from core import cli
        from core.SBI import set_inference
        screen.session.posterior = SimpleNamespace(kind="posterior", id="20261008T125000", name="retrain",
                                                   experiment=experiment_trained_for(),
                                                   region=None, manifest=SimpleNamespace(body={"mode": "sets"},
                                                                                         parents={}, created=None))
        screen.refresh_gates()
        monkeypatch.setattr(cli, "validate_gt_file", lambda cfg, path: [])
        inferred = screen.infer_panel
        window.go_to("inference", "infer")
        inferred.modes.set_value("cell")
        inferred.read_facts()                        # the typed model's cells listed
        inferred.cell_picker.restore_key("master_spont_tier1.txt")
        inferred.names.other_name.setText("cell_a")
        inferred.read_facts()
        assert at_the_moment() == [], "Inference's choices were written as they were made"
        inference = StandIn(word="Inference")
        monkeypatch.setattr(set_inference, "infer_cell_sets", inference)
        monkeypatch.setattr(set_inference, "load_set_observation", lambda _store, _cfg, ref: SimpleNamespace(
            kind="observation", id=ref, name="cell_a", manifest=SimpleNamespace(body={"mode": "sets"}, created=None),
            recordings=()))
        inferred._main_clicked()
        assert inference.started.wait(5), inferred.foot.reason.text()
        assert at_the_moment() == ["inference_sets/infer/cell", "inference_sets/infer/cell_model",
                                   "inference_sets/infer/design", "inference_sets/infer/mode",
                                   "inference_sets/posterior", *typed]
        assert st.settings().value("inference_sets/infer/cell_model") == TYPED_MODEL
        inference.release(SimpleNamespace(kind="inference", id="20261008T140001", name="", results={},
                                          manifest=SimpleNamespace(parents={"observation": "20261008T140000"},
                                                                   created=None)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == ["inference_sets/observation", *typed], (
            "an inference's end wrote what it started with again, or not the observation that came into use")
        assert st.settings().value("inference_sets/observation") == "20261008T140000"
        # an inference on recordings: the bench experiment written to a folder of the test's own
        import numpy as np
        from core import config, experiments
        monkeypatch.setattr(config, "bench_experiments_folder", lambda model: tmp_path / "bench" / str(model).lower())
        screen.session.posterior.experiment = experiments.read_experiment(
            config.experiments_folder(TYPED_MODEL) / "development.json")
        inferred.modes.set_value("recordings")
        groups = inferred.groups
        files = {}
        for name, seed in (("quiet", 1), ("tone", 2)):
            files[name] = tmp_path / f"{name}.npy"
            np.save(files[name], 3.0 + np.random.default_rng(seed).normal(0.0, 0.5, 2000))
        groups.spontaneous.table.rows()[0].path.set_value(str(files["quiet"]))
        drive = groups.add_drive(1)
        drive.frequencies[0].setText("31.64")
        drive.amplitudes[0].setText("2e-12")
        drive.table.rows()[0].path.set_value(str(files["tone"]))
        inferred.every.setText("1")
        inferred.names.other_name.setText("bench_a")
        inferred.read_facts()
        assert at_the_moment() == [], "the table was written as it was filled"
        on_recordings = StandIn(word="Inference")
        monkeypatch.setattr(set_inference, "infer_sets", on_recordings)
        inferred._main_clicked()
        assert on_recordings.started.wait(5), inferred.foot.reason.text()
        assert at_the_moment() == ["inference_sets/infer/mode", "inference_sets/infer/recordings",
                                   "inference_sets/posterior", *typed]
        assert st.settings().value("inference_sets/infer/mode") == "recordings"
        on_recordings.release(SimpleNamespace(kind="inference", id="20261008T143001", name="", results={},
                                              manifest=SimpleNamespace(parents={"observation": "20261008T143000"},
                                                                       created=None)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == ["inference_sets/observation", *typed]
        assert st.settings().value("inference_sets/observation") == "20261008T143000"
        # an inference with a posterior of two variables, one of them recorded
        trained_for = screen.session.posterior.experiment
        both = experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / "development-two.json")
        screen.session.posterior.experiment, screen.session.posterior.family = both, both.family
        screen.refresh_gates()
        inferred.modes.set_value("cell")
        inferred.names.other_name.setText("cell_c")
        inferred.variables.boxes["p"].setChecked(False)
        inferred.read_facts()
        assert at_the_moment() == [], "a tick of the variables recorded was written as it was made"
        of_one = StandIn(word="Inference")
        monkeypatch.setattr(set_inference, "infer_cell_sets", of_one)
        inferred._main_clicked()
        assert of_one.started.wait(5), inferred.foot.reason.text()
        assert at_the_moment() == ["inference_sets/infer/cell", "inference_sets/infer/cell_model",
                                   "inference_sets/infer/design", "inference_sets/infer/mode",
                                   "inference_sets/infer/variables", "inference_sets/posterior", *typed]
        assert st.settings().value("inference_sets/infer/variables") == '{"of": ["x", "p"], "recorded": ["x"]}'
        of_one.release(SimpleNamespace(kind="inference", id="20261008T144001", name="", results={},
                                       manifest=SimpleNamespace(parents={"observation": "20261008T144000"},
                                                                created=None)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == ["inference_sets/observation", *typed]
        screen.session.posterior.experiment = trained_for
        screen.refresh_gates()
        # the identifiability report and the map, from the Checks step's page, and step 1's rough report
        from core.SBI import local_map, set_report
        checks = screen.validate_panel
        window.go_to("inference", "checks")
        checks.read_facts()
        checks.open_check("report")
        held = checks.report_page
        held.report_form.rows["threshold"].widget.setText("0.7")
        held.report_form.rows["design"].widget.boxes["largest"].setChecked(False)
        held.map_form.rows["prior_draws"].widget.setText("2")
        checks.read_facts()
        assert at_the_moment() == [], "the report's choices were written as they were made"
        for module, stage, button in ((set_report, "report_sets", held.run_button),
                                      (local_map, "map_sets", held.map_button)):
            running_now = StandIn(word="Check")
            monkeypatch.setattr(module, stage, running_now)
            button.click()
            assert running_now.started.wait(5), stage
            assert at_the_moment() == ["inference_sets/posterior"], stage
            running_now.release(SimpleNamespace(kind="diagnostic", id="20261008T145001", name="", results={},
                                                manifest=SimpleNamespace(parents={}, body={}, created=None)))
            turn_until(app, lambda: not controller().is_live(), 10.0)
            assert at_the_moment() == [], stage
        window.go_to("inference", "model")
        first.read_facts()
        first.rough_button.click()
        rough = first.rough_page
        assert rough.form.rows["bounds"].value() == "master.txt"
        rough.form.rows["bounds"].widget.setCurrentIndex(rough.form.rows["bounds"].widget.findData("master_tier1.txt"))
        rough.form.rows["prior_draws"].widget.setText("2")
        first.read_facts()
        roughly = StandIn(word="Check")
        monkeypatch.setattr(local_map, "rough_sets", roughly)
        rough.run_button.click()
        assert roughly.started.wait(5) and at_the_moment() == [], "a rough report wrote a choice"
        roughly.release(SimpleNamespace(kind="diagnostic", id="20261008T146001", name="", results={},
                                        manifest=SimpleNamespace(parents={}, body={}, created=None)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == []
        assert st.settings().value("inference_sets/bounds") == "master.txt"
        first.back.click()
        # a narrowing round on sets of recordings, from the posterior on sets of recordings in use
        from core.SBI import set_rounds
        narrowed = screen.tsnpe_panel
        observed = write_set_observation(default_store(), typed_cfg(), name="cell_b")
        window.go_to("inference", "narrowing")
        narrowed.read_facts()
        narrowed.obs_picker.restore_key(observed)
        narrowed.names.name.setText("retrain_round1")
        narrowed.form.rows["pass_rows"].widget.setText("4096")
        narrowed.form.rows["wall_s"].widget.set_value(7200)
        narrowed.read_facts()
        assert at_the_moment() == [], "the round's choices were written as they were made"
        rounds = StandIn(word="Narrowing round")
        monkeypatch.setattr(set_rounds, "round_sets", rounds)
        monkeypatch.setattr(set_inference, "load_set_observation", lambda _store, _cfg, ref: SimpleNamespace(
            kind="observation", id=ref, name="cell_b", manifest=SimpleNamespace(body={"mode": "sets"}, created=None),
            recordings=()))
        narrowed._main_clicked()
        assert rounds.started.wait(5), narrowed.foot.reason.text()
        assert at_the_moment() == ["inference_sets/round/observation", "inference_sets/round/wall_s", *typed]
        held = st.settings()
        assert [held.value(f"inference_sets/round/{key}") for key in ("observation", "wall_s")] == [
            observed, "7200.0"], "the round's choices were not written as they started"
        rounds.release(SimpleNamespace(kind="posterior", id="20261008T150000", name="retrain_round1", region=None,
                                       experiment=experiment_trained_for(),
                                       manifest=SimpleNamespace(body={"mode": "sets"}, parents={}, created=None)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert at_the_moment() == ["inference_sets/posterior", *typed], (
            "the narrowed posterior that came into use was not remembered as the set posterior last in use")
        assert st.settings().value("inference_sets/posterior") == "20261008T150000"
        window._save_state()
        closing = at_the_moment()
        groups = {key.split("/")[0] for key in closing}
        assert "window/geometry" in closing
        assert groups <= {"window", "artifacts"}, sorted(groups)



# ── the shared test helpers ──────────────────────────────────────────────────────────────────────
def test_code_only_strips_docstrings_and_comments_at_every_depth_and_accepts_a_module():
    """The AST pins forbid words that the docstrings EXPLAINING the rule necessarily contain, so the
    helper must drop every docstring -- nested functions and classes too, not only the outermost one
    (test_nav_and_gating's local _stripped dropped only that) -- and comments, which ast.unparse never
    carries. One helper for the four copies the suites grew (two _strip_docstrings, _code_only,
    _unparsed); and it takes a module, so no pin re-reads a module's file by hand."""
    from tests._fixtures import code_only

    def outer():
        """DOCSTRING_OUTER says forbidden_word"""
        # COMMENT says forbidden_word
        def inner():
            """DOCSTRING_INNER says forbidden_word"""
            return "kept_string"

        class K:
            """DOCSTRING_CLASS says forbidden_word"""

        return inner, K

    src = code_only(outer)
    for gone in ("DOCSTRING_OUTER", "DOCSTRING_INNER", "DOCSTRING_CLASS", "COMMENT", "forbidden_word"):
        assert gone not in src, src
    assert "kept_string" in src and "def inner" in src and "class K" in src, src

    from core.gui import settings as st
    mod = code_only(st)
    assert "def use_ini_file(" in mod and "One QSettings store" not in mod, mod[:200]


@pytest.fixture(scope="module")
def _panel_built_at_module_scope(tmp_path_factory):
    """A panel built at MODULE scope. pytest sets module fixtures up before the function-scoped ones, so this runs with
    whatever settings path the SESSION left -- the case a function-only isolation misses. It hands the
    tests the panel, the path it saw, and the session's temp root for the test to check against, and
    lets go of the panel when the module ends, by its own deferred delete, so that it outlives the
    module in no set a run locks."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from core.gui import settings as st
    qt_app()
    seen = st._override_path
    # A bare page that every run locks and frees, as every page of the window is; it reads the settings as a page's
    # own __init__ ends by doing. A step of the inference screen would not do: one outside its screen has no session,
    # and the end of every run in this module, which frees each page still enrolled, would fail on it.
    panel = build_run_host()
    panel.restore_settings(st.settings())
    yield panel, seen, tmp_path_factory.getbasetemp()
    panel.deleteLater()
    QCoreApplication.sendPostedEvents(panel, QEvent.DeferredDelete)


def test_a_module_scoped_fixture_reads_the_session_ini_and_never_the_real_one(_panel_built_at_module_scope):
    """The settings location is never the real PRISM.ini during a test process, AT ANY FIXTURE
    SCOPE. The old per-test redirect (_temp_settings) covered a test body only; a panel built
    by a module fixture was set up before it and read the developer's last session -- the same
    restore-wins-over-config mechanism that cost a ~5-day run on 2026-08-19, now with the answer
    depending on which test ran first. Two paths are asserted: the one the module fixture saw (the
    session file, tests/conftest.py::_settings_home) and the one this body sees (its own fresh file,
    _isolated_settings); both under the session temp, neither the user-scope file, and the fresh one
    not yet on disk -- QSettings creates it, and an empty file is not the same thing as no file."""
    from PySide6.QtCore import QSettings
    from core.gui import settings as st

    _panel, seen, basetemp = _panel_built_at_module_scope
    real = Path(QSettings(QSettings.IniFormat, QSettings.UserScope, st.ORG, st.APP).fileName()).resolve()
    assert seen is not None, "a module-scoped fixture built its panel against the real PRISM.ini"
    assert Path(seen).name == "prism.ini" and Path(seen).resolve() != real, seen
    assert basetemp in Path(seen).parents, f"{seen} is not under the session temp {basetemp}"
    now = st._override_path
    assert now is not None and now != seen and basetemp in Path(now).parents, now
    assert not Path(now).exists(), "the per-test file must not exist until Qt writes it"


def test_no_suite_points_the_settings_back_at_the_real_ini():
    """The teardown of every per-test redirect used to be a bare `use_ini_file` call with no path --
    and no path IS the real file. Under the session fixture that call would hand the next
    module-scoped fixture the developer's PRISM.ini, so the suites may not contain that call at all:
    tests/conftest.py alone resets the path, once, at session end, after asserting the real file's
    bytes are unchanged. The needle is assembled so this file does not match itself."""
    needle = "use_ini_file(" + "None)"
    here = Path(__file__).resolve().parent
    offenders = sorted(p.name for p in here.glob("test_*.py") if needle in p.read_text(encoding="utf-8"))
    assert offenders == [], f"these suites redirect the settings to the real PRISM.ini: {offenders}"


def test_the_check_of_the_real_settings_folder_sees_a_path_come_or_go_at_any_depth(tmp_path):
    """The session fixture of tests/conftest.py (_settings_home) lists the folder that holds the real settings
    file as the run begins and checks it as the run ends, through the two functions of tests/_settings_folder.py:
    whatever the window writes beside its settings file goes beside the test's own during a test, and one left
    beside the real file would be read by the next launch. Tried on a folder of this test's own: unchanged, it
    passes; a file left beside the settings file, one left in a folder beside it, the file itself taken away,
    and a folder made where there was none each fail it. And the fixture lists the real file's own folder at
    both ends with those two functions, the listing before the run and the check after it, which only the reading of
    its source can show."""
    import ast
    from tests import _settings_folder

    folder = tmp_path / "PRISM"
    (folder / "runs").mkdir(parents=True)
    (folder / "PRISM.ini").write_text("", encoding="utf-8")
    held = _settings_folder.listing(folder)
    _settings_folder.check_kept(folder, held)
    for left in (folder / "PRISM.lock", folder / "runs" / "one.log"):
        left.write_text("", encoding="utf-8")
        with pytest.raises(AssertionError, match="the suite changed what the real settings folder") as failed:
            _settings_folder.check_kept(folder, held)
        assert repr(str(left)) in str(failed.value), f"the check did not name {left}: {failed.value}"
        left.unlink()
    (folder / "PRISM.ini").unlink()
    with pytest.raises(AssertionError, match="the suite changed what the real settings folder") as failed:
        _settings_folder.check_kept(folder, held)
    assert repr(str(folder / "PRISM.ini")) in str(failed.value), f"the check did not name the file: {failed.value}"
    none = tmp_path / "none"
    _settings_folder.check_kept(none, _settings_folder.listing(none))
    none.mkdir()
    with pytest.raises(AssertionError, match="the suite changed what the real settings folder"):
        _settings_folder.check_kept(none, None)

    tree = ast.parse((Path(__file__).parent / "conftest.py").read_text(encoding="utf-8"))
    home, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_settings_home"]
    said = {ast.unparse(node) for node in ast.walk(home) if isinstance(node, (ast.Assign, ast.Call))}
    assert {"folder = real.parent", "held = _settings_folder.listing(folder)",
            "_settings_folder.check_kept(folder, held)"} <= said, (
        "the session no longer lists the real settings file's folder as it begins and checks it as it ends")
    at = {ast.unparse(node): number for number, node in enumerate(home.body)}
    yielded, = [number for number, node in enumerate(home.body)
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Yield)]
    assert (at.get("held = _settings_folder.listing(folder)", len(home.body)) < yielded
            < at.get("_settings_folder.check_kept(folder, held)", -1)), (
        "the session no longer lists the real settings file's folder before the run and checks it after")


def test_each_builder_returns_a_new_widget_at_every_call_and_keeps_none(monkeypatch):
    """The suites reach a window, a part, the inference screen, a bare run host and a step of the look through
    five plain functions of tests/_fixtures.py, so a constructor's arguments are written once. Three
    things make them safe under tests that build twice to stand for a relaunch, or build after a
    patch, after a settings write or inside ``use_store``: each call builds anew, at the moment of
    the call; the helpers keep nothing they built, and the record of tests/_built.py holds each
    only until its test ends, when a fixture lets it go (the test below); and the
    inference builder does what it is handed and no more -- it assigns the session, installs the
    configuration, and refreshes no gate."""
    from core.gui.main_window import MainWindow
    from core.gui.panels.inference.config_tab import ConfigPanel
    from core.gui.panels.inference.step_page import StepPage
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.screens.inference_screen import InferenceScreen
    from core.gui.session import SbiSession
    from tests import _fixtures
    from tests._fixtures import (build_inference, build_part, build_run_host, build_step_page, build_window,
                                 run_host_class)

    def kept(widget):
        held = []
        for name, value in vars(_fixtures).items():
            inside = (value.values() if isinstance(value, dict)
                      else value if isinstance(value, (list, tuple, set, frozenset)) else ())
            if value is widget or any(item is widget for item in inside):
                held.append(name)
        return held

    first, second = build_part(InferPanel, screen=None), build_part(InferPanel, screen=None)
    assert type(first) is InferPanel and type(second) is InferPanel and first is not second
    step = build_part(ConfigPanel, screen=None)
    assert type(step) is ConfigPanel and step._screen is None

    # The constructor's own refreshes are counted where the constructor returns, apart from the
    # builder: a count read through the builder would take a refresh the builder made on every
    # call for the constructor's, and could not refuse it.
    refreshed, installed, as_constructed = [], [], []
    real_refresh, real_init = InferenceScreen.refresh_gates, InferenceScreen.__init__
    monkeypatch.setattr(InferenceScreen, "refresh_gates",
                        lambda self: (refreshed.append(self), real_refresh(self))[1])

    def counting_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        as_constructed.append(len(refreshed))

    monkeypatch.setattr(InferenceScreen, "__init__", counting_init)
    plain = build_inference()
    assert type(plain) is InferenceScreen and len(as_constructed) == 1 and as_constructed[-1] >= 1
    assert len(refreshed) == as_constructed[-1], "the builder refreshed the gates itself"
    session = SbiSession(cfg=object(), inf_prior=object())
    held = build_inference(session=session)
    assert held.session is session and held is not plain and len(as_constructed) == 2
    assert len(refreshed) == as_constructed[-1], "the builder refreshed the gates itself"
    monkeypatch.setattr(_fixtures, "install_config", lambda screen, cfg: installed.append((screen, cfg)))
    cfg = object()
    built = build_inference(cfg=cfg)
    assert installed == [(built, cfg)] and len(as_constructed) == 3
    assert len(refreshed) == as_constructed[-1], "the builder refreshed the gates itself"
    assert "refresh_gates" not in code_only(build_inference), \
        "the builder leaves the gates to the test that builds with it"

    page, another = build_step_page(), build_step_page()
    assert isinstance(page, StepPage) and type(page).__name__ == "_Page" and page is not another
    assert page._screen is not another._screen and page._screen.panels()[2] is page
    assert type(build_step_page(type(page))) is type(page)
    host, other, bare = build_run_host(), build_run_host(), run_host_class()
    assert isinstance(host, bare) and type(host) is not bare and host is not other
    assert type(host).__name__ == type(other).__name__ == "P", "a bare run host is not known by its name"
    assert type(build_run_host(bare)) is bare

    window, again = build_window(), build_window()
    assert type(window) is MainWindow and type(again) is MainWindow and window is not again

    for widget in (first, second, step, plain, held, built, page, another, host, other, window, again):
        assert kept(widget) == [], f"tests/_fixtures.py keeps what it built: {kept(widget)}"


# What the first turn of the test below made, kept for its second turn as a test that wanted its window to
# outlive it would keep one; and what one part of it saw as it went: the settings file in force, and whether
# that turn's drawing record was still unread; and a weak reference to a part it made and dropped.
_MADE_IN_THE_FIRST_TURN: list = []
_SEEN_AS_IT_WENT: list = []
_DROPPED_IN_THE_FIRST_TURN: list = []


@pytest.mark.parametrize("turn", ["builds", "after"])
def test_a_window_a_builder_made_is_gone_after_its_test(turn, _panel_built_at_module_scope):
    """A window, a part, the inference screen, a bare run host of either kind and a step of the look that a test made
    through the builders are deleted when that test ends, though something still holds them
    (tests/conftest.py::_built_widgets_let_go): left alive, each would be dressed again by every later change of
    sheet, style or font on the one application. The first turn builds one of each and keeps them in this
    module's list, beside a part it deletes itself, which the fixture must pass over; the second turn, the next
    test of the run, finds them deleted, and none of the panels among them left in the set of panels a run
    locks, though this module's list still holds them, as a run's own signals hold a panel that ran something.
    They go by their own deferred delete and never by a close, which writes settings, so the first turn's
    settings file was never written. They go while that file, and the room the turn left for the window's
    layout, are still in force and before the turn's drawing record is read, which one part notes as it goes:
    the fixture's place in the teardown order comes from the three fixtures it names, and nothing else holds
    it. The record holds what was built until the test ends, so a part the test itself dropped is still there
    until then, and goes with the rest on the window's thread: let go of by the collector of cycles, which runs on
    whichever thread is running Python when its turn comes, a window dropped by a test was deleted on a run's worker,
    and the process ended without a word. The part dropped here is held in a cycle of its own, as a window is, so it
    is gone at the second turn only because the record's end collects after its deletes. The panel a
    fixture of this module built is no test's own, and it is still there, still in the set. The two turns run
    together, in this order, in one process: the second alone always fails."""
    import shiboken6
    import weakref
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QWidget
    from core.gui import design, reported
    from core.gui import settings as st
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.panels.run_host import RunHost
    from tests._fixtures import build_step_page, build_window, run_host_class

    module_panel = _panel_built_at_module_scope[0]
    if turn == "builds":
        gone = build_part(InferPanel, screen=None)
        gone.deleteLater()
        QCoreApplication.sendPostedEvents(gone, QEvent.DeferredDelete)
        dropped = build_part(QWidget)
        dropped.me = dropped                 # a cycle: only a collection lets it go
        alone = weakref.ref(dropped)
        del dropped
        assert alone() is not None, "the record let go of a part its test dropped before the test ended"
        _DROPPED_IN_THE_FIRST_TURN[:] = [alone]
        watched = build_part(QWidget)
        reported.COUNTS["unread"] = 0        # a mark the drawing check takes away once it has read the record
        watched.destroyed.connect(lambda *_: _SEEN_AS_IT_WENT.extend(
            [st._override_path, "unread" in reported.COUNTS, design._room]))
        _MADE_IN_THE_FIRST_TURN[:] = [build_window(), build_part(InferPanel, screen=None), build_inference(),
                                      build_run_host(), build_run_host(run_host_class()), build_step_page(), watched,
                                      gone, st._override_path]
        assert [shiboken6.isValid(widget) for widget in _MADE_IN_THE_FIRST_TURN[:8]] == [True] * 7 + [False]
        design.set_room((1366, 728))         # the room this turn leaves in force, as a window it built would
        return
    assert len(_MADE_IN_THE_FIRST_TURN) == 9, (
        "the first turn did not run before this one: the two turns run together, in this order, in one process")
    *made, _deleted_by_the_test, written = _MADE_IN_THE_FIRST_TURN
    dropped, = _DROPPED_IN_THE_FIRST_TURN
    _DROPPED_IN_THE_FIRST_TURN.clear()
    assert dropped() is None, "a part its test dropped outlived the test"
    seen = list(_SEEN_AS_IT_WENT)
    _MADE_IN_THE_FIRST_TURN.clear()
    _SEEN_AS_IT_WENT.clear()
    assert [shiboken6.isValid(widget) for widget in made] == [False] * 7, (
        "a widget a builder made outlived the test that built it")
    assert [panel for panel in RunHost._instances if not shiboken6.isValid(panel)] == [], (
        "a deleted panel is still among the panels a run locks")
    assert seen == [written, True, (1366, 728)], (
        "what the builders made went after the test's own settings file or room was put back, or after its "
        "drawing record was read")
    assert not Path(written).exists(), "a window was closed, or a widget's deletion wrote settings, when its test ended"
    assert shiboken6.isValid(module_panel), "the end of a test deleted what a fixture of wider scope built"
    assert module_panel in RunHost._instances, "the end of a test took a living panel out of the set a run locks"


def test_no_suite_builds_a_window_a_part_or_a_step_by_hand():
    """Every window, part, step and bare run host a suite needs comes from the builders of
    tests/_fixtures.py. Parsed, not searched: a class named in prose, or handed to a builder, is not
    a construction. Refused in every file of this folder but that one: a call of a window class
    (also through an expression that names one, as a lookup in a dict of classes), a local subclass
    of a window class, and a call of build_app, which whole_program alone
    makes. A class called through a variable is not seen here; the builders take the class as an
    argument, so no suite has a reason to hold one and call it."""
    import ast
    built = {"MainWindow", "InferenceScreen", "ModelBuilderScreen", "ExperimentScreen", "TypedPage", "ArtifactScreen", "ConfigPanel", "PriorPanel",
             "PosteriorPanel", "ValidatePanel", "InferPanel", "TSNPEPanel",
             "HomeScreen", "SettingsScreen", "Shell", "HelpScreen",
             "ModelsScreen", "PartError", "RunView", "StepPage"}
    # The list is kept closed over the program. Every class with a base that a file of the window's own
    # folder, of its screens, of its panels or of its runs defines under a public name is named above, or here among
    # those a suite still builds itself, or among the classes of the window's folder that are no window,
    # part or step. So a class a later change adds, or a folder it adds beside the window's, fails here
    # until it is placed.
    by_hand_still = set()                    # none today
    no_window = {"Place", "Claim", "WorkerCancelled", "PrismStyle", "FocusRing",
                 "FocusFollower", "Appearance", "WorkerSignals", "Worker", "RunController", "LossCurve",
                 "FigureNotShown", "SessionWatch", "LoadChain",
                 # a design's block on the Checks page, its result page and the lines that page opens with, which the
                 # page builds inside itself
                 "DesignBlock", "DesignPage", "SubsetLines",
                 # the identifiability report's page and the rough report's, which their steps build inside themselves
                 "ReportPage", "RoughPage",
                 # a model's row on the list of Your own models, which that part builds inside itself
                 "ModelRow",
                 # the rows of the page a model is typed on, their choices of a unit and of a start, and its tables of
                 # numbers, which that page builds inside itself
                 "VariableRow", "ExpressionRow", "DriveRow", "ConstantRow", "UnitChoice", "StartField", "NumberTable",
                 # the tables of rows both typed pages have, and the rows of the page an experiment is typed on, with the
                 # sets it shows beside them, which that page builds inside itself
                 "Rows", "HeldNumber", "ShareRow", "RecordedRow", "SpontaneousRow", "DrivenRow", "RangeRow", "DrivesRow",
                 "FieldRow", "RareFold", "SetBars", "DrawnSet", "CheckedSet"}
    placed = built | by_hand_still | no_window
    gui = Path(__file__).resolve().parents[1] / "core" / "gui"
    folders = sorted(p.name for p in gui.iterdir() if p.is_dir() and p.name != "__pycache__")
    defined = {node.name for path in (*sorted(gui.glob("*.py")), *sorted((gui / "screens").rglob("*.py")),
                                      *sorted((gui / "panels").rglob("*.py")), *sorted((gui / "run").rglob("*.py")))
               for node in ast.parse(path.read_text(encoding="utf-8")).body
               if isinstance(node, ast.ClassDef) and node.bases and not node.name.startswith("_")}
    assert (folders, sorted(defined - placed), sorted(placed - defined)) == (
        ["assets", "panels", "run", "screens", "widgets"], [], []), (
        "the window's folders; then the classes it defines that this scan names nowhere; then the names "
        "this scan holds that are defined no longer")

    def named(node):
        return ({n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                | {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)})

    def last_name(node):
        return (node.id if isinstance(node, ast.Name)
                else node.attr if isinstance(node, ast.Attribute) else None)

    found = []
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        if path.name == "_fixtures.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                callee = last_name(node.func)
                by_hand = (callee in built or callee == "build_app"
                           or (callee is None and bool(named(node.func) & built)))
            else:
                by_hand = (isinstance(node, ast.ClassDef)
                           and any(last_name(base) in built for base in node.bases))
            if by_hand:
                found.append(f"{path.name}:{node.lineno}")
    assert found == [], f"{len(found)} constructions written by hand: {found}"


def test_no_widget_the_builders_make_is_shown_as_a_window_of_its_own(monkeypatch):
    """STANDING. A widget made with no parent and made visible is a window of its own, shown on the screen at once, a
    flash in the real program before its page takes it in: a page gives each widget its parent first, then its
    visibility. Every widget the window, each of its parts, each step and a bare step page are built with, each check's
    page and form among them, and a configuration installed on Parameter inference, is watched as it is made visible,
    shown or unhidden: none is a window then but the window itself and the questions and message boxes the dialogs'
    guard records."""
    from core.gui import keys
    from tests._fixtures import build_step_page, build_window, forced_cfg, install_config, qt_app
    from tests._window_helpers import windows_of_their_own
    qt_app()
    with windows_of_their_own(monkeypatch) as shown:
        window = build_window()
        for part in keys.PARTS:
            window.part(part.key)
        install_config(window.part("inference"), forced_cfg())
        build_step_page()
    assert shown == [], f"{len(shown)} widgets were shown as windows of their own: {shown}"


def test_int_field_value_or_none_tells_a_blank_from_a_zero():
    """``IntField.value()`` returns 0 for "" and for "-" mid-typing, and 0 is a legal value for the
    two "0 = automatic" boxes (the rows-per-batch cap, the candidates per sweep round), so a tab that
    refuses a blank rather than reading it as zero needs the FloatField twin: None for anything that
    does not parse, the int otherwise, whitespace tolerated. ``value()`` keeps its old contract for
    the callers that still use it."""
    from core.gui.widgets.labeled_inputs import IntField
    from tests._fixtures import qt_app

    qt_app()
    f = IntField(5)
    assert f.value_or_none() == 5
    for text, want in (("0", 0), (" 12 ", 12), ("-3", -3), ("", None), ("-", None), ("1.5", None)):
        f.setText(text)                      # text set from code passes no key rule, as a restore's does not
        assert f.value_or_none() == want, (text, f.value_or_none())
    f.setText("")
    assert f.value() == 0, "value() still reads a blank as 0 for its remaining callers"


def test_the_config_tab_science_knobs_open_at_config_and_are_not_written(typed_listed):
    """On Model and options the statistic sets open at the hybrid, the generic numbers whole and the learned part, and
    the units choice at its usual value, on EVERY launch; no field of the frequency response, of its drive or of the
    rotation stands there. Only the model and the experiment for training are remembered, and only when they are
    applied: nothing is written at closing, and every key an older build left of the first step -- its model, its kind
    of observation, the units choice, the typed units, the rotation, every science key -- is neither read nor written
    again.

    The seed-then-restore pattern is what trained the 2026-08-19 retrain on the retired band: the tab seeded the boxes
    from config.CHI_* and then restored whatever the last session had saved, so a value written before config.py changed
    won silently on every launch afterwards. A stale key in an old PRISM.ini is IGNORED, never migrated.
    """
    from core import config
    from core.gui import settings as st
    from core.gui.panels import inference_tabs as it
    from core.gui.session import HYBRID
    from tests._fixtures import TYPED_MODEL, qt_app

    qt_app()
    want = {"sets": (HYBRID, True), "units": "file"}

    def shown(panel):
        return {key: panel.form.rows[key].value() for key in want}

    # (a) an empty file: the autouse settings fixture points at a fresh path for this test
    fresh = build_part(it.ConfigPanel, screen=None)
    assert shown(fresh) == want, shown(fresh)
    assert not {"chi_mode", "chi_n_freqs", "chi_k_pad", "chi_max_cycles", "chi_f0", "chi_freq_bounds",
                "reparam_rotate"} & set(fresh.form.rows), sorted(fresh.form.rows)
    assert (fresh.model_combo.currentText(), fresh.experiment_choice.currentData()) == (TYPED_MODEL, "development")

    # (b) a file holding every old key, each one step from the default, beside the two selections
    stale = {"chi_k": "7", "chi_k_pad": "11", "chi_f0": "0.075", "chi_lo": "0.01", "chi_hi": "0.9",
             "chi_max_cycles": "69.0", "units_mode": "direct", "units_text": "nm s pN Hz", "reparam_rotate": "False",
             "chi_mode": "1", "model": "HOPF"}
    qs = st.settings()
    qs.beginGroup("inference_config")
    for key, value in stale.items():
        qs.setValue(key, value)
    qs.endGroup()
    qs.setValue("inference_sets/model", TYPED_MODEL)
    qs.setValue("inference_sets/experiment", "largest")
    qs.setValue("layout/ConfigPanel/splitter", "stale")
    qs.sync()
    relaunched = build_part(it.ConfigPanel, screen=None)
    assert shown(relaunched) == want, shown(relaunched)
    assert relaunched.experiment_choice.currentData() == "largest", "the experiment is a selection: remembered"
    assert relaunched.model_combo.currentText() == TYPED_MODEL, "an older build's model was read"

    # (c) nothing is written at closing, and the old keys stay as they were, unread and unwritten
    relaunched.sets_choice.features_box.setChecked(True)
    relaunched.save_settings(qs)
    qs.sync()
    again = st.settings()
    again.beginGroup("inference_config")
    held = {key: again.value(key) for key in again.childKeys()}
    again.endGroup()
    assert held == stale, held
    assert again.value("layout/ConfigPanel/splitter") == "stale"
    assert sorted(key for key in again.allKeys() if key.startswith("inference_sets/")) == [
        "inference_sets/experiment", "inference_sets/model"]


def test_the_prior_picks_are_written_when_they_come_into_use(tmp_path, monkeypatch, typed_listed):
    """The bounds file and the prior of a draft of the new design are remembered as they come into use, when a run
    returns its prior, and at no other moment: not as they are chosen, not as a run starts, not at closing. Limits typed
    by hand leave the bounds file remembered as it was. A draft of today's design builds nothing, so remembers
    neither, and nothing writes the keys an older build's Prior step wrote."""
    from types import SimpleNamespace
    from core.config import bounds_folder
    from core.gui import settings as st
    from core.gui.remembered import SETS_BOUNDS_KEY, SETS_PRIOR_KEY
    from core.gui.run.controller import controller
    from core.SBI import set_prior, set_records
    from tests._fixtures import TYPED_MODEL, install_draft, qt_app, sets_draft, unlisted_draft
    from tests._runs import Clock, StandIn, at, controller_on, turn_until
    app = qt_app()
    controller_on(tmp_path, Clock(at(8, 12, 4)))
    screen = build_inference()
    install_draft(screen, sets_draft())
    page = screen.prior_panel
    stand_in = StandIn(word="Prior build")
    monkeypatch.setattr(set_prior, "build_set_prior", stand_in)          # the typed model's, on its own kernel
    monkeypatch.setattr(set_records, "load_training_prior", lambda _store, _cfg, ref: SimpleNamespace(
        kind="prior", id=ref, name="", manifest=None))
    older = ("inference_prior/bounds", "inference_prior/bounds_model", "inference_prior/prior")

    def remembered():
        qs = st.settings()
        qs.sync()
        assert [qs.value(key) for key in older] == [None] * 3, "an older build's key of the Prior step was written"
        return qs.value(SETS_BOUNDS_KEY), qs.value(SETS_PRIOR_KEY)

    page.bounds_picker.restore_key("master_tier1.txt")
    page.names.name.setText("retrain_prior")
    page.read_facts()
    assert remembered() == (None, None), "a choice was remembered as it was made"
    page.main_pressed()
    assert stand_in.started.wait(5) and remembered() == (None, None), "a pick was remembered as its run started"
    stand_in.release(SimpleNamespace(kind="prior", id="20261008T120400", name="retrain_prior", manifest=None))
    turn_until(app, lambda: not controller().is_live(), 10.0)
    assert remembered() == ("master_tier1.txt", "20261008T120400")
    assert screen.session.cfg.sources["bounds"] == str(bounds_folder(TYPED_MODEL) / "master_tier1.txt")
    page.typed_tick.setChecked(True)
    page.names.name.setText("retrain_prior_2")
    page.read_facts()
    page.main_pressed()
    assert stand_in.started.wait(5)
    stand_in.release(SimpleNamespace(kind="prior", id="20261008T130000", name="", manifest=None))
    turn_until(app, lambda: not controller().is_live(), 10.0)
    assert remembered() == ("master_tier1.txt", "20261008T130000")
    typed = page.form.rows["bounds_typed"].line
    assert not typed.says() and screen.pending() == frozenset(), (typed.words, screen.pending())
    out = st.settings()
    page.save_settings(out)
    out.sync()
    assert remembered() == ("master_tier1.txt", "20261008T130000")
    install_draft(screen, unlisted_draft())
    page.typed_tick.setChecked(False)
    page.bounds_picker.restore_key("master.txt")
    page.names.name.setText("retrain_prior_3")
    page.read_facts()
    page.main_pressed()
    assert not controller().is_live() and len(stand_in.calls) == 2, "a draft of a model not listed built a prior"
    assert remembered() == ("master_tier1.txt", "20261008T130000"), "a draft of today's design remembered its picks"


def test_the_saved_prior_of_last_time_is_put_back_at_launch(store, typed_listed):
    """The prior that came into use last with a draft of the new design is selected in the saved list at the next
    launch, marked kept from last time until it is touched, and never loaded; one no longer saved selects nothing and is
    marked nothing; and the one an older build's Prior step remembered is put back by nothing."""
    from core.gui import settings as st
    from core.gui.remembered import SETS_PRIOR_KEY
    from tests._fixtures import _prior_artifact, qt_app, sets_draft, typed_cfg
    qt_app()
    made = _prior_artifact(store, typed_cfg(), name="last_time").id
    older = _prior_artifact(store, typed_cfg(), name="another").id
    for remembered, selected, origin in ((made, made, "kept from last time"), ("gone_since", "", ""), ("", "", "")):
        qs = st.settings()
        qs.setValue(SETS_PRIOR_KEY, remembered)
        qs.setValue("inference_prior/prior", older)
        qs.sync()
        screen = build_inference()
        page = screen.prior_panel
        screen.new_draft(sets_draft())  # step 1 applied
        page.show_view("saved")
        page.redraw()
        assert page.prior_picker.key() == selected and screen.session.inf_prior is None, remembered
        assert page.form.rows["prior"].origin.text() == origin, remembered


def test_the_bounds_file_an_older_prior_step_remembered_is_put_back_by_nothing(store, typed_listed):
    """The bounds file an older build's Prior step remembered, with the model whose folder it was in, selects nothing at
    the next launch: the Prior step's list opens as it opens over a settings file without them, and what Home reads of
    last time names no bounds file."""
    from core.gui import remembered
    from core.gui import settings as st
    from tests._fixtures import TYPED_MODEL, qt_app, sets_draft
    qt_app()

    def opened():
        qs = st.settings()
        qs.setValue(remembered.SETS_MODEL_KEY, TYPED_MODEL)
        qs.setValue(remembered.EXPERIMENT_KEY, "development")
        qs.sync()
        screen = build_inference()
        screen.new_draft(sets_draft())  # step 1 applied
        page = screen.prior_panel
        page.show_view("build")
        page.redraw()
        return page.bounds_picker.key(), remembered.remembered_picks(store=store).bounds

    without = opened()
    qs = st.settings()
    qs.setValue("inference_prior/bounds", "master_tier1.txt")
    qs.setValue("inference_prior/bounds_model", TYPED_MODEL)
    qs.sync()
    assert opened() == without and without[0] != "master_tier1.txt" and without[1] is None, without


# ── what was in use last time, as Home reads it ──
#: The plan a launch before this one used last with the typed model, its bounds file another than the prior's.
_LAST_PLAN = "# Prior\nbounds = master_tier1.txt\n\n# Training\ntrainings = 4\n"


def _last_time(store, tmp_path, monkeypatch, **changed) -> dict:
    """What a launch before this one left, as a training on sets of recordings leaves it: an unnamed prior made for the
    typed model on its own kernel, on its own master.txt; a posterior zz_retrain of a training on sets of recordings of the typed model from it, for the
    experiment development; an observation zz_cell of sets of recordings of the typed model; a plan zz_last in the
    test's own folder of plans of the typed model; each remembered as in use last time. ``changed`` names keys of the
    settings file to write otherwise (None leaves one out). The records, the plans folder and what was written, by
    key."""
    from core.gui import plans as window_plans
    from core.gui import remembered
    from tests._fixtures import (TYPED_MODEL, USUAL_EXPERIMENT, _prior_artifact, set_posterior_record, typed_cfg,
                                 write_observation)
    cfg = typed_cfg()
    prior = _prior_artifact(store, cfg, name="").id
    posterior = set_posterior_record(store, cfg, prior=prior, name="zz_retrain").id
    observation = write_observation(store, cfg, name="zz_cell", mode="sets")
    plans = tmp_path / "plans"
    window_plans.model_folder(plans, TYPED_MODEL).mkdir(parents=True)
    (window_plans.model_folder(plans, TYPED_MODEL) / "zz_last.txt").write_bytes(_LAST_PLAN.encode("utf-8"))
    written = {remembered.SETS_MODEL_KEY: TYPED_MODEL, remembered.EXPERIMENT_KEY: USUAL_EXPERIMENT,
               remembered.SETS_BOUNDS_KEY: "master.txt", remembered.SETS_PRIOR_KEY: prior,
               remembered.SETS_POSTERIOR_KEY: posterior, remembered.SETS_OBSERVATION_KEY: observation,
               remembered.LAST_USED_KEY.format(TYPED_MODEL.lower()): "zz_last"}
    written.update(changed)
    remembered.put_many([(key, value) for key, value in written.items() if value is not None])
    return {"prior": prior, "posterior": posterior, "observation": observation, "plans": plans, "cfg": cfg,
            "written": written}


def _plans_of(held, model) -> Path:
    """The folder of ``model``'s plans in the folder of plans of a launch before this one (``_last_time``)."""
    from core.gui import plans as window_plans
    return window_plans.model_folder(held["plans"], model)


def _phrase(store, kind, ident) -> str:
    """The words a sentence names a record by, worked out here from its manifest: by its name, or, unnamed, by its kind
    and when it was made in local time."""
    from datetime import datetime
    from core.gui import design
    manifest = store.get(kind, ident)
    if manifest.name:
        return f"the {kind} {manifest.name}"
    return f"the unnamed {kind}, {design.date_text(datetime.fromisoformat(manifest.created).astimezone())}"


def _rewrite_manifest(store, kind: str, ident: str, change) -> None:
    """The record ``ident`` of ``kind``'s manifest rewritten in place by ``change``, handed it as a dict, as an older
    build's record or a hand's edit would leave it."""
    import json
    path = store.path(kind, ident) / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")


_PICKS_CASES = ["everything", "a model of your own whose file was deleted", "a model of today's design", "no model",
                "the experiment gone", "the bounds file gone", "the bounds file renamed in case alone",
                "the prior deleted", "a prior made on another bounds file", "a prior made for another model",
                "a prior of the model an earlier PRISM made", "a prior the built-in model's screen made over its box",
                "a posterior of another prior", "a posterior of today's design",
                "a posterior for another experiment", "a posterior of another model", "the observation deleted",
                "an observation of today's design", "an observation of another model",
                "an observation over the parameters in another order", "a prior whose record names no parameters",
                "the plan gone",
                "the plan with a problem", "the plan the window's checks refuse", "the plan under another spelling",
                "the plan of another model"]


@pytest.mark.parametrize("case", _PICKS_CASES)
def test_the_picks_leave_out_what_can_no_longer_be_found(case, store, tmp_path, monkeypatch, typed_listed):
    """What was in use last time, each left out when it can no longer be found as it was used: the model, while a
    training on sets of recordings trains it, else nothing at all; the experiment, while the model's folder of
    experiments holds it at its top; the bounds file, while the model's own folder of bounds files lists it by exactly
    that name; the prior, while the bounds file stands and its record, made on that very file for the model by this
    PRISM, on the model's own kernel, can be read (one an earlier PRISM made, the built-in model's that the typed model
    shares its parameters with among them, is left out); the posterior, while the prior and the experiment stand and its record
    is a training on sets of recordings of the model from that prior for that experiment; the observation, while the
    posterior stands and its record is one of sets of recordings of the model over the prior's parameters in their
    order, which the prior's record names; the plan, while its file is there, found without regard to case and named
    as the folder lists it, and has no problem. Each is
    read from the model's own places: its folder of experiments, its folder of bounds files, its records and its folder
    of plans."""
    from dataclasses import replace
    from core import config
    from core.gui import remembered
    from tests._fixtures import (TYPED_MODEL, _posterior_artifact, _prior_artifact, set_posterior_record, typed_cfg,
                                 write_observation)
    changed = {}
    if case == "a model of your own whose file was deleted":
        changed[remembered.SETS_MODEL_KEY] = "OWN_GONE"
    elif case == "a model of today's design":
        changed[remembered.SETS_MODEL_KEY] = "NADROWSKI"
    elif case == "no model":
        changed[remembered.SETS_MODEL_KEY] = None
    elif case == "the experiment gone":
        changed[remembered.EXPERIMENT_KEY] = "zz_gone"
    elif case == "the bounds file gone":
        changed[remembered.SETS_BOUNDS_KEY] = "zz_gone.txt"
    elif case == "the bounds file renamed in case alone":
        changed[remembered.SETS_BOUNDS_KEY] = "MASTER.TXT"
    elif case == "the prior deleted":
        changed[remembered.SETS_PRIOR_KEY] = "20200101T000000"
    elif case == "the observation deleted":
        changed[remembered.SETS_OBSERVATION_KEY] = "20200101T000000"
    elif case == "the plan gone":
        changed[remembered.LAST_USED_KEY.format(TYPED_MODEL.lower())] = "zz_gone"
    elif case == "the plan of another model":
        changed[remembered.LAST_USED_KEY.format(TYPED_MODEL.lower())] = "zz_hopf"
    held = _last_time(store, tmp_path, monkeypatch, **changed)
    folder, cfg = _plans_of(held, TYPED_MODEL), held["cfg"]
    if case == "a prior made on another bounds file":
        other = _prior_artifact(store, typed_cfg("master_tier1.txt"), name="zz_tier1").id
        remembered.put(remembered.SETS_PRIOR_KEY, other)
    elif case == "a prior of the model an earlier PRISM made":
        other = _prior_artifact(store, cfg, name="zz_earlier", screen=None).id
        remembered.put(remembered.SETS_PRIOR_KEY, other)
    elif case == "a prior the built-in model's screen made over its box":
        other = _prior_artifact(store, cfg, name="zz_twin", model="NADROWSKI").id
        remembered.put(remembered.SETS_PRIOR_KEY, other)
    elif case == "a prior made for another model":
        other = _prior_artifact(store, cfg, name="zz_hopf", model="HOPF").id
        remembered.put(remembered.SETS_PRIOR_KEY, other)
    elif case == "a posterior of another prior":
        other = set_posterior_record(store, cfg, prior="20200101T000000", name="zz_other").id
        remembered.put(remembered.SETS_POSTERIOR_KEY, other)
    elif case == "a posterior of today's design":
        other = _posterior_artifact(store, cfg, name="zz_today", parents={"prior": held["prior"]}).id
        remembered.put(remembered.SETS_POSTERIOR_KEY, other)
    elif case == "a posterior for another experiment":
        other = set_posterior_record(store, cfg, prior=held["prior"], experiment="largest", name="zz_largest").id
        remembered.put(remembered.SETS_POSTERIOR_KEY, other)
    elif case == "a posterior of another model":
        other = set_posterior_record(store, replace(cfg, model="NADROWSKI"), prior=held["prior"],
                                     name="zz_nadrowski").id
        remembered.put(remembered.SETS_POSTERIOR_KEY, other)
    elif case == "an observation of today's design":
        other = write_observation(store, cfg, name="zz_today")
        remembered.put(remembered.SETS_OBSERVATION_KEY, other)
    elif case == "an observation of another model":
        other = write_observation(store, replace(cfg, model="NADROWSKI"), name="zz_nadrowski", mode="sets")
        remembered.put(remembered.SETS_OBSERVATION_KEY, other)
    elif case == "an observation over the parameters in another order":
        _rewrite_manifest(store, "observation", held["observation"],
                          lambda record: record["config"]["param_keys"].reverse())
    elif case == "a prior whose record names no parameters":
        _rewrite_manifest(store, "prior", held["prior"], lambda record: record["config"].pop("param_keys"))
    elif case == "the plan with a problem":
        (folder / "zz_last.txt").write_bytes(b"# Training\ntrainings = many\n")
    elif case == "the plan the window's checks refuse":
        (folder / "zz_last.txt").write_bytes(b"# Prior\nbounds = zz_gone.txt\n")
    elif case == "the plan under another spelling":
        (folder / "zz_last.txt").rename(folder / "ZZ_Last.txt")
    elif case == "the plan of another model":
        _plans_of(held, "HOPF").mkdir(parents=True)
        (_plans_of(held, "HOPF") / "zz_hopf.txt").write_bytes(b"# Training\ntrainings = 4\n")
    found = remembered.remembered_picks(store=store, plans_folder=held["plans"])
    prior, posterior, observation = held["prior"], held["posterior"], held["observation"]
    words = {"prior_words": _phrase(store, "prior", prior)}
    whole = remembered.Picks(TYPED_MODEL, "development", "master.txt", prior, posterior, "zz_last",
                             _phrase(store, "prior", prior), "the posterior zz_retrain", observation,
                             "the observation zz_cell")
    up_to_the_posterior = remembered.Picks(TYPED_MODEL, "development", "master.txt", prior, posterior, "zz_last",
                                           _phrase(store, "prior", prior), "the posterior zz_retrain")
    up_to_the_prior = remembered.Picks(TYPED_MODEL, "development", "master.txt", prior, plan="zz_last", **words)
    up_to_the_bounds = remembered.Picks(TYPED_MODEL, "development", "master.txt", plan="zz_last")
    expected = {
        "everything": whole,
        "a model of your own whose file was deleted": remembered.Picks(),
        "a model of today's design": remembered.Picks(),
        "no model": remembered.Picks(),
        "the experiment gone": remembered.Picks(TYPED_MODEL, None, "master.txt", prior, plan="zz_last", **words),
        "the bounds file gone": remembered.Picks(TYPED_MODEL, "development", plan="zz_last"),
        "the bounds file renamed in case alone": remembered.Picks(TYPED_MODEL, "development", plan="zz_last"),
        "the prior deleted": up_to_the_bounds,
        "a prior made on another bounds file": up_to_the_bounds,
        "a prior made for another model": up_to_the_bounds,
        "a prior of the model an earlier PRISM made": up_to_the_bounds,
        "a prior the built-in model's screen made over its box": up_to_the_bounds,
        "a posterior of another prior": up_to_the_prior,
        "a posterior of today's design": up_to_the_prior,
        "a posterior for another experiment": up_to_the_prior,
        "a posterior of another model": up_to_the_prior,
        "the observation deleted": up_to_the_posterior,
        "an observation of today's design": up_to_the_posterior,
        "an observation of another model": up_to_the_posterior,
        "an observation over the parameters in another order": up_to_the_posterior,
        "a prior whose record names no parameters": up_to_the_posterior,
        "the plan gone": remembered.Picks(**{**vars(whole), "plan": None}),
        "the plan with a problem": remembered.Picks(**{**vars(whole), "plan": None}),
        "the plan the window's checks refuse": remembered.Picks(**{**vars(whole), "plan": None}),
        "the plan under another spelling": remembered.Picks(**{**vars(whole), "plan": "ZZ_Last"}),
        "the plan of another model": remembered.Picks(**{**vars(whole), "plan": None}),
    }[case]
    assert found == expected, (case, found)
    assert whole.prior_words.startswith("the unnamed prior, "), "the prior of last time has a name"


def test_a_picks_reading_writes_nothing(store, tmp_path, monkeypatch, typed_listed):
    """Reading what was in use last time, however often and whatever it finds, writes nothing: the settings file's
    bytes and the moment it was last written are as they were, and no key is set."""
    import os
    from PySide6.QtCore import QSettings
    from core.gui import remembered, settings
    from tests._fixtures import TYPED_MODEL
    held = _last_time(store, tmp_path, monkeypatch, **{remembered.EXPERIMENT_KEY: "maybe"})
    path = Path(settings.settings().fileName())
    before = (path.read_bytes(), os.stat(path).st_mtime_ns)
    written = []
    kept = QSettings.setValue
    monkeypatch.setattr(QSettings, "setValue", lambda qs, key, value: (written.append(key), kept(qs, key, value))[1])
    for _ in range(3):
        assert remembered.remembered_picks(store=store, plans_folder=held["plans"]).model == TYPED_MODEL
    (_plans_of(held, TYPED_MODEL) / "zz_last.txt").unlink()
    assert remembered.remembered_picks(store=store, plans_folder=held["plans"]).plan is None
    assert (path.read_bytes(), os.stat(path).st_mtime_ns) == before and written == []


def test_science_knobs_open_at_config_and_are_not_written(tmp_path):
    """On the Prior, Training, Checks and Narrowing round pages (the first step is pinned the same way by
    test_the_config_tab_science_knobs_open_at_config_and_are_not_written), every SCIENCE KNOB opens at
    config.py's value -- the truncate module's, for the HPD level and the direction count -- on EVERY
    launch, and its key is neither written nor read. A stale key an older build left in PRISM.ini is
    IGNORED, never migrated.

    Why: each of these boxes was seeded from config.py and then overwritten from QSettings, so a value
    typed once won silently over config.py on every later launch. The sweep and clustering boxes
    decide which prior gets built, the network and Fisher boxes which posterior gets trained, the
    calibration boxes what "calibrated" was measured with, and nothing on screen compared any of them
    with config.py. The same seed-then-restore pattern trained the 2026-08-19 retrain on the retired
    χ band. The selections and the budget stay remembered, and the old file below holds one of those
    per tab that has one, so "opens at config.py" cannot pass merely because restore_settings never
    ran.

    Three legs: an empty file; a file holding every old key one step from config.py; a save after
    every knob box was edited, which must write nothing. Every page holds its settings as rows of its form,
    and writes nothing at a save: what it remembers is written as it comes into use, so the old keys of its
    boxes and the keys of its rows are both in the file, and neither is read.
    """
    from PySide6.QtCore import QSettings
    from core import config
    from core.gui import settings as st
    from core.gui import set_readings
    from core.SBI import truncate as _tr
    from core.gui.panels.inference import check_forms
    from tests._fixtures import qt_app

    qt_app()
    # (group, the screen's panel attribute, {key, which is also the box attribute or the form row's key: config.py's
    # value})
    knobs = (
        ("inference_prior", "prior_panel", {
            "num_iterations": config.PRIOR_SWEEP_ITERATIONS, "sweep_batch": config.PRIOR_SWEEP_BATCH,
            "max_sets": config.PRIOR_SWEEP_MAX_SETS, "walk_step": config.PRIOR_SWEEP_STEP,
            "stability_units": config.STABILITY_SWEEP_ND_UNITS,
            "min_cluster_size": config.PRIOR_CLUSTER_MIN_SIZE,
            "min_samples": config.PRIOR_CLUSTER_MIN_SAMPLES}),
        ("inference_sets", "posterior_panel", {
            "pass_rows": set_readings.PASS_ROWS, "validation_rows": set_readings.VALIDATION_ROWS,
            "max_passes": set_readings.MAX_PASSES}),
        ("inference_validate", "validate_panel", {
            "observations": check_forms.STEP_OBSERVATIONS, "rows": check_forms.INPUT_USE_ROWS}),
        ("inference_tsnpe", "tsnpe_panel", {
            "hpd_level": _tr.DEFAULT_HPD, "n_directions": _tr.DEFAULT_N_DIRECTIONS}),
        ("inference_sets/round", "tsnpe_panel", {
            "pass_rows": set_readings.PASS_ROWS, "validation_rows": set_readings.VALIDATION_ROWS,
            "max_passes": set_readings.MAX_PASSES}),
    )

    def stale(default):
        """One step from config.py: an int box plus one, a float box halved."""
        return str(default + 1) if isinstance(default, int) else str(default / 2)

    def box(inf, attr, key):
        """The knob's box: the panel's attribute, or the field of a page's form row, a ticked field's own box."""
        panel = getattr(inf, attr)
        rows = getattr(getattr(panel, "form", None), "rows", None)
        if rows is None:
            return getattr(panel, key)
        widget = rows[key].widget
        return getattr(widget, "field", widget)

    def off_config(inf):
        """Every knob box whose number is not config.py's, as {(group, key): text}. Compared as
        numbers: the old restore wrote str(float(...)), so config.py's 1000 came back as "1000.0"."""
        return {(group, key): box(inf, attr, key).text()
                for group, attr, keys in knobs for key, default in keys.items()
                if float(box(inf, attr, key).text().replace(",", "")) != float(default)}

    # (a) an empty file (the autouse settings fixture points at a fresh path for this test)
    first = build_inference()
    assert off_config(first) == {}, f"an empty file opened off config.py: {off_config(first)}"

    # (b) a file holding every old knob key one step from config.py, the dead bounds_source, and one
    # remembered selection or budget per tab that has one -- the proof that restore_settings RAN
    qs = st.settings()
    for group, _attr, keys in knobs:
        for key, default in keys.items():
            qs.setValue(f"{group}/{key}", stale(default))
    for old in ("sweep_iters", "sweep_max_sets", "sweep_step", "sweep_units", "cluster_size", "cluster_samples"):
        qs.setValue(f"inference_prior/{old}", "7")
    for old in ("flow_hidden", "flow_transforms", "flow_lr", "flow_patience", "hidden_features", "num_transforms",
                "learning_rate", "stop_after_epochs", "checkpoint_every", "fisher_m", "fisher_dz", "fisher_points"):
        qs.setValue(f"inference_posterior/{old}", "7")
    for old in ("hpd", "n_dirs"):
        qs.setValue(f"inference_tsnpe/{old}", "0.5")
    # the sizes of today's calibration, which an older Checks step's boxes wrote
    for old in ("cal_n", "cal_scales"):
        qs.setValue(f"inference_validate/{old}", "7")
    qs.setValue("inference_prior/bounds_source", "direct")
    qs.setValue("inference_sets/bounds", "stale_bounds.txt")
    qs.setValue("inference_posterior/num_runs", "1234")
    qs.setValue("inference_sets/trainings", "5")
    qs.setValue("inference_tsnpe/num_runs", "4321")
    qs.setValue("inference_sets/round/wall_s", "7200.0")
    # the recording lengths of an older Inference page, one per form, and its drive amplitude: blank at every launch
    for old in ("sim_tobs", "exp_tobs", "chi_tobs", "chi_f0_si"):
        qs.setValue(f"inference_infer/{old}", "7.5")
    qs.sync()
    relaunched = build_inference()
    infer = relaunched.infer_panel
    assert not {"t_obs", "chi_f0_si"} & set(infer.form.rows), "an older page's length or drive amplitude stands again"
    assert infer.every.text() == "" and [entry.interval for entry in infer.groups.entries()] == [None], (
        "a frame interval was put back")
    assert off_config(relaunched) == {}, f"science knobs restored from an old file: {off_config(relaunched)}"
    assert relaunched.prior_panel._kept_pick == ("", "stale_bounds.txt"), "the bounds file is a selection"
    assert relaunched.prior_panel.typed_tick.isChecked() is False
    assert relaunched.posterior_panel.form.rows["trainings"].value() == 5, "the trainings to average are remembered"
    assert "num_runs" not in relaunched.posterior_panel.form.rows, "today's batches stand on the Training step again"
    assert "num_runs" not in relaunched.tsnpe_panel.form.rows, "today's batches stand on the round's step again"
    assert relaunched.tsnpe_panel.form.rows["wall_s"].value() == 7200.0, (
        "the time for each of the round's trainings is remembered")

    # (c) nothing writes them: every knob box edited, the four panels saved into a file of their own
    for _group, attr, keys in knobs:
        for key, default in keys.items():
            box(relaunched, attr, key).setText(stale(default))
    out = QSettings(str(tmp_path / "saved.ini"), QSettings.IniFormat)
    for panel in (relaunched.prior_panel, relaunched.posterior_panel, relaunched.validate_panel,
                  relaunched.tsnpe_panel):
        panel.save_settings(out)
    out.sync()
    expected = {"inference_prior": set(), "inference_posterior": set(), "inference_sets": set(),
                "inference_validate": set(), "inference_tsnpe": set(), "inference_sets/round": set()}
    for group, keys in expected.items():
        out.beginGroup(group)
        written = set(out.childKeys())
        out.endGroup()
        assert written == keys, f"[{group}] writes {sorted(written)} at a save"


def test_the_round_restores_its_observation_and_budget_only(monkeypatch):
    """The narrowing round puts back what the remembered table keeps of it, as a round started with them wrote it: the
    observation on sets of recordings, chosen in its list, and the time for each of its trainings, as its row's value,
    each marked kept from last time; nothing else. The region's level and its directions, and the trainings' sizes, are
    science settings and open at their usual values, whatever an older build wrote under their keys, and the keys an
    older build kept of today's narrowing round (its observation, its batches) are read by nothing. A time that is no
    number of seconds, or under a minute, is passed over, and costs the observation nothing; with no observation
    remembered, none is chosen.

    The last leg pins the defect class, not the instance: every page with a restore_settings of its own calls it from
    its own __init__."""
    import types
    from core.gui import set_readings
    from core.gui import settings as st
    from core.gui.panels.inference import tsnpe_tab
    from core.gui.panels.inference.config_tab import ConfigPanel
    from core.gui.panels.inference.infer_tab import InferPanel
    from core.gui.panels.inference.posterior_tab import PosteriorPanel
    from core.gui.panels.inference.prior_tab import PriorPanel
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from core.gui.panels.inference.validate_tab import ValidatePanel
    from core.gui.widgets.artifact_picker import StorePicker
    from core.SBI import truncate as _tr
    from tests._fixtures import code_only, qt_app

    qt_app()
    # Two complete observations on sets of recordings, so a restored pick is told from none. The store is stubbed at the
    # list's one seam; each row carries exactly what its refresh reads.
    listed = [types.SimpleNamespace(complete=True, finished=True, label=label, id=id_, created="2026-09-16T12:00:00",
                                    mode="sets", width=None, amortized=None)
              for label, id_ in (("first", "20260916T120000"), ("second", "20260916T130000"))]
    store = types.SimpleNamespace(list=lambda kind: list(listed) if kind == "observation" else [])
    monkeypatch.setattr(StorePicker, "_resolved_store", lambda self: store)
    usual = {"hpd_level": _tr.DEFAULT_HPD, "n_directions": _tr.DEFAULT_N_DIRECTIONS, "wall_s": set_readings.WALL_S,
             "pass_rows": set_readings.PASS_ROWS, "validation_rows": set_readings.VALIDATION_ROWS,
             "max_passes": set_readings.MAX_PASSES}

    def values(page):
        return {key: page.form.rows[key].value() for key in usual}

    # (a) an empty file: no observation chosen, every usual value. Each screen is HELD in a local: it owns its pages'
    # objects, and a dropped screen takes its pages with it.
    first = build_inference()
    page = first.tsnpe_panel
    assert page.obs_picker.key() == "" and values(page) == usual, (page.obs_picker.key(), values(page))

    # (b) what a round wrote, beside what an older build wrote under the science settings' keys and of today's round:
    # the observation and the time come back, kept from last time; the rest opens at its usual values
    qs = st.settings()
    for key, value in ((tsnpe_tab.ROUND_OBSERVATION_KEY, "20260916T130000"), (tsnpe_tab.ROUND_WALL_S_KEY, "7200.0"),
                       ("inference_tsnpe/observation", "20260916T120000"), ("inference_tsnpe/num_runs", "1234"),
                       ("inference_tsnpe/hpd", "0.5"), ("inference_tsnpe/n_dirs", "3"),
                       ("inference_tsnpe/hpd_level", "0.5"), ("inference_sets/round/pass_rows", "8")):
        qs.setValue(key, value)
    qs.sync()
    second = build_inference()
    again = second.tsnpe_panel
    assert again.obs_picker.key() == "20260916T130000", "the observation is a selection: put back as the page is built"
    assert values(again) == {**usual, "wall_s": 7200.0}, values(again)
    assert [again.form.rows[key].kept for key in ("observation", "wall_s", "hpd_level", "pass_rows")] == [
        True, True, False, False]

    # (c) a time that is no number of seconds, or under a minute: passed over, and the observation still comes back
    for said in ("", "six hours", "30"):
        qs.setValue(tsnpe_tab.ROUND_WALL_S_KEY, said)
        qs.sync()
        third = build_inference()
        assert values(third.tsnpe_panel) == usual, (said, values(third.tsnpe_panel))
        assert not third.tsnpe_panel.form.rows["wall_s"].kept, said
        assert third.tsnpe_panel.obs_picker.key() == "20260916T130000", "a time passed over must not cost the observation"

    # (d) the defect class: a restore_settings its own __init__ never calls is dead code
    call = "self.restore_settings(settings.settings())"
    for cls in (ConfigPanel, PriorPanel, PosteriorPanel, ValidatePanel, InferPanel, TSNPEPanel):
        if "restore_settings" in vars(cls):
            assert call in code_only(cls.__init__), \
                f"{cls.__name__} defines restore_settings and its __init__ never calls it"
    assert "restore_settings" in vars(TSNPEPanel)
    assert "restore_settings" not in vars(ValidatePanel), \
        "the Checks page restores nothing, so it carries no restore_settings to forget to call"


def test_consents_are_never_persisted(tmp_path):
    """A CONSENT is answered per run and never remembered. The narrowing round asks none, since a round on sets of
    recordings keeps no simulation set for a new one to stand beside, and the Inference page holds no consent at all,
    so an answer an older page's tick wrote is read by nothing.

    Three legs: no restore_settings names a consent; neither page holds a tick of one, and a save writes nothing for
    either; an old PRISM.ini that holds both answers opens the round, whose start hands no consent."""
    import types
    from PySide6.QtCore import QSettings
    from core.gui import settings as st
    from core.gui.panels.inference.infer_tab import InferPanel
    from core.SBI import set_rounds
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from tests._fixtures import code_only, qt_app

    qt_app()
    # (a) the source: executable code only, so a comment explaining the rule cannot trip it
    for cls, names in ((TSNPEPanel, ("new_run",)), (InferPanel, ("other_obs", "accept"))):
        src = code_only(cls.restore_settings)
        for name in names:
            assert name not in src, f"{cls.__name__}.restore_settings names the consent {name}"

    # (b) no tick, and nothing written at a save
    inf = build_inference()
    assert not hasattr(inf.tsnpe_panel, "new_run") and not hasattr(inf.infer_panel, "other_obs")
    out = QSettings(str(tmp_path / "saved.ini"), QSettings.IniFormat)
    for panel in (inf.tsnpe_panel, inf.infer_panel):
        panel.save_settings(out)
    out.sync()
    assert out.allKeys() == [], f"a page wrote at a save: {out.allKeys()}"

    # (c) an old PRISM.ini holding both answers: the round's start hands no consent
    qs = st.settings()
    for key, value in (("inference_tsnpe/new_run", "1"), ("inference_infer/other_obs", "1")):
        qs.setValue(key, value)
    qs.sync()
    again = build_inference().tsnpe_panel
    sent = []
    again.dispatch = lambda fn, *args, **kwargs: (sent.append((fn, kwargs)), False)[1]
    knobs = again._read_knobs()
    again._start(object(), object(), object(), types.SimpleNamespace(id="o1", name="o1"), knobs)
    assert sent and sent[-1][0] is set_rounds.round_sets and "new_run" not in sent[-1][1], sent


def test_get_bool_falls_back_on_an_unparseable_value():
    """settings.get_bool read "1"/"true"/"True" as True and EVERYTHING else as False, so a blank or
    hand-edited value ("maybe", "2") restored as False whatever the caller's default said. For the
    remembered boolean with a True default that was the Fisher rotation silently OFF (the old Config tab's
    rotation, on by default). get_int already fell back to its default on text it
    cannot parse; get_bool now does the same."""
    from core.gui import settings as st
    from tests._fixtures import qt_app

    qt_app()
    qs = st.settings()
    for key, value in (("one", "1"), ("true", "true"), ("True", "True"), ("zero", "0"),
                       ("false", "false"), ("False", "False"), ("blank", ""), ("maybe", "maybe"),
                       ("two", "2")):
        qs.setValue(f"flags/{key}", value)
    qs.sync()
    fresh = st.settings()
    for default in (True, False):
        for key in ("one", "true", "True"):
            assert st.get_bool(fresh, f"flags/{key}", default) is True, (key, default)
        for key in ("zero", "false", "False"):
            assert st.get_bool(fresh, f"flags/{key}", default) is False, (key, default)
        for key in ("blank", "maybe", "two", "missing"):
            assert st.get_bool(fresh, f"flags/{key}", default) is default, (key, default)


def test_the_seed_and_the_names_are_never_remembered_and_the_size_is(tmp_path, monkeypatch):
    """A training started writes the trainings and the time for each, and nothing of its seed, its name or its note;
    at the next launch the two are back in their boxes, kept from last time, and the seed, the name and the note open
    blank. A count or a time that cannot be read is passed over."""
    from PySide6.QtCore import QSettings
    from core.gui import settings as st
    from tests._fixtures import build_inference, recording_dispatch, training_of_the_typed_model
    written = []
    kept = QSettings.setValue
    monkeypatch.setattr(QSettings, "setValue", lambda qs, key, value: (
        written.append(f"{qs.group()}/{key}" if qs.group() else key), kept(qs, key, value))[1])
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, _cfg, _prior):
        rows = page.form.rows
        rows["trainings"].widget.setText("5")
        rows["wall_s"].widget.set_value(9000)
        rows["seed"].widget.setText("12")
        page.names.name.setText("dev_avg")
        page.names.note.setText("a note")
        page.read_facts()
        written.clear()
        recording_dispatch(monkeypatch)
        page.main_pressed()
        steps = sorted(key for key in set(written) if not key.startswith("plans/"))
        assert steps == ["inference_sets/trainings", "inference_sets/wall_s"], steps
        held = st.settings()
        assert (held.value("inference_sets/trainings"), held.value("inference_sets/wall_s")) == ("5", "9000.0")
        assert not [key for key in held.allKeys() if "seed" in key or "name" in key.rsplit("/", 1)[-1]
                    or "note" in key], held.allKeys()
        relaunched = build_inference().posterior_panel
        rows = relaunched.form.rows
        assert (rows["trainings"].value(), rows["wall_s"].value(), rows["wall_s"].widget.words()) == (
            5, 9000.0, "2 h 30 min")
        assert rows["trainings"].kept and rows["wall_s"].kept
        assert rows["seed"].widget.text() == "" and not rows["seed"].kept
        assert relaunched._names.name_value() == "" and relaunched._names.note_value() == ""
        held.setValue("inference_sets/trainings", "nine")
        held.setValue("inference_sets/wall_s", "-1")
        held.sync()
        rows = build_inference().posterior_panel.form.rows
        assert (rows["trainings"].value(), rows["wall_s"].value(), rows["trainings"].kept, rows["wall_s"].kept) == (
            3, 21600.0, False, False)
