"""Navigation, the inference steps' gating/session flow, and the chi probe table. Split from test_gui_progress.py; run
directly: pytest tests/test_nav_and_gating.py"""
"""Progress-rendering regression tests for the GUI.

THE BUG THESE LOCK DOWN
    tqdm redraws a bar at pos>0 as three writes -- '\\n'*pos, then '\\r'+frame, then '\\x1b[A'*pos
    (tqdm/std.py:1493-1497). The old stream reader split on terminators, so the frame (which is never
    terminated) stranded in its buffer and was flushed by the NEXT redraw's leading '\\n' -- i.e. as a
    LOG LINE. Every nested-bar redraw appended one row, so a training run buried the log pane under
    hundreds of bar snapshots.

    Today's training nested bars four deep (its rounds, its batches, the simulator's and the solver's),
    so this fired constantly.

Run:  pytest tests/test_nav_and_gating.py
"""
import ast
import inspect
import textwrap
import os
import re
import tempfile
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # must precede any PySide6 import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")                                            # match the app (core/gui/__main__.py forces it)

from tqdm import tqdm                                             # noqa: E402

from tests._fixtures import (TYPED_MODEL, build_inference, build_part, build_run_host,  # noqa: E402
                             build_window, experiment_trained_for, forced_cfg as _forced_cfg,
                             install_config, prior_stub, qt_app,
                             spont_cfg as _spont_cfg)
import contextlib                                                  # noqa: E402
import functools                                                   # noqa: E402
import pytest                                                      # noqa: E402
from tests._fixtures import hopf_listed                           # noqa: E402


# the stub the pages read the prior from, named "" unless a test names it: the shared one is named "retrain_prior"
_prior_stub = functools.partial(prior_stub, name="")
def _posterior_stub(id_="post1", name="", truncation=None, x_obs_digest=None):
    """A LoadedPosterior-shaped stub: the steps now read ``.posterior`` off
    session.posterior rather than carrying it directly, so a bare ``object()`` no longer stands in
    wherever a dispatched call actually reaches ``session.posterior.posterior``."""
    post = type("Post", (), {"truncation": truncation, "x_obs_digest": x_obs_digest, "latent": object()})()
    return type("LoadedPosteriorStub", (), {"posterior": post, "id": id_, "name": name})()


def _set_posterior_stub(id_="post1", name="dev_long"):
    """A posterior on sets of recordings as the Narrowing round step reads one: its record says so, it averages no
    trainings and was narrowed around no observation."""
    from types import SimpleNamespace
    return SimpleNamespace(kind="posterior", id=id_, name=name, members=(), region=None,
                           manifest=SimpleNamespace(body={"mode": "sets"}, parents={}))
def test_no_module_of_the_window_reaches_for_the_old_box_that_named_no_cause():
    """``_config_error`` -- the box that read "The configuration could not be built." over whatever it had caught,
    a blank number and a bug in the parser alike -- is gone from the run host, and no module under core/gui names
    it, so no page can quietly route a failure back into a box that says nothing about what was wrong."""
    import ast
    from pathlib import Path
    import core.gui
    from core.gui.panels.run_host import RunHost
    assert not hasattr(RunHost, "_config_error")
    for path in sorted(Path(core.gui.__file__).parent.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        named = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "_config_error"]
        assert not named, f"{path.name} still routes a failure through _config_error"


# ── PRISM navigation redesign ────────────────────────────────────────────────────────────────────
def test_the_window_offers_three_appearance_choices_and_no_ticks():
    """The one place that offers the appearance, the Settings screen, shows Follow Windows, Light and
    Dark in its section and nothing else there: no time-of-day mode, no accent tick, no font tick and no note
    under it, and the window holds no menu of its own. A settings file an older build left opens on Follow Windows
    with nothing rewritten; the next choice rewrites the mode and leaves the two old keys alone."""
    from PySide6.QtWidgets import QAbstractButton, QLabel, QMenu
    from core.gui import settings as st
    from core.gui.screens.settings_screen import SettingsScreen

    qt_app()
    qs = st.settings()
    qs.setValue("appearance/mode", "auto")
    qs.setValue("appearance/system_accent", "1")
    qs.setValue("appearance/force_inter", "1")
    qs.sync()
    window = build_window()
    three = ["Follow Windows", "Light", "Dark"]
    assert window.findChildren(QMenu) == [], "the window holds a menu"
    settings = window.part("settings")
    radios = list(settings._radios.values())
    assert [r.text() for r in radios] == three
    assert settings.appearance.findChildren(QAbstractButton) == radios, "a tick among the appearance section"
    assert not [w for w in settings.findChildren(QLabel) if "Font changes" in w.text()]
    for gone in ("on_system_accent", "system_accent", "on_force_inter", "force_inter"):
        assert gone not in inspect.signature(SettingsScreen.__init__).parameters, gone
    for gone in ("_set_system_accent", "_set_force_inter"):
        assert not hasattr(window, gone), gone
    assert [r.text() for r in radios if r.isChecked()] == ["Follow Windows"]
    assert st.settings().value("appearance/mode") == "auto", "opening the window rewrote the stored mode"
    window.set_appearance_mode("dark")
    assert [r.text() for r in radios if r.isChecked()] == ["Dark"]
    after = st.settings()
    assert after.value("appearance/mode") == "dark"
    assert after.value("appearance/system_accent") == "1" and after.value("appearance/force_inter") == "1"

def test_every_step_opens_and_its_state_follows_the_session(store, typed_listed):
    """No step is ever disabled: whatever the session holds, each of the six steps opens as the page shown. The
    states the screen works out are the rules' own for that session, and which steps can start follows it: a
    model lets the prior start, a prior the training, a posterior the inference, and the checks, before the screen
    has read them, need the prior with the posterior, reading as the rules do with the screen's own summary of the
    checks. A store with no observation keeps the narrowing round waiting for one."""
    from core.gui import chain, keys, record_words
    from core.gui.session import SbiSession

    qt_app()
    inf = build_inference()
    assert not inf.tsnpe_panel.observation_on_offer()

    def opened():
        shown = []
        for step in keys.STEPS:
            inf.show_step(step.key)
            shown.append((inf.current_step(), inf.pages.currentWidget()))
        return shown

    pages = list(zip([step.key for step in keys.STEPS], inf.panels()))
    inf.session = SbiSession()
    for held, can_start in (((), [True, False, False, False, False, False]),
                            # a DRAFT (model applied) lets the Prior start -- where the bounds file builds the config
                            (("draft",), [True, True, False, False, False, False]),
                            (("cfg",), [True, True, False, False, False, False]),
                            (("posterior",), [True, True, False, False, True, False]),
                            (("inf_prior",), [True, True, True, True, True, False])):
        for name in held:
            setattr(inf.session, name, object())
        inf.refresh_gates()
        assert opened() == pages, held
        assert inf.checks_summary() is None, "the checks were read with no reading asked for"
        assert inf.step_states() == chain.step_states(inf.session, observation_on_offer=False,
                                                      label=record_words.label_of,
                                                      checks=inf.checks_summary()), held
        assert [state.can_start for state in inf.step_states()] == can_start, held

def test_the_narrowing_rounds_button_is_greyed_with_its_reason(typed_listed):
    """The narrowing round needs a posterior, its prior AND an observation on disk, and its start is greyed with the
    first of what it needs said beside it -- and its round must train on rows drawn inside a REGION of the prior,
    never by fitting the posterior.

    The second half is the one worth a test: proposing from the posterior instead of the restricted
    prior is TEMPERING, it contracts credible intervals with no new information, and SBC comes out
    flat anyway because it validates the flow against the proposal it was trained on. No check of
    step 4 would catch it, so the wiring is pinned here and the maths in
    tests/test_set_training.py::test_the_truncated_prior_is_the_base_density_inside_and_minus_inf_outside.
    """
    from types import SimpleNamespace
    from core.gui.session import SbiSession

    qt_app()
    inf = build_inference()
    inf.show_step("narrowing")
    assert inf.pages.currentWidget() is inf.tsnpe_panel is inf.panels()[5]

    posterior = SimpleNamespace(kind="posterior", id="q1", name="dev_long", members=(), region=None,
                                manifest=SimpleNamespace(body={"mode": "sets"}, parents={}))
    inf.session = SbiSession(cfg=object(), posterior=posterior); inf.refresh_gates()
    assert inf.step_states()[5].rail_words == "Needs a prior", "the narrowing round must not start on a posterior alone"
    inf.session.inf_prior = object(); inf.refresh_gates()
    assert inf.step_states()[5].rail_words in ("Needs an observation", "To come"), (
        "once a posterior and its prior exist the narrowing round waits for an observation alone")

    # The observation gate, driven through the list's own accessor rather than through the store's listing: a gate
    # test must not depend on what an earlier test wrote.
    panel = inf.tsnpe_panel
    panel.obs_picker.key = lambda: ""                    # nothing recorded yet
    panel.refresh_local_gates()
    assert not panel.foot.main_button.isEnabled() and panel.foot.reason.text().startswith(
        "Cannot start yet: needs an observation"), panel.foot.reason.text()
    panel.obs_picker.key = lambda: "20260910T120000"
    panel.names.name.setText("retrain_round1")
    panel.names.check_now()
    panel.refresh_local_gates()
    assert panel.foot.main_button.isEnabled(), panel.foot.reason.text()

    # The contract, checked against the CODE with docstrings stripped -- those docstrings necessarily
    # contain the word "proposal" while explaining what must not happen, and a naive text search on the
    # whole source flags the very comment that documents the rule. Two halves now: the STAGE draws the
    # region and hands it to the trainer as the narrowing its rows are drawn in, and the STEP does nothing but dispatch
    # it.
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from core.SBI import set_rounds
    from tests._fixtures import code_only

    code = code_only(set_rounds.round_sets)
    assert "region_of(" in code and "narrowing=narrowing" in code, \
        "round_sets does not draw a region and train inside it"
    for banned in ("set_default_x", "proposal"):
        assert banned not in code, (
            f"round_sets' CODE references '{banned}' -- it must sample the restricted PRIOR, never the "
            f"posterior; that is tempering, and SBC cannot detect it")

    tab = code_only(TSNPEPanel._start) + code_only(TSNPEPanel.main_pressed)
    assert "set_rounds.round_sets" in tab, "the page must dispatch the stage, not reimplement a round"
    for banned in ("trained_posterior", "region_of", "set_default_x", "proposal"):
        assert banned not in tab, (
            f"the round page's CODE references '{banned}' -- the round's science lives in "
            f"set_rounds.round_sets, and a second copy in the GUI is how the two drift apart")

def test_the_new_tab_knobs_are_forwarded_and_not_written_to_config(typed_listed):
    """Prior gained fields. Each must reach the build on the typed model's own kernel as an ARGUMENT, under the build's
    own keyword -- the stages bind those constants at import, so writing them would be a silent no-op and the run would
    use the defaults with nothing to say so. The Training page's call and the Checks step's are each held whole by
    their own tests, every argument from their forms."""
    from core.gui.session import SbiSession
    from core import config as _cfg
    from core.gui.panels.inference.prior_tab import _KERNEL_KEYWORDS
    from tests._fixtures import TYPED_MODEL

    qt_app()
    inf = build_inference(session=SbiSession(draft=object(), cfg=object(), inf_prior=_prior_stub(),
                                             posterior=_posterior_stub()))

    cap = {}
    inf.prior_panel.dispatch = lambda fn, *a, **k: cap.update(fn=fn, args=a, kwargs=k)

    # Prior: the seven settings of a build reach the stage as its arguments, through the page's own press, each typed
    # one step off the usual, with the name and the note typed: "Automatic" sends 0, and a number typed in its place
    # sends itself. A configuration stub that the draft hands back stands in for the candidate.
    pp = inf.prior_panel
    inf.session.posterior = None                 # what another prior asks before it lets a posterior go is held apart
    inf.session.cfg = _spont_cfg()
    type(inf.session.cfg).params_dict = {"k": (None, (0.01, 5.0))}      # a parameter, with its limits
    inf.session.draft = type("D", (), {"make_config": lambda self, **kw: inf.session.cfg, "model": TYPED_MODEL})()
    pp.show_view("build")
    pp.bounds_picker.repoint(_cfg.bounds_folder(TYPED_MODEL), "master.txt")    # the draft's model's folder
    pp.names.name.setText("forwarded_knobs_prior")
    pp.names.note.setText("from the master file")
    rows = pp.form.rows
    typed = {"num_iterations": _cfg.PRIOR_SWEEP_ITERATIONS + 1, "max_sets": _cfg.PRIOR_SWEEP_MAX_SETS + 1,
             "walk_step": _cfg.PRIOR_SWEEP_STEP * 2, "stability_units": float(_cfg.STABILITY_SWEEP_ND_UNITS) + 1.0,
             "min_cluster_size": _cfg.PRIOR_CLUSTER_MIN_SIZE + 1, "min_samples": _cfg.PRIOR_CLUSTER_MIN_SAMPLES + 1}
    for key, value in typed.items():
        rows[key].widget.setText(f"{value:g}" if isinstance(value, float) else str(value))
    batch_field = rows["sweep_batch"].widget
    assert batch_field.ticked_box.isChecked(), "the candidates per round did not open on Automatic"
    for automatic, batch in ((True, 0), (False, _cfg.PRIOR_SWEEP_BATCH + 1)):
        if not automatic:
            batch_field.ticked_box.setChecked(False)
            batch_field.field.setText(str(batch))
        cap.clear()
        pp._main_clicked()
        assert pp.foot.main_button.isEnabled(), pp.foot.reason.text()
        k = cap["kwargs"]
        assert {key: k[_KERNEL_KEYWORDS.get(key, key)] for key in (*typed, "sweep_batch")} == {
            **typed, "sweep_batch": batch}, k
    assert (k["name"], k["note"]) == ("forwarded_knobs_prior", "from the master file"), k
    # a name another prior takes during the sweep is dropped, not refused: the window asks the stage so
    assert k["if_name_taken"] == "unnamed", k
    assert _cfg.PRIOR_CLUSTER_MIN_SIZE != typed["min_cluster_size"], "the panel wrote PRIOR_CLUSTER_MIN_SIZE"


def test_posterior_from_scratch_is_gated_on_a_prior(typed_listed):
    """With no prior in use "Start training" is greyed, with its reason beside it, and the block for the run names no
    prior; a prior in use, with its configuration, lets it be pressed once a name is typed, and the block for the run
    names it, as text no one can edit. Step 1 holds the typed model, trained for the usual experiment."""
    from core.gui.session import SbiSession
    from tests._fixtures import install_draft, sets_draft, typed_cfg

    qt_app()
    inf = build_inference(session=SbiSession(cfg=typed_cfg()))
    install_draft(inf, sets_draft())
    pp = inf.posterior_panel
    pp.names.name.setText("retrain")
    pp.redraw()
    assert not pp.foot.main_button.isEnabled(), "training must be greyed without a prior"
    assert pp.foot.reason.text() == "Cannot start yet: needs a prior."
    assert not pp.prior_row.is_shown(), "a prior in use was named with none held"
    inf.session.inf_prior = prior_stub()                  # named retrain_prior
    pp.refresh_local_gates()
    assert pp.foot.main_button.isEnabled(), ("with a prior and its configuration, training is allowed",
                                             pp.foot.reason.text())
    assert pp.prior_row.is_shown() and pp.prior_row.label.text() == "Prior in use: retrain_prior"
    inf.session.cfg = None                                # a prior with no configuration makes no training
    pp.refresh_local_gates()
    assert pp.foot.reason.text() == "Cannot start yet: needs a prior." and not pp.prior_row.is_shown()


def test_the_inference_pickers_open_on_the_folders_of_the_model_step_one_opens_on(typed_listed):
    """Before a model is in use, the Inference page's lists of saved bench experiments and of cell files stand in the
    folders of the model step 1 opens on, the typed model's own, never in a built-in model's."""
    from core import config
    from tests._fixtures import TYPED_MODEL

    qt_app()
    page = build_inference().infer_panel
    assert page.bench_picker.base_path == config.bench_experiments_folder(TYPED_MODEL)
    assert page.cell_picker.base_path == config.cells_folder(TYPED_MODEL)


def test_inference_pickers_repoint_from_draft_and_config():
    """The Prior page's list of bounds files follows the applied model (new_draft), and the Inference page's list of
    cell files follows the model in use as the page reads -- neither page has its own list of models."""
    from core import config
    from core.gui.session import ConfigDraft

    qt_app()
    inf = build_inference()

    inf.new_draft(ConfigDraft(model="HOPF", experiment=""))
    assert inf.prior_panel.bounds_picker.base_path == config.bounds_folder("HOPF")
    assert inf.session.cfg is None, "a draft alone must not produce a config"

    class Cfg:
        model = "HOPF"
        params_dict = {}      # the Inference step validates a picked cell against these
        rescale_params = {}
        force_params_dict = {}
        has_forcing = False   # mirrors SimConfig.has_forcing (empty force_params_dict)
        observation_mode = "spontaneous"

    install_config(inf, Cfg())
    inf.infer_panel.read_facts()                 # the page reads the model in use as it reads, never handed it
    assert inf.infer_panel.cell_picker.base_path == config.cells_folder("HOPF")
    assert inf.session.draft is not None, "a configuration set in place must not wipe the draft/session"

def test_a_new_file_row_starts_blank_and_floatfield_accepts_none():
    """``FloatField(None)`` is an EMPTY box; every other default still shows its number, including the
    several call sites that hand it a pre-formatted string. A recording's frame interval is typed, never derived: a new
    file row of the table of recordings opens with its file and its frame interval blank, a drive's frequency and its
    amplitude blank, and a row given a value shows it."""
    from core.gui.widgets.labeled_inputs import FloatField
    from core.gui.widgets.recording_groups import FileRow, RecordingGroups
    from tests._fixtures import qt_app

    qt_app()
    assert FloatField(None).text() == ""
    assert FloatField(None).value_or_none() is None
    assert FloatField(None).value() == 0.0, "value() keeps its 0.0 fallback: value_or_none() is the rule"
    assert FloatField(0.0).text() == "0.0" and FloatField(2.5).text() == "2.5"
    assert FloatField("0.33").text() == "0.33", "the string call sites (config/prior/posterior tabs) stand"

    assert FileRow(1).interval.text() == "" and FileRow(1).value() == (None, None)
    given = FileRow(1)
    given.set_value(("/tmp/a.npy", 1.5))
    assert given.interval.text() == "1.5" and given.value() == ("/tmp/a.npy", 1.5), "a value handed still shows"

    table = build_part(RecordingGroups)
    assert [entry.interval for entry in table.entries()] == [None], "the table opens with one blank row"
    drive = table.add_drive(1)
    assert drive.tone_values() == ((None, None),) and table.entries()[-1].interval is None


def test_config_units_control_declares_units_and_validates_them(typed_listed):
    """Units DECLARE what the numbers in the files mean (never converting them). Typed units must reach
    the built config, and unusable tokens must be rejected when the model is applied -- not mid-run. The hair bundle's
    numbers read in seconds are a model a thousand times slower, which its experiment's frames cannot simulate: that is
    refused under the bounds, and the configuration of no experiment holds the units all the same."""
    import dataclasses
    from core.config import bounds_folder
    from core.refusals import Refusal
    from tests._fixtures import TYPED_MODEL

    qt_app()
    screen = build_inference()
    cfgp = screen.config_panel
    assert cfgp.model_combo.currentText() == TYPED_MODEL
    units = cfgp.units_choice

    units.setCurrentIndex(units.findData("file"))                    # the model's units file
    assert cfgp._units_override() is None

    units.setCurrentIndex(units.findData("typed"))                   # typed
    cfgp.units_text.setText("nm s pN Hz")
    assert cfgp._units_override() == ("nm", "s", "pN", "Hz")
    cfgp._build_config()
    draft = screen.session.draft
    assert draft is not None and draft.units_override == ("nm", "s", "pN", "Hz")

    bounds = bounds_folder(TYPED_MODEL) / "master.txt"      # the typed model is configured on its own files
    if bounds.exists():
        with pytest.raises(Refusal, match="must be below 3 s, and it is 40 s") as refused:
            draft.make_config(str(bounds))
        assert refused.value.field == "bounds"
        cfg = dataclasses.replace(draft, experiment="").make_config(str(bounds))
        assert (cfg.time_unit, cfg.freq_unit) == ("s", "Hz")
        # Hz alongside s IS self-consistent (unlike Hz alongside ms), so no warning
        assert cfg.check_unit_consistency() == []
        assert abs(30.0 * cfg.freq_si_to_cell - 30.0) < 1e-12, "in an `s` cell, 30 Hz stays 30"

    before = screen.session.draft
    refused = []
    cfgp._refusal = lambda exc: refused.append(exc)            # the shared question, recorded instead of shown
    cfgp.units_text.setText("notaunit")                         # must be refused, draft left alone
    cfgp._build_config()
    assert screen.session.draft is before
    assert len(refused) == 1 and refused[0].field == "units", refused
    assert "notaunit" in str(refused[0]), "the message must name the token it could not resolve"

def test_the_direct_entry_grid_round_trips_its_bounds_file():
    """Hand-entered bounds must reproduce the parsed file exactly (same names, same ORDER --
    simulators bind parameter columns positionally), and must refuse unparseable or inverted input."""
    from core.config import bounds_folder
    from core.Helpers import file_manager
    from core.gui.widgets.param_grid import BoundsGrid

    qt_app()
    bounds = bounds_folder(TYPED_MODEL) / "master.txt"

    p, r, f, _ = file_manager.parse_bounds_file(str(bounds))
    grid = BoundsGrid()
    from PySide6.QtWidgets import QScrollArea
    assert grid.findChildren(QScrollArea) == [], "the grid scrolls in a box of its own inside its scrolling page"
    assert grid.problems(), "an unloaded grid must report a problem rather than build nothing"
    grid.load(p, r, f)
    assert grid.problems() == []
    gp, gr, gf = grid.to_dicts()
    for got, want in ((gp, p), (gr, r), (gf, f)):
        assert list(got) == list(want), "parameter ORDER must survive the round trip"
        for name in want:
            assert got[name][1] == want[name][1], name

    grid._rows[("PARAM", "k")].lo.setText("")                    # unparseable -> refused, not 0.0
    assert any("k" in m for m in grid.problems())
    grid._rows[("PARAM", "k")].lo.setText("9")                   # min > max -> refused
    grid._rows[("PARAM", "k")].hi.setText("1")
    assert any("less than" in m for m in grid.problems())


def test_help_badge_carries_its_text():
    from core.gui.widgets.help_badge import HelpBadge
    qt_app()
    assert HelpBadge("what this does").toolTip() == "what this does"


def test_the_round_hands_its_observation_by_its_id_to_be_read_in_its_run(monkeypatch):
    """The round reads the observation chosen by the set path's own reader, which checks the record against the
    configuration in use, but in its run, as it begins, never at the press on the window's thread: the press reads
    nothing and hands the stage the observation by its id. Read in the run, the stage is handed what the reader read; a
    refusal of the reading is the Refusal it is, which the run says as any refusal made before anything was spent, and
    a fault in it is the bare exception, never re-phrased, which the run says as its fault."""
    import types
    from core.gui.session import SbiSession
    from core.gui.worker import ReadInTheRun
    from core.refusals import Refusal
    from core.SBI import set_inference, set_rounds
    from tests._fixtures import qt_app

    qt_app()
    inf = build_inference(session=SbiSession(cfg=object(), inf_prior=_prior_stub(),
                                             posterior=_set_posterior_stub()))
    panel = inf.tsnpe_panel
    panel.obs_picker.key = lambda: "20260910T120000"
    sentinel = types.SimpleNamespace(id="20260910T120000", name="obs")
    sent, read = [], []
    panel.dispatch = lambda fn, *a, **k: (sent.append((fn, a, k)), True)[1]
    monkeypatch.setattr(set_inference, "load_set_observation",
                        lambda store, cfg, ref: (read.append(ref), sentinel)[1])
    panel.names.name.setText("retrain_round1")
    panel.main_pressed()
    fn, args, kwargs = sent[-1]
    handed = args[3]
    assert fn is set_rounds.round_sets and isinstance(handed, ReadInTheRun), args
    assert (handed.kind, handed.id, read) == ("observation", "20260910T120000", []), "the press read the observation"
    assert "store" not in kwargs, "the GUI names no store; build_app installs the default"
    assert kwargs["if_name_taken"] == "unnamed", kwargs
    assert handed.read() is sentinel and read == ["20260910T120000"], "the run must be handed the observation READ"

    def _refuse(store, cfg, ref):
        raise Refusal("The observation '20260910T120000' was made for the experiment 'bench', but the posterior in use "
                      "was trained for 'development'.", field="observation")

    monkeypatch.setattr(set_inference, "load_set_observation", _refuse)
    panel.main_pressed()
    with pytest.raises(Refusal) as refused:
        sent[-1][1][3].read()
    assert refused.value.field == "observation" and "'bench'" in str(refused.value), refused.value

    def _bug(store, cfg, ref):
        raise RuntimeError("observation.pt is not a tensor")

    monkeypatch.setattr(set_inference, "load_set_observation", _bug)
    panel.main_pressed()
    with pytest.raises(RuntimeError) as fault:
        sent[-1][1][3].read()
    assert not isinstance(fault.value, Refusal) and str(fault.value) == "observation.pt is not a tensor"


def test_a_refusal_that_says_what_to_do_has_no_place_named_beneath_it():
    """A refusal whose message says itself how to go on names a setting that is not what is to be changed: nothing stands
    beneath it. Any other is told where its setting is."""
    from core.gui import fields as gui_fields
    from core.refusals import Refusal
    said = Refusal("Start PRISM again.", field="model", says_what_to_do=True)
    assert gui_fields.fix_of(said) == "" == gui_fields.fix_of(said, here="training")
    assert gui_fields.fix_of(Refusal("No such model.", field="model")) == gui_fields.fix_sentence("model") != ""


def test_every_field_key_has_a_window_control_and_the_fix_sentences_name_it():
    """The window's half of the refusal contract. A Refusal names its field by a key and never a box,
    tab, button or flag; the yellow "Check your inputs" box gets its "how to fix here" line from ONE
    table, and the step pages label their rows from the same table (label(key)),
    so a control is named in one place and a renamed one cannot leave a stale sentence behind.

    (a) the table knows every registry key and no other -- an unmapped key would show a refusal
        with no way out, and an entry nobody raises is a sentence that can go stale unseen;
    (b) every tuple names places of the window by their keys -- a step or a part -- listed in the window's own order
        (the parts as the rail lists them, a part's steps as it shows them), and never a part that has steps by its
        name alone, which would send a person to whichever step it showed last; every place named is read off the
        built window: moved there, it is the place in sight, and the rail has its part's row; a tuple has a
        non-empty label and renders the box sentence, which names its places in their order in the words the rail's
        places are written in; a sentence entry is returned verbatim, has no label, and types no place's words
        itself (read off the table's own source), so a place renamed in the table of places is renamed in it too; a
        None entry says nothing and has no label; no sentence names a tab or a screen; and none of the three ever
        raises from fix_sentence, which runs while a refusal is being shown;
    (c) every sentence a user can read under a refusal, verbatim, in one table: one for each key the
        window has a control for, among them each way places are joined (one step, several steps, one part)
        and the consents, which quote
        their controls' own text (posterior_tab.py:232, tsnpe_tab.py:102, the Inference page's main button), so a
        reworded label, a renamed place or a place moved in a list is seen as a change of what a person
        reads;
    (d) the keys with no window control are exactly the settings the window does not expose (the device), the
        settings of today's design, its checks' and its inference's among them, which the window no longer trains,
        checks or infers on, the pass rule's sizes, and the checks' settings no form offers, so a key with no control
        renders no window sentence;
    (e) every refusal of the Inference step's table of recordings, whichever recording or box it names, names the
        table's row, and a refusal of a design read at a check, or of the experiment the table's drives are saved as,
        says on its step where to correct it.
    """
    import core.gui.fields as gui_fields
    from core.refusals import FIELDS

    # (a) the same key set, in both directions
    assert set(gui_fields.CONTROL) == set(FIELDS), (
        f"only in CONTROL: {sorted(set(gui_fields.CONTROL) - set(FIELDS))}; "
        f"only in FIELDS: {sorted(set(FIELDS) - set(gui_fields.CONTROL))}")

    # (b) the three shapes. A tuple names places of the window by their keys, and every place it names
    # is read off the built window: moved there, the window shows it, and the rail has its part's row.
    import re
    from core.gui import keys
    qt_app()
    window = build_window()
    steps, parts = {step.key for step in keys.STEPS}, {part.key for part in keys.PARTS}
    rail = [part.key for part in keys.PARTS]

    def order(name):
        """Where a place stands in the window: its part in the rail, then its step in the part."""
        if name in steps:
            return rail.index("inference"), [step.key for step in keys.STEPS].index(name)
        return rail.index(name), -1

    named = set()
    for key, entry in gui_fields.CONTROL.items():
        if isinstance(entry, tuple):
            place, text = entry
            names = place if isinstance(place, tuple) else (place,)
            assert names and all(n in steps | parts for n in names), f"{key}: {place!r} is not a place"
            assert len(set(names)) == len(names), f"{key}: a place named twice: {place!r}"
            assert list(names) == sorted(names, key=order), f"{key}: places not in the window's order: {place!r}"
            assert "inference" not in names, f"{key}: a part that has steps named by its name alone: {place!r}"
            named |= set(names)
            assert isinstance(text, str) and text, f"{key}: empty label"
            assert gui_fields.label(key) == text
            # the box by its label, then each place in the table's order, as the rail's places are written
            # a setting of the Training page alone is named by no page of the old kind, and on that page as any row is
            if key in gui_fields.ON_TRAINING_ALONE:
                assert names == ("training",) and gui_fields.fix_sentence(key) == "", key
                assert gui_fields.fix_sentence(key, here="training") == f"Set it in '{text}' on this page.", key
                continue
            sentence, at = gui_fields.fix_sentence(key), 0
            assert sentence.startswith(f"Set it in the '{text}' box in ") and sentence.endswith("."), sentence
            for name in names:
                found = sentence.find(keys.place_words(name), at)
                assert found > at, f"{key}: {keys.place_words(name)!r} is not in its turn in {sentence!r}"
                at = found
        elif isinstance(entry, str):
            assert entry.endswith("."), f"{key}: a fix sentence ends with a period: {entry!r}"
            assert gui_fields.fix_sentence(key) == entry
            with pytest.raises(KeyError):
                gui_fields.label(key)
        else:
            assert entry is None, f"{key}: {entry!r} is none of the three shapes"
            assert gui_fields.fix_sentence(key) == ""
            with pytest.raises(KeyError):
                gui_fields.label(key)
        assert not re.search(r"\b(tab|screen)\b", gui_fields.fix_sentence(key)), gui_fields.fix_sentence(key)
    # A sentence entry names its places through the table of places and never types their words: read off
    # the table's own source, no literal part of a sentence entry holds a place's words.
    words = {keys.place_words(p.key) for p in keys.PARTS + keys.STEPS} | {p.name for p in keys.PARTS + keys.STEPS}
    table = next(node.value for node in ast.walk(ast.parse(inspect.getsource(gui_fields)))
                 if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "CONTROL")
    typed = [(k.value, w) for k, v in zip(table.keys, table.values)
             for c in ([v] if isinstance(v, ast.Constant) else v.values if isinstance(v, ast.JoinedStr) else [])
             if isinstance(c, ast.Constant) and isinstance(c.value, str)
             for w in sorted(words) if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", c.value)]
    assert len(table.keys) == len(gui_fields.CONTROL) and not typed, f"place words typed in a sentence entry: {typed}"
    for name in sorted(named):
        part, page = ("inference", name) if name in steps else (*name.split("/"),) if "/" in name else (name, None)
        window.go_to(part, page)
        now = window.current_place()
        assert now[0] == part and page in (None, now[1]), (name, now)
        assert window.shell.rail.row(part).place == keys.part(part), name
    assert gui_fields.fix_sentence(None) == ""
    assert gui_fields.fix_sentence("no_such_key") == ""
    with pytest.raises(KeyError):
        gui_fields.label("no_such_key")

    # (c) verbatim: every sentence a user can read under a refusal, in the table's order
    sentences = {
        # an averaged training's settings, on the Training step's form, and each but the count on the narrowing round's,
        # whose trainings are the posterior in use's
        "trainings": "Set it in the 'Trainings to average' box in step 3, Training.",
        "wall_s": "Set it in the 'Time for each training' box in step 3, Training, or step 6, Narrowing round.",
        "pass_rows": "Set it in the 'Rows a training pass' box in step 3, Training, or step 6, Narrowing round.",
        "validation_rows": "Set it in the 'Validation rows' box in step 3, Training, or step 6, Narrowing round.",
        "max_passes": "Set it in the 'Most passes' box in step 3, Training, or step 6, Narrowing round.",
        "continue_after": ("Look at the kept trainings in step 3, Training, or the kept narrowing rounds in step 6, "
                           "Narrowing round: an average begun and not finished stands there with its Continue."),
        "n_directions": "Set it in the 'Directions narrowed' box in step 6, Narrowing round.",
        "hpd_level": "Set it in the 'Region level' box in step 6, Narrowing round.",
        "observation": "Set it in the 'Observation' box in step 6, Narrowing round.",
        # the checks' own settings, on the Checks step's form
        "observations": "Set it in the 'Observations at each step' box in step 4, Checks.",
        "rows": "Set it in the 'Held-out rows' box in step 4, Checks.",
        # a training's seed, and a narrowing round's; a check's run draws its own
        "seed": "Set it in the 'Seed' box in step 3, Training, or step 6, Narrowing round.",
        "num_iterations": "Set it in the 'Sweep rounds' box in step 2, Prior.",
        "sweep_batch": "Set it in the 'Candidates per round' box in step 2, Prior.",
        "max_sets": "Set it in the 'Stable sets to collect' box in step 2, Prior.",
        "walk_step": "Set it in the 'Random-walk step' box in step 2, Prior.",
        "stability_units": "Set it in the 'Stability test length' box in step 2, Prior.",
        "min_cluster_size": "Set it in the 'Smallest cluster' box in step 2, Prior.",
        "min_samples": "Set it in the 'Cluster density' box in step 2, Prior.",
        "accept_truncated": ("Answer 'Load this posterior' in the question that loading a posterior from a narrowing "
                             "round asks in step 3, Training."),
        "accept_other_observation": "Answer the question that 'Run inference' asks in step 5, Inference.",
        "name": ("Choose another name in 'Name' in step 2, Prior, or step 3, Training, or in 'Name of the inference' "
                 "in step 5, Inference."),
        # the two of Records, where the list and the Note box are no form rows
        "artifact": "Select an artifact in the list in Records.",
        "note": "Change it in 'Note' in step 5, Inference, or in the Note box in Records.",
        "bounds": "Set it in the 'Bounds file' box in step 2, Prior.",
        "cell": "Set it in the 'Cell file' box in step 5, Inference.",
        "units": "Set it in the 'Units' box in step 1, Model and options.",
        "model": "Set it in the 'Model' box in step 1, Model and options.",
        "prior": "Set it in the 'Saved prior' box in step 2, Prior.",
        "posterior": "Set it in the 'Saved posterior' box in step 3, Training.",
        "n_samples": "Set it in the 'Posterior draws' box in step 5, Inference.",
        "observation_name": "Set it in the 'Name of the observation' box in step 5, Inference.",
        # an inference on sets of recordings: the table, every recording's frame interval, the phase and the design
        "recordings": "Set it in the 'Recordings, grouped by drive' box in step 5, Inference.",
        "recording": "Set it in the 'Recordings, grouped by drive' box in step 5, Inference.",
        "recording_condition": "Set it in the 'Recordings, grouped by drive' box in step 5, Inference.",
        "recording_length": "Set it in the 'Recordings, grouped by drive' box in step 5, Inference.",
        "recording_interval": "Set it in the 'Recordings, grouped by drive' box in step 5, Inference.",
        "recording_columns": "Set it in the 'Recordings, grouped by drive' box in step 5, Inference.",
        "frame_interval": "Set it in the 'Frame interval of every recording' box in step 5, Inference.",
        "drive_phase": "Set it in the 'Drive phase at the first frame' box in step 5, Inference.",
        "design": "Set it in the 'Set of recordings to simulate' box in step 5, Inference.",
        # the variables its recordings record: one not the posterior's, and a set of them its training never drew
        "variables": "Set it in the 'Variables recorded' box in step 5, Inference.",
        "variables_drawn": "Set it in the 'Variables recorded' box in step 5, Inference.",
        # the identifiability report's page of the Checks step: its threshold, the posteriors that confirm its claims,
        # and the draws the local map reads
        "threshold": "Set it in the 'Threshold' box in step 4, Checks.",
        "confirm": "Set it in the 'Confirming' box in step 4, Checks.",
        "prior_draws": "Set it in the 'Draws from the prior' box in step 4, Checks.",
        "experiment": "Set it in the 'Experiment for training' box in step 1, Model and options.",
        "experiment_name": "Choose another name in 'Name' in Your own models.",
        "sets": "Set it in the 'Statistic sets' box in step 1, Model and options.",
        "learned": "Set it in the 'Statistic sets' box in step 1, Model and options.",
        # a part by its name alone
        "equation": "Set it in the 'Equations' box in Your own models.",
        "init": "Set it in the 'Starts at' box in Your own models.",
        "expression": "Set it in the 'Named expressions' box in Your own models.",
        "drive": "Set it in the 'Drives' box in Your own models.",
        "constant": "Set it in the 'Constants' box in Your own models.",
        "param_value": "Set it in the 'Usual value' box in Your own models.",
        "param_min": "Set it in the 'Range searched' box in Your own models.",
        "param_max": "Set it in the 'Range searched' box in Your own models.",
        "scale": "Set it in the 'Scales' box in Your own models.",
        "ranges": "Set it in the 'Name of the ranges' box in Your own models.",
        # the thing to correct is the file, so the sentence names no box
        "plan": "Correct the file, then choose the plan again.",
        # a kept training refused: where the kept trainings and the kept rounds are listed, each with why it cannot be
        # resumed
        "resume_fit": ("Look at the kept trainings in step 3, Training, or the kept narrowing rounds in step 6, "
                       "Narrowing round."),
    }
    rendered = {key: gui_fields.fix_sentence(key) for key in gui_fields.CONTROL if gui_fields.fix_sentence(key)}
    differ = {key: (rendered.get(key), sentences.get(key)) for key in sorted(rendered.keys() | sentences.keys())
              if rendered.get(key) != sentences.get(key)}
    assert not differ, f"(as rendered, as written here): {differ}"
    # the sizes of a training stand on the Training step and the narrowing round's, which trains as many trainings
    assert gui_fields.CONTROL["pass_rows"] == (("training", "narrowing"), "Rows a training pass")

    # (d) no window control: the settings the window does not expose, and the tool-only set
    assert gui_fields.ON_TRAINING_ALONE == set()
    assert {k for k, e in gui_fields.CONTROL.items() if e is None} == {
        "device",
        # the frames of a call and of a batch, measured on the card for each training on sets of recordings
        "batch_frames", "call_frames",
        # the predictive check's sizes, which only the command line sets
        "draws", "predictive_observations",
        # the local map's replicates and how it reads a point, which only the command line sets
        "replicates", "route"}
    assert gui_fields.CONTROL["resume_fit"] == ("Look at the kept trainings in step 3, Training, or the kept narrowing "
                                                "rounds in step 6, Narrowing round.")
    # a model being typed has a name and units of its own, on the page it is typed on, and none of its refusals sends a
    # person to a step
    assert [gui_fields.fix_sentence(key, here="models") for key in ("model", "units", "bounds", "experiment_name")] == [
        "Set it in 'Name' on this page.", "Set it in 'Units' on this page.",
        "Correct that file, or move it out of the model's folder.", "Set it in 'Name' on this page."]
    assert not [key for key in ("model", "units", "bounds", "cell", "experiment", "experiment_name", "ranges", "equation", "init",
                                "expression", "drive", "constant", "param_value", "param_min", "param_max", "scale")
                if "step" in gui_fields.fix_sentence(key, here="models")]

    # (e) the table's row names every refusal of the table; a design and the bench experiment on their own steps
    table = {key for key, entry in gui_fields.CONTROL.items() if entry == ("infer", "Recordings, grouped by drive")}
    assert table == {"recordings", "recording", "recording_condition", "recording_length", "recording_interval",
                     "recording_columns"}
    assert gui_fields.fix_sentence("design", here="checks") == (
        "Correct the set's file in the model's folder of experiments.")
    assert gui_fields.fix_sentence("experiment", here="infer") == (
        "Change the recordings, grouped by drive, on this page: their drives are saved as an experiment.")
    # what the report's page and the rough report's page hold under a key the table names on another step
    assert {key: gui_fields.fix_sentence(*key) for key in gui_fields.ON_A_STEP if key[0] not in ("design", "experiment")
            } == {
        ("cell", "checks"): "Choose the points in 'Points of the map' on this page.",
        ("cell", "model"): "Choose the points in 'Points to read' on this page.",
        ("prior_draws", "model"): "Set it in 'Draws from the box' on this page.",
        ("variables", "model"): "Tick the variables in 'Variables' on this page.",
        ("bounds", "model"): "Choose it in 'Bounds file' on this page."}
    assert gui_fields.fix_sentence("threshold", here="checks") == "Set it in 'Threshold' on this page."
    assert gui_fields.fix_sentence("recording", here="infer") == "Set it in 'Recordings, grouped by drive' on this page."


def test_the_inference_tabs_route_builder_failures_by_kind_and_no_longer_call_config_error(monkeypatch, tmp_path,
                                                                                            typed_listed):
    """The Prior page builds the configuration a press would hand the run as it reads its facts. A Refusal from that
    builder (a bounds file the parser will not take, a units declaration that does not parse) says its own sentence
    under "Bounds file" and as an "Error." that greys the main button; a bug in the builder says its kind and its words
    the same way, for it is read as the page reads and no box may open then. Nothing is asked, installed on the session
    or dispatched either way, and a press reads again and starts nothing.

    And a source pin, because the routing is a rule for every inference step: none of
    core/gui/panels/inference/*.py calls _config_error any more. That method was retired altogether
    once the four section panels were converted; the pin stays, because the scan is what stops a new
    step reintroducing the call."""
    import types
    import core.gui.panels.inference as inference_pkg
    from core import config
    from core.gui.session import SbiSession
    from core.refusals import Refusal
    from tests._fixtures import TYPED_MODEL, all_asked, forget_asked, qt_app

    qt_app()
    inf = build_inference()
    pp = inf.prior_panel
    reached = []
    pp.dispatch = lambda fn, *a, **k: reached.append(("dispatched", fn))
    pp.bounds_picker.repoint(config.bounds_folder(TYPED_MODEL), "master.txt")   # the drafts' model's folder
    pp.names.name.setText("retrain_prior")

    def _refusing(bounds_path=None, *, bounds_dicts=None):
        raise Refusal("The units are not parseable: 'furlong' is not a length unit.", field="units")

    def _buggy(bounds_path=None, *, bounds_dicts=None):
        raise ZeroDivisionError("division by zero")

    def said():
        line = pp.form.rows["bounds"].line
        return (line.kind, line.words), pp.foot.main_button.isEnabled(), pp.foot.reason.text()

    for builder, sentence in ((_refusing, "The units are not parseable: 'furlong' is not a length unit."),
                              (_buggy, "The bounds file cannot be read: ZeroDivisionError: division by zero")):
        inf.session = SbiSession(draft=types.SimpleNamespace(make_config=builder, model=TYPED_MODEL))
        forget_asked()
        pp.read_facts()
        assert said() == (("err", sentence), False, "Cannot start: the bounds file cannot be read."), said()
        pp._main_clicked()
        assert all_asked() == [] and reached == [] and inf.session.cfg is None

    # A bounds file that vanished between the list's reading and the press, through the REAL builder:
    # cli.make_sim_config refuses it by the input kind, and the page says so under the list.
    from core import cli
    gone = str(tmp_path / "gone.txt")
    pp.bounds_picker.selected_path = lambda: gone

    def _real(bounds_path=None, *, bounds_dicts=None):
        return cli.make_sim_config(TYPED_MODEL, ["k"], True, bounds_path, bounds_dicts=bounds_dicts)

    inf.session = SbiSession(draft=types.SimpleNamespace(make_config=_real, model=TYPED_MODEL))
    pp.read_facts()
    assert said()[0] == ("err", f"The bounds file was not found: {gone!r}."), said()
    assert reached == [] and all_asked() == []

    for path in sorted(Path(inference_pkg.__file__).parent.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "_config_error"]
        assert not calls, f"{path.name} still routes a failure through _config_error"


def _choose(combo, row):
    """A USER's pick of ``row``, the way QComboBox makes one from its popup: the index moves
    (``currentIndexChanged``, only when it changes) and THEN ``activated`` is emitted. A programmatic
    move -- a refresh, restore_key, a run's result slot -- emits only the first, and that difference
    is what the saved-run viewer keys its figures on."""
    combo.setCurrentIndex(row)
    combo.activated.emit(row)


def _settle(app):
    """Give the event loop its turn: the viewer judges the SETTLED selection one turn after an index
    change, so a refresh's passing states are never mistaken for a choice."""
    for _ in range(3):
        app.processEvents()


def test_step_one_shows_no_setting_of_the_earlier_frequency_response_and_no_draft_carries_one():
    """Step 1 shows neither the drive amplitude nor the band of today's frequency response, nor the kind of observation,
    for the design it trains reads no frequency response, and a chain of loads applies no model the list does not
    hold, one PRISM once shipped among them; no draft carries either, and the help names neither."""
    from core.gui.panels.inference.help_text import HELP
    from core.gui.session import ConfigDraft
    from tests._fixtures import qt_app

    qt_app()
    screen = build_inference()
    cfgp = screen.config_panel
    assert not {"chi_f0", "chi_freq_bounds", "chi_mode"} & set(cfgp.form.rows), sorted(cfgp.form.rows)
    before = screen.session.draft
    assert not cfgp.apply_quietly("NADROWSKI", {}) and screen.session.draft is before
    assert cfgp.cannot_take("NADROWSKI") == "the model NADROWSKI is not among the models"
    draft = ConfigDraft(model="NADROWSKI", experiment="")
    assert not hasattr(draft, "chi_f0") and not hasattr(draft, "chi_freq_bounds"), draft
    # The help names neither: no form of the window shows them.
    assert not {"chi_f0", "chi_range"} & set(HELP)

def test_the_config_tab_refuses_bad_units_at_the_click_and_dispatches_nothing(typed_listed):
    """At Apply, a bad box is a Refusal naming its field, told through _refusal (the shared question), and the session
    is left exactly as it was: no new draft, no re-gate. Typed units left BLANK are refused, never read as the model's,
    and units that do not parse are refused naming what was typed; neither names a box or a step. With the units from
    the model's file Apply goes through, the experiment and the statistic sets as the form shows them."""
    from core.gui.session import HYBRID
    from core.refusals import Refusal
    from tests._fixtures import TYPED_MODEL, qt_app

    qt_app()
    screen = build_inference()
    cfgp = screen.config_panel
    refused, drafts = [], []
    cfgp._refusal = lambda exc: refused.append(exc)      # the shared question, recorded instead of shown
    screen.new_draft = lambda draft: drafts.append(draft)

    def apply():
        """Apply as the form stands; the new refusals."""
        before = len(refused)
        cfgp._build_config()
        return refused[before:]

    cfgp.units_choice.setCurrentIndex(cfgp.units_choice.findData("typed"))
    cfgp.units_text.setText("")
    got = apply()
    assert len(got) == 1 and isinstance(got[0], Refusal), got
    assert got[0].field == "units" and "blank" in str(got[0]), got
    cfgp.units_text.setText("notaunit")
    got = apply()
    assert len(got) == 1 and got[0].field == "units" and "notaunit" in str(got[0]), got
    assert drafts == [], "a refused Apply must not touch the session"
    cfgp.units_choice.setCurrentIndex(cfgp.units_choice.findData("file"))
    assert apply() == [] and len(drafts) == 1, (refused, drafts)
    draft = drafts[0]
    assert (draft.model, draft.experiment, draft.sets, draft.learned, draft.units_override) == (
        TYPED_MODEL, "development", HYBRID, True, None), draft


def _prior_step():
    """The inference screen with its first step applied, the typed model, whose list of bounds files is the Nadrowski
    model's, as a chain applies it, and its second step, not shown: the build view, the master bounds file selected, a
    name typed and the facts read. The test lists the typed model (``typed_listed``)."""
    from tests._fixtures import TYPED_MODEL, qt_app
    qt_app()
    screen = build_inference()
    first = screen.config_panel
    assert first.apply_quietly(TYPED_MODEL, {})
    page = screen.prior_panel
    page.show_view("build")
    page.bounds_picker.restore_key("master.txt")
    page.names.name.setText("retrain_prior")
    page.read_facts()
    return screen, page


#: Each rule of a build at both of its ends: the setting, what is typed, and the line under its field, or None where
#: that end passes. A rule that reads one row's value for another's, or moves an end by one, is seen here.
_PRIOR_RULE_ENDS = [
    ("num_iterations", "0", "Sweep rounds must be at least 1."),
    ("num_iterations", "1", None),
    ("sweep_batch", "-1", "Candidates per round must be at least 0."),
    ("sweep_batch", "0", None),
    ("max_sets", "0", "Stable sets to collect must be at least 1."),
    ("max_sets", "1", None),
    ("walk_step", "0", "Random-walk step must be greater than 0."),
    ("walk_step", "0.001", None),
    ("walk_step", "1e999", "Random-walk step must be a finite number."),
    ("stability_units", "-5", "Stability test length must be greater than 0."),
    ("stability_units", "0.5", None),
    ("min_cluster_size", "1", "Smallest cluster must be at least 2."),
    ("min_cluster_size", "2", None),
    ("min_samples", "0", "Cluster density must be at least 1."),
    ("min_samples", "1", None),
    ("min_cluster_size", "", "Smallest cluster is blank."),
    ("walk_step", "0,5", "Use a point as the decimal sign."),
]


@pytest.mark.parametrize("key, typed, line", _PRIOR_RULE_ENDS, ids=[f"{k}={v}" for k, v, _ in _PRIOR_RULE_ENDS])
def test_each_setting_of_a_build_says_its_rule_greys_the_build_and_refuses_the_press_alike(key, typed, line, store,
                                                                                         typed_listed):
    """The seven settings a build reads keep their one table of rules. A value that breaks a rule says the rule under its
    field, built from the row's label, and greys "Build a new prior" with "a setting cannot be used"; a press made past
    the button by code is refused in the same words with what it found and the usual value, and nothing is dispatched.
    The end that passes says nothing. A blank, a number that is no number and a comma are the field's own words."""
    from core.refusals import default_clause
    screen, page = _prior_step()
    sent, refused = [], []
    page.dispatch = lambda fn, *a, **k: sent.append((fn, a, k))
    page._refusal = lambda exc: refused.append(exc)
    row = page.form.rows[key]
    if key == "sweep_batch":
        row.widget.ticked_box.setChecked(False)
        row.widget.field.setText(typed)
    else:
        row.widget.setText(typed)
    said = (row.line.kind, row.line.words) if row.line.says() else ("", "")
    if line is None:
        assert said == ("", "") and page.foot.main_button.isEnabled(), (said, page.foot.reason.text())
        return
    assert said == ("err", line)
    assert not page.foot.main_button.isEnabled() and page.foot.reason.text() == "Cannot start yet: a setting cannot be used."
    page.main_pressed()
    assert sent == [] and len(refused) == 1 and refused[0].field == key
    shown = typed if key != "walk_step" or typed != "1e999" else "inf"
    if line.endswith(" is blank."):
        assert refused[0].message == f"{line[:-1]}{default_clause(key)}."
    elif line.startswith("Use a point"):
        assert refused[0].message == line
    else:
        assert refused[0].message == f"{line[:-1]}; got {shown}{default_clause(key)}.", refused[0].message


def test_the_prior_page_opens_on_the_saved_view_when_a_prior_exists(store, tmp_path):
    """The Prior page opens, the first time it comes into sight, on a saved prior to load when one is saved, else on a
    new one to build; the choice waits for that moment, so a page built before a prior is saved opens on the saved
    view. After that it stays where it stood: a prior saved later, or the view a person chose, is not undone by a
    later show."""
    from tests._fixtures import _master_cfg, _prior_artifact, build_window, qt_app
    from tests._look_helpers import _settle
    from tests._runs import Clock, at, controller_on
    from tests._window_helpers import shown_off_screen
    qt_app()
    controller_on(tmp_path, Clock(at(8, 12, 4)))

    def shown(page, window):
        window.go_to("home")
        window.go_to("inference", "prior")
        _settle()
        return page.view

    first = build_window()
    shown_off_screen(first, 1300, 820)
    page = first.part("inference").prior_panel
    assert page.view == "build" and shown(page, first) == "build"
    assert page.foot.main_button.text() == "&Build a new prior"
    assert page.switch_button.text() == "&Use a saved prior instead…"
    _prior_artifact(store, _master_cfg(), name="saved_one")
    assert shown(page, first) == "build", "a later show chose the view again"
    second = build_window()
    shown_off_screen(second, 1300, 820)
    page = second.part("inference").prior_panel
    assert page.view == "build" and shown(page, second) == "saved"
    assert page.foot.main_button.text() == "&Load this prior"
    assert page.switch_button.text() == "&Build a new prior instead…"
    page.switch_button.click()
    assert shown(page, second) == "build", "a later show chose the view again"


def test_a_remembered_file_gone_shows_no_selection_and_says_so(store, typed_listed, monkeypatch):
    """The bounds file that came into use last is put back as the choice of its model's own folder once step 1 applies
    that model, said to be kept from last time; one no longer in the
    folder is selected not at all, never the first file, and the page says it has gone. Another model applied says
    nothing of it."""
    from core.gui import settings as st
    from core.gui.remembered import SETS_BOUNDS_KEY, SETS_MODEL_KEY
    from tests._fixtures import TYPED_MODEL, qt_app
    hopf_listed(monkeypatch)
    qt_app()
    qs = st.settings()
    for key, (model, bounds) in enumerate(((TYPED_MODEL, "master_tier1.txt"), (TYPED_MODEL, "gone_since.txt"))):
        qs.setValue(SETS_MODEL_KEY, model)
        qs.setValue(SETS_BOUNDS_KEY, bounds)
        qs.sync()
        screen = build_inference()
        page = screen.prior_panel
        screen.config_panel.foot.main_button.click()
        if bounds == "master_tier1.txt":
            assert page.bounds_picker.key() == "master_tier1.txt" and not page.gone_line.isVisibleTo(page)
            assert page.form.rows["bounds"].origin.text() == "kept from last time"
            page.bounds_picker.restore_key("master.txt")
            assert page.form.rows["bounds"].origin.text() == ""
        else:
            assert page.bounds_picker.combo.currentIndex() == -1 and page.bounds_picker.key() == ""
            assert page.gone_line.plain_text() == (
                "The bounds file used last time, gone_since.txt, is no longer in the folder.")
            assert not page.foot.main_button.isEnabled()
            assert page.foot.reason.text().startswith("Cannot start yet: no bounds file is chosen")
            assert page.form.rows["bounds"].origin.text() == ""
            assert screen.config_panel.apply_quietly("HOPF", {})
            assert page.gone_line.isHidden() and page.bounds_picker.key() == ""


def test_a_saved_view_says_whether_no_prior_is_saved_or_none_is_chosen(store, typed_listed):
    """The saved view with no prior saved says so and how to make one; with priors saved and none chosen it asks for
    one; either greys the load with its own words."""
    from tests._fixtures import _master_cfg, _prior_artifact
    screen, page = _prior_step()
    page.show_view("saved")
    assert page.foot.reason.text() == "Cannot start yet: no prior is saved yet."
    assert any(row.sentence.plain_text() == "Error. No prior is saved yet: build one with 'Build a new prior "
               "instead…'." for row in page.foot.facts.rows())
    _prior_artifact(store, _master_cfg(), name="saved_one")
    page.prior_picker.refresh()
    page.redraw()
    assert page.prior_picker.key() == "" and page.foot.reason.text() == "Cannot start yet: no saved prior is chosen."


def test_with_no_model_applied_the_prior_page_is_blocked_first(store, typed_listed):
    """With no model applied the step's need comes first, "Blocked." with its words, and nothing can be loaded or built
    whatever else the page says."""
    from tests._fixtures import qt_app
    qt_app()
    page = build_inference().prior_panel
    page.read_facts()
    first = page.foot.facts.rows()[0]
    assert (first.kind, first.sentence.plain_text()) == (
        "lock", "Blocked. Needs a model: apply one in step 1, Model and options.")
    assert page.foot.reason.text().startswith("Cannot start yet: needs a model") and not page.foot.main_button.isEnabled()


def test_with_no_model_applied_a_saved_prior_is_compared_with_no_bounds_file(store, typed_listed):
    """With no model applied the bounds list selects no file, so a saved prior chosen is compared with none: the facts
    are the need for a model and the plan's line, and none says what it was built on or names a bounds file selected.
    What it was built on stands under the list of saved priors."""
    from tests._fixtures import _master_cfg, _prior_artifact, qt_app
    qt_app()
    saved = _prior_artifact(store, _master_cfg(), name="saved_one").id
    page = build_inference().prior_panel
    page.show_view("saved")
    page.prior_picker.refresh()
    page.prior_picker.restore_key(saved)
    page.read_facts()
    facts = [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]
    assert facts[0] == ("lock", "Blocked. Needs a model: apply one in step 1, Model and options."), facts
    assert facts[1:] == [("info", "Information. No plan. Every setting is at its usual value.")], facts
    assert not [said for _kind, said in facts if "Built on" in said or "bounds file selected" in said], facts
    assert page.prior_line.plain_text().endswith("built on master.txt."), page.prior_line.plain_text()


def test_a_bounds_file_waiting_is_no_file_selected_for_a_saved_prior(store):
    """A bounds file that waits is no file selected: before step 1 is applied the list selects nothing, so a saved prior
    chosen is compared with none, whether the file waits because a plan holds it for a model not yet applied or because
    it was remembered from last time with the prior. Neither says what the prior was built on or names a bounds file
    selected."""
    from core.gui import remembered
    from tests._fixtures import _master_cfg, _prior_artifact, qt_app

    def said(page):
        page.read_facts()
        return [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]

    def compares(facts):
        return [line for _kind, line in facts if "Built on" in line or "bounds file selected" in line]
    qt_app()
    saved = _prior_artifact(store, _master_cfg(), name="saved_one").id
    page = build_inference().prior_panel
    page.show_view("saved")
    page.prior_picker.refresh()
    page.prior_picker.restore_key(saved)
    page.pending_bounds("master_tier1.txt", "NADROWSKI")
    assert page.waiting_file() == "master_tier1.txt" and page.bounds_picker.key() == ""
    facts = said(page)
    assert facts[0][0] == "lock" and not compares(facts), facts
    remembered.put_many([(remembered.SETS_MODEL_KEY, "NADROWSKI"), (remembered.SETS_BOUNDS_KEY, "master_tier1.txt"),
                         (remembered.SETS_PRIOR_KEY, saved)])
    page = build_inference().prior_panel
    page.show_view("saved")
    page.prior_picker.refresh()
    assert page.prior_picker.key() == saved and page.bounds_picker.key() == "", (
        page.prior_picker.key(), page.bounds_picker.key())
    facts = said(page)
    assert facts[0][0] == "lock" and not compares(facts), facts


def test_a_load_reads_none_of_the_seven_settings(store, typed_listed):
    """A load reads only the saved prior and the bounds file: a setting of the build left blank or broken stops nothing
    in the saved view, and none of the seven travels with the load."""
    screen, page = _prior_step()
    sent = []
    page.dispatch = lambda fn, *a, **k: sent.append((fn, a, k))
    page.form.rows["min_cluster_size"].widget.setText("")
    page.form.rows["walk_step"].widget.setText("0")
    page.show_view("saved")
    page.prior_picker.combo.addItem("a_prior", "p1")
    page.prior_picker.restore_key("p1")
    page.main_pressed()
    from core.SBI import set_records
    fn, args, kwargs = sent[-1]
    assert fn is set_records.load_training_prior and args[2] == "p1", (fn, args)
    knobs = {"num_iterations", "sweep_batch", "max_sets", "walk_step", "stability_units", "min_cluster_size",
             "min_samples", "name", "note"}
    assert not knobs & set(kwargs), sorted(knobs & set(kwargs))
    assert kwargs == {"on_result": page._on_prior}, kwargs
    assert page.problems() == {}


@pytest.mark.parametrize("name", ["master.txt", "master_spont.txt"])
def test_what_the_bounds_file_is_is_said_under_its_list(name, store, typed_listed):
    """Under the list, as the file is read: its parameters, the model's and the scales, named in the file's order, and
    that it has a forcing section, read again when step 1 is applied again. One that has none is not said to lack it: a
    model of one's own gives its drives itself."""
    screen, page = _prior_step()
    page.bounds_picker.restore_key(name)
    page.read_facts()
    assert screen.config_panel.apply_quietly(TYPED_MODEL, {"learned": False})
    page.read_facts()
    said = page.file_line.plain_text()
    if name == "master.txt":
        assert said.startswith("13 parameters: 10 of the model (k, n, beta, f_max, s, lam, temp, tau, tau_c, delta_E) "
                               "and 3 scales (x_scale, t_scale, f_scale). It has a forcing section."), said
    else:
        assert said.startswith("12 parameters: 10 of the model") and "forcing section" not in said, said
    assert "kind of observation" not in said and page.file_line.isVisibleTo(page), said


def _own_folder_in(tmp_path, monkeypatch) -> Path:
    """A copy of the typed model's own folder of bounds files, made under ``tmp_path`` and taken for that folder by the
    window for the test, so that a test can save a file of its own among them."""
    import shutil
    from core import config
    real = config.bounds_folder(TYPED_MODEL)
    folder = tmp_path / "own_bounds"
    shutil.copytree(real, folder)
    own = config.bounds_folder
    monkeypatch.setattr(config, "bounds_folder",
                        lambda model: folder if str(model).lower() == TYPED_MODEL.lower() else own(model))
    return folder


def _own_experiments_in(tmp_path, monkeypatch) -> Path:
    """A copy of the typed model's own folder of experiments, made under ``tmp_path`` and taken for that folder by the
    window for the test, so that a test can write an experiment of its own there."""
    import shutil
    from core import config
    folder = tmp_path / "own_experiments"
    shutil.copytree(config.experiments_folder(TYPED_MODEL), folder)
    monkeypatch.setattr(config, "experiments_folder", lambda model: folder)
    return folder


def _record_every(folder: Path, name: str, seconds: float) -> None:
    """The experiment ``name`` of ``folder`` written with a frame every ``seconds``."""
    import dataclasses, os
    from core import experiments
    path = folder / f"{name}.json"
    held = experiments.read_experiment(path)
    path.write_text(experiments.experiment_text(dataclasses.replace(held, frame_interval=seconds)), encoding="utf-8")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10 ** 9))      # written since it was read


def test_a_model_too_slow_for_the_experiments_frames_is_refused_under_the_ranges(tmp_path, store, typed_listed,
                                                                                 monkeypatch):
    """The page's configuration takes the frame interval of step 1's experiment, read from its file as it stands. A time
    scale too long to simulate at those frames is refused under the list, with both numbers, and its block is one an
    edit lifts; the experiment written with longer frames takes the same file, and one that cannot be read is told as
    the experiment's trouble, not the bounds file's."""
    bounds, held = _own_folder_in(tmp_path, monkeypatch), _own_experiments_in(tmp_path, monkeypatch)
    text = (bounds / "master.txt").read_text(encoding="utf-8")
    assert "t_scale in (1, 40)" in text
    (bounds / "slow.txt").write_text(text.replace("t_scale in (1, 40)", "t_scale in (1, 4000)"), encoding="utf-8")
    screen, page = _prior_step()
    name = screen.session.draft.experiment
    page.bounds_picker.repoint(bounds, "slow.txt")
    page.read_facts()
    kind, words = _line_of(page, "bounds")
    assert kind == "err" and "At frames 1 ms apart" in words and "below 3 s, and it is 4 s" in words, words
    assert page.foot.reason.text() == "Cannot start yet: the model is too slow for these frames."
    _record_every(held, name, 0.01)
    page.read_facts()
    assert _line_of(page, "bounds") == ("", "") and page._candidate.frame_interval == 0.01, _line_of(page, "bounds")
    assert page._candidate.dt_exp == 10.0
    (held / f"{name}.json").write_text("{", encoding="utf-8")
    page.read_facts()
    kind, words = _line_of(page, "bounds")
    assert kind == "err" and words.startswith(f"The experiment {name} cannot be read: "), words
    assert page.foot.reason.text() == "Cannot start: the experiment cannot be read."


def test_a_prior_screened_at_other_frames_is_said_and_loads(tmp_path, monkeypatch):
    """A prior whose candidates were screened at another frame interval than step 1's experiment has is loaded as any is,
    and said under Attention with both intervals: the one in use, and the saved one selected while it is another. One
    of the same interval is said nothing of."""
    from core.artifacts import default_store
    from tests._fixtures import _prior_artifact, training_of_the_typed_model, typed_cfg
    held = _own_experiments_in(tmp_path, monkeypatch)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, _training, _cfg, _prior):
        other = _prior_artifact(default_store(), typed_cfg(), name="another").id
        page = screen.prior_panel
        page.show_view("saved")
        page.bounds_picker.restore_key("master.txt")
        page.read_facts()

        def said() -> list:
            return [fact.sentence for fact in page.facts_from_form() if fact.kind == "warn" and "screened" in fact.sentence]

        page.prior_picker.restore_key(other)
        page.read_facts()
        assert said() == []
        _record_every(held, screen.session.draft.experiment, 0.01)
        page.read_facts()
        in_use, selected = said()
        assert in_use.startswith("The prior in use was screened at") and selected.startswith("The saved prior selected was")
        assert all("1 ms" in sentence and "10 ms" in sentence for sentence in (in_use, selected))
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.prior_picker.restore_key(screen.session.inf_prior.id)
        page.read_facts()
        assert said() == [in_use], "one prior was said twice"


@pytest.mark.parametrize("line, said", [
    ("k in (a, b)", "The bounds file cannot be used. The limits of k must both be numbers."),
    ("k in (5, 1)", "The bounds file cannot be used. The lower limit of k, 5, must be less than its upper limit, 1."),
    ("k in (2, 2)", "The bounds file cannot be used. The lower limit of k, 2, must be less than its upper limit, 2."),
], ids=["no numbers", "crossed", "equal"])
def test_a_malformed_bounds_file_is_refused_beside_the_list(line, said, tmp_path, store, typed_listed, monkeypatch):
    """The page reads the file as it stands and holds the limits it gives to the rule the limits typed by hand are held
    to, before the builder, which refuses a line it cannot read: the first broken is said under the list, in the page's
    own words, as an "Error." that greys the build, and nothing raises. Ticked, the limits typed by hand start from the
    file, the line it could not read blank, and say so under the tick; another file mends both. The files stand among
    those of the folder the typed model is configured from."""
    folder = _own_folder_in(tmp_path, monkeypatch)
    screen, page = _prior_step()
    master = (folder / "master.txt").read_text(encoding="utf-8")
    (folder / "broken.txt").write_text(master.replace("k in (0.01, 5)", line), encoding="utf-8")
    (folder / "good.txt").write_text(master, encoding="utf-8")
    page.bounds_picker.repoint(folder, "broken.txt")
    page.read_facts()
    assert _line_of(page, "bounds") == ("err", said)
    assert not page.foot.main_button.isEnabled()
    assert page.foot.reason.text() == "Cannot start: the bounds file cannot be read."
    assert any(row.sentence.plain_text() == f"Error. {said}" for row in page.foot.facts.rows())
    page.typed_tick.setChecked(True)
    page.read_facts()
    assert _line_of(page, "bounds_typed") == ("err", said.split(". ", 1)[1])
    page.bounds_picker.restore_key("good.txt")
    page.read_facts()
    assert page.bounds_grid.is_loaded() and _line_of(page, "bounds_typed") == ("", "")
    page.typed_tick.setChecked(False)
    page.read_facts()
    assert _line_of(page, "bounds") == ("", "") and page.foot.main_button.isEnabled(), (
        page.foot.reason.text(), [row.sentence.plain_text() for row in page.foot.facts.rows()])
    import os
    good = folder / "good.txt"
    good.write_text(master.replace("k in (0.01, 5)", line), encoding="utf-8")
    os.utime(good, ns=(good.stat().st_atime_ns, good.stat().st_mtime_ns + 10 ** 9))   # written since it was read
    page.read_facts()
    assert _line_of(page, "bounds") == ("err", said), "a file written since it was read was not read again"


@pytest.mark.parametrize("name, fault", [
    ("short.json", '"T": [280.0]'), ("short.json", '"T": [280.0, "310"]'),
    ("short.json", '"T": [1.0, 2.0],\n    "T": [280.0, 310.0]'),
    ("short.txt", "T 280 310"), ("short.txt", "T = 300"), ("short.txt", "T in (280, 310) # a remark"),
], ids=["one limit", "a text", "given twice", "no brackets", "a value", "a remark after it"])
def test_an_entry_at_fault_stands_blank_among_the_limits_typed_and_nothing_is_built(name, fault, tmp_path, store,
                                                                                   typed_listed, monkeypatch):
    """A scale typed wrongly in a bounds file of either format, the limits typed by hand opened on it: its row stands,
    blank, the line under the tick names it and nothing can be built, since a prior built without it would be another
    model's. Both limits typed, the build is offered on them."""
    from tests._fixtures import bounds_as_json
    folder = _own_folder_in(tmp_path, monkeypatch)
    screen, page = _prior_step()
    text, right = ((bounds_as_json(folder / "master_tier1.txt"), '"T": [280.0, 310.0]') if name.endswith(".json") else
                   ((folder / "master_tier1.txt").read_text(encoding="utf-8"), "T in (280, 310)"))
    assert text.count(right) == 1
    (folder / name).write_text(text.replace(right, fault), encoding="utf-8")
    page.bounds_picker.repoint(folder, name)
    page.typed_tick.setChecked(True)
    page.read_facts()
    assert ("RESCALE", "T") in page.bounds_grid._rows, "the entry at fault has no row to mend"
    row = page.bounds_grid._rows[("RESCALE", "T")]
    assert (row.lo.text(), row.hi.text()) == ("", "")
    assert _line_of(page, "bounds_typed") == ("err", "The limits of T must both be numbers.")
    assert not page.foot.main_button.isEnabled() and page._candidate is None
    row.lo.setText("280")
    row.hi.setText("310")
    page.read_facts()
    assert page.foot.main_button.isEnabled(), page.foot.reason.text()
    assert page._candidate.rescale_params["T"] == (None, (280.0, 310.0))


@pytest.mark.parametrize("case", ["a trailing comma", "both formats", "bytes that are no text", "a line with no name"])
def test_a_file_that_cannot_be_read_empties_the_limits_typed_and_says_why(case, tmp_path, store, typed_listed,
                                                                         monkeypatch):
    """With the limits typed by hand opened on a good file, a file chosen that cannot be read leaves none of the good
    file's limits standing: they are emptied, its trouble is said under the tick and nothing can be built, at the choice
    and after the reading. The good file chosen again fills them and takes the sentence away; and so does the file
    itself, chosen still, once it is mended."""
    import os
    from tests._fixtures import bounds_as_json
    folder = _own_folder_in(tmp_path, monkeypatch)
    screen, page = _prior_step()
    good = bounds_as_json(folder / "master_tier1.txt").replace('"k": [0.01, 5.0]', '"k": [1.0, 2.0]')
    lines = (folder / "master_tier1.txt").read_text(encoding="utf-8")
    name, data, said = {
        "a trailing comma": ("wide.json", good.replace("\n  },\n  \"scales\"", ",\n  },\n  \"scales\"").encode("utf-8"),
                             "The bounds file 'wide.json' cannot be read at line 12, column 27: no comma may stand"),
        "both formats": ("wide.json", good.encode("utf-8"), "Two bounds files stand under one name, 'wide.json' and "),
        "bytes that are no text": ("wide.txt", b"\xff\xfe\x00", "The bounds file cannot be read: UnicodeDecodeError: "),
        "a line with no name": ("wide.txt", b"# Parameters\nk in (1, 2)\n(3, 4)\n",
                                "The bounds file 'wide.txt' cannot be read at line 3: '(3, 4)' is not a parameter"),
    }[case]
    page.bounds_picker.restore_key("master_tier1.txt")
    page.typed_tick.setChecked(True)
    page.read_facts()
    assert page.foot.main_button.isEnabled(), page.foot.reason.text()
    (folder / name).write_bytes(data)
    if case == "both formats":
        (folder / "wide.txt").write_text(lines, encoding="utf-8")
    page.bounds_picker.refresh()
    page.bounds_picker.restore_key(name)
    for read in (False, True):
        if read:
            page.read_facts()
        kind, words = _line_of(page, "bounds_typed")
        assert kind == "err" and words.startswith(said), (read, kind, words)
        assert not page.bounds_grid.is_loaded() and not page.foot.main_button.isEnabled(), read
    assert page._candidate is None and page.foot.reason.text() == "Cannot start yet: the limits typed cannot be used."
    page.bounds_picker.restore_key("master_tier1.txt")
    page.read_facts()
    row = page.bounds_grid._rows[("PARAM", "k")]
    assert (row.lo.value_or_none(), row.hi.value_or_none()) == (0.01, 5.0)
    assert _line_of(page, "bounds_typed") == ("", "") and page.foot.main_button.isEnabled()
    page.bounds_picker.restore_key(name)
    assert not page.bounds_grid.is_loaded()
    if case == "both formats":
        os.unlink(folder / "wide.txt")
    else:
        (folder / name).write_text(good if name.endswith(".json") else lines.replace("k in (0.01, 5)", "k in (1, 2)"),
                                   encoding="utf-8")
    page.read_facts()
    row = page.bounds_grid._rows[("PARAM", "k")]
    assert (row.lo.value_or_none(), row.hi.value_or_none()) == (1.0, 2.0)
    assert _line_of(page, "bounds_typed") == ("", "") and page.foot.main_button.isEnabled()


def test_a_bounds_line_the_reader_cannot_read_is_refused_beside_the_list_in_the_readers_words(tmp_path, store,
                                                                                             typed_listed, monkeypatch):
    """A line of a parameter section that holds no parameter with its limits is refused by the bounds file's reader,
    naming the line, and the page says that refusal under the list, as an "Error." that greys the build: the file was
    used as though the line were not there, a parameter short. A line that holds a parameter with limits no rule
    allows is said in the page's own words before the configuration is built (the test above)."""
    folder = _own_folder_in(tmp_path, monkeypatch)
    screen, page = _prior_step()
    master = (folder / "master.txt").read_text(encoding="utf-8")
    (folder / "broken.txt").write_text(master.replace("k in (0.01, 5)", "k 0.01 5"), encoding="utf-8")
    page.bounds_picker.repoint(folder, "broken.txt")
    page.read_facts()
    said = ("The bounds file 'broken.txt' cannot be read at line 2: 'k 0.01 5' is not a parameter with its two "
            "limits, written as 'name in (lower, upper)'.")
    assert _line_of(page, "bounds") == ("err", said)
    assert not page.foot.main_button.isEnabled()
    assert page.foot.reason.text() == "Cannot start: the bounds file cannot be read."
    assert any(row.sentence.plain_text() == f"Error. {said}" for row in page.foot.facts.rows())


def _line_of(page, key) -> tuple:
    """What the line under the row ``key`` says: its marker and its words, or two empty strings."""
    line = page.form.rows[key].line
    return (line.kind, line.words) if line.says() else ("", "")


def test_typed_limits_survive_a_switch_and_go_with_another_file(store, typed_listed):
    """The limits typed by hand keep what was typed while the page moves between the file and hand entry, and between
    its two views; they stand only while the tick is on, and opening them opens no fold; another bounds file selected
    loads them from it, and so does step 1 applied again."""
    from collections import OrderedDict
    screen, page = _prior_step()
    page.typed_tick.setChecked(True)
    assert not page.form.fold.is_open(), "the limits typed opened the fold"
    row = page.bounds_grid._rows[("PARAM", "k")]
    assert (row.lo.value_or_none(), row.hi.value_or_none()) == (0.01, 5.0)
    row.hi.setText("4")
    page.show_view("saved")
    page.read_facts()
    built_on = (page._candidate.sources or {}).get("bounds") if page._candidate is not None else None
    assert built_on and Path(built_on) == Path(page.bounds_picker.selected_path()), (
        "the saved view's candidate was built from the limits typed for a build")
    assert _line_of(page, "bounds") == ("", "") and _line_of(page, "bounds_typed") == ("", "")
    page.show_view("build")
    assert page.bounds_grid._rows[("PARAM", "k")].hi.value_or_none() == 4.0
    page.typed_tick.setChecked(False)
    assert page.bounds_grid.isHidden() and page.typed_note.isHidden(), "the limits stand with the tick off"
    page.typed_tick.setChecked(True)
    assert page.bounds_grid._rows[("PARAM", "k")].hi.value_or_none() == 4.0
    page.bounds_picker.restore_key("master_tier1.txt")
    assert page.bounds_grid._rows[("PARAM", "k")].hi.value_or_none() == 5.0
    assert ("RESCALE", "T") in page.bounds_grid._rows
    page.bounds_grid._rows[("PARAM", "k")].hi.setText("3")
    assert screen.config_panel.apply_quietly(TYPED_MODEL, {"learned": False})
    assert page.bounds_grid._rows[("PARAM", "k")].hi.value_or_none() == 5.0


def test_typed_limits_stay_as_their_bounds_file_goes_and_comes_back(tmp_path, store, typed_listed, monkeypatch):
    """The bounds file the limits typed by hand were loaded from goes from its folder and comes back, to be selected again by
    itself: what was typed stands, for no file holds it. Another file chosen while it is away gives its own limits, and so
    does the first one, chosen again after that."""
    folder = _own_folder_in(tmp_path, monkeypatch)
    screen, page = _prior_step()
    file, aside = folder / "master.txt", tmp_path / "aside.txt"

    def upper():
        return page.bounds_grid._rows[("PARAM", "k")].hi.value_or_none()

    page.typed_tick.setChecked(True)
    page.bounds_grid._rows[("PARAM", "k")].hi.setText("4")
    for chosen, stands in ((None, 4.0), ("master_tier1.txt", 5.0)):
        file.rename(aside)
        page.read_facts()
        assert (page.bounds_picker.key(), upper()) == ("", 4.0)
        if chosen is not None:
            page.bounds_picker.restore_key(chosen)
            assert upper() == stands
            page.bounds_grid._rows[("PARAM", "k")].hi.setText("3")
        aside.rename(file)
        page.read_facts()
        assert (page.bounds_picker.key(), upper()) == (chosen or "master.txt", 3.0 if chosen else stands)
    page.bounds_picker.restore_key("master.txt")
    assert upper() == 5.0


def test_a_press_after_a_typed_limit_is_edited_hands_the_run_the_limits_on_the_screen(store, typed_listed):
    """The candidate is built again for other limits typed by hand: a press after a limit is edited hands the run the
    limits the screen shows, never those read when the tick was set."""
    screen, page = _prior_step()
    sent = []
    page.dispatch = lambda fn, *a, **k: sent.append(a)
    page.typed_tick.setChecked(True)
    page.read_facts()
    page.bounds_grid._rows[("PARAM", "k")].hi.setText("4")
    page._main_clicked()
    assert sent, page.foot.reason.text()
    assert sent[-1][0].params_dict["k"][1] == (0.01, 4.0), sent[-1][0].params_dict["k"]


def test_a_comma_in_a_typed_limit_is_refused_in_the_fields_own_words(store, typed_listed):
    """A limit typed with a comma shows as it is typed and is never read as another number; left, the field is outlined
    and the line under the tick says the field's own words; the build is greyed until it is mended."""
    screen, page = _prior_step()
    page.typed_tick.setChecked(True)
    field = page.bounds_grid._rows[("PARAM", "k")].lo
    field.setText("0,5")
    assert _line_of(page, "bounds_typed") == ("err", "The limits of k must both be numbers.")
    field.editingFinished.emit()                         # the field is left
    assert field.text() == "0,5" and field.value_or_none() is None and field.property("state") == "error"
    assert _line_of(page, "bounds_typed") == ("err", "The lower limit of k reads 0,5. Use a point as the decimal sign.")
    assert page.foot.reason.text() == "Cannot start yet: the limits typed cannot be used."
    field.setText("0.5")
    assert _line_of(page, "bounds_typed") == ("", "") and page.foot.main_button.isEnabled(), page.foot.reason.text()


def test_a_list_read_again_keeps_its_selection_and_never_falls_to_the_first_file(tmp_path, monkeypatch):
    """A picker that keeps its selection, of files or of records: a list read again keeps the item selected while it is
    there, else selects nothing and shows its hint, never the first item; it judges no entry in passing, and says its
    selection once, only when it moved; pointed at another folder it selects the item it is handed, or nothing. It
    lays nothing out and is never shown: its list stands where a page puts it, as wide as its longest name up to a cap,
    past which the name shown is cut short and stands whole in the tip. A picker that does not ask keeps today's ways."""
    from types import SimpleNamespace
    from core.gui import design
    from core.gui.widgets.artifact_picker import LIST_MOST, ArtifactPicker, StorePicker
    from core.gui.widgets.choice import Choice
    from tests._fixtures import build_part, qt_app
    qt_app()
    here, there = tmp_path / "here", tmp_path / "there"
    for folder, names in ((here, ("a.txt", "b.txt", "c.txt")), (there, ("a.txt", "d.txt"))):
        folder.mkdir()
        for name in names:
            (folder / name).write_text("", encoding="utf-8")
    files = build_part(ArtifactPicker, base_path=here, keeps_selection=True, hint="Choose a file")
    assert isinstance(files.combo, Choice) and files.isHidden() and files.layout() is None
    assert files.combo.currentIndex() == -1 and files.combo.placeholderText() == "Choose a file"
    files.restore_key("b.txt")
    heard = []
    files.combo.currentIndexChanged.connect(heard.append)
    files.refresh()
    assert files.key() == "b.txt" and heard == []
    (here / "b.txt").unlink()
    files.refresh()
    assert files.combo.currentIndex() == -1 and heard == [-1]
    files.restore_key("gone.txt")
    assert files.combo.currentIndex() == -1
    files.repoint(there, "d.txt")
    assert files.selected_path() == str(there / "d.txt") and len(heard) == 2
    files.restore_key("a.txt")
    files.repoint(here, None)
    assert files.selected_path() == str(here / "a.txt") and len(heard) == 4, heard
    long = "a_bounds_file_named_at_length_for_the_cell_measured_on_the_second_of_november_2026.txt"
    (here / long).write_text("", encoding="utf-8")
    files.refresh()
    files.restore_key(long)
    combo = files.combo
    combo.resize(combo.sizeHint())
    assert combo.sizeHint().width() == design.scaled(LIST_MOST) and combo.toolTip() == long
    shown = combo.shown_text()
    assert "…" in shown and shown.startswith(long[:6]) and shown.endswith(long[-6:]), shown
    files.restore_key("a.txt")
    assert combo.sizeHint().width() == design.scaled(LIST_MOST) and combo.toolTip() == "a.txt"
    assert combo.shown_text() == "a.txt"
    files.restore_key("")
    assert combo.shown_text() == "Choose a file"

    def row(label, id_):
        return SimpleNamespace(complete=True, finished=True, label=label, id=id_, created="2026-10-01T22:29:00",
                               mode=None, width=None, amortized=None)

    rows = [row("first", "p1"), row("second", "p2")]
    monkeypatch.setattr(StorePicker, "_resolved_store", lambda self: SimpleNamespace(list=lambda kind: list(rows)))
    priors = build_part(StorePicker, kind="prior", keeps_selection=True, hint="Choose a saved prior")
    assert priors.combo.currentIndex() == -1 and priors.combo.placeholderText() == "Choose a saved prior"
    assert priors.combo.count() == 2 and priors.isHidden()
    priors.restore_key("p2")
    told = []
    priors.combo.currentIndexChanged.connect(told.append)
    rows.insert(0, row("newest", "p3"))
    priors.refresh()
    assert priors.key() == "p2" and told == []
    del rows[2]
    priors.refresh()
    assert priors.key() == "" and priors.combo.currentIndex() == -1 and told == [-1]
    today = build_part(ArtifactPicker, base_path=here)
    assert today.combo.currentIndex() == 0 and not isinstance(today.combo, Choice)
    today.restore_key("gone.txt")
    assert today.combo.currentIndex() == 0


def test_too_many_directions_are_refused_as_they_are_typed(monkeypatch, typed_listed):
    """The round's rows are judged as they are typed, in the window's words under each field, by the engine's own rules,
    and greys the start: directions more than the model's parameters ("At most 13: the model has 13 parameters."), and
    fewer than 1; a region level outside (0, 1); a blank level; the rows of a pass under a training's own rule. At the
    press each is refused with the stage's own sentence before the observation is read, and nothing is dispatched; the
    level's and the directions' name their default."""
    import types
    from core.gui import fields as gui_fields
    from core.gui.session import SbiSession
    from core.refusals import Refusal
    from core.SBI import set_inference, set_rounds, truncate as _tr
    from tests._fixtures import qt_app

    qt_app()
    cfg = types.SimpleNamespace(params_dict={f"p{at}": None for at in range(10)},
                                rescale_params={f"s{at}": None for at in range(3)})
    inf = build_inference(session=SbiSession(cfg=cfg, inf_prior=_prior_stub(), posterior=_set_posterior_stub()))
    panel = inf.tsnpe_panel
    panel.obs_picker.key = lambda: "20260910T120000"
    panel.names.name.setText("retrain_round1")

    def _never(store, cfg, ref):
        raise AssertionError("the observation was read before the boxes were")

    monkeypatch.setattr(set_inference, "load_set_observation", _never)
    sent, refused = {}, []
    panel.dispatch = lambda fn, *a, **k: sent.update(fn=fn, args=a, kwargs=k)
    panel._refusal = lambda exc: refused.append(exc)
    rows = panel.form.rows

    def typed(**boxes):
        rows["n_directions"].widget.setText(str(_tr.DEFAULT_N_DIRECTIONS))
        rows["hpd_level"].widget.setText(str(_tr.DEFAULT_HPD))
        rows["pass_rows"].widget.setText("4096")
        for name, text in boxes.items():
            rows[name].widget.setText(text)
        panel.redraw()

    typed(n_directions="14")
    line = rows["n_directions"].line
    assert (line.kind, line.words) == ("err", "At most 13: the model has 13 parameters."), (line.kind, line.words)
    assert panel.foot.reason.text() == "Cannot start yet: a setting cannot be used."
    typed(n_directions="13")
    assert not rows["n_directions"].line.says() and panel.foot.main_button.isEnabled(), panel.foot.reason.text()
    for boxes, field, under, rule, default in (
            ({"pass_rows": "0"}, "pass_rows", None, "", None),
            ({"hpd_level": ""}, "hpd_level", "Region level is blank.", "is blank", _tr.DEFAULT_HPD),
            ({"hpd_level": "1"}, "hpd_level", "Region level must be greater than 0 and less than 1.",
             "between 0 and 1", _tr.DEFAULT_HPD),
            ({"n_directions": ""}, "n_directions", "Directions narrowed is blank.", "is blank",
             _tr.DEFAULT_N_DIRECTIONS),
            ({"n_directions": "0"}, "n_directions", "Directions narrowed must be at least 1.",
             "must be at least 1; got 0", _tr.DEFAULT_N_DIRECTIONS)):
        typed(**boxes)
        line = rows[field].line
        assert line.kind == "err" and (under is None or line.words == under), (boxes, line.kind, line.words)
        assert not panel.foot.main_button.isEnabled(), boxes
        sent.clear()
        refused.clear()
        panel.main_pressed()
        assert sent == {}, f"a round was dispatched with {boxes}: {sent}"
        assert len(refused) == 1 and isinstance(refused[0], Refusal), (boxes, refused)
        e = refused[0]
        assert e.field == field and rule in str(e), (boxes, e.field, str(e))
        assert default is None or f"(default {default})" in str(e), str(e)
        assert gui_fields.label(field) in gui_fields.fix_sentence(e.field, here="narrowing")

    # in rule: the observation, read in the run, and the values typed travel
    sentinel = types.SimpleNamespace(id="20260910T120000", name="obs")
    monkeypatch.setattr(set_inference, "load_set_observation", lambda store, cfg, ref: sentinel)
    typed()
    sent.clear()
    refused.clear()
    panel.main_pressed()
    assert refused == [] and sent["fn"] is set_rounds.round_sets, (refused, sent)
    k = sent["kwargs"]
    assert (k["hpd_level"], k["n_directions"], k["pass_rows"]) == (_tr.DEFAULT_HPD, _tr.DEFAULT_N_DIRECTIONS, 4096)
    assert sent["args"][3].read() is sentinel, sent


def test_the_narrowing_rounds_rows_are_named_from_the_control_table():
    """The rows' names are the CONTROL table's, through their field keys, so the refusal's "Set it in
    '<label>' <its places>" and the row on screen can never disagree: renaming a control is one edit in
    core/gui/fields.py, and the control table's read-back pins the rendered text. A literal here would be a second
    copy of the name -- the kind that goes stale the day the first one moves."""
    from core.gui import fields as gui_fields
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from tests._fixtures import code_only

    qt_app()
    page = build_inference().tsnpe_panel
    src = code_only(TSNPEPanel.__init__)
    for key in ("observation", "hpd_level", "n_directions", "wall_s", "pass_rows", "validation_rows", "max_passes",
                "seed"):
        assert page.form.rows[key].label_text() == gui_fields.label(key), key
        assert repr(gui_fields.label(key)) not in src, (
            f"TSNPEPanel.__init__ still names its {key!r} row by the literal {gui_fields.label(key)!r}")


def test_the_window_says_recording_length_and_operating_points():
    """On the tier-1 box T is also temperature, so no help of the window pairs t_scale with a bare T. The recording
    length of today's design has no row of the window's and no key of the registry any longer, so no label of it is
    shown, and the help of its training batches, the one entry that paired the two, went with their row."""
    from core.gui import fields as gui_fields
    from core.gui.panels.inference.help_text import HELP
    assert "t_obs" not in gui_fields.CONTROL and "num_runs" not in HELP
    assert not [key for key, text in HELP.items() if "(t_scale, T)" in text]


def test_every_help_entry_of_parameter_inference_stands_beside_a_control_or_is_kept_by_name():
    """Help lists every entry of parameter inference's help, so an entry whose control has gone tells a person of a
    setting the window no longer has, or no longer has as the entry says it. Each entry is read beside a control by a
    page of parameter inference, or is one of the few kept by name, whose words are still true, until each setting
    gains a help panel of its own."""
    from core.gui.panels.inference.help_text import HELP
    kept = {"bounds", "units_mode", "units_text"}
    read = set()
    for path in (Path(__file__).resolve().parents[1] / "core" / "gui" / "panels").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "help_text import HELP" in text:
            read |= set(re.findall(r'HELP\["(\w+)"\]', text))
    assert set(HELP) - read == kept, sorted(set(HELP) - read)


def test_a_simulated_cell_missing_or_misfitting_stops_the_start_and_says_its_values(tmp_path, monkeypatch):
    """A simulated cell's "Cell file", with field "cell": none chosen is said among the facts and greys the start; a cell
    the page's reading finds does not fit the bounds file in use is said, in the check's own words, and greys the start
    until another is chosen; a cell that fits says it is a cell of the model in use, and its values, as its file holds
    them, stand under the list, read again at each reading."""
    from core import cli
    with _inference_on_sets(tmp_path, monkeypatch, mode="cell") as (_screen, page, _cfg, _posterior, _bench):
        page._names.other_name.setText("cell_1")
        page.read_facts()
        said = [(fact.sentence, fact.blocks) for fact in page.facts_from_form()]
        assert ("Choose a cell file.", "no cell file is chosen") in said, said
        assert not page.foot.main_button.isEnabled()
        page.cell_picker.restore_key("master_spont_tier1.txt")
        monkeypatch.setattr(cli, "validate_gt_file",
                            lambda cfg, path: ["ND parameter k = 9 is outside its bounds (0, 1)"])
        page.read_facts()
        said = [fact.sentence for fact in page.facts_from_form()]
        assert "This cell does not fit the bounds file in use: ND parameter k = 9 is outside its bounds (0, 1)." in said
        assert page.foot.reason.text() == "Cannot start yet: the cell does not fit.", page.foot.reason.text()
        monkeypatch.setattr(cli, "validate_gt_file", lambda cfg, path: [])
        page.read_facts()
        said = [fact.sentence for fact in page.facts_from_form()]
        assert f"master_spont_tier1.txt is a cell of {page._model()}, the model in use." in said, said
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        values = page.cell_values.plain_text()
        assert values.startswith("The cell's values: ") and page.cell_values.isVisibleTo(page), values


#: Words of the old pages that a page of the look never shows: the old tabs by their names, and "tab" itself.
OLD_PLACES = re.compile(r"(?<!estimation, )\bTSNPE\b|\b(Validate|Infer)\b|\b(Config|Prior|Posterior) tab\b|\btabs?\b")


def _on_screen(page) -> list:
    """Every string a page can show, read off its widgets whether they stand in sight now or in its other view: each
    label's and button's words and tip, a field's text and its hint, each item of a list with its tip, a sentence's
    words, the facts and the reason beside the main button, and the heading."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QLineEdit, QWidget
    from core.gui.widgets.page import Sentence
    said = []
    for widget in [page, *page.findChildren(QWidget)]:
        said.append(widget.toolTip())
        if isinstance(widget, (QLabel, QAbstractButton)):
            said.append(widget.text())
        if isinstance(widget, QLineEdit):
            said += [widget.text(), widget.placeholderText()]
        if isinstance(widget, QComboBox):
            said.append(widget.placeholderText())
            for at in range(widget.count()):
                said += [widget.itemText(at), str(widget.itemData(at, Qt.ToolTipRole) or "")]
        if isinstance(widget, Sentence):
            said.append(widget.plain_text())
    return [words for words in said if words]


def test_no_string_of_a_rebuilt_page_names_an_old_tab(tmp_path, monkeypatch, typed_listed):
    """STANDING. No string the four rebuilt pages show names a place of the old pages, a tab by its old name or the
    word "tab": every widget's words and tips in each view, with records held and saved, a posterior from a narrowing
    round listed and selected, and the Checks page; every question and refusal the
    Training page asks, as they are asked; every fix sentence a refusal on the page gives; and every string the modules
    that make the four pages, the checks' pages and their facts hold, which is every question's and fact's words,
    whether or not a state here shows it. The scan is held to finding the old words where they are planted, so that a
    walk that reads nothing fails here too."""
    import re as _re
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.gui import fields as gui_fields
    from core.gui.session import SbiSession
    from core.refusals import FIELDS, Refusal
    from tests._fixtures import _prior_artifact, build_window, qt_app, set_posterior_record
    from tests._runs import StandIn, turn_until
    from tests._dialogs import all_asked, choose
    from core.gui.run.controller import controller
    from core.SBI import set_average, set_records
    from tests._fixtures import install_draft, sets_draft, typed_cfg
    app = qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        screen = window.part("inference")
        window.go_to("inference", "model")
        install_draft(screen, sets_draft())               # step 1 applied on the new design
        cfg = typed_cfg()
        prior = set_records.load_training_prior(default_store(), cfg, _prior_artifact(default_store(), cfg,
                                                                                      name="retrain_prior").id)
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior)
        screen.refresh_gates()
        pages = (screen.config_panel, screen.prior_panel, screen.posterior_panel, screen.validate_panel,
                 screen.infer_panel, screen.tsnpe_panel)
        window.go_to("inference", "training")
        screen.posterior_panel.show_view("load")
        screen.posterior_panel.read_facts()             # no posterior saved yet: what the load view says then
        seen = _on_screen(screen.posterior_panel)
        assert "Error. No posterior is saved yet: start a training with 'Set up a training instead…'." in seen
        narrowed = set_posterior_record(default_store(), cfg, prior=prior.id, name="round1",
                                        over={("amortized",): False, ("truncation",): {"kind": "sets"}}).id
        for view in ("saved", "build"):
            window.go_to("inference", "prior")
            screen.prior_panel.show_view(view)
            screen.prior_panel.read_facts()
            seen += _on_screen(screen.prior_panel)
        window.go_to("inference", "training")
        page = screen.posterior_panel
        page.show_view("load")
        page.read_facts()
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        seen += _on_screen(page)
        choose(monkeypatch, default=True)
        page._main_clicked()
        stand_in = StandIn(word="Training")
        monkeypatch.setattr(set_average, "train_averaged_sets", stand_in)
        install_draft(screen, sets_draft())               # step 1 applied on the new design: a training on sets
        typed = typed_cfg()
        made = _prior_artifact(default_store(), typed, name="retrain_prior_sets").id
        screen.session = SbiSession(draft=screen.session.draft, cfg=typed,
                                    inf_prior=set_records.load_training_prior(default_store(), typed, made))
        screen.refresh_gates()
        page.show_view("training")
        page.names.name.setText("retrain")
        page.read_facts()
        seen += _on_screen(page) + _on_screen(screen.config_panel)
        page._main_clicked()
        assert stand_in.started.wait(5)
        stand_in.fail(Refusal("A posterior named 'retrain' was made meanwhile.", field="name"))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        asked = all_asked()
        assert [said.title for said in asked] == ["Load a posterior from a narrowing round?",
                                                  "Check your inputs"], asked
        seen += [words for said in asked for words in (said.title, said.sentence, said.beneath, *said.items,
                                                       *said.answers)]
        window.go_to("inference", "checks")
        checks = screen.validate_panel
        checks.read_facts()
        seen += _on_screen(checks)
        window.go_to("inference", "infer")
        for mode in ("recordings", "simulated"):
            screen.infer_panel.modes.set_value(mode)
            screen.infer_panel.read_facts()
            seen += _on_screen(screen.infer_panel)
        window.go_to("inference", "narrowing")
        screen.tsnpe_panel.read_facts()
        seen += _on_screen(screen.tsnpe_panel)
        seen += [gui_fields.fix_sentence(key, here=page.step) for page in pages for key in FIELDS]
        seen = [words for words in seen if words]
        named = [words for words in seen if OLD_PLACES.search(words)]
        assert named == [], named
        assert "round1  —  from a narrowing round" in seen and NARROWED_HELD in " ".join(seen)
        assert OLD_PLACES.search("the Infer tab") and OLD_PLACES.search("narrowed (TSNPE)") and not OLD_PLACES.search(
            "Step 2, Prior, has changes"), "the scan's pattern finds nothing it must"
        assert not OLD_PLACES.search("(truncated sequential neural posterior estimation, TSNPE)"), (
            "the method's name after its words is no old place")
        assert _re.search(r"Load a posterior from a narrowing round", " ".join(seen))
    from core.gui import check_catalogue, check_lineage, check_readings, step_facts
    from core.gui.panels.inference import (check_forms, check_page, check_results, config_tab, infer_tab,
                                           posterior_tab, prior_tab, step_page, tsnpe_tab, validate_tab)
    held = []
    from tests._fixtures import step_pages
    assert sorted(f"{page.__name__.rpartition('.')[2]}.py" for page in (config_tab, prior_tab, posterior_tab,
                                                                         validate_tab, infer_tab, tsnpe_tab)) == (
        sorted(file for file, _step in step_pages().values())), step_pages()
    for module in (config_tab, prior_tab, posterior_tab, validate_tab, infer_tab, tsnpe_tab, step_facts, step_page,
                   check_page, check_results, check_forms, check_catalogue, check_readings, check_lineage):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                held.append((module.__name__, node.value))
    assert len(held) > 400 and ("core.gui.step_facts", "Load a posterior from a narrowing round?") in held, len(held)
    assert [(name, words) for name, words in held if OLD_PLACES.search(words)] == []


#: A sentence the walk must find, or it read nothing of the load view: its record's line.
NARROWED_HELD = ": Narrowed, for the experiment development."


def _refusal_keys(*names) -> set:
    """Every refusal key the stage functions ``names`` of the sets of recordings can give before they spend, read off the engine's own text: a key handed as ``field=`` to anything (a
    field of None is no key), or as the first argument of a ``require_`` rule, in each function and in every function of
    those modules or method of the store it calls, and in theirs, as far as the calls go."""
    import ast
    import inspect
    from core import experiments
    from core.artifacts import store as store_module
    from core.SBI import (set_average, set_calibration, set_checks, set_fit_state, set_inference, set_pass_rule,
                          set_predictive, set_prior, set_records, set_rounds, set_training)
    trees = {}
    for module in (store_module, set_prior, set_average, set_training,
                   set_fit_state, set_records, set_rounds, set_pass_rule, set_checks, set_calibration, set_predictive,
                   set_inference, experiments):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                trees.setdefault(node.name, node)
    keys, todo, seen = set(), list(names), set()
    while todo:
        name = todo.pop()
        if name in seen or name not in trees:
            continue
        seen.add(name)
        for node in ast.walk(trees[name]):
            if not isinstance(node, ast.Call):
                continue
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            todo.append(called)
            for keyword in node.keywords:
                if (keyword.arg in ("field", "key") and isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is not None):
                    keys.add(keyword.value.value)
            if called.startswith("require_") and node.args and isinstance(node.args[0], ast.Constant):
                keys.add(node.args[0].value)
    return keys


def test_a_rebuilt_page_names_every_refusal_key_it_can_receive():
    """STANDING. Every refusal key a stage started from the five pages that start one can give, read off the engine's own
    text, has a row or a sentence on the page that started it: what a refusal says under its message there is never
    empty, but for the device and the frames a set simulation makes at a call, which the window never exposes; the
    design a check is read at and the pass rule's sizes, which the Checks page hands its stage itself (a design of the
    model's own folder of experiments, the rule's sizes its full ones), never typed; and the narrowing round's rotation
    settings no form offers, which the round hands its stage at the stage's own usual value, never refused. The
    Prior page builds a typed model's prior on the model's own kernel. The Training page starts the averaged training,
    the average of saved trainings, the load of a posterior on sets of recordings and the continuing of a narrowing
    round's average. The Inference page writes its table's bench experiment and
    starts the inference on sets of recordings, of recordings or of a simulated cell at a design, and the predictive
    check of an observation, whose sizes it hands at the stage's own. The key set read is held to the keys each stage is
    known to give, so that a walk that reads too little fails here too."""
    from core.gui import fields as gui_fields
    from core.refusals import FIELDS
    built = _refusal_keys("build_set_prior")
    trained = _refusal_keys("train_averaged_sets", "average_sets", "load_set_posterior", "round_sets")
    checked = _refusal_keys("pass_rule_sets", "step_check_sets", "input_use_sets", "time_sets")
    assert {"design", "observations", "draws", "predictive_observations", "posterior", "prior", "experiment", "name",
            "wall_s", "pass_rows", "validation_rows", "max_passes", "sets", "learned"} <= checked, sorted(checked)
    assert {"num_iterations", "sweep_batch", "max_sets", "walk_step", "stability_units", "min_cluster_size",
            "min_samples", "name"} <= built, sorted(built)
    assert {"trainings", "wall_s", "pass_rows", "validation_rows", "max_passes", "seed", "continue_after",
            "resume_fit", "experiment", "sets", "learned", "posterior", "accept_truncated", "prior", "name",
            "observation", "hpd_level", "n_directions"} <= trained, sorted(trained)
    inferred = _refusal_keys("bench_experiment", "write_bench_experiment", "read_experiment", "infer_sets",
                             "infer_cell_sets", "predictive_check_sets")
    assert {"n_samples", "name", "observation_name", "cell", "accept_other_observation", "recordings", "recording",
            "frame_interval", "design", "observation", "experiment"} <= inferred, sorted(inferred)
    unanswered = {"device", "batch_frames", "call_frames"}
    assert {"variables", "variables_drawn", "recording_columns"} <= inferred, sorted(inferred)
    from tests._fixtures import step_pages
    narrowed = _refusal_keys("round_sets")
    assert {"n_directions", "hpd_level", "wall_s", "pass_rows", "validation_rows", "max_passes", "name", "observation",
            "resume_fit", "posterior", "prior"} <= narrowed, sorted(narrowed)
    assert {step for _file, step in step_pages().values()} == {"model", "prior", "training", "checks", "infer",
                                                               "narrowing"}, "a page whose stage is not read here"
    # The design a check is read at and the pass rule's sizes, which the Checks page hands its stage itself, never typed;
    # and the sizes of the predictive check of an observation, which the Inference page hands at the stage's own.
    unoffered = {"design", "draws", "predictive_observations"}
    for step, keys_ in (("prior", built), ("training", trained), ("checks", checked), ("infer", inferred),
                        ("narrowing", narrowed)):
        assert keys_ <= set(FIELDS), sorted(keys_ - set(FIELDS))
        silent = sorted(key for key in keys_ - unanswered - (unoffered if step in ("checks", "infer") else set())
                        if not gui_fields.fix_sentence(key, here=step))
        assert silent == [], (step, silent)


def test_the_gui_control_table_matches_the_tabs_labels():
    """The control table's pin. fields.CONTROL is where a refusal learns which box to name ("Set it
    in the 'Posterior draws' box in step 5, Inference."), and the panels build their
    rows FROM it (label(key)), so the two cannot drift -- this reads back the form rows shown at every
    place the table names and checks that each (place, label) entry is a label shown there. The rows
    are read the way Qt holds them, each row's QLabel, compared against labels.pretty_gui(label), which is
    what it was given. Every place is read off a built MainWindow: the window moves there, and
    the rows read are those of the panel it then shows -- a step's page -- or, for Your own models, whose page is
    tables under headings and no form, the heading, the titles and the rows' own labels of the one table that holds the
    field, and for a field beside its label that label: a word that stands anywhere else on the page, in another table or
    a note, is none. The page holds one variable, one parameter and one constant, because the constants' heading stands
    only over a constant. So a place that shows another place's panel,
    two steps' pages swapped among them, fails here, as does an entry that names the wrong place. The
    labels are held as one literal, the words each row shows today, so a row reworded in the table and
    on its page together is still seen as a change of what a person reads. And every control a sentence
    entry quotes -- a tick box, a list's row, a name or note box, 'Name', the Save button beside the Save box --
    is shown in the panel the window shows at each place its sentence names, so a page that rewords or
    moves it leaves no sentence pointing at words that are not there.
    Step 5 is read after a stub config is set in place (``install_config``); its rows stand whatever configuration is
    in use, those of both its modes among the form's rows. Step 4's rows are its own form's and those of the report's
    page, which opens in its place.

    The second half: the Inference page's registered rows are named by the table, through their field keys, never by a
    literal that happens to match today."""
    from PySide6.QtWidgets import QAbstractButton, QFormLayout, QGridLayout, QLabel
    from core.gui import fields as gui_fields, keys
    from core.gui.panels.inference.infer_tab import InferPanel
    from core.Helpers import labels
    from tests._fixtures import code_only, qt_app

    def shown(panel) -> list:
        forms = [getattr(panel, "form", None), *getattr(getattr(panel, "report_page", None), "forms", ())]
        out = [row.label.text() for form in forms for row in getattr(form, "rows", {}).values()
               if row.widget is not None]
        for form in panel.findChildren(QFormLayout):
            for i in range(form.rowCount()):
                item = form.itemAt(i, QFormLayout.LabelRole)
                w = item.widget() if item is not None else None
                if w is None:
                    continue                      # a spanning row: a checkbox, a button, an anchor
                lab = w if isinstance(w, QLabel) else w.findChild(QLabel)
                if lab is not None:
                    out.append(lab.text())
        return out

    qt_app()
    window = build_window()
    install_config(window.part("inference"), _forced_cfg())
    # A model typed as far as the table's words go: a parameter, and a constant, which the expression a drive is divided
    # by reads.
    typed = window.part("models").builder
    typed.variables[0].name.setText("x")
    typed.variables[0].rate.setText("-k*x + F")
    typed.add_drive.click()
    drive = typed.drives[0]
    drive.name.setText("F")
    drive.divided.setCurrentText("an expression")
    drive.divided.activated.emit(drive.divided.currentIndex())
    drive.expression.setText("gain*k_B*T/x_scale")
    typed.read_now()
    drive.asked["gain"].kind.setCurrentText("a constant")
    drive.asked["gain"].kind.activated.emit(drive.asked["gain"].kind.currentIndex())
    typed.read_now()
    typed.constants["gain"].value.setText("2")
    typed.constants["gain"].unit.setEditText("nm/nm")
    typed.read_now()
    steps = {step.key for step in keys.STEPS}

    def at(name):
        """The panel the window shows at the place ``name`` once it has moved there; Your own models at its builder."""
        part, page = ("inference", name) if name in steps else (name, "builder" if name == "models" else None)
        window.go_to(part, page)
        now = window.current_place()
        assert now[0] == part and page in (None, now[1]), (name, now)
        top = window.part(part)
        if part == "models":
            return top
        in_sight = [panel for panel in top.panels() if panel.isVisibleTo(top)] if hasattr(top, "panels") else [top]
        assert len(in_sight) == 1, (name, in_sight)
        return in_sight[0]

    tables = {"equation": typed._variables, "init": typed._variables, "expression": typed._expressions,
              "drive": typed._drives, "constant": typed.constants_box, "param_value": typed._found,
              "param_min": typed._found, "param_max": typed._found, "scale": typed._found_scales}

    def read(name) -> list:
        """The labels shown at the place ``name`` once the window has moved there."""
        return shown(at(name))

    def of_the_builder(key) -> list:
        """The labels of the one part of the builder's page that holds the field ``key``."""
        part = at("models")
        if key in tables:
            assert tables[key].isVisibleTo(part), f"the table of {key} is not shown"
            return [lab.text() for lab in tables[key].findChildren(QLabel)
                    if lab.isVisibleTo(tables[key]) and not lab.wordWrap()]
        field = {"ranges": typed.ranges_edit}[key]
        grid = next(grid for grid in typed.findChildren(QGridLayout) if grid.indexOf(field) >= 0)
        row, *_rest = grid.getItemPosition(grid.indexOf(field))
        return [grid.itemAtPosition(row, 0).widget().text()]

    tuples = {k: e for k, e in gui_fields.CONTROL.items() if isinstance(e, tuple)}
    assert tuples, "the control table has no (place, label) entries"
    for key in ("recordings", "frame_interval", "design", "drive_phase", "variables", "variables_drawn"):
        assert key in tuples, f"{key} must be a (place, label) entry so the read-back covers the Inference page's rows"
    # No exemptions: every entry is read back at its place.
    seen, missing = {}, []
    for key, (place, text) in tuples.items():
        for name in (place if isinstance(place, tuple) else (place,)):   # a box may stand at several places
            spot = (name, key) if name == "models" else name
            if spot not in seen:
                seen[spot] = of_the_builder(key) if name == "models" else read(name)
            if labels.pretty_gui(text) not in seen[spot]:
                missing.append((key, name, text))
    assert not missing, f"CONTROL names labels no place shows: {missing}\nshown: {seen}"
    # the labels, as the window shows them today
    labels_shown = {
        "n_directions": "Directions narrowed", "hpd_level": "Region level", "observation": "Observation",
        "num_iterations": "Sweep rounds", "sweep_batch": "Candidates per round",
        "max_sets": "Stable sets to collect", "walk_step": "Random-walk step",
        "stability_units": "Stability test length", "min_cluster_size": "Smallest cluster",
        "min_samples": "Cluster density",
        "trainings": "Trainings to average", "wall_s": "Time for each training", "pass_rows": "Rows a training pass",
        "validation_rows": "Validation rows", "max_passes": "Most passes",
        "bounds": "Bounds file", "cell": "Cell file", "units": "Units", "model": "Model",
        "prior": "Saved prior", "posterior": "Saved posterior",
        "n_samples": "Posterior draws", "observation_name": "Name of the observation",
        "recordings": "Recordings, grouped by drive", "recording": "Recordings, grouped by drive",
        "recording_condition": "Recordings, grouped by drive", "recording_length": "Recordings, grouped by drive",
        "recording_interval": "Recordings, grouped by drive", "recording_columns": "Recordings, grouped by drive",
        "frame_interval": "Frame interval of every recording",
        "design": "Set of recordings to simulate", "drive_phase": "Drive phase at the first frame",
        "variables": "Variables recorded", "variables_drawn": "Variables recorded",
        "experiment": "Experiment for training",
        "sets": "Statistic sets", "learned": "Statistic sets",
        "equation": "Equations", "init": "Starts at", "expression": "Named expressions", "drive": "Drives",
        "constant": "Constants", "param_value": "Usual value", "param_min": "Range searched",
        "param_max": "Range searched", "scale": "Scales", "ranges": "Name of the ranges",
        "observations": "Observations at each step", "rows": "Held-out rows", "seed": "Seed",
        "threshold": "Threshold", "confirm": "Confirming", "prior_draws": "Draws from the prior",
    }
    said = {key: text for key, (place, text) in tuples.items()}
    differ = {key: (said.get(key), labels_shown.get(key)) for key in sorted(said.keys() | labels_shown.keys())
              if said.get(key) != labels_shown.get(key)}
    assert not differ, f"(in the table, as written here): {differ}"
    # every control a sentence entry quotes, at each place its sentence names
    quoted = (
        ("accept_other_observation", "infer", "Run inference"),
        ("name", "prior", "Name"), ("name", "training", "Name"), ("name", "infer", "Name of the inference"),
        ("note", "infer", "Note"),
    )
    absent = []
    for key, name, words in quoted:
        sentence = gui_fields.fix_sentence(key)
        assert words in sentence and keys.place_words(name) in sentence, (key, name, sentence)
        panel = at(name)
        texts = ({w.text() for w in panel.findChildren(QLabel)}
                 | {w.text().replace("&", "") for w in panel.findChildren(QAbstractButton)})
        if words not in texts and labels.pretty_gui(words) not in texts:
            absent.append((key, name, words))
    assert not absent, f"a sentence quotes words its place does not show: {absent}"

    page = window.part("inference").infer_panel
    for key in ("cell", "n_samples", "observation_name", "recordings", "frame_interval", "design", "drive_phase",
                "variables"):
        assert page.form.rows[key].label_text() == gui_fields.label(key), f"the Inference page's {key} row is not named"
    src = code_only(InferPanel.__init__)
    for literal in ("'Recordings, grouped by drive'", "'Frame interval of every recording'",
                    "'Set of recordings to simulate'", "'Drive phase at the first frame'", "'Posterior draws'"):
        assert literal not in src, f"a literal row label {literal} survives in InferPanel.__init__"


# ── a live run is visible app-wide ───────────────────────────────────────────────────────────────
def test_the_run_status_is_published_last_after_every_lock_is_final():
    """The process's one run, said to every window: ``status_changed`` carries the run's status at each
    change of it, the run's place among it, so that a window can name it (a page carries no title of its
    own), and the controller says the same through ``is_live``. The status is published LAST: at the
    start after every panel's controls are locked, at the end after every one is free again, so a
    listener -- here a method of an object the window holds -- never sees a half-locked window."""
    from PySide6.QtCore import QObject
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.panels.run_host import RunHost
    from core.gui.run.controller import controller
    from tests._fixtures import qt_app
    from tests._runs import StandIn, start_run, turn_until

    app = qt_app()
    window = build_window()
    runner = window.panel(InferPanel)                       # with the six steps' panels, locked with the rest
    seen = []

    class Reader(QObject):
        def read(self, status):
            seen.append((status.state, status.place, controller().is_live(),
                         sorted({panel.controls.isEnabled() for panel in RunHost._instances})))

    reader = Reader(window)
    controller().status_changed.connect(reader.read)
    stand_in = StandIn()
    start_run(runner, stand_in)
    stand_in.release()
    turn_until(app, lambda: not controller().is_live())
    assert seen == [("starting", ("inference", "infer"), True, [False]),
                    ("ended", ("inference", "infer"), False, [True])], seen


def test_the_config_tab_says_what_the_session_holds(typed_listed):
    """What applying would let go of. ONE describer, ``InferenceScreen.session_contents()``, answers it: the records
    held, in the steps' order, each by the label the rail gives it, in plain phrases with no code's names in them; and
    the first step's question quotes them.

    THE DRAFT IS NOT IN THE LIST, deliberately: ``new_draft`` replaces it and replacing it is the whole point of
    applying, so naming it would question every model change made on purpose. Nor is the configuration, which is never
    held without its prior.

    The last leg is the one that keeps it safe: the gate tests put a bare ``object()`` in the slots, and what a page draws
    must never be able to raise into ``refresh_gates()``."""
    from core.gui.session import SbiSession
    from tests._fixtures import asked, forget_asked, qt_app

    qt_app()
    inf = build_inference()
    cfgp = inf.config_panel

    # (a) nothing held, and a DRAFT ALONE, or with its configuration, is still nothing held
    assert inf.session_contents() == []
    inf.session = SbiSession(draft=object(), cfg=_spont_cfg())
    inf.refresh_gates()
    assert inf.session_contents() == [], "replacing a draft is what applying is for; it is not a loss"

    # (b) one phrase per record, in the steps' order, by its label
    inf.session = SbiSession(draft=object(), cfg=_spont_cfg(),
                             inf_prior=_prior_stub(id_="20260914T100000", name="p_master"),
                             posterior=_posterior_stub(id_="20260915T090000"))
    inf.session.observation = type("Obs", (), {"id": "20260916T120000", "name": "obs1", "kind": "observation"})()
    held = inf.session_contents()
    assert held == ["the prior p_master", "the unnamed record", "the observation obs1"], held

    # (c) the question names every phrase, and says each record stays in Records
    forget_asked()
    cfgp._build_config()
    sentence = asked().sentence
    for phrase in held:
        assert phrase in sentence, (phrase, sentence)
    assert "Each stays in Records" in sentence, sentence

    # (d) stand-ins carrying neither a name nor a kind: named, never raised
    inf.session = SbiSession(cfg=object(), inf_prior=object(), posterior=object())
    inf.refresh_gates()
    assert inf.session_contents() == ["the unnamed record", "the unnamed record"], inf.session_contents()


def test_apply_confirms_before_it_discards_the_session(monkeypatch, typed_listed):
    """The first step's question. Applying is the destructive one of the screen's two entry points, so it asks -- but
    ONLY when there is something to lose.

    Four legs, and the first is the one that keeps the question tolerable: a session holding no record is replaced in
    silence, so nothing about the first Apply of a sitting changes. One holding records asks the shared question, which
    names exactly what ``session_contents()`` reports, says each stays in Records, and has "Keep this session" as the
    answer Enter and Escape give. Anything but the other answer leaves the session object identical."""
    from core.gui.session import SbiSession
    from tests._fixtures import all_asked, asked, choose, forget_asked, qt_app

    qt_app()
    inf = build_inference()
    cfgp = inf.config_panel
    cfgp.units_choice.setCurrentIndex(cfgp.units_choice.findData("file"))

    # (a) a session holding no record: no question at all, and the session is replaced as before
    forget_asked()
    cfgp._build_config()
    assert all_asked() == [], "a session holding nothing must be replaced silently"
    first = inf.session
    assert first.draft is not None

    # (b) records held, nothing clicked: the question names what is held and nothing changes
    inf.session = SbiSession(draft=first.draft, cfg=_spont_cfg(),
                             inf_prior=_prior_stub(id_="20260914T100000", name="p_master"))
    inf.refresh_gates()
    before = inf.session
    held = inf.session_contents()
    forget_asked()
    cfgp._build_config()
    assert len(all_asked()) == 1, all_asked()
    box = asked()
    assert (box.kind, box.marker, box.title) == ("question", "warn", "Start a new session?")
    assert box.default == box.safe == "Keep this session", (box.default, box.safe)
    assert box.answers == ("Apply and start a new session", "Keep this session") and not box.loses_work
    for phrase in held:
        assert phrase in box.sentence, (phrase, box.sentence)
    assert inf.session is before, "a question nobody answered replaced the session"

    # (c) Enter -- the default answer -- keeps the session too
    choose(monkeypatch, default=True)
    cfgp._build_config()
    assert inf.session is before, "the default answer replaced the session"

    # (d) the other answer: the session IS replaced, and the prior goes with it
    choose(monkeypatch, words="Apply and start a new session")
    cfgp._build_config()
    assert inf.session is not before, "the other answer did not replace the session"
    assert inf.session.inf_prior is None and inf.session.cfg is None, inf.session
    assert inf.session_contents() == []


def test_the_store_pickers_say_what_they_hold(monkeypatch):
    """The FIRST test of any kind on what a picker renders.

    Three things. The visible item text marks the EXCEPTION only -- a posterior with
    ``amortized is False`` reads "<label>  —  narrowed (TSNPE)", and amortized, being the norm,
    gets no suffix (a suffix on almost every row carries no information and pushes the name out of a
    combo sized to its first show). The per-item TOOLTIP keeps every fact it carried, and words the
    one fact it shares with the item text the SAME way: "narrowed (TSNPE)", in place of the old
    "NON-AMORTIZED (TSNPE)" -- one wording for one fact, in the item, the tooltip and the line. No
    test in the repository pinned either string before this one. And a picker spells the current selection
    out through ``selection_summary()``, and the page that carries a read-only line beneath it says it there --
    refreshed on ``currentIndexChanged`` AND on ``refresh()``, because a stage that writes the store rescans
    the picker without anyone clicking. A posterior's list is read on a picker of its own: no page lists the
    saved posteriors while the Training page has no view that loads one.

    The store is stubbed at the picker's one seam, ``_resolved_store``, the way
    tests/test_settings_persistence.py already stubs it; each row carries exactly the ``Summary``
    fields refresh() reads and no more, so the test cannot pass on a field the real listing does not
    fill.
    """
    import types
    from PySide6.QtCore import Qt
    from core.gui.widgets.artifact_picker import NARROWED_SUFFIX, StorePicker
    from tests._fixtures import qt_app

    qt_app()

    def row(label, id_, created, *, mode=None, width=None, amortized=None, complete=True,
            finished=None):
        # For these six kinds ``complete`` and ``finished`` are the same fact, so the stub derives
        # one from the other rather than making every call site repeat it (store.Summary).
        return types.SimpleNamespace(complete=complete,
                                     finished=complete if finished is None else finished,
                                     label=label, id=id_, created=created,
                                     mode=mode, width=width, amortized=amortized)

    rows = {
        "prior": [row("p_master", "20260914T100000", "2026-09-14T10:00:00")],
        "posterior": [
            row("amort", "20260914T102231", "2026-09-14T10:22:31", mode="chi", width=18,
                amortized=True),
            row("round2", "20260915T090000", "2026-09-15T09:00:00", mode="chi", width=18,
                amortized=False),
            row("(unnamed leftover)", "leftover", "", complete=False),
        ],
        "observation": [row("obs0", "20260916T110000", "2026-09-16T11:00:00", mode="spontaneous", width=50),
                        row("obs1", "20260916T120000", "2026-09-16T12:00:00", mode="sets")],
    }
    store = types.SimpleNamespace(list=lambda kind: list(rows.get(kind, [])))
    monkeypatch.setattr(StorePicker, "_resolved_store", lambda self: store)

    inf = build_inference()
    picker = StorePicker("posterior")                      # the page that lists saved posteriors lists none yet
    combo = picker.combo

    # (a) the item text: the exception is marked, the norm is not, the incomplete row is absent
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert texts == ["amort", "round2" + NARROWED_SUFFIX], texts
    assert NARROWED_SUFFIX.strip().startswith("—"), NARROWED_SUFFIX
    assert "narrowed (TSNPE)" in NARROWED_SUFFIX, NARROWED_SUFFIX

    # (b) the tooltip keeps every fact and its id-first order, and words amortization the one way
    tips = [combo.itemData(i, Qt.ToolTipRole) for i in range(combo.count())]
    assert tips[0] == "20260914T102231 · 2026-09-14T10:22:31 · chi · width 18 · amortized", tips[0]
    assert tips[1] == ("20260915T090000 · 2026-09-15T09:00:00 · chi · width 18 · "
                       "narrowed (TSNPE)"), tips[1]
    assert "NON-AMORTIZED" not in tips[1], tips[1]

    # (c) selection_summary, for the posterior's two shapes and for none
    combo.setCurrentIndex(0)
    assert picker.selection_summary() == "chi · width 18 · amortized · 2026-09-14T10:22:31"
    combo.setCurrentIndex(1)
    assert picker.selection_summary() == "chi · width 18 · narrowed (TSNPE) · 2026-09-15T09:00:00"
    combo.setCurrentIndex(-1)                      # nothing selected: nothing to describe
    assert picker.selection_summary() == ""

    # (d) the other two kinds: a prior carries only its creation time, an observation its mode. The Prior page's
    # list has no "(from scratch)"; what stands under it is read from the record, as that page's own test holds. The
    # round's list holds the observations on sets of recordings alone: only those can be narrowed around
    prior_picker = inf.prior_panel.prior_picker
    prior_picker.combo.setCurrentIndex(0)
    assert prior_picker.selection_summary() == "2026-09-14T10:00:00"
    obs_picker = inf.tsnpe_panel.obs_picker        # a list that keeps its selection: none until one is chosen
    assert obs_picker.combo.count() == 1, [obs_picker.combo.itemText(i) for i in range(obs_picker.combo.count())]
    obs_picker.combo.setCurrentIndex(0)
    assert obs_picker.selection_summary() == "sets · 2026-09-16T12:00:00"
    assert obs_picker.combo.currentText() == "obs1", "the round's list does not name the record by its label"

    # (e) a refresh(), not only a click: drop the narrowed posterior and rescan
    combo.setCurrentIndex(0)
    rows["posterior"] = rows["posterior"][:1]
    picker.refresh()
    assert [combo.itemText(i) for i in range(combo.count())] == ["amort"]
    assert picker.selection_summary() == "chi · width 18 · amortized · 2026-09-14T10:22:31"


def test_the_store_picker_offers_finished_rows_only_and_honours_a_row_filter(monkeypatch):
    """``StorePicker`` skipped rows whose ``complete`` was false, and ``complete`` means "has a valid
    manifest" -- NOT "the run finished" (store.Summary). For the kinds the writer writes the two coincide,
    because ``ArtifactWriter._commit`` writes the manifest last. For a kind written as its run goes -- a kept
    training -- they do not: a record carries a manifest from its first moment, so the picker would
    have offered a run that is still going, or one a cancel left half written, as if it were a result. It
    filters on ``finished`` instead, which is the same answer for every other kind.

    An optional row predicate narrows the listing further, for a screen that would offer only some of a
    kind's records (no page of the window passes one now) -- no new widget, because every fact the picker
    shows is already a ``Summary`` field.

    The store is stubbed at the picker's one seam, ``_resolved_store``, as the picker tests already
    stub it; each row carries exactly the ``Summary`` fields ``refresh()`` reads and no more, so the
    test cannot pass on a field the real listing does not fill.
    """
    import types
    from core.gui.widgets.artifact_picker import StorePicker
    from tests._fixtures import qt_app

    qt_app()

    def row(label, id_, *, complete=True, finished=True, variant=None):
        return types.SimpleNamespace(complete=complete, finished=finished, label=label, id=id_,
                                     created="2026-09-22T09:00:00", mode=None, width=None,
                                     amortized=None, variant=variant)

    rows = [row("done_one", "a", variant="one"),
            row("running_one", "b", finished=False, variant="one"),
            row("done_two", "c", variant="two"),
            row("no_manifest", "d", complete=False, finished=False)]
    store = types.SimpleNamespace(list=lambda kind: list(rows) if kind == "fit" else [])
    monkeypatch.setattr(StorePicker, "_resolved_store", lambda self: store)

    # (a) unfiltered: the unfinished run and the manifest-less leftover are both absent
    plain = StorePicker("fit")
    assert [plain.combo.itemText(i) for i in range(plain.combo.count())] == ["done_one", "done_two"]

    # (b) the predicate narrows it, and is applied on top of the finished rule
    one = StorePicker("fit", row_filter=lambda s: s.variant == "one")
    assert [one.combo.itemText(i) for i in range(one.combo.count())] == ["done_one"]
    two = StorePicker("fit", row_filter=lambda s: s.variant == "two")
    assert [two.combo.itemText(i) for i in range(two.combo.count())] == ["done_two"]

    # (c) the predicate survives a refresh, which is how a screen sees a run that just finished
    rows.append(row("second_one", "e", variant="one"))
    one.refresh()
    assert [one.combo.itemText(i) for i in range(one.combo.count())] == ["done_one", "second_one"]

    # (d) the default is no predicate at all: the THREE finished rows, because (c) appended one. BOUND to a
    # name: a temporary picker can be collected before .count() runs -- "Internal C++ object already deleted" in
    # plain Python -- so the one-liner passed only because pytest's assertion rewrite held it
    default = StorePicker("fit")
    assert default.combo.count() == 3


# ── the panel/tab counts, stale since the TSNPE tab arrived ──────────────────────────────────────
def test_the_panel_docstrings_no_longer_count_nine_panels_or_five_tabs():
    """Sentences in base_panel.py once counted the panels and the inference tabs, and went stale each
    time one was added, as a count does: the panels go one by one now, as their pages are rebuilt, so no
    count of them stands in that file at all, of nine or of ten. inference/base.py names no tab: the six
    steps are pages of the look, and the frame those words were written for has no page left.

    Phrases, not a subclass count: the suites own throwaway run host subclasses persist for the life
    of the process, so counting __subclasses__() would assert on test order.

    The source is whitespace-NORMALISED before every check. Two of these phrases are wrapped across a
    newline in the file ("there are nine independent / splitters"), so against raw source the literal
    would never appear, the assertion would pass before AND after the edit, and the stale sentence
    would survive behind a green test -- which is the one failure this test exists to prevent.
    """
    import core.gui.panels.base_panel as bp
    from core.gui.panels.inference import base as inf_base

    bp_src = " ".join(inspect.getsource(bp).split())
    inf_src = " ".join(inspect.getsource(inf_base).split())
    for phrase in ("Nine of these", "8 of the 9", "all nine differ", "nine independent splitters",
                   "Ten of these", "9 of the 10", "all ten differ", "ten independent splitters"):
        assert phrase not in bp_src, f"base_panel.py still says {phrase!r}"
    assert "the five inference tabs" not in inf_src
    assert "the five inference tabs" not in bp_src
    assert "the six inference tabs" not in inf_src and "Infer tab" not in inf_src, "the old frame's words stayed"


def test_the_main_window_takes_its_opening_and_smallest_size_from_the_look(monkeypatch):
    from PySide6.QtCore import QByteArray
    from PySide6.QtGui import QGuiApplication
    from core.gui import design, main_window, settings
    from tests._fixtures import build_window
    qt_app()
    asked = []

    def sizes(screen):
        asked.append(tuple(screen))
        return (1111, 777), (555, 444)

    monkeypatch.setattr(design, "window_sizes", sizes)
    handed, hand = [], design.set_room
    monkeypatch.setattr(design, "set_room", lambda room: (handed.append(room), hand(room))[1])
    window = build_window()
    assert (window.width(), window.height()) == (1111, 777)
    assert (window.minimumWidth(), window.minimumHeight()) == (555, 444)
    screen = QGuiApplication.primaryScreen().availableGeometry()
    assert set(asked) == {main_window._room_on_screen()} == {(screen.width() - 40, screen.height() - 60)}
    assert handed == [main_window._room_on_screen()], "the window held the layout's thresholds to another room"
    # a saved geometry that cannot be restored: the window opens at the look's size again
    remembered = settings.settings()
    remembered.setValue("window/geometry", QByteArray(b"not a saved geometry"))
    remembered.sync()
    again = build_window()
    assert (again.width(), again.height()) == (1111, 777)


def test_the_main_window_handles_its_events_in_python_and_changes_nothing():
    """The window's class handles its events in a method of its own, written in Python, so that a
    repaint the toolkit makes from inside that handling runs with the interpreter kept by the
    window's thread; the method's own comment has the reason and what it costs. It stands in the
    class body, because the binding decides at an object's first event whether its handler is
    written in Python. And it stays one call of the base class: anything more would run at every
    event the window receives, and an error raised in it would have nowhere to be reported."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QMainWindow
    from core.gui import main_window as mw

    qt_app()
    assert "event" in mw.MainWindow.__dict__, "not in the class body: inherited, or missing"
    tree = ast.parse(Path(mw.__file__).read_text(encoding="utf-8"))
    cls, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MainWindow"]
    method, = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "event"]
    assert ast.unparse(method) == "def event(self, event):\n    return super().event(event)"
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store) and node.attr == "event"], "set a second time"
    window = build_window()
    answers = []
    for kind in (QEvent.User, QEvent.LayoutRequest):         # one the base class takes, one it does not
        answers.append(window.event(QEvent(kind)))
        assert answers[-1] is QMainWindow.event(window, QEvent(kind)), kind
    assert answers == [True, False]


def test_the_model_list_shows_the_models_names_and_speaks_the_engines(monkeypatch, typed_listed):
    """Step 1's list of models shows each model by the name the window gives it and is read and set by the engine's
    names, as every list of models in the window is; it is as wide as its longest name, its own chevron beside it."""
    from PySide6.QtGui import QFontMetrics
    from tests._fixtures import TYPED_MODEL, qt_app
    hopf_listed(monkeypatch)
    qt_app()
    screen = build_inference()
    combo = screen.config_panel.model_combo
    typed = "HAIRBUNDLEGATINGSPRING3D"
    assert [combo.itemText(n) for n in range(combo.count())] == [typed, "HOPF"]
    assert [combo.itemData(n) for n in range(combo.count())] == [TYPED_MODEL, "HOPF"]
    assert combo.currentText() == TYPED_MODEL and combo.itemText(combo.currentIndex()) == typed
    combo.setCurrentText("HOPF")
    assert combo.currentText() == "HOPF" and screen.config_panel.form.rows["model"].value() == "HOPF"
    assert combo.itemText(combo.currentIndex()) == "HOPF"
    combo.setCurrentText("NOT_A_MODEL")
    assert combo.currentText() == "HOPF", "a name the list does not hold moved it"
    longest = max(QFontMetrics(combo.font()).horizontalAdvance(combo.itemText(n)) for n in range(combo.count()))
    assert combo.minimumSizeHint().width() > longest, (combo.minimumSizeHint().width(), longest)


def test_a_saved_model_reaches_the_rebuilt_list(monkeypatch, typed_listed):
    """A model of your own saved that a training on sets of recordings trains joins the list through the window, by its
    own name, and the selection stands; one deleted while it is chosen falls to the first model listed, and the page
    hears it as a change of model: its units line follows."""
    from core import registry
    from tests._fixtures import models_listed
    from tests._fixtures import TYPED_MODEL, qt_app
    trainable = [TYPED_MODEL]
    models_listed(monkeypatch, lambda: tuple(trainable))
    qt_app()
    window = build_window()
    page = window.part("inference").config_panel
    heard = []
    real = page._on_model_changed
    monkeypatch.setattr(page, "_on_model_changed", lambda model: (heard.append(model), real(model))[1])
    registry.register(registry.ModelSpec("UMTESTSTEP", ["a"], is_user_model=True, n_vars=1))
    try:
        trainable.append("UMTESTSTEP")
        window._on_user_models_changed()
        combo = page.model_combo
        assert combo.findData("UMTESTSTEP") >= 0 and combo.itemText(combo.findData("UMTESTSTEP")) == "UMTESTSTEP"
        assert heard == [] and combo.currentText() == TYPED_MODEL, "a list read again moved a selection that stood"
        combo.setCurrentText("UMTESTSTEP")
        heard.clear()
    finally:
        registry.unregister("UMTESTSTEP")
        trainable.remove("UMTESTSTEP")
    window._on_user_models_changed()
    assert page.model_combo.currentText() == TYPED_MODEL and heard == [TYPED_MODEL], heard
    assert page.units_line.plain_text() == "kHz ms nm pN, from Models/hairbundlegatingspring3d/units.txt"


def test_a_bounds_file_a_save_wrote_is_read_again_by_the_prior_step(tmp_path, monkeypatch, typed_listed):
    """A model saved in the builder may write the bounds file step 2 holds: the line under its list says what the file gives
    now, at the step's next show, with nothing typed or pressed there."""
    from core import config
    from tests._fixtures import qt_app
    from tests._window_helpers import shown_off_screen
    qt_app()
    window = build_window()
    steps = window.part("inference")
    page, held = steps.prior_panel, config.bounds_folder(TYPED_MODEL)
    file = tmp_path / "own.txt"
    file.write_bytes((held / "master_tier1.txt").read_bytes())
    assert steps.config_panel.apply_quietly(TYPED_MODEL, {"learned": False})
    page.bounds_picker.repoint(tmp_path, "own.txt")
    shown_off_screen(window, 1300, 820)
    try:
        window.go_to("inference", "prior")
        page.read_facts()
        assert "3 scales (x_scale, t_scale, T)" in page.file_line.plain_text()
        window.go_to("models")
        file.write_bytes((held / "master.txt").read_bytes())
        window._on_user_models_changed()
        window.go_to("inference", "prior")
        assert "3 scales (x_scale, t_scale, f_scale)" in page.file_line.plain_text()
    finally:
        window.hide()


def test_typed_units_stand_through_a_change_of_model(monkeypatch, typed_listed):
    """While the units come from the model's file, the box of typed units follows the model chosen, so that typing them
    starts from the file in use. Once they are typed here no change of model writes over them: not a model chosen and
    chosen back, nor the list's fall to the first model listed when a model of your own is deleted."""
    from core import registry
    from core.Helpers import file_manager
    from tests._fixtures import TYPED_MODEL, build_window, qt_app
    kept = file_manager.parse_units_file
    monkeypatch.setattr(file_manager, "parse_units_file",
                        lambda path, **how: ("ms", "nm") if "hopf" in str(path).lower() else kept(path, **how))
    hopf_listed(monkeypatch)
    qt_app()
    page = build_inference().config_panel
    page.model_combo.setCurrentText("HOPF")
    assert page.units_text.text() == "ms nm"
    page.model_combo.setCurrentText(TYPED_MODEL)
    assert page.units_text.text() == "kHz ms nm pN"
    page.units_choice.setCurrentIndex(page.units_choice.findData("typed"))
    page.units_text.setText("nm ms pN Hz")
    page.model_combo.setCurrentText("HOPF")
    page.model_combo.setCurrentText(TYPED_MODEL)
    assert page.units_text.text() == "nm ms pN Hz"
    registry.register(registry.ModelSpec("UMTESTTYPED", ["a"], is_user_model=True, n_vars=1))
    try:
        hopf_listed(monkeypatch, "UMTESTTYPED")
        window = build_window()
        own = window.part("inference").config_panel
        own.model_combo.setCurrentText("UMTESTTYPED")
        assert own.model_combo.currentText() == "UMTESTTYPED"
        own.units_choice.setCurrentIndex(own.units_choice.findData("typed"))
        own.units_text.setText("nm ms pN Hz")
    finally:
        registry.unregister("UMTESTTYPED")
    hopf_listed(monkeypatch)
    window._on_user_models_changed()
    assert own.model_combo.currentText() == TYPED_MODEL and own.units_text.text() == "nm ms pN Hz"


def test_the_units_line_is_sorted_and_names_the_file(monkeypatch, typed_listed):
    """The line under "Units" names the model's units in the order of the alphabet, whatever order the file is read in,
    and the file by its path in the resources folder; a model with no units file says so."""
    from core.Helpers import file_manager
    from tests._fixtures import TYPED_MODEL, qt_app
    hopf_listed(monkeypatch)
    qt_app()
    page = build_inference().config_panel
    assert page.units_line.plain_text() == "kHz ms nm pN, from Models/hairbundlegatingspring3d/units.txt"
    monkeypatch.setattr(file_manager, "parse_units_file", lambda path: ("pN", "nm", "ms", "kHz"))
    page._units_read.clear()
    page.model_combo.setCurrentText("HOPF")
    assert page.units_line.plain_text() == "kHz ms nm pN, from Models/hopf/units.txt"
    page._units_read.clear()
    monkeypatch.setattr(file_manager, "parse_units_file", lambda path: ("ms", "nm"))
    page.model_combo.setCurrentText(TYPED_MODEL)
    assert page.units_line.plain_text() == "ms nm, from Models/hairbundlegatingspring3d/units.txt"
    from core import cli
    from core.refusals import Refusal

    def missing(model):
        raise Refusal(f"Missing units file for model '{model}'", field="units")

    monkeypatch.setattr(cli, "resolve_units_file", missing)
    page._units_read.clear()
    page.model_combo.setCurrentText("HOPF")
    assert page.units_line.plain_text() == "This model's units cannot be read: Missing units file for model 'HOPF'"


# ── step 5 on sets of recordings ─────────────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _inference_on_sets(tmp_path, monkeypatch, *, narrowed: bool = False, mode: str = "recordings"):
    """The Inference step of the inference screen on its own store, the typed model's draft and configuration held, a
    prior made for it on its own kernel and a set posterior trained from it for the development experiment held as a
    load holds one (narrowed around the observation of digest 0123456789abcdef with ``narrowed``), the bench experiments written
    to a folder of the test's own, ``mode`` chosen, then read: (screen, page, cfg, posterior, the bench folder)."""
    from types import SimpleNamespace
    from core import config, experiments
    from core.artifacts import default_store
    from tests._fixtures import TYPED_MODEL, set_posterior_record, training_of_the_typed_model
    bench = tmp_path / "bench"
    monkeypatch.setattr(config, "bench_experiments_folder", lambda model: bench / str(model).lower())
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, _training, cfg, prior):
        store = default_store()
        shape, region = {}, None
        if narrowed:
            from tests._fixtures import set_region_dict
            shape = {"amortized": False, "region": set_region_dict(level=0.9)}
            region = SimpleNamespace(observation_digest="0123456789abcdef")
        ident = set_posterior_record(store, cfg, prior=prior.id, name="dev_long", **shape).id
        development = experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / "development.json")
        posterior = SimpleNamespace(kind="posterior", id=ident, name="dev_long", manifest=store.get("posterior", ident),
                                    experiment=development, region=region)
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.infer_panel
        page.modes.set_value(mode)
        page.read_facts()
        yield screen, page, cfg, posterior, bench / TYPED_MODEL.lower()


def _recording_file(folder, name: str, frames: int = 2000, seed: int = 0) -> str:
    """A recording of ``frames`` frames written as ``name``.npy in ``folder``: a level of 3 nm and white noise."""
    import numpy as np
    path = folder / f"{name}.npy"
    np.save(path, 3.0 + np.random.default_rng(seed).normal(0.0, 0.5, frames))
    return str(path)


def _a_table(page, folder, *, amplitude: "str | None" = "2e-12", interval: str = "1") -> None:
    """The table of a spontaneous recording and a recording driven by one tone of 31.64 Hz, each 2 s at 1 ms, the
    every recording's frame interval ``interval`` ms and the tone's amplitude ``amplitude`` N (blank for None)."""
    groups = page.groups
    groups.spontaneous.table.rows()[0].path.set_value(_recording_file(folder, "quiet", seed=1))
    drive = groups.add_drive(1)
    drive.frequencies[0].setText("31.64")
    drive.amplitudes[0].setText(amplitude or "")
    drive.table.rows()[0].path.set_value(_recording_file(folder, "tone", seed=2))
    page.every.setText(interval)
    page._names.other_name.setText("obs_1")
    page.read_facts()
    _frames_come(page)


def _frames_come(page) -> None:
    """The event loop turned until the table's files have been read, off the window's thread, and the page has built
    the table from them."""
    from tests._runs import turn_until
    turn_until(qt_app(), lambda: not page.groups.being_read() and page._frames_key is None, 10.0)


def _infer_calls(seen) -> list:
    """Each run asked for, as its stage, its arguments and the keywords the press hands it."""
    return [(fn, args, {key: value for key, value in kwargs.items()
                        if key not in ("spec", "host", "on_result", "provide_fig_sink", "then")})
            for fn, args, kwargs in seen]


def _use_frames_every(screen, posterior, seconds: float):
    """Another posterior chosen: ``posterior`` as one trained for an experiment of a frame every ``seconds``. Its
    experiment."""
    import dataclasses
    from types import SimpleNamespace
    held = dataclasses.replace(posterior.experiment, frame_interval=seconds)
    screen.session.posterior = SimpleNamespace(**{**vars(posterior), "experiment": held})
    screen.refresh_gates()
    return held


def _type_over(field, text: str) -> None:
    """What stands in ``field`` replaced from the keyboard by ``text``, or cleared with "", as a person does it: a text
    equal to the one replaced is typed all the same."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    field.selectAll()
    if text:
        QTest.keyClicks(field, text)
    else:
        QTest.keyClick(field, Qt.Key_Delete)
    assert field.text() == text


def test_the_frame_interval_box_fills_every_file_and_a_file_can_differ(tmp_path, monkeypatch):
    """"Frame interval of every recording" opens at the interval of the experiment the posterior in use was trained
    for, and fills every file's box as it is typed, in every group, and a file row made after it opens at it; one
    file's own box can then differ, and the table reads each file at its own. The box, in milliseconds, is the table's:
    a run reads every row's own box."""
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        assert page.every.text() == "1" and [entry.interval for entry in page.groups.entries()] == [1.0]
        drive = page.groups.add_drive(1)
        page.every.setText("1")
        assert [entry.interval for entry in page.groups.entries()] == [1.0, 1.0]
        later = page.groups.add_file(drive)
        assert later.interval.text() == "1"
        page.groups.row_of(2).interval.setText("1.5")
        assert [entry.interval for entry in page.groups.entries()] == [1.0, 1.5, 1.0]
        assert [entry.drive for entry in page.groups.entries()] == [0, 1, 1]
        page.every.setText("2")
        assert [entry.interval for entry in page.groups.entries()] == [2.0, 2.0, 2.0]


def test_the_frame_interval_box_follows_the_posterior_until_it_is_typed_in(tmp_path, monkeypatch):
    """The box follows the posterior that comes into use, one whose frames are no short decimal among them, and every file
    box that holds what it held follows it; a file's box typed otherwise stands, and so does what is typed in the box
    itself, whatever posterior follows. An inference takes the interval as it is shown."""
    from core import experiments
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, _bench):
        page.groups.add_file(page.groups.spontaneous)
        page.groups.row_of(2).interval.setText("5")
        held = _use_frames_every(screen, posterior, 1 / 2400)
        assert page.every.text() == "0.416667"
        assert [entry.interval for entry in page.groups.entries()] == [0.416667, 5.0]
        row = experiments.BenchRecording("q.npy", 4800, (), page.every.value_or_none() / 1000.0)
        made = experiments.bench_experiment("obs_1", trained_for=held, recordings=[row])
        assert made.frame_interval == 1 / 2400
        page.every.setText("2")
        _use_frames_every(screen, posterior, 0.01)
        assert page.every.text() == "2" and [entry.interval for entry in page.groups.entries()] == [2.0, 2.0]


@pytest.mark.parametrize("interval", ["typed", "filled in"])
def test_a_recording_in_the_table_keeps_its_interval_whatever_posterior_follows(tmp_path, monkeypatch, interval):
    """A recording's frame interval is a fact of the recording, and its file does not hold it. With a file in the table
    another posterior moves no interval there, one typed in the file's own box or one it opened at, nor the box of every
    recording: a posterior of 2,400 frames a second refuses the recording of a frame a millisecond, naming both
    intervals, and stops the start. With the file gone, the box follows the posterior again."""
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, _bench):
        row = page.groups.row_of(1)
        row.path.set_value(_recording_file(tmp_path, "quiet", frames=5000))
        if interval == "typed":
            _type_over(row.interval, "1")
        page._names.other_name.setText("obs_1")
        page.read_facts()
        _frames_come(page)
        assert page.groups.reading(1) == ("", "") and page.foot.main_button.isEnabled(), page.foot.reason.text()
        _use_frames_every(screen, posterior, 1 / 2400)
        page.read_facts()
        _frames_come(page)
        assert (page.every.text(), row.interval.text()) == ("1", "1")
        kind, said = page.groups.reading(1)
        assert kind == "err" and "0.001 s" in said and "0.000416667 s" in said, (kind, said)
        assert not page.foot.main_button.isEnabled()
        assert page.groups.add_file().interval.text() == "1", "a row more opened at another interval than the box's"
        row.path.set_value(None)
        screen.refresh_gates()
        assert page.every.text() == "0.416667"
        assert row.interval.text() == ("1" if interval == "typed" else "0.416667")


def test_an_interval_typed_equal_to_the_one_filled_in_stands(tmp_path, monkeypatch):
    """What is typed stands whatever posterior follows, a number equal to the one the page had filled in among them: in a
    file's own box, and in the box of every recording, whose number is then every file's."""
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, _bench):
        page.groups.add_file()
        _type_over(page.groups.row_of(2).interval, "1")
        _use_frames_every(screen, posterior, 0.01)
        assert page.every.text() == "10" and [entry.interval for entry in page.groups.entries()] == [10.0, 1.0]
        _type_over(page.every, "10")
        assert [entry.interval for entry in page.groups.entries()] == [10.0, 10.0]
        _use_frames_every(screen, posterior, 0.002)
        assert page.every.text() == "10" and [entry.interval for entry in page.groups.entries()] == [10.0, 10.0]


def test_a_frame_interval_cleared_stays_clear(tmp_path, monkeypatch):
    """A box a person cleared is not filled in again, by the next refresh of the gates or by another posterior: a file's
    own, and the box of every recording, which clears every file's."""
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, _bench):
        page.groups.add_file()
        _type_over(page.groups.row_of(2).interval, "")
        _use_frames_every(screen, posterior, 0.01)
        assert page.every.text() == "10" and [entry.interval for entry in page.groups.entries()] == [10.0, None]
        _type_over(page.every, "")
        screen.refresh_gates()
        assert page.every.text() == "" and [entry.interval for entry in page.groups.entries()] == [None, None]
        _use_frames_every(screen, posterior, 0.002)
        assert page.every.text() == "" and [entry.interval for entry in page.groups.entries()] == [None, None]


def test_the_files_put_back_at_launch_wait_for_their_interval(tmp_path, monkeypatch):
    """The files of the last inference come back at the next launch with no frame interval, which was never kept: the
    posterior that comes into use says none for them, so each waits for a person to give it, and says so."""
    from core.gui.panels.inference.infer_tab import InferPanel
    from core.gui.step_facts import INTERVAL_BLANK_TEXT
    from tests._fixtures import recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, _posterior, _bench):
        recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        page.main_pressed()
        again = build_part(InferPanel, screen=screen)
        again.refresh_local_gates()
        again.read_facts()
        assert [Path(entry.path).name for entry in again.groups.entries()] == ["quiet.npy", "tone.npy"]
        assert again.every.text() == "" and [entry.interval for entry in again.groups.entries()] == [None, None]
        assert again.groups.reading(1) == ("err", "Error. " + INTERVAL_BLANK_TEXT.format(1))
        assert not again.foot.main_button.isEnabled()


def test_a_table_filled_from_a_saved_experiment_keeps_its_intervals(tmp_path, monkeypatch):
    """The frame interval of a saved bench experiment is its recordings' own: the table filled from one keeps it when
    another posterior follows, though it is the interval the boxes held already, and no file is chosen yet."""
    from core import experiments
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, bench):
        rows = [experiments.BenchRecording("q.npy", 2000, (), 0.001),
                experiments.BenchRecording("a.npy", 2000, (experiments.Tone(31.64, 2e-12),), 0.001)]
        experiments.write_bench_experiment(
            experiments.bench_experiment("earlier", trained_for=posterior.experiment, recordings=rows), bench)
        page.read_facts()
        page.bench_picker.restore_key("earlier.json")
        assert page.every.text() == "1"
        page.fill_button.click()
        _use_frames_every(screen, posterior, 0.01)
        assert page.every.text() == "1" and [entry.interval for entry in page.groups.entries()] == [1.0, 1.0]


def _reads_of(monkeypatch, folder, held_back=None, *, counts: bool = False) -> list:
    """Each read of a recording in ``folder`` recorded, by its file's name and whether it ran on the window's thread, or,
    with ``counts``, by its file's name and the count of variables it was read for; each held back until ``held_back``
    (an event) is set, when one is given."""
    import threading
    from core.SBI import set_inference
    reads, real = [], set_inference._trace_of

    def recorded(path, label, variables, *names):
        if path.parent == Path(folder):
            reads.append((path.name, variables if counts else threading.current_thread() is threading.main_thread()))
            if held_back is not None:
                assert held_back.wait(10), "the read was never let go"
        return real(path, label, variables, *names)

    monkeypatch.setattr(set_inference, "_trace_of", recorded)
    return reads


def test_an_unchanged_file_is_not_read_again(tmp_path, monkeypatch):
    """The table's reading, made 300 ms after every edit, reads a recording's file only when the file is new to the
    table or has changed since it was read, by its modification time or its size, and on a thread of its own, never
    the window's: an edit elsewhere reads no file, a file rewritten is read again alone, and a file that could not be
    read is refused again without a second reading until it changes."""
    import os
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        read = _reads_of(monkeypatch, tmp_path)
        _a_table(page, tmp_path)
        assert sorted(read) == [("quiet.npy", False), ("tone.npy", False)], read
        assert [row.frames for row in page.groups.value()] == [2000, 2000] and len(read) == 2, read
        read.clear()
        page.groups.drives()[0].amplitudes[0].setText("3e-12")
        page.read_facts()
        assert [row.frames for row in page.groups.value()] == [2000, 2000] and read == [], read
        tone = Path(page.groups.row_of(2).path.edit.text())
        _recording_file(tmp_path, "tone", frames=1500, seed=3)
        stamp = tone.stat()
        os.utime(tone, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
        assert [row.frames for row in page.groups.value(wait=True)] == [2000, 1500] and read == [("tone.npy", False)], (
            read)
        read.clear()
        tone.write_bytes(b"not a recording")
        with pytest.raises(Exception, match="Recording 2"):
            page.groups.value(wait=True)
        with pytest.raises(Exception, match="Recording 2"):
            page.groups.value()
        assert read == [("tone.npy", False)], read


def test_a_new_recording_is_read_off_the_windows_thread_and_drawn_when_it_has_come(tmp_path, monkeypatch):
    """A file new to the table is read on a thread of its own, never the window's: the reading after the edit starts
    its reading and draws nothing of it, a reading made while it is read reads it no second time, and once its frames
    have come the page builds the table from them and draws what it says, here the file's refusal under its row. An
    edit of the table made while the file is read makes that answer stale: it is never drawn, and the edit's own reading
    draws the table as it then stands, reading nothing again."""
    import threading
    from tests._runs import turn_until
    app = qt_app()
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        _a_table(page, tmp_path)
        gate = threading.Event()
        read = _reads_of(monkeypatch, tmp_path, held_back=gate)
        torn = tmp_path / "torn.npy"
        torn.write_bytes(b"not a recording")

        def refused() -> list:
            return [fact.sentence for fact in page.facts_from_form() if "could not be read as one trace" in fact.sentence]

        page.groups.row_of(2).path.set_value(str(torn))
        page.read_timer.stop()
        page.read_facts()
        turn_until(app, lambda: read, 10.0)
        assert read == [("torn.npy", False)] and page.groups.being_read() and page._table is None, read
        assert not refused(), page.facts_from_form()
        page.read_facts()
        assert read == [("torn.npy", False)] and not refused(), read
        gate.set()
        turn_until(app, lambda: refused(), 10.0)
        assert read == [("torn.npy", False)] and "Recording 2" in refused()[0], (read, refused())

        gate.clear()
        read.clear()
        torn_again = tmp_path / "torn_again.npy"
        torn_again.write_bytes(b"not a recording either")
        page.groups.row_of(2).path.set_value(str(torn_again))
        page.read_timer.stop()
        page.read_facts()
        turn_until(app, lambda: read, 10.0)
        page.groups.drives()[0].amplitudes[0].setText("3e-12")
        page.read_timer.stop()
        gate.set()
        turn_until(app, lambda: not page.groups.being_read() and page._frames_key is None, 10.0)
        assert page._table is None and read == [("torn_again.npy", False)], (page._table, read)
        page.read_facts()
        assert "torn_again.npy" in refused()[0] and read == [("torn_again.npy", False)], (refused(), read)


def test_a_blank_amplitude_or_interval_stops_the_run_before_it_starts_naming_the_drive_or_recording(tmp_path,
                                                                                                     monkeypatch):
    """A drive's amplitude left blank is said under its drive, naming the drive by its tone, and a recording's frame
    interval left blank under its row, naming the recording by its number; either stops the start, beside the button,
    and a press starts nothing and writes nothing."""
    from core.gui.step_facts import AMPLITUDE_BLANK_TEXT, INTERVAL_BLANK_TEXT, TABLE_BLOCKS
    from tests._fixtures import recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path, amplitude=None)
        said = AMPLITUDE_BLANK_TEXT.format("The tone at 31.64 Hz")
        assert page.groups.drives()[0].said() == said
        facts = page.facts_from_form()
        assert any(fact.kind == "err" and fact.sentence == said and fact.blocks == TABLE_BLOCKS for fact in facts)
        page._main_clicked()
        assert not page.foot.main_button.isEnabled() and seen == [] and not bench.exists()
        page.groups.drives()[0].amplitudes[0].setText("2e-12")
        page.groups.row_of(2).interval.setText("")
        page.redraw()
        assert page.groups.reading(2) == ("err", "Error. " + INTERVAL_BLANK_TEXT.format(2))
        assert page.groups.drives()[0].said() == ""
        page._main_clicked()
        assert not page.foot.main_button.isEnabled() and seen == [] and not bench.exists()


def test_an_engine_refusal_marks_its_recordings_row(tmp_path, monkeypatch):
    """The page's reading builds the table as the run would before it promises an inference: a recording at another
    frame interval than the training's is refused by the bench experiment's own sentence, which opens with the
    recording's place and file, said under that recording's row and stopping the start. A refusal of the run that names
    a recording by its place marks that row with the engine's sentence until the row is edited; one that names no place
    stands under the table's row."""
    from core.refusals import Refusal
    from core.gui.step_facts import TABLE_REFUSED_BLOCKS
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        _a_table(page, tmp_path)
        assert page.groups.reading(2) == ("", "")
        page.groups.row_of(2).interval.setText("2")
        page.read_facts()
        kind, sentence = page.groups.reading(2)
        assert kind == "err" and sentence.startswith("Error. Recording 2 ('") and "0.002" in sentence, sentence
        assert any(fact.blocks == TABLE_REFUSED_BLOCKS for fact in page.facts_from_form())
        page.groups.row_of(2).interval.setText("1")
        page.read_facts()
        assert page.groups.reading(2) == ("", "")
        engine = "Recording 1 ('quiet.npy') holds 3 values that are not finite numbers, so no posterior can read it."
        page._refusal(Refusal(engine, field="recording"))
        assert page.groups.reading(1) == ("err", "Error. " + engine)
        assert not page.foot.main_button.isEnabled(), "a recording's refusal let the run start"
        page.redraw()
        assert page.groups.reading(1) == ("err", "Error. " + engine), "a redraw took the refusal away"
        page.groups.row_of(1).interval.setText("1.0")
        assert page.groups.reading(1) == ("", "")
        page.read_facts()
        assert page.foot.main_button.isEnabled()
        page._refusal(Refusal("The recordings given are 3, and the design reads 2.", field="recordings"))
        assert page.form.rows["recordings"].line.words == "The recordings given are 3, and the design reads 2."


def test_the_run_writes_the_bench_experiment_then_infers_with_it(tmp_path, monkeypatch):
    """The press builds the table, writes the bench experiment named after the observation in the model's folder of
    bench experiments, and runs the set path's inference with it: the configuration and the posterior in use, the
    experiment written, and each file at its own frame interval in seconds under its drive's condition, the form's
    draws, the names and the note, no consent for a posterior that is not narrowed. Its run is an inference, which keeps
    the observation and the bench experiment at a stop. The posterior is remembered as the set posterior last in
    use."""
    from core import experiments
    from core.gui import remembered, settings as st
    from core.SBI import set_inference
    from tests._fixtures import recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, cfg, posterior, bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        page.main_pressed()
        written = bench / "obs_1.json"
        assert written.is_file()
        made = experiments.read_experiment(written)
        ((fn, args, handed),) = _infer_calls(seen)
        assert fn is set_inference.infer_sets and args[:2] == (cfg, posterior) and args[2] == made
        assert [(one.path, one.condition, one.frame_interval) for one in args[3]] == [
            (str(tmp_path / "quiet.npy"), None, 0.001), (str(tmp_path / "tone.npy"), "tone_31p64", 0.001)]
        assert handed == {"n_samples": 1000, "observation_name": "obs_1", "name": "", "note": "", "accept": None,
                          "if_name_taken": "unnamed"}
        assert [recording.length for recording in made.recordings] == [2.0, 2.0]
        assert made.conditions[0].components[0].settings == {"amp": 2e-12, "freq": 31.64, "phase": 0.0,
                                                             "offset": 0.0}
        spec = seen[0][2]["spec"]
        assert (spec.word, spec.kinds, spec.stop_button) == ("Inference", ("observation", "inference"),
                                                             "Stop the inference…")
        assert "bench experiments" in spec.facts["stop_keeps"]
        assert st.settings().value(remembered.SETS_POSTERIOR_KEY) == posterior.id
        assert set_inference.N_SAMPLES == page.form.rows["n_samples"].usual(), "the draws differ from the stage's"


def test_a_drive_of_two_tones_is_pressed_through_as_one_condition_of_two_tones(tmp_path, monkeypatch):
    """A drive of two tones, each its own frequency and amplitude, pressed through the main button: the bench experiment
    written holds one condition of the two tones, in the table's order, and the recording under the drive is handed to
    the inference under that condition."""
    from core import experiments
    from core.SBI import set_inference
    from tests._fixtures import recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, cfg, posterior, bench):
        seen = recording_dispatch(monkeypatch)
        groups = page.groups
        groups.spontaneous.table.rows()[0].path.set_value(_recording_file(tmp_path, "quiet", seed=1))
        drive = groups.add_drive(2)
        for at, (frequency, amplitude) in enumerate((("31.64", "2e-12"), ("50", "3e-12"))):
            drive.frequencies[at].setText(frequency)
            drive.amplitudes[at].setText(amplitude)
        drive.table.rows()[0].path.set_value(_recording_file(tmp_path, "two", seed=2))
        page.every.setText("1")
        page._names.other_name.setText("obs_2")
        page.read_facts()
        page.main_pressed()
        made = experiments.read_experiment(bench / "obs_2.json")
        ((fn, args, _handed),) = _infer_calls(seen)
        assert fn is set_inference.infer_sets and args[:3] == (cfg, posterior, made)
        (condition,) = made.conditions
        assert [(one.settings["freq"], one.settings["amp"]) for one in condition.components] == [
            (31.64, 2e-12), (50.0, 3e-12)]
        assert [(Path(one.path).name, one.condition) for one in args[3]] == [
            ("quiet.npy", None), ("two.npy", condition.name)]


def test_another_bench_experiment_of_the_name_is_refused_by_the_observations_name(tmp_path, monkeypatch):
    """A bench experiment of another table already written under the observation's name is refused under the
    observation's name, in the writer's own sentence, which marks that row; nothing is run and the file is left as it
    was. The same table again reuses its own file."""
    from core import experiments
    from tests._fixtures import all_asked, forget_asked, recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, posterior, bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        other = experiments.bench_experiment("obs_1", trained_for=posterior.experiment,
                                             recordings=[experiments.BenchRecording("x.npy", 3000, (), 0.001)])
        experiments.write_bench_experiment(other, bench)
        held = (bench / "obs_1.json").read_bytes()
        forget_asked()
        page.main_pressed()
        assert seen == [] and (bench / "obs_1.json").read_bytes() == held
        row = page.form.rows["observation_name"]
        assert row.line.kind == "err" and "already written" in row.line.words, row.line.words
        assert [box.title for box in all_asked()] == ["Check your inputs"]
        (bench / "obs_1.json").unlink()
        page.main_pressed()
        page._handed = None
        page.main_pressed()
        assert len(seen) == 2 and sorted(one.name for one in bench.iterdir()) == ["obs_1.json"]


def test_a_simulated_cell_dispatches_infer_cell_sets_at_the_design_chosen(tmp_path, monkeypatch):
    """"A simulated cell" runs the set path's cell inference: the configuration and the posterior in use, the design
    chosen among the pass rule's three, read from its file in the model's folder of experiments, and the cell file
    chosen of the model's cells, with the form's draws and names. Its run is an inference."""
    from core import config, experiments
    from core.SBI import set_inference
    from tests._fixtures import TYPED_MODEL, recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch, mode="cell") as (_screen, page, cfg, posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        assert [page.design_list.itemData(at) for at in range(page.design_list.count())] == [
            "spontaneous-pair", "bench", "largest"]
        assert page.design_list.currentData() == "bench"
        page.cell_picker.restore_key("master_spont_tier1.txt")
        page.design_list.setCurrentIndex(page.design_list.findData("largest"))
        page._names.other_name.setText("cell_1")
        page.read_facts()
        page.main_pressed()
        ((fn, args, handed),) = _infer_calls(seen)
        largest = experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / "largest.json")
        assert fn is set_inference.infer_cell_sets and args == (
            cfg, posterior, largest, str(config.cells_folder(TYPED_MODEL) / "master_spont_tier1.txt"))
        assert handed == {"n_samples": 1000, "observation_name": "cell_1", "name": "", "note": "", "accept": None,
                          "if_name_taken": "unnamed"}
        assert seen[0][2]["spec"].word == "Inference"


def test_a_narrowed_posterior_asks_its_consent_every_run(tmp_path, monkeypatch):
    """A narrowed posterior asks before every inference, in both modes, "Cancel" preselected: Cancel starts nothing and
    writes no bench experiment; "Run inference anyway" hands that run alone Accept(other_observation=True), and the next
    press asks again."""
    from core.artifacts import Accept
    from tests._dialogs import choose
    from tests._fixtures import all_asked, forget_asked, recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch, narrowed=True) as (_screen, page, _cfg, _posterior, bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        page.cell_picker.restore_key("master_spont_tier1.txt")
        for mode in ("recordings", "cell"):
            page.modes.set_value(mode)
            page.read_facts()
            forget_asked()
            seen.clear()
            page.main_pressed()
            assert [box.title for box in all_asked()] == ["Run on another observation?"] and seen == [], mode
            assert mode == "cell" or not bench.exists(), "a cancelled run wrote its bench experiment"
            choose(monkeypatch, words="Run inference anyway")
            page.main_pressed()
            assert _infer_calls(seen)[0][2]["accept"] == Accept(other_observation=True), mode
            choose(monkeypatch)
            forget_asked()
            page.main_pressed()
            assert len(seen) == 1 and [box.title for box in all_asked()] == ["Run on another observation?"], mode


def test_the_drives_fill_from_a_saved_bench_experiment(tmp_path, monkeypatch):
    """A bench experiment saved before, listed from the model's folder of bench experiments, fills the table: a drive a
    condition, of its tones' kinds, frequencies and amplitudes, a blank file row a recording under its drive, and the
    box of every recording's frame interval at the experiment's, in milliseconds."""
    from core import experiments
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, posterior, bench):
        rows = [experiments.BenchRecording("q.npy", 2000, (), 0.001),
                experiments.BenchRecording("a.npy", 2000, (experiments.Tone(31.64, 2e-12),), 0.001),
                experiments.BenchRecording("c.npy", 3000, (experiments.Tone(100.0, 1e-12), experiments.Tone(10.0, 3e-12)),
                                           0.001)]
        experiments.write_bench_experiment(
            experiments.bench_experiment("earlier", trained_for=posterior.experiment, recordings=rows), bench)
        page.read_facts()
        page.bench_picker.restore_key("earlier.json")
        assert page.bench_picker.selected_path() == str(bench / "earlier.json")
        page.fill_button.click()
        assert [group.tone_values() for group in page.groups.drives()] == [((31.64, 2e-12),),
                                                                          ((10.0, 3e-12), (100.0, 1e-12))]
        assert [(entry.drive, entry.path, entry.interval) for entry in page.groups.entries()] == [
            (0, "", 1.0), (1, "", 1.0), (2, "", 1.0)]
        assert page.every.text() == "1"
        assert page.form.rows["drive_phase"].value() == 0.0


@pytest.mark.parametrize("named", ["a folder", "a device", "nothing there"])
def test_a_recording_that_is_not_a_file_is_refused_as_not_found_before_it_is_read(named, tmp_path, monkeypatch):
    """A recording's path that names no file -- a folder, a device of the system (``NUL`` on Windows, ``/dev/null``
    elsewhere), or nothing at all -- is refused as no file being there, under the recording, before the reader is
    asked to open it, so that a device is never read as a trace."""
    import sys
    from core.gui.widgets import recording_groups
    from core.refusals import Refusal
    from core.SBI import set_inference
    path = {"a folder": str(tmp_path), "a device": "NUL" if sys.platform == "win32" else "/dev/null",
            "nothing there": str(tmp_path / "gone.npy")}[named]
    asked = []
    monkeypatch.setattr(set_inference, "_frames_of", lambda *args: asked.append(args))
    for variables in (1, 2):
        with pytest.raises(Refusal) as refused:
            recording_groups.FileFrames().of(path, variables, wait=True)
        assert (refused.value.field, refused.value.message) == ("recording",
                                                                f"'{path}' was not found: no file is there.")
    assert asked == [], "the reader was asked to open what is no file"


def test_a_refusal_under_a_row_follows_its_number_and_goes_with_its_row(tmp_path, monkeypatch):
    """A refusal's sentence under a file row names the row by its number; a row above it taken away renumbers the rows,
    and the sentence names its row by its new number; the row itself taken away takes its sentence with it."""
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        groups = page.groups
        for _ in range(2):
            groups.add_file()
        rows = [row for row, _group in groups.rows()]
        assert len(rows) == 3 and groups.mark(3, "Recording 3 ('c.npy') was not found: no file is there.")
        groups.spontaneous.table.remove(rows[1])
        moved = "Recording 2 ('c.npy') was not found: no file is there."
        assert (groups.marked(), groups.reading(2)) == ([(2, moved)], ("err", f"Error. {moved}"))
        groups.spontaneous.table.remove(rows[2])
        assert groups.marked() == [] and groups._marked == {}, "a gone row's refusal stayed"


def test_fill_sets_the_drives_phase_its_saved_tones_share(tmp_path, monkeypatch):
    """The drive's phase is one for every tone of the table: filled from a saved bench experiment whose tones share a
    phase, the phase box takes it; of one whose tones' phases differ, which the window never writes, it takes the first
    drive's, and a drive at another is left out and said."""
    from core import experiments
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, posterior, bench):
        for name, phases in (("shared", (0.5, 0.5)), ("apart", (0.25, 1.0))):
            rows = [experiments.BenchRecording("q.npy", 2000, (), 0.001),
                    experiments.BenchRecording("a.npy", 2000, (experiments.Tone(31.64, 2e-12, phases[0]),), 0.001),
                    experiments.BenchRecording("c.npy", 3000, (experiments.Tone(100.0, 1e-12, phases[1]),), 0.001)]
            experiments.write_bench_experiment(
                experiments.bench_experiment(name, trained_for=posterior.experiment, recordings=rows), bench)
        page.read_facts()
        page.bench_picker.restore_key("shared.json")
        page.fill_button.click()
        assert page.form.rows["drive_phase"].value() == 0.5
        page.bench_picker.restore_key("apart.json")
        page.fill_button.click()
        assert [group.tone_values() for group in page.groups.drives()] == [((31.64, 2e-12),)]
        assert page.form.rows["drive_phase"].value() == 0.25
        assert page.form.rows["bench"].line.words == (
            "One drive of apart is left out, with its recordings: the drive at 100 Hz is at another phase, and the table has "
            "one for every tone.")


def test_a_saved_bench_experiment_that_cannot_be_read_is_said_under_its_list(tmp_path, monkeypatch):
    """A saved bench experiment that cannot be read is said under the list it was chosen from, in the reader's own
    sentence, with no question asked, and fills nothing: the table's row says nothing. The line goes once another is
    chosen."""
    from core import experiments
    from tests._fixtures import all_asked, forget_asked
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, posterior, bench):
        rows = [experiments.BenchRecording("q.npy", 2000, (), 0.001)]
        experiments.write_bench_experiment(
            experiments.bench_experiment("earlier", trained_for=posterior.experiment, recordings=rows), bench)
        (bench / "torn.json").write_text("{", encoding="utf-8")
        page.read_facts()
        forget_asked()
        page.bench_picker.restore_key("torn.json")
        page.fill_button.click()
        line = page.form.rows["bench"].line
        assert line.kind == "err" and "torn.json" in line.words, (line.kind, line.words)
        assert page.form.rows["recordings"].line.kind != "err"
        assert all_asked() == [] and [entry.path for entry in page.groups.entries()] == [""]
        page.bench_picker.restore_key("earlier.json")
        assert page.form.rows["bench"].line.words == ""


def test_amplitudes_and_frame_intervals_open_blank_and_are_never_written(tmp_path, monkeypatch):
    """A started inference writes what it is remembered by and nothing typed as a number of the observation: the table's
    drives by their frequencies and its files, never an amplitude nor a frame interval; and the window opened again
    from the settings file, as at the next launch, opens every amplitude, every file's frame interval and the box of
    every recording's blank, its files and drives back."""
    from core.gui import remembered, settings as st
    from tests._fixtures import build_window, recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        recording_dispatch(monkeypatch)
        _a_table(page, tmp_path, interval="1")
        page.main_pressed()
        qs = st.settings()
        written = {key: str(qs.value(key)) for key in qs.allKeys() if key.startswith("inference_sets/infer/")}
        assert set(written) == {remembered.SET_INFER_MODE_KEY, remembered.SET_RECORDINGS_KEY}, written
        assert not any("2e-12" in value or "e-12" in value for value in written.values()), written
        assert "interval" not in written[remembered.SET_RECORDINGS_KEY]
        again = build_window().part("inference").infer_panel
        assert [Path(entry.path).name for entry in again.groups.entries()] == ["quiet.npy", "tone.npy"], (
            "the window opened again did not read the settings file")
        assert again.every.text() == ""
        assert [entry.interval for entry in again.groups.entries()] == [None, None]
        assert [group.amplitudes[0].text() for group in again.groups.drives()] == [""]


def test_files_drives_kinds_and_frequencies_come_back_and_amplitudes_do_not(tmp_path, monkeypatch):
    """What the last inference started with comes back as choices at the next launch, never as a run: the mode, each
    drive of its kind with its frequencies, each file under its drive in the order made, their amplitudes blank; a cell's
    file for the model it was chosen for, and the design. Nothing is written as it is typed."""
    from core.gui import remembered, settings as st
    from core.gui.panels.inference.infer_tab import InferPanel
    from tests._fixtures import build_part, recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, _posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        two = page.groups.add_drive(2)
        two.set_tone_values(((10.0, 1e-12), (100.0, 3e-12)))
        two.table.rows()[0].path.set_value(_recording_file(tmp_path, "pair", seed=3))
        page.groups.add_file(None, _recording_file(tmp_path, "quiet_2", seed=4))
        page.every.setText("1")
        qs = st.settings()
        assert [key for key in qs.allKeys() if key.startswith("inference_sets/infer/")] == [], "written as typed"
        page.read_facts()
        page.main_pressed()
        assert len(seen) == 1
        again = build_part(InferPanel, screen=screen)
        assert again.mode() == "recordings" and seen == [seen[0]]
        assert [group.tone_values() for group in again.groups.drives()] == [((31.64, None),),
                                                                           ((10.0, None), (100.0, None))]
        assert [(entry.drive, Path(entry.path).name) for entry in again.groups.entries()] == [
            (0, "quiet.npy"), (1, "tone.npy"), (2, "pair.npy"), (0, "quiet_2.npy")]

        page.modes.set_value("cell")
        page.cell_picker.restore_key("master_spont_tier1.txt")
        page.design_list.setCurrentIndex(page.design_list.findData("spontaneous-pair"))
        page._names.other_name.setText("cell_1")
        page.read_facts()
        page.main_pressed()
        again = build_part(InferPanel, screen=screen)
        again.read_facts()
        assert (again.mode(), again.cell_picker.key(), again.design_list.currentData()) == (
            "cell", "master_spont_tier1.txt", "spontaneous-pair")
        assert str(qs.value(remembered.SET_CELL_MODEL_KEY)) == page._model()


def test_the_result_reads_each_recording_inside_or_outside_and_never_stops(tmp_path, monkeypatch):
    """Once the run is over the page says its result from its records: each parameter's 5 %, median and 95 % with its
    unit, and each recording, by its number and kind, inside what the training saw or outside it, naming the first
    number past the training's range, as a warning that stops nothing, with what an outside reading means; the
    observation it saved; and the next steps, narrowing around that observation and another inference."""
    from types import SimpleNamespace
    from core import experiments
    from core.SBI import set_inference
    from tests._fixtures import recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, _posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        page.main_pressed()
        tone = experiments.Condition("tone_31p64", (experiments.ComponentSpec(
            "sin", "x", {"amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}, 1),))
        observation = SimpleNamespace(kind="observation", id="o1", name="obs_1", digest="ab" * 8,
                                      manifest=SimpleNamespace(body={"mode": "sets"}, created=None, parents={}),
                                      recordings=(SimpleNamespace(condition=None, length=2.0),
                                                  SimpleNamespace(condition=tone, length=2.0)))
        monkeypatch.setattr(set_inference, "load_set_observation", lambda store, cfg, ref: observation)
        results = {"posterior_summary": [{"name": "k_gs", "q05": 0.5, "median": 1.0, "q95": 2.0}],
                   "n_samples": 1000,
                   "recordings": [{"recording": 1, "outside": False, "past_range": []},
                                  {"recording": 2, "outside": True, "past_range": [
                                      {"name": "the spectrum at 31.6 Hz", "set": 0, "value": 9.0, "lo": 0.0,
                                       "hi": 4.0}]}]}
        inference = SimpleNamespace(kind="inference", id="i1", name="", results=results,
                                    manifest=SimpleNamespace(parents={"observation": "o1"}, created=None))
        seen[0][2]["then"](inference)              # the run reads its observation back on its own thread, then hands
        seen[0][2]["on_result"](inference)         # the window its result
        assert screen.session.observation is observation
        page._run_ended(SimpleNamespace(place=("inference", "infer"), outcome="done"))
        table = page.result.table_words()
        assert table.columns[:4] == ("Parameter", "5 %", "Median", "95 %") and table.rows[0][0] == "k_gs"
        said = [(fact.kind, fact.sentence) for fact in page.result.sentences()]
        assert said[0] == ("fine", "Recording 1 (spontaneous, 2 s): inside what the training saw.")
        assert said[1][0] == "warn" and said[1][1].startswith("Recording 2 (driven at 31.64 Hz, 2 s): outside what")
        assert "the spectrum at 31.6 Hz" in said[1][1]
        assert any(kind == "info" and "never" in sentence for kind, sentence in said)
        assert not any(kind == "err" for kind, _sentence in said)
        assert [step.words for step in page.result.next_steps()] == ["Narrow around this observation",
                                                                    "Run another inference"]


def test_a_result_of_several_variables_offers_a_narrowing_too(tmp_path, monkeypatch):
    """The result of an inference with a posterior of several variables offers a round around its observation, as one with
    a posterior of a single variable does, and another inference."""
    from types import SimpleNamespace
    with _inference_on_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, _posterior, _bench):
        screen.session.observation = SimpleNamespace(
            kind="observation", id="o1", name="obs_1", digest="ab" * 8, recordings=(),
            manifest=SimpleNamespace(body={"mode": "sets"}, created=None, parents={}))
        page._say_the_result(SimpleNamespace(kind="inference", id="i1", name="", results={},
                                             manifest=SimpleNamespace(parents={"observation": "o1"}, created=None)),
                             asked="")
        assert [step.words for step in page.result.next_steps()] == ["Narrow around this observation",
                                                                    "Run another inference"]


def test_a_result_of_several_variables_says_which_its_recordings_record(tmp_path, monkeypatch):
    """The same recordings read for x alone and then for x and p give two observations that only their variables tell
    apart: the result says them beside the observation it saved, and so does what the step holds in use. An outside
    reading names the variable its number is of, so that an offset of x is not read for one of p."""
    from types import SimpleNamespace
    with _inference_on_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, _posterior, _bench):
        channels = [{"name": "x"}, {"name": "p"}]
        for recorded, said, of in ((["x"], "x alone", "x"), (["x", "p"], "x and p", "x-p")):
            screen.session.observation = SimpleNamespace(
                kind="observation", id="o1", name="obs_1", digest="ab" * 8,
                recordings=(SimpleNamespace(condition=None, length=2.0),),
                manifest=SimpleNamespace(body={"mode": "sets", "conditioning": {"channels": channels,
                                                                                "variables": recorded}},
                                         created=None, parents={}))
            past = {"name": "offset", "set": None, "value": 9.0, "lo": 0.1, "hi": 0.9, "variable": of}
            page._say_the_result(SimpleNamespace(
                kind="inference", id="i1", name="inf_1",
                results={"recordings": [{"recording": 1, "outside": True, "past_range": [past]}]},
                manifest=SimpleNamespace(parents={"observation": "o1"}, created=None)), asked="")
            sentences = [fact.sentence for fact in page.result.sentences()]
            assert sentences[-1] == f"Saved as the inference inf_1 and the observation obs_1, which records {said}."
            assert f": offset of {of.replace('-', ' and ')} lies at 9, past" in sentences[0], sentences[0]
            assert page.in_use_words() == ("obs_1", f"It records {said}. Saved as a record.")


def test_the_observations_predictive_check_is_offered_and_read_as_informing(tmp_path, monkeypatch):
    """Beneath the result stands the predictive check of the observation: its press runs the set path's predictive
    check of the posterior in use against that observation, on the card, as a check that informs and decides nothing;
    for a posterior narrowed around another observation it asks the consent first, and Cancel runs nothing."""
    from types import SimpleNamespace
    from core.artifacts import Accept
    from core.gui.step_facts import CHECK_OBSERVATION_WORDS
    from core.SBI import set_predictive
    from tests._dialogs import choose
    from tests._fixtures import all_asked, forget_asked, recording_dispatch
    for narrowed in (False, True):
        with _inference_on_sets(tmp_path / str(narrowed), monkeypatch, narrowed=narrowed) as (
                _screen, page, cfg, posterior, _bench):
            seen = recording_dispatch(monkeypatch)
            assert not page.check_button.isVisibleTo(page)
            observation = SimpleNamespace(kind="observation", id="o1", name="obs_1", digest="ab" * 8,
                                          manifest=SimpleNamespace(body={"mode": "sets"}, created=None), recordings=())
            page._result_of = (posterior, observation)
            page.check_button.setVisible(True)
            assert page.check_button.text() == CHECK_OBSERVATION_WORDS
            forget_asked()
            page.check_button.click()
            if narrowed:
                assert [box.title for box in all_asked()] == ["Run on another observation?"] and seen == []
                choose(monkeypatch, words="Run inference anyway")
                page.check_button.click()
                choose(monkeypatch)
            ((fn, args, handed),) = _infer_calls(seen)
            assert fn is set_predictive.predictive_check_sets and args == (cfg, posterior)
            assert handed == {"observation": observation, "device": "cuda",
                              **({"accept": Accept(other_observation=True)} if narrowed else {})}
            spec = seen[0][2]["spec"]
            assert (spec.word, spec.kinds) == ("Check", ("calibration",))
            before = page.result.sentences()
            for flagged, said in ((1, "The predictive check flagged this observation"),
                                  (0, "The predictive check did not flag this observation")):
                seen[0][2]["on_result"](SimpleNamespace(manifest=SimpleNamespace(body={"results": {
                    "flagged": flagged, "passes": not flagged}})))
                page._run_ended(SimpleNamespace(place=("inference", "infer"), outcome="done"))
                (fact,) = page.result.sentences()[len(before):]
                assert fact.kind == "info" and fact.sentence.startswith(said), fact
                assert fact.sentence.endswith("It informs, and decides nothing.")
                page.result.set_sentences(before)


# ── the variables the recordings record ──
@contextlib.contextmanager
def _inference_on_two_variables(tmp_path, monkeypatch, *, mode: str = "recordings"):
    """The Inference step as ``_inference_on_sets`` holds it, with a posterior of the development experiment of two
    variables in use, a real one, its networks fresh: the position x, which its training kept in every design, and the
    open probability p, kept in half of them: (screen, page, cfg, posterior, the bench folder)."""
    from core import config
    from core.artifacts import default_store
    from tests._fixtures import TYPED_MODEL, training_of_the_typed_model, two_variable_set_posterior
    bench = tmp_path / "bench"
    monkeypatch.setattr(config, "bench_experiments_folder", lambda model: bench / str(model).lower())
    with training_of_the_typed_model(tmp_path, monkeypatch, experiment="development-two") as (
            screen, _training, cfg, prior):
        posterior, _experiment = two_variable_set_posterior(default_store(), cfg, prior)
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.infer_panel
        page.modes.set_value(mode)
        page.read_facts()
        yield screen, page, cfg, posterior, bench / TYPED_MODEL.lower()


def _two_column_file(folder, name: str, frames: int = 2000, seed: int = 0) -> str:
    """A recording of x and p, ``frames`` frames written as ``name``.npy in ``folder``, a column a variable: a level of
    3 nm and white noise, then a probability about a half."""
    import numpy as np
    path = folder / f"{name}.npy"
    noise = np.random.default_rng(seed)
    np.save(path, np.column_stack([3.0 + noise.normal(0.0, 0.5, frames), 0.5 + noise.normal(0.0, 0.05, frames)]))
    return str(path)


def _two_column_table(page, folder, name: str = "both") -> None:
    """The table of one spontaneous recording of x and p, 2 s at 1 ms, whatever table was put back, its observation
    named obs_1, read."""
    page.groups.restore(None)
    page.groups.spontaneous.table.rows()[0].path.set_value(_two_column_file(folder, name, seed=1))
    page.every.setText("1")
    page._names.other_name.setText("obs_1")
    page.read_facts()
    _frames_come(page)


def _lines(page, number: int) -> list:
    """What stands under the file row ``number``, a line each, as its marker and its words."""
    from core.gui.widgets.message_row import MessageRow
    held = page.groups.row_of(number).parentWidget()
    return [(one.kind, one.sentence.plain_text()) for one in held.findChildren(MessageRow) if not one.isHidden()]


def _read_as(sentence: str) -> tuple:
    """The line that says what a file's columns are read as, as ``_lines`` reads it."""
    return "info", f"Information. {sentence}"


def _read_as_x_perhaps_p(columns: int) -> tuple:
    """The line of a .csv of ``columns`` columns read for x alone with a posterior of x and p, as ``_lines`` reads it:
    the file may hold p where x is read."""
    return "warn", (f"Attention. Holds {columns} columns: the last is read as x. The file may hold p there: to read x "
                    f"alone, give one whose last column is x.")


def _a_csv(folder, name: str, *columns) -> str:
    """A recording's file written as ``name``.csv in ``folder``, a column each of ``columns``."""
    import numpy as np
    path = folder / f"{name}.csv"
    np.savetxt(path, np.column_stack(columns), delimiter=",")
    return str(path)


def _a_posterior_of_x_and_one_of_x_and_q(posterior) -> tuple:
    """Two posteriors as the session holds one, made from ``posterior``, the one of x and p: one of x alone, and one of
    x and q, q kept in half the designs."""
    from types import SimpleNamespace
    from dataclasses import replace
    x, p = posterior.experiment.channels
    family = replace(posterior.family, keep={"x": 1.0, "q": 0.5})
    single = SimpleNamespace(kind="posterior", id="one", name="one", manifest=posterior.manifest, region=None,
                             experiment=experiment_trained_for())
    others = SimpleNamespace(kind="posterior", id="others", name="others", manifest=posterior.manifest, region=None,
                             experiment=replace(posterior.experiment, channels=(x, replace(p, name="q")),
                                                family=family), family=family)
    return single, others


def _ticks(page) -> dict:
    """The boxes of the row of variables, each by its words with whether it is ticked, in their order."""
    return {box.text(): box.isChecked() for box in page.variables.boxes.values()}


def _tick(page, name: str, on: bool) -> None:
    """The box of the variable ``name`` put on or off, then the page's reading, which the edit asks for, made."""
    page.variables.boxes[name].setChecked(on)
    page.read_facts()
    _frames_come(page)


def test_the_row_of_variables_is_shown_for_several_variables_only(tmp_path, monkeypatch):
    """Step 5 asks which variables the recordings record only with a posterior of several in use: with one of a single
    variable the row stands off the page and both runs are dispatched as they always were, handed no variables. With a
    posterior of x and p the row names both, ticked, in the experiment's order, with a sentence that says what each file
    holds, and each run, an inference on recordings and one on a simulated cell, is handed the variables ticked."""
    from core.SBI import set_inference
    from core.gui import fields as gui_fields
    from tests._fixtures import recording_dispatch
    (tmp_path / "one").mkdir()
    (tmp_path / "several").mkdir()
    with _inference_on_sets(tmp_path / "one", monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        row = page.form.rows["variables"]
        assert not row.is_shown() and row.label_text() == gui_fields.VARIABLES_WORDS == "Variables recorded"
        _a_table(page, tmp_path / "one")
        page.main_pressed()
        page.modes.set_value("cell")
        assert not row.is_shown()
        page.cell_picker.restore_key("master_weak.txt")
        page.read_facts()
        page.main_pressed()
        calls = _infer_calls(seen)
        assert [fn for fn, _args, _handed in calls] == [set_inference.infer_sets, set_inference.infer_cell_sets]
        assert not any("variables" in handed for _fn, _args, handed in calls), calls
    with _inference_on_two_variables(tmp_path / "several", monkeypatch) as (_screen, page, _cfg, posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        row = page.form.rows["variables"]
        assert row.is_shown() and _ticks(page) == {"x": True, "p": True}
        assert "x, p" in page.variables_said.plain_text(), page.variables_said.plain_text()
        _two_column_table(page, tmp_path / "several")
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.main_pressed()
        (_fn, args, handed), = _infer_calls(seen)
        assert handed["variables"] == ("x", "p") and args[2].channels == posterior.experiment.channels
        page.groups.row_of(1).path.set_value(_recording_file(tmp_path / "several", "x_alone", seed=2))
        page._names.other_name.setText("obs_2")
        _tick(page, "p", False)
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        assert "p" not in page.variables_said.plain_text().replace("variable", ""), page.variables_said.plain_text()
        page.main_pressed()
        _fn, args, handed = _infer_calls(seen)[-1]
        assert handed["variables"] == ("x",)
        assert [channel.name for channel in args[2].channels] == ["x", "p"], "the bench experiment lost a variable"
        page.modes.set_value("cell")
        assert row.is_shown() and _ticks(page) == {"x": True, "p": False}
        page.cell_picker.restore_key("master_weak.txt")
        page._names.other_name.setText("cell_1")
        for on, recorded in ((False, ("x",)), (True, ("x", "p"))):
            _tick(page, "p", on)
            assert page.foot.main_button.isEnabled(), page.foot.reason.text()
            page.main_pressed()
            fn, _args, handed = _infer_calls(seen)[-1]
            assert fn is set_inference.infer_cell_sets and handed["variables"] == recorded, handed
        # what the run's history keeps of it: the variables ticked, as a list of their names, beside the usual ones
        kept = {one["name"]: one for one in page.settings_entry()["rows"]}["variables"]
        assert (kept["label"], kept["value"], kept["usual"]) == ("Variables recorded", ["x", "p"], ["x", "p"]), kept


def test_a_file_of_two_columns_enters_the_table_for_two_variables(tmp_path, monkeypatch):
    """A recording of x and p, a .npy of frames by variables, enters the table with its frames counted while both are
    ticked. With p's tick taken off the file holds a column too many: the files are read again at the new count, the
    refusal of its columns stands under its row and stops the start, and a press starts nothing and writes nothing;
    the tick put back lifts it at once, before any reading, whether the reading found it or a press was told it, for
    it was said of other variables. A .npy of three columns, and a file of one, are refused on their rows while both are
    ticked. Three columns of a .csv, times, x and p, are read either way, as its last columns: with p's tick off it is
    the last, p's own, that is read as x, and the row warns of it."""
    import numpy as np
    from core.gui.step_facts import TABLE_REFUSED_BLOCKS
    from core.refusals import Refusal
    from tests._fixtures import all_asked, forget_asked, recording_dispatch
    with _inference_on_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, bench):
        seen = recording_dispatch(monkeypatch)
        _two_column_table(page, tmp_path)
        assert page.groups.reading(1) == ("", "") and [row.frames for row in page.groups.value(variables=2)] == [2000]
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.stale = False
        page.variables.boxes["p"].setChecked(False)
        assert page.stale, "a tick asked for no reading of the files"
        _tick(page, "p", False)
        kind, sentence = page.groups.reading(1)
        assert kind == "err" and "Recording 1 ('" in sentence and "holds 2 columns" in sentence, sentence
        assert any(fact.blocks == TABLE_REFUSED_BLOCKS for fact in page.facts_from_form())
        assert not page.foot.main_button.isEnabled()
        with pytest.raises(Refusal) as refused:
            page.groups.value(variables=1)
        assert refused.value.field == "recording_columns"
        page.variables.boxes["p"].setChecked(True)
        assert page.groups.reading(1) == ("", ""), "the refusal of the variables ticked before still stands"
        _tick(page, "p", False)
        assert page.groups.reading(1) == ("err", sentence)
        forget_asked()
        page._main_clicked()
        page.main_pressed()
        assert seen == [] and not bench.exists(), "a file of the wrong columns was dispatched or its drives written"
        assert [box.title for box in all_asked()] == ["Check your inputs"]
        ((number, marked),) = page.groups.marked()
        assert number == 1 and sentence.endswith(marked) and page.form.rows["recordings"].line.kind != "err"
        page.variables.boxes["p"].setChecked(True)
        assert page.groups.marked() == [] and page.groups.reading(1) == ("", ""), page.groups.reading(1)
        _tick(page, "p", True)
        assert page.groups.reading(1) == ("", "") and page.foot.main_button.isEnabled(), page.foot.reason.text()
        timed = np.column_stack([np.arange(2000) * 1e-3, np.load(tmp_path / "both.npy")])
        np.save(tmp_path / "timed.npy", timed)
        for path, held in ((str(tmp_path / "timed.npy"), "3 columns,"),
                           (_recording_file(tmp_path, "x_alone", seed=2), "1 column,")):
            page.groups.row_of(1).path.set_value(path)
            page.read_facts()
            _frames_come(page)
            kind, sentence = page.groups.reading(1)
            assert kind == "err" and f"holds {held}" in sentence, sentence
            assert not page.foot.main_button.isEnabled()
        table = tmp_path / "table.csv"
        np.savetxt(table, timed, delimiter=",")
        page.groups.row_of(1).path.set_value(str(table))
        for on, said in ((True, _read_as("Holds 3 columns: the last 2 are read as x and p, in that order.")),
                         (False, _read_as_x_perhaps_p(3))):
            _tick(page, "p", on)
            assert page.groups.reading(1) == ("", "") and page.foot.main_button.isEnabled(), page.foot.reason.text()
            assert _lines(page, 1) == [said], _lines(page, 1)


def test_a_csv_says_under_its_row_what_its_columns_are_read_as(tmp_path, monkeypatch):
    """A .csv is read by its last columns, whatever stands before them, so nothing refuses one whose columns are others
    than the variables ticked: every .csv of more than one column says under its own row how many it holds and which are
    read as which variable, and stops nothing. Of a file of the times and x, with x and p ticked as the row opens, it
    says the two are read as x and p, as information; and of one with a column for each, of x and p or of the times, x
    and p, with p's tick off, that the last is read as x, as a warning that the file may hold p there: two columns may
    be the times and x, or x and p, and nothing in the file tells which. A .npy and a file of one column say nothing,
    nor does a file that is refused, whose refusal stands alone, nor any while the variables ticked cannot be used."""
    import numpy as np
    with _inference_on_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        _two_column_table(page, tmp_path)
        x, p = np.load(tmp_path / "both.npy").T
        times = np.arange(2000) * 1e-3
        files = {"both.npy": str(tmp_path / "both.npy"), "x.npy": _recording_file(tmp_path, "x", seed=2),
                 "x.csv": _a_csv(tmp_path, "x", x), "times and x": _a_csv(tmp_path, "times_x", times, x),
                 "x and p": _a_csv(tmp_path, "x_p", x, p), "times, x and p": _a_csv(tmp_path, "times_x_p", times, x, p)}
        for ticked, read in (
                (True, {"both.npy": "", "times and x": "Holds 2 columns: they are read as x and p, in that order.",
                        "x and p": "Holds 2 columns: they are read as x and p, in that order.",
                        "times, x and p": "Holds 3 columns: the last 2 are read as x and p, in that order."}),
                (False, {"x.npy": "", "x.csv": "", "times and x": 2, "x and p": 2, "times, x and p": 3})):
            page.variables.boxes["p"].setChecked(ticked)
            for name, said in read.items():
                page.groups.row_of(1).path.set_value(files[name])
                page.read_facts()
                _frames_come(page)
                line = _read_as(said) if isinstance(said, str) else _read_as_x_perhaps_p(said)
                assert _lines(page, 1) == ([line] if said else []), (ticked, name, _lines(page, 1))
                assert page.foot.main_button.isEnabled() and page.groups.reading(1) == ("", ""), (ticked, name)
                facts = page.facts_from_form()
                assert not any(fact.blocks or "Holds" in fact.sentence for fact in facts), (ticked, name)
        _tick(page, "p", True)
        page.groups.row_of(1).path.set_value(files["x.csv"])
        page.read_facts()
        _frames_come(page)
        ((kind, sentence),) = _lines(page, 1)
        assert kind == "err" and "holds 1 column," in sentence, sentence
        page.groups.row_of(1).path.set_value(files["times, x and p"])
        _tick(page, "p", False)
        assert _lines(page, 1) == [_read_as_x_perhaps_p(3)]
        # from x alone to p alone, which the training never drew, before the file is read for both; then none at all
        page.variables.boxes["p"].setChecked(True)
        for off in ("x", "p"):
            _tick(page, off, False)
            assert _lines(page, 1) == [], (off, _lines(page, 1))


def test_a_posterior_of_one_variable_says_which_column_of_a_csv_it_reads(tmp_path, monkeypatch):
    """With a posterior of one variable a .csv of several columns is read by its last, and its row says so; everything
    else of the run stays as it is: its frames, the files it is handed and no variables. A refusal of the row stands
    beside the line, each whole, whether the reading found it or a run told it; and a file taken out of its row takes the
    line with it."""
    import numpy as np
    from core.refusals import Refusal
    from core.SBI import set_inference
    from tests._fixtures import recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        _a_table(page, tmp_path)
        assert _lines(page, 1) == _lines(page, 2) == []
        x, times = np.load(tmp_path / "quiet.npy"), np.arange(2000) * 1e-3
        timed = _a_csv(tmp_path, "timed", times, x)

        def read() -> None:
            page.read_facts()
            _frames_come(page)

        page.groups.row_of(1).path.set_value(timed)
        read()
        said = _read_as("Holds 2 columns: the last is read as x.")
        assert _lines(page, 1) == [said] and _lines(page, 2) == []
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        assert [row.frames for row in page.groups.value()] == [2000, 2000]
        page.main_pressed()
        ((fn, args, handed),) = _infer_calls(seen)
        assert fn is set_inference.infer_sets and "variables" not in handed
        assert [one.path for one in args[3]] == [timed, str(tmp_path / "tone.npy")]
        page.groups.row_of(1).interval.setText("2")
        read()
        first, (kind, sentence) = _lines(page, 1)
        assert first == said and kind == "err" and sentence.startswith("Error. Recording 1"), sentence
        assert not page.foot.main_button.isEnabled()
        page.groups.row_of(1).interval.setText("1")
        read()
        assert _lines(page, 1) == [said] and page.foot.main_button.isEnabled()
        page._refusal(Refusal(f"Recording 1 ('{timed}') holds frames that are not finite numbers.", field="recording"))
        assert [kind for kind, _sentence in _lines(page, 1)] == ["info", "err"] and _lines(page, 1)[0] == said
        page.groups.row_of(1).path.set_value("")
        assert [kind for kind, _sentence in _lines(page, 1)] == ["err"], _lines(page, 1)


def test_what_a_csv_is_read_as_follows_the_ticks_and_the_posterior(tmp_path, monkeypatch):
    """What a file's columns are read as comes from the reading its frames come from, and is said of the variables
    ticked and of the posterior in use as they stand: a tick put on or off, another posterior in use and none change it,
    and a posterior of x alone, which has no other variable the file may hold, is warned of nothing. While a file is
    read nothing is said of it; and a reading begun for the variables ticked before, which ends after the tick has
    changed, leaves no word under the row, then or at any drawing after it, until the file's reading for the variables
    ticked now has come."""
    import os
    import threading
    import numpy as np
    from tests._runs import turn_until
    app = qt_app()
    both = _read_as("Holds 3 columns: the last 2 are read as x and p, in that order.")
    alone, plain = _read_as_x_perhaps_p(3), _read_as("Holds 3 columns: the last is read as x.")
    with _inference_on_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, _bench):
        _two_column_table(page, tmp_path)
        times = np.arange(2000) * 1e-3
        columns = (times, *np.load(tmp_path / "both.npy").T)
        page.groups.row_of(1).path.set_value(_a_csv(tmp_path, "timed", *columns))
        page.read_facts()
        _frames_come(page)
        assert _lines(page, 1) == [both]
        for on, said in ((False, alone), (True, both)):
            _tick(page, "p", on)
            assert _lines(page, 1) == [said], (on, _lines(page, 1))
        single, others = _a_posterior_of_x_and_one_of_x_and_q(posterior)
        for held, said in ((single, [plain]), (others, [_read_as("Holds 3 columns: the last 2 are read as x and q, in "
                                                                "that order.")]), (None, []), (posterior, [both])):
            screen.session.posterior = held
            screen.refresh_gates()
            page.read_facts()
            _frames_come(page)
            assert _lines(page, 1) == said, (getattr(held, "name", None), _lines(page, 1))

        gate, drawn = threading.Event(), []
        read = _reads_of(monkeypatch, tmp_path, held_back=gate, counts=True)
        draw = page.redraw
        monkeypatch.setattr(page, "redraw", lambda: (draw(), drawn.append((page.variables.value_or_none(),
                                                                          _lines(page, 1)))))
        for first, then, said in ((True, False, alone), (False, True, both)):
            name = f"late_{first}"
            gate.clear()
            read.clear()
            page.variables.boxes["p"].setChecked(first)
            page.groups.row_of(1).path.set_value(_a_csv(tmp_path, name, *columns))
            page.read_timer.stop()
            page.read_facts()
            turn_until(app, lambda: read, 10.0)
            assert _lines(page, 1) == []              # its reading, for the variables ticked first, is under way
            page.variables.boxes["p"].setChecked(then)
            page.read_timer.stop()
            drawn.clear()
            gate.set()
            page.groups.wait_until_read()             # it ends, the page's timers not turned
            gate.clear()
            page.redraw()
            assert _lines(page, 1) == [], "the reading made for the variables ticked before left its words"
            page.read_facts()
            turn_until(app, lambda: len(read) == 2, 10.0)
            page.redraw()
            assert _lines(page, 1) == [], "words were said of a file still being read"
            gate.set()
            _frames_come(page)
            assert read == [(f"{name}.csv", 2 if first else 1), (f"{name}.csv", 2 if then else 1)], read
            assert _lines(page, 1) == [said]
            ticked = ["x", "p"] if then else ["x"]
            assert all(list(names) == ticked and lines in ([], [said]) for names, lines in drawn), drawn

        # the file written again with a column more: what was read of it before is not said while it is read again
        gate.clear()
        read.clear()
        path = Path(_a_csv(tmp_path, name, times, *columns))
        stamp = path.stat()
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
        page.read_facts()
        turn_until(app, lambda: read, 10.0)
        page.redraw()
        assert _lines(page, 1) == [], "what the file held before it was written again was said of it"
        gate.set()
        _frames_come(page)
        assert _lines(page, 1) == [_read_as("Holds 4 columns: the last 2 are read as x and p, in that order.")]


def test_a_tick_changed_while_a_file_is_read_leaves_no_answer_of_the_old_count(tmp_path, monkeypatch):
    """A file's columns are read for the variables ticked as its reading began. A tick changed while the file is being
    read makes that answer another question's: it is never drawn and never handed on, whichever way it went, the file
    is read again once the first reading has ended, and the table says what the new count finds. A press that waits for
    the file waits for the new count's reading."""
    import threading
    from core.gui.widgets.recording_groups import FileFrames, FramesPending
    from core.refusals import Refusal
    from tests._runs import turn_until
    app = qt_app()
    with _inference_on_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        gate, drawn = threading.Event(), []
        read = _reads_of(monkeypatch, tmp_path, held_back=gate, counts=True)
        draw = page.redraw
        monkeypatch.setattr(page, "redraw", lambda: (draw(), drawn.append((page.variables.value_or_none(),
                                                                          page._table and page._table[1]))))
        page.every.setText("1")
        page._names.other_name.setText("obs_1")
        for at, (first, then) in enumerate(((True, False), (False, True))):
            gate.clear()
            read.clear()
            page.variables.boxes["p"].setChecked(first)
            page.groups.row_of(1).path.set_value(_two_column_file(tmp_path, f"both_{at}", seed=at))
            page.read_timer.stop()
            page.read_facts()
            turn_until(app, lambda: read, 10.0)
            drawn.clear()
            page.variables.boxes["p"].setChecked(then)
            page.read_timer.stop()
            page.read_facts()                         # the edit's own reading, the first one still under way
            assert page._table is None and len(read) == 1, read
            gate.set()
            _frames_come(page)
            assert read == [(f"both_{at}.npy", 2 if first else 1), (f"both_{at}.npy", 2 if then else 1)], read
            assert page.groups.reading(1)[0] == ("" if then else "err"), page.groups.reading(1)
            assert page.foot.main_button.isEnabled() is then, page.foot.reason.text()
            # every drawing since the change: nothing built yet, or the answer of the new count
            refused = [said for ticked, said in drawn if said]
            assert all(len(ticked) == (2 if then else 1) for ticked, _said in drawn) and bool(refused) is not then, drawn

        gate.clear()
        read.clear()
        frames, path = FileFrames(), _two_column_file(tmp_path, "waited", seed=9)
        with pytest.raises(FramesPending):
            frames.of(path, 2)
        turn_until(app, lambda: read, 10.0)
        with pytest.raises(FramesPending):
            frames.of(path, 1)
        threading.Timer(0.2, gate.set).start()
        with pytest.raises(Refusal) as refused:
            frames.of(path, 1, wait=True)
        assert refused.value.field == "recording_columns" and read == [("waited.npy", 2), ("waited.npy", 1)], read
        assert frames.of(path, 2, wait=True) == 2000 and len(read) == 3, read


def test_a_subset_never_drawn_is_refused_under_the_row_of_variables(tmp_path, monkeypatch):
    """The training kept x in every design, so an inference on p alone is refused in the engine's own words under the
    row of variables, naming x, for recordings and for a simulated cell: the start is stopped as soon as the tick goes,
    and a press all the same tells it in the shared question, starts nothing and writes nothing. With every tick taken
    off the row asks for one. A tick put back lifts it."""
    from core.SBI import set_inference
    from core.gui.step_facts import NO_VARIABLE_TEXT, VARIABLES_BLOCKS
    from core.refusals import Refusal
    from tests._fixtures import all_asked, forget_asked, recording_dispatch
    with _inference_on_two_variables(tmp_path, monkeypatch) as (_screen, page, _cfg, posterior, bench):
        seen = recording_dispatch(monkeypatch)
        _two_column_table(page, tmp_path)
        page.cell_picker.restore_key("master_weak.txt")
        with pytest.raises(Refusal) as drawn:
            set_inference.refuse_subset(posterior, posterior.experiment, ["p"])
        assert drawn.value.field == "variables_drawn" and "'x'" in str(drawn.value)
        row = page.form.rows["variables"]
        for mode in ("recordings", "cell"):
            page.modes.set_value(mode)
            for off, said in ((("x",), str(drawn.value)), (("x", "p"), NO_VARIABLE_TEXT)):
                for name in off:
                    _tick(page, name, False)
                assert (row.line.kind, row.line.words) == ("err", said), (mode, row.line.words)
                assert [(fact.kind, fact.blocks) for fact in page.facts_from_form() if fact.sentence == said] == [
                    ("err", VARIABLES_BLOCKS)], (mode, said)
                page._main_clicked()
                assert not page.foot.main_button.isEnabled() and seen == []
                forget_asked()
                page.main_pressed()
                assert seen == [] and not bench.exists(), (mode, off)
                assert [box.title for box in all_asked()] == ["Check your inputs"], mode
                assert (row.line.kind, row.line.words) == ("err", said), (mode, row.line.words)
                foot = [one.sentence.plain_text() for one in page.foot.facts.rows()]
                assert len([words for words in foot if words.endswith(said)]) == 1, (mode, foot)
                for name in off:
                    _tick(page, name, True)
                assert row.line.words == "" and page.foot.main_button.isEnabled(), (mode, page.foot.reason.text())


@pytest.mark.parametrize("variables, held, given", [(("x",), "x alone", "x and p"), (("x", "p"), "x and p", "x alone")],
                         ids=["around x alone", "around x and p"])
def test_a_narrowed_posterior_of_several_variables_asks_for_its_rounds_variables(tmp_path, monkeypatch, variables, held,
                                                                                 given):
    """With a posterior of x and p narrowed around an observation of x alone in use, or around one of both, step 5's row
    opens on its round's variables, its usual ones, and any others ticked are refused before the press, in both modes, on
    the row and beside the button, in the engine's one sentence, naming the variables of both: the button is greyed and
    a press starts nothing. The round's own ticked, the row says nothing more, and each run is handed them. What was
    ticked for the posterior it was narrowed from stands as it was left once that one is back in use, and is what the
    row is remembered by."""
    from core.artifacts import default_store
    from core.gui.step_facts import VARIABLES_BLOCKS
    from core.SBI import set_inference
    from tests._dialogs import choose
    from tests._fixtures import narrowed_two_variable_posterior, recording_dispatch
    with _inference_on_two_variables(tmp_path, monkeypatch) as (screen, page, cfg, posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        left = ("p",) if len(variables) == 1 else ("x",)          # another choice than either round's
        for name in ("x", "p"):
            _tick(page, name, name in left)
        narrowed, _parent = narrowed_two_variable_posterior(default_store(), cfg, screen.session.inf_prior,
                                                            variables=variables)
        screen.session.posterior = narrowed
        screen.refresh_gates()
        page.read_facts()
        row = page.form.rows["variables"]
        assert row.is_shown() and row.usual() == variables
        assert _ticks(page) == {"x": True, "p": len(variables) == 2} and row.line.words == "", row.line.words
        page.cell_picker.restore_key("master_weak.txt")
        page._names.other_name.setText("cell_1")
        for mode in ("recordings", "cell"):
            page.modes.set_value(mode)
            _tick(page, "p", len(variables) == 1)
            kind, said = row.line.kind, row.line.words
            assert kind == "err" and f"records {held}" in said and f"record {given}" in said, (mode, said)
            assert [(fact.kind, fact.blocks) for fact in page.facts_from_form() if fact.sentence == said] == [
                ("err", VARIABLES_BLOCKS)], (mode, said)
            assert not page.foot.main_button.isEnabled()
            page._main_clicked()
            page.main_pressed()
            assert seen == [], mode
            _tick(page, "p", len(variables) == 2)
            assert row.line.words == "", (mode, row.line.words)
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        choose(monkeypatch, words="Run inference anyway")
        page.main_pressed()
        (fn, args, handed), = _infer_calls(seen)
        assert fn is set_inference.infer_cell_sets and args[1] is narrowed and handed["variables"] == variables
        assert page.variables.remembered() == {"of": ["x", "p"], "recorded": list(left)}
        screen.session.posterior = posterior
        screen.refresh_gates()
        page.read_facts()
        assert _ticks(page) == {name: name in left for name in ("x", "p")} and row.usual() == ("x", "p")


def test_the_choice_of_variables_outlives_a_look_at_another_posterior(tmp_path, monkeypatch):
    """The row follows the posterior in use. One of a single variable takes it off the page, and its run is handed no
    variables and reads each file as one column; one of other variables shows its own, every one ticked; and the first
    posterior back in use finds its variables as they were ticked, for its choice was never undone. The boxes stand in
    the Tab key's order after "Run on", whichever posterior made them."""
    from tests._fixtures import recording_dispatch
    with _inference_on_two_variables(tmp_path, monkeypatch) as (screen, page, _cfg, posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        row = page.form.rows["variables"]
        _tick(page, "p", False)
        single, others = _a_posterior_of_x_and_one_of_x_and_q(posterior)

        def in_use(held):
            screen.session.posterior = held
            screen.refresh_gates()
            page.read_facts()
            _frames_come(page)

        in_use(single)
        assert not row.is_shown()
        page.groups.spontaneous.table.rows()[0].path.set_value(_recording_file(tmp_path, "quiet", seed=1))
        page.every.setText("1")
        page._names.other_name.setText("obs_1")
        page.read_facts()
        _frames_come(page)
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.main_pressed()
        assert "variables" not in _infer_calls(seen)[-1][2] and "variables" not in {
            one["name"] for one in page.settings_entry()["rows"]}
        in_use(others)
        assert row.is_shown() and _ticks(page) == {"x": True, "q": True}
        assert page.groups.reading(1)[0] == "err" and "1 column," in page.groups.reading(1)[1], page.groups.reading(1)
        in_use(posterior)
        assert _ticks(page) == {"x": True, "p": False} and page.groups.reading(1) == ("", "")
        # what a press was told of a file for one posterior is not said of it for another that reads it otherwise
        _tick(page, "p", True)
        in_use(single)
        page.groups.row_of(1).path.set_value(_two_column_file(tmp_path, "both", seed=1))
        page.main_pressed()
        assert [number for number, _said in page.groups.marked()] == [1]
        in_use(posterior)
        assert _ticks(page) == {"x": True, "p": True} and page.groups.reading(1) == ("", "")
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        assert row.stops() == list(page.variables.boxes.values())
        page.order_the_keys()
        chain, at = [], page.modes.stops()[0]
        while at is not page.every and len(chain) < 400:
            chain.append(at)
            at = at.nextInFocusChain()
        assert at is page.every and [box for box in chain if box in page.variables.boxes.values()] == row.stops()


def test_the_variables_recorded_are_remembered_with_the_recordings(tmp_path, monkeypatch):
    """The variables ticked are remembered once an inference has started with them, on recordings or on a simulated cell,
    never as a tick is made, with the variables they were ticked among; at the next launch they are ticked so for a
    posterior of the same variables, and one of other variables finds every one of its own ticked. A run of a posterior
    of one variable writes none, and a text no run wrote is passed over."""
    import json
    from dataclasses import replace
    from types import SimpleNamespace
    from core.gui import remembered, settings as st
    from core.gui.panels.inference.infer_tab import InferPanel
    from tests._fixtures import build_part, recording_dispatch
    key = remembered.SET_VARIABLES_KEY
    assert key == "inference_sets/infer/variables"
    (tmp_path / "one").mkdir()
    (tmp_path / "several").mkdir()
    with _inference_on_sets(tmp_path / "one", monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        recording_dispatch(monkeypatch)
        _a_table(page, tmp_path / "one")
        page.main_pressed()
        qs = st.settings()
        assert qs.contains(remembered.SET_RECORDINGS_KEY) and not qs.contains(key)
    with _inference_on_two_variables(tmp_path / "several", monkeypatch) as (screen, page, _cfg, posterior, _bench):
        seen = recording_dispatch(monkeypatch)
        _two_column_table(page, tmp_path / "several")
        page.groups.row_of(1).path.set_value(_recording_file(tmp_path / "several", "x_alone", seed=2))
        _tick(page, "p", False)
        assert not st.settings().contains(key), "a tick was written as it was made"
        page.main_pressed()
        assert len(seen) == 1 and json.loads(str(st.settings().value(key))) == {"of": ["x", "p"], "recorded": ["x"]}
        again = build_part(InferPanel, screen=screen)
        assert _ticks(again) == {"x": True, "p": False} and again.form.rows["variables"].is_shown()
        x, p = posterior.experiment.channels
        family = replace(posterior.family, keep={"x": 1.0, "q": 0.5})
        screen.session.posterior = SimpleNamespace(
            kind="posterior", id="others", name="others", manifest=posterior.manifest, region=None, family=family,
            experiment=replace(posterior.experiment, channels=(x, replace(p, name="q")), family=family))
        others = build_part(InferPanel, screen=screen)
        assert _ticks(others) == {"x": True, "q": True}
        screen.session.posterior = posterior
        others.refresh_local_gates()
        assert _ticks(others) == {"x": True, "p": False}
        # a simulated cell's run writes them too
        page.modes.set_value("cell")
        page.cell_picker.restore_key("master_weak.txt")
        _tick(page, "p", True)
        page.main_pressed()
        assert len(seen) == 2 and json.loads(str(st.settings().value(key))) == {"of": ["x", "p"],
                                                                                "recorded": ["x", "p"]}
        for torn in ("not a text of ours", "[]", '{"of": ["x", "p"]}', '{"of": "xp", "recorded": "x"}',
                     '{"of": ["x", "p"], "recorded": []}', '{"of": ["x", "p"], "recorded": ["q"]}',
                     '{"of": ["x", "p"], "recorded": ["x", "x"]}', '{"of": [["x"], "p"], "recorded": [["x"]]}'):
            written = st.settings()
            written.setValue(key, torn)
            written.sync()
            assert _ticks(build_part(InferPanel, screen=screen)) == {"x": True, "p": True}, torn


# ── step 6, the narrowing round on sets of recordings ──
@contextlib.contextmanager
def _round_on_sets(tmp_path, monkeypatch, *, members: int = 0, narrowed: bool = False):
    """The Narrowing round step of the inference screen on its own store: the typed model's draft and configuration
    held, a prior made for it on its own kernel, and a set posterior trained from it for the development experiment held
    as a load holds one, the average tier1_avg of ``members`` trainings when ``members`` says so, else dev_long alone (narrowed
    around the observation of digest 0123456789abcdef with ``narrowed``); in the store two observations on sets of
    recordings, cell_a of that digest and cell_b of another, each two recordings of 2 s, and one of today's design,
    todays_cell; then read: (screen, page, cfg, prior, posterior, the observations' ids by their names)."""
    from types import SimpleNamespace
    from core.artifacts import default_store
    from tests._fixtures import (averaged_record, set_posterior_record, training_of_the_typed_model,
                                 write_observation, write_set_observation)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, _training, cfg, prior):
        store = default_store()
        cells = {"cell_a": write_set_observation(store, cfg, name="cell_a"),
                 "cell_b": write_set_observation(store, cfg, name="cell_b", digest="fedcba9876543210"),
                 "todays_cell": write_observation(store, None, name="todays_cell", mode="spontaneous")}
        shape, region = {}, None
        if narrowed:
            from tests._fixtures import set_region_dict
            shape = {"amortized": False, "region": set_region_dict(level=0.9)}
            region = SimpleNamespace(observation_digest="0123456789abcdef")
        refs = [set_posterior_record(store, cfg, prior=prior.id, name=f"tier1_avg_{at}").id
                for at in range(1, members + 1)]
        if members:
            name = "tier1_avg"
            ident = averaged_record(store, cfg, prior=prior.id, members=refs, name=name,
                                    region=shape.get("region")).id
        else:
            name = "dev_long"
            ident = set_posterior_record(store, cfg, prior=prior.id, name=name, **shape).id
        posterior = SimpleNamespace(kind="posterior", id=ident, name=name, manifest=store.get("posterior", ident),
                                    experiment=experiment_trained_for(),
                                    members=tuple(SimpleNamespace(id=ref) for ref in refs), region=region)
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.tsnpe_panel
        page.read_facts()
        yield screen, page, cfg, prior, posterior, cells


def _round_calls(seen) -> list:
    """Each run asked for, as its stage, its arguments and the keywords the page hands it."""
    return [(fn, args, {key: value for key, value in kwargs.items()
                        if key not in ("spec", "host", "on_result", "provide_fig_sink")}) for fn, args, kwargs in seen]


def _listed(picker) -> set:
    """The ids a picker lists."""
    combo = picker.combo
    return {combo.itemData(at) for at in range(combo.count()) if combo.itemData(at) is not None}


def test_the_round_shows_the_parents_trainings_and_dispatches_round_sets_with_every_setting(tmp_path, monkeypatch):
    """The Narrowing round step of a posterior that averages three trainings says "Trainings: 3, as the posterior in
    use", read only, beside the region's level, the directions narrowed, the time for each training and, folded, the
    rows of a pass and of the validation, the most passes and the seed; it lists the observations on sets of recordings
    alone, and holds no row of today's round: no batches, no simulations per batch, no network, no fit and no rotation.
    Its press dispatches the set path's narrowing round on the card around the observation chosen, read in the run, with
    every setting as typed, the trainings never handed (the round reads them from the posterior it narrows); a blank
    seed is drawn, a whole number the round's record keeps."""
    from core.SBI import set_inference, set_rounds
    from tests._fixtures import recording_dispatch
    with _round_on_sets(tmp_path, monkeypatch, members=3) as (_screen, page, cfg, prior, posterior, cells):
        rows = page.form.rows
        assert rows["trainings"].widget is None and rows["trainings"].label_text() == (
            "Trainings: 3, as the posterior in use")
        assert list(rows) [:9] == ["observation", "hpd_level", "n_directions", "trainings", "wall_s", "pass_rows",
                                   "validation_rows", "max_passes", "seed"], list(rows)
        assert not {"num_runs", "run_size_cap", "hidden_features", "num_transforms", "learning_rate",
                    "stop_after_epochs", "max_num_epochs", "checkpoint_every", "reparam_rotate", "rotation"} & set(rows)
        assert _listed(page.obs_picker) == {cells["cell_a"], cells["cell_b"]}
        rows["hpd_level"].widget.setText("0.995")
        rows["n_directions"].widget.setText("3")
        rows["wall_s"].set_value(7200)
        rows["pass_rows"].widget.setText("2048")
        rows["validation_rows"].widget.setText("512")
        rows["max_passes"].widget.setText("30")
        rows["seed"].widget.setText("11")
        page.names.name.setText("round_1")
        page.obs_picker.restore_key(cells["cell_b"])
        page.redraw()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        loaded, observation = [], object()
        monkeypatch.setattr(set_inference, "load_set_observation",
                            lambda store, held, ref: (loaded.append((held, ref)), observation)[1])
        seen = recording_dispatch(monkeypatch)
        page.main_pressed()
        assert loaded == []
        ((fn, args, handed),) = _round_calls(seen)
        assert fn is set_rounds.round_sets and args[:3] == (cfg, posterior, prior)
        assert (args[3].kind, args[3].id) == ("observation", cells["cell_b"])
        assert args[3].read() is observation and loaded == [(cfg, cells["cell_b"])]
        assert handed == {"hpd_level": 0.995, "n_directions": 3, "wall_s": 7200, "pass_rows": 2048,
                          "validation_rows": 512, "max_passes": 30, "seed": 11, "device": "cuda", "name": "round_1",
                          "note": "", "if_name_taken": "unnamed"}, handed
        spec = seen[0][2]["spec"]
        assert (spec.word, spec.members, spec.retries) == ("Narrowing round", 3, False)
        rows["seed"].widget.setText("")
        page.redraw()
        seen.clear()
        page.main_pressed()
        ((_fn, _args, handed),) = _round_calls(seen)
        assert type(handed["seed"]) is int and 0 <= handed["seed"] < 2 ** 31, handed


def test_a_posterior_of_several_variables_is_narrowed_around_an_observation_of_any_of_its_sets(tmp_path, monkeypatch):
    """With a posterior of x and p in use the Narrowing round step is open as with one of a single variable: its facts
    name the observation chosen and the variables its recordings record, x alone or both, nothing stops it, and a press
    dispatches the round of that posterior around that observation, handed no variables, which the observation holds
    itself. The form asks for none."""
    from core.SBI import set_rounds
    from core.artifacts import default_store
    from tests._fixtures import (recording_dispatch, training_of_the_typed_model, two_variable_set_posterior,
                                 write_set_observation)
    with training_of_the_typed_model(tmp_path, monkeypatch, experiment="development-two") as (
            screen, _training, cfg, prior):
        store = default_store()
        alone = write_set_observation(store, cfg, name="x_alone", experiment="development-two", channels=("x", "p"),
                                      variables=("x",))
        both = write_set_observation(store, cfg, name="x_and_p", experiment="development-two", channels=("x", "p"),
                                     digest="fedcba9876543210")
        posterior, _experiment = two_variable_set_posterior(store, cfg, prior)
        screen.session.posterior = posterior
        screen.refresh_gates()
        page = screen.tsnpe_panel
        assert "variables" not in page.form.rows
        seen = recording_dispatch(monkeypatch)
        for ident, named in ((both, "observation x_and_p, your own recordings, 2 s, of the variables x and p."),
                             (alone, "observation x_alone, your own recordings, 2 s, of the variable x.")):
            page.read_facts()                         # the saved observations listed, then the one chosen read
            page.obs_picker.restore_key(ident)
            page.names.name.setText(f"round_{ident}")
            page.read_facts()
            facts = page.facts_from_form()
            (uses,) = [fact.sentence for fact in facts if fact.sentence.startswith("Posterior two and its prior")]
            assert uses.endswith(named), uses
            assert not any(fact.blocks for fact in facts), facts
            assert page.foot.main_button.isEnabled(), page.foot.reason.text()
            state = screen.step_states()[5]
            assert (state.detail, state.can_start) == ("", True), state
            page.main_pressed()
            fn, args, handed = _round_calls(seen)[-1]
            assert fn is set_rounds.round_sets and args[:3] == (cfg, posterior, prior) and args[3].id == ident
            assert "variables" not in handed, handed
        assert len(seen) == 2


def test_a_kept_round_of_a_posterior_of_several_variables_is_resumed_and_continued(tmp_path, monkeypatch):
    """A kept narrowing round whose posterior was trained on x and p is offered its Resume as one of a single variable
    is, on the Narrowing round step and by Home, and a round of an average of such a posterior begun and not finished
    its Continue: each is dispatched with the posterior it narrows and its observation, by the ids its record names, in
    the region or after the training its record holds."""
    from types import SimpleNamespace
    from core.artifacts import default_store
    from core.gui import continuing
    from core.SBI import set_inference, set_records, set_rounds
    from tests._fixtures import (averaging_block, build_set_fit_record, recording_dispatch, set_posterior_record,
                                 set_region_dict, training_of_the_typed_model, two_variable_set_posterior,
                                 write_set_observation)
    with training_of_the_typed_model(tmp_path, monkeypatch, experiment="development-two") as (
            screen, _training, cfg, prior):
        store = default_store()
        parent = two_variable_set_posterior(store, cfg, prior)[0]
        parents = {"parent_posterior": parent.id,
                   "observation": write_set_observation(store, cfg, name="x_alone", experiment="development-two",
                                                        channels=("x", "p"), variables=("x",))}
        kept = build_set_fit_record(store, prior=prior.id, posterior_name="round_1", parents=parents, seed=23,
                                    region={**set_region_dict(level=0.995, n_directions=3), "variables": ["x"]})
        begun = set_posterior_record(
            store, cfg, prior=prior.id, experiment="development-two", name="x_1", parents=parents,
            over={("amortized",): False, ("truncation",): {"kind": "sets"},
                  ("config", "averaging"): averaging_block(1, 3, "x"), ("config", "hpd_level"): 0.999,
                  ("config", "n_directions"): 5}).id
        page = screen.tsnpe_panel
        page.read_facts()
        # by their kinds too: a kept training and a posterior made in one second have one id, each among its own kind
        rows = {(offer.kind, offer.kept): (offer, parts) for offer, parts in page._kept_rows}
        assert set(rows) == {("round", kept), ("average", begun)}, rows
        offer, parts = rows["round", kept]
        assert offer.why_not == "" and parts["resume"].text() == "Resume" and not parts["resume"].isHidden()
        assert continuing.for_home(
            one for one in screen.offers() if (one.kind, one.kept) == ("round", kept)) is not None
        monkeypatch.setattr(set_records, "load_set_posterior", lambda _store, _cfg, ref, **_kw: SimpleNamespace(
            id=ref, members=()))
        monkeypatch.setattr(set_inference, "load_set_observation", lambda _store, _cfg, ref: SimpleNamespace(id=ref))
        seen = recording_dispatch(monkeypatch)
        parts["resume"].click()
        rows["average", begun][1]["resume"].click()
        resumed, continued = _round_calls(seen)
        for fn, args, _handed in (resumed, continued):
            assert fn is set_rounds.round_sets and args[0] is cfg and args[2] is prior
            assert [(one.kind, one.id) for one in (args[1], args[3])] == [("posterior", parent.id),
                                                                           ("observation", parents["observation"])]
        assert (resumed[2]["resume_fit"], resumed[2]["hpd_level"], resumed[2]["n_directions"]) == (kept, 0.995, 3)
        assert (continued[2]["continue_after"], continued[2]["hpd_level"]) == (begun, 0.999)


def test_a_kept_round_reads_which_training_of_how_many_and_resumes_in_its_region(tmp_path, monkeypatch):
    """A kept narrowing round of an average stands on the Narrowing round step as "Training 2 of 3 of the round
    'tier1_round', stopped after pass 41", naming the observation it trains around and the posterior it was narrowed
    from, with Resume and Delete, and a kept training that is no round's is not listed there. Resume hands the posterior
    it narrows and its observation by the ids its record names, each read in the run, and dispatches the set path's
    round handed the kept
    round, the level and the directions of the region its rows were drawn in, its own seed and the sizes its record
    holds, on the card; it never draws the region again, and the form's own level and directions are not read."""
    from core.SBI import set_inference, set_records, set_rounds
    from tests._fixtures import averaging_block, build_set_fit_record, recording_dispatch, set_region_dict
    with _round_on_sets(tmp_path, monkeypatch, members=3) as (screen, page, cfg, prior, posterior, cells):
        from core.artifacts import default_store
        store = default_store()
        kept = build_set_fit_record(store, prior=prior.id, passes=41, posterior_name="tier1_round_2",
                                    averaging=averaging_block(2, 3, "tier1_round"), seed=23,
                                    region=set_region_dict(level=0.995, n_directions=3),
                                    knobs={"wall_s": 3600.0, "max_passes": 50},
                                    parents={"parent_posterior": posterior.id, "observation": cells["cell_b"]})
        build_set_fit_record(store, prior=prior.id, posterior_name="not_a_round")
        page.read_facts()
        (offer, parts), = page._kept_rows
        assert offer.kept == kept and page.kept_block.isVisibleTo(page)
        assert parts["label"].text() == "Training 2 of 3 of the round 'tier1_round', stopped after pass 41"
        assert "It trains around the observation cell_b, narrowed from the posterior tier1_avg" in (
            parts["sentence"].text()), parts["sentence"].text()
        assert parts["resume"].text() == "Resume" and not parts["resume"].isHidden()
        assert not parts["delete"].isHidden()
        page.form.rows["hpd_level"].widget.setText("0.9")
        page.form.rows["n_directions"].widget.setText("1")
        parent, observation, read = object(), object(), []
        monkeypatch.setattr(set_records, "load_set_posterior",
                            lambda held_store, held, ref: (read.append(("posterior", ref)), parent)[1])
        monkeypatch.setattr(set_inference, "load_set_observation",
                            lambda held_store, held, ref: (read.append(("observation", ref)), observation)[1])
        seen = recording_dispatch(monkeypatch)
        parts["resume"].click()
        assert read == []
        ((fn, args, handed),) = _round_calls(seen)
        assert fn is set_rounds.round_sets and args[0] is cfg and args[2] is prior
        assert [(one.kind, one.id) for one in (args[1], args[3])] == [("posterior", posterior.id),
                                                                       ("observation", cells["cell_b"])]
        assert (args[1].read(), args[3].read()) == (parent, observation)
        assert read == [("posterior", posterior.id), ("observation", cells["cell_b"])]
        assert handed == {"resume_fit": kept, "hpd_level": 0.995, "n_directions": 3, "seed": None, "wall_s": 3600.0,
                          "pass_rows": 32_768, "validation_rows": 4_096, "max_passes": 50, "device": "cuda",
                          "if_name_taken": "unnamed"}, handed
        assert screen.offers() and not any(key in handed for key in ("trainings", "name", "continue_after"))


@pytest.mark.parametrize("which", ["resumed", "continued"])
def test_a_round_of_a_narrowed_posterior_goes_on_only_with_the_consent_to_read_it(tmp_path, monkeypatch, which):
    """A kept round, or a round of an average begun and not finished, whose posterior a round narrowed already: its Resume
    or its Continue asks first, naming that posterior and the observation it was narrowed around. Cancel starts nothing
    and says nothing on the row; going on starts the round, which reads the posterior in the run with the consent to read
    a narrowed one."""
    from core.artifacts import default_store
    from core.SBI import set_records, set_rounds
    from tests._dialogs import asked, choose, forget_asked
    from tests._fixtures import (averaging_block, build_set_fit_record, recording_dispatch, set_posterior_record,
                                 set_region_dict)
    with _round_on_sets(tmp_path, monkeypatch) as (_screen, page, cfg, prior, posterior, cells):
        store = default_store()
        narrowed = set_posterior_record(store, cfg, prior=prior.id, name="first_round", amortized=False,
                                        region=set_region_dict(level=0.9),
                                        parents={"parent_posterior": posterior.id, "observation": cells["cell_a"]}).id
        parents = {"parent_posterior": narrowed, "observation": cells["cell_a"]}
        if which == "resumed":
            ident = build_set_fit_record(store, prior=prior.id, posterior_name="second_round", parents=parents, seed=23,
                                         region=set_region_dict(level=0.9))
        else:
            ident = set_posterior_record(
                store, cfg, prior=prior.id, name="second_1", parents=parents,
                over={("amortized",): False, ("truncation",): {"kind": "sets"},
                      ("config", "averaging"): averaging_block(1, 3, "second"), ("config", "hpd_level"): 0.9,
                      ("config", "n_directions"): 5}).id
        page.read_facts()
        button = {offer.kept: parts["resume"] for offer, parts in page._kept_rows}[ident]
        consents = []
        monkeypatch.setattr(set_records, "load_set_posterior", lambda _store, _cfg, ref, *, accept=None: consents.append(
            (ref, accept is not None and accept.truncated)))
        seen = recording_dispatch(monkeypatch)
        choose(monkeypatch, words="Cancel")
        button.click()
        question = asked()
        assert question.title == "Go on from a narrowed posterior?"
        assert question.sentence == ("This round narrows first_round further, which was itself narrowed around the "
                                     "observation cell_a and is valid only near that observation."), question.sentence
        assert question.safe == question.default == "Cancel"
        assert _round_calls(seen) == [] and page.said_on_row(ident) == ""
        forget_asked()
        choose(monkeypatch, words="Go on")
        button.click()
        (fn, args, handed), = _round_calls(seen)
        assert fn is set_rounds.round_sets and args[1].id == narrowed
        assert handed["resume_fit" if which == "resumed" else "continue_after"] == ident
        args[1].read()
        assert consents == [(narrowed, True)]


def test_resume_of_a_round_reads_nothing_on_the_windows_thread(tmp_path, monkeypatch):
    """Resume on a kept narrowing round reads the posterior it narrows and the observation it trains around whole on
    the run's own thread, as the run begins, never on the window's: a stand-in store records the thread of each read,
    the window's thread reading the records' manifests alone, for what the press checks and the words that name them,
    and the round is handed what the run read. A record that cannot be read in the run is refused under the kept round
    and said on its row."""
    import threading
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from core.SBI import set_inference, set_records, set_rounds
    from tests._fixtures import averaging_block, build_set_fit_record, set_region_dict
    from tests._runs import StandIn, turn_until
    app = qt_app()
    reads = []

    class Recorded(ArtifactStore):
        """The store of the test's own root, each read recorded with whether the window's thread made it: a record's
        manifest (``get``) and a record read whole (``path``, where the set path's readers find its files)."""

        def get(self, kind, ref):
            reads.append(("manifest", kind, threading.current_thread() is threading.main_thread()))
            return super().get(kind, ref)

        def path(self, kind, ref):
            reads.append(("whole", kind, threading.current_thread() is threading.main_thread()))
            return super().path(kind, ref)

    def reader(kind, loaded):
        def read(store, cfg, ref, **_kwargs):
            store.get(kind, ref)
            store.path(kind, ref)
            return loaded
        return read

    with _round_on_sets(tmp_path, monkeypatch, members=3) as (screen, page, cfg, prior, posterior, cells):
        with use_store(Recorded(default_store().root)):
            store = default_store()
            kept = build_set_fit_record(store, prior=prior.id, passes=41, posterior_name="tier1_round_2",
                                        averaging=averaging_block(2, 3, "tier1_round"), seed=23,
                                        region=set_region_dict(level=0.995, n_directions=3),
                                        knobs={"wall_s": 3600.0, "max_passes": 50},
                                        parents={"parent_posterior": posterior.id, "observation": cells["cell_b"]})
            page.read_facts()
            parent, observation = object(), object()
            monkeypatch.setattr(set_records, "load_set_posterior", reader("posterior", parent))
            monkeypatch.setattr(set_inference, "load_set_observation", reader("observation", observation))
            rounds = StandIn(word="Narrowing round")
            monkeypatch.setattr(set_rounds, "round_sets", rounds)
            (offer, parts), = page._kept_rows
            reads.clear()
            parts["resume"].click()
            assert rounds.started.wait(5), page.foot.reason.text()
            made = list(reads)
            ((args, kwargs),) = rounds.calls
            assert (args[1], args[3], kwargs["resume_fit"]) == (parent, observation, kept), (args, kwargs)
            assert [(what, kind) for what, kind, on_window in made if not on_window] == [
                ("manifest", "posterior"), ("whole", "posterior"), ("manifest", "observation"),
                ("whole", "observation")], made
            assert not [read for read in made if read[0] == "whole" and read[2]], made
            rounds.fail(RuntimeError("the test ends the round"))
            turn_until(app, lambda: not controller().is_live(), 10.0)

            def torn(store, cfg, ref, **_kwargs):
                raise OSError("posterior.pt is torn")

            monkeypatch.setattr(set_records, "load_set_posterior", torn)
            page.read_facts()
            (offer, parts), = page._kept_rows
            calls = len(rounds.calls)
            parts["resume"].click()
            turn_until(app, lambda: not controller().is_live() and page.said_on_row(kept), 10.0)
            assert len(rounds.calls) == calls and page.said_on_row(kept) == "posterior.pt is torn"


def test_continue_on_a_rounds_unfinished_average_on_its_step_dispatches_the_round(tmp_path, monkeypatch):
    """A narrowing round of an average begun and not finished stands on the Narrowing round step with Continue, reading
    "Training 1 of 3 of the round 'x' finished; 2 to come", and on no other step's list; its Continue hands the round
    the posterior it narrows and the observation its record names, read in the run, continued after its finished
    training at the level, the directions and the sizes its record holds, with no seed, on the card, as a narrowing
    round of three trainings, its run standing on this page and its result taken by this page, which says the round's
    own result words. An averaged training's unfinished average is not listed here."""
    from types import SimpleNamespace
    from core.artifacts import default_store
    from core.SBI import set_inference, set_records, set_rounds
    from tests._fixtures import averaging_block, recording_dispatch, set_posterior_record
    with _round_on_sets(tmp_path, monkeypatch, members=3) as (_screen, page, cfg, prior, posterior, cells):
        store = default_store()
        rounds = set_posterior_record(
            store, cfg, prior=prior.id, name="x_1",
            parents={"parent_posterior": posterior.id, "observation": cells["cell_b"]},
            over={("amortized",): False, ("truncation",): {"kind": "sets"},
                  ("config", "averaging"): averaging_block(1, 3, "x"), ("config", "hpd_level"): 0.999,
                  ("config", "n_directions"): 5,
                  ("training",): {"recipe": {"wall_s": 3600.0}, "pass_rows": 8192, "validation_rows": 1024,
                                  "max_passes": 300}}).id
        set_posterior_record(store, cfg, prior=prior.id, name="y_1",
                             over={("config", "averaging"): averaging_block(1, 2, "y")})
        page.read_facts()
        (offer, parts), = page._kept_rows
        assert (offer.kept, offer.kind) == (rounds, "average")
        assert parts["label"].text() == "Training 1 of 3 of the round 'x' finished; 2 to come"
        assert parts["resume"].text() == "Continue" and parts["delete"].isHidden()
        parent_read = SimpleNamespace(id=posterior.id, members=posterior.members)      # the average of three, as read
        observation_read, read = object(), []
        monkeypatch.setattr(set_records, "load_set_posterior", lambda st, c, ref, **_kw: (
            read.append(("posterior", ref)), parent_read)[1])
        monkeypatch.setattr(set_inference, "load_set_observation", lambda st, c, ref: (
            read.append(("observation", ref)), observation_read)[1])
        seen = recording_dispatch(monkeypatch)
        parts["resume"].click()
        assert read == []
        ((fn, args, handed),) = _round_calls(seen)
        assert fn is set_rounds.round_sets and args[0] is cfg and args[2] is prior
        assert [(one.kind, one.id) for one in (args[1], args[3])] == [("posterior", posterior.id),
                                                                       ("observation", cells["cell_b"])]
        assert (args[1].read(), args[3].read()) == (parent_read, observation_read)
        assert read == [("posterior", posterior.id), ("observation", cells["cell_b"])]
        assert handed == {"continue_after": rounds, "seed": None, "device": "cuda", "if_name_taken": "unnamed",
                          "hpd_level": 0.999, "n_directions": 5, "wall_s": 3600.0, "pass_rows": 8192,
                          "validation_rows": 1024, "max_passes": 300}, handed
        spec = seen[0][2]["spec"]
        assert (spec.word, spec.members, spec.retries) == ("Narrowing round", 3, False)
        # its run stands on the round's page, and its result is the round page's
        assert spec.place == ("inference", "narrowing") and seen[0][2]["on_result"] == page._on_round, spec.place
        assert rounds not in [one.kept for one in _screen.posterior_panel.kept_offers()], "listed on the Training step"


def test_a_kept_round_of_one_training_with_no_name_or_a_name_taken_since_asks_for_one_and_an_averages_does_not(
        tmp_path, monkeypatch):
    """A kept narrowing round of one training whose record holds no name asks for one at its Resume, under "Name this
    narrowing round", and one whose name another posterior has taken since asks for another, saying which name was
    taken: "Cancel" starts nothing, and the name typed is handed to the round with the kept round named. A kept round
    of an average is asked no name, though its name is taken: its name is the average's."""
    from core.artifacts import default_store
    from core.gui.screens.inference_screen import ROUND_NAME_TAKEN_TEXT, ROUND_NAME_TEXT, ROUND_NAME_TITLE
    from core.SBI import set_inference, set_records
    from tests._dialogs import all_asked, asked, choose, forget_asked
    from tests._fixtures import (averaging_block, build_set_fit_record, recording_dispatch, set_posterior_record,
                                 set_region_dict)
    with _round_on_sets(tmp_path, monkeypatch, members=3) as (_screen, page, cfg, prior, posterior, cells):
        store = default_store()
        set_posterior_record(store, cfg, prior=prior.id, name="solo")
        parents = {"parent_posterior": posterior.id, "observation": cells["cell_b"]}
        unnamed = build_set_fit_record(store, prior=prior.id, region=set_region_dict(), parents=parents,
                                       saved_at="2026-12-01T10:00:00+00:00")
        taken = build_set_fit_record(store, prior=prior.id, posterior_name="solo", region=set_region_dict(),
                                     parents=parents, saved_at="2026-12-02T10:00:00+00:00")
        member = build_set_fit_record(store, prior=prior.id, posterior_name="solo", region=set_region_dict(),
                                      averaging=averaging_block(2, 3, "solo"), parents=parents,
                                      saved_at="2026-12-03T10:00:00+00:00")
        page.read_facts()
        rows = {offer.kept: parts for offer, parts in page._kept_rows}
        assert set(rows) == {unnamed, taken, member}, rows
        monkeypatch.setattr(set_records, "load_set_posterior", lambda held_store, held, ref: object())
        monkeypatch.setattr(set_inference, "load_set_observation", lambda held_store, held, ref: object())
        seen = recording_dispatch(monkeypatch)
        for kept, sentence in ((unnamed, ROUND_NAME_TEXT), (taken, ROUND_NAME_TAKEN_TEXT.format("solo"))):
            forget_asked()
            choose(monkeypatch, words="Cancel")
            rows[kept]["resume"].click()
            assert (_round_calls(seen), asked().title, asked().sentence) == ([], ROUND_NAME_TITLE, sentence), kept
            choose(monkeypatch, words="Resume", text="round_9")
            rows[kept]["resume"].click()
            ((_fn, _args, handed),) = _round_calls(seen)
            assert (handed["resume_fit"], handed["name"]) == (kept, "round_9"), handed
            seen.clear()
        forget_asked()
        rows[member]["resume"].click()
        ((_fn, _args, handed),) = _round_calls(seen)
        assert (all_asked(), handed["resume_fit"], "name" in handed) == ([], member, False), handed


def test_a_level_below_0_99_warns_and_does_not_stop(tmp_path, monkeypatch):
    """A region level under 0.99 is said under its field and in "Before you start" as a warning that a narrowing removes
    part of the prior for good, and never stops the round: the start stays open and the press dispatches it. At 0.99
    and above nothing is said."""
    from core.SBI import set_inference
    from tests._fixtures import recording_dispatch
    with _round_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior, _posterior, cells):
        warning = "Tighter than 0.99. Narrowing removes part of the prior for good; no later round gets it back."
        page.obs_picker.restore_key(cells["cell_a"])
        page.names.name.setText("dev_round")
        row = page.form.rows["hpd_level"]
        row.widget.setText("0.95")
        page.redraw()
        said = [(fact.kind, fact.sentence.plain_text()) for fact in page.foot.facts.rows()]
        assert (row.line.kind, row.line.words) == ("warn", warning)
        assert ("warn", f"Attention. {warning}") in said and page.foot.main_button.isEnabled(), (
            said, page.foot.reason.text())
        monkeypatch.setattr(set_inference, "load_set_observation", lambda store, held, ref: object())
        seen = recording_dispatch(monkeypatch)
        page.main_pressed()
        ((_fn, _args, handed),) = _round_calls(seen)
        assert handed["hpd_level"] == 0.95
        row.widget.setText("0.99")
        page.redraw()
        said = [(fact.kind, fact.sentence.plain_text()) for fact in page.foot.facts.rows()]
        assert not row.line.says() and ("warn", f"Attention. {warning}") not in said


def test_the_round_step_remembers_its_observation_and_time(tmp_path, monkeypatch):
    """A round started writes the observation it is drawn around and the time for each training, under the keys of the
    window on sets of recordings, and nothing else of the step; the next launch's step puts both back, each marked kept
    from last time, the level, the directions and the sizes opening at their usual values. A key an older build kept of
    today's narrowing round is read by nothing, and a press that starts nothing writes nothing."""
    from core.gui import remembered, settings
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from core.SBI import set_inference
    from tests._fixtures import build_part, recording_dispatch
    with _round_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, _posterior, cells):
        qs = settings.settings()
        qs.setValue("inference/tsnpe/num_runs", "7")
        monkeypatch.setattr(set_inference, "load_set_observation", lambda store, held, ref: object())
        page.obs_picker.restore_key(cells["cell_b"])
        page.form.rows["wall_s"].set_value(5400)
        page.form.rows["hpd_level"].widget.setText("0.995")
        page.redraw()
        recording_dispatch(monkeypatch, started=False)
        page.main_pressed()
        assert qs.value(remembered.ROUND_OBSERVATION_KEY) is None and qs.value(remembered.ROUND_WALL_S_KEY) is None
        recording_dispatch(monkeypatch)
        page.main_pressed()
        assert str(qs.value(remembered.ROUND_OBSERVATION_KEY)) == cells["cell_b"]
        assert float(qs.value(remembered.ROUND_WALL_S_KEY)) == 5400.0
        again = build_part(TSNPEPanel, screen=screen)
        again.read_facts()
        rows = again.form.rows
        assert (again.obs_picker.key(), rows["observation"].kept) == (cells["cell_b"], True)
        assert (rows["wall_s"].value(), rows["wall_s"].kept) == (5400, True)
        assert (rows["hpd_level"].value(), rows["hpd_level"].kept) == (0.999, False)
        assert [rows[key].value() for key in ("n_directions", "pass_rows", "validation_rows", "max_passes")] == [
            5, 32_768, 4_096, 1000]


def test_a_plan_fills_the_round_step_only_on_a_press(tmp_path, monkeypatch):
    """A plan's "Narrowing round" heading holds the region's level, its directions, and the time and the sizes of each
    training, in that order, and no count of trainings (the posterior's); the round step's form takes them only when a
    fill is pressed, never as the step opens."""
    from core import plans as core_plans
    from core.gui.panels.inference.tsnpe_tab import PLAN_ROWS
    assert core_plans.ALLOWED["Narrowing round"] == ("hpd_level", "n_directions", "wall_s", "pass_rows",
                                                     "validation_rows", "max_passes")
    assert PLAN_ROWS == core_plans.ALLOWED["Narrowing round"]
    with _round_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, _posterior, _cells):
        assert list(page.plan_fields()) == list(PLAN_ROWS)
        rows = page.form.rows
        assert [rows[key].value() for key in PLAN_ROWS] == [0.999, 5, 21_600.0, 32_768, 4_096, 1000]
        values = {("Narrowing round", "hpd_level"): 0.995, ("Narrowing round", "n_directions"): 2,
                  ("Narrowing round", "wall_s"): 3600.0, ("Narrowing round", "pass_rows"): 1024,
                  ("Narrowing round", "validation_rows"): 256, ("Narrowing round", "max_passes"): 9}
        page.read_facts()
        assert [rows[key].value() for key in PLAN_ROWS] == [0.999, 5, 21_600.0, 32_768, 4_096, 1000], (
            "a reading filled the form")
        from core.gui import plans as window_plans
        source = window_plans.PlanSource("plan", "zz_round", None, "", None, values)
        assert window_plans.fill_forms(screen, values, source)
        assert [rows[key].value() for key in PLAN_ROWS] == [0.995, 2, 3600, 1024, 256, 9]


def test_no_draft_field_of_the_earlier_design_is_left():
    """Step 1's draft holds the model, the experiment, the statistic sets, the learned part and the units, and nothing
    of today's design: no kind of observation, no slots, no lock-in limit and no rotation; the configuration it makes
    carries none of them either."""
    import dataclasses
    from core.gui.session import ConfigDraft
    from tests._fixtures import typed_cfg
    assert [field.name for field in dataclasses.fields(ConfigDraft)] == ["model", "experiment", "sets", "learned",
                                                                         "units_override"]
    cfg = typed_cfg()
    assert not {"chi_mode", "chi_k_pad", "chi_max_cycles", "reparam_rotate"} & set(vars(cfg)), sorted(vars(cfg))


def test_a_draft_names_its_experiment_and_a_model_no_registry_holds_is_refused(monkeypatch):
    """A draft is made with the experiment it trains for, which it has no value of its own for: step 1 makes every draft
    from what its rules read, which refuse a missing experiment. The configuration of a model the registry does not
    hold is refused under the model before anything is asked of the configuration's builder, never made with no
    parameters' labels."""
    import dataclasses
    from core import cli
    from core.gui import fields
    from core.gui.session import ConfigDraft
    from core.refusals import Refusal
    assert dataclasses.fields(ConfigDraft)[1].name == "experiment"
    assert dataclasses.fields(ConfigDraft)[1].default is dataclasses.MISSING
    with pytest.raises(TypeError):
        ConfigDraft(model="NADROWSKI")
    built = []
    monkeypatch.setattr(cli, "make_sim_config", lambda *args, **kwargs: built.append(args))
    for bounds in (("bounds.txt",), ()):
        with pytest.raises(Refusal) as refused:
            ConfigDraft(model="NO_SUCH_MODEL", experiment="development").make_config(
                *bounds, **({} if bounds else {"bounds_dicts": ({}, {}, {})}))
        assert (refused.value.field, str(refused.value)) == (
            "model", "PRISM holds no model named NO_SUCH_MODEL, so no configuration can be made of it."), refused.value
    assert built == [] and fields.CONTROL["model"] == ("model", "Model"), built

def test_no_page_reads_the_kind_of_observation_or_the_rotation():
    """No module of the window reads the kind of observation, its slots, its lock-in limit or the rotation off step 1's
    draft or its options, nor names the helper that read a rotation of today's design: a page of the window trains only
    on sets of recordings."""
    root = Path(__file__).resolve().parents[1] / "core" / "gui"
    names = {"chi_mode", "chi_k_pad", "chi_max_cycles", "reparam_rotate"}
    found = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        where = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in ("todays_rotation", "resumed_on", "resumed_words"):
                found.append(f"{where}:{node.lineno}: {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in ("todays_rotation", "resumed_on", "resumed_words"):
                found.append(f"{where}:{node.lineno}: {node.attr}")
            elif isinstance(node, ast.Attribute) and node.attr in names:     # off any owner, a configuration's too
                owner = node.value.attr if isinstance(node.value, ast.Attribute) else getattr(node.value, "id", "")
                found.append(f"{where}:{node.lineno}: {owner}.{node.attr}")
            elif isinstance(node, ast.Constant) and node.value in names:
                found.append(f"{where}:{node.lineno}: {node.value!r}")
            elif isinstance(node, ast.keyword) and node.arg in names:
                found.append(f"{where}:{node.lineno}: {node.arg}=")
    assert found == [], found
