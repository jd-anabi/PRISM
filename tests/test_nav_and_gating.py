"""Navigation, the inference steps' gating/session flow, and the chi probe table. Split from test_gui_progress.py; run
directly: pytest tests/test_nav_and_gating.py"""
"""Progress-rendering regression tests for the GUI.

THE BUG THESE LOCK DOWN
    tqdm redraws a bar at pos>0 as three writes -- '\\n'*pos, then '\\r'+frame, then '\\x1b[A'*pos
    (tqdm/std.py:1493-1497). The old stream reader split on terminators, so the frame (which is never
    terminated) stranded in its buffer and was flushed by the NEXT redraw's leading '\\n' -- i.e. as a
    LOG LINE. Every nested-bar redraw appended one row, so a training run buried the log pane under
    hundreds of bar snapshots.

    The pipeline nests bars four deep (core/SBI/pipeline.py:517 -> :371 ->
    core/Simulator/simulator.py:50 -> core/Solvers/sdeint.py:15), so this fired constantly.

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

import torch                                                      # noqa: E402
from tqdm import tqdm                                             # noqa: E402

from tests._fixtures import (build_inference, build_part, build_run_host,  # noqa: E402
                             build_window, forced_cfg as _forced_cfg, install_config, prior_stub, qt_app,
                             spont_cfg as _spont_cfg)
import contextlib                                                  # noqa: E402
import functools                                                   # noqa: E402
import pytest                                                      # noqa: E402
from PySide6.QtCore import Qt as _Qt                              # noqa: E402
from tests._fixtures import hopf_listed                           # noqa: E402

_USER_ROLE = _Qt.UserRole


# the stub the pages read the prior from, named "" unless a test names it: the shared one is named "retrain_prior"
_prior_stub = functools.partial(prior_stub, name="")
def _posterior_stub(id_="post1", name="", truncation=None, x_obs_digest=None):
    """A LoadedPosterior-shaped stub: the steps now read ``.posterior`` (the TransformedPosterior) off
    session.posterior rather than carrying it directly, so a bare ``object()`` no longer stands in
    wherever a dispatched call actually reaches ``session.posterior.posterior``."""
    post = type("Post", (), {"truncation": truncation, "x_obs_digest": x_obs_digest, "latent": object()})()
    return type("LoadedPosteriorStub", (), {"posterior": post, "id": id_, "name": name})()
def _chi_cfg(k=3, pad=12):
    """Stub config that puts the Inference step in chi mode (mirrors the SimConfig fields it reads)."""
    from core import config

    class Cfg:
        model = "NADROWSKI"
        params_dict = {}
        rescale_params = {}
        force_params_dict = {}
        has_forcing = False
        chi_mode = True
        chi_n_freqs = k
        chi_k_pad = pad
        chi_freq_bounds = config.CHI_FREQ_BOUNDS
        chi_max_cycles = config.CHI_MAX_CYCLES
        observation_mode = "chi"
    return Cfg()


def _chi_built_cfg():
    """The chi twin of _spont_cfg: _chi_cfg's fields plus the two the Prior step's post-build path
    reads beyond them -- the drive amplitude its chi line prints and check_unit_consistency."""
    cfg = _chi_cfg()
    type(cfg).chi_f0 = 0.15
    type(cfg).check_unit_consistency = lambda self: []
    return cfg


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

def test_every_step_opens_and_its_state_follows_the_session(store):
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
                            # force_prior stays None on purpose: it is None for every no-forcing model, and
                            # requiring it used to make the checks permanently unreachable for them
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

def test_the_narrowing_rounds_button_is_greyed_with_its_reason():
    """The narrowing round needs a posterior, its prior AND an observation on disk, and its start is greyed with the
    first of what it needs said beside it -- and its round must go through orchestrator.build_posterior with a
    TRUNCATION, never by fitting the posterior.

    The second half is the one worth a test: proposing from the posterior instead of the truncated
    prior is TEMPERING, it contracts credible intervals with no new information, and SBC comes out
    flat anyway because it validates the flow against the proposal it was trained on. No check of
    step 4 would catch it, so the wiring is pinned here and the maths in
    tests/test_conditioning_repair.py.
    """
    from core.gui.session import SbiSession

    qt_app()
    inf = build_inference()
    inf.show_step("narrowing")
    assert inf.pages.currentWidget() is inf.tsnpe_panel is inf.panels()[5]

    inf.session = SbiSession(cfg=object(), posterior=object()); inf.refresh_gates()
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
    # whole source flags the very comment that documents the rule. Two halves now: the STAGE builds the
    # region and hands it to build_posterior as a truncation, and the STEP does nothing but dispatch it.
    from core import orchestrator
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from tests._fixtures import code_only

    code = code_only(orchestrator.tsnpe_round)
    assert "build_truncation_region" in code and "truncation=region" in code, \
        "tsnpe_round does not build a truncation region and pass it to build_posterior"
    for banned in ("set_default_x", "proposal"):
        assert banned not in code, (
            f"tsnpe_round's CODE references '{banned}' -- it must sample the truncated PRIOR, never the "
            f"posterior; that is tempering, and SBC cannot detect it")

    tab = code_only(TSNPEPanel._start) + code_only(TSNPEPanel.main_pressed)
    assert "orchestrator.tsnpe_round" in tab, "the page must dispatch the stage, not reimplement a round"
    for banned in ("build_posterior", "build_truncation_region", "set_default_x", "proposal"):
        assert banned not in tab, (
            f"the round page's CODE references '{banned}' -- the round's science lives in "
            f"orchestrator.tsnpe_round, and a second copy in the GUI is how the two drift apart")

def test_a_tsnpe_posterior_cannot_be_saved_as_amortized(store):
    """⚠ The narrowed-model rule -- a narrowed posterior is marked as such and never loads or infers
    as a broad one -- at the seam where it is easiest to lose.

    Every posterior is now WRITTEN at completion, so there is no deferred-save window for a region to
    fall out of on the way to disk -- but the SESSION must still carry the right LoadedPosterior after
    a TSNPE round, and after an ordinary train replaces it. Two things, and the second is the one that
    is easy to miss: the round installs a NON-AMORTIZED posterior, and training an ordinary posterior
    afterwards installs an AMORTIZED one.
    """
    from core.artifacts import Accept
    from core.SBI import reparam, truncate
    from core.SBI.training_checkpoint import bijection_probe
    from core.gui.session import SbiSession
    from tests._fixtures import _nad_cfg, _posterior_artifact

    cfg = _nad_cfg(chi_mode=True)
    P = len(cfg.params_dict) + len(cfg.rescale_params)
    T = reparam.build_inferred_bijection(cfg, log_params=[])
    region = truncate.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], n_latent=P, V=None,
                                       probe=bijection_probe(T, P), x_obs_digest="d" * 16)
    trunc_artifact = _posterior_artifact(store, cfg, name="trunc", amortized=False, region=region)
    loaded = store.load_posterior(cfg, trunc_artifact.id, accept=Accept(truncated=True))

    qt_app()
    inf = build_inference(session=SbiSession(cfg=cfg, inf_prior=object()))
    panel = inf.tsnpe_panel

    panel._on_round(loaded)
    assert inf.session.posterior is loaded, "the round's LoadedPosterior never reached the session"
    assert inf.session.posterior.manifest.body["amortized"] is False,         "the round's posterior was not installed as NON-AMORTIZED"

    pp = inf.posterior_panel

    # and an ordinary train afterwards must install an AMORTIZED posterior, or the mislabelling runs
    # the other way
    amortized_artifact = _posterior_artifact(store, cfg, name="amortized")
    amortized_loaded = store.load_posterior(cfg, amortized_artifact.id)
    pp._on_posterior(amortized_loaded)
    assert inf.session.posterior.manifest.body["amortized"] is True


def test_the_new_tab_knobs_are_forwarded_and_not_written_to_config():
    """Prior gained fields. Each must reach its orchestrator function as an ARGUMENT -- orchestrator snapshots those
    constants at import, so writing them would be a silent no-op and the run would use the defaults with nothing to
    say so. The Training page's call and the Checks step's are each held whole by their own tests, every argument from
    their forms."""
    from core.gui.session import SbiSession
    from core import config as _cfg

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
    inf.session.draft = type("D", (), {"make_config": lambda self, **kw: inf.session.cfg, "model": "NADROWSKI"})()
    pp.show_view("build")
    pp.bounds_picker.restore_key("master.txt")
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
        assert {key: k[key] for key in (*typed, "sweep_batch")} == {**typed, "sweep_batch": batch}, k
    assert (k["name"], k["note"]) == ("forwarded_knobs_prior", "from the master file"), k
    # a name another prior takes during the sweep is dropped, not refused: the window asks the stage so
    assert k["if_name_taken"] == "unnamed", k
    assert _cfg.PRIOR_CLUSTER_MIN_SIZE != typed["min_cluster_size"], "the panel wrote PRIOR_CLUSTER_MIN_SIZE"


def test_posterior_from_scratch_is_gated_on_a_prior():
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
        chi_mode = False      # mirrors SimConfig.chi_mode
        chi_k_pad = config.CHI_K_PAD    # mirrors SimConfig.chi_k_pad (probe-slot capacity)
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

    table = RecordingGroups()
    assert [entry.interval for entry in table.entries()] == [None], "the table opens with one blank row"
    drive = table.add_drive(1)
    assert drive.tone_values() == ((None, None),) and table.entries()[-1].interval is None


def test_config_units_control_declares_units_and_validates_them(typed_listed):
    """Units DECLARE what the numbers in the files mean (never converting them). Typed units must reach
    the built config, and unusable tokens must be rejected when the model is applied -- not mid-run."""
    from core.config import bounds_folder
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

    bounds = bounds_folder("NADROWSKI") / "master.txt"      # the typed model is configured on its twin's files
    if bounds.exists():
        cfg = draft.make_config(str(bounds))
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

def test_direct_entry_grids_round_trip_their_files():
    """Hand-entered bounds/values must reproduce the parsed file exactly (same names, same ORDER --
    simulators bind parameter columns positionally), and must refuse unparseable or inverted input."""
    from collections import OrderedDict
    from core.config import bounds_folder, cells_folder
    from core.Helpers import file_manager
    from core.gui.widgets.param_grid import BoundsGrid, ValuesGrid

    qt_app()
    bounds = bounds_folder("nadrowski") / "master.txt"
    cell = cells_folder("nadrowski") / "master_weak.txt"
    if not (bounds.exists() and cell.exists()):
        return                                                   # environment without Resources: skip

    p, r, f, _ = file_manager.parse_bounds_file(str(bounds))
    grid = BoundsGrid()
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

    inits, vp, vr, vf = file_manager.parse_values_file(str(cell))
    vgrid = ValuesGrid()
    vgrid.load(inits, vp, vr, vf)
    assert vgrid.problems() == []
    gi, gvp, gvr, gvf = vgrid.to_dicts()
    assert list(gvp) == list(vp) and list(gi) == list(inits)
    assert all(abs(gvp[n] - vp[n]) < 1e-12 for n in vp)
    assert isinstance(gvp, OrderedDict)

def test_overlay_alignment_and_best_fit_rankings():
    """Phase alignment must recover a known lag; both best-fit rankings must find a planted match; and
    the trace ranking must be invariant to rolling the reference (absolute phase carries no info)."""
    import math
    import numpy as np
    import torch
    from core.SBI import overlay

    torch.manual_seed(0)
    n, dt, f = 2048, 1e-3, 7.5
    t = torch.arange(n, dtype=torch.float32) * dt

    # unambiguous (non-periodic) reference -> the lag is exact
    chirp = torch.sin(2 * math.pi * (2.0 + 6.0 * t) * t) * torch.hann_window(n)
    shifts = torch.tensor([0, 37, -91])
    rolled = torch.stack([torch.roll(chirp, int(s)) for s in shifts])
    aligned, lags = overlay.align_to(chirp, rolled)
    assert torch.equal(lags, shifts), (lags, shifts)
    assert float((aligned - chirp.unsqueeze(0)).abs().max()) < 1e-5

    gt = torch.sin(2 * math.pi * f * t) + 0.05 * torch.randn(n)
    cand = torch.stack([torch.sin(2 * math.pi * (f * 1.3) * t),      # wrong frequency
                        0.4 * torch.sin(2 * math.pi * f * t),        # wrong amplitude
                        torch.roll(gt, 123)])                        # the planted match, phase-shifted
    order, _rmse, _al = overlay.rank_by_trace(gt, cand)
    assert int(order[0]) == 2, "the planted draw must win on waveform"
    order2, _, _ = overlay.rank_by_trace(torch.roll(gt, -500), cand)
    assert int(order2[0]) == 2, "ranking must not depend on the reference's absolute phase"

    # summary-stat ranking: exact match wins, and the CONSTANT conditioning column is ignored
    obs = torch.tensor([[1.0, 2.0, 3.0, 42.0]])
    sim = torch.tensor([[9.0, 9.0, 9.0, 42.0], [1.0, 2.0, 3.0, 42.0], [1.5, 2.5, 2.0, 42.0]])
    o, d = overlay.rank_by_stats(sim, obs)
    assert int(o[0]) == 1 and float(d[1]) < 1e-9

    # phase-invariant summaries are well-formed
    freqs, lo, med, hi, dropped = overlay.psd_band(cand, dt)
    assert bool((lo <= hi).all()) and abs(float(freqs[med.argmax()]) - f) < 2.0
    centres, mean, clo, chi_, c_dropped = overlay.cycle_average(gt.unsqueeze(0), dt, f)
    assert dropped == 0 and c_dropped == 0, "clean traces must drop nothing"
    good = torch.isfinite(mean)
    assert int(good.sum()) > 0.8 * len(mean)
    assert 1.5 < float(mean[good].max() - mean[good].min()) < 2.5, "should recover the unit amplitude"
    assert overlay.cycle_window(n, dt, f, 15) == 2000

def test_a_divergent_draw_does_not_erase_the_whole_psd_band():
    """THE 2026-08-25 FAILURE, pinned.

    The power-spectrum figure came back as a bare observation line: no band, no median, no message.
    Cause: a broad posterior samples parameter sets that do not integrate stably, `|rfft|**2` of such a
    trace overflows to inf, and `torch.quantile` propagates one non-finite entry across every column --
    so ONE bad draw in a thousand silently erased the band for all of them.

    It went unnoticed for so long because the two sibling figures survive it: the overlay band takes
    only the 50 best draws, and cycle_average confines the damage to a single phase bin. So the
    symptom looked like a plotting bug in one figure rather than a property of the posterior.
    """
    import math
    import torch
    from core.SBI import overlay

    n, dt, f = 4096, 1.0 / 500.0, 12.0
    t = torch.arange(n, dtype=torch.float64) * dt
    good = torch.stack([torch.sin(2 * math.pi * f * t) * a for a in (0.9, 1.0, 1.1, 1.05, 0.95)])

    clean_freqs, clean_lo, clean_med, clean_hi, clean_drop = overlay.psd_band(good, dt)
    assert clean_drop == 0 and torch.isfinite(clean_med).all()

    for label, bad_row in (("inf", torch.full((n,), float("inf"), dtype=torch.float64)),
                           ("nan", torch.full((n,), float("nan"), dtype=torch.float64)),
                           ("overflow", torch.sin(2 * math.pi * f * t) * 1e300)):
        traces = torch.cat([good, bad_row.unsqueeze(0)], dim=0)
        freqs, lo, med, hi, dropped = overlay.psd_band(traces, dt)
        assert dropped == 1, f"{label}: expected 1 dropped draw, got {dropped}"
        assert torch.isfinite(med).all(), f"{label}: one bad draw still poisoned the median"
        assert torch.isfinite(lo).all() and torch.isfinite(hi).all(), f"{label}: band not finite"
        assert bool((lo <= hi).all())
        # and the surviving band is the clean one, not some rescued average of the wreckage
        assert torch.allclose(med, clean_med), f"{label}: the good draws' band changed"

def test_the_psd_band_reports_when_nothing_survives():
    """All-bad input must produce NaNs and a count, not an exception and not a silent empty plot."""
    import torch
    from core.SBI import overlay

    traces = torch.full((4, 1024), float("nan"), dtype=torch.float64)
    freqs, lo, med, hi, dropped = overlay.psd_band(traces, 1.0 / 500.0)
    assert dropped == 4
    assert not torch.isfinite(med).any() and len(med) == len(freqs)

def test_the_cycle_average_masks_non_finite_samples_instead_of_binning_them():
    """A NaN phase goes through `.long()` as a garbage integer that `clamp` parks in bin 0, so an
    unmasked divergent draw silently corrupts one end of the cycle -- which reads as a real feature."""
    import math
    import torch
    from core.SBI import overlay

    n, dt, f = 4096, 1.0 / 500.0, 12.0
    t = torch.arange(n, dtype=torch.float64) * dt
    good = torch.sin(2 * math.pi * f * t).unsqueeze(0)

    _, m_clean, _, _, d_clean = overlay.cycle_average(good, dt, f)
    assert d_clean == 0

    dirty = torch.cat([good, torch.full((1, n), float("nan"), dtype=torch.float64)], dim=0)
    _, m_dirty, lo_d, hi_d, d_dirty = overlay.cycle_average(dirty, dt, f)
    assert d_dirty == n, f"expected the whole bad row masked, got {d_dirty}"
    live = torch.isfinite(m_clean)
    assert torch.allclose(m_dirty[live], m_clean[live]), "the good row's cycle changed"
    assert torch.isfinite(m_dirty[live]).all(), "bin 0 was poisoned by the NaN row"

def test_an_empty_predictive_band_is_annotated_on_the_psd_figure():
    """An absent band must not be mistakable for a rendering glitch -- which is exactly what happened.
    When nothing finite survives, the figure has to say so in the axes."""
    import numpy as np
    from core.Helpers import visualizers

    qt_app()
    freqs = np.linspace(0.1, 100, 64)
    nan = np.full(64, np.nan)
    from matplotlib import pyplot as plt
    fig = visualizers.plot_psd_overlay(freqs, np.ones(64), nan, nan, nan, n_dropped=7)
    texts = [t.get_text() for t in fig.axes[0].texts]
    plt.close(fig)                                   # the gate's pyplot is shared: close what is drawn
    assert any("no finite" in t for t in texts), f"no explanation drawn: {texts}"
    assert any("7" in t for t in texts), f"the dropped count is not on the figure: {texts}"

    # and with a healthy band there must be no such annotation
    ok = visualizers.plot_psd_overlay(freqs, np.ones(64), np.ones(64) * .5, np.ones(64),
                                      np.ones(64) * 2)
    ok_texts = [t.get_text() for t in ok.axes[0].texts]
    plt.close(ok)
    assert not ok_texts, "annotated a perfectly good band"

def test_overlay_figures_render_and_are_picklable():
    """Each new Inference-step figure must build and survive pickling (the 'Pop out' path unpickles it)."""
    import pickle
    import numpy as np
    from core.Helpers import visualizers

    qt_app()
    t = np.linspace(0, 2, 400)
    y = np.sin(2 * np.pi * 7.5 * t)
    labels_ = [f"$p_{{{i}}}$" for i in range(13)]
    vals = list(range(13))
    figs = [
        visualizers.plot_best_fit_overlay(t, y, y * 1.05, param_labels=labels_, param_values=vals,
                                          ground_truth=vals, criterion="closest summary statistics",
                                          score_text="RMS z = 0.4"),
        visualizers.plot_overlay_band(t, y, y - 0.2, y, y + 0.2, n_used=20),
        visualizers.plot_psd_overlay(np.linspace(0.1, 100, 50), np.ones(50), np.ones(50) * 0.5,
                                     np.ones(50), np.ones(50) * 2),
        visualizers.plot_cycle_average(np.linspace(0, 2 * np.pi, 48), np.zeros(48), np.zeros(48),
                                       -np.ones(48), np.ones(48)),
    ]
    from matplotlib import pyplot as plt
    try:
        for fig in figs:
            assert fig.axes, "figure has no axes"
            # must not raise; the copy registers with pyplot too, so it is closed like the original
            plt.close(pickle.loads(pickle.dumps(fig)))
        # the 13-row parameter table gets its own axes, never the title
        assert len(figs[0].axes) == 2
    finally:
        for fig in figs:
            plt.close(fig)

def test_help_badge_carries_its_text():
    from core.gui.widgets.help_badge import HelpBadge
    qt_app()
    assert HelpBadge("what this does").toolTip() == "what this does"

def test_simulated_inference_emits_the_ground_truth_figure(tmp_path):
    """The simulated-inference COMPOSITION shows the 'Ground-truth trace' figure before inferring (the
    old Simulate tab did only the first half; the tab is gone, the figure is not). A real SDE sim is too
    slow for a unit test, so stub the heavy pieces and assert the fig_sink wiring. The figure comes from
    the observation stage itself (generate_observations writes the artifact and its trace figure), so
    the stub emits it exactly as the real stage would before handing back a LoadedObservation-shaped
    stand-in.

    The GUI runner this used to exercise is gone: the tab dispatches orchestrator.simulated_inference
    directly, so the wiring under test is the composition's."""
    import types
    import torch
    from core import cli, orchestrator

    qt_app()

    class Cfg:
        length_unit = "nm"                       # the trace figure's y-axis unit
        sources = {}

        def get_unit_conversion_factor(self, _unit):
            return 1.0

    seen = []

    def stub_generate_observations(cfg, *, fig_sink=None, **kw):
        if fig_sink is not None:
            fig_sink("Ground-truth trace", None)
        return types.SimpleNamespace(x_obs=torch.zeros(1, 5), obs_data=None,
                                     t_dim=torch.linspace(0, 1, 5).unsqueeze(0), id="o", name="")

    real_gt, real_go = cli.load_and_validate_gt, orchestrator.generate_observations
    real_iv = orchestrator.infer_and_visualize
    cli.load_and_validate_gt = lambda cfg, path: []
    orchestrator.generate_observations = stub_generate_observations
    orchestrator.infer_and_visualize = lambda *a, **k: types.SimpleNamespace(
        id="i", name="", results={"ppc": {"coverage_90": 0.9}})
    cell = tmp_path / "cell.txt"
    cell.touch()                       # require_file("cell", …) runs before the (stubbed) parse
    try:
        post = types.SimpleNamespace(posterior=types.SimpleNamespace(x_obs_digest=None, truncation=None))
        # T_obs=0.1s is below T_MIN_EXP_S on purpose: record the resulting PreflightWarning instead
        # of leaking it -- `match=` would re-emit any warning that does not match, and this call is
        # not asserted to emit exactly one.
        with pytest.warns(orchestrator.PreflightWarning) as rec:
            obs, inf = orchestrator.simulated_inference(
                Cfg(), post, 0.1, cell=str(cell), fig_sink=lambda title, fig: seen.append(title))
    finally:
        cli.load_and_validate_gt = real_gt
        orchestrator.generate_observations = real_go
        orchestrator.infer_and_visualize = real_iv

    assert any("below the training range minimum" in str(w.message) for w in rec), \
        [str(w.message) for w in rec]
    assert seen == ["Ground-truth trace"], seen
    assert (obs.id, inf.id) == ("o", "i"), "the composition must return (observation, inference)"


def test_the_round_loads_its_observation_at_the_press_and_asks_at_a_new_run_refusal(monkeypatch):
    """The round loads the observation ITSELF, at the press, on the window's thread, and hands the wrapper to the stage,
    with the network it shows, always: loading is what re-hashes the file and checks its kind and width against the
    configuration, so a mismatch is said within milliseconds. A load REFUSAL is said as any refusal is, the exception
    itself, and nothing is dispatched. The stage's refusal of a new simulation set beside a saved one a setting away
    is a question, its own sentence in it: "Cancel" dispatches nothing, "Start the narrowing round" dispatches the
    same call again with the consent and the same observation, no box ticked."""
    import types
    from core import orchestrator
    from core.gui.panels.inference import tsnpe_tab as tt
    from core.gui.session import SbiSession
    from core.refusals import Refusal
    from tests._dialogs import choose
    from tests._fixtures import all_asked, forget_asked, qt_app

    qt_app()
    inf = build_inference(session=SbiSession(cfg=object(), inf_prior=_prior_stub(),
                                             posterior=_posterior_stub()))
    panel = inf.tsnpe_panel
    panel.obs_picker.key = lambda: "20260910T120000"
    sentinel = types.SimpleNamespace(id="20260910T120000", name="obs")
    sent = []
    panel.dispatch = lambda fn, *a, **k: (sent.append((fn, a, k)), True)[1]
    monkeypatch.setattr(tt, "default_store",
                        lambda: types.SimpleNamespace(load_observation=lambda cfg, ref: sentinel))
    rows = panel.form.rows
    rows["n_directions"].widget.setText("2")
    rows["hpd_level"].widget.setText("0.999")
    rows["num_runs"].widget.setText("3")
    rows["run_size_cap"].widget.set_value(8)
    panel.names.name.setText("retrain_round1")
    panel.main_pressed()
    fn, args, kwargs = sent[-1]
    assert fn is orchestrator.tsnpe_round and args[3] is sentinel, "the page must pass the LOADED observation"
    assert (kwargs["n_directions"], kwargs["level"], kwargs["num_runs"], kwargs["run_size_cap"]) == (2, 0.999, 3, 8)
    assert (kwargs["hidden_features"], kwargs["num_transforms"]) == (128, 8), "the network shown was not handed"
    assert kwargs["new_run"] is False and kwargs["provide_fig_sink"] is True and kwargs["resume"] == "auto"
    assert "store" not in kwargs, "the GUI names no store; build_app installs the default"
    assert kwargs["if_name_taken"] == "unnamed", kwargs

    sentence = "A saved simulation set one setting away exists: n_runs is 5000 there and 3 here; pass new_run=True."
    for answer, more in ((None, 0), ("Start the narrowing round", 1)):
        panel.main_pressed()                         # a refusal answers a start of its own: its question lets it go
        forget_asked()
        choose(monkeypatch, **({} if answer is None else {"words": answer}))
        before = len(sent)
        panel._refusal(Refusal(sentence, field="new_run"))
        said = all_asked()[-1]
        assert (said.title, said.sentence) == (
            "Start the narrowing round beside a saved simulation set?",
            f"{sentence} Starting now simulates this round from zero and leaves that set as it is."), said
        assert said.default == "Cancel" and len(sent) == before + more, (answer, len(sent))
    _fn, args, kwargs = sent[-1]
    assert kwargs["new_run"] is True and args[3] is sentinel

    # a load refusal dispatches NOTHING and is said as the Refusal it is
    refused = []
    panel._refusal = lambda exc: refused.append(exc)

    def _boom(cfg, ref):
        raise Refusal("Observation '20260910T120000' has conditioning width 61, but this config's "
                      "is 50.", field="observation")

    monkeypatch.setattr(tt, "default_store", lambda: types.SimpleNamespace(load_observation=_boom))
    before = len(sent)
    panel.main_pressed()
    assert len(sent) == before, "a round was dispatched with an observation that would not load"
    assert refused and refused[-1].field == "observation" and "width 61" in str(refused[-1]), refused


def test_the_tsnpe_tab_passes_a_load_bug_to_on_error_unwrapped(monkeypatch):
    """The other half of the routing: a BUG in the load (not a refusal) reaches _on_error as the bare
    exception with its traceback, so it is told as a fault. The page must not decide the kind itself --
    it passes what it caught, and the page's _on_error decides by isinstance."""
    import types
    from core.gui.panels.inference import tsnpe_tab as tt
    from core.gui.session import SbiSession
    from core.refusals import Refusal
    from tests._fixtures import qt_app

    qt_app()
    inf = build_inference(session=SbiSession(cfg=object(), inf_prior=_prior_stub(),
                                             posterior=_posterior_stub()))
    panel = inf.tsnpe_panel
    panel.obs_picker.key = lambda: "20260910T120000"
    cap, errors = {}, []
    panel.dispatch = lambda fn, *a, **k: cap.update(fn=fn, args=a, kwargs=k)
    panel._on_error = lambda exc, tb: errors.append((exc, tb))

    def _bug(cfg, ref):
        raise RuntimeError("observation.pt is not a tensor")

    monkeypatch.setattr(tt, "default_store", lambda: types.SimpleNamespace(load_observation=_bug))
    panel.main_pressed()
    assert cap == {}, "a round was dispatched with an observation that would not load"
    exc, tb = errors[-1]
    assert isinstance(exc, RuntimeError) and not isinstance(exc, Refusal)
    assert str(exc) == "observation.pt is not a tensor", "the tab must not re-phrase the exception"
    assert "Traceback" in tb and "RuntimeError: observation.pt is not a tensor" in tb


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
        # one step
        "num_runs": "Set it in the 'Batches' box in step 6, Narrowing round.",
        "run_size_cap": "Set it in the 'Simulations per batch' box in step 6, Narrowing round.",
        # the consents and the dialogs quote their controls' own text: a training on sets of recordings simulates
        # afresh at every pass, so only the narrowing round asks to start on a new simulation set
        "new_run": ("Answer 'Start the narrowing round' in the question that 'Start the narrowing round' asks in "
                    "step 6, Narrowing round."),
        # an averaged training's settings, on the Training step's form
        "trainings": "Set it in the 'Trainings to average' box in step 3, Training.",
        "wall_s": "Set it in the 'Time for each training' box in step 3, Training.",
        "pass_rows": "Set it in the 'Rows a training pass' box in step 3, Training.",
        "validation_rows": "Set it in the 'Validation rows' box in step 3, Training.",
        "max_passes": "Set it in the 'Most passes' box in step 3, Training.",
        "continue_after": ("Look at the kept trainings in step 3, Training: an average begun and not finished stands "
                           "there with its Continue."),
        "n_directions": "Set it in the 'Directions narrowed' box in step 6, Narrowing round.",
        "hpd_level": "Set it in the 'Region level' box in step 6, Narrowing round.",
        "observation": "Set it in the 'Observation' box in step 6, Narrowing round.",
        # the checks' own settings, on the Checks step's form
        "observations": "Set it in the 'Observations at each step' box in step 4, Checks.",
        "rows": "Set it in the 'Held-out rows' box in step 4, Checks.",
        # a training's seed; a check's run draws its own
        "seed": "Set it in the 'Seed' box in step 3, Training.",
        "num_iterations": "Set it in the 'Sweep rounds' box in step 2, Prior.",
        "sweep_batch": "Set it in the 'Candidates per round' box in step 2, Prior.",
        "max_sets": "Set it in the 'Stable sets to collect' box in step 2, Prior.",
        "walk_step": "Set it in the 'Random-walk step' box in step 2, Prior.",
        "stability_units": "Set it in the 'Stability test length' box in step 2, Prior.",
        "min_cluster_size": "Set it in the 'Smallest cluster' box in step 2, Prior.",
        "min_samples": "Set it in the 'Cluster density' box in step 2, Prior.",
        "hidden_features": "Set it in the 'Network width' box in step 6, Narrowing round.",
        "num_transforms": "Set it in the 'Network depth' box in step 6, Narrowing round.",
        "learning_rate": "Set it in the 'Learning rate' box in step 6, Narrowing round.",
        "stop_after_epochs": ("Set it in the 'End the fit after … epochs without improvement' box in step 6, Narrowing "
                              "round."),
        "max_num_epochs": "Set it in the 'Epoch limit' box in step 6, Narrowing round.",
        "checkpoint_every": "Set it in the 'Save the simulations every … batches' box in step 6, Narrowing round.",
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
        "frame_interval": "Set it in the 'Frame interval of every recording' box in step 5, Inference.",
        "drive_phase": "Set it in the 'Drive phase at the first frame' box in step 5, Inference.",
        "design": "Set it in the 'Design to simulate it at' box in step 5, Inference.",
        "chi_f0": "Fixed by measurement: it cannot be changed in the window.",
        "chi_freq_bounds": "Fixed by measurement: it cannot be changed in the window.",
        "experiment": "Set it in the 'Experiment for training' box in step 1, Model and options.",
        "sets": "Set it in the 'Statistic sets' box in step 1, Model and options.",
        "learned": "Set it in the 'Statistic sets' box in step 1, Model and options.",
        # a part by its name alone
        "param_value": "Set it in the 'value' box in Your own models.",
        "param_min": "Set it in the 'min' box in Your own models.",
        "param_max": "Set it in the 'max' box in Your own models.",
        "init": "Set it in the 'init' box in Your own models.",
        "x_scale": "Set it in the 'x_scale (nm)' box in Your own models.",
        "t_scale": "Set it in the 't_scale (s)' box in Your own models.",
        # the thing to correct is the file, so the sentence names no box
        "plan": "Correct the file, then choose the plan again.",
        # a kept training refused: where the kept trainings are listed, each with why it cannot be resumed
        "resume_fit": "Look at the kept trainings in step 3, Training.",
    }
    rendered = {key: gui_fields.fix_sentence(key) for key in gui_fields.CONTROL if gui_fields.fix_sentence(key)}
    differ = {key: (rendered.get(key), sentences.get(key)) for key in sorted(rendered.keys() | sentences.keys())
              if rendered.get(key) != sentences.get(key)}
    assert not differ, f"(as rendered, as written here): {differ}"
    # the budget boxes sit on the narrowing round alone, now that no check's form holds them
    assert gui_fields.CONTROL["num_runs"] == ("narrowing", "Batches")

    # (d) no window control: the settings the window does not expose, and the tool-only set
    assert gui_fields.ON_TRAINING_ALONE == set()
    assert {k for k, e in gui_fields.CONTROL.items() if e is None} == {
        "device",
        # the kind of observation, its driven recordings and the rotation: settings of today's design, which the
        # window no longer trains
        "chi_mode", "chi_n_freqs", "chi_k_pad", "chi_max_cycles", "reparam_rotate",
        # the checks' settings no form offers: what decides a check's verdict
        "min_valid", "probe_multipliers", "probe_drives", "probe_cycle_caps", "cv_max", "phase_max", "snr_min",
        "sup_min", "band_peak_window", "free_min", "captured_max", "drive_peak_window", "clarity_min",
        # today's calibration and today's other checks, which the Checks step no longer runs
        "n_cal", "cal_n_scales", "num_posterior_samples", "n_sweep", "n_worst", "top_n", "probe_seed", "probe_lengths",
        "band_repeats", "mask_num_runs", "mask_run_size", "m", "m_noise", "rel", "repeats", "chi_k_fixed",
        "n_points", "drive_t_obs", "drive_repeats", "drive_detune", "drive_strengths",
        # the choice of continuing a saved simulation set, the expected epochs and the rotation's settings: of today's
        # training, which the window no longer starts
        "resume", "expected_epochs", "fisher_m", "fisher_dz", "fisher_points",
        # today's inference, which the window no longer runs: the recording length, the recordings and the drive
        "t_obs", "recording_spont", "recording_forced", "recording_probe", "drive_amplitude", "drive_frequency",
        "chi_f0_si",
        # the frames of a call and of a batch, measured on the card for each training on sets of recordings
        "batch_frames", "call_frames",
        # the predictive check's sizes, which only the command line sets
        "draws", "predictive_observations"}
    assert gui_fields.CONTROL["resume_fit"] == "Look at the kept trainings in step 3, Training."

    # (e) the table's row names every refusal of the table; a design and the bench experiment on their own steps
    table = {key for key, entry in gui_fields.CONTROL.items() if entry == ("infer", "Recordings, grouped by drive")}
    assert table == {"recordings", "recording", "recording_condition", "recording_length", "recording_interval"}
    assert gui_fields.fix_sentence("design", here="checks") == (
        "Correct the design's file in the model's folder of experiments.")
    assert gui_fields.fix_sentence("experiment", here="infer") == (
        "Change the recordings, grouped by drive, on this page: their drives are saved as an experiment.")
    assert gui_fields.fix_sentence("recording", here="infer") == "Set it in 'Recordings, grouped by drive' on this page."


def test_the_inference_tabs_route_builder_failures_by_kind_and_no_longer_call_config_error(monkeypatch,
                                                                                            tmp_path):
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
    from core.gui.session import SbiSession
    from core.refusals import Refusal
    from tests._fixtures import all_asked, forget_asked, qt_app

    qt_app()
    inf = build_inference()
    pp = inf.prior_panel
    reached = []
    pp.dispatch = lambda fn, *a, **k: reached.append(("dispatched", fn))
    pp.bounds_picker.restore_key("master.txt")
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
        inf.session = SbiSession(draft=types.SimpleNamespace(make_config=builder, model="NADROWSKI"))
        forget_asked()
        pp.read_facts()
        assert said() == (("err", sentence), False, "Cannot start: the bounds file cannot be read."), said()
        pp._main_clicked()
        assert all_asked() == [] and reached == [] and inf.session.cfg is None

    # A bounds file that vanished between the list's reading and the press, through the REAL builder:
    # cli.make_sim_config refuses it by the input kind, and the page says so under the list.
    from core import cli, registry
    from core.config import VALID_LABELS, VALID_MODELS
    gone = str(tmp_path / "gone.txt")
    pp.bounds_picker.selected_path = lambda: gone

    def _real(bounds_path=None, *, bounds_dicts=None):
        return cli.make_sim_config("NADROWSKI", VALID_LABELS[VALID_MODELS.index("NADROWSKI")],
                                   registry.state_dep_drift("NADROWSKI"), bounds_path,
                                   bounds_dicts=bounds_dicts)

    inf.session = SbiSession(draft=types.SimpleNamespace(make_config=_real, model="NADROWSKI"))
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


def _tabs(panel):
    return [panel.figure_stack.tabText(i) for i in range(panel.figure_stack.count())]


def _settle(app):
    """Give the event loop its turn: the viewer judges the SETTLED selection one turn after an index
    change, so a refresh's passing states are never mistaken for a choice."""
    for _ in range(3):
        app.processEvents()


def test_the_chi_drive_and_band_stay_fixed_and_a_draft_of_todays_design_carries_config():
    """The χ drive amplitude and band are MEASUREMENTS (config.py's CHI_F0 and CHI_FREQ_BOUNDS), not per-run choices:
    there is no chi override, so build_prior refuses any other value seconds after Apply. Step 1 shows neither, nor the
    kind of observation, for the design it trains reads no frequency response; a draft of today's design that a chain
    applies with the frequency response carries neither, so make_sim_config takes config.py's values exactly as the
    command-line tool does. The help and the config.py comment stop inviting the edit."""
    from pathlib import Path
    from core import config
    from core.config import bounds_folder
    from core.gui.panels.inference.help_text import HELP
    from core.SBI.run_guards import _assert_chi_config_is_deliberate
    from tests._fixtures import qt_app

    qt_app()
    screen = build_inference()
    cfgp = screen.config_panel
    assert not {"chi_f0", "chi_freq_bounds", "chi_mode"} & set(cfgp.form.rows), sorted(cfgp.form.rows)
    assert cfgp.apply_quietly("NADROWSKI", {"chi_mode": True})
    draft = screen.session.draft
    assert draft is not None and draft.chi_mode is True
    assert not hasattr(draft, "chi_f0") and not hasattr(draft, "chi_freq_bounds"), draft
    assert cfgp.in_use.sentence.plain_text().startswith("Frequency response."), cfgp.in_use.sentence.plain_text()

    bounds = bounds_folder("nadrowski") / "master.txt"
    if bounds.exists():
        cfg = draft.make_config(str(bounds))
        assert cfg.chi_f0 == config.CHI_F0 and tuple(cfg.chi_freq_bounds) == tuple(config.CHI_FREQ_BOUNDS)
        _assert_chi_config_is_deliberate(cfg)             # raises on any other band or amplitude

    # The texts that used to invite the edit say the values are fixed by measurement.
    for key in ("chi_f0", "chi_range"):
        assert "config.py" in HELP[key] and "measurement" in HELP[key].lower(), (key, HELP[key])
    src = Path(config.__file__).read_text(encoding="utf-8")
    assert "TUNABLE per config in the Config tab" not in src, "config.py's CHI_F0 comment is stale"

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


def _prior_step(*, chi=False):
    """The inference screen with its first step applied, Nadrowski with the kind of observation ``chi`` names, as a
    chain of today's design applies it, and its second step, not shown: the build view, the master bounds file
    selected, a name typed and the facts read."""
    from tests._fixtures import qt_app
    qt_app()
    screen = build_inference()
    first = screen.config_panel
    assert first.apply_quietly("NADROWSKI", {"chi_mode": chi})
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
def test_each_setting_of_a_build_says_its_rule_greys_the_build_and_refuses_the_press_alike(key, typed, line, store):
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
    from tests._fixtures import _nad_cfg, _prior_artifact, build_window, qt_app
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
    _prior_artifact(store, _nad_cfg(), name="saved_one")
    assert shown(page, first) == "build", "a later show chose the view again"
    second = build_window()
    shown_off_screen(second, 1300, 820)
    page = second.part("inference").prior_panel
    assert page.view == "build" and shown(page, second) == "saved"
    assert page.foot.main_button.text() == "&Load this prior"
    assert page.switch_button.text() == "&Build a new prior instead…"
    page.switch_button.click()
    assert shown(page, second) == "build", "a later show chose the view again"


def test_a_remembered_file_gone_shows_no_selection_and_says_so(store, typed_listed):
    """The bounds file that came into use last is put back as the choice of the folder its model is configured from
    (the typed model's twin's) once step 1 applies that model, said to be kept from last time; one no longer in the
    folder is selected not at all, never the first file, and the page says it has gone. Another model applied says
    nothing of it."""
    from core.gui import settings as st
    from core.gui.remembered import SETS_BOUNDS_KEY, SETS_MODEL_KEY
    from tests._fixtures import TYPED_MODEL, qt_app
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


def test_a_saved_view_says_whether_no_prior_is_saved_or_none_is_chosen(store):
    """The saved view with no prior saved says so and how to make one; with priors saved and none chosen it asks for
    one; either greys the load with its own words."""
    from tests._fixtures import _nad_cfg, _prior_artifact
    screen, page = _prior_step()
    page.show_view("saved")
    assert page.foot.reason.text() == "Cannot start yet: no prior is saved yet."
    assert any(row.sentence.plain_text() == "Error. No prior is saved yet: build one with 'Build a new prior "
               "instead…'." for row in page.foot.facts.rows())
    _prior_artifact(store, _nad_cfg(), name="saved_one")
    page.prior_picker.refresh()
    page.redraw()
    assert page.prior_picker.key() == "" and page.foot.reason.text() == "Cannot start yet: no saved prior is chosen."


def test_with_no_model_applied_the_prior_page_is_blocked_first(store):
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


def test_with_no_model_applied_a_saved_prior_is_compared_with_no_bounds_file(store):
    """With no model applied the bounds list selects no file, so a saved prior chosen is compared with none: the facts
    are the need for a model first and the simulation sets made with the prior, and none says what it was built on or
    names a bounds file selected. What it was built on stands under the list of saved priors."""
    from tests._fixtures import _nad_cfg, _prior_artifact, qt_app
    qt_app()
    saved = _prior_artifact(store, _nad_cfg(), name="saved_one").id
    page = build_inference().prior_panel
    page.show_view("saved")
    page.prior_picker.refresh()
    page.prior_picker.restore_key(saved)
    page.read_facts()
    facts = [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]
    assert facts[0] == ("lock", "Blocked. Needs a model: apply one in step 1, Model and options."), facts
    assert facts[1] == ("info", "Information. No saved simulation set was made with this prior."), facts
    assert not [said for _kind, said in facts if "Built on" in said or "bounds file selected" in said], facts
    assert page.prior_line.plain_text().endswith("built on master.txt."), page.prior_line.plain_text()


def test_a_bounds_file_waiting_is_no_file_selected_for_a_saved_prior(store):
    """A bounds file that waits is no file selected: before step 1 is applied the list selects nothing, so a saved prior
    chosen is compared with none, whether the file waits because a plan holds it for a model not yet applied or because
    it was remembered from last time with the prior. Neither says what the prior was built on or names a bounds file
    selected."""
    from core.gui import remembered
    from tests._fixtures import _nad_cfg, _prior_artifact, qt_app

    def said(page):
        page.read_facts()
        return [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]

    def compares(facts):
        return [line for _kind, line in facts if "Built on" in line or "bounds file selected" in line]
    qt_app()
    saved = _prior_artifact(store, _nad_cfg(), name="saved_one").id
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


def test_a_load_reads_none_of_the_seven_settings(store):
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
    from core import orchestrator
    fn, args, kwargs = sent[-1]
    assert fn is orchestrator.build_prior and args[1:] == ("p1", False)
    knobs = {"num_iterations", "sweep_batch", "max_sets", "walk_step", "stability_units", "min_cluster_size",
             "min_samples", "name", "note"}
    assert not knobs & set(kwargs), sorted(knobs & set(kwargs))
    assert kwargs["provide_fig_sink"] is True and kwargs["on_result"] == page._on_prior
    assert page.problems() == {}


@pytest.mark.parametrize("chi, name, reads", [
    (True, "master.txt", "With the kind of observation applied in step 1, a posterior trained on it reads: a frequency "
                         "response."),
    (False, "master.txt", "With the kind of observation applied in step 1, a posterior trained on it reads: a "
                          "spontaneous recording and one driven recording."),
    (False, "master_spont.txt", "With the kind of observation applied in step 1, a posterior trained on it reads: a "
                                "spontaneous recording only."),
])
def test_what_the_bounds_file_is_is_said_under_its_list(chi, name, reads, store):
    """Under the list, as the file is read: its parameters, the model's and the scales, named in the file's order;
    whether it has a forcing section; and how a posterior trained on it reads, from the configuration built on it, built
    again when step 1 is applied again."""
    screen, page = _prior_step(chi=not chi)
    page.bounds_picker.restore_key(name)
    page.read_facts()
    assert screen.config_panel.apply_quietly("NADROWSKI", {"chi_mode": chi})
    page.read_facts()
    said = page.file_line.plain_text()
    if name == "master.txt":
        assert said.startswith("13 parameters: 10 of the model (k, lam, f_max, tau, tau_c, s, delta_E, beta, n, temp) "
                               "and 3 scales (x_scale, t_scale, f_scale). It has a forcing section. "), said
    else:
        assert "It has no forcing section." in said, said
    assert said.endswith(reads) and page.file_line.isVisibleTo(page)


@pytest.mark.parametrize("line, said", [
    ("k in (a, b)", "The bounds file cannot be used. The limits of k must both be numbers."),
    ("k in (5, 1)", "The bounds file cannot be used. The lower limit of k, 5, must be less than its upper limit, 1."),
    ("k in (2, 2)", "The bounds file cannot be used. The lower limit of k, 2, must be less than its upper limit, 2."),
], ids=["no numbers", "crossed", "equal"])
def test_a_malformed_bounds_file_is_refused_beside_the_list(line, said, tmp_path, store):
    """The page reads the file as it stands and holds the limits it gives to the rule the limits typed by hand are held
    to, before the builder, which refuses a line it cannot read: the first broken is said under the list, in the page's
    own words, as an "Error." that greys the build, and nothing raises. Ticked, the limits typed by hand start from the
    file, the line it could not read blank, and say so under the tick; another file mends both."""
    screen, page = _prior_step()
    master = (Path(page.bounds_picker.base_path) / "master.txt").read_text(encoding="utf-8")
    (tmp_path / "broken.txt").write_text(master.replace("k in (0.01, 5)", line), encoding="utf-8")
    (tmp_path / "good.txt").write_text(master, encoding="utf-8")
    page.bounds_picker.repoint(tmp_path, "broken.txt")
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
    assert _line_of(page, "bounds") == ("", "") and page.foot.main_button.isEnabled(), page.foot.reason.text()
    import os
    good = tmp_path / "good.txt"
    good.write_text(master.replace("k in (0.01, 5)", line), encoding="utf-8")
    os.utime(good, ns=(good.stat().st_atime_ns, good.stat().st_mtime_ns + 10 ** 9))   # written since it was read
    page.read_facts()
    assert _line_of(page, "bounds") == ("err", said), "a file written since it was read was not read again"


def test_a_bounds_line_the_reader_cannot_read_is_refused_beside_the_list_in_the_readers_words(tmp_path, store):
    """A line of a parameter section that holds no parameter with its limits is refused by the bounds file's reader,
    naming the line, and the page says that refusal under the list, as an "Error." that greys the build: the file was
    used as though the line were not there, a parameter short. A line that holds a parameter with limits no rule
    allows is said in the page's own words before the configuration is built (the test above)."""
    screen, page = _prior_step()
    master = (Path(page.bounds_picker.base_path) / "master.txt").read_text(encoding="utf-8")
    (tmp_path / "broken.txt").write_text(master.replace("k in (0.01, 5)", "k 0.01 5"), encoding="utf-8")
    page.bounds_picker.repoint(tmp_path, "broken.txt")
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


def test_typed_limits_survive_a_switch_and_go_with_another_file(store):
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
    assert screen.config_panel.apply_quietly("NADROWSKI", {"reparam_rotate": True})
    assert page.bounds_grid._rows[("PARAM", "k")].hi.value_or_none() == 5.0


def test_a_press_after_a_typed_limit_is_edited_hands_the_run_the_limits_on_the_screen(store):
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


def test_a_comma_in_a_typed_limit_is_refused_in_the_fields_own_words(store):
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


def test_too_many_directions_are_refused_as_they_are_typed(monkeypatch):
    """The round's rows are judged as they are typed, in the window's words under each field, by the engine's own rules,
    and greys the start: directions more than the model's parameters ("At most 13: the model has 13 parameters."), and
    fewer than 1; a region level outside (0, 1); a blank budget. At the press each is refused with the stage's own
    sentence, naming its default, before the observation is loaded, and nothing is dispatched. A TYPED 0 in the
    simulations per batch is automatic."""
    import types
    from core import config, orchestrator
    from core.gui import fields as gui_fields
    from core.gui.panels.inference import tsnpe_tab as tt
    from core.gui.session import SbiSession
    from core.refusals import Refusal
    from core.SBI import truncate as _tr
    from tests._fixtures import qt_app

    qt_app()
    cfg = types.SimpleNamespace(params_dict={f"p{at}": None for at in range(10)},
                                rescale_params={f"s{at}": None for at in range(3)})
    inf = build_inference(session=SbiSession(cfg=cfg, inf_prior=_prior_stub(), posterior=_posterior_stub()))
    panel = inf.tsnpe_panel
    panel.obs_picker.key = lambda: "20260910T120000"
    panel.names.name.setText("retrain_round1")

    def _never(cfg, ref):
        raise AssertionError("the observation was loaded before the boxes were read")

    monkeypatch.setattr(tt, "default_store", lambda: types.SimpleNamespace(load_observation=_never))
    sent, refused = {}, []
    panel.dispatch = lambda fn, *a, **k: sent.update(fn=fn, args=a, kwargs=k)
    panel._refusal = lambda exc: refused.append(exc)
    rows = panel.form.rows

    def typed(**boxes):
        rows["n_directions"].widget.setText(str(_tr.DEFAULT_N_DIRECTIONS))
        rows["hpd_level"].widget.setText(str(_tr.DEFAULT_HPD))
        rows["num_runs"].widget.setText("3")
        rows["run_size_cap"].widget.set_value(8)
        for name, text in boxes.items():
            rows[name].widget.setText(text) if name != "run_size_cap" else rows[name].widget.field.setText(text)
        panel.redraw()

    typed(n_directions="14")
    line = rows["n_directions"].line
    assert (line.kind, line.words) == ("err", "At most 13: the model has 13 parameters."), (line.kind, line.words)
    assert panel.foot.reason.text() == "Cannot start yet: a setting cannot be used."
    typed(n_directions="13")
    assert not rows["n_directions"].line.says() and panel.foot.main_button.isEnabled(), panel.foot.reason.text()
    for boxes, field, under, rule, default in (
            ({"num_runs": "0"}, "num_runs", "Batches must be at least 1.", "must be at least 1; got 0",
             config.TRAINING_NUM_RUNS),
            ({"num_runs": ""}, "num_runs", "Batches is blank.", "is blank", config.TRAINING_NUM_RUNS),
            ({"run_size_cap": ""}, "run_size_cap", "Simulations per batch is blank.", "is blank",
             config.TRAINING_RUN_SIZE),
            ({"hpd_level": ""}, "hpd_level", "Region level is blank.", "is blank", _tr.DEFAULT_HPD),
            ({"hpd_level": "1"}, "hpd_level", "Region level must be greater than 0 and less than 1.",
             "between 0 and 1", _tr.DEFAULT_HPD),
            ({"n_directions": ""}, "n_directions", "Directions narrowed is blank.", "is blank",
             _tr.DEFAULT_N_DIRECTIONS),
            ({"n_directions": "0"}, "n_directions", "Directions narrowed must be at least 1.",
             "must be at least 1; got 0", _tr.DEFAULT_N_DIRECTIONS)):
        typed(**boxes)
        line = rows[field].line
        assert (line.kind, line.words) == ("err", under), (boxes, line.kind, line.words)
        assert not panel.foot.main_button.isEnabled(), boxes
        sent.clear()
        refused.clear()
        panel.main_pressed()
        assert sent == {}, f"a round was dispatched with {boxes}: {sent}"
        assert len(refused) == 1 and isinstance(refused[0], Refusal), (boxes, refused)
        e = refused[0]
        assert e.field == field and rule in str(e), (boxes, e.field, str(e))
        assert f"(default {default})" in str(e), str(e)
        assert gui_fields.label(field) in gui_fields.fix_sentence(e.field, here="narrowing")

    # in rule: the loaded observation and the read values travel; a typed 0 cap is automatic
    sentinel = types.SimpleNamespace(id="20260910T120000", name="obs")
    monkeypatch.setattr(tt, "default_store",
                        lambda: types.SimpleNamespace(load_observation=lambda cfg, ref: sentinel))
    typed(run_size_cap="0")
    sent.clear()
    refused.clear()
    panel.main_pressed()
    assert refused == [] and sent["fn"] is orchestrator.tsnpe_round, (refused, sent)
    k = sent["kwargs"]
    assert k["run_size_cap"] == 0, "a TYPED 0 is automatic; only a blank is refused"
    assert k["level"] == _tr.DEFAULT_HPD and k["num_runs"] == 3 and sent["args"][3] is sentinel, sent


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
    for key in ("observation", "hpd_level", "n_directions", "num_runs", "run_size_cap", "hidden_features",
                "num_transforms", "learning_rate", "stop_after_epochs", "max_num_epochs", "checkpoint_every"):
        assert page.form.rows[key].label_text() == gui_fields.label(key), key
        assert repr(gui_fields.label(key)) not in src, (
            f"TSNPEPanel.__init__ still names its {key!r} row by the literal {gui_fields.label(key)!r}")


def test_the_window_says_recording_length_and_operating_points():
    """On the tier-1 box T is also temperature, so the help that says what an operating point is names the recording
    length T_obs wherever it pairs it with t_scale: the training batches'. The recording length of today's design has no
    row of the window's any longer, so no label of it is shown."""
    from core.gui import fields as gui_fields
    from core.gui.panels.inference.help_text import HELP
    assert gui_fields.CONTROL["t_obs"] is None
    assert "(t_scale, T_obs)" in HELP["num_runs"]
    assert "(t_scale, T)" not in HELP["num_runs"]


def test_every_help_entry_of_parameter_inference_stands_beside_a_control_or_is_kept_by_name():
    """Help lists every entry of parameter inference's help, so an entry whose control has gone tells a person of a
    setting the window no longer has, or no longer has as the entry says it. Each entry is read beside a control by a
    page of parameter inference, or is one of the few kept by name, whose words are still true, until each setting
    gains a help panel of its own."""
    from core.gui.panels.inference.help_text import HELP
    kept = {"bounds", "chi_f0", "chi_range", "units_mode", "units_text"}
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


def test_every_identity_entry_has_an_on_screen_name():
    """STANDING. Every entry of a saved simulation set's identity, for each kind of observation, is ``model`` or stands
    in exactly one row of the table of its names on screen, and no row names an entry the identity does not hold: an
    entry added to the identity without a name on screen fails here. Each row names where a person changes it, a step of
    the window or none."""
    from core.artifacts.identity import SimulationIdentity
    from core.gui import fields as gui_fields, keys
    from tests._fixtures import _nad_cfg, prior_stub
    entries = set()
    for chi in (False, True):
        entries |= set(SimulationIdentity.from_cfg(_nad_cfg(chi_mode=chi), prior_stub(), 8, 3).to_dict())
    named = [key for row in gui_fields.IDENTITY_ROWS for key in row[0]]
    assert len(named) == len(set(named)), "an entry stands in two rows"
    assert set(named) | {"model"} == entries and "model" not in named, (
        sorted(entries - set(named) - {"model"}), sorted(set(named) - entries))
    assert all(place in {step.key for step in keys.STEPS} | {""} and shown for _keys, shown, place in
               gui_fields.IDENTITY_ROWS)


@pytest.mark.parametrize("fields, lines", [
    ([("n_runs", 10000, 4000)], ["Batches: 10,000 here, 4,000 in this set"]),
    ([("run_size", 2048, 1024)], ["Simulations per batch: 2,048 here, 1,024 in this set"]),
    ([("prior_fingerprint", "f_held", "f_gone")],
     ["Prior: retrain_prior here, a prior no longer in Records in this set"]),
    ([("param_keys", ["k", "x_scale"], ["k", "t_scale"]), ("nd_lows", [0.1], [0.2])],
     ["Bounds file: parameters: k, x_scale here, k, t_scale in this set"]),
    ([("nd_lows", [0.1, 0.2, 0.3], [0.1, 0.25, 0.3]), ("nd_highs", [1.0, 2.0, 3.0], [1.0, 2.5, 3.0]),
      ("rescale_lows", [1.0, 2.0], [1.5, 2.0])],
     ["Bounds file: limits of the_second_parameter_whose_name_is_long_enough_to_be_cut_in_a_list: 0.2 to 2 here, 0.25 "
      "to 2.5 in this set", "Bounds file: lower limit of x_scale: 1 here, 1.5 in this set"]),
    ([("nd_highs", [1.0, 2.0, 3.0], [1.0, 2.0, 4.0])], ["Bounds file: upper limit of eta: 3 here, 4 in this set"]),
    ([("spontaneous_only", True, False)], ["Bounds file: forcing section: none here, one in this set"]),
    ([("chi_mode", True, False), ("mode", "chi", "forced")],
     ["Kind of observation: a frequency response here, a spontaneous recording and one driven recording in this set"]),
    ([("chi_mode", True, False)],
     ["Kind of observation: a frequency response here, not a frequency response in this set"]),
    ([("chi_k_pad", 12, None)], ["Slots for driven recordings: 12 here, none in this set"]),
    ([("chi_max_cycles", 6.0, 4.5)], ["Lock-in limit: 6 here, 4.5 in this set"]),
    ([("reparam_rotate", True, False)], ["Rotation: on here, off in this set"]),
    ([("units_sha256", "a" * 64, "b" * 64), ("dt_exp", -3.0, -2.0), ("t_max_exp", 1.0, 2.0)],
     ["Units: the units in use here are not those of this set"]),
    ([("dt_nd_min", 0.001, 0.002), ("n_grid", 300000, 250000)],
     ["Time grid: smallest step 0.001 here, smallest step 0.002 in this set; 300,000 points here, 250,000 points in "
      "this "
      "set"]),
    ([("t_scale_bounds", [0.1, 1.0], [0.1, 2.0]), ("steady_idx", 500, 400)],
     ["Time grid: t_scale from 0.1 to 1 here, t_scale from 0.1 to 2 in this set; steady part from point 500 here, "
      "steady "
      "part from point 400 in this set"]),
    ([("log_params", ["k", "eta"], [])], ["Parameters on a logarithmic range: k, eta here, none in this set"]),
    ([("chi_f0", 0.15, 0.2)], ["Drive amplitude in training: 0.15 here, 0.2 in this set"]),
    ([("chi_freq_bounds", [0.03, 0.3], [0.05, 0.3])], ["Frequency band in training: 0.03 to 0.3 here, 0.05 to 0.3 in "
                                                       "this set"]),
    ([("truncation", None, {"level": 0.95})], ["Made by a narrowing round: a training never continues it."]),
    ([("device", "cuda", "cpu"), ("dtype", "torch.float64", "torch.float32")],
     ["This computer: made on the processor"]),
    ([("device", "cpu", "cuda")], ["This computer: made on the graphics card"]),
    ([("dtype", "torch.float64", "torch.float32")],
     ["This computer: made with numbers of another precision (torch.float32)"]),
    ([("format", 3, 2), ("summary_flags", ["a"], ["a", "b"]), ("feature_set_version", 5, 4)],
     ["Made by another version of PRISM"]),
    ([("chi_layout", "v2", "v1")], ["Made by another version of PRISM"]),
    ([("model", "NADROWSKI", "HOPF")], []),
    ([], ["No setting differs: its folder was renamed by hand, so a training does not find it."]),
    ([("an_entry_of_a_later_version", 1, 2)], ["an_entry_of_a_later_version: 1 here, 2 in this set"]),
    ([("chi_f0", 0.1234567, 0.1234568), ("dt_nd_min", 0.001, 2.0)],
     ["Time grid: smallest step 0.001 here, smallest step 2 in this set",
      "Drive amplitude in training: 0.1234567 here, 0.1234568 in this set"]),
    ([("reparam_rotate", True, False), ("chi_k_pad", 12, 8), ("n_runs", 10000, 4000),
      ("prior_fingerprint", "f_other", "f_held")],
     ["Batches: 10,000 here, 4,000 in this set", "Prior: other_prior here, retrain_prior in this set",
      "Slots for driven recordings: 12 here, 8 in this set", "Rotation: on here, off in this set"]),
], ids=["batches", "simulations per batch", "the prior", "the parameters", "limits by their parameters",
        "an upper limit",
        "the forcing section", "the kind of observation", "the frequency response alone", "the slots",
        "the lock-in limit",
        "the rotation", "the units", "the time grid's step and points", "the time grid's scale and steady part",
        "the logarithmic range", "the drive amplitude", "the frequency band", "a narrowing round", "the computer",
        "the computer, the other way", "the precision", "another version", "another version, by the layout",
        "another model", "a folder renamed", "an entry no row names", "a fraction to its last digit",
        "the rows' order"])
def test_the_differences_read_by_their_on_screen_names(fields, lines):
    """What a saved simulation set differs in, each entry of its identity by its row's name on screen and in the rows'
    order: a number grouped, a fraction to its last digit and a whole one without its ".0", a list compared entry by
    entry and only the entries that differ said, a limit named by its
    parameter and never cut short, a prior by its label in Records or as no longer there, the units with their times and
    the time grid's entries each in one line, another version of PRISM said once, another model said nothing of, and a
    set that differs in nothing said to be a folder renamed by hand."""
    from core.gui import fields as gui_fields
    labels = {"f_held": "retrain_prior", "f_other": "other_prior"}
    names = ["k", "the_second_parameter_whose_name_is_long_enough_to_be_cut_in_a_list", "eta", "x_scale", "t_scale"]
    said = gui_fields.difference_lines([{"field": key, "mine": mine, "theirs": theirs} for key, mine, theirs in fields],
                                       prior_label=labels.get, param_keys=names)
    assert list(said) == lines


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


def test_each_identity_row_names_the_step_where_its_settings_are_changed():
    """The step an identity row names, where a person changes its entries, is a step where the window's control for those
    settings stands in the table of controls: the batches and the simulations per batch, which a check's form shows too,
    name the narrowing round, the one run of the window that keeps a simulation set; a row whose entries no person
    changes in the window names none: the kind of observation, its slots, its lock-in limit and the rotation, settings
    of today's design, which the window no longer trains."""
    from core.gui import fields as gui_fields
    control_of = {"Batches": "num_runs", "Simulations per batch": "run_size_cap", "Prior": "prior",
                  "Bounds file": "bounds", "Bounds file: forcing section": "bounds", "Time grid": "bounds",
                  "Units": "units"}
    seen = set()
    for _keys, shown, step in gui_fields.IDENTITY_ROWS:
        if shown not in control_of:
            assert step == "", (shown, step)
            continue
        seen.add(shown)
        place = gui_fields.CONTROL[control_of[shown]][0]
        assert step == ("narrowing" if shown in ("Batches", "Simulations per batch") else place), (shown, step, place)
        assert step in (place if isinstance(place, tuple) else (place,)), (shown, step, place)
    assert seen == set(control_of), set(control_of) - seen


def test_no_string_of_a_rebuilt_page_names_an_old_tab(tmp_path, monkeypatch):
    """STANDING. No string the four rebuilt pages show names a place of the old pages, a tab by its old name or the
    word "tab": every widget's words and tips in each view, with records held and saved, a posterior from a narrowing
    round listed and selected, and the Checks page; every question and refusal the
    Training page asks, as they are asked; every fix sentence a refusal on the page gives; and every string the modules
    that make the four pages, the checks' pages and their facts hold, which is every question's and fact's words,
    whether or not a state here shows it. The scan is held to finding the old words where they are planted, so that a
    walk that reads nothing fails here too."""
    import re as _re
    from core import orchestrator
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.gui import fields as gui_fields
    from core.gui.session import SbiSession
    from core.refusals import FIELDS, Refusal
    from tests._fixtures import _nad_cfg, _posterior_artifact, _prior_artifact, build_window, qt_app, todays_draft
    from tests._runs import StandIn, turn_until
    from tests._dialogs import all_asked, choose
    from core.gui.run.controller import controller
    from core.SBI import reparam, set_average, set_records, truncate
    from core.SBI.training_checkpoint import bijection_probe
    from tests._fixtures import install_draft, sets_draft, typed_cfg
    app = qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        screen = window.part("inference")
        window.go_to("inference", "model")
        screen.new_draft(todays_draft())  # step 1 applied as a chain of today's design applies it
        cfg = _nad_cfg()
        prior = default_store().load_prior(cfg, _prior_artifact(default_store(), cfg, name="retrain_prior").id)
        count = len(cfg.params_dict) + len(cfg.rescale_params)
        probe = bijection_probe(reparam.build_inferred_bijection(cfg, log_params=[]), count)
        region = truncate.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], n_latent=count, V=None, probe=probe,
                                           x_obs_digest="d" * 16)
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior)
        screen.refresh_gates()
        pages = (screen.config_panel, screen.prior_panel, screen.posterior_panel, screen.validate_panel,
                 screen.infer_panel, screen.tsnpe_panel)
        window.go_to("inference", "training")
        screen.posterior_panel.show_view("load")
        screen.posterior_panel.read_facts()             # no posterior saved yet: what the load view says then
        seen = _on_screen(screen.posterior_panel)
        assert "Error. No posterior is saved yet: start a training with 'Set up a training instead…'." in seen
        narrowed = _posterior_artifact(default_store(), cfg, name="round1", amortized=False, region=region,
                                       parents={"prior": prior.id}).id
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
        made = _prior_artifact(default_store(), set_records.twin_config(typed), name="retrain_prior_sets").id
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
    assert len(held) > 400 and ("core.gui.step_facts", "Start a new training?") in held, len(held)
    assert [(name, words) for name, words in held if OLD_PLACES.search(words)] == []


#: A sentence the walk must find, or it read nothing of the load view: its record's line.
NARROWED_HELD = "From a narrowing round around an observation no longer in Records."


def _refusal_keys(*names) -> set:
    """Every refusal key the stage functions ``names`` of the orchestrator, of the diagnostics or of the sets of
    recordings can give before they spend, read off the engine's own text: a key handed as ``field=`` to anything (a
    field of None is no key), or as the first argument of a ``require_`` rule, in each function and in every function of
    those modules or method of the store it calls, and in theirs, as far as the calls go."""
    import ast
    import inspect
    from core import experiments, orchestrator
    from core.artifacts import store as store_module
    from core.diagnostics import ablation, identifiability, probes, sbc
    from core.SBI import (set_average, set_calibration, set_checks, set_fit_state, set_inference, set_pass_rule,
                          set_predictive, set_records, set_rounds, set_training)
    trees = {}
    for module in (orchestrator, store_module, ablation, identifiability, probes, sbc, set_average, set_training,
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
    Training page starts the averaged training, the average of saved trainings, the load of a posterior on sets of
    recordings and the continuing of a narrowing round's average; a posterior of today's design it only loads, which
    refuses only the posterior, its consent and its prior. The Inference page writes its table's bench experiment and
    starts the inference on sets of recordings, of recordings or of a simulated cell at a design, and the predictive
    check of an observation, whose sizes it hands at the stage's own. The key set read is held to the keys each stage is
    known to give, so that a walk that reads too little fails here too."""
    from core.gui import fields as gui_fields
    from core.refusals import FIELDS
    built = _refusal_keys("build_prior")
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
    from tests._fixtures import step_pages
    narrowed = _refusal_keys("tsnpe_round")
    assert {"n_directions", "hpd_level", "num_runs", "run_size_cap", "hidden_features", "num_transforms",
            "learning_rate", "stop_after_epochs", "max_num_epochs", "checkpoint_every", "name", "observation",
            "new_run", "posterior", "prior"} <= narrowed, sorted(narrowed)
    assert {step for _file, step in step_pages().values()} == {"model", "prior", "training", "checks", "infer",
                                                               "narrowing"}, "a page whose stage is not read here"
    # The design a check is read at and the pass rule's sizes, which the Checks page hands its stage itself, never typed;
    # and the sizes of the predictive check of an observation, which the Inference page hands at the stage's own.
    unoffered = {"design", "draws", "predictive_observations"}
    # The rotation's settings, which the narrowing round hands its stage at the stage's own usual value: no form offers
    # them since the Training step trains on sets of recordings.
    rotation = {"fisher_m", "fisher_dz", "fisher_points"}
    for step, keys_ in (("prior", built), ("training", trained), ("checks", checked), ("infer", inferred),
                        ("narrowing", narrowed)):
        assert keys_ <= set(FIELDS), sorted(keys_ - set(FIELDS))
        silent = sorted(key for key in keys_ - unanswered - (unoffered if step in ("checks", "infer") else set())
                        - (rotation if step == "narrowing" else set())
                        if not gui_fields.fix_sentence(key, here=step))
        assert silent == [], (step, silent)


def test_the_gui_control_table_matches_the_tabs_labels():
    """The control table's pin. fields.CONTROL is where a refusal learns which box to name ("Set it
    in the 'Posterior draws' box in step 5, Inference."), and the panels build their
    rows FROM it (label(key)), so the two cannot drift -- this reads back the form rows shown at every
    place the table names and checks that each (place, label) entry is a label shown there. The rows
    are read the way Qt holds them: the QLabel inside each help_label holder (help_badge.py), or the
    plain QLabel of a row added without help text, compared against labels.pretty_gui(label), which is
    what the holder was given. Every place is read off a built MainWindow: the window moves there, and
    the rows read are those of the panel it then shows -- a step's page -- or, for Your own models, those
    of the whole part with its builder, which has one variable declared and its parameter detected,
    because four of the boxes it names exist only then. So a place that shows another place's panel,
    two steps' pages swapped among them, fails here, as does an entry that names the wrong place. The
    labels are held as one literal, the words each row shows today, so a row reworded in the table and
    on its page together is still seen as a change of what a person reads. And every control a sentence
    entry quotes -- a tick box, a list's row, a name or note box, 'Name', the Save button beside the Save box --
    is shown in the panel the window shows at each place its sentence names, so a page that rewords or
    moves it leaves no sentence pointing at words that are not there.
    Step 5 is read after a stub config is set in place (``install_config``); its rows stand whatever configuration is
    in use, those of both its modes among the form's rows.

    The second half: the Inference page's registered rows are named by the table, through their field keys, never by a
    literal that happens to match today."""
    from PySide6.QtWidgets import QAbstractButton, QFormLayout, QLabel
    from core.gui import fields as gui_fields, keys
    from core.gui.panels.inference.infer_tab import InferPanel
    from core.gui.widgets.field_row import LabeledFieldRow
    from core.Helpers import labels
    from tests._fixtures import code_only, qt_app

    def shown(panel) -> list:
        out = [row.label.text() for row in getattr(getattr(panel, "form", None), "rows", {}).values()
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
    # The model builder's init row exists once per declared variable and its value/min/max boxes once
    # per detected parameter (the control table names all four), so a freshly built builder shows
    # none of them: declare one variable and detect its parameter before reading the part back. The
    # parameter row's boxes are captioned inside a LabeledFieldRow, not a form row, so read those
    # captions too.
    mb = window.part("models").builder
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-k*x")
    mb._detect_params()
    steps = {step.key for step in keys.STEPS}

    def at(name):
        """The panel the window shows at the place ``name`` once it has moved there; Your own models whole."""
        part, page = ("inference", name) if name in steps else (*name.split("/"),) if "/" in name else (name, None)
        window.go_to(part, page)
        now = window.current_place()
        assert now[0] == part and page in (None, now[1]), (name, now)
        top = window.part(part)
        if part == "models":
            return top
        in_sight = [panel for panel in top.panels() if panel.isVisibleTo(top)] if hasattr(top, "panels") else [top]
        assert len(in_sight) == 1, (name, in_sight)
        return in_sight[0]

    def read(name) -> list:
        """The labels shown at the place ``name`` once the window has moved there."""
        panel = at(name)
        if name == "models":
            return shown(panel) + [lab.text() for row in panel.findChildren(LabeledFieldRow)
                                   for lab in row.findChildren(QLabel)]
        return shown(panel)

    tuples = {k: e for k, e in gui_fields.CONTROL.items() if isinstance(e, tuple)}
    assert tuples, "the control table has no (place, label) entries"
    for key in ("recordings", "frame_interval", "design", "drive_phase"):
        assert key in tuples, f"{key} must be a (place, label) entry so the read-back covers the Inference page's rows"
    # No exemptions: every entry is read back at its place.
    seen, missing = {}, []
    for key, (place, text) in tuples.items():
        for name in (place if isinstance(place, tuple) else (place,)):   # a box may stand at several places
            if name not in seen:
                seen[name] = read(name)
            if labels.pretty_gui(text) not in seen[name]:
                missing.append((key, name, text))
    assert not missing, f"CONTROL names labels no place shows: {missing}\nshown: {seen}"
    # the labels, as the window shows them today
    labels_today = {
        "num_runs": "Batches", "run_size_cap": "Simulations per batch",
        "n_directions": "Directions narrowed", "hpd_level": "Region level", "observation": "Observation",
        "num_iterations": "Sweep rounds", "sweep_batch": "Candidates per round",
        "max_sets": "Stable sets to collect", "walk_step": "Random-walk step",
        "stability_units": "Stability test length", "min_cluster_size": "Smallest cluster",
        "min_samples": "Cluster density", "hidden_features": "Network width", "num_transforms": "Network depth",
        "learning_rate": "Learning rate", "stop_after_epochs": "End the fit after … epochs without improvement",
        "max_num_epochs": "Epoch limit", "checkpoint_every": "Save the simulations every … batches",
        "trainings": "Trainings to average", "wall_s": "Time for each training", "pass_rows": "Rows a training pass",
        "validation_rows": "Validation rows", "max_passes": "Most passes",
        "bounds": "Bounds file", "cell": "Cell file", "units": "Units", "model": "Model",
        "prior": "Saved prior", "posterior": "Saved posterior",
        "n_samples": "Posterior draws", "observation_name": "Name of the observation",
        "recordings": "Recordings, grouped by drive", "recording": "Recordings, grouped by drive",
        "recording_condition": "Recordings, grouped by drive", "recording_length": "Recordings, grouped by drive",
        "recording_interval": "Recordings, grouped by drive", "frame_interval": "Frame interval of every recording",
        "design": "Design to simulate it at", "drive_phase": "Drive phase at the first frame",
        "experiment": "Experiment for training",
        "sets": "Statistic sets", "learned": "Statistic sets",
        "param_value": "value", "param_min": "min", "param_max": "max", "init": "init", "x_scale": "x_scale (nm)",
        "t_scale": "t_scale (s)",
        "observations": "Observations at each step", "rows": "Held-out rows", "seed": "Seed",
    }
    said = {key: text for key, (place, text) in tuples.items()}
    differ = {key: (said.get(key), labels_today.get(key)) for key in sorted(said.keys() | labels_today.keys())
              if said.get(key) != labels_today.get(key)}
    assert not differ, f"(in the table, as written here): {differ}"
    # every control a sentence entry quotes, at each place its sentence names
    quoted = (
        ("accept_other_observation", "infer", "Run inference"),
        ("new_run", "narrowing", "Start the narrowing round"),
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
    for key in ("cell", "n_samples", "observation_name", "recordings", "frame_interval", "design", "drive_phase"):
        assert page.form.rows[key].label_text() == gui_fields.label(key), f"the Inference page's {key} row is not named"
    src = code_only(InferPanel.__init__)
    for literal in ("'Recordings, grouped by drive'", "'Frame interval of every recording'",
                    "'Design to simulate it at'", "'Drive phase at the first frame'", "'Posterior draws'"):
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
        "observation": [row("obs1", "20260916T120000", "2026-09-16T12:00:00", mode="spontaneous",
                            width=50)],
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

    # (d) the other two kinds: a prior carries only its creation time, an observation its geometry. The Prior page's
    # list has no "(from scratch)"; what stands under it is read from the record, as that page's own test holds
    prior_picker = inf.prior_panel.prior_picker
    prior_picker.combo.setCurrentIndex(0)
    assert prior_picker.selection_summary() == "2026-09-14T10:00:00"
    obs_picker = inf.tsnpe_panel.obs_picker        # a list that keeps its selection: none until one is chosen
    obs_picker.combo.setCurrentIndex(0)
    assert obs_picker.selection_summary() == "spontaneous · width 50 · 2026-09-16T12:00:00"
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
    because ``ArtifactWriter._commit`` writes the manifest last. For a kind written as its run goes -- the
    training cache -- they do not: a record carries a manifest from its first moment, so the picker would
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
    store = types.SimpleNamespace(list=lambda kind: list(rows) if kind == "simulation" else [])
    monkeypatch.setattr(StorePicker, "_resolved_store", lambda self: store)

    # (a) unfiltered: the unfinished run and the manifest-less leftover are both absent
    plain = StorePicker("simulation")
    assert [plain.combo.itemText(i) for i in range(plain.combo.count())] == ["done_one", "done_two"]

    # (b) the predicate narrows it, and is applied on top of the finished rule
    one = StorePicker("simulation", row_filter=lambda s: s.variant == "one")
    assert [one.combo.itemText(i) for i in range(one.combo.count())] == ["done_one"]
    two = StorePicker("simulation", row_filter=lambda s: s.variant == "two")
    assert [two.combo.itemText(i) for i in range(two.combo.count())] == ["done_two"]

    # (c) the predicate survives a refresh, which is how a screen sees a run that just finished
    rows.append(row("second_one", "e", variant="one"))
    one.refresh()
    assert [one.combo.itemText(i) for i in range(one.combo.count())] == ["done_one", "second_one"]

    # (d) the default is no predicate at all: the THREE finished rows, because (c) appended one. BOUND to a
    # name: a temporary picker can be collected before .count() runs -- "Internal C++ object already deleted" in
    # plain Python -- so the one-liner passed only because pytest's assertion rewrite held it
    default = StorePicker("simulation")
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
    assert [combo.itemText(n) for n in range(combo.count())] == [TYPED_MODEL, "Hopf"]
    assert [combo.itemData(n) for n in range(combo.count())] == [TYPED_MODEL, "HOPF"]
    assert combo.currentText() == TYPED_MODEL and combo.itemText(combo.currentIndex()) == TYPED_MODEL
    combo.setCurrentText("HOPF")
    assert combo.currentText() == "HOPF" and screen.config_panel.form.rows["model"].value() == "HOPF"
    assert combo.itemText(combo.currentIndex()) == "Hopf"
    combo.setCurrentText("NOT_A_MODEL")
    assert combo.currentText() == "HOPF", "a name the list does not hold moved it"
    longest = max(QFontMetrics(combo.font()).horizontalAdvance(combo.itemText(n)) for n in range(combo.count()))
    assert combo.minimumSizeHint().width() > longest, (combo.minimumSizeHint().width(), longest)


def test_a_saved_model_reaches_the_rebuilt_list(monkeypatch, typed_listed):
    """A model of your own saved that a training on sets of recordings trains joins the list through the window, by its
    own name, and the selection stands; one deleted while it is chosen falls to the first model listed, and the page
    hears it as a change of model: its units line follows."""
    from core import registry
    from core.SBI import set_models
    from tests._fixtures import TYPED_MODEL, qt_app
    trainable = [TYPED_MODEL]
    monkeypatch.setattr(set_models, "trainable_models", lambda: tuple(trainable))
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


def test_typed_units_stand_through_a_change_of_model(monkeypatch, typed_listed):
    """While the units come from the model's file, the box of typed units follows the model chosen, so that typing them
    starts from the file in use. Once they are typed here no change of model writes over them: not a model chosen and
    chosen back, nor the list's fall to the first model listed when a model of your own is deleted."""
    from core import registry
    from core.Helpers import file_manager
    from tests._fixtures import TYPED_MODEL, build_window, qt_app
    kept = file_manager.parse_units_file
    monkeypatch.setattr(file_manager, "parse_units_file",
                        lambda path: ("ms", "nm") if "hopf" in str(path).lower() else kept(path))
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
    assert page.units_line.plain_text() == "This model has no units file: Missing units file for model 'HOPF'"


@pytest.mark.parametrize("rotation", [True, False], ids=["on", "off"])
@pytest.mark.parametrize("chi", [True, False], ids=["frequency response", "set by the bounds file"])
def test_rotation_is_always_stated_for_a_run_of_todays_design(rotation, chi):
    """What step 1 holds of a run of today's design, as a chain applies one, says the rotation, on or off, whatever the
    kind of observation."""
    from tests._fixtures import qt_app
    qt_app()
    screen = build_inference()
    page = screen.config_panel
    assert page.apply_quietly("NADROWSKI", {"chi_mode": chi, "reparam_rotate": rotation})
    kind = "Frequency response." if chi else "Set by the bounds file."
    assert page.in_use.line_text() == "In use: Nadrowski"
    assert page.in_use.sentence.plain_text() == (
        f"{kind} Rotation {'on' if rotation else 'off'}. Units kHz ms nm pN, from the model's file.")


# ── step 5 on sets of recordings ─────────────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _inference_on_sets(tmp_path, monkeypatch, *, narrowed: bool = False, mode: str = "recordings"):
    """The Inference step of the inference screen on its own store, the typed model's draft and configuration held, a
    prior made for its twin and a set posterior trained from it for the development experiment held as a load holds
    one (narrowed around the observation of digest 0123456789abcdef with ``narrowed``), the bench experiments written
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
            from core.SBI.truncate import TruncationRegion
            shape = {"amortized": False, "region": TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.9,
                                                                    n_latent=4, x_obs_digest="0123456789abcdef")}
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


def _infer_calls(seen) -> list:
    """Each run asked for, as its stage, its arguments and the keywords the press hands it."""
    return [(fn, args, {key: value for key, value in kwargs.items()
                        if key not in ("spec", "host", "on_result", "provide_fig_sink")}) for fn, args, kwargs in seen]


def test_the_frame_interval_box_fills_every_file_and_a_file_can_differ(tmp_path, monkeypatch):
    """"Frame interval of every recording" opens blank and fills every file's box as it is typed, in every group, and a
    file row made after it opens at it; one file's own box can then differ, and the table reads each file at its own.
    The box, in milliseconds, is the table's: a run reads every row's own box."""
    with _inference_on_sets(tmp_path, monkeypatch) as (_screen, page, _cfg, _posterior, _bench):
        assert page.every.text() == "" and [entry.interval for entry in page.groups.entries()] == [None]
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


def test_amplitudes_and_frame_intervals_open_blank_and_are_never_written(tmp_path, monkeypatch):
    """A started inference writes what it is remembered by and nothing typed as a number of the observation: the table's
    drives by their frequencies and its files, never an amplitude nor a frame interval; and a page built afterwards
    opens every amplitude, every file's frame interval and the box of every recording's blank."""
    from core.gui import remembered, settings as st
    from core.gui.panels.inference.infer_tab import InferPanel
    from tests._fixtures import build_part, recording_dispatch
    with _inference_on_sets(tmp_path, monkeypatch) as (screen, page, _cfg, _posterior, _bench):
        recording_dispatch(monkeypatch)
        _a_table(page, tmp_path, interval="1")
        page.main_pressed()
        qs = st.settings()
        written = {key: str(qs.value(key)) for key in qs.allKeys() if key.startswith("inference_sets/infer/")}
        assert set(written) == {remembered.SET_INFER_MODE_KEY, remembered.SET_RECORDINGS_KEY}, written
        assert not any("2e-12" in value or "e-12" in value for value in written.values()), written
        assert "interval" not in written[remembered.SET_RECORDINGS_KEY]
        again = build_part(InferPanel, screen=screen)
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
        seen[0][2]["on_result"](inference)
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
