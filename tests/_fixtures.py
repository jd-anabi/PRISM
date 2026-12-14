"""Shared test helpers: the artifact-store stand-ins and the GUI suites' helpers.

A plain module: importing it imports torch and sbi (``DirectPosterior`` has to be imported at module
level for ``_FakeDP`` to pickle) and does NOTHING ELSE -- no simulation, no file I/O, no torch
seeding, no store writes. Everything else here is a function or class definition whose own imports
stay lazy, exactly as they were before the move, so a bare ``import tests._fixtures`` costs the torch
import and nothing more.
Moved out of ``tests/test_artifact_store.py`` so ``tests/test_user_sbi.py``,
``tests/test_nav_and_gating.py`` and others can share them without importing a whole other test
module (which pytest would then also collect a second time under a different name).

It also holds what the GUI suites used to copy per file -- ``qt_app``, ``pump``, ``code_only``,
``PaneCapture``, ``page_lines``, ``card_and_programs``, ``readings_of_a_run``, the stubs
``prior_stub``, ``forced_cfg`` and ``spont_cfg`` and the record writers
``write_simulation_set`` and ``write_history`` -- and re-exports the two records
tests/conftest.py's session guards append to, the
dialogs in ``SHOWN`` and the file choosers in ``CHOOSER_CALLS``, with their helpers: they live in
tests/_dialogs.py, whose import loads neither torch nor the program. ONE import spelling for each of
the two modules, ``tests._fixtures`` and ``tests._dialogs`` (pytest.ini puts the repo root on the
path; tests/ has no __init__.py): ``from _dialogs import SHOWN`` would import that module a second
time under another name, with a second, empty SHOWN that the guard never touches.

A window, a part of it, the inference screen, a bare run host and a step of the look are built by the
five builders here -- ``build_window``, ``build_part``, ``build_inference``, ``build_run_host``,
``build_step_page`` -- and by no suite itself, so a constructor's arguments are written in one place.
``step_pages`` names every page the window builds on the step page, the one list the standing tests of
the rebuilt pages are held to.

The records the Checks page and the narrowing round read are written here in seconds, through the store's own writer
(``write_diagnostic``, ``write_calibration``, ``write_observation``, ``build_fit_record`` with a round's region), with
the settings and results of each check as the engine writes them (``check_results``) and the unusable counts a
simulation set's state carries (``write_simulation_set``).
"""
import ast
import importlib
import inspect
import math
import os
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from core.artifacts import manifest as mf

# The dialog record, the chooser record and their helpers live in tests/_dialogs.py, whose import
# loads neither torch nor the program. Re-exported so a suite keeps one import line; the lists are
# the SAME objects.
from tests._dialogs import (CHOOSER_CALLS, NATIVE_BOXES, OPENED, SHOWN, Asked, ChooserCall, all_asked,  # noqa: F401
                            answer_chooser, asked, check_choosers_answered, check_native_boxes_read,
                            check_openings_read, choose, chooser_guard, forget_asked, held_enter, hold_open, native_box,
                            native_boxes, opened, opener, record)
# The record of what the builders below made, which tests/conftest.py lets go at each test's end. Reached
# through its module, never re-exported: a container of widgets here is what the builders' own test refuses.
from tests import _built

# The top-level repository directories that hold PRODUCT code, and therefore the ones the source
# scans walk: among them the literal-path scan (tests/test_artifact_store.py), the rotation-reader
# and input() scans (both tests/test_conditioning_repair.py) and the refusal and message-box scans
# (tests/test_refusals.py). The command-line tool's own code lives under core/tool, so one root
# covers every scan and both front ends. tests/ and the gitignored archive/ are deliberately absent:
# they are not shipped code. test_the_source_scans_cover_every_code_directory keeps this set closed,
# so a new top-level package cannot appear and be scanned by nothing.
CODE_ROOTS: tuple[str, ...] = ("core",)

# The top-level repository files (outside any CODE_ROOTS directory) that hold product code, so the
# literal-path scan walks these too, and the same guard test keeps this set closed as well.
CODE_FILES: tuple[str, ...] = ("conftest.py",)

def backdate_tree(path, seconds: float = 3600.0) -> None:
    """Push a whole tree's modification times into the past.

    ``ArtifactStore.remove_incomplete`` refuses a directory whose tree was touched within
    ``store.RECENT_WRITE_SECONDS`` (the recency guard: an artifact's manifest is written LAST, so a
    run in flight -- possibly in another process -- looks exactly like a leftover). A
    test's leftover is seconds old, so every test that means one to be REMOVED says so here rather
    than sleeping five minutes or monkeypatching the guard away.
    """
    when = time.time() - seconds
    for p in [Path(path), *Path(path).rglob("*")]:
        os.utime(p, (when, when))


def qt_app():
    """The one QApplication a process may hold, built on first use (offscreen: the root conftest.py
    sets QT_QPA_PLATFORM before PySide6 is imported). The seven per-file ``_app`` copies were this."""
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def pump(app, seconds: float = 0.5) -> None:
    """Drive the event loop without app.exec(), so the pump's queued signals get delivered."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _strip_docstrings(tree):
    """Remove every docstring from a parsed tree, in place, and return it.

    ⚠ ``ast.unparse`` DROPS COMMENTS BUT KEEPS DOCSTRINGS -- they are real string expressions in the
    AST, not trivia. An earlier version of the helper claimed otherwise, and the claim went unnoticed
    because the checks that used it happened to forbid strings that appeared only in comments. It
    stopped being harmless the moment a check forbade `mem_get_info` in a function whose DOCSTRING
    explains why it does not use mem_get_info: the assertion matched the prose, exactly the
    false positive the parse was supposed to prevent (the same shape as the _local_map lesson).
    """
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and isinstance(body, list) and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body.pop(0)
            if not body:
                body.append(ast.Pass())
    return ast.fix_missing_locations(tree)


def code_only(obj) -> str:
    """Executable source of ``obj`` -- a function, method, class or whole MODULE -- with comments and
    docstrings both gone.

    IF YOU ASSERT ON SOURCE TEXT, PARSE IT FIRST. A check that "_local_map no longer hardcodes the
    CPU" failed on its first run against the very COMMENT that documents the fix, because the comment
    necessarily contains the string it forbids. The same false positive had already cost time once on
    the TSNPE runner check, and a THIRD time on 2026-08-28 -- see _strip_docstrings for why
    ast.unparse alone is not enough. The suites grew four copies of this (two _strip_docstrings,
    _code_only, _unparsed) and a fifth that stripped only the outermost docstring; this is the one.
    """
    return ast.unparse(_strip_docstrings(ast.parse(textwrap.dedent(inspect.getsource(obj)))))


def calls_that_speak(source: str) -> list[str]:
    """Every call in ``source`` that prints, logs or writes to a standard stream, as text: ``print``,
    a call on ``log``, ``logger``, ``LOGGER``, ``logging`` or ``_log``, and a call on ``sys.stdout`` or
    ``sys.stderr``. Under the window each of them passes a cancel checkpoint, which a save's commit
    must not. Hand it ``code_only(fn)``, so a docstring that quotes the rule cannot trip it."""
    loggers = {"log", "logger", "LOGGER", "logging", "_log"}
    said = []
    for n in ast.walk(ast.parse(source)):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Name) and f.id == "print":
            said.append(ast.unparse(n))
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in loggers:
            said.append(ast.unparse(n))
        elif isinstance(f, ast.Attribute) and ast.unparse(f.value) in ("sys.stdout", "sys.stderr"):
            said.append(ast.unparse(n))
    return said


def run_by(fn) -> list:
    """``fn`` and every function of the program's own that its parsed code calls by name, and the ones those call in
    turn: what runs when ``fn`` does, as far as a name can tell. A name is looked up among the names the function
    imports inside itself first, then among its module's; a call through a module's name and a method are not
    followed."""
    found, todo = [], [fn]
    while todo:
        f = todo.pop()
        if f in found:
            continue
        found.append(f)
        tree = ast.parse(code_only(f))
        names = dict(f.__globals__)
        package = getattr(inspect.getmodule(f), "__package__", None)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                source = importlib.import_module("." * node.level + (node.module or ""), package=package)
                for alias in node.names:
                    names[alias.asname or alias.name] = getattr(source, alias.name, None)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                callee = names.get(node.func.id)
                if inspect.isfunction(callee) and callee.__module__.startswith("core."):
                    todo.append(callee)
    return found


class PaneCapture:
    """Records the lines a page writes itself to its log pane -- a refusal's sentence, "Model applied",
    a record written -- as ``(level, text)`` in order, INSTEAD of rendering them:
    ``PaneCapture(panel)`` replaces that one pane's ``LogPane.append_line(text, level="info")``. A run's
    own lines never reach the pane: they are the run's full text, which ``tests/_runs.RunText`` reads
    from the run's controller. The widget receives nothing, and the panel is a throwaway built by the
    test."""
    def __init__(self, panel):
        self.lines: list[tuple[str, str]] = []
        panel.log_pane.append_line = self._append

    def _append(self, text: str, level: str = "info") -> None:
        self.lines.append((level, text))


class _OwnLines:
    """The lines a page of the look says itself, as ``(level, text)`` in order, instead of drawing them: its ``own_line``
    is replaced on that one page."""

    def __init__(self, page):
        self.lines: list[tuple[str, str]] = []
        page.own_line = lambda text, level="info": self.lines.append((level, text))


def page_lines(panel):
    """The lines a page says itself (a refusal's sentence, "Model applied", a record written), as ``(level, text)`` in
    order in the ``lines`` of what is handed back, instead of rendering them. A page's own lines are read through this
    one call, whatever the page is built on; a page with a log pane has them captured there, as ``PaneCapture`` does."""
    return PaneCapture(panel) if hasattr(panel, "log_pane") else _OwnLines(panel)


def _nad_cfg(**over):
    """A real NADROWSKI SimConfig off the master bounds file, CPU device."""
    from core import cli, registry
    from core.config import VALID_LABELS, VALID_MODELS
    from core import config
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"),
                              str(config.bounds_folder("NADROWSKI") / "master.txt"), **over)
    cfg.hw = config.cpu_device()
    return cfg


def prior_stub(id_="p1", name="retrain_prior"):
    """A LoadedPrior-shaped stub: the pages read ``.prior``/``.force_prior`` off session.inf_prior rather than
    carrying the physical prior and forcing prior as separate session fields, so a bare ``object()`` no longer stands
    in wherever a dispatched call is actually reached. ``.id`` and ``.name`` are what a record is known by."""
    return type("LoadedPriorStub", (), {"prior": object(), "force_prior": object(),
                                         "id": id_, "name": name})()


def forced_cfg(names=("amp", "freq", "phase", "offset")):
    """Stub config that puts the Infer page on its DRIVEN page, with one drive row per forcing name -- the four the
    nadrowski master bounds declare, by default (mirrors the SimConfig fields the page reads; ``force_params_dict``
    values are ``(value, (lo, hi))`` as on a SimConfig). ``names=()`` is the PASSIVE page: no drive rows and no forced
    recording. A stub, not a real build: the engine suites build real configurations of their own."""
    from core import config

    class Cfg:
        model = "NADROWSKI"
        params_dict = {}
        rescale_params = {}
        force_params_dict = {n: (0.0, (0.0, 1.0)) for n in names}
        has_forcing = bool(names)
        chi_mode = False
        chi_n_freqs = config.CHI_N_FREQS
        chi_k_pad = config.CHI_K_PAD
        chi_freq_bounds = config.CHI_FREQ_BOUNDS
        chi_max_cycles = config.CHI_MAX_CYCLES
        observation_mode = "forced" if names else "spontaneous"
    return Cfg()


def spont_cfg():
    """A stub config that survives the Prior page's post-build path and ``install_config``: the SimConfig fields the
    "Config built" line, check_unit_consistency and the Infer page's on_config_built read, with chi OFF. A bare
    object() stops at cfg.check_unit_consistency(), so a test that wants the Prior click to REACH its dispatch needs
    this much. A stub, not a real build: the engine suites build real configurations of their own."""
    from core import config

    class Cfg:
        model = "NADROWSKI"
        params_dict = {}
        rescale_params = {}
        force_params_dict = {}
        has_forcing = False
        chi_mode = False
        chi_k_pad = config.CHI_K_PAD
        observation_mode = "spontaneous"

        def check_unit_consistency(self):
            return []
    return Cfg()


def _gmm_in_box(lows, highs, mask, seed=0, weights=None):
    """A tiny 2-component MixtureSameFamily pushed through a box bijection -- a real GMM prior payload,
    small enough to build and pickle in a test. ``weights`` replaces the two equal weights with a
    vector of its own length (one component per entry)."""
    from core.SBI import reparam
    torch.manual_seed(seed)
    d = len(lows)
    w = torch.tensor([0.5, 0.5]) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    n = int(w.numel())
    base = torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(probs=w),
        torch.distributions.MultivariateNormal(torch.randn(n, d), covariance_matrix=torch.eye(d).expand(n, d, d)))
    T = reparam.build_box_bijection(torch.tensor(lows, dtype=torch.float32), torch.tensor(highs, dtype=torch.float32), mask)
    return torch.distributions.TransformedDistribution(base, T)


#: ``_prior_artifact``'s screen when none is named: the mark the stage that builds such a prior writes.
_AS_BUILT = object()
#: The built-in models, whose priors today's prior stage screens: the configuration's list of models holds them first,
#: and every model of one's own registered after them, so the list as it stands is not the built-ins alone.
_BUILT_IN_MODELS = ("BP", "NADROWSKI", "HOPF")


def _prior_artifact(store, cfg, *, name="p", lows=None, highs=None, keys=None, model=None, seed=0,
                    mask=None, screen=_AS_BUILT):
    """A prior artifact with a real 2-component GMM payload, laid out exactly as build_prior writes it.

    ``screen`` is the mark its body's ``stability`` holds (None for none): by default the one the stage that builds a
    prior of its model writes, none for a built-in model, whose prior today's prior stage screens, and ``"kernel"`` for
    a model of one's own, whose prior is screened on its own kernel (core/SBI/set_prior.py). A model of one's own's prior
    with ``screen=None`` is one an earlier PRISM made.

    ``mask`` records a DIFFERENT log-box mask in the manifest than the one the payload's box was
    actually built in. It is the only way to provoke load_prior's log-mask refusal: the mask is
    derived from the config, so a prior written from this config can never disagree with it by
    accident -- only a prior built when REPARAM_LOG_PARAMS (or a user model's box field) said
    something else can, and that is exactly what the refusal exists for.
    """
    from core.Helpers import file_manager
    from core.SBI.reparam import nd_log_mask
    from core.SBI.prior_parts import gmm_fingerprint as _gmm_fingerprint, log_params_for as _log_params_for
    if screen is _AS_BUILT:
        screen = None if str(model or cfg.model).upper() in _BUILT_IN_MODELS else "kernel"
    keys = keys or list(cfg.params_dict)
    lows = lows or [b[0] for _, b in cfg.params_dict.values()]
    highs = highs or [b[1] for _, b in cfg.params_dict.values()]
    box_mask = nd_log_mask(cfg, log_params=_log_params_for(cfg))
    recorded = [bool(v) for v in (box_mask.tolist() if mask is None else mask)]
    dist = _gmm_in_box(lows, highs, box_mask, seed)
    with store.create("prior", cfg, name=name) as w:
        file_manager.save_mix_dist(dist, str(w.payload("prior.pt")), model=model or cfg.model, param_keys=keys)
        if model:
            w.config["model"] = model
        w.fingerprints["gmm"] = _gmm_fingerprint(dist)
        w.body = {"gmm": {"n_components": 2, "param_keys": list(keys),
                          "box": {"nd_lows": [float(v) for v in lows], "nd_highs": [float(v) for v in highs],
                                  "log_mask": recorded}},
                  "sweep": {}, "stability": {"accepted_sets": None, "iterations": 1,
                                             **({} if screen is None else {"screen": screen})}}
    return w


from sbi.inference import DirectPosterior


class _FakeDP(DirectPosterior):
    """A DirectPosterior by type only (the loader's isinstance accepts it); module-level so it pickles."""
    def __init__(self):
        pass


def stubbed_training(store, monkeypatch, *, rotate: bool = False):
    """A training stage that runs up to the network and no further, in seconds.

    Builds a real NADROWSKI config off the master bounds (CPU, ``hw.batch_size`` 4, the rotation on
    or off as ``rotate`` says) and a real prior written to ``store`` and loaded back. The training
    call itself is replaced: the stand-in records the plan build_posterior hands it in
    ``seen["plan"]`` and returns a bare posterior whose prior is the wrapper it was given, with a
    one-epoch loss history, so no training row is simulated and no network is fitted. The Fisher
    rotation is NOT replaced; a rotated caller installs its own stand-in.

    Returns ``SimpleNamespace(cfg, prior, P, seen, budget)``: ``P`` is the latent width (ND plus
    rescale parameters) and ``budget`` the smallest flow settings with a figure sink that closes what
    it is handed. The caller passes ``num_runs`` and ``checkpoint_every`` itself.
    """
    from types import SimpleNamespace
    from matplotlib import pyplot as plt
    from core import orchestrator
    cfg = _nad_cfg()
    cfg.hw.batch_size = 4
    cfg.reparam_rotate = rotate
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    seen = {}

    def fake_train_nn(plan, **kw):
        seen["plan"] = plan
        dp = _FakeDP()
        dp.prior = kw["prior"]                    # the prior wrapper build_posterior passed in
        return dp, {"training_loss": [1.0], "validation_loss": [1.0], "best_validation_loss": 1.0,
                    "epochs_trained": 1, "stop_after_epochs": 1}

    monkeypatch.setattr(orchestrator.pipeline, "train_nn", fake_train_nn)
    budget = dict(run_size_cap=4, hidden_features=8, num_transforms=1, stop_after_epochs=1,
                  fig_sink=lambda title, fig: plt.close(fig))
    return SimpleNamespace(cfg=cfg, prior=prior, P=len(cfg.params_dict) + len(cfg.rescale_params),
                           seen=seen, budget=budget)


def _set_path(w, path, value):
    target = w.config if path[0] == "config" else w.body
    for key in path[1 if path[0] == "config" else 0:-1]:
        target = target[key]
    target[path[-1]] = value


def _posterior_artifact(store, cfg, *, name="post", amortized=True, region=None, V=None, prior=None, over=None,
                        parents=None):
    """A posterior artifact with a _FakeDP payload, laid out exactly as build_posterior writes it; ``parents`` adds to,
    or replaces, the parents it names."""
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    with store.create("posterior", cfg, name=name) as w:
        dp = _FakeDP()
        dp.prior = prior
        torch.save(dp, str(w.payload("posterior.pt")))
        w.parents = {"prior": "20260910T100000", **(parents or {})}
        w.body = {
            "mode": cfg.observation_mode, "conditioning": mf.conditioning_block(cfg),
            "transform": {"param_keys": keys, "log_params": [],
                          "nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
                          "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
                          "rescale_lows": [float(b[0]) for _, b in cfg.rescale_params.values()],
                          "rescale_highs": [float(b[1]) for _, b in cfg.rescale_params.values()],
                          "V": mf.tensor_to_json(V), "V_orientation": "columns",
                          "fisher_eigenvalues": None, "V_digest": mf.tensor_digest(V)},
            "amortized": amortized, "truncation": None if region is None else mf.region_to_json(region),
            "training": {}}
        for path, value in (over or {}).items():
            _set_path(w, path, value)
    return w


class _LoadedStub:
    """The LoadedPrior shape with no GMM: fails open through every fingerprint check."""
    id, name, fingerprint, force_prior = None, "", None, None
    def __init__(self, prior=None): self.prior = prior if prior is not None else object()


class _WriteFailed(RuntimeError):
    """Injected mid-write failure. Not OSError, so a handler that swallows disk errors cannot hide it."""


def _failing(real):
    """Wrap a serializer so it writes its bytes and THEN fails -- the tear that atomicity must absorb.

    Failing before writing anything would pass against a plain `torch.save` too: the destination is
    only clobbered once the writer has begun. The bytes have to land first for the test to mean
    anything.

    Signature-agnostic (`*a, **k`) because the two serialisers order their arguments differently --
    ``torch.save(obj, file)`` against ``np.savez(file, **arrays)``.
    """
    def _boom(*a, **k):
        real(*a, **k)
        raise _WriteFailed("disk full")
    return _boom


def _tiny_gen_prior(model, t, global_batch_size, local_batch_size, segs, prior_bounds,
                    state_dep_drift=False, num_iterations=25, log_mask=None,
                    dtype=torch.float32, device=torch.device("cpu"), **_kw):
    """A tiny stand-in for pipeline.gen_prior: the same UserPrior.construct_prior, small sizes.

    ``**_kw`` IS LOAD-BEARING AND THERE ARE TWO OF THESE STUBS. A stub installed over a function must
    tolerate arguments added to that function later, or the suite dies ~40 tests in with a TypeError
    raised deep inside build_prior -- which names only the stub it hit first, so fixing that one
    reveals the second on the next run. Adding n_max/step upstream cost an hour this way on
    2026-08-27. Deliberately NOT a hand-mirrored signature: that never checked anything (it failed as
    a TypeError, not an assertion), and gen_prior's real signature is asserted directly by
    test_n_max_and_step_are_no_longer_hidden_inside_gen_prior.
    """
    from core import registry
    from core.SBI.prior_screen import simulator_screen
    from core.SBI.Priors.user_prior import UserPrior
    spec = registry.get(model)
    p = UserPrior(spec, dtype, device, screen=simulator_screen(spec, state_dep_drift))
    return p.construct_prior(t, len(prior_bounds), 32, 8, segs, prior_bounds,
                             num_iterations=2, n_max=120, steady=False,
                             state_dep_drift=state_dep_drift, log_mask=log_mask)


def _tiny_nadrowski_gen_prior(model, t, global_batch_size, local_batch_size, segs, prior_bounds,
                              state_dep_drift=False, num_iterations=25, log_mask=None,
                              dtype=torch.float32, device=torch.device("cpu"), **_kw):
    """Tiny stand-in for pipeline.gen_prior on the built-in Nadrowski: same construct_prior, small sizes."""
    from core.SBI.Priors import nadrowski_prior
    p = nadrowski_prior.NadrowskiPrior(dtype, device)
    return p.construct_prior(t, len(prior_bounds), 32, 8, segs, prior_bounds,
                             num_iterations=2, n_max=120, steady=False,
                             state_dep_drift=state_dep_drift, log_mask=log_mask)


def install_sbitest():
    """Register the SBITEST user model and emit its bounds/cells/units triple; ``(bounds, cell, teardown)``.

    A one-variable OU process with two ND parameters and no drive -- the smallest thing that can carry
    a real prior, a real flow and a real observation. ``save_user_model`` writes the model's folder,
    ``Resources/Models/sbitest/``: ``bounds/``, ``cells/``, ``units.txt`` and ``SBITEST.json``, so the
    two paths returned are REAL INPUT FILES: that is what lets the command-line tool be driven with
    ``--bounds``/``--cell`` exactly as an operator would drive it, instead of against a hand-built
    config no flag could have produced. ``teardown`` removes exactly what this helper wrote (the
    SBITEST bounds/cell/units files and the model JSON, and with them the model's folder, left empty)
    and unregisters the model; call it from a ``finally``, or install through ``sbitest_installed``,
    which does. An install that finds any of those files there already -- a run killed partway leaves
    them -- refuses before it writes anything, naming what it found, so that it never writes over them
    nor takes them out with its own; an install that fails partway (its files written, the model not
    yet loaded) takes out what it wrote before its failure goes on. The session's guard over the
    inputs' folder (tests/conftest.py's ``_no_inputs_written``) fails a run that ends with any of it
    left.
    """
    from core import config, registry
    from core.Helpers import model_store
    name = "SBITEST"
    found = [str(path) for path in (config.model_file(name), config.bounds_folder(name), config.cells_folder(name),
                                    config.units_file(name))
             if path.exists()]
    if found:
        raise AssertionError(f"the test model's files are already among the program's inputs, most likely left by a "
                             f"run killed partway: {found}; look at them and remove them by hand. Nothing was "
                             f"written.")
    doc = {"schema_version": 1, "name": name,
           "variables": [{"name": "x", "drift": "-k*x", "D": "d0", "init": 0.5, "forcing": None}],
           "params": {"k": 1.0, "d0": 0.05}, "rescale": {"x_scale": 10.0, "t_scale": 0.01}}

    def teardown():
        try:
            model_store.delete_user_model(name)
        except Exception:                                    # noqa: BLE001 -- best-effort cleanup
            pass
        registry.unregister(name)

    try:
        model_store.save_user_model(doc)
        registry.load_user_models()
    except BaseException:
        teardown()
        raise
    return (str(config.bounds_folder(name) / "default.txt"), str(config.cells_folder(name) / "default.txt"),
            teardown)


def inputs_of_your_own(monkeypatch, root) -> Path:
    """The program's inputs copied into ``root``, a folder of the test's own, every model's folder whole, and the
    configuration's two roots, the inputs' and the models', bound there with ``monkeypatch``: the window and the stages
    list, read, record and name the copies as they would the real files, so that a test can remove a file, add one or
    give two models a file of one name with no real file changed. The folder of every model's copy, under ``root``."""
    import shutil
    from core import config
    models = Path(root) / config.MODELS_PATH.relative_to(config.RESOURCES_ROOT)
    shutil.copytree(config.MODELS_PATH, models)
    monkeypatch.setattr(config, "RESOURCES_ROOT", Path(root))
    monkeypatch.setattr(config, "MODELS_PATH", models)
    return models


@contextmanager
def sbitest_installed():
    """The test model installed for the block (``install_sbitest``), as ``(bounds, cell)``, the paths of its two real
    input files, and taken out again as the block ends, however it ends."""
    bounds, cell, teardown = install_sbitest()
    try:
        yield bounds, cell
    finally:
        teardown()


def stop_after_pass(patch, at: int, exc: BaseException) -> None:
    """Stop the training with ``exc`` right after pass ``at`` is saved, as a Ctrl-C, a stop asked for in the window or
    an error arriving between two passes would: the pass's save runs whole (its state, its record and its line), then
    ``exc`` is raised where the trainer hands the pass on. ``patch`` is the monkeypatch that puts the save back. The
    card gate's resume drill (tests/_fit_drill.py) keeps a stop of its own, which ends its process there."""
    from core.SBI import fit_state
    real = fit_state.FitSession.save_pass

    def save_pass(self, take):
        real(self, take)
        if self.passes == at:
            raise exc

    patch.setattr(fit_state.FitSession, "save_pass", save_pass)


def guard_batches(patch, most: int, *, exactly: bool = False) -> None:
    """Fail at once, before anything is simulated, a training whose rows are asked for in more batches than ``most``,
    or, with ``exactly``, in any other number than ``most``: one that has fallen back on another number of batches --
    the configured budget of thousands, most likely -- would otherwise simulate for hours before an assertion could
    turn it red. ``patch`` is the monkeypatch that puts the simulation back."""
    from core.SBI import pipeline
    real = pipeline.gen_training_data

    def guarded(*args, **kwargs):
        batches = args[5] if len(args) > 5 else kwargs.get("n_runs")
        wrong = batches is None or (batches != most if exactly else batches > most)
        assert not wrong, (f"a training reached the simulation with {batches} batches where the test allows "
                           f"{'exactly' if exactly else 'at most'} {most}: it fell back on another number of batches, "
                           f"the configured thousands most likely")
        return real(*args, **kwargs)

    patch.setattr(pipeline, "gen_training_data", guarded)


def out_of_memory(what: str = "the simulation of batch 237"):
    """An error chain the engine reads as the graphics card running out of memory: the card's own error, under the
    error ``what`` failed with, raised from it."""
    try:
        raise RuntimeError("CUDA error: out of memory")
    except RuntimeError as card:
        try:
            raise RuntimeError(f"{what} failed") from card
        except RuntimeError as raised:
            return raised


def the_most_rows_in_error(page, *, fold_open: bool = False) -> None:
    """The Checks page with every row of its form in error under its field, the step check's observations and the use of
    each part of the input's rows emptied, its fold, which holds them, opened first with ``fold_open``."""
    if fold_open:
        page.form.fold.set_open(True)
    for key in ("observations", "rows"):
        page.form.rows[key].widget.setText("")
    page.redraw()
    for key in ("observations", "rows"):
        assert page.form.rows[key].in_error(), page.form.rows[key].line.words


def build_tiny_run(store, hw=None):
    """A REAL SBITEST prior and posterior at tiny size, inside ``store`` (make it the default first).
    Mirrors test_user_sbi.test_no_forcing_user_model_full_sbi_pipeline's setup -- and its teardown:
    read that test's finally block and do the same in ``teardown``. ``hw`` is the DeviceConfig to run
    on (default the CPU); tests/test_gpu_paths.py passes config.detect_device() to reach the paths a
    CPU run cannot see."""
    from types import SimpleNamespace
    from matplotlib import pyplot as plt
    from core import cli, config, orchestrator, registry
    name = "SBITEST"
    bounds, cell, undo_install = install_sbitest()
    saved_gen_prior = orchestrator.pipeline.gen_prior
    # A setup that fails must undo what it did: the conftest fixture reaches its own teardown only
    # after this returns, so without the except a failed build left the gen_prior stub installed on
    # core.orchestrator and SBITEST's files in the real Resources/ for the rest of the process.
    try:
        cfg = cli.make_sim_config(name, registry.get(name).labels, registry.state_dep_drift(name), bounds)
        cli.load_and_validate_gt(cfg, cell)
        cfg.hw = hw if hw is not None else config.cpu_device()
        cfg.hw.batch_size = 8
        cfg.T_obs = 1.0
        orchestrator.pipeline.gen_prior = _tiny_gen_prior
        # CLOSING: the writer's sink saves the PNG and forwards here, and only closes the figure itself
        # when nothing is forwarded -- a no-op sink leaked every figure every consumer drew.
        sink = lambda title, fig: plt.close(fig)                         # noqa: E731
        prior = orchestrator.build_prior(cfg, None, True, fig_sink=sink, name="tiny_prior")
        # EVERY knob is an argument. This fixture used to rebind orchestrator.TRAINING_NUM_RUNS,
        # SBC_N_CAL and TRAINING_CHECKPOINT_EVERY for its consumers; the cadence is now the session
        # fixture's job (tests/conftest.py::_checkpointing_off_unless_asked) and the sizes are each
        # consumer's own (they all pass num_runs=/n_cal= already).
        posterior = orchestrator.build_posterior(cfg, prior, None, True, fig_sink=sink, name="tiny_post",
                                                 num_runs=2, hidden_features=8, num_transforms=1,
                                                 stop_after_epochs=1)
    except BaseException:
        orchestrator.pipeline.gen_prior = saved_gen_prior
        undo_install()
        raise

    def other_prior():
        return orchestrator.build_prior(cfg, None, True, fig_sink=sink)   # another fit, another GMM

    def teardown():
        orchestrator.pipeline.gen_prior = saved_gen_prior
        undo_install()
    return SimpleNamespace(cfg=cfg, prior=prior, posterior=posterior, store=store, sink=sink,
                           other_prior=other_prior, teardown=teardown)


def stub_calibration_battery(monkeypatch, *, ks_pvals=None, tarp_ks_p=0.5) -> dict:
    """Stand in for everything validate_calibration and sbc_repeats simulate or sample. The
    stand-ins draw from torch's and numpy's global streams as the real calls do, so a seed is
    observable and nothing is simulated.

    ks_pvals: None draws each rank test's KS p-values from torch's stream; a flat list is returned
    by every rank test; a list of lists is consumed one list per rank test, in order. Returns a dict
    with the posterior and prior stand-ins and what the stand-ins saw: "x_cal" (each calibration set
    drawn), "numpy_at_draw" (numpy's state vector at each draw), "rank_plot_labels" (each rank
    figure's parameter labels)."""
    import numpy as np
    from types import SimpleNamespace
    from matplotlib import pyplot as plt
    from core import orchestrator as orch
    seen = {"x_cal": [], "numpy_at_draw": [], "rank_plot_labels": [],
            "posterior": SimpleNamespace(posterior=SimpleNamespace(truncation=None, x_obs_digest=None),
                                         id="post", name="", accepted=[]),
            "prior": SimpleNamespace(prior=None, force_prior=None, id="prior", name="", fingerprint=None)}
    queue = list(ks_pvals) if ks_pvals and isinstance(ks_pvals[0], (list, tuple)) else None

    def draw(cfg, vlp, T, force_prior, *, n_cal, cal_n_scales, chi_k_fixed=None):
        P = len(cfg.params_dict) + len(cfg.rescale_params)
        seen["numpy_at_draw"].append(np.random.get_state()[1].copy())
        x = torch.randn(n_cal, 5)
        seen["x_cal"].append(x.clone())
        theta = torch.rand(n_cal, P) + torch.as_tensor(np.random.standard_normal((n_cal, P)),
                                                       dtype=torch.float32)
        return x, theta

    def check_sbc(ranks, prior_samples, dap_samples, num_posterior_samples):
        P = prior_samples.shape[1]
        ks = (queue.pop(0) if queue is not None
              else list(ks_pvals) if ks_pvals is not None else torch.rand(P).tolist())
        return {"ks_pvals": ks, "c2st_ranks": [0.5] * P, "c2st_dap": [0.5] * P}

    def rank_plot(**k):
        seen["rank_plot_labels"].append(list(k.get("parameter_labels") or []))
        return plt.figure(), None

    def informativeness(post, theta_star, x_cal, prior, *, param_names=None, **k):
        n, P = theta_star.shape
        return {"total_nats": 1.0, "sem_nats": 0.1, "n_used": n, "n_dropped": 0,
                "param_names": param_names, "per_param": [0.1] * P, "per_direction": None,
                "n_decompose": n}

    for name, fn in {
        "_calibration_prior": lambda cfg, posterior, prior: (None, None, None),
        "assert_prior_used_matches_posterior": lambda *a, **k: None,
        "_draw_calibration_set": draw,
        "run_sbc": lambda thetas, xs, posterior, num_posterior_samples, **k: (
            torch.randint(0, num_posterior_samples + 1, tuple(thetas.shape)), torch.zeros(tuple(thetas.shape))),
        "_sbc_reference_sample": lambda cfg, vlp, T, truncation, prior, theta_star: torch.zeros_like(theta_star),
        "check_sbc": check_sbc, "sbc_rank_plot": rank_plot,
        "run_tarp": lambda thetas, xs, posterior, **k: (torch.linspace(0, 1, 5), torch.linspace(0, 1, 5)),
        "check_tarp": lambda ecp, alpha: (0.0, tarp_ks_p),
        "plot_tarp": lambda *a, **k: plt.figure(),
    }.items():
        monkeypatch.setattr(orch, name, fn)
    monkeypatch.setattr(orch.analysis, "informativeness", informativeness)
    return seen


def stand_in_gen_obs(model=None, params=None, t=None, inits=None, force=None, n_segs=None,
                     steady_idx=0, fixed_dict=None, state_dep_drift=False, batch_size=1,
                     var_idx=None, dtype=torch.float32, device=torch.device("cpu"), dt=None, clock=None):
    """A cheap stand-in for pipeline.gen_obs with its shape: the drive's first channel as the
    response, a unit oscillation at angular frequency 1 in ND time (so the passive trace has a
    spectral peak), and a little noise from torch's global stream. The oscillation runs on the model
    time of every fine point: the grid ``t``'s own, which is the model time for a step or a clock with
    one step, or each row's from its clock when the clock has a step per row (a predictive-check bin,
    the probe simulator), whose grid holds only a length."""
    n = t.shape[0] - steady_idx
    if clock is not None and clock.per_row:
        g = torch.arange(t.shape[0], dtype=torch.float64)
        n_tr, h_tr = clock.n_transient, clock.transient_step
        h = clock.step.to(torch.float64).reshape(-1, 1)
        model_t = torch.where(g <= n_tr, g * h_tr, n_tr * h_tr + (g - n_tr) * h)[:, steady_idx:]
    else:
        model_t = t[steady_idx:]
    x = (force[:, 0, steady_idx:].to(dtype).expand(batch_size, n)
         + torch.sin(model_t).to(dtype=dtype, device=device)
         + 0.01 * torch.randn(batch_size, n, dtype=dtype, device=device))
    out = torch.zeros((1 if var_idx is not None else inits.shape[-1], batch_size, n), dtype=dtype,
                      device=device)
    out[0] = x
    return out


def batch_loop_clocks(cfg, t_scales, T_obs) -> list:
    """The record clock the training batch loop builds and hands its row makers, for each (t_scale, T_obs) pair of
    a schedule (float32 tensors in the cell's units, as the schedule holds them): the loop runs with its schedule
    replaced by those pairs and its spontaneous row maker by a stand-in that keeps the clock and returns empty rows,
    so nothing is simulated. Reading what the loop really built, rather than restating its arithmetic, is what makes
    a check against it a pin: a change to the loop's geometry changes the values read."""
    from core.SBI import pipeline, statistics
    seen = []

    def keep(g, nd, init_rows, x_scale, x_offset, _patho):
        seen.append(g.clock)
        return torch.zeros((nd.shape[0], statistics.SUMMARY_WIDTH + 1))

    real_rows, real_schedule = pipeline._spontaneous_rows, pipeline._batch_schedule
    pipeline._spontaneous_rows = keep
    pipeline._batch_schedule = lambda *a, **k: (t_scales, T_obs)
    try:
        class _Fixed:
            def sample(self, shape):
                return cfg.ground_truth_tensor.reshape(1, -1).expand(shape[0], -1).clone()
        pipeline.gen_training_data(
            cfg.model, _Fixed(), None, cfg.t, run_size=1, n_runs=len(t_scales), steady_idx=cfg.steady_idx,
            dt_nd_min=cfg.dt_nd_min, nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx,
            rescale_idx=cfg.rescale_idx, dt_exp=cfg.dt_exp, t_min_exp=cfg.t_min_exp, t_max_exp=cfg.t_max_exp,
            t_scale_bounds=cfg.t_scale_bounds, spontaneous_only=True, n_vars=cfg.inits_tensor.shape[-1],
            dtype=cfg.hw.dtype, device=cfg.hw.device)
    finally:
        pipeline._spontaneous_rows, pipeline._batch_schedule = real_rows, real_schedule
    return seen


@contextmanager
def only_masked_probe_warnings():
    """Capture every Python warning raised inside and check each one on exit. At one-to-two-second
    recordings a chi batch may mask a probe too short to lock in, and it says so with a count. Whether
    a given batch does depends on its unseeded (t_scale, T_obs) draw, so zero or more such lines are
    allowed, and nothing else is. Yields the captured list."""
    import re
    import warnings
    masked = re.compile(r"chi: \d+/\d+ probes masked")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught
    others = [f"{w.category.__name__}: {w.message}" for w in caught
              if not (w.category is UserWarning and masked.search(str(w.message)))]
    assert not others, others


def build_browse_store(root):
    """One artifact of each of the EIGHT kinds plus the three bad-directory shapes, in a store at
    ``root``. Returns ``{kind: id, ..., "bad": (dir_name, dir_name, dir_name)}``.

    SECONDS, not minutes -- the browser suite must not reach for ``tiny_run``, whose cost is why
    it is module-scoped. Every writer is handed ``cfg=None`` and every body is the
    smallest dict its kind's ``manifest.BODY_KEYS`` allows, so nothing here reads a bounds file,
    builds a SimConfig, fits a GMM or trains anything. Nothing ever loads these payloads (there are
    none): the browser only reads manifests. The one real cost is ``ArtifactWriter._commit``'s three
    ``git`` subprocesses per artifact.

    Each artifact is named ``browse_<kind>`` and carries a note, so the name and note columns have
    content. The simulation cache is the exception: it is left unnamed, as every set is made
    (``write_simulation_manifest`` writes ``name=""`` for a new set), so its row also covers ``Summary.label``'s
    ``(unnamed <id>)`` form. It is written at 3 of 4 batches and NOT complete, so its row carries real
    progress and ``finished`` is False while ``complete`` is True -- a valid manifest that is not a
    finished run, on disk. The 4 is the identity's ``n_runs``, which is where
    ``Summary.batches_planned`` comes from, so "3/4" on the row is read off the manifest and not
    assembled by the table. It is written with NO ``rows``, because that is the only state the real
    writer can be in mid-run: ``training_checkpoint.save`` passes none and only ``mark_complete``
    records them. A fixture that handed rows to an unfinished cache would be a shape no run
    produces, and would hide every "rows only once it finished" branch in both front ends.

    The kept training (``fit``) is unnamed too, as the training stage writes every one: its posterior's
    name-to-be is in its body, never its own name. It is written by ``build_fit_record`` at 3 passes,
    stopped on purpose, with the note "the fit row", so it has a manifest and no header or state, and
    its ``finished`` is False while ``complete`` is True.

    No artifact gets a ``log.txt``: the writer writes one only when a public entry is active
    (``runs.current_run_log()``), and this helper is not one. A test that wants records writes the
    file itself, which is exactly what ``read_log`` reads.

    The three bad directories all sit under ``priors/``, one per shape ``ArtifactStore._entries``
    classifies: no manifest at all, a manifest that will not parse, and a valid manifest of another
    kind (the calibration's own bytes, so the shape is real rather than hand-rolled).
    """
    from core.artifacts import ArtifactStore, write_simulation_manifest
    from core.artifacts.store import MANIFEST
    from core.SBI.training_checkpoint import identity_digest

    store = ArtifactStore(root)
    bodies = {
        "prior": {"gmm": {"n_components": 2, "param_keys": ["k"],
                          "box": {"nd_lows": [0.0], "nd_highs": [1.0], "log_mask": [False]}},
                  "sweep": {}, "stability": {"accepted_sets": None, "iterations": 1}},
        "posterior": {"mode": "chi", "conditioning": {"width": 61, "forcing_dim": 12},
                      "transform": {}, "amortized": True, "truncation": None, "training": {}},
        "observation": {"mode": "spontaneous", "conditioning": {"width": 50, "forcing_dim": 1},
                        "x_obs_digest": "0" * 16, "T_obs_cell": 4.5, "n_obs": None,
                        "forcing_vals": {}, "chi_obs_freqs": None, "source": {"kind": "bench"}},
        "calibration": {"results": {}},
        "inference": {"results": {}},
        "diagnostic": {"diagnostic": "identifiability", "variant": "laplace",
                       "settings": {}, "results": {}},
    }
    ids = {}
    for kind, body in bodies.items():
        with store.create(kind, None, name=f"browse_{kind}", note=f"the {kind} row") as w:
            w.body = dict(body)
        ids[kind] = w.id

    identity = {"format": "training-rows/2", "prior_fingerprint": "f" * 16, "n_runs": 4,
                "truncation": None}
    m = write_simulation_manifest(store.kind_dir("simulation") / identity_digest(identity), identity,
                                  batches_done=3, complete=False)
    ids["simulation"] = m.id
    ids["fit"] = build_fit_record(store, note="the fit row", stopped="on_purpose", passes=3)

    priors = store.kind_dir("prior")
    bad = ("leftover_no_manifest", "leftover_bad_json", "leftover_wrong_kind")
    for name in bad:
        (priors / name).mkdir(parents=True, exist_ok=True)
    (priors / bad[1] / MANIFEST).write_text("{not json", encoding="utf-8")
    (priors / bad[2] / MANIFEST).write_text(
        (store.path("calibration", ids["calibration"]) / MANIFEST).read_text(encoding="utf-8"),
        encoding="utf-8")
    ids["bad"] = bad
    return ids


# How a kept training's record says it was stopped, by ``build_fit_record``'s ``stopped``.
_FIT_STOPS = {"on_purpose": (True, "cancelled"), "error": (False, "RuntimeError: the card ran out of memory")}


def _fit_body(*, passes: int = 3, stopped: "str | None" = "on_purpose", posterior_name: str = "",
              complete: bool = False, unresumable: "str | None" = None, identity: "dict | None" = None,
              saved_at: "str | None" = None, region: "dict | None" = None) -> dict:
    """A kept training's manifest body at its smallest, every key of its kind present: an identity with
    each of its parts (the one handed in, else one whose parts are zeros), a progress of ``passes`` passes with
    finite losses, last saved at ``saved_at`` (now when it is None), and the stop ``stopped`` names ("on_purpose",
    "error", or None for a record whose process never wrote how it stopped), and ``region`` the region of a narrowing
    round as ``region_to_json`` writes it (``region_dict``), None for a training that is not a round."""
    from datetime import datetime, timezone
    if stopped is not None and stopped not in _FIT_STOPS:
        raise ValueError(f"stopped must be one of {sorted(_FIT_STOPS)} or None, not {stopped!r}")
    at = datetime.now(timezone.utc).isoformat()
    stop = None
    if stopped is not None:
        on_purpose, reason = _FIT_STOPS[stopped]
        stop = {"on_purpose": on_purpose, "at": at, "reason": reason}
    if identity is None:
        identity = {"simulation": {"digest": "0" * 12}, "batches": 4, "settings": {"hidden_features": 8},
                    "code": {}, "constants": {}, "libraries": {}, "network": "0" * 16}
    return {"posterior_name": posterior_name, "identity": identity, "region": region,
            "progress": {"passes": int(passes), "best_validation_loss": 1.5, "passes_since_best": 0,
                         "last_validation_loss": 1.5, "saved_at": saved_at or at, "wall_seconds": 12.0,
                         "processes": 1},
            "stopped": stop, "unresumable": unresumable, "save_error": None, "complete": bool(complete)}


def build_fit_record(store, *, passes: int = 3, stopped: "str | None" = "on_purpose",
                     posterior_name: str = "", note: str = "", parents: "dict | None" = None,
                     complete: bool = False, unresumable: "str | None" = None,
                     identity: "dict | None" = None, saved_at: "str | None" = None,
                     region: "dict | None" = None) -> str:
    """A kept training's record, its manifest alone (no header and no state), written in an instant
    through ``write_fit_manifest`` into a new folder of ``store`` (``store.new_fit_dir()``).

    ``stopped`` is "on_purpose", "error" or None (a process that never recorded how it stopped);
    ``complete`` says its fit ended before its posterior was written; ``unresumable`` is the sentence
    that says why it cannot be resumed. ``identity`` is the identity the record keeps, a dict of every part of
    ``fit_state.IDENTITY_PARTS`` as the training stage writes one for a configuration; with none handed it is the
    smallest one, whose parts are zeros and which matches no configuration. Handed alone it matches no training either:
    a match also needs ``parents={"simulation": <folder's name>}`` naming a complete set of its batches
    (``write_simulation_set`` with ``complete=True``) and the real code, constants and libraries in the identity.
    ``saved_at`` is when its last pass was saved, an ISO moment with its zone; now when none is handed. ``region`` makes the
    record a narrowing round's kept training: the region as ``region_dict`` gives it, with ``parents`` naming the
    ``prior``, the ``simulation`` (the set's folder), the ``parent_posterior`` and the ``observation``.
    ``cfg=None``, like ``build_browse_store``'s rows: nothing here reads a bounds file or trains anything.

    :returns: the record's id.
    """
    from core.artifacts import write_fit_manifest
    body = _fit_body(passes=passes, stopped=stopped, posterior_name=posterior_name, complete=complete,
                     unresumable=unresumable, identity=identity, saved_at=saved_at, region=region)
    return write_fit_manifest(store.new_fit_dir(), body=body, note=note, parents=parents).id


def write_simulation_set(root, identity: dict, batches: int, *, complete: bool = False,
                         chi_masked: "Sequence[tuple[int, int]] | None" = None) -> Path:
    """A simulation set's folder under ``root``, written as the engine writes what it is known by: a header holding
    ``identity``, a state saying ``batches`` batches are done (and whether the set is ``complete``), and an empty
    folder of shards. The folder is named as the engine names the set of that identity (``resolve_dir``), so the engine
    finds it as it finds a set it wrote; a set of another identity is another folder. Only what the engine's listing of
    sets and its reading of a set's progress read is written: no rows, no rotation and no manifest, so the store's
    listing shows it as interrupted. ``chi_masked``, the unusable driven recordings of a chi training, is one
    ``(masked, total)`` pair for each of the ``batches`` batches done, kept in the state as the engine keeps them, one
    ``[masked, total]`` per batch; a state without them has no such key, as a set written before the counts were kept.
    ValueError, before anything is written, for a list of another length. Returns the folder."""
    state = {"batches_done": batches, "complete": complete, "rng": None}
    if chi_masked is not None:
        if len(chi_masked) != batches:
            raise ValueError(f"a simulation set's state holds one pair of counts for each batch done: {len(chi_masked)} "
                             f"pairs were given for {batches} batches")
        state["chi_masked"] = [[int(masked), int(total)] for masked, total in chi_masked]
    from core.SBI import training_checkpoint
    folder = training_checkpoint.resolve_dir(identity, root)
    (folder / "shards").mkdir(parents=True, exist_ok=True)
    torch.save({"identity": identity}, folder / "header.pt")
    torch.save(state, folder / "state.pt")
    return folder


#: What a history keeps of a training on sets of recordings of one training that has ended no pass yet.
ONE_TRAINING = {"trainings": 1, "member": 1, "finished": 0, "passes": None, "best_pass": None,
                "seconds_per_pass": None}


def write_history(folder, **fields) -> dict:
    """One run's history file in ``folder``, written through the window's own writer (``history.write``) with every name
    of ``history.FIELDS`` in it: the names handed in as they are handed, the others None. ``id`` is needed and a time
    needs its zone; hand ``started`` as well, since the history's readers pass over a record with no start, and a test
    that finds nothing offered would then pass for the wrong reason. A name the history does not keep is refused as the
    writer refuses it. Returns the record as it was handed to the writer, a time still a ``datetime`` where the file
    holds its text; the file is ``folder / f"{record['id']}.json"``.

    A training's or a narrowing round's run is written as the window writes one now, a training on sets of recordings:
    with ``sets`` of one training before its first pass (``ONE_TRAINING``) unless ``sets`` is handed; every reader
    passes over such a run's history with none, as a page of the design before sets of recordings."""
    from core.gui.run import history
    from core.gui.run.questions import TRAINING_WORDS
    record = {name: None for name in history.FIELDS}
    if fields.get("word") in TRAINING_WORDS:
        record["sets"] = dict(ONE_TRAINING)
    record.update(fields)
    history.write(folder, record)
    return record


# ── the records the Checks page and a narrowing round read, written in seconds ──
@contextmanager
def _store_dated(store, created):
    """The store's clock, for the block, at ``created`` (a moment with its zone, kept as the store keeps one: in UTC), so
    that a record created in the block carries that moment and an id stamped from it, as a record the engine wrote then
    would. The clock is put back at the end. Nothing changes when ``created`` is None."""
    from datetime import timezone
    if created is None:
        yield
        return
    if created.tzinfo is None:
        raise ValueError("a record's moment needs its time zone")
    moment, real = created.astimezone(timezone.utc), store._clock
    store._clock = lambda: moment
    try:
        yield
    finally:
        store._clock = real


def _draw_figures(writer, titles) -> None:
    """A small picture for each of ``titles`` in the record being written, drawn on a bare ``Figure`` (never through
    pyplot, so nothing stays open) and saved where the writer says, so that the manifest lists it as the engine's figure
    is listed. Inside the writer's ``with`` block only."""
    from matplotlib.figure import Figure
    for title in titles:
        fig = Figure(figsize=(1, 1))
        fig.add_subplot().plot([0, 1], [0, 1])
        fig.savefig(writer.figure_path(title), dpi=20)


def _with_cell(cfg, cell):
    """What the writer reads a record's input files from when a cell file is named: the sources of ``cfg`` (none when it
    is None) with the cell file ``cell`` among them."""
    from types import SimpleNamespace
    return SimpleNamespace(model=getattr(cfg, "model", "NADROWSKI"), hw=getattr(cfg, "hw", None),
                           sources={**(getattr(cfg, "sources", None) or {}), "cell": str(cell)})


def _parents_by_id(parents: dict) -> dict:
    """``parents`` as the engine writes a record's parents, each by its record's id (a simulation set's by its folder's
    name, which has an id's form too); a ValueError, before anything is written, for one named otherwise."""
    for key, ref in parents.items():
        if not isinstance(ref, str) or not mf.ID_RE.match(ref):
            raise ValueError(f"a record's parent is named by its id, as the engine names it: {key} {ref!r} is no id")
    return dict(parents)


def write_diagnostic(store, cfg, *, diagnostic: str, variant: "str | None" = None, parents: "dict | None" = None,
                     settings: "dict | None" = None, results: "dict | None" = None, figures=(),
                     cell: "str | None" = None, created=None, name: str = "", note: str = "") -> str:
    """One ``diagnostic`` record written through ``store.create`` as every diagnostic function writes one: the
    ``diagnostic`` and ``variant`` it names, its ``parents`` (``{"posterior": id, "prior": id, ...}`` as that diagnostic
    names them, each by its id: a ValueError for one named otherwise), its ``settings`` (also copied into the
    configuration block, as the engine does) and its ``results`` (``check_results`` gives each check's), and one small
    picture for each title in ``figures``. ``cfg`` is a configuration or None (an empty configuration block). ``cell``
    is the path of an existing cell file, recorded as the record's input cell file with its hash. ``created`` is a
    moment with its zone: the record's creation moment and the stamp of its id, as the store writes them (UTC); now when
    None. No payload, no log and no fingerprint is written. Returns the record's id."""
    settings = {} if settings is None else dict(settings)
    parents = _parents_by_id(parents or {})
    with _store_dated(store, created):
        writer = store.create("diagnostic", cfg, name=name, note=note)
    if cell is not None:
        writer.cfg = _with_cell(cfg, cell)
    with writer:
        _draw_figures(writer, figures)
        writer.parents = parents
        writer.config.update(settings)
        writer.body = {"diagnostic": diagnostic, "variant": variant, "settings": settings,
                       "results": {} if results is None else dict(results)}
    return writer.id


def write_calibration(store, cfg, *, posterior: str, prior: str, results: "dict | None" = None, figures=(),
                      created=None, name: str = "", note: str = "") -> str:
    """One ``calibration`` record as the calibration stage writes it: parents ``posterior`` and ``prior`` (ids: a
    ValueError for one named otherwise), the three sizes of ``results`` copied into the configuration block, ``note`` as
    the record's note, and one small picture for each title in ``figures``. ``results`` defaults to
    ``check_results("calibration")["results"]``: a passing verdict at 2,000 datasets, 200 points and 1,000 samples, seed
    1840273. ``created`` as in ``write_diagnostic``. No payload, no log and no fingerprint is written. Returns the
    record's id."""
    parents = _parents_by_id({"posterior": posterior, "prior": prior})
    results = check_results("calibration")["results"] if results is None else dict(results)
    with _store_dated(store, created):
        writer = store.create("calibration", cfg, name=name, note=note)
    with writer:
        _draw_figures(writer, figures)
        writer.parents = parents
        writer.config.update({key: results[key] for key in ("n_cal", "cal_n_scales", "num_posterior_samples")
                              if key in results})
        writer.body = {"results": results}
    return writer.id


def _conditioning_of(mode: str) -> dict:
    """The conditioning block the engine writes for an observation of ``mode`` on a configuration of ``config.py``'s
    settings, built by the engine's own function: the summary's part, then a frequency-response observation's probe
    slots, a forced one's four forcing values, or a spontaneous one's nothing."""
    from types import SimpleNamespace
    from core import config
    forcing = {key: (0.0, (0.0, 1.0)) for key in ("amp", "freq", "phase", "offset")} if mode == "forced" else {}
    return mf.conditioning_block(SimpleNamespace(
        chi_mode=mode == "chi", chi_k_pad=config.CHI_K_PAD, chi_n_freqs=config.CHI_N_FREQS, chi_f0=config.CHI_F0,
        chi_freq_bounds=config.CHI_FREQ_BOUNDS, chi_max_cycles=config.CHI_MAX_CYCLES, force_params_dict=forcing))


def write_observation(store, cfg, *, name: str = "", note: str = "", digest: str = "0123456789abcdef",
                      mode: "str | None" = None, width: "int | None" = None) -> str:
    """One ``observation`` record, its manifest alone (no payload, so a loader refuses it; the readers of manifests
    read it): every key of its kind, ``note`` as its note, ``digest`` as the observation's digest and as the
    fingerprint the engine records, ``mode`` the kind of observation (the configuration's when None, else
    "spontaneous"), the conditioning block the engine writes for ``cfg``, or for ``mode`` on ``config.py``'s settings
    when ``cfg`` is None, with its width replaced by ``width`` when that is handed (the forcing part then the width
    less the summary's part), and an experimental source whose recordings are not listed. One of frequency response
    holds the frequencies its driven recordings were made at, one for each of the block's driven recordings, as the
    engine records them in the cell's units; one of another kind holds none. Returns the record's id."""
    mode = mode or getattr(cfg, "observation_mode", "spontaneous")
    conditioning = mf.conditioning_block(cfg) if cfg is not None else _conditioning_of(mode)
    if width is not None:
        conditioning = {**conditioning, "width": int(width),
                        "forcing_dim": int(width) - int(conditioning["input_dim"])}
    freqs = None
    if mode == "chi":
        freqs = [0.004 * 1.5 ** k for k in range(int(conditioning["chi_n_freqs"]))]
    with store.create("observation", cfg, name=name, note=note) as writer:
        writer.fingerprints["x_obs"] = digest
        writer.body = {"mode": mode, "conditioning": conditioning,
                       "x_obs_digest": digest, "T_obs_cell": 4.5, "n_obs": 4096, "forcing_vals": {},
                       "chi_obs_freqs": freqs,
                       "source": {"kind": "experimental", "recordings": [], "T_obs_s": 4.5, "F0_si": None,
                                  "forcing_params_si": None}}
    return writer.id


def write_set_observation(store, cfg, *, name: str = "", experiment: str = "development", recordings: int = 2,
                          digest: str = "0123456789abcdef", kind: str = "experimental") -> str:
    """One observation record on sets of recordings in ``store``, its manifest alone (no payload, so a loader refuses
    it; the readers of manifests read it), as the set path writes one for ``experiment``: ``recordings`` recordings of
    2 s at 1 ms, the first spontaneous and the rest driven, each listed in its source, ``digest`` its observation's
    digest, its source ``kind`` ("experimental", or "simulated" for a simulated cell). Returns the record's id."""
    listed = [{"path": f"cell_{at}.npy", "sha256": "0" * 64, "condition": "spontaneous" if at == 0 else "driven",
               "channel": "x", "frame_interval": 0.001, "frames": 2000, "length": 2.0}
              for at in range(recordings)]
    with store.create("observation", cfg, name=name) as writer:
        writer.fingerprints["x_obs"] = digest
        writer.body = {"mode": "sets",
                       "conditioning": {"experiment": experiment, "frame_interval": 0.001,
                                        "channel": {"name": "x"}, "width": 64},
                       "x_obs_digest": digest, "T_obs_cell": None, "n_obs": recordings, "forcing_vals": None,
                       "chi_obs_freqs": None,
                       "source": {"kind": kind, "experiment": experiment, "recordings": listed}}
    return writer.id


def set_region_dict(*, level: float = 0.999, n_directions: int = 5, digest: str = "0123456789abcdef",
                    parent: str = "") -> dict:
    """A narrowing round's region on sets of recordings as a kept round's record holds it: its level, its directions,
    the observation's digest it was drawn around and the posterior it was drawn from; the box itself left out, which
    the window never reads. For ``build_set_fit_record(region=)``."""
    return {"basis": "principal", "orientation": None, "axes": [], "lo": [], "hi": [], "theta_mean": [],
            "theta_std": [], "level": level, "n_directions": n_directions, "parent": parent,
            "observation_digest": digest, "design": "round", "prior_fingerprint": "", "left_out": 0, "drawn": 0}


def region_dict(dims=(0, 1), *, level: float = 0.9, n_latent: int = 4,
                x_obs_digest: str = "0123456789abcdef") -> dict:
    """A narrowing round's region as ``region_to_json`` writes it into a posterior's record and a kept training's: the
    real region class, an unrotated box of -1 to 1 along each of ``dims``, then its own conversion, so the shape is the
    engine's. For ``build_fit_record(region=)``."""
    from core.SBI.truncate import TruncationRegion
    box = TruncationRegion(list(dims), [-1.0] * len(dims), [1.0] * len(dims), level=level, n_latent=n_latent,
                           x_obs_digest=x_obs_digest)
    return mf.region_to_json(box)


# What a check's record holds, by the check's key, as the engine writes it. Only the fields the Checks page reads are
# written (the grids, the per-point rows and the other arrays of a diagnostic stay in its payload files, which are the
# engine's); every field written is one the engine writes, in the shape it writes it.
_UNSET = object()
#: The verdicts of the input-use check for a channel, as the engine writes them (the plain ones are "healthy",
#: "compressed" and "severely compressed").
ABLATION_INVISIBLE = "*** INVISIBLE -- the whole physical range does nothing ***"
ABLATION_NONFINITE = "NON-FINITE -- this perturbation drove the network to a NaN/Inf output"
ABLATION_DEAD = "constant in training (structurally dead)"
_NAMES = ("k", "lam", "f_max", "tau", "tau_c", "s")           # parameters of the Nadrowski box, in its order
#: The configured chi settings a probe check judged, as its record states them.
_CONFIGURED = {"chi_f0": 0.15, "chi_freq_bounds": [0.03, 0.3], "chi_k_pad": 12, "chi_min_cycles": 2.0,
               "chi_max_cycles": 64.0, "probe_count": 6}


def _band_point(length, multiplier, drive, *, noisy=False, captured=False):
    """One measured point of the frequency band as the engine records it: its measures at full length and under the
    cycle ceiling, each with the engine's verdict on them, and the share of the cell's own oscillation it keeps."""
    sup = 0.2 if captured else 0.9
    measure = {"cv": 0.3 if noisy else 0.1, "phase": 0.0, "snr": 10.0, "cycles": 5.0, "chi_mag": 1.0,
               "floor_masked": 1.0}
    verdict = ", ".join(tag for tag, on in (("noisy", noisy), ("captured", captured)) if on) or "pass"
    return {"length_s": length, "multiplier": multiplier, "drive": drive, "n_valid": 24, "nyquist_masked": 0,
            "harmonic": False, "sup": sup, "full": {**measure, "verdict": verdict},
            "capped": {**measure, "verdict": verdict},
            "caps": [{"cap": 64.0, **{key: measure[key] for key in ("cv", "phase", "snr", "cycles")},
                      "verdict": "noisy" if noisy else "pass"}]}


# What the probe checks wrote into their records, as those records hold it: the checks are gone, and the window still
# reads such a record an earlier PRISM made. The drive's phase, pi/2, which turned the sine builder's drive into a
# cosine, training's convention; the band check's two caveats; the mask audit's word on its seed; the drive study's note
# on the configured chi drive's own row; and the drive study's reading of a strength's own-peak ratio and its two picks.
DRIVE_PHASE = math.pi / 2.0
CAVEATS = (
    "The amplitude-spread, signal-over-floor and phase thresholds are conventions; only capture -- the "
    "drive taking over the cell's own oscillation -- is physical evidence against a probe.",
    "A probe whose low harmonic (up to the fifth) lands within a bin of the own-peak window as measured "
    "at that length is marked harmonic: harmonic power there inflates the not-captured measure and can "
    "hide capture.",
)
PROBE_LAYOUT = ("the probe count, the drawn multipliers and the duration draw come from training's own fixed "
                "probe-generator seed, so they do not change with the seed; the placement each row's own "
                "peak and recording length give them does")
CHI_F0_NOTE = ("its verdict depends on the detune, so this check cannot certify the configured chi drive; "
               "probes band judges that")


def drive_verdict(ratio, free_min: float, captured_max: float):
    """"free-running" at an own-peak ratio of ``free_min`` or more, "captured" at ``captured_max`` or less, "in
    between" otherwise, and None when the ratio was not measured."""
    if ratio is None:
        return None
    if ratio >= free_min:
        return "free-running"
    if ratio <= captured_max:
        return "captured"
    return "in between"


def drive_picks(rows: list) -> tuple:
    """The strongest free-running row and the weakest captured one, each None when there is none: the strongest
    free-running strength is the last of the unbroken run of free-running strengths from the weakest up, and the
    weakest captured strength is the first captured one."""
    strongest = None
    for row in rows:
        if row["verdict"] != "free-running":
            break
        strongest = row
    weakest = next((row for row in rows if row["verdict"] == "captured"), None)
    return strongest, weakest


def _band(band_holds=True, drive_holds=True, repeats=24):
    settings = {"lengths": [3.1, 6.2], "multipliers": [0.03, 0.1, 0.3], "drives": [0.15], "repeats": repeats,
                "cycle_caps": [20.0], "cv_max": 0.2, "phase_max": None, "snr_min": 3.0, "sup_min": 0.5,
                "peak_window": 0.1, "seed": 0, "drive_phase": DRIVE_PHASE, "configured": dict(_CONFIGURED)}
    points = [_band_point(length, multiplier, drive, noisy=band_holds is False and (length, multiplier) == (6.2, 0.1),
                          captured=drive_holds is False and (length, multiplier) == (3.1, 0.3))
              for length in settings["lengths"] for multiplier in settings["multipliers"] for drive in settings["drives"]]
    frequencies = []
    for multiplier in settings["multipliers"]:
        own = [point for point in points if point["multiplier"] == multiplier]
        frequencies.append({"multiplier": multiplier, "in_band": 0.03 <= multiplier <= 0.3, "harmonic": False,
                            "passes_full": all(point["full"]["verdict"] == "pass" for point in own),
                            "passes_capped": all(point["capped"]["verdict"] == "pass" for point in own),
                            "reasons": [f"{point['capped']['verdict']} at {point['length_s']:.2f} s, drive "
                                        f"{point['drive']:g}" for point in own if point["capped"]["verdict"] != "pass"]})
    drives = [{"drive": drive, "configured": True,
               "captured_in_band": [{"length_s": point["length_s"], "multiplier": point["multiplier"], "sup": point["sup"]}
                                    for point in points if point["drive"] == drive and point["sup"] < 0.5]}
              for drive in settings["drives"]]
    # The engine's own lines, which the window never shows: its reading of the cycle ceiling's rescue, its caveats,
    # and its summary.
    rescue = {"failed_full": 0, "shortened": 0, "rescued": 0,
              "reading": "no point needed the cycle ceiling: every point passes at full length"}
    summary = ["band [0.03, 0.3] x the cell's own frequency: measurable at every length tried",
               "drive 0.15: does not capture the cell anywhere in the band", rescue["reading"]]
    return {"settings": settings, "results": {"band_holds": band_holds, "drive_holds": drive_holds, "points": points,
                                              "frequencies": frequencies, "drives": drives, "cap_rescue": rescue,
                                              "wall": None, "caveats": list(CAVEATS), "summary": summary}}


def _audit(masked_fraction=0.379, num_runs=100, invariants_hold=True, attribution_holds=True, cross_check_holds=True,
           nonfinite=0, run_size=32):
    probes = num_runs * run_size * 7
    masked = round(masked_fraction * probes)
    if not 0 <= nonfinite <= masked:
        raise ValueError(f"{nonfinite} non-finite lock-ins cannot be more than the {masked} masked probes")
    leaf = {"too_slow_at_band_top": masked - nonfinite, "shortened_by_duration_draw": 0,
            "non_finite_lock_in": nonfinite}
    counts = {"cycle_floor": masked - nonfinite, **leaf}
    first = max(leaf, key=lambda cause: leaf[cause])                 # a tie goes to the earlier cause
    settings = {"num_runs": num_runs, "run_size": run_size, "chi_k_fixed": None, "seed": 0,
                "configured": {**_CONFIGURED, "probe_count": {"drawn_per_batch_from": [2, 12]}},
                "probe_layout": PROBE_LAYOUT}
    results = {
        "probes": probes, "live": probes - masked, "masked": masked, "masked_fraction": masked / probes,
        "causes": {cause: {"count": count, "share": count / probes} for cause, count in counts.items()},
        "invariants": {"non_finite_frequency": 0 if invariants_hold else 1, "at_or_above_nyquist": 0, "out_of_band": 0,
                       "hold": bool(invariants_hold)},
        "attribution": {"floor_label_at_or_above_the_floor": 0,
                        "shortened_label_at_full_length": 0 if attribution_holds else 1,
                        "holds": bool(attribution_holds)},
        "dominant_cause": first if masked and leaf[first] > 0 else None,
        "cross_check": {"row_ranges": num_runs,
                        "batches": {"expected": num_runs, "committed": num_runs if cross_check_holds else num_runs - 1},
                        "coverage": [], "mismatches": [], "abandoned_attempt_warnings": 0,
                        "holds": bool(cross_check_holds)}}
    return {"settings": settings, "results": results}


#: Where the input-use rows put each verdict's displacement: inside the band the engine's thresholds give that verdict
#: against a median among the healthy channels' (0.8 to 2.0), from its low end across its width.
_DISPLACED = {"healthy": (0.8, 1.2), "compressed": (0.03, 0.02), "severely compressed": (0.003, 0.002),
              ABLATION_INVISIBLE: (1e-9, 1e-9)}


def _input_use(a1="healthy", d3="healthy", compressed=3, invisible=0, nonfinite=0, rows=200_000, n_sweep=33):
    import math
    from core.SBI.statistics import FEATURE_LABELS, VALID_FLAG_LABELS
    labels = list(FEATURE_LABELS) + list(VALID_FLAG_LABELS) + ["logT"]       # the engine's summary channels
    named = {"A1_mean": a1, "D3_bimodality": d3}
    for verdict in named.values():
        if verdict not in (*_DISPLACED, ABLATION_NONFINITE, ABLATION_DEAD):
            raise ValueError(f"{verdict!r} is no verdict the input-use check writes")
    rest = [label for label in reversed(labels) if label not in named]
    if min(compressed, invisible, nonfinite) < 0 or compressed + invisible + nonfinite > len(rest):
        raise ValueError(f"{compressed}, {invisible} and {nonfinite} channels do not fit among {len(rest)}")
    verdicts = {label: "healthy" for label in labels}
    verdicts.update(named)
    for verdict, count in (("compressed", compressed), (ABLATION_INVISIBLE, invisible),
                           (ABLATION_NONFINITE, nonfinite)):
        for _ in range(count):
            verdicts[rest.pop(0)] = verdict
    swept = []
    for place, label in enumerate(labels):
        verdict, spread = verdicts[label], ((place + 1) * 0.6180339887) % 1.0       # spread over each band
        if verdict in _DISPLACED:
            low, width = _DISPLACED[verdict]
            swept.append((low + width * spread, label, verdict))
        else:
            swept.append((0.0 if verdict == ABLATION_DEAD else None, label, verdict))
    live = [d for d, _label, verdict in swept if verdict not in (ABLATION_DEAD, ABLATION_NONFINITE)]
    if 2 * sum(verdict == "healthy" for _d, _label, verdict in swept) <= len(live):
        raise ValueError("with this few healthy channels the median the engine judges by is not a healthy channel's, "
                         "and its verdicts would differ from these")
    med = float(torch.tensor(live).median()) if live else 0.0       # the lower of two middles, as the engine's is
    channels = []
    for d, label, verdict in sorted(swept, key=lambda row: (math.inf if row[0] is None else row[0], row[1])):
        constant = verdict == ABLATION_DEAD
        channels.append({"label": label, "max_disp": d, "rel_median": None if d is None else d / med,
                         "p1": 0.0 if constant else -1.0, "p99": 0.0 if constant else 1.0, "verdict": verdict})
    counted = {"constant": list(verdicts.values()).count(ABLATION_DEAD),
               "invisible": list(verdicts.values()).count(ABLATION_INVISIBLE),
               "nonfinite": list(verdicts.values()).count(ABLATION_NONFINITE)}
    results = {"n_rows": rows, "base_row": 0, "live_probes": 6, "median_disp": med, "channels": channels,
               "counts": {**counted, "usable": len(labels) - sum(counted.values()), "total": len(labels)},
               "accepted": []}
    return {"settings": {"rows": rows, "n_sweep": n_sweep}, "results": results}


def _rotation(eigenvalues=_UNSET, n_worst=3, top_n=4):
    if eigenvalues is _UNSET:
        eigenvalues = [1000.0, 300.0, 100.0, 30.0, 10.0, 3.0]
    count = len(_NAMES) if eigenvalues is None else len(eigenvalues)
    if not n_worst < count <= len(_NAMES):
        raise ValueError(f"{count} directions are too few or too many for {n_worst} worst ones and {len(_NAMES)} names")
    names = list(_NAMES[:count])
    directions, per_param, flat_axes = [], [], []
    for j in range(count):                      # an unrotated basis: direction j is parameter j alone
        loadings = [{"name": names[j], "loading": 1.0}] + [{"name": names[i], "loading": 0.0}
                                                           for i in range(count) if i != j]
        directions.append({"index": j, "eigenvalue": None if eigenvalues is None else float(eigenvalues[j]),
                           "loadings": loadings[:top_n]})
        bottom, top = float(j >= count - n_worst), float(j < 4)
        if bottom > 0.6:
            verdict = "UNMEASURED" if bottom > 0.95 else "very poor"
        elif bottom > 0.25:
            verdict = "poor"
        else:
            verdict = "good" if top > 0.5 else "moderate"
        per_param.append({"name": names[j], "bottom_share": bottom, "top4_share": top, "peak_dir": j,
                          "verdict": verdict})
        if bottom:
            flat_axes.append({"name": names[j], "share": 1.0, "loading": 1.0, "partners": []})
    results = {"P": count, "orthogonality": 1.0e-15,
               "eigenvalues": None if eigenvalues is None else [float(v) for v in eigenvalues],
               "directions": directions, "per_param": per_param, "flat_axes": flat_axes, "accepted": []}
    return {"settings": {"n_worst": n_worst, "top_n": top_n}, "results": results}


def _jacobian(observation_mode="chi", t_obs_s=4.5, condition_number=12.5, unmeasurable=(), degenerate_pairs=(),
              dead_channels=()):
    settings = {"m": 32, "m_noise": 128, "rel": 0.02, "min_valid": 0.5, "zero_tol": 0.05, "noise_eps": 1e-06,
                "t_obs_s": t_obs_s, "seed": 0}
    results = {"observation_mode": observation_mode, "T_obs_s": t_obs_s, "n_features": 40,
               "condition_number": condition_number, "unmeasurable": list(unmeasurable),
               "degenerate_pairs": [dict(pair) for pair in degenerate_pairs], "dead_channels": list(dead_channels)}
    return {"settings": settings, "results": results}


def _laplace(n_points=6, median_sd=0.1, frac_identified=1.0):
    names = _NAMES[:3]
    tags = ["GT"] + [f"prior{k}" for k in range(1, n_points)]
    settings = {"n_points": n_points, "m": 32, "m_noise": 128, "rel": 0.02, "min_valid": 0.5, "sd_identified": 0.3,
                "t_obs_s": 4.5, "seed": 0, "log_range_params": []}
    results = {"points": [{"tag": tag, "measurable": len(names)} for tag in tags],
               "per_param": [{"name": name, "unit": "range", "sd": [median_sd] * n_points, "median_sd": median_sd,
                              "frac_identified": frac_identified} for name in names],
               "accepted": []}
    return {"settings": settings, "results": results}


def _sbc(fraction_passed=1.0, repeats=10, n_cal=2000, samples=1000, chi_k_fixed=None):
    if chi_k_fixed is not None and not 1 <= int(chi_k_fixed) <= _CONFIGURED["chi_k_pad"]:
        raise ValueError(f"a fixed number of driven recordings is from 1 to the {_CONFIGURED['chi_k_pad']} probe "
                         f"slots, not {chi_k_fixed}")
    passed = round(fraction_passed * repeats)                     # a whole number of repeats
    per_param = [{"name": name, "ks_p_median": 0.5, "ks_p_min": 0.2, "frac_ks_below_05": 0.0,
                  "c2st_ranks_median": 0.5, "assumed": False} for name in _NAMES[:2]]
    settings = {"repeats": repeats, "n_cal": n_cal, "num_posterior_samples": samples, "cal_n_scales": None,
                "chi_k_fixed": None if chi_k_fixed is None else int(chi_k_fixed), "seed": 0}
    stratum = "pooled" if chi_k_fixed is None else f"k{int(chi_k_fixed)}"
    results = {"per_param": per_param, "n_valid": [n_cal] * repeats, "stratum": stratum, "kept_fraction": None,
               "accepted": [],
               "rank_verdict": {"per_repeat": [k < passed for k in range(repeats)],
                                "fraction_passed": passed / repeats, "scope": "rank-uniformity half only"}}
    return {"settings": settings, "results": results}


def _drive(oscillating=True, strongest_free_running=0.15, weakest_captured=0.8):
    force_scale, omega0, f_drive = 2.0, 0.01, 0.014
    settings = {"t_obs_s": 5.0, "repeats": 16, "detune": 1.4, "strengths": [0.05, 0.15, 0.4, 0.8], "free_min": 0.7,
                "captured_max": 0.1, "peak_window": 0.02, "clarity_min": 3.0, "seed": 0, "drive_phase": DRIVE_PHASE,
                "configured": dict(_CONFIGURED)}
    for given in (strongest_free_running, weakest_captured):
        if given is not None and given not in settings["strengths"]:
            raise ValueError(f"a pick is one of the strengths driven, {settings['strengths']}, not {given}")

    def ratio(strength):
        if not oscillating:
            return None                             # no clear oscillation: nothing is driven, nothing is read
        if strongest_free_running is not None and strength <= strongest_free_running:
            return 0.95
        return 0.05 if weakest_captured is not None and strength >= weakest_captured else 0.4

    rows = [{"strength": s, "cell_force": s * force_scale, "chi_median": 0.5 if oscillating else None,
             "plv_median": 0.5 if oscillating else None, "own_peak_ratio": ratio(s),
             "verdict": drive_verdict(ratio(s), settings["free_min"], settings["captured_max"])}
            for s in settings["strengths"]]
    strongest, weakest = drive_picks(rows)                     # the drive study's own choice from the verdicts
    if oscillating and ((strongest or {}).get("strength"), (weakest or {}).get("strength")) != (
            strongest_free_running, weakest_captured):
        raise ValueError(f"no verdicts the engine reads pick {strongest_free_running} and {weakest_captured}")

    def pick(row):
        return None if row is None else {"strength": row["strength"], "cell_force": row["cell_force"]}

    def forcing(row):
        return None if row is None else {"amp": row["strength"] * force_scale, "freq": f_drive, "phase": 0.0,
                                         "offset": 0.0}

    box = None if weakest is None else {
        "amp": [0.0, 3.0 * weakest["strength"] * force_scale], "freq": [omega0 / 10.0, omega0 * 10.0],
        "phase": [0.0, 6.283185307], "offset": [-50.0, 50.0]}
    chi = next(row for row in rows if row["strength"] == _CONFIGURED["chi_f0"])     # the configured drive's row
    results = {"oscillating": oscillating, "force_scale": force_scale, "strengths": rows,
               "strongest_free_running": pick(strongest), "weakest_captured": pick(weakest),
               "chi_f0_row": {"strength": chi["strength"], "own_peak_ratio": chi["own_peak_ratio"],
                              "verdict": chi["verdict"], "note": CHI_F0_NOTE},
               "suggested_forcing": {"free_running": forcing(strongest), "captured": forcing(weakest), "box": box},
               "notes": []}
    return {"settings": settings, "results": results}


def _calibration(passed=True, n_cal=2000, cal_n_scales=200, samples=1000, seed=1840273):
    from core import config, orchestrator
    names = list(_NAMES[:2])
    ks = [0.5, 0.5] if passed else [0.001, 0.5]
    results = {
        "sbc": {"per_param": [{"name": name, "ks_p": p, "c2st_ranks": 0.5, "c2st_dap": 0.5}
                              for name, p in zip(names, ks)]},
        "tarp": {"atc": 0.0123, "ks_p": 0.5, "num_bins": config.TARP_NUM_BINS},
        "informativeness": {"total_nats": 2.31, "sem_nats": 0.05, "per_param": None, "per_direction": None,
                            "n_used": n_cal, "n_dropped": 0,
                            "description": "the posterior learns 2.31 nats beyond the prior, most of it on k"},
        "kept_fraction": None, "n_cal": n_cal, "cal_n_scales": cal_n_scales,
        "num_posterior_samples": samples, "verdict": orchestrator.calibration_verdict(ks, names, [], 0.5),
        "seed": seed, "accepted": []}
    return {"results": results}


_CHECK_BUILDERS = {"band": _band, "audit": _audit, "input_use": _input_use, "identifiability": _rotation,
                   "pin_down": _jacobian, "fixed_number": _sbc, "drive_study": _drive, "across_prior": _laplace,
                   "calibration": _calibration}


def check_results(check: str, **given) -> dict:
    """What a check's record holds, as the engine writes it, ready to hand to the writer:
    ``{"settings": ..., "results": ...}`` for a diagnostic (``write_diagnostic(..., **check_results("band"))``) and
    ``{"results": ...}`` for the calibration (``write_calibration(..., **check_results("calibration"))``). Only the
    fields the Checks page reads are written, in the engine's shapes. Every default is a passing, ordinary record; the
    keywords change what the page reads (a TypeError for any other):

    - ``band``: ``band_holds``, ``drive_holds`` (True, False or None), ``repeats`` (a setting).
    - ``audit``: ``masked_fraction`` (0.379; the record holds the probes masked over the probes, as the engine divides
      them), ``num_runs`` (100), ``invariants_hold``, ``attribution_holds``, ``cross_check_holds`` (True each; False
      puts one finding in that consistency record alone), ``nonfinite`` (the masked probes that are non-finite
      lock-ins, 0), ``run_size`` (the simulations of each batch, 32).
    - ``input_use``: one row for each of the engine's summary channels, under its labels, sorted by displacement as the
      engine sorts them; ``a1``, ``d3`` (the verdicts of the channels ``A1_mean`` and ``D3_bimodality``: "healthy",
      "compressed", "severely compressed" or an ``ABLATION_*``), ``compressed`` (3), ``invisible``, ``nonfinite`` (0
      each: how many of the other channels have that verdict), ``rows``, ``n_sweep``. The counts are the verdicts
      counted; a ValueError for so few healthy channels that the engine would judge the others otherwise.
    - ``identifiability`` (the rotation): ``eigenvalues`` (a list, or None for a record whose eigenvalues were not
      kept; absent gives six), ``n_worst``, ``top_n``.
    - ``pin_down`` (the Jacobian): ``observation_mode``, ``t_obs_s``, ``condition_number``, ``unmeasurable``,
      ``degenerate_pairs`` (``{"a", "b", "cos"}`` each), ``dead_channels``.
    - ``fixed_number`` (SBC): ``fraction_passed`` (rounded to a whole number of the ``repeats``), ``repeats``,
      ``n_cal``, ``samples``, ``chi_k_fixed`` (None, the pooled record; a number from 1 to the probe slots holds the
      count fixed, in the settings and as the stratum ``k<number>``, and the record is written with that stratum as
      its variant: ``write_diagnostic(..., diagnostic="sbc", variant="k4", **check_results("fixed_number",
      chi_k_fixed=4))``, as the engine names a fixed-count record).
    - ``drive_study``: ``oscillating`` (False: nothing driven, so no strength has a reading or a verdict and nothing
      is picked or suggested, whatever picks are handed), ``strongest_free_running``, ``weakest_captured`` (strengths
      driven, or None; the verdicts are made so that the engine's own choice picks them, and a ValueError for a pick
      that is no strength driven or that no verdicts give).
    - ``across_prior`` (Laplace): ``n_points``, ``median_sd``, ``frac_identified``.
    - ``calibration``: ``passed`` (the verdict is the engine's own function over p-values that pass or fail),
      ``n_cal``, ``cal_n_scales``, ``samples``, ``seed``.

    KeyError for a check that writes no record (the comparison, the timing and the card test)."""
    if check not in _CHECK_BUILDERS:
        raise KeyError(f"{check}: no record of this check holds results to write")
    return _CHECK_BUILDERS[check](**given)


def card_and_programs(monkeypatch) -> list:
    """Every question put to the graphics card and every program started, from now to the test's end, each named in
    the list handed back: a program run (by the program's name), whether there is a card, the card's free memory,
    the memory the card holds for the program and the memory it uses, and the device check. Each of these six
    stand-ins records its call and answers as a card with room to spare would, so that the code behind it goes on
    as it goes on a computer with one, whatever an earlier test woke on the card. Beneath them every other public
    function of the card's package and of its memory module, and the other ways to start a program, are recorded by
    their names, each under the path it was called by, and passed through to the real call: a question put to the
    card some other way is named too."""
    import os
    import subprocess
    import torch
    from torch.cuda import memory as cuda_memory
    from core import config
    calls = []
    card = config.DeviceConfig(device=torch.device("cuda"), dtype=torch.float32, batch_size=2 ** 11)

    def passed_through(name, real):
        def stand_in(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)
        return stand_in

    # A function of the memory module is reachable by two paths, the package's name for it and the module's own, and
    # a call by the second passes through no stand-in set on the first: both are recorded, each by its own path.
    for space, prefix in ((torch.cuda, "torch.cuda"), (cuda_memory, "torch.cuda.memory")):
        for name in dir(space):
            value = getattr(space, name)
            if (not name.startswith("_") and callable(value) and not isinstance(value, type)
                    and str(getattr(value, "__module__", "")).startswith("torch.cuda")):
                monkeypatch.setattr(space, name, passed_through(f"{prefix}.{name}", value))
    monkeypatch.setattr(subprocess, "Popen", passed_through("subprocess.Popen", subprocess.Popen))
    monkeypatch.setattr(os, "system", passed_through("os.system", os.system))

    def recorded(words, answer):
        def stand_in(*args, **kwargs):
            calls.append(words(*args, **kwargs) if callable(words) else words)
            return answer
        return stand_in

    def program(command=(), *_args, **_kwargs):
        """The program a run was asked for, by its name: the first word of its command."""
        words = list(command) if isinstance(command, (list, tuple)) else str(command).split()
        return "the program " + (str(words[0]) if words else "")

    monkeypatch.setattr(subprocess, "run", recorded(program, subprocess.CompletedProcess((), 1, "", "")))
    monkeypatch.setattr(torch.cuda, "is_available", recorded("whether there is a card", True))
    monkeypatch.setattr(torch.cuda, "mem_get_info", recorded("the card's free memory", (8 * 2 ** 30, 16 * 2 ** 30)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", recorded("the card's memory held", 0))
    monkeypatch.setattr(torch.cuda, "memory_allocated", recorded("the card's memory in use", 0))
    monkeypatch.setattr(config, "detect_device", recorded("the device check", card))
    return calls


# What ``readings_of_a_run`` stands in for, by the last word of the module that defines each.
COUNTED_READINGS = {"training_checkpoint": ("peek",),
                    "history": ("read", "latest", "newest_unseen", "last_on", "last_measured_on", "duration",
                                "estimate", "runs_of"),
                    "plans": ("list_plans", "read_checked", "file_sha", "taken", "save_plan"),
                    "check_lineage": ("read_records",),
                    "cli": ("validate_gt_file",), "tsnpe_tab": ("observation_digests",),
                    "set_fit_state": ("kept_set_fits",), "set_average": ("unfinished_averages",)}
# What ``card_and_programs`` answers with a stand-in of its own, and the ways it names to start a program: a module of the
# window that bound one of these at its own import would be read past. The other public functions of the card's package
# it passes through are not listed here.
CARD_READINGS = {"config": ("detect_device",), "cuda": ("is_available", "mem_get_info", "memory_reserved", "memory_allocated"),
                 "subprocess": ("run", "Popen"), "os": ("system",)}


def readings_of_a_run(monkeypatch) -> list:
    """Every reading a page's first opening may not make while a run is live, from now to the test's end, each named in
    the list handed back: the card's and the programs' of ``card_and_programs``; a simulation set's files, whoever
    reads them, by the one call that loads one, and ``peek``, which finds no file and loads nothing in a store with no set; the run history's readers, ``read``
    among them, which every history file goes through, whichever reader asks; the check of a record's name, which reads
    every record of its kind; a list of the kept trainings or of the simulation sets, which reads every manifest of what
    a run may be writing; the epochs a run is expected to take, which reads the store's posteriors, counted only while
    a run is live, for a run's own start asks it just before; a record's manifest read whole, a posterior's, a prior's,
    an observation's or a simulation set's, by the store or, a saved posterior's, from the folder the store's listing
    names, and the search for a prior by its fingerprint, which reads every prior's;
    the plans: a model's folder listed, a plan read and checked, the file of the plan in use read for its hash, a name
    looked for among the plans and a plan written; and the checks' records: every check record's manifest, the pass
    rule's records of the saved posteriors, each read from its folder, a list of
    the check records, which a check's run writes, a record's text by the store, which reads every manifest of its
    kind, and a record's figures, read as its result is made; a cell file's check against the configuration in use; and each
    observation's digest, read from its record; the kept trainings on sets of recordings, the averages begun and not
    finished, and an experiment's file read by the draft that names it (the files under a model's folder git does not
    hold as committed are asked of git, a program). Each is passed through to the real call. Home, whose "Last runs" lists the
    live run, reads the history at every opening, so a test that opens Home during a run finds ``latest`` and ``read``
    here, and says so."""
    import torch
    from core import cli
    from core.artifacts import ArtifactStore
    from core.SBI import training_checkpoint
    from core.gui import check_lineage, plans
    from core.gui.run import history
    from core.gui.panels.inference import posterior_tab, tsnpe_tab
    from core.gui.run.controller import RunController
    from core.gui.widgets.result_region import ResultRegion
    from core.gui.session import ConfigDraft
    from core.SBI import set_average, set_fit_state
    calls = card_and_programs(monkeypatch)

    def counted(space, name, words, when=lambda *_args, **_kwargs: True):
        real = getattr(space, name)

        def stand_in(*args, **kwargs):
            if when(*args, **kwargs):
                calls.append(words)
            return real(*args, **kwargs)

        monkeypatch.setattr(space, name, stand_in)

    spaces = {"training_checkpoint": training_checkpoint,
              "history": history, "plans": plans, "check_lineage": check_lineage, "cli": cli, "tsnpe_tab": tsnpe_tab,
              "set_fit_state": set_fit_state, "set_average": set_average}
    for home, names in COUNTED_READINGS.items():
        for name in names:
            counted(spaces[home], name, name)
    counted(torch, "load", "a simulation set's file")
    counted(ArtifactStore, "assert_name_free", "assert_name_free")
    counted(ArtifactStore, "list", "a list of what a run writes",
            lambda _store, kind: kind in ("fit", "simulation", "diagnostic", "calibration"))
    counted(ArtifactStore, "read_log", "a record's text")
    counted(RunController, "expected_epochs", "expected_epochs", lambda held, _spec: held.is_live())
    counted(ArtifactStore, "get", "a record's manifest",
            lambda _store, kind, *_args, **_kwargs: kind in ("posterior", "prior", "observation", "simulation"))
    counted(posterior_tab, "saved_manifest", "a record's manifest", lambda row: row.kind == "posterior")
    counted(posterior_tab, "saved_manifest", "a pass rule's record", lambda row: row.kind != "posterior")
    counted(ArtifactStore, "find_prior_by_fingerprint", "find_prior_by_fingerprint")
    counted(ResultRegion, "set_pictures", "a record's figures", lambda _region, pictures: bool(pictures))
    counted(ConfigDraft, "read_experiment", "an experiment's file")
    return calls


# The builders: every window, part, inference screen and bare run host a suite needs is made by one
# of these, so a constructor's arguments are written in one place. Plain functions, never
# fixtures: a module-scoped fixture builds before any function-scoped one is set up. Each hands what
# it made to the record in tests/_built.py, and tests/conftest.py's _built_widgets_let_go deletes it
# when the test that built it ends; what a fixture of wider scope built is left alone.
def build_window():
    """The whole window, a ``MainWindow``, built anew at every call, with Home alone of its parts: each
    other part is built when the test first opens it or asks the window for it (``part``, ``panel``). It is
    not shown and not closed, and it is let go when the test that built it ends: deleted by its own deferred
    delete, never closed, because closing one writes settings. A test that wants its window closed closes it
    itself; one that needs a window beyond its own end builds it in a fixture of wider scope."""
    qt_app()
    from core.gui.main_window import MainWindow
    return _built.keep(MainWindow())


def build_part(cls, **kwargs):
    """One part of the window -- a panel, a screen, a step of the inference screen -- as
    ``cls(**kwargs)``, built anew at every call and let go when the test that built it ends. The class
    is the caller's: the caller's own import of it says where the class lives, and moving a class
    fails only the tests that use it."""
    qt_app()
    return _built.keep(cls(**kwargs))


def build_inference(*, session=None, cfg=None, plans=None):
    """The inference SCREEN, built anew at every call and let go when the test that built it ends; its
    steps are reached from it, and they go with it. ``plans`` is the folder of plans it is handed, its
    own and no other; ``session`` is assigned when given, then ``cfg`` is installed when given
    (``install_config``), and that is all: the gates are refreshed only as the constructor and ``install_config``
    refresh them themselves, so a test that writes to the session afterwards refreshes them on its own line."""
    qt_app()
    from core.gui.screens.inference_screen import InferenceScreen
    screen = _built.keep(InferenceScreen(plans=plans))
    if session is not None:
        screen.session = session
    if cfg is not None:
        install_config(screen, cfg)
    return screen


def install_config(screen, cfg) -> None:
    """A configuration set IN PLACE on the inference screen ``screen``, as a test sets one: held by its session, then
    its gates and its steps' states worked out again, each step reading the configuration in use as it draws. No
    page does this: a configuration comes into use with its prior (``InferenceScreen.take_prior``), which lets go of
    what depended on the prior held."""
    screen._fan_out(cfg)
    screen.refresh_gates()


#: The model of one's own a training on sets of recordings trains, the one step 1 lists while the models of one's own are
#: registered, and the experiment its list opens on.
TYPED_MODEL = "HAIRBUNDLEGATINGSPRING3D"
USUAL_EXPERIMENT = "development"


@contextmanager
def models_of_your_own():
    """Every model of one's own registered from its file for the block, the typed model among them, as the window and
    the command line register them as they start; those this registered are taken out again as the block ends, however
    it ends. Step 1 lists the typed model only while it is registered."""
    from core import registry
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert TYPED_MODEL in registry.user_model_names(), registry.load_errors
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)

def hopf_listed(monkeypatch, *more, units: bool = False) -> None:
    """Hopf listed on step 1 after the typed model, and ``more`` after it, as further models a training on sets of
    recordings trains, each reading the typed model's experiments: so that a test can choose another model on the form.
    With ``units``, Hopf's units file is read as "ms nm", so that its units differ from the typed model's. Bound before
    the window is built, on the list the window reads (``core.SBI.set_models.trainable_models``)."""
    from core import config
    from core.Helpers import file_manager
    from core.SBI import set_models
    monkeypatch.setattr(set_models, "trainable_models", lambda: (TYPED_MODEL, "HOPF", *more))
    own = config.experiments_folder
    monkeypatch.setattr(config, "experiments_folder",
                        lambda model: own(TYPED_MODEL if str(model).upper() in ("HOPF", *more) else model))
    if units:
        kept = file_manager.parse_units_file
        monkeypatch.setattr(file_manager, "parse_units_file",
                            lambda path: ("ms", "nm") if "hopf" in str(path).lower() else kept(path))


def sets_draft(model: str = TYPED_MODEL, experiment: str = USUAL_EXPERIMENT, **over):
    """A draft of step 1 as "Apply model and options" makes one: ``model`` trained for ``experiment``, read by the hybrid
    (the generic numbers whole and the learned part) with the model's own units, unless ``over`` says otherwise."""
    from core.gui.session import ConfigDraft
    return ConfigDraft(model=model, experiment=experiment, **over)


def todays_draft(model: str = "NADROWSKI", **over):
    """A draft of step 1 that trains for no experiment, as a test holds one to see what a step does with a model whose
    configuration the steps read but whose training the window does not start: ``model``, no experiment, the model's
    own units, unless ``over`` says otherwise (``units_override``)."""
    from core.gui.session import ConfigDraft
    return ConfigDraft(model=model, experiment="", **over)


def install_draft(screen, draft) -> None:
    """A draft of step 1 held IN PLACE by the session of the inference screen ``screen``, as a test sets one: the Prior
    step told of it, then the gates and the steps' states worked out again. Nothing is remembered and nothing held is
    let go, as applying the step would."""
    screen.session.draft = draft
    screen.prior_panel.on_draft_set(draft)
    screen.refresh_gates()


def typed_cfg(bounds: str = "master.txt"):
    """A real SimConfig of the typed model, as a draft of it builds one on the bounds file ``bounds`` of its own folder
    (the one the Prior step lists for it), CPU device: made while the typed model is registered, as the window registers
    it as it starts, with its labels; the registration is taken out again after."""
    from core import config
    with models_of_your_own():
        return sets_draft().make_config(str(config.bounds_folder(TYPED_MODEL) / bounds), hw=config.cpu_device())


def set_posterior_record(store, cfg, *, prior: str, experiment: str = USUAL_EXPERIMENT, name: str = "post",
                         prior_model: "str | None" = None, over: "dict | None" = None, parents: "dict | None" = None,
                         **shape):
    """A posterior record of a training on sets of recordings in ``store``, of ``cfg``'s model, trained from the prior
    ``prior`` (its id) for the experiment ``experiment``: its body's mode ``sets`` and its conditioning's prior and
    experiment as the set path writes them, the prior's model ``prior_model`` (``cfg``'s when None); a stand-in payload,
    for what reads its manifest alone, of the shape ``shape`` names as ``_posterior_artifact`` takes it (``amortized``
    and ``region`` for a narrowed one). ``over`` sets more of its record by path, as ``_posterior_artifact`` takes it
    (``("config", "averaging")`` for a training's place in an average); ``parents`` adds to the parents it names."""
    return _posterior_artifact(store, cfg, name=name, parents={"prior": prior, **(parents or {})}, **shape, over={
        ("mode",): "sets",
        ("conditioning",): {"prior": {"id": prior, "model": prior_model or cfg.model},
                            "experiment": {"name": experiment}, "sets": [{"name": "generic"}], "learned": True},
        **(over or {})})


#: The name of the prior a Training step on sets of recordings holds in the suites.
SET_PRIOR = "tier1_prior"


@contextmanager
def training_of_the_typed_model(tmp_path, monkeypatch, *, view: str = "training", experiment: str = "development",
                                 prior: bool = True):
    """The Training step of the inference screen on its own store: a draft of the typed model trained for
    ``experiment`` held, its configuration on the model's own master file, and, with ``prior``, a prior made for the
    model on its own kernel in use as the set training takes it; ``view`` shown and read: (screen, page, cfg, prior)."""
    from core import cli, config
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.SBI import set_records
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")), models_of_your_own():
        screen = build_inference()
        install_draft(screen, sets_draft(experiment=experiment))
        cfg = typed_cfg()
        install_config(screen, cfg)
        loaded = None
        if prior:
            made = _prior_artifact(default_store(), cfg, name=SET_PRIOR).id
            loaded = set_records.load_training_prior(default_store(), cfg, made)
            screen.session.inf_prior = loaded
            screen.refresh_gates()
        page = screen.posterior_panel
        page.show_view(view)
        page.read_facts()
        yield screen, page, cfg, loaded


def recording_dispatch(monkeypatch, started: bool = True) -> list:
    """Every run a page asks for from now on, recorded as ``(fn, args, kwargs)`` and never started: True, or
    ``started``, answered for each."""
    from core.gui.run.controller import RunController
    seen = []
    monkeypatch.setattr(RunController, "dispatch",
                        lambda held, fn, *args, **kwargs: (seen.append((fn, args, kwargs)), started)[1])
    return seen


def averaging_block(member: int, trainings: int, average: str = "tier1_avg", *, finished=(), seeds=None) -> dict:
    """A training's place in an average as its records hold it under ``averaging``: the ``member``-th of
    ``trainings``, of the average ``average`` (asked for under that name), the trainings before it finished as the
    posteriors ``finished``, each training seeded from 1 up unless ``seeds`` says otherwise and named after the
    average."""
    return {"average": average, "trainings": trainings, "member": member,
            "seeds": list(seeds or range(1, trainings + 1)), "finished": list(finished),
            "names": [f"{average}_{at}" if average else "" for at in range(1, trainings + 1)], "asked": average}


def averaged_record(store, cfg, *, prior: str, members, experiment: str = USUAL_EXPERIMENT, name: str = "avg",
                    region=None):
    """An average's posterior record in ``store``, as the set path writes one: its members the posteriors ``members``
    (ids), named among its parents and in its training block; narrowed with ``region``."""
    return set_posterior_record(
        store, cfg, prior=prior, experiment=experiment, name=name,
        parents={f"member_{at}": ref for at, ref in enumerate(members, start=1)},
        **({} if region is None else {"amortized": False, "region": region}),
        over={("training",): {"averaged": {"members": [{"id": ref} for ref in members]}}})


def build_set_fit_record(store, *, model: str = TYPED_MODEL, prior: str = "20261201T000000", passes: int = 41,
                         stopped: "str | None" = "on_purpose", posterior_name: str = "",
                         averaging: "dict | None" = None, region: "dict | None" = None, note: str = "",
                         unresumable: "str | None" = None, saved_at: "str | None" = None, seed: int = 7,
                         knobs: "dict | None" = None, parents: "dict | None" = None) -> str:
    """A kept training on sets of recordings' record, its manifest alone, written through ``write_fit_manifest`` into a
    new folder of ``store``, as the set trainer keeps one after a pass: its identity names the set design, the
    generic set whole and the learned part, its settings (``seed`` and the built-in sizes, or ``knobs``), and the code
    and the libraries as this process loaded them, so that it can be resumed now unless ``unresumable`` says why not;
    its configuration names ``model`` and holds the sizes, the seed, the learned part and, for a training of an
    average, ``averaging`` (``averaging_block``); its parents name ``prior`` and ``parents`` more. ``region`` makes it a
    narrowing round's. Returns the record's id."""
    from core.artifacts import write_fit_manifest
    from core.SBI import fit_state, set_fit_state, set_training
    sizes = {"wall_s": set_training.SetRecipe().wall_s, "pass_rows": set_training.PASS_ROWS,
             "validation_rows": set_training.VALIDATION_ROWS, "max_passes": set_training.MAX_PASSES,
             "batch_frames": 4096, "call_frames": 65536, **(knobs or {})}
    identity = {"design": set_fit_state.DESIGN, "family": {"frame_interval": 0.001}, "sets": [["generic", 1, None]],
                "settings": {"learned": True, "seed": seed, **sizes}, "code": set_fit_state.present_code(),
                "libraries": fit_state.loaded_libraries()}
    body = _fit_body(passes=passes, stopped=stopped, posterior_name=posterior_name, unresumable=unresumable,
                     identity=identity, saved_at=saved_at, region=region)
    config = {"model": model, **sizes, "seed": seed, "learned": True,
              **({} if averaging is None else {"averaging": averaging})}
    return write_fit_manifest(store.new_fit_dir(), body=body, note=note, config=config,
                              parents={"prior": prior, **(parents or {})}).id


#: The levels a set calibration reads each parameter's coverage at, and the parameters its records name in the suites:
#: the temperature, which the floor leaves out, last.
SET_LEVELS = (0.5, 0.8, 0.9, 0.95)
SET_PARAMETERS = ("k_gs", "x_c", "temp")


def build_set_calibration_record(store, cfg, *, posterior: str, prior: str, design: str = "bench",
                                 passes: bool = True, spread: float = 0.645, created=None) -> str:
    """A calibration of a set posterior's record in ``store`` as the set path writes one, of the posterior ``posterior``
    trained from the prior ``prior``, at ``design``: each of ``SET_PARAMETERS`` covered at each of ``SET_LEVELS`` a
    little over its level, against a line under it, with a narrowing of 0.6 (``passes`` False puts the first parameter's
    coverage at 0.95 under its line); its floor, the narrowing averaged over every parameter but the temperature,
    ``spread``; made at ``created`` (now when None). Returns its id."""
    parameters = []
    for at, name in enumerate(SET_PARAMETERS):
        coverage = [{"level": level, "coverage": round(level + 0.003, 3), "line": round(level - 0.03, 3), "holds": True}
                    for level in SET_LEVELS]
        if not passes and at == 0:
            coverage[-1] = {"level": 0.95, "coverage": 0.81, "line": 0.92, "holds": False}
        parameters.append({"name": name, "coverage": coverage, "holds": all(one["holds"] for one in coverage),
                           "rank_histogram": [10] * 20, "mean_coverage_error": 0.003, "narrowing": 0.6})
    results = {"mode": "sets", "check": "calibration", "design": {"name": design, "sha256": "0" * 64}, "seed": 1,
               "n_samples": 1000, "observations": {"simulated": 200, "read": 200, "left_out": 0,
                                                   "time_scales_redrawn": 0},
               "parameters": parameters, "passes": passes,
               "floor": {"parameters": list(SET_PARAMETERS[:-1]), "spread": spread, "temperature": 0.97},
               "non_finite_draws": {"draws": 0, "observations": 0, "unranked": 0}}
    return write_calibration(store, cfg, posterior=posterior, prior=prior, results=results, created=created)


def build_set_predictive_record(store, cfg, *, posterior: str, prior: str, design: str = "bench", flagged: int = 0,
                                read: int = 100, references: "dict | None" = None, first: int = 1,
                                most_flagged: int = 7, created=None) -> str:
    """A predictive check of a set posterior's record in ``store`` as the set path writes one, of the posterior
    ``posterior`` trained from the prior ``prior``, at ``design``: ``flagged`` of the ``read`` simulated cells flagged;
    its references, each flagged of 100 read (``references`` by its key, white noise, a pure tone and cells outside the
    box: none, three and none unless it says otherwise); and the figures of its ``first`` cell and its most flagged,
    each statistic's, as the set path titles them; made at ``created`` (now when None). Returns its id."""
    hits = {"white_noise": 0, "pure_tone": 3, "outside_the_box": 0, **(references or {})}
    reference = {key: {"observations": 100, "read": 100, "flagged": hit, "unreachable": 0, "share": hit / 100}
                 for key, hit in hits.items()}
    reference["pure_tone"]["frequency"] = 31.64
    reference["outside_the_box"]["past_the_guard"] = 0
    results = {"mode": "sets", "check": "predictive", "design": {"name": design, "sha256": "0" * 64}, "seed": 1,
               "draws": 200, "tests": 6, "level": 0.9, "statistics": {"names": ["spectrum", "amplitude", "increments"]},
               "observations": {"simulated": read, "read": read, "left_out": 0, "time_scales_redrawn": 0},
               "per_observation": [], "flagged": flagged, "unreachable": 0,
               "passes": flagged <= 0.04 * read, "references": reference,
               "figures": {"first": first, "most_flagged": most_flagged}}
    titles = [f"Observation {number}, {kind}" for number in dict.fromkeys((first, most_flagged))
              for kind in ("spectrum", "amplitude", "increments")]
    return write_calibration(store, cfg, posterior=posterior, prior=prior, results=results, figures=titles,
                             created=created)


def build_pass_rule_record(store, cfg, *, posterior: str, prior: str, designs: dict, full_size: bool = True,
                           created=None, records: "dict | None" = None) -> str:
    """A pass rule's record in ``store`` as the set path writes one, of the posterior ``posterior`` trained from the
    prior ``prior``: for each design ``designs`` names (by its name, the rule's three or its round's, "round") whether
    it passed, with its least coverage at 0.95, its floor and its flagged count, and the ids of the calibration's and
    the predictive check's records it wrote there, by the design in ``records`` (a pair; none unless named); read at the
    checks' full sizes unless ``full_size`` is False; made at ``created`` (now when None). Returns its id."""
    records = records or {}
    entries = [{"name": name, "sha256": "0" * 64, "calibration": records.get(name, ("", ""))[0],
                "predictive": records.get(name, ("", ""))[1], "coverage_holds": passed,
                "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.95 if passed else 0.81,
                                   "line": 0.9},
                "floor": {"spread": 0.1, "temperature": 1.0, "judged": True, "bar": 0.2, "holds": passed},
                "flagged": 0 if passed else 2, "predictive_read": 50, "predictive_passes": passed, "passes": passed}
               for name, passed in designs.items()]
    linked = {f"{kind}_{name}": ref for name, pair in records.items()
              for kind, ref in zip(("calibration", "predictive"), pair) if ref}
    return write_diagnostic(store, cfg, diagnostic="sets", variant="pass rule",
                            parents={"posterior": posterior, "prior": prior, **linked},
                            settings={"designs": list(designs), "observations": 200, "n_samples": 1000,
                                      "predictive_observations": 50, "seed": 1},
                            results={"mode": "sets", "what": "set pass rule", "full_size": full_size, "seed": 1,
                                     "designs": entries, "passes": all(designs.values())},
                            created=created)


def build_step_record(store, cfg, *, posterior: str, prior: str, design: str = "bench", accuracy: "float | None" = 0.5,
                      line: float = 0.515, mean: "float | None" = -0.05, standard_error: "float | None" = 0.04,
                      created=None) -> str:
    """A step check's record in ``store`` as the set path writes one, of the posterior ``posterior`` trained from the
    prior ``prior``, at ``design``: its classifier's ``accuracy`` against its chance ``line`` (no classifier when
    ``accuracy`` is None), and the paired difference of the log densities, ``mean`` with its ``standard_error``, beyond
    three of them as the set path judges it; made at ``created`` (now when None). Returns its id."""
    classifier = None if accuracy is None else {
        "pairs": 1000, "left_out": 0, "scored": 500, "right": round(accuracy * 500), "accuracy": accuracy, "line": line,
        "past_chance": accuracy > line, "ways": 5}
    errors = mean / standard_error if mean is not None and standard_error else None
    beyond = None if standard_error is None or mean is None else abs(mean) > 3 * standard_error
    return write_diagnostic(store, cfg, diagnostic="sets", variant="step",
                            parents={"posterior": posterior, "prior": prior},
                            settings={"design": design, "observations": 2000, "seed": 1},
                            results={"mode": "sets", "what": "set step", "design": {"name": design, "sha256": "0" * 64},
                                     "seed": 1, "step_divisor": 2,
                                     "observations": {"simulated": 2000, "read": 2000, "left_out": 0},
                                     "classifier": classifier,
                                     "log_density": {"observations": 2000, "left_out": 0, "mean": mean,
                                                     "standard_error": standard_error, "errors": errors,
                                                     "beyond": beyond}},
                            created=created)


def build_input_use_record(store, cfg, *, posterior: str, prior: str, rises: "dict | None" = None,
                           members: "tuple | None" = None, created=None) -> str:
    """A record of the use of each part of the input in ``store`` as the set path writes one, of the posterior
    ``posterior`` trained from the prior ``prior``: each part's rise of the loss (``rises``, by part); for an average
    the same for each of its ``members`` (the ids of its trainings); made at ``created`` (now when None). Returns its
    id."""
    rises = {"spontaneous": 0.12, "driven": 0.03} if rises is None else rises
    parts = [{"part": part, "rise": rise, "standard_error": 0.01, "rows": 8192, "left_out": 0}
             for part, rise in rises.items()]
    results = {"mode": "sets", "what": "set input use", "seed": 1, "rows": {"drawn": 8192, "read": 8192, "left_out": 0}}
    if members:
        results["members"] = [{"member": k + 1, "posterior": member, "loss": 1.5, "parts": parts}
                              for k, member in enumerate(members)]
    else:
        results.update(loss=1.5, parts=parts)
    return write_diagnostic(store, cfg, diagnostic="sets", variant="input use",
                            parents={"posterior": posterior, "prior": prior}, settings={"rows": 8192, "seed": 1},
                            results=results, created=created)


def build_timing_record(store, cfg, *, prior: str, experiment: str = "development", pass_s: float = 74.0,
                        minutes: float = 360.0, created=None) -> str:
    """A timing of a short fit's record in ``store`` as the set path writes one, made from the prior ``prior`` for the
    experiment ``experiment``: one pass of ``pass_s`` seconds, and a training of about ``minutes``; made at ``created``
    (now when None). Returns its id."""
    return write_diagnostic(store, cfg, diagnostic="sets", variant="timing", parents={"prior": prior},
                            settings={"experiment": experiment, "seed": 1, "wall_s": 21600.0},
                            results={"mode": "sets", "what": "set timing",
                                     "experiment": {"name": experiment, "sha256": "0" * 64}, "seed": 1,
                                     "seconds": {"preparation": 30.0, "scaling": 5.0, "pass": pass_s,
                                                 "validation": 4.0},
                                     "estimate": {"wall_s": 21600.0, "max_passes": 1000, "passes": 280,
                                                  "stop": "wall_clock", "minutes": minutes, "rows_an_hour": 1.0e6}},
                            created=created)


# The class of a bare run host, made the first time one is asked for (``run_host_class``).
_RUN_HOST: list = []


def run_host_class():
    """The class of a bare run host: the suites' own page that hosts runs, with the shared run machinery
    (``RunHost`` first among its bases, as on every page of the window) and nothing of a step. Its form is
    ``controls``, a column that a run locks, laid out by ``controls_layout``; beside it ``results``, the stack of
    its ``figures`` and its run's page, ``run_view``. ``figures`` holds "How the run went", the ``figure_stack``
    and, under it, the page's own lines (``log_pane``), laid out by ``figures_layout``; the run's page takes the
    figure stack while it shows and gives it back there. It keeps no selection. Made once, and named nowhere in
    the window."""
    if not _RUN_HOST:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget
        from core.gui.panels.run_host import RunHost
        from core.gui.widgets.figure_stack import FigureStack
        from core.gui.widgets.log_pane import LogPane

        class BareRunHost(RunHost, QWidget):
            def __init__(self, parent=None):
                super().__init__(parent)
                self._enrol()
                self.controls = QWidget()
                self.controls_layout = QVBoxLayout(self.controls)
                self.controls_layout.setAlignment(Qt.AlignTop)
                self.figure_stack, self.log_pane = FigureStack(), LogPane()
                self.run_view = self._new_run_page()
                self.run_view.setObjectName("run")
                self.run_view.back.connect(self._back_to_the_form)
                self.run_view.how_link.clicked.connect(self.show_run)
                self.figures = QWidget()
                self.figures.setObjectName("figures")
                self.figures_layout = QVBoxLayout(self.figures)
                self.figures_layout.setContentsMargins(0, 0, 0, 0)
                self.figures_layout.addWidget(self.run_view.how_link, 0, Qt.AlignLeft)
                self.figures_layout.addWidget(self.figure_stack, 1)
                self.figures_layout.addWidget(self.log_pane)
                self.results = QStackedWidget()
                self.results.addWidget(self.figures)
                self.results.addWidget(self.run_view)
                row = QHBoxLayout(self)
                row.addWidget(self.controls)
                row.addWidget(self.results, 1)

            def own_line(self, text, level="info"):
                self.log_pane.append_line(text, level)

            def _figures_leaving(self):
                """Nothing is kept: the figures go back where they stood."""

            def _figures_back(self, stack):
                self.figures_layout.insertWidget(self.figures_layout.indexOf(self.log_pane), stack, 1)

            def refresh_local_gates(self):
                """No control of its own is greyed."""

            def save_settings(self, qs):
                """Nothing is remembered."""

            def restore_settings(self, qs):
                """Nothing is read back."""

        _RUN_HOST.append(BareRunHost)
    return _RUN_HOST[0]


def build_run_host(cls=None):
    """A bare run host (``run_host_class``). With no argument it is an instance of a new subclass of that class made at
    this call, named ``P`` (the name tests/_runs.py knows a bare run host by), whose runs are any call it is handed,
    described alike: a run with no place in the window, which keeps no file and leaves nothing to acknowledge; with a
    class, an instance of that class. It is let go when the test that built it ends."""
    qt_app()
    from core.gui.run.model import RunSpec
    if cls is not None:
        return _built.keep(cls())

    class P(run_host_class()):
        def run_spec(self, fn, *args, **kwargs):
            return RunSpec("Run", None, keeps_files=False)

    return _built.keep(P())


# Two sentences of the length a real fact has at the window's least width: each wraps to two lines at 900 wide.
TWO_LINES = ("The saved set for these settings holds 4,812 of 5,000 batches, so this run continues it from where it "
             "stopped and adds the rest; nothing that was saved is simulated again.")


def _the_stand_in_page(step: str = "training"):
    """The class of the page ``build_step_page`` makes when it is handed none, built for the step ``step`` (a key of the six steps): a step as awkward as a real one. Its form
    holds a grouped number, a float, a list and a ticked field among the main settings and in the fold, the name and the
    note of a required record, and a value that is only shown; its main button has the longest words a real one has; and
    one rule read live on "Batches", said under the field at every drawing, as every ruled row of a real page is. It
    keeps what it is told: ``readings``, how often its disk was read; ``pressed``, how often its button got through;
    ``said``, the facts it hands the foot; ``in_use``'s words in ``held``."""
    from PySide6.QtWidgets import QPushButton
    from core.gui.panels.inference.step_page import StepPage
    from core.gui.step_facts import Fact
    from core.gui.widgets.choice import Choice
    from core.gui.widgets.form import NameAndNote, TickedField
    from core.gui.widgets.labeled_inputs import FloatField, IntField

    class _Page(StepPage):
        def __init__(self, screen, parent=None):
            super().__init__(screen, "A step", "One plain sentence under the page's title.", step=step,
                             parent=parent)
            self.readings = self.pressed = 0
            self.said, self.held, self.words = (), ("", ""), "Build a new prior (about a minute and a half)"
            self.nothing = False
            self.head_button = QPushButton("&Use a saved one instead…")
            self.head.add_action(self.head_button)
            self.kind_choice = Choice()
            self.kind_choice.addItem("Set by the bounds file", False)
            self.kind_choice.addItem("Frequency response", True)
            form = self.form
            form.set_side_heading("This run")
            form.add("num_runs", IntField(5000, grouped=True), "batches", usual=5000, label="Batches")
            form.add("chi_mode", self.kind_choice, usual=False, label="Kind of observation")
            form.add("learning_rate", FloatField("0.0005"), usual=0.0005, folded=True, help_text="How far a step goes.",
                     label="Learning rate")
            form.add("run_size_cap", TickedField(IntField("0", grouped=True), "Automatic", 0), usual=0, folded=True,
                     label="Simulations per batch")
            form.add("max_num_epochs", TickedField(IntField(None, grouped=True), "No limit", None), "epochs", usual=None,
                     folded=True, label="Epoch limit")
            self.use_names(NameAndNote("prior", required=True))
            form.add_text("chi_f0", "Drive amplitude in training: 0.15 (no unit).", "fixed by measurement", side=True)
            self.refresh_local_gates()

        def main_words(self):
            return self.words

        def main_pressed(self):
            self.pressed += 1

        def nothing_to_apply(self):
            return self.nothing

        def read_disk(self):
            self.readings += 1

        def facts_from_form(self):
            row = self.form.rows["num_runs"]
            words = row.reading()
            row.set_line("err" if words else "", words or "")
            ruled = Fact("err", words, "a setting is not a number") if words else None
            return (*(fact for fact in (ruled, self.names.name_fact(), self.names.note_fact()) if fact), *self.said)

        def in_use_words(self):
            return self.held

    return _Page


#: The words each check's row of the stand-in list says as its state, by the check's number: the longest a row reads
#: among them.
LISTED_STATES = {1: "Passed", 2: "Look closer", 3: "Waiting for the simulations", 4: "Not run yet", 5: "Failed",
                 6: "Waiting for a posterior", 7: "Done", 8: "Not run yet", 9: "Waiting for a posterior",
                 10: "Done", 11: "Not run yet", 12: "Waiting for a posterior"}
#: The width from which the stand-in list stands its detail beside it, in the look's pixels at the ordinary text size;
#: and the width the list asks for beside it, a check's name in two lines and its state beside it.
LISTED_BESIDE, LISTED_NARROW = 890, 436


def stand_in_list_page(step: str = "checks"):
    """The class of a step page as awkward as the Checks list, built for the step ``step``: in its body, under what is
    in use, a list of the eight checks of a set posterior in their two groups, ten rows of a ruled table (four
    columns, or "Check" and "State" while a detail is open), beside a detail of its own once ``open_detail`` opens
    it: a heading, a warning of two lines, a link before its form, three rows of a form of its own, one of them
    folded, and the name and note of the record its run makes. The detail is the page's child from the start, out of
    sight until it is opened, as a check's page is: a widget kept with no parent until it is opened, built under the
    application's style sheet and let go after its window, can corrupt the process's memory. The page's own form holds
    one row, and stands out of sight while the detail's form is handed the foot. It keeps what it is told as the
    stand-in page does: ``readings``, ``pressed``, ``said``."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
    from core.gui import check_catalogue, design, style
    from core.gui.panels.inference.step_page import StepPage
    from core.gui.step_facts import Fact
    from core.gui.widgets.form import Form, NameAndNote
    from core.gui.widgets.labeled_inputs import FloatField, IntField
    from core.gui.widgets.list_detail import ListAndDetail
    from core.gui.widgets.message_row import MessageRow
    from core.gui.widgets.rule_table import Column, RuleTable, StateCell, TextCell

    class _Listing(QWidget):
        """The checks of a set posterior under their groups' headings, whole, or told narrow, the name and the state
        alone."""

        def __init__(self):
            super().__init__()
            whole, narrow, self.headings, self.row_of = [], [], [], {}
            for group in check_catalogue.SET_GROUPS:
                self.headings.append(len(whole))
                whole.append([TextCell(group, wrap=True), TextCell(""), TextCell(""), TextCell("")])
                narrow.append([TextCell(group, wrap=True), TextCell("")])
                for entry in (entry for entry in check_catalogue.SET_CHECKS if entry.group == group):
                    state = StateCell("warn", LISTED_STATES[entry.number])
                    self.row_of[entry.key] = len(whole)
                    whole.append([TextCell(entry.name, wrap=True), TextCell(entry.role), state,
                                  TextCell("3 Oct 2026, 14:02")])
                    narrow.append([TextCell(entry.name, wrap=True), state])
            self.whole = RuleTable([Column("Check"), Column("Role", "fit"), Column("State", "fit", wrap=True),
                                    Column("Last run", "fit")], whole)
            self.narrow = RuleTable([Column("Check"), Column("State", "fit", wrap=True)], narrow)
            box = QVBoxLayout(self)
            box.setContentsMargins(0, 0, 0, 0)
            for table in (self.whole, self.narrow):
                for row in self.headings:
                    table.view.setSpan(row, 0, 1, table.view.model().columnCount())
                box.addWidget(table)
            self.narrowed = None

        def set_narrow(self, on):
            self.narrowed = bool(on)
            self.whole.setVisible(not on)
            self.narrow.setVisible(bool(on))

        def sizeHint(self):
            hint = super().sizeHint()
            if self.narrowed:
                hint.setWidth(design.scaled(LISTED_NARROW))
            return hint

        def stops(self):
            return [(self.narrow if self.narrowed else self.whole).view]

        def take_the_keyboard(self, detail):
            """The keyboard on the row of the check ``detail`` shows, in the table in sight."""
            row = self.row_of.get(getattr(detail, "key", None))
            if row is None:
                return False
            view = (self.narrow if self.narrowed else self.whole).view
            view.setCurrentIndex(view.model().index(row, 0))
            view.setFocus(Qt.TabFocusReason)
            return True

    class _Detail(QWidget):
        """A check's page as a stand-in, the step check's row opened: its heading, a warning of two lines, a link that
        stands before its form, and a form of three rows, one folded, with the name and note of the record its run
        makes."""

        key = "step"

        def __init__(self, parent=None):
            super().__init__(parent)
            box = QVBoxLayout(self)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(design.scaled(design.GAP["block"]))
            self.heading = style.set_class(QLabel("Calibration"), cls="head")
            self.heading.setTextFormat(Qt.PlainText)
            box.addWidget(self.heading)
            self.warning = MessageRow("warn", TWO_LINES)
            box.addWidget(self.warning)
            self.earlier = style.set_class(QPushButton("Earlier runs"), cls="link")
            box.addWidget(self.earlier, 0, Qt.AlignLeft)
            self.form = Form()
            self.form.add("n_cal", IntField(2000, grouped=True), "datasets", usual=2000, label="Test datasets")
            self.form.add("cal_n_scales", IntField(200, grouped=True), "points", usual=200, label="Operating points")
            self.form.add("learning_rate", FloatField("0.0005"), usual=0.0005, folded=True, label="Learning rate")
            self.names = NameAndNote("calibration", required=False)
            self.form.add_name(self.names)
            box.addWidget(self.form)

        def fit(self, width):
            self.form.fit(width)

        def stops(self):
            return [self.earlier]            # what stands before its form: the form's are the foot's, handed the form

    class _ListPage(StepPage):
        def __init__(self, screen, parent=None):
            super().__init__(screen, "Checks", "One plain sentence under the page's title.", step=step,
                             parent=parent)
            self.readings = self.pressed = 0
            self.said, self.held, self.words = (), ("", ""), "Run the calibration"
            self.own_form = self.form
            self.own_form.add("num_runs", IntField(5000, grouped=True), "batches", usual=5000, label="Batches")
            self.listing, self.detail = _Listing(), _Detail(self)
            self.detail.hide()
            self.list_detail = ListAndDetail(self.listing, beside_width=design.scaled(LISTED_BESIDE))
            self.list_detail.back_pressed.connect(self.close_detail)
            self._body.insertWidget(self._body.indexOf(self.in_use) + 1, self.list_detail)
            self.refresh_local_gates()

        def open_detail(self):
            """The detail opened, beside the list or in its place, and its form handed the foot."""
            self.own_form.setVisible(False)
            self.list_detail.show_detail(self.detail)
            self.use_form(self.detail.form)

        def close_detail(self):
            """The whole list again, and the page's own form handed back."""
            self.list_detail.show_detail(None)
            self.own_form.setVisible(True)
            self.use_form(self.own_form)

        def region_stops(self):
            return self.list_detail.stops()

        def main_words(self):
            return self.words

        def main_pressed(self):
            self.pressed += 1

        def read_disk(self):
            self.readings += 1

        def facts_from_form(self):
            facts = []
            for row in self.form.rows.values():
                words = row.reading()
                row.set_line("err" if words else "", words or "")
                if words:
                    facts.append(Fact("err", words, "a setting is not a number"))
            return (*facts, *self.said)

        def in_use_words(self):
            return self.held

    return _ListPage


def stand_in_table_page(step: str = "infer"):
    """The class of a step page as awkward as Inference, built for the step ``step``: a table of driven recordings,
    each row a recording's path and the frequency it was driven at, on two lines; a file row with a grid of values
    under it; a whole number in the fold; and the two names of a run that makes an observation and an inference, the
    observation's required, and the note. Each row of the table is typed when either field holds anything. It keeps
    what it is told as the stand-in page does: ``readings``, ``pressed``, ``said``; and ``carried``, every mapping
    ``take_carried`` was handed, with the step shown at that moment, and ``chosen``, the observation it took."""
    from collections import OrderedDict

    from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget
    from core.gui import design
    from core.gui.panels.inference.step_page import StepPage
    from core.gui.step_facts import Fact, RemoveQuestion
    from core.gui.widgets.ask import ask
    from core.gui.widgets.form import NameAndNote, OtherName, RowTable
    from core.gui.widgets.labeled_inputs import FloatField, IntField, PathField
    from core.gui.widgets.param_grid import ValuesGrid

    class _Recording(QWidget):
        """One driven recording: its path on the first line, the frequency it was driven at on the second."""

        def __init__(self):
            super().__init__()
            self.path, self.hz = PathField(), FloatField(None)
            self.hz.setFixedWidth(design.scaled(design.SIZE["number_w"]))
            box = QVBoxLayout(self)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(design.scaled(design.GAP["field_message"]))
            box.addWidget(self.path)
            line = QHBoxLayout()
            line.setContentsMargins(0, 0, 0, 0)
            line.addWidget(QLabel("at"))
            line.addWidget(self.hz)
            line.addWidget(QLabel("Hz"))
            line.addStretch(1)
            box.addLayout(line)

        def value(self):
            return self.path.value_or_none(), self.hz.value_or_none()

        def set_value(self, value):
            path, hz = value
            self.path.set_value(path)
            self.hz.setText("" if hz is None else str(hz))

        def stops(self):
            return [*self.path.stops(), self.hz]

    class _TablePage(StepPage):
        question = RemoveQuestion("Remove this driven recording?", "Its path and its frequency are dropped.",
                                  "Keep it", "Remove it")

        def __init__(self, screen, parent=None):
            super().__init__(screen, "Inference", "One plain sentence under the page's title.", step=step,
                             parent=parent)
            self.readings = self.pressed = 0
            self.said, self.held, self.words, self.carried, self.chosen = (), ("", ""), "Run inference", [], None
            form = self.form
            form.set_side_heading("This run")
            self.table = RowTable(_Recording, typed=lambda row: bool(row.path.edit.text().strip() or
                                                                         row.hz.text().strip()),
                                  question=self.question, add_words="Add a driven recording",
                                  least_width=design.scaled(330))
            form.add_table("recording_probe", self.table, label="Driven recordings")
            self.cell = PathField("Cells (*.txt)")
            self.cell_row = form.add_path("cell", self.cell)
            self.grid = ValuesGrid(scrolls=False)
            self.grid.load(OrderedDict(x=0.0), OrderedDict(k=0.5, lam=3.0), OrderedDict(T=300.0), OrderedDict())
            self.cell_row.add_under(self.grid)
            self.cell_row.hear(self.grid)
            form.add("n_samples", IntField(1000, grouped=True), usual=1000, folded=True, label="Posterior draws")
            self.use_names(NameAndNote("inference", required=False, label="Name of the inference",
                                       other=OtherName("observation_name", "observation", "Name of the observation",
                                                       True)))
            self.refresh_local_gates()

        def take_carried(self, carries):
            """What a next step carries, kept with the step shown as it came; an observation other than the one held is
            taken only once the one question is answered with its other answer, as a step's own load takes it."""
            self.carried.append((dict(carries), self._screen.current_step()))
            held, wanted = getattr(self.session.observation, "id", None), carries.get("observation")
            if wanted is not None and held is not None and wanted != held and not ask(
                    self, "Use another observation?", "This step holds another observation.", "Keep the observation",
                    "Use this observation"):
                return
            self.chosen = wanted

        def main_words(self):
            return self.words

        def main_pressed(self):
            self.pressed += 1

        def read_disk(self):
            self.readings += 1

        def facts_from_form(self):
            grid = tuple(Fact("err", said, "the values cannot be used") for said in self.grid.problems())
            names = (self.names.name_fact(), self.names.other_fact(), self.names.note_fact())
            return (*grid, *(fact for fact in names if fact), *self.said)

        def in_use_words(self):
            return self.held

    return _TablePage


# The attribute of the inference screen that holds the page of each step, by the step's key.
_STEP_SLOTS = {"model": "config_panel", "prior": "prior_panel", "training": "posterior_panel",
               "checks": "validate_panel", "infer": "infer_panel", "narrowing": "tsnpe_panel"}


def build_step_page(cls=None, *, session=None, window=None, step: str = "training"):
    """A step of the look on the inference screen, in the place of the step ``step`` (a key of ``keys.STEPS``; step 3,
    ``"training"``, unless another is handed): an instance of ``cls``, called with the screen alone, or of the stand-in
    page, which is then built for that step. The page stands in that step's slot of the screen and in its place of the
    window; the class it replaces is left unplaced. The screen is built anew, holding ``session`` when one is handed,
    unless ``window`` is: the page then stands in that window's Parameter inference, as a rebuilt page will. A key that
    is no step's is a KeyError, before anything is built. The stand-in is built here and not at this module's head: a
    class of the window read at import would load the window's whole program with every suite that imports these
    helpers. The page goes with its screen, when the test that built it ends.

    The stand-in page hosts a window's run at "checks" and at "training". At the four other steps the screen calls its
    page by what that page alone has, and the stand-in has none of it: "model" when a plan fills the forms and in a
    chain of loads, "prior" at every new draft and in a chain of loads, "infer" at every configuration put in use, and
    "narrowing" at every working out of the steps' states, which every change of a run's status asks for in a window.
    At "training" the Continue, Resume and loading presses call the page by name as well. A test that reaches one of
    those calls leaves the screen's own page at that step, or hands a class that has what is called."""
    from core.gui import keys
    number = keys.step_number(step) - 1
    qt_app()
    screen = build_inference(session=session) if window is None else window.part("inference")
    page = _built.keep((cls or _the_stand_in_page(step))(screen))
    slot = _STEP_SLOTS[step]
    old, at = getattr(screen, slot), screen.pages.indexOf(getattr(screen, slot))
    assert at == number and screen.panels()[number] is old, (step, at)
    screen.pages.removeWidget(old)
    # The page taken out of its slot is let go with its test, as everything a builder made is: dropped, it is the
    # collector's to delete, and the collector deleting a page that holds a form while its parts are collected with it
    # ends the process.
    _built.keep(old)
    screen.pages.insertWidget(at, page)
    setattr(screen, slot, page)
    if window is not None:
        window._places[page] = window._places.pop(old)
    return page


def step_pages() -> dict:
    """Every page of the window built on the step page, read off the window's own text: each class's name, with the file
    it stands in and the step it is built for. The standing tests that bind every rebuilt page name their pages by hand,
    and each holds its list to this one, so that a page built later and named in none of them is not passed unread."""
    gui = Path(__file__).resolve().parents[1] / "core" / "gui"
    found = {}
    for path in sorted(gui.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and any(getattr(base, "id", None) == "StepPage" for base in node.bases):
                steps = [keyword.value.value for call in ast.walk(node) if isinstance(call, ast.Call)
                         for keyword in call.keywords
                         if keyword.arg == "step" and isinstance(keyword.value, ast.Constant)]
                found[node.name] = (path.name, steps[0] if steps else None)
    return found


def _clipboard_mark(app) -> tuple:
    """The clipboard's text as its length and a digest of it: two readings compare as the text does, and neither says
    it."""
    import hashlib
    text = app.clipboard().text()
    return len(text), hashlib.sha256(text.encode("utf-8")).hexdigest()


def process_state(app) -> dict:
    """What the whole program sets on the process, read as values that compare. The whole-program
    test reads it before, during and after; whatever ``whole_program`` learns to put back gets a
    key here in the same change, so that test fails on the key until it does. It runs the collector
    first, so that a widget an earlier test dropped is not counted at one reading and gone at the next."""
    import faulthandler
    import gc
    import sys
    import matplotlib
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QPalette
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtWidgets import QApplication
    from core import config, logging_root
    from core.artifacts import default_store
    from core.gui import __main__ as entry
    from core.gui import design, fonts, one_instance, plans, theming, this_computer
    from core.gui import style as small_style
    from core.gui.run.controller import controller
    gc.collect()
    fonts.register_fonts()               # once per process and never undone, so that the first reading of a run of the
                                         # suite does not differ from the next by what the first test to ask for a font did
    palette = app.palette()
    style = app.style()
    return {
        # Told apart by inherits() and the name. A style's meta-object is never asked: taken from
        # a style made in Python, that was part of what ended a process as it left.
        "style": (style.inherits("QStyleSheetStyle"), style.objectName()),
        # The small style and the follower that shows the focus ring, as their module keeps them:
        # under a sheet the application's own style() is the toolkit's sheet style, laid over ours.
        "small style": small_style.current_style(),
        "focus follower": small_style.current_follower(),
        # Every follower that is the application's own child, beside the one the module names. A test
        # that builds a follower of its own and does not stop it leaves one here that the module knows
        # nothing of, and it goes on hearing every event of every later test.
        "follower objects": len(app.findChildren(small_style.FocusFollower,
                                                 options=Qt.FindDirectChildrenOnly)),
        "sheet": app.styleSheet(),
        "palette": tuple(palette.color(group, role).name(QColor.HexArgb)
                         for group in (QPalette.Active, QPalette.Inactive, QPalette.Disabled)
                         for role in QPalette.ColorRole if role != QPalette.NColorRoles),
        "palette set by hand": app.testAttribute(Qt.AA_SetPalette),
        "font": app.font().toString(),
        "fonts with the toolkit": fonts._registered,
        # What a font with no face of the computer's stands for, which the bundled files add once.
        "font substitutions": {family: tuple(QFont.substitutes(family)) for family in QFont.substitutions()},
        "text factor": design.text_scale(),
        # The room the screen offers the window, which the look's two layout thresholds are held to: every
        # window hands it over as it sizes itself.
        "layout room": design._room,
        "theme flag": design.is_dark(),
        "class fonts": tuple(QApplication.font(name).toString() for name in (
            "QAbstractItemView", "QHeaderView", "QMessageBox", "QMenu", "QMenuBar", "QTipLabel", "QStatusBar")),
        "window icon": app.windowIcon().cacheKey(),
        "names": (app.organizationName(), app.applicationName()),
        "colour scheme": app.styleHints().colorScheme(),
        "appearance": theming.active_appearance(),
        # The object itself, beside the pointer to it: one that was made stays a child of the
        # application, listening for a change of colour scheme, until it is deleted.
        "appearance objects": len(app.findChildren(theming.Appearance,
                                                   options=Qt.FindDirectChildrenOnly)),
        # Every window and every other widget with no parent: one left alive is dressed again by every
        # later change of sheet, style or font on the one application.
        "top-level widgets": len(app.topLevelWidgets()),
        "error hook": sys.excepthook,
        "figure settings": {key: repr(value) for key, value in matplotlib.rcParams.items()},
        "quiet segment bar": config.QUIET_SEGMENT_BAR,
        # The memory limit remembered for this computer, which the whole program puts in force as it starts.
        "memory limit": config.SIM_VRAM_CEILING_GIB,
        # The folder of plans a window built now lists and writes: the suites' own, which no test may leave another.
        "plans folder": plans.PLAN_FOLDER,
        "root log handler": logging_root.installed(),
        "default store": default_store(),
        # The lock this process holds as the one PRISM, and the names its local servers listen under: either, left
        # behind, would turn the next start of PRISM away or hear its knock.
        "one-PRISM lock": one_instance.current(),
        "local servers": tuple(sorted(server.serverName() for server in app.findChildren(QLocalServer)
                                      if server.isListening())),
        # The process's one run: none live, no end left to acknowledge, and no close waiting for one.
        "run": (controller().is_live(), controller().status.state, controller().status.closing),
        # What the process last asked of Windows for a run: the computer kept awake, and the reason against ending
        # the session registered. A run's end lets go of both, and the end of a test puts the record back.
        "keep awake": this_computer.state()[0],
        # The switch, which the whole program sets from what this computer remembers as it starts.
        "keep awake wish": controller().keep_awake_wish(),
        "shutdown reason": this_computer.state()[1],
        # The watch on Windows' end of a session, which the whole program installs and ``whole_program`` removes.
        "session watch": this_computer.watching(),
        # What the entry point binds to the window's log when PRISM starts with no console, and puts back as it ends:
        # the standard streams, the fault handler and the toolkit's message handler. The handler is read from the
        # entry point's own record of the one it installed: asking the toolkit which is installed would install one.
        "standard streams": (sys.stdout, sys.stderr),
        "fault handler": faulthandler.is_enabled(),
        "Qt message handler": getattr(entry._bound, "qt", None),
        # The text on the clipboard, the process's own offscreen: a "Copy" a test presses puts it back as it found it.
        # Held as its length and a digest, so that a comparison that fails never says the person's text.
        "clipboard": _clipboard_mark(app),
    }


@contextmanager
def as_another_process():
    """Inside the block a start of PRISM claims as a start in another process would: the claim this process holds,
    when it holds one, is set aside while the block runs and is its own again as the block ends, so that a claim made
    inside finds the lock held and knocks, where in this process it would be handed back the claim it holds. A claim
    made inside that takes the lock, when this process held none, stays the process's own."""
    from core.gui import one_instance
    held = one_instance._current
    one_instance._current = None
    try:
        yield
    finally:
        if one_instance._current is None:
            one_instance._current = held


@contextmanager
def whole_program(*, held_by_another: bool = False):
    """The whole program, built by ``core.gui.app.build_app`` and handed over as ``(app, window)``;
    on the way out, everything build_app set on the process is as it was found (``process_state``
    lists it), the lock it took beside the test's settings file and the server it listens on are let
    go (``one_instance.release``), and the window is deleted. What its parts hold in Python (the menus
    of its plots among them) goes when the caller's last name of the window goes. The one application
    serves every later test, so a test that builds the whole program does it through here.
    PRISM_ARTIFACTS must name a temporary folder first: build_app makes the folder it names and
    installs it as the process's store.

    With ``held_by_another`` a PRISM is open already: the test's own settings file is claimed first,
    as an open PRISM claims it, so that build_app, claiming as a start in another process would
    (``as_another_process``), hands over to that claim and the block receives ``(app, None)``. That
    claim is the one the process holds (``one_instance.current()``) until the block ends, and it is
    let go then too.

    The standard streams, the fault handler and the toolkit's message handler are put back too when
    the block bound them to a window's log (``core.gui.__main__.bind_streams``); bound before the
    block, they are left bound, for the caller to put back."""
    import sys
    import matplotlib
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtGui import QFont, QPalette
    from core import config, logging_root
    from core.artifacts import default_store, set_default_store
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui import design, one_instance, settings, theming, this_computer
    from core.gui import style as small_style
    from core.gui.run.controller import controller
    if not os.environ.get("PRISM_ARTIFACTS"):
        raise AssertionError("whole_program() needs PRISM_ARTIFACTS set to a temporary folder: "
                             "build_app makes the folder it names and installs it as the process's "
                             "store, and with the variable unset that is the real Artifacts")
    app = qt_app()
    found = {"style": app.style().objectName(),       # read now: under a sheet it reads empty
             "sheet": app.styleSheet(), "palette": QPalette(app.palette()),
             "font": QFont(app.font()), "icon": app.windowIcon(),
             "names": (app.organizationName(), app.applicationName()),
             "appearance": theming.active_appearance(), "hook": sys.excepthook,
             "quiet": config.QUIET_SEGMENT_BAR, "limit": config.SIM_VRAM_CEILING_GIB,
             "handler": logging_root.installed(),
             "store": default_store(), "factor": design.text_scale(), "dark": design.is_dark(),
             "room": design._room, "bound": entry._bound is not None, "wish": controller().keep_awake_wish()}
    with matplotlib.rc_context():                     # the figure settings, exactly as found
        built = held = None
        try:
            if held_by_another:
                held = one_instance.claim(settings.settings().fileName())
                with as_another_process():
                    built = gui_app.build_app([])
            else:
                built = gui_app.build_app([])
            yield built
        finally:
            sys.excepthook = found["hook"]            # first: a slip below must not open a box
            if not found["bound"]:
                entry.unbind_streams()                # then the streams, so that what follows writes where it did
            # Then the six that cannot fail, so that a slip in the toolkit's lines below cannot
            # leave a temporary folder as the process's store, a handler on the root logger, a limit
            # every later run would plan with, or a text factor or a room that sizes every later
            # test's widgets.
            set_default_store(found["store"])
            if not found["handler"]:
                logging_root.remove()
            config.QUIET_SEGMENT_BAR = found["quiet"]
            config.SIM_VRAM_CEILING_GIB = found["limit"]
            design.set_text_scale(found["factor"])
            design.set_room(found["room"])
            # The process's run controller as the next test must find it: a run that ended in the block
            # acknowledged, and what the block handed it let go.
            _built.put_back_the_run()
            controller().set_keep_awake(found["wish"])
            # The watch on Windows' end of a session, which calls the window, off the application before it goes.
            watch = this_computer.watching()
            if watch is not None:
                watch.remove()
            # Then the lock and the server, before the window goes, so that no knock reaches it on its way out.
            one_instance.release()
            if held is not None:
                held.release()
            small_style.uninstall(app)                # the follower off the application before its style goes
            made = theming.active_appearance()
            theming._ACTIVE = found["appearance"]
            design.set_dark(found["dark"])            # the theme every later test's painted device reads
            if made is not None and made is not found["appearance"]:
                # Gone before the colour scheme is touched: alive, it applies the look again on
                # the next change of scheme. Its own deferred delete only, never every receiver's.
                made.deleteLater()
                QCoreApplication.sendPostedEvents(made, QEvent.DeferredDelete)
            # The window goes before the look is put back, by its own deferred delete and never by a
            # close, which writes settings: alive, it would be dressed again by every line below.
            window = None if built is None else built[1]
            built = None
            if window is not None and shiboken6.isValid(window):
                window.deleteLater()
                QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
            window = None
            app.styleHints().setColorScheme(Qt.ColorScheme.Unknown)
            app.setStyleSheet(found["sheet"])
            if found["style"]:
                app.setStyle(found["style"])
            app.setPalette(found["palette"])
            # An application font set with no class name also empties the per-class fonts the
            # whole program set.
            app.setFont(found["font"])
            app.setWindowIcon(found["icon"])
            app.setOrganizationName(found["names"][0])
            app.setApplicationName(found["names"][1])


def artifact_screen(store):
    """Records (``ArtifactScreen``) wired to ``store`` and refreshed once.

    ``store`` travels through the screen's own ``_store`` / ``_resolved_store()`` seam -- the one
    ``StorePicker`` already uses and the picker tests already monkeypatch -- so no process default is
    swapped and nothing is patched. The screen reads the store only when it is shown or refreshed, so
    the ``refresh()`` here is what puts rows in the table.
    """
    from core.gui.screens.artifact_screen import ArtifactScreen
    screen = build_part(ArtifactScreen, store=store)
    screen.refresh()
    return screen


def _same_value(a, b) -> bool:
    """Equality for one config field: tensors by shape, dtype and every element on the CPU (equal, or
    both NaN); dicts by type, key order and values; lists and tuples by type and elements; NaN equal to
    NaN; everything else by ``==``. Recursive, because a dict or tuple holding a tensor would make a
    plain ``==`` raise on the tensor's truth value instead of answering."""
    import math
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape
                and a.dtype == b.dtype):
            return False
        a, b = a.detach().cpu(), b.detach().cpu()
        if a.is_floating_point() or a.is_complex():
            # torch.equal says NaN != NaN, so an untouched tensor holding one would read as changed
            return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
        return torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return type(a) is type(b) and list(a) == list(b) and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def snapshot_cfg(cfg) -> dict:
    """Everything a run could write on ``cfg``, frozen: every key of ``cfg.__dict__`` except the cached
    properties (``core.sim_config._CACHED`` -- the time grid and the unit registry, which a read
    materialises and a copy recomputes, so their presence says nothing about a write), with tensors
    cloned to the CPU and every other value deep-copied, so a later write through a shared container
    cannot reach the snapshot. Works on any object with a ``__dict__``.

    The tests that pin that every public stage works on a private copy of its config take one before
    a public entry and hand it to ``assert_cfg_unchanged`` after, whether the entry returned, refused
    or raised.
    """
    import copy
    from core.sim_config import _CACHED
    return {key: (value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value))
            for key, value in vars(cfg).items() if key not in _CACHED}


def assert_cfg_unchanged(cfg, snap) -> None:
    """``cfg`` holds exactly the keys ``snap`` recorded and every value compares equal to its snapshot
    (``_same_value``). Keys count as well as values: a stage's write can ADD one (``chi_obs_freqs`` is
    not a dataclass field, and a freshly built config has no such key). The failure names every added,
    removed and changed field, with the before and after of each change -- which is what says which
    write escaped."""
    from core.sim_config import _CACHED
    now = {key: value for key, value in vars(cfg).items() if key not in _CACHED}
    added = sorted(set(now) - set(snap))
    removed = sorted(set(snap) - set(now))
    changed = [key for key in snap if key in now and not _same_value(now[key], snap[key])]
    assert not (added or removed or changed), (
        f"the caller's config was written: added {added}, removed {removed}, changed "
        + ("; ".join(f"{key}: {snap[key]!r} -> {now[key]!r}" for key in changed) or "[]"))
