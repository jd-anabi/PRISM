"""Four models of one's own that are not the hair bundle, each through every step of the window on the card, by the presses
a person makes.

WHAT THIS LOCKS DOWN.
Each model of tests/_four_models.py, typed through the drafts its two pages hold and saved, goes through the steps of
Parameter inference in turn, each started by its page's own button, at the smallest sizes its form takes:
    * step 1 applies the model with its experiment; step 2 builds its prior on its own kernel, screened at the experiment's
      frames; step 3 trains three passes on the experiment's family;
    * step 4 runs the pass rule at every set, at sizes of a card test's, a set of the same recordings as another checked
      once; and the use of each part of the input, the drive a part of it for a model that is driven;
    * recordings simulated at the usual set are written as files, step 5's table is filled from that set and given them, and
      the inference on them is run;
    * step 6 runs a narrowing round of two passes around that observation for a model of one variable recorded, and offers
      none for two;
    * each record a run wrote reads back from the store, for this model and at this experiment, and the page it was started
      from names it; no page says an error, and nothing is asked or refused on the way.
A training of three passes knows nothing: whether a check passes is not looked at.

And a range of time scales so wide that a long recording rules some of them out: a training on it, and the truths a check
draws, draw those time scales again on the card, until none is past what the simulator takes.

The models, their records and their recordings are written to a folder of each test's own.
"""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("PySide6")

from core import cli, config, experiments, registry
from core.artifacts import Accept, ArtifactStore, use_store
from core.gui import check_readings
from core.gui.check_catalogue import DESIGN_KEY
from core.SBI import check_sets, set_calibration, set_inference, set_pass_rule, set_prior, set_records, set_training
from core.tool.sets import SMOKE_CALIBRATION, SMOKE_INPUT_USE, SMOKE_ROUND, SMOKE_TRAINING, _simulated_recordings
from tests import _four_models as four
from tests._dialogs import all_asked
from tests._fixtures import build_window, qt_app
from tests._runs import turn_until

#: The longest a run is waited for, in seconds: the longest here takes a fraction of it.
WAITED = 240.0
#: What each page's form is given: the sizes of the card test, and of a prior's build the smallest that keeps a fit.
PRIOR = {"num_iterations": 2, "sweep_batch": 2048, "max_sets": 4000}
TRAINING = {"trainings": 1, "seed": 2, **SMOKE_TRAINING}
RULE = {"seed": 3, "predictive_observations": 2, **SMOKE_CALIBRATION}
ROUND = {"seed": 7, **SMOKE_ROUND}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """The folder every model's own is in, an empty one of the test's own, with a store of its own; the models registered
    meanwhile are taken out again."""
    qt_app()
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    config.MODELS_PATH.mkdir()
    before = set(registry.user_model_names())
    with use_store(ArtifactStore(tmp_path / "Artifacts")) as store:
        yield SimpleNamespace(root=tmp_path, store=store)
    for name in set(registry.user_model_names()) - before:
        registry.unregister(name)


@pytest.fixture
def small_rule(monkeypatch):
    """The pass rule at the card test's sizes, which its page has no field for: it always runs at its full ones."""
    whole = set_pass_rule.pass_rule_sets

    def small(*args, **kwargs):
        return whole(*args, **{**kwargs, **RULE})

    monkeypatch.setattr(set_pass_rule, "pass_rule_sets", small)


# ── a page, and its button ───────────────────────────────────────────────────────────────────────────────────────────
def _filled(page, sizes: dict) -> None:
    for key, value in sizes.items():
        page.form.rows[key].set_value(value)


def _run(page, press=None):
    """``page`` read, its main button (or ``press``) pressed, and its run turned to its end, which is a finish; the page
    read again and read through."""
    from core.gui.run.controller import controller
    page.read_facts()
    button = page.foot.main_button if press is None else press
    assert button.isEnabled(), [fact.sentence for fact in page.facts_from_form()]
    button.click()
    asked = [(one.text, one.informative) for one in all_asked()]
    assert asked == [], asked
    assert controller().is_live(), [fact.sentence for fact in page.facts_from_form()]
    turn_until(qt_app(), lambda: not controller().is_live(), WAITED)
    status = controller().status
    assert status.outcome == "finished", (status.sentence, _labels(page.run_view))
    _read(page)


def _read(page) -> list:
    """What ``page`` says once it is read again: its facts, no error among them but that the next records have no names
    yet, whose fields a finished run empties."""
    page.read_facts()
    facts = page.facts_from_form()
    wrong = [fact.sentence for fact in facts if fact.kind == "err" and not fact.sentence.startswith("Type a name")]
    assert wrong == [], wrong
    return [fact.sentence for fact in facts]


def _labels(part) -> str:
    """What the labels and the buttons on ``part`` say, those in sight on it alone."""
    from PySide6.QtWidgets import QAbstractButton, QLabel
    return "\n".join(one.text() for kind in (QLabel, QAbstractButton) for one in part.findChildren(kind)
                     if one.isVisibleTo(part) and one.text())


def _kept(store, kind: str) -> list:
    """The records of ``kind`` the store holds, the earliest first, every one finished and read back whole."""
    held = store.list(kind)
    assert all(one.finished for one in held), held
    return [store.get(kind, one.id) for one in sorted(held, key=lambda one: one.created)]


# ── the four ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
@pytest.mark.parametrize("typed", four.FOUR, ids=[one.name.lower() for one in four.FOUR])
def test_a_model_of_ones_own_goes_through_every_step(typed, folder, small_rule):
    store = folder.store
    four.save_model(typed)
    registry.load_user_models()
    assert typed.name in registry.user_model_names(), registry.load_errors
    four.save_experiment(typed)
    experiment = experiments.read_experiment(config.experiments_folder(typed.name) / f"{typed.experiment}.json")
    interval, several = typed.interval / 1000, len(typed.recorded) > 1
    assert experiment.frame_interval == pytest.approx(interval, rel=1e-12)

    window = build_window()
    window._on_user_models_changed()
    screen = window.part("inference")

    # step 1: the model with its experiment
    page = screen.config_panel
    page.model_combo.setCurrentText(typed.name)
    page.choose_experiment(typed.name, typed.experiment)
    _read(page)
    page.foot.main_button.click()
    session = screen.session
    assert (session.draft.model, session.draft.experiment) == (typed.name, typed.experiment)
    assert typed.name in " ".join(page.in_use_words())

    # step 2: its prior
    page = screen.prior_panel
    page.show_view("build")
    page.read_facts()
    page.bounds_picker.combo.setCurrentIndex(page.bounds_picker.combo.findData("default.json"))
    page._names.name.setText("wide_1")
    _filled(page, PRIOR)
    _run(page)
    prior, = _kept(store, "prior")
    assert session.inf_prior.id == prior.id
    assert prior.config["dt_exp"] == pytest.approx(typed.interval) and prior.config["model"] == typed.name
    loaded = set_records.load_training_prior(store, session.cfg, prior.id)
    assert sorted(loaded.manifest.body["gmm"]["param_keys"]) == sorted(typed.params)
    assert page.in_use_words()[0] in _labels(page), page.in_use_words()

    # step 3: a training of three passes
    page = screen.posterior_panel
    page._names.name.setText("trained_1")
    _filled(page, TRAINING)
    _run(page)
    trained, = _kept(store, "posterior")
    assert session.posterior.id == trained.id and _kept(store, "fit") == []
    body = trained.body
    assert body["training"]["passes"] == TRAINING["max_passes"]
    assert all(math.isfinite(loss) for loss in body["training"]["losses"]["validation"])
    again = set_records.load_set_posterior(store, session.cfg, trained.id)
    assert again.experiment == experiment
    assert page.in_use_words()[0] in _labels(page), page.in_use_words()

    # step 4: the pass rule at every set, and the use of each part of the input
    page = screen.validate_panel
    _run(page)
    rule, = _kept(store, "diagnostic")
    made = {name: check_sets.made(name, experiment) for name in check_sets.NAMES}
    at = {entry["name"]: entry for entry in rule.body["results"]["designs"]}
    assert list(at) == list(check_sets.NAMES)
    same = {name: at[name].get("same_as") for name in at if at[name].get("same_as")}
    assert same == {later: first for place, later in enumerate(check_sets.NAMES)
                    for first in check_sets.NAMES[:place][:1 if not typed.drives else 0]
                    if check_sets.equal(made[first], made[later])}, same
    # two records, a calibration and a predictive check, for each set of variables at each set of its own recordings
    assert len(_kept(store, "calibration")) == 2 * len(experiments.drawn_subsets(experiment)) * (len(at) - len(same))
    for name in at:                          # each set's block says that it was run, at less than the rule's full sizes
        assert check_readings.REDUCED_RULE_TEXT in _labels(page.blocks[DESIGN_KEY.format(name)]), name
    _filled(page, {"rows": SMOKE_INPUT_USE["rows"]})
    _run(page, page.informing["input_use"].button)
    _rule, use = _kept(store, "diagnostic")
    parts = {one["part"] for one in use.body["results"]["parts"]}
    assert ("drive" in parts) == bool(typed.drives) and len(parts) > 1, parts

    # step 5: recordings of the usual set, written as files and read
    bench = check_sets.read(config.experiments_folder(typed.name), "bench", experiment)
    files, traces = _simulated_recordings(session.cfg, session.posterior, session.inf_prior, bench, seed=5, device="cuda",
                                          folder=folder.root)
    page = screen.infer_panel
    page.modes.set_value("recordings")
    left, _phase = page.groups.fill_from(bench)
    assert left == [], left
    page.every.setText(f"{typed.interval:g}")
    rows = page.groups.rows()
    assert len(rows) == len(files)
    for (row, _group), given in zip(rows, files):
        row.path.set_value(given.path)
    page._names.name.setText("read_1")
    page._names.other_name.setText("bench_1")
    page.form.rows["n_samples"].set_value(200)
    page.read_facts()
    turn_until(qt_app(), lambda: not page.groups.being_read() and page._frames_key is None, 10.0)
    _run(page)
    inference, = _kept(store, "inference")
    observed, = _kept(store, "observation")
    assert inference.parents["observation"] == observed.id == session.observation.id
    observation = set_inference.load_set_observation(store, session.cfg, observed.id)
    assert observation.digest == set_inference.recordings_digest(traces)
    summary = inference.body["results"]["posterior_summary"]
    names = [*typed.params, *typed.scales]
    assert sorted(one["name"] for one in summary) == sorted(names)
    assert np.isfinite([one[at] for one in summary for at in ("q05", "median", "q95")]).all()
    shown = [row[0].split(" ")[0] for row in page.result.table_words().rows]
    assert "bench_1" in _labels(page) and sorted(shown) == sorted(names), shown

    # step 6: a narrowing round around them, for one variable recorded
    page = screen.tsnpe_panel
    page.read_facts()
    if several:
        page._names.name.setText("narrowed_1")
        page.read_facts()
        assert not page.foot.main_button.isEnabled() and "the posterior in use has several variables" in page.foot.reason.text()
        assert len(_kept(store, "posterior")) == 1
        return
    assert page.obs_picker.key() == observed.id
    assert page.form.rows["n_directions"].value() <= len(names)
    page._names.name.setText("narrowed_1")
    _filled(page, ROUND)
    _run(page)
    _trained, narrowed = _kept(store, "posterior")
    assert session.posterior.id == narrowed.id and _kept(store, "fit") == []
    assert narrowed.parents["parent_posterior"] == trained.id
    assert "bench_1" in _labels(page)
    assert torch.isfinite(set_records.load_set_posterior(
        store, session.cfg, narrowed.id, accept=Accept(truncated=True)).theta_std).all()


# ── a time scale drawn again ─────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_time_scale_a_long_recording_rules_out_is_drawn_again_on_the_card(folder):
    """The model with no drive on a range of time scales from 1 ms to 10 s, filmed for a minute: at the shortest of them a
    recording would take more steps than the simulator does. A training's first rows, its validation rows and the truths a
    check draws each hold some, which are drawn again, and counted; every truth the check keeps can be simulated."""
    wide = replace(four.SLOW, name="WIDEDRIFT", alone=(2, 60.0),
                   scales={**four.SLOW.scales, "t_scale": (300.0, 1.0, 10000.0)})
    four.save_model(wide)
    registry.load_user_models()
    four.save_experiment(wide)
    experiment = experiments.read_experiment(config.experiments_folder(wide.name) / f"{wide.experiment}.json")
    cfg = cli.make_sim_config(wide.name, list(registry.get(wide.name).labels), registry.state_dep_drift(wide.name),
                              str(config.bounds_folder(wide.name) / "default.json"),
                              frame_interval=experiment.frame_interval)
    built = set_prior.build_set_prior(cfg, seed=1, global_batch_size=2048, num_iterations=2, n_max=4000,
                                      store=folder.store)
    prior = set_records.load_training_prior(folder.store, cfg, built.id)
    trained = set_training.train_sets(cfg, prior, experiment, seed=2, store=folder.store,
                                      **{**SMOKE_TRAINING, "max_passes": 1})
    again = trained.manifest.body["training"]["time_scales_redrawn"]
    assert again["training"][0] > 0 and again["validation"] > 0, again

    designs = set_calibration.design_of(cfg, trained, check_sets.made("bench", experiment))
    drawn = set_calibration.drawn_observations(cfg, trained, prior, designs, count=256, name="again", seed=3,
                                               device="cuda")
    assert drawn.redrawn > 0
    draws = set_calibration.row_draws(cfg, trained, prior)
    longest = drawn.rows.designs.frames.max(dim=1).values
    assert not draws.past_the_guard(drawn.rows.rescale[:, draws.t_column], longest).any()
