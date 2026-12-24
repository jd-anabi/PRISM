"""What a step holds against what its page shows: "In use" and "Changed, not applied", the rail and Home that follow
them, the question asked before what a session holds is let go, the one table of a page's rules, and what is remembered
of what was applied. Read on the first step, Model and options, on sessions of stand-ins and of the window's own; and
the scan that keeps the shared question the only one a rebuilt page asks."""
import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.gui import chain, record_words
from core.gui.session import HYBRID, SbiSession
from core.gui.step_facts import NOT_HELD, SelectionRow, units_words
from tests._dialogs import all_asked, asked, choose, forget_asked
from tests._fixtures import (SMALL_MODELS, TYPED_MODEL, build_inference, build_window, hopf_listed, inputs_of_your_own,
                             install_draft, qt_app, sets_draft, unlisted_draft, write_hopf_folder)
from tests._window_helpers import _apply, _line, _pick, _units_file

#: Every test lists the typed model on step 1, as the window does once the models of one's own are
#: registered.
pytestmark = pytest.mark.usefixtures("typed_listed")

#: The typed model as the window names it.
TYPED_WORDS = "HAIRBUNDLEGATINGSPRING3D"
#: The pages of Parameter inference built on the step page, by their files beside it.
REBUILT = ("config_tab.py", "prior_tab.py", "posterior_tab.py", "validate_tab.py", "infer_tab.py", "tsnpe_tab.py")
#: The files of a check's page, its form and its result, beside the Checks list's.
CHECK_FILES = ("check_page.py", "check_results.py", "check_forms.py")
#: What every step's "Before you start" says last while no plan is in use and every setting it reads is at its usual
#: value.
NO_PLAN = "Information. No plan. Every setting is at its usual value."


def _first_step(session=None):
    """The inference screen, holding ``session`` when one is handed, and its first step."""
    qt_app()
    screen = build_inference(session=session)
    if session is not None:
        screen.refresh_gates()
    return screen, screen.config_panel


def _shown_first_step(tmp_path):
    """The first step in a whole window in sight, off the screen, on the test's own clock: (window, screen, page). The
    application's font is left as it is: a font set here would stand for every later test of the process."""
    from core.gui import design
    from tests._look_helpers import _settle
    from tests._runs import Clock, at, controller_on
    from tests._window_helpers import shown_off_screen
    qt_app()
    controller_on(tmp_path, Clock(at(8, 12, 4)))
    window = build_window()
    design.set_room((3400, 1380))
    window.setMinimumSize(1, 1)
    shown_off_screen(window, 1300, 820)
    window.go_to("inference", "model")
    _settle()
    screen = window.part("inference")
    return window, screen, screen.config_panel


def _remember(**values) -> None:
    """Values in the settings file, as a launch before this one left them."""
    from core.gui import settings
    qs = settings.settings()
    for key, value in values.items():
        qs.setValue(key, value)
    qs.sync()


def _features(page, ticked: bool = True) -> None:
    """The hand-made features ticked, or not, among the statistic sets."""
    page.sets_choice.features_box.setChecked(ticked)


# ── a row that picks what a step holds ──
def test_a_selection_row_reads_changed_only_against_what_is_held():
    """``changed`` compares what the row shows with what the step holds, never while it holds nothing; a value no
    comparison can be made with is no change; the line names what is in use, in the row's own words."""
    shown, held = [5], [NOT_HELD]
    row = SelectionRow("num", lambda: held[0], lambda: shown[0], lambda value: f"{value} things")
    assert row.changed() is False
    held[0] = 5
    assert row.changed() is False
    held[0] = 6
    assert row.changed() is True and row.line() == "Changed, not applied. In use: 6 things."

    class Spiteful:
        def __ne__(self, other):
            raise ValueError("no comparison")

    held[0] = Spiteful()
    assert row.changed() is False
    assert SelectionRow("k", lambda: 3, lambda: 3).line() == "Changed, not applied. In use: 3."


def test_units_are_named_in_the_order_of_the_alphabet():
    assert units_words(("pN", "ms", "nm", "kHz")) == "kHz ms nm pN"
    assert units_words(["MHz", "kHz", "s"]) == "kHz MHz s"
    assert units_words(()) == ""


# ── the model, the experiment and the statistic sets ──
def test_the_model_list_holds_the_models_the_new_design_trains_and_says_why(tmp_path):
    """The list holds the models a training on sets of recordings trains: of those that ship, the typed model alone,
    never a model of one's own with no experiment file at the top of its folder of experiments (the small test models).
    It opens on that model, and the line under it says it is the only one."""
    from core import registry
    from core.SBI import set_models
    from tests._fixtures import small_models_registered
    with small_models_registered(tmp_path):
        assert {*SMALL_MODELS, TYPED_MODEL} <= set(registry.user_model_names())
        assert set_models.trainable_models() == (TYPED_MODEL,)
    assert set_models.trainable_models() == (TYPED_MODEL,)
    assert (set_models.is_typed(TYPED_MODEL), set_models.is_typed("NADROWSKI"), set_models.is_typed(None)) == (
        True, False, False)
    assert not hasattr(set_models, "twin_of") and not hasattr(set_models, "bounds_model")
    _screen, page = _first_step()
    combo = page.model_combo
    assert [combo.itemData(at) for at in range(combo.count())] == [TYPED_MODEL]
    assert combo.currentText() == page.form.rows["model"].usual() == TYPED_MODEL
    assert page.models_line.plain_text() == "The only model listed."


def test_before_you_start_says_a_resume_or_a_continue_keeps_its_records_own_statistic_sets(typed_listed):
    """"Before you start" says what applying does: steps 2 to 6 use this model, the experiment shown and these
    statistic sets; and that a Resume or a Continue does not, since it trains on with the sets its own record holds."""
    _screen, page = _first_step()
    page.read_facts()
    said = [fact.sentence for fact in page.facts_from_form()]
    assert ("Applying runs nothing. Steps 2 to 6 then use this model, the experiment development and these statistic "
            "sets; a Resume or a Continue keeps the statistic sets its own record holds.") in said, said


def test_the_models_a_set_training_trains_are_listed_without_the_set_path():
    """The list's module imports no torch, and listing the models loads neither the set trainer, its records nor the
    fused simulator: the window's first step, its Prior step and its remembered selections read it at their opening. A
    fresh interpreter tells the truth, since a pytest process has torch loaded already. The set path takes the same
    name from it."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    from core.SBI import set_models, set_records
    assert set_records.trainable_models is set_models.trainable_models
    assert not hasattr(set_records, "twin_config") and not hasattr(set_records, "TWINS")
    code = ("import sys, core.SBI.set_models as listed; assert 'torch' not in sys.modules, 'the import loaded torch'; "
            "listed.trainable_models(); "
            "loaded = [name for name in ('core.SBI.set_records', 'core.SBI.set_training', 'core.Solvers.fused') "
            "if name in sys.modules]; assert not loaded, loaded")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parents[1]),
                          capture_output=True, text=True, timeout=120,
                          env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"})
    assert proc.returncode == 0, proc.stderr


def test_the_prior_step_and_homes_picks_load_the_set_path_only_as_a_build_or_a_load_runs():
    """The Prior step's page and the picks Home reads of last time, imported, load neither the set path's records, its
    trainer nor the fused simulator: the Prior step imports the records only as its build or its load of the prior a set
    training draws from runs. A fresh interpreter tells the truth, since a pytest process has them loaded already."""
    import os
    import subprocess
    import sys
    code = ("import sys, core.gui.remembered, core.gui.panels.inference.prior_tab; "
            "loaded = [name for name in ('core.SBI.set_records', 'core.SBI.set_training', 'core.Solvers.fused') "
            "if name in sys.modules]; assert not loaded, loaded")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parents[1]),
                          capture_output=True, text=True, timeout=180,
                          env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "QT_QPA_PLATFORM": "offscreen"})
    assert proc.returncode == 0, proc.stderr


def test_a_list_with_no_model_says_why_and_applies_nothing(monkeypatch, typed_listed):
    """With no model a training on sets of recordings trains, the list is empty, the form stands out of sight with the ways
    to a model in its place, and the step says why under its foot and beside its greyed button; a press applies nothing."""
    from tests._fixtures import models_listed
    models_listed(monkeypatch, lambda: ())
    screen, page = _first_step()
    assert page.model_combo.count() == 0
    assert not page.form.rows["experiment"].is_shown() and not page.form.rows["sets"].is_shown()
    foot = page.foot
    first = foot.facts.rows()[0]
    assert (first.kind, first.sentence.plain_text()) == (
        "lock", "Blocked. Needs a model with a parameter to infer: type one, or import one.")
    assert page.none_block.isVisibleTo(page) and not page.form.isVisibleTo(page)
    assert not foot.main_button.isEnabled() and foot.reason.text() == "Cannot start: no model can be trained."
    page._build_config()
    assert screen.session.draft is None


def test_the_experiment_picker_lists_the_top_of_the_models_folder_and_opens_on_development(tmp_path, monkeypatch):
    """The experiments listed are the files at the top of the model's folder of experiments, the nine that ship, in the
    order of the alphabet, and never one of the folder of bench experiments inside it; the list opens on development
    with nothing remembered, and on the experiment applied last, kept from last time with the model, while it is
    there."""
    import shutil
    from core import config
    from tests._fixtures import inputs_of_your_own
    inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    bench = config.bench_experiments_folder(TYPED_MODEL)
    bench.mkdir()
    shutil.copyfile(config.experiments_folder(TYPED_MODEL) / "development.json", bench / "a_day_at_the_bench.json")
    _screen, page = _first_step()
    choice, rows = page.experiment_choice, page.form.rows
    assert [choice.itemData(at) for at in range(choice.count())] == [
        "acceptance", "bench", "bench-two", "development", "development-two", "largest", "largest-two",
        "spontaneous-pair", "spontaneous-pair-two"]
    assert choice.currentData() == "development" and rows["experiment"].origin.text() == "usual"
    assert not rows["model"].kept and not rows["experiment"].kept
    _remember(**{"inference_sets/model": TYPED_MODEL, "inference_sets/experiment": "largest"})
    _screen, page = _first_step()
    rows = page.form.rows
    assert page.experiment_choice.currentData() == "largest"
    assert rows["model"].origin.text() == rows["experiment"].origin.text() == "kept from last time"
    _remember(**{"inference_sets/experiment": "a_day_at_the_bench"})
    _screen, page = _first_step()
    assert page.experiment_choice.currentData() == "development" and not page.form.rows["experiment"].kept


def test_the_family_reads_in_one_line():
    """The family an experiment draws from, said in one line under the list: development's, and acceptance's, whose
    recordings run to a minute. The line says of no experiment that its family passed: the page holds no record of a
    check of it."""
    from core.gui.panels.inference import config_tab
    from core import config, experiments
    from core.gui.step_facts import family_words

    def read(name):
        return experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / f"{name}.json")

    development, acceptance = read("development"), read("acceptance")
    said = ("up to 32 recordings of 1 to 10 s, spontaneous and driven at one or two tones from 2.26 to 226 Hz, 1 ms "
            "frames")
    assert family_words(development.family, development.frame_interval) == said
    assert family_words(acceptance.family, acceptance.frame_interval) == said.replace("1 to 10 s", "1 to 60 s")
    assert config_tab.FAMILY_TEXT == "Its family: {}."
    _screen, page = _first_step()
    assert page.family_line.plain_text() == f"Its family: {said}. It records x."
    _pick(page.experiment_choice, "acceptance")
    assert page.family_line.plain_text() == f"Its family: {said.replace('1 to 10 s', '1 to 60 s')}. It records x."
    for name in ("bench", "largest", "spontaneous-pair", "development"):
        _pick(page.experiment_choice, name)
        assert page.family_line.plain_text().startswith("Its family: ") and "passed" not in (
            page.family_line.plain_text()), (name, page.family_line.plain_text())


def test_the_experiment_line_names_its_variables():
    """The line under the experiment names the variables it records, in the order its file lists them: one, two, and
    three as a sentence lists them."""
    from core.gui.step_facts import RECORDS_TEXT, variables_words
    _screen, page = _first_step()
    for name, said in (("development", "It records x."), ("development-two", "It records x and p."),
                       ("bench-two", "It records x and p."), ("bench", "It records x.")):
        _pick(page.experiment_choice, name)
        line = page.family_line.plain_text()
        assert line.startswith("Its family: ") and line.endswith(f" ms frames. {said}"), (name, line)
    assert RECORDS_TEXT.format(variables_words(("x", "p", "q"))) == "It records x, p and q."


def test_the_usual_sets_follow_the_experiment():
    """The statistic sets a step opens at, by the count of variables its experiment records: the generic set alone for
    one, the between set beside it for several; and each is what the trainer reads when it is named none, set by set and
    number by number."""
    from core.gui.session import usual_sets
    from core.SBI import set_training
    assert usual_sets(1) == HYBRID == (("generic", None),)
    assert usual_sets(2) == usual_sets(3) == (("generic", None), ("between", None))
    for count in (1, 2):
        named, unnamed = (set_training.chosen_sets(sets, variables=count) for sets in (usual_sets(count), None))
        assert [(one.set.name, one.names) for one in named] == [(one.set.name, one.names) for one in unnamed], count


def test_a_two_variable_experiment_trains_on_the_between_set_by_default():
    """Choosing an experiment of two variables ticks the numbers between variables, which an experiment of one greys
    and holds unticked; either way the statistic sets stand at their usual value, the sentence of the default under them
    names what it holds, and the draft applied holds them. A launch that puts the experiment of two variables back
    opens at its own usual sets."""
    from core.gui.panels.inference import config_tab
    screen, page = _first_step()
    sets, row = page.sets_choice, page.form.rows["sets"]
    assert config_tab.BETWEEN_WORDS == "The numbers between variables" == sets.between_box.text()
    assert (sets.between_box.isEnabled(), sets.between_box.isChecked(), sets.sets()) == (False, False, HYBRID)
    assert page.default_line.plain_text() == "The default is the hybrid: the generic numbers and the learned part."
    both = (("generic", None), ("between", None))
    _pick(page.experiment_choice, "development-two")
    assert (sets.between_box.isEnabled(), sets.between_box.isChecked(), sets.sets()) == (True, True, both)
    assert row.at_usual() and row.usual() == (both, True) and _line(page, "sets") == ("", "")
    assert row.words() == "the generic numbers, the numbers between variables and the learned part"
    assert page.default_line.plain_text() == ("The default is the hybrid: the generic numbers, the numbers between "
                                              "variables and the learned part.")
    _apply(page)
    assert (screen.session.draft.experiment, screen.session.draft.sets) == ("development-two", both)
    assert page.plan_fields()["sets"].usual() == "generic between"
    _screen, relaunched = _first_step()
    assert relaunched.experiment_choice.currentData() == "development-two"
    assert relaunched.sets_choice.sets() == both and relaunched.form.rows["sets"].at_usual()
    _pick(page.experiment_choice, "development")
    assert (sets.between_box.isEnabled(), sets.between_box.isChecked(), sets.sets()) == (False, False, HYBRID)
    assert row.at_usual() and page.between_line.plain_text() == "", "the usual sets of one variable were explained"
    _apply(page)
    assert (screen.session.draft.experiment, screen.session.draft.sets) == ("development", HYBRID)


def test_a_changed_choice_of_sets_is_kept_across_experiments_but_for_the_numbers_between_variables():
    """A choice of statistic sets a person changed stands when the experiment changes; but one that names the numbers
    between variables loses them for an experiment of one variable, and the row says so in a sentence, which stands
    until the statistic sets are edited or an experiment of several variables is chosen. That one brings them back,
    unless the row was edited meanwhile. A choice without them is not given them by an experiment of two variables. An
    experiment that cannot be read leaves the row as it stands."""
    _screen, page = _first_step()
    sets, rows = page.sets_choice, page.form.rows
    cleared = "The numbers between variables are not read: this experiment records one variable."
    features = (("generic", None), ("features", None))
    every = (("generic", None), ("between", None), ("features", None))
    sets.features_box.setChecked(True)
    _pick(page.experiment_choice, "development-two")
    assert (sets.sets(), sets.between_box.isEnabled(), page.between_line.plain_text()) == (features, True, "")
    sets.between_box.setChecked(True)
    assert sets.sets() == every
    _pick(page.experiment_choice, "bench-two")
    assert sets.sets() == every
    _pick(page.experiment_choice, "development")
    assert (sets.sets(), sets.between_box.isEnabled(), page.between_line.plain_text()) == (features, False, cleared)
    page.read_facts()
    _pick(page.experiment_choice, "bench")
    assert page.between_line.plain_text() == cleared, "another experiment of one variable took the sentence away"
    _pick(page.experiment_choice, "development-two")
    assert (sets.sets(), page.between_line.plain_text()) == (every, ""), "what was left out did not come back"
    _pick(page.experiment_choice, "development")
    assert page.between_line.plain_text() == cleared
    sets.learned_box.setChecked(False)
    assert page.between_line.plain_text() == ""
    sets.learned_box.setChecked(True)
    _pick(page.experiment_choice, "development-two")
    assert sets.sets() == features, "a row edited meanwhile was given the numbers back"
    sets.features_box.setChecked(False)
    assert sets.sets() == HYBRID and not rows["sets"].at_usual(), "two variables' usual sets hold the between set"
    sets.between_box.setChecked(True)
    page._experiments["development-two"] = (None, "a comma is missing")
    page._experiment_chosen()
    assert sets.sets() == (("generic", None), ("between", None)) and sets.between_box.isEnabled()


@pytest.mark.parametrize("on_two, shown, on_one, after", [
    ((), (HYBRID, ""), (), "generic between"),
    (("between",), (HYBRID, ""), (), "generic"),
    (("features",), ("generic features", "left out"), (), "generic between features"),
    (("features",), ("generic features", "left out"), ("group",), "generic=amplitude features"),
    ((), (HYBRID, ""), ("features",), "generic features"),
    (("between",), (HYBRID, ""), ("learned",), "generic"),
    (("between",), (HYBRID, ""), ("features", "features"), "generic between"),
], ids=["untouched", "the numbers between variables unticked", "the hand-made features ticked too",
        "that choice, then an edit", "untouched, then an edit", "unticked, then the learned part alone",
        "unticked, then put back to the usual by hand"])
def test_a_choice_of_statistic_sets_outlives_a_look_at_an_experiment_of_one_variable(on_two, shown, on_one, after):
    """From an experiment of two variables to one of one variable and back, what the row reads is what a person chose:
    sets nobody touched follow each experiment's usual ones, a choice stands as it was made, though on the way it equals
    what is usual there, and the numbers between variables an experiment of one left out come back. An edit made while
    the experiment of one variable is shown is the choice from then on; one that leaves the sets at their usual value
    makes them follow again, and one of the learned part alone chooses no sets. A second look changes nothing, and
    Apply hands on what the row shows."""
    from core import plans as engine_plans
    screen, page = _first_step()
    sets = page.sets_choice

    def edit(what) -> None:
        if what == "group":
            sets.groups.setCurrentIndex(1)
        else:
            box = getattr(sets, f"{what}_box")
            box.setChecked(not box.isChecked())

    read, said = shown
    read = engine_plans.read_sets(read) if isinstance(read, str) else read
    after = engine_plans.read_sets(after.replace("amplitude", sets.groups.itemData(1)[0]))
    _pick(page.experiment_choice, "development-two")
    for what in on_two:
        edit(what)
    _pick(page.experiment_choice, "development")
    assert (sets.sets(), bool(page.between_line.plain_text())) == (read, said == "left out")
    for what in on_one:
        edit(what)
    _pick(page.experiment_choice, "development-two")
    assert (sets.sets(), page.between_line.plain_text()) == (after, "")
    _pick(page.experiment_choice, "bench")
    _pick(page.experiment_choice, "bench-two")
    assert sets.sets() == after, "a second look changed the choice"
    sets.learned_box.setChecked(True)
    _apply(page)
    assert screen.session.draft.sets == after


def test_a_chain_of_loads_takes_the_numbers_between_variables_only_for_several():
    """A step 1 applied by a chain of loads, which asks nothing: with no statistic sets named, the usual ones of its
    experiment; with the numbers between variables named, they are read for an experiment of two variables, and for one
    of one variable, as when a plan of two meets the experiment last used, they are left out and the row says so. After
    a look at an experiment of one variable, an experiment of two reads the sets the chain named, the numbers left out
    among them, and its own usual ones where the chain named none or those usual there."""
    both = (("generic", None), ("between", None))
    left_out = "The numbers between variables are not read: this experiment records one variable."
    for options, held, said, then in (
            ({"experiment": "development-two"}, both, "", both),
            ({"experiment": "development-two", "sets": "generic between"}, both, "", both),
            ({"experiment": "development-two", "sets": "generic"}, HYBRID, "", HYBRID),
            ({"experiment": "development"}, HYBRID, "", both),
            ({"experiment": "development", "sets": "generic"}, HYBRID, "", both),
            ({"experiment": "development", "sets": "generic between"}, HYBRID, left_out, both),
            ({"experiment": "development", "sets": "generic between features"},
             (("generic", None), ("features", None)), left_out, (*both, ("features", None)))):
        screen, page = _first_step()
        assert page.apply_quietly(TYPED_MODEL, options)
        assert (screen.session.draft.sets, page.between_line.plain_text()) == (held, said), options
        _pick(page.experiment_choice, "development")
        _pick(page.experiment_choice, "development-two")
        assert (page.sets_choice.sets(), page.between_line.plain_text()) == (then, ""), options


def test_the_statistic_sets_open_at_the_hybrid_at_every_launch_and_are_never_remembered():
    """What each recording is read by opens at the hybrid, the generic numbers whole and the learned part, today's
    features not ticked, and says so; a choice of them applied is the draft's and is written nowhere, so the next launch
    opens at the hybrid again."""
    from core.gui import settings
    from core.gui.session import HYBRID
    screen, page = _first_step()
    sets = page.sets_choice
    assert sets.value_or_none() == (HYBRID, True) == page.form.rows["sets"].usual()
    assert (sets.generic_box.isChecked(), sets.groups.currentData(), sets.learned_box.isChecked(),
            sets.features_box.isChecked()) == (True, None, True, False)
    assert page.form.rows["sets"].words() == "the generic numbers and the learned part"
    sets.features_box.setChecked(True)
    sets.groups.setCurrentIndex(sets.groups.findText("spectrum"))
    sets.learned_box.setChecked(False)
    _apply(page)
    draft = screen.session.draft
    assert (draft.sets, draft.learned) == ((("generic", ("spectrum",)), ("features", None)), False)
    folder = TYPED_MODEL.lower()
    assert sorted(settings.settings().allKeys()) == [
        "inference_sets/experiment", "inference_sets/model", f"plans/last_used/{folder}",
        f"plans/last_used_at/{folder}"]
    _screen, page = _first_step()
    assert page.sets_choice.value_or_none() == (HYBRID, True) and not page.form.rows["sets"].kept


def test_a_choice_with_nothing_to_read_is_refused_by_the_statistic_sets(monkeypatch):
    """Neither the learned part nor any statistic set ticked: the line under the statistic sets says it in the
    trainer's own words, the press is greyed with it, and a press made all the same is refused under the learned part,
    the field the trainer names, whose row is the statistic sets', and applies nothing."""
    import inspect
    from core.refusals import Refusal
    from core.SBI import set_training
    words = "A choice with nothing to read: neither the learned part nor any statistic set's numbers."
    assert words in inspect.getsource(set_training.trained_posterior)
    screen, page = _first_step()
    sets = page.sets_choice
    sets.generic_box.setChecked(False)
    assert _line(page, "sets") == ("", "") and page.foot.main_button.isEnabled(), "the learned part alone was refused"
    sets.learned_box.setChecked(False)
    assert _line(page, "sets") == ("err", words)
    assert not page.foot.main_button.isEnabled()
    assert page.foot.reason.text() == "Cannot start yet: a setting cannot be used."
    with pytest.raises(Refusal) as refused:
        page._read()
    assert (refused.value.message, refused.value.field) == (words, "learned")
    told = []
    monkeypatch.setattr(type(page), "_refusal", lambda self, exc: told.append((exc.field, exc.message)))
    page._build_config()
    assert told == [("learned", words)] and screen.session.draft is None
    sets.features_box.setChecked(True)
    assert _line(page, "sets") == ("", "") and page.foot.main_button.isEnabled()


def test_a_refusal_of_the_learned_part_stands_under_the_statistic_sets():
    """A refusal under the learned part, as the trainer and a plan raise it, stands under the row of the statistic sets,
    which holds it, and stops the start until the field is edited."""
    from core.refusals import Refusal
    _screen, page = _first_step()
    assert page.ROW_OF == {"learned": "sets"}
    words = "A choice with nothing to read: neither the learned part nor any statistic set's numbers."
    page._refusal(Refusal(words, field="learned"))
    assert _line(page, "sets") == ("err", words) and page.form.rows["sets"].refused() == words
    assert page.foot.reason.text() == "Cannot start yet: the last start was refused."


def test_applying_remembers_the_model_and_the_experiment_and_nothing_else(monkeypatch):
    """The two keys are written when the step is applied, by the one writer, together, with the plan last used with the
    model, blank with no plan in use; the statistic sets and the units are not; a draft of today's design, which names
    no experiment, and a draft that is not the window's own write only the plan; and the step writes nothing as the
    window closes."""
    from core.gui import remembered, settings
    from tests._fixtures import unlisted_draft
    written = []
    real = remembered.put_many
    monkeypatch.setattr(remembered, "put_many", lambda pairs: (written.append(list(pairs)), real(pairs))[1])
    screen, page = _first_step()
    _pick(page.experiment_choice, "largest")
    page.sets_choice.features_box.setChecked(True)
    _pick(page.units_choice, "typed")
    assert written == []
    _apply(page)
    folder = TYPED_MODEL.lower()
    assert written == [[("inference_sets/model", TYPED_MODEL), ("inference_sets/experiment", "largest"),
                        (f"plans/last_used/{folder}", ""), (f"plans/last_used_at/{folder}", "")]]
    screen.new_draft(unlisted_draft())
    screen.new_draft(SimpleNamespace(model=TYPED_MODEL, experiment=7))
    assert written[1:] == [[("plans/last_used/nadrowski", ""), ("plans/last_used_at/nadrowski", "")],
                           [(f"plans/last_used/{folder}", ""), (f"plans/last_used_at/{folder}", "")]], written
    qs = settings.settings()
    page.save_settings(qs)
    qs.sync()
    assert sorted(settings.settings().allKeys()) == sorted([
        "inference_sets/experiment", "inference_sets/model", "plans/last_used/nadrowski", f"plans/last_used/{folder}",
        "plans/last_used_at/nadrowski", f"plans/last_used_at/{folder}"])
    assert settings.settings().value("inference_sets/experiment") == "largest"


def test_a_stale_key_of_an_older_build_restores_nothing():
    """The keys an older build wrote of the first step, its model and its kind of observation, are read by nothing: the
    page opens on the typed model and development, as usual, nothing said to be kept, and Home finds nothing in use
    last time."""
    from core.artifacts import default_store
    from core.gui import remembered
    _remember(**{"inference_config/model": "NADROWSKI", "inference_config/chi_mode": "true"})
    screen, page = _first_step()
    rows = page.form.rows
    assert (page.model_combo.currentText(), page.experiment_choice.currentData()) == (TYPED_MODEL, "development")
    assert not rows["model"].kept and not rows["experiment"].kept
    assert (rows["model"].origin.text(), rows["experiment"].origin.text()) == ("", "usual")
    assert "chi_mode" not in rows and "reparam_rotate" not in rows
    assert screen.session.draft is None
    assert remembered.remembered_picks(store=default_store()) == remembered.Picks()


def test_the_draft_builds_the_typed_models_configuration():
    """A draft of the typed model builds its configuration on a bounds file of the model's own folder, each of its
    three, the parameters inferred in that file's order, with no kind of observation or rotation of the design before;
    and reads its experiment from the top of the model's folder of experiments. Limits typed by hand are the draft's to
    build on too."""
    from core import config
    from core.gui.session import HYBRID
    from tests._fixtures import sets_draft
    draft = sets_draft()
    assert (draft.experiment, draft.sets, draft.learned) == ("development", HYBRID, True)
    assert not hasattr(draft, "chi_mode") and not hasattr(draft, "reparam_rotate"), draft
    for name in ("master.txt", "master_spont.txt", "master_tier1.txt"):
        path = config.bounds_folder(TYPED_MODEL) / name
        cfg = draft.make_config(str(path))
        named = [line.split(" in ")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
                 if " in (" in line]
        assert cfg.model == TYPED_MODEL and cfg.params_dict
        assert list(cfg.params_dict) == [name for name in named if name in cfg.params_dict]
        assert list(cfg.params_dict) == ["k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E"]
        assert cfg.sources["bounds"] == str(path)
        assert not {"chi_mode", "reparam_rotate"} & set(vars(cfg)), sorted(vars(cfg))
    read = draft.read_experiment()
    assert (read.name, read.model) == ("development", TYPED_MODEL)
    typed = draft.make_config(bounds_dicts=(cfg.params_dict, cfg.rescale_params, cfg.force_params_dict))
    assert (typed.model, list(typed.params_dict), typed.sources.get("bounds")) == (TYPED_MODEL, list(cfg.params_dict),
                                                                                  None)


def test_a_model_not_listed_is_never_applied_and_says_why():
    """A model the list does not hold, one PRISM once shipped among them, is no model of the step's: nothing applies it,
    neither the step's own press nor a chain of loads, which says why in the words ``cannot_take`` gives; the list holds
    the models the new design trains alone, and what the step holds stands as it was."""
    screen, page = _first_step()
    _apply(page)
    draft = screen.session.draft
    assert page.cannot_take("NADROWSKI") == "the model NADROWSKI is not among the models"
    assert page.cannot_take("NOT_A_MODEL") == "the model NOT_A_MODEL is not among the models"
    assert page.cannot_take(TYPED_MODEL) == ""
    assert not page.apply_quietly("NADROWSKI", {"units_override": None})
    assert screen.session.draft is draft and draft.model == TYPED_MODEL
    combo = page.model_combo
    assert [combo.itemData(at) for at in range(combo.count())] == [TYPED_MODEL]
    assert page.in_use.line_text() == f"In use: {TYPED_WORDS}", page.in_use.line_text()


# ── "Changed, not applied" ──
def test_a_changed_choice_reads_changed_not_applied_and_names_what_is_in_use():
    """Applied, the typed model trained for development: the experiment changed reads under its field "Changed, not
    applied. In use: development.", "In use" counts it, and the rail says it; a second choice changed, the statistic
    sets, counts two; each put back, all of it goes."""
    screen, page = _first_step()
    _apply(page)
    assert screen.session.draft.experiment == "development" and screen.session.draft.model == TYPED_MODEL
    assert _line(page, "experiment") == ("", "") and page.in_use.pending.isHidden()
    _pick(page.experiment_choice, "largest")
    assert _line(page, "experiment") == ("warn", "Changed, not applied. In use: development.")
    assert page.in_use.pending.sentence.plain_text() == "Attention. 1 choice below is changed and not applied."
    state = screen.step_states()[0]
    assert (state.rail_words, state.pending) == ("Changed, not applied", True) and screen.pending() == {"model"}
    _features(page)
    assert _line(page, "sets") == ("warn", "Changed, not applied. In use: the generic numbers and the learned part.")
    assert page.in_use.pending.sentence.plain_text() == "Attention. 2 choices below are changed and not applied."
    _features(page, False)
    _pick(page.experiment_choice, "development")
    assert _line(page, "experiment") == _line(page, "sets") == ("", "")
    assert page.in_use.pending.isHidden() and screen.pending() == frozenset()
    state = screen.step_states()[0]
    assert (state.rail_words, state.pending) == (f"Done: {TYPED_WORDS}", False)


@pytest.mark.parametrize("key, change, words", [
    ("model", lambda page: _pick(page.model_combo, "HOPF"), TYPED_WORDS),
    ("experiment", lambda page: _pick(page.experiment_choice, "acceptance"), "development"),
    ("sets", lambda page: page.sets_choice.learned_box.setChecked(False),
     "the generic numbers and the learned part"),
    ("units", lambda page: _pick(page.units_choice, "typed"), "kHz ms nm pN, from the model's file"),
], ids=["model", "experiment", "statistic sets", "units"])
def test_each_row_names_what_is_in_use_in_its_own_words(key, change, words, monkeypatch):
    """Every row of the step is a selection row, and the line under each says the value held, as that row would show
    it: a row read from another row's value, or a value said in another row's words, is seen here."""
    hopf_listed(monkeypatch, units=True)
    screen, page = _first_step()
    _apply(page)
    change(page)
    assert _line(page, key) == ("warn", f"Changed, not applied. In use: {words}.")
    others = [other for other in page.form.rows if other != key and _line(page, other) != ("", "")]
    assert others == [], others
    assert [row.key for row in page.selection_rows()] == ["model", "experiment", "sets", "units"]


def test_the_units_held_are_said_as_the_model_held_declares_them(monkeypatch):
    """The units held from the model's file are those of the model held, not of the model chosen since."""
    hopf_listed(monkeypatch, units=True)
    _screen, page = _first_step()
    _apply(page)
    _pick(page.model_combo, "HOPF")
    assert page.units_text.text() == "ms nm"
    _pick(page.units_choice, "typed")
    assert _line(page, "units") == ("warn", "Changed, not applied. In use: kHz ms nm pN, from the model's file.")


def test_a_draft_that_holds_no_statistic_sets_is_no_change_of_them():
    """A draft that holds no statistic sets, as a draft not made on this page may, leaves them unchanged whichever are
    shown."""
    screen, page = _first_step(SbiSession(draft=SimpleNamespace(model=TYPED_MODEL, experiment="development")))
    for shown in (True, False):
        _features(page, shown)
        assert screen.pending() == frozenset() and _line(page, "sets") == ("", ""), shown


def test_under_units_stands_the_line_of_the_file_or_the_box_and_its_note():
    """From the model's file, the line that names the file stands under "Units"; typed here, the box and what typing
    them means stand in its place."""
    _screen, page = _first_step()
    page.form.fold.set_open(True)

    def standing():
        return [part.isVisibleTo(page) for part in (page.units_line, page.units_text, page.typed_note)]

    assert standing() == [True, False, False]
    _pick(page.units_choice, "typed")
    assert standing() == [False, True, True]
    _pick(page.units_choice, "file")
    assert standing() == [True, False, False]


def test_typed_units_are_changed_until_applied_and_read_in_their_words():
    """Typed units held are said in the order of the alphabet, with where they came from; the same words in another
    order make another draft, so they read changed."""
    screen, page = _first_step()
    _pick(page.units_choice, "typed")
    page.units_text.setText("nm s pN Hz")
    _apply(page)
    assert screen.session.draft.units_override == ("nm", "s", "pN", "Hz")
    assert page.in_use.sentence.plain_text().endswith("Units Hz nm pN s, typed here.")
    assert _line(page, "units") == ("", "")
    page.units_text.setText("Hz nm pN s")
    assert _line(page, "units") == ("warn", "Changed, not applied. In use: Hz nm pN s, typed here.")
    _pick(page.units_choice, "file")
    assert _line(page, "units") == ("warn", "Changed, not applied. In use: Hz nm pN s, typed here.")


def test_the_fold_counts_the_choices_changed_in_it_and_stays_as_it_was_left():
    """A choice of the fold that differs from what is held is counted on the fold's button, beside the settings not
    usual, so that a shut fold says what "In use" counts below it; a choice changed among the main settings is not. The
    fold opens for no change: shut, it stays shut, and opened, it stays open."""
    _screen, page = _first_step()
    fold = page.form.fold
    _features(page)
    _apply(page)
    assert fold.button.text() == "Rarely changed (2 settings, 1 not usual)"
    _pick(page.units_choice, "typed")
    assert fold.button.text() == "Rarely changed (2 settings, 2 not usual, 1 changed)"
    _features(page, False)
    _pick(page.units_choice, "file")
    assert fold.button.text() == "Rarely changed (2 settings, 1 changed)" and not fold.is_open()
    _pick(page.experiment_choice, "largest")
    assert fold.button.text() == "Rarely changed (2 settings, 1 changed)"
    assert page.in_use.pending.sentence.plain_text() == "Attention. 2 choices below are changed and not applied."
    fold.set_open(True)
    _features(page)
    assert fold.button.text() == "Rarely changed (2 settings, 1 not usual)" and fold.is_open()


def test_a_model_chosen_reads_its_units_file_again_and_a_drawing_does_not(monkeypatch):
    """The units file is read as its model is chosen, and once at a reading of the page, so a file written since says its
    new units; drawing the page, whatever it says of the units, reads it no more."""
    from core.Helpers import file_manager
    hopf_listed(monkeypatch, units=True)
    declared, reads = ["kHz ms nm pN"], []
    monkeypatch.setattr(file_manager, "parse_units_file",
                        lambda path, **_how: (reads.append(path), declared[0].split())[1])
    _screen, page = _first_step()
    _pick(page.model_combo, "HOPF")
    _apply(page)
    read = len(reads)
    page.redraw()
    page.refresh_local_gates()
    assert len(reads) == read, "a drawing read the units file again"
    page.read_facts()
    assert len(reads) == read + 1, "a reading of the page read the units file more than once, or not at all"
    read = len(reads)
    declared[0] = "s pN nm ms"
    _pick(page.model_combo, TYPED_MODEL)
    assert len(reads) == read + 1, "choosing a model read more than its own units file"
    page.refresh_local_gates()
    assert len(reads) == read + 1, "a drawing read the units file of the model held"
    _pick(page.model_combo, "HOPF")
    assert page.units_line.plain_text() == "ms nm pN s, from Models/hopf/units.txt"
    assert page.units_text.text() == "ms nm pN s"


def test_the_units_line_says_why_a_units_file_that_is_there_cannot_be_read(tmp_path, monkeypatch):
    """A model whose units file is typed wrongly, one whose units stand in both formats and one whose file lists none
    say so under "Units", each naming its file: none is said to have no units file, and the line never stops at its
    colon."""
    from core import config
    inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    hopf_listed(monkeypatch)
    folder = config.model_folder("HOPF")
    (folder / "units.json").write_text('{"units": ["nm", "ms",]}', encoding="utf-8")
    _screen, page = _first_step()
    _pick(page.model_combo, "HOPF")
    said = page.units_line.plain_text()
    assert said.startswith("This model's units cannot be read: Two units files stand under one name, "), said
    assert "'units.json'" in said and "'units.txt'" in said, said
    (folder / "units.txt").unlink()
    _pick(page.model_combo, TYPED_MODEL)
    _pick(page.model_combo, "HOPF")
    said = page.units_line.plain_text()
    assert said.startswith("This model's units cannot be read: The units file 'units.json' cannot be read at line 1, ")
    assert "no units file" not in said and page.units_text.text() == "", said
    (folder / "units.json").unlink()
    (folder / "units.txt").write_text("# Parameters\nk in (0, 1)\n", encoding="utf-8")
    _pick(page.model_combo, TYPED_MODEL)
    _pick(page.model_combo, "HOPF")
    said = page.units_line.plain_text()
    assert said == ("This model's units cannot be read: The file units.txt holds no units: a units file lists them "
                    "under \"# Units\"."), said
    page._units_read.clear()                         # a model whose file no reading has looked at yet
    page._say_the_units_file()
    assert page.units_line.plain_text() == "", "the line ends at its colon"


def test_a_held_model_whose_units_file_cannot_be_read_is_named_by_its_file(monkeypatch):
    """Units held from a units file that gave no words are named by the file in words, never by nothing."""
    from core import cli
    from core.refusals import Refusal

    def missing(model):
        raise Refusal(f"Missing units file for model '{model}'", field="units")

    monkeypatch.setattr(cli, "resolve_units_file", missing)
    _screen, page = _first_step()
    _apply(page)
    _pick(page.units_choice, "typed")
    page.units_text.setText("nm ms pN kHz")
    assert _line(page, "units") == ("warn", "Changed, not applied. In use: the model's units file.")


def test_nothing_reads_changed_while_nothing_is_in_use(monkeypatch):
    """Before anything is applied every row may differ from the usual and none reads changed: there is nothing to differ
    from."""
    hopf_listed(monkeypatch, units=True)
    screen, page = _first_step()
    _pick(page.model_combo, "HOPF")
    _pick(page.experiment_choice, "largest")
    _features(page)
    _pick(page.units_choice, "typed")
    assert [row.key for row in page.selection_rows() if row.changed()] == []
    assert all(_line(page, key)[0] != "warn" for key in page.form.rows) and page.in_use.pending.isHidden()
    assert screen.pending() == frozenset() and screen.step_states()[0].rail_words == "Now: choose a model"
    assert page.foot.main_button.isEnabled() and page.foot.reason.text() == ""


def test_the_apply_button_is_greyed_with_nothing_to_apply():
    """Once applied, with every choice as it is held, there is nothing to apply, and the button says so beside it; one
    choice changed gives it back; and the way on to Prior is offered."""
    screen, page = _first_step()
    assert page.next_button.isHidden()
    _apply(page)
    foot = page.foot
    assert not foot.main_button.isEnabled()
    assert foot.reason.text() == "Nothing to apply: these choices are in use." == foot.main_button.accessibleDescription()
    assert (page.next_button.text(), page.next_button.isHidden()) == ("Go to Prior", False)
    _features(page)
    assert foot.main_button.isEnabled() and foot.reason.text() == ""


# ── the question before records are let go ──
def test_the_keep_answer_changes_nothing_and_the_other_answer_replaces_the_session(monkeypatch):
    """With records held, applying asks, with "Keep this session" as the answer Enter and Escape give, naming each
    record. Kept, the session is the very object it was; the other answer starts a new one that holds the new draft and
    nothing else. With nothing held it asks nothing."""
    screen, page = _first_step()
    forget_asked()
    _apply(page)
    assert all_asked() == [], "a session holding nothing was asked about"
    held = SbiSession(draft=screen.session.draft, cfg=object(),
                      inf_prior=SimpleNamespace(kind="prior", name="retrain_prior"),
                      posterior=SimpleNamespace(kind="posterior", name="retrain"))
    screen.session = held
    screen.refresh_gates()
    _features(page)
    forget_asked()
    _apply(page)
    question = asked()
    assert (question.title, question.default, question.safe) == ("Start a new session?", "Keep this session",
                                                                 "Keep this session")
    assert question.answers == ("Apply and start a new session", "Keep this session") and not question.loses_work
    assert question.sentence == ("Applying releases what this session holds: the prior retrain_prior; the posterior "
                                 "retrain. A different model, experiment or units makes them invalid. Each stays in "
                                 "Records and can be loaded again.")
    assert screen.session is held and held.draft.sets == HYBRID and held.inf_prior is not None
    choose(monkeypatch, default=True)
    _apply(page)
    assert screen.session is held
    choose(monkeypatch, words="Apply and start a new session")
    _apply(page)
    assert screen.session is not held and screen.session.draft.sets == (*HYBRID, ("features", None))
    assert (screen.session.cfg, screen.session.inf_prior, screen.session.posterior) == (None, None, None)


def test_session_contents_names_each_record_and_never_raises():
    """One phrase for each record held, in the steps' order, by the label the rail gives it; no configuration, which is
    never held without its prior; and nothing raises on a stand-in that says nothing."""
    screen, _page = _first_step()
    assert screen.session_contents() == []
    screen.session = SbiSession(draft=object(), cfg=object())
    assert screen.session_contents() == [], "a draft and a configuration are no records"
    screen.session = SbiSession(cfg=object(), inf_prior=object(), posterior=object(), observation=object())
    assert screen.session_contents() == ["the unnamed record"] * 3
    made = SimpleNamespace(created="2026-10-01T22:29:00")
    screen.session = SbiSession(inf_prior=SimpleNamespace(kind="prior", name="retrain_prior"),
                                posterior=SimpleNamespace(kind="posterior", name="", manifest=made),
                                observation=SimpleNamespace(kind="observation", name="cell_a"))
    phrases = screen.session_contents()
    assert phrases[0] == "the prior retrain_prior" and phrases[2] == "the observation cell_a"
    assert phrases[1].startswith("the unnamed posterior, 1 Oct 2026, "), phrases[1]
    assert not any("config" in phrase for phrase in phrases)
    from core.gui.screens import inference_screen
    assert not hasattr(inference_screen, "_held_ref")


# ── the chain ──
def test_a_step_changed_and_not_applied_is_not_the_step_in_hand():
    """A step that holds something with a choice changed is passed over for the step in hand, so Home's next step reads
    on from what is held; a step that holds nothing is never so passed over."""
    screen, page = _first_step()
    _apply(page)
    _pick(page.experiment_choice, "largest")
    states = screen.step_states()
    assert states[0].pending and chain.step_in_hand(states) == "prior"
    assert chain.next_step(screen.session, states).heading == "Next: build or load a prior"
    assert [state.marker for state in states[:2]] == ["warn", "now"]
    empty = chain.step_states(SimpleNamespace(), pending=frozenset({"model"}))
    assert not empty[0].pending and chain.step_in_hand(empty) == "model"


def test_a_choice_changed_tells_the_rail_once_and_a_redraw_tells_it_nothing():
    """The rail follows an edit that makes a choice differ from what is held, or no longer differ: once each way. An
    edit that leaves it as it was, and a drawing of the page, work the states out no further."""
    screen, page = _first_step()
    _apply(page)
    heard = []
    screen.states_changed.connect(lambda states: heard.append(states[0].rail_words))
    _pick(page.experiment_choice, "largest")
    _features(page)
    page.redraw()
    page.refresh_local_gates()
    _features(page, False)
    _pick(page.experiment_choice, "development")
    assert heard == ["Changed, not applied", f"Done: {TYPED_WORDS}"], heard


def test_a_page_on_a_session_of_stand_ins_reads_unchanged_and_raises_nothing():
    """Bare objects in every slot, and a draft that says only its model: nothing reads changed, the states are the
    chain's own for that session, and nothing the page draws raises."""
    for draft in (object(), SimpleNamespace(model=TYPED_MODEL)):
        session = SbiSession(draft=draft, cfg=object(), inf_prior=object(), posterior=object(), observation=object())
        screen, page = _first_step(session)
        assert screen.pending() == frozenset() and not any(row.changed() for row in page.selection_rows())
        page.refresh_local_gates()
        page.read_facts()
        assert screen.step_states() == chain.step_states(
            session, observation_on_offer=screen.tsnpe_panel.observation_on_offer(), label=record_words.label_of)
        assert page.in_use_words()[0] in ("unnamed", TYPED_WORDS)


# ── the rules ──
#: Each rule of the first step at both of its ends: what is typed, the row the line stands under and the line it says,
#: or None where that end passes. A rule that reads one row's value for another's, or moves an end by one, is seen
#: here. The statistic sets' rule, a choice with nothing to read, is the test of its own above.
_RULE_ENDS = [
    ({"units": ""}, "units", "Units typed here are blank."),
    ({"units": "nm notaunit"}, "units", "Units typed here cannot be used: "),
    ({"units": "nm ms pN kHz"}, None, None),
]


@pytest.mark.parametrize("typed, key, line", _RULE_ENDS,
                         ids=[" ".join(f"{name}={text}" for name, text in typed.items()) for typed, _k, _l in _RULE_ENDS])
def test_each_rule_says_its_line_greys_apply_and_refuses_the_press_alike(typed, key, line):
    """The one table of the first step's rules is read as the fields are typed and at the press. A rule broken says its
    line under its field, built from the row's label, stands as an "Error." that greys the button, and is the press's
    refusal: the same words, with what was found and the usual value. Its other end says nothing and applies."""
    from core.refusals import Refusal
    screen, page = _first_step()
    for name, text in typed.items():
        _pick(page.units_choice, "typed")
        page.units_text.setText(text)
    foot, refused = page.foot, []
    page._refusal = refused.append
    if key is None:
        assert [name for name, row in page.form.rows.items() if row.in_error()] == []
        assert foot.main_button.isEnabled() and foot.reason.text() == ""
        page._build_config()
        assert refused == [] and screen.session.draft is not None
        return
    row = page.form.rows[key]
    assert row.in_error() and row.line.words.startswith(line), (row.line.words, line)
    assert [name for name, other in page.form.rows.items() if other.in_error()] == [key]
    assert not foot.main_button.isEnabled() and foot.reason.text() == "Cannot start yet: a setting cannot be used."
    facts = [(fact.kind, fact.sentence.plain_text()) for fact in foot.facts.rows()]
    assert facts[0] == ("err", f"Error. {row.line.words}") and {kind for kind, _said in facts[1:]} == {"info"}, facts
    assert facts[-1][1].startswith("Information. No plan.") and row.label_text() not in facts[-1][1], (
        "a setting in error was said as a departure from the usual")
    page._build_config()
    assert screen.session.draft is None and len(refused) == 1 and isinstance(refused[0], Refusal)
    assert refused[0].field == key and refused[0].message.startswith(line.rstrip(".")), refused[0].message


def test_typed_units_are_judged_as_they_are_typed(tmp_path):
    """The units typed under the row are heard as the row's own: a word that is no unit says so under the row as it is
    typed, a mended one takes it away, and a refusal of the units stands only until they are typed again."""
    from core.refusals import Refusal
    screen, page = _first_step()
    _pick(page.units_choice, "typed")
    page.units_text.setText("nm ms pN kHzz")
    assert _line(page, "units")[0] == "err" and not page.foot.main_button.isEnabled()
    page.units_text.setText("nm ms pN kHz")
    assert _line(page, "units") == ("", "") and page.foot.main_button.isEnabled()
    page._refusal(Refusal("The units were refused.", field="units"))
    assert _line(page, "units") == ("err", "The units were refused.")
    assert page.units_text.property("state") == "error", "a refusal of the units left their box without its outline"
    page.units_text.setText("nm ms pN Hz")
    assert _line(page, "units") == ("", "") and page.units_text.property("state") == ""


def test_typed_units_in_error_outline_their_box():
    """The box of typed units is outlined while what it holds is in error, as every field in error is, and no longer
    once it is mended: a box a row hears as its own field takes the row's outline. A line under the row that is no
    error, "Changed, not applied", outlines nothing."""
    _screen, page = _first_step()
    _apply(page)
    _pick(page.units_choice, "typed")
    assert _line(page, "units")[0] == "warn" and page.units_text.property("state") == ""
    page.units_text.setText("nm ms pN kHzz")
    assert page.units_text.property("state") == "error"
    page.units_text.setText("nm ms pN kHz")
    assert _line(page, "units")[0] == "warn" and page.units_text.property("state") == ""


def test_units_filled_from_a_file_follow_the_model_until_they_are_typed(monkeypatch):
    """Typed here, the box still holds what the model's units file filled it with until a person types: a model chosen
    then fills it from its own file, so that the units of the model before it are never applied as typed for this one.
    Once typed, no model chosen writes over them."""
    hopf_listed(monkeypatch, units=True)
    _screen, page = _first_step()
    _pick(page.units_choice, "typed")
    assert page.units_text.text() == "kHz ms nm pN"
    _pick(page.model_combo, "HOPF")
    assert page.units_text.text() == "ms nm"
    page.units_text.setText("nm")
    _pick(page.model_combo, TYPED_MODEL)
    assert page.units_text.text() == "nm"


# ── a units file of any folder, chosen ──
def _items(choice) -> list:
    """The words of every item of a list, in its order."""
    return [choice.itemText(at) for at in range(choice.count())]


def _units_row(page) -> tuple:
    """What the units row shows and what follows from it: its items, its choice, the line of the file under it, its own
    line, whether the step has nothing to apply and whether the main button can be pressed."""
    return (_items(page.units_choice), page.units_choice.currentData(), page.units_line.plain_text(),
            _line(page, "units"), page.nothing_to_apply(), page.foot.main_button.isEnabled())


def test_choose_a_units_file_stands_under_the_units_row_and_opens_at_the_models_units_folder(tmp_path, monkeypatch):
    """"Choose a units file…" stands under the units row, last, as wide as its words, and the Tab key reaches it after
    the list and the box of typed units. Pressed, it opens the system's chooser of a file to open, titled "Choose a units
    file", units files first and every file offered, at the folder of the model shown on the form, which holds its units
    file, read from the folder of every model's as it is pressed, else at that folder itself. Cancelled, the row stands
    as it stood, and nothing is written to the settings. While a run is live, none opens."""
    import shutil
    from PySide6.QtWidgets import QSizePolicy
    from core import config
    from core.gui import settings
    from tests._dialogs import CHOOSER_CALLS, ChooserCall, answer_chooser
    from tests._runs import running
    models = tmp_path / "inputs" / "Models"
    write_hopf_folder(models)                                       # Hopf's folder alone: the typed model's is not
    hopf_listed(monkeypatch, units=True)
    _screen, page = _first_step()
    _apply(page)
    page.form.fold.set_open(True)
    row, button = page.form.rows["units"], page.choose_units_button
    assert button.text() == "Choose a units file…" and row.under[-1] is button and button.isVisibleTo(page)
    assert button.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Maximum
    assert row.stops() == [page.units_choice, page.units_text, button]
    remembered = sorted(settings.settings().allKeys())
    monkeypatch.setattr(config, "RESOURCES_ROOT", models.parent)
    monkeypatch.setattr(config, "MODELS_PATH", models)
    answer_chooser(monkeypatch, "")
    for model in ("HOPF", TYPED_MODEL):
        _pick(page.model_combo, model)
        before = _units_row(page)
        button.click()
        assert _units_row(page) == before, model
    chooser = ("open", "Choose a units file")
    filter_ = "Units file (*.json *.txt);;All files (*)"
    assert CHOOSER_CALLS == [ChooserCall(*chooser, str(models / "hopf"), filter_, ""),
                             ChooserCall(*chooser, str(models), filter_, "")], CHOOSER_CALLS
    assert sorted(settings.settings().allKeys()) == remembered
    with running():
        page._choose_units_file()
    assert len(CHOOSER_CALLS) == 2, "a chooser opened while a run was live"


@pytest.mark.parametrize("model, bounds", [(TYPED_MODEL, "master.txt"), (TYPED_MODEL, "master_tier1.txt"),
                                           ("HOPF", None)], ids=["the typed model", "the tier-1 box", "Hopf"])
def test_a_units_file_chosen_is_the_third_choice_and_what_is_applied_reads_it(model, bounds, tmp_path, monkeypatch):
    """A units file of a folder of its own, with units other than the model's, chosen: the units row's third choice,
    chosen, named by its file, its whole path, written as Windows writes it, its item's tip and what the draft will
    hold, so that a file a record names is the same file chosen again, its units under the row in the order of the
    alphabet, the
    fold's summary naming it, the row changed against the model's file applied, and nothing applied. Applied, the draft
    holds the file, "In use" names it, a plan would hold its units as words, the run's history its path, the settings
    file nothing, and the configuration made from it on a bounds file of the model's own folder, with no experiment,
    whose frames a model in seconds is too slow for, reads the file, its units and its bytes. A second file chosen
    takes the first one's place, one third choice in the list, changed against the first."""
    import dataclasses
    import hashlib
    from PySide6.QtCore import Qt
    from core import config
    from core.artifacts.provenance import inputs_from_cfg
    from core.gui import settings
    from tests._dialogs import answer_chooser
    rig = _units_file(tmp_path / "rig", "rig units.txt", b"# Units\nHz nm pN s\n")
    bench = _units_file(tmp_path / "bench", "bench units.txt", b"# Units\r\nnm ms pN kHz\r\n# the bench's own\r\n")
    hopf_listed(monkeypatch, units=True)
    screen, page = _first_step()
    _pick(page.model_combo, model)
    _apply(page)
    page.form.fold.set_open(True)
    model_words = page.units_line.plain_text().split(", from ")[0]
    remembered = sorted(settings.settings().allKeys())
    answer_chooser(monkeypatch, rig.as_posix())                  # as the system's chooser writes a path
    page.choose_units_button.click()
    assert _items(page.units_choice) == ["From the model's units file", "Typed here", "From the file rig units.txt"]
    assert page.units_choice.currentData() == "own" and page.units_choice.itemData(2, Qt.ToolTipRole) == str(rig)
    assert page.units_line.plain_text() == "Hz nm pN s, from the file rig units.txt"
    assert "Units From the file rig units.txt" in page.form.fold.summary.text(), page.form.fold.summary.text()
    assert _line(page, "units") == ("warn", f"Changed, not applied. In use: {model_words}, from the model's file.")
    assert screen.session.draft.units_override is None
    _apply(page)
    draft = screen.session.draft
    assert (draft.model, draft.units_override) == (model, str(rig)) and _line(page, "units") == ("", "")
    assert page.in_use.sentence.plain_text().endswith("Units Hz nm pN s, from the file rig units.txt.")
    assert sorted(page.plan_read(True)["units"].split()) == ["Hz", "nm", "pN", "s"]
    assert screen.posterior_panel.settings_entry()["options"]["units_override"] == str(rig)
    assert sorted(settings.settings().allKeys()) == remembered, "a file chosen, or its folder, was remembered"
    folder = config.bounds_folder(model)
    bounds_file = folder / (bounds or sorted(path.name for path in folder.glob("*.txt"))[0])
    cfg = dataclasses.replace(draft, experiment="").make_config(str(bounds_file), hw=config.cpu_device())
    assert (cfg.sources["units"], sorted(cfg.units_dict)) == (str(rig), ["Hz", "nm", "pN", "s"])
    assert inputs_from_cfg(cfg)["units"]["sha256"] == hashlib.sha256(rig.read_bytes()).hexdigest()
    answer_chooser(monkeypatch, str(bench))
    page.choose_units_button.click()
    assert _items(page.units_choice) == ["From the model's units file", "Typed here", "From the file bench units.txt"]
    assert page.units_line.plain_text() == "kHz ms nm pN, from the file bench units.txt"
    assert _line(page, "units") == ("warn", "Changed, not applied. In use: Hz nm pN s, from the file rig units.txt.")


#: Units files the units row cannot take, each by how it is made in a folder of the test's own: its name, and what it
#: holds (None for a folder of that name, "gone" for no file at all), and the opening words of what the row says of it.
_REFUSED = {
    "a folder": ("units folder.txt", None, "The units file units folder.txt cannot be read: "),
    "bytes that are no text": ("units.bin", b"\xff\xfe\x00\x01", "The units file units.bin cannot be read: "),
    "gone since it was chosen": ("gone.txt", "gone", "The units file gone.txt cannot be read: File not found: "),
    "no units in it": ("master copy.txt", b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n",
                       "The file master copy.txt holds no units: a units file lists them under \"# Units\"."),
    "a unit that does not resolve": ("odd units.txt", b"# Units\nnm notaunit ms pN\n",
                                     "Units from the file odd units.txt cannot be used: "),
    "a JSON file typed wrongly": ("odd units.json", b'{"units": ["nm", true]}',
                                  "The units file 'odd units.json' cannot be read at 'units': "),
}


@pytest.mark.parametrize("case", list(_REFUSED))
def test_a_units_file_the_row_cannot_take_changes_nothing_of_the_row_and_says_why_under_it(case, tmp_path,
                                                                                         monkeypatch):
    """A file chosen that cannot be read, or whose units cannot be used, is read at once and taken nowhere: the units
    row stands as it stood, its third choice still the file applied before, and the reason stands under it and among
    the facts as a refusal of the row does; beside the greyed main button, that the units file chosen cannot be used,
    since no start was made. An edit of another row leaves it, and once the page reads again it stops the start no
    longer, its sentence standing as a warning until the row is edited. A start refused on the same row still says it
    was."""
    from core.refusals import Refusal
    from tests._dialogs import answer_chooser
    name, data, said = _REFUSED[case]
    rig = _units_file(tmp_path / "rig", "rig units.txt", b"# Units\nHz nm pN s\n")
    chosen = tmp_path / "chosen" / name
    chosen.parent.mkdir()
    if data is None:
        chosen.mkdir()
    elif data != "gone":
        chosen.write_bytes(data)
    screen, page = _first_step()
    _apply(page)
    page.form.fold.set_open(True)
    answer_chooser(monkeypatch, str(rig))
    page.choose_units_button.click()
    _apply(page)
    _features(page)
    items, choice, line, _own, _nothing, _enabled = before = _units_row(page)
    assert before[3:] == (("", ""), False, True), before
    answer_chooser(monkeypatch, str(chosen))
    page.choose_units_button.click()
    kind, words = _line(page, "units")
    assert (kind, words.startswith(said)) == ("err", True), (kind, words)
    assert _units_row(page)[:3] == (items, choice, line) and screen.session.draft.units_override == str(rig)
    assert not page.foot.main_button.isEnabled()
    assert page.foot.reason.text() == "Cannot start yet: the units file chosen cannot be used."
    facts = [(fact.kind, fact.sentence.plain_text()) for fact in page.foot.facts.rows()]
    assert facts[0] == ("err", f"Error. {words}"), facts
    _pick(page.experiment_choice, "largest")          # what cures it may stand in another row
    assert _line(page, "units") == ("err", words) and not page.foot.main_button.isEnabled()
    page.read_facts()
    got = (_line(page, "units"), page.foot.main_button.isEnabled(), page.foot.reason.text())
    assert got == (("warn", words), True, ""), got
    _pick(page.units_choice, "file")
    assert _line(page, "units") == ("warn", "Changed, not applied. In use: Hz nm pN s, from the file rig units.txt.")
    assert page.foot.main_button.isEnabled()
    page._refusal(Refusal("The units were refused.", field="units"))
    assert page.foot.reason.text() == "Cannot start yet: the last start was refused."


def _refused_units_row(state, tmp_path, monkeypatch):
    """The first step, in a window in sight, applied, its units row put in ``state`` against what the step holds ("typed units", "the model's
    file with typed units held", "another units file"), and a file that holds no units chosen and refused: (screen,
    page, the sentence under the row, the file refused, the units a press of the main button applies)."""
    from tests._dialogs import answer_chooser
    rig = _units_file(tmp_path / "rig", "rig units.txt", b"# Units\nHz nm pN s\n")
    bad = _units_file(tmp_path / "bad", "master copy.txt", b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n")
    _window, screen, page = _shown_first_step(tmp_path)
    _apply(page)
    page.form.fold.set_open(True)
    if state == "typed units":
        _pick(page.units_choice, "typed")
        page.units_text.setText("kHz ms nm pN")
        applied = ("kHz", "ms", "nm", "pN")
    elif state == "the model's file with typed units held":
        _pick(page.units_choice, "typed")
        page.units_text.setText("nm ms pN kHz")
        _apply(page)
        _pick(page.units_choice, "file")
        applied = None
    else:
        answer_chooser(monkeypatch, str(rig))
        page.choose_units_button.click()
        applied = str(rig)
    assert page.nothing_to_apply() is False
    answer_chooser(monkeypatch, str(bad))
    page.choose_units_button.click()
    kind, words = _line(page, "units")
    assert (kind, words) == ("err", "The file master copy.txt holds no units: a units file lists them under "
                                    "\"# Units\"."), (kind, words)
    return screen, page, words, bad, applied


@pytest.mark.parametrize("reading", ["the page's timer", "a reading asked for"])
@pytest.mark.parametrize("state", ["typed units", "the model's file with typed units held", "another units file"])
def test_a_refused_units_files_sentence_stands_over_a_change_not_applied_until_the_row_is_edited(state, reading,
                                                                                               tmp_path, monkeypatch):
    """A units file chosen and refused keeps its sentence under the units row while the row holds a change not applied,
    as it does while the row holds what the step holds: the page reading again (its timer after an edit of another
    row, or a reading asked for) turns it from an error into a warning and says no "Changed, not applied" in its
    place, for it is the one place the sentence is said. The change not applied is still counted, in "In use", on the
    fold and on the rail. The main button applies what the row showed, never the refused file, and the sentence still
    stands; at the next edit of the units row it goes, and "Changed, not applied" takes its place, or nothing when the
    row is back at what the step holds."""
    screen, page, words, bad, applied = _refused_units_row(state, tmp_path, monkeypatch)
    facts = [(fact.kind, fact.sentence.plain_text()) for fact in page.foot.facts.rows()]
    assert facts[0] == ("err", f"Error. {words}") and not page.foot.main_button.isEnabled(), facts
    assert page.foot.reason.text() == "Cannot start yet: the units file chosen cannot be used."
    _features(page, not page.sets_choice.features_box.isChecked())
    if reading == "the page's timer":
        page.read_timer.timeout.emit()
    else:
        page.read_facts()
    assert _line(page, "units") == ("warn", words), _line(page, "units")
    assert page.foot.main_button.isEnabled() and page.foot.reason.text() == ""
    assert not any(words in fact.sentence.plain_text() for fact in page.foot.facts.rows())
    assert page.in_use.pending.sentence.plain_text() == "Attention. 2 choices below are changed and not applied."
    assert "2 changed" in page.form.fold.button.text(), page.form.fold.button.text()
    assert screen.pending() == {"model"}
    page.read_facts()
    assert _line(page, "units") == ("warn", words), "a second reading took the sentence away"
    _apply(page)
    assert str(bad) not in str(screen.session.draft.units_override)
    assert screen.session.draft.units_override == applied
    assert _line(page, "units") == ("warn", words), _line(page, "units")
    held = page.units_choice.currentData()
    _pick(page.units_choice, "file" if held != "file" else "typed")
    page.read_facts()
    said = _line(page, "units")
    assert said[0] == "warn" and said[1].startswith("Changed, not applied. In use: "), said
    _pick(page.units_choice, held)
    page.read_facts()
    assert _line(page, "units") == ("", "")


def test_a_refused_start_gives_way_to_a_change_not_applied_where_a_refused_units_file_does_not(tmp_path, monkeypatch):
    """A start refused for the units gives way when the page reads again: the units row holds a change not applied, so
    the sentence the refusal marked it with is replaced by "Changed, not applied. In use: …", for that sentence was
    never a file's. A units file chosen and refused, with the row in that same state, keeps its own sentence at the
    reading, as a warning, and says no "Changed, not applied" in its place."""
    from core.refusals import Refusal
    from tests._dialogs import answer_chooser
    _screen, page = _first_step()
    _apply(page)
    page.form.fold.set_open(True)
    _pick(page.units_choice, "typed")
    page.units_text.setText("kHz ms nm pN")
    page._refusal(Refusal("The units were refused.", field="units"))
    assert _line(page, "units") == ("err", "The units were refused.")
    page.read_facts()
    said = _line(page, "units")
    assert said[0] == "warn" and said[1].startswith("Changed, not applied. In use: "), said
    bad = _units_file(tmp_path / "bad", "master copy.txt", b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n")
    _pick(page.units_choice, "file")
    _pick(page.units_choice, "typed")
    page.units_text.setText("kHz ms nm pN")
    answer_chooser(monkeypatch, str(bad))
    page.choose_units_button.click()
    kind, words = _line(page, "units")
    assert (kind, words.startswith("The file master copy.txt holds no units")) == ("err", True), (kind, words)
    page.read_facts()
    assert _line(page, "units") == ("warn", words), _line(page, "units")


def test_a_change_of_model_leaves_a_refused_units_files_sentence_until_the_row_is_edited(tmp_path, monkeypatch):
    hopf_listed(monkeypatch, units=True)
    """A model chosen fills the box of typed units from its units file; while the units row is not on "Typed here" that
    box is out of sight and what fills it is no edit of the row, so a refused units file's sentence stays under the row,
    an error until the page reads again and a warning after. While units are typed and still as a file filled them, the
    filling does change the units the row holds: the box holds the new model's units and the sentence goes."""
    from tests._dialogs import answer_chooser
    bad = _units_file(tmp_path / "bad", "master copy.txt", b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n")
    for typed in (False, True):
        _screen, page = _first_step()
        _apply(page)
        page.form.fold.set_open(True)
        if typed:
            _pick(page.units_choice, "typed")
        answer_chooser(monkeypatch, str(bad))
        page.choose_units_button.click()
        words = _line(page, "units")[1]
        assert _line(page, "units")[0] == "err" and words.startswith("The file master copy.txt holds no units")
        before = page.units_text.text()
        _pick(page.model_combo, "HOPF")
        filled = page._units_of("HOPF")[0]
        assert filled != before, "the two models' units files say the same"
        if typed:
            assert page.units_text.text() == filled
            assert _line(page, "units")[1] != words, "the sentence stood over a row whose units had changed"
            continue
        assert _line(page, "units") == ("err", words), _line(page, "units")
        page.read_facts()
        assert _line(page, "units") == ("warn", words), _line(page, "units")
        assert page.units_text.text() == filled and page.units_choice.currentData() == "file"


def test_choose_a_units_file_pressed_again_takes_away_what_it_said_of_the_file_it_refused(tmp_path, monkeypatch):
    """A later press of "Choose a units file…" takes away the sentence its own earlier press left under the units row,
    whether it still stops the start or the page has read since: cancelled, the row stands as it stood before the
    refused file, the main button back; a usable file is taken; a file refused again is said again. A refused start's
    sentence is no press's to take away: cancelled, it stays, and so does the greyed button."""
    from core.refusals import Refusal
    from tests._dialogs import answer_chooser
    rig = _units_file(tmp_path / "rig", "rig units.txt", b"# Units\nHz nm pN s\n")
    bad = _units_file(tmp_path / "bad", "master copy.txt", b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n")
    _screen, page = _first_step()
    _apply(page)
    page.form.fold.set_open(True)
    _features(page)
    before = _units_row(page)
    refused = ("err", "The file master copy.txt holds no units: a units file lists them under \"# Units\".")
    for read_since in (False, True):
        answer_chooser(monkeypatch, str(bad))
        page.choose_units_button.click()
        assert (_line(page, "units"), page.foot.main_button.isEnabled()) == (refused, False), read_since
        if read_since:
            page.read_facts()
            assert _line(page, "units") == ("warn", refused[1]) and page.foot.main_button.isEnabled()
        answer_chooser(monkeypatch, "")
        page.choose_units_button.click()
        assert (_units_row(page), page.foot.reason.text()) == (before, ""), (read_since, _units_row(page))
    answer_chooser(monkeypatch, str(bad))
    page.choose_units_button.click()
    answer_chooser(monkeypatch, str(rig))
    page.choose_units_button.click()
    assert page.units_choice.currentData() == "own" and _line(page, "units")[0] == "warn", _line(page, "units")
    page._refusal(Refusal("The units were refused.", field="units"))
    answer_chooser(monkeypatch, "")
    page.choose_units_button.click()
    assert _line(page, "units") == ("err", "The units were refused.") and not page.foot.main_button.isEnabled()
    assert page.foot.reason.text() == "Cannot start yet: the last start was refused."


def test_a_units_file_refused_while_units_are_typed_outlines_no_box(tmp_path, monkeypatch):
    """While units are typed, a file chosen and refused marks the units row and leaves the box of typed units without
    the outline of an error, for what it holds is not what is refused; a refused start of the row outlines it."""
    from core.refusals import Refusal
    from tests._dialogs import answer_chooser
    bad = _units_file(tmp_path / "bad", "master copy.txt", b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n")
    _screen, page = _first_step()
    _apply(page)
    page.form.fold.set_open(True)
    _pick(page.units_choice, "typed")
    answer_chooser(monkeypatch, str(bad))
    page.choose_units_button.click()
    assert _line(page, "units")[0] == "err" and page.units_text.property("state") == "", (
        _line(page, "units"), page.units_text.property("state"))
    page._refusal(Refusal("The units were refused.", field="units"))
    assert page.units_text.property("state") == "error", "a refused start of the units left their box unoutlined"


def test_a_units_file_holding_no_units_is_said_to_hold_none_when_a_chain_applies_it(tmp_path):
    """A units file the engine's reader finds no units in, applied as a chain applies a record's, is refused on the
    units row in words of its own, as it is when chosen, and nothing is applied."""
    screen, page = _first_step()
    _apply(page)
    draft = screen.session.draft
    empty = _units_file(tmp_path / "rig", "rig units.txt", b"# Units\n")
    assert not page.apply_quietly(TYPED_MODEL, {"units_override": str(empty)})
    assert screen.session.draft is draft, "a units file that holds no units was applied"
    said = ("err", "The file rig units.txt holds no units: a units file lists them under \"# Units\".")
    assert _line(page, "units") == said, _line(page, "units")


def test_a_units_library_error_with_no_words_still_refuses_a_units_file(tmp_path, monkeypatch):
    """An error of the units library that says nothing still refuses a units file, chosen or applied as a chain applies
    a record's, named by what it is."""
    from core import cli
    from tests._dialogs import answer_chooser
    rig = _units_file(tmp_path / "rig", "rig units.txt", b"# Units\nHz nm pN s\n")
    screen, page = _first_step()
    _apply(page)
    page.form.fold.set_open(True)
    draft = screen.session.draft

    def no_words(units):
        raise ValueError()

    monkeypatch.setattr(cli, "units_to_factors", no_words)
    said = ("err", "Units from the file rig units.txt cannot be used: ValueError")
    answer_chooser(monkeypatch, str(rig))
    page.choose_units_button.click()
    assert (page.units_choice.currentData(), _line(page, "units")) == ("file", said), _line(page, "units")
    assert not page.apply_quietly(TYPED_MODEL, {"units_override": str(rig)})
    assert screen.session.draft is draft and _line(page, "units") == said, _line(page, "units")


def test_a_refusal_whose_cure_is_in_another_field_stops_the_press_only_until_the_page_reads_again(tmp_path):
    """A refusal marks its row and stops the press. An edit of another field mends nothing of the row's own, and still
    the button comes back once the page reads again, after the typing has stopped, though the first step reads nothing
    saved; and the press asks the rules once more."""
    from core.refusals import Refusal
    window, screen, page = _shown_first_step(tmp_path)
    page._refusal(Refusal("The experiment is refused.", field="experiment"))
    row = page.form.rows["experiment"]
    assert (row.line.kind, row.line.words) == ("err", "The experiment is refused.")
    assert not page.foot.main_button.isEnabled()
    assert page.foot.reason.text() == "Cannot start yet: the last start was refused."
    _pick(page.units_choice, "typed")
    page.units_text.setText("nm ms pN Hz")
    assert not page.foot.main_button.isEnabled() and row.line.words == "The experiment is refused."
    assert page.read_timer.isActive(), "an edit on a page that reads nothing saved started no reading"
    page.read_timer.timeout.emit()
    page.read_timer.stop()
    assert page.foot.main_button.isEnabled()
    assert (row.line.kind, row.line.words) == ("warn", "The experiment is refused.")
    _apply(page)
    assert screen.session.draft.units_override == ("nm", "ms", "pN", "Hz")


# ── what is remembered ──
def test_the_model_and_the_experiment_come_back_kept_from_last_time_until_touched():
    """What was last applied is put back as a choice, each of the two rows saying it was kept from last time until it is
    touched, and nothing is applied: the step holds nothing. Applying keeps the word on what was not touched. Every
    other row a plan fills says it holds its usual value."""
    _remember(**{"inference_sets/model": TYPED_MODEL, "inference_sets/experiment": "largest"})
    screen, page = _first_step()
    rows = page.form.rows
    assert (page.model_combo.currentText(), page.experiment_choice.currentData()) == (TYPED_MODEL, "largest")
    assert [key for key, row in rows.items() if row.origin.text()] == ["model", "experiment", "sets", "units"]
    assert rows["model"].origin.text() == rows["experiment"].origin.text() == "kept from last time"
    assert {rows[key].origin.text() for key in ("sets", "units")} == {"usual"}
    assert screen.session.draft is None and page.in_use.line_text() == "In use: nothing yet."
    assert page.in_use.sentence.plain_text() == "Choose the model and the experiment, then apply them."
    _apply(page)
    assert rows["model"].origin.text() == rows["experiment"].origin.text() == "kept from last time"
    _pick(page.experiment_choice, "development")
    _pick(page.experiment_choice, "largest")
    assert rows["experiment"].origin.text() == "changed from the usual", "an experiment touched and put back is kept"
    assert rows["model"].origin.text() == "kept from last time"


@pytest.mark.parametrize("model, experiment", [("NOT_A_MODEL", "maybe"), ("", "")], ids=["stale", "blank"])
def test_what_cannot_be_put_back_opens_as_usual_and_is_not_said_to_be_kept(model, experiment):
    _remember(**{"inference_sets/model": model, "inference_sets/experiment": experiment})
    _screen, page = _first_step()
    rows = page.form.rows
    assert (page.model_combo.currentText(), page.experiment_choice.currentData()) == (TYPED_MODEL, "development")
    assert (rows["model"].origin.text(), rows["experiment"].origin.text()) == ("", "usual")


def test_a_remembered_model_taken_from_the_list_is_no_longer_said_to_be_kept(monkeypatch):
    """A model of your own put back from last time and then deleted: the list falls to the first model it lists, which
    nobody kept."""
    from core import config, registry
    from tests._fixtures import models_listed
    trainable = [TYPED_MODEL]
    models_listed(monkeypatch, lambda: tuple(trainable))
    own = config.experiments_folder
    monkeypatch.setattr(config, "experiments_folder",
                        lambda model: own(TYPED_MODEL if model == "UMTESTKEPT" else model))
    registry.register(registry.ModelSpec("UMTESTKEPT", ["a"], is_user_model=True, n_vars=1))
    try:
        trainable.append("UMTESTKEPT")
        _remember(**{"inference_sets/model": "UMTESTKEPT"})
        window = build_window()
        page = window.part("inference").config_panel
        assert page.model_combo.currentText() == "UMTESTKEPT"
        assert page.form.rows["model"].origin.text() == "kept from last time"
    finally:
        registry.unregister("UMTESTKEPT")
        trainable.remove("UMTESTKEPT")
    window._on_user_models_changed()
    assert page.model_combo.currentText() == TYPED_MODEL and page.form.rows["model"].origin.text() == ""


# ── the page ──
def test_applying_starts_no_run_and_its_page_shows_none(monkeypatch):
    """The first step applies at once, on the window's thread: no run is asked for, so no run's page ever takes the
    place of its form."""
    from core.gui.run.controller import RunController, controller
    started = []
    monkeypatch.setattr(RunController, "dispatch", lambda held, *args, **kwargs: started.append(args))
    screen, page = _first_step()
    _apply(page)
    assert started == [] and not controller().is_live() and page.results.currentWidget() is page.figures


def test_the_first_step_reads_nothing_saved_and_says_no_reading():
    """It holds nothing saved to read: no line of when the records were read, no "Check again"."""
    _screen, page = _first_step()
    page.read_facts()
    assert page.reads_the_disk is False and page.foot.reading.isHidden() and page.foot.check_again.isHidden()


def test_a_rebuilt_page_keeps_no_message_box():
    """A rebuilt page asks and tells through the one shared question: neither the step page nor any page built on it,
    nor a check's page, form or result, names the toolkit's message box, or keeps a log pane of its own. The files read
    are every page's built on the step page and every file of a check's beside them."""
    folder = Path(__file__).resolve().parents[1] / "core" / "gui" / "panels" / "inference"
    from tests._fixtures import step_pages
    assert sorted({file for file, _step in step_pages().values()}) == sorted(REBUILT), step_pages()
    assert sorted(path.name for path in folder.glob("check_*.py")) == sorted(CHECK_FILES), "a check's file not read"
    for name in ("step_page.py", *REBUILT, *CHECK_FILES):
        tree = ast.parse((folder / name).read_text(encoding="utf-8"))
        named = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        named |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        named |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
        assert not {"QMessageBox", "log_pane"} & named, name


@contextlib.contextmanager
def _first_step_with_the_ring(tmp_path, monkeypatch):
    """The first step in the whole program, whose ring follows the keyboard as it does for a person, in sight off the
    screen and in front, on the test's own clock: (window, screen, page)."""
    from tests._fixtures import whole_program
    from tests._look_helpers import _settle
    from tests._runs import Clock, at, controller_on
    from tests._window_helpers import in_front, shown_off_screen
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    with whole_program() as (_app, window):
        controller_on(tmp_path, Clock(at(8, 12, 4)))
        shown_off_screen(window, 1300, 820)
        window.go_to("inference", "model")
        _settle()
        screen = window.part("inference")
        with in_front(window):
            yield window, screen, screen.config_panel
        window.hide()


def test_only_a_press_by_the_keyboard_hands_it_on_to_the_next_step(tmp_path, monkeypatch):
    """The main button greys as it applies. Pressed by the keyboard, Enter or Space with the ring on it, the keyboard goes
    on to the way to the next step, ring and all, and not where the toolkit hands it from a greyed button; so it does with
    records held, the question answered, though the question held the keyboard while it stood. The access key presses
    the button without giving it the keyboard, which stays where it was. A press by the mouse gives the button the
    keyboard with no ring, and the page hands it nowhere: the toolkit gives it to the step's row of the rail. A press by
    the mouse on the button while it wears the ring counts as the keyboard's, and hands the keyboard on with no ring."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from core.gui import style
    from tests._look_helpers import _arrive, _settle
    from tests._runs import turn_until
    with _first_step_with_the_ring(tmp_path, monkeypatch) as (window, screen, page):
        button, follower = page.foot.main_button, style.current_follower()

        def ring_on(widget):
            widget.setFocus(Qt.TabFocusReason)
            _arrive(widget, Qt.TabFocusReason)
            assert follower.target() is widget, "the ring is not where the keyboard was brought"

        features = page.sets_choice.features_box

        def one_more_change():
            features.setChecked(not features.isChecked())
            assert button.isEnabled()

        def applied() -> bool:
            """Whether the draft held reads the hand-made features as the form shows them."""
            return (("features", None) in screen.session.draft.sets) == features.isChecked()

        for key in (Qt.Key_Return, Qt.Key_Space):
            ring_on(button)
            QTest.keyClick(button, key)
            _settle()
            assert applied(), key
            assert QApplication.focusWidget() is page.next_button and follower.target() is page.next_button, key
            one_more_change()
        ring_on(page.model_combo)
        QTest.keyClick(page.model_combo, Qt.Key_A, Qt.AltModifier)
        turn_until(QApplication.instance(), applied)
        _settle()
        assert QApplication.focusWidget() is page.model_combo and follower.target() is page.model_combo
        one_more_change()
        ring_on(page.model_combo)
        QTest.mouseClick(button, Qt.LeftButton)
        _settle()
        assert applied()
        assert QApplication.focusWidget() is window.shell.rail.row("model") and follower.target() is None
        one_more_change()
        ring_on(button)
        QTest.mouseClick(button, Qt.LeftButton)
        _settle()
        assert applied()
        assert QApplication.focusWidget() is page.next_button and follower.target() is None
        one_more_change()
        screen.session = SbiSession(draft=screen.session.draft, cfg=object(),
                                    inf_prior=SimpleNamespace(kind="prior", name="retrain_prior"))
        screen.refresh_gates()
        ring_on(button)
        choose(monkeypatch, words="Apply and start a new session", during=button.clearFocus)
        QTest.keyClick(button, Qt.Key_Return)
        _settle()
        assert asked().title == "Start a new session?" and screen.session.inf_prior is None
        assert QApplication.focusWidget() is page.next_button and follower.target() is page.next_button


# ── the second step: a prior comes into use when its run returns ──
def _held_records():
    """A configuration of the typed model, a prior, a posterior and an observation, as stand-ins that say what a page
    reads of each."""
    from core.config import bounds_folder
    cfg = SimpleNamespace(model=TYPED_MODEL, sources={"bounds": str(bounds_folder(TYPED_MODEL) / "master.txt")},
                          params_dict={},
                          rescale_params={}, force_params_dict={}, observation_mode="spontaneous",
                          check_unit_consistency=lambda: [])
    prior = SimpleNamespace(kind="prior", id="p_old", name="old_prior",
                            manifest=SimpleNamespace(
                                created="2026-10-01T22:29:00+00:00",
                                inputs={"bounds": {"path": f"Models/{TYPED_MODEL.lower()}/bounds/master.txt"}},
                                config={"param_keys": ["k", "x_scale"]}))
    posterior = SimpleNamespace(kind="posterior", id="post_old", name="retrain")
    observation = SimpleNamespace(kind="observation", id="obs_old", name="cell_a")
    return cfg, prior, posterior, observation


def _hold_listed(monkeypatch, screen, model: str = TYPED_MODEL) -> None:
    """A draft of ``model`` held, trained for the usual experiment, as a test holds one, with step 1's form showing that
    model: listed for the test beside the typed model and Hopf, reading the typed model's experiments, and chosen, so
    that step 1 reads unchanged against it."""
    hopf_listed(monkeypatch, *(() if model in ("HOPF", TYPED_MODEL) else (model,)))
    first = screen.config_panel
    first.list_models()
    _pick(first.model_combo, model)
    install_draft(screen, sets_draft(model))


def _the_kernels_stand_in(monkeypatch, stand_in) -> None:
    """``stand_in`` as the typed model's prior runs: its build on the model's own kernel (``set_prior.build_set_prior``)
    and the load of a saved prior as the set training takes it (``set_records.load_training_prior``). Right after a
    build, on the build's own thread, that load is the reading back of the prior the build returned, which hands back
    what the stand-in returned, once, so that it comes into use as it was handed back."""
    from core.SBI import set_prior, set_records
    returned, release = {}, stand_in.release

    def released(result=None):
        returned[getattr(result, "id", "")] = result
        release(result)

    def load(store, cfg, ref, **kwargs):
        if ref in returned:
            return returned.pop(ref)
        return stand_in(store, cfg, ref, **kwargs)

    monkeypatch.setattr(stand_in, "release", released)
    monkeypatch.setattr(set_prior, "build_set_prior", stand_in)
    monkeypatch.setattr(set_records, "load_training_prior", load)


@contextlib.contextmanager
def _second_step(tmp_path, monkeypatch, *, held=True):
    """The second step in a whole window in sight, off the screen, on the test's own clock, its store the test's own:
    a draft of the typed model held, trained for the usual experiment, its configurations made for the processor; with
    ``held``, a configuration, a prior, a posterior and an observation held; the master bounds file selected, the build
    shown, a name and a note typed, and the build on the model's own kernel and the load of a saved prior a stand-in run
    (``_the_kernels_stand_in``): (window, screen, page, the stand-in run)."""
    from core import cli, config
    from core.artifacts import ArtifactStore, use_store
    from tests._runs import StandIn
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window, screen, first = _shown_first_step(tmp_path)
        _hold_listed(monkeypatch, screen)
        if held:
            cfg, prior, posterior, observation = _held_records()
            screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior, posterior=posterior,
                                        observation=observation)
            screen.refresh_gates()
        window.go_to("inference", "prior")
        page = screen.prior_panel
        page.show_view("build")
        page.bounds_picker.restore_key("master.txt")
        page.names.name.setText("retrain_2")
        page.names.note.setText("a second try")
        page.read_facts()
        stand_in = StandIn(word="Prior build")
        _the_kernels_stand_in(monkeypatch, stand_in)
        yield window, screen, page, stand_in


def _press_and_end(page, stand_in, end, monkeypatch):
    """Press the build, and end its run as ``end`` names: refused at the stage's entry, failed, stopped, or taken back
    as it starts."""
    from core.gui.run.controller import RunController, controller
    from core.refusals import Refusal
    from tests._runs import turn_until
    app = qt_app()
    if end == "withdrawn":
        def broken(_self):
            raise TypeError("the first drawing failed")
        monkeypatch.setattr(RunController, "_draw", broken)
        with pytest.raises(TypeError):
            page._main_clicked()
        return
    page._main_clicked()
    assert controller().is_live() and stand_in.started.wait(5)
    if end == "refused before the spend":
        stand_in.fail(Refusal("A prior named 'retrain_2' was made meanwhile.", field="name"))
    elif end == "failed":
        stand_in.fail(RuntimeError("the sweep found no stable set"))
    else:
        controller().request_stop()
    turn_until(app, lambda: not controller().is_live(), 10.0)


@pytest.mark.parametrize("end", ["refused before the spend", "failed", "stopped", "withdrawn"])
def test_a_build_that_ends_any_way_but_well_leaves_what_was_held(end, tmp_path, monkeypatch):
    """A build that is refused at the stage's entry, fails, is stopped or is taken back as it starts writes no slot: the
    configuration, the prior, the posterior and the observation held are the very objects they were, the name and the
    note stand as typed, the rail and "In use" say what they said, and the figures of the prior in use stand as they
    stood, whatever the build drew before it ended. The checks are read first, as a launch that put these records in use
    by its runs has read them, since the build's end reads them."""
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        session = screen.session
        held = (session.cfg, session.inf_prior, session.posterior, session.observation)
        screen.read_checks()
        said = (screen.step_states(), page.in_use.line_text(), page.in_use.sentence.plain_text(),
                window.shell.rail.row("prior").accessibleName())
        stack = page.figure_stack
        stack.add_figure("The prior in use", b"")
        if end != "withdrawn":
            stand_in.figure("The build's own")          # drawn as the build starts, before it ends
        _press_and_end(page, stand_in, end, monkeypatch)
        assert [stack.tabText(at) for at in range(stack.count())] == ["The prior in use"], (
            end, [stack.tabText(at) for at in range(stack.count())])
        assert screen.session is session
        assert all(now is then for now, then in zip((session.cfg, session.inf_prior, session.posterior,
                                                     session.observation), held)), end
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_2", "a second try"), end
        assert (screen.step_states(), page.in_use.line_text(), page.in_use.sentence.plain_text(),
                window.shell.rail.row("prior").accessibleName()) == said, end


def test_a_build_that_returns_its_prior_shows_its_own_figures_alone(tmp_path, monkeypatch):
    """The figures of the prior in use stand out of sight on the build's own page while it runs, and go once the build
    has returned its prior: the page then shows the new prior's figures alone."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        stack = page.figure_stack
        stack.add_figure("The prior in use", b"")
        stand_in.figure("The build's own")
        page._main_clicked()
        assert stand_in.started.wait(5)
        turn_until(app, lambda: stack.count() == 2)
        during = [stack.tabText(at) for at in range(stack.count())]
        written = _prior_artifact(default_store(), typed_cfg(), name="retrain_2").id
        stand_in.release(SimpleNamespace(kind="prior", id=written, name="retrain_2",
                                         manifest=default_store().get("prior", written)))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert during == ["The prior in use", "The build's own"], during
        assert [stack.tabText(at) for at in range(stack.count())] == ["The build's own"]


def test_a_prior_comes_into_use_only_when_its_run_returns(tmp_path, monkeypatch):
    """The press holds nothing new. The prior the run returns comes into use with the very configuration the press
    handed the run, while the run is still live: what depended on the prior held goes with it, the states are said once,
    on the window's thread, and a training continued with the session is one made with what it holds; step 5 is told of
    the configuration once, as it comes into use. At the run's end the saved list is read again and moved to the new
    prior, the name and the note are emptied, and the way to Training stands."""
    import threading
    from core.artifacts import default_store
    from core.gui.run import retry
    from tests._fixtures import _prior_artifact, typed_cfg
    from core.gui.run.controller import controller
    from core.gui.run.model import RunSpec
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        session = screen.session
        old_cfg, old_prior = session.cfg, session.inf_prior
        candidate = page._candidate
        assert candidate is not None and candidate is not old_cfg
        heard, threads = [], []
        screen.states_changed.connect(lambda states: (heard.append(states), threads.append(threading.current_thread())))
        page._main_clicked()
        assert stand_in.started.wait(5)
        args, kwargs = stand_in.calls[-1]
        assert args == (candidate,)
        assert session.cfg is old_cfg and session.inf_prior is old_prior
        assert not page.switch_button.isEnabled(), "the way to the other view stood open during the run"
        written = _prior_artifact(default_store(), typed_cfg(), name="retrain_2").id     # what the stage writes
        later = screen.infer_panel
        assert not hasattr(later, "on_config_built"), "step 5 is still handed the configuration"
        later.read_facts()                                    # step 5 read once, before the prior comes back
        made = SimpleNamespace(kind="prior", id=written, name="retrain_2",
                               manifest=SimpleNamespace(
                                   created="2026-10-08T12:04:00+00:00",
                                   inputs={"bounds": {"path": f"Models/{TYPED_MODEL.lower()}/bounds/master.txt"}},
                                   config={"param_keys": ["k"] * 13}))
        taken = []

        def take(cfg, loaded, kept=screen.take_prior):
            said = len(heard)
            kept(cfg, loaded)
            taken.append((controller().is_live(), threading.current_thread(), len(heard) - said))

        monkeypatch.setattr(screen, "take_prior", take)
        stand_in.release(made)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert taken == [(True, threading.main_thread(), 1)], "the prior was taken after its run, or more than once"
        assert later.stale, "step 5, not in sight, is not marked to read the configuration that came into use"
        later.read_facts()
        assert later._held()[0] is candidate and later._held_for[0] is candidate, (
            "step 5 does not read the configuration in use at its next reading")
        assert page.prior_picker.key() == written, "the saved list was not moved to the prior just made"
        assert screen.session is session and session.cfg is candidate and session.inf_prior is made
        assert session.posterior is None and session.observation is None
        assert set(threads) == {threading.main_thread()}
        training = RunSpec("Training", ("inference", "training")).with_call(lambda *a: None,
                                                                            (session.cfg, session.inf_prior), {})
        assert retry.made_in(training, session)
        assert page.in_use.line_text() == "In use: retrain_2"
        assert page.in_use.sentence.plain_text() == "Built on master.txt, 13 parameters. Saved as a record."
        assert (page.names.name.text(), page.names.note.text()) == ("", "")
        assert not page.next_button.isHidden() and page.next_button.text() == "Go to Training"
        assert page.switch_button.isEnabled()


@pytest.mark.parametrize("build", [True, False], ids=["a build", "a load"])
def test_another_prior_asks_before_it_releases_a_posterior(build, tmp_path, monkeypatch):
    """With a posterior held, another prior asks first, "Keep the posterior" preselected: kept, nothing starts; the other
    answer starts the run, and the posterior and the observation held go only when its prior comes back. The question
    names the observation with the posterior, or the posterior alone."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        if not build:
            page.show_view("saved")
            page.prior_picker.combo.addItem("old_prior", "p_old")
            page.prior_picker.combo.addItem("other_prior", "p_two")
            page.prior_picker.restore_key("p_two")
        page.main_pressed()
        question = asked()
        title, other = ("Build a new prior?", "Build and release the posterior") if build else (
            "Load this prior?", "Load and release the posterior")
        once = "is built" if build else "has loaded"
        assert (question.title, question.answers, question.default) == (title, (other, "Keep the posterior"),
                                                                        "Keep the posterior")
        assert question.sentence == (
            f"This session holds the posterior retrain and the observation cell_a. They belong to the prior in use, so "
            f"another prior releases them once it {once}. Each stays in Records and can be loaded again.")
        assert not controller().is_live() and stand_in.calls == []
        screen.session.observation = None
        forget_asked()
        page.main_pressed()
        assert asked().sentence == (f"This session holds the posterior retrain. It belongs to the prior in use, so "
                                    f"another prior releases it once it {once}. It stays in Records and can be loaded "
                                    "again.")
        choose(monkeypatch, words=other)
        page.main_pressed()
        assert controller().is_live() and stand_in.started.wait(5)
        assert screen.session.posterior is not None
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert screen.session.posterior is None


# ── the second step on the new design: the prior screened on the model's own kernel ──
#: What "Before you start" says of the prior of a typed model.
SCREENED = ("info", "Information. The prior is screened by the model's own simulator, each parameter under its own name.")


def _facts(page) -> list:
    """What a step's "Before you start" says, each row's kind and its words."""
    return [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]


@contextlib.contextmanager
def _second_step_of_the_typed_model(tmp_path, monkeypatch, view: str = "build"):
    """The second step in a whole window in sight, off the screen, on the test's own clock and its own store: a draft of
    the typed model held, its configurations made for the processor, the model's own tier-1 file selected and ``view``
    shown: (window, screen, page)."""
    from core import cli, config
    from core.artifacts import ArtifactStore, use_store
    from tests._fixtures import install_draft, sets_draft
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window, screen, _first = _shown_first_step(tmp_path)
        install_draft(screen, sets_draft())
        window.go_to("inference", "prior")
        page = screen.prior_panel
        page.show_view(view)
        page.bounds_picker.restore_key("master_tier1.txt")
        page.read_facts()
        yield window, screen, page


def test_step_two_offers_the_typed_models_own_bounds_files():
    """A draft of the typed model is configured on its own bounds files: step 2's list stands in the model's own folder
    and holds its three files, and the configuration a press would hand the run is the typed model's on the file
    selected, in that file's order. No line under the list speaks of another model's files. A draft of a model not
    listed lists that model's own folder."""
    from core import config
    from tests._fixtures import install_draft, sets_draft, unlisted_draft
    screen, _first = _first_step()
    page = screen.prior_panel
    install_draft(screen, sets_draft())
    own = config.bounds_folder(TYPED_MODEL)
    combo = page.bounds_picker.combo
    assert Path(page.bounds_picker.base_path) == own
    assert [combo.itemData(at) for at in range(combo.count()) if combo.itemData(at)] == [
        "master.txt", "master_spont.txt", "master_tier1.txt"]
    assert not hasattr(page, "twin_line")
    page.show_view("build")
    page.bounds_picker.restore_key("master_tier1.txt")
    page.read_facts()
    cfg = page._candidate
    assert (cfg.model, cfg.sources["bounds"]) == (TYPED_MODEL, str(own / "master_tier1.txt"))
    assert list(cfg.params_dict) == ["k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E"]
    assert page.file_line.plain_text() == (
        "13 parameters: 10 of the model (k, n, beta, f_max, s, lam, temp, tau, tau_c, delta_E) and 3 scales (x_scale, "
        "t_scale, T). It has a forcing section.")
    install_draft(screen, unlisted_draft("HOPF"))
    assert Path(page.bounds_picker.base_path) == config.bounds_folder("HOPF")


#: What the Prior and Training steps say first of a draft of a model that is gone, as a test holds one.
GONE_SAID = ("lock", "Blocked. The model NADROWSKI is no longer in PRISM. Import it again, under Your own models, to go on from "
                     "what is in use, or apply another in step 1, Model and options.")



@pytest.mark.parametrize("step", ["prior", "training"])
def test_a_model_not_listed_builds_loads_and_trains_nothing_and_says_so(step, tmp_path, monkeypatch):
    """A draft of a model that is not among the models listed (one deleted since it was applied), as a test holds one:
    the Prior step in either view, and the Training step in either view, say first that it is gone, and once, as every other
    step does, their button greyed with those words, and a press starts nothing: the prior's build on a kernel, the load of a saved prior or posterior and the training are
    never called, and nothing comes to be held."""
    from core import cli, config
    from core.artifacts import ArtifactStore, use_store
    from core.gui.run.controller import controller
    from core.SBI import set_average, set_prior, set_records
    from tests._runs import StandIn
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    stand_in = StandIn(word="Any")
    for module, name in ((set_prior, "build_set_prior"), (set_records, "load_training_prior"),
                         (set_records, "load_set_posterior"), (set_average, "train_averaged_sets")):
        monkeypatch.setattr(module, name, stand_in)
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window, screen, _first = _shown_first_step(tmp_path)
        install_draft(screen, unlisted_draft())
        window.go_to("inference", step)
        page = screen.prior_panel if step == "prior" else screen.posterior_panel
        session = screen.session
        for view in (("build", "saved") if step == "prior" else ("training", "load")):
            page.show_view(view)
            page.read_facts()
            assert _facts(page)[0] == GONE_SAID, (view, _facts(page))
            assert not any("not among the models listed" in words for _kind, words in _facts(page)), (view, _facts(page))
            assert not page.foot.main_button.isEnabled(), view
            assert page.foot.reason.text().startswith(
                "Cannot start yet: its model is no longer in PRISM"), (view, page.foot.reason.text())
            page.main_pressed()
            assert not controller().is_live() and stand_in.calls == [], view
        assert screen.session is session and session.inf_prior is None and session.posterior is None


def test_build_runs_the_screen_on_the_models_own_kernel_and_the_prior_comes_into_use(tmp_path, monkeypatch):
    """A build of a draft of the typed model runs the prior's build on the model's own kernel
    (``set_prior.build_set_prior``) on the configuration the press built, over the file selected, its settings under the
    build's own keywords and its run a build that writes a prior. The prior it makes comes into use read as the typed
    model's set training takes it, with that configuration, on the run's own thread, never on the window's, as the run
    ends; the bounds file and the prior are remembered as the new
    design's; and "Before you start" says the prior is screened by the model's own simulator, before the build and of
    the prior made."""
    from core import config
    import threading
    from core.artifacts import default_store
    from core.gui import remembered, settings
    from core.gui.run.controller import controller
    from core.SBI import set_prior, set_records
    from tests._fixtures import _prior_artifact
    from tests._runs import StandIn, turn_until
    app = qt_app()
    with _second_step_of_the_typed_model(tmp_path, monkeypatch) as (window, screen, page):
        candidate = page._candidate
        assert candidate is not None and candidate.model == TYPED_MODEL
        assert SCREENED in _facts(page), _facts(page)
        page.names.name.setText("own_prior")
        page.read_facts()
        stand_in = StandIn(word="Prior build")
        monkeypatch.setattr(set_prior, "build_set_prior", stand_in)
        read, kept = [], set_records.load_training_prior
        monkeypatch.setattr(set_records, "load_training_prior", lambda store, cfg, ref: (read.append(
            (cfg, ref, threading.current_thread() is threading.main_thread())), kept(store, cfg, ref))[1])
        page._main_clicked()
        assert controller().is_live() and stand_in.started.wait(5), page.foot.reason.text()
        (cfg,), kwargs = stand_in.calls[-1]
        assert cfg is candidate
        assert cfg.sources["bounds"] == str(config.bounds_folder(TYPED_MODEL) / "master_tier1.txt")
        assert (kwargs["name"], kwargs["if_name_taken"]) == ("own_prior", "unnamed")
        assert {"num_iterations", "global_batch_size", "n_max", "step", "stability_units", "min_cluster_size",
                "min_samples"} >= set(kwargs) - {"name", "note", "if_name_taken", "fig_sink"}, kwargs
        assert not {"sweep_batch", "max_sets", "walk_step"} & set(kwargs), kwargs
        spec = page.run_spec(set_prior.build_set_prior, cfg, name="own_prior")
        assert (spec.word, spec.kinds) == ("Prior build", ("prior",))
        made = _prior_artifact(default_store(), cfg, name="own_prior").id
        stand_in.release(default_store().load_prior(cfg, made))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert read == [(candidate, made, False)], read
        session = screen.session
        assert session.cfg is candidate and session.inf_prior.id == made
        assert session.inf_prior.manifest.config["model"] == TYPED_MODEL
        qs = settings.settings()
        assert (qs.value(remembered.SETS_BOUNDS_KEY), qs.value(remembered.SETS_PRIOR_KEY)) == ("master_tier1.txt", made)
        page.show_view("saved")
        page.read_facts()
        said = _facts(page)
        assert page.prior_picker.key() == made and SCREENED in said, said
        assert not any(kind == "err" for kind, _ in said), said


def test_the_builds_settings_reach_the_kernels_build_under_its_own_keywords(tmp_path, monkeypatch):
    """Each of the seven settings a person types reaches the build on the model's own kernel as the keyword that build
    names it by: the sweep's candidates a round as ``global_batch_size``, the sets that stop the walk as ``n_max``, the
    walk's step as ``step``, the four others under their own keys."""
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from core.SBI import set_prior
    from tests._runs import StandIn, turn_until
    with _second_step_of_the_typed_model(tmp_path, monkeypatch) as (window, screen, page):
        typed = {"num_iterations": 3, "sweep_batch": 64, "max_sets": 150, "walk_step": 0.02, "stability_units": 5.0,
                 "min_cluster_size": 5, "min_samples": 2}
        page.form.fold.set_open(True)
        for key, value in typed.items():
            page.form.rows[key].set_value(value)
        page.names.name.setText("typed_settings")
        page.read_facts()
        stand_in = StandIn(word="Prior build")
        monkeypatch.setattr(set_prior, "build_set_prior", stand_in)
        page._main_clicked()
        assert controller().is_live() and stand_in.started.wait(5), page.foot.reason.text()
        _args, kwargs = stand_in.calls[-1]
        assert {key: kwargs[key] for key in ("num_iterations", "global_batch_size", "n_max", "step", "stability_units",
                                             "min_cluster_size", "min_samples")} == {
            "num_iterations": 3, "global_batch_size": 64, "n_max": 150, "step": 0.02, "stability_units": 5.0,
            "min_cluster_size": 5, "min_samples": 2}, kwargs
        stand_in.fail(Refusal("A prior named 'typed_settings' was made meanwhile.", field="name"))
        turn_until(qt_app(), lambda: not controller().is_live(), 10.0)


@pytest.mark.parametrize("failure", ["refused", "any other error"])
def test_a_built_prior_the_set_training_cannot_take_stays_saved_and_says_why(failure, tmp_path, monkeypatch):
    """A build for the typed model whose prior the set training cannot take as it reads it, refused or failing any other
    way, keeps the prior it made saved and puts nothing in use: under "In use", once the run has ended, the page says
    that the prior was saved but cannot be taken, and why."""
    from core.artifacts import default_store
    from core.gui.panels.inference import prior_tab
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from core.SBI import set_prior, set_records
    from tests._fixtures import _prior_artifact
    from tests._runs import StandIn, turn_until
    app = qt_app()
    assert prior_tab.NOT_TAKEN_TEXT == ("The prior was saved, but a training on sets of recordings of this model cannot "
                                        "take it: {}")
    error = (Refusal("Its box is not the one the training reads.", field="prior") if failure == "refused"
             else RuntimeError("the record's box could not be read"))
    why = ("Its box is not the one the training reads." if failure == "refused"
           else "RuntimeError: the record's box could not be read")
    with _second_step_of_the_typed_model(tmp_path, monkeypatch) as (window, screen, page):
        held = getattr(screen.session, "inf_prior", None)
        page.names.name.setText("own_prior")
        page.read_facts()
        stand_in = StandIn(word="Prior build")
        monkeypatch.setattr(set_prior, "build_set_prior", stand_in)

        def cannot_take(store, cfg, ref):
            raise error

        monkeypatch.setattr(set_records, "load_training_prior", cannot_take)
        page._main_clicked()
        assert controller().is_live() and stand_in.started.wait(5), page.foot.reason.text()
        (cfg,), _kwargs = stand_in.calls[-1]
        made = _prior_artifact(default_store(), cfg, name="own_prior").id
        stand_in.release(default_store().load_prior(cfg, made))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        said = page.in_use.said
        assert not said.isHidden() and said.sentence.plain_text() == (
            f"Attention. {prior_tab.NOT_TAKEN_TEXT.format(why)}"), said.sentence.plain_text()
        assert getattr(screen.session, "inf_prior", None) is held
        assert made in {row.id for row in default_store().list("prior")}


def test_a_saved_prior_of_the_model_loads_and_one_of_an_earlier_prism_or_another_model_does_not(tmp_path,
                                                                                                monkeypatch):
    """A draft of the typed model loads a saved prior made for the model itself on its own kernel, as the model's set
    training takes it, in a load that keeps no file, and it comes into use with the typed model's configuration. A
    prior an earlier PRISM made, unmarked by the kernel's screen, blocks with the one sentence such a record is refused
    in: one of the model itself, and one made for the built-in model whose parameters the typed model shares over that
    model's own box, as the window built one before. One made on its own kernel for any other model blocks, saying
    which."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from core.SBI import set_records
    from tests._fixtures import _master_cfg, _prior_artifact
    from tests._runs import turn_until
    app = qt_app()
    with _second_step_of_the_typed_model(tmp_path, monkeypatch, view="saved") as (window, screen, page):
        candidate, store = page._candidate, default_store()
        own = _prior_artifact(store, candidate, name="own").id
        earlier = _prior_artifact(store, candidate, name="earlier", screen=None).id
        nadrowskis = _prior_artifact(store, _master_cfg(), name="nadrowskis", model="NADROWSKI").id
        shms = _prior_artifact(store, candidate, name="shms", model="SHM").id
        spec = page.run_spec(set_records.load_training_prior, store, candidate, own)
        assert (spec.word, spec.loads_only, spec.keeps_files) == ("Prior load", True, False)
        page.prior_picker.refresh()
        page.prior_picker.restore_key(own)
        page.read_facts()
        assert page.foot.main_button.isEnabled(), _facts(page)
        page._main_clicked()
        assert controller().is_live(), page.foot.reason.text()
        turn_until(app, lambda: not controller().is_live(), 10.0)
        held = screen.session
        assert (held.cfg, held.inf_prior.id, held.inf_prior.manifest.config["model"]) == (candidate, own, TYPED_MODEL)
        for ref, label in ((earlier, "earlier"), (nadrowskis, "nadrowskis")):
            page.prior_picker.restore_key(ref)
            page.read_facts()
            assert ("err", f"Error. The prior '{label}' was made by an earlier PRISM, which this one cannot read.") in (
                _facts(page)), _facts(page)
            assert not page.foot.main_button.isEnabled()
        page.prior_picker.restore_key(shms)
        page.read_facts()
        assert ("err", "Error. This prior was made for the model SHM.") in _facts(page), _facts(page)
        assert not page.foot.main_button.isEnabled()


@contextlib.contextmanager
def _second_step_with_the_ring(tmp_path, monkeypatch):
    """The second step in the whole program, whose ring follows the keyboard as it does for a person, in sight off the
    screen and in front, on the test's own clock and its own store: the first step applied with the typed model, a
    configuration, a prior, a posterior and an observation held, the build shown on the master bounds file, a name
    typed, and the build on the model's own kernel a stand-in run: (window, screen, page, the stand-in run)."""
    from core import cli, config
    from tests._fixtures import whole_program
    from tests._look_helpers import _settle
    from tests._runs import Clock, StandIn, at, controller_on
    from tests._window_helpers import in_front, shown_off_screen
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with whole_program() as (_app, window):
        controller_on(tmp_path, Clock(at(8, 12, 4)))
        shown_off_screen(window, 1300, 820)
        window.go_to("inference", "model")
        _settle()
        screen = window.part("inference")
        _hold_listed(monkeypatch, screen)
        cfg, prior, posterior, observation = _held_records()
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior, posterior=posterior,
                                    observation=observation)
        screen.refresh_gates()
        window.go_to("inference", "prior")
        _settle()
        page = screen.prior_panel
        page.show_view("build")
        page.bounds_picker.restore_key("master.txt")
        page.names.name.setText("retrain_2")
        page.read_facts()
        stand_in = StandIn(word="Prior build")
        _the_kernels_stand_in(monkeypatch, stand_in)
        with in_front(window):
            yield window, screen, page, stand_in
        window.hide()


def test_a_held_enter_on_build_a_new_prior_leaves_its_question_for_a_fresh_press(tmp_path, monkeypatch):
    """With a posterior held and the ring on "Build a new prior (…)", Enter presses it and its question opens where the
    key's repeats land: they answer nothing, and the question stands; Enter let go and pressed again gives the answer it
    preselects, "Keep the posterior", so nothing starts and the posterior stays held. A fresh press on the button asks
    again, so the window's own Enter still presses the button with the ring."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from core.gui.run.controller import controller
    from tests._dialogs import held_enter
    from tests._look_helpers import _arrive
    with _second_step_with_the_ring(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        button, held = page.foot.main_button, screen.session.posterior
        assert button.isEnabled() and button.text().startswith("&Build a new prior"), button.text()
        seen = []
        held_enter(monkeypatch, seen)
        for _ in range(2):
            button.setFocus(Qt.TabFocusReason)
            _arrive(button, Qt.TabFocusReason)
            QTest.keyClick(button, Qt.Key_Return)
        assert [(said.title, said.default) for said in all_asked()] == [
            ("Build a new prior?", "Keep the posterior")] * 2
        assert seen == [(True, False)] * 2, "a held Enter answered the question, or Enter afresh did not"
        assert not controller().is_live() and stand_in.calls == [] and screen.session.posterior is held


@contextlib.contextmanager
def _third_step_with_the_ring(tmp_path, monkeypatch):
    """The third step in the whole program, whose ring follows the keyboard as it does for a person, in sight off the
    screen and in front, on the test's own clock and its own store: step 1 holding a draft of the typed model trained for
    the usual experiment, a real prior made for the model in use with its configuration, a name typed, and the averaged
    training a stand-in run: (window, screen, page, the stand-in run)."""
    from core import cli, config
    from core.SBI import set_average
    from tests._fixtures import whole_program
    from tests._look_helpers import _settle
    from tests._runs import Clock, StandIn, at, controller_on
    from tests._window_helpers import in_front, shown_off_screen
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with whole_program() as (_app, window):
        controller_on(tmp_path, Clock(at(8, 12, 4)))
        shown_off_screen(window, 1300, 820)
        window.go_to("inference", "model")
        _settle()
        screen = window.part("inference")
        cfg, prior = _typed_held(screen)
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior)
        screen.prior_panel.bounds_picker.restore_key("master.txt")
        screen.refresh_gates()
        window.go_to("inference", "training")
        _settle()
        page = screen.posterior_panel
        page.names.name.setText("retrain_2")
        page.read_facts()
        stand_in = StandIn(word="Training")
        monkeypatch.setattr(set_average, "train_averaged_sets", stand_in)
        with in_front(window):
            yield window, screen, page, stand_in
        window.hide()


@pytest.mark.parametrize("which", ["a narrowed posterior", "the stage's refusal"])
def test_each_question_of_the_training_page_waits_for_enter_pressed_afresh(which, tmp_path, monkeypatch):
    """With the ring on the Training page's main button, Enter presses it, and the question it opens, or the refusal the
    stage gives as its run starts, stands where the key's repeats land: they answer nothing; Enter let go and pressed
    again gives the answer it preselects, "Cancel" or "OK", so nothing starts that was not started."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from tests._dialogs import held_enter
    from tests._look_helpers import _arrive
    from tests._runs import turn_until
    with _third_step_with_the_ring(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        if which == "a narrowed posterior":
            _trained, narrowed = _saved_set_posteriors(page)
            _to_the_load_view(page)
            page.post_picker.restore_key(narrowed)
        page.read_facts()
        button = page.foot.main_button
        assert button.isEnabled(), page.foot.reason.text()
        seen = []
        held_enter(monkeypatch, seen)
        button.setFocus(Qt.TabFocusReason)
        _arrive(button, Qt.TabFocusReason)
        QTest.keyClick(button, Qt.Key_Return)
        if which == "the stage's refusal":
            turn_until(qt_app(), lambda: len(stand_in.calls) == 1, 10.0)
            stand_in.fail(Refusal("A posterior named 'retrain_2' was made meanwhile.", field="name"))
            turn_until(qt_app(), lambda: not controller().is_live() and seen, 10.0)
        titles = {"a narrowed posterior": "Load a posterior from a narrowing round?",
                  "the stage's refusal": "Check your inputs"}
        assert [said.title for said in all_asked()] == [titles[which]]
        assert seen == [(True, False)], "a held Enter answered the question, or Enter afresh did not"
        assert len(stand_in.calls) == (1 if which == "the stage's refusal" else 0)
        assert not controller().is_live()


def test_a_prior_held_with_no_posterior_is_replaced_without_a_question(tmp_path, monkeypatch):
    """No posterior, no question: an observation held alone is let go by the new prior, unasked."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        screen.session.posterior = None
        forget_asked()
        page.main_pressed()
        assert all_asked() == [] and stand_in.started.wait(5)
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert screen.session.observation is None and screen.session.inf_prior.id == "p_new"


def test_the_bounds_file_changed_reads_changed_not_applied(tmp_path, monkeypatch):
    """With a prior held, another bounds file selected reads "Changed, not applied" under its list, naming the file in
    use, and the rail says so; the limits typed by hand chosen say it under their tick, in the fold, which counts it;
    limits typed by hand in use are said as such; put back, all of it goes. Saved, the prior chosen is the other row
    that picks what the step holds."""
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        assert _line(page, "bounds") == ("", "")
        page.typed_tick.setChecked(True)
        assert _line(page, "bounds") == ("", "")
        assert _line(page, "bounds_typed") == ("warn", "Changed, not applied. In use: master.txt.")
        assert page.form.fold.button.text() == "Rarely changed (8 settings, 1 not usual, 1 changed)"
        page.typed_tick.setChecked(False)
        assert _line(page, "bounds_typed") == ("", "") and screen.pending() == frozenset()
        page.bounds_picker.restore_key("master_tier1.txt")
        assert _line(page, "bounds") == ("warn", "Changed, not applied. In use: master.txt.")
        assert screen.pending() == {"prior"} and screen.step_states()[1].rail_words == "Changed, not applied"
        page.bounds_picker.restore_key("master.txt")
        assert _line(page, "bounds") == ("", "") and screen.pending() == frozenset()
        screen.session.cfg.sources = {}
        screen.session.cfg.params_dict = {"k": (None, (0.01, 5.0))}
        page.redraw()
        assert _line(page, "bounds") == ("warn", "Changed, not applied. In use: limits typed by hand.")
        page.show_view("saved")
        page.prior_picker.combo.addItem("old_prior", "p_old")
        page.prior_picker.restore_key("p_old")
        from core.config import bounds_folder
        screen.session.cfg.sources = {"bounds": str(bounds_folder(TYPED_MODEL) / "master.txt")}
        page.redraw()
        assert _line(page, "prior") == ("", "") and page.nothing_to_apply() is True
        page.prior_picker.combo.addItem("other_prior", "p_two")
        page.prior_picker.restore_key("p_two")
        assert _line(page, "prior") == ("warn", "Changed, not applied. In use: old_prior.")


def test_a_load_that_fails_says_so_in_the_shared_question(tmp_path, monkeypatch):
    """A load is never handed the run's page, so its failure is told in the shared question, the error's type and its
    trace behind its button, and stands after it as the page's own line; nothing held changes. A refusal at the load is
    told as every refusal is."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Load and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        held = screen.session.inf_prior
        two = _prior_artifact(default_store(), typed_cfg(), name="other_prior").id
        page.show_view("saved")
        page.prior_picker.refresh()
        page.prior_picker.restore_key(two)
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.started.clear()
        forget_asked()
        stand_in.fail(OSError("prior.pt cannot be read"))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle_events()
        error = asked()
        assert (error.kind, error.title, error.marker, error.answers) == ("error", "Error", "err", ("OK",))
        assert error.sentence == "prior.pt cannot be read"
        assert error.detail.startswith("OSError: prior.pt cannot be read") and "Traceback" in error.detail
        said = page.in_use.said
        assert not said.isHidden() and said.sentence.plain_text() == "Attention. prior.pt cannot be read"
        assert screen.session.inf_prior is held and page.results.currentWidget() is page.figures
        forget_asked()
        page.main_pressed()
        assert stand_in.started.wait(5)
        assert said.isHidden(), "the page's own line stood through its next run"
        stand_in.fail(Refusal("Prior 'other_prior' does not match this configuration.", field="prior"))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle_events()
        assert [box.kind for box in all_asked()][-1] == "refusal"
        assert _line(page, "prior") == ("err", "Prior 'other_prior' does not match this configuration.")


def test_a_prior_saved_under_another_name_says_so(tmp_path, monkeypatch):
    """A record that comes back under another name than the one typed, taken while the run was going, says so under
    "In use"; the name and the note are emptied all the same, for the record was made."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        said = page.in_use.said
        assert not said.isHidden() and said.sentence.plain_text() == (
            "Attention. It was saved without its name: 'retrain_2' was taken while the run was going.")
        assert (page.names.name.text(), page.names.note.text()) == ("", "")


def test_the_stop_and_end_of_a_prior_build_say_what_is_true_of_the_page(tmp_path, monkeypatch):
    """The words a prior build's run says of its stop and its end hold on the page that starts it: its stop asks first and
    says nothing of the prior is kept, and the prior in use stays in use; a build stopped keeps its page until "Back to
    the form", and the form then holds the name and the note as typed; one finished gives the column back with "How the
    run went" over the new prior's figure, its alone."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        held = screen.session.inf_prior
        page.main_pressed()
        assert stand_in.started.wait(5)
        assert page.results.currentWidget() is page.run_view
        choose(monkeypatch, words="Stop the build")
        forget_asked()
        page.run_view.stop_button.click()
        question = asked()
        assert (question.title, question.answers, question.default) == (
            "Stop the prior build?", ("Stop the build", "Keep building"), "Keep building")
        assert question.sentence.endswith("Nothing of the prior is kept; it is built again from the start next time.")
        choose(monkeypatch, words="Build and release the posterior")
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert page.results.currentWidget() is page.run_view and screen.session.inf_prior is held
        page.run_view.back.emit()
        assert page.results.currentWidget() is page.figures
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_2", "a second try")
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.figure("Prior")
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle_events()
        assert page.results.currentWidget() is page.figures and page.run_view.how_link.isVisibleTo(page.figures)
        assert [page.figure_stack.tabText(i) for i in range(page.figure_stack.count())] == ["Prior"]
        assert page.in_use.line_text() == "In use: retrain_2"


def _settle_events():
    from tests._look_helpers import _settle
    _settle()


def test_a_load_by_the_keyboard_hands_it_on_to_training_and_one_by_the_mouse_does_not(tmp_path, monkeypatch):
    """A load greys the main button while it runs, and no run's page takes the keyboard. Pressed by the keyboard, Enter
    with the ring on it, the keyboard goes on to the way to Training once the prior has come back, ring and all, and not
    where the toolkit put it from the greyed button; a load that fails gives it back to the main button once its question
    is answered. Pressed by the mouse, the page hands it nowhere: the toolkit gives it to the step's row of the rail."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from core import cli, config
    from core.artifacts import ArtifactStore
    from core.gui import style
    from core.gui.run.controller import controller
    from core.SBI import set_records
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._look_helpers import _arrive, _settle
    from tests._runs import StandIn, turn_until
    stand_in = StandIn(word="Prior load")
    monkeypatch.setattr(set_records, "load_training_prior", stand_in)
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with _first_step_with_the_ring(tmp_path, monkeypatch) as (window, screen, first):
        _hold_listed(monkeypatch, screen)
        window.go_to("inference", "prior")
        _settle()
        page = screen.prior_panel
        store, cfg = ArtifactStore(tmp_path / "Artifacts"), typed_cfg()
        one, two = (_prior_artifact(store, cfg, name=name).id for name in ("a_prior", "b_prior"))
        page.show_view("saved")
        page.prior_picker.refresh()
        page.bounds_picker.restore_key("master.txt")
        page.prior_picker.restore_key(one)
        page.read_facts()
        said = page.prior_line.plain_text()
        assert said.startswith("Made ") and said.endswith(
            f", for {chain.model_label(TYPED_MODEL)}: 13 parameters, built on master.txt."), said
        assert [row.sentence.plain_text() for row in page.foot.facts.rows()] == [
            "Fine. Built on master.txt, the bounds file selected.", SCREENED[1],
            NO_PLAN]
        page.bounds_picker.restore_key("master_tier1.txt")
        page.read_facts()
        assert page.foot.facts.rows()[0].sentence.plain_text() == (
            "Attention. Built on master.txt; the bounds file selected is master_tier1.txt. PRISM's own check compares "
            "only the model's parameters and their limits, which these two files share, so the load goes through.")
        page.bounds_picker.restore_key("master.txt")
        app, button, follower = QApplication.instance(), page.foot.main_button, style.current_follower()

        def loaded_by(key, prior, how, ends=lambda: stand_in.release(SimpleNamespace(kind="prior", id="", name="",
                                                                                      manifest=None))):
            page.prior_picker.restore_key(prior)
            page.read_facts()
            _settle()
            assert button.isEnabled(), page.foot.reason.text()
            if how == "keyboard":
                button.setFocus(Qt.TabFocusReason)
                _arrive(button, Qt.TabFocusReason)
                assert follower.target() is button
                QTest.keyClick(button, Qt.Key_Return)
            else:
                page.bounds_picker.combo.setFocus(Qt.TabFocusReason)
                _arrive(page.bounds_picker.combo, Qt.TabFocusReason)
                QTest.mouseClick(button, Qt.LeftButton)
            assert stand_in.started.wait(5)
            stand_in.started.clear()
            ends()
            turn_until(app, lambda: not controller().is_live(), 10.0)
            _settle()

        loaded_by("keyboard", one, "keyboard", lambda: stand_in.release(SimpleNamespace(kind="prior", id=one,
                                                                                        name="a_prior", manifest=None)))
        assert QApplication.focusWidget() is page.next_button and follower.target() is page.next_button
        loaded_by("keyboard", two, "keyboard", lambda: stand_in.fail(OSError("prior.pt cannot be read")))
        assert asked().title == "Error" and screen.session.inf_prior.id == one
        assert QApplication.focusWidget() is button, QApplication.focusWidget()
        loaded_by("mouse", two, "mouse", lambda: stand_in.release(SimpleNamespace(kind="prior", id=two,
                                                                                  name="b_prior", manifest=None)))
        assert QApplication.focusWidget() is window.shell.rail.row("prior") and follower.target() is None


def test_a_press_that_starts_nothing_hands_no_keyboard_to_a_later_load(tmp_path, monkeypatch):
    """A press by the keyboard is remembered while the run it started lives, and no longer. Answered "Keep the
    posterior", it started none; a load the chain starts later, with no key pressed, then hands the keyboard to no
    step."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from core import cli, config
    from core.artifacts import ArtifactStore
    from core.gui import style
    from core.gui.run.controller import controller
    from core.SBI import set_records
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._look_helpers import _arrive, _settle
    from tests._runs import StandIn, turn_until
    stand_in = StandIn(word="Prior load")
    monkeypatch.setattr(set_records, "load_training_prior", stand_in)
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with _first_step_with_the_ring(tmp_path, monkeypatch) as (window, screen, first):
        _hold_listed(monkeypatch, screen)
        window.go_to("inference", "prior")
        _settle()
        page = screen.prior_panel
        store, cfg = ArtifactStore(tmp_path / "Artifacts"), typed_cfg()
        one, two = (_prior_artifact(store, cfg, name=name).id for name in ("a_prior", "b_prior"))
        held = SimpleNamespace(kind="posterior", id="post_old", name="retrain")
        screen.session.posterior = held
        page.show_view("saved")
        page.prior_picker.refresh()
        page.bounds_picker.restore_key("master.txt")
        page.prior_picker.restore_key(one)
        page.read_facts()
        _settle()
        app, button, follower = QApplication.instance(), page.foot.main_button, style.current_follower()
        button.setFocus(Qt.TabFocusReason)
        _arrive(button, Qt.TabFocusReason)
        assert follower.target() is button
        choose(monkeypatch, words="Keep the posterior")
        forget_asked()
        QTest.keyClick(button, Qt.Key_Return)
        _settle()
        assert asked().title == "Load this prior?" and not controller().is_live() and stand_in.calls == []
        assert page._by_keyboard is False, "a press that started no run is still taken for a press by the keyboard"
        assert page.load_record(two) is True
        assert stand_in.started.wait(5)
        stand_in.release(SimpleNamespace(kind="prior", id=two, name="b_prior", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle()
        assert screen.session.inf_prior.id == two
        assert QApplication.focusWidget() is not page.next_button and follower.target() is not page.next_button


@pytest.mark.parametrize("load", ["returns its record", "fails"])
def test_after_a_load_how_the_run_went_opens_no_run_of_another_record(load, tmp_path, monkeypatch):
    """A build that finished leaves "How the run went" over its figure. A load of another prior, which draws nothing,
    that returns it closes the build's figure and the link with it: no run's page holds a figure of another record. A
    load that fails leaves the build's figure, the link, and the build's page holding that figure."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        stack, link = page.figure_stack, page.run_view.how_link
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.started.clear()
        stand_in.figure("Prior")
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle_events()
        assert [stack.tabText(i) for i in range(stack.count())] == ["Prior"] and link.isVisibleTo(page.figures)
        two = _prior_artifact(default_store(), typed_cfg(), name="other_prior").id
        page.show_view("saved")
        page.prior_picker.refresh()
        page.prior_picker.restore_key(two)
        page.read_facts()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.main_pressed()
        assert stand_in.started.wait(5)
        if load == "returns its record":
            stand_in.release(SimpleNamespace(kind="prior", id=two, name="other_prior", manifest=None))
        else:
            stand_in.fail(OSError("prior.pt cannot be read"))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle_events()
        shown = [stack.tabText(i) for i in range(stack.count())]
        if load == "returns its record":
            assert "Prior" not in shown and not link.isVisibleTo(page.figures), shown
            return
        assert shown == ["Prior"] and link.isVisibleTo(page.figures), shown
        link.click()
        assert page.results.currentWidget() is page.run_view
        assert [stack.tabText(i) for i in range(stack.count()) if stack.isTabVisible(i)] == ["Prior"]


def test_before_you_start_reads_the_history_and_the_settings_in_the_build_view(tmp_path, monkeypatch):
    """"Before you start" as the build view reads it, word for word: that the prior is screened by the model's own
    simulator; what the build costs, from the settings typed and the candidate's step; and how long the last build on
    this computer took, from the run history, said on the button too."""
    from datetime import datetime, timedelta, timezone
    from core.gui.run.controller import controller
    from tests._fixtures import write_history
    with _second_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        started = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
        write_history(controller().folder(), id="20261008T120000-prior-build", word="Prior build", name="retrain_1",
                      outcome="finished", started=started, ended=started + timedelta(seconds=92),
                      settings={"model": TYPED_MODEL})
        rows = page.form.rows
        rows["num_iterations"].widget.setText("3")
        rows["sweep_batch"].widget.ticked_box.setChecked(False)
        rows["sweep_batch"].widget.field.setText("64")
        rows["max_sets"].widget.setText("100")
        rows["stability_units"].widget.setText("2")
        page.read_facts()
        said = [row.sentence.plain_text() for row in page.foot.facts.rows()]
        assert said == [
            SCREENED[1],
            "Information. Tests 192 candidates (3 rounds of 64), each integrated over 80 steps, then walks outward "
            "until 100 stable sets are collected.",
            "Information. About a minute and a half: the last build on this computer took 1 min 32 s.",
            "Information. No plan. 4 settings differ from the usual: Sweep rounds 3 (usual 50); Candidates per round "
            "64 (usual automatic); Stable sets to collect 100 (usual 175,000); Stability test length 2 (usual "
            "1000)."], said
        assert page.foot.main_button.text() == "&Build a new prior (about a minute and a half)"


def test_before_you_start_reads_the_record_in_the_saved_view(tmp_path, monkeypatch):
    """"Before you start" as the saved view reads it, word for word: a saved prior built on the bounds file selected as
    it was before that file was edited, its box no longer the file's, said as a load PRISM will refuse; and that the
    prior is screened by the model's own simulator."""
    import json
    from core.artifacts import default_store
    from tests._fixtures import _prior_artifact, typed_cfg
    with _second_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        store, cfg = default_store(), typed_cfg()
        lows = [bounds[0] for _value, bounds in cfg.params_dict.values()]
        lows[0] = lows[0] * 2
        made = _prior_artifact(store, cfg, name="older_box", lows=lows).id
        manifest = next(store.kind_dir("prior").glob(f"*__{made}")) / "manifest.json"
        written = json.loads(manifest.read_text(encoding="utf-8"))
        written["inputs"]["bounds"]["sha256"] = "0" * 64           # the file it was built on, edited since
        manifest.write_text(json.dumps(written, indent=1), encoding="utf-8")
        page.show_view("saved")
        page.read_facts()
        page.prior_picker.restore_key(made)
        page.read_facts()
        said = [row.sentence.plain_text() for row in page.foot.facts.rows()]
        assert said == [
            "Attention. Built on master.txt as it was then; the file has been edited since. Its parameters or their "
            "limits have changed with it, so PRISM will refuse the load.",
            SCREENED[1], NO_PLAN], said


@pytest.mark.parametrize("way", ["Back to the form", "the past view's way back"])
def test_after_a_load_how_the_run_went_stays_away_until_a_build_ends(way, tmp_path, monkeypatch):
    """A load that returns its record withdraws "How the run went" whatever stands in the column as it starts. A load by
    code while the build's page is open leaves that page up, without the build's figure; its way back, "Back to the
    form" or the past view's, gives the figures again, none, for a load draws nothing, and no link. The next build that
    ends brings the link back, and "Back to the form" after it keeps it."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        stack, link = page.figure_stack, page.run_view.how_link

        def ran(figure, made):
            assert stand_in.started.wait(5)
            stand_in.started.clear()
            if figure:
                stand_in.figure(figure)
            stand_in.release(made)
            turn_until(app, lambda: not controller().is_live(), 10.0)
            _settle_events()

        page.main_pressed()
        ran("Prior", SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        assert link.isVisibleTo(page.figures)
        link.click()
        assert page.results.currentWidget() is page.run_view
        two = _prior_artifact(default_store(), typed_cfg(), name="other_prior").id
        assert page.load_record(two) is True
        ran(None, SimpleNamespace(kind="prior", id=two, name="other_prior", manifest=None))
        assert page.results.currentWidget() is page.run_view, "the load took the column"
        if way == "Back to the form":
            page.run_view.back_button.click()
        else:
            page.show_past_view()
            page.past_view.back.emit()
        _settle_events()
        assert page.results.currentWidget() is page.figures
        assert [stack.tabText(i) for i in range(stack.count())] == []
        assert not link.isVisibleTo(page.figures), f"the link came back by {way}"
        page.show_view("build")
        page.names.name.setText("retrain_3")
        page.read_facts()
        page.main_pressed()
        ran("Prior", SimpleNamespace(kind="prior", id="p_third", name="retrain_3", manifest=None))
        assert link.isVisibleTo(page.figures), "the next build's end did not bring the link back"
        link.click()
        page.run_view.back_button.click()
        _settle_events()
        assert link.isVisibleTo(page.figures), "the link went at the next build's own way back"


def test_a_store_change_during_a_build_reads_nothing_until_it_ends(tmp_path, monkeypatch):
    """Records may change the store while a build is live: the saved list is read again, which a run does not forbid,
    and nothing else is, neither the record's facts nor the sets nor the history, until the build has ended; it then
    reads once. A store change with no run live reads the page in sight at once."""
    from core.gui.run.controller import controller
    from tests._fixtures import readings_of_a_run
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        readings = []
        monkeypatch.setattr(page, "read_disk", lambda kept=page.read_disk: (readings.append(1), kept())[1])
        page.main_pressed()
        assert stand_in.started.wait(5)
        listed = []
        monkeypatch.setattr(page.prior_picker, "refresh",
                            lambda kept=page.prior_picker.refresh: (listed.append(1), kept())[1])
        calls = readings_of_a_run(monkeypatch)
        window._store_changed()
        assert listed == [1] and readings == [] and calls == [], (listed, readings, calls)
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert readings == [1]
        window._store_changed()
        assert readings == [1, 1], "a store change with no run live did not read the page in sight"


def test_a_load_by_code_reads_first_and_asks_nothing(tmp_path, monkeypatch):
    """A caller that asked its own question loads a saved prior through the page as its button does, the lists and the
    facts read first and no question asked: True when the load started; False, with nothing started, when the facts
    block it, as for a prior made for another model and for one that cannot be read, each selected and said. A prior
    saved by another program since the page last read its lists is found. A load leaves the name and the note as typed
    for a build, and says nothing of a name."""
    from core.artifacts import ArtifactStore, default_store
    from core.artifacts.store import StoreError
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        store = default_store()
        other_model = _prior_artifact(store, typed_cfg(), name="of_hopf", model="HOPF", screen="kernel").id
        unreadable = _prior_artifact(store, typed_cfg(), name="unreadable").id
        kept_get = ArtifactStore.get

        def get(held, kind, ref, *args, **kwargs):
            """What the store raises for a record gone or damaged since it was listed."""
            if ref == unreadable:
                raise StoreError(f"no complete prior artifact named or id'd {ref!r}")
            return kept_get(held, kind, ref, *args, **kwargs)

        monkeypatch.setattr(ArtifactStore, "get", get)
        blocks = ((other_model, "Error. This prior was made for the model HOPF."),
                  (unreadable, f"Error. The prior cannot be read: StoreError: no complete prior artifact named or id'd "
                               f"'{unreadable}'"))
        for ref, said in blocks:
            assert page.load_record(ref) is False and stand_in.calls == [], ref
            assert page.prior_picker.key() == ref, "the load was refused before the facts were read"
            facts = [row.sentence.plain_text() for row in page.foot.facts.rows()]
            assert facts[0] == said and not page.foot.main_button.isEnabled(), facts
        two = _prior_artifact(store, typed_cfg(), name="other").id          # saved since the page last read its lists
        forget_asked()
        assert page.load_record(two) is True and all_asked() == []
        assert stand_in.started.wait(5) and stand_in.calls[-1][0][2:] == (two,)
        stand_in.release(SimpleNamespace(kind="prior", id=two, name="other", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert screen.session.inf_prior.id == two and page.view == "saved"
        assert page.in_use.said.isHidden(), page.in_use.said.sentence.plain_text()
        page.show_view("build")
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_2", "a second try")


def test_a_load_by_code_while_a_run_is_live_lists_nothing_and_starts_nothing(tmp_path, monkeypatch):
    """A load by code asked for while a build is live reads neither list, for nothing is read while a run is live, and
    starts nothing; the build goes on as it was."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        saved = _prior_artifact(default_store(), typed_cfg(), name="saved_before").id
        page.main_pressed()
        assert stand_in.started.wait(5)
        listed = []
        for name, picker in (("bounds", page.bounds_picker), ("prior", page.prior_picker)):
            monkeypatch.setattr(picker, "refresh",
                                lambda kept=picker.refresh, name=name: (listed.append(name), kept())[1])
        assert page.load_record(saved) is False
        assert listed == [] and len(stand_in.calls) == 1 and controller().is_live(), listed
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)


def test_the_two_lists_are_read_again_at_check_again_and_at_the_show_and_not_as_one_types(tmp_path, monkeypatch):
    """A bounds file put into the model's folder, and a prior written into the store by another program, which tells the
    window nothing, come into the two lists as the page comes into sight again, and at "Check again"; the reading after
    an edit reads neither list. Each list keeps its selection, and what the page says follows the lists: the first
    prior saved ends "No prior is saved yet" as the page is shown again."""
    import shutil
    from core.artifacts import default_store
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._look_helpers import _settle
    with _second_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        folder = tmp_path / "bounds"
        folder.mkdir()
        shutil.copyfile(page.bounds_picker.selected_path(), folder / "master.txt")
        page.bounds_picker.repoint(folder, "master.txt")
        page.show_view("saved")
        page.read_facts()
        files, priors = page.bounds_picker.combo, page.prior_picker.combo

        def listed(combo):
            return [combo.itemData(at) for at in range(combo.count())]

        def said():
            return [row.sentence.plain_text() for row in page.foot.facts.rows()]

        none_saved = "Error. No prior is saved yet: build one with 'Build a new prior instead…'."
        assert none_saved in said(), said()
        shutil.copyfile(folder / "master.txt", folder / "added.txt")
        first = _prior_artifact(default_store(), typed_cfg(), name="from_the_command_line").id
        page.read_timer.timeout.emit()                   # the reading after an edit
        assert "added.txt" not in listed(files) and first not in listed(priors), "the edit's reading read a list"
        window.go_to("home")
        _settle()
        window.go_to("inference", "prior")
        _settle()
        assert "added.txt" in listed(files) and first in listed(priors), (listed(files), listed(priors))
        assert none_saved not in said() and "Error. Choose a saved prior." in said(), said()
        assert page.bounds_picker.key() == "master.txt" and page.prior_picker.key() == ""
        shutil.copyfile(folder / "master.txt", folder / "another.txt")
        later = _prior_artifact(default_store(), typed_cfg(), name="written_later").id
        page.foot.check_again.click()
        assert "another.txt" in listed(files) and later in listed(priors), (listed(files), listed(priors))
        assert page.bounds_picker.key() == "master.txt" and page.prior_picker.key() == ""


def test_the_page_shown_again_during_a_run_reads_neither_list_until_it_ends(tmp_path, monkeypatch):
    """While a run is live the page lists nothing as it comes into sight again: left for Home and come back to during a
    build, it reads neither list; the build's end reads both."""
    from core.gui.run.controller import controller
    from tests._look_helpers import _settle
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        page.main_pressed()
        assert stand_in.started.wait(5)
        listed = []
        for name, picker in (("bounds", page.bounds_picker), ("prior", page.prior_picker)):
            monkeypatch.setattr(picker, "refresh",
                                lambda kept=picker.refresh, name=name: (listed.append(name), kept())[1])
        window.go_to("home")
        _settle()
        window.go_to("inference", "prior")
        _settle()
        assert listed == [] and page.isVisible(), listed
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle()
        assert {"bounds", "prior"} <= set(listed), listed


def test_the_bounds_file_remembered_comes_back_with_the_model_it_came_into_use_with(tmp_path, monkeypatch):
    """The bounds file a draft of the typed model came into use on is held in this session with the model it came into
    use with. Another model applied after it changes nothing of it: that model says nothing of the file, and the model
    the file came into use with gives it back. What is written is the model applied last, the file that came into use
    and the prior last in use, never under the keys an older build's Prior step wrote; so at the next launch the file
    waits for the model applied last, and the draft of the typed model does not have it back."""
    from core.gui import settings as st
    from core.gui.remembered import SETS_BOUNDS_KEY, SETS_MODEL_KEY, SETS_PRIOR_KEY
    from core.gui.run.controller import controller
    from tests._look_helpers import _settle
    from tests._runs import turn_until
    hopf_listed(monkeypatch)
    app = qt_app()
    with _second_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        first = screen.config_panel
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.started.clear()
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        window.go_to("inference", "model")
        _settle()
        assert first.apply_quietly("HOPF", {})
        assert page.bounds_picker.key() == "" and page.gone_line.isHidden()
        _hold_listed(monkeypatch, screen)
        assert page.bounds_picker.key() == "master.txt", "the file a build came into use on was not given back"
        assert first.apply_quietly("HOPF", {})
        qs = st.settings()
        qs.sync()
        written = [qs.value(key) for key in (SETS_MODEL_KEY, SETS_BOUNDS_KEY, SETS_PRIOR_KEY)]
        assert written == ["HOPF", "master.txt", "p_new"], written
        assert [qs.value(key) for key in ("inference_prior/bounds", "inference_prior/bounds_model",
                                          "inference_prior/prior")] == [None] * 3, "an older build's keys were written"
    again = build_inference()
    later = again.prior_panel
    _hold_listed(monkeypatch, again)
    assert later.bounds_picker.key() == "" and later.gone_line.isHidden()
    assert later.form.rows["bounds"].origin.text() == ""


def test_the_configuration_in_use_says_its_units_and_its_force_scale(tmp_path, monkeypatch):
    """While a configuration is in use, what its units declare against the pipeline's own, and a scale of the force no
    drive can move, are said in "Before you start" as "Attention.", blocking nothing; the scale of the force only while
    the experiment step 1 holds draws no drive, and said of what the configuration was built on: the file the list selects,
    else the file in use by its path, or the limits typed by hand, which no file holds."""
    from core.experiments import default_experiment
    from core.gui.session import ConfigDraft
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        cfg = screen.session.cfg
        cfg.check_unit_consistency = lambda: ["Units file declares frequency in 'Hz' but time in 'ms'."]
        cfg.rescale_params = {"f_scale": (None, (0.1, 10.0))}
        page.read_facts()
        page.redraw()
        said = [row.sentence.plain_text() for row in page.foot.facts.rows() if row.kind == "warn"]
        assert not any("f_scale" in line for line in said), said
        monkeypatch.setattr(ConfigDraft, "read_experiment", lambda draft: default_experiment(TYPED_MODEL, "x"))
        page.read_facts()
        page.redraw()
        said = [row.sentence.plain_text() for row in page.foot.facts.rows() if row.kind == "warn"]
        why = ("reads spontaneous recordings only, where no drive acts: f_scale cannot change what is observed, so its "
               "estimate will be the prior's. Choose a bounds file that does not list it, or an experiment that draws "
               "drives.")
        assert said[:2] == [
            "Attention. Units file declares frequency in 'Hz' but time in 'ms'.",
            "Attention. This bounds file lists f_scale, but a posterior trained on it " + why]
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.bounds_picker.restore_key("master_tier1.txt")
        page.redraw()
        said = [row.sentence.plain_text() for row in page.foot.facts.rows() if row.kind == "warn"]
        assert said[1] == ("Attention. The bounds file in use, master.txt, lists f_scale, but a posterior trained on "
                           "it " + why), said
        cfg.sources = {"bounds": ""}
        page.redraw()
        said = [row.sentence.plain_text() for row in page.foot.facts.rows() if row.kind == "warn"]
        assert said[1] == ("Attention. The limits typed by hand list f_scale, but a posterior trained on them "
                           + why), said


def test_the_prior_step_says_step_ones_changes_not_applied_and_never_its_own(tmp_path, monkeypatch):
    """A prior's build or load reads the model step 1 holds, never its form: while step 1's page shows a change it has
    not applied, "Before you start" on Prior says so in both views, with the model the run uses, and blocks nothing; a
    change of Prior's own, which its row and the rail say, is no line of its facts."""
    pending = ("Attention. Step 1, Model and options, has changes that are not applied. This run uses what is in use: "
               f"{chain.model_label(TYPED_MODEL)}.")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        def said():
            return [row.sentence.plain_text() for row in page.foot.facts.rows() if row.kind == "warn"]

        assert pending not in said() and screen.pending() == frozenset(), said()
        screen.config_panel.model_combo.setCurrentText("HOPF")
        assert screen.pending() == {"model"}, screen.pending()
        for view in ("build", "saved"):
            page.show_view(view)
            page.redraw()
            assert said().count(pending) == 1, (view, said())
        page.show_view("build")
        page.redraw()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        screen.config_panel.model_combo.setCurrentText(TYPED_MODEL)
        page.bounds_picker.restore_key("master_tier1.txt")
        page.redraw()
        assert screen.pending() == {"prior"}, screen.pending()
        assert not any("has changes that are not applied" in line for line in said()), said()


@pytest.mark.parametrize("end", ["failed", "stopped"])
def test_after_a_load_a_build_that_ends_badly_gives_how_the_run_went_back_at_back_to_the_form(end, tmp_path, monkeypatch):
    """A load that returned its record withdraws "How the run went"; the next build takes the column as it begins, and
    the link is the page's again from then on, however the build ends: one that fails or is stopped keeps its page until
    "Back to the form", which then shows the link to it."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    choose(monkeypatch, words="Build and release the posterior")
    with _second_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        link = page.run_view.how_link
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.started.clear()
        stand_in.release(SimpleNamespace(kind="prior", id="p_new", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        two = _prior_artifact(default_store(), typed_cfg(), name="other_prior").id
        assert page.load_record(two) is True and stand_in.started.wait(5)
        stand_in.started.clear()
        stand_in.release(SimpleNamespace(kind="prior", id=two, name="other_prior", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle_events()
        assert not link.isVisibleTo(page.figures), "the load left the link"
        page.show_view("build")
        page.names.name.setText("retrain_3")
        page.read_facts()
        _press_and_end(page, stand_in, end, monkeypatch)
        _settle_events()
        assert page.results.currentWidget() is page.run_view, f"a build that {end} gave its page up by itself"
        page.run_view.back_button.click()
        _settle_events()
        assert link.isVisibleTo(page.figures), f"after a build that {end}, the link stayed away"


def test_a_bounds_file_edited_since_it_came_into_use_can_be_applied_again(tmp_path, monkeypatch):
    """A prior comes into use on a bounds file, and the file is written again afterwards. Once the page has read it, the
    line under the list says the file in use is the one from before the edit, "Changed, not applied"; the rail hears
    it; and the saved view's button loads the prior again, on the file as it is now, where it said there was nothing to
    apply. A drawing before that reading says nothing of the edit, for the page has not read it. A prior used from
    Records is loaded on the file as it stands, as the button loads it, so a later edit is said of it alike."""
    import os
    from core import config
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import _prior_artifact, inputs_of_your_own, typed_cfg
    from tests._runs import turn_until
    app = qt_app()
    inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    path = config.bounds_folder(TYPED_MODEL) / "master.txt"
    with _second_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        made = _prior_artifact(default_store(), typed_cfg(), name="on_the_file").id
        page.main_pressed()
        assert stand_in.started.wait(5)
        stand_in.started.clear()
        stand_in.release(SimpleNamespace(kind="prior", id=made, name="on_the_file", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        page.show_view("saved")
        page.read_facts()
        assert page.prior_picker.key() == made and screen.session.cfg.sources["bounds"] == str(path)
        assert page.foot.reason.text() == "Nothing to apply: these choices are in use."
        assert _line(page, "bounds") == ("", "") and screen.pending() == frozenset()
        held = path.stat()
        path.write_text(path.read_text(encoding="utf-8") + "\n# the file written again\n", encoding="utf-8")
        os.utime(path, ns=(held.st_atime_ns, held.st_mtime_ns + 10 ** 9))
        page.redraw()
        assert _line(page, "bounds") == ("", ""), "a drawing read the file"
        page.read_facts()
        assert _line(page, "bounds") == (
            "warn", "Changed, not applied. In use: master.txt, as it was before it was edited.")
        assert page.foot.main_button.isEnabled() and screen.pending() == frozenset({"prior"})
        candidate = page._candidate
        page.main_pressed()
        assert stand_in.started.wait(5)
        assert stand_in.calls[-1][0][1] is candidate and stand_in.calls[-1][0][2:] == (made,)
        stand_in.release(SimpleNamespace(kind="prior", id=made, name="on_the_file", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert screen.session.cfg is candidate and _line(page, "bounds") == ("", "")
        assert page.foot.reason.text() == "Nothing to apply: these choices are in use."
        held = path.stat()
        path.write_text(path.read_text(encoding="utf-8") + "# written once more\n", encoding="utf-8")
        os.utime(path, ns=(held.st_atime_ns, held.st_mtime_ns + 10 ** 9))
        assert page.load_record(made)                    # used from Records: loaded on the file as it is now
        assert stand_in.started.wait(5)
        stand_in.started.clear()
        stand_in.release(SimpleNamespace(kind="prior", id=made, name="on_the_file", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        page.read_facts()
        assert _line(page, "bounds") == ("", "")
        held = path.stat()
        path.write_text(path.read_text(encoding="utf-8") + "# and once more\n", encoding="utf-8")
        os.utime(path, ns=(held.st_atime_ns, held.st_mtime_ns + 10 ** 9))
        page.read_facts()
        assert _line(page, "bounds") == (
            "warn", "Changed, not applied. In use: master.txt, as it was before it was edited.")


# ── the third step: a posterior comes into use when its run returns ──
def _held_posterior():
    """A posterior held, as a stand-in that says what a page reads of one."""
    return SimpleNamespace(kind="posterior", id="post_old", name="retrain", manifest=None)


@contextlib.contextmanager
def _set_third_step(tmp_path, monkeypatch, *, held=True, name="retrain_2"):
    """The third step in a whole window in sight, off the screen, on the test's own clock, its store the test's own: step 1
    holding a draft of the typed model trained for the usual experiment, its configuration made on the model's own master
    bounds file; a real prior made for the model in use, read as the set training takes it, the Prior page showing that
    file; with ``held``, a posterior and an observation held too; a name and a note typed, the page read, and the averaged
    training a stand-in run: (window, screen, page, the stand-in run)."""
    from core import cli, config
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.SBI import set_average
    from tests._runs import StandIn
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window, screen, _first = _shown_first_step(tmp_path)
        cfg, prior = _typed_held(screen)
        session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior)
        if held:
            _cfg, _prior, _posterior, observation = _held_records()
            session.posterior, session.observation = _held_posterior(), observation
        screen.session = session
        screen.prior_panel.bounds_picker.restore_key("master.txt")
        screen.refresh_gates()
        window.go_to("inference", "training")
        page = screen.posterior_panel
        page.names.name.setText(name)
        page.names.note.setText("a second try")
        page.read_facts()
        stand_in = StandIn(word="Training")
        monkeypatch.setattr(set_average, "train_averaged_sets", stand_in)
        yield window, screen, page, stand_in


def _typed_held(screen) -> tuple:
    """A draft of the typed model trained for the usual experiment held by step 1 of ``screen``, and its configuration
    on the model's own master bounds file with a real prior made for the model, read as the set training takes it: (the
    configuration, the prior). Neither is held yet."""
    from core.artifacts import default_store
    from core.SBI import set_records
    from tests._fixtures import _prior_artifact, install_draft, sets_draft, typed_cfg
    install_draft(screen, sets_draft())
    cfg = typed_cfg()
    made = _prior_artifact(default_store(), cfg, name="retrain_prior").id
    return cfg, set_records.load_training_prior(default_store(), cfg, made)


def _start_and_end(page, stand_in, end, monkeypatch, tmp_path):
    """Press "Start training", and end its run as ``end`` names: refused at the stage's entry, failed, stopped in the fit
    with the training it kept then kept or discarded on the run's page, or taken back as it starts."""
    from core.artifacts import default_store
    from core.gui.run.controller import RunController, controller
    from core.refusals import Refusal
    from tests._fixtures import build_set_fit_record
    from tests._runs import SETS_START, RunText, note, say, set_passes, turn_until
    app = qt_app()
    if end == "withdrawn":
        def broken(_self):
            raise TypeError("the first drawing failed")
        monkeypatch.setattr(RunController, "_draw", broken)
        with pytest.raises(TypeError):
            page._main_clicked()
        return
    text = RunText(controller())
    page._main_clicked()
    assert controller().is_live() and stand_in.started.wait(5)
    if end == "refused before the spend":
        stand_in.fail(Refusal("A posterior named 'retrain_2' was made meanwhile.", field="name"))
    elif end == "failed":
        stand_in.fail(RuntimeError("the fit found no network"))
    else:
        kept = build_set_fit_record(default_store(), prior=page.session.inf_prior.id, passes=3)
        stand_in.kept_fit = note(kept, passes=3)
        say(app, stand_in, text, SETS_START, *set_passes(3))
        choose(monkeypatch, words="Stop training")
        page.run_view.stop_button.click()
        turn_until(app, lambda: not controller().is_live(), 10.0)
        button = page.run_view.keep_button if end == "stopped, the training kept" else page.run_view.discard_button
        assert button.isVisible(), "the run's page offers neither Keep nor Discard"
        button.click()
        assert [summary.id for summary in default_store().list("fit")] == ([kept] if end.endswith("kept") else [])
        return
    turn_until(app, lambda: not controller().is_live(), 10.0)


@pytest.mark.parametrize("end", ["refused before the spend", "failed", "stopped, the training kept",
                                 "stopped, the training discarded", "withdrawn"])
def test_a_training_that_ends_any_way_but_well_leaves_what_was_held(end, tmp_path, monkeypatch):
    """A training that is refused at the stage's entry, fails, is stopped in its fit and its training kept or discarded on
    the run's page, or is taken back as it starts writes no slot: the configuration, the prior, the posterior and the
    observation held are the very objects they were, the name and the note stand as typed, and the rail, Home's next step
    and "In use" say what they said."""
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        session = screen.session
        held = (session.cfg, session.inf_prior, session.posterior, session.observation)
        home = window.part("home")
        said = (screen.step_states(), page.in_use.line_text(), page.in_use.sentence.plain_text(),
                window.shell.rail.row("training").accessibleName())
        _start_and_end(page, stand_in, end, monkeypatch, tmp_path)
        assert screen.session is session
        assert all(now is then for now, then in zip((session.cfg, session.inf_prior, session.posterior,
                                                     session.observation), held)), end
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_2", "a second try"), end
        assert (screen.step_states(), page.in_use.line_text(), page.in_use.sentence.plain_text(),
                window.shell.rail.row("training").accessibleName()) == said, end
        assert home is window.part("home")


def test_a_second_press_starts_no_second_training(tmp_path, monkeypatch):
    """Two presses in one turn of the loop start one training: the first greys the button as its run starts, and the
    second finds it so. A third press while the run is live asks the controller nothing, and a press reached with no
    prior held, which no button gives, asks it nothing either."""
    from core.gui.run.controller import RunController, controller
    from tests._runs import turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        asked = []
        kept = RunController.dispatch
        monkeypatch.setattr(RunController, "dispatch",
                            lambda held, *args, **kwargs: (asked.append(args[0]), kept(held, *args, **kwargs))[1])
        page.foot.main_button.click()
        page.foot.main_button.click()
        assert len(asked) == 1 and controller().is_live() and stand_in.started.wait(5)
        page.foot.main_button.click()
        page._main_clicked()
        page.main_pressed()
        assert len(asked) == 1, "a press while the run was live asked for a second training"
        assert len(stand_in.calls) == 1
        stand_in.release(None)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        screen.session.inf_prior = None
        page.main_pressed()
        assert len(asked) == 1, "a press with no prior held asked for a training"


def test_a_posterior_comes_into_use_only_when_its_run_returns(tmp_path, monkeypatch):
    """The press holds nothing new: the posterior held stays in use through the run. The posterior the run returns comes
    into use while the run is still live, made with the very configuration and prior the press handed the run, for the
    experiment step 1 holds: what depended on the posterior held goes with it, the states are said once, on the window's
    thread, and the observation held stays. The posterior is remembered as the set posterior last in use as it comes
    into use, never under the key an older build kept today's posterior under, so that a window opened next from the
    same settings file puts it back as the choice of the Training step's list of saved posteriors, though it was never
    checked; a posterior remembered under that older key alone is not put back. At the run's end the name and the note
    are emptied, "In use" names the new posterior from its record, and the way to Checks stands. A posterior that is no
    set posterior, should one come into use, is remembered under no key."""
    import threading
    from core.artifacts import default_store
    from core.gui import settings as st
    from core.gui.remembered import SETS_POSTERIOR_KEY
    from core.gui.run import retry
    from core.gui.run.controller import controller
    from tests._fixtures import set_posterior_record
    from tests._runs import turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        session = screen.session
        cfg, prior, old, observation = session.cfg, session.inf_prior, session.posterior, session.observation
        heard, threads = [], []
        screen.states_changed.connect(lambda states: (heard.append(states), threads.append(threading.current_thread())))
        page._main_clicked()
        assert stand_in.started.wait(5)
        args, _kwargs = stand_in.calls[-1]
        assert args[0] is cfg and args[1] is prior and args[2].name == "development"
        assert session.posterior is old and controller().is_live()
        assert retry.made_in(controller()._run.spec, session)
        ident = set_posterior_record(default_store(), cfg, prior=prior.id, name="retrain_2").id
        manifest = default_store().get("posterior", ident)
        made = SimpleNamespace(kind="posterior", id=ident, name="retrain_2", manifest=manifest)
        taken = []

        def take(loaded, kept=screen.take_posterior):
            said = len(heard)
            kept(loaded)
            taken.append((controller().is_live(), threading.current_thread(), len(heard) - said))

        monkeypatch.setattr(screen, "take_posterior", take)
        stand_in.release(made)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert taken == [(True, threading.main_thread(), 1)], "the posterior was taken after its run, or more than once"
        assert screen.session is session and session.posterior is made
        assert (session.cfg, session.inf_prior, session.observation) == (cfg, prior, observation)
        assert set(threads) == {threading.main_thread()}
        qs = st.settings()
        qs.sync()
        assert (qs.value("inference_posterior/posterior"), qs.value(SETS_POSTERIOR_KEY)) == (None, ident)
        from core.gui.panels.inference.posterior_tab import PosteriorPanel
        from tests._fixtures import build_part
        assert build_part(PosteriorPanel, screen=screen).post_picker.key() == ident, "not put back at the next launch"
        qs.setValue("inference_posterior/posterior", ident)        # the key an older build kept today's posterior under
        qs.remove(SETS_POSTERIOR_KEY)
        qs.sync()
        older = build_part(PosteriorPanel, screen=screen)
        assert (older.post_picker.key(), older.form.rows["posterior"].kept) == ("", False), (
            "a posterior remembered under an older build's key was put back")
        qs.setValue(SETS_POSTERIOR_KEY, ident)
        qs.remove("inference_posterior/posterior")
        qs.sync()
        assert page.in_use.line_text() == "In use: retrain_2"
        assert page.in_use.sentence.plain_text() == (
            "One training, for the experiment development, trained with retrain_prior. Saved as a record.")
        assert (page.names.name.text(), page.names.note.text()) == ("", "")
        assert not page.next_button.isHidden() and page.next_button.text() == "Go to Checks"
        screen.take_posterior(SimpleNamespace(kind="posterior", id="20261124T101500", name="zz_trained", manifest=None))
        qs.sync()
        assert (qs.value("inference_posterior/posterior"), qs.value(SETS_POSTERIOR_KEY)) == (None, ident), (
            "a posterior that is no set posterior was remembered")


def test_before_you_start_reads_each_input_where_the_page_reads_it(tmp_path, monkeypatch):
    """"Before you start" as the Training page reads each of its inputs, each moved where the page reads it and seen to
    move the fact: the prior in use and its parameters; the experiment step 1 holds, read from its file, with its
    family; the trainings and the time for each the form holds, never the usual ones, said as the time they may take on
    the card; the memory limit as it stands at each drawing; another step's change not applied, step 1's or step 2's,
    said with the name of what is in use as the page is shown again; the name's and every field's facts stand with them.
    A limit set in the environment is set aside, so the window's own setting is said."""
    from core import config
    from core.gui.step_facts import family_words
    from tests._look_helpers import _settle
    monkeypatch.delenv("PRISM_VRAM_CEILING_GIB", raising=False)
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        rows = page.form.rows
        rows["trainings"].widget.setText("2")
        rows["wall_s"].widget.set_value(5400)
        monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 6.0)
        page.read_facts()

        def said():
            """The facts but the plan's, which its own tests read input by input."""
            return [row.sentence.plain_text() for row in page.foot.facts.rows()
                    if not row.sentence.plain_text().startswith("Information. No plan.")]

        read = screen.session.draft.read_experiment()
        count = len(screen.session.cfg.params_dict) + len(screen.session.cfg.rescale_params)
        assert said()[:3] == [
            f"Information. The prior in use is retrain_prior, {count} parameters, chosen in step 2.",
            f"Information. The experiment is development, chosen in step 1: "
            f"{family_words(read.family, read.frame_interval)}.",
            "Information. 2 trainings of up to 1 hour 30 minutes each: about 3 hours on the graphics card."], said()
        assert said()[3].startswith("Information. Memory limit: 6 GiB for each batch"), said()
        monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 4.0)
        page.redraw()
        assert said()[3].startswith("Information. Memory limit: 4 GiB for each batch"), said()
        window.go_to("inference", "prior")
        _settle()
        screen.prior_panel.bounds_picker.restore_key("master_tier1.txt")
        window.go_to("inference", "training")
        _settle()
        assert said()[-1] == ("Attention. Step 2, Prior, has changes that are not applied. This run uses what is in "
                              "use: retrain_prior."), said()[-1]
        rows["trainings"].widget.setText("")
        page.names.name.setText("")
        page.redraw()
        assert said()[:2] == ["Error. Type a name.", "Error. Trainings to average is blank."], said()[:2]


def test_each_setting_of_a_training_says_its_rule_greys_the_start_and_refuses_the_press_alike(tmp_path, monkeypatch):
    """Each setting an averaged training reads, at the end of its rule: the line under its field says the rule in the
    row's own words, the start is greyed with the words beside it, and the press, made anyway, is refused with the same
    words and the value it found; one step inside the rule is no line at all. A blank seed is a choice. A note its rule
    refuses greys the start alike, with the note's words beside it, and the note typed stands."""
    from core.gui.run.controller import RunController
    ends = (("trainings", "0", "Trainings to average must be a whole number from 1 to 8."),
            ("trainings", "9", "Trainings to average must be a whole number from 1 to 8."),
            ("trainings", "8", None),
            ("trainings", "", "Trainings to average is blank."),
            ("pass_rows", "0", "Rows a training pass must be a whole number from 1."),
            ("validation_rows", "0", "Validation rows must be a whole number from 1."),
            ("max_passes", "0", "Most passes must be a whole number from 1."),
            ("max_passes", "1", None),
            ("seed", "-1", "Seed must be a whole number from 0 to 18,446,744,073,709,551,615."),
            ("seed", "", None),
            ("wall_s", ("0", "0"), "Time for each training must be longer than 0 minutes."),
            ("wall_s", ("1", "60"), "Time for each training must be whole hours and from 0 to 59 minutes."),
            ("wall_s", ("", ""), "Time for each training is blank."),
            ("wall_s", ("0", "1"), None))
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        seen, refused = [], []
        monkeypatch.setattr(RunController, "dispatch", lambda held, fn, *args, **kwargs: seen.append(kwargs))
        monkeypatch.setattr(page, "_refusal", lambda exc: refused.append(exc))
        rows = page.form.rows
        for key, typed, line in ends:
            widget = rows[key].widget
            if key == "wall_s":
                usual = (widget.hours.text(), widget.minutes.text())
                widget.hours.setText(typed[0])
                widget.minutes.setText(typed[1])
            else:
                usual = widget.text()
                widget.setText(typed)
            page.redraw()
            assert _line(page, key) == (("err", line) if line else ("", "")), (key, typed)
            assert page.foot.main_button.isEnabled() is (line is None), (key, typed, page.foot.reason.text())
            if line is not None:
                assert page.foot.reason.text() == "Cannot start yet: a setting cannot be used.", key
                page.main_pressed()
                assert refused and refused[-1].field == key and refused[-1].message.startswith(line[:-1]), (
                    key, refused[-1].message if refused else None)
            if key == "wall_s":
                widget.hours.setText(usual[0])
                widget.minutes.setText(usual[1])
            else:
                widget.setText(usual)
        page.names.note.setText("n" * 201)
        page.redraw()
        assert not page.foot.main_button.isEnabled()
        assert page.foot.reason.text() == "Cannot start yet: the note cannot be used.", page.foot.reason.text()
        page._main_clicked()
        assert page.names.note.text() == "n" * 201
        assert seen == [], "a press with a broken rule started a training"


def test_the_trainings_and_the_time_for_each_come_back_kept_from_last_time_until_touched(tmp_path, monkeypatch):
    """The trainings and the time for each the last training started with are put back at the next launch as they were
    written, said to be kept from last time until they are touched; a count outside 1 to 8 or no whole number, and a time
    under a minute or no number, is passed over and the box opens at its usual value."""
    from core.gui.remembered import TRAININGS_KEY, WALL_S_KEY
    for remembered, shown in (({TRAININGS_KEY: "5", WALL_S_KEY: "9000.0"}, (5, 9000.0)),
                              ({TRAININGS_KEY: "9", WALL_S_KEY: "30"}, (3, 21600.0)),
                              ({TRAININGS_KEY: "many", WALL_S_KEY: ""}, (3, 21600.0))):
        _remember(**remembered)
        page = build_inference().posterior_panel
        rows = page.form.rows
        page.redraw()
        assert (rows["trainings"].value(), rows["wall_s"].value()) == shown, remembered
        kept = remembered[TRAININGS_KEY] == "5"
        assert (rows["trainings"].origin.text(), rows["wall_s"].origin.text()) == (
            ("kept from last time", "kept from last time") if kept else ("usual", "usual")), remembered
        if kept:
            rows["trainings"].widget.setText("4")
            assert (rows["trainings"].origin.text(), rows["wall_s"].origin.text()) == (
                "changed from the usual", "kept from last time")


def test_the_training_page_reads_nothing_while_a_run_is_live(tmp_path, monkeypatch):
    """With a prior in use, so that the page makes every reading it can, nothing it reads is read between a run's start and
    its end, its own training's or another page's: an edit, the timer, "Check again", the press, a store change, the gates
    and the page shown again read nothing; a training that returns its posterior writes the session and reads nothing.
    The run's end reads once: the experiment step 1 holds, and the files git does not hold as committed; and shown again
    after it, with nothing owed, the page reads nothing."""
    from core.gui.run.controller import controller
    from tests._fixtures import readings_of_a_run
    from tests._look_helpers import _settle
    from tests._runs import turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        page._main_clicked()
        assert stand_in.started.wait(5)
        calls = readings_of_a_run(monkeypatch)
        page.form.rows["trainings"].widget.setText("4")
        page.read_timer.timeout.emit()
        page.foot.check_again.click()
        page._main_clicked()
        window._store_changed()
        screen.refresh_gates()
        window.go_to("inference", "prior")
        _settle()
        window.go_to("inference", "training")
        _settle()
        assert calls == [], calls
        stand_in.release(SimpleNamespace(kind="posterior", id="p1", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle()
        # the page's own reading at the run's end: the experiment step 1 holds, the kept trainings on sets of recordings
        # (none to list), and git, asked once of the files under the model's folder
        assert (calls.count("an experiment's file"), calls.count("kept_set_fits"),
                calls.count("unfinished_averages")) == (1, 0, 0), calls
        window.go_to("inference", "model")
        _settle()
        calls.clear()
        window.go_to("inference", "training")
        _settle()
        assert calls == [], f"the page shown again with nothing owed read: {calls}"


def test_the_load_view_reads_nothing_while_a_run_is_live(tmp_path, monkeypatch):
    """The load view reads nothing between a run's start and its end, another page's run: the page shown again with
    nothing owed, another posterior chosen, the timer, "Check again", the press, a store change, the gates and the page
    shown again read no record and no list but the picker's own; a load by code reads nothing, starts nothing and
    changes nothing. The run's end reads the saved posteriors' records once each, the record selected among them, and
    the prior it was trained with and the observation it was narrowed around."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.controller import controller
    from tests._fixtures import readings_of_a_run
    from tests._look_helpers import _settle
    from tests._runs import running, turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        _to_the_load_view(page)
        page.post_picker.restore_key(trained)
        page.read_facts()
        with running(window.panel(InferPanel)):
            calls = readings_of_a_run(monkeypatch)
            window.go_to("inference", "prior")              # the page left and shown again with nothing owed
            _settle()
            window.go_to("inference", "training")
            _settle()
            assert calls == [], calls
            page.post_picker.restore_key(narrowed)
            page.read_timer.timeout.emit()
            page.foot.check_again.click()
            page._main_clicked()
            window._store_changed()
            screen.refresh_gates()
            window.go_to("inference", "prior")
            _settle()
            window.go_to("inference", "training")
            _settle()
            assert page.load_record(trained) is False
            assert calls == [] and page.posterior_line.plain_text().startswith("Made"), calls
            assert (page.view, page.post_picker.key()) == ("load", narrowed)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        _settle()
        # the two saved posteriors listed, then the one chosen during the run, the prior it was trained with and the
        # observation it was narrowed around
        # each list of the averages to continue, the window's at the run's end and the page's, reads the two saved
        # posteriors' records; the page then reads them listed, the one chosen during the run among them, and the prior
        # it was trained with and the observation it was narrowed around
        assert (calls.count("a record's manifest") - 2 * calls.count("unfinished_averages"), page.post_picker.key()) == (
            4, narrowed), calls


def test_the_saved_view_reads_each_record_once_a_drawing(tmp_path, monkeypatch):
    """A reading of the load view reads each saved posterior's record once, from the folder its listing names: the
    record selected is not read again for the line under the list; what the pass rule said of each posterior is worked
    out once for its row and its facts together; and the prior and the observation the record selected names are read
    once. Another posterior chosen, the reading after the choice lists nothing and reads no saved posterior's record
    again, nor a prior read already: the line under the list says the one chosen from what the listing read."""
    from core.artifacts import ArtifactStore, default_store
    from core.gui import set_readings
    from core.gui.panels.inference import posterior_tab
    from tests._fixtures import build_pass_rule_record
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        cfg, prior = page.session.cfg, page.session.inf_prior
        build_pass_rule_record(default_store(), cfg, posterior=trained, prior=prior.id,
                               designs={"spontaneous-pair": True, "bench": True})
        _to_the_load_view(page)
        page.post_picker.restore_key(narrowed)
        # what the screen reads for every page (the kept trainings, the averages to continue, the checks) is not the
        # saved view's, and reads as it did
        monkeypatch.setattr(screen, "read_offers", lambda: None)
        monkeypatch.setattr(screen, "read_checks", lambda: None)
        reads = []

        def counted(space, name, words):
            real = getattr(space, name)

            def stand_in(*args, **kwargs):
                said = words(*args, **kwargs)
                if said is not None:
                    reads.append(said)
                return real(*args, **kwargs)

            monkeypatch.setattr(space, name, stand_in)

        counted(posterior_tab, "saved_manifest", lambda row: ("listed", row.kind, row.id))
        counted(ArtifactStore, "get", lambda _store, kind, ref, **_kwargs: ("manifest", kind, ref))
        counted(ArtifactStore, "list", lambda _store, kind: ("list", kind) if kind in ("posterior", "diagnostic")
                else None)
        counted(set_readings, "pass_rule_of", lambda _manifests, ident, **_kwargs: (
            ("pass rule", ident) if ident in (trained, narrowed) else None))
        page.read_facts()
        listed = [read for read in reads if read[0] == "listed"]
        assert sorted(read[2] for read in listed if read[1] == "posterior") == sorted([trained, narrowed]), reads
        assert not [read for read in reads if read[:2] == ("manifest", "posterior")], reads
        assert sorted(read[1] for read in reads if read[0] == "pass rule") == sorted([trained, narrowed]), reads
        assert [read[1] for read in reads if read[0] == "manifest" and read[1] in ("prior", "observation")] == [
            "prior", "observation"], reads
        assert page.posterior_line.plain_text().startswith("Made") and page._record["narrowed"]
        reads.clear()
        page.post_picker.restore_key(trained)
        page.read_timer.timeout.emit()
        assert reads == [], reads
        assert page._record["key"] == trained and not page._record["narrowed"] and page._record["prior_label"]
        assert page._record["rule"].passed == 2 and page.posterior_line.plain_text().startswith("Made")


@pytest.mark.parametrize("step", ["prior", "training"])
def test_a_load_by_code_while_a_run_is_live_changes_nothing(step, tmp_path, monkeypatch):
    """A load by code, as Records will call it, during another page's run: the Prior page and the Training page each
    answer that nothing was started and change nothing, neither the view shown, nor what the list selects, nor what the
    session holds."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.controller import controller
    from tests._runs import running, turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, _narrowed = _saved_set_posteriors(page)
        if step == "prior":
            page = screen.prior_panel
            picker, ref, view = page.prior_picker, screen.session.inf_prior.id, "build"
        else:
            picker, ref, view = page.post_picker, trained, "training"
        page.show_view(view)
        picker.restore_key("")
        session = screen.session
        held = (session.cfg, session.inf_prior, session.posterior, session.observation)
        with running(window.panel(InferPanel)):
            assert page.load_record(ref) is False
            assert (page.view, picker.key()) == (view, "")
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert (page.view, picker.key()) == (view, "")
        assert screen.session is session and (session.cfg, session.inf_prior, session.posterior,
                                              session.observation) == held


def test_the_training_page_built_during_a_run_says_it_has_read_nothing(tmp_path, monkeypatch):
    """A Training page first built while a run is live reads nothing, says so beside "Before you start", and reads once
    the run has ended: the experiment step 1 holds, read from its file once."""
    from tests._fixtures import install_draft, sets_draft
    from core.gui.panels.inference.posterior_tab import PosteriorPanel
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.controller import NOT_READ_YET_TEXT, controller
    from tests._fixtures import build_step_page, readings_of_a_run
    from tests._look_helpers import _settle
    from tests._runs import running, turn_until
    app = qt_app()
    window, screen, first = _shown_first_step(tmp_path)
    install_draft(screen, sets_draft())
    with running(window.panel(InferPanel)):
        calls = readings_of_a_run(monkeypatch)
        page = build_step_page(PosteriorPanel, window=window)
        window.go_to("inference", "training")
        _settle()
        assert calls == [] and page.foot.reading.text() == NOT_READ_YET_TEXT, calls
    turn_until(app, lambda: not controller().is_live())
    _settle()
    assert page.foot.reading.text() == "The saved records were read at 12:04.", page.foot.reading.text()
    assert calls.count("an experiment's file") == 1, calls


# ── step 3's load view ──
#: How long a narrowed posterior's question is: its words, as the page asks it.
NARROWED_TEXT = ("retrain_round1 was narrowed around the observation cell_b. It is valid only near that observation; "
                 "elsewhere it has seen no training simulations and gives confident answers that are wrong.")
NARROWED_THEN = ("If you load it: calibration runs on the narrowed prior; inference on any other observation asks "
                 "first; "
                 "a further narrowing round can only be drawn around the same observation.")


def _an_observation(name="cell_a") -> str:
    """An observation's record in the store in use, as small as a record of its kind can be: its id."""
    import torch
    from core.artifacts import default_store
    from core.artifacts import manifest as mf
    from core.Helpers import file_manager
    from tests._fixtures import LAST_BEFORE_SETS_CONDITIONING, _master_cfg
    cfg = _master_cfg()
    x_obs = torch.zeros(1, 4, dtype=torch.float64)
    with default_store().create("observation", cfg, name=name) as w:
        file_manager.atomic_torch_save({"x_obs": x_obs, "obs_data": x_obs, "t_dim": x_obs}, w.payload("observation.pt"))
        w.fingerprints["x_obs"] = mf.tensor_digest(x_obs)
        w.body = {"mode": cfg.observation_mode,
                  "conditioning": dict(LAST_BEFORE_SETS_CONDITIONING[cfg.observation_mode]),
                  "x_obs_digest": mf.tensor_digest(x_obs), "T_obs_cell": 1.0, "n_obs": 4, "forcing_vals": {},
                  "chi_obs_freqs": None, "source": {"kind": "simulated"}}
    return w.id


def _saved_set_posteriors(page) -> tuple:
    """Two posteriors trained on sets of recordings in the store in use, for the configuration in use and trained with
    the prior in use, for the usual experiment: one a training's, "retrain", and one a narrowing round's,
    "retrain_round1", narrowed around the observation cell_b: their ids."""
    from core.artifacts import default_store
    from tests._fixtures import set_posterior_record
    cfg, prior = page.session.cfg, page.session.inf_prior
    trained = set_posterior_record(default_store(), cfg, prior=prior.id, name="retrain").id
    narrowed = set_posterior_record(default_store(), cfg, prior=prior.id, name="retrain_round1",
                                    parents={"observation": _an_observation("cell_b")},
                                    over={("amortized",): False, ("truncation",): {"kind": "sets"}}).id
    return trained, narrowed


def _to_the_load_view(page) -> None:
    page.show_view("load")
    page.read_facts()


def test_the_saved_posterior_list_says_what_it_holds(tmp_path, monkeypatch):
    """The load view lists the saved posteriors trained on sets of recordings by their labels, a narrowing round's marked
    in the page's own words; under the list stands when the record selected was made, its kind and the experiment it
    was trained for. The heading's button goes between the two views, each with its own main button; the training's
    settings and its block stand in the training's view alone, the table of saved posteriors and the average of saved
    trainings in the load view alone."""
    from datetime import datetime
    from core.artifacts import default_store
    from core.gui import texts
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        assert page.switch_button.text() == "&Use a saved posterior instead…"
        assert page.form.rows["posterior"].is_shown() is False and page.form.rows["trainings"].is_shown()
        assert page.saved_block.isHidden() and page.average_block.isHidden()
        page.switch_button.click()
        page.read_facts()
        assert (page.view, page.switch_button.text(), page.foot.main_button.text()) == (
            "load", "&Set up a training instead…", "&Load this posterior")
        assert page.form.rows["posterior"].is_shown() and not page.form.rows["trainings"].is_shown()
        assert not page.form.side.isVisibleTo(page) and page.names is None
        assert page.saved_block.isVisibleTo(page) and page.average_block.isVisibleTo(page)
        combo = page.post_picker.combo
        listed = {combo.itemData(at): combo.itemText(at) for at in range(combo.count()) if combo.itemData(at)}
        assert listed == {trained: "retrain", narrowed: "retrain_round1  —  from a narrowing round"}, listed
        made = {ref: texts.date_text(datetime.fromisoformat(default_store().get("posterior", ref).created).astimezone())
                for ref in (trained, narrowed)}
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        assert "from a narrowing round" in page.post_picker.selection_summary()
        assert page.posterior_line.plain_text() == f"Made {made[narrowed]}: Narrowed, for the experiment development."
        page.post_picker.restore_key(trained)
        page.read_facts()
        assert page.posterior_line.plain_text() == (
            f"Made {made[trained]}: One training, for the experiment development.")
        page.switch_button.click()
        assert page.view == "training" and page.foot.main_button.text() == "&Start training"
        assert page.form.rows["trainings"].is_shown() and page.form.side.isVisibleTo(page)


def test_a_saved_posterior_whose_moment_cannot_be_read_is_said_without_it(tmp_path, monkeypatch):
    """A saved posterior whose record holds a moment that cannot be read as one is said from its kind on, with no
    "Made" and no empty moment."""
    import json
    from core.artifacts import default_store
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, _narrowed = _saved_set_posteriors(page)
        path = next(summary.path for summary in default_store().list("posterior") if summary.id == trained)
        record = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        record["created"] = "the third of October"
        (path / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
        _to_the_load_view(page)
        page.post_picker.restore_key(trained)
        page.read_facts()
        assert page.posterior_line.plain_text() == "One training, for the experiment development.", (
            page.posterior_line.plain_text())


def test_a_narrowed_posterior_asks_before_it_loads_and_a_consent_is_never_kept(tmp_path, monkeypatch):
    """A posterior from a narrowing round asks first, in its words, "Cancel" preselected: "Cancel" starts nothing and
    leaves the session as it was; "Load this posterior" loads it with the consent, its call the load's, and the region
    it was narrowed in comes into the session with it. The consent is kept nowhere: a second load asks again, and the
    settings file holds no word of it. A training's posterior is loaded with no question and no consent. A narrowed
    record the page could not read as narrowed is refused by the store for want of the consent, and the refusal says
    where the consent is given."""
    from core.artifacts import Accept, default_store
    from core.gui import settings as st
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        calls = _the_set_loads(monkeypatch)
        session = screen.session
        held = (session.cfg, session.inf_prior, session.posterior, session.observation)
        _to_the_load_view(page)
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        page._main_clicked()
        question = asked()
        assert (question.title, question.sentence, question.beneath, question.answers, question.default) == (
            "Load a posterior from a narrowing round?", NARROWED_TEXT, NARROWED_THEN,
            ("Load this posterior", "Cancel"), "Cancel")
        assert calls == [] and (session.cfg, session.inf_prior, session.posterior, session.observation) == held
        choose(monkeypatch, words="Load this posterior")
        page._main_clicked()
        turn_until(app, lambda: not controller().is_live() and calls, 10.0)
        (args, kwargs), = calls
        assert args[1:] == (held[0], narrowed) and kwargs["accept"] == Accept(truncated=True)
        assert session.posterior.id == narrowed and session.posterior.region is not None
        forget_asked()
        choose(monkeypatch, words="Cancel")
        page.post_picker.restore_key(trained)
        page.read_facts()
        page._main_clicked()
        turn_until(app, lambda: not controller().is_live() and len(calls) == 2, 10.0)
        assert all_asked() == [] and calls[-1][1]["accept"] == Accept() and session.posterior.id == trained
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        page._main_clicked()
        assert asked().title == "Load a posterior from a narrowing round?" and len(calls) == 2, "the consent was kept"
        held_keys = st.settings().allKeys()
        assert not [key for key in held_keys if "accept" in key.lower() or "truncat" in key.lower()], held_keys
        page._record["narrowed"] = False                 # as a record rewritten since the page read it would read
        page.main_pressed()
        turn_until(app, lambda: not controller().is_live() and len(calls) == 3, 10.0)
        refusal = asked()
        assert refusal.title == "Check your inputs" and refusal.beneath == (
            "Answer 'Load this posterior' in the question that loading a posterior from a narrowing round asks on this "
            "page."), refusal
        assert session.posterior.id == trained


def test_the_load_views_facts_read_the_record_selected(tmp_path, monkeypatch):
    """The load view's "Before you start" reads the record selected, not what the session holds: a set posterior
    trained with another prior says which, warns that calibration and a narrowing round will refuse the pair, says the
    experiment it was trained for and what the pass rule said of it, and still loads. (One made for another model is not
    listed: the list holds the model in use's alone.)"""
    from core.artifacts import default_store
    from tests._fixtures import _master_cfg, _prior_artifact, set_posterior_record
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        store = default_store()
        other = _prior_artifact(store, _master_cfg(), name="other_prior", seed=1).id
        with_other = set_posterior_record(store, page.session.cfg, prior=other, name="with_other").id
        _to_the_load_view(page)
        page.post_picker.restore_key(with_other)
        page.read_facts()
        seen = ([row.sentence.plain_text() for row in page.foot.facts.rows()], page.foot.main_button.isEnabled(),
                page.foot.reason.text())
        assert seen == (
            ["Attention. Trained with other_prior; the prior in use is retrain_prior. Calibration and a narrowing "
             "round will refuse this pair. Load other_prior in step 2 first.", NO_PLAN,
             "Information. It was trained for the experiment development, the one step 1 holds.",
             "Information. The pass rule has not been read of it at its full size."], True, ""), seen


def test_a_load_reads_none_of_the_training_settings(tmp_path, monkeypatch):
    """A load reads none of the training's settings: with the trainings blank and the most passes below its rule, the
    load view is not greyed, the load starts, and its call, the set path's, holds the store, the configuration, the
    posterior, the consent and nothing of the form."""
    from core.artifacts import Accept
    from core.gui.run.controller import RunController
    from core.SBI import set_records
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, _narrowed = _saved_set_posteriors(page)
        page.form.rows["trainings"].widget.setText("")
        page.form.rows["max_passes"].widget.setText("-1")
        page.read_facts()
        assert not page.foot.main_button.isEnabled()
        seen = []
        monkeypatch.setattr(RunController, "dispatch",
                            lambda held, fn, *args, **kwargs: seen.append((fn, args, kwargs)))
        _to_the_load_view(page)
        page.post_picker.restore_key(trained)
        page.read_facts()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page._main_clicked()
        fn, args, kwargs = seen[-1]
        spec = kwargs.pop("spec")
        assert fn is set_records.load_set_posterior and args[1:] == (screen.session.cfg, trained)
        assert sorted(kwargs) == ["accept", "host", "on_result", "provide_fig_sink"], sorted(kwargs)
        assert kwargs["accept"] == Accept() and kwargs["provide_fig_sink"] is False
        assert spec.loads_only and spec.word == "Posterior load"


def _press_the_load_and_end(page, stand_in, end, monkeypatch):
    """Press "Load this posterior", and end its run as ``end`` names: refused at the stage's entry, failed, stopped, or
    taken back as it starts."""
    from core.gui.run.controller import RunController, controller
    from core.refusals import Refusal
    from tests._runs import turn_until
    app = qt_app()
    if end == "withdrawn":
        def broken(_self):
            raise TypeError("the first drawing failed")
        monkeypatch.setattr(RunController, "_draw", broken)
        with pytest.raises(TypeError):
            page._main_clicked()
        return
    page._main_clicked()
    assert controller().is_live() and stand_in.started.wait(5)
    if end == "refused before the spend":
        stand_in.fail(Refusal("Posterior 'retrain' was trained for model HOPF.", field="posterior"))
    elif end == "failed":
        stand_in.fail(RuntimeError("the posterior's file could not be read"))
    else:
        controller().request_stop()
    turn_until(app, lambda: not controller().is_live(), 10.0)


def test_a_load_by_code_selects_reads_and_asks_as_the_press_does(tmp_path, monkeypatch):
    """A load by code, the chain of loads' link, shows the load view, reads the list so that a posterior saved since by
    another program is found, selects it and reads its record, then loads it as "Load this posterior" does: a training's
    with no question, a narrowing round's asked first, "Cancel" starting nothing; a posterior no longer listed, or one
    the facts block, starts nothing."""
    from core.artifacts import Accept
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        calls = _the_set_loads(monkeypatch)
        trained, narrowed = _saved_set_posteriors(page)      # saved after the page last read its list
        assert page.view == "training"
        assert page.load_record(trained) is True
        turn_until(app, lambda: not controller().is_live() and calls, 10.0)
        assert all_asked() == [] and calls[-1][0][2] == trained and calls[-1][1]["accept"] == Accept()
        assert page.view == "load" and page.post_picker.key() == trained
        assert page.load_record(narrowed) is False, "Cancel started the load"
        assert asked().title == "Load a posterior from a narrowing round?" and len(calls) == 1
        choose(monkeypatch, words="Load this posterior")
        assert page.load_record(narrowed) is True
        turn_until(app, lambda: not controller().is_live() and len(calls) == 2, 10.0)
        assert calls[-1][1]["accept"] == Accept(truncated=True)
        assert page.load_record("20200101T000000") is False and len(calls) == 2
        screen.session.inf_prior = None
        assert page.load_record(trained) is False and len(calls) == 2


@pytest.mark.parametrize("end", ["refused before the spend", "failed", "stopped", "withdrawn"])
def test_a_load_that_ends_any_way_but_well_leaves_the_posterior_held(end, tmp_path, monkeypatch):
    """A load that is refused at the stage's entry, fails, is stopped or is taken back as it starts writes no slot: the
    configuration, the prior, the posterior and the observation held are the very objects they were, the rail, Home
    and "In use" say what they said, and the posterior last in use is still the one remembered."""
    from core.gui import settings as st
    from core.gui.remembered import SETS_POSTERIOR_KEY, put
    from core.SBI import set_records
    from tests._runs import StandIn
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        put(SETS_POSTERIOR_KEY, "post_old")
        trained, _narrowed = _saved_set_posteriors(page)
        loads = StandIn(word="Posterior load")
        monkeypatch.setattr(set_records, "load_set_posterior", loads)
        screen.refresh_gates()                           # the observation the records were written beside is listed
        _to_the_load_view(page)
        page.post_picker.restore_key(trained)
        page.read_facts()
        session = screen.session
        held = (session.cfg, session.inf_prior, session.posterior, session.observation)
        home = window.part("home")
        said = (screen.step_states(), page.in_use.line_text(), page.in_use.sentence.plain_text(),
                window.shell.rail.row("training").accessibleName())
        _press_the_load_and_end(page, loads, end, monkeypatch)
        assert screen.session is session
        assert all(now is then for now, then in zip((session.cfg, session.inf_prior, session.posterior,
                                                     session.observation), held)), end
        assert (screen.step_states(), page.in_use.line_text(), page.in_use.sentence.plain_text(),
                window.shell.rail.row("training").accessibleName()) == said, end
        assert home is window.part("home") and page.results.currentWidget() is page.figures, end
        qs = st.settings()
        qs.sync()
        assert qs.value(SETS_POSTERIOR_KEY) == "post_old", end
        assert page.post_picker.key() == trained, end


def test_loading_a_posterior_while_one_is_held_asks_nothing(tmp_path, monkeypatch):
    """With a posterior held, a training's posterior is loaded with no question: the posterior held stays in use through
    the load, the loaded one comes into use only as its run returns it, is remembered, and the list is moved to it at
    the run's end; "In use" names it from its record, and the way to Checks stands. The observation held stays."""
    from core.gui import settings as st
    from core.gui.remembered import SETS_POSTERIOR_KEY
    from core.gui.run.controller import controller
    from core.gui.step_facts import SET_IN_USE_TEXT
    from core.SBI import set_records
    from tests._runs import StandIn, turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        loads = StandIn(word="Posterior load")
        monkeypatch.setattr(set_records, "load_set_posterior", loads)
        session = screen.session
        old, observation = session.posterior, session.observation
        _to_the_load_view(page)
        page.post_picker.restore_key(trained)
        page.read_facts()
        listed, refresh = [], page.post_picker.refresh
        monkeypatch.setattr(page.post_picker, "refresh", lambda: (listed.append(controller().is_live()), refresh())[1])
        page._main_clicked()
        assert all_asked() == [] and loads.started.wait(5)
        assert session.posterior is old and page.results.currentWidget() is page.figures
        assert not page.switch_button.isEnabled(), "the way to the other view stood open during the load"
        page.post_picker.restore_key(narrowed)            # a choice moved during the load is not what it loaded
        loaded = _set_loaded(trained)
        loads.release(loaded)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert session.posterior is loaded and session.observation is observation
        assert page.post_picker.key() == trained, "the list was not moved to the posterior loaded"
        assert listed and not any(listed), ("the list was read while the load was live", listed)
        qs = st.settings()
        qs.sync()
        assert qs.value(SETS_POSTERIOR_KEY) == trained
        assert page.in_use.line_text() == "In use: retrain"
        assert page.in_use.sentence.plain_text() == SET_IN_USE_TEXT.format("One training", "development",
                                                                          "retrain_prior")
        assert not page.next_button.isHidden() and page.next_button.text() == "Go to Checks"
        assert page.foot.reason.text() == "Nothing to apply: these choices are in use."
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        assert _line(page, "posterior") == ("warn", "Changed, not applied. In use: retrain.")


def test_the_stop_and_end_of_a_posterior_load_say_what_is_true_of_the_page(tmp_path, monkeypatch):
    """A load takes no run's page: its stop asks nothing and keeps nothing, the form stays in its place, and the
    posterior held stays in use; a load finished shows the record loaded, "How the run went" away, and says it in "In
    use", a narrowing round's said to be one."""
    from core.gui.run.controller import controller
    from core.gui.step_facts import SET_IN_USE_TEXT
    from core.SBI import set_records
    from tests._runs import StandIn, turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        loads = StandIn(word="Posterior load")
        monkeypatch.setattr(set_records, "load_set_posterior", loads)
        held = screen.session.posterior
        _to_the_load_view(page)
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        choose(monkeypatch, words="Load this posterior")
        page._main_clicked()
        assert loads.started.wait(5) and page.results.currentWidget() is page.figures
        forget_asked()
        controller().request_stop()
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert all_asked() == [] and screen.session.posterior is held
        assert page.results.currentWidget() is page.figures
        page._main_clicked()
        loaded = _set_loaded(narrowed)
        turn_until(app, lambda: controller().is_live() and len(loads.calls) == 2, 10.0)
        loads.release(loaded)
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert page.results.currentWidget() is page.figures and not page.run_view.how_link.isVisibleTo(page.figures)
        assert page.in_use.line_text() == "In use: retrain_round1"
        assert page.in_use.sentence.plain_text() == SET_IN_USE_TEXT.format("Narrowed", "development",
                                                                          "retrain_prior")


def _set_loaded(ident: str):
    """The set posterior ``ident`` of the store in use as its load hands it back, read from its record: one training's,
    and narrowed around the digest a set observation of the suites holds when its record holds a truncation."""
    from core.artifacts import default_store
    from tests._fixtures import experiment_trained_for
    manifest = default_store().get("posterior", ident)
    narrowed = manifest.body.get("truncation") is not None
    return SimpleNamespace(kind="posterior", id=manifest.id, name=manifest.name, manifest=manifest, members=(),
                           experiment=experiment_trained_for(),
                           region=SimpleNamespace(observation_digest="0123456789abcdef") if narrowed else None,
                           posterior=None)


def _the_set_loads(monkeypatch) -> list:
    """The load of a set posterior stood in for by a reading of its record (``_set_loaded``), refusing a narrowed one
    without the consent to read it as the loader does: what each call was handed, in a list."""
    from core.refusals import Refusal
    from core.SBI import set_records
    calls = []

    def load(store, cfg, ref, **kwargs):
        calls.append(((store, cfg, ref), kwargs))
        loaded, accept = _set_loaded(ref), kwargs.get("accept")
        if loaded.region is not None and not getattr(accept, "truncated", False):
            raise Refusal(f"Posterior '{loaded.name}' is narrowed.", field="accept_truncated")
        return loaded

    monkeypatch.setattr(set_records, "load_set_posterior", load)
    return calls


def _a_narrowing_round_brings(window, screen, narrowed, monkeypatch, *, heard=None):
    """Run the narrowing round of step 6 from its foot's button, around a saved observation on sets of recordings whose
    load is stood in, its stage a stand-in that returns the saved set posterior ``narrowed`` as the round hands its
    posterior back, and turn until its run has ended; ``heard`` is called each time the steps' states are worked out
    again while the run goes. The posterior returned."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from core.SBI import set_inference, set_rounds
    from tests._fixtures import write_set_observation
    from tests._runs import StandIn, turn_until
    app = qt_app()
    loaded = _set_loaded(narrowed)
    rounds = StandIn(word="Narrowing round")
    monkeypatch.setattr(set_rounds, "round_sets", rounds)
    monkeypatch.setattr(set_inference, "load_set_observation", lambda store, cfg, ref: SimpleNamespace(
        kind="observation", id=ref, name="cell_b", manifest=None))
    round_page = screen.tsnpe_panel
    observed = write_set_observation(default_store(), screen.session.cfg, name="cell_round")
    window.go_to("inference", "narrowing")
    screen.refresh_gates()
    round_page.read_facts()
    round_page.obs_picker.restore_key(observed)
    round_page.names.name.setText("retrain_round2")
    round_page.read_facts()
    assert round_page.obs_picker.key() and round_page.foot.main_button.isEnabled(), round_page.foot.reason.text()
    round_page.foot.main_button.click()
    assert rounds.started.wait(5)
    if heard is not None:
        screen.states_changed.connect(heard)
    try:
        rounds.release(loaded)
        turn_until(app, lambda: not controller().is_live(), 10.0)
    finally:
        if heard is not None:
            screen.states_changed.disconnect(heard)
    return loaded


def test_a_narrowed_posterior_in_use_says_it_came_from_a_narrowing_round_wherever_it_came_from(tmp_path, monkeypatch):
    """A posterior from a narrowing round in use, put there by the narrowing round's own run, says so in step 3's "In
    use" as one loaded on step 3 does: "Narrowed", for its experiment and its prior."""
    from core.gui.step_facts import SET_IN_USE_TEXT
    with _set_third_step(tmp_path, monkeypatch) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        screen.session.posterior = _set_loaded(trained)
        screen.refresh_gates()
        _a_narrowing_round_brings(window, screen, narrowed, monkeypatch)
        assert screen.session.posterior.id == narrowed
        assert page.in_use.sentence.plain_text() == SET_IN_USE_TEXT.format("Narrowed", "development", "retrain_prior")


@pytest.mark.parametrize("view", ["training", "load"])
def test_a_posterior_a_narrowing_round_brings_moves_the_list_and_leaves_nothing_to_apply(view, tmp_path, monkeypatch):
    """A posterior a narrowing round puts in use, by its own run, is what step 3 holds from then on: once the run has
    ended the list of saved posteriors stands on it, whichever view the Training page was in, so the rail, Home and the
    page say step 3 holds it with nothing changed, and "Load this posterior" is not offered for the posterior it
    replaced. It is remembered as the set posterior last in use. While the run is still live nothing is read, and the
    list is not moved. A posterior chosen in the list after that is the person's choice, which the end of another run
    leaves as it is."""
    from core.gui import settings as st
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.remembered import SETS_POSTERIOR_KEY
    from core.gui.run.controller import controller
    from tests._look_helpers import _settle
    from tests._runs import running, turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, narrowed = _saved_set_posteriors(page)
        calls = _the_set_loads(monkeypatch)
        _to_the_load_view(page)
        page.post_picker.restore_key(trained)
        page.read_facts()
        page._main_clicked()
        turn_until(app, lambda: not controller().is_live() and calls, 10.0)
        assert screen.session.posterior.id == trained and page.post_picker.key() == trained
        page.show_view(view)
        heard = []
        _a_narrowing_round_brings(window, screen, narrowed, monkeypatch, heard=lambda states: heard.append(
            (controller().is_live(), getattr(screen.session.posterior, "id", None), page.post_picker.key(),
             states[2].pending)))
        while_live = [key for live, _held, key, _pending in heard if live]
        assert while_live and set(while_live) == {trained}, heard
        window.go_to("inference", "training")
        _settle()
        if view == "training":
            page.show_view("load")
        page.read_facts()
        assert screen.session.posterior.id == narrowed and page.post_picker.key() == narrowed
        state = screen.step_states()[2]
        assert (state.pending, state.rail_words) == (False, "Done: retrain_round1, narrowed"), state
        assert screen.pending() == frozenset()
        assert "not applied" not in window.shell.rail.row("training").accessibleName()
        assert _line(page, "posterior") == ("", "")
        assert not page.foot.main_button.isEnabled()
        assert page.foot.reason.text() == "Nothing to apply: these choices are in use."
        qs = st.settings()
        qs.sync()
        assert qs.value(SETS_POSTERIOR_KEY) == narrowed
        page.post_picker.restore_key(trained)
        page.read_facts()
        with running(window.panel(InferPanel)):
            pass
        assert page.post_picker.key() == trained and screen.pending() == {"training"}, "the end of a run undid a choice"


@pytest.mark.parametrize("gone", [False, True], ids=["still listed", "no longer listed"])
def test_the_posterior_last_in_use_comes_back_as_the_lists_choice(gone, tmp_path, monkeypatch):
    """The posterior trained on sets of recordings a check was last started on is put back at the next launch as the
    choice of the list of saved posteriors, never loaded, and said kept from last time until it is touched; one no
    longer listed selects nothing and is not said to be kept."""
    import shutil
    from core.artifacts import default_store
    from core.gui.remembered import SETS_POSTERIOR_KEY, put
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        trained, _narrowed = _saved_set_posteriors(page)
        put(SETS_POSTERIOR_KEY, trained)
        if gone:
            shutil.rmtree(next(summary.path for summary in default_store().list("posterior") if summary.id == trained))
        from core.gui.panels.inference.posterior_tab import PosteriorPanel
        from tests._fixtures import build_part
        again = build_part(PosteriorPanel, screen=screen)
        assert again.post_picker.key() == ("" if gone else trained)
        assert again.form.rows["posterior"].kept is (not gone)
        assert screen.session.posterior is None
        again.show_view("load")
        again.redraw()
        assert again.form.rows["posterior"].origin.text() == ("" if gone else "kept from last time")
        if not gone:
            again.post_picker.restore_key(_narrowed)
            assert again.form.rows["posterior"].kept is False


def test_the_training_pages_question_preselects_cancel(tmp_path, monkeypatch):
    """The question the Training page asks before it spends, a narrowed posterior's before its load, preselects "Cancel",
    the safe answer: answered as Enter answers it, nothing starts."""
    from core.gui.run.controller import RunController
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        seen = []
        monkeypatch.setattr(RunController, "dispatch", lambda held, fn, *args, **kwargs: seen.append(fn))
        _trained, narrowed = _saved_set_posteriors(page)
        _to_the_load_view(page)
        page.post_picker.restore_key(narrowed)
        page.read_facts()
        choose(monkeypatch, default=True)
        page._main_clicked()
        question = asked()
        assert (question.default, question.safe, question.answers[-1]) == ("Cancel", "Cancel", "Cancel"), question
        assert seen == [] and stand_in.calls == []


def test_the_name_and_note_are_emptied_after_a_record_and_kept_after_a_stop(tmp_path, monkeypatch):
    """A training that returned its posterior empties the name and the note, so a second press starts nothing until a new
    name is typed; one stopped before it returned one keeps them as typed. The record a training made is let go at its
    run's end: a later run that ends any other way, a training stopped or another page's run, leaves the name and the
    note typed since and says nothing of a name taken."""
    from core.gui.run.controller import controller
    from tests._fixtures import build_run_host
    from tests._runs import running, turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        choose(monkeypatch, words="Stop training")
        page._main_clicked()
        assert stand_in.started.wait(5)
        page.run_view.stop_button.click()
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_2", "a second try")
        page.run_view.back_button.click()
        page._main_clicked()
        assert stand_in.started.wait(5)
        stand_in.release(SimpleNamespace(kind="posterior", id="p1", name="retrain_2", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert (page.names.name.text(), page.names.note.text()) == ("", "")
        assert not page.foot.main_button.isEnabled() and page.foot.reason.text() == "Cannot start yet: a name is needed."
        page.run_view.back_button.click()
        page.names.name.setText("retrain_3")
        page.names.note.setText("a third try")
        page._main_clicked()
        assert stand_in.started.wait(5)
        page.run_view.stop_button.click()
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_3", "a third try")
        assert page.in_use.said.isHidden(), page.in_use.said.sentence.plain_text()
        with running(build_run_host()):
            pass
        assert (page.names.name.text(), page.names.note.text()) == ("retrain_3", "a third try")
        assert page.in_use.said.isHidden(), page.in_use.said.sentence.plain_text()


def test_a_record_saved_under_another_name_says_so(tmp_path, monkeypatch):
    """A posterior that comes back under no name, its name taken while the run was going, says so under what is in use,
    in the run's own sentence; one that came back under its name says nothing."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    app = qt_app()
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        page._main_clicked()
        assert stand_in.started.wait(5)
        stand_in.release(SimpleNamespace(kind="posterior", id="p1", name="", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        said = page.in_use.said
        assert not said.isHidden() and said.sentence.plain_text() == (
            "Attention. It was saved without its name: 'retrain_2' was taken while the run was going.")
        page.names.name.setText("retrain_3")
        page.read_facts()
        page._main_clicked()
        assert stand_in.started.wait(5)
        stand_in.release(SimpleNamespace(kind="posterior", id="p2", name="retrain_3", manifest=None))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert said.isHidden(), said.sentence.plain_text()


def test_a_taken_name_greys_the_start_as_it_is_typed(tmp_path, monkeypatch):
    """A name another posterior holds is said under "Name" once the typing stops, in the store's own words, and greys
    "Start training" with its words beside it; a free name says so and the button comes back."""
    from core.artifacts import default_store
    from tests._fixtures import _master_cfg, _posterior_artifact
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        _posterior_artifact(default_store(), _master_cfg(), name="taken")
        page.names.name.setText("taken")
        page.names.check_now()
        row = page.form.rows["name"]
        assert row.line.kind == "err" and "taken" in row.line.words, row.line.words
        assert not page.foot.main_button.isEnabled() and page.foot.reason.text() == (
            "Cannot start yet: the name cannot be used.")
        page.names.name.setText("free_one")
        page.names.check_now()
        assert row.line.words == "Fine. This name is free." and page.foot.main_button.isEnabled()


def test_the_sentences_beside_the_settings_are_the_pages_own(tmp_path, monkeypatch):
    """What stands beside the settings, word for word: under the trainings, that each draws from its own seed and the
    posterior in use is their average; under the time for each, the patience a training also stops after, the set
    trainer's own; under the seed, that a blank one is drawn and recorded; under the sizes of a pass, nothing."""
    from core.SBI import set_training
    with _set_third_step(tmp_path, monkeypatch, held=False) as (window, screen, page, stand_in):
        page.form.fold.set_open(True)

        def under(key):
            return [part.plain_text() for part in page.form.rows[key].under if not part.isHidden()]

        assert under("trainings") == ["Each training draws from its own seed; the posterior in use is their average."]
        assert under("wall_s") == [f"A training also stops when {set_training.SetRecipe().stop_after} passes bring no "
                                   "improvement."]
        assert under("seed") == ["Blank: drawn and recorded."]
        assert under("pass_rows") == under("validation_rows") == under("max_passes") == []


# ── a chain of loads, and the checks the screen reads ──
def test_a_bounds_file_in_a_subfolder_of_its_models_folder_is_selected_by_a_chain_of_loads(tmp_path, monkeypatch):
    """A chain of loads names its bounds file by its path in its model's folder: with forward slashes, as a kept
    training's record gives it to a Resume, or with the computer's own separator, as the key remembered from last time
    gives it to Home's "Continue with these". Either way a file in a subfolder of that folder is selected in step 2's
    list, whose entries are spelled with the computer's own separator, as a file at the top of the folder is; Home's own
    press selects it too."""
    import os
    import shutil
    from core import config
    from core.gui import remembered
    from tests._fixtures import inputs_of_your_own
    inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    folder = config.bounds_folder(TYPED_MODEL)
    (folder / "sub").mkdir()
    shutil.copyfile(folder / "master.txt", folder / "sub" / "x.txt")
    screen = build_inference()
    beneath, selected = os.path.join("sub", "x.txt"), []
    for named in ("master.txt", "sub/x.txt", "master.txt", beneath, "master.txt"):
        screen.load_chain(TYPED_MODEL, {}, named, None)
        selected.append(screen.prior_panel.bounds_picker.key())
    forget_asked()
    home = build_inference()
    home.continue_with(remembered.Picks(model=TYPED_MODEL, experiment="development", bounds=beneath))
    selected.append(home.prior_panel.bounds_picker.key())
    assert (selected, all_asked()) == (["master.txt", beneath, "master.txt", beneath, "master.txt", beneath], []), (
        selected)


def test_the_checks_page_reads_once_and_never_while_a_run_is_live(tmp_path, monkeypatch):
    """The Checks page reads what the checks need once at each moment, by its own reading, the screen leaving it to the
    page while the page is in sight: at its first showing, at a store change, on "Check again", at a run's end; a
    design's result page opened or shut, or the page drawn again, reads nothing; and while a run is live nothing of the
    checks, the run history or a simulation set is read, whatever is shown, opened, pressed or worked out, the page
    showing what it read last."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.run.controller import controller
    from tests._fixtures import build_window, readings_of_a_run
    from tests._look_helpers import _settle
    from tests._runs import Clock, StandIn, at, controller_on, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        controller_on(tmp_path, Clock(at(8, 12, 4)))
        window = build_window()
        shown_off_screen(window, 1300, 820)
        window.go_to("inference", "prior")
        _settle()
        calls = readings_of_a_run(monkeypatch)
        page = window.part("inference").validate_panel

        def read() -> int:
            return calls.count("read_records")

        window.go_to("inference", "checks")
        _settle()
        assert read() == 1, "the page's first showing"
        calls.clear()
        page.open_check("pass_rule:bench")
        page.open_check(None)
        page.refresh_local_gates()
        window.part("inference").refresh_gates()
        assert read() == 0, "opening a design's result page or drawing the page read the checks"
        window._store_changed()
        assert read() == 1, "a store change with the page in sight"
        calls.clear()
        page.foot.check_again.click()
        assert read() == 1, "Check again"
        calls.clear()
        stand_in = StandIn(word="Inference")
        start_run(window.part("inference").tsnpe_panel, stand_in)
        window.go_to("inference", "prior")
        _settle()
        window.go_to("inference", "checks")
        _settle()
        shown = (page.headline.text(), page.headline_sentence.plain_text())
        page.open_check("pass_rule:bench")
        page.foot.check_again.click()
        page.read_facts()
        page.stale_store()
        window._store_changed()
        window.part("inference").read_checks()
        page.refresh_local_gates()
        _settle()
        assert calls == [], f"read while a run is live: {calls}"
        assert (page.headline.text(), page.headline_sentence.plain_text()) == shown
        stand_in.release()
        turn_until(app, lambda: not controller().is_live())
        _settle()
        assert read() == 1, "the run's end with the page in sight"
        window.hide()


# ── the fifth step, Inference ──
@contextlib.contextmanager
def _fifth_step(tmp_path, monkeypatch, *, narrowed=False, posterior=True):
    """Inference in a whole window in sight, off the screen, on the test's own clock and store: step 1 holding a draft
    of the typed model, its configuration on the model's own master bounds file and a real prior made for the model in
    use; a
    posterior on sets of recordings trained from that prior for the development experiment held unless ``posterior`` is
    False, narrowed with ``narrowed`` around the observation cell_a, of digest dddd...; every cell taken as fitting the
    bounds file; the bench experiments written to a folder of the test's own; the page read; both inference stages
    stand-in runs, and the observation a run returns read back from ``runs["observations"]``, by its id: (window,
    screen, page, the two stand-ins by the mode that starts each, with that map)."""
    from core import cli, config, experiments
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.refusals import Refusal
    from core.SBI import set_inference
    from tests._fixtures import TYPED_MODEL, set_posterior_record
    from tests._runs import StandIn
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    monkeypatch.setattr(cli, "validate_gt_file", lambda cfg, path: [])
    monkeypatch.setattr(config, "bench_experiments_folder", lambda model: tmp_path / "bench" / str(model).lower())
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window, screen, _first = _shown_first_step(tmp_path)
        cfg, prior = _typed_held(screen)
        held = None
        if posterior:
            shape, region, parents = {}, None, {}
            if narrowed:
                from tests._fixtures import set_region_dict
                parents = {"observation": _an_observation("cell_a")}
                shape = {"amortized": False, "region": set_region_dict(level=0.9, digest="d" * 16)}
                region = SimpleNamespace(observation_digest="d" * 16)
            ident = set_posterior_record(default_store(), cfg, prior=prior.id, name="retrain_posterior",
                                         experiment="development", parents=parents, **shape).id
            development = experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / "development.json")
            held = SimpleNamespace(kind="posterior", id=ident, name="retrain_posterior",
                                   manifest=default_store().get("posterior", ident), experiment=development,
                                   region=region)
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior, posterior=held)
        screen.refresh_gates()
        window.go_to("inference", "infer")
        page = screen.infer_panel
        runs = {"cell": StandIn(word="Inference"), "recordings": StandIn(word="Inference"), "observations": {},
                "read on the window's thread": []}
        monkeypatch.setattr(set_inference, "infer_cell_sets", runs["cell"])
        monkeypatch.setattr(set_inference, "infer_sets", runs["recordings"])

        def read_back(_store, _cfg, ref):
            import threading
            runs["read on the window's thread"].append(threading.current_thread() is threading.main_thread())
            if ref not in runs["observations"]:
                raise Refusal(f"no observation {ref!r} is in Records.", field="observation")
            return runs["observations"][ref]
        monkeypatch.setattr(set_inference, "load_set_observation", read_back)
        page.read_facts()
        yield window, screen, page, runs


def _shown(page) -> set:
    """The keys of the rows Inference stands on the page, but the names and the note."""
    return {key for key, row in page.form.rows.items() if row.is_shown()} - {"name", "observation_name", "note"}


def _ready(page, tmp_path, *, mode) -> None:
    """Every row of ``mode`` given: a cell file of the model in use, or a table of a spontaneous recording and one driven
    by a tone of 31.64 Hz, each 2 s at the frame interval the posterior was trained at; the observation named cell_b."""
    import numpy as np
    page.modes.set_value(mode)
    page.names.other_name.setText("cell_b")
    if mode == "cell":
        page.cell_picker.restore_key("master_spont_tier1.txt")
    elif not page.groups.drives():
        for stem, seed in (("quiet", 1), ("tone", 2)):
            np.save(tmp_path / f"{stem}.npy", 3.0 + np.random.default_rng(seed).normal(0.0, 0.5, 2000))
        page.groups.spontaneous.table.rows()[0].path.set_value(str(tmp_path / "quiet.npy"))
        drive = page.groups.add_drive(1)
        drive.frequencies[0].setText("31.64")
        drive.amplitudes[0].setText("2e-12")
        drive.table.rows()[0].path.set_value(str(tmp_path / "tone.npy"))
        page.every.setText("1")
    page.read_facts()


def _made(name="cell_b") -> tuple:
    """What a narrowing round's or today's inference's run returns, as stand-ins that say what a page reads of them: the
    observation ``name`` and the inference made on it."""
    return (SimpleNamespace(kind="observation", id="20261113T140000", name=name, manifest=None, path=None),
            SimpleNamespace(kind="inference", id="20261113T140001", name="", manifest=None, path=None, results={}))


def _an_inference(observation: str, *, name="", results=None):
    """What an inference's run on sets of recordings returns, as a stand-in that says what the page reads of it: its
    record, named ``name``, made on the observation ``observation`` (its id), holding ``results``."""
    return SimpleNamespace(kind="inference", id="20261113T150000", name=name, results=results or {},
                           manifest=SimpleNamespace(parents={"observation": observation}, created=None, figures=[]))


def _observation_read(made: str, name: str, *, digest=None):
    """The observation of id ``made`` an inference's run saved as ``name``, as the page reads it back: of sets of
    recordings, of digest ``digest``, its one recording spontaneous and 2 s long."""
    return SimpleNamespace(kind="observation", id=made, name=name, digest=digest,
                           manifest=SimpleNamespace(body={"mode": "sets"}, created=None, parents={}),
                           recordings=(SimpleNamespace(condition=None, length=2.0),))


def _run_ends(stand_in, payload=None) -> None:
    """The stand-in run ``stand_in`` returns ``payload`` (an inference made on no observation in Records, by default),
    and has ended."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    stand_in.release(_an_inference("20261113T140000") if payload is None else payload)
    turn_until(qt_app(), lambda: not controller().is_live(), 10.0)


def test_the_two_modes_never_mix_and_each_shows_its_own_rows(tmp_path, monkeypatch):
    """The two modes, both named at the top of the form: the recordings show the table, its frame interval and the
    saved experiments to fill it from, and a simulated cell its file and the design it is simulated at, each mode's rows
    alone. What one mode was given is never passed by the other: the recordings' call holds the experiment the table
    was saved as and each recording read, and no cell; a simulated cell's call the design and the cell, and no
    recording."""
    from core import config
    from core.SBI import set_inference
    from tests._fixtures import TYPED_MODEL
    with _fifth_step(tmp_path, monkeypatch) as (_window, screen, page, runs):
        assert [button.text() for button in page.modes.buttons.values()] == ["Your recordings", "A simulated cell"]
        assert page.form.rows["infer_mode"].label_text() == "Run on"
        page.modes.set_value("recordings")
        assert {"frame_interval", "recordings", "bench"} <= _shown(page) and not {"cell", "design"} & _shown(page)
        page.modes.set_value("cell")
        assert {"cell", "design"} <= _shown(page) and not {"frame_interval", "recordings", "bench"} & _shown(page)
        _ready(page, tmp_path, mode="recordings")
        page._main_clicked()
        assert runs["recordings"].started.wait(5), page.foot.reason.text()
        args, kwargs = runs["recordings"].calls[-1]
        assert args[:2] == (screen.session.cfg, screen.session.posterior), args
        assert args[2].name == "cell_b" and [type(one) for one in args[3]] == [set_inference.GivenRecording] * 2
        assert [str(one.path).rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for one in args[3]] == ["quiet.npy", "tone.npy"]
        assert "cell" not in kwargs and not any(str(arg).endswith(".txt") for arg in args), kwargs
        _run_ends(runs["recordings"])
        page.names.other_name.setText("cell_c")      # the run's end emptied the name its records now hold
        _ready(page, tmp_path, mode="cell")
        page.names.other_name.setText("cell_c")
        page.read_facts()
        page._main_clicked()
        assert runs["cell"].started.wait(5), page.foot.reason.text()
        args, kwargs = runs["cell"].calls[-1]
        assert args[2].name == "bench" and str(args[3]) == str(config.cells_folder(TYPED_MODEL)
                                                               / "master_spont_tier1.txt"), args
        assert not any("npy" in str(value) for value in (*args, *kwargs.values())), (args, kwargs)
        _run_ends(runs["cell"])


def test_with_no_posterior_the_start_says_why(tmp_path, monkeypatch):
    """With no posterior in use, either mode's start is greyed with the reason, a step a person can take."""
    with _fifth_step(tmp_path, monkeypatch, posterior=False) as (_window, _screen, page, _runs):
        for mode in ("recordings", "cell"):
            page.modes.set_value(mode)
            page.redraw()
            said = [(fact.kind, fact.sentence) for fact in page.facts_from_form()]
            assert ("lock", "Needs a posterior: train one in step 3, or load a saved one.") in said, said
            assert page.foot.reason.text().startswith("Cannot start yet: needs a posterior"), page.foot.reason.text()
            assert not page.foot.main_button.isEnabled()


def test_the_observation_must_be_named_and_the_inference_need_not_be(tmp_path, monkeypatch):
    """The observation an inference makes needs a name, as every record but an inference does: left blank it is said
    and greys the start; the inference's own name may stay blank. A name another observation holds is said under its
    row in the window's words once it has been read."""
    from tests._fixtures import qt_app as _qt_app
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, _runs):
        _ready(page, tmp_path, mode="cell")
        page.names.other_name.setText("")
        page.redraw()
        said = [(fact.kind, fact.sentence, fact.blocks) for fact in page.facts_from_form()]
        assert ("err", "Type a name for the observation.", "a name is needed") in said, said
        assert page.names.name_value() == "" and not any("inference" in sentence for _kind, sentence, _ in said)
        assert page.form.rows["name"].label_text() == "Name of the inference"
        assert page.form.rows["observation_name"].label_text() == "Name of the observation"
        _an_observation("cell_a")
        page.names.other_name.setText("cell_a")
        page.names.check_now()
        _qt_app().processEvents()
        line = page.form.rows["observation_name"].line
        assert (line.kind, line.words) == ("err", "The name 'cell_a' is taken by another observation. Choose another "
                                                  "name."), (line.kind, line.words)
        page.names.other_name.setText("cell_b")
        page.names.check_now()
        page.redraw()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()


@pytest.mark.parametrize("own", [True, False], ids=["its own model", "another model"])
def test_a_remembered_cell_is_chosen_again_only_for_the_model_it_is_a_cell_of(own, tmp_path, monkeypatch):
    """A cell file is remembered with the model it is a cell of, and chosen again only for that model: one remembered
    for the model in use is chosen in its list, the list of the model's own folder; one remembered for another model is
    not, though the folder holds a file of that name."""
    from core import config
    from core.gui import settings as st
    from core.gui.remembered import SET_CELL_KEY, SET_CELL_MODEL_KEY
    from tests._fixtures import TYPED_MODEL
    held = st.settings()
    held.setValue(SET_CELL_KEY, "master_weak.txt")
    held.setValue(SET_CELL_MODEL_KEY, TYPED_MODEL if own else "HOPF")
    held.sync()
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, _runs):
        combo = page.cell_picker.combo
        assert page.cell_picker.base_path == config.cells_folder(TYPED_MODEL)
        assert "master_weak.txt" in [combo.itemData(at) for at in range(combo.count())]
        assert page.cell_picker.key() == ("master_weak.txt" if own else ""), page.cell_picker.key()


def test_an_inference_on_recordings_is_handed_the_experiment_as_its_file_holds_it(tmp_path, monkeypatch):
    """The table of recordings is written as an experiment before an inference on it starts, and the run is handed that
    experiment read back from its file: the observation and the inference it writes then keep a copy of it."""
    from pathlib import Path
    from tests._fixtures import TYPED_MODEL
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
        _ready(page, tmp_path, mode="recordings")
        page._main_clicked()
        assert runs["recordings"].started.wait(5), page.foot.reason.text()
        (args, _kwargs), = runs["recordings"].calls
        made = args[2]
        written, = (tmp_path / "bench" / TYPED_MODEL.lower()).iterdir()
        assert made.file is not None and Path(made.file[0]) == written and made.file[1] == written.read_bytes()
        _run_ends(runs["recordings"])


def test_the_remembered_rows_are_written_when_an_inference_starts_and_never_at_closing(tmp_path, monkeypatch):
    """What an inference started with is written once its run has started, each key at that moment and at no other: the
    mode, the posterior in use, and a simulated cell's file with its model and the design, or the table's files and
    drives, and, with a posterior of several variables in use, the variables recorded; nothing as the form is filled in
    or a choice is made, and nothing at closing."""
    from PySide6.QtCore import QSettings
    from core.artifacts import default_store
    from tests._fixtures import TYPED_MODEL, two_variable_set_posterior
    from tests._runs import turn_until
    written = []
    kept = QSettings.setValue
    monkeypatch.setattr(QSettings, "setValue", lambda qs, key, value: (
        written.append(f"{qs.group()}/{key}" if qs.group() else key), kept(qs, key, value))[1])
    plans = [f"plans/last_used/{TYPED_MODEL.lower()}", f"plans/last_used_at/{TYPED_MODEL.lower()}"]
    with _fifth_step(tmp_path, monkeypatch) as (window, screen, page, runs):
        written.clear()
        _ready(page, tmp_path, mode="cell")
        assert written == [], "a choice of Inference was written as it was made"
        page._main_clicked()
        assert runs["cell"].started.wait(5), page.foot.reason.text()
        assert sorted(set(written)) == sorted(["inference_sets/infer/cell", "inference_sets/infer/cell_model",
                                               "inference_sets/infer/design", "inference_sets/infer/mode",
                                               "inference_sets/posterior", *plans]), written
        _run_ends(runs["cell"])
        written.clear()
        _ready(page, tmp_path, mode="recordings")
        page.names.other_name.setText("cell_c")
        page.read_facts()
        assert written == [], "a choice of Inference was written as it was made"
        page._main_clicked()
        assert runs["recordings"].started.wait(5), page.foot.reason.text()
        assert sorted(set(written)) == sorted(["inference_sets/infer/mode", "inference_sets/infer/recordings",
                                               "inference_sets/posterior", *plans]), written
        _run_ends(runs["recordings"])
        several, _experiment = two_variable_set_posterior(default_store(), screen.session.cfg,
                                                          screen.session.inf_prior)
        screen.session.posterior = several
        screen.refresh_gates()
        page.modes.set_value("cell")
        page.names.other_name.setText("cell_d")
        written.clear()
        page.variables.boxes["p"].setChecked(False)
        page.read_facts()
        assert written == [], "a tick of Inference was written as it was made"
        page._main_clicked()
        turn_until(qt_app(), lambda: len(runs["cell"].calls) == 2, 10.0)
        assert runs["cell"].calls[-1][1]["variables"] == ("x",), runs["cell"].calls[-1]
        assert sorted(set(written)) == sorted(["inference_sets/infer/cell", "inference_sets/infer/cell_model",
                                               "inference_sets/infer/design", "inference_sets/infer/mode",
                                               "inference_sets/infer/variables", "inference_sets/posterior",
                                               *plans]), written
        _run_ends(runs["cell"])
        written.clear()
        window._save_state()
        assert not [key for key in written if key.startswith("inference_sets/infer/")], written


def test_the_cell_check_runs_in_the_reading_and_never_while_a_run_is_live(tmp_path, monkeypatch):
    """The cell chosen is checked against the configuration in use by the page's reading alone: not as it is chosen,
    but 300 ms after, or at the next reading; while a run is live, never, the line saying so, and at the run's end,
    once."""
    from core import cli
    from core.gui.run.controller import controller
    from tests._runs import StandIn, start_run, turn_until
    checked = []
    real = cli.validate_gt_file
    with _fifth_step(tmp_path, monkeypatch) as (_window, screen, page, _runs):
        monkeypatch.setattr(cli, "validate_gt_file", lambda cfg, path: (checked.append(path), real(cfg, path))[1])
        page.modes.set_value("cell")
        page.cell_picker.restore_key("master_spont_tier1.txt")
        assert checked == [], "the cell was checked as it was chosen"
        page.read_timer.timeout.emit()
        assert [path.endswith("master_spont_tier1.txt") for path in checked] == [True], checked
        stand_in = StandIn(word="Other run")
        start_run(screen.prior_panel, stand_in)
        page.cell_picker.restore_key("master_weak.txt")
        page.read_timer.timeout.emit()
        page.read_facts()
        page.foot.check_again.click()
        assert len(checked) == 1, "the cell was checked while a run was live"
        stand_in.release()
        turn_until(qt_app(), lambda: not controller().is_live(), 10.0)
        assert len(checked) == 2 and checked[-1].endswith("master_weak.txt"), checked


def _summary(page, *, truth=True) -> list:
    """An inference's estimates, as its record holds them, of the first three parameters the configuration in use gives
    a unit, the true value of each beside it with ``truth``, and an assumed input."""
    names = list(page._units())[:3]
    assert len(names) == 3, f"the configuration in use gives too few parameters a unit: {page._units()}"
    made = [{"name": name, "q05": 0.11 * at, "median": 0.2345 * at, "q95": 0.4 * at, **({"truth": 0.2 * at}
                                                                                        if truth else {})}
            for at, name in enumerate(names, start=1)]
    return made + [{"name": "T", "q05": 290.0, "median": 300.0, "q95": 310.0, "assumed": True,
                    **({"truth": 300.0} if truth else {})}]


def _inferred(page, runs, tmp_path, *, mode="cell", observation="cell_b", saved_as="cell_b", truth=True, digest=None,
              summary=None):
    """Run an inference on ``page`` in ``mode`` to its end, its stand-in run returning an inference saved as retrain_inf
    on an observation saved as ``saved_as`` (asked ``observation``) of digest ``digest``, whose record holds ``summary``
    (the page's own, the truth with ``truth``, by default) and its one recording read inside what the training saw. The
    observation's id. The observation saved is one on sets of recordings, as the inference on them saves one."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import write_set_observation
    from tests._runs import turn_until
    _ready(page, tmp_path, mode=mode)
    page.names.other_name.setText(observation)
    page.names.name.setText("retrain_inf")
    page.read_facts()
    stand_in = runs[mode]
    page._main_clicked()
    assert stand_in.started.wait(5), page.foot.reason.text()
    made = write_set_observation(default_store(), page.session.cfg, name=saved_as or "unnamed_made_here",
                                 digest=digest or "0123456789abcdef")        # the observation the stage saves
    runs["observations"][made] = _observation_read(made, saved_as, digest=digest)
    results = {"posterior_summary": _summary(page, truth=truth) if summary is None else summary, "n_samples": 1000,
               "recordings": [{"recording": 1, "outside": False, "past_range": []}]}
    stand_in.release(_an_inference(made, name="retrain_inf", results=results))
    turn_until(qt_app(), lambda: not controller().is_live(), 10.0)
    return made


def test_the_result_names_each_parameters_values_with_units_and_the_true_value(tmp_path, monkeypatch):
    """After a simulated cell's inference the page says its result, read from its records once the run is over: a ruled
    table of each parameter's 5 %, median and 95 % values in the record's order, an assumed input marked so, the unit of
    each from the configuration in use, and the value the cell was simulated with; each recording read against what the
    training saw; and what was saved. The observation comes into use, read back by the run on its own thread, never on
    the window's, and its predictive check is offered beneath."""
    from core.gui.step_facts import CHECK_OBSERVATION_WORDS
    with _fifth_step(tmp_path, monkeypatch) as (_window, screen, page, runs):
        _inferred(page, runs, tmp_path)
        assert runs["read on the window's thread"] == [False], "the observation was read back on the window's thread"
        table = page.result.table_words()
        units = page._units()
        names = [one["name"] for one in _summary(page)]
        assert table.columns == ("Parameter", "5 %", "Median", "95 %", "Unit", "True value")
        assert [row[0] for row in table.rows] == [*names[:3], "T (assumed input)"], table.rows
        assert table.rows[0][1:4] == ("0.11", "0.2345", "0.4") and table.rows[0][5] == "0.2", table.rows
        assert [row[4] for row in table.rows] == [units[name] for name in names[:3]] + [units.get("T", "")]
        assert any(row[4] for row in table.rows), "no unit is said: nothing is tested"
        assert table.right == frozenset({1, 2, 3, 5})
        assert page.result.pictures == []
        assert [(fact.kind, fact.sentence) for fact in page.result.sentences()][0] == (
            "fine", "Recording 1 (spontaneous, 2 s): inside what the training saw.")
        assert page.result.sentences()[-1].sentence.startswith("Saved as the inference retrain_inf and the observation")
        assert [step.words for step in page.result.next_steps()] == ["Narrow around this observation",
                                                                    "Run another inference"]
        assert not page.result.isHidden() and page.check_button.isVisibleTo(page)
        assert page.check_button.text() == CHECK_OBSERVATION_WORDS
        assert getattr(screen.session.observation, "name", None) == "cell_b"


#: A parameter named by one long word, which a result's table keeps whole: the table scrolls sideways in its block at
#: the window's least size.
_LONG_NAMED = {"name": "the_ratio_of_the_bundles_stiffness_to_its_drag_at_the_lowest_frequency_the_drive_reaches",
               "q05": 1.0, "median": 2.0, "q95": 3.0, "assumed": False}

#: An inference's estimates, as its record holds them, of short names that fit the block at the window's least size.
_SHORT = [{"name": "k", "q05": 0.11, "median": 0.2345, "q95": 0.4},
          {"name": "x_scale", "q05": 20.0, "median": 30.5, "q95": 41.0}]


@pytest.mark.parametrize("factor", [1.0, 1.5])
@pytest.mark.parametrize("wide", [False, True], ids=["fits", "scrolls sideways"])
def test_the_results_table_block_is_a_stop_of_the_tab_key_where_the_page_is_read(wide, factor, tmp_path, monkeypatch):
    """At the window's least size, at both text sizes, the block the result's table stands in, made after the page set
    the Tab key's order, has its place in that order where the page is read, before the result's next steps and the
    foot, whether its table fits it or scrolls sideways in it; while it scrolls, the Tab key stops on it there."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from core.gui import design
    from tests._look_helpers import _settle, text_size
    from tests._window_helpers import in_front
    with text_size(factor), _fifth_step(tmp_path, monkeypatch) as (window, _screen, page, runs):
        _inferred(page, runs, tmp_path, summary=[*_SHORT, _LONG_NAMED] if wide else _SHORT)
        window.resize(design.scaled(900), design.scaled(600))
        _settle()
        block, after = page.result.table_block, page.result.next_buttons[0]
        assert block.scrolls() is wide, (factor, "the table does not stand as this case says")
        chain, at = [], page.help_button.nextInFocusChain()
        while at is not page.help_button and len(chain) < 2000:
            chain.append(at)
            at = at.nextInFocusChain()
        foot = [page.foot.facts.scroller, *page.foot.stops()]
        assert chain.index(block) < chain.index(after) < min(chain.index(stop) for stop in foot), (
            "the table's block stands out of the page's order")
        walked = []
        with in_front(window):
            page.help_button.setFocus(Qt.TabFocusReason)
            for _ in range(80):
                QTest.keyClick(QApplication.focusWidget(), Qt.Key_Tab)
                _settle()
                if QApplication.focusWidget() in walked:
                    break
                walked.append(QApplication.focusWidget())
        reached = [walked.index(stop) for stop in foot if stop in walked]
        assert (block in walked) is wide and after in walked and reached, [type(stop).__name__ for stop in walked]
        assert (not wide or walked.index(block) < walked.index(after)) and walked.index(after) < min(reached), (
            factor, [type(stop).__name__ for stop in walked])


def test_an_observation_saved_without_the_name_it_was_asked_is_said_so(tmp_path, monkeypatch):
    """Recordings carry no truth, so the result's table has no column for it; and an observation saved without the name
    it was asked, another record having taken that name while the run went, is said so."""
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
        _inferred(page, runs, tmp_path, mode="recordings", observation="cell_b", saved_as="", truth=False)
        assert page.result.table_words().columns == ("Parameter", "5 %", "Median", "95 %", "Unit")
        said = [(fact.kind, fact.sentence) for fact in page.result.sentences()]
        assert said[-1] == ("warn", "It was saved without its name: 'cell_b' was taken while the run was going."), said
        assert said[-2][1].startswith("Saved as the inference retrain_inf and the observation Unnamed observation"), said


def test_narrow_around_this_observation_opens_the_round(tmp_path, monkeypatch):
    """"Narrow around this observation" opens the narrowing round with the observation just made chosen in its list,
    another observation listed before it; nothing is applied and no run starts. "Run another inference" stays on the
    page, its result, its names and its note emptied, and the check beneath the result put away."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import write_set_observation
    with _fifth_step(tmp_path, monkeypatch) as (window, screen, page, runs):
        write_set_observation(default_store(), screen.session.cfg, name="cell_a")
        made = _inferred(page, runs, tmp_path)
        held = (screen.session.cfg, screen.session.inf_prior, screen.session.posterior, screen.session.observation)
        calls = len(runs["cell"].calls)
        page.result.next_buttons[0].click()
        assert window.current_place() == ("inference", "narrowing")
        assert screen.tsnpe_panel.obs_picker.key() == made, "the observation just made is not chosen on the round"
        assert (screen.session.cfg, screen.session.inf_prior, screen.session.posterior,
                screen.session.observation) == held, "the round's opening changed what is in use"
        assert not controller().is_live() and len(runs["cell"].calls) == calls
        window.go_to("inference", "infer")
        page.names.note.setText("a note")
        page.result.next_buttons[1].click()
        assert window.current_place() == ("inference", "infer") and page.result.isHidden()
        assert (page.names.name_value(), page.names.other_value(), page.names.note_value()) == ("", "", "")
        assert not page.check_button.isVisibleTo(page)


@pytest.mark.parametrize("narrowed, digest, offered", [
    (True, "e" * 16, ("Run another inference",)),
    (True, "d" * 16, ("Narrow around this observation", "Run another inference")),
    (False, "e" * 16, ("Narrow around this observation", "Run another inference"))],
    ids=["narrowed around another observation", "narrowed around this observation", "not narrowed"])
def test_narrow_around_this_observation_is_offered_only_where_the_round_can_use_it(narrowed, digest, offered, tmp_path,
                                                                                     monkeypatch):
    """An inference's result offers "Narrow around this observation" only where the narrowing round can be run around
    that observation, by the rule the round greys its list of observations by: with a posterior no narrowing round made,
    or one narrowed around this same observation, by its digest; after an inference with a posterior narrowed around
    another, "Run another inference" alone."""
    with _fifth_step(tmp_path, monkeypatch, narrowed=narrowed) as (_window, _screen, page, runs):
        choose(monkeypatch, words="Run inference anyway")
        _inferred(page, runs, tmp_path, digest=digest)
        assert tuple(step.words for step in page.result.next_steps()) == offered, page.result.next_steps()


def test_an_inference_that_returns_its_records_empties_the_names_and_the_note_it_was_handed(tmp_path, monkeypatch):
    """When an inference returns its records, the names (the inference's and the observation's) and the note its run was
    handed are emptied, as the Training step's are at its run's end, so that the next inference is not stopped by a name
    its own records now hold; a field whose words changed while the run went keeps what was typed since. The result
    stays on the page until a next step is pressed."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
        _ready(page, tmp_path, mode="cell")
        page.names.name.setText("retrain_inf")
        page.names.note.setText("a note")
        page.read_facts()
        stand_in = runs["cell"]
        page._main_clicked()
        assert stand_in.started.wait(5), page.foot.reason.text()
        page.names.note.setText("another note")                    # typed while the run went
        made = _an_observation("cell_b")                            # the observation the stage saves
        runs["observations"][made] = _observation_read(made, "cell_b")
        stand_in.release(_an_inference(made, name="retrain_inf", results={"posterior_summary": _summary(page)}))
        turn_until(qt_app(), lambda: not controller().is_live(), 10.0)
        assert (page.names.name_value(), page.names.other_value(), page.names.note.text()) == (
            "", "", "another note"), "the names the run was handed still stand, or the note typed since went"
        assert not page.result.isHidden() and page.result.next_steps()[-1].words == "Run another inference"
        page.read_facts()
        assert "taken" not in page.foot.reason.text(), page.foot.reason.text()


@pytest.mark.parametrize("end", ["stopped", "failed", "stopped, another name typed since"])
def test_an_inference_that_ends_once_its_observation_is_saved_empties_that_name(end, tmp_path, monkeypatch):
    """An inference stopped, or failed, once its observation was saved under the name it was handed: the observation's
    name is emptied, since that observation holds it now and the next press would be refused for it, unless another
    name was typed there while the run went, which stands; the inference's name and the note, which no record holds,
    stand as typed."""
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
        _ready(page, tmp_path, mode="cell")                         # the observation named cell_b
        page.names.name.setText("retrain_inf")
        page.names.note.setText("a note")
        page.read_facts()
        page._main_clicked()
        assert runs["cell"].started.wait(5), page.foot.reason.text()
        if end.endswith("typed since"):
            page.names.other_name.setText("cell_c")
        _an_observation("cell_b")                                   # the observation the stage saved
        if end == "failed":
            runs["cell"].fail(RuntimeError("the sampler found no finite value"))
        else:
            controller().request_stop()
        turn_until(qt_app(), lambda: not controller().is_live(), 10.0)
        assert (page.names.other_value(), page.names.name_value(), page.names.note.text()) == (
            "cell_c" if end.endswith("typed since") else "", "retrain_inf", "a note"), (
            "the observation's name, now taken, still stands, or another name went")
        page.read_facts()
        assert "taken" not in page.foot.reason.text(), page.foot.reason.text()


def test_an_inference_name_taken_meanwhile_empties_the_observations_name_and_says_why(tmp_path, monkeypatch):
    """An inference whose own name another inference took while the run went is refused once its observation is saved:
    the run's page says the refusal, and Inference empties the observation's name, which that observation now holds, and
    says under what is in use that the observation was saved and the inference needs another name."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from tests._fixtures import _master_cfg
    from tests._runs import turn_until
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
        _ready(page, tmp_path, mode="cell")
        page.names.name.setText("retrain_inf")
        page.read_facts()
        page._main_clicked()
        assert runs["cell"].started.wait(5), page.foot.reason.text()
        _an_observation("cell_b")                                   # the observation the stage saved
        with default_store().create("inference", _master_cfg(), name="retrain_inf") as writer:
            writer.body = {"results": {}}                           # the inference another program saved meanwhile
        runs["cell"].fail(Refusal("an inference named 'retrain_inf' already exists; rename or delete it first",
                                  field="name"))
        turn_until(qt_app(), lambda: not controller().is_live(), 10.0)
        assert page.names.other_value() == "", "the observation's name, now taken, still stands"
        said = page.in_use.said
        assert not said.isHidden() and said.sentence.plain_text() == (
            "Attention. The observation was saved as cell_b; give the inference another name."), (
            said.sentence.plain_text())
        assert page.names.name_value() == "retrain_inf"


# ── the sixth step, the narrowing round ──
@contextlib.contextmanager
def _sixth_step(tmp_path, monkeypatch, *, narrowed=False, members=0):
    """The narrowing round in a whole window in sight, off the screen, on the test's own clock and store: step 1 holding
    a draft of the typed model, its configuration on the model's own master bounds file and a real prior made for the
    model in use; two observations on sets of recordings, cell_a and cell_b, of other digests; a posterior on sets of recordings
    trained with that prior held, the average of ``members`` trainings (none: a training of its own), narrowed around
    cell_a with ``narrowed``; the observation read at the press a stand-in of the one chosen; the round's stage a
    stand-in run; the page read: (window, screen, page, the stand-in run, the observations' ids by name)."""
    from core import cli, config
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.SBI import set_inference, set_rounds
    from tests._fixtures import experiment_trained_for, write_set_observation
    from tests._runs import StandIn
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window, screen, _first = _shown_first_step(tmp_path)
        cfg, prior = _typed_held(screen)
        made = {name: write_set_observation(default_store(), cfg, name=name, digest=mark * 16)
                for name, mark in (("cell_a", "a"), ("cell_b", "b"))}
        posterior = SimpleNamespace(
            kind="posterior", id="20261003T031200", name="retrain_posterior", experiment=experiment_trained_for(),
            members=tuple(f"2026100{at}T031200" for at in range(1, members + 1)),
            region=SimpleNamespace(observation_digest="a" * 16) if narrowed else None,
            manifest=SimpleNamespace(parents={"prior": prior.id, "observation": made["cell_a"] if narrowed else None},
                                     body={"mode": "sets", "experiment": "development", "amortized": not narrowed},
                                     config={}, created="2026-10-03T03:12:00+00:00"))
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior, posterior=posterior)
        screen.refresh_gates()
        window.go_to("inference", "narrowing")
        page = screen.tsnpe_panel
        run = StandIn(word="Narrowing round")
        monkeypatch.setattr(set_rounds, "round_sets", run)
        monkeypatch.setattr(set_inference, "load_set_observation", lambda store, cfg, ref: SimpleNamespace(
            kind="observation", id=ref, name=store.get("observation", ref).name))
        page.read_facts()
        yield window, screen, page, run, made


def _ready_round(page, made, name="retrain_round1", observation="cell_a") -> None:
    page.obs_picker.restore_key(made[observation])
    page.names.name.setText(name)
    page.read_facts()


def _round_ends(run, payload=None) -> None:
    from core.gui.run.controller import controller
    from tests._runs import turn_until
    run.release(payload if payload is not None else _round_posterior())
    turn_until(qt_app(), lambda: not controller().is_live(), 10.0)


def _round_posterior(ident="20261113T160000"):
    """What a round around cell_a returns, as a stand-in that says what the pages read of a posterior on sets of
    recordings from a narrowing round: one training of its own, narrowed around cell_a's digest."""
    from tests._fixtures import experiment_trained_for
    return SimpleNamespace(kind="posterior", id=ident, name="retrain_round1", members=(),
                           experiment=experiment_trained_for(),
                           region=SimpleNamespace(observation_digest="a" * 16),
                           manifest=SimpleNamespace(parents={}, body={"mode": "sets", "experiment": "development",
                                                                      "amortized": False},
                                                    config={}, created="2026-11-13T16:00:00+00:00"))


def test_the_round_lists_the_observations_of_the_model_in_use_alone(tmp_path, monkeypatch):
    """With another model's configuration in use (the typed model's under Hopf's name) beside the typed model's
    observations on sets of recordings none of them is listed, an observation of another model being of no use to the
    round, and none is on offer; back to the typed model's, they are listed again, its name compared case aside as
    a resume compares it; with no configuration in use, every observation on sets of recordings is."""
    from dataclasses import replace
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, _run, made):
        hopf = replace(screen.session.cfg, model="HOPF")
        def listed():
            combo = page.obs_picker.combo
            return {combo.itemData(at) for at in range(combo.count())} - {None}

        assert listed() == set(made.values()) and page.observation_on_offer()
        typed = screen.session.cfg
        screen.session.cfg = hopf
        screen.refresh_gates()
        page.read_facts()
        assert listed() == set() and not page.observation_on_offer()
        screen.session.cfg = typed
        screen.refresh_gates()
        page.read_facts()
        assert listed() == set(made.values())
        screen.session.cfg = replace(typed, model=typed.model.lower())
        page.read_facts()
        assert listed() == set(made.values()), "the model's name was compared with its case"
        screen.session.cfg = None
        page.read_facts()
        assert listed() == set(made.values())


@pytest.mark.parametrize("prior", ["in Records", "no longer in Records"])
def test_the_round_asks_for_the_posteriors_own_prior_only_while_it_can_be_loaded(prior, tmp_path, monkeypatch):
    """A posterior in use trained with a prior other than the one in use blocks the round: while that prior is in
    Records, the round names it and asks for it to be loaded in step 2; once it is no longer there, a sentence of its
    own says so and asks for nothing that cannot be loaded."""
    from core.artifacts import default_store
    from tests._fixtures import _master_cfg, _prior_artifact
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, _run, _made):
        older = _prior_artifact(default_store(), _master_cfg(), name="older_prior", seed=5).id
        screen.session.posterior.manifest.parents["prior"] = older
        if prior == "no longer in Records":
            default_store().delete("prior", older, force=True)
        page.read_facts()
        said = [(fact.kind, fact.sentence) for fact in page.facts_from_form()]
        want = {"in Records": "This posterior was trained with older_prior; the prior in use is retrain_prior. Load "
                              "older_prior in step 2.",
                "no longer in Records": "This posterior was trained with a prior no longer in Records; the prior in "
                                        "use is retrain_prior. A narrowing round refuses this pair."}[prior]
        assert ("err", want) in said, said
        assert page.foot.reason.text().startswith("Cannot start yet:") and not page.foot.main_button.isEnabled()


def test_the_round_passes_the_settings_it_shows(tmp_path, monkeypatch):
    """The round hands its stage the region's level and directions and each training's sizes the page shows, each as an
    argument, at their usual values as typed ones, so that what is on the page is what trains; a seed drawn when none is
    typed, so that its record names the one it ran with, and the typed one when one is; and never the trainings, which
    are the posterior in use's own."""
    from core.gui import set_readings
    from tests._runs import turn_until
    with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, run, made):
        _ready_round(page, made)
        page._main_clicked()
        assert run.started.wait(5), page.foot.reason.text()
        args, kwargs = run.calls[-1]
        assert args[3].id == made["cell_a"] and args[1] is _screen.session.posterior, args
        handed = {key: kwargs.get(key) for key in ("hpd_level", "n_directions", "wall_s", "pass_rows",
                                                   "validation_rows", "max_passes", "device", "if_name_taken", "name")}
        assert handed == {"hpd_level": 0.999, "n_directions": 5, "wall_s": set_readings.WALL_S,
                          "pass_rows": set_readings.PASS_ROWS, "validation_rows": set_readings.VALIDATION_ROWS,
                          "max_passes": set_readings.MAX_PASSES, "device": "cuda", "if_name_taken": "unnamed",
                          "name": "retrain_round1"}, handed
        assert isinstance(kwargs["seed"], int) and "trainings" not in kwargs, kwargs
        _round_ends(run)
        page.form.rows["pass_rows"].widget.setText("4096")
        page.form.rows["max_passes"].widget.setText("30")
        page.form.rows["seed"].widget.setText("7")
        page.names.name.setText("retrain_round2")
        count = len(run.calls)
        page._main_clicked()
        turn_until(qt_app(), lambda: len(run.calls) > count, 5.0)
        _args, kwargs = run.calls[-1]
        assert (kwargs["pass_rows"], kwargs["max_passes"], kwargs["seed"]) == (4096, 30, 7)
        _round_ends(run)


@pytest.mark.parametrize("step", ["Inference", "the narrowing round"])
def test_no_widget_an_inferences_or_a_rounds_run_end_makes_is_shown_as_a_window_of_its_own(step, tmp_path,
                                                                                           monkeypatch):
    """STANDING, beside the builders' guard and the Checks page's. What Inference makes from its run's press to the
    run's end, its result read from an inference's records with its estimates and its figures, and what the narrowing
    round makes from its press to its run's end, its result read from the round's posterior, is made inside the page:
    none is shown as a window of its own but the window itself and the questions the dialogs' guard records, what the
    run's end asks the event loop to do later included."""
    from tests._look_helpers import _settle
    from tests._window_helpers import windows_of_their_own
    if step == "Inference":
        with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
            with windows_of_their_own(monkeypatch) as shown:
                _inferred(page, runs, tmp_path)
                _settle()                                    # what the run's end asked for later has had its turn
            made = (page.result.table_words() is not None, len(page.result.sentences()) > 0)
    else:
        with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, run, made):
            _ready_round(page, made)
            with windows_of_their_own(monkeypatch) as shown:
                page._main_clicked()
                assert run.started.wait(5), page.foot.reason.text()
                _round_ends(run)
                _settle()                                    # what the run's end asked for later has had its turn
            made = (len(page.result.sentences()) > 0, len(page.result.next_steps()) == 2)
    assert made == (True, True), f"the run's end made no result: nothing is tested ({made})"
    assert shown == [], f"{len(shown)} widgets were shown as windows of their own: {shown}"


def test_a_region_level_below_the_engines_warning_is_said_before_the_run(tmp_path, monkeypatch):
    """A region level below the engine's warning is said under it before the run, and greys nothing: narrowing that
    tight removes part of the prior for good. The page's threshold is the engine's default less its margin."""
    from core.gui.step_facts import REGION_WARN_BELOW
    from core.SBI import truncate
    assert REGION_WARN_BELOW == round(truncate.DEFAULT_HPD - 0.009, 6)
    with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, _run, made):
        _ready_round(page, made)
        row = page.form.rows["hpd_level"]
        row.widget.setText("0.95")
        page.redraw()
        assert (row.line.kind, row.line.words) == ("warn", "Tighter than 0.99. Narrowing removes part of the prior for "
                                                           "good; no later round gets it back.")
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        row.widget.setText("0.995")
        page.redraw()
        assert not row.line.says()


def test_the_rounds_sizes_are_held_to_the_rules_of_a_training(tmp_path, monkeypatch):
    """The sizes of each training a round trains are held to the rules the Training step's are: a value out of rule
    says, under its row, the line the rule of a training's sizes gives in the row's own words."""
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from core.gui.step_facts import set_row_problem
    from tests._fixtures import code_only
    assert "set_row_problem" in code_only(TSNPEPanel._row_problem)
    with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, _run, _made):
        for key in ("pass_rows", "validation_rows", "max_passes"):
            row = page.form.rows[key]
            row.widget.setText("0")
            page.redraw()
            expected = set_row_problem(key, row.value(), label=row.label_text(), reading=row.reading())
            assert expected and row.line.words == expected[0], (key, row.line.words, expected)
            row.widget.setText(str(row.usual()))
            page.redraw()
            assert not row.line.says(), (key, row.line.words)


def test_a_new_observation_moves_the_list_and_says_so(tmp_path, monkeypatch):
    """An observation an inference makes moves the round's list to it once that run has ended, never while it is live;
    the line under the list says which it replaced, through every later reading, and goes once the person picks
    another observation."""
    from tests._runs import StandIn, start_run
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, _run, made):
        page.obs_picker.restore_key(made["cell_a"])
        stand_in = StandIn(word="Inference")
        start_run(screen.infer_panel, stand_in)
        screen.take_observation(SimpleNamespace(kind="observation", id=made["cell_b"], name="cell_b", manifest=None))
        page.redraw()
        assert page.obs_picker.key() == made["cell_a"], "the list moved while a run was live"
        _round_ends(stand_in, payload=object())
        assert page.obs_picker.key() == made["cell_b"]
        line = page.form.rows["observation"].line
        assert (line.kind, line.words) == ("warn", "Changed to the observation just made, cell_b. Before: cell_a.")
        page.read_facts()
        assert page.form.rows["observation"].line.words.startswith("Changed to"), "a reading took the line away"
        page.obs_picker.combo.setCurrentIndex(page.obs_picker.combo.findData(made["cell_a"]))
        page.redraw()
        assert not page.form.rows["observation"].line.says(), "the line outlived the person's own pick"


def test_the_observations_a_narrowed_posterior_cannot_use_are_greyed_with_their_reason(tmp_path, monkeypatch):
    """With a posterior narrowed around cell_a in use, cell_b, of another digest, is listed greyed with why, and chosen
    all the same it is said under the list and greys the start; cell_a stays choosable, with the list's own tip, so one
    is on offer. The rows are read through the list's own data, no item of it held."""
    from PySide6.QtCore import Qt
    with _sixth_step(tmp_path, monkeypatch, narrowed=True) as (_window, _screen, page, _run, made):
        combo = page.obs_picker.combo
        at_b, at_a = combo.findData(made["cell_b"]), combo.findData(made["cell_a"])

        def choosable(at):
            return bool(combo.model().flags(combo.model().index(at, 0)) & Qt.ItemFlag.ItemIsEnabled)

        assert not choosable(at_b) and combo.itemData(at_b, Qt.ItemDataRole.ToolTipRole) == (
            "Cannot be used: this posterior was narrowed around another observation.")
        assert choosable(at_a) and combo.itemData(at_a, Qt.ItemDataRole.ToolTipRole).startswith(made["cell_a"]), (
            "the list's own tip of a usable row was taken away")
        assert page.observation_on_offer()
        combo.setCurrentIndex(at_b)
        page.names.name.setText("retrain_round1")
        page.redraw()
        line = page.form.rows["observation"].line
        assert (line.kind, line.words) == ("err", "Cannot be used: this posterior was narrowed around another "
                                                  "observation.")
        assert page.foot.reason.text().startswith("Cannot start yet: the observation cannot be used")


def test_the_step_six_mark_follows_the_rounds_held_reading(tmp_path, monkeypatch):
    """Step 6 can start only while its list holds an observation the posterior in use can be drawn around, as the
    round's own reading found them: with a posterior narrowed around an observation none listed is, it cannot."""
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, _run, _made):
        assert page.observation_on_offer() and screen.step_states()[5].can_start
        screen.session.posterior.region = SimpleNamespace(observation_digest="f" * 16)
        page.read_facts()
        screen.recompute_states()
        assert not page.observation_on_offer() and not screen.step_states()[5].can_start


def test_narrow_around_this_observation_selects_it_on_the_round(tmp_path, monkeypatch):
    """A next step that carries an observation opens the round with that observation chosen in its list, the step shown
    as it takes it; nothing is asked, nothing applied, and no run starts."""
    from core.gui.run.controller import controller
    with _sixth_step(tmp_path, monkeypatch) as (window, screen, page, run, made):
        page.obs_picker.restore_key(made["cell_a"])
        window.go_to("inference", "infer")
        forget_asked()
        held = (screen.session.cfg, screen.session.inf_prior, screen.session.posterior, screen.session.observation)
        screen.open_with("narrowing", {"observation": made["cell_b"]})
        assert window.current_place() == ("inference", "narrowing") and page.obs_picker.key() == made["cell_b"]
        assert all_asked() == [] and not controller().is_live() and run.calls == []
        assert (screen.session.cfg, screen.session.inf_prior, screen.session.posterior,
                screen.session.observation) == held


def test_a_new_posterior_keeps_the_observation_and_a_new_prior_lets_it_go(tmp_path, monkeypatch):
    """The observation is the posterior's data, not its product: a posterior that comes into use keeps the observation in
    use, and step 5 stays done; a prior that comes into use lets it go, with the posterior."""
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, _page, _run, made):
        observation = SimpleNamespace(kind="observation", id=made["cell_a"], name="cell_a", manifest=None)
        screen.take_observation(observation)
        screen.take_posterior(_round_posterior())
        assert screen.session.observation is observation and screen.step_states()[4].done
        screen.take_prior(screen.session.cfg, screen.session.inf_prior)
        assert screen.session.observation is None and screen.session.posterior is None


def test_the_rounds_run_hands_its_history_plain_settings(tmp_path, monkeypatch):
    """The round's run hands its history what it was started with as names and numbers alone: the model and the
    experiment step 1 holds, the prior, the posterior it is drawn from and the observation by their ids, the region's
    level and directions, the trainings, the name, the note, the seed and a row for each setting of the round."""
    import json
    from core.gui.panels.inference.tsnpe_tab import PLAN_ROWS
    from core.gui.run.controller import controller
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, run, made):
        _ready_round(page, made)
        page._main_clicked()
        assert run.started.wait(5), page.foot.reason.text()
        held = controller().model.spec.settings
        json.dumps(held)
        assert {key: held[key] for key in ("model", "experiment", "prior", "parent_posterior", "observation", "level",
                                           "directions", "trainings", "name")} == {
            "model": TYPED_MODEL, "experiment": "development", "prior": screen.session.inf_prior.id,
            "parent_posterior": "20261003T031200", "observation": made["cell_a"], "level": 0.999, "directions": 5,
            "trainings": 1, "name": "retrain_round1"}, held
        assert isinstance(held["seed"], int), held
        assert [row["name"] for row in held["rows"]] == list(PLAN_ROWS) == [
            "hpd_level", "n_directions", "wall_s", "pass_rows", "validation_rows", "max_passes"]
        _round_ends(run)


def test_the_round_rereads_its_lists_at_run_ended_and_never_while_live(tmp_path, monkeypatch):
    """While a run is live the round reads nothing: neither the observations' digests nor anything a run may write; at
    its end, in sight, it reads once."""
    from core.gui.panels.inference import tsnpe_tab
    from tests._fixtures import readings_of_a_run
    from tests._runs import StandIn, start_run
    with _sixth_step(tmp_path, monkeypatch, narrowed=True) as (_window, screen, page, _run, _made):
        read = []
        real = tsnpe_tab.observation_digests
        monkeypatch.setattr(tsnpe_tab, "observation_digests", lambda store: (read.append(1), real(store))[1])
        stand_in = StandIn(word="Other run")
        start_run(screen.prior_panel, stand_in)
        calls = readings_of_a_run(monkeypatch)
        page.read_facts()
        page.foot.check_again.click()
        page.redraw()
        screen.refresh_gates()
        assert (read, calls) == ([], []), (read, calls)
        _round_ends(stand_in, payload=object())
        assert len(read) == 1, read


def test_the_controller_publishes_the_idle_state_before_the_run_ends(tmp_path, monkeypatch):
    """STANDING. As a run ends the controller says first that no run is live, then that the run has ended: a page's
    reading at the run's end, as the round's is, finds no run live. ``status_changed`` with a status not live comes
    before ``run_ended``, and a listener of ``run_ended`` reads ``is_live()`` False."""
    from core.gui.run.controller import controller
    from tests._runs import StandIn, start_run
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, _page, _run, _made):
        heard = []
        held = controller()

        def status(status):
            heard.append(("status", status.live))

        def ended(_status):
            heard.append(("ended", held.is_live()))

        held.status_changed.connect(status)
        held.run_ended.connect(ended)
        try:
            stand_in = StandIn(word="Other run")
            start_run(screen.prior_panel, stand_in)
            _round_ends(stand_in, payload=object())
        finally:                             # the process's one run controller is left with the listeners it had
            held.status_changed.disconnect(status)
            held.run_ended.disconnect(ended)
        at = heard.index(("ended", False))
        assert heard[at - 1] == ("status", False), heard


def test_the_round_says_its_result_and_offers_check_this_posterior(tmp_path, monkeypatch):
    """Once its run has ended the round says its posterior is in use from step 3 on, narrowed around its observation;
    that the posterior it came from stays in Records; and offers to check the new posterior or run an inference on the
    same observation. The round's posterior is in use."""
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, run, made):
        _ready_round(page, made)
        page._main_clicked()
        assert run.started.wait(5), page.foot.reason.text()
        result = _round_posterior()
        _round_ends(run, result)
        assert [(fact.kind, fact.sentence) for fact in page.result.sentences()] == [
            ("info", "In use from step 3 on: retrain_round1, narrowed around cell_a."),
            ("info", "The posterior it came from, retrain_posterior, stays in Records; load it in step 3 to go back.")]
        assert [(step.words, step.step) for step in page.result.next_steps()] == [
            ("Check this posterior", "checks"), ("Run inference on the same observation", "infer")]
        assert screen.session.posterior is result


def test_the_rounds_result_says_where_the_truth_of_a_simulated_observation_lies(tmp_path, monkeypatch):
    """A round around an observation simulated from a cell records where the truth lies along each direction narrowed: its
    result says that it lies inside the region along every one, or names those it lies outside, one with no finite place
    among them. A round around recordings records none, and its result says nothing of a truth."""
    with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, _run, _made):
        def said(truth) -> list:
            result = _round_posterior()
            result.manifest.body["training"] = {"round": {"truth": truth}}
            page._say_the_result(result, None)
            return [(fact.kind, fact.sentence) for fact in page.result.sentences()][1:]

        def along(*inside) -> list:
            return [{"direction": at, "lo": -1.0, "hi": 1.0, "value": 0.0, "inside": one} for at, one in enumerate(inside)]

        assert said(along(True, True, True)) == [
            ("fine", "The truth the observation was simulated from lies inside the region along every direction narrowed, "
                     "3 of 3.")]
        assert said(along(True, False, None)) == [
            ("warn", "The truth the observation was simulated from lies outside the region along 2 of the 3 directions "
                     "narrowed (counted from 0, the best constrained): 1, 2. This posterior cannot answer with that "
                     "truth.")]
        assert said(None) == []


def test_a_press_with_no_directions_names_the_usual_number_of_the_model_in_use(tmp_path, monkeypatch):
    """A model of fewer parameters than the usual five directions opens the box at as many as it has: a press with the box
    blank, or at none, names that number, not five."""
    with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, _run, _made):
        row = page.form.rows["n_directions"]
        monkeypatch.setattr(page, "_parameters", lambda: 3)
        page._open_directions()
        assert row.value() == 3
        for typed, rule in (("", "is blank"), ("0", "must be at least 1; got 0")):
            row.widget.setText(typed)
            pressed = page.problems()["n_directions"][1]
            assert rule in pressed and "(default 3)" in pressed and "default 5" not in pressed, pressed


def test_the_training_steps_list_moves_to_the_rounds_posterior_after_the_round_ends(tmp_path, monkeypatch):
    """The posterior a round returns is what step 3 holds once the round's run has ended: the Training page, not in sight,
    reads nothing while the run is live nor at its end, and at its next show reads once, its list of saved posteriors
    standing on the round's posterior."""
    from core.artifacts import default_store
    from core.gui.run.controller import controller
    from tests._fixtures import set_posterior_record
    with _sixth_step(tmp_path, monkeypatch) as (window, screen, page, run, made):
        training = screen.posterior_panel
        saved = set_posterior_record(default_store(), screen.session.cfg, prior=screen.session.inf_prior.id,
                                     name="round_saved").id
        read = []
        real = training.read_disk
        monkeypatch.setattr(training, "read_disk", lambda: (read.append(controller().is_live()), real())[1])
        _ready_round(page, made)
        page._main_clicked()
        assert run.started.wait(5), page.foot.reason.text()
        _round_ends(run, _round_posterior(ident=saved))
        assert read == [], read
        window.go_to("inference", "training")
        assert read == [False] and training.post_picker.key() == saved, (read, training.post_picker.key())


def test_a_carried_observation_not_listed_yet_is_held_and_chosen_at_the_next_reading(tmp_path, monkeypatch):
    """While a run is live a next step's observation is not looked for in the store: the page lists nothing, holds the
    id and says under the list that it is chosen once the step reads its list again; when the run has ended the round,
    in sight, reads, chooses it, and the line goes."""
    from core.artifacts import default_store
    from tests._fixtures import write_set_observation
    from tests._runs import StandIn, start_run
    with _sixth_step(tmp_path, monkeypatch) as (_window, screen, page, _run, made):
        page.obs_picker.restore_key(made["cell_a"])
        stand_in = StandIn(word="Other run")
        start_run(screen.prior_panel, stand_in)
        carried = write_set_observation(default_store(), screen.session.cfg, name="cell_c", digest="c" * 16)
        listed, real = [], page.obs_picker.refresh
        monkeypatch.setattr(page.obs_picker, "refresh", lambda: (listed.append(1), real())[1])
        page.take_carried({"observation": carried})
        line = page.form.rows["observation"].line
        assert (listed, page.obs_picker.key()) == ([], made["cell_a"]), "the store was listed while a run was live"
        assert (line.kind, line.words) == (
            "info", f"The observation carried here, {carried}, is chosen once this step reads its list again."), (
            line.kind, line.words)
        _round_ends(stand_in, payload=object())
        assert page.obs_picker.key() == carried and not page.form.rows["observation"].line.says()


def test_the_round_lets_go_of_what_it_was_started_with_once_it_is_over(tmp_path, monkeypatch):
    """The posterior and the observation a round was handed are kept only for the words of its result: let go at the
    end of a run that returned its posterior, and of one its stage refused before anything was spent."""
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from tests._runs import turn_until
    with _sixth_step(tmp_path, monkeypatch) as (_window, _screen, page, run, made):
        _ready_round(page, made)
        page._main_clicked()
        assert run.started.wait(5), page.foot.reason.text()
        assert page._handed is not None
        _round_ends(run)
        assert page._handed is None, "the objects of a round that ran were kept"
        page.names.name.setText("retrain_round2")
        count = len(run.calls)
        page._main_clicked()
        turn_until(qt_app(), lambda: len(run.calls) > count, 5.0)
        assert page._handed is not None
        run.fail(Refusal("The observation 'cell_a' was made for the experiment 'bench', but the posterior in use was "
                         "trained for 'development'.", field="observation"))
        turn_until(qt_app(), lambda: not controller().is_live(), 10.0)
        assert page._handed is None, "the objects of a refused round were kept"


def test_the_inferences_run_names_what_it_runs_on_apart_from_any_observation(tmp_path, monkeypatch):
    """An inference's run hands its history what it runs on under its own key, the mode, and the cell or the table's
    recordings: "observation" names an observation's id in every history, a narrowing round's among them."""
    from core.gui.run.controller import controller
    with _fifth_step(tmp_path, monkeypatch) as (_window, _screen, page, runs):
        _ready(page, tmp_path, mode="cell")
        page._main_clicked()
        assert runs["cell"].started.wait(5), page.foot.reason.text()
        held = controller().model.spec.settings
        assert (held["mode"], held["cell"]) == ("cell", "master_spont_tier1.txt") and "observation" not in held, held
        _run_ends(runs["cell"])


# ── a kept narrowing round ──
def _kept_rounds(store, *, passes=41, name="retrain_round1", **more) -> str:
    """A kept narrowing round on sets of recordings in ``store``, its parents a prior, the posterior it narrows and the
    observation it trains around, by ids of their own: its id."""
    from tests._fixtures import build_set_fit_record, set_region_dict
    return build_set_fit_record(store, prior="20261002T101500", passes=passes, posterior_name=name,
                                region=set_region_dict(), parents={"parent_posterior": "20261002T120000",
                                                                   "observation": "20261002T130000"}, **more)


def test_the_training_steps_list_holds_no_round(tmp_path, monkeypatch):
    """A kept narrowing round after a reopening is offered on the Narrowing round step alone: the Training step's list
    of kept trainings holds the ordinary ones, and its state says nothing of the round; the round's step says it. The
    table's sentence for a training to resume names both lists."""
    from core.artifacts import ArtifactStore, default_store, use_store
    from core.gui import fields
    from tests._fixtures import build_set_fit_record, build_window
    from tests._runs import Clock, at, controller_on
    qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        controller_on(tmp_path, Clock(at(8, 12, 4)))
        ordinary = build_set_fit_record(default_store(), passes=3, posterior_name="retrain_1")
        kept = _kept_rounds(default_store())
        window = build_window()
        screen = window.part("inference")
        screen.read_offers()
        assert {offer.kept: (offer.kind, offer.step) for offer in screen.offers()} == {
            ordinary: ("resume", "training"), kept: ("round", "narrowing")}
        assert [offer.kept for offer in screen.posterior_panel.kept_offers()] == [ordinary]
        assert [offer.kept for offer, _parts in screen.posterior_panel._kept_rows] == [ordinary]
        assert [offer.kept for offer in screen.tsnpe_panel.kept_offers()] == [kept]
        assert "narrowing" not in screen.step_states()[2].detail.lower()
        assert fields.CONTROL["resume_fit"] == ("Look at the kept trainings in step 3, Training, or the kept narrowing "
                                                "rounds in step 6, Narrowing round.")


def _a_round_page_with_a_kept_round(store, tmp_path, monkeypatch):
    """The window of a launch after one that left a kept narrowing round that can be resumed, the Narrowing round step
    shown: (window, its Parameter inference, the round's page, the round's id)."""
    from tests.test_shell import _a_kept_round_left, _home_of_last_time
    _held, kept = _a_kept_round_left(store, tmp_path, monkeypatch)
    window, _home = _home_of_last_time(tmp_path)
    window.go_to("inference", "narrowing")
    inference = window.part("inference")
    return window, inference, inference.tsnpe_panel, kept


def test_the_kept_rounds_list_reads_once_and_never_while_a_run_is_live(store, tmp_path, monkeypatch):
    """The round page's list of kept rounds is read with the page's reading, once, by the screen's one reading of what
    is offered; drawing it again reads nothing; and while a run is live the page's reading reads none of it, the list
    showing what was read last."""
    from core.SBI import set_fit_state
    from tests._runs import running
    _window, inference, page, kept = _a_round_page_with_a_kept_round(store, tmp_path, monkeypatch)
    read, real = [], set_fit_state.kept_set_fits
    monkeypatch.setattr(set_fit_state, "kept_set_fits",
                        lambda *args, **kwargs: read.append(1) or real(*args, **kwargs))
    page.read_facts()
    assert len(read) == 1, read
    page.redraw()
    inference.refresh_gates()
    assert len(read) == 1, "drawing the list read the kept trainings"
    with running(page):
        page.read_facts()
        inference.read_offers()
        assert len(read) == 1, "the kept trainings were read while a run was live"
        assert [offer.kept for offer, _parts in page._kept_rows] == [kept]


def test_the_round_pages_reading_after_the_typing_stops_reads_nothing_kept(store, tmp_path, monkeypatch):
    """The reading the round page makes once the typing stops reads neither what is offered nor what the checks need,
    as the Training page's does: typing makes no record. The kept trainings on sets of recordings, the run histories
    the offers and the checks read, and the checks' records are read at a showing of the page, and none of them at a
    typing pause."""
    from core.gui import check_lineage
    from core.gui.run import history
    from core.SBI import set_fit_state
    window, inference, page, _kept = _a_round_page_with_a_kept_round(store, tmp_path, monkeypatch)
    read = {}
    for home, name in ((set_fit_state, "kept_set_fits"), (history, "runs_of"), (check_lineage, "read_records")):
        def counted(*args, _real=getattr(home, name), _name=name, **kwargs):
            read[_name] = read.get(_name, 0) + 1
            return _real(*args, **kwargs)
        monkeypatch.setattr(home, name, counted)
    page.form.rows["pass_rows"].widget.setText("12")
    assert page.isVisible() and page.read_timer.isActive(), "the typing started no reading"
    page.read_timer.stop()
    page.read_timer.timeout.emit()
    assert read == {}, f"the reading after the typing stopped read {read}"
    window.go_to("inference", "training")
    inference.stale_store()
    read.clear()
    window.go_to("inference", "narrowing")
    # the offers' and the checks' histories, once each
    assert read == {"kept_set_fits": 1, "runs_of": 2, "read_records": 1}, read


def test_a_refused_resume_is_taken_back_at_the_next_reading(store, tmp_path, monkeypatch):
    """A Resume refused before anything is read (here no model applied in step 1 since the reopening, and so no prior
    loaded in step 2) says why on the kept round's row, every reason in turn, with "Delete" alone; a reading after the
    typing stops leaves it said; the page's next reading takes it back and the row offers "Resume" again."""
    from core.gui.panels.inference.resume import NO_MODEL_HELD_TEXT, NO_PRIOR_HELD_TEXT
    from tests._fixtures import TYPED_MODEL
    _window, _inference, page, kept = _a_round_page_with_a_kept_round(store, tmp_path, monkeypatch)
    (_offer, parts), = page._kept_rows
    parts["resume"].click()
    (_offer, parts), = page._kept_rows
    said = f"{NO_MODEL_HELD_TEXT.format(TYPED_MODEL)} {NO_PRIOR_HELD_TEXT}"
    assert said == (f"Apply its model, {TYPED_MODEL}, in step 1 first. "
                    "Load the prior it was trained with in step 2 first.")
    assert (page.said_on_row(kept), parts["why"].text()) == (said, said)
    assert not parts["resume"].isVisibleTo(page.kept_block) and parts["delete"].isVisibleTo(page.kept_block)
    page.form.rows["pass_rows"].widget.setText("12")
    page.read_timer.stop()
    page.read_timer.timeout.emit()
    assert page.said_on_row(kept) == said, "a reading after the typing stopped took the sentence back"
    page.read_facts()
    (_offer, parts), = page._kept_rows
    assert page.said_on_row(kept) == "" and not parts["why"].isVisibleTo(page.kept_block)
    assert parts["resume"].isVisibleTo(page.kept_block), "the row offers no Resume after the reading"


def test_a_resume_refusal_is_said_on_the_row_that_was_pressed(store, tmp_path, monkeypatch):
    """A Resume the round refuses for its kept round (a race, a torn record, a process training it) is said on the row
    that was pressed alone, in place of its "Resume", beside its "Delete", the list read again first: no box tells it,
    and nothing is said at the head; so is its name, taken meanwhile by another process. With no row pressed, the box
    and the head point at the kept narrowing rounds on this page. Each sentence under a refusal is the window's own
    table's."""
    from core.gui import fields
    from core.refusals import Refusal
    from core.SBI import set_fit_state
    from tests._dialogs import forget_asked
    _window, _inference, page, kept = _a_round_page_with_a_kept_round(store, tmp_path, monkeypatch)
    read, real = [], set_fit_state.kept_set_fits
    monkeypatch.setattr(set_fit_state, "kept_set_fits",
                        lambda *args, **kwargs: read.append(1) or real(*args, **kwargs))
    page._last_resumed = kept
    forget_asked()
    said = "The kept training is being trained by another process."
    page._refusal(Refusal(said, field="resume_fit"))
    (_offer, parts), = page._kept_rows
    assert page.said_on_row(kept) == said and parts["why"].text() == said
    assert not parts["resume"].isVisibleTo(page.kept_block) and parts["delete"].isVisibleTo(page.kept_block)
    assert all_asked() == [] and page._head_fact is None, (all_asked(), page._head_fact)
    assert len(read) == 1, "the list was not read again"
    assert page._last_resumed is None
    # no row pressed: the box, and the head, point at the list on this page
    page.read_facts()
    forget_asked()
    page._refusal(Refusal(said, field="resume_fit"))
    asked, = all_asked()
    fix = "Look at the kept narrowing rounds on this page."
    assert (asked.sentence, asked.beneath) == (said, fix) and fix == fields.fix_sentence("resume_fit", here="narrowing")
    assert page._head_fact.sentence == f"{said} {fix}" and page.said_on_row(kept) == ""
    assert fields.fix_sentence("resume_fit", here="training") == fields.CONTROL["resume_fit"]
    # the name taken meanwhile by another process
    page.read_facts()
    page._last_resumed = kept
    forget_asked()
    taken = "Another artifact is named retrain_round1."
    page._refusal(Refusal(taken, field="name"))
    (_offer, parts), = page._kept_rows
    assert (page.said_on_row(kept), parts["why"].text(), all_asked(), page._head_fact) == (taken, taken, [], None)


def test_the_rails_step_six_opens_the_kept_rounds_row(store, tmp_path, monkeypatch):
    """With a kept narrowing round offered, the rail's step 6 reads "Unfinished: pass 41", and opening it from the rail,
    by a click or by the keyboard, shows the round's page with the kept round's row whole in sight, the page scrolled
    away from it before, and the keyboard on its "Resume", resuming nothing."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from core.gui.run.controller import controller
    from tests._window_helpers import in_front
    from tests.test_shell import _a_kept_round_left, _home_of_last_time, _scrolled_away, _whole_in_view
    _held, kept = _a_kept_round_left(store, tmp_path, monkeypatch)
    window, _home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.read_offers()
    assert inference.step_states()[5].rail_words == "Unfinished: pass 41"
    page = inference.tsnpe_panel
    with in_front(window):
        _scrolled_away(window, page)
        window.shell.rail.opened.emit("inference", "narrowing")
        for _ in range(5):
            QApplication.processEvents()
        (offer, parts), = page._kept_rows
        assert inference.current_step() == "narrowing" and offer.kept == kept
        assert QApplication.focusWidget() is parts["resume"], QApplication.focusWidget()
        assert _whole_in_view(page, parts["row"]), "the kept round's row is not in sight"
        _scrolled_away(window, page)
        row = window.shell.rail.row("narrowing")
        row.setFocus(Qt.OtherFocusReason)
        QTest.keyClick(row, Qt.Key_Return)
        for _ in range(5):
            QApplication.processEvents()
        (offer, parts), = page._kept_rows
        assert inference.current_step() == "narrowing" and offer.kept == kept
        assert QApplication.focusWidget() is parts["resume"], QApplication.focusWidget()
        assert _whole_in_view(page, parts["row"]), "the kept round's row is not in sight"
    assert not controller().is_live() and inference.session.draft is None


# ── step 3, Training, on sets of recordings ──
from tests._fixtures import recording_dispatch, training_of_the_typed_model  # noqa: E402
def _without_the_run(kwargs: dict) -> dict:
    """A recorded call's keywords without those the page hands the run machinery alone."""
    return {key: value for key, value in kwargs.items()
            if key not in ("spec", "host", "on_result", "provide_fig_sink")}


def test_the_training_form_opens_at_three_trainings_of_six_hours_and_the_built_in_sizes(tmp_path, monkeypatch):
    """The form's main settings are the trainings to average, at 3, and the time for each, at 6 h 0 min; folded under
    "Rarely changed", the rows of a pass, the validation rows and the most passes at the set trainer's own sizes, and
    the seed blank. None of today's training's settings stands on the page, and the window's built-in sizes are the set
    trainer's."""
    from core.gui import set_readings
    from core.SBI import set_records, set_training
    with training_of_the_typed_model(tmp_path, monkeypatch) as (_screen, page, _cfg, _prior):
        rows = page.form.rows
        assert [(key, rows[key].label_text(), rows[key].value()) for key in (
            "trainings", "wall_s", "pass_rows", "validation_rows", "max_passes", "seed")] == [
            ("trainings", "Trainings to average", 3), ("wall_s", "Time for each training", 21600.0),
            ("pass_rows", "Rows a training pass", 32768), ("validation_rows", "Validation rows", 4096),
            ("max_passes", "Most passes", 1000), ("seed", "Seed", None)]
        assert rows["wall_s"].widget.words() == "6 h 0 min" and rows["seed"].widget.text() == ""
        assert all(rows[key].is_shown() for key in ("trainings", "wall_s"))
        assert [row.key for row in page.form.fold.rows()] == ["pass_rows", "validation_rows", "max_passes", "seed"]
        gone = ("num_runs", "run_size_cap", "hidden_features", "num_transforms", "resume", "learning_rate",
                "stop_after_epochs", "max_num_epochs", "expected_epochs", "checkpoint_every", "fisher_m", "fisher_dz",
                "fisher_points")
        assert not set(gone) & set(rows), set(gone) & set(rows)
        assert page.main_words() == "Start training"
    assert (set_readings.PASS_ROWS, set_readings.VALIDATION_ROWS, set_readings.MAX_PASSES, set_readings.WALL_S,
            set_readings.STOP_AFTER) == (set_training.PASS_ROWS, set_training.VALIDATION_ROWS,
                                         set_training.MAX_PASSES, set_training.SetRecipe().wall_s,
                                         set_training.SetRecipe().stop_after)
    assert set_readings.EXPERIMENT_FILE == set_records.EXPERIMENT_FILE


def test_start_hands_the_averaged_training_every_setting_as_typed(tmp_path, monkeypatch):
    """"Start training" hands the averaged training the configuration and the prior held and the experiment step 1
    holds, read from its file, with every setting as typed: the trainings, the time in seconds, the rows of a pass and
    of the validation, the most passes, the statistic sets and the learned part step 1 holds, on the card, the name and
    the note, a name taken leaving the record unnamed. A blank seed hands no seed, so the engine draws one; a typed one
    is handed. Its run is the training's: as many trainings as it averages."""
    from core.SBI import set_average
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        rows = page.form.rows
        rows["trainings"].widget.setText("4")
        rows["wall_s"].widget.set_value(9000)
        rows["pass_rows"].widget.setText("16384")
        rows["validation_rows"].widget.setText("2048")
        rows["max_passes"].widget.setText("500")
        page.names.name.setText("dev_avg")
        page.names.note.setText("four short ones")
        page.read_facts()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        seen = recording_dispatch(monkeypatch)
        page.main_pressed()
        (fn, args, kwargs), = seen
        assert fn is set_average.train_averaged_sets
        assert args[0] is cfg and args[1] is prior and args[2].name == "development"
        assert _without_the_run(kwargs) == {
            "trainings": 4, "sets": screen.session.draft.sets, "learned": True, "wall_s": 9000.0, "pass_rows": 16384,
            "validation_rows": 2048, "max_passes": 500, "device": "cuda", "name": "dev_avg",
            "note": "four short ones", "if_name_taken": "unnamed"}
        spec = kwargs["spec"]
        assert (spec.word, spec.members, spec.kinds, spec.epoch_limit) == ("Training", 4, ("posterior", "fit"), 500)
        rows["seed"].widget.setText("12")
        page.read_facts()
        page.main_pressed()
        assert seen[-1][2]["seed"] == 12


def test_a_kept_member_reads_which_training_of_how_many_it_is_and_resumes_with_its_settings(tmp_path, monkeypatch):
    """A kept training of an average reads which training of how many it is and after which pass it stopped; it says
    that Resume makes its next pass at once and that the trainings after it follow; its Resume hands the averaged
    training the count of trainings its place holds, the kept training, the statistic sets and the learned part its
    record holds and the sizes it was started with, with the experiment step 1 holds and the prior in use."""
    from core.artifacts import default_store
    from core.gui import continuing
    from core.SBI import set_average
    from tests._fixtures import averaging_block, build_set_fit_record, set_posterior_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        store = default_store()
        first = set_posterior_record(store, cfg, prior=prior.id, name="tier1_avg_1",
                                     over={("config", "averaging"): averaging_block(1, 3)}).id
        kept = build_set_fit_record(store, prior=prior.id, passes=41,
                                    averaging=averaging_block(2, 3, finished=[first]),
                                    knobs={"wall_s": 7200.0, "pass_rows": 8192})
        page.read_facts()
        (offer, parts), = page._kept_rows
        assert (offer.kind, offer.kept, offer.member, offer.trainings, offer.average) == (
            "resume", kept, 2, 3, "tier1_avg")
        assert parts["label"].text() == "Training 2 of 3 of 'tier1_avg', stopped after pass 41"
        said = parts["sentence"].text()
        assert continuing.SET_RESUME_TEXT in said and continuing.SET_FOLLOW_TEXT in said, said
        assert not parts["resume"].isHidden() and not parts["delete"].isHidden()
        seen = recording_dispatch(monkeypatch)
        parts["resume"].click()
        (fn, args, kwargs), = seen
        assert fn is set_average.train_averaged_sets
        assert args[0] is cfg and args[1] is prior and args[2].name == "development"
        assert _without_the_run(kwargs) == {
            "trainings": 3, "resume_fit": kept, "sets": (("generic", None),), "learned": True, "wall_s": 7200.0,
            "pass_rows": 8192, "validation_rows": 4096, "max_passes": 1000, "device": "cuda",
            "if_name_taken": "unnamed"}
        assert kwargs["spec"].members == 3


def test_a_kept_set_training_says_what_steps_one_and_two_must_hold_before_it_resumes(tmp_path, monkeypatch):
    """A kept set training trained from another prior than the one in use resumes nothing: its row says to load its own
    prior in step 2 first."""
    from core.artifacts import default_store
    from core.gui.panels.inference import resume
    from tests._fixtures import _prior_artifact, build_set_fit_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        store = default_store()
        other = _prior_artifact(store, cfg, name="another", seed=1).id
        kept = build_set_fit_record(store, prior=other, posterior_name="solo")
        page.read_facts()
        seen = recording_dispatch(monkeypatch)
        (offer, parts), = page._kept_rows
        parts["resume"].click()
        assert seen == []
        assert parts["why"].text() == resume.OTHER_PRIOR_TEXT and parts["resume"].isHidden()
        assert offer.kept == kept


def test_a_lone_kept_set_training_with_no_name_or_a_name_taken_since_asks_for_one_at_resume(tmp_path, monkeypatch):
    """A kept set training of its own whose record holds no name asks for one at its Resume, and one whose name another
    posterior has taken since asks for another, saying why. The name typed is checked as the store checks a
    posterior's: one with a space, and one another posterior holds, keep the question open with the reason under the
    line and its "Resume" greyed. "Cancel" starts nothing; the name typed is handed to the averaged training. A training
    of an average is asked no name: its name is the average's."""
    from core.artifacts import default_store
    from core.gui.panels.inference.posterior_tab import NAME_TAKEN_TEXT, NAME_TEXT, NAME_TITLE
    from core.gui.widgets.form import NAME_SHAPE_TEXT
    from tests._dialogs import answer_in_turn
    from tests._fixtures import averaging_block, build_set_fit_record, set_posterior_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (_screen, page, cfg, prior):
        store = default_store()
        set_posterior_record(store, cfg, prior=prior.id, name="solo")
        unnamed = build_set_fit_record(store, prior=prior.id, saved_at="2026-12-01T10:00:00+00:00")
        taken = build_set_fit_record(store, prior=prior.id, posterior_name="solo", saved_at="2026-12-02T10:00:00+00:00")
        member = build_set_fit_record(store, prior=prior.id, averaging=averaging_block(1, 2),
                                      saved_at="2026-12-03T10:00:00+00:00")
        page.read_facts()
        rows = {offer.kept: parts for offer, parts in page._kept_rows}
        seen = recording_dispatch(monkeypatch)
        for kept, sentence in ((unnamed, NAME_TEXT), (taken, NAME_TAKEN_TEXT.format("solo"))):
            forget_asked()
            choose(monkeypatch, words="Cancel")
            rows[kept]["resume"].click()
            assert (seen, asked().title, asked().sentence) == ([], NAME_TITLE, sentence), kept
            for typed, reason in (("solo 9", NAME_SHAPE_TEXT),
                                  ("solo", "The name 'solo' is taken by another posterior. Choose another name.")):
                judged = []

                def typed_in(dialog, typed=typed, judged=judged):
                    dialog.field.setText(typed)
                    judged.append((dialog.wrong, dialog.other_button.isEnabled()))

                answer_in_turn(monkeypatch, typed_in)        # the line typed, then left as "Cancel" leaves it
                rows[kept]["resume"].click()
                assert (judged, seen) == ([(reason, False)], []), (kept, typed)
            choose(monkeypatch, words="Resume", text="solo_9")
            rows[kept]["resume"].click()
            (_fn, _args, kwargs), = seen
            assert (kwargs["resume_fit"], kwargs["name"]) == (kept, "solo_9"), kwargs
            seen.clear()
        forget_asked()
        rows[member]["resume"].click()
        (_fn, _args, kwargs), = seen
        assert (all_asked(), kwargs["resume_fit"], "name" in kwargs) == ([], member, False), kwargs


def test_a_set_resume_asks_nothing_and_lets_nothing_held_go(tmp_path, monkeypatch):
    """The Resume of a named kept set training asks nothing and lets nothing go: it is resumed in the session as it
    stands, the model and options, the configuration and the prior held all kept."""
    from core.artifacts import default_store
    from tests._fixtures import build_set_fit_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, _cfg, prior):
        kept = build_set_fit_record(default_store(), prior=prior.id, posterior_name="solo")
        page.read_facts()
        session = screen.session
        held = (session.draft, session.cfg, session.inf_prior, session.posterior, session.observation)
        (_offer, parts), = page._kept_rows
        seen = recording_dispatch(monkeypatch)
        forget_asked()
        parts["resume"].click()
        (_fn, args, kwargs), = seen
        assert (all_asked(), kwargs["resume_fit"], args[1] is prior) == ([], kept, True)
        assert screen.session is session and (
            session.draft, session.cfg, session.inf_prior, session.posterior, session.observation) == held


def test_a_kept_set_training_a_run_of_this_window_trains_reads_running_and_offers_nothing(tmp_path, monkeypatch):
    """While its Resume's run trains a kept set training, its row says a run of this window trains it and offers
    neither Resume nor Delete, and every other row's buttons are greyed."""
    from core.artifacts import default_store
    from core.gui.panels.inference.posterior_tab import RUNNING_TEXT
    from core.gui.run.controller import controller
    from core.SBI import set_average
    from tests._fixtures import build_set_fit_record
    from tests._runs import Clock, StandIn, at, controller_on, turn_until
    app = qt_app()
    controller_on(tmp_path, Clock(at(8, 12, 4)))
    with training_of_the_typed_model(tmp_path, monkeypatch) as (_screen, page, _cfg, prior):
        store = default_store()
        kept = build_set_fit_record(store, prior=prior.id, posterior_name="solo_a",
                                    saved_at="2026-12-01T10:00:00+00:00")
        other = build_set_fit_record(store, prior=prior.id, posterior_name="solo_b",
                                     saved_at="2026-12-02T10:00:00+00:00")
        page.read_facts()
        training = StandIn(word="Training")
        monkeypatch.setattr(set_average, "train_averaged_sets", training)
        rows = {offer.kept: parts for offer, parts in page._kept_rows}
        rows[kept]["resume"].click()
        try:
            turn_until(app, training.started.is_set)
            rows = {offer.kept: parts for offer, parts in page._kept_rows}
            row, beside = rows[kept], rows[other]
            assert (row["why"].text(), row["resume"].isVisibleTo(page.kept_block),
                    row["delete"].isVisibleTo(page.kept_block), beside["resume"].isEnabled(),
                    beside["delete"].isEnabled()) == (RUNNING_TEXT, False, False, False, False)
        finally:
            training.fail(RuntimeError("the test is over"))
            turn_until(app, lambda: not controller().is_live(), 10.0)


def test_a_kept_set_training_that_cannot_be_resumed_says_why_on_its_row_and_its_resume_starts_nothing(tmp_path,
                                                                                                   monkeypatch):
    """A kept set training whose own record says it cannot be resumed says why on its row, its reason as a sentence,
    and offers Delete alone; one whose prior is no longer in Records says that. Their Resume, pressed as Home's is,
    starts nothing and says the same on the row."""
    from core.artifacts import default_store
    from core.gui.panels.inference import resume
    from tests._fixtures import build_set_fit_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, _cfg, prior):
        store = default_store()
        marked = build_set_fit_record(store, prior=prior.id, unresumable="its fit was saved in another format",
                                      saved_at="2026-12-01T10:00:00+00:00")
        gone = build_set_fit_record(store, prior="20261201T000000", saved_at="2026-12-02T10:00:00+00:00")
        page.read_facts()
        said = {marked: "Its fit was saved in another format.", gone: resume.PRIOR_GONE_TEXT}
        rows = {offer.kept: parts for offer, parts in page._kept_rows}
        assert {kept: (parts["why"].text(), parts["resume"].isHidden(), parts["delete"].isHidden())
                for kept, parts in rows.items()} == {kept: (words, True, False) for kept, words in said.items()}
        seen = recording_dispatch(monkeypatch)
        for kept, words in said.items():
            assert screen.resume_kept(kept) is None
            assert (seen, page._said_on_row.get(kept)) == ([], words), kept


def test_continue_on_an_unfinished_average_from_another_prior_says_so_on_its_row_and_starts_nothing(tmp_path,
                                                                                                  monkeypatch):
    """The Continue of an average begun from another prior than the one in use starts nothing: its row says to load
    its own prior in step 2 first."""
    from core.artifacts import default_store
    from core.gui.panels.inference import resume
    from tests._fixtures import _prior_artifact, averaging_block, set_posterior_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (_screen, page, cfg, _prior):
        store = default_store()
        other = _prior_artifact(store, cfg, name="another", seed=1).id
        begun = set_posterior_record(store, cfg, prior=other, name="y_1",
                                     over={("config", "averaging"): averaging_block(1, 2, "y")}).id
        page.read_facts()
        (offer, parts), = page._kept_rows
        seen = recording_dispatch(monkeypatch)
        parts["resume"].click()
        assert (offer.kept, seen, parts["why"].text(), parts["resume"].isHidden()) == (
            begun, [], resume.OTHER_PRIOR_TEXT, True)


def test_what_stops_a_set_resume_or_a_continue_is_one_sentence_for_each_cause(tmp_path, monkeypatch):
    """What steps 1 and 2 hold that stops the Resume of a kept set training, or the Continue of an average begun and
    not finished, before anything starts, one sentence for each cause: step 1 holding no experiment, another model or
    an experiment whose file is gone; the prior it was trained from gone from Records, none in use, or another in use;
    and another experiment than its average's finished trainings were trained for (for a Continue, its finished
    training's own, which an experiment whose file is gone is too). Nothing is said when steps 1 and 2 hold what it was
    trained with."""
    from types import SimpleNamespace
    from core.artifacts import default_store
    from core.gui.panels.inference import resume
    from core.SBI import set_fit_state
    from tests._fixtures import _prior_artifact, averaging_block, build_set_fit_record, set_posterior_record, sets_draft
    with training_of_the_typed_model(tmp_path, monkeypatch) as (_screen, _page, cfg, prior):
        store = default_store()
        other = SimpleNamespace(id=_prior_artifact(store, cfg, name="another", seed=1).id)
        bench = set_posterior_record(store, cfg, prior=prior.id, name="bench_1", experiment="bench2").id
        kept = {"its own": build_set_fit_record(store, prior=prior.id),
                "its prior gone": build_set_fit_record(store, prior="20261201T000000"),
                "another experiment": build_set_fit_record(store, prior=prior.id,
                                                           averaging=averaging_block(2, 3, finished=[bench]))}
        begun = {"its own": set_posterior_record(store, cfg, prior=prior.id, name="y_1",
                                                 over={("config", "averaging"): averaging_block(1, 2, "y")}).id,
                 "its prior gone": set_posterior_record(store, cfg, prior="20261201T000000", name="z_1",
                                                        over={("config", "averaging"): averaging_block(1, 2, "z")}).id,
                 "another experiment": bench}
        held = sets_draft()
        cases = [("its own", held, prior, ()),
                 ("its own", sets_draft(experiment=""), prior, (resume.NO_EXPERIMENT_HELD_TEXT.format(TYPED_MODEL),)),
                 ("its own", sets_draft(model="NADROWSKI"), prior,
                  (resume.OTHER_MODEL_TEXT.format(TYPED_MODEL, "NADROWSKI"),)),
                 ("its own", sets_draft(experiment="gone_bench"), prior,
                  (resume.EXPERIMENT_GONE_TEXT.format("gone_bench.json"),),
                  (resume.OTHER_EXPERIMENT_TEXT.format("development", "gone_bench"),)),
                 ("its prior gone", held, prior, (resume.PRIOR_GONE_TEXT,)),
                 ("its own", held, None, (resume.NO_PRIOR_HELD_TEXT,)),
                 ("its own", held, other, (resume.OTHER_PRIOR_TEXT,)),
                 ("another experiment", held, prior, (resume.OTHER_EXPERIMENT_TEXT.format("bench2", "development"),))]
        for which, draft, in_use, said, *more in cases:
            case = (which, draft.model, draft.experiment, getattr(in_use, "id", None))
            assert resume.set_resume_problems(set_fit_state.kept_set_fit(store, kept[which]), draft=draft,
                                              prior=in_use, store=store) == said, case
            assert resume.continue_problems(store.get("posterior", begun[which]), draft=draft, prior=in_use,
                                            store=store) == said + tuple(*more), case


def test_the_kept_trainings_on_sets_are_listed_newest_first_and_none_of_the_earlier_design(tmp_path, monkeypatch):
    """The list holds the kept trainings on sets of recordings, newest first; one of the design before sets of
    recordings, which the window trains no more, is not listed (Records lists it and deletes it)."""
    from core.artifacts import default_store
    from tests._fixtures import build_fit_record, build_set_fit_record
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        store = default_store()
        oldest = build_set_fit_record(store, prior=prior.id, posterior_name="first_solo",
                                      saved_at="2026-12-01T10:00:00+00:00")
        earlier = build_fit_record(store, passes=5, posterior_name="todays", saved_at="2026-12-02T10:00:00+00:00")
        newest = build_set_fit_record(store, prior=prior.id, posterior_name="second_solo", passes=12,
                                      saved_at="2026-12-03T10:00:00+00:00")
        page.read_facts()
        assert [offer.kept for offer, _parts in page._kept_rows] == [newest, oldest]
        assert earlier in [row.id for row in store.list("fit")]
        labels = {offer.kept: (parts["label"].text(), parts["why"].text(), parts["resume"].isHidden(),
                               parts["delete"].isHidden()) for offer, parts in page._kept_rows}
        assert labels[newest][0] == "second_solo, stopped after pass 12"
        assert labels[newest][2:] == (False, False)


def test_the_saved_view_lists_set_posteriors_with_their_kind_and_the_pass_rule(tmp_path, monkeypatch):
    """The saved view lists the set posteriors of the model in use, newest first, each with its name, when it was made,
    its kind, the experiment it was trained for and what the pass rule said of it; none of another model's and none of
    today's design. A row selected selects the list's posterior, and the load is the set path's."""
    from datetime import datetime, timezone
    from core.artifacts import Accept, default_store
    from core.SBI import set_records
    from tests._fixtures import (_posterior_artifact, averaged_record, build_pass_rule_record,
                                 set_posterior_record)
    with training_of_the_typed_model(tmp_path, monkeypatch, view="load") as (screen, page, cfg, prior):
        store = default_store()
        one = set_posterior_record(store, cfg, prior=prior.id, name="dev_s1").id
        two = set_posterior_record(store, cfg, prior=prior.id, name="dev_s2").id
        average = averaged_record(store, cfg, prior=prior.id, members=[one, two], name="dev_avg").id
        narrowed = set_posterior_record(store, cfg, prior=prior.id, name="dev_n", experiment="obs_2026_12_08",
                                        over={("amortized",): False, ("truncation",): {"kind": "sets"}}).id
        _posterior_artifact(store, cfg, name="todays")
        build_pass_rule_record(store, cfg, posterior=average, prior=prior.id,
                               designs={"spontaneous-pair": True, "bench": True, "largest": True},
                               created=datetime(2026, 12, 7, 16, 5, tzinfo=timezone.utc))
        build_pass_rule_record(store, cfg, posterior=narrowed, prior=prior.id, designs={"round": True})
        build_pass_rule_record(store, cfg, posterior=one, prior=prior.id, designs={"bench": False})
        page.read_facts()
        table = page.saved_table.view.model()
        shown = [[table.item(row, column).text() for column in (0, 2, 3, 4)] for row in range(table.rowCount())]
        assert shown == [["dev_n", "Narrowed", "obs_2026_12_08", "Passed at its round's set"],
                         ["dev_avg", "Average of 2", "development", "Passed at 3 of 3 sets"],
                         ["dev_s2", "One training", "development", "Not checked"],
                         ["dev_s1", "One training", "development", "Passed at 0 of 3 sets"]], shown
        listed = {page.post_picker.combo.itemData(at) for at in range(page.post_picker.combo.count())}
        assert listed - {None, ""} == {narrowed, average, two, one}, listed
        page.saved_table.select_row(1)
        assert page.post_picker.key() == average
        page.read_facts()
        said = _facts(page)
        assert any(kind == "info" and words.startswith("Information. It passed the pass rule at all 3 sets, read last on 7 Dec")
                   for kind, words in said), said
        assert ("info", "Information. It was trained for the experiment development, the one step 1 holds.") in said, said
        seen = recording_dispatch(monkeypatch)
        page.main_pressed()
        (fn, args, kwargs), = seen
        assert fn is set_records.load_set_posterior and args[1:] == (cfg, average)
        assert kwargs["accept"] == Accept() and kwargs["spec"].loads_only


@pytest.mark.parametrize("when", ["before the listing", "after the listing"])
@pytest.mark.parametrize("torn", ["posterior", "diagnostic"])
def test_a_saved_record_that_cannot_be_read_is_said_and_every_other_stays_listed(torn, when, tmp_path, monkeypatch):
    """One record whose manifest cannot be read, a saved posterior's or a pass rule's, torn before the store lists it or
    between its listing and its reading, as another program rewriting it can leave it: every other record stays listed,
    in the saved table, in the list of saved posteriors and among the trainings to average, with what the pass rule
    said of it; and the one that cannot be read is said under "Before you start", by its folder."""
    from core.artifacts import ArtifactStore, default_store
    from tests._fixtures import build_pass_rule_record, set_posterior_record
    with training_of_the_typed_model(tmp_path, monkeypatch, view="load") as (screen, page, cfg, prior):
        store = default_store()
        one = set_posterior_record(store, cfg, prior=prior.id, name="dev_s1").id
        two = set_posterior_record(store, cfg, prior=prior.id, name="dev_s2").id
        three = set_posterior_record(store, cfg, prior=prior.id, name="dev_s3").id
        build_pass_rule_record(store, cfg, posterior=one, prior=prior.id, designs={"bench": True})
        rule_two = build_pass_rule_record(store, cfg, posterior=two, prior=prior.id, designs={"bench": False})
        folder = store.path("posterior", three) if torn == "posterior" else store.path("diagnostic", rule_two)
        manifest = folder / "manifest.json"
        whole = manifest.read_text(encoding="utf-8")
        if when == "before the listing":
            manifest.write_text("{ torn", encoding="utf-8")
        else:
            real = ArtifactStore.list

            def listing(held, kind):
                # whole while the store lists it, torn as soon as it has
                if kind == torn:
                    manifest.write_text(whole, encoding="utf-8")
                try:
                    return real(held, kind)
                finally:
                    if kind == torn:
                        manifest.write_text("{ torn", encoding="utf-8")

            monkeypatch.setattr(ArtifactStore, "list", listing)
        page.read_facts()
        table = page.saved_table.view.model()
        shown = {table.item(row, 0).text(): table.item(row, 4).text() for row in range(table.rowCount())}
        listed = {page.post_picker.combo.itemData(at) for at in range(page.post_picker.combo.count())} - {None, ""}
        boxes = {ident for ident, _box in page.average_boxes}
        if torn == "posterior":
            want = {"dev_s1": "Passed at 1 of 3 sets", "dev_s2": "Passed at 0 of 3 sets"}
            kept, said = {one, two}, "Attention. A saved posterior cannot be read, so it is not listed: "
        else:
            want = {"dev_s1": "Passed at 1 of 3 sets", "dev_s2": "Not checked", "dev_s3": "Not checked"}
            kept, said = {one, two, three}, "Attention. A check's record cannot be read, so what it says is left out: "
        assert (shown, listed, boxes) == (want, kept, kept), (shown, listed, boxes)
        facts = [words for kind, words in _facts(page) if kind == "warn" and words.startswith(said)]
        assert len(facts) == 1 and facts[0].startswith(said + folder.name + " ("), _facts(page)


def test_averaging_saved_trainings_takes_two_to_eight_finished_trainings_of_one_experiment(tmp_path, monkeypatch):
    """"Average saved trainings" offers the finished single trainings of the experiment step 1 holds, newest first, and
    no training of another experiment, no average and no narrowed posterior; it averages only from two to eight
    ticked, and hands the average the configuration held and the trainings ticked under the name typed."""
    from core.artifacts import default_store
    from core.SBI import set_average
    from tests._fixtures import averaged_record, set_posterior_record
    with training_of_the_typed_model(tmp_path, monkeypatch, view="load") as (screen, page, cfg, prior):
        store = default_store()
        singles = [set_posterior_record(store, cfg, prior=prior.id, name=f"dev_s{at}").id for at in (1, 2, 3)]
        set_posterior_record(store, cfg, prior=prior.id, name="large_s1", experiment="largest")
        averaged_record(store, cfg, prior=prior.id, members=singles[:2], name="dev_avg")
        set_posterior_record(store, cfg, prior=prior.id, name="dev_n",
                             over={("amortized",): False, ("truncation",): {"kind": "sets"}})
        page.read_facts()
        assert [ident for ident, _box in page.average_boxes] == singles[::-1]
        boxes = dict(page.average_boxes)
        boxes[singles[2]].setChecked(True)
        assert not page.average_button.isEnabled() and page.average_ticked.text() == "1 ticked."
        boxes[singles[0]].setChecked(True)
        assert page.average_button.isEnabled() and page.average_ticked.text() == "2 ticked."
        page.average_name.setText("dev_avg2")
        seen = recording_dispatch(monkeypatch)
        page.average_button.click()
        (fn, args, kwargs), = seen
        assert fn is set_average.average_sets and args == (cfg, [singles[2], singles[0]])
        assert _without_the_run(kwargs) == {"name": "dev_avg2", "note": ""}
        assert kwargs["spec"].kinds == ("posterior",)


def test_pass_rule_of_reads_the_newest_full_size_record_for_each_design():
    """Each design's state is the newest record read at the checks' full sizes that holds it; a reduced reading never
    counts, however new. A narrowed posterior's three designs do not apply, and its round's design decides."""
    from core.gui import set_readings
    from tests._fixtures import design_read, experiment_trained_for
    sets = set_readings.sets_of(experiment_trained_for())

    def record(ident, created, designs, full_size=True, posterior="post"):
        return SimpleNamespace(id=ident, created=created, parents={"posterior": posterior}, body={
            "diagnostic": "sets", "variant": "pass rule",
            "results": {"full_size": full_size, "designs": [
                {**({"name": name} if name == "round" else design_read(name)), "passes": passed, "flagged": 0}
                for name, passed in designs.items()]}})

    manifests = [record("a", "2026-12-07T10:00:00+00:00", {"spontaneous-pair": True, "bench": True, "largest": True}),
                 record("b", "2026-12-08T10:00:00+00:00", {"bench": False}),
                 record("c", "2026-12-09T10:00:00+00:00", {"spontaneous-pair": False, "bench": True, "largest": False},
                        full_size=False),
                 record("d", "2026-12-09T11:00:00+00:00", {"largest": False}, posterior="other")]
    reading = set_readings.pass_rule_of(manifests, "post", sets=sets)
    assert [(one.design, one.state, one.record) for one in reading.designs] == [
        ("spontaneous-pair", "Passed", "a"), ("bench", "Failed", "b"), ("largest", "Passed", "a")]
    assert (reading.passed, reading.of, reading.words) == (2, 3, "Passed at 2 of 3 sets")
    assert set_readings.pass_rule_of(manifests[2:3], "post", sets=sets).words == "Not checked"
    narrowed = set_readings.pass_rule_of([record("e", "2026-12-09T12:00:00+00:00", {"round": True})], "post",
                                         narrowed=True)
    assert [(one.words, one.state, one.deciding) for one in narrowed.designs] == [
        ("spontaneous-pair", "Does not apply", False), ("bench", "Does not apply", False),
        ("largest", "Does not apply", False), ("At its round's set", "Passed", True)]
    assert (narrowed.passed, narrowed.of, narrowed.words) == (1, 1, "Passed at its round's set")


def test_pass_rule_of_reads_a_verdict_only_from_true_or_false():
    """A design's verdict is read only where its record holds True or False: an entry that holds none, or anything else,
    does not count, so an older record's verdict decides; with none, the design is not run yet and is marked as a record
    that cannot be read, never as failed."""
    from core.gui import set_readings
    from tests._fixtures import design_read, experiment_trained_for
    sets = set_readings.sets_of(experiment_trained_for())

    def record(ident, created, designs):
        return SimpleNamespace(id=ident, created=created, parents={"posterior": "post"}, body={
            "diagnostic": "sets", "variant": "pass rule",
            "results": {"full_size": True, "designs": [{**design_read(name), "passes": passed, "flagged": 0}
                                                       for name, passed in designs.items()]}})

    manifests = [record("a", "2026-12-07T10:00:00+00:00", {"bench": False}),
                 record("b", "2026-12-08T10:00:00+00:00", {"spontaneous-pair": None, "bench": None, "largest": 1})]
    reading = set_readings.pass_rule_of(manifests, "post", sets=sets)
    assert [(one.design, one.state, one.record, one.unread) for one in reading.designs] == [
        ("spontaneous-pair", "Not run yet", None, True), ("bench", "Failed", "a", False),
        ("largest", "Not run yet", None, True)]
    assert (reading.passed, reading.of, reading.words) == (0, 1, "Passed at 0 of 3 sets")
    alone = set_readings.pass_rule_of(manifests[1:], "post", sets=sets)
    assert ([one.state for one in alone.designs], alone.words) == (["Not run yet"] * 3, "Not checked")
    assert not any(one.unread for one in set_readings.pass_rule_of(manifests[:1], "post", sets=sets).designs)


def test_a_designs_verdict_is_the_newest_reading_of_its_recordings():
    """Whatever name a reading was made under, it is of the designs that hold its recordings now, and of no other: of
    two designs of the same recordings both follow the newest, each by the entry of its own name where the record holds
    both; one read at other recordings is not run yet and says which it was read at, and that they were under other
    drives where the counts and the lengths are the same; one whose record tells its recordings neither by its text nor
    by a digest of today's sets or of the model's files says that; and a posterior whose sets cannot be worked out has
    nothing counted. The saved view's column says as much of a posterior read nowhere that counts."""
    import dataclasses
    from core.gui import set_readings
    from core.SBI import check_sets, set_calibration
    from tests._fixtures import design_read, experiment_trained_for
    from tests.test_check_sets import _quiet
    quiet, trained = _quiet(), experiment_trained_for()
    sets = set_readings.sets_of(quiet)
    assert [name for name, _set in sets] == list(set_readings.DESIGNS) and check_sets.equal(sets[0][1], sets[1][1])

    def record(ident, created, *entries):
        return SimpleNamespace(id=ident, created=created, parents={"posterior": "post"}, body={
            "diagnostic": "sets", "variant": "pass rule", "results": {"full_size": True, "designs": [
                {**read, "passes": passes, "flagged": 0} for read, passes in entries]}})

    def said(manifests, sets=sets, **files):
        reading = set_readings.pass_rule_of(manifests, "post", sets=sets, **files)
        return [(one.state, one.record, one.read_as, one.elsewhere) for one in reading.designs], reading.words

    whole = record("a", "2026-12-07", *((design_read(name, quiet), True) for name in set_readings.DESIGNS))
    assert said([whole]) == ([("Passed", "a", name, None) for name in set_readings.DESIGNS], "Passed at 3 of 3 sets")
    alone = record("b", "2026-12-08", (design_read("spontaneous-pair", quiet), False))
    assert said([whole, alone])[0][:2] == [("Failed", "b", "spontaneous-pair", None)] * 2
    after = record("c", "2026-12-09", (design_read("bench", quiet), True))
    assert said([after, whole, alone]) == ([("Passed", "c", "bench", None)] * 2 + [("Passed", "a", "largest", None)],
                                           "Passed at 3 of 3 sets")
    # the hair bundle's own sets, for a posterior trained for it: another usual set, and another drive
    (tone,) = trained.conditions
    louder = dataclasses.replace(trained, conditions=(dataclasses.replace(tone, components=(dataclasses.replace(
        tone.components[0], settings={**tone.components[0].settings, "amp": 3e-12}),)),))
    for own, words in ((quiet, "2 spontaneous recordings of 10 s"),
                       (louder, "4 recordings of 10 s, 2 spontaneous and 2 driven, under other drives")):
        read = record("d", "2026-12-08", (design_read("bench", own), True))
        assert said([read], set_readings.sets_of(trained))[0][1] == ("Not run yet", None, "", ("d", words))
        assert said([read], set_readings.sets_of(trained))[1] == ("Passed at 1 of 3 sets" if own is quiet else
                                                                  "Read at other recordings")
    # a record of an earlier build, by its digest alone
    old = record("e", "2026-12-08", (design_read("bench", text=False), True))
    of_old = old.body["results"]["designs"][0]
    file = experiment_trained_for("bench")
    assert "text" not in of_old and set_calibration.design_digest(file) == of_old["sha256"]
    own = set_readings.sets_of(trained)
    assert said([old], own, files={of_old["sha256"]: file})[0][1] == ("Passed", "e", "bench", None)
    assert said([old], own)[0][1] == ("Not run yet", None, "", ("e", ""))
    assert said([old], own)[1] == "Read at recordings not known"
    untold = {key: value for key, value in design_read("bench").items() if key != "text"}
    by_set = record("f", "2026-12-08", (untold, True))
    assert said([by_set], own)[0][1] == ("Passed", "f", "bench", None)
    assert said([whole], ())[0] == [("Not run yet", None, "", ("a", ""))] * 3


def test_the_training_steps_list_continues_an_averaged_training_and_leaves_a_rounds_to_its_own_step(
        tmp_path, monkeypatch):
    """An averaged training's average begun and not finished stands in the Training step's list with Continue,
    "Training 1 of 2 of 'y' finished; 1 to come", and its Continue hands the averaged training the training to continue
    after, with the experiment step 1 holds. A narrowing round's stands on the Narrowing round step, whose list and
    Continue take it (pinned there), so that its run stands on that page: the Training step's list leaves it out, and
    the Training step's Continue, handed one all the same, starts nothing and says on its row where it is continued."""
    from core.artifacts import default_store
    from core.SBI import set_average
    from tests._fixtures import averaging_block, set_posterior_record, write_set_observation
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        store = default_store()
        parent = set_posterior_record(store, cfg, prior=prior.id, name="tier1_avg").id
        observation = write_set_observation(store, cfg, name="an_observation")
        rounds = set_posterior_record(
            store, cfg, prior=prior.id, name="x_1", parents={"parent_posterior": parent, "observation": observation},
            over={("amortized",): False, ("truncation",): {"kind": "sets"},
                  ("config", "averaging"): averaging_block(1, 3, "x"), ("config", "hpd_level"): 0.999,
                  ("config", "n_directions"): 5,
                  ("training",): {"recipe": {"wall_s": 3600.0}, "pass_rows": 8192, "validation_rows": 1024,
                                  "max_passes": 300}}).id
        averaged = set_posterior_record(
            store, cfg, prior=prior.id, name="y_1",
            over={("config", "averaging"): averaging_block(1, 2, "y"),
                  ("training",): {"recipe": {"wall_s": 1800.0}, "pass_rows": 4096, "validation_rows": 512,
                                  "max_passes": 100}}).id
        page.read_facts()
        rows = {offer.kept: (offer, parts) for offer, parts in page._kept_rows}
        assert set(rows) == {averaged}, rows
        offer, parts = rows[averaged]
        assert (offer.kind, offer.continued_as, offer.step) == ("average", "training", "training")
        assert parts["label"].text() == "Training 1 of 2 of 'y' finished; 1 to come"
        assert parts["resume"].text() == "Continue" and parts["delete"].isHidden()
        # the round's stands on its own step, by its own words
        (elsewhere,) = (one for one in screen.offers() if one.kept == rounds)
        assert (elsewhere.kind, elsewhere.continued_as, elsewhere.step) == ("average", "round", "narrowing")
        assert elsewhere.label == "Training 1 of 3 of the round 'x' finished; 2 to come"
        assert [one.kept for one in screen.tsnpe_panel.kept_offers()] == [rounds]
        seen = recording_dispatch(monkeypatch)
        assert page.continue_pressed(rounds) is False and seen == []
        assert page._said_on_row.get(rounds) == "It is continued on step 6, Narrowing round.", page._said_on_row
        parts["resume"].click()
        fn, args, kwargs = seen[-1]
        assert fn is set_average.train_averaged_sets and args[:2] == (cfg, prior) and args[2].name == "development"
        assert _without_the_run(kwargs) == {
            "continue_after": averaged, "trainings": 2, "sets": (("generic", None),), "learned": True,
            "device": "cuda", "if_name_taken": "unnamed", "wall_s": 1800.0, "pass_rows": 4096,
            "validation_rows": 512, "max_passes": 100}
