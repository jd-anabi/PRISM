"""What a step says in "Before you start", as values: each row of the step's table, its sentence word for word, and what
blocks; and what it says of the plan in use, read off stand-ins of the steps. No widget is built here."""
import math
from pathlib import Path

import pytest

from core.gui.step_facts import (LONGEST_BUILD_S, Fact, bounds_words, build_length, build_words, length_words,
                                 pending_words, prior_facts, prior_in_use, reason_beside, saved_prior_words,
                                 set_training_facts)

#: What every saved view's facts are read with but the row a test looks at: a saved prior of the model applied, built
#: on the file selected as it is now.
SAVED = dict(view="saved", record_model="NADROWSKI", model="NADROWSKI", built_on="master_tier1.txt",
             selected="master_tier1.txt")
#: What every build view's facts are read with but the row a test looks at.
BUILD = dict(view="build", rounds=50, batch=2048, stable=175000)


def _said(facts) -> list:
    return [(fact.kind, fact.sentence) for fact in facts]


# ── the saved view ──
@pytest.mark.parametrize("built_on, selected, edited, same_box, said", [
    ("master_tier1.txt", "master_tier1.txt", False, True,
     ("fine", "Built on master_tier1.txt, the bounds file selected.")),
    ("master.txt", "master_tier1.txt", False, True,
     ("warn", "Built on master.txt; the bounds file selected is master_tier1.txt. PRISM's own check compares only the "
              "model's parameters and their limits, which these two files share, so the load goes through.")),
    ("master.txt", "master_spont.txt", False, False,
     ("warn", "Built on master.txt; the bounds file selected is master_spont.txt. PRISM's own check compares only the "
              "model's parameters and their limits, which differ between these two files, so PRISM will refuse the "
              "load.")),
    ("master_tier1.txt", "master_tier1.txt", True, True,
     ("warn", "Built on master_tier1.txt as it was then; the file has been edited since.")),
    ("master_tier1.txt", "master_tier1.txt", True, False,
     ("warn", "Built on master_tier1.txt as it was then; the file has been edited since. Its parameters or their limits "
              "have changed with it, so PRISM will refuse the load.")),
    (None, "master_tier1.txt", False, True, ("info", "Built on limits typed by hand.")),
    (None, "master_tier1.txt", False, False,
     ("warn", "Built on limits typed by hand. The bounds file selected differs from them in the model's parameters or "
              "their limits, so PRISM will refuse the load.")),
], ids=["the file selected", "another file that shares the box", "another file that does not", "the file edited",
        "the file edited, its box with it", "limits typed by hand", "limits typed by hand, another box"])
def test_a_saved_priors_bounds_file_against_the_one_selected(built_on, selected, edited, same_box, said):
    """The bounds file a saved prior was built on, said against the one selected, never blocking: the engine is the one
    that refuses a load, and the line says when it will."""
    facts = prior_facts(**{**SAVED, "built_on": built_on, "selected": selected, "edited": edited,
                           "same_box": same_box})
    assert _said(facts) == [said]
    assert not any(fact.blocks for fact in facts)


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize("same_box", [True, False])
@pytest.mark.parametrize("built_on", ["master_tier1.txt", None, "C:/other folder/master of the rig.txt"],
                         ids=["a file of the folder", "limits typed by hand", "a file of another folder"])
def test_a_saved_prior_is_compared_with_no_bounds_file_while_none_is_selected(built_on, same_box, edited):
    """While the list of bounds files selects none, a saved prior is compared with no file, whatever it was built on and
    whatever its box or an edit since says: it has no fact of its own, and with no model applied the lock alone. What
    it was built on is then said in "In use" and under the list of saved priors, not here, so nothing blocks but the
    lock."""
    got = prior_facts(**{**SAVED, "built_on": built_on, "selected": "", "edited": edited, "same_box": same_box})
    assert _said(got) == [] and not any(fact.blocks for fact in got)
    locked = prior_facts(**{**SAVED, "built_on": built_on, "selected": "", "edited": edited, "same_box": same_box},
                         needs=True)
    assert [(fact.kind, fact.blocks != "") for fact in locked] == [("lock", True)]


def test_a_prior_of_another_model_blocks_and_says_which():
    """A prior made for another model greys the load with that reason, its model by its name; what it was built on is
    then no matter."""
    facts = prior_facts(**{**SAVED, "record_model": "BP"})
    assert _said(facts) == [("err", "This prior was made for the model BP.")]
    assert reason_beside(facts, live=False, nothing_to_apply=False) == "Cannot start: this prior is for another model."


#: What "Before you start" says of the prior of a typed model, screened on its own kernel.
SCREENED = ("info", "The prior is screened by the model's own simulator, each parameter under its own name.")


def test_before_you_start_says_the_prior_is_screened_by_the_models_own_simulator():
    """For a typed model, whose prior is screened on its own simulation kernel, a build says so; so does a saved prior
    made for the model itself, beside what its file says; one made for any other model, the model an earlier PRISM
    shipped whose parameters it shares among them, blocks, saying which by its name, and says nothing of the screen. A
    model not typed says nothing of it."""
    typed = dict(model="HAIRBUNDLEGATINGSPRING3D", own_screen=True)
    built = prior_facts(**BUILD, **typed)
    assert SCREENED in _said(built) and not any(fact.blocks for fact in built)
    own = prior_facts(**{**SAVED, **typed, "record_model": "HAIRBUNDLEGATINGSPRING3D"})
    assert _said(own) == [("fine", "Built on master_tier1.txt, the bounds file selected."), SCREENED]
    assert not any(fact.blocks for fact in own)
    for other in ("NADROWSKI", "BP"):
        said = _said(prior_facts(**{**SAVED, **typed, "record_model": other}))
        assert said == [("err", f"This prior was made for the model {other}.")], said
    assert SCREENED not in _said(prior_facts(**BUILD, model="NADROWSKI"))
    assert SCREENED not in _said(prior_facts(**SAVED))


#: What the Prior and Training steps say of a model step 1 holds that is not among the models listed, beside a greyed
#: button.
UNLISTED = ("lock", "NADROWSKI is not among the models listed: apply a model listed in step 1, Model and options.")


@pytest.mark.parametrize("view", ["build", "saved"])
def test_a_model_not_listed_builds_and_loads_no_prior_and_trains_nothing(view):
    """With a model applied that is not among the models listed, one deleted since it was applied, the Prior step says
    so first in either view and its button is greyed with the words of the model step; the Training step says the same,
    first, before the prior it needs, in either view, and no other lock of its own: its load view speaks of no saved
    posterior."""
    facts = prior_facts(**(BUILD if view == "build" else SAVED), unlisted="NADROWSKI")
    assert _said(facts)[0] == UNLISTED, _said(facts)
    assert reason_beside(facts, live=False, nothing_to_apply=False).startswith(
        "Cannot start yet: this model is not listed"), reason_beside(facts, live=False, nothing_to_apply=False)
    training = set_training_facts(unlisted="NADROWSKI", needs_prior=True)
    assert _said(training) == [UNLISTED, ("lock", "Needs a prior: build or load one in step 2, Prior.")], _said(training)
    from core.gui.step_facts import load_facts
    loads = load_facts(unlisted="NADROWSKI", needs_prior=True, chosen=False, saved=False, error="unread",
                       record_model="HOPF", model="NADROWSKI", trained_with="p1", in_use="p2")
    assert _said(loads) == _said(training), "the load view speaks of a saved posterior none is listed for"
    assert UNLISTED not in (_said(prior_facts(**BUILD)) + _said(set_training_facts(needs_prior=True))
                            + _said(load_facts(needs_prior=True)))


# ── the build view ──
@pytest.mark.parametrize("steps, sentence", [
    (None, "Tests 102,400 candidates (50 rounds of 2,048), then walks outward until 175,000 stable sets are collected."),
    (40000, "Tests 102,400 candidates (50 rounds of 2,048), each integrated over 40,000 steps, then walks outward until "
            "175,000 stable sets are collected."),
])
def test_what_a_build_costs_and_when_the_steps_are_said(steps, sentence):
    """What a build costs, from the three settings it reads, with the steps each candidate is integrated over only when
    a configuration is there to say them; never a "?" in their place, and nothing at all while a setting cannot be
    read."""
    assert _said(prior_facts(**BUILD, steps=steps))[0] == ("info", sentence)
    for missing in ("rounds", "batch", "stable"):
        assert not any(fact.sentence.startswith("Tests") for fact in prior_facts(**{**BUILD, missing: None}))


@pytest.mark.parametrize("took, sentence, words", [
    (None, "No prior has been built on this computer yet, so the time is not known.", "Build a new prior"),
    ((92.0, "retrain_prior"), "About a minute and a half: the last build on this computer took 1 min 32 s.",
     "Build a new prior (about a minute and a half)"),
    ((45.0, ""), "About a minute: the last build on this computer took 45 s.", "Build a new prior (about a minute)"),
    ((3725.0, ""), "About an hour: the last build on this computer took 1 h 2 min.", "Build a new prior (about an hour)"),
    ((-60.0, ""), "The last build on this computer has no length that can be read, so the time is not known.",
     "Build a new prior"),
    ((0.0, ""), "The last build on this computer has no length that can be read, so the time is not known.",
     "Build a new prior"),
    ((LONGEST_BUILD_S + 1.0, ""),
     "The last build on this computer has no length that can be read, so the time is not known.", "Build a new prior"),
    ((math.nan, ""), "The last build on this computer has no length that can be read, so the time is not known.",
     "Build a new prior"),
], ids=["none", "92 s", "45 s", "an hour", "a clock set back", "nothing", "past a week", "not a number"])
def test_how_long_a_build_takes(took, sentence, words):
    """How long a build takes is what the last build on this computer took, rounded as a person says it in the button's
    bracket and to the second in the fact. A length a clock set wrong gave, below nothing or past a week, is no length:
    no bracket, and never a negative time."""
    facts = prior_facts(**BUILD, took=took)
    assert ("info", sentence) in _said(facts)
    assert build_words(took) == words


def test_a_length_is_said_to_the_second():
    assert [length_words(seconds) for seconds in (0, 45, 60, 92, 600, 3600, 3725, 7200.4)] == [
        "0 s", "45 s", "1 min", "1 min 32 s", "10 min", "1 h", "1 h 2 min", "2 h"]
    assert [build_length(took) for took in (None, (), ("x",), (5.0, ""), (-5.0, ""), (math.inf, ""))] == [
        None, None, None, 5.0, None, None]


# ── what blocks ──
def test_what_stops_a_load_or_a_build_comes_first_with_its_words():
    """No model applied blocks, as the step's need, with its own words; no bounds file chosen, a file that cannot be
    read and no saved prior chosen are errors; each comes before every other fact and names its words beside the
    button."""
    facts = prior_facts(view="saved", needs=True, bounds_error="Choose a bounds file.",
                        bounds_blocks="no bounds file is chosen", prior_error="Choose a saved prior.",
                        prior_blocks="no saved prior is chosen")
    assert _said(facts)[:3] == [("lock", "Needs a model: apply one in step 1, Model and options."),
                                ("err", "Choose a bounds file."), ("err", "Choose a saved prior.")]
    assert reason_beside(facts, live=False, nothing_to_apply=False) == "Cannot start yet: needs a model, and 2 more above."
    build = prior_facts(**BUILD, attention=["The units say so."], name_facts=[Fact("err", "Type a name.",
                                                                                     "a name is needed")])
    assert _said(build)[0] == ("err", "Type a name.") and ("warn", "The units say so.") in _said(build)


# ── what is said of a file and of a prior ──
@pytest.mark.parametrize("mode, reads", [
    ("chi", "a frequency response"), ("forced", "a spontaneous recording and one driven recording"),
    ("spontaneous", "a spontaneous recording only")])
def test_what_a_bounds_file_is_is_said_in_one_line(mode, reads):
    assert bounds_words(["k", "lam"], ["x_scale", "t_scale", "T"], mode == "forced", mode) == (
        "5 parameters: 2 of the model (k, lam) and 3 scales (x_scale, t_scale, T). "
        + ("It has a forcing section. " if mode == "forced" else "It has no forcing section. ")
        + f"With the kind of observation applied in step 1, a posterior trained on it reads: {reads}.")
    assert bounds_words(["k"], ["x_scale"], True, "forced").startswith("2 parameters: 1 of the model (k) and 1 scale (")


def test_a_bounds_file_of_a_draft_that_trains_for_an_experiment_says_nothing_of_what_a_posterior_reads():
    """A draft that trains for an experiment reads what the experiment records, whatever kind of observation the file
    declares, so the line under the list says no kind of observation."""
    assert bounds_words(["k", "lam"], ["x_scale", "t_scale", "T"], True, None) == (
        "5 parameters: 2 of the model (k, lam) and 3 scales (x_scale, t_scale, T). It has a forcing section.")


def test_a_bounds_file_with_no_scale_names_none(tmp_path):
    """A bounds file with no section of scales, one written here, says its parameters are all the model's, and names no
    scale."""
    from core.Helpers import file_manager
    box = tmp_path / "no_scales.txt"
    box.write_text("# Parameters\ntau_hb in (0.1, 10)\ntau_m in (0.1, 10)\nC_min in (0, 1)\n", encoding="utf-8")
    params, scales, forcing, _ = file_manager.parse_bounds_file(str(box))
    assert (len(params), len(scales), len(forcing)) == (3, 0, 0)
    said = bounds_words(list(params), list(scales), bool(forcing), "spontaneous")
    assert said == ("3 parameters, all of the model (tau_hb, tau_m, C_min). It has no forcing section. With the kind of "
                    "observation applied in step 1, a posterior trained on it reads: a spontaneous recording only.")
    assert bounds_words(["k"], ["x_scale"], False, "chi").startswith(
        "2 parameters: 1 of the model (k) and 1 scale (x_scale).")


def test_a_prior_is_said_by_what_it_was_built_on():
    assert prior_in_use("retrain_prior", "master_tier1.txt", 13) == (
        "retrain_prior", "Built on master_tier1.txt, 13 parameters. Saved as a record.")
    assert prior_in_use("Unnamed prior, 1 Oct 2026, 22:29", None, 12)[1] == (
        "Built on limits typed by hand, 12 parameters. Saved as a record.")
    assert prior_in_use("", "master.txt", 3) == ("", "")
    assert saved_prior_words("1 Oct 2026, 22:29", "NADROWSKI", 13, "master_tier1.txt") == (
        "Made 1 Oct 2026, 22:29, for NADROWSKI: 13 parameters, built on master_tier1.txt.")


# ── the third step's load view ──
#: What every load's facts are read with but the row a test looks at: a posterior of the model in use, selected, trained
#: with the prior in use.
LOADED = dict(record_model="NADROWSKI", model="NADROWSKI", trained_with="p1", trained_with_label="retrain_prior",
              in_use="p1", in_use_label="retrain_prior")


@pytest.mark.parametrize("changed, said", [
    ({}, [("fine", "Trained with retrain_prior, the prior in use.")]),
    ({"trained_with": "p0", "trained_with_label": "old_prior"},
     [("warn", "Trained with old_prior; the prior in use is retrain_prior. Calibration and a narrowing round will "
               "refuse "
               "this pair. Load old_prior in step 2 first.")]),
    ({"trained_with": "p0", "trained_with_label": ""},
     [("warn", "Trained with a prior no longer in Records; the prior in use is retrain_prior. Calibration and a "
               "narrowing "
               "round will refuse this pair.")]),
    ({"trained_with": None}, []),
    ({"needs_prior": True}, [("lock", "Needs a prior: build or load one in step 2, Prior.")]),
    ({"chosen": False}, [("err", "Choose a saved posterior.")]),
    ({"chosen": False, "saved": False},
     [("err", "No posterior is saved yet: start a training with 'Set up a training instead…'.")]),
    ({"error": "The posterior cannot be read: StoreError: gone."}, [("err", "The posterior cannot be read: StoreError: "
                                                                            "gone.")]),
    ({"record_model": "HOPF"}, [("err", "This posterior was made for the model HOPF.")]),
    ({"others_pending": ["Step 2, Prior, has changes that are not applied. This run uses what is in use: "
                         "retrain_prior."]},
     [("fine", "Trained with retrain_prior, the prior in use."),
      ("warn", "Step 2, Prior, has changes that are not applied. This run uses what is in use: retrain_prior.")]),
], ids=["the prior in use", "another prior", "a prior no longer in Records", "a record that names no prior",
        "no prior in use", "nothing chosen", "nothing saved", "a record that cannot be read", "another model",
        "another step's change"])
def test_the_load_view_compares_the_prior(changed, said):
    """The facts of the load view: the prior the posterior selected was trained with, against the prior in use, said and
    never blocking; a posterior trained with another prior names it and says to load it in step 2; with no prior in use,
    a lock and no comparison; nothing chosen, nothing saved, a record that cannot be read, or one of another model,
    each an error with its words beside the button. Another step's change not applied is said."""
    from core.gui.step_facts import load_facts
    facts = load_facts(**{**LOADED, **changed})
    assert _said(facts) == said
    blocks = {"needs_prior": "needs a prior", "chosen": "no saved posterior is chosen",
              "error": "the posterior cannot be read", "record_model": "this posterior is for another model"}
    held = [fact.blocks for fact in facts if fact.blocks]
    named = next((key for key in blocks if key in changed), None)
    if named == "chosen" and changed.get("saved") is False:
        assert held == ["no posterior is saved yet"]
    else:
        assert held == ([blocks[named]] if named else []), held


def test_the_narrowed_question_says_what_loading_it_means():
    """Before a posterior from a narrowing round is loaded, its question says around which observation it was narrowed,
    what it is valid for and what loading it means, in its own words; the answer that loads it is the page's button."""
    from core.gui.step_facts import narrowed_question
    assert narrowed_question("retrain_round1", "cell_a") == (
        "Load a posterior from a narrowing round?",
        "retrain_round1 was narrowed around the observation cell_a. It is valid only near that observation; elsewhere "
        "it "
        "has seen no training simulations and gives confident answers that are wrong.",
        "If you load it: calibration runs on the narrowed prior; inference on any other observation asks first; a "
        "further narrowing round can only be drawn around the same observation.",
        "Load this posterior")
    assert narrowed_question("Unnamed posterior, 3 Oct 2026, 03:12", "")[1].startswith(
        "Unnamed posterior, 3 Oct 2026, 03:12 was narrowed around an observation no longer in Records. It is valid")


# ── the third step's training ──
def test_the_memory_lines_say_what_is_in_force_and_what_the_last_run_ran_with():
    """The memory limit as the run's line says it, where it was set, and the last run's sentence after it, led by
    "Information."; the build of a prior says no memory line."""
    from core.gui.memory_limit import InForce, limit_words
    from core.gui.run import ends
    for force, words in ((InForce(None, "none", ""), "No memory limit is set on this computer."),
                         (InForce(6.0, "setting", ""),
                          "Memory limit: 6 GiB for each batch of simulations (set in Settings, This computer)."),
                         (InForce(4.5, "environment", "4.5"),
                          "Memory limit: 4.5 GiB for each batch of simulations (set by PRISM_VRAM_CEILING_GIB).")):
        assert limit_words(force) == words
    last = {"name": "retrain", "memory_limit": {"gib": 6.0, "source": "setting", "computer": "here"}}
    memory = f"{limit_words(InForce(6.0, 'setting', ''))} {ends.last_run_sentence(last)}"
    facts = set_training_facts(memory=memory)
    assert ("info", memory) in _said(facts)
    assert memory.endswith("The last run on this computer (retrain) ran with a limit of 6 GiB.")
    assert not any("Memory limit" in fact.sentence for fact in prior_facts(**BUILD))


def test_a_choice_not_applied_elsewhere_is_said_and_does_not_block():
    """A step whose page shows a change it has not applied is named, with what this run uses of it, as an attention: the
    run uses what is in use."""
    said = pending_words(2, "Prior", "retrain_prior")
    assert said == "Step 2, Prior, has changes that are not applied. This run uses what is in use: retrain_prior."
    facts = set_training_facts(others_pending=[said, pending_words(1, "Model and options", "Nadrowski")])
    assert _said(facts)[-2:] == [
        ("warn", said),
        ("warn", "Step 1, Model and options, has changes that are not applied. This run uses what is in use: Nadrowski.")]
    assert not any(fact.blocks for fact in facts)
    model = pending_words(1, "Model and options", "Nadrowski")
    for view in (BUILD, SAVED):                      # a prior's build and load read the model step 1 holds
        facts = prior_facts(others_pending=[model], **view)
        assert _said(facts)[-1] == ("warn", model) and not any(fact.blocks for fact in facts), _said(facts)


def test_needs_a_prior_blocks_first():
    """With no prior in use nothing can be trained: blocked, first, with its words beside the button."""
    facts = set_training_facts(needs_prior=True, name_facts=[Fact("err", "Type a name.", "a name is needed")])
    assert facts[0] == Fact("lock", "Needs a prior: build or load one in step 2, Prior.", "needs a prior")
    assert reason_beside(facts, live=False, nothing_to_apply=False) == (
        "Cannot start yet: needs a prior, and 1 more above.")


# ── the plan in use ──
class _Row:
    """A row a plan fills, as the plan's sentences read it: its key, its label, its usual value and its value now."""

    def __init__(self, key, label, usual, value, *, wrong=False):
        self.key, self._label, self._usual, self._value, self._wrong = key, label, usual, value, wrong
        self.kept = False

    def label_text(self):
        return self._label

    def usual(self):
        return self._usual

    def value(self):
        return self._value

    def in_error(self):
        return self._wrong


class _Step:
    """A step a plan fills, as the plan's sentences read it: its rows, what its form holds and what it holds applied."""

    def __init__(self, step, rows, applied=None):
        self.step, self._rows, self._applied = step, {row.key: row for row in rows}, applied

    def plan_fields(self):
        return self._rows

    def plan_read(self, applied):
        if applied:
            return dict(self._applied or {})
        return {key: row.value() for key, row in self._rows.items()}


def _screen(source=None, *, batches=10000, width=256, rotate=True, applied_rotate=True, state="unread"):
    """A screen of the three steps as the plan's sentences read it: the batches and the network width typed on Training,
    the rotation chosen on step 1 and applied there, ``source`` in use and ``state`` the plan file's last reading: its
    hash, None for a file gone, or not read yet."""
    from types import SimpleNamespace
    from core.gui import plans
    model = _Step("model", [_Row("reparam_rotate", "Rotation", True, rotate)], {"reparam_rotate": applied_rotate})
    prior = _Step("prior", [_Row("bounds", "Bounds file", None, "master.txt")], {"bounds": "master.txt"})
    training = _Step("training", [_Row("num_runs", "Batches", 5000, batches),
                                  _Row("hidden_features", "Network width", 128, width)])
    return SimpleNamespace(plan_source=source, plan_file=plans.UNREAD if state == "unread" else state,
                           step_pages=lambda: (model, prior, training))


def _source(kind="plan", name="retrain", values=None):
    from datetime import datetime
    from pathlib import Path
    from core.gui import plans
    held = values if values is not None else {("Training", "num_runs"): 10000, ("Training", "hidden_features"): 256,
                                              ("Prior", "bounds"): "master.txt"}
    return plans.PlanSource(kind, name, Path("plans/nadrowski/retrain.txt") if kind == "plan" else None, "a" * 64,
                            datetime(2026, 10, 6, 12, 4), held)


def _plan_said(screen, headings=("Model and options", "Prior", "Training")):
    from core.gui import plans
    return [(fact.kind, fact.sentence) for fact in plans.plan_facts(screen, headings)]


def test_plan_facts_say_each_sentence():
    """What "Before you start" says of the plan, word for word: no plan with every setting usual, or with each departure
    from the usual named; a plan whose settings are in use as written, counted, or each departure from it named, against
    the plan's value; a record or a run as the source; a plan file changed or removed since its fill. Every departure
    named, none cut, in the steps' order; only the changed file's is "Attention.", and none blocks."""
    assert _plan_said(_screen(batches=5000, width=128)) == [("info", "No plan. Every setting is at its usual value.")]
    assert _plan_said(_screen(rotate=False, applied_rotate=False)) == [
        ("info", "No plan. 3 settings differ from the usual: Rotation off (usual on); Batches 10,000 (usual 5,000); "
                 "Network width 256 (usual 128).")]
    assert _plan_said(_screen(batches=5000, width=128, applied_rotate=False)) == [
        ("info", "No plan. 1 setting differs from the usual: Rotation off (usual on).")]
    assert _plan_said(_screen(_source())) == [("info", "Plan retrain. Its 3 settings are in use as written.")]
    assert _plan_said(_screen(_source(values={("Training", "num_runs"): 10000}), width=128)) == [
        ("info", "Plan retrain. Its 1 setting is in use as written.")]
    assert _plan_said(_screen(_source(values={("Calibration", "n_cal"): 100}), batches=5000, width=128)) == [
        ("info", "Plan retrain. This step reads none of its settings.")]
    assert _plan_said(_screen(_source(), batches=9500, width=128, applied_rotate=False)) == [
        ("info", "Plan retrain, with 3 changes: Rotation off (usual on); Batches 9,500 (plan 10,000); Network width "
                 "128 (plan 256).")]
    assert _plan_said(_screen(_source(), batches=9500)) == [
        ("info", "Plan retrain, with 1 change: Batches 9,500 (plan 10,000).")]
    assert _plan_said(_screen(_source("record", "retrain_posterior"), batches=9500)) == [
        ("info", "Settings from record retrain_posterior, with 1 change: Batches 9,500 (record 10,000).")]
    assert _plan_said(_screen(_source("run", "retrain_3"))) == [
        ("info", "Settings from run retrain_3. Its 3 settings are in use as written.")]
    assert _plan_said(_screen(_source(), state="b" * 64)) == [
        ("info", "Plan retrain. Its 3 settings are in use as written."),
        ("warn", "retrain.txt has been changed since its settings were filled in on 6 Oct 2026, 12:04. The forms hold "
                 "the earlier values; fill again to take the changes.")]
    assert _plan_said(_screen(_source(), state=None)) == [
        ("info", "Plan retrain. Its 3 settings are in use as written."),
        ("warn", "retrain.txt is no longer in the plans folder. The forms hold the values filled from it on 6 Oct "
                 "2026, 12:04.")]
    assert _plan_said(_screen(_source(), state="a" * 64)) == [
        ("info", "Plan retrain. Its 3 settings are in use as written.")]
    from dataclasses import replace
    from pathlib import Path
    record = replace(_source("record", "retrain_posterior"), path=Path("retrain_posterior.json"))
    assert _plan_said(_screen(record, state="b" * 64))[1:] == [], "a record's source was said to be a changed file"


def test_plan_facts_read_the_form_of_their_own_step_and_what_the_others_hold():
    """A step's run reads its own form and what the earlier steps hold: the last of the headings handed is read from its
    form, each earlier one from what its step holds; a step the run does not read says nothing; a setting in error on
    the form is no departure, its own line says it; a bounds file the source does not hold has no usual to depart
    from."""
    from core.gui import plans
    screen = _screen(rotate=False, applied_rotate=True, batches=5000, width=128)
    assert _plan_said(screen) == [("info", "No plan. Every setting is at its usual value.")]
    assert _plan_said(screen, ("Model and options",)) == [
        ("info", "No plan. 1 setting differs from the usual: Rotation off (usual on).")]
    wrong = _screen(batches=0, width=128)
    training = next(page for page in wrong.step_pages() if page.step == "training")
    training.plan_fields()["num_runs"]._wrong = True
    assert _plan_said(wrong) == [("info", "No plan. Every setting is at its usual value.")]
    assert plans.plan_line(_screen(_source(), batches=9500), ("Model and options", "Prior", "Training")) == (
        "Plan: retrain, 1 change")
    assert plans.plan_line(_screen(_source(), batches=9500, width=64), ("Model and options", "Prior", "Training")) == (
        "Plan: retrain, 2 changes")
    assert plans.plan_line(_screen(_source()), ("Model and options",)) == "Plan: retrain"
    assert plans.plan_line(_screen(), ("Model and options",)) == "No plan"
    assert plans.plan_line(_screen(_source("record", "retrain_posterior")), ("Model and options",)) == (
        "Settings from record retrain_posterior")


# ── the lead beside the button ──
#: The blocks that neither waiting nor an edit on the page lifts: a model inference cannot take, no model to train, a
#: file or a record that cannot be read, and a record made for another model.
FINAL = ("this model cannot be used", "no model can be trained", "the bounds file cannot be read", "the prior cannot be read",
         "this prior is for another model", "the posterior cannot be read", "this posterior is for another model",
         "the experiment cannot be read", "the design cannot be read")
#: The blocks a person lifts on the page: a field, a choice (a model listed for the new design in place of one of
#: today's design held), a name, a step applied, a record chosen or made, a prior or a posterior loaded (a posterior
#: trained on sets of recordings in place of one of today's design, for the Checks step).
YET = ("a setting cannot be used", "this model is not listed", "the limits typed cannot be used",
       "the model is too slow for these frames", "the last start was refused", "needs a model",
       "no bounds file is chosen", "no saved prior is chosen", "no prior is saved yet", "needs a prior",
       "no saved posterior is chosen", "no posterior is saved yet",
       "the name cannot be used", "a name is needed", "the note cannot be used",
       "the units file chosen cannot be used", "needs a posterior",
       "the posterior in use is not one of sets of recordings", "the posterior in use has several variables",
       "the prior in use is not the posterior's own",
       "the cell does not fit", "no cell file is chosen", "the table of recordings is not complete",
       "a recording cannot be used", "the variables recorded cannot be used", "needs an observation",
       "the observation cannot be used", "needs an experiment", "this model has no experiment to train for")


def test_every_block_the_pages_say_is_known_to_be_lifted_on_the_page_or_not():
    """Every block a page of the rebuilt steps can say beside its button, read from the names of the facts' module, the
    form's and the pages' that end in BLOCKS, is either lifted on the page and reads "Cannot start yet:", or is not and
    reads "Cannot start:". A block added without a place in one of the two fails here."""
    from core.gui import step_facts
    from core.gui.panels.inference import config_tab, infer_tab, posterior_tab, prior_tab, tsnpe_tab, validate_tab
    from core.gui.widgets import form
    said = {value for module in (step_facts, form, config_tab, prior_tab, posterior_tab, validate_tab, infer_tab,
                                 tsnpe_tab)
            for name, value in vars(module).items() if name.endswith("BLOCKS") and isinstance(value, str)}
    said |= {form.NEEDS_A_NAME}
    assert set(step_facts.FINAL_BLOCKS) == set(FINAL)
    assert said == set(FINAL) | set(YET), (sorted(said - set(FINAL) - set(YET)), sorted((set(FINAL) | set(YET)) - said))


@pytest.mark.parametrize("words", FINAL + YET)
def test_the_lead_beside_the_button_says_whether_the_page_can_lift_the_block(words):
    """One block: "Cannot start:" for a block no wait or edit on the page lifts, "Cannot start yet:" for one the page
    lifts. Two: the lead is the first's, the one its words name. A run live says so, whatever blocks."""
    lead = "Cannot start:" if words in FINAL else "Cannot start yet:"
    one = (Fact("err", "A sentence.", words),)
    assert reason_beside(one, live=False, nothing_to_apply=False) == f"{lead} {words}."
    other = "a name is needed" if words in FINAL else "the prior cannot be read"
    two = (Fact("err", "A sentence.", words), Fact("lock", "Another.", other))
    assert reason_beside(two, live=False, nothing_to_apply=False) == f"{lead} {words}, and 1 more above."
    assert reason_beside(two, live=True, nothing_to_apply=False) == "A run is live. Only one runs at a time."


# ── the fifth step, Inference ──
#: What the inference runs on, as the fifth step's facts are read with but where a test looks elsewhere.
INFERRED = "Posterior retrain_posterior, trained for the experiment development."


def test_what_the_inference_runs_on_is_named():
    """The first fact names the posterior in use, what it was trained for; with no posterior in use it blocks, saying
    where to get one, and with one of today's design it blocks, saying it is not one of sets of recordings, each as a
    block a person lifts on the page."""
    from core.gui.step_facts import SET_INFER_USES_TEXT, NOT_ON_SETS_POSTERIOR_INFER_TEXT, set_inference_facts
    assert SET_INFER_USES_TEXT.format("retrain_posterior", "development") == (
        "Posterior retrain_posterior, trained for the experiment development."), SET_INFER_USES_TEXT
    assert _said(set_inference_facts(uses=INFERRED)) == [("info", INFERRED)]
    none = set_inference_facts(uses="")
    assert _said(none) == [("lock", "Needs a posterior: train one in step 3, or load a saved one.")]
    assert reason_beside(none, live=False, nothing_to_apply=False) == "Cannot start yet: needs a posterior."
    earlier = set_inference_facts(uses="", earlier=True)
    assert _said(earlier) == [("lock", NOT_ON_SETS_POSTERIOR_INFER_TEXT)]
    assert reason_beside(earlier, live=False, nothing_to_apply=False) == (
        "Cannot start yet: the posterior in use is not one of sets of recordings.")


def test_a_narrowed_posterior_is_said():
    """A posterior narrowed around one observation is said, by that observation's label, as an "Attention." that
    blocks nothing: the question at the press asks for the consent. One that is not narrowed says nothing of it."""
    from core.gui.step_facts import set_inference_facts
    held = set_inference_facts(uses=INFERRED, narrowed_words="cell_a")
    assert ("warn", "This posterior was narrowed around the observation cell_a and is valid only near it.") in (
        _said(held))
    assert not any(fact.blocks for fact in held)
    assert not any("narrowed" in sentence for _kind, sentence in _said(set_inference_facts(uses=INFERRED)))


def test_what_stops_the_table_or_the_cell_blocks_as_an_edit_lifts_it():
    """What stops the table of recordings or the cell is said as an "Error.", first, and beside the button, as words a
    person lifts on the page; what the run writes beyond its records is an "Information." that blocks nothing."""
    from core.gui.step_facts import (BENCH_SAVED_TEXT, CELL_BLOCKS, CELL_PROBLEM_TEXT, NO_RECORDING_TEXT,
                                     TABLE_BLOCKS, set_inference_facts)
    table = set_inference_facts(uses=INFERRED, troubles=((NO_RECORDING_TEXT, TABLE_BLOCKS),),
                                writes=BENCH_SAVED_TEXT.format("obs_1"))
    assert _said(table) == [("err", NO_RECORDING_TEXT), ("info", INFERRED), ("info", BENCH_SAVED_TEXT.format("obs_1"))]
    assert reason_beside(table, live=False, nothing_to_apply=False) == (
        "Cannot start yet: the table of recordings is not complete.")
    misfit = set_inference_facts(uses=INFERRED, troubles=((CELL_PROBLEM_TEXT.format("missing ND parameters k"),
                                                           CELL_BLOCKS),))
    assert reason_beside(misfit, live=False, nothing_to_apply=False) == "Cannot start yet: the cell does not fit."
    assert not any(fact.blocks for fact in set_inference_facts(uses=INFERRED, writes=BENCH_SAVED_TEXT.format("o")))


# ── the sixth step, the narrowing round ──
#: What the round uses, as its facts are read with but where a test looks elsewhere.
ROUND = dict(uses="Posterior retrain_posterior and its prior retrain_prior; observation cell_b, a simulated cell, 2 s.",
             prior_own="retrain_prior", total="3 trainings of up to 6 hours each: about 18 hours on the graphics card.")


def test_what_the_round_uses_is_named():
    """The round names what it uses: the posterior in use and its prior, the observation, where it came from and how
    long its recordings are, when every one is as long; with one of the three missing, each missing one blocks, as a
    load or a run on the page lifts it."""
    from core.gui.step_facts import round_facts, round_uses
    two = [{"length": 2.0}, {"length": 2.0}]
    body = {"source": {"kind": "simulated", "recordings": two}}
    assert round_uses("retrain_posterior", "retrain_prior", "cell_b", body) == ROUND["uses"]
    assert round_uses("retrain_posterior", "retrain_prior", "bench_3", {"source": {
        "kind": "experimental", "recordings": [{"length": 12.0}]}}) == (
        "Posterior retrain_posterior and its prior retrain_prior; observation bench_3, your own recordings, 12 s.")
    uneven = {"source": {"kind": "experimental", "recordings": [{"length": 12.0}, {"length": 4.0}]}}
    for held in (None, uneven, {"source": {"kind": "simulated"}}, {"source": {"kind": "simulated", "T_obs_s": 4.5}}):
        assert round_uses("p", "q", "o", held) == "Posterior p and its prior q; observation o.", held
    # an observation of an experiment of several variables says which its recordings record; one of a single says none
    several = {"channels": [{"name": "x"}, {"name": "p"}]}
    for recorded, named in ((["x"], "of the variable x"), (["x", "p"], "of the variables x and p")):
        held = {**body, "conditioning": {**several, "variables": recorded}}
        assert round_uses("p", "q", "o", held) == (
            f"Posterior p and its prior q; observation o, a simulated cell, 2 s, {named}."), recorded
        assert round_uses("p", "q", "o", {**uneven, "conditioning": held["conditioning"]}) == (
            f"Posterior p and its prior q; observation o, {named}."), recorded
    for conditioning in ({"channels": [{"name": "x"}], "variables": ["x"]}, {"channel": "x"}, several, None):
        assert round_uses("retrain_posterior", "retrain_prior", "cell_b", {**body, "conditioning": conditioning}) == (
            ROUND["uses"]), conditioning
    assert ("info", ROUND["uses"]) in _said(round_facts(**ROUND))
    held = round_facts(needs=("posterior", "prior", "observation"))
    assert [fact.blocks for fact in held if fact.blocks] == ["needs a posterior", "needs a prior",
                                                             "needs an observation"]
    assert reason_beside(held, live=False, nothing_to_apply=False) == "Cannot start yet: needs a posterior, and 2 more above."


def test_what_the_fifth_step_holds_says_the_variables_of_an_experiment_of_several():
    """An observation of an experiment of several variables says those its recordings record; one of an experiment of one
    variable says what it always did, and so does one made before an observation held several, whose record names its one
    channel and no variables."""
    from core.gui.step_facts import observation_in_use
    several = {"channels": [{"name": "x"}, {"name": "p"}]}
    source = {"kind": "experimental", "recordings": [{"length": 2.0}]}
    for recorded, said in ((["x"], "It records x alone. Saved as a record."),
                           (["x", "p"], "It records x and p. Saved as a record.")):
        held = {"mode": "sets", "source": source, "conditioning": {**several, "variables": recorded}}
        assert observation_in_use("obs_1", held) == ("obs_1", said)
    for conditioning in ({"channels": [{"name": "x"}], "variables": ["x"]}, {"channel": {"name": "x"}}, several, None):
        held = {"mode": "sets", "source": source, "conditioning": conditioning}
        assert observation_in_use("obs_1", held) == ("obs_1", "Saved as a record."), conditioning
    assert observation_in_use("obs_1", {"source": {"kind": "simulated", "T_obs_s": 2.0}}) == (
        "obs_1", "A simulated cell, 2 s. Saved as a record.")
    assert observation_in_use("obs_1", None) == ("obs_1", "Saved as a record.")


def test_an_outside_reading_names_the_variable_its_number_is_of():
    """A number past the range the training read is said with the variable it is of, and with both for a number of a
    pair; one of a posterior of one variable, whose record names none, reads as it did."""
    from core.gui.step_facts import recording_readings
    def said(**held) -> str:
        past = {"name": "offset", "set": None, "value": 9.0, "lo": 0.1, "hi": 0.9, **held}
        warned, _means = recording_readings([{"recording": 1, "outside": True, "past_range": [past]}],
                                            {1: "spontaneous, 2 s"})
        assert warned.kind == "warn"
        return warned.sentence.removeprefix("Recording 1 (spontaneous, 2 s): outside what the training saw: ")

    assert said(variable="p") == "offset of p lies at 9, past the range the training read, 0.1 to 0.9."
    assert said(variable="x") == "offset of x lies at 9, past the range the training read, 0.1 to 0.9."
    assert said(name="coherence_01", variable="x-p") == (
        "coherence_01 of x and p lies at 9, past the range the training read, 0.1 to 0.9.")
    assert said() == said(variable=None) == "offset lies at 9, past the range the training read, 0.1 to 0.9."


def test_a_posterior_of_several_variables_blocks_the_round_before_anything_else():
    """A narrowing round works for a posterior of one variable only: one of several is said so first, naming it and its
    variables, "Blocked." until another posterior is loaded or made, whatever else is missing."""
    from core.gui.step_facts import ROUND_SEVERAL_TEXT, round_facts
    said = ROUND_SEVERAL_TEXT.format("two", "x and p")
    assert said == ("Posterior two was trained on the variables x and p. A narrowing round works for a posterior of "
                    "one variable only.")
    held = round_facts(**ROUND, several=said, needs=("observation",))
    assert _said(held)[0] == ("lock", said) and ("info", ROUND["uses"]) in _said(held)
    assert [fact.blocks for fact in held if fact.blocks] == ["the posterior in use has several variables",
                                                             "needs an observation"]


def test_what_is_said_of_a_csvs_columns_names_the_variables_read_from_the_last_of_them():
    """What a .csv of several columns is read as: its count of columns, and which of them, always the last, are read as
    the variables recorded, by their names in the order of the columns. Nothing for one of one column, for a file whose
    columns were not counted, and with no variable to read."""
    from core.gui.step_facts import columns_words
    for columns, names, said in (
            (2, ("x",), "Holds 2 columns: the last is read as x."),
            (3, ("x",), "Holds 3 columns: the last is read as x."),
            (2, ("x", "p"), "Holds 2 columns: they are read as x and p, in that order."),
            (3, ("x", "p"), "Holds 3 columns: the last 2 are read as x and p, in that order."),
            (5, ("x", "p", "q"), "Holds 5 columns: the last 3 are read as x, p and q, in that order."),
            (1, ("x",), ""), (None, ("x",), ""), (None, ("x", "p"), ""), (3, (), "")):
        assert columns_words(columns, names) == said, (columns, names)


def test_a_csv_that_may_hold_a_variable_not_ticked_where_another_is_read_is_warned_of():
    """A .csv with a column, or more, for each of the posterior's variables, read for fewer, may hold one left out where
    one ticked is read: its line is then a warning that says which. Nothing is warned of where every variable is read,
    where the file holds too few columns to hold them all, where those ticked are the last the file would hold, and for
    a posterior of one variable, whose line is the information it was."""
    from core.gui.step_facts import columns_fact, columns_words
    every, three = ("x", "p"), ("x", "p", "q")
    for columns, names, held, said in (
            (2, ("x",), every, "Holds 2 columns: the last is read as x. The file may hold p there: to read x alone, give "
                               "one whose last column is x."),
            (3, ("x",), every, "Holds 3 columns: the last is read as x. The file may hold p there: to read x alone, give "
                               "one whose last column is x."),
            (3, ("x", "q"), three, "Holds 3 columns: the last 2 are read as x and q, in that order. The file may hold p "
                                   "and q there: to read x and q alone, give one whose last columns are those."),
            (4, ("x",), three, "Holds 4 columns: the last is read as x. The file may hold q there: to read x alone, give "
                               "one whose last column is x.")):
        fact = columns_fact(columns, names, held)
        assert (fact.kind, fact.sentence, fact.blocks) == ("warn", said, ""), (columns, names)
    for columns, names, held in ((2, every, every), (3, every, every), (2, ("p",), every), (2, ("x", "q"), three),
                                 (3, ("p", "q"), three), (2, ("x",), ("x",)), (3, ("x",), ("x",))):
        fact = columns_fact(columns, names, held)
        assert (fact.kind, fact.sentence) == ("info", columns_words(columns, names)), (columns, names)
    assert columns_fact(1, ("x",), every) is None and columns_fact(None, ("x",), every) is None


def test_a_prior_that_is_not_the_posteriors_own_blocks():
    """The prior in use must be the one the posterior was trained with: "Fine." when it is; when it is not, an "Error."
    naming both and the one to load, which a load in step 2 lifts."""
    from core.gui.step_facts import round_facts
    assert ("fine", "This posterior was trained with the prior in use, retrain_prior.") in _said(round_facts(**ROUND))
    held = round_facts(**{**ROUND, "prior_own": ("retrain_prior", "other_prior")})
    assert ("err", "This posterior was trained with retrain_prior; the prior in use is other_prior. Load retrain_prior "
                   "in step 2.") in _said(held)
    assert reason_beside(held, live=False, nothing_to_apply=False) == (
        "Cannot start yet: the prior in use is not the posterior's own.")


def test_a_posteriors_prior_no_longer_in_records_is_said_and_asks_for_no_load():
    """When the prior the posterior was trained with is no longer in Records, the round says so in a sentence of its
    own, as the Training step's load view says it, which asks for nothing that cannot be loaded; it still blocks."""
    from core.gui.step_facts import round_facts
    held = round_facts(**{**ROUND, "prior_own": ("", "other_prior")})
    assert ("err", "This posterior was trained with a prior no longer in Records; the prior in use is other_prior. A "
                   "narrowing round refuses this pair.") in _said(held), _said(held)
    assert not any("Load" in sentence or "load" in sentence for _kind, sentence in _said(held)), _said(held)
    assert reason_beside(held, live=False, nothing_to_apply=False) == (
        "Cannot start yet: the prior in use is not the posterior's own.")


def test_the_round_says_how_long_its_trainings_may_take_and_a_tight_region():
    """A round says how long its trainings may take on the card, the posterior in use's count of them at the time each
    is given, as the Training step says its own; a region tighter than 0.99 is an "Attention." that blocks nothing; and
    the posterior made replacing the one in use is said. It says no simulation set, which a round on sets of recordings
    never keeps."""
    from core.gui.step_facts import REGION_TEXT, ROUND_RESULT_TEXT, round_facts, set_total_words
    assert ROUND["total"] == set_total_words(3, 21600.0)
    said = _said(round_facts(**ROUND))
    assert ("info", ROUND["total"]) in said and ("warn", ROUND_RESULT_TEXT) in said, said
    assert not any("simulation" in sentence.lower() for _kind, sentence in said), said
    tight = round_facts(**ROUND, tight=True)
    assert ("warn", REGION_TEXT.format(0.99)) in _said(tight)
    assert REGION_TEXT.format(0.99) == ("Tighter than 0.99. Narrowing removes part of the prior for good; no later "
                                        "round gets it back.")
    assert reason_beside(tight, live=False, nothing_to_apply=False) == ""


# ── step 3, Training, on sets of recordings ──
def _page_said(page) -> list:
    """What "Before you start" says on ``page`` now, each line with its marker."""
    return [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]


def _a_repository(tmp_path):
    """A repository of the test's own holding a model's folder, its two files committed, then one of them changed:
    (the folder, a function that runs git in the repository)."""
    import subprocess
    repository = tmp_path / "repository"
    folder = repository / "models" / "typed"
    folder.mkdir(parents=True)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=suite", "-c", "user.email=suite@example.invalid", *args],
                       cwd=str(repository), check=True, capture_output=True)

    git("init", "-q")
    (folder / "units.txt").write_text("ms nm\n", encoding="utf-8")
    (folder / "development.json").write_text("{}\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "inputs")
    (folder / "development.json").write_text('{"changed": true}\n', encoding="utf-8")
    return folder, git


def test_asking_git_what_is_not_committed_writes_nothing_in_the_repository(tmp_path):
    """Asking git which files under a model's folder are not committed leaves the repository's index as it was, even
    for a committed file whose time changed and whose text did not, which git would otherwise note in its index as it
    reads it: such a write moves what the window watches of the repository, and the window would ask again."""
    import os
    from core.artifacts import provenance
    folder, _git = _a_repository(tmp_path)
    units = folder / "units.txt"
    later = units.stat().st_mtime_ns + 5_000_000_000
    os.utime(units, ns=(later, later))
    index = folder.parents[1] / ".git" / "index"
    before = (index.stat().st_mtime_ns, index.read_bytes())
    assert provenance.uncommitted_under(folder) == ("development.json",)
    assert (index.stat().st_mtime_ns, index.read_bytes()) == before, "asking git wrote its index"


def _not_committed(page) -> list:
    """What "Before you start" says now of the files not committed."""
    return [words for _kind, words in _page_said(page) if "is not committed" in words]


def test_before_you_start_gives_the_total_time_and_names_uncommitted_files_as_attention(tmp_path, monkeypatch):
    """"Before you start" says the prior in use and the experiment with its family, the trainings and how long they may
    take on the card ("3 trainings of up to 6 hours each: about 18 hours on the graphics card"), and the memory limit;
    and each file under the model's folder git does not hold as committed, as a warning that never blocks, once git
    has answered: a changed file is named, and once it is committed nothing is said. Outside a repository nothing is
    said either."""
    from core import config
    from core.gui.step_facts import family_words
    from tests._fixtures import qt_app, training_of_the_typed_model
    from tests._runs import turn_until
    app = qt_app()
    folder, git = _a_repository(tmp_path)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        # The model's folder in a repository of the test's own, once its configuration is made from the real one; its
        # experiments read where they ship.
        experiments = config.experiments_folder(screen.session.draft.model)
        monkeypatch.setattr(config, "experiments_folder", lambda model: experiments)
        monkeypatch.setattr(config, "model_folder", lambda model: folder)
        page.names.name.setText("dev_avg")
        page.read_facts()
        turn_until(app, lambda: _not_committed(page), 10.0)
        said = _page_said(page)
        read = screen.session.draft.read_experiment()
        count = len(cfg.params_dict) + len(cfg.rescale_params)
        assert ("info", f"Information. The prior in use is tier1_prior, {count} parameters, chosen in step 2.") in said, said
        assert ("info", f"Information. The experiment is development, chosen in step 1: "
                        f"{family_words(read.family, read.frame_interval)}.") in said, said
        assert ("info", "Information. 3 trainings of up to 6 hours each: about 18 hours on the graphics card.") in said, said
        assert [(kind, words) for kind, words in said if "is not committed" in words] == [(
            "warn", "Attention. The file development.json under the model's folder is not committed: the records this training "
                    "writes are stamped as made from a changed tree. Commit it before a long run.")], said
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.form.rows["trainings"].widget.setText("1")
        page.form.rows["wall_s"].widget.set_value(5400)
        page.read_facts()
        assert any(kind == "info" and words.startswith("Information. 1 training of up to 1 hour 30 minutes: about ")
                   for kind, words in _page_said(page)), _page_said(page)
        git("add", "-A")
        git("commit", "-q", "-m", "changed")
        page.read_facts()
        turn_until(app, lambda: not _not_committed(page), 10.0)
        monkeypatch.setattr(config, "model_folder", lambda model: tmp_path / "nowhere")
        page.read_facts()
        turn_until(app, lambda: page._uncommitted_of is None, 10.0)
        assert not _not_committed(page), _page_said(page)


def test_the_files_not_committed_are_asked_of_git_off_the_windows_thread_until_the_folder_changes(tmp_path,
                                                                                                  monkeypatch):
    """Git is asked which files under the model's folder are not committed on a thread of its own, never the
    window's, and its answer is held until the folder changes: a reading of the folder as it was asks nothing and says
    what was answered, git having written nothing as it was asked; a file added under it is asked of again, and so is a
    commit, which moves the repository's index; the page is drawn again when each answer comes in."""
    import threading
    from core import config
    from core.artifacts import provenance
    from core.gui.panels.inference.step_page import UNCOMMITTED
    from tests._fixtures import qt_app, training_of_the_typed_model
    from tests._runs import turn_until
    app = qt_app()
    folder, git = _a_repository(tmp_path)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        experiments = config.experiments_folder(screen.session.draft.model)
        monkeypatch.setattr(config, "experiments_folder", lambda model: experiments)
        monkeypatch.setattr(config, "model_folder", lambda model: folder)
        UNCOMMITTED.wait()
        asked, real = [], provenance.uncommitted_under

        def counted(where):
            if Path(where) == folder:
                asked.append(threading.current_thread() is threading.main_thread())
            return real(where)

        monkeypatch.setattr(provenance, "uncommitted_under", counted)
        page.names.name.setText("dev_avg")
        page.read_facts()
        turn_until(app, lambda: _not_committed(page), 10.0)
        assert asked == [False] and "development.json" in _not_committed(page)[0], (asked, _page_said(page))
        settled = len(asked)
        page.read_facts()
        assert (len(asked), page._uncommitted_of, any(asked)) == (settled, None, False) and _not_committed(page), asked
        (folder / "notes.txt").write_text("a note\n", encoding="utf-8")
        page.read_facts()
        turn_until(app, lambda: len(_not_committed(page)) == 2, 10.0)
        assert len(asked) == settled + 1 and not any(asked), asked
        settled = len(asked)
        git("add", "-A")
        git("commit", "-q", "-m", "changed")
        page.read_facts()
        turn_until(app, lambda: not _not_committed(page), 10.0)
        assert len(asked) == settled + 1 and not any(asked), asked


def test_a_change_landing_while_git_is_asked_is_asked_of_again_at_the_next_reading(tmp_path, monkeypatch):
    """Git's answer is held at the folder as it stood when the asking began: a commit that lands while git is asked
    (here, right after git has answered) leaves the folder changed since, so the answer is said as git gave it and the
    next reading asks again, off the window's thread, and the line it no longer holds goes."""
    from core import config
    from tests._fixtures import qt_app, training_of_the_typed_model
    from tests._runs import turn_until
    app = qt_app()
    folder, git = _a_repository(tmp_path)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        experiments = config.experiments_folder(screen.session.draft.model)
        monkeypatch.setattr(config, "experiments_folder", lambda model: experiments)
        monkeypatch.setattr(config, "model_folder", lambda model: folder)

        def committed_meanwhile(real):
            answer = real()
            if len(asked) == 1:
                git("add", "-A")
                git("commit", "-q", "-m", "landed while git was asked")
            return answer

        asked = _git_stood_in(monkeypatch, folder, committed_meanwhile)
        page.names.name.setText("dev_avg")
        page.read_facts()
        turn_until(app, lambda: _not_committed(page), 10.0)
        assert asked == [False] and "development.json" in _not_committed(page)[0], (asked, _page_said(page))
        page.read_facts()
        turn_until(app, lambda: not _not_committed(page), 10.0)
        assert asked == [False, False], asked


def _git_stood_in(monkeypatch, folder, answer) -> list:
    """Git's answer for ``folder`` stood in by ``answer(real)``, ``real`` the asking itself; each asking of ``folder``
    recorded by whether it ran on the window's thread. Returns that record."""
    import threading
    from core.artifacts import provenance
    from core.gui.panels.inference.step_page import UNCOMMITTED
    UNCOMMITTED.wait()
    asked, real = [], provenance.uncommitted_under

    def stood_in(where):
        if Path(where) != folder:
            return real(where)
        asked.append(threading.current_thread() is threading.main_thread())
        return answer(lambda: real(where))

    monkeypatch.setattr(provenance, "uncommitted_under", stood_in)
    return asked


def test_a_failed_asking_of_git_is_not_held_and_the_next_reading_asks_again(tmp_path, monkeypatch):
    """When git cannot answer inside a repository (its time ran out, or it could not start), which files are not
    committed is not known: nothing is said of them and nothing is held, so the next reading asks again, off the
    window's thread, and says what git answers then."""
    from core import config
    from tests._fixtures import qt_app, training_of_the_typed_model
    from tests._runs import turn_until
    app = qt_app()
    folder, _git = _a_repository(tmp_path)
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, cfg, prior):
        experiments = config.experiments_folder(screen.session.draft.model)
        monkeypatch.setattr(config, "experiments_folder", lambda model: experiments)
        monkeypatch.setattr(config, "model_folder", lambda model: folder)
        asked = _git_stood_in(monkeypatch, folder, lambda real: None if len(asked) == 1 else real())
        page.names.name.setText("dev_avg")
        page.read_facts()
        turn_until(app, lambda: asked and page._uncommitted_of is None, 10.0)
        assert asked == [False] and not _not_committed(page), (asked, _page_said(page))
        page.read_facts()
        turn_until(app, lambda: _not_committed(page), 10.0)
        assert asked == [False, False] and "development.json" in _not_committed(page)[0], (asked, _page_said(page))
