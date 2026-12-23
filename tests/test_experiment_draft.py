"""An experiment as its form holds it (core/Helpers/experiment_draft.py): proposed, opened from its file, read, judged
and saved, with no window.

WHAT THESE LOCK DOWN
    * The hair bundle's own experiments, of one variable and of two, typed in from nothing are the experiments of their
      files, and each of the nine opened and read again is what its file holds.
    * The ranges are proposed from the usual set, follow it while they are PRISM's own, and stay once typed. No length
      is proposed under what a training can read, and no frequency that the frames cannot show; either typed is an error
      under its own row, and so is a usual set the ranges leave out.
    * The three sets shown are the training's own draws at a seed.
    * Drives of two units are refused in one sentence by the form, by an import and by step 1.
    * An experiment a training holds, one named for a set PRISM checks trainings on, and one of another kind of drive
      stay as they are; the first two can be copied.
    * A save writes one file, and never over one a person wrote or one that changed since it was opened.

Each test saves in a folder of models and a store of records of its own; the real experiments are copied there, never
written.
"""
import json
import math
import shutil
from dataclasses import replace

import pytest
import torch

from core import config, drives, experiments, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.artifacts import used as records
from core.experiments import Box, Fixed, Recording
from core.Helpers import experiment_draft, model_import
from core.Helpers.experiment_draft import (copy_trouble, new_experiment, open_experiment, proposed_ranges, read_experiment_draft,
                                           save_experiment_draft, sets_it_might_draw)
from core.refusals import FIELDS, Refusal
from core.SBI import check_sets, design_draws, frame_steps, set_encoder, set_models
from tests._fixtures import build_set_fit_record, given_in, set_posterior_record, two_drives_model, typed_cfg

HAIR = "HAIRBUNDLEGATINGSPRING3D"
#: The hair bundle's folder, among the inputs every suite reads: read and copied, never written.
REAL = config.model_folder(HAIR)


@pytest.fixture
def models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that holds a copy of the owner's model, registered, with a
    store of records of its own; the models a test registers are taken out again as it ends."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    shutil.copytree(REAL, config.model_folder(HAIR))
    before = set(registry.user_model_names())
    registry.load_user_models()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        yield config.MODELS_PATH
    for name in set(registry.user_model_names()) - before:
        registry.unregister(name)


def _file(name, model=HAIR):
    return config.experiments_folder(model) / f"{name}.json"


def _held(name, model=HAIR):
    return experiments.read_experiment(_file(name, model))


def _said(reading, kind=None) -> str:
    """What a reading's lines say, those of ``kind`` alone when it is given, one a line."""
    return "\n".join(line.sentence for line in reading.lines if kind in (None, line.kind))


def _errors(draft) -> list:
    """The errors of ``draft``, each as (its part, its row, its sentence)."""
    return [(line.part, line.row, line.sentence) for line in read_experiment_draft(draft).lines if line.kind == "err"]


def _sound(draft):
    """``draft`` read, held to have no error."""
    reading = read_experiment_draft(draft)
    assert not _said(reading, "err"), _said(reading, "err")
    assert reading.experiment is not None
    return reading


def _drive(freq=31.64, amp=2e-12, entry="F", count=2, length=10.0) -> dict:
    return {"name": "", "entry": entry, "freq": freq, "amp": amp, "count": count, "length": length}


def _type(draft, **ranges) -> None:
    """Type each of ``ranges`` in ``draft``, as the page notes it."""
    for key, ends in ranges.items():
        draft.ranges[key] = list(ends)
        draft.typed.add(key)


def _typed(name="typedone", model=HAIR, *, frequency=(2.26, 226.0)):
    """The hair bundle's usual set typed in: two spontaneous recordings and two at its tone, of 10 s each."""
    draft = new_experiment(model)
    draft.name = name
    draft.spontaneous = {"count": 2, "length": 10.0}
    draft.drives = [_drive()]
    if frequency:
        _type(draft, freq=frequency)
    return draft


def test_development_typed_in_equals_its_file(models):
    """The hair bundle's experiment typed in from nothing, its range of frequencies the one number that is not PRISM's
    proposal, is the experiment of its file but for its description; and so is the one of two variables, the second with
    a noise and no scale."""
    made = _sound(_typed("development-new")).experiment
    assert made == replace(_held("development"), name="development-new", about="")
    draft = _typed("development-two-new")
    draft.variables.append({**experiment_draft.first_variable("p"), "scale": None, "noise": 0.05, "keep": 0.5})
    made = _sound(draft).experiment
    assert made == replace(_held("development-two"), name="development-two-new", about="")
    assert save_experiment_draft(draft) == "development-two-new" and _held("development-two-new") == made


def test_each_of_the_owners_experiments_opens_as_its_file_holds_it(models):
    """Every experiment of the hair bundle, opened and read with nothing typed, holds what its file holds, says that a
    save writes nothing, and writes nothing."""
    before = {path.name: path.read_bytes() for path in config.experiments_folder(HAIR).iterdir() if path.is_file()}
    assert len(before) == 9
    for name in experiment_draft.experiments_of(HAIR):
        draft = open_experiment(HAIR, name)
        assert not draft.not_held, (name, draft.not_held)
        reading = _sound(draft)
        assert reading.experiment == _held(name), name
        assert not experiment_draft.has_changed(draft)
        if not reading.stays:
            assert "a save writes no file" in _said(reading), name
        assert save_experiment_draft(draft) == name
    assert before == {path.name: path.read_bytes() for path in config.experiments_folder(HAIR).iterdir()
                      if path.is_file()}


def test_the_ranges_proposed_from_the_usual_set(models):
    """Two spontaneous recordings and two at 31.64 Hz and 2 pN, of 10 s, give the hair bundle's own ranges and a tenth
    to ten times the frequency. With no drive in the usual set there is no range of a drive, and everything drawn is
    spontaneous. A usual set of more than the proposal holds raises it."""
    draft = _typed(frequency=None)
    proposed = proposed_ranges(draft)
    assert {key: tuple(proposed[key]) for key in ("spontaneous", "conditions", "repeats", "recordings", "length", "freq",
                                                  "amp")} == {
        "spontaneous": (0, 8), "conditions": (0, 12), "repeats": (1, 6), "recordings": (1, 32), "length": (1.0, 10.0),
        "freq": (3.164, 316.4), "amp": (1e-13, 6e-12)}
    assert proposed["components"] == (1, 2) and proposed["phase"] == (0.0, 2 * math.pi)
    assert proposed["offset"] == (0.0, 0.0) and proposed["entries"] == ("F",)
    assert _sound(draft).filled.ranges == {key: list(ends) for key, ends in proposed.items()}
    quiet = new_experiment(HAIR)
    quiet.name = "quiet"
    assert set(proposed_ranges(quiet)) == {"spontaneous", "recordings", "length"}
    family = _sound(quiet).experiment.family
    assert family.conditions == (0, 0) and not family.kinds and not family.entry_points and not family.boxes
    assert all(one.condition is None for drawn in sets_it_might_draw(_sound(quiet).experiment, 3) for one in
               drawn.recordings)
    quiet.spontaneous["count"] = 40
    assert proposed_ranges(quiet)["recordings"] == (1, 40) and proposed_ranges(quiet)["spontaneous"] == (0, 40)
    _sound(quiet)
    draft.drives = [_drive(freq=10.0 * (at + 1), count=1 if at else 9, length=20.0) for at in range(14)]
    proposed = proposed_ranges(draft)
    assert proposed["conditions"] == (0, 14) and proposed["repeats"] == (1, 9) and proposed["recordings"] == (1, 32)
    assert proposed["length"] == (2.0, 20.0) and proposed["freq"] == (1.0, 495.0)
    _sound(draft)
    draft.spontaneous["length"] = 0.6                                # each recording of the usual set is held
    assert proposed_ranges(draft)["length"] == (0.6, 20.0)
    _sound(draft)


def test_a_range_typed_stays_and_one_proposed_follows(models):
    """Every range is PRISM's until a person types one of its ends: it follows the usual set, and the one typed does
    not. An experiment that was saved with PRISM's ranges is opened with them still PRISM's, and with a person's still
    theirs. A reading changes nothing of the draft it is handed."""
    draft = _typed(frequency=None)
    _type(draft, length=(2.0, 40.0))
    draft.drives[0].update(freq=100.0, amp=4e-12)
    draft.spontaneous["length"] = 30.0
    held = _sound(draft).filled.ranges
    assert held["length"] == [2.0, 40.0] and held["freq"] == [10.0, 495.0] and held["amp"] == [2e-13, 1.2e-11]
    assert "freq" not in draft.ranges and draft.typed == {"length"}
    save_experiment_draft(draft)
    again = open_experiment(HAIR, "typedone")
    assert again.typed == {"length"}
    again.drives[0]["freq"] = 20.0
    held = _sound(again).filled.ranges
    assert held["freq"] == [2.0, 200.0] and held["length"] == [2.0, 40.0]
    # the last drive gone, everything is spontaneous; and with a drive again a range typed is there again
    _type(again, amp=(1e-13, 9e-12))
    drive = again.drives.pop()
    assert _sound(again).experiment.family.conditions == (0, 0)
    again.drives.append(drive)
    assert _sound(again).filled.ranges["amp"] == [1e-13, 9e-12]


def test_lengths_and_frequencies_a_training_can_read(models):
    """At 10 ms a frame the shortest recording proposed is the 5.13 s a training reads, and no frequency proposed is one
    those frames cannot show, 50 Hz or more. Typed, either is an error under its own row, in the usual set and in the
    ranges, with what to type."""
    assert experiment_draft.SHORTEST_FRAMES == set_encoder.FEWEST_LEARNED_FRAMES
    draft = _typed(frequency=None)
    draft.interval = 0.01
    proposed = proposed_ranges(draft)
    assert proposed["length"] == (5.13, 10.0)
    assert proposed["freq"][0] == 3.164 and 31.64 < proposed["freq"][1] < 50.0
    experiment = _sound(draft).experiment
    assert design_draws.length_grid(experiment.family.length, 0.01)[0] == 513
    _type(draft, length=(5.12, 10.0), freq=(3.0, 50.0))
    draft.drives[0].update(freq=49.0)
    assert [(part, row) for part, row, _said in _errors(draft)] == [("length", None), ("freq", None)]
    assert "5.13 s" in _errors(draft)[0][2] and "under 50 Hz" in _errors(draft)[1][2]
    draft.typed.clear()
    draft.drives[0].update(freq=60.0, length=5.0)
    found = _errors(draft)
    assert {("freq", 0), ("length", 0)} <= {(part, row) for part, row, _said in found}
    assert "under 50 Hz" in _said_of(found, "freq", 0) and "5.13 s" in _said_of(found, "length", 0)


def _said_of(found, part, row) -> str:
    return next(said for one, at, said in found if (one, at) == (part, row))


def test_frames_that_are_no_short_decimal(models):
    """At 2,400 frames a second, typed as 0.416667 ms, a recording typed as 10 s is the whole number of frames nearest
    it, and the ranges hold it though 10 was typed there too: the file reads, and a recordings table at the interval
    typed again records at the experiment's own."""
    draft = _typed()
    draft.interval = 0.416667 / 1000
    _type(draft, length=(1, 10))
    made = _sound(draft).experiment
    assert {round(one.length / made.frame_interval) for one in made.recordings} == {24000}
    assert made.recordings[0].length == pytest.approx(10.0, abs=1e-4) and made.family.length.hi == made.recordings[0].length
    save_experiment_draft(draft)
    assert _held("typedone") == made
    assert experiments.same_interval(1 / 2400, made.frame_interval)
    assert check_sets.made("bench", made).recordings == made.recordings
    assert not experiment_draft.has_changed(open_experiment(HAIR, "typedone"))


def test_a_usual_set_the_ranges_leave_out_is_said_under_the_range(models):
    """Each range that leaves something of the usual set out is an error of its own row, naming what lies outside; a
    range that goes down, one with an end blank and one no training could draw are too. While the ranges themselves can
    be drawn from, the sets beside them are shown."""
    draft = _typed()
    _type(draft, spontaneous=(3, 8), conditions=(2, 12), repeats=(3, 6), recordings=(1, 3), length=(1, 9), freq=(40, 200),
          amp=(3e-12, 6e-12), phase=(1.0, 2.0), offset=(1e-13, 2e-13), entries=())
    left_out = ["spontaneous", "conditions", "repeats", "recordings", "length", "freq", "amp", "entries", "phase", "offset"]
    assert [part for part, _row, _said in _errors(draft)] == left_out
    assert not read_experiment_draft(draft).drawn                                    # nothing is drawn from no drive
    _type(draft, entries=("F",))
    found = _errors(draft)
    left_out.remove("entries")
    assert [(part, row) for part, row, _said in found] == [(part, None) for part in left_out]
    assert "2 spontaneous recordings" in found[0][2] and "31.64 Hz" in _said_of(found, "freq", None)
    assert "10 s" in _said_of(found, "length", None) and "4 recordings" in _said_of(found, "recordings", None)
    _type(draft, recordings=(1, 32))
    reading = read_experiment_draft(draft)
    assert reading.experiment is None and len(reading.drawn) == 3 and [name for name, _set in reading.checked] == list(check_sets.NAMES)
    for ends, part in (((5, 2), "spontaneous"), ((None, 8), "spontaneous"), ((0, 0), "recordings"), ((0, 3), "repeats"),
                       ((9.0, 2.0), "length"), ((0.0, 90.0), "freq"), ((1, 100_000), "recordings")):
        wrong = _typed()
        _type(wrong, **{part: ends})
        assert (part, None) in [(one, row) for one, row, _said in _errors(wrong)], (part, ends)
        assert not read_experiment_draft(wrong).drawn


def test_a_usual_set_half_typed_is_said_in_its_own_row(models):
    """What is blank or cannot be is an error of the row it stands in, and never a crash: a count, a length, a drive
    just added, a variable of no name, of one name twice, of what the model has not, and one shown in nothing yet."""
    draft = _typed()
    draft.spontaneous = {"count": None, "length": 10.0}
    draft.drives.append(_drive(freq=None, amp=None))
    draft.drives.append(_drive(freq=-1.0, amp=0.0, count=0, length=None))
    draft.interval = None
    found = _errors(draft)
    assert [(part, row) for part, row, _said in found] == [
        ("interval", None), ("count", "spontaneous"), ("freq", 1), ("amp", 1), ("freq", 2), ("amp", 2), ("count", 2),
        ("length", 2)]
    draft = _typed()
    draft.spontaneous, draft.drives = {"count": 0, "length": None}, []
    assert [(part, row) for part, row, _said in _errors(draft)] == [("usual", None)]
    draft = _typed()
    draft.variables = [experiment_draft.first_variable("x"), {**experiment_draft.first_variable("x"), "expr": "q"},
                       {**experiment_draft.first_variable("p"), "scale": "", "noise": -1.0, "keep": 1.5},
                       {**experiment_draft.first_variable(""), "expr": ""}]
    found = _errors(draft)
    assert [(part, row) for part, row, _said in found] == [
        ("variable", 1), ("expr", 1), ("scale", 2), ("noise", 2), ("variable", 3), ("expr", 3), ("keep", 2)]
    assert "q" in _said_of(found, "expr", 1) and HAIR in _said_of(found, "expr", 1)
    draft = _typed()
    draft.variables[0]["keep"] = 0.5
    assert [(part, row) for part, row, _said in _errors(draft)] == [("keep", 0)]
    draft.variables = []
    assert [(part, row) for part, row, _said in _errors(draft)] == [("variables", None)]
    for line in read_experiment_draft(draft).lines:
        assert line.field in (None, *FIELDS)


def test_a_count_over_the_most_is_refused_and_never_built(models, monkeypatch):
    """A count past what a set may have is an error of its own row wherever it is typed, and no recording of such a set is
    ever made, neither to show the sets beside the ranges nor by a save, whichever ranges a person typed: among them the
    ones that would keep PRISM's own proposals from stopping it. At the most itself the sets are shown."""
    made = []

    def counted_recording(*args):
        made.append(1)
        assert len(made) <= 3 * experiment_draft.MOST, "a recording is made for each of a count that is refused"
        return Recording(*args)

    monkeypatch.setattr(experiment_draft, "Recording", counted_recording)
    most, huge = experiment_draft.MOST, 10 ** 9
    every = {"spontaneous": (0, most), "conditions": (0, 12), "repeats": (1, most), "recordings": (1, most)}
    for typed in ((), ("spontaneous", "recordings"), ("repeats", "recordings"), tuple(every)):
        def begun(**usual):
            draft = _typed()
            _type(draft, **{key: every[key] for key in typed})
            draft.spontaneous["count"] = usual.get("alone", 2)
            draft.drives[0]["count"] = usual.get("driven", 2)
            return draft
        cases = [(begun(alone=huge), ("count", "spontaneous")), (begun(driven=huge), ("count", 0)),
                 (begun(alone=huge, driven=huge), ("count", "spontaneous"))]
        for key in every:
            for ends in ((0, huge), (huge, huge), (huge, 1)):
                ranged = begun()
                _type(ranged, **{key: ends})
                cases.append((ranged, (key, None)))
        for draft, where in cases:
            made.clear()
            reading = read_experiment_draft(draft)
            assert where in [(line.part, line.row) for line in reading.lines if line.kind == "err"], (typed, where)
            assert reading.experiment is None and not reading.drawn and not reading.checked, (typed, where)
            with pytest.raises(Refusal):
                save_experiment_draft(draft)
            assert not made, (typed, where)
        assert not _file("typedone").exists()
    draft = _typed()
    _type(draft, **every)
    draft.spontaneous["count"], draft.drives[0]["count"] = most - 2, 2
    assert len(_sound(draft).drawn) == 3
    # and so is a set whose counts pass it together, where each alone does not
    for typed in ((), tuple(every)):
        draft = _typed()
        _type(draft, **{key: every[key] for key in typed})
        draft.spontaneous["count"], draft.drives[0]["count"] = most, 1
        made.clear()
        reading = read_experiment_draft(draft)
        assert ("usual", None, "A set has 1,000 recordings at the most, and your usual set has 1,001.") in _errors(draft)
        assert reading.experiment is None and not reading.drawn and not reading.checked
        with pytest.raises(Refusal, match="1,000 recordings at the most"):
            save_experiment_draft(draft)
        assert not made


def test_the_sets_drawn_are_the_trainings_own(models):
    """The three sets shown are the first three designs the training's own code draws from the ranges at the seed: the
    same recordings of the same lengths under the same drives, of the same variables. Another seed draws others."""
    experiment = _held("development-two")
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    for seed in (0, 5):
        designs = design_draws.draw_designs(experiment.family, 3, torch.Generator().manual_seed(seed), grid)
        shown = sets_it_might_draw(experiment, seed)
        assert len(shown) == 3
        for row, one in enumerate(shown):
            slots = [slot for slot in range(designs.present.shape[1]) if bool(designs.present[row, slot])]
            assert [round(held.length / 0.001) for held in one.recordings] == designs.frames[row, slots].tolist()
            by_name = {condition.name: condition.components for condition in one.conditions}
            for held, slot in zip(one.recordings, slots):
                theirs = designs.components(row, slot)
                mine = by_name[held.condition] if held.condition else ()
                assert [(part.kind, part.entry_point, part.settings) for part in mine] == [
                    (part.kind, part.entry, part.settings) for part in theirs]
            assert [channel.name for channel in one.channels] == [
                name for name, kept in zip(designs.variables, designs.kept[row].tolist()) if kept]
    assert sets_it_might_draw(experiment, 0) != sets_it_might_draw(experiment, 5)
    draft = open_experiment(HAIR, "development-two")
    draft.seed = 5
    assert read_experiment_draft(draft).drawn == sets_it_might_draw(experiment, 5)


def test_a_set_in_words(models):
    """Each set in the words a person would use: how many spontaneous recordings, what drives the others, how long they
    are, and what is recorded where a set may leave a variable out; and the three sets a training is checked on."""
    tone = experiments.Condition("tone", (experiments.ComponentSpec("sin", "F", {
        "amp": 8.13e-13, "freq": 41.2, "phase": 0.0, "offset": 0.0}),))
    two = experiments.Condition("two", (*tone.components, experiments.ComponentSpec("sin", "F", {
        "amp": 1e-12, "freq": 118.4, "phase": 0.0, "offset": 0.0})))
    own = _held("development")

    def words(conditions, *recordings, experiment=own):
        made = replace(experiment, conditions=conditions, recordings=tuple(Recording(*one) for one in recordings))
        return experiment_draft.drawn_words(made, "N", variables=len(experiment.channels))

    assert words((tone,), (None, 4.0), (None, 4.0), ("tone", 5.0)) == (
        "2 spontaneous, then 1 at 41 Hz, 8.1e-13 N. 4.3 s each on average.")
    assert words((two,), ("two", 1.7)) == "1 driven at 41 and 118 Hz together. 1.7 s."
    assert words((), (None, 2.0), (None, 2.0)) == "2 spontaneous. 2 s each."
    assert words((tone, two), (None, 2.0), ("tone", 3.0), ("two", 4.0), ("two", 3.0)) == (
        "1 spontaneous, then 2 drives of 1 to 2 recordings each, 4 in all. 3 s each on average.")
    both = _held("development-two")
    assert words((), (None, 2.0), experiment=both) == "1 spontaneous. 2 s. Records x and p."
    alone = replace(both, channels=both.channels[:1])
    assert experiment_draft.drawn_words(replace(alone, conditions=(), recordings=(Recording(None, 2.0),)), "N",
                                        variables=2) == "1 spontaneous. 2 s. Records x alone."
    checked = [experiment_draft.checked_words(name, check_sets.made(name, own)) for name in check_sets.NAMES]
    assert checked == [("Two spontaneous recordings", "2 of 10 s"), ("Your usual set", "2 spontaneous, 2 at 31.64 Hz"),
                       ("The largest set", "32 recordings, 12 drives")]
    quiet = _sound(replace(new_experiment(HAIR), name="quiet")).experiment
    checked = [experiment_draft.checked_words(name, check_sets.made(name, quiet)) for name in check_sets.NAMES]
    assert checked == [("Two spontaneous recordings", "2 of 10 s"), ("Your usual set", "2 of 10 s"),
                       ("The largest set", "8 of 10 s")]
    driven = replace(own, family=replace(own.family, spontaneous=(0, 0)), recordings=own.recordings[2:])
    name, words = experiment_draft.checked_words("spontaneous-pair", check_sets.made("spontaneous-pair", driven))
    assert name == "Two spontaneous recordings" and words == "the nearest to them: 2 at 31.64 Hz", words


def test_drives_of_two_units_are_refused_and_named(models):
    """Every drive's amplitude is drawn from one range, so drives of two units cannot stand in one experiment: the
    sentence names each with its unit, and stands with the drive that is the other's. Two drives of one unit, however it
    is written, can; one drive of the two alone can too."""
    for second, said in (("pN", "pN"), (None, "m/s")):
        model = two_drives_model(second, f"MIXED{said[0].upper()}")
        compiled = registry.get(model).compiled
        sentence = drives.one_unit(compiled, ("F", "G"))
        assert "F in N" in sentence and f"G in {said}" in sentence
        draft = _typed(model=model, frequency=None)
        assert not drives.one_unit(compiled, ("F", "F")) and _sound(draft)
        draft.drives.append(_drive(entry="G", amp=1e-3))
        assert _errors(draft) == [("entry", 1, sentence)]
        draft.drives.pop()
        _type(draft, entries=("F", "G"))
        assert _errors(draft) == [("entries", None, sentence)]
    model = two_drives_model("newton")
    draft = _typed(model=model, frequency=None)
    draft.drives.append(_drive(entry="G", freq=5.0))
    made = _sound(draft).experiment
    assert made.family.entry_points == ("F", "G") and [one.name for one in made.conditions] == ["tone", "tone_2"]
    assert not drives.one_unit(registry.get(model).compiled, ("F", "G"))
    draft.drives[1]["entry"] = ""
    assert [(part, row) for part, row, _said in _errors(draft)] == [("entry", 1)]


def test_the_three_names_are_refused(models):
    """PRISM keeps the names of the three sets it checks a training on: none is a name an experiment typed here can
    have, in capitals or not. Nor is a name that is no file's, one with a space, or one that is taken."""
    for name in (*check_sets.NAMES, "Bench", " largest "):
        (part, row, said), = _errors(_typed(name))
        assert (part, row) == ("name", None) and name.strip() in said and "checks" in said, name
    for name in ("", "  ", "a b", "../x", "x/y", "CON", "nul.old", "-x", "x.", "y" * 200, "Development"):
        assert [(part, row) for part, row, _said in _errors(_typed(name))] == [("name", None)], name
    for draft, field in ((_typed("bench"), "experiment_name"), (_typed(""), "experiment_name")):
        with pytest.raises(Refusal) as refused:
            save_experiment_draft(draft)
        assert refused.value.field == field


def test_an_experiment_named_for_a_check_set_is_saved_as_a_copy_alone(models):
    """The owner's ``bench`` opens and stays as it is, saying why; under another name what it holds is an experiment
    like any other."""
    draft = open_experiment(HAIR, "bench")
    reading = read_experiment_draft(draft)
    assert "bench" in reading.stays and reading.can_copy
    before = _file("bench").read_bytes()
    draft.spontaneous["count"] = 3
    with pytest.raises(Refusal):
        save_experiment_draft(draft)
    assert not copy_trouble(draft, "mine")
    for name, why in (("bench", "checks"), ("Bench", "checks"), ("development", "already"), ("a b", "space"), ("", "no name")):
        assert why in copy_trouble(draft, name), name
    draft.name = "mine"
    assert not _sound(draft).stays
    assert save_experiment_draft(draft) == "mine"
    assert _file("bench").read_bytes() == before
    assert sum(one.condition is None for one in _held("mine").recordings) == 3


def _trained(name="first_try", **over) -> str:
    """A posterior trained for the hair bundle's ``development`` in the test's own store; its id."""
    return set_posterior_record(default_store(), typed_cfg(), prior="20261201T000000", name=name, **over).id


def test_used_reads_the_experiments_text(models):
    """An experiment is used while a posterior holds the same one: renamed on disk it is still used, and edited it is
    not, under either name; nor is another model's. A kept training, which holds the ranges it trains over and no more,
    uses an experiment of those ranges. A used one stays as it is, naming the training, and a copy of it is a person's
    own."""
    own = _held("development")
    assert records.records_of_experiment(HAIR, own) == []
    ref = _trained()
    found = records.records_of_experiment(HAIR, own)
    assert [(use.kind, use.id, use.label) for use in found] == [("posterior", ref, "first_try")]
    assert records.records_of_experiment("OTHER", own) == []
    _file("development").rename(_file("renamed"))
    draft = open_experiment(HAIR, "renamed")
    reading = read_experiment_draft(draft)
    assert "first_try" in reading.stays and reading.can_copy
    assert not [line for line in reading.lines if line.kind == "err" or line.of_save]
    draft.spontaneous["count"] = 3
    before = _file("renamed").read_bytes()
    with pytest.raises(Refusal, match="first_try"):
        save_experiment_draft(draft)
    assert _file("renamed").read_bytes() == before
    draft.name = "copied"
    assert not _sound(draft).stays and "renamed stays as it is" in _said(_sound(draft), "ok")
    assert save_experiment_draft(draft) == "copied"
    assert not open_experiment(HAIR, "copied").used
    edited = replace(own, channels=(replace(own.channels[0], noise=0.5),))
    _file("renamed").write_text(experiments.experiment_text(edited), encoding="utf-8")
    assert not open_experiment(HAIR, "renamed").used
    fit = build_set_fit_record(default_store(), posterior_name="night run", experiment=edited)
    assert [(use.kind, use.id, use.by_ranges) for use in open_experiment(HAIR, "renamed").used] == [("fit", fit, True)]
    # a training that ended while the page was open is found by the save itself
    late = open_experiment(HAIR, "copied")
    late.drives[0]["count"] = 4
    build_set_fit_record(default_store(), posterior_name="late", experiment=_held("copied"))
    with pytest.raises(Refusal, match="late"):
        save_experiment_draft(late)


def _averaged(members, experiment, name="the_average") -> str:
    """The average of the posteriors ``members`` in the test's own store, its record holding what a training reads of
    ``experiment``, as the set path writes one, and its folder no copy of it; its id."""
    held = json.loads(experiments.experiment_text(experiment))
    return set_posterior_record(
        default_store(), typed_cfg(), prior="20261201T000000", name=name, payload=False,
        parents={f"member_{at}": ref for at, ref in enumerate(members, start=1)},
        over={("training",): {"averaged": {"members": [{"id": ref} for ref in members]}},
              ("conditioning",): {"prior": {"id": "20261201T000000", "model": HAIR}, "sets": [{"name": "generic"}],
                                  "learned": True, "experiment": {"name": "development", **{
                                      key: held[key] for key in ("frame_interval", "channels", "family")}}}}).id


def test_a_unit_changed_since_the_number_was_typed_stops_the_save(models):
    """An amplitude is typed in its drive's unit and a noise in its scale's: where the model's files give either in another
    unit by the save, the number would mean another one, so nothing is saved, and the refusal says which drive and which
    scale, from which unit to which. With the model as it is now, the draft is saved as it stands. The unit of what the
    experiment does not use stops nothing, nor does a save that would write nothing."""
    model = two_drives_model("N")
    draft = _typed("one", model)
    draft.variables[0]["noise"] = 0.25
    given_in(model, G="pN", f_scale="nN")                                             # neither is this experiment's
    assert save_experiment_draft(replace(draft, name="other")) == "other"
    given_in(model, F="pN")
    for scales, said in (({}, "F from N to pN."), ({"x_scale": "um"}, "F from N to pN and x_scale from nm to um.")):
        given_in(model, **scales)
        with pytest.raises(Refusal) as refused:
            save_experiment_draft(draft)
        assert refused.value.field == "experiment"
        assert refused.value.message.startswith(f"The units of {model} have changed since this was typed: {said} Nothing "), \
            refused.value.message
        assert not _file("one", model).exists()
    draft.of = experiment_draft.of_model(model)
    assert save_experiment_draft(draft) == "one"
    made = _held("one", model)
    assert made.conditions[0].components[0].settings["amp"] == 2e-12 and made.channels[0].noise == 0.25

    draft = open_experiment(model, "one")
    given_in(model, F="nN")
    before = _file("one", model).read_bytes()
    assert save_experiment_draft(draft) == "one" and _file("one", model).read_bytes() == before
    draft.drives.clear()                                                              # typed, and of no drive any more
    draft.typed.clear()
    assert save_experiment_draft(draft) == "one" and not _held("one", model).conditions


def test_a_copy_that_differs_in_nothing_is_not_saved(models):
    """What a training was made for is told by its text, so a copy that holds the same would stay as it is once it is saved:
    it is refused before it, of no row, and nothing is written; anything of its text changed, it is saved and stays open. Its
    name typed through the original's is an error of the name, and it is a copy still."""
    _trained()
    draft = open_experiment(HAIR, "development")
    draft.name, draft.copied = "mine", True
    (part, row, said), = _errors(draft)
    assert (part, row) == (None, None) and said.startswith("Nothing in this copy differs from development yet"), said
    reading = read_experiment_draft(draft)
    assert len(reading.drawn) == 3 and not reading.stays and "A save writes" not in _said(reading)
    with pytest.raises(Refusal, match="Nothing in this copy") as refused:
        save_experiment_draft(draft)
    assert refused.value.field == "experiment" and not _file("mine").exists()
    for name in ("development", "DEVELOPMENT", " development "):
        draft.name = name
        reading = read_experiment_draft(draft)
        assert not reading.stays and [part for part, _row, _said in _errors(draft)] == ["name", None], name
        assert "already" in _errors(draft)[0][2], name
        with pytest.raises(Refusal):
            save_experiment_draft(draft)
    draft.name, draft.about = "mine", "the second cell"
    _sound(draft)
    assert save_experiment_draft(draft) == "mine"
    assert not open_experiment(HAIR, "mine").used
    # nothing was made for this one, so two files of one text are no trouble
    draft = open_experiment(HAIR, "bench")
    draft.name, draft.copied = "like_bench", True
    assert save_experiment_draft(draft) == "like_bench"


def test_an_average_is_asked_through_its_trainings(models):
    """An average holds no copy of its experiment, and its trainings each hold one: it is a use of that very experiment,
    and none of another of the same ranges, so a copy with another usual set can be changed once it is saved."""
    own = _held("development")
    members = [_trained("seed_1"), _trained("seed_2")]
    average = _averaged(members, own)
    found = records.records_of_experiment(HAIR, own)
    assert {use.id for use in found} == {average, *members} and not any(use.by_ranges for use in found)
    assert {use.id: use.average for use in found}[average]
    draft = open_experiment(HAIR, "development")
    assert "the_average" in read_experiment_draft(draft).stays and "ranges" not in read_experiment_draft(draft).stays
    draft.name, draft.spontaneous["count"] = "four", 4
    assert save_experiment_draft(draft) == "four"
    again = open_experiment(HAIR, "four")
    assert _held("four").family == own.family and not again.used and not read_experiment_draft(again).stays
    # one training that can be read answers for them all, since an average's are trainings of one experiment
    (default_store().path("posterior", members[0]) / records.EXPERIMENT_FILE).unlink()
    assert {use.id for use in records.records_of_experiment(HAIR, own)} == {average, members[1]}
    assert not records.records_of_experiment(HAIR, _held("four"))


def test_a_match_by_the_ranges_alone_says_so(models):
    """A kept training's record holds the ranges and no text, and so does an average none of whose trainings can be read:
    an experiment of those ranges stays as it is, and the sentence says that it is the ranges that are the same, never
    that this experiment was used. Where a record of its very text stands beside them, that one is named."""
    own = _held("development")
    late = build_set_fit_record(default_store(), posterior_name="late", experiment=own)
    found, = records.records_of_experiment(HAIR, own)
    assert (found.kind, found.id, found.by_ranges) == ("fit", late, True)
    reading = read_experiment_draft(open_experiment(HAIR, "development"))
    assert reading.can_copy and reading.stays == (
        "The ranges are those of the kept training 'late'. Its record does not say which experiment they came from, so this "
        "one stays as it is.")
    member = _trained()
    average = _averaged([member], own)
    (default_store().path("posterior", member) / records.EXPERIMENT_FILE).write_bytes(b"\xff\xfe")
    found = records.records_of_experiment(HAIR, own)
    assert {use.id: use.by_ranges for use in found} == {late: True, average: True}, "a training of its own is told by its copy"
    said = read_experiment_draft(open_experiment(HAIR, "development")).stays
    assert said == ("The ranges are those of the average 'the_average' and one other record. None of those records says which "
                    "experiment they came from, so this one stays as it is.")
    assert not records.records_of_experiment(HAIR, replace(own, family=replace(own.family, spontaneous=(0, 9))))
    _trained("second_try")
    said = read_experiment_draft(open_experiment(HAIR, "development")).stays
    assert said == "Used by the training 'second_try', so it stays as it is."


def test_a_copy_of_a_kept_trainings_ranges_says_that_it_will_stay_as_it_is(models):
    """A copy of an experiment that a kept training holds, in which the usual set alone differs, is of that training's
    ranges too, and closes as soon as it is saved: that is said before the save, and stops nothing. Other ranges, or
    another noise, are nobody's, and nothing is said."""
    build_set_fit_record(default_store(), posterior_name="late", experiment=_held("development"))
    draft = open_experiment(HAIR, "development")
    draft.name, draft.spontaneous["count"] = "four", 4
    told = ("The ranges are those of the kept training 'late', so once saved this one stays as it is, until that training "
            "is finished or deleted.")
    assert told in _said(_sound(draft), "warn").split("\n")
    draft.variables[0]["noise"] = 0.25
    assert "kept training" not in _said(_sound(draft))
    draft.variables[0]["noise"] = _held("development").channels[0].noise
    _type(draft, spontaneous=(0, 9))
    assert "kept training" not in _said(_sound(draft))
    draft = open_experiment(HAIR, "development")
    draft.name, draft.spontaneous["count"] = "four", 4
    assert save_experiment_draft(draft) == "four"
    assert "late" in read_experiment_draft(open_experiment(HAIR, "four")).stays


def test_what_is_constant_is_said_in_the_words_of_the_drives_unit(models):
    """A drive given as a speed has no constant force: what is constant is a speed, and a part where drives of several
    units, or of one no word is known for, share the row."""
    said = experiment_draft.constant_words
    assert [said(unit) for unit in ("N", "pN", "m/s", "nm/ms", "m", "", "1/s")] == [
        "constant force", "constant force", "constant speed", "constant speed", "constant displacement", "constant part",
        "constant part"]
    draft = _typed(model=two_drives_model(None), frequency=None)
    draft.drives = [_drive(entry="G", amp=1e-3)]
    _type(draft, offset=(1e-3, 2e-3))
    (part, _row, sentence), = _errors(draft)
    assert part == "offset" and "drives with no constant speed" in sentence and "force" not in sentence
    _type(draft, offset=(1e-3, None))
    (_part, _row, sentence), = _errors(draft)
    assert sentence == "Type both ends of the range of constant speed."


def test_an_experiment_of_steps_opens_closed(models):
    """The page types sine drives alone: an experiment that holds another kind opens as it was saved and stays so,
    saying which kind, whether its usual set or its ranges hold it, and its sets are shown all the same. So does one
    that holds anything else the page has no field for."""
    own = _held("development")
    step = experiments.ComponentSpec("step", "F", {"amp": 2e-12, "onset": 0.5})
    boxes = {"sin": own.family.boxes["sin"], "step": {"amp": Box(1e-13, 6e-12, "log"), "onset": Box(0.1, 0.9, "linear")}}
    drawn = replace(own.family, kinds={"sin": 1.0, "step": 1.0}, boxes=boxes)
    of_steps = replace(own, name="steps", family=drawn, conditions=(experiments.Condition("push", (step,)),),
                       recordings=(Recording(None, 10.0), Recording("push", 10.0)))
    both = replace(own.conditions[0], components=(*own.conditions[0].components, replace(
        own.conditions[0].components[0], settings={**own.conditions[0].components[0].settings, "freq": 5.0})))
    cases = {
        "steps": (of_steps, "steps"), "ranges": (replace(own, family=drawn), "steps"),
        "lengths": (replace(own, recordings=(Recording(None, 5.0), *own.recordings[1:])), "lengths"),
        "together": (replace(own, conditions=(both,)), "at once"),
        "shifted": (replace(own, channels=(replace(own.channels[0], offset=3.0),)), "shifted"),
        "evenly": (replace(own, family=replace(own.family, length=Box(1.0, 10.0, "linear"))), "evenly"),
    }
    for name, (experiment, word) in cases.items():
        text = experiments.experiment_text(replace(experiment, name=name))
        _file(name).write_text(text, encoding="utf-8")
        draft = open_experiment(HAIR, name)
        reading = read_experiment_draft(draft)
        assert word in reading.stays and not reading.can_copy, (name, reading.stays)
        assert reading.experiment == replace(experiment, name=name) and len(reading.drawn) == 3
        assert not experiment_draft.has_changed(draft)
        for typed in (name, "other"):
            with pytest.raises(Refusal):
                save_experiment_draft(replace(draft, name=typed, spontaneous={"count": 5, "length": 10.0}))
        assert _file(name).read_text(encoding="utf-8") == text and not _file("other").exists()


def test_mixed_units_are_refused_by_the_form_an_import_and_step_1(models, tmp_path):
    """One experiment that drives F in newtons and G in metres per second, met in three places, is refused in one
    sentence: under its row in the form, as an import leaves its file out, and under the experiment in step 1. An
    experiment that drives one of the two alone is refused nowhere."""
    from core.gui.panels.inference.config_tab import ConfigPanel
    from tests._fixtures import build_part
    model = two_drives_model(None)
    save_experiment_draft(_typed("alone", model, frequency=None))
    alone = open_experiment(model, "alone")
    alone.drives.append(_drive(entry="G", amp=1e-3))
    alone.drives[0]["amp"] = 1e-3
    (_part, _row, sentence), = _errors(alone)
    held = _held("alone", model)
    mixed = replace(held, name="mixed", family=replace(held.family, entry_points=("F", "G")))
    _file("mixed", model).write_text(experiments.experiment_text(mixed), encoding="utf-8")
    assert _errors(open_experiment(model, "mixed")) == [("entries", None, sentence)]

    panel = build_part(ConfigPanel, screen=None)
    panel.model_combo.setCurrentText(model)
    panel.experiment_choice.setCurrentIndex(panel.experiment_choice.findData("mixed"))
    assert sentence in panel.problems()["experiment"][0]
    panel.experiment_choice.setCurrentIndex(panel.experiment_choice.findData("alone"))
    assert "experiment" not in panel.problems()

    away = tmp_path / "away"
    shutil.copytree(config.model_folder(model), away)
    registry.unregister(model)
    shutil.rmtree(config.model_folder(model))
    found = model_import.read_folder(away)
    assert dict(found.left_out) == {"experiments/mixed.json": sentence}


@pytest.mark.parametrize("changed, part, sentence", [
    ({"scale": "q_scale"}, "scale", "It shows x in q_scale, which {} does not have."),
    ({"expr": "x*1e50"}, "expr", "It records x*1e50, and a number in it is past what PRISM computes with, 3.4e38 at the most.")])
def test_what_a_model_cannot_show_or_compute_is_refused_in_one_sentence(models, tmp_path, changed, part, sentence):
    """A variable shown in a scale its model has not, or one that is worked out with a number no training computes with, is
    refused where an experiment is met, each time in one sentence: under its row in the form, under the experiment in step 1,
    in the builder's word on what no longer fits, and as an import leaves its file out. A scale of the model's drives fits."""
    from core.gui.panels.inference.config_tab import ConfigPanel
    from core.Helpers import model_draft
    from tests._fixtures import build_part
    model = two_drives_model("N")
    sentence = sentence.format(model)
    save_experiment_draft(_typed("sound", model, frequency=None))
    held = _held("sound", model)
    for name, more in (("faulty", changed), ("force", {"scale": "g_scale"}), ("plain", {"scale": None})):
        made = replace(held, name=name, channels=(replace(held.channels[0], **more),))
        _file(name, model).write_text(experiments.experiment_text(made), encoding="utf-8")
    assert _errors(open_experiment(model, "faulty")) == [(part, 0, sentence)]
    assert not _errors(open_experiment(model, "force")) and not _errors(open_experiment(model, "plain"))
    with pytest.raises(Refusal) as refused:
        save_experiment_draft(replace(open_experiment(model, "faulty"), about="typed"))
    assert refused.value.message == sentence

    panel = build_part(ConfigPanel, screen=None)
    panel.model_combo.setCurrentText(model)
    panel.experiment_choice.setCurrentIndex(panel.experiment_choice.findData("faulty"))
    assert sentence in panel.problems()["experiment"][0]
    said = [line.sentence for line in model_draft.read_draft(model_draft.open_draft(model)).lines if "no longer fits" in line.sentence]
    assert len(said) == 1 and said[0].startswith(f"The experiment faulty no longer fits. {sentence} "), said

    away = tmp_path / "away"
    shutil.copytree(config.model_folder(model), away)
    registry.unregister(model)
    shutil.rmtree(config.model_folder(model))
    assert dict(model_import.read_folder(away).left_out) == {"experiments/faulty.json": sentence}


def test_a_scale_that_a_bounds_file_alone_ranges_is_one_the_model_has(models, tmp_path, monkeypatch):
    """A variable may be shown in a scale of its own that the model file does not name and a bounds file gives a range: a
    training takes it, so nothing refuses it, step 1, the form, the builder and an import of the folder alike, and the form
    does not offer it for another variable. The bounds files are read once for all the experiments of a listing. With the
    range taken out of the file, or the file one that cannot be read, it is refused as any scale the model has not."""
    from core.gui.panels.inference.config_tab import ConfigPanel
    from core.Helpers import file_manager, model_draft
    from tests._fixtures import build_part
    model = two_drives_model("N")
    save_experiment_draft(_typed("sound", model, frequency=None))
    held = _held("sound", model)
    _file("sound", model).unlink()
    _file("default", model).unlink()
    for name in ("one", "two", "three"):
        made = replace(held, name=name, channels=(replace(held.channels[0], name="y", expr="y", scale="y_scale"),),
                       family=replace(held.family, keep={"y": 1.0}))
        _file(name, model).write_text(experiments.experiment_text(made), encoding="utf-8")
    bounds = config.bounds_folder(model)
    text = ("# Non-dimensional Parameters\nmu in (0.5, 2)\nd0 in (0.01, 1)\n\n# Dimensional Parameters\n"
            "x_scale in (1, 100)\n"
            "t_scale in (5, 20)\nf_scale in (0.5, 2)\ng_scale in (0.5, 2)\n{}\n# Forcing Parameters\n")
    mine, sentence = bounds / "mine.txt", f"It shows y in y_scale, which {model} does not have."
    away = tmp_path / "away"

    def said() -> dict:
        """What each of the places that meet the experiments says of them."""
        panel = build_part(ConfigPanel, screen=None)
        panel.model_combo.setCurrentText(model)
        shutil.rmtree(away, ignore_errors=True)
        shutil.copytree(config.model_folder(model), away)
        doc = json.loads((away / f"{model}.json").read_text(encoding="utf-8"))
        (away / f"{model}.json").unlink()
        (away / "AWAY.json").write_text(json.dumps({**doc, "name": "AWAY"}), encoding="utf-8")
        for file in (away / "experiments").glob("*.json"):
            file.write_text(file.read_text(encoding="utf-8").replace(model, "AWAY"), encoding="utf-8")
        builder = [line.sentence for line in model_draft.read_draft(model_draft.open_draft(model)).lines
                   if "The experiment" in line.sentence]
        out = dict(model_import.read_folder(away).left_out)
        return {"list": dict(set_models.typed_models())[model], "step 1": panel.problems().get("experiment", [""])[0],
                "form": [one[2] for one in _errors(open_experiment(model, "one"))], "builder": builder,
                "import": [why for path, why in out.items() if path.startswith("experiments/")]}

    mine.write_text(text.format("y_scale in (1, 50)\n"), encoding="utf-8")
    assert said() == {"list": "", "step 1": "", "form": [], "builder": [], "import": []}
    draft = open_experiment(model, "one")
    assert "y_scale" not in draft.of.scales, "the form offers a scale of a bounds file alone"

    read, kept = [], file_manager.parse_bounds_file
    monkeypatch.setattr(file_manager, "parse_bounds_file", lambda path, **how: (read.append(path), kept(path, **how))[1])
    mine.write_text(text.format(""), encoding="utf-8")
    assert dict(set_models.typed_models())[model] == f"No experiment of {model} can be used. one: {sentence}"
    assert len(read) == len(set(read)) <= 2, read
    monkeypatch.undo()
    monkeypatch.setattr(config, "MODELS_PATH", models)
    for broken in (text.format(""), text.format("y_scale in (1, 50\n") + "nothing to read here in ("):
        mine.write_text(broken, encoding="utf-8")
        now = said()
        assert sentence in now["step 1"] and sentence in now["list"] and now["form"] == [sentence], now
        assert len(now["builder"]) == 3 and all(sentence in one for one in now["builder"]), now
        assert now["import"] == ["It shows y in y_scale, which AWAY does not have."] * 3, now


def test_a_number_worked_out_in_one_the_model_reads_is_no_fault_of_the_experiment(models):
    """The inputs a scale is worked out from are the model's too, and so is that scale: the bounds file says which it
    ranges. What a variable is may hold any number single precision holds."""
    compiled = registry.get(HAIR).compiled
    held = _held("development")
    for scale in ("x_scale", "t_scale", "f_scale", "T", None):
        one = replace(held, channels=(replace(held.channels[0], scale=scale),))
        assert not set_models.cannot_use(one, HAIR, compiled), scale
    assert set_models.cannot_use(replace(held, channels=(replace(held.channels[0], scale="k"),)), HAIR, compiled) == (
        f"It shows x in k, which {HAIR} does not have.")
    for expr, fits in (("x*1e38", True), ("x*1e39", False), ("exp(1000)*x", False), ("x*1e-60", True), ("x + 3e38", True)):
        assert (set_models.cannot_record(expr, HAIR, compiled) == "") is fits, expr


def test_the_longest_recording_is_the_one_a_training_simulates(models):
    """A recording of so many frames that the training's own check refuses it is refused by the form, and the longest it takes
    a training takes: under its own row in the usual set, and under the range of the lengths, with the most there can be. Of
    ranges that long no set is drawn."""
    from core.SBI import set_training
    from tests._fixtures import _prior_artifact
    cfg = typed_cfg()
    prior = default_store().load_prior(cfg, _prior_artifact(default_store(), cfg, name="wide").id)
    most = 8_388_608

    def trains(experiment) -> bool:
        try:
            set_training._refuse_what_cannot_train(cfg, prior, experiment, True, registry.get(HAIR), rows=36_864)
            return True
        except Refusal as refused:
            assert refused.field == "experiment", refused
            return False

    for frames, fits in ((most, True), (most + 1, False), (2 * most, False), (2 * most + 1, False)):
        length = frames / 1000
        draft = _typed()
        _type(draft, length=(1.0, length))
        family = replace(_held("development").family, length=Box(1.0, length, "log"))
        assert trains(replace(_held("development"), family=family)) is fits, frames
        said = _errors(draft)
        assert [(part, row) for part, row, _said in said] == ([] if fits else [("length", None)]), (frames, said)
        usual = _typed()
        usual.drives[0]["length"] = length
        found = _errors(usual)
        assert [(part, row) for part, row, _said in found] == ([] if fits else [("length", 0)]), (frames, found)
        if fits:
            assert trains(_sound(usual).experiment) and len(read_experiment_draft(usual).drawn) == 3
        else:
            assert not read_experiment_draft(usual).drawn and not read_experiment_draft(draft).drawn
            for sentence in (said[0][2], found[0][2]):
                assert "At 1 ms a frame, a training simulates recordings of 8,388,608 frames at the most, 8380 s" in sentence
    draft = _typed(frequency=None)
    draft.interval = 1e-300                                                           # mistyped, and no number of frames
    assert {(part, row) for part, row, _said in _errors(draft)} == {("length", "spontaneous"), ("length", 0)}


def test_what_asks_for_attention(models):
    """What a person should know and nothing stops: that a variable has no measurement noise, that one frame is much of
    the model's own time, and that the model is too slow to settle at such short frames, each in the words the other
    pages have; and what the ranges mean. An experiment with none of these faults says none of them."""
    draft = _typed(frequency=None)
    assert "noise" in _said(_sound(draft), "warn") and "x" in _said(_sound(draft), "warn")
    draft.variables[0]["noise"] = "-"                                 # typed, and no number: that alone is said of it
    assert "noise" in _said(read_experiment_draft(draft), "err") and not _said(read_experiment_draft(draft), "warn")
    draft.variables[0]["noise"] = 0.7
    assert not _said(_sound(draft), "warn")
    assert "reads any set inside these ranges, and no other" in _said(_sound(draft), "info")
    assert "Your usual set lies inside the ranges." in _said(_sound(draft), "ok")
    draft.interval = 0.005                                            # the hair bundle's longest time scale is 40 ms
    assert frame_steps.coarse_step(0.005, 0.04) in _said(_sound(draft), "warn")
    draft.interval, draft.drives, draft.spontaneous["length"] = 1e-6, [], 0.01
    slow = frame_steps.too_slow(0.04, 1e-6)
    assert slow and slow in _said(_sound(draft), "warn")


def test_what_a_save_writes(models):
    """A new experiment is one file; an opened one is written again when something changed; under another name it is a
    copy and the first stays; and what was typed as it stood is no change."""
    draft = _typed("mine")
    draft.about = "Two of my cells."
    assert "experiments/mine.json" in _said(_sound(draft), "ok")
    assert save_experiment_draft(draft) == "mine" and _held("mine").about == "Two of my cells."
    draft = open_experiment(HAIR, "mine")
    assert draft.about == "Two of my cells." and not experiment_draft.has_changed(draft)
    draft.drives.append(_drive(freq=None, amp=None))                  # a row just added is nothing typed
    assert not experiment_draft.has_changed(draft)
    draft.drives.pop()
    draft.drives[0]["count"] = 3
    assert experiment_draft.has_changed(draft)
    assert save_experiment_draft(draft) == "mine" and len(_held("mine").recordings) == 5
    draft = open_experiment(HAIR, "mine")
    draft.name = "MINE"                                               # one file on Windows, so one experiment
    draft.drives[0]["count"] = 2
    assert save_experiment_draft(draft) == "mine" and len(_held("mine").recordings) == 4
    draft.name = "other"
    assert "mine stays as it is" in _said(_sound(draft), "ok")
    save_experiment_draft(draft)
    assert experiment_draft.experiments_of(HAIR).count("mine") == 1 and _file("other").is_file()


def test_a_file_a_person_wrote_or_changed_is_not_written_over(models):
    """An experiment's file is PRISM's own when it is byte for byte what PRISM writes of it, with either line end; any
    other is left as it is, and a save under its name says so. So is one that changed since it was opened. Neither stops
    a save under another name."""
    text = experiments.experiment_text(_held("development"))
    _file("ends").write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    draft = open_experiment(HAIR, "ends")
    draft.drives[0]["count"] = 3
    assert save_experiment_draft(draft) == "ends" and len(_held("ends").recordings) == 5
    _file("theirs").write_text(text.replace("  ", " "), encoding="utf-8")
    draft = open_experiment(HAIR, "theirs")
    _sound(draft)                                                     # nothing typed, so nothing to write
    draft.drives[0]["count"] = 3
    before = _file("theirs").read_bytes()
    (part, row, said), = _errors(draft)
    assert (part, row) == ("name", None) and "theirs.json" in said
    with pytest.raises(Refusal):
        save_experiment_draft(draft)
    assert _file("theirs").read_bytes() == before
    draft.name = "theirs-2"
    assert save_experiment_draft(draft) == "theirs-2" and _file("theirs").read_bytes() == before
    draft = open_experiment(HAIR, "ends")
    draft.drives[0]["count"] = 2
    _file("ends").write_text(text, encoding="utf-8")
    with pytest.raises(Refusal, match="has changed since"):
        save_experiment_draft(draft)
    _file("ends").unlink()
    with pytest.raises(Refusal, match="is gone"):
        save_experiment_draft(draft)
    assert not _file("ends").exists()


def test_what_cannot_be_opened_is_refused(models):
    """An experiment that does not read is refused in its reader's words, and one that is not there as such."""
    _file("broken").write_text("{", encoding="utf-8")
    for name in ("broken", "nowhere"):
        with pytest.raises(Refusal) as refused:
            open_experiment(HAIR, name)
        assert refused.value.field == "experiment"


def test_the_typed_models_and_why_one_cannot_be_trained(models):
    """Every typed model is named, with why no training can be set up for one: it has no experiment, or none of those it
    has can be used, the first one's fault said. One that can be trained has nothing said of it, and is one of the
    models a training is offered for; the others are not."""
    model = two_drives_model("N", "OTHERONE")
    assert dict(set_models.typed_models()) == {HAIR: "", model: ""}
    folder = config.experiments_folder(model)
    held = experiments.experiment_text(_held("default", model))
    _file("default", model).write_text("{", encoding="utf-8")
    why = dict(set_models.typed_models())[model]
    assert "default" in why and set_models.trainable_models() == (HAIR,)
    _file("second", model).write_text(held, encoding="utf-8")
    assert dict(set_models.typed_models())[model] == "" and set_models.trainable_models() == (HAIR, model)
    _file("second", model).write_text(held.replace('"expr": "x"', '"expr": "q"'), encoding="utf-8")
    assert dict(set_models.typed_models())[model]
    shutil.rmtree(folder)
    assert dict(set_models.typed_models())[model] == set_models.NO_EXPERIMENT.format(model)
    assert set_models.trainable_models() == (HAIR,)


def test_a_new_experiment_is_of_the_models_first_variable(models):
    """A new experiment records the model's first variable on its length scale, twice for 10 s, undriven, at PRISM's own
    frame interval; it has no name, and once named it can be saved and trained for."""
    draft = new_experiment(HAIR)
    assert [(one["name"], one["expr"], one["scale"], one["keep"]) for one in draft.variables] == [("x", "x", "x_scale", 1.0)]
    assert draft.spontaneous == {"count": 2, "length": 10.0} and not draft.drives and draft.interval == 0.001
    assert [(part, row) for part, row, _said in _errors(draft)] == [("name", None)]
    assert not experiment_draft.has_changed(draft)
    assert draft.of.drives == {"F": "N"} and draft.of.scales["x_scale"] == "nm" and "T" not in draft.of.scales
    draft.name = "first"
    save_experiment_draft(draft)
    assert not set_models.cannot_use(_held("first"), HAIR, registry.get(HAIR).compiled)
    assert isinstance(_held("first").family.length, Box)
    draft = open_experiment(HAIR, "first")
    draft.spontaneous["length"] = 0.513
    assert _sound(draft).experiment.family.length == Fixed(0.513)
