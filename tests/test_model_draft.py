"""A model as the builder's page holds it (core/Helpers/model_draft.py): opened from its files, read, judged and saved, with
no window.

WHAT THESE LOCK DOWN
    * The owner's hair-bundle model, typed in from nothing, is the model of its file: the same kernel text, parameters
      in the same order, ranges, units and constants. Four other kinds of model are typed, saved and read back.
    * Nothing typed is lost: a parameter that leaves the equations and comes back has its numbers, a reading changes
      nothing of the draft it is handed, and whatever a save would leave out of a file is told before it.
    * What PRISM proposed is said until it is changed; an error stands with its own row; what no longer fits changed
      equations is named.
    * What a save may do: a new model, a copy, one more file of ranges for a model that was used, and nothing else;
      never over a file it did not open, never under other units, and never once the model file it opened has changed.

Each test saves in a folder of models and a store of records of its own; the real models are copied there, never written.
"""
import dataclasses
import json
import math
import shutil

import pytest
import torch

from core import config, drives, experiments, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.Helpers import file_manager, input_files, model_draft, model_store
from core.Helpers.model_draft import Draft, open_draft, read_draft, save_draft
from core.Models import cuda_model
from core.refusals import FIELDS, Refusal
from tests._fixtures import build_set_fit_record, small_typed_model

HAIR = "HAIRBUNDLEGATINGSPRING3D"
#: The owner's model's folder, among the real inputs: read and copied, never written.
REAL = config.model_folder(HAIR)


@pytest.fixture
def models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that is not there yet, with a store of records of its own; the
    models a test registers are taken out again as it ends."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    before = set(registry.user_model_names())
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        yield config.MODELS_PATH
    for name in set(registry.user_model_names()) - before:
        registry.unregister(name)


def _held(folder) -> dict:
    """Every file under ``folder``, by its path in it, with its bytes."""
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def _said(reading, kind=None) -> str:
    """What a reading's lines say, those of ``kind`` alone when it is given, one a line."""
    return "\n".join(line.sentence for line in reading.lines if kind in (None, line.kind))


def _sound(draft):
    """``draft`` read, held to have no error."""
    reading = read_draft(draft)
    assert not _said(reading, "err"), _said(reading, "err")
    assert reading.doc is not None
    return reading


def _variable(name="x", drift="mu*x - x^3", noise="d0", start=0.1) -> dict:
    return {"name": name, "drift": drift, "D": noise, "init": start}


def _typed(name="TYPEDONE", **parts) -> Draft:
    """A small model as a person types it, its numbers left to what PRISM proposes."""
    return Draft(**{"name": name, "variables": [_variable()], **parts})


def _hair_bundle() -> Draft:
    """The hair bundle typed in from nothing: the texts of its file, and the ranges its tier-1 bounds file gives."""
    doc = json.loads((REAL / f"{HAIR}.json").read_text(encoding="utf-8"))
    nd, scales, _drives, _units = file_manager.parse_bounds_file(str(REAL / "bounds" / "master_tier1.txt"))
    values = {"x_scale": 62.14, "t_scale": 3.73, "T": 295.0}
    return Draft(
        name=HAIR, variables=doc["variables"], intermediates=doc["intermediates"], entry_points=doc["entry_points"],
        params={name: {"value": held["value"], "lo": nd[name][1][0], "hi": nd[name][1][1], "box": "linear"}
                for name, held in doc["params"].items()},
        scales={name: {"value": values[name], "lo": lo, "hi": hi} for name, (_none, (lo, hi)) in scales.items()},
        units=("nm", "ms", "pN"), more_units=("kHz",), ranges="typed")


def _owners(models, name=HAIR):
    """The owner's model copied into the test's own folder of models; its folder there."""
    shutil.copytree(REAL, models / HAIR.lower())
    return models / HAIR.lower()


def _use(name) -> None:
    """A record of a training of the model ``name`` in the test's own store."""
    build_set_fit_record(default_store(), model=name, posterior_name="night run")


def test_the_hair_bundle_typed_in_equals_its_file(models):
    """The hair bundle typed in from nothing, Boltzmann's constant never typed, and saved is the model of its own file:
    the simulation kernel's text is the same to the letter, its parameters stand in the same order, its bounds file
    gives the ranges of the tier-1 file, its units are the same, and its constant is the same number in the units of a
    cell."""
    draft = _hair_bundle()
    assert not draft.constants
    assert save_draft(draft) == HAIR
    folder = models / HAIR.lower()
    made = model_store.compile_model(model_store.load_user_model(folder / f"{HAIR}.json"))
    real = model_store.compile_model(model_store.load_user_model(REAL / f"{HAIR}.json"))
    assert cuda_model.model_source(made, [("x", "x")]) == cuda_model.model_source(real, [("x", "x")])
    assert made.param_names == real.param_names and made.var_names == real.var_names
    assert made.intermediate_names == real.intermediate_names and made.entry_names == real.entry_names
    typed = file_manager.parse_bounds_file(str(folder / "bounds" / "typed.json"))
    theirs = file_manager.parse_bounds_file(str(REAL / "bounds" / "master_tier1.txt"))
    assert list(typed[0].items()) == [(name, theirs[0][name]) for name in real.param_names]
    assert list(typed[1].items()) == list(theirs[1].items())
    units = file_manager.parse_units_file(folder / "units.json")
    assert units == file_manager.parse_units_file(REAL / "units.txt")
    assert drives.constants_in_cell_units(made, units) == drives.constants_in_cell_units(real, units)
    saved = model_store.load_user_model(folder / f"{HAIR}.json")
    assert saved["variables"][0]["init"] == {"draw": "whole", "lo": 0, "hi": 9}
    assert saved["rescale"]["T"] == {"value": 295.0, "lo": 280.0, "hi": 310.0, "unit": "K"}


@pytest.mark.parametrize("draft, drawn, scales", [
    (_typed(), 0, ["x_scale", "t_scale"]),
    (_typed(variables=[_variable(drift="a*y - x + F"), _variable("y", "b*x - y", "0", 0.0)],
            entry_points=[{"name": "F"}]), 1, ["x_scale", "t_scale"]),
    (_typed(variables=[_variable(drift="mu*x - x^3 + F")],
            entry_points=[{"name": "F", "unit": "N", "scale": "f_scale"}]), 1, ["x_scale", "t_scale", "f_scale"]),
    (_typed(variables=[_variable(drift="mu*x - x^3 + F + G"), _variable("y", "x - y + G", "0", 0.0)],
            entry_points=[{"name": "F", "unit": "N", "scale": "f_scale"}, {"name": "G"}]), 2,
     ["x_scale", "t_scale", "f_scale"]),
], ids=["one variable, no drive", "two variables on the default scale", "a force on its own scale", "two drives"])
def test_four_other_models_are_typed_saved_and_read(draft, drawn, scales, models):
    """Four kinds of model are typed with what PRISM proposes for their numbers, saved, and read back whole; a run's
    configuration takes the bounds file of each, and each opened again gives the draft its page would show."""
    reading = _sound(draft)
    name = save_draft(draft)
    doc = model_store.load_user_model(config.model_file(name))
    compiled = model_store.compile_model(doc)
    assert len(compiled.entry_points) == drawn and tuple(compiled.param_names) == reading.parameters
    assert list(doc["rescale"]) == scales == list(reading.scales)
    bounds = config.bounds_folder(name) / "default.json"
    assert model_store.bounds_trouble(doc, bounds, None) == ""
    assert (config.cells_folder(name) / "default.json").is_file()
    again = open_draft(name)
    assert (again.variables, again.entry_points, again.ranges) == (draft.variables, draft.entry_points, "default")
    assert again.params == {p: reading.filled.params[p] for p in reading.parameters}
    assert again.scales == {s: reading.filled.scales[s] for s in reading.scales}
    assert again.units == ("nm", "ms", "pN") and again.original == name


def test_a_parameter_that_comes_back_keeps_its_values(models):
    """A parameter that leaves the equations leaves what is found, and comes back with the numbers it had; a reading
    changes nothing of the draft it is handed; and one that is not in the equations is in no file a save writes."""
    draft = _typed(params={"mu": {"value": 3.0, "lo": 2.0, "hi": 7.0, "box": "log"}})
    before = dataclasses.replace(draft, params={name: dict(held) for name, held in draft.params.items()})
    assert _sound(draft).parameters == ("mu", "d0")
    assert draft == before, "a reading changed the draft it was handed"

    draft.variables = [_variable(drift="-x^3")]
    away = _sound(draft)
    assert away.parameters == ("d0",) and away.filled.params["mu"] == before.params["mu"]
    draft.variables = [_variable(drift="mu*x - ")]                      # half typed: nothing is found, nothing is lost
    half = read_draft(draft)
    assert not half.reads and half.filled.params["mu"] == before.params["mu"]
    draft.variables = [_variable()]
    assert _sound(draft).filled.params["mu"] == before.params["mu"]

    draft.variables = [_variable(drift="-x^3")]
    name = save_draft(draft)
    assert list(model_store.load_user_model(config.model_file(name))["params"]) == ["d0"]


def test_a_proposed_range_is_said_until_it_is_changed(models):
    """A new parameter opens at 1, from 0 to 2, and a scale from half to twice its value; each is named under Attention
    while its range is still the one proposed, and no longer once it is another."""
    draft = _typed()
    reading = _sound(draft)
    assert reading.filled.params["mu"] == {"value": 1.0, "lo": 0.0, "hi": 2.0, "box": "linear"}
    held = reading.filled.scales["x_scale"]
    assert (held["lo"], held["hi"]) == (held["value"] / 2, held["value"] * 2)

    def named() -> set:
        said = _said(read_draft(draft), "warn")
        return {name for name in ("mu", "d0", "x_scale", "t_scale") if name in said.replace(",", " ").split()}

    draft = reading.filled
    assert named() == {"mu", "d0", "x_scale", "t_scale"}
    draft.params["mu"]["hi"] = 3.0
    assert named() == {"d0", "x_scale", "t_scale"}
    draft.scales["x_scale"]["lo"] = 0.25
    draft.scales["t_scale"].update(value=2.0, lo=1.5, hi=3.0)
    draft.params["d0"].update(value=0.5, lo=0.1, hi=1.0)
    assert named() == set()


def test_the_lines_name_what_no_longer_fits(models):
    """An equation changed on the page leaves the model's other files as they were, so each bounds file and each
    experiment that no longer fits the equations is named before the save, and one that still fits is not."""
    name = save_draft(_typed(variables=[_variable(), _variable("y", "x - k*y", "0", 0.0)], ranges="first"))
    draft = open_draft(name)
    draft.ranges = "wide"
    save_draft(draft)
    folder = config.experiments_folder(name)
    second = experiments.default_experiment(name, "y")
    (folder / "second.json").write_text(experiments.experiment_text(dataclasses.replace(second, name="second")),
                                        encoding="utf-8")
    draft = open_draft(name, "wide")
    assert not _said(_sound(draft), "warn")
    draft.variables = [_variable(drift="mu*x - nu*x^3")]                # y goes with k, and nu comes
    warned = _said(_sound(draft), "warn")
    assert "first" in warned and "nu" in warned and "k" in warned, warned
    assert "second" in warned and "default" not in warned, warned


def test_a_new_model_is_listed_at_step_1(models):
    """A new model is saved with an experiment, so that a training can be set up for it at once: step 1 lists it. The
    lines say every file the save writes, and it writes those and no other."""
    from core.SBI import set_models
    draft = _typed()
    said = _said(_sound(draft), "ok")
    name = save_draft(draft)
    registry.load_user_models()
    assert name in set_models.trainable_models()
    wrote = sorted(_held(config.model_folder(name)))
    assert wrote == ["TYPEDONE.json", "bounds/default.json", "cells/default.json", "experiments/default.json",
                     "units.json"]
    assert all(file in said for file in wrote), said
    kept = experiments.read_experiment(config.experiments_folder(name) / "default.json")
    assert kept == experiments.default_experiment(name, "x")


def test_a_copy_takes_its_experiments_and_leaves_the_original_alone(models):
    """A changed name saves a copy: the ranges shown with their drives, the cell, the units and every experiment at the
    top of the model's folder that the copy can record, each under the copy's name. The other bounds files, the bench
    experiments and the plans stay with the original, which the lines say, and no byte of the original changes."""
    folder = _owners(models)
    (folder / "plans").mkdir()
    (folder / "plans" / "night.txt").write_text("# Training\ntrainings = 3\n", encoding="utf-8")
    (folder / "experiments" / "bench").mkdir()
    shutil.copy(folder / "experiments" / "bench.json", folder / "experiments" / "bench" / "first.json")
    before = _held(folder)
    draft = open_draft(HAIR, "master_tier1")
    draft.name = "bundle_copy"
    reading = _sound(draft)
    said = _said(reading)
    assert "BUNDLE_COPY" in said and "2 other bounds files" in said and "plan" in said and "bench" in said, said
    assert save_draft(draft) == "BUNDLE_COPY"
    assert _held(folder) == before

    copy = models / "bundle_copy"
    taken = {path.name for path in (folder / "experiments").glob("*.json")}
    assert {path.name for path in (copy / "experiments").iterdir()} == taken
    for file in taken:
        held = experiments.read_experiment(copy / "experiments" / file, model="BUNDLE_COPY")
        theirs = experiments.read_experiment(folder / "experiments" / file, model=HAIR)
        assert held == dataclasses.replace(theirs, model="BUNDLE_COPY")
    assert not (copy / "plans").exists()
    assert [path.name for path in (copy / "bounds").iterdir()] == ["master_tier1.json"]
    assert file_manager.parse_bounds_file(copy / "bounds" / "master_tier1.json")[2] == \
        file_manager.parse_bounds_file(str(folder / "bounds" / "master_tier1.txt"))[2], "the drives were not kept"
    assert file_manager.parse_units_file(copy / "units.json") == ("nm", "ms", "pN", "kHz")

    quiet = dataclasses.replace(experiments.default_experiment(HAIR, "x"), name="quiet")
    (folder / "experiments" / "quiet.json").write_text(experiments.experiment_text(quiet), encoding="utf-8")
    before = _held(folder)
    draft = open_draft(HAIR, "master_tier1")                            # a copy that cannot record them all
    draft.name = "undriven"
    draft.variables[0]["drift"] = "-(x_gs + k*x)"
    draft.entry_points = []
    draft.drives = {}
    said = _said(_sound(draft), "warn")
    assert "acceptance" in said and "It drives F" in said, said
    save_draft(draft)
    kept = {path.stem for path in (models / "undriven" / "experiments").iterdir()}
    assert kept == {"quiet"}, "a copy with no drive took an experiment that has one"
    assert _held(folder) == before


def test_a_used_model_gains_ranges_and_nothing_else(models):
    """A model a training used stays as it is. Under a name of its own, new ranges are written, one file, and every
    other file is what it was, byte for byte; under a name that is there, or with an equation changed, nothing is."""
    folder = _owners(models)
    _use(HAIR)
    before = _held(folder)
    draft = open_draft(HAIR, "master_tier1")
    assert draft.used and "night run" in model_draft.used_sentence(draft)
    with pytest.raises(Refusal, match="night run"):
        save_draft(draft)

    draft.ranges = "narrow"
    draft.params["k"].update(lo=0.02, hi=0.5)                           # its usual value, 0.8, stays the model's
    said = _said(_sound(draft))
    assert "bounds/narrow.json" in said and "0.8" in said, said
    assert save_draft(draft) == HAIR
    after = _held(folder)
    assert set(after) - set(before) == {"bounds/narrow.json"}
    assert {file: held for file, held in after.items() if file in before} == before
    made = file_manager.parse_bounds_file(folder / "bounds" / "narrow.json")
    theirs = file_manager.parse_bounds_file(str(folder / "bounds" / "master_tier1.txt"))
    assert made[0]["k"][1] == (0.02, 0.5) and made[1:3] == theirs[1:3]
    assert model_store.bounds_trouble(model_store.load_user_model(config.model_file(HAIR)),
                                      folder / "bounds" / "narrow.json", None) == ""

    for change in ({"ranges": "Master"}, {"ranges": "narrow"},
                   {"ranges": "third", "variables": [*draft.variables[:2], _variable("c", "(p - c)/tau_c", "0", 0)]}):
        with pytest.raises(Refusal):
            save_draft(dataclasses.replace(draft, **change))
    assert _held(folder) == after


def test_a_model_used_since_it_was_opened_is_not_written_over(models):
    """A training may end while the page is open: the save asks again whether anything used the model."""
    name = save_draft(_typed())
    draft = open_draft(name)
    draft.variables = [_variable(drift="mu*x")]
    _sound(draft)
    _use(name)
    before = _held(config.model_folder(name))
    with pytest.raises(Refusal, match="night run") as refused:
        save_draft(draft)
    assert refused.value.field == "model" and _held(config.model_folder(name)) == before


@pytest.mark.parametrize("ranges, scales", [
    ("master", ["x_scale", "t_scale", "f_scale"]), ("master_spont", ["x_scale", "t_scale", "T"]),
    ("master_tier1", ["x_scale", "t_scale", "T"])])
def test_each_of_the_owners_bounds_files_opens(ranges, scales, models):
    """Each of the owner's bounds files opens with the scales it has: one that ranges the derived scale itself shows that
    one in place of the temperature; one without the temperature shows it blank, and says what cannot be driven; its
    drives' limits are kept and said. A value the model file does not hold is the middle of its range, and said. With no
    name given the first file opens, for there is none named default. A name the owner has a cell of, with other values,
    cannot be saved under, which is said at once."""
    folder = _owners(models)
    assert open_draft(HAIR).ranges == "master"
    draft = open_draft(HAIR, ranges)
    reading = read_draft(draft)
    assert _said(reading, "err") == ("The cell master_spont.txt is already there, and one name means one file: choose "
                                     "another name." if ranges == "master_spont" else "")
    assert list(reading.scales) == scales
    nd, given, forcing, _units = file_manager.parse_bounds_file(str(folder / "bounds" / f"{ranges}.txt"))
    assert {name: (held["lo"], held["hi"]) for name, held in draft.params.items()} == \
        {name: limits for name, (_none, limits) in nd.items()}
    assert (draft.scales["x_scale"]["value"], draft.scales["t_scale"]["value"]) == (62.14, 3.73)
    last = scales[-1]
    warned = _said(reading, "warn")
    if last in given:
        (lo, hi) = given[last][1]
        assert draft.scales[last] == {"value": (lo + hi) / 2, "lo": lo, "hi": hi}
        assert last in warned and "middle" in warned, warned
    else:
        assert draft.scales[last] == {"value": None, "lo": None, "hi": None}
        assert last in warned and "F" in warned, warned
    assert draft.drives == {name: limits for name, (_none, limits) in forcing.items()}
    assert all(name in _said(reading) for name in draft.drives)
    assert reading.scale_units == {"x_scale": "nm", "t_scale": "ms", last: "K" if last == "T" else "pN"}
    assert draft.units == ("nm", "ms", "pN") and draft.more_units == ("kHz",)


def test_ranges_can_be_changed_for_another_files(models):
    """The ranges of another bounds file are put on what is typed: its limits, its drives and its name, the equations and
    the usual values as they are on the page."""
    _owners(models)
    draft = open_draft(HAIR, "master_spont")
    draft.params["k"]["value"] = 0.7
    draft.variables[2]["drift"] = "(p - c)/tau - q*c"
    other = model_draft.with_ranges(draft, "master_tier1")
    assert (other.ranges, other.scales["T"]) == ("master_tier1", {"value": 295.0, "lo": 280.0, "hi": 310.0})
    assert other.params["k"]["value"] == 0.7 and other.variables == draft.variables and "amp" in other.drives
    assert draft.ranges == "master_spont" and not draft.drives
    other.scales["T"]["value"] = 300.0
    back = model_draft.with_ranges(other, "master")
    assert "f_scale" in _sound(dataclasses.replace(back, ranges="mine")).scales


def test_a_new_name_of_ranges_is_refused_when_a_file_has_it(models):
    """A name of ranges typed on the page is refused under the ranges when a bounds file or a cell has it already, in
    either format and in any case, whoever wrote it; the name the draft was opened from is its own."""
    name = save_draft(_typed(ranges="first"))
    folder = config.model_folder(name)
    (folder / "bounds" / "Hand.txt").write_text("# Non-dimensional Parameters\nmu in (0, 1)\nd0 in (0, 1)\n",
                                                encoding="utf-8")
    (folder / "cells" / "weak.txt").write_text("# Parameters\nmu = 1\n", encoding="utf-8")
    model_store.save_user_model(model_store.load_user_model(config.model_file(name)), ranges="prisms")
    before = _held(folder)
    for taken in ("hand", "WEAK", "Prisms", "PRISMS"):
        draft = open_draft(name, "first")
        draft.params["mu"]["hi"] = 9.0
        draft.ranges = taken
        (line,) = [line for line in read_draft(draft).lines if line.kind == "err"]
        assert line.field == "ranges" and "already" in line.sentence, line
        with pytest.raises(Refusal) as refused:
            save_draft(draft)
        assert refused.value.field == "ranges"
    assert _held(folder) == before
    draft = open_draft(name, "first")
    draft.params["mu"]["hi"] = 9.0
    save_draft(draft)
    assert {file for file, held in _held(folder).items() if before[file] != held} == {"bounds/first.json",
                                                                                      f"{name}.json"}


def test_a_model_an_earlier_prism_saved_needs_another_name_for_changed_ranges(models):
    """A model with a text file of ranges, as an earlier PRISM saved every model, opens and is saved with a changed
    equation; with a changed range the text file stands in the way, which the lines say before the save, under the
    ranges; under another name it is saved."""
    name = small_typed_model(models, "SPRINGTEST2")
    draft = open_draft(name)
    assert (draft.ranges, draft.units) == ("default", ("nm", "s", ""))
    draft.variables[1]["drift"] = "-k/m*x - v"
    _sound(draft)
    draft.params["k"]["hi"] = 3.0
    (line,) = [line for line in read_draft(draft).lines if line.kind == "err"]
    assert line.field == "ranges" and "default.txt" in line.sentence
    draft.ranges = "wide"
    assert "default.txt" not in _said(_sound(draft), "err")
    save_draft(draft)
    assert (config.bounds_folder(name) / "wide.json").is_file()


def test_a_model_whose_units_name_no_force_keeps_its_own_words(models):
    """A model whose units name no force opens with none, and is saved, and copied, with its own words: a unit of force
    is proposed for a new model alone. Words beyond the three are kept as they are."""
    name = small_typed_model(models, "SPRINGTEST")
    draft = open_draft(name)
    assert draft.units == ("nm", "s", "") and draft.more_units == ()
    draft.variables[1]["drift"] = "-x - v"
    save_draft(draft)
    assert sorted(path.name for path in config.model_folder(name).glob("units.*")) == ["units.txt"]
    draft = open_draft(name)
    draft.name = "SPRINGCOPY"
    save_draft(draft)
    assert file_manager.parse_units_file(config.units_file("SPRINGCOPY")) == ("nm", "s")
    assert Draft().units == ("nm", "ms", "pN")


@pytest.mark.parametrize("how", ["changed", "gone"])
@pytest.mark.parametrize("copies", [False, True], ids=["saved", "copied"])
def test_a_save_is_refused_once_the_model_file_is_not_the_one_opened(how, copies, models):
    """The page holds what it opened: once the model's file has changed since, or gone, a save changes nothing and says
    so, under the model."""
    name = save_draft(_typed())
    draft = open_draft(name)
    draft.name = "ANOTHER" if copies else draft.name
    draft.variables = [_variable(drift="mu*x")]
    file = config.model_file(name)
    if how == "gone":
        file.unlink()
    else:
        file.write_text(file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    before = _held(models)
    lines = [line for line in read_draft(draft).lines if line.kind == "err"]
    assert [line.field for line in lines] == ["model"] and how in lines[0].sentence, lines
    with pytest.raises(Refusal) as refused:
        save_draft(draft)
    assert refused.value.field == "model" and _held(models) == before


def test_units_stay_while_other_numbers_are_in_them(models):
    """Other units under the numbers of another file, or under the limits of drives, which carry none, are refused before
    the save, naming what is in them; the draft says how many files hold them. A model whose own two files are all it
    has takes other units, its numbers as typed."""
    name = save_draft(_typed(ranges="first"))
    draft = open_draft(name)
    assert _sound(draft).units_held == ""
    draft.units = ("um", "ms", "pN")
    save_draft(draft)
    assert file_manager.parse_units_file(config.units_file(name)) == ("um", "ms", "pN")
    assert model_store.load_user_model(config.model_file(name))["rescale"]["x_scale"]["unit"] == "um"

    draft = open_draft(name)
    draft.ranges = "second"
    assert "2 files" in _sound(draft).units_held                        # the first ranges' two files
    draft.units = ("nm", "ms", "pN")
    (line,) = [line for line in read_draft(draft).lines if line.kind == "err"]
    assert line.field == "units" and "bounds/first.json" in line.sentence and "cells/first.json" in line.sentence

    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    draft.name = "COPY"
    assert "amp" in _sound(draft).units_held
    draft.units = ("um", "ms", "pN")
    (line,) = [line for line in read_draft(draft).lines if line.kind == "err"]
    assert line.field == "units" and "amp" in line.sentence, line
    before = _held(models)
    with pytest.raises(Refusal) as refused:
        save_draft(draft)
    assert refused.value.field == "units" and _held(models) == before


_FORCE = {"name": "F", "unit": "N", "scale": "f_scale"}
_DERIVED = {**_FORCE, "derived": {"expr": "k*k_B*T/x_scale", "inputs": {"T": "K"}}}


@pytest.mark.parametrize("parts, field, row, said", [
    ({"variables": [_variable(), _variable("y", "x - (y", "0", 0.0)]}, "equation", 1, "equation of y"),
    ({"variables": [_variable(noise="d0*")]}, "equation", 0, "noise of x"),
    ({"variables": [_variable(), _variable("x", "-x", "0", 0.0)]}, "equation", 1, "x"),
    ({"variables": [_variable("2x")]}, "equation", 0, "2x"),
    ({"variables": [_variable(start=None)]}, "init", 0, "x"),
    ({"variables": [_variable(start={"draw": "whole", "lo": 0.5, "hi": 9})]}, "init", 0, "whole"),
    ({"variables": [_variable(start={"draw": "uniform", "lo": 2.0, "hi": 1.0})]}, "init", 0, "x"),
    ({"variables": [_variable(drift="a*x")], "intermediates": [{"name": "a", "expr": "exp("}]}, "expression", 0, "a"),
    ({"intermediates": [{"name": "a", "expr": "exp(mu)"}]}, "expression", 0, "a"),
    ({"entry_points": [_FORCE]}, "drive", 0, "F"),
    ({"variables": [_variable(drift="k*x + F")], "entry_points": [{**_FORCE, "unit": "flurbs"}]}, "drive", 0,
     "flurbs"),
    ({"variables": [_variable(drift="k*x + F")], "entry_points": [_FORCE], "units": ("nm", "ms", "")}, "drive", 0,
     "force"),
    ({"variables": [_variable(drift="k*x + F")], "entry_points": [
        {**_DERIVED, "derived": {"expr": "k*k_B*T", "inputs": {"T": "K"}}}]}, "drive", 0, "F"),
    ({"variables": [_variable(drift="k*x + F")], "entry_points": [
        {**_DERIVED, "derived": {"expr": "k*g*T/x_scale", "inputs": {"T": "K"}}}],
      "constants": {"g": {"value": None, "unit": "J/K"}}}, "constant", "g", "g"),
    ({"params": {"mu": {"value": 5.0, "lo": 0.0, "hi": 2.0, "box": "linear"}}}, "param_value", "mu", "mu"),
    ({"params": {"mu": {"value": None, "lo": 0.0, "hi": 2.0, "box": "linear"}}}, "param_value", "mu", "mu"),
    ({"params": {"mu": {"value": 1.0, "lo": 2.0, "hi": 0.0, "box": "linear"}}}, "param_min", "mu", "mu"),
    ({"params": {"mu": {"value": 1.0, "lo": 0.0, "hi": None, "box": "linear"}}}, "param_max", "mu", "mu"),
    ({"params": {"mu": {"value": 1.0, "lo": 0.0, "hi": 2.0, "box": "log"}}}, "param_min", "mu", "log"),
    ({"scales": {"x_scale": {"value": 1.0, "lo": 0.0, "hi": 2.0}}}, "scale", "x_scale", "x_scale"),
    ({"scales": {"t_scale": {"value": 100.0, "lo": 50.0, "hi": 4000.0}}}, "scale", "t_scale", "t_scale"),
    ({"scales": {"t_scale": {"value": None, "lo": None, "hi": None}}}, "scale", "t_scale", "t_scale"),
    ({"units": ("ms", "nm", "pN")}, "units", None, "length"),
    ({"name": ""}, "model", None, "name"), ({"name": "units"}, "model", None, "UNITS"),
    ({"name": "2fast"}, "model", None, "letter"), ({"ranges": "a/b"}, "ranges", None, "a/b"),
    ({"ranges": " "}, "ranges", None, "name"),
])
def test_an_error_stands_with_its_own_row(parts, field, row, said, models):
    """Each thing that keeps a model from being saved is said in one sentence, with the row of the page it stands under;
    nothing is given to save while one is; and the save refuses it under the same field, one the window knows. No
    sentence names a part by the word the model file has for it."""
    draft = _typed(**parts)
    reading = read_draft(draft)
    errors = [line for line in reading.lines if line.kind == "err"]
    assert [(line.field, line.row) for line in errors] == [(field, row)], errors
    assert said in errors[0].sentence and reading.doc is None and field in FIELDS, errors
    for word in ("ntermediate", "ntry point", "rescale", "drift", "'lo'", "'hi'", "init", "derived"):
        assert word not in errors[0].sentence, errors
    with pytest.raises(Refusal) as refused:
        save_draft(draft)
    assert refused.value.field == field and not models.exists()


def test_a_name_that_is_there_is_refused(models):
    """A model that is there is never written over by one typed under its name, in any case of the letters."""
    name = save_draft(_typed())
    before = _held(models)
    for typed in (name, name.lower()):
        draft = _typed(name=typed, variables=[_variable(drift="-mu*x")])
        with pytest.raises(Refusal, match="already") as refused:
            save_draft(draft)
        assert refused.value.field == "model"
    assert _held(models) == before


def test_a_model_file_the_page_cannot_show_is_told_and_never_saved(models):
    """A model file typed by a person may hold what the page has no field for, as an input its drive's scale does not
    read. The draft says which part, and neither a save nor a copy is made, which would drop it."""
    name = save_draft(_typed(variables=[_variable(drift="k*x + F")], entry_points=[_DERIVED]))
    assert open_draft(name).not_shown == ()
    file = config.model_file(name)
    doc = json.loads(file.read_text(encoding="utf-8"))
    doc["entry_points"][0]["derived"]["inputs"]["U"] = "K"
    file.write_text(json.dumps(doc), encoding="utf-8")
    draft = open_draft(name)
    assert draft.not_shown == ("drives",)
    before = _held(models)
    for typed in (name, "ANOTHER"):
        with pytest.raises(Refusal, match="drives") as refused:
            save_draft(dataclasses.replace(draft, name=typed))
        assert refused.value.field == "model"
    assert _held(models) == before


def test_what_a_save_leaves_out_of_a_file_is_told(models):
    """A bounds file and a model file may name what the equations do not, and a model file a scale these ranges do not
    give: each is told by name, since a save leaves it out."""
    name = save_draft(_typed(variables=[_variable(drift="k*x + F")], entry_points=[_DERIVED]))
    file = config.model_file(name)
    doc = json.loads(file.read_text(encoding="utf-8"))
    doc["params"]["unread"] = {"value": 1.0, "lo": 0.0, "hi": 2.0, "box": "linear"}
    file.write_text(json.dumps(doc), encoding="utf-8")
    text = input_files.bounds_text({"k": (0.0, 2.0), "d0": (0.0, 2.0), "old": (0.0, 2.0)},
                                   {"x_scale": (5.0, 20.0), "t_scale": (5.0, 20.0), "g_scale": (1.0, 2.0)}, {})
    (config.bounds_folder(name) / "short.json").write_text(text, encoding="utf-8")
    warned = _said(_sound(open_draft(name, "short")), "warn")
    for left in ("unread", "old", "g_scale", "T"):
        assert left in warned, (left, warned)


def test_a_file_of_ranges_that_cannot_be_read_does_not_keep_the_model_shut(models):
    """A bounds file with a line that gives no two limits opens with that range blank; one that does not read at all
    opens the model with the ranges its own file gives, and says so. A model whose ranges are in no file opens too."""
    name = small_typed_model(models, "SPRINGTEST2")
    bounds = config.bounds_folder(name)
    (bounds / "broken.json").write_text('{"parameters": {"k": [1], "m": [0.5, 2]}, "scales": {"x_scale": [1, 2], '
                                        '"t_scale": [1, 2]}}', encoding="utf-8")
    draft = open_draft(name, "broken")
    assert (draft.params["k"]["lo"], draft.params["k"]["hi"]) == (None, None)
    assert "param_min" in [line.field for line in read_draft(draft).lines if line.kind == "err"]
    (bounds / "broken.json").write_text("not json", encoding="utf-8")
    draft = open_draft(name, "broken")
    own = model_store.load_user_model(config.model_file(name))["params"]["k"]
    assert (draft.params["k"]["lo"], draft.params["k"]["hi"]) == (own["lo"], own["hi"])
    assert "broken" in _said(read_draft(draft), "warn")
    with pytest.raises(Refusal) as refused:
        open_draft(name, "nowhere")
    assert refused.value.field == "ranges"
    shutil.rmtree(bounds)
    assert open_draft(name).ranges == "default" and open_draft(name).params["k"]["hi"] == own["hi"]


def test_a_scale_keeps_the_unit_its_file_gives_it(models):
    """A model file may give a drive's scale in another unit than the one the drive is given in, N against pN: its
    numbers are shown in the model's units, whatever the drive's is, and a save that leaves them alone leaves the model
    file as it is."""
    name = save_draft(_typed(variables=[_variable(drift="k*x + F")], entry_points=[_FORCE],
                             scales={"f_scale": {"value": 20.0, "lo": 10.0, "hi": 40.0}}))
    file = config.model_file(name)
    doc = json.loads(file.read_text(encoding="utf-8"))
    assert doc["rescale"]["f_scale"] == {"value": 20.0, "lo": 10.0, "hi": 40.0, "unit": "pN"}
    doc["rescale"]["f_scale"] = {"value": 2e-11, "lo": 1e-11, "hi": 4e-11, "unit": "N"}
    file.write_text(json.dumps(doc), encoding="utf-8")
    draft = open_draft(name)
    assert draft.scales["f_scale"] == {"value": 20.0, "lo": 10.0, "hi": 40.0}
    before = _held(models)
    save_draft(draft)
    assert _held(models) == before
    draft.scales["f_scale"]["value"] = 25.0
    save_draft(open_draft(name) if draft is None else draft)
    assert json.loads(file.read_text(encoding="utf-8"))["rescale"]["f_scale"]["unit"] == "pN"


def test_the_trial_is_short_fixed_and_on_the_processor(models, monkeypatch):
    """A model is run for 100 steps at its finest step before it is saved, on the processor and from the same starts each
    time; one that runs away is refused, and so is one that ends past single precision's largest number, the precision a
    simulation runs in, though the trial's own double precision holds it: at a step of 0.05, 40 x triples x."""
    from core.Models import stepping
    seen = []
    real = stepping.integrate

    def watched(compiled, starts, params, steps, dt, **how):
        seen.append((starts.clone(), steps, dt, str(starts.device), str(params.device), str(how["normals"].device)))
        assert starts.dtype == params.dtype == torch.float64
        return real(compiled, starts, params, steps, dt, **how)

    monkeypatch.setattr(stepping, "integrate", watched)
    drawn = _typed(variables=[_variable(start={"draw": "uniform", "lo": -1.0, "hi": 1.0})],
                   scales={"t_scale": {"value": 2.0, "lo": 1.0, "hi": 4.0}})
    assert "100 steps" in _said(_sound(drawn), "ok")
    _sound(drawn)
    (first, steps, dt, *devices), (second, *_rest) = seen
    assert first.equal(second) and steps == 100 and devices == ["cpu"] * 3
    assert dt == pytest.approx(config.DT_EXP_S / 4e-3)
    for drift, start in (("mu*x^9", 1e9), ("mu*x^3", 1e30)):
        reading = read_draft(_typed(variables=[_variable(drift=drift, start=start)]))
        assert "100 steps" in _said(reading, "err") and reading.doc is None
    assert torch.finfo(torch.float32).max < 3.0 ** 100 < math.inf
    grows = _typed(variables=[_variable(drift="mu*x", noise="0", start=1.0)],
                   params={"mu": {"value": 40.0, "lo": 20.0, "hi": 60.0, "box": "linear"}},
                   scales={"t_scale": {"value": 10.0, "lo": 5.0, "hi": 20.0}})
    reading = read_draft(grows)
    assert seen[-1][2] == pytest.approx(0.05) and "100 steps" in _said(reading, "err") and reading.doc is None
    with pytest.raises(Refusal):
        save_draft(grows)
    assert not models.exists()


def test_the_first_variables_new_name_reaches_the_default_experiment(models):
    """The experiment PRISM writes for a new model records its first variable, so a save that renames that variable
    writes it again, while it is still PRISM's own text; one changed by hand stands, and is named."""
    name = save_draft(_typed())
    file = config.experiments_folder(name) / "default.json"
    draft = open_draft(name)
    draft.variables = [_variable("z", "mu*z - z^3")]
    assert "default" not in _said(_sound(draft), "warn")
    save_draft(draft)
    assert experiments.read_experiment(file) == experiments.default_experiment(name, "z")

    changed = file.read_text(encoding="utf-8").replace("The default experiment", "My experiment")
    file.write_text(changed, encoding="utf-8")
    draft = open_draft(name)
    draft.variables = [_variable("w", "mu*w - w^3")]
    assert "default" in _said(_sound(draft), "warn")
    save_draft(draft)
    assert file.read_text(encoding="utf-8") == changed


def test_a_save_is_whole_or_nothing(models, monkeypatch):
    """A new model's five files are written together, the model file last: whichever write fails, none of them is left,
    and the folder of a model that is there is what it was."""
    write, count, fail_at = file_manager._atomic_write, [0], [0]

    def failing(path, writer, **settings):
        count[0] += 1
        if count[0] == fail_at[0]:
            raise PermissionError(f"{path.name} is held by another program")
        return write(path, writer, **settings)

    monkeypatch.setattr(file_manager, "_atomic_write", failing)
    for fail_at[0] in range(1, 6):
        count[0] = 0
        with pytest.raises(OSError):
            save_draft(_typed())
        assert not models.exists() or not _held(models), fail_at
    fail_at[0], count[0] = 0, 0
    save_draft(_typed())
    assert count[0] == 5


def test_a_folder_left_without_a_model_is_not_written_over(models):
    """A folder a model left behind takes no name, but the files a person may have in it stand: a file of ranges of the
    same name and an experiment of the same name are refused, each under what to change."""
    folder = models / "typedone"
    (folder / "bounds").mkdir(parents=True)
    (folder / "bounds" / "default.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(Refusal) as refused:
        save_draft(_typed())
    assert refused.value.field == "ranges"
    (folder / "bounds" / "default.txt").unlink()
    (folder / "experiments").mkdir()
    (folder / "experiments" / "default.json").write_text("mine", encoding="utf-8")
    before = _held(models)
    with pytest.raises(Refusal) as refused:
        save_draft(_typed())
    assert refused.value.field == "model" and "default.json" in str(refused.value) and _held(models) == before


def test_reading_writes_nothing(models):
    """A draft may be read at every pause in the typing: no file is written, whatever is found."""
    _owners(models)
    before = _held(models)
    for draft in (_typed(), _typed(variables=[_variable(drift="(")]), open_draft(HAIR), open_draft(HAIR, "master_spont")):
        read_draft(draft)
    assert _held(models) == before


def test_nothing_typed_is_read_by_python():
    """The equations are a person's text: they reach the model's own reader, and nothing else here evaluates text."""
    import ast
    import inspect
    called = {ast.unparse(node.func) for node in ast.walk(ast.parse(inspect.getsource(model_draft)))
              if isinstance(node, ast.Call)}
    assert "re.compile" in called and not {name for name in called - {"re.compile"} if name.split(".")[-1] in (
        "eval", "exec", "sympify", "parse_expr", "compile", "literal_eval")}


# ── what the page asks of a name, and of ranges alone ────────────────────────────────────────────────────────────────
def test_a_name_for_new_ranges_is_judged_before_it_is_taken(models):
    """The page asks for the name of new ranges in a question, and judges it as a save does: a blank, a name no file can
    have, and one that a bounds file or a cell has already, in either format and any case."""
    folder = _owners(models)
    (folder / "cells" / "Lone.json").write_text("{}", encoding="utf-8")
    assert model_draft.ranges_trouble(HAIR, " ") == "The ranges have no name yet."
    assert "cannot name a model's ranges" in model_draft.ranges_trouble(HAIR, "a/b")
    assert model_draft.ranges_trouble(HAIR, "MASTER") == "master.txt is there already. Give these ranges another name."
    assert "Lone.json is there already" in model_draft.ranges_trouble(HAIR, "lone")
    assert model_draft.ranges_trouble(HAIR, "narrow") == ""


def test_the_names_of_a_models_ranges_are_told_once_each(models):
    """The page offers every bounds file of a model by its name without the ending, one name once."""
    _owners(models)
    assert model_draft.ranges_of(HAIR) == sorted({path.stem for path in (REAL / "bounds").iterdir()})
    assert model_draft.ranges_of("NOSUCH") == []


def test_ranges_alone_need_no_usual_value_of_a_scale(models):
    """Ranges added to a model that was used hold limits alone: a scale the file they start from does not give takes two
    limits, and no usual value, which nothing would keep."""
    _owners(models)
    build_set_fit_record(default_store(), model=HAIR)
    without = next(name for name in model_draft.ranges_of(HAIR)
                   if open_draft(HAIR, name).scales.get("T", {"lo": 0.0})["lo"] is None)
    draft = open_draft(HAIR, without)
    draft.ranges = "warmer"
    draft.scales["T"].update(lo=290.0, hi=300.0)
    assert not _said(read_draft(draft), "err"), _said(read_draft(draft), "err")
    assert save_draft(draft) == HAIR
    limits = open_draft(HAIR, "warmer").scales["T"]
    assert (limits["lo"], limits["hi"]) == (290.0, 300.0)
