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
import re
import shutil
import time
from pathlib import Path

import pytest
import torch

from core import cli, config, drives, experiments, registry
from core.artifacts import ArtifactStore, default_store, use_store
from core.Helpers import file_manager, input_files, model_draft, model_store
from core.Helpers.model_draft import Draft, open_draft, read_draft, save_draft
from core.Models import cuda_model
from core.refusals import FIELDS, Refusal
from tests._fixtures import build_set_fit_record, small_typed_model

HAIR = "HAIRBUNDLEGATINGSPRING3D"
#: The hair bundle's folder, among the inputs every suite reads: read and copied, never written.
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


def _other_values_in_the_cell(folder) -> None:
    """The cell of the ranges master_spont, in the copy ``folder`` of the owner's model, with another usual value of k."""
    cell = folder / "cells" / "master_spont.txt"
    text = cell.read_text(encoding="utf-8")
    assert text.count("\nk = 0.8\n") == 1, text
    cell.write_text(text.replace("\nk = 0.8\n", "\nk = 0.9\n"), encoding="utf-8")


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
    name given the first file opens, for there is none named default. A cell of the name of one, with other values, is one
    a save would not write over: nothing was typed, so that is no error, and the lines say that a save writes nothing."""
    folder = _owners(models)
    _other_values_in_the_cell(folder)
    assert open_draft(HAIR).ranges == "master"
    draft = open_draft(HAIR, ranges)
    reading = read_draft(draft)
    assert not _said(reading, "err") and (NOTHING in _said(reading, "ok")) == (ranges == "master_spont")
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


NOTHING = "Nothing has changed, so a save writes no file."


def test_an_older_model_with_nothing_typed_is_written_in_todays_form(models):
    """A model of an older version, opened and saved with nothing typed, is written in today's version, whose file every
    PRISM since reads: the lines name what a save writes, a first experiment beside it for a model that has none, the save
    says it wrote one, and every other file stays as it is. Of today's version then, it is saved again with nothing
    written."""
    name = small_typed_model(models, "SPRINGTEST2")
    for model, ranges, folder, also in ((name, None, config.model_folder(name), ("experiments/default.json",)),
                                        (HAIR, "master_spont", _owners(models), ())):
        before, written = _held(folder), (f"{model}.json", *also)
        assert json.loads(before[f"{model}.json"])["schema_version"] < model_store.SCHEMA_VERSION
        draft = open_draft(model, ranges) if ranges else open_draft(model)
        assert not model_draft.has_changed(draft)
        assert f"A save writes {' and '.join(written)}." in _said(_sound(draft), "ok"), model
        assert model_draft.saved(draft) == (model, True)
        after = _held(folder)
        assert json.loads(after[f"{model}.json"])["schema_version"] == model_store.SCHEMA_VERSION
        assert {path for path in before | after if before.get(path) != after.get(path)} == set(written)
        again = open_draft(model, ranges) if ranges else open_draft(model)
        assert NOTHING in _said(_sound(again), "ok") and model_draft.saved(again) == (model, False)
        assert _held(folder) == after


def test_a_cell_or_bounds_file_a_person_wrote_is_no_error_until_something_is_typed(models):
    """A person's own cell or bounds file stands under the ranges' name, and holds other numbers than the page. While
    nothing was typed that is no error, and a save writes no file, the model file of an older version among them; once
    something was, the sentence says what the file holds, that PRISM leaves it, and which name to change. So a copy that
    was just saved with the cell as it was shows no error."""
    folder = _owners(models)
    _other_values_in_the_cell(folder)
    before = _held(folder)
    draft = open_draft(HAIR, "master_spont")
    assert not model_draft.has_changed(draft) and NOTHING in _said(_sound(draft), "ok")
    assert "a save leaves" not in _said(read_draft(draft)) and "A save writes" not in _said(read_draft(draft))
    assert save_draft(draft) == HAIR and _held(folder) == before
    shown = model_draft.with_ranges(open_draft(HAIR), "master_spont")   # chosen under Ranges shown, and nothing typed
    assert not model_draft.has_changed(shown) and NOTHING in _said(_sound(shown), "ok")

    draft.params["k"]["value"] = 0.7
    model_draft.note_typed(draft, "params", "k", "value")
    (line,) = _errors(draft)
    assert (line.field, line.sentence) == ("ranges", (
        "The cell master_spont.txt holds other usual values than this page, and PRISM does not write over a text file. Give "
        "the ranges another name."))
    draft.name = "COPYSAVED"
    after = model_draft.go_on_with(draft, save_draft(draft))
    assert not model_draft.has_changed(after) and NOTHING in _said(_sound(after), "ok")
    after.params["k"]["hi"] = 1.5
    assert [line.field for line in _errors(after)] == ["ranges"]

    name = small_typed_model(models, "SPRINGTEST2")                     # an older model, its ranges a text file
    (config.bounds_folder(name) / "default.txt").write_text(
        (config.bounds_folder(name) / "default.txt").read_text(encoding="utf-8") + "extra in (0, 1)\n", encoding="utf-8")
    before = _held(models)
    draft = open_draft(name)
    assert NOTHING in _said(_sound(draft), "ok") and save_draft(draft) == name and _held(models) == before
    draft.params["k"]["hi"] = 3.0
    (line,) = _errors(draft)
    assert (line.field, line.sentence) == ("ranges", (
        "The bounds file default.txt holds other ranges than this page, and PRISM does not write over a text file. Give the "
        "ranges another name."))


def test_what_was_typed_is_told_from_what_was_not(models):
    """What the page asks by before it lets go of a model: something typed or chosen stands in it that did not when it was
    opened, saved or begun. A blank row added, a number PRISM proposed and one typed as it stood are nothing typed."""
    new = model_draft.begun(Draft(variables=[_variable("", "", "0", 0.0)]))
    new.variables.append(_variable("", "", "0", 0.0))
    for scale in ("", model_draft.FIRST_DRIVE_SCALE):                   # as the page's own blank row has it
        new.entry_points.append({"name": "", "unit": "pN", "scale": scale, "derived": {"expr": "", "inputs": {}}})
        assert not model_draft.has_changed(new), scale
    for change in ({"name": "own"}, {"ranges": "wide"}, {"units": ("um", "ms", "pN")}, {"variables": [_variable()]},
                   {"intermediates": [{"name": "a", "expr": ""}]}, {"entry_points": [{"name": "F"}]}):
        assert model_draft.has_changed(dataclasses.replace(new, **change)), change
    assert model_draft.has_changed(Draft())                             # nobody said what it began as

    name = save_draft(_typed(variables=[_variable(drift="k*x + F")], entry_points=[_DERIVED]))
    draft = read_draft(open_draft(name)).filled
    assert not model_draft.has_changed(draft)
    draft.params["k"]["value"] = 1.5
    model_draft.note_typed(draft, "params", "k", "value")
    assert model_draft.has_changed(draft)
    draft.params["k"]["value"] = 1.0                                    # and back
    model_draft.note_typed(draft, "params", "k", "value")
    assert not model_draft.has_changed(draft)
    draft.variables[0]["drift"] = "k*x + q*x + F"
    found = read_draft(draft).filled
    found.variables[0]["drift"] = "k*x + F"                             # q was only proposed, and is gone again
    assert not model_draft.has_changed(found)
    model_draft.note_typed(found, "params", "q", "value")
    assert model_draft.has_changed(found)
    draft.variables[0].update(drift="k*x + F", init=0.2)
    assert model_draft.has_changed(draft)
    assert not model_draft.has_changed(model_draft.go_on_with(draft, save_draft(draft)))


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


@pytest.mark.parametrize("how, copies", [("changed", False), ("changed", True), ("gone", False)],
                         ids=["changed, saved", "changed, copied", "gone, saved"])
def test_a_save_is_refused_once_the_model_file_is_not_the_one_opened(how, copies, models):
    """The page holds what it opened: once the model's file has changed since, or gone, a save changes nothing and says
    so, under the model, and of one that is gone what can be done."""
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
    assert how == "changed" or lines[0].sentence == (
        f"The file of {name} is gone since it was opened here, so nothing is saved. Import {name} again, under Your own "
        f"models, or give this model another name to save it as a new one."), lines
    with pytest.raises(Refusal) as refused:
        save_draft(draft)
    assert refused.value.field == "model" and _held(models) == before


def test_a_model_deleted_while_it_is_changed_is_saved_under_another_name(models):
    """A model is changed on its page and its whole folder goes meanwhile: under another name the page's model is saved as a
    new one, with what was typed and an experiment to begin with, and the page says that the other files do not come. With
    the folder back, the page is of that model again, and a save under the other name is a copy of it."""
    name = save_draft(_typed())
    draft = open_draft(name)
    draft.variables = [_variable(drift="mu*x")]
    folder, kept = config.model_folder(name), models.parent / "kept"
    shutil.move(str(folder), str(kept))
    draft.name = "ANOTHER"
    reading = _sound(draft)
    assert (f"{name} is no longer in PRISM, so this is saved as a new model: its experiments, cells and plans do not come with "
            f"it.") in _said(reading, "warn")
    assert reading.filled.original == name and reading.filled.opened is not None
    shutil.move(str(kept), str(folder))
    assert f"a copy of {name}" in _said(_sound(draft), "ok") and "no longer in PRISM" not in _said(read_draft(draft))
    shutil.move(str(folder), str(kept))
    assert save_draft(draft) == "ANOTHER" and not folder.exists()
    held = open_draft("ANOTHER")
    assert [one["drift"] for one in held.variables] == ["mu*x"]
    assert (config.experiments_folder("ANOTHER") / "default.json").is_file()


def _locked(monkeypatch, path) -> None:
    """The file ``path`` as another program holds it: there, and not to be read."""
    real = Path.read_bytes

    def read(self):
        if self == path:
            raise PermissionError(13, "The process cannot access the file", str(path))
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", read)


def test_a_model_file_another_program_holds_is_not_said_to_be_gone(models, monkeypatch):
    """A file that is there and cannot be read is told as that, with what may hold it, and nothing is saved."""
    name = save_draft(_typed())
    draft = open_draft(name)
    draft.variables = [_variable(drift="mu*x")]
    _locked(monkeypatch, config.model_file(name))
    (line,) = _errors(draft)
    assert (line.field, line.sentence) == ("model", (
        f"The file of {name} cannot be read now, so nothing is saved. Another program may hold it open."))


@pytest.mark.parametrize("how", ["changed", "gone", "changed"], ids=["put back", "gone", "in both formats"])
def test_a_save_is_refused_once_the_bounds_file_is_not_the_one_opened(how, models, request):
    """The limits shown are of the bounds file as it was opened. One that a person put in its place since, though PRISM
    wrote that one too, is not written over: nothing is saved, and the line says why, under the model."""
    name = save_draft(_typed(ranges="mine"))
    folder = config.bounds_folder(name)
    mine, wide = folder / "mine.json", _typed(name="OTHER", ranges="mine")
    wide.params["mu"] = {"value": 1.0, "lo": 0.5, "hi": 7.0, "box": "linear"}
    other = config.bounds_folder(save_draft(wide)) / "mine.json"
    draft = open_draft(name, "mine")
    draft.params["mu"]["hi"] = 5.0
    _sound(draft)
    if how == "gone":
        mine.unlink()
    elif "both formats" in request.node.name:
        (folder / "mine.txt").write_text("# Parameters\nmu in (0, 1)\n", encoding="utf-8")
    else:
        shutil.copyfile(other, mine)
    before = _held(models)
    (line,) = _errors(draft)
    assert line.field == "model" and line.sentence.startswith(f"The bounds file mine of {name} {'is' if how == 'gone' else 'has'} "
                                                              f"{how} since it was opened here"), line
    with pytest.raises(Refusal):
        save_draft(draft)
    assert _held(models) == before
    if "both formats" in request.node.name:                             # opened so, what stands in the way names the files
        said = _said(read_draft(open_draft(name, "mine")), "warn")
        assert "Two bounds files stand under one name" in said, said


def test_a_plan_that_names_units_holds_them(models):
    """A run plan that gives units reads the bounds file in them, so other units under it would make its limits others: it is
    named among the files that hold them. One that gives none holds nothing."""
    name = save_draft(_typed())
    place = config.plans_folder(name)
    place.mkdir()
    (place / "quiet.txt").write_text("# Prior\nbounds = default.json\n", encoding="utf-8")
    draft = open_draft(name)
    assert _sound(draft).units_held == ""
    (place / "night.txt").write_text("# Model and options\nunits = nm ms pN\n", encoding="utf-8")
    assert "1 file holds" in _sound(draft).units_held
    draft.units = ("um", "ms", "pN")
    (line,) = _errors(draft)
    assert line.field == "units" and "plans/night.txt" in line.sentence and "quiet" not in line.sentence, line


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
    ({"params": {"mu": {"value": 1.0, "lo": 1.0, "hi": 1.0, "box": "linear"}}}, "param_min", "mu",
     "To hold it fixed, write the number in the equation."),
    ({"params": {"mu": {"value": 1.0, "lo": 0.0, "hi": None, "box": "linear"}}}, "param_max", "mu", "mu"),
    ({"params": {"mu": {"value": 1.0, "lo": 0.0, "hi": 2.0, "box": "log"}}}, "param_min", "mu", "log"),
    ({"scales": {"x_scale": {"value": 1.0, "lo": 0.0, "hi": 2.0}}}, "scale", "x_scale", "x_scale"),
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
        assert refused.value.field == "model" and "Change it in the file, or leave the model as it is." in str(refused.value)
    assert _held(models) == before


def test_what_a_save_leaves_out_of_a_file_is_told(models):
    """A bounds file and a model file may name what the equations do not, and a model file a scale these ranges do not
    give: each is told by name, since a save leaves it out. The limits a bounds file gives a drive are not left out: they
    are said to be kept, and where the drive was taken out of the equations, that it was."""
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
    _owners(models)
    draft, gone = open_draft(HAIR, "master"), "The equations have no drive now. "
    kept = "he limits master gives its drives, amp, freq, phase and offset, are kept as they are."
    said = _said(read_draft(draft), "ok")
    assert f"T{kept}" in said and gone not in said, said
    draft.entry_points = []
    draft.variables[0]["drift"] = draft.variables[0]["drift"].replace(" + F", "")
    assert f"{gone}T{kept}" in _said(read_draft(draft), "ok"), _said(read_draft(draft))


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
    save_draft(draft)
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


def test_what_stands_in_a_new_models_folder_is_told(models):
    """A folder a model left behind becomes the new model's, with the files in it: the lines name them before the save, a
    few by name and more by number."""
    folder = models / "typedone"
    for file in ("bounds/old.txt", "plans/night.txt"):
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        (folder / file).write_text("mine", encoding="utf-8")
    said = _said(read_draft(_typed()), "warn")
    assert ("The folder of TYPEDONE is there already, with bounds/old.txt and plans/night.txt. What it holds becomes this "
            "model's.") in said, said
    for at in range(5):
        (folder / "plans" / f"p{at}.txt").write_text("mine", encoding="utf-8")
    assert "and 4 more files" in _said(read_draft(_typed()), "warn")
    assert "is there already" not in _said(read_draft(_typed(name="ANOTHER")))


def test_a_model_with_no_parameter_is_said_to_have_nothing_to_infer(models):
    """Step 1 lists no model without a parameter, which the lines say before the save, though it can be saved."""
    from core.SBI import set_models
    draft = _typed(variables=[_variable(drift="x - x^3", noise="0.1")])
    assert "With no parameter there is nothing to infer, so step 1 does not list this model." in _said(_sound(draft), "warn")
    assert "nothing to infer" not in _said(read_draft(_typed()))
    name = save_draft(draft)
    registry.load_user_models()
    assert name not in set_models.trainable_models()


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
    assert "give the model another name" in str(refused.value)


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


# ── what a person typed under a change around it ─────────────────────────────────────────────────────────────────────
def test_a_typed_value_stays_under_other_units_and_an_untouched_proposal_does_not(models):
    """PRISM proposes afresh, once the model has other units, only while nobody has typed the value or a limit. What a
    person typed is noted as typed, whatever number it is; it stays, and so does its range, whether that followed the value
    or was typed; a range that followed goes on following, and is still told as PRISM's."""
    draft = _sound(_typed(variables=[_variable(drift="mu*x + F")], entry_points=[{**_FORCE, "unit": "pN"}])).filled
    for name, value in (("x_scale", 62.14), ("f_scale", 55.0)):
        draft.scales[name]["value"] = value
        model_draft.note_typed(draft, "scales", name, "value")
    draft.units = ("um", "s", "nN")
    changed = _sound(draft).filled
    assert changed.scales["x_scale"] == {"value": 62.14, "lo": 31.07, "hi": 124.28}
    assert changed.scales["f_scale"] == {"value": 55.0, "lo": 27.5, "hi": 110.0}
    assert changed.scales["t_scale"] == {"value": 0.01, "lo": 0.005, "hi": 0.02}, "PRISM's own proposal did not follow"
    changed.scales["x_scale"]["value"] = 5.0
    model_draft.note_typed(changed, "scales", "x_scale", "value")
    assert (changed.scales["x_scale"]["lo"], changed.scales["x_scale"]["hi"]) == (2.5, 10.0)
    assert "x_scale" in _said(read_draft(changed), "warn")
    changed.scales["t_scale"]["hi"] = 0.03                              # a range typed about PRISM's own value
    model_draft.note_typed(changed, "scales", "t_scale", "hi")
    changed.units = ("um", "ms", "nN")
    assert read_draft(changed).filled.scales["t_scale"] == {"value": 0.01, "lo": 0.005, "hi": 0.03}


def test_a_proposed_limit_is_a_number_a_person_would_write(models):
    """What is proposed about a typed value has no more digits than it needs: 0.8 less 1 is -0.2."""
    draft = read_draft(_typed()).filled
    for value, limits in ((0.8, (-0.2, 1.8)), (0.95, (-0.05, 1.95)), (14.1, (0.0, 28.2))):
        draft.params["mu"]["value"] = value
        model_draft.note_typed(draft, "params", "mu", "value")
        assert (draft.params["mu"]["lo"], draft.params["mu"]["hi"]) == limits
    draft.scales["x_scale"]["value"] = 62.14
    model_draft.note_typed(draft, "scales", "x_scale", "value")
    assert (draft.scales["x_scale"]["lo"], draft.scales["x_scale"]["hi"]) == (31.07, 124.28)


def test_a_limit_typed_as_it_stood_stays_when_the_value_moves(models):
    """A limit a person typed is theirs, though it is the number PRISM had proposed: the range follows the value no more, and
    is no longer told as PRISM's."""
    draft = _sound(_typed()).filled
    model_draft.note_typed(draft, "scales", "x_scale", "lo")
    draft.scales["x_scale"]["value"] = 12.0
    model_draft.note_typed(draft, "scales", "x_scale", "value")
    assert draft.scales["x_scale"] == {"value": 12.0, "lo": 5.0, "hi": 20.0}
    assert "x_scale" not in _said(read_draft(draft), "warn")


# ── the numbers of an experiment ─────────────────────────────────────────────────────────────────────────────────────
def _write_experiment(model, name, *, bench=False, **parts):
    """An experiment of ``model`` made of its default one, ``parts`` in place of its own."""
    first = model_store.load_user_model(config.model_file(model))["variables"][0]["name"]
    made = dataclasses.replace(experiments.default_experiment(model, first), name=name, **parts)
    folder = config.bench_experiments_folder(model) if bench else config.experiments_folder(model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(experiments.experiment_text(made), encoding="utf-8")


def _errors(draft) -> list:
    return [line for line in read_draft(draft).lines if line.kind == "err"]


def test_a_drives_unit_stays_while_an_experiment_gives_its_amplitudes_in_it(models):
    """An experiment gives an amplitude as a bare number in its drive's unit. In place, another unit is refused under that
    drive, naming every experiment that drives it, a bench one too, both units and the way out; so is a drive moved to the
    model's own scale, whose drives are in metres per second. The same unit spelled otherwise is no change."""
    folder = _owners(models)
    (folder / "experiments" / "bench").mkdir()
    shutil.copy(folder / "experiments" / "bench.json", folder / "experiments" / "bench" / "first.json")
    before = _held(folder)
    draft = open_draft(HAIR, "master_tier1")
    entry = draft.entry_points[0]
    for changed, now in (({**entry, "unit": "pN"}, "pN"), ({"name": "F"}, "m/s")):
        draft.entry_points = [changed]
        (line,) = _errors(draft)
        assert (line.field, line.row) == ("drive", 0), line
        for word in ("N", now, "development", "spontaneous-pair", "bench experiment first", "another name"):
            assert word in line.sentence, (word, line)
        with pytest.raises(Refusal) as refused:
            save_draft(draft)
        assert refused.value.field == "drive"
    assert _held(folder) == before
    draft.entry_points = [{**entry, "unit": "newton"}]
    assert not _errors(draft)
    shutil.rmtree(folder / "experiments")
    draft.entry_points = [{**entry, "unit": "pN"}]
    assert not _errors(draft), "no experiment drives it, and its unit was held"


def test_an_experiments_noise_and_offset_hold_the_units(models):
    """A noise or an offset is a bare number in the model's units, so an experiment that has one, a bench one too, is
    counted among the files the units stay for, and other units are refused in place, naming it. A noise of what has no
    scale is a pure number, and PRISM's own default experiment gives none: neither holds a unit."""
    name = save_draft(_typed())
    assert _sound(open_draft(name)).units_held == ""
    pure = (experiments.Channel("x", "x", "x_scale"), experiments.Channel("mu", "mu", None, 0.5, 0.05))
    family = dataclasses.replace(experiments.default_experiment(name, "x").family, keep={"x": 1.0, "mu": 1.0})
    _write_experiment(name, "pure", channels=pure, family=family)
    assert _sound(open_draft(name)).units_held == ""
    _write_experiment(name, "noisy", channels=(experiments.Channel("x", "x", "x_scale", 0.0, 2.0),))
    assert _sound(open_draft(name)).units_held.startswith("1 file holds numbers in these units")
    _write_experiment(name, "shifted", bench=True, channels=(experiments.Channel("x", "x", "x_scale", 3.0, 0.0),))
    draft = open_draft(name)
    assert _sound(draft).units_held.startswith("2 files hold numbers in these units")
    before = _held(models)
    draft.units = ("um", "ms", "pN")
    (line,) = _errors(draft)
    assert line.field == "units" and "another name" in line.sentence, line
    assert "experiments/noisy.json" in line.sentence and "experiments/bench/shifted.json" in line.sentence, line
    assert "pure" not in line.sentence and "default" not in line.sentence
    with pytest.raises(Refusal) as refused:
        save_draft(draft)
    assert refused.value.field == "units" and _held(models) == before


def test_a_drives_scale_keeps_its_unit_while_a_file_holds_numbers_in_it(models):
    """A noise of what is recorded in a drive's scale is a bare number in that scale's unit, though the experiment drives
    nothing; so are the numbers another bounds file and another cell give the scale. In place, a drive whose scale gets
    another unit is refused under that drive, naming each such file, both units and the way out. A unit of the same kind
    changes none of those numbers, and nothing is refused where no file has one."""
    drive = {"name": "F", "unit": "pN", "scale": "f_scale"}
    name = save_draft(_typed("NAMED", variables=[_variable(drift="k*x + F")], entry_points=[drive]))
    draft = open_draft(name)
    draft.entry_points = [{**drive, "unit": "nm"}]
    draft.scales["f_scale"] = {"value": 1.5, "lo": 0.5, "hi": 3.0}
    assert not _errors(draft)
    _write_experiment(name, "still", channels=(experiments.Channel("x", "k*x", "f_scale", 0.0, 0.0),))
    assert not _errors(draft), "a noise of 0 is 0 in any unit"
    _write_experiment(name, "quiet", channels=(experiments.Channel("x", "k*x", "f_scale", 0.0, 2.0),))
    before = _held(models)
    (line,) = _errors(draft)
    assert (line.field, line.row) == ("drive", 0), line
    for word in ("the experiment quiet", "in pN", "in nm", "another name"):
        assert word in line.sentence, (word, line)
    assert "still" not in line.sentence
    with pytest.raises(Refusal) as refused:
        save_draft(draft)
    assert refused.value.field == "drive" and _held(models) == before
    draft.entry_points = [{**drive, "unit": "nN"}]
    assert not _errors(draft)

    shutil.rmtree(config.experiments_folder(name))
    scales = {"x_scale": (5.0, 20.0), "t_scale": (5.0, 20.0), "f_scale": (10.0, 40.0)}
    (config.bounds_folder(name) / "wide.json").write_text(
        input_files.bounds_text({"k": (0.0, 2.0), "d0": (0.0, 2.0)}, scales, {}), encoding="utf-8")
    (config.cells_folder(name) / "strong.json").write_text(input_files.cell_text(
        {"x_init": 0.1}, {"k": 1.0, "d0": 1.0}, {"x_scale": 10.0, "t_scale": 10.0, "f_scale": 30.0}, {}), encoding="utf-8")
    draft.entry_points = [{**drive, "unit": "nm"}]
    (line,) = _errors(draft)
    assert "the bounds file wide" in line.sentence and "the cell strong" in line.sentence, line


def test_a_drive_divided_by_what_another_was_worked_out_from_is_refused_in_words(models):
    """A new drive on the model's temperature, given in pN, where a cell gives the temperature in K: refused under that
    drive, with the unit the scale had, for no drive gave it one."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    draft.entry_points = [{"name": "F", "unit": "pN", "scale": "T"}]
    (line,) = [line for line in _errors(draft) if "T was in" in line.sentence]
    assert (line.field, line.row) == ("drive", 0) and "T was in K and is now in pN" in line.sentence, line
    assert "Divide F by another scale" in line.sentence, line


def test_a_copy_takes_no_experiment_whose_numbers_would_mean_something_else(models):
    """A copy may have other units. An experiment that gives a drive's amplitude in another unit than the copy's, or a
    noise in one, is not copied, and is named with why; one that holds no such number is."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    draft.name = "INPICO"
    draft.entry_points[0]["unit"] = "pN"
    warned = _said(_sound(draft), "warn")
    assert "The experiment development is not copied. It gives F's amplitude in N, and F is now given in pN." in warned
    save_draft(draft)
    assert [path.name for path in config.experiments_folder("INPICO").iterdir()] == ["default.json"]

    name = save_draft(_typed())
    _write_experiment(name, "noisy", channels=(experiments.Channel("x", "x", "x_scale", 0.0, 2.0),))
    _write_experiment(name, "quiet")
    draft = open_draft(name)
    draft.name, draft.units = "INMICRO", ("um", "ms", "pN")
    warned = _said(_sound(draft), "warn")
    assert "The experiment noisy is not copied. It gives the noise of x in nm, and x_scale is now in um." in warned
    save_draft(draft)
    assert {path.stem for path in config.experiments_folder("INMICRO").iterdir()} == {"default", "quiet"}
    draft.name, draft.units = "INNANO", ("nanometer", "ms", "nN")       # its force alone is another, which x has not
    save_draft(draft)
    assert "noisy" in {path.stem for path in config.experiments_folder("INNANO").iterdir()}


# ── a scale the ranges shown do not give ─────────────────────────────────────────────────────────────────────────────
def _with_and_without_t(models) -> str:
    """A small driven model whose file gives T = 300, 280 to 310, saved with the ranges ``warm``, which give it, and with a
    bounds file ``cold``, which does not."""
    draft = _typed("DRIVEN", variables=[_variable(drift="k*x + F")], entry_points=[_DERIVED], ranges="warm",
                   scales={"T": {"value": 300.0, "lo": 280.0, "hi": 310.0}})
    name = save_draft(draft)
    text = input_files.bounds_text({"k": (0.0, 2.0), "d0": (0.0, 2.0)}, {"x_scale": (5.0, 20.0), "t_scale": (5.0, 20.0)}, {})
    (config.bounds_folder(name) / "cold.json").write_text(text, encoding="utf-8")
    return name


def _rescale(name) -> dict:
    return json.loads(config.model_file(name).read_text(encoding="utf-8"))["rescale"]


def test_a_scale_the_ranges_lack_stays_in_the_model_file(models):
    """Ranges that do not give the temperature show the model file's usual value of it and no limits. Another number
    changed under them and saved leaves the temperature in the model file, and out of the bounds file and the cell; nothing
    says that it is not used. Its usual value typed there is kept with the range the model file gives it, and one outside
    that range is refused under its row."""
    name = _with_and_without_t(models)
    draft = open_draft(name, "cold")
    assert draft.scales["T"] == {"value": 300.0, "lo": None, "hi": None}
    draft.params["k"]["value"] = 1.5
    said = _said(_sound(draft))
    assert "nothing here uses" not in said and "do not give T" in said, said
    assert "A bounds file written by hand may give a range of f_scale in place of T." in said, said
    save_draft(draft)
    whole = {"value": 300.0, "lo": 280.0, "hi": 310.0, "unit": "K"}
    assert _rescale(name)["T"] == whole
    assert "T" not in file_manager.parse_bounds_file(config.bounds_folder(name) / "cold.json")[1]
    assert "T" not in file_manager.parse_values_file(config.cells_folder(name) / "cold.json")[2]
    assert open_draft(name, "warm").scales["T"] == {"value": 300.0, "lo": 280.0, "hi": 310.0}

    draft = open_draft(name, "cold")
    draft.scales["T"]["value"] = 301.5
    save_draft(draft)
    assert _rescale(name)["T"] == {**whole, "value": 301.5}
    for value, word in ((400.0, "280 to 310"), (None, "usual value")):
        draft = open_draft(name, "cold")
        draft.scales["T"]["value"] = value
        (line,) = _errors(draft)
        assert (line.field, line.row, line.part) == ("scale", "T", "value") and word in line.sentence, line


def test_a_scale_leaves_the_model_file_with_the_equations_that_declare_it(models):
    """A drive taken away takes its scale out of the model file, and the page says that nothing uses it."""
    name = _with_and_without_t(models)
    draft = open_draft(name, "cold")
    draft.variables, draft.entry_points = [_variable(drift="k*x")], []
    assert "T, which nothing here uses" in _said(_sound(draft), "warn")
    save_draft(draft)
    assert list(_rescale(name)) == ["x_scale", "t_scale"]


def test_a_scale_that_is_worked_out_now_is_not_called_unused(models):
    """A drive whose scale had numbers and is now an expression still uses that scale: a save leaves its numbers out, and
    the page says why, for "nothing here uses it" would be untrue."""
    drive = {"name": "F", "unit": "pN", "scale": "f_scale"}
    name = save_draft(Draft(name="NAMED", variables=[_variable(drift="k*x + F")], entry_points=[drive]))
    draft = open_draft(name)
    draft.entry_points = [{**drive, "derived": {"expr": "k*k_B*T/x_scale", "inputs": {"T": "K"}}}]
    said = _said(read_draft(draft), "warn")
    assert "f_scale is worked out now, so a save leaves out the numbers the files of NAMED give it." in said, said
    assert "nothing here uses" not in said, said


def test_a_typed_usual_value_stays_when_other_ranges_are_shown(models):
    """A usual value a person typed stays through ranges that do not give the scale, and back; one that PRISM proposed, the
    middle of a range, does not stand in for one there."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    assert model_draft.with_ranges(draft, "master_spont").scales["T"] == {"value": None, "lo": None, "hi": None}
    draft.scales["T"]["value"] = 301.5
    away = model_draft.with_ranges(draft, "master_spont")
    assert away.scales["T"] == {"value": 301.5, "lo": None, "hi": None}
    said = _said(read_draft(dataclasses.replace(away, ranges="mine")))
    assert "T has a usual value and no range" in said, said
    for over in (away, model_draft.with_ranges(draft, "master")):
        assert model_draft.with_ranges(over, "master_tier1").scales["T"] == {"value": 301.5, "lo": 280.0, "hi": 310.0}


def test_a_typed_usual_value_that_is_the_middle_of_the_range_is_a_typed_one(models):
    """A usual value typed as the very number PRISM showed, the middle of a range, stays through other ranges like any
    other."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    assert draft.scales["T"]["value"] == 295.0
    model_draft.note_typed(draft, "scales", "T", "value")
    assert "T" not in _said(_sound(draft), "warn")
    away = model_draft.with_ranges(draft, "master_spont")
    assert away.scales["T"] == {"value": 295.0, "lo": None, "hi": None}
    assert model_draft.with_ranges(away, "master_tier1").scales["T"] == {"value": 295.0, "lo": 280.0, "hi": 310.0}


def test_other_ranges_are_not_taken_in_other_units(models):
    """Another bounds file's numbers are in the units of the model's files. Where the draft has others, or a drive's scale
    another, that file is refused by name, with both units and the way out; spelled otherwise, a unit is no other."""
    name = _with_and_without_t(models)
    draft = open_draft(name, "warm")
    draft.name, draft.units = "INMICRO", ("um", "ms", "pN")
    with pytest.raises(Refusal) as refused:
        model_draft.with_ranges(draft, "cold")
    for word in ("cold", "nm ms pN", "um ms pN", "Put the units back", "then change the units"):
        assert word in refused.value.message, (word, refused.value.message)
    draft.units = ("nanometer", "ms", "pN")
    assert model_draft.with_ranges(draft, "cold").scales["x_scale"]["lo"] == 5.0

    text = input_files.bounds_text({"k": (0.0, 2.0), "d0": (0.0, 2.0)},
                                   {"x_scale": (5.0, 20.0), "t_scale": (5.0, 20.0), "f_scale": (10.0, 40.0)}, {})
    (config.bounds_folder(name) / "own.json").write_text(text, encoding="utf-8")
    draft.entry_points = [{"name": "F", "unit": "nm", "scale": "f_scale"}]
    with pytest.raises(Refusal) as refused:
        model_draft.with_ranges(draft, "own")
    for word in ("own", "f_scale in pN", "now in nm"):
        assert word in refused.value.message, (word, refused.value.message)
    for half_typed in ({"name": "F", "scale": "f_scale"}, {"name": "F", "unit": "", "scale": "f_scale"}):
        draft.entry_points = [half_typed]
        with pytest.raises(Refusal) as refused:
            model_draft.with_ranges(draft, "own")
        assert "f_scale in pN, and f_scale has no unit now" in refused.value.message, refused.value.message


def test_ranges_added_alone_say_nothing_of_a_cell_or_the_model_file(models):
    """Ranges alone are one bounds file: no line speaks of a cell, nor of what the model file keeps."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    draft.scales["T"]["value"] = 300.0
    save_draft(draft)
    assert "the model file keeps T" in _said(_sound(open_draft(HAIR, "master")))
    _use(HAIR)
    draft = open_draft(HAIR, "master")
    draft.ranges = "narrow"
    said = _said(_sound(draft))
    assert "bounds/narrow.json" in said and "cell" not in said and "keeps" not in said, said


def _two_drives_from_one_t() -> str:
    """A model with two drives, each divided by a scale worked out from T, whose file gives T and the first of the two; with
    a bounds file ``both`` that gives the two scales themselves."""
    pull = {**_DERIVED, "unit": "pN"}
    push = {**pull, "name": "G", "scale": "g_scale"}
    doc = model_store.load_user_model(config.model_file(save_draft(_typed(
        "TWODRIVES", variables=[_variable(drift="k*x + F + G")], entry_points=[pull, push]))))
    doc["rescale"]["f_scale"] = {"value": 20.0, "lo": 10.0, "hi": 40.0, "unit": "pN"}
    model_store.save_user_model(doc, units=("nm", "ms", "pN"))
    scales = {"x_scale": (5.0, 20.0), "t_scale": (5.0, 20.0), "f_scale": (10.0, 40.0), "g_scale": (1.0, 4.0)}
    (config.bounds_folder("TWODRIVES") / "both.json").write_text(
        input_files.bounds_text({"k": (0.0, 2.0), "d0": (0.0, 2.0)}, scales, {}), encoding="utf-8")
    return "TWODRIVES"


def test_two_drives_worked_out_from_one_scale_leave_the_model_file_what_it_had(models):
    """The model file gives T and the scale of one of the two drives worked out from it, since the other still reads T.
    Ranges that give both drives' scales take neither out of it: the second's numbers go with the ranges alone. With the
    second drive gone the file cannot give both, and the line says which one leaves it."""
    name = _two_drives_from_one_t()
    assert list(_rescale(name)) == ["x_scale", "t_scale", "T", "f_scale"]
    draft = open_draft(name, "both")
    draft.params["k"]["value"] = 1.5
    said = _said(_sound(draft), "warn")
    assert "The numbers of g_scale go to the bounds file and the cell alone: the model file keeps T" in said, said
    assert "numbers of f_scale" not in said and "leaves it" not in said, said
    save_draft(draft)
    assert set(_rescale(name)) == {"x_scale", "t_scale", "T", "f_scale"}
    held = file_manager.parse_bounds_file(config.bounds_folder(name) / "both.json")[1]
    assert set(held) == {"x_scale", "t_scale", "f_scale", "g_scale"}

    draft = open_draft(name, "both")
    draft.variables, draft.entry_points = [_variable(drift="k*x + F")], draft.entry_points[:1]
    said = _said(_sound(draft), "warn")
    assert "The numbers of f_scale go to the bounds file and the cell alone: the model file keeps T" in said, said
    assert "so f_scale leaves it" in said, said
    save_draft(draft)
    assert set(_rescale(name)) == {"x_scale", "t_scale", "T"}


def test_no_ranges_of_the_owners_take_a_scale_out_of_the_model_file(models):
    """Each of the owner's bounds files is opened in turn, one usual value changed, and saved: no scale the model file gave
    goes. A file that ranges the drive's scale itself has its numbers in the bounds file and the cell alone while the
    model file gives the temperature it is worked out from, which is said; and the other way round."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    draft.scales["T"]["value"] = 300.0
    save_draft(draft)
    for at, ranges in enumerate(("master", "master_spont", "master_tier1", "master")):
        before = _rescale(HAIR)
        draft = open_draft(HAIR, ranges)
        draft.params["k"]["value"] = 0.5 + at / 10
        draft.ranges = "mine" if ranges == "master_spont" else ranges
        said = _said(_sound(draft), "warn")
        assert ("the model file keeps T" in said) == (ranges == "master"), (ranges, said)
        save_draft(draft)
        assert _rescale(HAIR) == before and before["T"]["value"] == 300.0, ranges
        assert json.loads(config.model_file(HAIR).read_text(encoding="utf-8"))["params"]["k"]["value"] == 0.5 + at / 10
    cell = file_manager.parse_values_file(config.cells_folder(HAIR) / "master.json")
    assert cell[2]["f_scale"] == 500.5 and "T" not in cell[2]


def test_a_model_file_that_gives_a_drives_scale_itself_keeps_it(models):
    """The other way round: saved first with ranges of the drive's own scale, the model file gives that one, and the
    temperature of other ranges goes to their bounds file and cell alone, which is said."""
    _owners(models)
    draft = open_draft(HAIR, "master")
    draft.params["k"]["value"] = 0.7
    save_draft(draft)
    assert set(_rescale(HAIR)) == {"x_scale", "t_scale", "f_scale"}
    draft = open_draft(HAIR, "master_tier1")
    draft.scales["T"]["value"] = 301.5
    assert "the model file keeps f_scale" in _said(_sound(draft), "warn")
    save_draft(draft)
    assert set(_rescale(HAIR)) == {"x_scale", "t_scale", "f_scale"}
    assert file_manager.parse_values_file(config.cells_folder(HAIR) / "master_tier1.json")[2]["T"] == 301.5


# ── the cell of a copy ───────────────────────────────────────────────────────────────────────────────────────────────
def _read_together(name, ranges) -> None:
    """The bounds file and the cell ``ranges`` of the model ``name`` read as a run reads them: refused where the cell lacks
    what the bounds file gives, or is outside it."""
    registry.load_user_models()
    names = model_store.compile_model(model_store.load_user_model(config.model_file(name))).param_names
    bounds, cell = (str(input_files.named(folder(name), ranges, "ranges"))
                    for folder in (config.bounds_folder, config.cells_folder))
    cfg = cli.make_sim_config(name, names, True, bounds, hw=config.cpu_device())
    cli.load_and_validate_gt(cfg, cell)


def test_a_copy_takes_the_cell_a_person_wrote_as_it_is(models):
    """The cell of the ranges shown, typed by hand, goes with a copy byte for byte: every start, parameter, scale and drive
    it has, in the format it is in. The lines say so, and count the cells that stay with the original."""
    folder = _owners(models)
    before = _held(folder)
    draft = open_draft(HAIR, "master_spont")
    draft.name = "COPYONE"
    draft.params["k"]["value"] = 0.7
    said = _said(_sound(draft), "ok")
    assert "The copy takes the cell master_spont as it is, and it holds other numbers than this page: k 0.8, not 0.7." in \
        _said(read_draft(draft), "warn")
    assert "cells/master_spont.txt" in said and "the cell master_spont as it is" in said, said
    assert "2 other bounds files" in said and "3 other cells" in said, said
    save_draft(draft)
    cells = config.cells_folder("COPYONE")
    assert [path.name for path in cells.iterdir()] == ["master_spont.txt"]
    assert (cells / "master_spont.txt").read_bytes() == before["cells/master_spont.txt"]
    held = file_manager.parse_values_file(cells / "master_spont.txt")
    assert list(held[0].values()) == [-0.11, -1.32, 0.5] and held[2]["f_scale"] == 10 and list(held[3].values()) == [0] * 4
    assert _held(folder) == before
    _read_together("COPYONE", "master_spont")


def test_what_the_cell_gives_otherwise_is_told_and_its_starts_are_not(models):
    """A person's cell goes with a copy as it is, so each usual value the page has otherwise is named, a few by name and the
    rest by number, and equal numbers are not. No run reads a cell's starts, so none is named, and none stops a save of the
    model, whose person's cell stays as it is."""
    _owners(models)
    draft = open_draft(HAIR, "master_spont")
    draft.name = "COPYSTART"
    for at, start in enumerate((-0.11, -1.32, 0.5)):
        draft.variables[at]["init"] = start
    assert "other numbers" not in _said(_sound(draft))
    draft.variables[0]["init"] = 0.9
    draft.variables[1]["init"] = {"draw": "uniform", "lo": -2.0, "hi": 0.0}
    draft.variables[2]["init"] = {"draw": "uniform", "lo": 0.6, "hi": 0.9}
    assert "other numbers" not in _said(_sound(draft))
    for one in ("k", "n", "beta", "s", "lam", "tau"):
        draft.params[one]["value"] *= 1.01
    said = _said(_sound(draft), "warn")
    assert "than this page: k " in said and "and 2 more numbers." in said and "start" not in said, said
    held = _held(config.cells_folder(HAIR))
    draft = open_draft(HAIR, "master_spont")
    draft.variables[0]["init"] = 0.9
    _sound(draft)
    assert save_draft(draft) == HAIR and _held(config.cells_folder(HAIR)) == held
    assert open_draft(HAIR, "master_spont").variables[0]["init"] == 0.9


def _give_t(draft):
    draft.scales["T"] = {"value": 300.0, "lo": 280.0, "hi": 310.0}


def _give_f_in_nm(draft):
    draft.entry_points = [{"name": "F", "unit": "nm", "scale": "f_scale"}]
    draft.scales["f_scale"] = {"value": 8.0, "lo": 5.0, "hi": 20.0}


def _give_k_another_range(draft):
    draft.params["k"].update(value=2.0, lo=1.0, hi=5.0)


@pytest.mark.parametrize("ranges, change, why", [
    ("master_spont", _give_t, "It gives no value for T"),
    ("master_spont", _give_f_in_nm, "f_scale in pN, and f_scale is now in nm"),
    ("master_spont", _give_k_another_range, "It gives k as 0.8, outside its range here, 1 to 5"),
    ("master", lambda draft: None, "It gives no value for amp, freq, phase and offset")])
def test_a_cell_the_copys_ranges_cannot_be_used_with_is_made_anew_and_named(ranges, change, why, models):
    """A run reads a bounds file and a cell together, and refuses a cell that lacks a scale or a drive the bounds file gives,
    or lies outside it. A copy never has such a pair: its cell is made from the usual values, and the page says why. A
    scale that has another unit in the copy is no value of it either."""
    folder = _owners(models)
    if ranges == "master":                                              # a person's cell of these ranges, without its drives
        text = (folder / "cells" / "master_spont.txt").read_text(encoding="utf-8")
        (folder / "cells" / "master.txt").write_text(text.split("# Forcing")[0], encoding="utf-8")
    draft = open_draft(HAIR, ranges)
    draft.name = "COPYFIT"
    change(draft)
    warned = [line for line in _said(_sound(draft), "warn").splitlines() if line.startswith("The cell")]
    assert len(warned) == 1 and f"The cell {ranges} does not fit" in warned[0] and why in warned[0], warned
    save_draft(draft)
    assert [path.name for path in config.cells_folder("COPYFIT").iterdir()] == [f"{ranges}.json"]
    _read_together("COPYFIT", ranges)


@pytest.mark.parametrize("change, why", [
    ({"drift": "-(x_gs + k*x) - q*x + F"}, "q"), ({"name": "z"}, "z"), ({"units": ("um", "ms", "pN")}, "um")])
def test_a_cell_that_does_not_fit_a_copy_is_made_anew_and_named(change, why, models):
    """A cell without a value for a parameter the copy has, with the starts of other variables, or in other units is not
    the copy's: its own is made from the usual values, and the page names the one it does not take, with why."""
    _owners(models)
    draft = open_draft(HAIR, "master_spont")
    draft.name, draft.units = "COPYTWO", change.pop("units", draft.units)
    if "name" in change:                                                # x goes by z everywhere
        for row in (*draft.variables, *draft.intermediates):
            for key in ("drift", "D", "expr"):
                if key in row:
                    row[key] = " ".join("z" if one == "x" else one for one in _pieces(row[key]))
    draft.variables[0].update(change)
    warned = [line for line in _said(_sound(draft), "warn").splitlines() if "cell" in line]
    assert len(warned) == 1 and "The cell master_spont does not fit" in warned[0] and why in warned[0], warned
    save_draft(draft)
    assert [path.name for path in config.cells_folder("COPYTWO").iterdir()] == ["master_spont.json"]


def _pieces(text) -> list:
    return re.findall(r"\w+|\W", text)


def test_a_cell_prism_wrote_is_made_from_the_copys_own_values(models):
    """A cell that is PRISM's own text, which nobody changed, is written for the copy from what the page shows; nothing is
    said of it. Changed by hand since, it is a person's, and goes as it is."""
    name = save_draft(_typed())
    file = config.cells_folder(name) / "default.json"
    draft = open_draft(name)
    draft.name = "COPYOWN"
    draft.params["mu"]["value"] = 1.5
    assert "cell default" not in _said(_sound(draft))
    save_draft(draft)
    assert file_manager.parse_values_file(config.cells_folder("COPYOWN") / "default.json")[1]["mu"] == 1.5
    file.write_text(file.read_text(encoding="utf-8").replace('"mu": 1.0', '"mu": 1.25'), encoding="utf-8")
    draft.name = "COPYTHEIRS"
    save_draft(draft)
    assert (config.cells_folder("COPYTHEIRS") / "default.json").read_bytes() == file.read_bytes()


# ── the page's own words ─────────────────────────────────────────────────────────────────────────────────────────────
_BROKEN_BOUNDS = {
    "entry": '{"parameters": {"mu": [1], "d0": [0, 1]}, "scales": {"x_scale": [1, 2], "t_scale": [1, 2]}}',
    "word": '{"parameters": {"mu": ["a", 2], "d0": [0, 1]}, "scales": {"x_scale": [1, 2], "t_scale": [1, 2]}}',
    "null": '{"parameters": null, "scales": {}}', "list": '[1, 2]', "missing": '{"parameters": {"mu": [0, 1]}}',
    "misspelt": '{"paramters": {}, "scales": {}}', "twice": '{"parameters": {}, "parameters": {}, "scales": {}}',
    "both": '{"parameters": {"mu": [0, 1], "x_scale": [1, 2]}, "scales": {"x_scale": [1, 2]}}',
    "stamp": '{"parameters": {}, "scales": {}, "written_by_prism": "a", "written_by_prism": "b"}',
    "comma": '{"parameters": {"mu": [0, 1],}, "scales": {}}', "empty": "", "words": "not json",
    "name": '{"parameters": {"m u": [0, 1]}, "scales": {}}',
    "crossed": '{"parameters": {"mu": [3, 2], "d0": [0, 1]}, "scales": {"x_scale": [1, 2], "t_scale": [1, 2]}}',
    "other": '{"parameters": {"nu": [1, 2]}, "scales": {"x_scale": [1, 2], "t_scale": [1, 2]}}',
    "timeless": '{"parameters": {"mu": [1, 2], "d0": [0, 1]}, "scales": {"x_scale": [1, 2]}}',
    "slow": '{"parameters": {"mu": [1, 2], "d0": [0, 1]}, "scales": {"x_scale": [1, 2], "t_scale": [1, 1e9]}}',
    "zero": '{"parameters": {"mu": [1, 2], "d0": [0, 1]}, "scales": {"x_scale": [0, 2], "t_scale": [1, 2]}}'}


def test_what_no_longer_fits_is_said_in_the_pages_words(models):
    """Whatever is wrong with another bounds file or an experiment, what the page says of it names the parts of a model as
    the page does: no channel, no key of a file, no type of Python's and no number of the system's."""
    name = save_draft(_typed(variables=[_variable(), _variable("y", "x - k*y", "0", 0.0)], ranges="first"))
    for stem, text in _BROKEN_BOUNDS.items():
        (config.bounds_folder(name) / f"{stem}.json").write_text(text, encoding="utf-8")
    (config.bounds_folder(name) / "bytes.txt").write_bytes(b"\xff\xfe\x00")
    (config.bounds_folder(name) / "line.txt").write_text("# Non-dimensional Parameters\nmu 1 2\n", encoding="utf-8")
    recorded = {"gone": "y", "partly": "x - y", "scaled": "x*x_scale", "called": "foo(x)", "unread": "x +"}
    for stem, expr in recorded.items():
        _write_experiment(name, stem, channels=(experiments.Channel("x", expr, "x_scale"),))
    draft = open_draft(name, "first")
    draft.variables = [_variable()]
    said = [line.sentence for line in read_draft(draft).lines if "no longer fits" in line.sentence]
    named = {stem for stem in (*_BROKEN_BOUNDS, *recorded, "bytes", "line") if any(f" {stem} no longer" in one for one in said)}
    assert named == {*_BROKEN_BOUNDS, *recorded, "bytes", "line"}
    for sentence in said:
        for word in ("hannel", "rescale", "'parameters'", "'scales'", "'drives'", "written_by_prism", "NoneType",
                     "Error", "class '", "codec", "Errno", "ntermediate", "ntry point", "Expecting", "  ", ".."):
            assert word not in sentence, sentence
    told = "\n".join(said)
    assert f"The experiment gone no longer fits. It records y, which {name} does not have." in told, told
    assert f"The experiment partly no longer fits. It records x - y, and {name} has no y." in told, told
    assert all(re.search(r"\. The file stays as it is, and a run with it is refused: change it in the model's folder, or "
                         r"delete it there\.$", sentence) for sentence in said), told
    assert "two limits belong here" in told and "at mu:" in told, told
    for stem in _BROKEN_BOUNDS:                                         # and so when one of them is opened
        opened = read_draft(open_draft(name, stem))
        for word in ("'parameters'", "'scales'", "'drives'", "written_by_prism", "Expecting"):
            assert word not in _said(opened), _said(opened)


@pytest.mark.parametrize("drift, said", [
    ("I*x", "I cannot be used here"), ("t*x", "t cannot be used here"), ("x + 1/0", "divides by 0"),
    ("sqrt(-1)*x", "no value"), ("x//2", "more than an equation"), ("x_scale*x", "the model's length scale"),
    ("mu*x + f_scale + F", "f_scale is what F is divided by"), ("x + 9^9^9", "9^9^9 is past"),
])
def test_an_equation_the_reader_refuses_is_told_in_plain_words(drift, said, models):
    """What the reader of equations says in words of its own is said in the page's, under the row it is about."""
    force = {"entry_points": [{**_FORCE, "unit": "pN"}]} if "F" in drift else {}
    draft = _typed(variables=[_variable("y", "-y", "0", 0.0), _variable(drift=drift)], **force)
    (line,) = _errors(draft)
    assert (line.field, line.row) == ("equation", 1) and said in line.sentence, line
    for word in ("symbol", "construct", "zoo", "[", "parameters'", "entry"):
        assert word not in line.sentence, line


@pytest.mark.parametrize("drift, said", [
    ("-lambda*x", "lambda is a word Python keeps for itself, so it cannot be a name here. Give it another name, such as "
                  "lambda_1."),
    ("ln(x)", "ln is no function PRISM has. It has abs, acos, "), ("max(x,0)", "max is no function PRISM has. "),
    ("-mu*Heaviside (x)", "Heaviside is no function PRISM has. "), ("mu(x - 1)", "To multiply by what the brackets hold, type *"),
    ("\u2212mu*x", "The equation of x holds \u2212, which cannot be read. Type - in its place."),
    ("mu\u00b7x", "The equation of x holds \u00b7, which cannot be read. Type * in its place."),
    ("mu*x\u00b2", "Type ^2 in its place."), ("mu*[x - 1]", "The equation of x holds [, which cannot be read. Type ( in"),
    ("x = mu", "The equation of x holds =, which cannot be read. Only names, numbers and")])
def test_the_advice_on_a_text_that_cannot_be_read_fits_the_text(drift, said, models):
    """A word that cannot be a name, a function PRISM does not have and a character that only looks like one an equation holds
    are each named, with what to type; none is told as a bracket left open. So in a noise and a named expression."""
    (line,) = _errors(_typed(variables=[_variable(drift=drift)]))
    assert (line.field, line.row) == ("equation", 0) and said in line.sentence and "not closed" not in line.sentence, line
    (line,) = _errors(_typed(variables=[_variable(noise=drift)]))
    assert (line.field, line.row, line.part) == ("equation", 0, "noise")
    (line,) = _errors(_typed(variables=[_variable(drift="mu*x + a")], intermediates=[{"name": "a", "expr": drift}]))
    assert (line.field, line.row) == ("expression", 0) and said.split(" holds")[0].replace(
        "The equation of x", "The named expression a") in line.sentence, line


@pytest.mark.parametrize("name", ["lambda", "in", "x_scale", "t_scale"])
def test_a_name_no_experiment_could_record_is_refused_under_its_row(name, models):
    """The reader of the equations takes them as a variable's name, and no experiment that records the variable can be read:
    refused with the row they stand in, so that no model is saved that its own default experiment does not fit."""
    (line,) = _errors(_typed(variables=[_variable(name, "-mu*y", "0", 0.0), _variable("y", "-mu*y", "0", 0.0)]))
    assert (line.field, line.row, line.part) == ("equation", 0, "name") and line.sentence.startswith(f"{name} is "), line
    (line,) = _errors(_typed(intermediates=[{"name": name, "expr": "mu"}]))
    assert (line.field, line.row) == ("expression", 0) and line.sentence.startswith(f"{name} is "), line


def test_a_persons_own_names_stay_in_a_sentence_put_in_the_pages_words(models):
    """A parameter may be called drift, drift0 or intermediate: the words for a model's parts are put in the page's, and a
    person's own names stay what they are, in quotes and out of them."""
    words = model_draft.in_page_words
    for name in ("drift", "drift0", "drift_x", "intermediate"):
        assert words(f"The parameter '{name}' has no range") == f"The parameter '{name}' has no range"
        said = words(f"The bounds file 'a.json' cannot be read at '{name}' under 'parameters': two limits belong here.")
        assert said == f"The bounds file 'a.json' cannot be read at {name}: two limits belong here."
        said = words(f"It gives no limits for k and {name}, which the equations of OWN name.")
        assert f"for k and {name}, which" in said
        assert words(f"d{name}/dt: unsupported construct 'x - {name}'.") == (
            f"The equation of {name}: x - {name} is more than an equation can hold.")
    assert words("Entry point 'F' appears in no drift; a drive enters the model only where a drift names its entry point."
                 ) == "The drive 'F' appears in no equation; a drive enters the model only where an equation names its drive."
    name = save_draft(_typed(variables=[_variable(drift="drift*x")], ranges="first"))
    draft = open_draft(name)
    draft.ranges = "second"
    save_draft(draft)
    draft = open_draft(name, "second")
    draft.variables = [_variable(drift="drift*x - drift0*x^3")]
    assert "It gives no limits for drift0, which" in _said(_sound(draft), "warn")


@pytest.mark.parametrize("unit", ("9^9^9", "nm^9^9^9", "N*10**10**10"))
def test_a_unit_with_a_power_too_large_to_work_out_is_no_unit(models, unit):
    """The unit fields take any text, and the reader of units works a power of whole numbers out to its last digit, as that
    of the equations does: such a text is refused as no unit before it is asked, wherever a unit is given."""
    begun = time.perf_counter()
    drive = {"name": "F", "unit": unit, "scale": "f_scale"}
    line, = _errors(Draft(name="own", variables=[_variable(drift="k*x + F")], entry_points=[drive]))
    assert (line.field, line.row, line.sentence) == ("drive", 0, f"F is given in {unit}, which is no unit.")
    line, = _errors(Draft(name="own", variables=[_variable(drift="k*x")], units=(unit, "ms", "")))
    assert (line.field, line.sentence) == ("units", f"{unit} is no unit of length.")
    assert time.perf_counter() - begun < 5.0


@pytest.mark.parametrize("expr, said", [
    ("k*k_B*T", "k*k_B*T does not come out in N"), ("k_B*T/x_scale + T", "do not work out"),
    ("exp(T)*k_B*T/x_scale", "do not work out"), ("k*k_B*T/x_scale + t", "t cannot be used here"),
    ("k*k_B*T/x_scale^x_scale", "do not work out")])
def test_a_drives_expression_whose_units_do_not_work_out_is_told_in_plain_words(expr, said, models):
    """No dimension in brackets: the sentence says that the units do not work out to the drive's own."""
    entry = {**_FORCE, "derived": {"expr": expr, "inputs": {"T": "K"}}}
    (line,) = _errors(_typed(variables=[_variable(drift="k*x + F")], entry_points=[entry]))
    assert (line.field, line.row) == ("drive", 0) and said in line.sentence, line
    assert "[" not in line.sentence and "dimension" not in line.sentence, line


@pytest.mark.parametrize("drift, said", [
    ("exp(1000)*x", "goes past the largest number"), ("asin(2)*x", "has no value")])
def test_a_trial_that_cannot_be_run_says_why_in_plain_words(drift, said, models):
    """The exception of a trial is Python's; what the page says is not."""
    (line,) = _errors(_typed(variables=[_variable(drift=drift)]))
    assert "100 steps" in line.sentence and said in line.sentence, line
    for word in ("math", "domain", "range error", "Error"):
        assert word not in line.sentence, line


def test_a_trial_that_does_not_stay_finite_names_the_step_first(models):
    """The hair bundle typed with its own numbers, the ranges left to PRISM, does not stay finite, for the upper limit of
    t_scale, 7.46 ms, makes the step long. The line says what the step is and that a higher limit makes it finer, before
    the equations, the usual values and the starts, all three right here; and nothing is said of the files a save would
    write. With a higher limit it runs."""
    draft = _hair_bundle()
    draft.scales["t_scale"].update(lo=1.865, hi=7.46)
    reading = read_draft(draft)
    (line,) = [line for line in reading.lines if line.kind == "err"]
    assert re.fullmatch(
        r"A trial of 100 steps does not stay finite: c is no number any more after step \d+\. Its step is the longest a run "
        r"takes, 1 ms over the upper limit of t_scale, and a higher limit makes it finer: try that first\. Then look at the "
        r"equations, the usual values and the starts\.", line.sentence), line
    assert "A save" not in _said(reading) and "finest" not in _said(reading)
    draft.scales["t_scale"]["hi"] = 40.0
    said = _said(_sound(draft), "ok")
    assert "at the longest step a run takes stays finite" in said and "finest" not in said and "A save writes" in said
    assert "A recording measures x, unless the experiment says otherwise." in said      # the owner's own records c too


def test_a_slow_model_is_judged_at_the_longest_frames_of_its_experiments(models, monkeypatch):
    """A time scale whose upper limit is too long to simulate at the model's frames stops no save: it is said under
    Attention, with both numbers and what lifts it, judged at 1 ms for a model with no experiment, and else at the longest
    interval its experiments have, a bench one's too. The trial steps at that interval, and says so where it fails."""
    from core.Models import stepping
    steps, real = [], stepping.integrate
    monkeypatch.setattr(stepping, "integrate", lambda compiled, starts, params, count, dt, **how: (
        steps.append(dt), real(compiled, starts, params, count, dt, **how))[1])
    slow = {"t_scale": {"value": 1000.0, "lo": 500.0, "hi": 4000.0}}
    draft = _typed(scales=slow, ranges="first")
    reading = _sound(draft)
    assert ("At frames 1 ms apart the upper limit of t_scale must be below 3 s, and it is 4 s: a model that slow would settle "
            "for 300,000 steps or more before its first frame, and a simulation takes fewer. Lower that limit, or record at a "
            "longer frame interval.") in _said(reading, "warn")
    assert steps == [pytest.approx(0.001 / 4)] and "the most it can be" not in _said(reading, "ok")
    name = save_draft(draft)
    _write_experiment(name, "camera", frame_interval=0.01)
    _write_experiment(name, "night", bench=True, frame_interval=0.05)
    steps.clear()
    reading = _sound(open_draft(name))
    assert "At frames" not in _said(reading, "warn") and steps == [pytest.approx(0.05 / 4)]
    assert "the upper limit of t_scale is under 150 s, the most it can be" in _said(reading, "ok")
    draft = open_draft(name)
    draft.variables = [_variable(drift="mu*x", noise="0", start=1.0)]
    draft.params["mu"].update(value=1e4, lo=1e3, hi=1e5)
    (line,) = _errors(draft)
    assert ("Its step is the longest a run takes, 50 ms, the longest frame interval among this model's experiments, over "
            "the upper limit of t_scale, and a higher limit makes it finer") in line.sentence, line


# ── files of an earlier PRISM, and models without a units file ───────────────────────────────────────────────────────
def test_an_older_file_whose_noise_is_a_number_opens_and_saves(models):
    """An earlier file may give a noise, or a whole equation, as a number and not as its text, and the reader takes it: the
    page shows it as text, open, and saves it."""
    name = small_typed_model(models, "SPRINGTEST2")
    file = config.model_file(name)
    older = {"schema_version": 3, "name": name, "params": {"k": {"value": 1.0, "lo": 0.0, "hi": 2.0, "box": "linear"}},
             "rescale": {"x_scale": 1.0, "t_scale": 1.0}, "variables": [
                 {"name": "x", "drift": "-k*x", "D": 0.05, "init": 0.1, "forcing": None},
                 {"name": "v", "drift": 0, "D": 0, "init": 0.0, "forcing": None}]}
    file.write_text(json.dumps(older), encoding="utf-8")
    draft = open_draft(name)
    assert draft.not_shown == ()
    assert [(row["drift"], row["D"]) for row in draft.variables] == [("-k*x", "0.05"), ("0", "0")]
    draft.params["k"]["value"] = 1.5
    draft.ranges = "wide"
    save_draft(draft)
    saved = json.loads(file.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 5 and saved["variables"][0]["D"] == "0.05"


def test_ranges_that_give_drives_are_saved_for_a_model_with_no_units_file(models):
    """A model with no units file is read in the units its model file gives its scales. Its drives' limits are kept with
    them, and its length and its time stay, named; the units it is read in are said."""
    name = save_draft(_typed(drives={"amp": (0.0, 6.0)}))
    config.units_file(name).unlink()
    draft = open_draft(name)
    assert draft.drives == {"amp": (0.0, 6.0)}
    draft.variables = [_variable(drift="mu*x")]
    reading = _sound(draft)
    assert "no units file" in _said(reading, "warn") and "nm and ms" in _said(reading, "warn")
    other = dataclasses.replace(draft, units=("um", "ms", ""))
    (line,) = _errors(other)
    assert line.field == "units" and "The units stay nm ms:" in line.sentence, line
    save_draft(draft)
    assert file_manager.parse_bounds_file(config.bounds_folder(name) / "default.json")[2]["amp"][1] == (0.0, 6.0)
    assert file_manager.parse_units_file(config.units_file(name)) == ("nm", "ms")


def test_ranges_are_added_to_a_used_model_with_no_units_file(models):
    """New ranges of a used model with no units file are ranges alone, and are not refused as another change."""
    name = save_draft(_typed())
    config.units_file(name).unlink()
    _use(name)
    draft = open_draft(name)
    draft.ranges = "narrow"
    _sound(draft)
    save_draft(draft)
    assert (config.bounds_folder(name) / "narrow.json").is_file() and not config.units_file(name).exists()


def test_what_is_only_shown_is_not_called_proposed(models):
    """The middle of a range whose usual value no file gives is proposed where a save would keep it, and shown where none
    would: on a used model, closed or open for its ranges alone. What a line says of a save is marked as such."""
    _owners(models)
    draft = open_draft(HAIR, "master_tier1")
    assert "the middle of the range is proposed" in _said(read_draft(draft), "warn")
    _use(HAIR)
    for ranges in ("master_tier1", "narrow"):
        draft = open_draft(HAIR, "master_tier1")
        draft.ranges = ranges
        said = _said(read_draft(draft), "warn")
        assert "the middle of the range is shown" in said and "proposed" not in said, said
    name = save_draft(_typed(variables=[_variable(), _variable("y", "x - k*y", "0", 0.0)]))
    draft = open_draft(name)
    draft.variables = [_variable()]
    assert [line.of_save for line in read_draft(draft).lines if "nothing here uses" in line.sentence] == [True]


def test_ranges_of_the_old_name_are_told_to_take_another(models):
    """A used model whose ranges alone are open is told to give them another name, under that name: its own cannot be
    changed there. With an equation changed too, the model's name is what must be another."""
    _owners(models)
    _use(HAIR)
    draft = open_draft(HAIR, "master_tier1")
    (line,) = _errors(draft)
    assert line.field == "ranges" and "night run" in line.sentence and "another name" in line.sentence
    assert "Save it under" not in line.sentence
    draft.variables[0]["drift"] = "-(x_gs + k*x) + 2*F"
    (line,) = _errors(draft)
    assert line.field == "model" and "under another name" in line.sentence


def test_a_unit_no_force_would_help_is_not_blamed_on_the_force(models):
    """A drive in newtons needs a unit of force; one in amperes needs more than that, and is not told to choose one."""
    typed = {"variables": [_variable(drift="k*x + F")], "units": ("nm", "ms", "")}
    (line,) = _errors(_typed(entry_points=[_FORCE], **typed))
    assert "no unit of force" in line.sentence
    for units in (("nm", "ms", ""), ("nm", "ms", "pN")):
        (line,) = _errors(_typed(entry_points=[{**_FORCE, "unit": "A"}], **{**typed, "units": units}))
        assert "given in A" in line.sentence and "Choose one" not in line.sentence, line


def test_what_prism_proposed_is_still_said_after_a_save(models):
    """The page goes on with the model it saved: a range nobody gave is still told as PRISM's, still follows its value and
    is still proposed afresh in other units; and so for a parameter that is out of the equations for a while."""
    draft = _sound(_typed()).filled
    draft.params["d0"].update(value=0.5, lo=0.1, hi=1.0)
    draft.variables = [_variable(drift="-x^3")]                         # mu is out of the equations as it is saved
    name = save_draft(draft)
    after = model_draft.go_on_with(draft, name)
    assert after.original == name and not after.used
    warned = _said(read_draft(after), "warn")
    assert "x_scale and t_scale still have the ranges PRISM proposed" in warned and "d0" not in warned, warned
    after.variables = [_variable()]
    assert "mu, x_scale and t_scale still have the ranges" in _said(read_draft(after), "warn")
    after.params["mu"]["value"] = 4.0
    model_draft.note_typed(after, "params", "mu", "value")
    assert (after.params["mu"]["lo"], after.params["mu"]["hi"]) == (0.0, 8.0)
    after.units = ("um", "ms", "pN")
    assert _sound(after).filled.scales["x_scale"]["value"] == 0.01
