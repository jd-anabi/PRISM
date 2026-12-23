"""A model's folder brought in whole (core/Helpers/model_import.py), the records that used a model
(core/artifacts/used.py), and a model's folder sent to the Recycle Bin (model_store.delete_user_model and
core/gui/recycle_bin.py).

Every folder a test picks, imports into or deletes is its own, under its temporary folder: the hair bundle's folder,
among the inputs every suite reads, is only copied from, its eighteen files and no other. Nothing here reaches the
Recycle Bin: the session's guard stands in front of it.
"""
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from core import config, experiments, registry
from core.artifacts import ArtifactStore, used
from core.Helpers import file_manager, input_files, model_import, model_store
from core.refusals import Refusal
from tests._fixtures import (TYPED_MODEL, _prior_artifact, build_set_fit_record, set_posterior_record, small_typed_model,
                             typed_cfg, write_earlier_records)

#: The hair bundle's folder, among the inputs every suite reads: read, never written.
_BUNDLE = config.model_folder(TYPED_MODEL)
#: The files it ships with, by name: PRISM saves plans and experiments in that folder as it is used, a bench experiment at
#: every inference on recordings, and none of those is a test's to count.
_SHIPPED = (f"{TYPED_MODEL}.json", "units.txt",
            *(f"bounds/{name}.txt" for name in ("master", "master_spont", "master_tier1")),
            *(f"cells/{name}.txt" for name in ("master_entrained", "master_spont", "master_spont_tier1", "master_weak")),
            *(f"experiments/{name}.json" for name in (
                "acceptance", "bench", "bench-two", "development", "development-two", "largest", "largest-two",
                "spontaneous-pair", "spontaneous-pair-two")))


@pytest.fixture
def own_models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that is not there yet."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    return config.MODELS_PATH


@pytest.fixture
def bundle(tmp_path):
    """A copy of the hair bundle's shipped folder, under another name."""
    return _copy_of_the_bundle(tmp_path / "Copy of the bundle")


@pytest.fixture
def small(tmp_path):
    """A small model's folder to pick, whole: its model file, units, bounds and cell, and one experiment."""
    small_typed_model(tmp_path / "from elsewhere", "SPRINGTEST2")
    folder = tmp_path / "from elsewhere" / "springtest2"
    _put(folder, "experiments/default.json", _experiment("SPRINGTEST2", "x"))
    return folder


def _copy_of_the_bundle(folder) -> Path:
    """The files the hair bundle ships with, and no other of its folder's, copied into ``folder``."""
    for relative in _SHIPPED:
        _put(folder, relative, (_BUNDLE / relative).read_bytes())
    return Path(folder)


def _put(folder, relative: str, text) -> Path:
    path = Path(folder) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return path


def _experiment(model: str, variable: str) -> str:
    return experiments.experiment_text(experiments.default_experiment(model, variable))


def _held(folder) -> dict:
    """Every file under ``folder`` by its relative path, with its bytes, and every folder, with None; {} for none."""
    folder = Path(folder)
    return {path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None
            for path in folder.rglob("*")}


def _named(paths) -> list:
    return [Path(path).as_posix() for path in paths]


@contextlib.contextmanager
def _linked(link, target):
    """The link Windows makes of a folder (a junction) at ``link``, leading to ``target``, for the block: the link alone
    is taken away again, never what it leads to."""
    import _winapi
    Path(link).parent.mkdir(parents=True, exist_ok=True)
    _winapi.CreateJunction(str(target), str(link))
    try:
        yield Path(link)
    finally:
        os.rmdir(link)


@contextlib.contextmanager
def _held_open(path):
    """The file ``path`` held for the block as another program may hold it: nobody else reads, writes or deletes it."""
    import _winapi
    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 0, _winapi.NULL, _winapi.OPEN_EXISTING, 0, _winapi.NULL)
    try:
        yield
    finally:
        _winapi.CloseHandle(handle)


def test_what_is_saved_in_the_shipped_folder_later_is_no_part_of_the_copy(tmp_path, monkeypatch):
    """The tests' copy of the hair bundle holds the 18 files it ships with, whatever else its folder holds by then: a plan
    saved from the window and a bench experiment an inference wrote are left where they are."""
    lived_in = _copy_of_the_bundle(tmp_path / "lived in")
    _put(lived_in, "plans/retrain.txt", "# Training\n")
    _put(lived_in, "experiments/bench/monday.json", _experiment(TYPED_MODEL, "x"))
    monkeypatch.setattr(sys.modules[__name__], "_BUNDLE", lived_in)
    held = _held(_copy_of_the_bundle(tmp_path / "a copy"))
    assert len(_SHIPPED) == 18 and sorted(name for name, data in held.items() if data is not None) == sorted(_SHIPPED)


# ── what comes in ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_hair_bundles_folder_imports_byte_for_byte(bundle, own_models):
    """A copy of the hair bundle's folder, under another name, is read whole, its model named by its model file, and
    imported: the 18 files stand under the model's own folder with the bytes they had, the model is listed and loads,
    nothing else is left beside it, and the folder picked is as it was."""
    before = _held(bundle)
    found = model_import.read_folder(bundle)
    assert (found.name, found.folder, len(found.files), found.left_out) == (TYPED_MODEL, bundle, 18, ())
    assert not own_models.exists(), "reading a folder wrote something"

    place = model_import.import_folder(found)
    assert place == config.model_folder(TYPED_MODEL) and _held(place) == before == _held(bundle)
    assert [path.name for path in own_models.iterdir()] == [place.name], "something was left beside the model"
    assert model_store.list_user_models() == [config.model_file(TYPED_MODEL)]
    assert model_store.load_user_model(config.model_file(TYPED_MODEL))["name"] == TYPED_MODEL
    assert model_import.contents(found.files, TYPED_MODEL) == (
        "its model file, its units file, 3 bounds files, 4 cell files and 9 experiments")


def test_an_older_model_file_comes_in_as_it_is_written(small, own_models):
    """A model file of an earlier version is copied as it is, never raised: a kept training is held to the file it was
    trained with, byte for byte."""
    written = (small / "SPRINGTEST2.json").read_bytes()
    assert json.loads(written)["schema_version"] == 1
    model_import.import_folder(model_import.read_folder(small))
    assert config.model_file("SPRINGTEST2").read_bytes() == written


def test_an_import_names_what_it_leaves_out(bundle, own_models):
    """What PRISM could not use is left out, each named with why, and the rest comes in: an experiment that is not JSON,
    one of another model, one that records a variable the model has not and one that drives what it has not; bounds
    without the parameter ``beta``; a cell without it; a plan with a setting there is none of; a name in both formats,
    both files; a file of no kind PRISM keeps, wherever it stands, and a folder of none, by its own name alone."""
    shipped = _held(bundle)
    beta = [line for line in (bundle / "bounds/master.txt").read_text(encoding="utf-8").splitlines()
            if not line.startswith("beta")]
    _put(bundle, "bounds/no_beta.txt", "\n".join(beta))
    _put(bundle, "cells/no_beta.txt", "# Non-dimensional Initial Conditions\nx_init = 0\n"
                                      "# Non-dimensional Parameters\nk = 0.8\n")
    _put(bundle, "experiments/torn.json", "{")
    _put(bundle, "experiments/anothers.json", _experiment("SPRINGTEST2", "x"))
    _put(bundle, "experiments/unseen.json", _experiment(TYPED_MODEL, "speed"))
    driven = json.loads((bundle / "experiments/bench.json").read_text(encoding="utf-8"))
    driven["conditions"][0]["components"][0]["entry_point"] = "PULL"
    _put(bundle, "experiments/pulled.json", json.dumps(driven).replace('"F"', '"PULL"'))
    _put(bundle, "experiments/notes/later.json", "{}")
    _put(bundle, "plans/retrain.txt", "# Training\nno_such_setting = 10\n")
    for ending, text in ((".txt", (bundle / "bounds/master.txt").read_bytes()), (".json", b"{}")):
        _put(bundle, f"bounds/twice{ending}", text)
    for stray in ("desktop.ini", "bounds/desktop.ini", "figures/one.png", "figures/two.png", "old.json"):
        _put(bundle, stray, "[.ShellClassInfo]\n")

    found = model_import.read_folder(bundle)
    left = dict(found.left_out)
    assert sorted(left) == sorted([
        "bounds/desktop.ini", "bounds/no_beta.txt", "bounds/twice.json", "bounds/twice.txt", "cells/no_beta.txt",
        "desktop.ini", "experiments/anothers.json", "experiments/notes", "experiments/pulled.json",
        "experiments/torn.json", "experiments/unseen.json", "figures", "old.json", "plans/retrain.txt"]), left
    for name, needle in (("bounds/no_beta.txt", "beta"), ("cells/no_beta.txt", "beta"),
                         ("experiments/torn.json", "not JSON"), ("experiments/anothers.json", "SPRINGTEST2"),
                         ("experiments/unseen.json", f"It records speed, which {TYPED_MODEL} does not have."),
                         ("experiments/pulled.json", "PULL"),
                         ("plans/retrain.txt", "no_such_setting"), ("bounds/twice.txt", "twice.json"),
                         ("bounds/twice.json", "twice.txt"), ("old.json", "model")):
        assert needle in left[name], (name, left[name])
    assert all(why.strip().endswith(".") and "\n" not in why for why in left.values()), left

    place = model_import.import_folder(found)
    assert _held(place) == shipped, "a file named as left out came in, or one of the rest did not"


def test_what_the_windows_lists_show_comes_in(small, own_models):
    """The bounds and the cells PRISM lists in a folder inside theirs come in where they stood, in either format, and so
    do a plan and a bench experiment; a folder of another case is the same folder."""
    os.rename(small / "bounds", small / "Bounds")
    _put(small, "Bounds/older/first.txt", (small / "Bounds/default.txt").read_bytes())
    _put(small, "Bounds/wide.json", '{"parameters": {"k": [0, 2], "m": [0, 2]}, '
                                    '"scales": {"x_scale": [0.5, 2], "t_scale": [0.5, 2]}}')
    _put(small, "cells/older/first.txt", (small / "cells/default.txt").read_bytes())
    _put(small, "plans/retrain.txt", "# Training\n")
    _put(small, "experiments/bench/monday.json", _experiment("SPRINGTEST2", "x"))
    found = model_import.read_folder(small)
    assert found.left_out == ()
    assert model_import.contents(found.files, found.name) == (
        "its model file, its units file, 3 bounds files, 2 cell files, one plan, one experiment and one bench "
        "experiment")
    held = _held(model_import.import_folder(found))
    assert sorted(name for name, data in held.items() if data is not None) == [
        "SPRINGTEST2.json", "bounds/default.txt", "bounds/older/first.txt", "bounds/wide.json", "cells/default.txt",
        "cells/older/first.txt", "experiments/bench/monday.json", "experiments/default.json", "plans/retrain.txt",
        "units.txt"]


def test_an_import_follows_no_link_to_a_folder(small, own_models, tmp_path):
    """A link to a folder elsewhere, inside a folder PRISM looks into or beside it, is named and left out, and nothing
    it leads to is read or copied."""
    elsewhere = _put(tmp_path, "elsewhere/other.txt", (small / "bounds/default.txt").read_bytes()).parent
    with _linked(small / "bounds" / "linked", elsewhere), _linked(small / "plans", elsewhere):
        found = model_import.read_folder(small)
        assert [name for name, _why in found.left_out] == ["bounds/linked", "plans"]
        assert all("link" in why for _name, why in found.left_out)
        model_import.import_folder(found)
        assert _named(path.relative_to(own_models) for path in own_models.rglob("other.txt")) == []


def test_a_link_is_no_part_of_a_models_folder(small, own_models, tmp_path):
    """What a link to a folder leads to is counted as none of the files of the folder the link stands in, so that a
    delete is not said to take it. A folder left behind under the model's name that holds such a link and no file is not
    cleared away for an import: the import is refused, and what the link leads to, its empty folders too, stays."""
    elsewhere = _put(tmp_path, "elsewhere/deep/other.txt", "another's").parent.parent
    (elsewhere / "empty").mkdir()
    before = _held(elsewhere)
    with _linked(small / "bounds" / "linked", elsewhere):
        assert sorted(_named(model_store.folder_files(small))) == [
            "SPRINGTEST2.json", "bounds/default.txt", "cells/default.txt", "experiments/default.json", "units.txt"]
    with _linked(own_models / "springtest2" / "bounds", elsewhere):
        with pytest.raises(Refusal, match="springtest2") as refused:
            model_import.import_folder(model_import.read_folder(small))
        assert refused.value.field == "model" and "Move or rename it" in str(refused.value), str(refused.value)
        assert _held(elsewhere) == before


def test_the_reasons_are_plain(small, own_models):
    """A file left out is named with a reason a person can act on, in no word of the file's own format: one another
    program holds open could not be read, one whose ending is in capitals says that this is why, and of an experiment
    that does not read it is said that it does not, or which model it is of."""
    text = _experiment("SPRINGTEST2", "x")
    _put(small, "experiments/loud.JSON", text)
    _put(small, "experiments/coloured.json", text.replace("{", '{"colour": 1, ', 1))
    _put(small, "experiments/anothers.json", _experiment("SPRINGTEST", "x"))
    _put(small, "experiments/torn.json", "{")
    _put(small, "experiments/binary.json", b"\xff\xfe\x00")
    _put(small, "experiments/list.json", "[1]")
    held = [_put(small, name, "k") for name in ("bounds/held.txt", "cells/held.txt", "plans/held.txt",
                                                "experiments/held.json")]
    with contextlib.ExitStack() as holds:
        for path in held:
            holds.enter_context(_held_open(path))
        left = dict(model_import.read_folder(small).left_out)
    for path in held:
        said = left.pop(path.relative_to(small).as_posix())
        assert said == "It could not be read (Permission denied). Another program may hold it open.", (path, said)
    assert "capitals" in left["experiments/loud.JSON"] and "no such file" not in left["experiments/loud.JSON"]
    assert left["experiments/anothers.json"] == "It is an experiment of SPRINGTEST, not of SPRINGTEST2."
    assert "not JSON" in left["experiments/torn.json"] and "UTF-8" in left["experiments/binary.json"]
    assert left["experiments/coloured.json"] == left["experiments/list.json"]
    assert "does not read as an experiment" in left["experiments/coloured.json"]
    for why in left.values():
        assert not any(word in why for word in ("schema_version", "frame_interval", "unknown key", "Errno", "[", "{")), why


def test_a_model_file_or_units_held_open_are_said_so(small, own_models):
    """A model file and a units file that another program holds open refuse the import with that reason."""
    for name in ("SPRINGTEST2.json", "units.txt"):
        with _held_open(small / name), pytest.raises(Refusal) as refused:
            model_import.read_folder(small)
        said = str(refused.value)
        assert refused.value.field == "model" and name in said, said
        assert "could not be read (Permission denied). Another program may hold it open." in said, said
        assert "Errno" not in said and not own_models.exists(), said


# ── refused whole ────────────────────────────────────────────────────────────────────────────────────────────────────
def _no_model_file(folder, _models):
    (folder / "SPRINGTEST2.json").unlink()


def _a_broken_model_file(folder, _models):
    _put(folder, "SPRINGTEST2.json", "{")


def _a_model_file_of_another_name(folder, _models):
    os.rename(folder / "SPRINGTEST2.json", folder / "COPY.json")


def _two_model_files(folder, _models):
    text = (folder / "SPRINGTEST2.json").read_text(encoding="utf-8")
    _put(folder, "SECOND.json", text.replace("SPRINGTEST2", "SECOND"))


def _no_units(folder, _models):
    (folder / "units.txt").unlink()


def _units_twice(folder, _models):
    _put(folder, "units.json", '{"units": ["nm", "s"]}')


def _units_that_are_none(folder, _models):
    _put(folder, "units.txt", "# Units\nnm shoes\n")


def _units_without_a_time(folder, _models):
    _put(folder, "units.txt", "# Units\nnm\n")


def _no_bounds(folder, _models):
    shutil.rmtree(folder / "bounds")


def _no_usable_bounds(folder, _models):
    _put(folder, "bounds/default.txt", "# Non-dimensional Parameters\nk in (0, 2)\n")


def _a_taken_name(_folder, models):
    small_typed_model(models, "SPRINGTEST2")


def _a_taken_name_in_another_case(_folder, models):
    small_typed_model(models, "SPRINGTEST2")
    os.rename(models / "springtest2" / "SPRINGTEST2.json", models / "springtest2" / "SpringTest2.json")


def _a_folder_left_behind(_folder, models):
    _put(models, "springtest2/plans/mine.txt", "# Training\n")


def _a_file_in_its_place(_folder, models):
    _put(models, "springtest2", "a file")


def _the_name_of_the_units(folder, _models):
    text = (folder / "SPRINGTEST2.json").read_text(encoding="utf-8")
    (folder / "SPRINGTEST2.json").unlink()
    (folder / "units.txt").unlink()
    _put(folder, "units.json", text.replace("SPRINGTEST2", "UNITS"))


@pytest.mark.parametrize("spoil, needles", [
    (_no_model_file, ("no model file", "NAME.json")),
    (_a_broken_model_file, ("no model file", "SPRINGTEST2.json")),
    (_a_model_file_of_another_name, ("no model file", "COPY.json", "SPRINGTEST2")),
    (_two_model_files, ("SECOND.json", "SPRINGTEST2.json")),
    (_no_units, ("units.json", "units.txt")),
    (_units_twice, ("units.json", "units.txt")),
    (_units_that_are_none, ("units.txt", "shoes")),
    (_units_without_a_time, ("units.txt", "time")),
    (_no_bounds, ("bounds",)),
    (_no_usable_bounds, ("bounds/default.txt", "m")),
    (_a_taken_name, ("SPRINGTEST2", "already there", "change the name in that file and in each of its experiments")),
    (_a_taken_name_in_another_case, ("SPRINGTEST2", "already there")),
    (_a_folder_left_behind, ("springtest2", "no model file")),
    (_a_file_in_its_place, ("springtest2",)),
    (_the_name_of_the_units, ("UNITS", "units.json")),
], ids=lambda one: one.__name__.strip("_") if callable(one) else "")
def test_an_import_is_refused_whole(spoil, needles, small, own_models):
    """A folder with no model file or two, with units that do not read, stand in both formats or are not there, or with
    no bounds file a run could use, is refused under the model in a sentence that names what is at fault; so is one
    whose model's name is taken, in any case, is the units file's, or names a folder that holds files. The folder of
    every model's is then what it was."""
    spoil(small, own_models)
    before = _held(own_models)
    with pytest.raises(Refusal) as refused:
        model_import.read_folder(small)
    said = str(refused.value)
    assert refused.value.field == "model" and all(needle in said for needle in needles), said
    assert _held(own_models) == before


def test_a_cell_that_gives_no_starts_comes_in(small, own_models):
    """Every simulation starts from the model's own starts, so a cell that gives none can be read by a run, and comes in."""
    _starts, *held = file_manager.parse_values_file(next((small / "cells").iterdir()))
    _put(small, "cells/no_starts.json", input_files.cell_text({}, *held))
    found = model_import.read_folder(small)
    assert Path("cells/no_starts.json") in found.files and found.left_out == ()


def test_an_empty_folder_left_behind_is_no_bar(small, own_models):
    """A folder of the model's name that holds no file, only folders, takes no name and stands in no import's way."""
    (own_models / "springtest2" / "bounds").mkdir(parents=True)
    place = model_import.import_folder(model_import.read_folder(small))
    assert _held(place) == _held(small)


def test_a_name_taken_after_the_folder_was_read_is_refused(small, own_models):
    """The name is looked at again as the import is made: a model that came in between is never written over."""
    found = model_import.read_folder(small)
    small_typed_model(own_models, "SPRINGTEST2")
    before = _held(own_models)
    with pytest.raises(Refusal, match="already there") as refused:
        model_import.import_folder(found)
    assert refused.value.field == "model" and _held(own_models) == before


def test_a_model_there_that_does_not_load_is_said_so(small, own_models):
    """Where the name is taken by a model whose own file does not load, the refusal says that, and to move that folder
    away: not to give the good model another name. With the folder moved away the import goes through."""
    small_typed_model(own_models, "SPRINGTEST2")
    _put(own_models, "springtest2/SPRINGTEST2.json", "{")
    before = _held(own_models)
    with pytest.raises(Refusal) as refused:
        model_import.read_folder(small)
    said = str(refused.value)
    assert refused.value.field == "model" and _held(own_models) == before
    assert "SPRINGTEST2" in said and "does not load" in said and str(own_models / "springtest2") in said, said
    assert "move" in said and "change the name" not in said and "another name" not in said, said
    os.rename(own_models / "springtest2", own_models.parent / "set aside")
    assert _held(model_import.import_folder(model_import.read_folder(small))) == _held(small)


def test_bounds_that_are_a_link_are_said_to_be_one(small, own_models, tmp_path):
    """A folder of bounds that is a link to one elsewhere is refused with that reason, not as a folder that is not
    there; so is one whose only bounds stand behind a link inside it."""
    elsewhere = tmp_path / "elsewhere"
    os.rename(small / "bounds", elsewhere)
    for link in (small / "bounds", small / "bounds" / "linked"):
        with _linked(link, elsewhere), pytest.raises(Refusal) as refused:
            model_import.read_folder(small)
        said = str(refused.value)
        assert f"{link.relative_to(small).as_posix()}: It is a link" in said and "holds no bounds file" not in said, said


@pytest.mark.parametrize("inside", ["bounds", "cells", "plans", "experiments", "experiments/bench"])
def test_a_folder_inside_a_models_says_to_pick_the_one_above(inside, small, own_models):
    """One of the folders inside a model's folder, picked in its place, is refused naming the model's folder as the one
    to pick, and says nothing of the files that stand in it, JSON files among them, which are no model files."""
    _put(small, f"{inside}/default.json", '{"parameters": {}}')
    with pytest.raises(Refusal) as refused:
        model_import.read_folder(small / inside)
    said = str(refused.value)
    assert refused.value.field == "model" and "default.json" not in said, said
    assert "Pick" in said and "'springtest2', which holds SPRINGTEST2" in said, said


def test_a_folder_named_bounds_that_is_in_no_models_folder_says_what_to_pick(tmp_path, own_models):
    """A folder named as one of a model's folders are, with no model's folder round it, is refused saying what to look
    for, and lists none of its files."""
    picked = _put(tmp_path, "alone/bounds/default.json", '{"parameters": {}}').parent
    with pytest.raises(Refusal, match="Pick the folder the model file stands in") as refused:
        model_import.read_folder(picked)
    assert "default.json" not in str(refused.value)


def test_the_wrong_folder_says_which_to_pick(small, own_models, tmp_path):
    """The folder of every model's, a folder one level above a model's, and a folder that is not there are each refused,
    the first two saying which folder to pick instead."""
    small_typed_model(own_models, "SPRINGTEST")
    before = _held(own_models)
    for picked, needles in ((own_models, ("all your models", "springtest")),
                            (small.parent, ("springtest2", "SPRINGTEST2")),
                            (tmp_path / "nowhere", ("nowhere",))):
        with pytest.raises(Refusal) as refused:
            model_import.read_folder(picked)
        said = str(refused.value)
        assert refused.value.field == "model" and all(needle in said for needle in needles), said
    with pytest.raises(Refusal, match="already there"):            # a model's own folder: it is in already
        model_import.read_folder(own_models / "springtest")
    assert _held(own_models) == before


# ── a copy that fails ────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("there", [False, True], ids=["no models yet", "a model there"])
def test_a_copy_that_fails_leaves_nothing(there, small, own_models, monkeypatch):
    """An import whose third copy fails, or comes out with other bytes, or whose folder cannot be put in its place, is
    refused under the model, and leaves the folder of every model's as it was, not there when it was not; the same
    import then goes through."""
    if there:
        small_typed_model(own_models, "SPRINGTEST")
    before, stood = _held(own_models), own_models.exists()
    found = model_import.read_folder(small)
    copy, copied = shutil.copyfile, []

    def fails(source, target, **more):
        copied.append(Path(target))
        if len(copied) == 3:
            raise PermissionError(13, "The file is in use", str(source))
        return copy(source, target, **more)

    def shortens(source, target, **more):
        copy(source, target, **more)
        Path(target).write_bytes(Path(target).read_bytes()[:-1])
        return target

    def stays(source, target, **more):
        raise PermissionError(13, "The folder is in use", str(source))

    for name, stand_in, needle in (("copyfile", fails, "in use"), ("copyfile", shortens, "SPRINGTEST2.json"),
                                   ("rename", stays, "in use")):
        with monkeypatch.context() as patch:
            patch.setattr(shutil if name == "copyfile" else os, name, stand_in)
            with pytest.raises(Refusal, match=needle) as refused:
                model_import.import_folder(found)
        assert refused.value.field == "model" and "Nothing was imported" in str(refused.value)
        assert (_held(own_models), own_models.exists()) == (before, stood), name
    assert len(copied) == 3
    assert _held(model_import.import_folder(found)) == _held(small)


@pytest.mark.parametrize("changed", ["SPRINGTEST2.json", "units.txt", "bounds/default.txt", "cells/default.txt",
                                     "experiments/default.json"])
def test_a_file_that_changed_after_it_was_read_refuses_the_import(changed, small, own_models):
    """What comes in is what was read and found good: a file that holds other bytes by the time it is copied, whichever
    it is, refuses the import under the model, by name, and nothing is there. Read again, the folder is judged as it is."""
    found = model_import.read_folder(small)
    _put(small, changed, (small / changed).read_bytes() + b"\n ")
    with pytest.raises(Refusal) as refused:
        model_import.import_folder(found)
    said = str(refused.value)
    assert refused.value.field == "model" and changed in said and "othing was imported" in said, said
    assert "changed" in said and not own_models.exists(), said
    assert _held(model_import.import_folder(model_import.read_folder(small))) == _held(small)


def test_a_copy_that_cannot_be_tidied_away_is_named(small, own_models, monkeypatch):
    """When a copy fails and what was copied by then is held open by another program, so that it cannot be taken away
    again, the refusal names the folder it stands in; it is nobody's model, and the same import then goes through."""
    found, copy, copied = model_import.read_folder(small), shutil.copyfile, []
    with contextlib.ExitStack() as holds, monkeypatch.context() as patch:
        def fails(source, target, **more):
            if copied:
                holds.enter_context(_held_open(copied[0]))
                raise PermissionError(13, "The file is in use", str(source))
            copied.append(copy(source, target, **more))

        patch.setattr(shutil, "copyfile", fails)
        with pytest.raises(Refusal, match="in use") as refused:
            model_import.import_folder(found)
        said, (left,) = str(refused.value), own_models.iterdir()
        assert left.name.startswith(".importing-springtest2-") and str(left) in said, said
        assert refused.value.field == "model" and "Nothing was imported" in said, said
        assert model_store.list_user_models() == []
    assert _held(model_import.import_folder(found)) == _held(small)


# ── an experiment held to a model ────────────────────────────────────────────────────────────────────────────────────
def test_an_experiment_is_held_to_the_model_handed_in(tmp_path):
    """An experiment is held to the model of the folder it stands in, and to the model handed in instead where one is,
    which a renamed copy of a model's folder needs: case aside, and refused for any other."""
    path = _put(tmp_path, "renamed/experiments/default.json", _experiment("SPRINGTEST2", "x"))
    with pytest.raises(experiments.ExperimentRefusal, match="renamed"):
        experiments.read_experiment(path)
    assert experiments.read_experiment(path, model="springtest2").model == "SPRINGTEST2"
    with pytest.raises(experiments.ExperimentRefusal, match="SPRINGTEST'"):
        experiments.read_experiment(path, model="SPRINGTEST")


# ── the records that used a model ────────────────────────────────────────────────────────────────────────────────────
def test_used_reads_priors_posteriors_and_kept_trainings(tmp_path):
    """A model's uses are the priors, the posteriors and the kept trainings whose record names it, in any case, the
    newest first, each with its kind, its id and its label; a kept training names its model in its configuration, which
    every record's is made from. Those of another model are its own, and none of an earlier PRISM's records is a use:
    neither one that lacks this PRISM's mark nor one trained from it."""
    from core.artifacts import manifest
    cfg = typed_cfg()
    assert manifest.config_from_cfg(cfg)["model"] == TYPED_MODEL, "the configuration a kept training keeps names it"
    store = ArtifactStore(tmp_path / "Artifacts")
    assert used.records_of_model(TYPED_MODEL, store=store) == ()
    write_earlier_records(store, cfg)
    assert used.records_of_model(TYPED_MODEL, store=store) == (), "an earlier PRISM's record is a use"

    prior = _prior_artifact(store, cfg, name="broad").id
    posterior = set_posterior_record(store, cfg, prior=prior, name="trained").id
    kept = build_set_fit_record(store, prior=prior, posterior_name="to come")
    another = build_set_fit_record(store, model="SPRINGTEST2", prior=prior)
    uses = used.records_of_model(TYPED_MODEL.lower(), store=store)
    made = {store.get(kind, ident).created: (kind, ident) for kind, ident in
            (("prior", prior), ("posterior", posterior), ("fit", kept))}
    assert [(use.kind, use.id) for use in uses] == [made[when] for when in sorted(made, reverse=True)], uses
    assert {use.kind: use.label for use in uses}["prior"] == "broad"
    assert [use.id for use in used.records_of_model("SPRINGTEST2", store=store)] == [another]
    every = used.records_by_model(store=store)
    assert set(every) == {TYPED_MODEL, "SPRINGTEST2"} and every[TYPED_MODEL] == uses


# ── a delete ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_an_average_is_told_from_the_trainings_it_averages(tmp_path):
    """An average is a use of its model as each of its trainings is, and says that it is one: it is no training more."""
    from tests._fixtures import averaged_record
    cfg, store = typed_cfg(), ArtifactStore(tmp_path / "Artifacts")
    prior = _prior_artifact(store, cfg, name="broad").id
    members = [set_posterior_record(store, cfg, prior=prior, name=f"seed{seed}").id for seed in range(3)]
    average = averaged_record(store, cfg, prior=prior, members=members)
    uses = {use.id: use.average for use in used.records_of_model(TYPED_MODEL, store=store)}
    assert uses == {prior: False, getattr(average, "id", average): True, **dict.fromkeys(members, False)}


def test_delete_sends_the_whole_folder_or_nothing(own_models):
    """Deleting a model hands its whole folder over once, whatever stands in it, a plan and an experiment among it, and
    touches nothing itself; when the folder could not be moved the refusal, under the model, says that nothing was
    deleted, and nothing was. A model whose folder is gone has nothing to hand over."""
    small_typed_model(own_models, "SPRINGTEST2")
    folder = config.model_folder("SPRINGTEST2")
    _put(folder, "plans/mine.txt", "# Training\n")
    before, handed = _held(own_models), []

    def refuses(path):
        handed.append(path)
        return False

    with pytest.raises(Refusal, match="nothing was deleted") as refused:
        model_store.delete_user_model("SPRINGTEST2", recycle=refuses)
    assert refused.value.field == "model" and _held(own_models) == before and handed == [folder]

    def takes(path):
        handed.append(path)
        shutil.move(path, own_models.parent / "bin")
        return True

    model_store.delete_user_model("springtest2", recycle=takes)
    assert handed == [folder, folder] and _held(own_models) == {}
    assert _held(own_models.parent / "bin") == {name.removeprefix("springtest2/"): data for name, data in before.items()
                                                if name != "springtest2"}
    model_store.delete_user_model("SPRINGTEST2", recycle=refuses)
    assert len(handed) == 2


@pytest.mark.parametrize("answer", [True, False, OSError("The device is not ready")])
@pytest.mark.parametrize("goes", ["nothing", "bounds", "all but its folders", "everything"])
def test_a_delete_says_what_became_of_the_folder(goes, answer, own_models):
    """What a delete says is what stands in the folder afterwards, whatever the move answered, and when it failed outright.
    A folder that still stands is refused, under the model: with every file in it, nothing was deleted; with some gone, part
    of it went, and the words name the Recycle Bin and the folder as the places to look. A folder that is gone is a delete
    that was made, and one the move did not say yes to may not be in the Recycle Bin, which is said."""
    small_typed_model(own_models, "SPRINGTEST2")
    folder = config.model_folder("SPRINGTEST2")

    def moves(path):
        if goes == "bounds":
            shutil.rmtree(path / "bounds")
        elif goes == "all but its folders":
            for file in [file for file in path.rglob("*") if file.is_file()]:
                file.unlink()
        elif goes == "everything":
            shutil.rmtree(path)
        else:                                              # a program that opens a file may put one beside it
            _put(path, "~$notes.docx", "held")
        if isinstance(answer, Exception):
            raise answer
        return answer

    if goes == "everything":
        said = model_store.delete_user_model("SPRINGTEST2", recycle=moves)
        assert not folder.exists() and said == ("" if answer is True else (
            "The folder of SPRINGTEST2 is gone. It may not be in the Recycle Bin: look there."))
        return
    with pytest.raises(Refusal) as refused:
        model_store.delete_user_model("SPRINGTEST2", recycle=moves)
    said = str(refused.value)
    assert refused.value.field == "model" and "Recycle Bin" in said and str(folder) in said, said
    assert ("nothing was deleted" in said) == (goes == "nothing"), said
    assert ("Only part of" in said) == (goes != "nothing"), said


def test_a_model_folder_that_is_a_link_is_not_deleted(own_models, tmp_path):
    """A model's folder that is a link to a folder elsewhere is refused before anything is handed over: what it leads to
    is not PRISM's to delete."""
    small_typed_model(tmp_path / "elsewhere", "SPRINGTEST2")
    handed = []
    with _linked(own_models / "springtest2", tmp_path / "elsewhere" / "springtest2"):
        with pytest.raises(Refusal, match="link") as refused:
            model_store.delete_user_model("SPRINGTEST2", recycle=lambda path: handed.append(path) or True)
        assert refused.value.field == "model" and "othing was deleted" in str(refused.value) and handed == []
        assert config.model_file("SPRINGTEST2").is_file()


def test_the_recycle_bin_says_whether_the_folder_went(tmp_path, monkeypatch):
    """The one function that reaches the Recycle Bin hands the path to the system's own move and says whether it went,
    in whichever form the toolkit answers: a truth value, or one with the place the folder went to. Tried on a copy of
    the module, the session's guard standing on the module itself, with the system's move stood in for."""
    from PySide6.QtCore import QFile
    from core.gui import recycle_bin
    spec = importlib.util.spec_from_file_location("recycle_bin_as_written", recycle_bin.__file__)
    written = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(written)
    asked = []
    for answer, went in ((True, True), (False, False), ((True, "C:/bin/x"), True), ((False, ""), False)):
        monkeypatch.setattr(QFile, "moveToTrash", staticmethod(lambda path, _a=answer: asked.append(path) or _a))
        assert written.move_to_recycle_bin(tmp_path) is went, answer
    assert asked == [str(tmp_path)] * 4


def test_no_test_reaches_the_recycle_bin(request):
    """The session's guard: whatever asks for a move to the Recycle Bin with no stand-in of its own raises, moving
    nothing, and is recorded, so that the test fails at its end even where a page caught what was raised."""
    from core.gui import recycle_bin
    from tests._dialogs import RECYCLED, check_nothing_recycled
    assert {"_nothing_recycled", "_every_recycling_is_stood_in_for"} <= set(request.fixturenames)
    try:
        with pytest.raises(AssertionError, match="Recycle Bin"):
            recycle_bin.move_to_recycle_bin("C:/a folder that is not there")
        assert RECYCLED == ["C:/a folder that is not there"]
        with pytest.raises(AssertionError, match="a folder that is not there"):
            check_nothing_recycled()
    finally:
        RECYCLED.clear()
    check_nothing_recycled()


def test_the_registry_lists_an_imported_model(small, own_models):
    """An imported model is registered as any is, when the models are next read."""
    before = set(registry.user_model_names())
    try:
        model_import.import_folder(model_import.read_folder(small))
        registry.load_user_models()
        assert set(registry.user_model_names()) - before == {"SPRINGTEST2"} and registry.load_errors == []
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)
        registry.load_errors.clear()


def test_the_copies_are_compared_by_their_digests(small, own_models, monkeypatch):
    """Each copy is held to the sha256 of the file it was made from: every file of the folder is digested twice."""
    digests, digest = [], hashlib.file_digest
    monkeypatch.setattr(hashlib, "file_digest", lambda *a, **k: digests.append(a[1]) or digest(*a, **k))
    found = model_import.read_folder(small)
    model_import.import_folder(found)
    assert digests == ["sha256"] * (2 * len(found.files))
