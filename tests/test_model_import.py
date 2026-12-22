"""A model's folder brought in whole (core/Helpers/model_import.py), the records that used a model
(core/artifacts/used.py), and a model's folder sent to the Recycle Bin (model_store.delete_user_model and
core/gui/recycle_bin.py).

Every folder a test picks, imports into or deletes is its own, under its temporary folder: the hair bundle's shipped
folder is only copied from. Nothing here reaches the Recycle Bin: the session's guard stands in front of it.
"""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from core import config, experiments, registry
from core.artifacts import ArtifactStore, used
from core.Helpers import model_import, model_store
from core.refusals import Refusal
from tests._fixtures import (TYPED_MODEL, _prior_artifact, build_set_fit_record, set_posterior_record, small_typed_model,
                             typed_cfg, write_earlier_records)

#: The shipped hair bundle's folder: read, never written.
_BUNDLE = config.model_folder(TYPED_MODEL)


@pytest.fixture
def own_models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that is not there yet."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    return config.MODELS_PATH


@pytest.fixture
def bundle(tmp_path):
    """A copy of the hair bundle's shipped folder, under another name."""
    return Path(shutil.copytree(_BUNDLE, tmp_path / "Copy of the bundle"))


@pytest.fixture
def small(tmp_path):
    """A small model's folder to pick, whole: its model file, units, bounds and cell, and one experiment."""
    small_typed_model(tmp_path / "from elsewhere", "SPRINGTEST2")
    folder = tmp_path / "from elsewhere" / "springtest2"
    _put(folder, "experiments/default.json", _experiment("SPRINGTEST2", "x"))
    return folder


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
                         ("experiments/unseen.json", "speed"), ("experiments/pulled.json", "PULL"),
                         ("plans/retrain.txt", "no_such_setting"), ("bounds/twice.txt", "twice.json"),
                         ("bounds/twice.json", "twice.txt"), ("old.json", "model")):
        assert needle in left[name], (name, left[name])
    assert all(why.strip().endswith(".") and "\n" not in why for why in left.values()), left

    place = model_import.import_folder(found)
    assert _held(place) == _held(_BUNDLE), "a file named as left out came in, or one of the rest did not"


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
    import _winapi
    elsewhere = _put(tmp_path, "elsewhere/other.txt", (small / "bounds/default.txt").read_bytes()).parent
    links = (small / "bounds" / "linked", small / "plans")
    for link in links:
        _winapi.CreateJunction(str(elsewhere), str(link))
    try:
        found = model_import.read_folder(small)
        assert [name for name, _why in found.left_out] == ["bounds/linked", "plans"]
        assert all("link" in why for _name, why in found.left_out)
        model_import.import_folder(found)
        assert _named(path.relative_to(own_models) for path in own_models.rglob("other.txt")) == []
    finally:
        for link in links:
            os.rmdir(link)                   # the junctions only; what they lead to is untouched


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
    (_a_taken_name, ("SPRINGTEST2", "already there", "change the name in that file")),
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

    with pytest.raises(Refusal, match="othing was deleted") as refused:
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


def test_a_model_folder_that_is_a_link_is_not_deleted(own_models, tmp_path):
    """A model's folder that is a link to a folder elsewhere is refused before anything is handed over: what it leads to
    is not PRISM's to delete."""
    import _winapi
    small_typed_model(tmp_path / "elsewhere", "SPRINGTEST2")
    own_models.mkdir()
    link, handed = own_models / "springtest2", []
    _winapi.CreateJunction(str(tmp_path / "elsewhere" / "springtest2"), str(link))
    try:
        with pytest.raises(Refusal, match="link") as refused:
            model_store.delete_user_model("SPRINGTEST2", recycle=lambda path: handed.append(path) or True)
        assert refused.value.field == "model" and "othing was deleted" in str(refused.value) and handed == []
        assert config.model_file("SPRINGTEST2").is_file()
    finally:
        os.rmdir(link)                       # the junction only; what it leads to is untouched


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
