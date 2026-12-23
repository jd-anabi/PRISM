"""The inputs the suites read: a copy of ``tests/inputs``, which holds the hair bundle's files, made by the root conftest.py
for each run; and the inputs a person keeps, in the repository's own ``Resources``, which no suite reads or writes.

A person's folder holds whatever models they made, or none, or is not there at all, as on a computer PRISM was just
brought to, so nothing a test asserts may rest on it. The guards of tests/conftest.py are driven here as the test runner
drives them, over folders of the test's own.
"""
import ast
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core import config, registry
from core.Helpers import model_import, model_store
from core.SBI import set_models
from tests._fixtures import TYPED_MODEL, erased, two_drives_model

REPO = Path(__file__).resolve().parents[1]
#: The files the suites' inputs are copied from.
KEPT = REPO / "tests" / "inputs"
_BUNDLE = "Models/hairbundlegatingspring3d"
#: Every file there, by its path, with the first 16 digits of its sha256: the kernels' text, the pinned numbers and the
#: digests a record is held to all follow from these bytes, line ends among them.
_DIGESTS = {
    f"{_BUNDLE}/HAIRBUNDLEGATINGSPRING3D.json": "86438cf76fe0d74a",
    f"{_BUNDLE}/bounds/master.txt": "04707e0058d89ecd",
    f"{_BUNDLE}/bounds/master_spont.txt": "b79d316c0b6a823d",
    f"{_BUNDLE}/bounds/master_tier1.txt": "c23b63728d12cb52",
    f"{_BUNDLE}/cells/master_entrained.txt": "b59dccb9ec9367b3",
    f"{_BUNDLE}/cells/master_spont.txt": "210cb44ab6fb95ce",
    f"{_BUNDLE}/cells/master_spont_tier1.txt": "c92777df634592be",
    f"{_BUNDLE}/cells/master_weak.txt": "ef20f35a27fa0942",
    f"{_BUNDLE}/experiments/acceptance.json": "aceddd42636dadc8",
    f"{_BUNDLE}/experiments/bench-two.json": "c379b74d353c9784",
    f"{_BUNDLE}/experiments/bench.json": "ea5e2265af5afd6a",
    f"{_BUNDLE}/experiments/development-two.json": "4d7fe36400185816",
    f"{_BUNDLE}/experiments/development.json": "664266b01c0d9240",
    f"{_BUNDLE}/experiments/largest-two.json": "07511de91ec1a956",
    f"{_BUNDLE}/experiments/largest.json": "c59e17a7dbf3ce67",
    f"{_BUNDLE}/experiments/spontaneous-pair-two.json": "f4acb698727fb3c7",
    f"{_BUNDLE}/experiments/spontaneous-pair.json": "57989aa12c4a0236",
    f"{_BUNDLE}/units.txt": "337345a6a92e5a71",
}


def _files(root: Path) -> dict:
    """Every file under ``root`` by its path there, with the first 16 digits of its sha256."""
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            for path in root.rglob("*") if path.is_file()}


def _guards(request):
    """tests/conftest.py as pytest holds it: tests/ is no package, so pytest holds its conftest under a name of its own,
    and imported by name the file would be loaded a second time, beside the one whose fixtures are in force."""
    here = REPO / "tests" / "conftest.py"
    return next(plugin for plugin in request.config.pluginmanager.get_plugins()
                if getattr(plugin, "__file__", None) and Path(plugin.__file__).resolve() == here)


def test_the_suites_read_their_own_copy(request, tmp_path, monkeypatch):
    """The inputs this process reads are the copy the root conftest.py made for it, outside the repository, and hold the
    kept files byte for byte; a process a test starts reads them too. The session's first check of them fails on the
    repository's own folder, whether it is what the configuration reads or what the environment names, and on any folder
    but the copy."""
    root = config.RESOURCES_ROOT
    assert root == Path(os.environ["PRISM_RESOURCES"]) and config.MODELS_PATH == root / "Models"
    assert not root.is_relative_to(REPO), root
    assert _files(root) == _files(KEPT)
    guards = _guards(request)
    check = guards.check_inputs_are_a_copy
    check(root)
    assert guards.REAL_INPUTS == config.REPO_ROOT / "Resources"
    for read in (guards.REAL_INPUTS, REPO / "tests" / ".." / "Resources", tmp_path):
        with pytest.raises(AssertionError, match="the copy of tests/inputs"):
            check(read)
    monkeypatch.setenv("PRISM_RESOURCES", str(guards.REAL_INPUTS))
    with pytest.raises(AssertionError, match="the copy of tests/inputs"):
        check(guards.REAL_INPUTS)
    tree = ast.parse((REPO / "tests" / "conftest.py").read_text(encoding="utf-8"))
    guard, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_inputs_are_a_copy"]
    assert [ast.unparse(one) for one in guard.decorator_list] == ["pytest.fixture(scope='session', autouse=True)"]
    for name in ("_no_inputs_written", "_no_model_saved_among_the_inputs"):      # neither looks before it was checked
        after, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
        assert "_inputs_are_a_copy" in [one.arg for one in after.args.args], name


def test_the_copy_holds_the_eighteen_files():
    """The kept files are the hair bundle's eighteen, its model file, its units, three bounds files, four cells and nine
    experiments, and no other, each the very bytes it was: a checkout that rewrote their line ends would move every
    digest made of them."""
    assert len(_DIGESTS) == 18
    assert _files(KEPT) == _DIGESTS


def test_an_exported_root_never_reaches_a_test(tmp_path):
    """A folder of inputs a person exported in the shell that starts a run, holding a model of theirs, is not what the
    suites read: a run started so passes the test above, and leaves that folder as it was. The copy such a run makes for
    itself, in the computer's folder for temporary files, is gone when it ends, and so is one a run killed long ago left
    there."""
    theirs, temporary = tmp_path / "theirs", tmp_path / "temporary"
    own = theirs / "Models" / "mine" / "MINE.json"
    own.parent.mkdir(parents=True)
    own.write_text("{}", encoding="utf-8")
    left = temporary / "prism-test-inputs-left" / "Models"
    left.mkdir(parents=True)
    for folder in (left, left.parent):
        os.utime(folder, (0, 0))                                         # a run killed long ago left it
    before = _files(theirs)
    env = dict(os.environ, PRISM_RESOURCES=str(theirs), TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary))
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "tests/test_suite_inputs.py::test_the_suites_read_their_own_copy",
                           "tests/test_suite_inputs.py::test_the_copy_holds_the_eighteen_files"],
                          cwd=str(REPO), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=300)
    assert done.returncode == 0 and "2 passed" in done.stdout, done.stdout + done.stderr
    assert _files(theirs) == before
    assert list(temporary.glob("prism-test-inputs-*")) == []


def _root_conftest(request):
    """The conftest.py of the repository's root, as this run loaded it."""
    return next(plugin for plugin in request.config.pluginmanager.get_plugins()
                if getattr(plugin, "__file__", None) and Path(plugin.__file__).resolve() == REPO / "conftest.py")


def test_a_copy_a_killed_run_left_is_removed_a_day_later(request, tmp_path, monkeypatch):
    """A run that is killed leaves its copy among the temporary files. The next run removes, as it starts, those nothing was
    written in for a day; a younger one, which a run that is going may be reading, the one this process reads, however
    old, a file, and a folder of another name stay. One that cannot be removed or read stops nothing."""
    root = _root_conftest(request)

    def left(name: str, hours: float, *, written: "float | None" = None) -> Path:
        """A copy ``hours`` old, a file deep in it written ``written`` hours ago where that is given."""
        folder = tmp_path / name
        (folder / "Models" / "one").mkdir(parents=True)
        (folder / "Models" / "one" / "ONE.json").write_text("{}", encoding="utf-8")
        for path in (*folder.rglob("*"), folder):
            then = time.time() - 3600 * hours
            os.utime(path, (then, then))
        if written is not None:
            then = time.time() - 3600 * written
            os.utime(folder / "Models" / "one" / "ONE.json", (then, then))
        return folder

    old = [left("prism-test-inputs-old", 25), left("prism-test-inputs-older", 700)]
    stay = [left("prism-test-inputs-young", 23), left("prism-test-inputs-written", 700, written=1),
            left("prism-test-inputs-this", 700), left("prism-other", 700)]
    (tmp_path / "prism-test-inputs-file").write_text("a file", encoding="utf-8")
    os.utime(tmp_path / "prism-test-inputs-file", (0, 0))
    monkeypatch.setenv("PRISM_RESOURCES", str(stay[2]))

    def fails(*_args, **_kwargs):
        raise PermissionError("held by another program")

    for module, name in ((root.shutil, "rmtree"), (root.os, "stat"), (root.Path, "glob")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, fails)
            root._remove_old_copies(tmp_path)
    assert all(folder.is_dir() for folder in (*old, *stay))
    root._remove_old_copies(tmp_path)
    assert not any(folder.exists() for folder in old), old
    assert all((folder / "Models" / "one" / "ONE.json").is_file() for folder in stay)
    assert (tmp_path / "prism-test-inputs-file").is_file()


def test_a_copy_just_made_is_no_old_one_however_old_the_files_it_was_made_from(request, tmp_path, monkeypatch):
    """A copy's age is counted from when it was made: the files keep the times they have in the checkout, which may be weeks
    old, and a second run started beside the first leaves the copy the first one reads."""
    root = _root_conftest(request)
    source, temporary = tmp_path / "repository" / "tests" / "inputs", tmp_path / "temporary"
    temporary.mkdir()
    (source / "Models" / "one").mkdir(parents=True)
    (source / "Models" / "one" / "ONE.json").write_text("{}", encoding="utf-8")
    then = time.time() - 3600 * 700
    for path in (*source.rglob("*"), source):
        os.utime(path, (then, then))
    monkeypatch.setattr(root, "__file__", str(tmp_path / "repository" / "conftest.py"))
    monkeypatch.setattr(root.tempfile, "tempdir", str(temporary))
    first = root._copy_of_the_inputs()
    assert first.parent == temporary.resolve() and str(first) != os.environ["PRISM_RESOURCES"]
    root._remove_old_copies(temporary.resolve())
    assert (first / "Models" / "one" / "ONE.json").read_text(encoding="utf-8") == "{}"
    second = root._copy_of_the_inputs()
    assert first.is_dir() and second.is_dir() and first != second


def test_a_save_in_a_persons_own_folder_is_refused_before_it_happens(request, tmp_path, monkeypatch):
    """A test that names the folder of the models a person keeps, the repository's own, and saves, deletes or imports a
    model there is refused before anything is touched, as it is among the copy's: what a save wrote over could not be
    brought back. Tried over a folder of the test's own in that one's place, with the guards as they stand for the whole
    run."""
    guards = _guards(request)
    theirs = tmp_path / "Resources"
    own = theirs / "Models" / "umtesttheirs" / "UMTESTTHEIRS.json"
    own.parent.mkdir(parents=True)
    own.write_text("their words", encoding="utf-8")
    before = _files(theirs)
    monkeypatch.setattr(guards, "REAL_INPUTS", theirs)
    monkeypatch.setattr(config, "MODELS_PATH", theirs / "Models")
    doc = {"schema_version": 1, "name": "UMTESTTHEIRS", "params": {"k": 1.0},
           "rescale": {"x_scale": 1.0, "t_scale": 1.0},
           "variables": [{"name": "x", "drift": "-k*x", "D": "0", "init": 0.0, "forcing": None}]}
    found = model_import.read_folder(KEPT / _BUNDLE)
    for does, folder in ((lambda: model_store.save_user_model(doc), own.parent),
                         (lambda: model_store.delete_user_model("UMTESTTHEIRS", recycle=erased), own.parent),
                         (lambda: model_import.import_folder(found), config.model_folder(TYPED_MODEL))):
        with pytest.raises(AssertionError, match="among the inputs a person keeps"):
            does()
        assert guards.SAVED_AMONG_THE_INPUTS == [str(folder)]
        guards.SAVED_AMONG_THE_INPUTS.clear()
        assert _files(theirs) == before


def test_the_real_folder_is_watched_and_never_read(request, tmp_path, monkeypatch):
    """The inputs a person keeps hold at the run's end what they held as it began, told by the paths there, their sizes
    and the times they were last written, and no file of theirs is opened to tell it. A run that changes nothing passes,
    and so does one with no such folder; a file added, taken away or written over with as many letters, a model's folder
    taken away, the folder made where there was none and the folder gone each fail it, naming the path and never what a
    file holds, and saying that a file saved by hand while the run went fails the same way."""
    guards = _guards(request)
    folder = tmp_path / "theirs"
    monkeypatch.setattr(guards, "REAL_INPUTS", folder)
    around_the_run = guards._real_inputs_left_alone.__wrapped__          # the function the fixture was made from
    bounds = folder / "Models" / "mine" / "bounds"

    def held(change=lambda: None):
        """The run, ``change`` made while it goes, no file opened as it begins or as it ends."""
        def opened(*args, **_kwargs):
            raise AssertionError(f"the guard opened a file: {args[0]}")
        run = around_the_run()
        with monkeypatch.context() as patch:
            for module in ("builtins", "io", "os"):
                patch.setattr(f"{module}.open", opened)
            next(run)
        change()
        with monkeypatch.context() as patch:
            for module in ("builtins", "io", "os"):
                patch.setattr(f"{module}.open", opened)
            next(run)

    def failure(change) -> str:
        with pytest.raises(AssertionError, match="the suite changed what the real inputs folder") as failed:
            held(change)
        said = str(failed.value)
        assert str(folder) in said and "saved by hand while the run was going" in said and "words" not in said, said
        return said

    with pytest.raises(StopIteration):
        held()                                                           # no folder at all, then or now
    assert "['the folder itself (made)']" in failure(folder.mkdir)
    bounds.mkdir(parents=True)
    kept, added = bounds / "own.txt", bounds / "left.txt"
    kept.write_text("their words", encoding="utf-8")
    with pytest.raises(StopIteration):
        held()
    assert repr(str(added)) in failure(lambda: added.write_text("words", encoding="utf-8"))
    assert repr(str(added)) in failure(added.unlink)

    def written_over() -> None:
        time.sleep(0.05)                                                 # past the clock's own step
        kept.write_text("other words", encoding="utf-8")

    assert len("other words") == len("their words")
    assert repr(f"{kept} (rewritten)") in failure(written_over)
    assert repr(f"{kept} (rewritten)") in failure(lambda: kept.write_text("more words than there were",
                                                                          encoding="utf-8"))
    assert repr(str(kept)) in failure(lambda: kept.rename(tmp_path / "taken.txt"))
    said = failure(lambda: folder.rename(tmp_path / "gone"))
    assert "the folder itself (gone)" in said, said
    tree = ast.parse((REPO / "tests" / "conftest.py").read_text(encoding="utf-8"))
    guard, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_real_inputs_left_alone"]
    assert [ast.unparse(one) for one in guard.decorator_list] == ["pytest.fixture(scope='session', autouse=True)"]


def test_what_a_test_registers_goes_as_it_ends(request):
    """A test that starts the whole program, or the command line, registers every model of the folder. They go as the test
    ends, whether it passed or not, and only they do: a suite whose pages need a model would pass after such a test, and
    fail alone. What an earlier reading could not read, and that the folder was read, go before a test begins."""
    around_a_test = _guards(request)._models_read_by_no_test_before.__wrapped__
    kept, brought = "UMTESTKEPT", "UMTESTBROUGHT"
    registry.register(registry.ModelSpec(kept, ["a"], is_user_model=True, n_vars=1))
    found = registry.user_model_names()
    try:
        registry.load_errors.append((Path("torn"), "why"))
        a_test = around_a_test()
        next(a_test)
        assert registry._read_last is None and registry.load_errors == []
        registry.register(registry.ModelSpec(brought, ["a"], is_user_model=True, n_vars=1))
        registry.load_user_models()
        assert {brought, TYPED_MODEL} <= set(registry.user_model_names())
        with pytest.raises(StopIteration):
            next(a_test)
        assert registry.user_model_names() == found and kept in found
    finally:
        for name in (kept, brought):
            registry.unregister(name)


def test_a_missing_models_folder_lists_no_model(tmp_path, monkeypatch):
    """On a computer PRISM was just brought to there is no folder of models, nor one of inputs around it: nothing is
    listed, nothing fails and nothing is made by looking. The first model brought in makes the folder, and so does the
    first one saved; each is then the one listed."""
    inputs = tmp_path / "inputs"
    monkeypatch.setattr(config, "RESOURCES_ROOT", inputs)
    monkeypatch.setattr(config, "MODELS_PATH", inputs / "Models")

    def none_registered() -> None:
        for held, name, value in ((registry, "_SPECS", {}), (registry, "load_errors", []), (config, "VALID_MODELS", []),
                                  (config, "VALID_LABELS", [])):
            monkeypatch.setattr(held, name, value)

    def listed() -> tuple:
        registry.load_user_models()
        assert registry.load_errors == []
        return [path.name for path in model_store.list_user_models()], registry.user_model_names(), [
            name for name, _why in set_models.typed_models()]

    none_registered()
    assert listed() == ([], [], []) and not inputs.exists()
    placed = model_import.import_folder(model_import.read_folder(KEPT / _BUNDLE))
    assert placed == config.model_folder(TYPED_MODEL) and _files(inputs) == _DIGESTS
    assert listed() == ([f"{TYPED_MODEL}.json"], [TYPED_MODEL], [TYPED_MODEL])

    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "another" / "Models")
    none_registered()
    assert listed() == ([], [], []) and not (tmp_path / "another").exists()
    saved = two_drives_model()
    assert config.model_file(saved).is_file()
    assert listed() == ([f"{saved}.json"], [saved], [saved])
