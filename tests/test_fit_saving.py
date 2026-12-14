"""Saving a training as it goes: the kept fit's files, its lock and its identity's digests.

A training's fit is kept in a folder of its own: a header written once, the state of the last finished pass and the one
before it, and a lock file whose operating-system lock says a process is training it now. What the fit was trained with
is kept as its identity, among it a digest of the code that builds or trains the network, the libraries, and the
network's shape. A kept fit is resumed only while every one of those is what it was.

Here: the two generations of the state and what a torn save leaves readable, the save's deferred-cancel section, the
lock seen from this process and from another, and each digest of the identity with the first difference between two of
them; the code the trainer on sets of recordings keeps as it finishes loading; a stop before any pass was kept, and the
kept training's log. The training on sets of recordings saves through these (tests/test_set_training.py).

And the session a training keeps its fit through (``fit_state.FitSession``; the set trainer's is
``set_fit_state.SetFitSession``), on a set training's session made here and handed each pass as the trainer hands it: a
save that fails is warned and the training goes on, from the first pass on; a log that cannot be written leaves each
pass saved and is warned of once; a newest state that cannot be read is set aside and the pass before it resumed; a
resume is refused while another handle holds the lock, and for a record gone since it was listed; a kept training
marked as one that cannot be resumed keeps its files and lets its lock go; a posterior that cannot be written leaves the
finished training kept and unlocked, and one written removes it; a stop is kept with how it stopped, and the listing
says it; a resumed training clears the stop an earlier process recorded at its first save, and resumes from the last
good pass after failed saves; the fit's time is read off the monotonic clock; a name given by hand lasts through the
passes saved after it.
"""
import ast
import copy
import importlib
import inspect
import linecache
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import sbi
from core import config, runs
from core.Helpers import file_manager
from core.refusals import Refusal
from core.SBI import fit_state
from core.SBI.fit_state import (SBI_TRAINER_FILES, STATE, STATE_PREV, Difference, FitLock, code_digests,
                                first_difference, libraries, load_state, running, save_state, trainer_files_digest)
from core.SBI.set_fit_state import DESIGN, SetFitSession, kept_set_fits
from tests._fixtures import calls_that_speak, code_only, run_by


# ── the two generations of the state ─────────────────────────────────────────────────────────────
def test_a_pass_is_saved_with_the_one_before_it_kept_beside_it(tmp_path):
    """Each save moves the last pass to ``state.prev.pt`` and puts the new one at ``state.pt``, so the
    pass before the last is always one file away; ``load_state`` takes the newest."""
    save_state(tmp_path, {"passes": 1})
    save_state(tmp_path, {"passes": 2})
    assert torch.load(tmp_path / STATE)["passes"] == 2
    assert torch.load(tmp_path / STATE_PREV)["passes"] == 1
    state = load_state(tmp_path)
    assert (state["passes"], state["_state_file"]) == (2, "state.pt"), state
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("step", ["write", "first_rename", "second_rename", "unreadable"])
def test_a_save_torn_at_each_of_its_steps_leaves_the_last_good_pass_readable(tmp_path, monkeypatch, step):
    """A save is a write to a temporary file, a rename of the last pass to the previous one, then a
    rename of the temporary file to the last pass. Torn at the write or at the first rename, both
    files are as they were; torn between the renames, the last pass is read from the previous file; a
    last-pass file that cannot be read gives the pass before it. No temporary file is left either way."""
    save_state(tmp_path, {"passes": 1})
    save_state(tmp_path, {"passes": 2})
    kept = {name: (tmp_path / name).read_bytes() for name in (STATE, STATE_PREV)}
    renames = []
    if step == "unreadable":
        (tmp_path / STATE).write_bytes(kept[STATE][:10])
    else:
        real_replace = os.replace
        fail_at = {"first_rename": 1, "second_rename": 2}.get(step)

        def _torn_write(obj, fh, *args, **kwargs):
            fh.write(b"half a pass")
            raise OSError("the disk is full")

        def _replace(src, dst):
            renames.append(Path(dst).name)
            if len(renames) == fail_at:
                raise OSError("the volume went away")
            real_replace(src, dst)

        with monkeypatch.context() as patch:
            if step == "write":
                patch.setattr(file_manager.torch, "save", _torn_write)
            else:
                patch.setattr(file_manager.os, "replace", _replace)
            with pytest.raises(OSError):
                save_state(tmp_path, {"passes": 3})

    state = load_state(tmp_path)
    if step in ("write", "first_rename"):
        assert {name: (tmp_path / name).read_bytes() for name in (STATE, STATE_PREV)} == kept
        assert (state["passes"], state["_state_file"]) == (2, "state.pt"), state
    elif step == "second_rename":
        assert not (tmp_path / STATE).exists()
        assert (state["passes"], state["_state_file"]) == (2, "state.prev.pt"), state
    else:
        assert (state["passes"], state["_state_file"]) == (1, "state.prev.pt"), state
    if step in ("first_rename", "second_rename"):
        # the last pass moves aside first, the new one lands second
        assert renames == [STATE_PREV, STATE][:fail_at], renames
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("refused_at", [1, 2])
def test_a_rename_another_program_refuses_for_a_moment_is_tried_again(tmp_path, monkeypatch, refused_at):
    """On Windows a file another program holds for a moment (a virus scanner, say) refuses a rename;
    each of the save's two renames is tried again, so the save lands, with the pass before it kept
    beside it and no temporary file left."""
    save_state(tmp_path, {"passes": 1})
    save_state(tmp_path, {"passes": 2})
    renames, real_replace = [], os.replace

    def _replace(src, dst):
        renames.append(Path(dst).name)
        if len(renames) == refused_at:
            raise PermissionError(13, "another program holds the file")
        real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(file_manager.os, "replace", _replace)
        save_state(tmp_path, {"passes": 3})
    assert load_state(tmp_path)["passes"] == 3
    assert torch.load(tmp_path / STATE_PREV, weights_only=False)["passes"] == 2
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_save_runs_inside_the_deferred_cancel_section(tmp_path, monkeypatch):
    """A stop asked for in the window is taken at the next record the run writes; inside the section it
    waits, so no record can stop a save between its two renames."""
    seen = []
    real_save = fit_state.atomic_torch_save

    def _spy(*args, **kwargs):
        seen.append(runs.cancel_is_deferred())
        return real_save(*args, **kwargs)

    monkeypatch.setattr(fit_state, "atomic_torch_save", _spy)
    save_state(tmp_path, {"passes": 1})
    assert seen == [True]
    assert not runs.cancel_is_deferred()


def test_nothing_prints_or_logs_inside_a_saved_pass():
    """Under the window every print and every record passes a cancel checkpoint, so one said inside the
    save would let a Cancel stop it between its two renames. Read on the parsed code of the save and of
    every function of the program's own it reaches by name, the atomic writer's helpers among them, so a
    helper the save gains later is read too, and a docstring that quotes the rule cannot trip it."""
    ran = run_by(fit_state.save_state)
    reached = {f"{f.__module__}.{f.__name__}" for f in ran}
    assert {"core.SBI.fit_state.save_state", "core.Helpers.file_manager.atomic_torch_save",
            "core.Helpers.file_manager._atomic_write", "core.Helpers.file_manager._replace_retrying",
            "core.Helpers.file_manager._discard"} <= reached, reached
    for fn in ran:
        said = calls_that_speak(code_only(fn))
        assert said == [], f"{fn.__module__}.{fn.__name__} speaks inside a saved pass: {said}"
    # the scan sees each kind of call it should flag
    assert len(calls_that_speak("def f():\n    log.info('x')\n    print('y')\n    sys.stderr.write('z')\n")) == 3


# ── the lock ─────────────────────────────────────────────────────────────────────────────────────
_HOLDER = ("import sys, time\n"
           "from core.SBI.fit_state import FitLock\n"
           "lock = FitLock(sys.argv[1])\n"
           "print('held' if lock.acquire() else 'refused', flush=True)\n"
           "time.sleep(60)\n")


def _first_line(proc, timeout_s: float) -> str:
    """The child's first line of output, or a failure once ``timeout_s`` has passed without one."""
    lines = queue.Queue()
    threading.Thread(target=lambda: lines.put(proc.stdout.readline()), daemon=True).start()
    try:
        return lines.get(timeout=timeout_s).strip()
    except queue.Empty:
        pytest.fail(f"the child printed nothing in {timeout_s} s")


def test_a_held_lock_reads_as_running_here_and_in_another_process_until_its_holder_dies(tmp_path):
    """The lock is the operating system's, on one byte of the lock file, and it belongs to an open
    handle: another handle in the same process cannot take it, a process that dies lets it go, and a
    lock file nobody holds says only that a process once trained here."""
    assert not running(tmp_path)
    holder = FitLock(tmp_path)
    assert holder.acquire() and holder.held
    assert running(tmp_path)
    other = FitLock(tmp_path)
    assert not other.acquire() and not other.held
    holder.release()
    assert not holder.held and not running(tmp_path)
    holder.release()                                    # a second release does nothing

    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    with subprocess.Popen([sys.executable, "-c", _HOLDER, str(tmp_path)], cwd=str(config.REPO_ROOT),
                          env=env, stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert _first_line(proc, 120) == "held"
            assert running(tmp_path)
        finally:
            proc.kill()
            proc.wait()
    # The system lets a dead process's lock go as it closes the process's handles; give it a moment.
    deadline = time.monotonic() + 10
    while running(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not running(tmp_path)


# ── the identity's digests ───────────────────────────────────────────────────────────────────────
_PROBE = ("def f(x):\n"
          "    # the first wording\n"
          "    return x + 1\n"
          "\n"
          "\n"
          "def g(x):\n"
          "    return x * 2\n")


def test_the_code_digest_moves_with_an_edit_inside_a_named_function_and_not_outside_it(tmp_path, monkeypatch):
    """A named function's digest is read from its source as the file stands, so an edit of its own
    lines moves it, a comment included, and an edit of another function in the same file, or of the
    lines above it, does not."""
    probe = tmp_path / "fit_code_probe.py"
    probe.write_text(_PROBE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        before = code_digests(("fit_code_probe.f",))
        assert set(before) == {"fit_code_probe.f"} and before["fit_code_probe.f"] != "unreadable", before

        probe.write_text(_PROBE.replace("return x * 2", "return 2 * x + 0"), encoding="utf-8")
        linecache.checkcache()
        assert code_digests(("fit_code_probe.f",)) == before, "an edit outside the function moved its digest"

        # Lines added above the function, read as a new process reads them, the module loaded afresh:
        # the function's text is the same wherever it now starts, and so is its digest.
        above = "import os\n\n\n"
        sys.modules.pop("fit_code_probe", None)
        probe.write_text(above + _PROBE, encoding="utf-8")
        linecache.checkcache()
        importlib.invalidate_caches()
        assert code_digests(("fit_code_probe.f",)) == before, "an edit above the function moved its digest"

        probe.write_text(above + _PROBE.replace("the first wording", "a second, longer wording"), encoding="utf-8")
        linecache.checkcache()
        assert code_digests(("fit_code_probe.f",)) != before, "an edit of the function's comment was not seen"
    finally:
        # Taken out of the module table here rather than through the monkeypatch fixture: the fixture
        # puts back at its teardown whatever it took out, which would leave the probe imported.
        sys.modules.pop("fit_code_probe", None)


def test_the_code_digest_kept_for_a_process_is_the_code_it_loaded(tmp_path, monkeypatch):
    """A process runs the code it imported, while its file can be edited afterwards and is then read
    as it stands. The digest a fit records is the one kept when the code was loaded, so a window left
    open across an edit does not record the edited file as the code it trains with."""
    importlib.import_module("core.SBI.set_training")   # its own remembering lands in the process's store
    monkeypatch.setattr(fit_state, "_LOADED", {})      # this test's store, put back at its end
    probe = tmp_path / "fit_code_probe.py"
    probe.write_text(_PROBE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    names = ("fit_code_probe.f",)
    try:
        fit_state.remember_loaded_code(names)
        kept = fit_state.loaded_code(names)
        assert kept == code_digests(names) and kept["fit_code_probe.f"] != "unreadable", kept

        probe.write_text(_PROBE.replace("the first wording", "a second, longer wording"), encoding="utf-8")
        linecache.checkcache()
        assert code_digests(names) != kept, "the edit on disk was not seen"
        assert fit_state.loaded_code(names) == kept, "the kept digest followed the file, not the loaded code"
        fit_state.remember_loaded_code(names)
        assert fit_state.loaded_code(names) == kept, "remembering again replaced the first digest"
    finally:
        sys.modules.pop("fit_code_probe", None)         # for the reason the test above gives


# Reads the digests of one name of the kept fit's machinery and compares two identities, then prints whether the
# process holds the simulation set's checkpoint, the one module of today's training still in the program.
_READS_NOTHING_OF_TODAY = (
    "import json, sys\n"
    "from core.SBI import fit_state\n"
    "fit_state.code_digests(('core.SBI.fit_state.first_difference',))\n"
    "fit_state.first_difference({'settings': {'a': 1.0}}, {'settings': {'a': 2.0}}, ('settings',))\n"
    "print(json.dumps([m for m in ('core.SBI.training_checkpoint',) if m in sys.modules]))\n")


def test_reading_a_codes_digests_imports_no_module_of_todays_training():
    """The kept fit's machinery reads the digests of the code it is handed, importing each name's module as it is
    named and nothing else, and compares two identities with its own canonical form: a set training, which holds its
    own code to its digests, loads no module of today's training by doing so."""
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    done = subprocess.run([sys.executable, "-c", _READS_NOTHING_OF_TODAY], cwd=str(config.REPO_ROOT), env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]", done.stdout


def test_the_training_code_keeps_its_digests_as_it_finishes_loading():
    """Each module that builds or trains the network of a training on sets of recordings takes the digests of its
    named code as its last statement, once every named module has loaded, so the code a process keeps is the code it
    runs; and every name of that code reads."""
    from core.SBI import set_fit_state, set_inference, set_rounds, set_training
    for module in (set_training, set_rounds, set_inference):
        last = ast.parse(inspect.getsource(module)).body[-1]
        assert ast.unparse(last) == "set_fit_state.remember_loaded(__name__)", (module.__name__, ast.unparse(last))
    kept = fit_state.loaded_code(set_fit_state.SET_FIT_CODE)
    assert set(kept) == set(set_fit_state.SET_FIT_CODE)
    assert [name for name, digest in kept.items() if digest == "unreadable"] == []


def _copy_trainer_files(root: Path, *, crlf: bool = False, change_base: bool = False) -> Path:
    installed = Path(sbi.__file__).parent
    for rel in SBI_TRAINER_FILES:
        data = bytearray((installed / rel).read_bytes())
        if crlf:
            data = bytearray(bytes(data).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        if change_base and rel.endswith("/base.py"):
            at = next(i for i, byte in enumerate(data) if chr(byte).isalpha())
            data[at] ^= 0x20                            # one letter's case, so no line end is made
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(bytes(data))
    return root


def test_the_libraries_name_their_versions_and_a_digest_of_sbis_trainer_files(tmp_path):
    """The trainer is sbi's, so a kept fit names the versions it was trained under and a digest of the
    files of sbi's trainer, read with Windows line ends as Unix ones, so a reinstall that only rewrites
    the line ends is not a change."""
    libs = libraries()
    assert set(libs) == {"torch", "sbi", "nflows", "sbi_trainer_files"}
    assert libs["sbi"] == "0.26.1" and libs["nflows"] == "0.14" and libs["torch"] == torch.__version__, libs
    assert libs["sbi_trainer_files"] == trainer_files_digest()
    installed = trainer_files_digest()
    assert trainer_files_digest(_copy_trainer_files(tmp_path / "same")) == installed
    assert trainer_files_digest(_copy_trainer_files(tmp_path / "changed", change_base=True)) != installed
    assert trainer_files_digest(_copy_trainer_files(tmp_path / "windows", crlf=True)) == installed


def test_the_libraries_are_kept_at_load_and_read_at_first_use_when_they_cannot_be_read_then(monkeypatch):
    """The libraries are kept as the code's digests are, when the module that trains the network finishes loading
    (``remember_loaded_code``): their first reading stands for the rest of the process, so a library reinstalled
    afterwards (its files on disk now another version) moves nothing a fit records, and remembering again keeps the
    first reading. Libraries that cannot be read then (a file of sbi's trainer another program holds for a moment) fail
    nothing there: they are read at their first use instead, which says why if they still cannot be. Each leg reads
    into a store of its own, so the process's reading is as it was when the test ends."""
    first = fit_state.libraries()
    real = fit_state.libraries
    monkeypatch.setattr(fit_state, "_LOADED_LIBRARIES", {})
    fit_state.remember_loaded_code(())
    assert fit_state._LOADED_LIBRARIES == first, "the libraries were not kept when the code was remembered"
    monkeypatch.setattr(fit_state, "libraries", lambda: {**real(), "sbi": "0.27.0"})
    assert fit_state.loaded_libraries() == first, "a library reinstalled after load moved what a fit records"
    fit_state.remember_loaded_code(())
    assert fit_state.loaded_libraries() == first, "remembering again replaced the first reading"

    def held():
        raise PermissionError(13, "The process cannot access the file because another process is using it")

    monkeypatch.setattr(fit_state, "_LOADED_LIBRARIES", {})
    monkeypatch.setattr(fit_state, "libraries", held)
    fit_state.remember_loaded_code(())
    assert fit_state._LOADED_LIBRARIES == {}
    with pytest.raises(PermissionError):
        fit_state.loaded_libraries()
    monkeypatch.setattr(fit_state, "libraries", real)
    assert fit_state.loaded_libraries() == first


def test_the_first_difference_is_named_by_its_part_and_its_name():
    """Two identities are compared part by part, in order, and a part's names one by one, so what a
    refusal names is the first thing that changed; a part the present cannot say is not compared."""
    kept = {"simulation": {"n_runs": 4, "prior_fingerprint": "a"}, "batches": 4,
            "settings": {"hidden_features": 8, "learning_rate": 0.001}, "network": "x"}

    def now(**parts):
        return {**copy.deepcopy(kept), **parts}

    assert first_difference(kept, now()) is None
    assert first_difference(kept, now(simulation={"n_runs": 4, "prior_fingerprint": "b"})) == \
        Difference("simulation", "prior_fingerprint", "a", "b")
    assert first_difference(kept, now(settings={"hidden_features": 8, "learning_rate": 0.0010000000000000002})) \
        == Difference("settings", "learning_rate", 0.001, 0.0010000000000000002)
    without_network = now()
    del without_network["network"]
    assert first_difference(kept, without_network) is None
    assert first_difference(kept, now(network="y")) == Difference("network", "network", "x", "y")
    assert first_difference(kept, now(batches=5)) == Difference("batches", "batches", 4, 5)
    assert first_difference(kept, now(batches=5, simulation={"n_runs": 5, "prior_fingerprint": "a"})) == \
        Difference("simulation", "n_runs", 4, 5)
    added = first_difference(kept, now(settings={"hidden_features": 8, "learning_rate": 0.001, "dropout": 0.1}))
    assert (added.part, added.name, added.now) == ("settings", "dropout", 0.1), added
    assert first_difference({"settings": {"band": (0.5, 2.0)}}, {"settings": {"band": [0.5, 2.0]}}) is None
    # Values are compared as the record's text carries them, so two NaNs are alike; a name only the kept
    # identity has is a difference too (a name the code list dropped), the kept identity's names are read
    # first and in their order, and a part only the present has is a difference.
    assert first_difference({"s": {"x": float("nan")}}, {"s": {"x": float("nan")}}, ("s",)) is None
    assert first_difference({"s": {"a": 1, "b": 2}}, {"s": {"b": 2}}, ("s",)) == Difference("s", "a", 1, None)
    assert first_difference({"s": {"a": 1, "b": 2}}, {"s": {"b": 3, "a": 4}}, ("s",)).name == "a"
    assert first_difference({}, {"network": "x"}, ("network",)) == Difference("network", "network", None, "x")


# ── a kept training's folder: its removal and its log ────────────────────────────────────────────
def test_a_stop_before_any_pass_is_kept_removes_the_folder_through_the_stores_patient_removal(
        store, monkeypatch, caplog):
    """A training stopped before any pass was kept removes the folder its failed first save made. On Windows another
    program (a virus scanner, an Explorer preview) can hold a file in it for a moment, so the folder is removed as the
    store removes a record: a removal refused for a moment is tried again, and nothing is left behind."""
    session = fit_state.FitSession(store, identity={}, region=None, posterior_name="", note="", cfg=None, config={},
                                   parents={}, fingerprints={})
    folder = store.new_fit_dir()
    folder.mkdir(parents=True)
    (folder / "header.pt").write_bytes(b"a header its first state never followed")
    session.path, session._lock = folder, FitLock(folder)
    assert session._lock.acquire()
    tries, real_rmtree = [], shutil.rmtree

    def held_for_a_moment(path, *args, **kwargs):
        tries.append(Path(path))
        if len(tries) == 1:
            raise PermissionError(13, "The process cannot access the file because another process is using it",
                                  str(path))
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", held_for_a_moment)
    caplog.set_level(logging.INFO, logger="core")
    session.stopped(KeyboardInterrupt())
    assert tries == [folder, folder] and not folder.exists()
    assert not running(folder)
    said = [rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING"]
    assert said == [], said


def test_the_kept_trainings_log_is_written_whole_or_not_at_all(store, tmp_path, monkeypatch):
    """The log is written as every other file of a kept training is, to a file beside it that then replaces it, so a
    write that fails leaves the log as it stood, never torn or emptied, and no file beside it: one that fails before a
    file is opened (a record no encoding can write, as a file's name read from another system can be), and one that
    fails once the new log is written beside the old, at the rename that would replace it (another program holds the
    log, on every try)."""
    session = fit_state.FitSession(store, identity={}, region=None, posterior_name="", note="", cfg=None, config={},
                                   parents={}, fingerprints={})
    session.path = tmp_path
    with runs.capture_run() as run_log:
        session.log_before = "12:00:00 info the first process\n"
        session._write_log()
        whole = (tmp_path / "log.txt").read_bytes()
        assert whole == (session.log_before + run_log.text()).encode("utf-8")
        session.log_before = "12:00:00 info a record no encoding can write \ud800\n"
        with pytest.raises(UnicodeEncodeError):
            session._write_log()
        assert (tmp_path / "log.txt").read_bytes() == whole, "a write that failed tore the log or emptied it"

        def held(src, dst):
            raise PermissionError(13, "The process cannot access the file because another process is using it",
                                  str(dst))

        session.log_before = "12:00:00 info the first process, and a second one since\n"
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", held)
            with pytest.raises(PermissionError):
                session._write_log()
    assert (tmp_path / "log.txt").read_bytes() == whole, "a write that failed at its rename changed the log"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.txt"], "a write that failed left a file beside the log"


# ── resuming a kept training ─────────────────────────────────────────────────────────────────────
def test_every_refusal_of_a_simulation_set_that_no_longer_matches_is_of_the_one_class_a_resume_marks():
    """A resumed training marks its kept record as one that cannot be resumed only for a simulation set
    that no longer matches what it was trained on, which it tells from any other error by the error's
    class; so every refusal the check of a set makes is of that class, and a refusal of another class
    would leave the kept training to be tried again and again."""
    from core.SBI import training_checkpoint
    raised = [n for n in ast.walk(ast.parse(code_only(training_checkpoint.verify))) if isinstance(n, ast.Raise)]
    assert raised and all(isinstance(n.exc, ast.Call) and ast.unparse(n.exc.func) == "CheckpointMismatch"
                          for n in raised), [ast.unparse(n) for n in raised]


# ── a kept training's session: its saves, its failures and its stops ────────────────────────────────────────────
def _session(store):
    """A set training's session as the set trainer makes one, before its fit begins: the parts of its identity known
    then (the settings and the network's shape come with the first pass)."""
    identity = {"design": DESIGN, "prior": "p", "family": {}, "sets": [], "simulator": "s", "clock": "c", "code": {},
                "libraries": {}, "kernel": {}}
    return SetFitSession(store, identity=identity, region=None, posterior_name="post", note="kept", cfg=None,
                         config={"model": "M"}, parents={}, fingerprints={})


def _pass(n: int, *, started: "float | None" = None):
    """The trainer's hand-over of pass ``n``: the pass's snapshot (its validation losses so far, falling, and a
    tensor of its own) and the fit's start, stamped ``started`` on the computer's clock (now when None)."""
    snapshot = {"passes": n, "summary": {"validation_loss": [1.0 / k for k in range(1, n + 1)]},
                "weights": torch.full((3,), float(n))}
    start = {"started": time.time() if started is None else started, "settings": {"seed": 1}, "network": "net"}
    return lambda: (snapshot, start)


def _reopen(store, fit_id: str, path: Path) -> SetFitSession:
    """The kept training ``fit_id`` in ``path`` reopened to be resumed, as the listing hands it to a resume."""
    return SetFitSession.reopen(store, SimpleNamespace(id=fit_id, path=path), cfg=None)


def _warned(caplog) -> list:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def _body(store, fit_id: str) -> dict:
    return store.get("fit", fit_id).body


_FULL = OSError(28, "No space left on device")


def test_a_save_that_fails_is_warned_and_the_training_goes_on(store, monkeypatch, caplog):
    """A save that fails (a full disk, a file another program holds) is warned and never stops the training: one that
    fails before any pass is kept keeps nothing, and the next pass saves into the same folder; one that fails later
    leaves the kept training at its last good pass, says so on its record, and the next save that goes through clears
    it."""
    caplog.set_level(logging.INFO, logger="core")
    session, real, failing = _session(store), fit_state.save_state, set()

    def save(path, state):
        if state["passes"] in failing:
            raise _FULL
        return real(path, state)

    monkeypatch.setattr(fit_state, "save_state", save)
    failing.add(1)
    session.save_pass(_pass(1))
    assert (session.id, session.passes) == (None, 0)
    session.save_pass(_pass(2))
    assert session.passes == 2 and len(list(session.path.parent.iterdir())) == 1, "a failed first save left a folder"
    failing.add(3)
    session.save_pass(_pass(3))
    assert session.passes == 2 and _body(store, session.id)["save_error"] == (
        f"the last save failed (OSError: {_FULL}); the kept training stands at pass 2")
    session.save_pass(_pass(4))
    body = _body(store, session.id)
    assert (body["save_error"], body["progress"]["passes"], load_state(session.path)["passes"]) == (None, 4, 4)
    assert _warned(caplog) == [f"[fit] the last save failed: OSError: {_FULL}; nothing is kept yet.",
                               f"[fit] the last save failed: OSError: {_FULL}; the kept training stands at pass 2."]
    session.stopped(KeyboardInterrupt())


def test_a_log_that_cannot_be_written_leaves_each_pass_saved_and_is_warned_once(store, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="core")
    session = _session(store)

    def unwritable():
        raise PermissionError(13, "The process cannot access the file", "log.txt")

    monkeypatch.setattr(session, "_write_log", unwritable)
    for n in (1, 2, 3):
        session.save_pass(_pass(n))
    assert session.passes == 3 and _body(store, session.id)["progress"]["passes"] == 3
    (warned,) = _warned(caplog)
    assert warned.startswith("[fit] could not write the kept training's log after pass 1 (PermissionError") and \
        warned.endswith("); the pass is saved, and the next pass tries the log again."), warned
    session.stopped(KeyboardInterrupt())


def test_a_newest_state_that_cannot_be_read_is_set_aside_and_the_pass_before_it_resumed(store, caplog):
    """The newest state torn by something outside the save (a disk fault, a hand) is read past: the resume starts from
    the pass before it, and says so. The reopen moves nothing; the first save moves the unreadable file aside, under a
    name no reader reads, before it saves, so the save's rotation never renames it over the last good pass."""
    caplog.set_level(logging.INFO, logger="core")
    session = _session(store)
    for n in (1, 2):
        session.save_pass(_pass(n))
    session.stopped(KeyboardInterrupt())
    path, fit_id = session.path, session.id
    (path / STATE).write_bytes(b"torn")
    resumed = _reopen(store, fit_id, path)
    assert resumed.passes == 1 and torch.equal(resumed.resume_pair[1]["weights"], torch.full((3,), 1.0))
    assert _warned(caplog) == [f"[fit] the newest saved pass of the kept training {fit_id} could not be read; it "
                               f"resumes from the pass before it, pass 1."]
    assert (path / STATE).read_bytes() == b"torn", "the reopen moved a file"
    resumed.save_pass(_pass(2))
    assert (path / "state.unreadable.pt").read_bytes() == b"torn"
    assert load_state(path)["passes"] == 2 and _body(store, fit_id)["progress"]["processes"] == 2
    resumed.stopped(KeyboardInterrupt())


def test_a_resume_is_refused_while_another_handle_holds_the_lock_and_for_a_record_gone_since(store):
    session = _session(store)
    session.save_pass(_pass(1))
    path, fit_id = session.path, session.id
    with pytest.raises(Refusal) as refused:
        _reopen(store, fit_id, path)
    assert (refused.value.field, str(refused.value)) == (
        "resume_fit", f"The kept training {fit_id} is being trained by a running process.")
    assert running(path), "the refused reopen let the training's lock go"
    session.stopped(KeyboardInterrupt())
    assert not running(path)
    store.delete("fit", fit_id)
    with pytest.raises(Refusal) as refused:
        _reopen(store, fit_id, path)
    assert str(refused.value) == f"There is no kept training with the id {fit_id!r} in the store."


def test_a_kept_training_marked_as_one_that_cannot_be_resumed_keeps_its_files_and_lets_its_lock_go(store):
    session = _session(store)
    for n in (1, 2):
        session.save_pass(_pass(n))
    session.stopped(KeyboardInterrupt())
    path, fit_id = session.path, session.id
    files = {p.name: p.read_bytes() for p in path.iterdir() if p.name != "manifest.json"}
    resumed = _reopen(store, fit_id, path)
    assert running(path)
    resumed.mark_unresumable("its rows no longer give the kept fit")
    assert not running(path)
    body = _body(store, fit_id)
    assert body["unresumable"] == "its rows no longer give the kept fit"
    assert fit_state.state_word(path, body) == "cannot be resumed"
    assert {p.name: p.read_bytes() for p in path.iterdir() if p.name != "manifest.json"} == files
    with pytest.raises(Refusal) as refused:
        _reopen(store, fit_id, path)
    assert str(refused.value) == f"The kept training {fit_id} cannot be resumed: its rows no longer give the kept fit."


def test_a_posterior_that_cannot_be_written_leaves_its_finished_training_kept_and_unlocked(store):
    """The fit ended, and the posterior's write failed: the record is kept as finished, its lock let go, and the note
    the stage's error carries names it. A posterior written removes the record."""
    session = _session(store)
    for n in (1, 2):
        session.save_pass(_pass(n))
    session.finished()
    session.stopped(_FULL)
    path, fit_id = session.path, session.id
    body = _body(store, fit_id)
    assert not running(path) and body["complete"] is True
    assert (body["stopped"]["on_purpose"], body["stopped"]["reason"]) == (False, f"OSError: {_FULL}")
    assert fit_state.state_word(path, body) == "finished"
    note = session.kept_note()
    assert (note.id, note.passes, note.resumed, note.saved_here, note.processes) == (fit_id, 2, False, True, 1)
    written = _session(store)
    written.save_pass(_pass(1))
    written.finished()
    written.done("post")
    assert not written.path.exists() and [row.id for row in store.list("fit")] == [fit_id]


@pytest.mark.parametrize("stop, word, reason", [
    (KeyboardInterrupt(), "kept when stopped", "KeyboardInterrupt"),
    (RuntimeError("the card\n fell over"), "stopped unexpectedly", "RuntimeError: the card fell over"),
], ids=["on purpose", "by a failure"])
def test_a_stop_is_kept_with_how_it_stopped_and_the_listing_says_it(store, stop, word, reason):
    session = _session(store)
    session.save_pass(_pass(1))
    session.stopped(stop)
    body = _body(store, session.id)
    assert (body["stopped"]["on_purpose"], body["stopped"]["reason"]) == (word == "kept when stopped", reason)
    assert fit_state.state_word(session.path, body) == word
    (listed,) = kept_set_fits(store)
    assert (listed.id, listed.state, listed.stopped_on_purpose, listed.stop_reason, listed.passes, listed.processes) \
        == (session.id, word, word == "kept when stopped", reason, 1, 1)


def test_a_resumed_training_clears_the_old_stop_at_its_first_save_and_resumes_after_failed_saves(store, monkeypatch):
    """A resumed training that saves no pass leaves the record as it found it: the earlier stop still describes it. Its
    first save clears that stop, so a process killed after it reads as stopped unexpectedly. A training whose later
    saves failed resumes from its last good pass."""
    session, real = _session(store), fit_state.save_state
    session.save_pass(_pass(1))
    with monkeypatch.context() as patch:
        patch.setattr(fit_state, "save_state", lambda path, state: (_ for _ in ()).throw(_FULL))
        session.save_pass(_pass(2))
    session.stopped(RuntimeError("boom"))
    path, fit_id = session.path, session.id
    assert _body(store, fit_id)["save_error"] == (
        f"the last save failed (OSError: {_FULL}); the kept training stands at pass 1")
    unsaved = _reopen(store, fit_id, path)
    assert unsaved.passes == 1
    unsaved.stopped(KeyboardInterrupt())
    assert _body(store, fit_id)["stopped"]["reason"] == "RuntimeError: boom"
    resumed = _reopen(store, fit_id, path)
    assert fit_state.save_state is real
    resumed.save_pass(_pass(2))
    body = _body(store, fit_id)
    assert (body["stopped"], body["save_error"], body["progress"]["passes"], body["progress"]["processes"]) == (
        None, None, 2, 2)
    resumed._release()                                   # the process dies without a word
    assert fit_state.state_word(path, _body(store, fit_id)) == "stopped unexpectedly"


def test_the_fits_time_is_read_off_the_monotonic_clock(store, monkeypatch):
    """The fit's start is stamped on the computer's clock and read onto the monotonic clock once, at the first save;
    after that a setting of the computer's clock moves nothing. A resumed training counts the earlier processes' time
    from its record."""
    real = time.time
    session = _session(store)
    session.save_pass(_pass(1, started=real() - 5.0))
    first = _body(store, session.id)["progress"]["wall_seconds"]
    assert 5.0 <= first < 6.0, first
    monkeypatch.setattr(fit_state.time, "time", lambda: real() - 7200.0)   # the clock set back two hours
    session.save_pass(_pass(2, started=real() - 5.0))
    second = _body(store, session.id)["progress"]["wall_seconds"]
    assert first <= second < first + 1.0 and first <= session.wall_seconds() < first + 1.0, (first, second)
    session.stopped(KeyboardInterrupt())
    resumed = _reopen(store, session.id, session.path)
    assert resumed.wall_seconds() == second
    resumed.stopped(KeyboardInterrupt())


def test_a_kept_training_renamed_keeps_its_name_through_the_passes_saved_after(store):
    """A kept training named through the store (Records, or ``artifacts`` on the command line) keeps that name: every
    pass a resume saves rewrites the record's body and keeps who began it, its name among them, in the folder the
    record was moved to under it."""
    session = _session(store)
    session.save_pass(_pass(1))
    session.stopped(KeyboardInterrupt())
    fit_id = session.id
    assert store.rename("fit", fit_id, "kept_by_hand").name == "kept_by_hand"
    folder = store.path("fit", fit_id)
    resumed = _reopen(store, fit_id, folder)
    resumed.save_pass(_pass(2))
    resumed.stopped(KeyboardInterrupt())
    record = store.get("fit", fit_id)
    assert (record.name, record.body["progress"]["passes"], record.body["posterior_name"]) == ("kept_by_hand", 2, "post")
    assert store.path("fit", fit_id) == folder
