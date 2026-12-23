"""Fixtures for tests/ (the root conftest.py sets the environment and the marker skips).

`qapp` is the one QApplication a process may hold; ``tests/_fixtures.qt_app()`` is the same
expression as a plain call, which is what the GUI suites use. The settings, dialog and drawing-code
fixtures at the end, the two that stand in for the entry point's plain Windows message and put back
the streams it binds, the one that lets go what the builders made, the one that stands in for
bringing a window to the front and the one that stands in for the requests made of Windows, are
autouse at session and function scope, and the check that no panel outlives its module at module
scope; a test requests the last two by name, ``brought_forward`` and ``windows_asked``, to read what
each kept, and no other by name. One more, at session scope, sets what is alive once the suites are
collected aside from the collector of cycles, so that the collection each test's end asks for walks
only what the tests made since. And one, the first set up, clears the two settings of the environment
the suites must not read, ``PRISM_ARTIFACTS`` and ``PRISM_VRAM_CEILING_GIB``, for the whole session.

The inputs the suites read are a copy of ``tests/inputs`` the root conftest.py makes for each run, never the
models a person keeps in the repository's ``Resources``: one session fixture holds the run to that copy, one
holds the copy to what it held, and one watches the person's folder from outside, opening no file of it.
"""
import os
import stat
from pathlib import Path

import pytest

#: The settings of the environment a person exports in a shell for a check or a run, which the suites must not read:
#: the records' root, and the memory limit of a simulation batch, which takes precedence over the one Settings keeps.
CLEARED_SETTINGS = ("PRISM_ARTIFACTS", "PRISM_VRAM_CEILING_GIB")

#: The folder of the inputs a person keeps, their own models in it, or nothing, or not there: no suite reads it.
REAL_INPUTS = Path(__file__).resolve().parents[1] / "Resources"


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="session", autouse=True)
def _environment_settings_cleared():
    """``CLEARED_SETTINGS`` are cleared for the whole session, before any other fixture of any scope is set up, and
    put back at its end, so that a run reads neither whatever the shell that started it exports, as the gate's run,
    which clears both itself, reads neither. Exported, the memory limit's number takes precedence over the limit
    Settings keeps and greys its options, which the tests of that group do not expect unless they set it, and every run
    a test starts records it as the run's limit; and the records' root moves the folder ``_sandbox_default_store``
    watches as the real Artifacts/. A test or a fixture that needs either sets it itself, with ``monkeypatch``, which
    puts it back cleared. The clearing is the session's, once, and not each test's: ``tests/test_tool.py``'s
    ``tool_env`` sets the records' root for its module's tests, which run the tool in the process, and a clearing at
    each test's start, after it, would take the root away from them and let the tool write into the real Artifacts/."""
    with pytest.MonkeyPatch.context() as patch:
        for name in CLEARED_SETTINGS:
            patch.delenv(name, raising=False)
        yield


@pytest.fixture(scope="session", autouse=True)
def _sandbox_default_store(tmp_path_factory, _environment_settings_cleared):
    """Every stage now WRITES its artifact, so the whole session runs against a temp root; the real
    Artifacts/ must gain nothing. Replaces the per-suite PERSIST_OBSERVATIONS / _CKPT_DIRS_AT_IMPORT
    sandboxing the runners used to carry. The root is read once the environment's settings are cleared,
    so the folder watched is the real Artifacts/ whatever the shell exports."""
    from core import config
    from core.artifacts import ArtifactStore, set_default_store
    real = config.artifacts_root()
    before = {p for p in real.rglob("*")} if real.exists() else set()
    set_default_store(ArtifactStore(tmp_path_factory.mktemp("artifacts")))
    yield
    after = {p for p in real.rglob("*")} if real.exists() else set()
    assert after == before, f"the suite wrote into {real}: {sorted(map(str, after - before))[:5]}"


@pytest.fixture(scope="session", autouse=True)
def _no_sbi_logs():
    """<repo>/sbi-logs must not exist before or after the session. This sits beside
    _sandbox_default_store for the same reason: the suites leave the repository as they found it.

    sbi's default TensorBoard writer made <cwd>/sbi-logs/NPE_C/<timestamp>/ on every training of the
    design before sets of recordings, run at the repo root by every gate, which is how 1360 directories
    piled up there; that training came to hand sbi a tracker of its own, the tree was deleted, and its
    .gitignore line went. No training of PRISM's builds sbi's trainer now, so the directory coming back
    means something reached sbi's default writer again, and with no ignore line it would also sit in git
    status.

    It is checked at SETUP as well: a tree left by some earlier run would otherwise make the teardown
    blame this session for it."""
    from core import config
    logs = config.REPO_ROOT / "sbi-logs"
    assert not logs.exists(), (
        f"{logs} exists before the session: delete it (nothing in PRISM writes it any more), "
        f"or this session's teardown check would blame the tests for it")
    yield
    assert not logs.exists(), (
        f"the suite created {logs}: something reached sbi's default TensorBoard writer")


def check_inputs_are_a_copy(root: Path) -> None:
    """Fail, by raising, unless ``root``, the inputs' folder this process reads, is the copy of ``tests/inputs`` the root
    conftest.py made and named in ``PRISM_RESOURCES``; and the folder of the inputs a person keeps never is, whatever
    names it."""
    root, copy = Path(root).resolve(), os.environ.get("PRISM_RESOURCES")
    if root == REAL_INPUTS.resolve() or copy is None or root != Path(copy).resolve():
        raise AssertionError(f"the suites would read the inputs in {root}, and they read the copy of tests/inputs the "
                             f"root conftest.py makes, and no other: something imported core.config before that file "
                             f"named the copy, or named another folder after it")


@pytest.fixture(scope="session", autouse=True)
def _inputs_are_a_copy():
    """No test runs, and no guard below looks at the inputs, unless what this process reads is the copy made for it
    (``check_inputs_are_a_copy``): a person's own models would otherwise decide what the tests find, and a test that
    writes among the inputs would write among them."""
    from core import config
    check_inputs_are_a_copy(config.RESOURCES_ROOT)


def seen_in(folder: Path) -> "dict[str, tuple | None] | None":
    """What stands under ``folder``: each path, with a file's size and the time it was last written, and None for a folder;
    None where there is no such folder. Told by the system's listing alone: no file is opened."""
    from tests import _settings_folder
    listed = _settings_folder.listing(folder)
    if listed is None:
        return None
    seen = {}
    for path in listed:
        try:
            held = os.stat(path, follow_symlinks=False)
        except FileNotFoundError:                            # gone since it was listed
            continue
        seen[path] = None if stat.S_ISDIR(held.st_mode) else (held.st_size, held.st_mtime_ns)
    return seen


@pytest.fixture(scope="session", autouse=True)
def _real_inputs_left_alone():
    """The inputs a person keeps, everything under the repository's ``Resources`` (``REAL_INPUTS``), stand at the end
    of the session as they stood at its start: the same paths, each file of the same size and last written at the same
    time. The suites read a copy of their own, so nothing of theirs should reach that folder by any way, a path made
    from the repository's own place among them; what a person has there is theirs, and a file written over cannot be
    brought back. The folder is only looked at (``seen_in``), no file of it opened, so that no run rests on what a
    person keeps there; one that is not there is as good as any, and one that appears meanwhile fails the run. So does
    a file saved there by hand while the run is going, a model or an experiment, and the message says so. Raised rather
    than asserted, so the check survives a run with assertions switched off."""
    folder = REAL_INPUTS
    held = seen_in(folder)
    yield
    holds = seen_in(folder)
    if holds != held:
        was, now = held or {}, holds or {}
        changed = [f"{path} (rewritten)" for path in was if path in now and now[path] != was[path]]
        changed += sorted(set(now) ^ set(was))
        if (holds is None) != (held is None):
            changed.insert(0, f"the folder itself ({'gone' if holds is None else 'made'})")
        raise AssertionError(f"the suite changed what the real inputs folder {folder} holds, or a file in it was saved by "
                             f"hand while the run was going, so look at the paths before blaming the code: {changed[:5]}")


def _changed(folder: Path, held: "list[str] | None", kept: "dict[str, bytes]") -> list[str]:
    """What ``folder`` holds now that differs from what it held at the start of the run, ``held`` being its listing
    then (tests/_settings_folder.listing) and ``kept`` its files' bytes then: the folder itself first when it was made
    or has gone, so that a folder empty before or after is not read as nothing; then a file rewritten under its own
    name, marked so, since it is the one change that loses work; then the paths that came or went. Paths alone, never
    what a file holds."""
    from tests import _settings_folder
    holds = _settings_folder.listing(folder)
    changed = [f"{path} (rewritten)" for path, was in kept.items()
               if path in (holds or ()) and Path(path).read_bytes() != was]
    changed += sorted(set(holds or ()) ^ set(held or ()))
    if (holds is None) != (held is None):
        changed.insert(0, f"the folder itself ({'gone' if holds is None else 'made'})")
    return changed


def check_inputs_kept(folder: Path, held: "list[str] | None", kept: "dict[str, bytes]") -> None:
    """Fail, by raising, when ``folder``, the copy of the inputs every suite reads, does not hold what it held at the
    start of the run: ``held`` is its listing then (tests/_settings_folder.listing) and ``kept`` its files' bytes then.
    The message names the folder and the first five of what changed, as ``_changed`` orders them, a file rewritten under
    its own name marked so. Raised rather than asserted, so the check survives a run with assertions switched off."""
    changed = _changed(folder, held, kept)
    if changed:
        raise AssertionError(f"the suite changed what its copy of the inputs, {folder}, holds, which every later test "
                             f"reads: a test writes in a folder of its own: {changed[:5]}")


@pytest.fixture(scope="session", autouse=True)
def _no_plans_written(tmp_path_factory):
    """For the session the window's folder of plans is one of the session's own, empty, so that a window built by any
    test lists and writes there, and not in the models' own folders; it is put back at the end, and it must hold nothing
    then: a test that writes a plan binds a folder of its own with ``monkeypatch``, which puts this one back as the test
    ends, and ``_streams_put_back`` fails a test that left another bound."""
    from core.gui import plans
    real, plans.PLAN_FOLDER = plans.PLAN_FOLDER, tmp_path_factory.mktemp("plans")
    session = plans.PLAN_FOLDER
    try:
        yield
    finally:
        plans.PLAN_FOLDER = real
    written = sorted(str(path.relative_to(session)) for path in session.rglob("*"))
    assert not written, f"the suites' own folder of plans was written to: {written}"


@pytest.fixture(scope="session", autouse=True)
def _no_inputs_written(_inputs_are_a_copy):
    """The inputs every suite reads, everything under the inputs' root (``config.RESOURCES_ROOT``, the copy made for
    this run, which holds the folder of every model's, ``Models``, alone), hold at the end of the session exactly what
    they held at its start, every model's folder whole: the same paths, and each file the same bytes. The root is
    watched whole, not the folder of every model's alone, so that a file written beside that folder, into a folder of
    the earlier layout such as ``Bounds`` by a path made from the root, fails the run as one written into a model's
    folder does. The copy goes with the run, but a file a test left there would be read by every test after it -- a
    model left there is listed among the models, a plan among the model's plans. The bytes are compared, because a file
    written over leaves the listing as it was. No suite writes there even for a while: a model is saved and deleted in a
    folder of the test's own (``_no_model_saved_among_the_inputs``). The listing is tests/_settings_folder.py's and the
    check is ``check_inputs_kept`` above, which names the paths that changed, never what a file holds."""
    from core import config
    from tests import _settings_folder
    folder = config.RESOURCES_ROOT
    held = _settings_folder.listing(folder)
    kept = {path: Path(path).read_bytes() for path in held or () if Path(path).is_file()}
    yield
    check_inputs_kept(folder, held, kept)


#: Every model something asked to save or to delete among the inputs every suite reads, or among those a person keeps, in
#: order; nothing was written for any.
SAVED_AMONG_THE_INPUTS: list = []


def refuses_the_inputs(does, folder_of, real: Path):
    """``does`` as the guard below has it: refused, with nothing touched, where the folder it would write or delete in, which
    ``folder_of`` gives from its arguments, lies in ``real``, or in the folder of the inputs a person keeps
    (``REAL_INPUTS``), whose watch tells of a write only once it is made."""
    import functools

    @functools.wraps(does)
    def refuses(*args, **kwargs):
        folder = Path(folder_of(*args, **kwargs))
        for place, whose in ((real, "every suite reads"), (REAL_INPUTS.resolve(), "a person keeps")):
            if folder.resolve().is_relative_to(place):
                SAVED_AMONG_THE_INPUTS.append(str(folder))
                raise AssertionError(f"a test asked to save, delete or import a model among the inputs {whose}: "
                                     f"{folder}. Bind config.MODELS_PATH to a folder of the test's own with monkeypatch "
                                     f"first.")
        return does(*args, **kwargs)

    refuses.folder_of, refuses.real = folder_of, real
    return refuses


@pytest.fixture(scope="session", autouse=True)
def _no_model_saved_among_the_inputs(_inputs_are_a_copy):
    """A model saved in the copy's folder of every model's and taken out again leaves the folder as it was, so the
    guard above sees nothing; but what a test does there every other could meet, and one that failed between the two
    would leave it on every later list. So for the whole session the three ways into a model's folder, the store's
    ``write_all``, through which every save goes, and its ``delete_user_model``, and ``model_import.import_folder``,
    refuse one in the folder of every model's the suites read, and one anywhere in the inputs a person keeps: the path is
    kept in SAVED_AMONG_THE_INPUTS, nothing is touched, and an AssertionError is raised. A test that saves, deletes or
    imports a model binds ``config.MODELS_PATH`` to a folder of its own first. One asked for after the last test has
    looked fails the run here."""
    from core import config
    from core.Helpers import model_import, model_store
    real = Path(config.MODELS_PATH).resolve()
    mp = pytest.MonkeyPatch()
    for module, name, folder_of in (
            (model_store, "write_all", lambda writes, folder: folder),
            (model_store, "delete_user_model", lambda name, **_how: config.model_folder(name)),
            (model_import, "import_folder", lambda found: config.model_folder(found.name))):
        mp.setattr(module, name, refuses_the_inputs(getattr(module, name), folder_of, real))
    yield
    mp.undo()
    _none_was_asked_for("after the last test, a fixture")


@pytest.fixture(autouse=True)
def _every_model_saved_in_a_folder_of_the_tests_own():
    """SAVED_AMONG_THE_INPUTS holds this test's alone, and one asked for FAILS it here, at teardown: what the guard raised
    may have been caught, by a page that told it as a refusal or by a test's own tidying. One already there as the test
    begins was asked for by a fixture of its module or of the session, set up first, and is told before the test runs."""
    _none_was_asked_for("before this test, a fixture of its module or of the session")
    yield
    _none_was_asked_for("the test")


@pytest.fixture(autouse=True)
def _models_read_by_no_test_before():
    """A test begins as a process that has read no folder of models yet, and the models it registered go as it ends. With
    no model registered, a window looks again at every move for what a person put there since the last reading
    (``registry.load_what_came``): an earlier test's reading, of a folder of its own most often, would have it read the
    models of the suites' inputs in. And a test that starts the whole program, or the command line, registers them: left
    there, a later suite whose pages need a model would pass after it and fail alone. A test that wants a window to look
    reads the folder first, as PRISM does as it starts."""
    from core import registry
    registry._read_last = None
    registry.load_errors.clear()
    found, unregister = set(registry.user_model_names()), registry.unregister
    yield
    for name in set(registry.user_model_names()) - found:
        unregister(name)


def _none_was_asked_for(who: str) -> None:
    """SAVED_AMONG_THE_INPUTS emptied; an AssertionError that says ``who`` asked, when it held any."""
    asked = list(SAVED_AMONG_THE_INPUTS)
    SAVED_AMONG_THE_INPUTS.clear()
    assert not asked, (f"{who} asked to save, delete or import a model among the inputs every suite reads, or those a "
                       f"person keeps: {asked}")


@pytest.fixture
def store(tmp_path):
    """A fresh store that is ALSO the process default for the duration of the test."""
    from core.artifacts import ArtifactStore, use_store
    with use_store(ArtifactStore(tmp_path / "Artifacts")) as s:
        yield s

@pytest.fixture
def typed_listed():
    """Every model of one's own registered for the test, the typed model among them, so that step 1 lists the typed
    model and opens on it whatever an earlier test left registered; those it registered are taken out again as the test
    ends. A test that reads or presses step 1 asks for it, or installs a draft of its own."""
    from tests._fixtures import models_of_your_own
    with models_of_your_own():
        yield


@pytest.fixture(scope="session", autouse=True)
def _long_lived_objects_set_aside():
    """Everything alive once the suites are collected, torch, the toolkit, the program and the suites' own modules,
    about half a million objects that live as long as the process, is set aside from the collector of cycles for the
    session: each full collection a test's end asks for (tests/_built.py, as it lets go of what the builders made)
    then walks what the tests made since, not all of them every time."""
    import gc
    gc.collect()
    gc.freeze()
    yield
    gc.unfreeze()


@pytest.fixture(scope="session", autouse=True)
def _settings_home(tmp_path_factory):
    """The settings location is NEVER the real PRISM.ini during a test process, at any scope. This
    is the session half: a path under the session temp that does not exist until Qt writes it, installed before any
    module- or session-scoped fixture can build a panel (pytest sets higher scopes up first), so a panel built by a
    module-scoped fixture restores from an empty file too. The function half is _isolated_settings, below.

    Teardown asserts the developer's real user-scope file is byte-identical, mirroring
    _sandbox_default_store's assertion on the real Artifacts/: a saved value winning over config.py is
    the mechanism that cost a ~5-day run on 2026-08-19 (the retired chi band), and a test that wrote
    one would arm it for the next real launch. The real path is resolved the way settings() resolves
    it with no override; constructing that QSettings neither creates nor rewrites the file.

    The folder that holds the real file must hold at the end exactly what it held at the start, read
    as a listing of every path under it: whatever the window writes beside its settings file goes
    beside the test's own, and a file it left beside the real one would be read by the next launch. The
    listing and its check are tests/_settings_folder.py's, which a test tries on a folder of its own.
    """
    from PySide6.QtCore import QSettings
    from core.gui import settings
    from tests import _settings_folder
    real = Path(QSettings(QSettings.IniFormat, QSettings.UserScope, settings.ORG, settings.APP).fileName())
    folder = real.parent
    before = real.read_bytes() if real.exists() else None
    held = _settings_folder.listing(folder)
    settings.use_ini_file(str(tmp_path_factory.mktemp("settings") / "prism.ini"))
    yield
    settings.use_ini_file(None)
    after = real.read_bytes() if real.exists() else None
    assert after == before, f"the suite wrote into the real settings file {real}"
    _settings_folder.check_kept(folder, held)


@pytest.fixture(autouse=True)
def _clipboard_kept():
    """The clipboard's text holds at the end of every test what it held at its start (the process's own clipboard,
    offscreen, or the person's, on the real screen): a test that presses a "Copy" takes the text first and puts it
    back, and one that does not fails here, before a later test meets what it left. Compared only when one application
    stood at the test's start and still stands at its end; read, never written; and its text is never said, its length
    alone."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    before = app.clipboard().text() if app is not None else None
    yield
    if app is None or QApplication.instance() is not app:
        return
    after = app.clipboard().text()
    assert after == before, (f"the test left the clipboard changed: {len(before)} characters at its start, "
                             f"{len(after)} at its end")


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path):
    """A FRESH .ini per test -- the primitive; a shared file cleared per test would fight QSettings'
    file cache. Teardown restores the SESSION path _settings_home installed, never None: None is the
    real file, and a module fixture set up after this test would otherwise read it. A test that
    asserts a default therefore asserts config.py, never the developer's last session, and the
    _temp_settings helper the suites used to carry per file is gone."""
    from core.gui import settings
    session_path = settings._override_path
    settings.use_ini_file(str(tmp_path / "prism.ini"))
    yield
    settings.use_ini_file(session_path)


@pytest.fixture(scope="session", autouse=True)
def _no_modal_dialogs():
    """Offscreen, the exec() of a message box or of the shared question spins a nested event loop that
    nothing ever closes, so a dialog a
    test did not expect is a STALL past the ten-minute tool-call limit (no timeout plugin is
    installed), not a failure. For the whole session the dialog is handed to tests/_dialogs.record, which
    keeps it in SHOWN with its words, and exec returns 0 -- no clicked button, which the consent
    dialogs read as Cancel and ModelsScreen._delete_user_model's confirmation as the safe branch. A test
    that wants an answer calls tests/_dialogs.choose, which layers a fake that clicks on top with the
    test's own monkeypatch; the undo puts this guard back, because a MonkeyPatch on a class records the
    __dict__ entry, which here is one guard function set on both classes, so that a test can tell the
    guard stands on each. exec belongs to neither class but to their base, QDialog, so each class has to
    be given the attribute; a dialog class added later is not covered until it is named here. Nothing
    under core/ calls the statics any more, Your own models' among them, which asks and tells through the
    shared question, so this guard covers every box the GUI shows and a test reads one with
    tests/_dialogs.asked() -- and that is a FACT WITH A PIN, not a claim: tests/test_refusals.py::
    test_no_static_message_box_is_called_anywhere_under_core scans CODE_ROOTS + CODE_FILES for one,
    because a static added here would HANG this suite rather than fail it."""
    from PySide6.QtWidgets import QMessageBox
    from core.gui.widgets.ask import Ask
    from tests._dialogs import record
    guard = lambda self: record(self) or 0
    mp = pytest.MonkeyPatch()
    mp.setattr(QMessageBox, "exec", guard)
    mp.setattr(Ask, "exec", guard)
    mp.setattr(QMessageBox, "exec_", guard)      # the binding's older spelling of the same call
    mp.setattr(Ask, "exec_", guard)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _clear_shown():
    """The dialog record holds this test's boxes only, so asked() is never a leftover from an earlier
    test."""
    from tests._dialogs import forget_asked
    forget_asked()
    yield


@pytest.fixture(scope="session", autouse=True)
def _no_file_choosers():
    """Offscreen a file chooser stalls the run exactly as a message box does, and QFileDialog's
    statics are not reached by a patched ``exec``. For the whole session the three the window calls,
    getSaveFileName, getOpenFileName and getExistingDirectory, are tests/_dialogs.chooser_guard: the call is
    recorded in CHOOSER_CALLS and returns as cancelled unless the test answered it with answer_chooser. A
    test's own fake layered with monkeypatch wins while installed, and its undo puts this guard back.
    The save button of matplotlib's toolbar in a popped-out figure calls the same getSaveFileName,
    so that chooser is covered too. Not covered: the several-files chooser, which nothing under core/
    calls, and that toolbar's other dialogs, which matplotlib opens through static calls of its own -- a
    test must not press the buttons that lead to them."""
    from PySide6.QtWidgets import QFileDialog
    from tests._dialogs import chooser_guard
    mp = pytest.MonkeyPatch()
    mp.setattr(QFileDialog, "getSaveFileName", chooser_guard("save"))
    mp.setattr(QFileDialog, "getOpenFileName", chooser_guard("open"))
    mp.setattr(QFileDialog, "getExistingDirectory", chooser_guard("folder"))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _every_file_chooser_is_answered():
    """CHOOSER_CALLS holds this test's choosers only, and a chooser the test did not answer FAILS it
    here, at teardown. The guard itself cannot: it runs inside a clicked slot, where a raise never
    reaches the test."""
    from tests._dialogs import CHOOSER_CALLS, check_choosers_answered
    CHOOSER_CALLS.clear()
    yield
    try:
        check_choosers_answered()
    finally:
        CHOOSER_CALLS.clear()


@pytest.fixture(scope="session", autouse=True)
def _no_native_boxes():
    """A plain Windows message waits for a person's OK, and the entry point shows one when PRISM cannot start before
    its window is shown: one reached in a test would hold the run past the tool call's limit, on the real screen as
    much as off it. For the whole session ``core.gui.__main__._native_box`` is tests/_dialogs.native_box, which keeps
    the words in NATIVE_BOXES and shows nothing, whatever the test is marked for; a test's own stand-in layered with
    monkeypatch wins while installed, and its undo puts this one back. The function must be there to be stood in
    for: renamed, every test stops here, at its setup, where a stand-in set under the old name would be passed by
    and the message shown. The entry point's module loads nothing but ``os`` and ``sys`` as it is imported, so
    importing it here changes nothing about what a suite loads first."""
    from core.gui import __main__ as entry
    from tests._dialogs import native_box
    mp = pytest.MonkeyPatch()
    mp.setattr(entry, "_native_box", native_box)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _every_native_box_is_read():
    """NATIVE_BOXES holds this test's plain Windows messages only, and one the test did not read -- with
    tests/_dialogs.native_boxes() -- FAILS it here, at teardown: a start that failed where none was expected."""
    from tests._dialogs import NATIVE_BOXES, check_native_boxes_read
    NATIVE_BOXES.clear()
    yield
    try:
        check_native_boxes_read()
    finally:
        NATIVE_BOXES.clear()


@pytest.fixture(scope="session", autouse=True)
def _no_folders_opened():
    """An "Open" button hands a file or a folder to the computer, which opens it in Explorer or in the program set for
    it: one pressed in a test would open a window on the screen, whatever the test is marked for. For the whole session
    ``QDesktopServices.openUrl``, the one way the window opens anything, is tests/_dialogs.opener, which keeps what
    would have been opened in OPENED and opens nothing; a test's own stand-in layered with monkeypatch wins while
    installed, and its undo puts this one back."""
    from PySide6.QtGui import QDesktopServices
    from tests._dialogs import opener
    mp = pytest.MonkeyPatch()
    mp.setattr(QDesktopServices, "openUrl", staticmethod(opener))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _every_opening_is_read():
    """OPENED holds this test's openings only, and one the test did not read -- with tests/_dialogs.opened() -- FAILS
    it here, at teardown: a file or a folder opened where none was expected."""
    from tests._dialogs import OPENED, check_openings_read
    OPENED.clear()
    yield
    try:
        check_openings_read()
    finally:
        OPENED.clear()


@pytest.fixture(scope="session", autouse=True)
def _nothing_recycled():
    """Deleting a model moves its whole folder to the Recycle Bin of whoever runs the suites, whatever folder it is.
    For the whole session ``core.gui.recycle_bin.move_to_recycle_bin``, the one way PRISM's own code moves anything
    there, is tests/_dialogs.recycle_guard, which keeps the path in RECYCLED, moves nothing and raises. A test that
    deletes puts a stand-in there with monkeypatch, which wins while installed; its undo puts this one back."""
    from core.gui import recycle_bin
    from tests._dialogs import recycle_guard
    mp = pytest.MonkeyPatch()
    mp.setattr(recycle_bin, "move_to_recycle_bin", recycle_guard)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _every_recycling_is_stood_in_for():
    """RECYCLED holds this test's moves only, and one the test put no stand-in for FAILS it here, at teardown: the page
    that asked may have caught what the guard raised and shown it as a refusal."""
    from tests._dialogs import RECYCLED, check_nothing_recycled
    RECYCLED.clear()
    yield
    try:
        check_nothing_recycled()
    finally:
        RECYCLED.clear()


@pytest.fixture(autouse=True)
def _streams_put_back():
    """A test that binds the standard streams to a window's log, as the entry point does when PRISM starts with no
    console, and leaves them bound FAILS here, once they are put back and the streams the test began with are in
    force again: left bound, every later test's output, the toolkit's messages among it, would go to that test's
    file. So does a test that leaves the window's folder of plans bound to another than the one it began with, the
    session's, once that one is put back: left bound, every later window would list and write the plans there. A test
    that leaves both has both put back before it fails, and the failure names both."""
    import sys
    from core.gui import __main__ as entry
    began = (sys.stdout, sys.stderr)
    plans = sys.modules.get("core.gui.plans")
    folder = None if plans is None else plans.PLAN_FOLDER
    yield
    said = []
    if getattr(entry, "_bound", None) is not None:
        entry.unbind_streams()
        sys.stdout, sys.stderr = began
        said.append("the test ended with the standard streams bound to a window's log, now put back")
    if plans is not None and plans.PLAN_FOLDER != folder:
        plans.PLAN_FOLDER = folder
        said.append("the test ended with the window's folder of plans bound to another, now put back")
    if said:
        pytest.fail("; ".join(said))


@pytest.fixture(autouse=True)
def _application_font_put_back():
    """A test that sets the application's font and leaves it set FAILS here, once the font it began with is in force
    again: left set, every later test of the process would draw in it, and the program's fonts registered again by a
    later test would take its family for the toolkit's own. A test that began with no application is held to the font
    the toolkit gives a new one. The toolkit is read where its module is kept, so that this check loads nothing."""
    import sys

    def held():
        widgets = sys.modules.get("PySide6.QtWidgets")
        return None if widgets is None else widgets.QApplication.instance()

    app = held()
    began = None if app is None else app.font().toString()
    yield
    app = held()
    if app is None:
        return
    from PySide6.QtGui import QFont, QFontDatabase
    if began is None:
        began = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).toString()
    if app.font().toString() != began:
        kept = QFont()
        kept.fromString(began)
        app.setFont(kept)
        pytest.fail("the test ended with the application's font set, now put back")


def check_drawing_code_raised_nothing(errors, counts) -> None:
    """Fail when ``errors`` -- core.gui.reported.ERRORS as a test left it -- holds anything, naming
    each method, what it raised the first time and, from ``counts`` (that module's COUNTS), how
    often it failed. Raised rather than asserted, so the check survives a run with assertions
    switched off."""
    if errors:
        raise AssertionError(
            "drawing code raised during this test (each error was caught and recorded, and the "
            "method answered its fallback, as in the running window): "
            + "; ".join(f"{name}: {words} ({counts.get(name, 1)} time(s))" for name, words in errors)
            + ". A test that makes one raise on purpose does it inside "
              "`with reported.expected():` (core/gui/reported.py).")


@pytest.fixture(autouse=True)
def _drawing_code_raises_nothing():
    """A method the toolkit calls while a window is drawn or laid out catches its own error
    (core/gui/reported.py): the error is recorded, the method answers a fallback, and nothing
    reaches the test that made the window draw. So the record is emptied before every test and read
    after it, and a test that leaves anything in it FAILS here, at teardown. That module imports
    the standard library and nothing else, so this costs a test two emptied containers and the
    copies of a list and a dictionary that are empty."""
    from core.gui import reported
    reported.forget()
    yield
    try:
        check_drawing_code_raised_nothing(list(reported.ERRORS), dict(reported.COUNTS))
    finally:
        reported.forget()


@pytest.fixture(autouse=True)
def _layout_room_put_back():
    """The room the screen offers the window, which the look's two layout thresholds are held to, is put back to
    none after every test. Every window a test builds hands the look its room as it sizes itself, and a room left
    in force would hold the thresholds of every later test. The look is read where its module is kept."""
    import sys
    yield
    design = sys.modules.get("core.gui.design")
    if design is not None:
        design.set_room(None)


@pytest.fixture(autouse=True)
def _memory_limit_put_back():
    """After every test the memory limit is put back as this test found it, and the keep-awake switch on, as every test
    finds it: the first is the one setting the window assigns on the configuration, and every later run would plan with
    it; the second is the process's run controller's, and every later run would ask Windows nothing. Each is read where
    its module is kept."""
    import sys
    config = sys.modules.get("core.config")
    found = None if config is None else config.SIM_VRAM_CEILING_GIB
    yield
    config = sys.modules.get("core.config")
    if config is not None:
        config.SIM_VRAM_CEILING_GIB = 0.0 if found is None else found
    runs = sys.modules.get("core.gui.run.controller")
    if runs is not None:
        runs.controller()._wish = True


@pytest.fixture(autouse=True)
def _built_widgets_let_go(_isolated_settings, _drawing_code_raises_nothing, _layout_room_put_back,
                          _memory_limit_put_back, windows_asked):
    """Every window, part, inference screen and bare run host the builders of tests/_fixtures.py made during
    a test is deleted when the test ends (tests/_built.py), so that none outlives it. Left alive, each would
    be dressed again by every later change of sheet, style or font on the one application, and an error of
    one of its guarded methods would be charged to whichever later test made that change. Each goes by its
    own deferred delete, the newest first, and is never closed, because closing a window writes settings.
    The five fixtures it names are set up before it and torn down after it, so the widgets go while this
    test's own settings file and its room are in force and before the drawing record is read, and a run this
    ends lets go of what it asked of Windows before the guard of those requests reads its record. What a
    fixture of wider scope built was made before this test was set up, so it is left alone. A test that ends
    with a run still live fails here, and its run is asked to stop and waited for before anything goes, so
    that no panel is deleted under its run (tests/_built.py's end_of_test says how long, and why). The
    process's one run controller is put back as the next test must find it: a run that ended is acknowledged,
    in this test's own folder of runs, and the clock and the folder the test handed it are let go."""
    from tests import _built
    at_start = _built.noted()
    yield
    _built.end_of_test(at_start)


@pytest.fixture(scope="module", autouse=True)
def _no_panel_outlives_its_module():
    """Every panel enrols in the set that the run's controller locks at each run's start and frees at its end, and
    what a fixture of a module's scope built is let go by that fixture, not by the end of a test. So once a module's
    tests and fixtures have all ended, the set holds no panel it did not hold when the module began: a panel left there
    would be locked and freed by every later module's runs, and refreshed at their end through whatever records that
    module has in use. Deferred deletions are carried out and the collector run before the set is read; nothing is
    read when no panel's module was ever loaded."""
    import gc
    import sys
    import weakref
    base = sys.modules.get("core.gui.panels.run_host")
    held = weakref.WeakSet() if base is None else weakref.WeakSet(base.RunHost._instances)
    yield
    base = sys.modules.get("core.gui.panels.run_host")
    if base is None:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    left = sorted(type(panel).__name__ for panel in list(base.RunHost._instances) if panel not in held)
    assert not left, f"panels built in this module outlived it, still among the panels every run locks: {left}"


@pytest.fixture(autouse=True)
def brought_forward(request):
    """No window is brought to the front, and no process is let take the front, in a test that is not marked for the
    real screen: the window's ``come_to_front`` and ``one_instance.allow_foreground`` are stood in for, and each call
    is kept, as its name and what it was handed (the window, the process number), in the list this fixture gives a
    test that asks for it by name. A second start's knock that reached a window while a test pressed keys would
    otherwise take the front from the window the test brought there, and the keys would go to the other; and the
    second call reaches the system itself. A test marked for the real screen makes both calls for real. The window's
    module is loaded here when nothing has loaded it yet, once in a process, so that the stand-in is in every test.
    A monkeypatch of its own, so that a test that undoes its own does not undo this one. A test that ends holding
    the claim of a start of PRISM -- its lock and its listener -- fails here, once the claim is let go: kept, it
    would turn a later test's start away, or hear its knock."""
    from core.gui import one_instance
    calls = []
    mp = pytest.MonkeyPatch()
    if request.node.get_closest_marker("display") is None:
        from core.gui.main_window import MainWindow
        mp.setattr(MainWindow, "come_to_front", lambda window: calls.append(("come_to_front", window)))
        mp.setattr(one_instance, "allow_foreground", lambda pid: calls.append(("allow_foreground", pid)))
    yield calls
    mp.undo()
    held = one_instance.current()
    if held is not None:
        held.release()
        pytest.fail("the test ended holding the lock and the listener of a start of PRISM, now let go")


class _StandInWatch:
    """The watch on Windows' end of a session, as the guard of the requests made of Windows hands it back: nothing is
    installed; its removal is kept, and the process holds it no more."""

    def __init__(self, kept):
        self._kept = kept

    def remove(self):
        from core.gui import this_computer
        self._kept("remove the session watch")
        if this_computer._watch is self:
            this_computer._watch = None


def windows_requests_left(calls: list) -> list[str]:
    """What a test's record of the requests made of Windows -- ``windows_asked``'s, each call as its name, what it
    was handed and the name of the thread it came from -- leaves standing at the test's end, in words: the computer
    still asked to stay awake, a reason against ending the session still registered, and each time Windows itself
    was reached by a test not marked for the real screen. Nothing for a record that leaves nothing."""
    left = []
    awake = [args[0] for name, args, _thread in calls if name == "keep_awake"]
    if awake and awake[-1]:
        left.append("the computer is still kept awake")
    reasons = [args[1] for name, args, _thread in calls if name == "block_shutdown"]
    if reasons and reasons[-1] is not None:
        left.append(f"a reason against shutting down is still registered: {reasons[-1]!r}")
    left += [f"Windows was reached by a test not marked for the real screen: {args[0]}"
             for name, args, _thread in calls if name == "windows"]
    return left


@pytest.fixture(autouse=True)
def windows_asked(request):
    """Nothing a test does reaches Windows' power or session state, unless the test is marked for the real screen.
    The requests core/gui/this_computer.py makes of Windows -- keeping the computer awake, the reason against ending
    the session, the taskbar's flash, the watch on Windows' end of a session (handed back as one that installs
    nothing) -- are stood in for, each answering that Windows took it, and each call is kept,
    as its name, what it was handed and the name of the thread it came from, in the list this fixture gives a test
    that asks for it by name. Each stand-in keeps the module's record of the last request as the request would. The
    one place that module reaches Windows is stood in for too: a test that reaches it all the same is noted, and it
    is answered with an error. A test marked for the real screen makes every call for real, and releases each.

    At the test's end, after the end of the test has stopped a run left live (a run's end lets go of what it asked),
    a test whose record leaves the computer kept awake, a reason registered or Windows reached fails here, as
    ``windows_requests_left`` says it, and the module's record is put back to nothing asked and no watch. A
    monkeypatch of its own, so that a test that undoes its own does not undo this one."""
    import threading
    from core.gui import this_computer
    calls = []
    mp = pytest.MonkeyPatch()

    def kept(name, *args):
        calls.append((name, args, threading.current_thread().name))

    if request.node.get_closest_marker("display") is None:
        def keep_awake(on):
            kept("keep_awake", on)
            this_computer._requested["awake"] = bool(on)
            return True

        def block_shutdown(window, reason):
            kept("block_shutdown", window, reason)
            this_computer._requested["reason"] = None if reason is None else this_computer.fitted(reason)
            return True

        def flash(window):
            kept("flash", window)
            return True

        def watch_session_end(app, *, asked, ending):
            kept("watch_session_end", app, asked, ending)
            this_computer._watch = _StandInWatch(kept)
            return this_computer._watch

        def reached(library, name):
            kept("windows", f"{library}.{name}")
            raise RuntimeError("a test not marked for the real screen reached Windows")

        for name, stand_in in (("keep_awake", keep_awake), ("block_shutdown", block_shutdown), ("flash", flash),
                               ("watch_session_end", watch_session_end), ("_windows", reached)):
            mp.setattr(this_computer, name, stand_in)
    yield calls
    mp.undo()
    left = windows_requests_left(calls)
    this_computer._requested.update(awake=False, reason=None)
    if isinstance(this_computer._watch, _StandInWatch):
        this_computer._watch = None
    if left:
        raise AssertionError("the test ended with what it asked of Windows standing: " + "; ".join(left))
