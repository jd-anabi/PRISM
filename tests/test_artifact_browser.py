"""The artifact browser: Records, its listing, its detail pane and its actions. The
eighteenth suite. Run directly: pytest tests/test_artifact_browser.py"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # must precede any PySide6 import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest                                                          # noqa: E402,F401

from core.artifacts import ArtifactStore                               # noqa: E402
from core.artifacts.store import KIND_DIRS                             # noqa: E402
from tests._fixtures import (_nad_cfg, _prior_artifact, artifact_screen,  # noqa: E402
                             backdate_tree, build_browse_store, build_window, choose, qt_app)

KINDS = list(KIND_DIRS)


def _show(screen, kind: str) -> None:
    """Switch the kind selector, which fires the screen's refresh()."""
    screen.kind_combo.setCurrentIndex(KINDS.index(kind))
    assert screen.kind() == kind


def _row_text(table, i: int) -> str:
    """Every cell of one row, joined -- so a test reads what a user reads and does not depend on
    which column a kind happens to put a fact in (core/gui/widgets/artifact_table.py owns that)."""
    item = table.topLevelItem(i)
    return " | ".join(item.text(c) for c in range(table.columnCount()))


def _select(screen, i: int):
    """Select row ``i`` and return its Summary."""
    screen.table.setCurrentItem(screen.table.topLevelItem(i))
    return screen.table.current_summary()


def _show_kind(scr, kind):
    """Point the screen at one kind and re-list it. The selector carries the kind key as its item
    data, so a test names a kind rather than an index."""
    i = scr.kind_combo.findData(kind)
    assert i >= 0, f"the kind selector does not offer {kind!r}"
    scr.kind_combo.setCurrentIndex(i)
    scr.refresh()


def _select_ref(table, ident):
    """Make the row for ``ident`` (an artifact id or an incomplete directory's name) current, and
    return its Summary. Plain QTreeWidget API plus the table's own ``current_summary`` -- the rows
    are sorted (complete first, newest first), so a test must never assume an index."""
    for i in range(table.topLevelItemCount()):
        table.setCurrentItem(table.topLevelItem(i))
        s = table.current_summary()
        if s is not None and ident in (s.id, s.dir_name):
            return s
    raise AssertionError(f"no row for {ident!r} among {table.topLevelItemCount()} row(s)")


def test_the_browser_lists_the_seven_kinds_with_the_incomplete_directories_last(tmp_path):
    """Every kind in KIND_DIRS order, one kind at a time, each artifact's own row named by
    Summary.label -- and for the prior kind, the three leftover directories after the real one, each
    showing why it was not read instead of the kind's own columns.

    The order is asserted off current_summary().complete rather than off the painted rows: what has
    to hold is that ArtifactStore.list's complete-first ordering survives into the table, and no
    arrangement of names can make that accidental.
    """
    ids = build_browse_store(tmp_path)
    store = ArtifactStore(tmp_path)
    screen = artifact_screen(store)

    assert [screen.kind_combo.itemData(i) for i in range(screen.kind_combo.count())] == KINDS

    for kind in KINDS:
        _show(screen, kind)
        assert screen.table.topLevelItemCount() >= 1, f"{kind} listed nothing"
        first = _row_text(screen.table, 0)
        if kind == "simulation":
            # the fixture's cache is unnamed, as a set is made, so its label is "(unnamed <digest>)"
            assert ids["simulation"] in first and "unnamed" in first, first
        elif kind == "fit":
            # a kept training is always unnamed too: its posterior's name-to-be is in its body
            assert ids["fit"] in first and "unnamed" in first, first
            assert "the fit row" in first, f"the note column is empty: {first}"
        else:
            assert f"browse_{kind}" in first, first
            assert f"the {kind} row" in first, f"the note column is empty: {first}"

    _show(screen, "prior")
    assert screen.table.topLevelItemCount() == 4
    assert [_select(screen, i).complete for i in range(4)] == [True, False, False, False]
    tail = "\n".join(_row_text(screen.table, i) for i in (1, 2, 3))
    for dir_name in ids["bad"]:
        assert dir_name in tail, tail
    for reason in ("no manifest.json", "unreadable manifest", "declares kind"):
        assert reason in tail, tail
    assert "1 complete" in screen.status.text() and "3 incomplete" in screen.status.text(), \
        screen.status.text()


def test_every_kind_dir_has_a_selector_label(tmp_path):
    """A SILENT pin. ``ArtifactScreen.__init__`` does ``KIND_LABELS[kind]`` for every key in
    ``KIND_DIRS``, so a kind added to the store without a label here is a KeyError AT WINDOW LAUNCH --
    not in a listing, not at a click, but before the app draws anything -- and nothing pinned it.
    Closed both ways: a label for a kind the store does not have would put an entry in the selector
    that resolves to no directory.
    """
    from core.gui.screens.artifact_screen import KIND_LABELS
    assert set(KIND_LABELS) == set(KIND_DIRS), \
        "a kind with no selector label is a KeyError at window launch"
    assert list(KIND_LABELS) == list(KIND_DIRS), "the selector is built in KIND_DIRS order"
    assert all(v and not v.startswith(" ") for v in KIND_LABELS.values())
    # and the screen really does build from it, so the pin cannot rot into a test of a dead dict
    screen = artifact_screen(ArtifactStore(tmp_path))
    assert screen.kind_combo.count() == len(KIND_DIRS)


def test_a_kind_with_nothing_in_it_is_not_a_root_that_cannot_be_read(tmp_path):
    """StorePicker.refresh swallows the exception and lists nothing, so in a picker an empty store
    and an unreadable one are the same picture. The browser is the one place that difference has to
    be visible: an absent kind directory reads "nothing here yet", and a root that raises puts the
    error, with its class, on the status line."""
    import types

    store = ArtifactStore(tmp_path)                    # nothing written at all
    screen = artifact_screen(store)
    assert screen.table.topLevelItemCount() == 0
    assert screen.status.text() == "Nothing here yet.", screen.status.text()
    assert not (tmp_path / KIND_DIRS["prior"]).exists(), "listing must not create the directory"

    def _boom(kind):
        raise PermissionError("Access is denied")

    screen._store = types.SimpleNamespace(list=_boom)
    screen.refresh()
    assert screen.table.topLevelItemCount() == 0
    assert screen.status.text().startswith("⚠ "), screen.status.text()
    assert "PermissionError" in screen.status.text() and "Access is denied" in screen.status.text()


def test_homes_records_row_opens_the_browser_and_the_window_saves_its_state():
    """The screen's registration points, in one real window.

    Home's table of the parts opens it from its row "Records", with one click; the window holds it as
    its part Records; and _save_state calls the screen's save_settings BY NAME. It is NOT a run host and NOT in
    _all_panels(), which is what keeps it out of both the app-wide control lock and
    _refresh_model_combos. The three rebuilt steps of Parameter inference, built too, write nothing as the window
    closes: what they remember is written as it comes into use.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from core.gui import settings as st
    from core.gui.panels.run_host import RunHost
    from core.gui.screens.artifact_screen import ArtifactScreen

    qt_app()
    w = build_window()
    home = w.part("home")
    home.resize(1080, 820)
    home.grab()
    parts = home.parts_table.view
    rows = [parts.model().index(row, 0) for row in range(parts.model().rowCount())]
    records, = [index for index in rows if index.data() == "Records"]
    QTest.mouseClick(parts.viewport(), Qt.LeftButton, Qt.NoModifier, parts.visualRect(records).center())
    screen = w.part("records")
    assert w.current_place() == ("records", None) and w.shell.stack.currentWidget() is screen
    assert isinstance(screen, ArtifactScreen)

    assert not isinstance(screen, RunHost), \
        "a run host enrols in _instances, so every run anywhere would grey the browser out"
    assert screen not in w._all_panels()

    screen.kind_combo.setCurrentIndex(KINDS.index("posterior"))
    w.part("inference")                      # its three rebuilt steps remember what comes into use, never at closing
    w._save_state()
    qs = st.settings()
    qs.beginGroup("artifacts")
    got = {k: qs.value(k) for k in qs.childKeys()}
    qs.endGroup()
    assert got.get("kind") == "posterior", got
    assert not {"inference_config", "inference_prior", "inference_posterior"} & set(qs.childGroups()), qs.childGroups()


def test_the_browser_remembers_the_kind_and_the_sort_but_never_the_selection(tmp_path):
    """The kind last viewed and the sort survive a relaunch; the SELECTED artifact deliberately does
    not -- a remembered id may name an artifact deleted since, the very dangling state the pickers
    are re-listed after every change to avoid. A stale kind an older build left behind is ignored,
    not restored.

    The sort that is saved is deliberately NOT the default one: (1, 1) is DEFAULT_SORT, so a test
    that saved it could not tell a restored sort from a screen that had simply never been sorted at
    all, and the assertion below would hold even if restore_settings did nothing."""
    from core.gui import settings as st

    build_browse_store(tmp_path)
    store = ArtifactStore(tmp_path)
    first = artifact_screen(store)
    _show(first, "posterior")
    assert first.table.sort_state() == (1, 1), \
        "DEFAULT_SORT moved; pick a saved sort below that differs from it"
    first.table.apply_sort_state(0, 0)          # Name, ascending -- not the default
    assert _select(first, 0) is not None
    # Asserted HERE, on a screen that HAS a selection, because a re-list is the one place a
    # remembered id could come back. The same assertion on the fresh screen below could not fail
    # whatever the code did -- that screen's table is a different object that never had a selection.
    first.refresh()
    assert first.table.current_summary() is None, "a re-list must not restore the selected artifact"

    qs = st.settings()
    first.save_settings(qs)
    qs.sync()
    qs.beginGroup("artifacts")
    assert set(qs.childKeys()) == {"kind", "sort_col", "sort_order"}, sorted(qs.childKeys())
    qs.endGroup()

    again = artifact_screen(store)
    assert again.kind() == "posterior"
    assert again.table.sort_state() == (0, 0), "the saved sort was overwritten before it was applied"

    qs.setValue("artifacts/kind", "nosuchkind")
    qs.sync()
    third = artifact_screen(store)
    assert third.kind() == KINDS[0], "a stale kind key must be ignored, not restored"


def test_a_sort_clicked_on_a_kind_with_no_artifacts_is_still_saved(tmp_path):
    """A kind with nothing in it still has a HEADER, so a sort clicked there is the user's choice
    like any other -- and it is exactly the case a "does the table have rows" test throws away.
    save_settings asks the table whether it has COLUMNS (i.e. whether set_rows has run), which is
    the question it means."""
    from PySide6.QtCore import Qt
    from core.gui import settings as st

    store = ArtifactStore(tmp_path)                    # empty: not one artifact of any kind
    screen = artifact_screen(store)
    assert store.list(screen.kind()) == []
    assert screen.table.topLevelItemCount() == 0 and screen.table.columnCount() >= 3
    stale = screen._sort

    # The user clicks the last header -- what a click does is move the sort indicator.
    screen.table.header().setSortIndicator(2, Qt.DescendingOrder)
    assert screen.table.sort_state() == (2, 1) != stale

    qs = st.settings()
    screen.save_settings(qs)
    qs.sync()
    assert (st.get_int(qs, "artifacts/sort_col", -1), st.get_int(qs, "artifacts/sort_order", -1)) \
        == (2, 1), "the sort clicked on an empty kind was discarded in favour of the stale one"

    # And it must survive switching kinds, not just quitting: refresh()'s own capture guard reads
    # columnCount() rather than topLevelItemCount(), so leaving an empty kind still hands the sort
    # forward instead of letting _apply_sort clobber it with a stale self._sort. "calibration" is
    # also empty in this store and shares the 3-column width, so column 2 stays valid throughout.
    _show(screen, "calibration")
    assert screen.table.sort_state() == (2, 1), "the sort was lost switching off an empty kind"
    _show(screen, "prior")
    assert screen.table.sort_state() == (2, 1), "the sort was lost switching back to an empty kind"


def test_records_shows_it_with_the_sentence_and_no_traceback(tmp_path):
    """A record of an earlier PRISM -- the twin's prior, a posterior and an observation of the design before sets of
    recordings, and a set posterior trained from that prior, as the first trainings on sets of recordings left them -- is listed,
    and its detail pane says first, in the one sentence every refusal of it gives, that an earlier PRISM made it, then
    shows its manifest as any record's: no traceback, no trouble on the status line. A record of this PRISM gets no
    such sentence."""
    from core.artifacts import render_manifest
    from core.gui import reported
    from tests._fixtures import typed_cfg, write_earlier_records
    store = ArtifactStore(tmp_path)
    cfg = typed_cfg()
    ids = write_earlier_records(store, cfg)
    own = _prior_artifact(store, cfg, name="own_prior").id
    screen = artifact_screen(store)
    errors = len(reported.ERRORS)
    for key, kind, name in (("prior", "prior", "twins_prior"), ("posterior", "posterior", "todays_post"),
                            ("set_posterior", "posterior", "dev_seed1"), ("observation", "observation", "todays_obs")):
        _show_kind(screen, kind)
        _select_ref(screen.table, ids[key])
        text = screen.detail.toPlainText()
        said = f"The {kind} '{name}' was made by an earlier PRISM, which this one cannot read."
        assert text.startswith(said + "\n\n"), (key, text[:300])
        assert render_manifest(store.get(kind, ids[key])) in text, key
        assert not screen.status.text().startswith("⚠"), (key, screen.status.text())
    _show_kind(screen, "prior")
    _select_ref(screen.table, own)
    assert "earlier PRISM" not in screen.detail.toPlainText()
    assert len(reported.ERRORS) == errors, reported.ERRORS[errors:]


def test_the_detail_pane_shows_the_manifest_and_the_run_records(tmp_path):
    """The manifest as render_manifest renders it, then the run's records verbatim with their
    HH:MM:SS level stamps -- one string, which is also exactly what Save writes."""
    from core.artifacts import render_manifest
    from core.artifacts.store import LOG_FILE

    ids = build_browse_store(tmp_path)
    store = ArtifactStore(tmp_path)
    # A run's records, where ArtifactWriter._commit would have written them.
    (store.path("calibration", ids["calibration"]) / LOG_FILE).write_text(
        "12:00:00 info building the calibration\n12:00:04 warning 1 dataset diverged\n",
        encoding="utf-8")

    screen = artifact_screen(store)
    _show(screen, "calibration")
    s = _select(screen, 0)
    text = screen.detail.toPlainText()
    assert render_manifest(store.get("calibration", s.id)) in text, text[:400]
    assert "12:00:04 warning 1 dataset diverged" in text, "the records are verbatim, stamps and all"
    assert screen.detail.isReadOnly()
    assert screen.btn_save.isEnabled()


def test_the_detail_pane_states_the_gaps_a_blank_pane_would_hide(tmp_path, monkeypatch):
    """The pane's four sentences about the records, plus the stale-folder note. A training cache
    keeps no log BY DESIGN, an artifact written outside any run has none either, a tail announces
    itself, a run that said nothing says so -- read_log answers "" there and None for no file at all,
    and silence is a record too -- and a folder whose name disagrees with its own manifest says so,
    the state ArtifactStore.rename leaves when the directory move is refused, which nothing has ever
    shown."""
    from core.artifacts.store import LOG_FILE
    from core.gui.screens import artifact_screen as mod

    ids = build_browse_store(tmp_path)
    store = ArtifactStore(tmp_path)
    screen = artifact_screen(store)

    # (a) the cache: no log, for its own reason
    _show(screen, "simulation")
    _select(screen, 0)
    assert "a training cache keeps no log" in screen.detail.toPlainText()

    # (b) an artifact whose run never existed
    _show(screen, "inference")
    _select(screen, 0)
    assert "written outside a run" in screen.detail.toPlainText()

    # (c) a tail says it is a tail. 1 MiB is the real ceiling; the test moves it rather than write one.
    assert mod.LOG_MAX_BYTES == 1 << 20
    monkeypatch.setattr(mod, "LOG_MAX_BYTES", 64)
    (store.path("inference", ids["inference"]) / LOG_FILE).write_text("x" * 500, encoding="utf-8")
    screen.refresh()
    _select(screen, 0)
    assert "only the last 64 bytes" in screen.detail.toPlainText()

    # (d) a run that said nothing: read_log answers "" here, not None, and the pane must not be blank
    #     under the Records heading. _show switches the kind, which re-lists.
    (store.path("diagnostic", ids["diagnostic"]) / LOG_FILE).write_text("", encoding="utf-8")
    _show(screen, "diagnostic")
    _select(screen, 0)
    assert store.read_log("diagnostic", ids["diagnostic"]) == ("", False)
    assert "the run recorded nothing" in screen.detail.toPlainText()

    # (e) the stale folder: move the directory and leave the manifest naming the old one
    sub = store.path("prior", ids["prior"])
    sub.rename(sub.with_name("was_moved__" + ids["prior"]))
    _show(screen, "prior")
    s = _select(screen, 0)
    assert s.complete and s.dir_name == "was_moved__" + ids["prior"]
    text = screen.detail.toPlainText()
    assert "was_moved__" in text and "browse_prior__" in text, text[:400]
    assert "manifest is what resolves" in text, text[:400]


def test_a_caches_folder_name_is_never_called_stale(tmp_path):
    """The one exception to the stale-folder note: it is SUPPRESSED for the simulation kind.

    Manifest.dir_name is the bare digest for a cache and write_simulation_manifest writes wherever it
    is handed, so a cache directory whose name is not its id is legitimate -- the note would fire on
    any hand-placed cache and tell the operator that a rename half-failed when nothing of the sort
    happened. The cache's own sentence about its missing log is still there, so this is a
    suppression and not a blank pane.
    """
    from core.artifacts import write_simulation_manifest
    from core.SBI.training_checkpoint import identity_digest

    store = ArtifactStore(tmp_path)
    identity = {"format": "training-rows/2", "prior_fingerprint": "a" * 16, "n_runs": 2,
                "truncation": None}
    m = write_simulation_manifest(store.kind_dir("simulation") / "hand_placed_cache", identity,
                                  batches_done=1, complete=False)
    assert m.dir_name == identity_digest(identity) != "hand_placed_cache"

    screen = artifact_screen(store)
    _show(screen, "simulation")
    s = _select(screen, 0)
    assert s.dir_name == "hand_placed_cache" and s.id == m.id
    text = screen.detail.toPlainText()
    assert "manifest is what resolves" not in text, text[:400]
    assert "only the folder name is out of date" not in text, text[:400]
    assert "a training cache keeps no log" in text, text[:400]


def test_an_incomplete_directorys_pane_shows_its_reason_its_path_and_its_folder(tmp_path):
    """The pane's last case. There is no manifest to render, so what there is to say is why it was
    not read, where it is and what it is called."""
    ids = build_browse_store(tmp_path)
    store = ArtifactStore(tmp_path)
    screen = artifact_screen(store)          # opens on priors, where the three leftovers are

    seen = {}
    for i in range(screen.table.topLevelItemCount()):
        s = _select(screen, i)
        if not s.complete:
            seen[s.dir_name] = screen.detail.toPlainText()
    assert set(seen) == set(ids["bad"]), sorted(seen)
    for dir_name, text in seen.items():
        assert dir_name in text
        assert str(store.kind_dir("prior") / dir_name) in text
        assert any(r in text for r in ("no manifest.json", "unreadable manifest", "declares kind")), \
            text


def test_save_writes_exactly_what_the_pane_shows(tmp_path, monkeypatch):
    """Save writes a FILE, chosen through QFileDialog the way the window's other file choosers choose one,
    holding byte-for-byte what is on screen. Cancelling writes nothing and says nothing."""
    from tests._fixtures import CHOOSER_CALLS, answer_chooser

    build_browse_store(tmp_path)
    store = ArtifactStore(tmp_path)
    screen = artifact_screen(store)
    _select(screen, 0)
    shown = screen.detail.toPlainText()
    assert shown

    out = tmp_path / "report"                      # no suffix: Save adds .txt
    answer_chooser(monkeypatch, str(out))
    screen.btn_save.click()
    assert out.with_suffix(".txt").read_text(encoding="utf-8") == shown
    assert "report.txt" in screen.status.text(), screen.status.text()

    answer_chooser(monkeypatch, "")                # the operator cancels, and the test says so
    screen._set_status("")
    screen.btn_save.click()
    assert screen.status.text() == ""
    assert CHOOSER_CALLS == [
        ("save", "Save what is shown", "prior_browse_prior.txt", "Text file (*.txt)", str(out)),
        ("save", "Save what is shown", "prior_browse_prior.txt", "Text file (*.txt)", "")]
    assert sorted(p.name for p in tmp_path.glob("report*")) == ["report.txt"]


def test_setting_a_note_trims_it_and_asks_nothing(store):
    """The rule is core's (require_note) and the box is the front end's. One trimmed line, written
    through set_note; a blank clears it; nothing is asked."""
    from PySide6.QtWidgets import QLabel
    from tests._fixtures import all_asked, artifact_screen, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="annotated")
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)
    # The control core/gui/fields.py names ("Edit it in the Note box in Records.") has
    # to exist, spelled that way: the table is the ONE place a control is named, and a sentence
    # pointing at a box nobody can find is the failure that table exists to stop.
    assert any(lbl.text() == "Note" for lbl in scr.findChildren(QLabel)), "no 'Note' label"
    scr.note_edit.setText("   spontaneous, 4.5 s   ")
    scr._set_note()
    assert store.get("prior", p.id).note == "spontaneous, 4.5 s"
    assert all_asked() == [], "setting a note must not ask anything"
    assert "Set the note" in scr.status.text(), scr.status.text()
    # Re-select: _after_change re-lists the kind, and the screen deliberately remembers no selection
    # (a remembered id may name an artifact deleted since, the dangling state the re-list prevents).
    _select_ref(scr.table, p.id)
    scr.note_edit.setText("")
    scr._set_note()
    assert store.get("prior", p.id).note == ""
    assert "Cleared the note" in scr.status.text(), scr.status.text()


def test_an_over_long_note_is_refused_with_its_fix_sentence(store):
    """Refused, never clamped. The box carries core's neutral sentence (both numbers) and the front
    end's own "where to fix it" from core/gui/fields.py, and the manifest is untouched."""
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="annotated")
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)
    scr.note_edit.setText("x" * 201)
    # No setMaxLength on the box, deliberately: it would truncate at 200 and the refusal could never
    # fire, which is exactly the silent clamp the note rule forbids.
    assert len(scr.note_edit.text()) == 201, "the Note box must not clamp what was typed"
    scr._set_note()
    box = asked()
    assert (box.kind, box.marker) == ("refusal", "warn")
    assert "200" in box.sentence and "201" in box.sentence, box.sentence
    assert box.beneath == "Edit it in the Note box in Records."
    assert store.get("prior", p.id).note == ""


def test_delete_refuses_an_artifact_with_dependents_and_offers_no_yes(store):
    """No front end offers force=True, so ArtifactStore.delete refuses anything with dependents
    -- a confirmation could only ever be followed by a failure. dependents() is therefore read
    FIRST, and the yellow box names every dependent, including the training cache that holds the
    prior only by fingerprint and names it nowhere (ArtifactStore.dependents' second pass)."""
    from core.artifacts import store as st
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="ancestor")
    fp = store.get("prior", p.id).fingerprints["gmm"]
    with store.create("inference", cfg, name="child") as w:        # names the prior as its parent
        w.parents = {"prior": p.id}
        w.body = {"results": {}}
    ident = {"format": "training-rows/2", "prior_fingerprint": fp, "n_runs": 3, "truncation": None}
    cache = st.write_simulation_manifest(store.kind_dir("simulation") / "abcdef012345", ident,
                                         parents=None)             # keyed on the GMM, names nothing
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)
    scr._delete()
    box = asked()
    assert (box.kind, box.marker) == ("refusal", "warn")
    assert box.answers == ("OK",), "a refusal offers no Yes"
    assert "prior ancestor" in box.sentence and p.id in box.sentence, box.sentence
    assert f"inference child [{w.id}]" in box.sentence, box.sentence
    assert f"simulation (unnamed) [{cache.id}]" in box.sentence, box.sentence
    assert ("a training cache was generated against this prior and its rows are meaningless "
            "without it") in box.sentence, box.sentence
    assert box.beneath == "Select an artifact in the list in Records."
    assert store.get("prior", p.id).name == "ancestor", "nothing may be deleted"
    assert "2 dependent(s) and was not deleted" in scr.status.text(), scr.status.text()


def test_deleting_an_unfinished_cache_names_its_batches_and_defaults_to_no(store, monkeypatch):
    """A manifested cache is COMPLETE (it has a valid manifest) and not FINISHED, and the batches
    already committed are the one thing a delete here destroys that a rerun cannot remake -- so the
    confirmation names them, and No is the default button (which is also what the session dialog
    guard's exec()==0 reads as).

    The cache is written with NO rows, because that is the only mid-run state there is: rows are
    written by mark_complete alone and ``save`` passes none, so the prompt names batches and says
    where the row counts come from rather than printing a confident, false "0 rows"."""
    import pytest
    from core.artifacts import StoreError, store as st
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    ident = {"format": "training-rows/2", "prior_fingerprint": None, "n_runs": 4, "truncation": None}
    cache = st.write_simulation_manifest(store.kind_dir("simulation") / "beef00112233", ident,
                                         batches_done=2, complete=False)
    scr = artifact_screen(store)
    _show_kind(scr, "simulation")
    s = _select_ref(scr.table, cache.id)
    assert s.complete and not s.finished, "complete is 'has a manifest', finished is 'it ended'"
    assert s.rows is None, "``save`` records no rows: a mid-run cache has none to name"
    scr._delete()                                     # exec() returns 0 -> not Yes
    box = asked()
    assert box.default == "No", "No must be the default"
    assert "2 committed batch(es)" in box.text, box.text
    assert "rows are recorded when the cache finishes" in box.text, box.text
    assert "0 rows" not in box.text, box.text
    assert store.get("simulation", cache.id).id == cache.id, "No must leave it on disk"
    assert "was not deleted" in scr.status.text(), scr.status.text()
    # Yes deletes it, and the change is announced
    choose(monkeypatch, other=True)
    _select_ref(scr.table, cache.id)
    changed = []
    scr.store_changed.connect(lambda: changed.append(True))
    scr._delete()
    with pytest.raises(StoreError):
        store.get("simulation", cache.id)
    assert changed, "a delete must emit store_changed"


def test_deleting_an_unfinished_training_says_what_is_lost(store):
    """A kept training holds the passes a fit has made, and deleting it throws them away: the question
    says after which pass it is kept, that a new training starts from its first pass, and that its
    simulation set stays. A record a process is training now says to stop it first (the store refuses
    that delete anyway). A record whose fit ended but whose posterior was not written loses every pass
    just the same, so it says so too."""
    from dataclasses import replace

    from core.gui.screens.artifact_screen import _delete_prompt
    from tests._fixtures import build_fit_record

    fid = build_fit_record(store, passes=3)
    s, = [r for r in store.list("fit") if r.id == fid]
    assert s.complete and not s.finished and s.fit_state == "kept when stopped"
    text, detail = _delete_prompt(s)
    assert text == f"Delete fit {s.label}?"
    assert "This unfinished training is kept after pass 3" in detail, detail
    assert "a new training starts from its first pass" in detail, detail
    assert "Its simulation set is kept." in detail, detail
    assert "If it is still running" not in detail, detail
    assert "cannot be undone" in detail, detail

    running = _delete_prompt(replace(s, fit_state="running"))[1]
    assert "This unfinished training is kept after pass 3" in running, running
    assert "If it is still running, stop it first." in running, running

    ended_id = build_fit_record(store, passes=5, complete=True)
    ended, = [r for r in store.list("fit") if r.id == ended_id]
    assert ended.finished and ended.fit_state == "finished"
    assert "This unfinished training is kept after pass 5" in _delete_prompt(ended)[1]


def test_the_stores_own_refusal_is_the_last_word_on_a_delete(store, monkeypatch):
    """dependents() is read twice -- once here to avoid asking a question that could only fail, once
    inside delete() -- and the store's is the answer that counts. With the SCREEN's read stubbed
    empty the confirmation appears, and the store's own sentence is what the operator is shown, with
    its own fix sentence under it: that refusal carries field="artifact", so this race path shows it
    as it stands and invents nothing.

    The stub is a proxy over the real store, patched onto the SCREEN's _resolved_store, and not
    monkeypatch.setattr(store, "dependents", ...): ArtifactStore.delete calls self.dependents
    itself, so patching the store would blind the store too -- the delete would
    SUCCEED, the prior would be destroyed and every assertion below would be asserting the opposite
    of what it says. The proxy lies to the screen only."""
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="ancestor")
    with store.create("inference", cfg, name="child") as w:
        w.parents = {"prior": p.id}
        w.body = {"results": {}}
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)

    class _BlindToDependents:
        """Everything the screen asks of a store, delegated to the real one -- except dependents,
        which answers "none" the way a store would have a moment before the child was written."""

        def __init__(self, real):
            self._real = real

        def dependents(self, kind, id_):
            return []

        def get(self, *a, **k):
            return self._real.get(*a, **k)

        def list(self, *a, **k):
            return self._real.list(*a, **k)

        def delete(self, *a, **k):
            return self._real.delete(*a, **k)

    monkeypatch.setattr(scr, "_resolved_store", lambda: _BlindToDependents(store))
    choose(monkeypatch, other=True)
    scr._delete()
    box = asked()
    assert box.kind == "refusal", "the store's refusal takes the yellow box"
    assert "refusing to delete" in box.sentence and w.id in box.sentence, box.sentence
    # delete()'s dependents refusal carries field="artifact", so show_refusal adds the same fix
    # sentence it adds to every other fielded refusal -- the race path needs no refusal of its own.
    # The normal path still builds one, for the wording only: the store's sentence ends "pass
    # force=True to orphan them", and no front end offers that.
    assert box.beneath == "Select an artifact in the list in Records."
    assert store.get("prior", p.id).name == "ancestor", "the artifact survives its own refusal"


def test_sweep_removes_only_the_leftovers_and_reports_what_it_could_not(store, monkeypatch):
    """One action per kind and one for all kinds, behind a confirmation that lists exactly the rows
    the table calls incomplete. A directory that carries a manifest.json AT ALL is never touched --
    narrowed from "a usable manifest of this kind" once the old rule was found deleting a real
    calibration whose manifest was valid under a different schema. A directory that will not delete
    is reported and the rest still go, and nothing to do says so without asking."""
    from tests._fixtures import all_asked, artifact_screen, asked, forget_asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="keeper")
    leftover = store.kind_dir("prior") / "_unnamed__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    (leftover / "prior.pt").write_bytes(b"half a run, no manifest")
    backdate_tree(leftover)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    scr._sweep(all_kinds=False)                          # No -> nothing goes
    box = asked()
    assert box.default == "No"
    assert leftover.name in box.text, box.text
    assert "no manifest.json" in box.text, box.text
    assert ("A directory that carries a manifest.json of any kind is never touched by this."
            in box.text), box.text
    assert leftover.is_dir() and "Nothing was removed." in scr.status.text()
    choose(monkeypatch, other=True)                      # Yes -> the leftover goes, the artifact stays
    scr._sweep(all_kinds=False)
    assert not leftover.exists()
    assert store.get("prior", p.id).name == "keeper"
    assert "Removed 1 of 1" in scr.status.text(), scr.status.text()
    forget_asked()                                       # nothing to do: no dialog at all
    scr._sweep(all_kinds=False)
    assert all_asked() == [] and "Nothing to remove" in scr.status.text(), scr.status.text()
    # a directory that will not delete (a handle held open on Windows) is reported, never fatal
    stuck = store.kind_dir("prior") / "stuck__20260917T091000"
    stuck.mkdir()
    backdate_tree(stuck)
    monkeypatch.setattr(store, "sweep_incomplete",
                        lambda entries: ([], [("prior", "stuck__20260917T091000",
                                               "PermissionError: held open")]))
    scr._sweep(all_kinds=True)
    assert "could not be removed" in scr.status.text() and "held open" in scr.status.text()


def test_the_screens_sweep_offers_a_loose_file_and_never_a_records_payload(store, monkeypatch):
    """Loose files, swept through the window: the two front ends stay in step -- the owner must not
    have to open a terminal to clear something the tool can clear. The preview NAMES the file, as it
    names every leftover directory, because "Remove 3 items?" with no list is not a confirmation.

    The payload written inside the real artifact's own folder is the complement: ``loose_files``
    reads the kind directory's files and never descends, so nothing a record owns can be offered
    here even in principle -- the same shape ``remove_incomplete`` has against ``delete``.
    """
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="keeper")
    payload = store.path("prior", p.id) / "prior.pt"
    payload.write_bytes(b"a real artifact's payload")
    stray = store.kind_dir("prior") / "fdt_ratio_20260915_153042.png"
    stray.write_bytes(b"a picture an older build left beside the records")
    backdate_tree(store.kind_dir("prior"))

    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    scr._sweep(all_kinds=False)                      # the session guard answers No
    box = asked()
    assert stray.name in box.text, box.text
    assert "prior.pt" not in box.text, "a record's payload was offered"
    assert stray.is_file() and "Nothing was removed." in scr.status.text(), scr.status.text()

    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=False)
    assert not stray.exists(), "the file the operator confirmed is still there"
    assert payload.is_file(), "the sweep reached inside a valid record's own folder"
    assert store.get("prior", p.id).name == "keeper"
    assert "Removed 1 of 1 loose file" in scr.status.text(), scr.status.text()
    # No directory was a candidate, so no directory count is reported at all.
    assert "leftover director" not in scr.status.text(), scr.status.text()


def test_the_screens_legacy_directory_is_offered_by_sweep_all_kinds_only(store, monkeypatch):
    """The window and the tool answer the same question the same way. A legacy directory
    belongs to no kind, so "Sweep this kind…" has nothing to say about one -- offering it there
    would let a sweep of Priors remove something that has nothing to do with priors. "Sweep all
    kinds…" is the form that covers the whole root, and it is the only one that offers it.
    """
    from core.artifacts.store import LEGACY_DIRS
    from tests._fixtures import artifact_screen, asked, forget_asked, qt_app
    qt_app()
    legacy = store.root / LEGACY_DIRS[0]
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / "fdt3d_vs_S_20260915_153042.h5").write_bytes(b"an older build's sweep output")
    backdate_tree(store.root)

    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=False)
    assert legacy.is_dir(), "a per-kind sweep removed a directory that belongs to no kind"
    assert "Nothing to remove" in scr.status.text(), scr.status.text()
    # The per-kind form never read the store root, so it must not claim that no legacy directory
    # is there -- one is. The tool's per-kind sentence leaves the clause out for the same reason.
    assert "legacy" not in scr.status.text(), scr.status.text()

    forget_asked()
    scr._sweep(all_kinds=True)
    assert legacy.name in asked().text, asked().text
    assert not legacy.exists(), "the directory the operator confirmed is still there"
    assert "Removed 1 of 1 legacy director" in scr.status.text(), scr.status.text()


def test_the_screens_sweep_claims_nothing_it_could_not_read(store, monkeypatch):
    """The window's half, in step with the tool's. "Nothing to remove: every any kind's directory
    carries a manifest.json, and no loose file or legacy directory is here either" -- ungrammatical,
    and still printed when the store root could not be read, beside the sentence saying so. Each
    clause is said only where its read succeeded; the live-run refusal says "leftovers" (the sweep
    removes files too); "Sweep all kinds…" says what it covers."""
    from tests._fixtures import all_asked, artifact_screen, forget_asked, qt_app
    qt_app()

    def _unreadable():
        raise PermissionError(13, "Access is denied", str(store.root))

    monkeypatch.setattr(store, "legacy_dirs", _unreadable)
    scr = artifact_screen(store)
    forget_asked()
    scr._sweep(all_kinds=True)
    status = scr.status.text()
    assert all_asked() == [] and status.startswith("⚠ Nothing to remove"), status
    head = status.split(". ")[0]                     # the "nothing to remove" sentence itself
    assert "legacy" not in head and "any kind's" not in head, status
    assert "every directory of every kind carries a manifest.json" in head, status
    assert "no legacy directory can be swept" in status, "the unread root is still reported"
    assert "legacy directory" in scr.btn_sweep_all.toolTip(), scr.btn_sweep_all.toolTip()

    from core.gui.screens.artifact_screen import KIND_LABELS
    from tests._runs import running
    with running():
        scr._sweep(all_kinds=True)
    assert scr.status.text().endswith("before removing leftovers."), scr.status.text()
    # the Kind picker offers every kind the store keeps, and no kind it does not
    assert [scr.kind_combo.itemData(n) for n in range(scr.kind_combo.count())] == list(KIND_LABELS)
    assert "fdt" not in KIND_LABELS


def test_a_loose_file_written_moments_ago_is_offered_and_then_refused_not_removed(store, monkeypatch):
    """The recency guard for the file category, through the window. ``loose_files`` lists a file by
    what it IS, not by its age -- no listing can know whether something is still writing it -- so a
    file written seconds ago is OFFERED, and ``remove_loose``'s own guard is what refuses it. What
    has to hold is what already holds for a directory: the confirmation says so before it is
    answered, the file survives, and the status line names it and says why."""
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    d = store.kind_dir("diagnostic")
    d.mkdir(parents=True, exist_ok=True)
    fresh = d / "ratio_20260924_101500.png"
    fresh.write_bytes(b"a picture something may still be writing")   # NOT backdated: written just now
    scr = artifact_screen(store)
    _show_kind(scr, "diagnostic")
    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=False)
    informative = asked().text
    assert fresh.name in informative, informative
    assert "recently written directory or file is refused" in informative, informative
    said = scr.status.text()
    assert fresh.is_file(), "a file something may still be writing was removed"
    assert "Removed 0 of 1 loose file" in said and fresh.name in said, said
    assert "may still be writing" in said, said
    assert "leftover director" not in said, "no directory was a candidate"
    assert said.startswith("⚠ "), said


def test_the_sweep_removes_exactly_what_the_confirmation_listed(store, monkeypatch):
    """The confirmation BINDS the action. It used to re-scan at removal time, so a directory
    created while the dialog sat open -- by another process, or by a run in this one -- was deleted
    although the operator never saw it, and the status line then read "Removed 2 of 1 leftover
    directories". The list that is shown is the list that is handed to the store, by name.

    The second directory is created BY THE DIALOG ITSELF, which is exactly when the old rescan
    picked it up.
    """
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    shown_leftover = store.kind_dir("prior") / "shown__20260917T090000"
    shown_leftover.mkdir(parents=True, exist_ok=True)
    backdate_tree(shown_leftover)
    appeared = store.kind_dir("prior") / "appeared_during_the_dialog"

    def _appears():
        appeared.mkdir(parents=True, exist_ok=True)
        backdate_tree(appeared)          # even an OLD one must not go: it was never shown

    choose(monkeypatch, other=True, during=_appears)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    scr._sweep(all_kinds=False)
    assert shown_leftover.name in asked().text, asked().text
    assert not shown_leftover.exists(), "the directory the operator confirmed is still there"
    assert appeared.is_dir(), "a directory that appeared after the listing was removed"
    assert "Removed 1 of 1" in scr.status.text(), scr.status.text()


def test_a_directory_whose_manifest_will_not_parse_is_listed_but_never_swept(store, monkeypatch):
    """``_entries`` calls three shapes incomplete and they are not the same thing: no manifest at all
    is a crash before the write, but a manifest that EXISTS and will not parse -- or that declares
    another kind -- means "something is here I do not understand". The old rule was found deleting a
    real calibration with its payload, because a manifest valid under a DIFFERENT SCHEMA reads as "no
    artifact here", and ``manifest.SCHEMA`` is expected to move.

    So: those rows stay in the LISTING with their reason, the confirmation never offers them, and
    the status line says they were left alone rather than silently dropping them."""
    from core.artifacts.store import MANIFEST
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    d = store.kind_dir("prior")
    d.mkdir(parents=True, exist_ok=True)
    torn = d / "torn__20260917T090001"
    torn.mkdir()
    (torn / MANIFEST).write_text("{not json", encoding="utf-8")
    plain = d / "no_manifest__20260917T090002"
    plain.mkdir()
    backdate_tree(d)

    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    assert {_select(scr, i).dir_name for i in range(scr.table.topLevelItemCount())} == \
        {torn.name, plain.name}, "both shapes are listed"

    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=False)
    informative = asked().text
    assert plain.name in informative and torn.name not in informative, informative
    assert not plain.exists(), "the manifest-less leftover should have gone"
    assert torn.is_dir(), "a directory with a manifest this build cannot read was removed"
    assert (torn / MANIFEST).is_file()
    said = scr.status.text()
    assert "Removed 1 of 1" in said and torn.name in said, said
    assert "unreadable manifest" in said, said
    assert _select_ref(scr.table, torn.name).reason.startswith("unreadable manifest"), \
        "the row it was reported on must still be in the listing"


def test_a_directory_something_may_still_be_writing_is_reported_not_removed(store, monkeypatch):
    """The recency guard, through the window. The manifest is written LAST, so a run in flight -- in
    this process or another -- is indistinguishable from a leftover by content alone. A sweep from a
    second process was found removing a live writer's directory: the run died at its commit, and a
    running cache lost its committed shards. The window's guard, its run controller's live run, is
    same-process only.

    The candidate is still LISTED (the table cannot know how old it is either), so what has to hold
    is that the removal refuses it and the status line says why -- and that the confirmation says so
    BEFORE it is answered, because otherwise the one dialog an operator sees while a training runs
    offers to remove that training's directory with no warning at all."""
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    live = store.kind_dir("prior") / "inflight__20260917T090000"
    live.mkdir(parents=True, exist_ok=True)
    (live / "prior.pt").write_bytes(b"a run still writing this")   # NOT backdated: written just now
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=False)
    assert "still being written" in asked().text, asked().text
    said = scr.status.text()
    assert live.is_dir() and (live / "prior.pt").is_file(), "a live run's directory was removed"
    assert "Removed 0 of 1" in said, said
    assert "may still be writing" in said and live.name in said, said
    assert said.startswith("⚠ "), said


def test_a_sweep_that_throws_is_reported_on_the_status_line_and_the_pickers_are_told(store, monkeypatch):
    """The removal call was made UNGUARDED, so a kind that could not be read threw out of the
    click AFTER earlier kinds' leftovers were already gone -- the application's last-resort red box,
    no status line, and ``store_changed`` never emitted, so the three pickers kept showing rows that
    had just been deleted. Every other entry point on this screen reports on the status line."""
    from tests._fixtures import artifact_screen, asked, qt_app
    qt_app()
    leftover = store.kind_dir("prior") / "leftover__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    backdate_tree(leftover)

    def _boom(entries):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(store, "sweep_incomplete", _boom)
    scr = artifact_screen(store)
    changed = []
    scr.store_changed.connect(lambda: changed.append(1))
    _show_kind(scr, "prior")
    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=True)                  # must not raise out of the click
    said = scr.status.text()
    assert "PermissionError" in said and "Access is denied" in said, said
    assert said.startswith("⚠ "), said
    assert changed, "the pickers were never told the store may have moved"
    assert asked().title == "Remove what no artifact accounts for", \
        "the confirmation is the only box: a disk problem is not a refusal"


def test_note_delete_and_sweep_are_refused_while_a_run_is_live_and_reading_is_not(store):
    """The live-run refusal, in the window's own wording -- the model builder's "A task is running --
    wait for it to finish before validating." and "... before saving." (quoted, not cited by line
    number, which moved). Every WRITE is refused while a run is live; READING never is -- which is the
    whole reason the browser is a plain screen and not a run host, so nothing here is greyed out
    either."""
    from tests._fixtures import all_asked, artifact_screen, qt_app
    from tests._runs import running
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="busy")
    leftover = store.kind_dir("prior") / "_unnamed__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)
    scr.note_edit.setText("written during a train")
    with running():
        for action in (scr._set_note, scr._delete, lambda: scr._sweep(all_kinds=False)):
            scr._set_status("")
            action()
            assert "A task is running" in scr.status.text(), scr.status.text()
        assert all_asked() == [], "a refused action must not ask or explain in a box"
        assert store.get("prior", p.id).note == "", "the note must not be written"
        assert leftover.is_dir(), "the sweep must not run"
        scr.refresh()                                   # reading is never blocked
        assert scr.table.topLevelItemCount() >= 1
        _select_ref(scr.table, p.id)
        assert scr.note_edit.isEnabled() and scr.btn_delete.isEnabled(), \
            "the browser is not a run host: a live run greys nothing here"
    # _select above re-read the row's (empty) note into the box, as a selection change must; type it
    # again and the same click works now that nothing is running.
    scr.note_edit.setText("written after the train")
    scr._set_note()
    assert store.get("prior", p.id).note == "written after the train"


def test_a_delete_in_the_browser_reaches_the_three_store_pickers(store, monkeypatch):
    """Without this a picker keeps pointing at a deleted artifact: StorePicker.restore_key silently
    does nothing when the saved id has vanished, leaving whatever item happens to be current selected
    -- deliberate for a picker, and a defect the moment a browser can delete. Mirrors
    _refresh_model_combos: the window walks its own panels.

    The wiring (MainWindow._refresh_store_pickers and the store_changed connect) and the delete that
    emits store_changed are tested here together."""
    from core.gui.widgets.artifact_picker import StorePicker
    from tests._fixtures import qt_app
    qt_app()
    monkeypatch.setattr(StorePicker, "_resolved_store", lambda self: store)
    cfg = _nad_cfg()
    keep = _prior_artifact(store, cfg, name="keep")
    doomed = _prior_artifact(store, cfg, name="doomed", seed=3)
    w = build_window()
    try:
        picker = w.part("inference").prior_panel.prior_picker
        picker.refresh()
        picker.restore_key(doomed.id)
        assert picker.key() == doomed.id
        scr = w.part("records")
        _show_kind(scr, "prior")
        _select_ref(scr.table, doomed.id)
        choose(monkeypatch, other=True)
        scr._delete()
        ids = [picker.combo.itemData(i) for i in range(picker.combo.count())]
        assert doomed.id not in ids, "the picker still offers the deleted prior"
        assert keep.id in ids and picker.key() != doomed.id
        # and it is EVERY picker of the parts built, not just the one that happened to be looked at
        seen = []
        real = StorePicker.refresh
        monkeypatch.setattr(StorePicker, "refresh",
                            lambda self: seen.append(self.kind) or real(self))
        w._refresh_store_pickers()
        # A SUBSET, not an equality: the pickers are found by type, so a screen that gains one is
        # covered by construction, and an equality would make the change that adds it break this
        # test instead. No page lists the saved posteriors while the Training page has no view that loads one.
        assert {"observation", "prior"} <= set(seen), seen
    finally:
        w.close()


def test_the_windows_three_model_dialogs_go_through_the_session_guard(monkeypatch):
    """The window's last three boxes, now Your own models', are INSTANCE dialogs, so every box the GUI
    shows lands in SHOWN. The window showed these three with the C++ statics (QMessageBox.warning in
    _edit_user_model and after a failed delete_user_model, QMessageBox.information in
    _delete_user_model's run guard), which escape tests/conftest.py::_no_modal_dialogs -- it
    patches QMessageBox.exec, the instance method. Offscreen a static spins a nested event loop
    nothing ever closes, so a test that reached one STALLED instead of failing, which is why these
    three sites had no test at all. The statics are patched here as a tripwire rather than left
    live: if the conversion is ever undone, this fails naming the site instead of hanging the run.
    """
    from PySide6.QtWidgets import QMessageBox
    from core.Helpers import model_store
    from tests._fixtures import all_asked, forget_asked, qt_app
    from tests._runs import running
    qt_app()
    statics = []
    for name in ("warning", "information"):
        monkeypatch.setattr(QMessageBox, name,
                            lambda *a, _n=name, **k: statics.append(_n) or QMessageBox.Ok)

    def boom(*a, **k):
        raise RuntimeError("corrupt definition")

    w = build_window()
    models = w.part("models")
    try:
        forget_asked()                      # this test is about the three sites, not construction
        monkeypatch.setattr(models.builder, "load_existing", boom)
        models._edit_user_model("BROKEN")   # site 1 -- a definition that will not load
        assert models.current_page() == "list", "a definition that will not load opened the builder"
        monkeypatch.setattr(model_store, "delete_user_model", boom)
        with running():
            models._delete_user_model("BROKEN")  # site 2 -- refused while a run is live, nothing asked
        choose(monkeypatch, other=True)
        models._delete_user_model("BROKEN")  # the confirmation, then site 3 -- the delete fails
    finally:
        w.close()
    assert statics == [], f"the window still shows a box with a C++ static: {statics}"
    told = all_asked()
    assert [a.title for a in told] == ["Cannot edit model", "A task is running",
                                       "Delete model", "Delete failed"], \
        [a.title for a in told]
    assert told[0].marker == "warn" and "corrupt definition" in told[0].sentence
    assert told[1].marker == "info"
    assert "before deleting a model" in told[1].sentence, told[1].sentence
    assert told[3].marker == "warn" and "corrupt definition" in told[3].sentence


def test_a_leftover_row_is_nothing_to_act_on_and_no_row_at_all_is_a_refusal(store):
    """``_selected``'s two answers, which no other test here reaches.

    An INCOMPLETE directory is not an artifact: the Note box and Delete are DISABLED for it and, if
    a stale click gets through anyway, the status line says there is nothing there and points at the
    sweep -- no rule was broken, so no yellow box. Nothing selected IS a refusal, and it carries the
    field key whose fix sentence names the list (core/gui/fields.py's "artifact").
    """
    from tests._fixtures import all_asked, artifact_screen, asked, forget_asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    _prior_artifact(store, cfg, name="real")
    leftover = store.kind_dir("prior") / "half_a_run__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")

    # (a) nothing selected -- a refresh leaves no selection, so this is the launch state
    assert scr.table.current_summary() is None
    assert not scr.btn_delete.isEnabled() and not scr.note_edit.isEnabled()
    scr._delete()
    box = asked()
    assert (box.kind, box.marker) == ("refusal", "warn")
    assert box.sentence == "No artifact is selected."
    assert box.beneath == "Select an artifact in the list in Records."

    # (b) a leftover selected: disabled, and a forced call explains rather than refuses
    s = _select_ref(scr.table, leftover.name)
    assert not s.complete and s.dir_name == leftover.name
    assert not (scr.note_edit.isEnabled() or scr.btn_note.isEnabled()
                or scr.btn_delete.isEnabled()), "an incomplete row is not an artifact"
    assert scr.note_edit.text() == "", "there is no manifest, so there is no note to show"
    for doing, action in (("delete", scr._delete), ("annotate", scr._set_note)):
        forget_asked()
        scr._set_status("")
        action()
        assert all_asked() == [], "nothing was refused, so nothing is explained in a box"
        said = scr.status.text()
        assert leftover.name in said and f"nothing to {doing}" in said, said
        assert "no manifest.json" in said and "a sweep removes" in said, said
    assert leftover.is_dir(), "neither action may touch it"


class _Proxy:
    """Everything the screen asks of a store, delegated to a real one. Subclasses override the one
    method they want to lie about, which keeps each test's lie to a single visible line."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_a_read_failure_after_a_change_beats_the_actions_own_sentence(store, monkeypatch):
    """The re-list has the last word on the status line.

    A delete that SUCCEEDS followed by a re-list that CANNOT READ the store must not report
    "Deleted ...": the table empties, and "there is nothing here" against "I could not look" is the
    one distinction this screen exists to keep apart -- the same distinction refresh()'s error
    branch was built for. A success sentence painted over it would erase it.

    _after_change owns that order: the action hands it a sentence, and it sets it only when
    refresh() could read the store. Which also makes the wrong order unrepresentable -- no caller
    can write the status line before the re-list any more, because none of them writes it at all.
    """
    from tests._fixtures import artifact_screen, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="lonely")
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)

    class _ReadsFailOnceTheDeleteLands(_Proxy):
        """The real store until the delete goes through, and unreadable from then on -- a root that
        loses its permissions in the instant between the removal and the re-list."""

        deleted = False

        def delete(self, *a, **k):
            out = self._real.delete(*a, **k)
            self.deleted = True
            return out

        def list(self, kind):
            if self.deleted:
                raise PermissionError("Access is denied")
            return self._real.list(kind)

    proxy = _ReadsFailOnceTheDeleteLands(store)
    monkeypatch.setattr(scr, "_resolved_store", lambda: proxy)
    choose(monkeypatch, other=True)
    scr._delete()
    assert proxy.deleted, "the delete itself must have happened; this is about what is SAID"
    said = scr.status.text()
    assert "Could not read the prior artifacts" in said and "PermissionError" in said, said
    assert "Deleted" not in said, f"the success sentence hid the read failure: {said}"
    assert said.startswith("⚠ ") and scr.table.topLevelItemCount() == 0, said

    # (b) the same sentence DOES land when the re-list can read the store: the success message is
    #     withheld only by a failed read, never by the reordering itself.
    q = _prior_artifact(store, cfg, name="second", seed=5)
    monkeypatch.setattr(scr, "_resolved_store", lambda: store)
    scr.refresh()
    _select_ref(scr.table, q.id)
    changed = []
    scr.store_changed.connect(lambda: changed.append(True))
    scr._delete()
    assert scr.status.text() == "Deleted prior second.", scr.status.text()
    assert changed, "the pickers are told either way"


def test_an_unreadable_root_reports_on_the_status_line_instead_of_crashing_a_click(store, monkeypatch):
    """Every store read behind a button follows refresh()'s convention: reported, with its class, on
    the status line. Unguarded, an unreadable root turned a Delete click into an unhandled slot
    exception and the application's last-resort red box -- a crash report for a disk problem.

    Three reads are covered: dependents(), the list() _dependents_refusal does to say WHY each
    dependent depends, and the one _incomplete does for the sweep -- whose sentence now carries a
    next step, the one operator-facing line on this screen that had none.
    """
    from tests._fixtures import all_asked, artifact_screen, forget_asked, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="ancestor")
    with store.create("inference", cfg, name="child") as w:
        w.parents = {"prior": p.id}
        w.body = {"results": {}}
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)

    # (a) dependents() itself cannot be read
    class _NoDependentScan(_Proxy):
        def dependents(self, kind, id_):
            raise PermissionError("Access is denied")

    monkeypatch.setattr(scr, "_resolved_store", lambda: _NoDependentScan(store))
    forget_asked()
    scr._delete()
    said = scr.status.text()
    assert "Could not read what depends on prior ancestor" in said, said
    assert "PermissionError" in said and "nothing was deleted" in said, said
    assert all_asked() == [], "a disk problem is not a refusal and asks nothing"
    assert store.get("prior", p.id).name == "ancestor"

    # (b) the dependents are known but the list() that explains WHY cannot be read. Unguarded this
    #     raised from inside _dependents_refusal, i.e. after the refusal was already unavoidable.
    class _NoListForTheWhy(_Proxy):
        def list(self, kind):
            if kind == "inference":
                raise PermissionError("Access is denied")
            return self._real.list(kind)

    monkeypatch.setattr(scr, "_resolved_store", lambda: _NoListForTheWhy(store))
    forget_asked()
    scr._delete()
    assert "Could not read what depends on prior ancestor" in scr.status.text(), scr.status.text()
    assert all_asked() == [] and store.get("prior", p.id).name == "ancestor"

    # (c) the sweep's own read, and its next step
    class _NoListAtAll(_Proxy):
        def list(self, kind):
            raise PermissionError("Access is denied")

    monkeypatch.setattr(scr, "_resolved_store", lambda: _NoListAtAll(store))
    forget_asked()
    scr._sweep(all_kinds=False)
    said = scr.status.text()
    assert all_asked() == [], "there is nothing to confirm when the candidates could not be read"
    assert "The prior directory could not be read" in said and "PermissionError" in said, said
    assert "sweep again" in said, f"the one sentence with no next step: {said}"
    assert said.startswith("⚠ "), said
    assert "posterior" not in said, "a one-kind sweep must not have gone looking at every kind"


def test_sweeping_one_kind_leaves_another_kinds_leftover_alone(store, monkeypatch):
    """"Sweep this kind" reads self.kind(), the accessor everything else on this screen reads, and
    only the all-kinds button passes None. While the kind travelled as a
    falsy value, "all seven" was what a falsy kind meant downstream, so a one-kind sweep could
    widen to every directory in the store."""
    from tests._fixtures import artifact_screen, qt_app
    qt_app()
    mine = store.kind_dir("prior") / "junk_prior"
    theirs = store.kind_dir("diagnostic") / "junk_diagnostic"
    for d in (mine, theirs):
        d.mkdir(parents=True, exist_ok=True)
        backdate_tree(d)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    choose(monkeypatch, other=True)
    scr._sweep(all_kinds=False)
    assert not mine.exists(), "this kind's leftover should have gone"
    assert theirs.is_dir(), "a one-kind sweep reached into another kind"
    assert "Removed 1 of 1" in scr.status.text(), scr.status.text()
    # ... and the all-kinds button does reach it.
    scr._sweep(all_kinds=True)
    assert not theirs.exists() and "Removed 1 of 1" in scr.status.text(), scr.status.text()


def test_a_typed_note_survives_a_re_list_that_lands_on_the_same_artifact(store):
    """A re-list clears the table's selection before a row is chosen again, so rewriting the box on
    every selection change threw away a note typed and not yet applied even when the same artifact
    came back. Only a change of ARTIFACT repopulates it; a leftover, which has no note at
    all, clears it.

    ``a`` is deliberately the ONLY complete prior while the draft is being typed. ``_select_ref``
    walks the rows in order, and passing over a neighbour on the way is a real change of artifact --
    with a second one present, the helper rather than the re-list would be what cleared the box.
    Rows are newest-first, so every selection below is the single change one click makes.
    """
    from tests._fixtures import artifact_screen, qt_app
    qt_app()
    cfg = _nad_cfg()
    a = _prior_artifact(store, cfg, name="alpha")
    leftover = store.kind_dir("prior") / "junk__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")

    assert _select_ref(scr.table, a.id).id == a.id
    scr.note_edit.setText("half-typed, not applied")
    scr.refresh()                                   # selection cleared; the draft must survive it
    assert scr.table.current_summary() is None and not scr.note_edit.isEnabled()
    assert scr.note_edit.text() == "half-typed, not applied", scr.note_edit.text()
    _select_ref(scr.table, a.id)                    # back to the SAME artifact
    assert scr.note_edit.text() == "half-typed, not applied", \
        "the draft was discarded by a re-list that came back to the same artifact"
    assert scr.note_edit.isEnabled()

    # A different artifact DOES repopulate, from its own manifest. Written now, so it is the newest
    # and therefore the first row -- one selection change from here.
    b = _prior_artifact(store, cfg, name="beta", seed=7)
    store.set_note("prior", b.id, "beta's own note")
    scr.refresh()
    _select_ref(scr.table, b.id)
    assert scr.note_edit.text() == "beta's own note", scr.note_edit.text()
    # And a leftover, which has no note to show, clears it.
    _select_ref(scr.table, leftover.name)
    assert scr.note_edit.text() == "" and not scr.note_edit.isEnabled()

    # A note that was WRITTEN shows what was stored, trimmed -- not the untrimmed draft.
    _select_ref(scr.table, a.id)
    scr.note_edit.setText("   trimmed on the way in   ")
    scr._set_note()
    assert store.get("prior", a.id).note == "trimmed on the way in"
    assert scr.note_edit.text() == "trimmed on the way in", scr.note_edit.text()


def test_the_lineage_report_writes_exactly_what_render_lineage_returns(store, monkeypatch, tmp_path):
    """ONE renderer, and the GUI adds nothing to it -- no header, no banner, no trailing
    newline. Asserted against render_lineage itself rather than against the tool's `artifacts
    summary`, so the two front ends cannot drift: whichever wrote the file, a reviewer gets the same
    bytes. UTF-8 with LF endings, so 'the same bytes' is true on this platform too."""
    from core.artifacts import render_lineage
    from tests._fixtures import CHOOSER_CALLS, all_asked, answer_chooser, artifact_screen, qt_app
    qt_app()
    cfg = _nad_cfg()
    ancestor = _prior_artifact(store, cfg, name="ancestor")
    with store.create("inference", cfg, name="descendant") as w:
        w.parents = {"prior": ancestor.id}
        w.body = {"results": {"n_samples": 8}}
    scr = artifact_screen(store)
    _show_kind(scr, "inference")
    _select_ref(scr.table, w.id)
    out = tmp_path / "lineage.txt"
    answer_chooser(monkeypatch, str(out))
    scr._lineage_report()
    assert out.read_bytes() == render_lineage(store, "inference", w.id).encode("utf-8")
    text = out.read_text(encoding="utf-8")
    assert "ancestor" in text and ancestor.id in text, "the chain must reach the parent"
    assert all_asked() == [], "writing a report asks nothing"
    assert str(out) in scr.status.text(), scr.status.text()
    assert CHOOSER_CALLS == [("save", "Save lineage report", "inference-descendant-lineage.txt",
                              "Text file (*.txt)", str(out))]
    # It is a FILE and never a kind of its own: the store's directories gained nothing.
    assert [s.id for s in store.list("inference")] == [w.id]
    assert not (store.root / "reports").exists()


def test_the_lineage_report_is_a_read_and_needs_a_complete_row(store, monkeypatch, tmp_path):
    """Three legs of one rule. A report is a READ, so a live run does not refuse it -- unlike the
    note, the delete and the sweep. A leftover directory has no manifest and so no lineage. And a
    name the operator typed without an extension gets .txt rather than a file nothing opens."""
    from core.artifacts import render_lineage
    from tests._fixtures import CHOOSER_CALLS, answer_chooser, artifact_screen, asked, qt_app
    from tests._runs import running
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="ancestor")
    leftover = store.kind_dir("prior") / "_unnamed__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    _select_ref(scr.table, p.id)
    # A directory of its own: tmp_path also holds this test's prism.ini (_isolated_settings) and the
    # store fixture's Artifacts/, so it is not a place to count files in.
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    bare = out_dir / "chain"
    answer_chooser(monkeypatch, str(bare))
    with running():
        scr._lineage_report()
    written = bare.with_suffix(".txt")
    assert written.read_bytes() == render_lineage(store, "prior", p.id).encode("utf-8")
    assert not bare.exists(), "an extension-less name must gain .txt, not be written as given"
    # a leftover directory: no manifest, no lineage, and no file
    scr._set_status("")
    _select_ref(scr.table, leftover.name)
    scr._lineage_report()
    assert "no usable manifest" in scr.status.text(), scr.status.text()
    assert "lineage" in scr.status.text(), scr.status.text()
    # nothing selected at all: the fielded refusal, and still no file
    scr.table.clearSelection()
    scr.table.setCurrentItem(None)
    scr._lineage_report()
    box = asked()
    assert box.kind == "refusal"
    assert box.beneath == "Select an artifact in the list in Records."
    assert sorted(q.name for q in out_dir.iterdir()) == ["chain.txt"]
    assert CHOOSER_CALLS == [("save", "Save lineage report", "prior-ancestor-lineage.txt",
                              "Text file (*.txt)", str(bare))], \
        "a leftover and an empty selection must open no chooser"


def test_the_two_save_buttons_ask_with_their_own_title_suggested_name_and_filter(store, monkeypatch):
    """The browser's "Save…" and "Lineage report…" buttons each ask for a file to SAVE, under their
    own title, with the text-file filter and a suggested file name built from the selected record:
    its name, or its id when it has none. Every chooser is cancelled here, so nothing is written."""
    from PySide6.QtWidgets import QFileDialog
    from tests._fixtures import artifact_screen, qt_app
    qt_app()
    cfg = _nad_cfg()
    named = _prior_artifact(store, cfg, name="ancestor")
    bare = _prior_artifact(store, cfg, name="", seed=3)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")
    calls = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: calls.append(("save", a, k)) or ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *a, **k: calls.append(("open", a, k)) or ("", ""))
    for ref in (named.id, bare.id):
        _select_ref(scr.table, ref)
        scr._save_shown()
        scr._lineage_report()
    text = "Text file (*.txt)"
    assert calls == [
        ("save", (scr, "Save what is shown", "prior_ancestor.txt", text), {}),
        ("save", (scr, "Save lineage report", "prior-ancestor-lineage.txt", text), {}),
        ("save", (scr, "Save what is shown", f"prior_{bare.id}.txt", text), {}),
        ("save", (scr, "Save lineage report", f"prior-{bare.id}-lineage.txt", text), {})], calls


def test_the_lineage_button_is_disabled_without_a_complete_row(store):
    """btn_lineage must track the same condition its own handler guards on, so the button and the
    guard cannot disagree -- unlike btn_save, which is enabled off the pane's TEXT (something an
    incomplete row also has, its reason and its path), a lineage walk needs a resolvable artifact to
    start from. So this follows btn_delete/note_edit's rule (`live`) rather than btn_save's: disabled
    with nothing selected, disabled on a leftover, enabled on a complete row."""
    from tests._fixtures import artifact_screen, qt_app
    qt_app()
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="ancestor")
    leftover = store.kind_dir("prior") / "_unnamed__20260917T090000"
    leftover.mkdir(parents=True, exist_ok=True)
    scr = artifact_screen(store)
    _show_kind(scr, "prior")

    # (a) nothing selected -- a refresh leaves no selection, so this is the launch state
    assert scr.table.current_summary() is None
    assert not scr.btn_lineage.isEnabled()

    # (b) a complete row -- the button can act
    _select_ref(scr.table, p.id)
    assert scr.btn_lineage.isEnabled()

    # (c) a leftover -- the pane still has text (its reason, its path), so Save stays enabled, but
    # there is no artifact to walk, so lineage is disabled -- matching _lineage_report's own "has no
    # usable manifest" branch rather than Save's rule.
    _select_ref(scr.table, leftover.name)
    assert scr.detail.toPlainText(), "an incomplete row still has pane text"
    assert scr.btn_save.isEnabled(), "Save's own rule is unaffected by this fix"
    assert not scr.btn_lineage.isEnabled()

    # back to the complete row re-enables it
    _select_ref(scr.table, p.id)
    assert scr.btn_lineage.isEnabled()


# ── the records of the design on sets of recordings ──
def _cells_of(table, ident) -> dict:
    """The cells of the row of ``ident``, by the header's titles."""
    _select_ref(table, ident)
    item = table.currentItem()
    head = table.headerItem()
    return {head.text(c): item.text(c) for c in range(table.columnCount())}


def _set_records(store):
    """Records of the design on sets of recordings and of today's design in ``store``: a prior; a set posterior trained
    for the experiment development, an average of three of them, and one narrowed around the observation cell_b of
    two recordings; a posterior and an observation of today's design; a calibration and a predictive check at the
    bench design, the first passed and the second flagged; a pass rule at two designs, a step check, a timing of a
    short fit, and a calibration and a diagnostic of today's design: their ids by a word of each."""
    from core.SBI.truncate import TruncationRegion
    from tests._fixtures import (_posterior_artifact, averaged_record, build_pass_rule_record,
                                 build_set_calibration_record, build_set_predictive_record, build_step_record,
                                 build_timing_record, set_posterior_record, write_calibration, write_diagnostic,
                                 write_observation, write_set_observation)
    cfg = _nad_cfg()
    prior = _prior_artifact(store, cfg, name="tier1_prior").id
    ids = {"prior": prior, "one": set_posterior_record(store, cfg, prior=prior, name="dev_long").id}
    members = [set_posterior_record(store, cfg, prior=prior, name=f"tier1_avg_{at}").id for at in (1, 2, 3)]
    ids["average"] = averaged_record(store, cfg, prior=prior, members=members, name="tier1_avg").id
    ids["observation"] = write_set_observation(store, cfg, name="cell_b", recordings=2)
    ids["narrowed"] = set_posterior_record(
        store, cfg, prior=prior, name="dev_round", parents={"parent_posterior": ids["one"],
                                                            "observation": ids["observation"]},
        amortized=False, region=TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.999, n_latent=4,
                                                 x_obs_digest="0123456789abcdef")).id
    ids["todays"] = _posterior_artifact(store, cfg, name="zz_trained", parents={"prior": prior}).id
    ids["todays_observation"] = write_observation(store, cfg, name="todays_cell")
    ids["calibration"] = build_set_calibration_record(store, cfg, posterior=ids["one"], prior=prior, design="bench")
    ids["predictive"] = build_set_predictive_record(store, cfg, posterior=ids["one"], prior=prior, design="bench",
                                                    flagged=40)
    ids["pass_rule"] = build_pass_rule_record(store, cfg, posterior=ids["one"], prior=prior,
                                              designs={"spontaneous-pair": True, "bench": False})
    ids["step"] = build_step_record(store, cfg, posterior=ids["one"], prior=prior, design="largest")
    ids["timing"] = build_timing_record(store, cfg, prior=prior)
    ids["todays_calibration"] = write_calibration(store, cfg, posterior=ids["todays"], prior=prior)
    ids["todays_diagnostic"] = write_diagnostic(store, cfg, diagnostic="laplace", variant="laplace",
                                                parents={"posterior": ids["todays"], "prior": prior})
    return ids


def test_records_mode_names_an_average_and_a_narrowed_posterior(store):
    """Records' posterior rows say their kind in Mode: "sets" for a training on sets of recordings of its own, "sets,
    average of 3" for an average of three, "sets, narrowed" for a posterior from a narrowing round (amortized
    "narrowed"); a posterior of today's design keeps its kind of observation."""
    ids = _set_records(store)
    scr = artifact_screen(store)
    _show_kind(scr, "posterior")
    assert [scr.table.headerItem().text(c) for c in range(scr.table.columnCount())] == [
        "Name", "Created", "Mode", "Design", "Amortized", "Note"]
    assert _cells_of(scr.table, ids["one"])["Mode"] == "sets"
    assert _cells_of(scr.table, ids["average"])["Mode"] == "sets, average of 3"
    narrowed = _cells_of(scr.table, ids["narrowed"])
    assert (narrowed["Mode"], narrowed["Amortized"]) == ("sets, narrowed", "narrowed")
    todays = _cells_of(scr.table, ids["todays"])
    assert todays["Mode"] == store.get("posterior", ids["todays"]).body["mode"] and todays["Mode"] != "sets"


def test_records_design_reads_a_posteriors_experiment_and_an_observations_recordings(store):
    """Records' Design column, where Width stood: a posterior's experiment; a narrowed one's experiment and the
    observation it was narrowed around, by its name, or by its id once that observation is no longer in Records; an
    observation's experiment and its recordings' count; a record of today's design its width, as before. The command
    line's list shows the same."""
    from core.SBI.truncate import TruncationRegion
    from core.tool import browse
    from tests._fixtures import set_posterior_record
    ids = _set_records(store)
    scr = artifact_screen(store)
    _show_kind(scr, "posterior")
    assert _cells_of(scr.table, ids["one"])["Design"] == "development"
    assert _cells_of(scr.table, ids["narrowed"])["Design"] == "development, cell_b"
    (narrowed,) = [row for row in store.list("posterior") if row.id == ids["narrowed"]]
    assert browse._design(narrowed) == "development, cell_b"
    gone = set_posterior_record(
        store, _nad_cfg(), prior=ids["prior"], name="dev_round_gone", amortized=False,
        parents={"parent_posterior": ids["one"], "observation": "20260101T000000"},
        region=TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.999, n_latent=4,
                                x_obs_digest="0123456789abcdef")).id
    (row,) = [row for row in store.list("posterior") if row.id == gone]
    assert row.design == "development, 20260101T000000", row.design
    width = store.get("posterior", ids["todays"]).body["conditioning"]["width"]
    assert _cells_of(scr.table, ids["todays"])["Design"] == str(width)
    _show_kind(scr, "observation")
    assert [scr.table.headerItem().text(c) for c in range(scr.table.columnCount())] == [
        "Name", "Created", "Mode", "Design", "Note"]
    assert _cells_of(scr.table, ids["observation"])["Design"] == "development, 2 recordings"
    width = store.get("observation", ids["todays_observation"]).body["conditioning"]["width"]
    assert _cells_of(scr.table, ids["todays_observation"])["Design"] == str(width)


def test_calibrations_and_diagnostics_show_their_check_and_design(store):
    """Records' calibration and diagnostic rows show which check each is, the design it was read at and its result,
    read from their results, in the Checks step's words: "Calibration", "The bench design", "Passed"; a predictive
    check flagged, "Failed"; the pass rule at each of its designs; the step check at its design; the timing of a short
    fit at its experiment. A check of today's design shows its own words where its record says them, and no result."""
    ids = _set_records(store)
    scr = artifact_screen(store)
    _show_kind(scr, "calibration")
    assert [scr.table.headerItem().text(c) for c in range(scr.table.columnCount())] == [
        "Name", "Created", "Check", "Design", "Result", "Note"]
    cells = _cells_of(scr.table, ids["calibration"])
    assert (cells["Check"], cells["Design"], cells["Result"]) == ("Calibration", "The bench design", "Passed")
    cells = _cells_of(scr.table, ids["predictive"])
    assert (cells["Check"], cells["Design"], cells["Result"]) == ("Predictive check", "The bench design", "Failed")
    cells = _cells_of(scr.table, ids["todays_calibration"])
    assert (cells["Check"], cells["Design"], cells["Result"]) == ("", "", "")
    _show_kind(scr, "diagnostic")
    assert [scr.table.headerItem().text(c) for c in range(scr.table.columnCount())] == [
        "Name", "Created", "Check", "Design", "Result", "Note"]
    cells = _cells_of(scr.table, ids["pass_rule"])
    assert (cells["Check"], cells["Design"], cells["Result"]) == (
        "The pass rule", "Two spontaneous recordings, The bench design", "Failed")
    cells = _cells_of(scr.table, ids["step"])
    assert (cells["Check"], cells["Design"]) == ("Step check", "The largest design")
    cells = _cells_of(scr.table, ids["timing"])
    assert (cells["Check"], cells["Design"]) == ("Timing of a short fit", "development")
    cells = _cells_of(scr.table, ids["todays_diagnostic"])
    assert (cells["Check"], cells["Design"], cells["Result"]) == ("laplace", "", "")


def test_todays_records_stay_listed_and_readable(store):
    """Records of today's design stay listed beside the new design's, each kind's rows read with their detail pane:
    the posterior and the observation of today's design, its calibration and its diagnostic each selected show their
    manifest, as a record on sets of recordings does."""
    ids = _set_records(store)
    scr = artifact_screen(store)
    for kind, keys in (("posterior", ("todays", "one")), ("observation", ("todays_observation", "observation")),
                       ("calibration", ("todays_calibration", "calibration")),
                       ("diagnostic", ("todays_diagnostic", "pass_rule"))):
        _show_kind(scr, kind)
        for key in keys:
            summary = _select_ref(scr.table, ids[key])
            assert summary.complete, (kind, key)
            assert ids[key] in scr.detail.toPlainText(), (kind, key, scr.detail.toPlainText()[:300])
