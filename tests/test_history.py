"""The run history's reading of the folder of runs: which files every reader passes over as no run's history the
window can read."""
import json
import logging

from core.gui.run import history

# A page of a training of the design the window trained before it trained on sets of recordings, as the window wrote it
# on 24 November 2026: its word "Training", its stages begun by that design's rotation, simulation and fit, its settings
# naming that design's knobs, and no ``sets`` entry, which the window has written for every training since.
_EARLIER_RUN_PAGE = {
    "id": "20261124T101500-training", "word": "Training", "name": "retrain_3", "place": ["inference", "training"],
    "started": "2026-11-24T10:15:00-08:00", "ended": "2026-11-24T18:31:00-08:00", "last_heard": None,
    "outcome": "stopped", "stop_reason": None, "stage": "Fitting",
    "stages": [["Rotation", ["rotation_begins"], None],
               ["Simulation", ["simulation_writing", "simulation_resuming"], "Generating training data"],
               ["Fitting", ["simulation_complete", "patho_total", "chi_total", "chi_none"], "fit_epoch"],
               ["Saving", ["fit_ended", "sbi_converged"], None]],
    "acknowledged": False,
    "tries": [{"started": "2026-11-24T10:15:00-08:00", "ended": "2026-11-24T18:31:00-08:00", "outcome": "stopped",
               "failure": None, "batches_before": 0, "batches_after": 10000, "epochs_before": None,
               "epochs_after": 62}],
    "plan": None, "settings": {"bounds": "master_tier1.txt", "chi_mode": True, "reparam_rotate": True},
    "stop_keeps": None, "memory_limit": {"gib": 6.0, "source": "setting", "computer": "DESK"},
    "simulation_set": {"folder": "eda5c2a1e468", "batches": 10000, "at_start": 0, "at_end": 10000,
                       "per_batch": 2048, "seconds_per_batch": 9.7},
    "health": {"failed": 3, "simulated": 20480000, "memory_peak": 4.2, "batches_split": 0, "out_of_memory": False,
               "comparison": None},
    "fit": {"epochs": 62, "best_epoch": 60, "kept_id": "k1", "passes": 62, "discarded": False},
    "check": None, "result": None, "failure": None, "text": "20261124T101500-training.txt"}

# A page of an averaged training on sets of recordings, stopped in its second training after pass 40.
_SETS_PAGE = {
    "id": "20261212T091500-training", "word": "Training", "name": "dev_avg", "place": ["inference", "training"],
    "started": "2026-12-12T09:15:00-08:00", "ended": "2026-12-12T12:02:00-08:00", "last_heard": None,
    "outcome": "stopped", "stop_reason": None, "stage": "Training 2", "stages": [], "acknowledged": False,
    "tries": [], "plan": None, "settings": {"trainings": 3}, "stop_keeps": None,
    "memory_limit": {"gib": 6.0, "source": "setting", "computer": "DESK"}, "simulation_set": None,
    "sets": {"trainings": 3, "member": 2, "finished": 1, "passes": 40, "best_pass": 38, "seconds_per_pass": 74.0},
    "health": None, "fit": {"kept_id": "k2", "passes": 40, "discarded": False}, "check": None, "result": None,
    "failure": None, "text": "20261212T091500-training.txt"}


def _written(folder, page, records_root) -> "object":
    """``page`` written into ``folder`` as its own file, of the records folder ``records_root``, as the window wrote
    it then; the file's path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{page['id']}.json"
    path.write_text(json.dumps({**page, "records_root": str(records_root)}), encoding="utf-8")
    return path


def test_the_history_passes_over_a_run_page_of_the_earlier_design(tmp_path, caplog):
    """A training's page of the design the window trained before it trained on sets of recordings (its word a
    training's, no ``sets`` entry) is no run's history the window can read: every reader passes it over, as though
    it were not there, and the window's log names it once, with why. A training on sets of recordings beside it is
    read as before; so is that old page made running, which no PRISM closes as not seen to end."""
    folder, root = tmp_path / "runs", tmp_path / "Artifacts"
    old = _written(folder, _EARLIER_RUN_PAGE, root)
    kept = _written(folder, _SETS_PAGE, root)
    with caplog.at_level(logging.WARNING, logger=history.__name__):
        assert history.read(old) is None
        assert history.read(kept)["id"] == _SETS_PAGE["id"]
        assert [record["id"] for record in history.latest(folder, records_root=str(root), n=5)] == [_SETS_PAGE["id"]]
        assert [record["id"] for record in history.runs_of(folder, records_root=str(root))] == [_SETS_PAGE["id"]]
        assert history.newest_unseen(folder, records_root=str(root))["id"] == _SETS_PAGE["id"]
        assert history.amend(folder, _EARLIER_RUN_PAGE["id"], lambda record: record.update(acknowledged=True)) is None
    said = [record.getMessage() for record in caplog.records if str(old) in record.getMessage()]
    assert len(said) == 1 and "sets of recordings" in said[0], said
    running = {**_EARLIER_RUN_PAGE, "id": "20261124T101500-training-2", "outcome": "running", "ended": None}
    path = _written(folder, running, root)
    assert history.close_unseen(folder) == ()
    assert json.loads(path.read_text(encoding="utf-8"))["outcome"] == "running"


# A page of a calibration of the design the window checked before it trained on sets of recordings, as the window
# wrote it on 9 December 2026: its stages begun by lines of that design's engine, which the window no longer reads,
# and its text file holding a warning of that engine's, which the window once said in its own words.
_EARLIER_CHECK_PAGE = {
    "id": "20261209T141500-check", "word": "Check", "name": "Calibration", "place": ["inference", "checks"],
    "started": "2026-12-09T14:15:00-08:00", "ended": "2026-12-09T15:02:00-08:00", "last_heard": None,
    "outcome": "finished", "stop_reason": None, "stage": "Saving",
    "stages": [["Simulating the test datasets", [], "Generating training data"],
               ["Rank test", ["patho_total"], None], ["Joint coverage test", ["sbc_uniformity"], None],
               ["Saving", ["tarp_atc"], None]],
    "acknowledged": True, "tries": [], "plan": None, "settings": None, "stop_keeps": None,
    "memory_limit": {"gib": 6.0, "source": "setting", "computer": "DESK"}, "simulation_set": None,
    "health": {"failed": 3, "simulated": 2000, "memory_peak": None, "batches_split": 0, "out_of_memory": False,
               "comparison": None}, "fit": None,
    "check": {"key": "calibration", "sizes": {"n_cal": 2000}, "seconds": 2820.0,
              "stages": {"Simulating the test datasets": 1800.0, "Rank test": 600.0}, "result": {}},
    "result": {"kind": "calibration", "id": "c1", "name": "cal_dec", "asked": "cal_dec"}, "failure": None,
    "text": "20261209T141500-check.txt"}
_EARLIER_CHECK_WARNING = ("[patho] batch 6: 3 new pathological trajectorie(s) -- 3 non-finite, 0 exactly constant, 0 "
                         "over 1e+06 in magnitude, of 2,000 simulated")


def test_a_check_page_of_the_earlier_design_is_listed_and_drawn_with_none_of_that_designs_words(tmp_path):
    """A check's page of the design the window checked before it trained on sets of recordings is read as any check's:
    Home lists it among the last runs by its word and name, and the run's page draws it, past, from its two files: its
    end as its history says it, and the warning of that design's engine in its text file said from the engine as it
    stands, never in the window's words for it of that time (its failed simulations counted)."""
    from datetime import datetime
    from core.gui import main_window
    from tests._fixtures import build_run_host
    folder, root = tmp_path / "runs", tmp_path / "Artifacts"
    path = _written(folder, _EARLIER_CHECK_PAGE, root)
    text = folder / _EARLIER_CHECK_PAGE["text"]
    text.write_text("".join(f"2026-12-09 {at} {level} {said}\n" for at, level, said in (
        ("14:15:01", "info", "Simulating the test datasets"), ("14:20:00", "warning", _EARLIER_CHECK_WARNING),
        ("14:45:00", "info", "SBC uniformity checks:"))), encoding="utf-8")
    record = history.read(path)
    assert record is not None and record["id"] == _EARLIER_CHECK_PAGE["id"]
    assert [(row.label, row.outcome) for row in main_window._last_runs(folder, str(root))] == [
        ("Check Calibration", "finished")]
    view = build_run_host().run_view
    view.show_past(record, text, clock=lambda: datetime.fromisoformat("2026-12-10T09:00:00-08:00"))
    said = [row.sentence.plain_text() for row in view.message_rows()]
    assert view.mode == "past" and view.sentence.text().startswith("Check finished on"), view.sentence.text()
    assert "The calibration cal_dec is saved." in view.sentence.text(), view.sentence.text()
    assert len(said) == 1 and said[0].endswith(f"From the engine: {_EARLIER_CHECK_WARNING}."), said
    assert not any("Failed simulations" in one for one in said), said


def test_a_history_is_amended_whole_and_an_amendment_that_cannot_land_changes_nothing(tmp_path, caplog):
    """``amend`` reads a run's history back, makes the change to a copy of its record and writes the file whole by
    replace: the record before with the one change and nothing else, handed back, and no temporary file left. A file
    that is gone, one that is torn, one that holds another run, and a change that raises are each None, nothing written
    and nothing raised."""
    import copy
    from tests._fixtures import write_history
    folder, run = tmp_path / "runs", "20261003T080000-training"
    write_history(folder, id=run, word="Training", started="2026-10-03T08:00:00-07:00", outcome="stopped",
                  fit={"kept_id": "20261003T090000", "passes": 3, "discarded": False})
    path = folder / f"{run}.json"
    before = history.read(path)

    def discarded(record):
        record["fit"]["discarded"] = True

    made = history.amend(folder, run, discarded)
    on_disk = history.read(path)
    wanted = copy.deepcopy(before)
    discarded(wanted)
    assert on_disk == wanted == made, "the amendment wrote more, or less, than its one change"
    assert list(folder.glob("*.tmp")) == []
    (folder / "20261004T080000-training.json").write_text('{"id": "20261004T08', encoding="utf-8")
    write_history(folder, id="20261005T080000-training", word="Training", started="2026-10-05T08:00:00-07:00",
                  outcome="finished")
    (folder / "20261005T080000-training.json").rename(folder / "20261006T080000-training.json")

    def broken(_record):
        raise KeyError("fit")

    torn = (folder / "20261004T080000-training.json").read_bytes()
    other = (folder / "20261006T080000-training.json").read_bytes()
    with caplog.at_level(logging.WARNING, logger=history.__name__):
        for gone, change in (("20261009T080000-training", discarded), ("20261004T080000-training", discarded),
                             ("20261006T080000-training", discarded), (run, broken)):
            assert history.amend(folder, gone, change) is None, gone
    assert history.read(path) == on_disk, "an amendment that could not land changed the file"
    assert not (folder / "20261009T080000-training.json").exists(), "an amendment of a gone file made one"
    assert (folder / "20261004T080000-training.json").read_bytes() == torn, "a torn file was written over"
    assert (folder / "20261006T080000-training.json").read_bytes() == other, "another run's file was written over"
    assert list(folder.glob("*.tmp")) == []
