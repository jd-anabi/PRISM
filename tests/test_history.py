"""The run history's reading of the folder of runs: which files every reader passes over as no run's history the
window can read."""
import json
import logging

from core.gui.run import history

# A page of a training of the design the window trained before it trained on sets of recordings, as the window wrote it
# on 24 November 2026: its word "Training", its stages begun by that design's rotation, simulation and fit, its settings
# naming that design's knobs, and no ``sets`` entry, which the window has written for every training since.
_TODAYS_PAGE = {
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


def test_the_history_passes_over_a_run_page_of_todays_design(tmp_path, caplog):
    """A training's page of the design the window trained before it trained on sets of recordings (its word a
    training's, no ``sets`` entry) is no run's history the window can read: every reader passes it over, as though
    it were not there, and the window's log names it once, with why. A training on sets of recordings beside it is
    read as before; so is that old page made running, which no PRISM closes as not seen to end."""
    folder, root = tmp_path / "runs", tmp_path / "Artifacts"
    old = _written(folder, _TODAYS_PAGE, root)
    kept = _written(folder, _SETS_PAGE, root)
    with caplog.at_level(logging.WARNING, logger=history.__name__):
        assert history.read(old) is None
        assert history.read(kept)["id"] == _SETS_PAGE["id"]
        assert [record["id"] for record in history.latest(folder, records_root=str(root), n=5)] == [_SETS_PAGE["id"]]
        assert [record["id"] for record in history.runs_of(folder, records_root=str(root))] == [_SETS_PAGE["id"]]
        assert history.newest_unseen(folder, records_root=str(root))["id"] == _SETS_PAGE["id"]
        assert history.runs_for(folder, "eda5c2a1e468") == []
        assert history.amend(folder, _TODAYS_PAGE["id"], lambda record: record.update(acknowledged=True)) is None
    said = [record.getMessage() for record in caplog.records if str(old) in record.getMessage()]
    assert len(said) == 1 and "sets of recordings" in said[0], said
    running = {**_TODAYS_PAGE, "id": "20261124T101500-training-2", "outcome": "running", "ended": None}
    path = _written(folder, running, root)
    assert history.close_unseen(folder) == ()
    assert json.loads(path.read_text(encoding="utf-8"))["outcome"] == "running"
