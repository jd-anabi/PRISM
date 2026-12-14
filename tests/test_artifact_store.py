"""The artifact store: manifest schema, provenance, the store and its writer, the loaders' refusals,
the simulation identity, and the stage contract."""
import json
import math
import os
import tempfile
import time
from pathlib import Path

import pytest
import torch

from core import config
from core.artifacts import manifest as mf
from core.artifacts import provenance as prov
from core.refusals import Refusal

from tests._fixtures import (CODE_FILES, CODE_ROOTS, _FakeDP, _gmm_in_box, _nad_cfg,
                             _posterior_artifact, _prior_artifact, _set_path, assert_cfg_unchanged,
                             backdate_tree, build_fit_record, snapshot_cfg,
                             write_simulation_set)


def _close(title, fig):
    """A closing figure sink. The writer's own sink saves the PNG and forwards here, and closes the
    figure itself only when nothing is forwarded, so a no-op sink leaks every figure it is handed."""
    from matplotlib import pyplot as plt
    plt.close(fig)


def test_manifest_json_round_trips_tensors_exactly():
    V = torch.linalg.qr(torch.randn(13, 13, dtype=torch.float64))[0]
    as_list = mf.tensor_to_json(V)
    assert isinstance(as_list, list) and isinstance(as_list[0][0], float)
    back = mf.json_to_tensor(json.loads(json.dumps(as_list)))
    assert torch.equal(back, V), "float64 must survive repr -> json -> float64 bit for bit"
    assert mf.tensor_digest(back) == mf.tensor_digest(V)
    assert len(mf.tensor_digest(V)) == 16


def _header(**over):
    d = dict(schema=mf.SCHEMA, kind="calibration", id="20260910T120000", name="cal", created="2026-09-10T12:00:00+00:00",
             note="", prism={"git_rev": "unknown", "git_dirty": None, "branch": "unknown"},
             env={}, inputs={"bounds": None, "cell": None, "units": None, "model": "X"},
             config={}, parents={"posterior": "20260910T110000", "prior": "20260910T100000"},
             fingerprints={}, payloads={}, figures=[], body={"results": {"n_cal": 10}})
    d.update(over)
    return d


def _post_body(**over):
    d = {"mode": "chi", "conditioning": {"width": 50}, "transform": {}, "amortized": True,
         "truncation": None, "training": {}}
    d.update(over)
    return d


def test_a_posterior_manifests_amortized_flag_must_agree_with_its_region():
    """The flag and the region are two views of one fact, and different readers gate on different
    ones -- the load path on the flag, calibration and inference on the region. A manifest where they
    disagree cannot be written or read."""
    ok = _header(kind="posterior", body=_post_body())
    assert mf.validate(ok).body["amortized"] is True
    region = {"dims": [0], "lo": [-1.0], "hi": [1.0], "level": 0.99}
    for bad in (_post_body(truncation=region),                          # amortized beside a region
                _post_body(amortized=False)):                           # truncated with none
        with pytest.raises(mf.ManifestError, match="an amortized one carries none$"):
            mf.validate(_header(kind="posterior", body=bad))
    assert mf.validate(_header(kind="posterior", body=_post_body(amortized=False, truncation=region))).id


def test_manifest_validation_refuses_missing_header_wrong_schema_bad_name_bad_id_and_nan():
    mf.validate(_header())                                                # the baseline is valid
    for bad, why in ((dict(schema=99), "schema"), (dict(kind="posteriors"), "kind"),
                     (dict(id="yesterday"), "id"), (dict(name="bad name!"), "name"),
                     (dict(body={"results": {"x": float("nan")}}), "finite"),
                     (dict(body={"wrong": 1}), "body"), (dict(extra=1), "unknown")):
        with pytest.raises(mf.ManifestError, match=why):
            mf.validate(_header(**bad))
    d = _header(); del d["parents"]
    with pytest.raises(mf.ManifestError, match="parents"):
        mf.validate(d)
    assert mf.validate(_header(id="20260910T120000-2")).id == "20260910T120000-2"
    assert mf.validate(_header(kind="simulation", id="0123456789ab",
                               body={k: None for k in mf.BODY_KEYS["simulation"]})).id == "0123456789ab"
    ok = _header(kind="diagnostic", body={"diagnostic": "sbc", "variant": "k4", "settings": {"repeats": 2},
                                          "results": {"n_valid": 8}})
    assert mf.validate(ok).body["diagnostic"] == "sbc"
    short = dict(ok["body"]); del short["variant"]
    with pytest.raises(mf.ManifestError, match="diagnostic body keys"):
        mf.validate(_header(kind="diagnostic", body=short))


def test_provenance_records_git_rev_and_dirty_and_unknown_outside_a_repo():
    here = prov.git_info(Path(__file__).resolve().parents[1])
    assert len(here["git_rev"]) == 40 and here["git_dirty"] in (True, False) and here["branch"]
    with tempfile.TemporaryDirectory() as tmp:
        out = prov.git_info(tmp)
    assert out == {"git_rev": "unknown", "git_dirty": None, "branch": "unknown"}


def test_provenance_starts_git_and_nvidia_smi_with_no_console_window(monkeypatch):
    """PRISM's window runs with no console, as its launcher starts it, and a console program started by a process
    with no console opens a console window of its own, on the screen while it runs, whether or not its output is
    read. So the two programs the provenance starts -- ``git``, three times for every record written and twice for
    the files under a model's folder that are not committed, which the Training step names before a long run, and
    ``nvidia-smi``, for the card's free memory beside the memory ceiling's field -- are started with no window
    (``CREATE_NO_WINDOW`` on Windows; elsewhere the flag is 0, which asks for nothing): each call is read as it is
    made, and every call the module makes to ``subprocess`` -- through its own name for that module or through a name
    imported from it, to ``run``, ``Popen``, ``check_output`` or any other -- carries the flag, read off its syntax
    tree, so that a call added without it is seen too."""
    import ast
    import subprocess
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    started = []

    def stand_in(command, *args, **kwargs):
        started.append((command[0], kwargs.get("creationflags")))
        return subprocess.CompletedProcess(command, 0, "1024\n" if command[0] == "nvidia-smi" else "abc\n", "")

    monkeypatch.setattr(subprocess, "run", stand_in)
    assert (prov.git_info(Path(__file__).resolve().parents[1])["git_rev"], prov._nvidia_smi_free_gib()) == ("abc", 1.0)
    assert started == [("git", no_window)] * 3 + [("nvidia-smi", no_window)], started
    started.clear()
    prov.uncommitted_under(Path(__file__).resolve().parent)
    assert started == [("git", no_window)] * 2, started
    tree = ast.parse(Path(prov.__file__).read_text(encoding="utf-8"))
    module = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
              for alias in node.names if alias.name == "subprocess"}
    taken = {alias.asname or alias.name for node in ast.walk(tree)
             if isinstance(node, ast.ImportFrom) and node.module == "subprocess" for alias in node.names}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and node.func.id in taken
        or isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
        and node.func.value.id in module)]
    flags = [next((ast.unparse(word.value) for word in call.keywords if word.arg == "creationflags"), None)
             for call in calls]
    assert flags == ["getattr(subprocess, 'CREATE_NO_WINDOW', 0)"] * 4, flags


def test_env_records_versions_and_device():
    env = prov.env_info(config.cpu_device())
    for key in ("python", "torch", "sbi", "PySide6", "numpy", "os", "hostname", "device_type", "device_name", "dtype"):
        assert key in env and env[key], key
    assert env["device_type"] == "cpu"


def test_config_root_does_not_depend_on_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.RESOURCES_ROOT.name == "Resources" and config.bounds_folder("NADROWSKI").is_dir()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "A"))
    assert config.artifacts_root() == tmp_path / "A"
    monkeypatch.delenv("PRISM_ARTIFACTS")
    assert config.artifacts_root() == config.RESOURCES_ROOT.parent / "Artifacts"


#: A commit of the earlier layout of the inputs, in which each kind of input had a folder of its own: the bounds files,
#: the cells, the units files and the models' own files, each kind's folder holding one folder for each model.
_EARLIER_LAYOUT = "f84224e9"
#: The commit that moved every model's inputs into the model's own folder.
_THE_MOVE = "183a9aec"


def _objects_at(commit: str) -> dict:
    """Every file under ``Resources/`` at ``commit``, by its path in the repository, with the id of the git object that
    holds its content. Skips the test, naming what is missing, where git is not found or ``commit`` is not in this
    repository's history, as in an exported tree or a shallow clone."""
    import shutil
    import subprocess
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not found, so the repository's history cannot be read")
    known = subprocess.run([git, "cat-file", "-e", f"{commit}^{{commit}}"], cwd=str(config.REPO_ROOT),
                           capture_output=True, timeout=120)
    if known.returncode != 0:
        pytest.skip(f"the commit {commit} is not in this repository's history (an exported tree, or a shallow clone)")
    listed = subprocess.run([git, "ls-tree", "-r", commit, "--", "Resources"], cwd=str(config.REPO_ROOT),
                            capture_output=True, text=True, timeout=120, check=True).stdout
    return {path: meta.split()[2] for meta, path in (line.split("\t", 1) for line in listed.splitlines())}


def test_a_path_recorded_before_the_move_resolves(tmp_path):
    """A record names each input file by its path under the inputs' folder. One written before each model's inputs
    moved into the model's own folder names its files where they stood then, and each such path is read as the file's
    place now: a bounds file, a cell, a units file and a plan from the folder of its kind to the model's own folder of
    them, a model's file from the folder of every model's into its own; a path of the layout of now, and any other, is
    joined onto the inputs' folder as a record's paths always were, an absolute one staying itself. The paths the
    suites' records named so are files of the tree now; and the window's reader of the bounds file a prior was built
    on reads such a path at the file's place now."""
    from core.gui.panels.inference import prior_tab
    root = config.RESOURCES_ROOT
    for recorded, now in (("Bounds/nadrowski/master.txt", config.bounds_folder("NADROWSKI") / "master.txt"),
                          ("Bounds/nadrowski/sub/x.txt", config.bounds_folder("NADROWSKI") / "sub" / "x.txt"),
                          ("Bounds\\nadrowski\\master.txt", config.bounds_folder("NADROWSKI") / "master.txt"),
                          ("Cells/nadrowski/master_weak.txt", config.cells_folder("NADROWSKI") / "master_weak.txt"),
                          ("Units/nadrowski/units.txt", config.units_file("NADROWSKI")),
                          ("Plans/nadrowski/retrain.txt", config.plans_folder("NADROWSKI") / "retrain.txt"),
                          ("Models/SHM.json", config.model_file("SHM")),
                          ("Models/nadrowski/bounds/master.txt", config.bounds_folder("NADROWSKI") / "master.txt"),
                          ("Models/shm/SHM.json", config.model_file("SHM")),
                          ("Units/nadrowski/other.txt", root / "Units" / "nadrowski" / "other.txt"),
                          ("Elsewhere/x.txt", root / "Elsewhere" / "x.txt"),
                          (str(tmp_path / "x.txt"), tmp_path / "x.txt")):
        assert config.resolve_recorded(recorded) == now, recorded
    for recorded in ("Bounds/nadrowski/master.txt", "Cells/nadrowski/master_weak.txt", "Units/nadrowski/units.txt"):
        assert config.resolve_recorded(recorded).is_file(), recorded
    for recorded in ("Bounds/nadrowski/master.txt", "Models/nadrowski/bounds/master.txt"):
        assert prior_tab.recorded_file({"path": recorded}) == "master.txt", recorded


def test_the_shipped_inputs_moved_unchanged():
    """The move of every model's inputs into the model's own folder changed no file's content. Each of the 35 files
    under ``Resources/`` at a commit of the earlier layout, every one in the folder of its kind, is at the commit that
    moved them the same git object, its content as git holds it, at the place the configuration's folder functions
    give it; and that commit holds nothing in the earlier layout's folders, nor a model's file outside its model's
    folder. Read from fixed commits of the repository's history, so a later edit of an input is no part of this; the
    test is skipped, naming what is missing, where git or either commit cannot be read."""
    from pathlib import PurePosixPath
    before, after = _objects_at(_EARLIER_LAYOUT), _objects_at(_THE_MOVE)

    def moved_to(old: str):
        kind, model, *rest = PurePosixPath(old).parts[1:]
        now = {"Bounds": lambda: config.bounds_folder(model).joinpath(*rest),
               "Cells": lambda: config.cells_folder(model).joinpath(*rest),
               "Units": lambda: config.units_file(model) if rest == ["units.txt"] else None,
               "Models": lambda: config.model_file(PurePosixPath(model).stem) if not rest else None}[kind]()
        return None if now is None else f"Resources/Models/{now.relative_to(config.MODELS_PATH).as_posix()}"

    counted = {}
    for old in before:
        kind = PurePosixPath(old).parts[1]
        counted[kind] = counted.get(kind, 0) + 1
    assert counted == {"Bounds": 12, "Cells": 14, "Units": 6, "Models": 3}, counted
    changed = [(old, moved_to(old)) for old, blob in before.items() if after.get(moved_to(old)) != blob]
    assert changed == [], changed
    left = [path for path in after if PurePosixPath(path).parts[1] in ("Bounds", "Cells", "Units")
            or PurePosixPath(path).parent == PurePosixPath("Resources/Models")]
    assert left == [], left


def test_sim_config_records_its_sources_and_the_feature_set_is_versioned():
    from core import cli, registry
    from core.config import bounds_folder, cells_folder, VALID_LABELS, VALID_MODELS
    from core.SBI.statistics import FEATURE_SET_VERSION
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"),
                              str(bounds_folder("nadrowski") / "master.txt"))
    assert cfg.sources["bounds"].endswith("master.txt") and cfg.sources["units"].endswith("units.txt")
    cli.load_and_validate_gt(cfg, str(cells_folder("nadrowski") / "master_spont.txt"))
    assert cfg.sources["cell"].endswith("master_spont.txt")
    inputs = prov.inputs_from_cfg(cfg)
    assert inputs["model"] == "NADROWSKI" and len(inputs["bounds"]["sha256"]) == 64
    assert inputs["bounds"]["path"] == "Models/nadrowski/bounds/master.txt"       # relative to Resources/
    assert isinstance(FEATURE_SET_VERSION, int) and FEATURE_SET_VERSION >= 1
    block = mf.conditioning_block(cfg)
    assert block["feature_set_version"] == FEATURE_SET_VERSION and block["width"] == block["input_dim"] + block["forcing_dim"]
    c = mf.config_from_cfg(cfg)
    assert c["model"] == "NADROWSKI" and c["param_keys"][0] == list(cfg.params_dict)[0]
    assert math.isfinite(c["dt_exp"])


from datetime import datetime, timedelta, timezone

from core.artifacts import store as st


def _cal_body(n=10):
    return {"results": {"n_cal": n}}


def _bodies():
    """One valid body per WRITER kind -- the seven ``store.create`` accepts. A FRESH dict per call, so
    a test that hands one to the writer cannot leave a mutation behind for the next.

    The simulation kind and the kept training (``fit``) are deliberately absent: neither has a writer
    at all (``store.create`` refuses both outright), and ``write_simulation_manifest`` and
    ``write_fit_manifest`` write their manifests. That absence is why
    ``test_bodies_covers_every_writer_kind`` closes this dict against ``BODY_KEYS`` MINUS those two
    kinds rather than against ``BODY_KEYS`` itself.
    """
    return {
        "prior": {"gmm": {"n_components": 2, "param_keys": ["a"],
                          "box": {"nd_lows": [0.0], "nd_highs": [1.0], "log_mask": [False]}},
                  "sweep": {}, "stability": {"accepted_sets": None, "iterations": 1}},
        "posterior": {"mode": "chi", "conditioning": {"width": 50}, "transform": {}, "amortized": True,
                      "truncation": None, "training": {}},
        "observation": {"mode": "chi", "conditioning": {"width": 50}, "x_obs_digest": "0" * 16,
                        "T_obs_cell": 1.0, "n_obs": 10, "forcing_vals": {}, "chi_obs_freqs": None,
                        "source": {"kind": "simulated"}},
        "calibration": _cal_body(), "inference": {"results": {"n_samples": 5}},
        "diagnostic": {"diagnostic": "sbc", "variant": None, "settings": {"repeats": 2},
                       "results": {"n_valid": 8}},
    }


def test_bodies_covers_every_writer_kind():
    """A SILENT pin. ``_bodies`` feeds the per-kind round trip and the finished-per-kind test, and
    neither is closed against the schema -- so a kind added to ``BODY_KEYS`` and forgotten
    here is simply never round-tripped, and nothing says so. Two kinds have no writer, and are
    subtracted rather than listed: the simulation kind and the kept training (``store.create`` refuses
    both), which is why ``_bodies`` omits them on purpose.
    """
    assert set(_bodies()) == set(mf.BODY_KEYS) - {"simulation", "fit"}, \
        "a kind in BODY_KEYS with no body here is silently never written by any test"
    for kind, body in _bodies().items():
        assert set(body) == set(mf.BODY_KEYS[kind]), kind


def _make(store, kind="calibration", name="", body=None, parents=None, note=""):
    with store.create(kind, None, name=name, note=note) as w:
        w.body = body if body is not None else _cal_body()
        w.parents = dict(parents or {})
        p = w.payload("results.json")
        p.write_text("{}", encoding="utf-8")
    return w


def test_create_list_get_round_trip_per_kind(store):
    bodies = _bodies()
    for kind, body in bodies.items():
        w = _make(store, kind, name=f"n_{kind}", body=body)
        rows = store.list(kind)
        assert [r.id for r in rows] == [w.id] and rows[0].complete and rows[0].name == f"n_{kind}"
        m = store.get(kind, w.id)
        assert m.to_dict() == store.get(kind, f"n_{kind}").to_dict() and m.body == body
        assert store.path(kind, w.id) == w.dir and m.payloads["results.json"] == prov.sha256_file(w.dir / "results.json")
        assert m.prism["git_rev"] != "" and m.env["python"]
    assert store.list("posterior")[0].width == 50 and store.list("posterior")[0].amortized is True
    assert store.list("diagnostic")[0].mode is None, \
        "the diagnostic body key is 'variant', not 'mode': Summary.mode is the OBSERVATION mode"


def test_writer_removes_the_directory_on_exception(store):
    class _Cancel(BaseException):           # the shape of gui.streams.WorkerCancelled
        pass
    with pytest.raises(_Cancel):
        with store.create("calibration", None) as w:
            w.payload("results.json").write_text("{}")
            raise _Cancel()
    assert not w.dir.exists() and store.list("calibration") == []


# The kinds ``store.create`` accepts that are NOT written progressively. Spelled out, and checked
# against _bodies below, so the pin that follows cannot quietly shrink as kinds are added.
ORDINARY_KINDS = ("prior", "posterior", "observation", "calibration", "inference", "diagnostic")


def test_every_ordinary_kind_still_removes_its_directory_on_a_failure(store):
    """Every kind the writer writes removes its directory on a failure: a delete that destroyed a finished
    artifact has been caught in this store before, so the six kinds' remove-on-exception is pinned HERE.

    Three exception shapes, because they arrive through the same ``__exit__``: a plain Exception, a
    BaseException (the shape of gui.streams.WorkerCancelled, which is what a stop asked for raises), and
    a ``Refusal``. Each is raised both after a payload and with NOTHING written: a kind must remove its
    directory whichever way, so neither "nothing was written" nor "it was a refusal" can be what decides.
    """
    class _Cancel(BaseException):
        pass

    assert set(ORDINARY_KINDS) == set(_bodies()), "a kind added to _bodies must be classified here"

    for kind in ORDINARY_KINDS:
        for boom in (RuntimeError, _Cancel, Refusal):
            for wrote in (True, False):
                tag = f"{boom.__name__}_{'wrote' if wrote else 'nothing'}"
                with pytest.raises(boom):
                    with store.create(kind, None, name=f"{kind}_{tag}") as w:
                        w.body = _bodies()[kind]
                        if wrote:
                            w.payload("results.json").write_text("{}", encoding="utf-8")
                        raise boom("the run failed")
                assert not w.dir.exists(), f"{kind} kept a half-written directory after {tag}"
        assert store.list(kind) == [], f"{kind} left a row behind"


def test_loose_files_sees_what_no_listing_can_and_removes_one_by_name(store):
    """``_entries`` iterates DIRECTORIES only, so a file sitting inside a kind directory is invisible
    to every listing in both front ends; an older build's run once left two PNGs that way, in a kind
    directory. This is the only route by which either front end can see or clear one; nothing
    is removed on the user's behalf.

    It can never reach a directory: the candidate is matched against ``loose_files``'s own entries,
    which are files. ``remove_incomplete`` owns the directories and refuses a non-directory, so the
    two calls cannot do each other's job -- the same safety property ``delete`` and
    ``remove_incomplete`` keep between them.
    """
    d = store.kind_dir("diagnostic")
    d.mkdir(parents=True, exist_ok=True)
    (d / "ratio_20260915_153042.png").write_bytes(b"\x89PNG stray")
    (d / "spont_20260915_153042.png").write_bytes(b"\x89PNG stray too")
    w = _make(store, "diagnostic", name="real", body=_bodies()["diagnostic"])   # writes results.json INSIDE its dir

    loose = store.loose_files("diagnostic")
    assert [f.name for f in loose] == ["ratio_20260915_153042.png", "spont_20260915_153042.png"], \
        "a valid record's payloads are never offered: they are inside its own directory"
    assert loose[0].size == len(b"\x89PNG stray") and loose[0].mtime > 0

    with pytest.raises(st.StoreError, match="was written") as recent:
        store.remove_loose("diagnostic", "ratio_20260915_153042.png")
    assert recent.value.field == "artifact", "the recency guard, shared with remove_incomplete"

    backdate_tree(d)
    store.remove_loose("diagnostic", "ratio_20260915_153042.png")
    assert [f.name for f in store.loose_files("diagnostic")] == ["spont_20260915_153042.png"]
    assert store.get("diagnostic", w.id).id == w.id, "a real record is untouched"

    # what it refuses
    for bad in ("real__" + w.id, "sub/x.png", "..", "", "nosuch.png"):
        with pytest.raises(st.StoreError):
            store.remove_loose("diagnostic", bad)
    assert (store.path("diagnostic", w.id)).is_dir(), "the record's directory is remove_incomplete's, not this call's"
    with pytest.raises(st.StoreError, match="unknown artifact kind"):
        store.loose_files("plot")
    assert store.loose_files("prior") == [], "a kind directory that does not exist has no loose files"


def test_a_record_whose_folder_will_not_go_after_a_failure_warns_and_keeps_the_runs_own_error(store, monkeypatch):
    """When the removal on the failure path itself fails (a held handle on Windows), the writer warns rather than let a
    PermissionError replace the exception that ended the run. The directory left behind has no manifest, and the
    warning says the store ignores it; it names the caller's ``with`` line, not the store's own frames."""
    def _held(path, **kw):
        raise PermissionError("held open by a preview pane")
    monkeypatch.setattr(st, "_rmtree_retry", _held)

    with pytest.warns(UserWarning, match="it has no manifest, so the store ignores it") as rec:
        with pytest.raises(RuntimeError, match="the run failed"):
            with store.create("calibration", None, name="held_cal") as w:
                w.payload("results.json").write_text("{}", encoding="utf-8")
                raise RuntimeError("the run failed")
    assert {Path(r.filename).name for r in rec if "could not remove" in str(r.message)} == {Path(__file__).name}


def _an_older_prisms_fdt_folder(root, *, holding: bool) -> dict:
    """``<root>/fdt`` as an older PRISM left it: empty, or holding one record of the effective temperature it
    measured, written here as raw files -- its manifest in the shape that build of the store wrote, its numbers and
    one figure. Returns every file under the folder by its path, with its bytes."""
    import hashlib
    folder = root / "fdt"
    folder.mkdir(parents=True)
    if holding:
        record = folder / "old_cell__20261001T120000"
        (record / "figures").mkdir(parents=True)
        numbers = b"an older build's numbers"
        (record / "data.h5").write_bytes(numbers)
        (record / "figures" / "t_eff_over_t.png").write_bytes(b"\x89PNG an older build's figure")
        manifest = {
            "schema": 1, "kind": "fdt", "id": "20261001T120000", "name": "old_cell",
            "created": "2026-10-01T12:00:00+00:00", "note": "left by an older PRISM",
            "prism": {"branch": "main", "git_dirty": False, "git_rev": "0" * 40},
            "env": {"device_name": "cpu", "device_type": "cpu", "dtype": "torch.float32", "python": "3.12.12"},
            "inputs": {"bounds": None, "cell": None, "model": None, "units": None},
            "config": {}, "parents": {}, "fingerprints": {},
            "payloads": {"data.h5": hashlib.sha256(numbers).hexdigest()},
            "figures": ["figures/t_eff_over_t.png"],
            "body": {"study": "single", "settings": {"F0": 0.05, "n_freqs": 4}, "seed": 7, "grid": None,
                     "points": None, "offgrid": None, "notices": [], "compared": None, "complete": True,
                     "results": None}}
        (record / "manifest.json").write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
    return {path: (path.read_bytes() if path.is_file() else None) for path in sorted(folder.rglob("*"))}


@pytest.mark.parametrize("holding", [False, True], ids=["empty", "holding an old record"])
def test_an_fdt_folder_an_older_prism_left_is_neither_listed_nor_touched(tmp_path, monkeypatch, capsys, holding):
    """The store keeps no record of the effective temperature now, so a folder ``fdt`` an older PRISM left beside
    the kind directories -- empty, as the owner's is, or holding a record -- is no kind of the store's, and the store
    never walks its own root: listing every kind, loading every kind's records, the leftover sweep of every kind
    (dry and with --yes), the store's summary, the Records screen's listing of every kind and its own clean leave
    the folder as it was, byte for byte, and none of them names it."""
    import shutil
    from core.tool import main
    from tests._fixtures import artifact_screen, backdate_tree, build_browse_store, choose, qt_app
    root = tmp_path / "Artifacts"
    ids = build_browse_store(root)
    store = st.ArtifactStore(root)
    before = _an_older_prisms_fdt_folder(root, holding=holding)
    backdate_tree(root)          # the whole store old enough that no recency guard spares it, so a sweep acts

    def untouched(what):
        now = {path: (path.read_bytes() if path.is_file() else None) for path in sorted((root / "fdt").rglob("*"))}
        assert (root / "fdt").is_dir() and now == before, f"{what} touched the folder an older PRISM left"

    def never_named(said):
        # the scratch folder's own path carries this test's name, which holds the word; what is said of the
        # store is read with that path taken out
        said = said.replace(str(tmp_path), "<scratch>").replace(tmp_path.as_posix(), "<scratch>")
        assert "fdt" not in said, said

    assert "fdt" not in st.KIND_DIRS and "fdt" not in st.LEGACY_DIRS
    for kind in st.KIND_DIRS:
        store.list(kind)
        store.loose_files(kind)
    for kind in ("prior", "posterior", "observation", "calibration", "inference", "diagnostic"):
        assert store.get(kind, ids[kind]) is not None, kind
    assert store.legacy_dirs() == []
    untouched("listing every kind")
    monkeypatch.setenv("PRISM_ARTIFACTS", str(root))
    capsys.readouterr()
    for argv in (["artifacts", "list"], ["artifacts", "sweep"], ["artifacts", "sweep", "--yes"],
                 ["artifacts", "summary", "posterior", ids["posterior"]]):
        assert main(argv) == 0, argv
        said = capsys.readouterr()
        never_named(said.out + said.err)
        untouched(" ".join(argv))
    qt_app()
    screen = artifact_screen(store)
    for kind in st.KIND_DIRS:
        screen.kind_combo.setCurrentIndex(screen.kind_combo.findData(kind))
    choose(monkeypatch, other=True)
    screen._sweep(all_kinds=True)
    never_named(screen.status.text())
    untouched("the Records screen")
    shutil.rmtree(root / "priors")                               # the rest of the store may change; this folder not
    store.list("prior")
    untouched("a listing after the store changed")


def test_a_legacy_directory_beside_the_kind_directories_is_seen_and_cleared(store):
    """The other half of the loose-file rule. The store never walks its own ROOT, so a ``crossval/``
    written by an older build sits beside the kind directories and no command in either front end
    can see it. The list of such names is a CLOSED literal: a store root is not a place to guess at,
    and offering to remove whatever happens to be there is how a sweep destroys something nobody
    meant it to.

    It can never reach a kind directory: a name that is one is refused even if it were listed, which
    is the mirror of ``remove_loose`` never reaching a directory.
    """
    assert st.LEGACY_DIRS == ("crossval",), \
        "the one directory an older build wrote beside the kind directories"
    assert not set(st.LEGACY_DIRS) & set(st.KIND_DIRS.values()), \
        "a legacy name that is also a kind directory would make this call reach a real artifact"

    assert store.legacy_dirs() == [], "nothing on disk, nothing offered"
    old = store.root / "crossval"
    old.mkdir(parents=True)
    (old / "sweep_S.h5").write_bytes(b"an older build's numbers")
    assert store.legacy_dirs() == ["crossval"]

    with pytest.raises(st.StoreError, match="was written"):
        store.remove_legacy("crossval")
    backdate_tree(old)
    store.remove_legacy("crossval")
    assert not old.exists() and store.legacy_dirs() == []

    kind_dir = store.root / st.KIND_DIRS["prior"]
    kind_dir.mkdir(parents=True, exist_ok=True)
    backdate_tree(kind_dir)                  # old enough that only the name rule can protect it
    for bad in ("priors", "nosuch", "../etc", "", "."):
        with pytest.raises(st.StoreError) as exc:
            store.remove_legacy(bad)
        assert exc.value.field == "artifact", bad
    assert kind_dir.is_dir(), "a kind directory is never this call's to remove"


@pytest.mark.skipif(os.name != "nt", reason="a directory junction is a Windows construct")
def test_a_legacy_name_that_is_a_junction_is_neither_offered_nor_followed(store):
    """``remove_legacy`` promises that a junction called ``crossval`` is never followed -- but on
    Windows ``Path.is_symlink()`` is False for a junction, so that check alone would offer one in
    ``legacy_dirs`` and hand it to the removal. The junction here points at a KIND directory inside
    the root, the case the resolved-parent comparison cannot catch (its parent IS the root): without
    the explicit junction check, only ``shutil.rmtree``'s own internals stood between the tidy-up
    and a real kind directory.
    """
    import _winapi
    kind_dir = store.root / st.KIND_DIRS["prior"]
    kind_dir.mkdir(parents=True)
    (kind_dir / "keep.txt").write_bytes(b"a real kind directory's contents")
    link = store.root / "crossval"
    _winapi.CreateJunction(str(kind_dir), str(link))
    try:
        backdate_tree(kind_dir)              # old enough that only the link rule can protect it
        assert link.is_dir() and not link.is_symlink(), "the premise: is_symlink() misses a junction"
        assert store.legacy_dirs() == [], "a junction is never offered"
        with pytest.raises(st.StoreError, match="no legacy directory") as exc:
            store.remove_legacy("crossval")
        assert exc.value.field == "artifact"
        assert (kind_dir / "keep.txt").is_file()
    finally:
        os.rmdir(link)                       # the junction only; its target is untouched


def test_a_legacy_name_that_resolves_to_another_directory_is_neither_offered_nor_removed(
        store, monkeypatch):
    """Windows addresses one directory by several names -- an 8.3 short name among them -- so a
    ``crossval`` that is really an alias of a KIND directory would pass every string check, and its
    resolved parent IS the root, so the realpath-parent check passes too. ``realpath`` expands the
    alias, so the resolved BASENAME must be the legacy name itself. The alias cannot be made without
    an administrator, so ``os.path.realpath`` is made to resolve ``crossval`` to ``simulations``,
    which is what an alias would look like to this code."""
    old = store.root / "crossval"
    old.mkdir(parents=True)
    (old / "sweep_S.h5").write_bytes(b"what an alias of a kind directory would hold")
    backdate_tree(old)                       # old enough that only the name rule can protect it
    real = os.path.realpath

    def _alias(p, *a, **k):
        r = real(p, *a, **k)
        if os.path.basename(r).lower() == "crossval":
            return os.path.join(os.path.dirname(r), st.KIND_DIRS["simulation"])
        return r

    monkeypatch.setattr(os.path, "realpath", _alias)
    assert store.legacy_dirs() == [], "an alias of another directory was offered"
    with pytest.raises(st.StoreError, match="resolves to") as exc:
        store.remove_legacy("crossval")
    assert exc.value.field == "artifact"
    assert (old / "sweep_S.h5").is_file(), "the aliased directory was removed"


def test_an_input_file_that_vanished_during_the_run_is_recorded_unhashed_not_lost(store, tmp_path):
    """The commit runs at the END of a run that may have taken days. An input file moved or edited
    meanwhile must be recorded as unhashed (and warned about), never raise out of the writer -- losing
    a finished run to a renamed cell file would be the worst possible failure mode of provenance."""
    cfg = _nad_cfg()
    gone = tmp_path / "vanished_cell.txt"
    gone.write_text("not a real cell", encoding="utf-8")
    cfg.sources["cell"] = str(gone)
    gone.unlink()
    with pytest.warns(UserWarning, match="vanished_cell") as rec:
        with store.create("calibration", cfg) as w:
            w.body = _cal_body()
    # Attributed to the caller's ``with``, as it was before the commit was split into _write and its
    # helpers: a warning that names store.py points nowhere useful.
    assert [Path(r.filename).name for r in rec if "vanished_cell" in str(r.message)] == \
        [Path(__file__).name]
    m = store.get("calibration", w.id)
    assert m.inputs["cell"]["sha256"] is None and "vanished_cell" in m.inputs["cell"]["path"]
    assert len(m.inputs["bounds"]["sha256"]) == 64, "the files that ARE there are still hashed"
    with pytest.raises(FileNotFoundError):
        prov.inputs_from_cfg(cfg)                      # the default is still to refuse
    # provenance.file_ref's missing branch must show the path the SAME way the found branch does
    # (resolve, then relative_to) -- a raw str(p) would leave a relative/".."-laden path exactly as
    # given, which a PRESENT file at the same location would never record.
    rel = os.path.relpath(gone, Path.cwd())
    missing_path = prov.file_ref(rel, missing_ok=True)["path"]
    gone.write_text("back", encoding="utf-8")
    try:
        present_path = prov.file_ref(rel)["path"]
    finally:
        gone.unlink()
    assert missing_path == present_path and not missing_path.startswith(".")


def test_a_name_shaped_like_an_id_is_refused(store):
    """get()/path() resolve a ref as an id OR a name, so a name shaped like an id would shadow the
    artifact whose id it is -- which could then never be addressed at all."""
    cfg = _nad_cfg()
    for bad in ("20260910T120000", "20260910T120000-2", "abcdef012345"):
        assert mf.ID_RE.match(bad)
        with pytest.raises(st.StoreError, match="shaped like an artifact id"):
            store.create("prior", cfg, name=bad)
    w = _make(store, "prior", name="p", body={
        "gmm": {"n_components": 2, "param_keys": ["a"],
                "box": {"nd_lows": [0.0], "nd_highs": [1.0], "log_mask": [False]}},
        "sweep": {}, "stability": {"accepted_sets": None, "iterations": 1}})
    with pytest.raises(st.StoreError, match="shaped like an artifact id"):
        store.rename("prior", w.id, "20260910T120000")
    assert store.rename("prior", w.id, "p").name == "p", "a rename to its OWN name is not a collision"


def test_a_truncated_manifest_is_listed_incomplete_and_never_loadable(store):
    w = _make(store, name="ok")
    (w.dir / st.MANIFEST).write_bytes((w.dir / st.MANIFEST).read_bytes()[:40])
    rows = store.list("calibration")
    assert len(rows) == 1 and not rows[0].complete and "manifest" in rows[0].reason
    with pytest.raises(st.StoreError, match="no complete"):
        store.get("calibration", "ok")
    (w.dir / st.MANIFEST).unlink()
    assert not store.list("calibration")[0].complete


def test_same_second_ids_get_a_suffix(tmp_path):
    fixed = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    s = st.ArtifactStore(tmp_path, clock=lambda: fixed)
    ids = [_make(s).id for _ in range(3)]
    assert ids == ["20260910T120000", "20260910T120000-2", "20260910T120000-3"]
    assert {r.id for r in s.list("calibration")} == set(ids)


def test_two_writers_created_before_either_is_entered_get_different_ids(tmp_path):
    """A caller may create two records before it dispatches, and create() puts nothing on disk -- so an
    id checked only against the disk would be minted twice in one second, and the second record would
    load as the first."""
    fixed = datetime(2026, 9, 22, 12, 0, 0, tzinfo=timezone.utc)
    s = st.ArtifactStore(tmp_path, clock=lambda: fixed)
    a, b = s.create("diagnostic", None), s.create("diagnostic", None)
    assert a.id != b.id and a.dir != b.dir, (a.id, b.id)


def test_rename_keeps_the_id_and_dependents_resolve(store):
    p = _make(store, "posterior", name="post", body={"mode": "chi", "conditioning": {}, "transform": {},
                                                     "amortized": True, "truncation": None, "training": {}})
    c = _make(store, "calibration", name="cal", parents={"posterior": p.id})
    store.rename("posterior", "post", "post_v2")
    m = store.get("posterior", "post_v2")
    assert m.id == p.id and store.path("posterior", p.id).name == f"post_v2__{p.id}"
    assert store.get("calibration", c.id).parents["posterior"] == m.id
    assert store.dependents("posterior", p.id) == [("calibration", c.id, "cal")]
    with pytest.raises(st.StoreError, match="already exists"):
        _make(store, "posterior", name="post_v2", body=m.body)
    with pytest.raises(st.StoreError):
        store.rename("posterior", p.id, "bad name")
    store.set_note("posterior", p.id, "kept")
    assert store.get("posterior", p.id).note == "kept"


def test_set_note_refuses_an_unknown_ref_with_the_artifact_field(store):
    """``set_note`` was the store mutation whose refusal carried no field key, so the front ends had
    nothing to look up and the yellow box came up with no "where to fix it" line under it. It carries
    a key now, like every other pre-spend refusal.

    The key is ``"artifact"``, NOT ``"note"``: this sentence is about a MISSING ARTIFACT, so the note
    key would send the operator to the Note box when the fix is to select an artifact that exists.
    ``"note"`` stays for ``core.refusals.require_note``'s own refusals, where the note text is what is
    wrong. The window's entry for ``artifact`` is "Select an artifact in the list in Records." and the
    tool has no flag for it (``FLAG["artifact"] is None``), so the tool's line ends at the message
    with no trailing parenthetical -- both pinned in ``tests/test_refusals.py`` and
    ``tests/test_nav_and_gating.py``. The sentence itself is unchanged and still names no box and no
    flag."""
    c = _make(store, name="cal")
    assert store.set_note("calibration", c.id, "kept for the paper").note == "kept for the paper"
    assert store.get("calibration", c.id).note == "kept for the paper"
    with pytest.raises(st.StoreError) as e:
        store.set_note("calibration", "nope", "x")
    assert str(e.value) == "no complete calibration artifact named or id'd 'nope'"
    assert e.value.field == "artifact", "a store refusal without a field key cannot name a control"
    assert isinstance(e.value, Refusal)


def test_delete_refuses_naming_dependents_and_force_deletes(store):
    p = _make(store, "posterior", name="post", body={"mode": "chi", "conditioning": {}, "transform": {},
                                                     "amortized": True, "truncation": None, "training": {}})
    _make(store, "inference", name="inf", body={"results": {}}, parents={"posterior": p.id})
    with pytest.raises(st.StoreError, match="inference inf"):
        store.delete("posterior", p.id)
    assert store.get("posterior", p.id)
    store.delete("posterior", p.id, force=True)
    with pytest.raises(st.StoreError):
        store.get("posterior", p.id)


def test_unnamed_artifacts_group_and_age_out(tmp_path):
    t0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
    clock = {"now": t0}
    s = st.ArtifactStore(tmp_path, clock=lambda: clock["now"])
    old = _make(s)
    clock["now"] = t0 + timedelta(days=3)
    new = _make(s)
    named = _make(s, name="keep")
    assert {r.id for r in s.unnamed("calibration")} == {old.id, new.id}
    assert [r.id for r in s.unnamed("calibration", older_than=timedelta(days=1))] == [old.id]
    assert s.list("calibration")[0].label.startswith("(unnamed") or named.name == "keep"


def test_store_fig_sink_saves_png_and_forwards(store):
    from matplotlib import pyplot as plt
    seen = []
    with store.create("calibration", None) as w:
        w.body = _cal_body()
        sink = w.fig_sink(forward=lambda title, fig: seen.append((title, fig.number)))
        f1 = plt.figure(); sink("SBC ranks (CDF)", f1)
        f2 = plt.figure(); sink("SBC ranks (CDF)", f2)
        assert plt.fignum_exists(f1.number), "a forwarded figure is the GUI's to close"
        w.fig_sink()("TARP coverage", plt.figure())
    m = store.get("calibration", w.id)
    assert m.figures == ["figures/sbc_ranks_cdf.png", "figures/sbc_ranks_cdf-2.png", "figures/tarp_coverage.png"]
    assert all((w.dir / f).stat().st_size > 0 for f in m.figures) and len(seen) == 2
    plt.close("all")


def test_default_store_is_swappable_and_resolves_from_the_root(monkeypatch, tmp_path):
    session_default = st.default_store()                 # the conftest sandbox; put it back at the end
    try:
        monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "R"))
        st.set_default_store(None)
        assert st.default_store().root == tmp_path / "R"
        other = st.ArtifactStore(tmp_path / "O")
        with st.use_store(other):
            assert st.default_store() is other and st.resolve_store(None) is other
        assert st.default_store().root == tmp_path / "R"
    finally:
        st.set_default_store(session_default)


_IDENTITY_KEYS = {
    "format", "model", "prior_fingerprint", "mode", "param_keys", "nd_lows", "nd_highs", "rescale_lows",
    "rescale_highs", "log_params", "reparam_rotate", "run_size", "n_runs", "steady_idx", "dt_nd_min",
    "dt_exp", "t_min_exp", "t_max_exp", "t_scale_bounds", "n_grid", "spontaneous_only", "summary_flags",
    "feature_set_version", "chi_mode", "chi_layout", "chi_k_pad", "chi_elem_w", "chi_f0", "chi_freq_bounds",
    "chi_max_cycles", "device", "dtype", "truncation", "units_sha256", "record_clock"}


def test_identity_carries_truncation_always_and_feature_set_version_rekeys(monkeypatch):
    from core.artifacts.identity import FORMAT, SimulationIdentity
    from core.SBI import statistics, truncate
    cfg = _nad_cfg(chi_mode=True)
    ident = SimulationIdentity.from_cfg(cfg, object(), 2048, 5000)
    d = ident.to_dict()
    assert d["format"] == FORMAT and d["truncation"] is None and d["prior_fingerprint"] is None
    assert d["feature_set_version"] == statistics.FEATURE_SET_VERSION and set(d) == _IDENTITY_KEYS
    monkeypatch.setattr(statistics, "FEATURE_SET_VERSION", statistics.FEATURE_SET_VERSION + 1)
    assert SimulationIdentity.from_cfg(cfg, object(), 2048, 5000).digest != ident.digest, \
        "a changed feature definition must re-key the cache"
    monkeypatch.undo()
    Q = torch.linalg.qr(torch.randn(13, 13, dtype=torch.float64))[0]
    region = truncate.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.999, n_latent=13, V=Q)
    t = SimulationIdentity.from_cfg(cfg, object(), 2048, 5000, truncation=region)
    assert t.truncated and t.to_dict()["truncation"] == region.identity_fields() and t.digest != ident.digest
    assert {k for k in _IDENTITY_KEYS if t.to_dict()[k] != d[k]} == {"truncation"}

    class _LoadedLike:                       # a LoadedPrior supplies its fingerprint outright
        fingerprint = "f" * 16
    assert SimulationIdentity.from_cfg(cfg, _LoadedLike(), 2048, 5000).to_dict()["prior_fingerprint"] == "f" * 16


def test_a_simulation_set_made_before_the_record_clock_is_never_one_setting_away(tmp_path):
    """A set simulated before the record clock joined the identity differs from today's in two entries, its format and
    its clock, so it is never offered as one setting away (a setting nobody can set, to continue rows that hold each
    cell at another time scale); the run's log names it as differing in its format."""
    from core.artifacts.identity import FORMAT, SimulationIdentity
    from core.SBI import clock, training_checkpoint as tc
    mine = SimulationIdentity.from_cfg(_nad_cfg(chi_mode=True), None, 4, 10).to_dict()
    assert FORMAT == "training-rows/5" and mine["format"] == FORMAT and mine["record_clock"] == clock.RECORD_CLOCK
    before = {key: value for key, value in mine.items() if key != "record_clock"}
    before["format"] = "training-rows/3"
    write_simulation_set(tmp_path, before, 10, complete=True)
    assert tc.near_miss_siblings(mine, tmp_path) == []
    (row,) = tc.sibling_differences(mine, tmp_path)
    assert [one["field"] for one in row.fields] == ["format", "record_clock"]
    assert f"{tc.identity_digest(before)} (10 batches, differs in format)" in tc.describe_siblings(mine, tmp_path)


def test_a_set_of_the_plain_step_on_the_record_clock_is_never_one_setting_away(tmp_path):
    """A set simulated on the record clock with the plain step at every step, before the corrected step joined it,
    differs from today's in two entries, its format and its clock's name, so it is never offered as one setting
    away (a setting nobody can set, to continue rows another step made); the run's log names it as differing in
    its format."""
    from core.artifacts.identity import FORMAT, SimulationIdentity
    from core.SBI import clock, training_checkpoint as tc
    mine = SimulationIdentity.from_cfg(_nad_cfg(chi_mode=True), None, 4, 10).to_dict()
    plain = dict(mine, format="training-rows/4", record_clock="frame-exact/1")
    write_simulation_set(tmp_path, plain, 10, complete=True)
    assert tc.near_miss_siblings(mine, tmp_path) == []
    (row,) = tc.sibling_differences(mine, tmp_path)
    assert [one["field"] for one in row.fields] == ["format", "record_clock"]
    assert f"{tc.identity_digest(plain)} (10 batches, differs in format)" in tc.describe_siblings(mine, tmp_path)
    assert ((FORMAT, clock.RECORD_CLOCK) == (mine["format"], mine["record_clock"])
            == ("training-rows/5", "frame-exact/2"))


def test_the_simulation_identity_fingerprints_the_units_file_it_was_built_with(tmp_path):
    """The derived force scale depends on Boltzmann's constant in the cell's units, so the cache identity
    carries the units file's fingerprint: line endings do not change it, an edit does, and a config with
    neither a units file nor unit tokens fails open to None."""
    import hashlib
    from core.artifacts.identity import FORMAT, SimulationIdentity
    cfg = _nad_cfg()
    lf = Path(cfg.sources["units"]).read_bytes().replace(b"\r\n", b"\n")
    ident = SimulationIdentity.from_cfg(cfg, None, 4, 2).to_dict()
    assert FORMAT == "training-rows/5" and ident["format"] == FORMAT
    assert ident["units_sha256"] == hashlib.sha256(lf).hexdigest()
    crlf, edited = tmp_path / "crlf.txt", tmp_path / "edited.txt"
    crlf.write_bytes(lf.replace(b"\n", b"\r\n"))
    edited.write_bytes(lf + b"# a declared change\n")
    assert SimulationIdentity.from_cfg(_nad_cfg(units_override=str(crlf)), None, 4, 2).to_dict()["units_sha256"] == ident["units_sha256"]
    assert SimulationIdentity.from_cfg(_nad_cfg(units_override=str(edited)), None, 4, 2).to_dict()["units_sha256"] != ident["units_sha256"]
    bare = _nad_cfg()
    bare.sources, bare.units_dict = {}, ()
    assert SimulationIdentity.from_cfg(bare, None, 4, 2).to_dict()["units_sha256"] is None


def test_the_simulation_identity_fingerprints_typed_unit_tokens_when_no_units_file_is_named():
    """Units typed as tokens name no file, and the derived force scale depends on them all the same (k_B
    in the cell's units takes its force and length factors), so the identity fingerprints the tokens:
    another force or length token re-keys the cache, the same tokens in another order do not, and the
    tokens' fingerprint is never the fingerprint of a units file holding the same tokens."""
    from core.artifacts.identity import SimulationIdentity

    def ident(tokens):
        return SimulationIdentity.from_cfg(_nad_cfg(units_override=tokens), None, 4, 2)

    pn = ident(("nm", "ms", "pN", "kHz"))
    fp = pn.to_dict()["units_sha256"]
    assert isinstance(fp, str) and len(fp) == 64
    for other in (("nm", "ms", "nN", "kHz"), ("um", "ms", "pN", "kHz")):
        o = ident(other)
        assert o.to_dict()["units_sha256"] != fp and o.digest != pn.digest, other
    assert ident(("kHz", "pN", "ms", "nm")).to_dict()["units_sha256"] == fp
    from_file = SimulationIdentity.from_cfg(_nad_cfg(), None, 4, 2).to_dict()["units_sha256"]
    assert sorted(_nad_cfg().units_dict) == ["kHz", "ms", "nm", "pN"] and from_file != fp
    unnamed = _nad_cfg()
    unnamed.sources = {}
    assert SimulationIdentity.from_cfg(unnamed, None, 4, 2).to_dict()["units_sha256"] == fp


# The parents a check's record names, by key: a posterior and a prior by their ids, a simulation set by its folder.
_CHECK_PARENTS = {"posterior": "20261001T100000", "prior": "20261001T090000", "simulation": "0123456789ab"}


@pytest.mark.parametrize("check, diagnostic, variant, parents", [
    pytest.param("band", "probes", "band", (), id="band"),
    pytest.param("audit", "probes", "mask", ("prior",), id="audit"),
    pytest.param("input_use", "ablation", None, ("posterior", "simulation"), id="input_use"),
    pytest.param("identifiability", "identifiability", "rotation", ("posterior",), id="identifiability"),
    pytest.param("pin_down", "identifiability", "jacobian", (), id="pin_down"),
    pytest.param("fixed_number", "sbc", "pooled", ("posterior", "prior"), id="fixed_number"),
    pytest.param("drive_study", "probes", "drive", (), id="drive_study"),
    pytest.param("across_prior", "identifiability", "laplace", ("posterior",), id="across_prior"),
    pytest.param("calibration", None, None, ("posterior", "prior"), id="calibration"),
])
def test_the_check_record_writers_write_what_the_engine_writes(store, check, diagnostic, variant, parents):
    """Each record a check leaves is written through the store's own writer, in seconds, and reads back as the engine's
    does: the store finds it, its manifest passes the schema's check, and its parents, its diagnostic and variant, its
    settings and results, its input cell file, its note and its moment of creation are what the writer was handed, every
    figure it lists is a picture on disk, and the id is stamped from the moment handed (as the store stamps one from its
    own clock), the store's clock put back after. The results are those ``check_results`` gives for the check, and each
    deciding check's default is a record that passes, read by the field it is judged on. Nothing is written beside the
    manifest and the pictures: no payload, no log. A parent that is no record's id is refused, since the engine named
    its parents by id. The engines that wrote these records are gone, and the window still reads the records an
    earlier PRISM wrote."""
    from tests._fixtures import check_results, write_calibration, write_diagnostic
    made = datetime(2026, 10, 3, 9, 30, 15, tzinfo=timezone(timedelta(hours=-7)))
    cell = config.cells_folder("nadrowski") / "master_spont.txt"
    named = {key: _CHECK_PARENTS[key] for key in parents}
    given = check_results(check)
    with pytest.raises(TypeError):
        check_results(check, no_such_setting=1)
    results = given["results"]
    verdicts = {row["label"]: row["verdict"] for row in results.get("channels", ())}
    passes = {"band": lambda: (results["band_holds"], results["drive_holds"]) == (True, True),
              "audit": lambda: ((results["invariants"]["hold"], results["attribution"]["holds"],
                                 results["cross_check"]["holds"], results["causes"]["non_finite_lock_in"]["count"])
                                == (True, True, True, 0) and abs(results["masked_fraction"] - 0.379) < 0.001),
              "calibration": lambda: results["verdict"]["passed"] is True,
              "input_use": lambda: ((verdicts["A1_mean"], verdicts["D3_bimodality"], results["counts"]["invisible"],
                                     results["counts"]["nonfinite"]) == ("healthy", "healthy", 0, 0)),
              "identifiability": lambda: isinstance(results["eigenvalues"], list)}
    assert passes.get(check, lambda: True)(), (check, results)
    clock = store._clock
    if diagnostic is None:
        kind, titles = "calibration", ("SBC ranks (CDF)", "TARP coverage")
        written = write_calibration(store, None, posterior=named["posterior"], prior=named["prior"], figures=titles,
                                    created=made, name="by_hand", note="a note", **given)
    else:
        kind, titles = "diagnostic", ("The figure",)
        written = write_diagnostic(store, None, diagnostic=diagnostic, variant=variant, parents=named, figures=titles,
                                   cell=str(cell), created=made, name="by_hand", note="a note", **given)
    assert store._clock is clock, "the store's clock was not put back"
    manifest = store.get(kind, written)
    assert mf.validate(manifest.to_dict()).id == written
    assert (manifest.kind, manifest.id, manifest.name, manifest.note) == (kind, written, "by_hand", "a note")
    assert manifest.created == "2026-10-03T16:30:15+00:00" and written == "20261003T163015", (manifest.created, written)
    assert manifest.parents == named
    folder = store.path(kind, written)
    assert manifest.figures == [f"figures/{st.slug(title)}.png" for title in titles]
    for figure in manifest.figures:
        assert (folder / figure).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", figure
    assert manifest.payloads == {} and not (folder / "log.txt").exists()
    if diagnostic is None:
        loaded = store.load_calibration(written)
        assert loaded.results == given["results"] and manifest.body == {"results": given["results"]}
        assert manifest.config == {"n_cal": 2000, "cal_n_scales": 200, "num_posterior_samples": 1000}
        assert manifest.inputs["cell"] is None
    else:
        loaded = store.load_diagnostic(written)
        assert (loaded.diagnostic, loaded.variant) == (diagnostic, variant)
        assert loaded.settings == given["settings"] and loaded.results == given["results"]
        assert manifest.config == given["settings"]
        assert manifest.inputs["cell"] == {"path": "Models/nadrowski/cells/master_spont.txt",
                                           "sha256": prov.sha256_file(cell)}
    if check == "band":
        assert check_results("band", band_holds=False)["results"]["band_holds"] is False
        assert check_results("band", repeats=5)["settings"]["repeats"] == 5
        with pytest.raises(KeyError, match="timing"):
            check_results("timing")
        before = sorted(path.name for path in store.kind_dir("diagnostic").iterdir())
        with pytest.raises(ValueError, match="smoke_posterior"):
            write_diagnostic(store, None, diagnostic="sbc", variant="pooled", parents={"posterior": "smoke_posterior"})
        with pytest.raises(ValueError, match="smoke_prior"):
            write_calibration(store, None, posterior=_CHECK_PARENTS["posterior"], prior="smoke_prior")
        assert sorted(path.name for path in store.kind_dir("diagnostic").iterdir()) == before


def test_a_simulation_sets_state_carries_its_unusable_counts(tmp_path):
    """A simulation set written for a test carries, in the state file, the unusable driven-recording counts the engine
    stores when it saves a chi training's batches: one ``[masked, total]`` pair for each batch done, none for a set
    written without them (as the state of a set written before the counts were kept), and a complete set keeps them.
    Counts that do not cover the batches done are refused before anything is written, since the engine never stores
    counts for a batch nobody counted."""
    from core.SBI import training_checkpoint
    identity = {"format": "training-rows/2", "prior_fingerprint": "f" * 16, "n_runs": 4, "truncation": None}
    counts = [(120, 400), (131, 410), (98, 380)]
    folder = write_simulation_set(tmp_path, identity, 3, chi_masked=counts)
    state = training_checkpoint.peek(folder)
    assert state["chi_masked"] == [[120, 400], [131, 410], [98, 380]]
    assert len(state["chi_masked"]) == state["batches_done"] == 3 and state["complete"] is False
    done = write_simulation_set(tmp_path, {**identity, "n_runs": 5}, 3, complete=True, chi_masked=counts)
    kept = training_checkpoint.peek(done)
    assert kept["chi_masked"] == state["chi_masked"] and kept["complete"] is True
    plain = write_simulation_set(tmp_path, {**identity, "n_runs": 6}, 2)
    assert "chi_masked" not in training_checkpoint.peek(plain)
    with pytest.raises(ValueError, match="for 2 batches"):
        write_simulation_set(tmp_path, {**identity, "n_runs": 7}, 2, chi_masked=counts)
    assert not training_checkpoint.resolve_dir({**identity, "n_runs": 7}, tmp_path).exists()


def test_the_observation_and_kept_round_writers_write_what_the_engine_writes(store):
    """An observation's record holds every key of its kind, with the digest, the kind of observation and the width of the
    conditioning it was handed (the digest also as the fingerprint the engine records), and its note. Written with no
    configuration, an observation of each kind holds the conditioning block the engine writes for a real configuration
    of that kind (the summary's part and the forcing part; of a frequency-response one its probe settings, its width
    having been the probe set's, whose code went with today's training), its forcing part following a width handed; one of frequency response, made from recordings, holds the frequencies of its driven
    recordings, and one of another kind none. A kept training's record holds the region of a narrowing round exactly as
    the engine writes one, beside the parents the round names, and none for a training that is not a round. Written in
    seconds; no payload."""
    from core import cli, registry
    from tests._fixtures import region_dict, write_observation
    seen = write_observation(store, None, name="obs_a", digest="fedcba9876543210", mode="chi", width=122, note="a note")
    manifest = store.get("observation", seen)
    assert mf.validate(manifest.to_dict()).id == seen and manifest.payloads == {}
    assert (manifest.name, manifest.body["mode"], manifest.body["x_obs_digest"], manifest.fingerprints["x_obs"]) == (
        "obs_a", "chi", "fedcba9876543210", "fedcba9876543210")
    assert manifest.body["conditioning"]["width"] == 122 and set(manifest.body) == set(mf.BODY_KEYS["observation"])
    assert manifest.note == "a note"
    default = store.get("observation", write_observation(store, None))
    assert default.body["x_obs_digest"] == "0123456789abcdef" and default.body["mode"] == "spontaneous"
    labels = config.VALID_LABELS[config.VALID_MODELS.index("NADROWSKI")]
    spontaneous = cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"),
                                      str(config.bounds_folder("nadrowski") / "master_spont.txt"))
    for mode, cfg in (("spontaneous", spontaneous), ("forced", _nad_cfg()), ("chi", _nad_cfg(chi_mode=True))):
        assert cfg.observation_mode == mode
        body = store.get("observation", write_observation(store, None, mode=mode)).body
        block, got = mf.conditioning_block(cfg), body["conditioning"]
        if mode == "chi":
            block, got = ({k: v for k, v in b.items() if k not in ("forcing_dim", "width")} for b in (block, got))
        assert got == block, mode
        freqs = body["chi_obs_freqs"]
        if mode == "chi":
            assert len(freqs) == cfg.chi_n_freqs and all(isinstance(f, float) and f > 0 for f in freqs), freqs
        else:
            assert freqs is None, (mode, freqs)
    assert default.body["conditioning"] == mf.conditioning_block(spontaneous)
    wider = store.get("observation", write_observation(store, None, mode="chi", width=130)).body["conditioning"]
    assert (wider["input_dim"], wider["forcing_dim"], wider["width"]) == (50, 80, 130), wider
    region = region_dict((0, 2), level=0.8)
    assert region["dims"] == [0, 2] and region["level"] == 0.8 and len(region["lo"]) == 2
    parents = {"prior": _CHECK_PARENTS["prior"], "simulation": _CHECK_PARENTS["simulation"],
               "parent_posterior": _CHECK_PARENTS["posterior"], "observation": seen}
    record = store.get("fit", build_fit_record(store, region=region, parents=parents))
    assert record.body["region"] == region and record.parents == parents
    assert store.get("fit", build_fit_record(store)).body["region"] is None


def test_a_check_results_keyword_moves_what_the_engine_moves_with_it():
    """A keyword of ``check_results`` moves a record as the engine's own run would move it. The audit's three
    consistency records each break alone, each by its own keyword, and each says it holds exactly when its counts say
    so, as the engine works it out; the share of unusable probes, and each cause's, is the count over the probes, as
    the engine divides them. In a drive study each verdict is the engine's own reading of its strength's ratio and the
    two picks are the engine's own choice from the verdicts, so a pick that is no strength driven, and two picks that
    no verdicts give, are refused; a cell that shows no clear oscillation is driven at no strength, so no strength has
    a reading or a verdict and nothing is picked or suggested, whatever picks are handed. A calibration of a fixed
    number of driven recordings holds that number in its settings and in its stratum together, a number from one to
    the probe slots."""
    from tests._fixtures import check_results, drive_picks, drive_verdict
    plain = check_results("audit")["results"]
    for keyword, record, holds in (("invariants_hold", "invariants", "hold"),
                                   ("attribution_holds", "attribution", "holds"),
                                   ("cross_check_holds", "cross_check", "holds")):
        broken = check_results("audit", **{keyword: False})["results"]
        assert [key for key in plain if plain[key] != broken[key]] == [record], keyword
        assert (plain[record][holds], broken[record][holds]) == (True, False), keyword
    for results in (plain, check_results("audit", invariants_hold=False, attribution_holds=False)["results"]):
        for record, holds in (("invariants", "hold"), ("attribution", "holds")):
            counts = [value for key, value in results[record].items() if key != holds]
            assert results[record][holds] is (not any(counts)), (record, results[record])
    crossed = check_results("audit", cross_check_holds=False)["results"]["cross_check"]
    assert crossed["batches"]["committed"] != crossed["batches"]["expected"], crossed
    with pytest.raises(TypeError):
        check_results("audit", hold=False)
    for fraction, runs in ((0.379, 100), (0.379, 37), (0.41, 12)):
        audit = check_results("audit", masked_fraction=fraction, num_runs=runs)["results"]
        assert audit["masked_fraction"] == audit["masked"] / audit["probes"], (fraction, runs)
        assert all(cause["share"] == cause["count"] / audit["probes"] for cause in audit["causes"].values())

    drive = check_results("drive_study")
    rows, settings = drive["results"]["strengths"], drive["settings"]
    assert [row["strength"] for row in rows] == settings["strengths"]
    assert [row["verdict"] for row in rows] == [
        drive_verdict(row["own_peak_ratio"], settings["free_min"], settings["captured_max"]) for row in rows]
    strongest, weakest = drive_picks(rows)
    assert drive["results"]["strongest_free_running"] == {"strength": 0.15, "cell_force": strongest["cell_force"]}
    assert drive["results"]["weakest_captured"] == {"strength": 0.8, "cell_force": weakest["cell_force"]}
    flat = check_results("drive_study", oscillating=False)["results"]
    assert flat["oscillating"] is False and [row["strength"] for row in flat["strengths"]] == settings["strengths"]
    assert all((row["chi_median"], row["plv_median"], row["own_peak_ratio"], row["verdict"]) == (None,) * 4
               for row in flat["strengths"]), flat["strengths"]
    assert (flat["strongest_free_running"], flat["weakest_captured"]) == (None, None)
    assert flat["suggested_forcing"] == {"free_running": None, "captured": None, "box": None}
    for pick in ({"strongest_free_running": 0.1}, {"weakest_captured": 0.5}):
        with pytest.raises(ValueError, match="strengths"):
            check_results("drive_study", **pick)
    with pytest.raises(ValueError):
        check_results("drive_study", strongest_free_running=0.4, weakest_captured=0.15)

    pooled = check_results("fixed_number")
    assert (pooled["settings"]["chi_k_fixed"], pooled["results"]["stratum"]) == (None, "pooled")
    fixed = check_results("fixed_number", chi_k_fixed=4)
    assert (fixed["settings"]["chi_k_fixed"], fixed["results"]["stratum"]) == (4, "k4")
    for wrong in (0, 13):
        with pytest.raises(ValueError):
            check_results("fixed_number", chi_k_fixed=wrong)


def test_the_input_use_record_holds_every_summary_channel_as_the_engine_sorts_them():
    """The input-use check's record holds one row for every summary channel the network reads, under the engine's own
    labels, sorted from the least displacement to the greatest as the engine sorts its sweep (a channel whose sweep gave
    no finite displacement last), with a few channels besides A1_mean and D3_bimodality compressed and neither of those
    two first. Each verdict is the one the engine's thresholds give its displacement against the median over the
    channels that move and stay finite, worked out as the engine works it out; each row's share of that median is its
    displacement over it; and the counts are the verdicts counted, out of every row. The keywords that make channels
    invisible or non-finite make that many rows of that verdict besides the two named channels, and a verdict handed for
    one of the two is that channel's alone."""
    import collections
    from core.SBI.statistics import FEATURE_LABELS, VALID_FLAG_LABELS
    from tests._fixtures import ABLATION_DEAD, ABLATION_INVISIBLE, ABLATION_NONFINITE, check_results
    float32_eps = float(torch.finfo(torch.float32).eps)
    labels = list(FEATURE_LABELS) + list(VALID_FLAG_LABELS) + ["logT"]

    def read(results):
        rows = results["channels"]
        assert collections.Counter(row["label"] for row in rows) == collections.Counter(labels)
        assert rows == sorted(rows, key=lambda row: (math.inf if row["max_disp"] is None else row["max_disp"],
                                                     row["label"]))
        live = [row["max_disp"] for row in rows if row["verdict"] not in (ABLATION_DEAD, ABLATION_NONFINITE)]
        med = float(torch.tensor(live).median())
        assert results["median_disp"] == med
        for row in rows:
            d = row["max_disp"]
            if row["verdict"] == ABLATION_DEAD:
                assert (d, row["rel_median"], row["p1"]) == (0.0, 0.0, row["p99"]), row
            elif row["verdict"] == ABLATION_NONFINITE:
                assert (d, row["rel_median"]) == (None, None), row
            else:
                judged = (ABLATION_INVISIBLE if d < float32_eps or d < med * 1e-4 else "severely compressed"
                          if d < med / 100 else "compressed" if d < med / 10 else "healthy")
                assert (row["verdict"], row["rel_median"]) == (judged, d / med), row
        verdicts = collections.Counter(row["verdict"] for row in rows)
        counted = {"constant": verdicts[ABLATION_DEAD], "invisible": verdicts[ABLATION_INVISIBLE],
                   "nonfinite": verdicts[ABLATION_NONFINITE]}
        assert results["counts"] == {**counted, "usable": len(rows) - sum(counted.values()), "total": len(rows)}
        return {row["label"]: (place, row["verdict"]) for place, row in enumerate(rows)}

    plain = read(check_results("input_use")["results"])
    assert len(plain) == len(labels) == 50
    assert plain["A1_mean"][1] == plain["D3_bimodality"][1] == "healthy"
    assert plain["A1_mean"][0] > 0 and plain["D3_bimodality"][0] > 0
    assert 1 <= [verdict for _place, verdict in plain.values()].count("compressed") <= 5
    marked = check_results("input_use", invisible=3, nonfinite=2)["results"]
    seen = read(marked)
    assert (seen["A1_mean"][1], seen["D3_bimodality"][1]) == ("healthy", "healthy")
    assert (marked["counts"]["invisible"], marked["counts"]["nonfinite"]) == (3, 2)
    assert [row["verdict"] for row in marked["channels"][-2:]] == [ABLATION_NONFINITE] * 2
    for keyword, verdict, count in (("a1", ABLATION_INVISIBLE, "invisible"), ("d3", ABLATION_DEAD, "constant"),
                                    ("a1", ABLATION_NONFINITE, "nonfinite"), ("d3", "compressed", None)):
        one = check_results("input_use", **{keyword: verdict})["results"]
        label, other = ("A1_mean", "D3_bimodality") if keyword == "a1" else ("D3_bimodality", "A1_mean")
        found = read(one)
        assert (found[label][1], found[other][1]) == (verdict, "healthy"), (keyword, verdict)
        if count is not None:
            assert one["counts"][count] == 1, (keyword, verdict, one["counts"])
    none = read(check_results("input_use", compressed=0)["results"])
    assert "compressed" not in [verdict for _place, verdict in none.values()], none
    with pytest.raises(TypeError):
        check_results("input_use", total=40)
    with pytest.raises(ValueError):
        check_results("input_use", invisible=30)


def test_simulation_directories_live_under_the_store_without_a_prefix(store):
    from core.SBI import training_checkpoint as tc
    ident = {"format": "training-rows/2", "n_runs": 3, "prior_fingerprint": "a" * 16, "truncation": None}
    d = tc.resolve_dir(ident)
    assert d.parent == store.kind_dir("simulation") and d.name == tc.identity_digest(ident)
    assert not d.name.startswith("train_")
    other = dict(ident, n_runs=4)
    od = tc.resolve_dir(other)
    (od / "shards").mkdir(parents=True)
    torch.save({"format": tc.CHECKPOINT_FORMAT, "identity": other, "V": None, "probe": None}, od / "header.pt")
    torch.save({"batches_done": 2, "complete": False, "rng": None}, od / "state.pt")
    assert tc.near_miss_siblings(ident)[0]["field"] == "n_runs"
    assert "n_runs" in tc.describe_siblings(ident)
    assert tc.checkpoints_using_prior("a" * 16) == [(od.name, 2)]


def test_simulation_manifest_written_at_create_and_refreshed_on_save_and_complete(store):
    from core.SBI import training_checkpoint as tc
    ident = {"format": "training-rows/2", "model": "X", "n_runs": 3, "run_size": 4,
             "prior_fingerprint": "b" * 16, "truncation": None}
    d = tc.resolve_dir(ident)
    tc.create(d, ident, schedule_t_scales=torch.ones(3), schedule_Ts=torch.ones(3), inits=torch.zeros(1, 2),
              V=None, probe=torch.zeros(7, 2, dtype=torch.float64), run_size=4, n_runs=3,
              parents={"prior": "20260910T100000"}, inputs=None, hw=config.cpu_device())
    m = store.get("simulation", d.name)
    assert m.id == d.name and m.body["batches_done"] == 0 and m.body["complete"] is False
    assert m.parents == {"prior": "20260910T100000"} and m.fingerprints["gmm"] == "b" * 16
    tc.save(d, from_batch=0, batch_k=2, rng=None, x_buf=torch.zeros(12, 5), th_buf=torch.zeros(12, 2), run_size=4)
    m2 = store.get("simulation", d.name)
    assert m2.body["batches_done"] == 2 and m2.created == m.created
    tc.mark_complete(d, 3, rows=(12, 5))
    m3 = store.get("simulation", d.name)
    assert m3.body["complete"] is True and m3.body["rows"] == [12, 5] and m3.body["wall_seconds"] >= 0.0
    assert store.simulation_for(ident) == d and store.list("simulation")[0].complete


def test_the_prior_parts_forcing_width_is_todays_with_chi_off():
    """The prior's parts give the width of the drive's block of a row of conditioning as today's training gave it
    with chi off, which the store's loaders of today's records compare: one place for each of the drive's parameters,
    driven and spontaneous."""
    from core.SBI import prior_parts
    for bounds in ("master.txt", "master_spont.txt"):
        cfg = _nad_cfg() if bounds == "master.txt" else _nad_cfg_from(bounds)
        assert not cfg.chi_mode
        assert prior_parts.expected_forcing_dim(cfg) == len(cfg.force_params_dict), bounds


def _nad_cfg_from(bounds: str):
    """A NADROWSKI SimConfig off one of its shipped bounds files, on the processor."""
    from core import cli, registry
    labels = config.VALID_LABELS[config.VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"),
                              str(config.bounds_folder("NADROWSKI") / bounds))
    cfg.hw = config.cpu_device()
    return cfg


def test_load_prior_refuses_model_param_order_and_box_and_returns_a_wrapper(store):
    cfg = _nad_cfg()
    ok = _prior_artifact(store, cfg, name="ok")
    lp = store.load_prior(cfg, "ok")
    assert lp.id == ok.id and lp.name == "ok" and lp.fingerprint == store.get("prior", ok.id).fingerprints["gmm"]
    assert lp.prior.distributions[0] is lp.nd_prior and lp.force_prior is not None   # master.txt has a drive
    keys = list(cfg.params_dict)
    hi = [b[1] for _, b in cfg.params_dict.values()]
    from core.SBI.reparam import nd_log_mask
    from core.SBI.prior_parts import log_params_for as _log_params_for
    # The log mask says WHICH coordinate the GMM was fit in, so a prior built when
    # REPARAM_LOG_PARAMS said something else is a distribution over different numbers entirely --
    # and unlike the box, nothing downstream would ever notice.
    flipped = [not bool(v) for v in nd_log_mask(cfg, log_params=_log_params_for(cfg)).tolist()]
    for tag, kw, why in (("model", dict(model="HOPF"), "the model"),
                         ("order", dict(keys=keys[1:] + keys[:1]), "ORDER"),
                         ("box", dict(highs=[hi[0] * 2] + hi[1:]), "the ND box"),
                         ("mask", dict(mask=flipped), "log-box")):
        _prior_artifact(store, cfg, name=tag, **kw)
        with pytest.raises(ValueError, match=why):
            store.load_prior(cfg, tag)
    other = _prior_artifact(store, cfg, name="other", seed=1)
    (ok.dir / "prior.pt").write_bytes((other.dir / "prior.pt").read_bytes())
    with pytest.raises(st.StoreError, match="not the one the manifest records"):
        store.load_prior(cfg, "ok")


def _weights_that_renormalise_inexactly(n=64):
    """Float32 mixture weights whose SAVED form is not a fixed point of torch's Categorical
    re-normalisation on this CPU. ``Categorical(probs=w)`` stores ``w / w.sum()``; the sum of an
    already-normalised float32 vector is 1 +/- 1 ulp, so re-normalising what was saved moves bits
    for some vectors and not others, depending on the values and the device's reduction order.
    Searched rather than hard-coded, so a change in torch's summation cannot silently make the tests
    below vacuous; the raise is the precondition they rely on."""
    for seed in range(500):
        q = torch.rand(n, generator=torch.Generator().manual_seed(seed))
        saved = torch.distributions.Categorical(probs=q).probs        # what _gmm_in_box holds and save_mix_dist writes
        reloaded = torch.distributions.Categorical(probs=saved).probs  # what a naive loader rebuilds
        if not torch.equal(reloaded, saved):
            return q
    raise AssertionError("no seed produced weights that re-normalise inexactly on this CPU; the round-trip "
                         "tests would be vacuous")


def test_load_mix_dist_is_the_exact_inverse_of_save_mix_dist(tmp_path):
    """A prior's fingerprint hashes its GMM's weight and mean BYTES, so a save/load round trip has to
    return exactly what was saved -- on every device. The 2026-09-11 GPU gate found a prior that
    reloaded bit-exactly on CUDA but not on the CPU, and another that reloaded on neither and was
    refused as 'inconsistent' by its own store the moment build_prior read it back."""
    from core.Helpers import file_manager
    from core.SBI.reparam import nd_log_mask
    from core.SBI.prior_parts import find_nd_gmm as _find_nd_gmm, gmm_fingerprint as _gmm_fingerprint
    from core.SBI.prior_parts import log_params_for as _log_params_for
    cfg = _nad_cfg()
    lows = [float(b[0]) for _, b in cfg.params_dict.values()]
    highs = [float(b[1]) for _, b in cfg.params_dict.values()]
    dist = _gmm_in_box(lows, highs, nd_log_mask(cfg, log_params=_log_params_for(cfg)),
                       weights=_weights_that_renormalise_inexactly())
    path = tmp_path / "prior.pt"
    file_manager.save_mix_dist(dist, str(path), model=cfg.model, param_keys=list(cfg.params_dict))
    back = file_manager.load_mix_dist(str(path), device=torch.device("cpu"))
    g0, g1 = _find_nd_gmm(dist), _find_nd_gmm(back)
    assert torch.equal(g1.mixture_distribution.probs, g0.mixture_distribution.probs), "weights changed on reload"
    assert torch.equal(g1.component_distribution.loc, g0.component_distribution.loc), "means changed on reload"
    assert _gmm_fingerprint(back) == _gmm_fingerprint(dist)
    # Still a working distribution: it samples, and an expanded copy carries the exact weights too
    # (Categorical.expand copies _param, which is why the loader restores both attributes).
    assert back.sample((3,)).shape == (3, len(lows))
    assert torch.equal(g1.mixture_distribution.expand(torch.Size([2])).probs[0], g0.mixture_distribution.probs)


def test_delete_refuses_a_prior_a_simulation_was_generated_against(store):
    from core.SBI import training_checkpoint as tc
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="p")
    fp = store.get("prior", p.id).fingerprints["gmm"]
    ident = {"format": "training-rows/2", "prior_fingerprint": fp, "n_runs": 3, "truncation": None}
    d = tc.resolve_dir(ident)
    tc.create(d, ident, schedule_t_scales=torch.ones(3), schedule_Ts=torch.ones(3), inits=torch.zeros(1, 2),
              V=None, probe=torch.zeros(7, 2, dtype=torch.float64), run_size=4, n_runs=3,
              parents={"prior": p.id}, hw=config.cpu_device())
    with pytest.raises(st.StoreError, match="simulation"):
        store.delete("prior", p.id)
    assert store.find_prior_by_fingerprint(fp).id == p.id


def test_delete_refuses_a_prior_a_simulation_was_generated_against_by_fingerprint(store):
    """The prior-fingerprint clause. The cache directory is KEYED on the prior's GMM and its rows are
    meaningless without the prior they were drawn from, so a simulation generated against
    this prior blocks the delete whether or not it names it as a PARENT -- a cache written before the
    parent was recorded, or by a script holding a stand-in prior, names none."""
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="p")
    fp = store.get("prior", p.id).fingerprints["gmm"]
    ident = {"format": "training-rows/2", "prior_fingerprint": fp, "n_runs": 3, "truncation": None}
    m = st.write_simulation_manifest(store.kind_dir("simulation") / "abcdef012345", ident, parents=None)
    assert m.parents == {} and m.fingerprints["gmm"] == fp
    assert store.dependents("prior", p.id) == [("simulation", m.id, "")]
    with pytest.raises(st.StoreError, match=m.id):
        store.delete("prior", p.id)
    other = _prior_artifact(store, cfg, name="other", seed=7)      # another GMM is not a dependency
    assert store.dependents("prior", other.id) == []
    store.delete("prior", p.id, force=True)
    with pytest.raises(st.StoreError):
        store.get("prior", p.id)


class _PriorWrap:
    """SBIPriorWrapper's shape (.gen_dist), module-level so a payload carrying it pickles."""
    def __init__(self, inner):
        self.gen_dist = inner


def test_load_posterior_refuses_each_mismatch_class(store):
    cfg = _nad_cfg(chi_mode=True)
    ok = _posterior_artifact(store, cfg, name="ok")
    lp = store.load_posterior(cfg, "ok")
    assert lp.id == ok.id and lp.posterior.truncation is None and lp.accepted == [] and lp.latent is not None
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    hi = [float(b[1]) for _, b in cfg.params_dict.values()]
    cases = {
        "model": ({("config", "model"): "HOPF"}, "trained for model"),
        "order": ({("transform", "param_keys"): keys[1:] + keys[:1]}, "ORDER"),
        "box": ({("transform", "nd_highs"): [hi[0] * 2] + hi[1:]}, "different box"),
        "mode": ({("mode",): "forced"}, "mode"),
        "layout": ({("conditioning", "chi_layout"): 1}, "layout"),
        "k_pad": ({("conditioning", "chi_k_pad"): int(cfg.chi_k_pad) + 1}, "probe-slot"),
        "elem_w": ({("conditioning", "chi_elem_w"): 5}, "channels per slot"),
        "band": ({("conditioning", "chi_freq_bounds"): [0.1, 10.0]}, "band"),
        "cycles": ({("conditioning", "chi_max_cycles"): 5.0}, "cycle"),
        "drive": ({("conditioning", "chi_f0"): float(cfg.chi_f0) * 2}, "drive amplitude"),
        "width": ({("conditioning", "forcing_dim"): 3, ("conditioning", "width"): 53}, "incompatible"),
    }
    for tag, (over, why) in cases.items():
        _posterior_artifact(store, cfg, name=tag, over=over)
        with pytest.raises(ValueError, match=why):
            store.load_posterior(cfg, tag)


def test_load_posterior_refuses_a_posterior_trained_on_rows_of_another_clock(store, monkeypatch):
    """A posterior records the clock its rows were simulated on and the step that integrated them. One whose record
    names no clock was trained on rows of an older PRISM, which held each cell at a time scale near its own rather
    than at it; one of "frame-exact/1" on rows of the plain step at every step; one of another clock on rows that
    mean something else: each is refused before the payload is read, naming the clock it holds; today's loads."""
    from core.SBI import clock
    cfg = _nad_cfg(chi_mode=True)
    assert mf.conditioning_block(cfg)["record_clock"] == clock.RECORD_CLOCK
    today = _posterior_artifact(store, cfg, name="today")
    assert store.load_posterior(cfg, "today").id == today.id
    real = mf.conditioning_block
    monkeypatch.setattr(mf, "conditioning_block",
                        lambda c: {key: value for key, value in real(c).items() if key != "record_clock"})
    _posterior_artifact(store, cfg, name="before-the-clock")
    monkeypatch.setattr(mf, "conditioning_block", real)
    _posterior_artifact(store, cfg, name="another-clock", over={("conditioning", "record_clock"): "frame-exact/0"})
    _posterior_artifact(store, cfg, name="the-plain-step", over={("conditioning", "record_clock"): "frame-exact/1"})
    real_load, unpickled = torch.load, []

    def spy_load(*a, **k):
        unpickled.append(a[0] if a else k.get("f"))
        return real_load(*a, **k)

    monkeypatch.setattr(torch, "load", spy_load)
    for name, why in (("before-the-clock", "names no clock"), ("another-clock", "'frame-exact/0'"),
                      ("the-plain-step", "'frame-exact/1'; this version simulates every row on the record clock "
                                         "'frame-exact/2'")):
        with pytest.raises(Refusal, match=why) as caught:
            store.load_posterior(cfg, name)
        assert caught.value.field == "posterior", name
        assert unpickled == [], f"the clock was compared only after the payload was unpickled: {unpickled}"


def test_load_posterior_refuses_a_chi_posterior_trained_at_another_drive(store, monkeypatch):
    """A chi posterior's manifest records the drive amplitude it was trained at, and the load compares
    it with the config's before the payload is unpickled. An active bundle does not respond linearly
    to the drive, so the |chi| a parameter set produces, and its noise, depend on it -- and the
    config-against-config.py guard cannot see a posterior trained at another drive, because it never
    reads the posterior.

    The message prints both drives exactly: the value it says to set CHI_F0 back to is one that
    loads, not a six-digit rounding the tolerance would refuse again. The tolerance is pinned from
    both sides: a drive 1e-8 away is refused, one 1e-10 away loads."""
    cfg = _nad_cfg(chi_mode=True)
    want = float(cfg.chi_f0)
    other = 0.3000001234567                 # more significant digits than a :g format keeps
    _posterior_artifact(store, cfg, name="other-drive", over={("conditioning", "chi_f0"): other})
    real_load, unpickled = torch.load, []

    def spy_load(*a, **k):
        unpickled.append(a[0] if a else k.get("f"))
        return real_load(*a, **k)

    monkeypatch.setattr(torch, "load", spy_load)
    with pytest.raises(Refusal, match="drive amplitude") as excinfo:
        store.load_posterior(cfg, "other-drive")
    assert excinfo.value.field == "posterior"
    msg = str(excinfo.value)
    assert repr(other) in msg and repr(want) in msg, msg
    assert "Retrain" in msg and "CHI_F0" in msg, msg
    typed_back = float(msg.rsplit("back to ", 1)[1].rstrip("."))
    assert typed_back == other, f"the value to set CHI_F0 back to ({typed_back!r}) is not the recorded {other!r}"
    assert unpickled == [], f"the drive was compared only after the payload was unpickled: {unpickled}"

    _posterior_artifact(store, cfg, name="just-outside", over={("conditioning", "chi_f0"): want + 1e-8})
    with pytest.raises(Refusal, match="drive amplitude"):
        store.load_posterior(cfg, "just-outside")
    assert unpickled == [], "a refused drive still unpickled the payload"

    _posterior_artifact(store, cfg, name="just-inside", over={("conditioning", "chi_f0"): want + 1e-10})
    lp = store.load_posterior(cfg, "just-inside")
    assert lp.name == "just-inside" and lp.latent is not None
    assert unpickled, "the agreeing posterior loaded without reading its payload"


def test_manifest_V_must_equal_the_rotation_in_the_pickled_prior(store):
    """The test for a rotation saved transposed, moved here: the V a manifest records is the one the
    posterior's own training prior carries. With no legacy stored rotation left, the transpose is
    REFUSED, not repaired."""
    from core.SBI import reparam
    from core.SBI.training_checkpoint import bijection_probe
    cfg = _nad_cfg(chi_mode=True)
    P = len(cfg.params_dict) + len(cfg.rescale_params)
    torch.manual_seed(3)
    Q = torch.linalg.qr(torch.randn(P, P))[0]
    assert not torch.allclose(Q, Q.T)
    T_train = reparam.build_rotated_bijection(reparam.build_inferred_bijection(cfg, log_params=[]), Q)
    V = reparam.rotation_of(T_train)                      # what build_posterior records
    base = torch.distributions.MultivariateNormal(torch.zeros(P), torch.eye(P))
    trained = _PriorWrap(reparam.RotatedLatentPrior(base, Q))   # module-level: it is pickled inside the payload

    _posterior_artifact(store, cfg, name="good", V=V, prior=trained)
    lp = store.load_posterior(cfg, "good")
    assert torch.allclose(bijection_probe(lp.posterior.T, P), bijection_probe(T_train, P))
    _posterior_artifact(store, cfg, name="transposed", V=V.T, prior=trained)
    with pytest.raises(ValueError, match="TRANSPOSE"):
        store.load_posterior(cfg, "transposed")
    _posterior_artifact(store, cfg, name="unrotated", V=None, prior=trained)
    with pytest.raises(ValueError, match="NO rotation"):
        store.load_posterior(cfg, "unrotated")
    _posterior_artifact(store, cfg, name="plain", V=V, prior=None)   # a prior without a rotation cannot arbitrate
    assert reparam.rotation_of(store.load_posterior(cfg, "plain").posterior.T) is not None


def test_a_legacy_or_schemaless_directory_is_refused_as_not_a_current_artifact(store):
    d = store.kind_dir("posterior") / "legacy__20200101T000000"
    d.mkdir(parents=True)
    torch.save(_FakeDP(), d / "posterior.pt")
    (d / "posterior.rot.pt").write_bytes(b"")
    with pytest.raises(st.StoreError, match="no complete posterior"):
        store.load_posterior(_nad_cfg(), "legacy__20200101T000000")
    assert store.list("posterior")[0].complete is False
    (d / "manifest.json").write_text(json.dumps({"schema": 0}), encoding="utf-8")
    assert "schema" in store.list("posterior")[0].reason


def test_a_torn_posterior_write_leaves_no_half_artifact(store):
    """The end-of-run write is one ``store.create`` block: a failure mid-write must leave no half
    artifact directory and must not disturb an already-complete sibling."""
    from core.Helpers import file_manager
    from tests._fixtures import _WriteFailed, _failing
    cfg = _nad_cfg(chi_mode=True)
    first = _posterior_artifact(store, cfg, name="first")
    real_save = torch.save
    torch.save = _failing(real_save)
    try:
        with pytest.raises(_WriteFailed):
            with store.create("posterior", cfg, name="second") as w:
                file_manager.atomic_torch_save({"generation": 2}, w.payload("posterior.pt"))
    finally:
        torch.save = real_save
    assert [r.name for r in store.list("posterior")] == ["first"] and not (w.dir).exists()
    assert not list(first.dir.glob("*.tmp"))


NAMES = ["k", "lam", "f_max", "tau", "tau_c", "s", "delta_E", "beta", "n", "temp", "x_scale", "t_scale", "T"]


def test_the_kept_inverse_draws_and_scores_as_torchs_own_and_survives_a_save():
    """The latent rescale prior is built on ``kept_inverse`` so that it survives being pickled inside a
    posterior. It must draw and score exactly as torch's own inverse does, from the same seed, or every
    training would draw other rows than before; and loaded back, it must still do so."""
    import io
    from core.SBI.reparam import build_rescale_bijection, kept_inverse
    cfg = _nad_cfg()
    T = build_rescale_bijection(cfg)
    lows = torch.tensor([b[0] for _, b in cfg.rescale_params.values()], dtype=cfg.hw.dtype)
    highs = torch.tensor([b[1] for _, b in cfg.rescale_params.values()], dtype=cfg.hw.dtype)
    physical = torch.distributions.Independent(torch.distributions.Uniform(lows, highs), 1)
    theirs = torch.distributions.TransformedDistribution(physical, T.inv)
    ours = torch.distributions.TransformedDistribution(physical, kept_inverse(T))
    torch.manual_seed(7)
    drawn = theirs.sample((64,))
    torch.manual_seed(7)
    assert torch.equal(ours.sample((64,)), drawn)
    assert torch.equal(ours.log_prob(drawn), theirs.log_prob(drawn))
    buffer = io.BytesIO()
    torch.save(ours, buffer)
    buffer.seek(0)
    back = torch.load(buffer, weights_only=False)
    torch.manual_seed(7)
    assert torch.equal(back.sample((64,)), drawn)
    assert torch.equal(back.log_prob(drawn), theirs.log_prob(drawn))


def test_no_literal_resource_paths_outside_config():
    """Every path under Resources/ or Artifacts/ is built from core.config. A literal anywhere else is a
    store that moves with the working directory -- what Resources/ used to do. Docstrings and
    comments are not Path() calls or `/` operands, so they do not trip this.

    It walks CODE_ROOTS rather than a hard-coded "core", so the command-line tool (core/tool/) is
    covered for free and any future top-level package is covered the moment
    test_the_source_scans_cover_every_code_directory forces it into CODE_ROOTS. It also walks
    CODE_FILES, the loose top-level *.py files (conftest.py today) that live outside every
    CODE_ROOTS directory and so would otherwise escape both this scan and that guard. The matcher
    itself is unchanged."""
    import ast
    root = Path(__file__).resolve().parents[1]
    roots = ("Resources/", "Resources\\", "Artifacts/", "Artifacts\\", "Resources", "Artifacts")

    def _lit(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(roots)

    def _offenses(py):
        hits = []
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            hit = False
            if isinstance(node, ast.Call):
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                hit = fname in ("Path", "join") and node.args and _lit(node.args[0])
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                hit = _lit(node.left) or _lit(node.right)
            if hit:
                hits.append(node.lineno)
        return hits

    missing = [name for name in CODE_FILES if not (root / name).is_file()]
    assert not missing, (
        f"CODE_FILES names a file that no longer exists: {missing}. Update tests/_fixtures.CODE_FILES.")

    offenders, scanned = [], 0
    for sub in CODE_ROOTS:
        for py in sorted((root / sub).rglob("*.py")):
            if py == root / "core" / "config.py":
                continue
            scanned += 1
            offenders += [f"{py.relative_to(root)}:{ln}" for ln in _offenses(py)]
    for name in CODE_FILES:
        py = root / name
        scanned += 1
        offenders += [f"{py.relative_to(root)}:{ln}" for ln in _offenses(py)]
    assert scanned >= 20, f"the scan walked only {scanned} files -- CODE_ROOTS is {CODE_ROOTS}"
    assert not offenders, "literal store paths outside config.py:\n" + "\n".join(offenders)
    for name in ("PRIOR_PATH", "POSTERIOR_PATH", "PLOT_PATH", "CHECKPOINT_PATH", "OBSERVATION_PATH"):
        assert not hasattr(config, name), f"config.{name} still exists"


def test_the_source_scans_cover_every_code_directory():
    """CODE_ROOTS and CODE_FILES are what the source scans walk, so a top-level package or loose *.py
    file missing from one of them is scanned by nothing. That is not hypothetical: scripts/ once
    carried thirteen files past the literal-path scan until it was folded into the command-line tool,
    and the tool could just as easily have been written as a top-level package of its own. The guard
    is the closure: any new directory or file holding Python either joins CODE_ROOTS/CODE_FILES or
    fails here.

    Every top-level directory whose name starts with a dot is left out: no import can name such a
    folder as a package, so none of the program's code can live in one. That covers .venv/ (the
    environment uv builds, which holds the libraries' Python), the gitignored planning workspace
    (which holds scratch scripts), .git/, .claude/ (Claude Code's local state, which can hold other
    checkouts), .pytest_cache/, .idea/ and .vscode/. The other directories excluded are named, each
    for its own reason: tests/ (the suites themselves, not shipped code); the gitignored archive/
    (not shipped code); and __pycache__/, Artifacts/, Resources/ (caches and data, not product
    code). sbi-logs/ is not excluded any more: nothing writes it now, and
    tests/conftest.py::_no_sbi_logs fails the session if it reappears. docs/ holds no *.py today, so
    it falls out of `with_py` on its own, and would have to be added here (or to CODE_ROOTS) the day
    it gained a Python file. Loose top-level files need no exclusion set: every *.py at the repo root
    must be in CODE_FILES."""
    root = Path(__file__).resolve().parents[1]
    skip = {"tests", "archive", "Artifacts", "Resources", "__pycache__"}
    with_py = {d.name for d in root.iterdir()
               if d.is_dir() and not d.name.startswith(".") and d.name not in skip
               and next(d.rglob("*.py"), None) is not None}
    assert with_py == set(CODE_ROOTS), (
        f"top-level directories holding Python: {sorted(with_py)}; CODE_ROOTS: {sorted(CODE_ROOTS)}. "
        f"Add the directory to tests/_fixtures.CODE_ROOTS, or exclude it here if it is not product code.")
    with_py_files = {f.name for f in root.iterdir() if f.is_file() and f.suffix == ".py"}
    assert with_py_files == set(CODE_FILES), (
        f"top-level Python files: {sorted(with_py_files)}; CODE_FILES: {sorted(CODE_FILES)}. "
        f"Add the file to tests/_fixtures.CODE_FILES, or exclude it here if it is not product code.")


def test_make_sim_config_takes_the_device_as_an_argument():
    """The command-line tool builds `hw` from --device; the GUI passes nothing and keeps
    detect_device(). A hard-coded detect_device() inside the builder made the CPU unreachable without
    mutating the config afterwards, and the device is part of the simulation identity."""
    from core import cli, registry
    from core.config import bounds_folder, VALID_LABELS, VALID_MODELS
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    bounds = str(bounds_folder("nadrowski") / "master.txt")
    hw = config.cpu_device()
    cfg = cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"), bounds, hw=hw)
    assert cfg.hw is hw and cfg.hw.device.type == "cpu"
    default = cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"), bounds)
    assert default.hw.device.type == config.detect_device().device.type


# ── what a training would do with the saved simulation sets ──────────────────────────────────────


def test_every_differing_setting_of_a_saved_set_is_listed_with_both_values(tmp_path):
    """The one-line account names a set's first difference and the near-miss question keeps only sets one setting
    away, and a person deciding to simulate from zero is owed all of it: every other set with a batch, the most
    batches first and then by name, each with whether it is complete and every setting it differs in, in key order,
    both values raw and uncut. A narrowing round's set is listed, though it is never a near miss."""
    from core.SBI import training_checkpoint as tc

    lows = [float(i) for i in range(300)]
    region = {"dims": [0], "level": 0.999, "lo": [-1.0], "hi": [1.0], "V_digest": "0" * 16}
    mine = {"model": "X", "n_runs": 10000, "nd_lows": lows, "prior_fingerprint": "aaaa", "truncation": None}
    two = {**mine, "n_runs": 5000, "prior_fingerprint": "bbbb"}
    three = {**mine, "nd_lows": lows[:-1] + [-1.0], "prior_fingerprint": "cccc", "truncation": region}
    one = {**mine, "n_runs": 400}
    rounds = {**mine, "truncation": region}
    lopsided = {**{key: value for key, value in mine.items() if key != "model"}, "added_since": 5}
    said_two = ({"field": "n_runs", "mine": 10000, "theirs": 5000},
                {"field": "prior_fingerprint", "mine": "aaaa", "theirs": "bbbb"})
    said_three = ({"field": "nd_lows", "mine": lows, "theirs": lows[:-1] + [-1.0]},
                  {"field": "prior_fingerprint", "mine": "aaaa", "theirs": "cccc"},
                  {"field": "truncation", "mine": None, "theirs": region})
    said_one = ({"field": "n_runs", "mine": 10000, "theirs": 400},)
    # the set with more batches has the later name, so a list left in the folders' order is seen
    (early, said_early), (late, said_late) = sorted(((two, said_two), (three, said_three)),
                                                    key=lambda row: tc.identity_digest(row[0]))
    write_simulation_set(tmp_path, late, 3989, complete=True)
    write_simulation_set(tmp_path, early, 120)
    write_simulation_set(tmp_path, one, 3989)
    write_simulation_set(tmp_path, lopsided, 7)
    write_simulation_set(tmp_path, rounds, 1, complete=True)

    level = sorted([(tc.identity_digest(late), True, said_late), (tc.identity_digest(one), False, said_one)],
                   key=lambda row: row[0])
    assert tc.sibling_differences(mine, tmp_path) == (
        *(tc.SiblingDifference(name, 3989, complete, said) for name, complete, said in level),
        tc.SiblingDifference(tc.identity_digest(early), 120, False, said_early),
        tc.SiblingDifference(tc.identity_digest(lopsided), 7, False,
                             ({"field": "added_since", "mine": None, "theirs": 5},
                              {"field": "model", "mine": "X", "theirs": None})),
        tc.SiblingDifference(tc.identity_digest(rounds), 1, True,
                             ({"field": "truncation", "mine": None, "theirs": region},)))
    assert tc.near_miss_siblings(mine, tmp_path) == [
        {"name": tc.identity_digest(one), "batches": 3989, "field": "n_runs", "mine": 10000, "theirs": 400}]


def test_a_set_with_no_batches_or_an_unreadable_header_is_not_listed(tmp_path):
    """Only a set that holds a batch and can say what it was made with is listed, and never the run's own. A set whose
    newest state is torn is read from the one before it, as the run would read it. A folder that holds this run's very
    identity under another name differs in nothing, and is listed so: only a hand can have moved it there."""
    from core.SBI import training_checkpoint as tc

    mine = {"model": "X", "n_runs": 10}
    good = write_simulation_set(tmp_path, {**mine, "n_runs": 20}, 4)
    write_simulation_set(tmp_path, {**mine, "n_runs": 30}, 0)
    torn = write_simulation_set(tmp_path, {**mine, "n_runs": 40}, 4)
    (torn / "header.pt").write_bytes(b"torn")
    lost = write_simulation_set(tmp_path, {**mine, "n_runs": 50}, 4)
    (lost / "state.pt").write_bytes(b"torn")
    (tmp_path / "no_header").mkdir()
    write_simulation_set(tmp_path, mine, 9)
    assert [(row.name, row.batches) for row in tc.sibling_differences(mine, tmp_path)] == [(good.name, 4)]
    assert tc.sibling_differences(mine, tmp_path / "does-not-exist") == ()

    torch.save({"batches_done": 3, "complete": True, "rng": None}, lost / "state.prev.pt")
    moved = write_simulation_set(tmp_path, {**mine, "n_runs": 60}, 2)
    torch.save({"identity": mine}, moved / "header.pt")
    assert tc.sibling_differences(mine, tmp_path) == (
        tc.SiblingDifference(good.name, 4, False, ({"field": "n_runs", "mine": 10, "theirs": 20},)),
        tc.SiblingDifference(lost.name, 3, True, ({"field": "n_runs", "mine": 10, "theirs": 50},)),
        tc.SiblingDifference(moved.name, 2, False, ()))


# ── the compositions: one flow under the GUI and the command line ────────────────────────────────


def test_the_config_snapshot_counts_nan_equal_to_nan_inside_a_tensor():
    """assert_cfg_unchanged's field comparison says NaN equals NaN, and a tensor field is where a NaN
    lives (a chi_obs_freqs slot, a truth vector). torch.equal says a tensor holding a NaN differs from
    its own clone, so an untouched config would read as changed. Shapes and dtypes must still match,
    and every other element must still be equal."""
    from tests._fixtures import _same_value
    nan = float("nan")
    t = torch.tensor([1.0, nan, 3.0])
    assert _same_value(t, t.clone()), "a tensor holding a NaN must equal its own clone"
    assert _same_value({"f": (t, nan)}, {"f": (t.clone(), nan)}), "and inside a container"
    assert not _same_value(t, torch.tensor([1.0, 2.0, 3.0])), "a NaN is not equal to a number"
    assert not _same_value(t, torch.tensor([1.0, nan, 4.0])), "the other elements still count"
    assert not _same_value(t, t.to(torch.float64)) and not _same_value(t, t[:2]), "dtype and shape"
    assert _same_value(torch.tensor([1, 2]), torch.tensor([1, 2]))
    assert not _same_value(torch.tensor([True]), torch.tensor([False]))


def test_copy_for_run_drops_the_caches_first_and_keeps_chi_obs_freqs():
    """copy_for_run is what every public entry point does to the config it is handed, so it has to
    be cheap enough to do on every call -- and a plain deepcopy is not: with
    the 2.4M-point grid and the pint registry cached on the object it costs 19 ms and a transient
    9.6 MB, and it duplicates a registry whose quantities the original's cannot be combined with.
    So the cached properties are POPPED off a shallow copy before the deep copy, and the copy
    recomputes them lazily on the thread that uses it; `_ureg` recomputes to the same process-wide
    instance. Everything a stage may write on -- the four OrderedDicts, hw, sources, labels, the
    chi_obs_freqs tensor -- is an independent equal object on the copy, and the caller's caches
    stay where they were.

    Best of five for the timing, so a busy core cannot fail it; the budget is sixty times the
    measured cost, and a deep-copied grid overshoots it two hundredfold.

    The closure pin comes first: _CACHED must name EVERY cached_property on SimConfig, so a new
    one cannot be added and silently deep-copied on every entry."""
    import time
    from collections import OrderedDict
    from functools import cached_property

    from core import sim_config
    from core.config import SimConfig

    cached = {n for n, v in vars(SimConfig).items() if isinstance(v, cached_property)}
    assert set(sim_config._CACHED) == cached, f"_CACHED {sim_config._CACHED} vs the class's {cached}"

    cfg = _nad_cfg()
    cfg.T_obs = 1.0
    _ = cfg.t, cfg.length_unit, cfg.time_unit               # materialise the grid and the registry
    cfg.chi_obs_freqs = torch.tensor([1.0, 2.0, 3.0])
    assert all(k in cfg.__dict__ for k in ("t", "_ureg", "length_unit", "time_unit"))

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        c = cfg.copy_for_run()
        times.append(time.perf_counter() - t0)
    assert min(times) < 0.005, f"copy_for_run took {min(times) * 1e3:.2f} ms: the caches were deep-copied"

    assert isinstance(c, SimConfig) and c is not cfg
    assert not any(k in c.__dict__ for k in sim_config._CACHED), "the copy starts with no caches"
    assert all(k in cfg.__dict__ for k in ("t", "_ureg", "length_unit", "time_unit")), \
        "the caller keeps its caches: only the shallow copy was stripped"
    for name in ("inits_dict", "params_dict", "rescale_params", "force_params_dict"):
        a, b = getattr(cfg, name), getattr(c, name)
        assert isinstance(b, OrderedDict) and a == b and a is not b, name
    assert c.hw == cfg.hw and c.hw is not cfg.hw
    assert c.sources == cfg.sources and c.sources is not cfg.sources
    assert c.labels == cfg.labels and c.labels is not cfg.labels
    assert torch.equal(c.chi_obs_freqs, cfg.chi_obs_freqs) and c.chi_obs_freqs is not cfg.chi_obs_freqs
    assert c.T_obs == 1.0 and c.units_dict == cfg.units_dict and c.chi_mode == cfg.chi_mode
    assert torch.equal(c.t, cfg.t), "the grid recomputes equal on the copy"
    assert c._ureg is cfg._ureg, "the registry recomputes to the process-wide instance"
    assert c.length_unit == cfg.length_unit == "nm"

    # a write on the copy -- what a stage does -- never reaches the caller
    first = next(iter(c.params_dict))
    c.T_obs = 2.0
    c.sources["cell"] = "somewhere"
    c.params_dict[first] = (1.0, c.params_dict[first][1])
    assert cfg.T_obs == 1.0 and "cell" not in cfg.sources
    assert cfg.params_dict[first][0] is None and not cfg.has_ground_truth


# ── no public entry writes on the configuration it is handed ─────────────────────────────────────
from types import SimpleNamespace


class _Injected(RuntimeError):
    """Raised by a seam AFTER a write on the stage's config: a stage failing mid-run."""


class _BodyDone(Exception):
    """Raised inside a stage's write block; _EntryWriter absorbs it, so the block ends at its first
    write and the stage returns its load_*() result as a completed run does."""


def _leak(c):
    """A stage's own writes -- the observation length, the resolved sample count, the probe frequencies
    and the cell's path -- done to whichever config the seam is handed. Done to the CALLER's object,
    any one of them is the defect the private copy exists to prevent: the next run on that session
    inherits it."""
    c.T_obs = 4242.0
    c.n_obs = 4242
    c.chi_obs_freqs = torch.tensor([4.0, 2.0])
    c.sources["cell"] = "written by the stage"


def _raise_injected(*a, **k):
    raise _Injected("the stage failed after writing on its config")


class _EntryWriter:
    """What _EntryStore.create hands back. Entering is free; the FIRST touch of the writer's surface
    (fig_sink, payload, parents, config, fingerprints, body) raises _BodyDone, and __exit__ absorbs
    _BodyDone and nothing else. So a stage's write block ends at its first write -- or at the seam a
    leg installs before it -- and the stage returns store.load_*(w.id): a success from the caller's
    side, with no solver, flow or figure run."""

    def __init__(self):
        object.__setattr__(self, "id", "20260916T000000")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, _BodyDone)

    def __getattr__(self, name):
        raise _BodyDone(name)

    def __setattr__(self, name, value):
        raise _BodyDone(name)


class _EntryStore:
    """The store surface the entries touch, over nothing. Every method a stage hands its
    WORKING config to (create, load_prior, load_posterior) writes on it first (_leak) and then, for
    the "boom" case, raises _Injected. A name of "taken" is refused as the real store refuses one."""

    def __init__(self, case):
        self.case = case

    def assert_name_free(self, kind, name):
        if name == "taken":                      # as the real store refuses one: field "name"
            raise st.StoreError(f"A {kind} named 'taken' already exists.", field="name")

    def _handed(self, cfg):
        _leak(cfg)
        if self.case == "boom":
            _raise_injected()

    def create(self, kind, cfg, *, name="", note="", if_name_taken="refuse"):
        self._handed(cfg)
        return _EntryWriter()

    def load_prior(self, cfg, ref):
        self._handed(cfg)
        return SimpleNamespace(nd_prior=None, id=ref, name="")

    def load_posterior(self, cfg, ref, accept=None):
        self._handed(cfg)
        return SimpleNamespace(posterior=SimpleNamespace(truncation=None), id=ref, name="")

    def load_calibration(self, ref):
        return "LOADED"

    def load_inference(self, ref):
        return "LOADED"

    def load_diagnostic(self, ref):
        return "LOADED"

    def get(self, kind, ref):                    # channel_ablation reads the cache's manifest body
        return SimpleNamespace(body={"batches_done": 1, "identity": {"run_size": 4}})

    def path(self, kind, ref):
        return Path("unused")


def _prior_stub():
    """The LoadedPrior shape with no GMM: fails open through every fingerprint check."""
    return SimpleNamespace(prior=None, force_prior=None, id="prior", name="", fingerprint=None)


# One leg per public entry: leg(case, monkeypatch, tmp_path) -> (the object the pin watches, the call).
# "success" returns; "refusal" raises a Refusal before any spend, with the field _REFUSAL_FIELDS names;
# "boom" raises _Injected after a write on the stage's working config.
def _leg_build_set_prior(case, monkeypatch, tmp_path):
    """The prior of a model of one's own screened on its own kernel. The typed 3D model is registered from its file into
    copies of the registry's tables, which the test puts back as it ends, and configured over its own master box; the
    sweep stands in, so "success" runs to the record's write, which _EntryStore ends at its first touch, and to the
    load. Its refusal is a sweep of no rounds, refused before anything is drawn."""
    from core import cli, registry
    from core.SBI import set_prior
    monkeypatch.setattr(registry, "_SPECS", dict(registry._SPECS))
    monkeypatch.setattr(config, "VALID_MODELS", list(config.VALID_MODELS))
    monkeypatch.setattr(config, "VALID_LABELS", list(config.VALID_LABELS))
    registry.load_user_models()
    typed = "HAIRBUNDLEGATINGSPRING3D"
    cfg = cli.make_sim_config(typed, list(registry.get(typed).labels), registry.state_dep_drift(typed),
                              str(config.bounds_folder(typed) / "master.txt"), hw=config.cpu_device())
    monkeypatch.setattr(set_prior.UserPrior, "construct_prior", lambda self, *a, **k: None)
    rounds = 0 if case == "refusal" else 1
    return cfg, lambda: set_prior.build_set_prior(cfg, num_iterations=rounds, fig_sink=_close, store=_EntryStore(case))


def _leg_train_sets(case, monkeypatch, tmp_path):
    """The set trainer's leg. It hands its working config to its checks before anything else, so the seam is
    there: the checks, standing in, write on the config they are handed and, for "boom", raise after that write;
    for "success" the kept training's session, the training and the posterior's record stand in too, with the
    card's presence and its generators, and the stage returns the record. Its own pre-spend refusal is a device
    that is not a card, refused before anything is read."""
    import contextlib
    from core.SBI import set_training

    cfg = _nad_cfg()

    def _checks(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return (1024,), 1.0, 1.0, 1

    class _Session:
        resumed, log_before, id, identity = False, "", "fit", {}

        def __init__(self, *a, **k):
            pass

        def finished(self):
            pass

        def done(self, name):
            pass

        def stopped(self, error):
            pass

        def kept_note(self):
            return None

    class _Training:
        stop, passes, best, settings, encoder, estimator, kernels = "stub", 0, 0.0, {}, None, None, None
        draws = SimpleNamespace(theta_mean=None, theta_std=None)

        def __init__(self, **k):
            pass

        def prepare(self, *a):
            pass

        def run(self, session):
            pass

        def finish(self):
            return None

        def elapsed(self):
            return 0.0

        def training_block(self, *a):
            return {}

        def release(self):
            pass

    monkeypatch.setattr(set_training, "_refuse_what_cannot_train", _checks)
    monkeypatch.setattr(set_training, "fit_identity", lambda *a, **k: {"settings": {}})
    monkeypatch.setattr(set_training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_training.rng, "seeded", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(set_training.set_fit_state, "SetFitSession", _Session)
    monkeypatch.setattr(set_training, "_Training", _Training)
    monkeypatch.setattr(set_training.set_records, "write_set_posterior",
                        lambda *a, **k: SimpleNamespace(name="", id="posterior"))
    device = "cpu" if case == "refusal" else "cuda"
    return cfg, lambda: set_training.train_sets(cfg, _prior_stub(), SimpleNamespace(name="family"), seed=1,
                                                device=device, store=_EntryStore(case))


def _leg_time_sets(case, monkeypatch, tmp_path):
    """The timing of a short set training's leg. It hands its working config to the trainer's checks before anything
    else, so the seam is there: the checks, standing in, write on the config they are handed and, for "boom", raise
    after that write; for "success" the timed training stands in too, with the card's presence and its generators, and
    the stage returns the record. Its own pre-spend refusal is a device that is not a card, refused before anything is
    read."""
    import contextlib
    from core import experiments
    from core.SBI import set_training

    cfg = _nad_cfg()

    def _checks(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return (1024,), 1.0, 1.0, 1

    class _Timed:
        def __init__(self, **k):
            pass

        def timed(self, settings):
            return {"seconds": {"preparation": 2.0, "scaling": 1.0, "pass": 1.0, "validation": 0.5},
                    "frames": {"batch": 1024, "call": 4096},
                    "pass": {"rows": 64, "calls": 1, "batches": 1, "rows_left_out": 0, "recordings_left_out": 0,
                             "time_scales_redrawn": 0},
                    "validation": {"rows": 32, "rows_left_out": 0, "recordings_left_out": 0, "time_scales_redrawn": 0},
                    "losses": {"training": 1.0, "validation": 1.0}}

        def release(self):
            pass

    monkeypatch.setattr(set_training, "_refuse_what_cannot_train", _checks)
    monkeypatch.setattr(set_training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_training.rng, "seeded", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(set_training, "_TimedTraining", _Timed)
    monkeypatch.setattr(experiments, "experiment_text", lambda experiment: "{}")
    device = "cpu" if case == "refusal" else "cuda"
    return cfg, lambda: set_training.time_sets(cfg, _prior_stub(), SimpleNamespace(name="family"), seed=1,
                                               device=device, store=_EntryStore(case))


def _leg_infer_sets(case, monkeypatch, tmp_path):
    """The inference from sets of recordings' leg. It hands its working config to its checks of the recordings before
    anything else, so the seam is there: the checks, standing in, write on the config they are handed and, for
    "boom", raise after that write; for "success" the reduction, the reading and the draws stand in too, and the
    records are written to the store's stand-in. Its own pre-spend refusal is a number of samples below 1."""
    from core.SBI import set_inference

    cfg = _nad_cfg()

    def _checks(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return []

    monkeypatch.setattr(set_inference, "checked", _checks)
    monkeypatch.setattr(set_inference, "observed_batch", lambda *a, **k: (None, None))
    monkeypatch.setattr(set_inference, "read", lambda *a, **k: (torch.zeros((1, 8)), []))
    monkeypatch.setattr(set_inference, "draws", lambda c, posterior, representation, n: torch.zeros(
        (n, len(c.params_dict) + len(c.rescale_params))))
    posterior = SimpleNamespace(id="posterior", name="", encoder=SimpleNamespace(width=8), spread=None)
    channel = SimpleNamespace(name="x", expr="x", scale="x_scale", offset=0.0, noise=0.0)
    experiment = SimpleNamespace(name="family", frame_interval=0.001, channels=(channel,))
    n_samples = 0 if case == "refusal" else 4
    return cfg, lambda: set_inference.infer_sets(cfg, posterior, experiment, [], n_samples=n_samples,
                                                 store=_EntryStore(case))


def _leg_infer_cell_sets(case, monkeypatch, tmp_path):
    """The inference from a cell simulated at a design's leg. It hands its working config to today's reading of a cell
    before anything else, so the seam is there: the reading, standing in, writes on the config it is handed and, for
    "boom", raises after that write, and otherwise puts each value of the box at its middle into it, as a cell is; for "success" the design's check, the guard, the
    card's presence, the simulation and its recordings, the reduction, the reading and the draws stand in too, and the
    records are written to the store's stand-in. Its own pre-spend refusal is a number of samples below 1."""
    from core import cli, experiments
    from core.SBI import set_calibration, set_inference

    cfg = _nad_cfg()
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    cell = tmp_path / "cell.txt"
    cell.write_bytes(b"a cell's file, read by the stand-in alone")

    def _read_cell(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        def middle(table):
            return {name: 0.5 * (float(row[1][0]) + float(row[1][1])) for name, row in table.items()}
        return c.inject_ground_truth({}, middle(c.params_dict), middle(c.rescale_params),
                                     {name: 0.0 for name in c.force_params_dict})

    monkeypatch.setattr(cli, "load_and_validate_gt", _read_cell)
    monkeypatch.setattr(set_calibration, "design_of", lambda *a, **k: "DESIGNS")
    monkeypatch.setattr(set_calibration, "truth_rows", lambda *a, **k: None)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_calibration, "simulated_truth", lambda *a, **k: SimpleNamespace(batch=None))
    monkeypatch.setattr(set_calibration, "channel_recordings",
                        lambda batch: [(torch.zeros(16, dtype=torch.float64), True)])
    monkeypatch.setattr(set_inference, "observed_batch", lambda *a, **k: (None, None))
    monkeypatch.setattr(set_inference, "read", lambda *a, **k: (torch.zeros((1, 8)), []))
    monkeypatch.setattr(set_inference, "draws", lambda c, posterior, representation, count: torch.zeros((count, n)))
    posterior = SimpleNamespace(id="posterior", name="", encoder=SimpleNamespace(width=8), spread=None)
    design = experiments.default_experiment(cfg.model, "x")
    n_samples = 0 if case == "refusal" else 4
    return cfg, lambda: set_inference.infer_cell_sets(cfg, posterior, design, str(cell), seed=1, n_samples=n_samples,
                                                      store=_EntryStore(case))


def _leg_calibrate_sets(case, monkeypatch, tmp_path):
    """The calibration of a set posterior at a design's leg. It hands its working config to its check of the design
    before anything else, so the seam is there: the check, standing in, writes on the config it is handed and, for
    "boom", raises after that write; for "success" the card's presence, the prior's loading, the simulated
    observations, their reading and the draws stand in too, and the record is written to the store's stand-in. Its
    own pre-spend refusal is a number of observations below 1."""
    from core import experiments
    from core.SBI import set_calibration

    cfg = _nad_cfg()
    n = len(cfg.params_dict) + len(cfg.rescale_params)

    def _design(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return "DESIGNS"

    simulated = SimpleNamespace(rows=SimpleNamespace(theta=torch.zeros((2, n)), count=2),
                                readable=torch.ones(2, dtype=torch.bool), redrawn=0)
    monkeypatch.setattr(set_calibration, "design_of", _design)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_calibration.set_records, "load_training_prior",
                        lambda store, c, ref: SimpleNamespace(id=ref))
    monkeypatch.setattr(set_calibration, "simulated_observations", lambda *a, **k: simulated)
    monkeypatch.setattr(set_calibration, "read_observations", lambda *a, **k: (torch.zeros((2, 8)), []))
    monkeypatch.setattr(set_calibration, "ranked", lambda *a, **k: (torch.zeros((2, n), dtype=torch.int64),
                                                                    torch.ones((2, n), dtype=torch.float64),
                                                                    torch.full((2,), 4, dtype=torch.int64)))
    posterior = SimpleNamespace(id="posterior", name="", spread=None, estimator=None,
                                manifest=SimpleNamespace(parents={"prior": "prior"},
                                                         body={"training": {"batch_frames": 1, "call_frames": 1}}))
    observations = 0 if case == "refusal" else 2
    design = experiments.default_experiment(cfg.model, "x")
    return cfg, lambda: set_calibration.calibrate_sets(cfg, posterior, design, observations=observations, n_samples=4,
                                                       seed=1, store=_EntryStore(case))


def _leg_predictive_check_sets(case, monkeypatch, tmp_path):
    """The readable predictive check of a set posterior's leg. It hands its working config to its check of the design
    before anything else, so the seam is there, as the calibration's is; for "success" the card's presence, the prior's
    loading, the simulated observations, their reading, their readable statistics and the draws stand in too, and the
    record is written to the store's stand-in. Its own pre-spend refusal is a number of observations below 1."""
    from core import experiments
    from core.SBI import set_calibration, set_predictive

    cfg = _nad_cfg()

    def _design(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return SimpleNamespace(frames=torch.tensor([[64]]))

    def _statistics(rows):
        return [{kind: torch.zeros((rows, width)) for kind, width in set_predictive.widths(64).items()}]

    class _Draws:
        def __init__(self, c, posterior, prior, designs, *, count, seed, device):
            self.count, self.spent = count, {"flow": 0.0, "simulation": 0.0, "statistics": 0.0}

        def statistics(self, representation):
            return set_predictive.Drawn(statistics=_statistics(self.count), draws=self.count, redrawn=0, past=0)

        def close(self):
            pass

    simulated = SimpleNamespace(readable=torch.ones(2, dtype=torch.bool), redrawn=0, batch=None)
    monkeypatch.setattr(set_calibration, "design_of", _design)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive.set_records, "load_training_prior", lambda store, c, ref: SimpleNamespace(id=ref))
    monkeypatch.setattr(set_predictive.hybrid, "device_of", lambda encoder: torch.device("cpu"))
    monkeypatch.setattr(set_calibration, "simulated_observations", lambda *a, **k: simulated)
    monkeypatch.setattr(set_calibration, "read_observations", lambda *a, **k: (torch.zeros((2, 8)), []))
    monkeypatch.setattr(set_predictive, "batch_readable", lambda batch, interval, *, slots, device: _statistics(2))
    monkeypatch.setattr(set_predictive, "Draws", _Draws)
    posterior = SimpleNamespace(id="posterior", name="", encoder=None,
                                manifest=SimpleNamespace(parents={"prior": "prior"},
                                                         body={"training": {"batch_frames": 1, "call_frames": 1}}))
    observations = 0 if case == "refusal" else 2
    design = experiments.default_experiment(cfg.model, "x")
    return cfg, lambda: set_predictive.predictive_check_sets(cfg, posterior, design=design, observations=observations,
                                                             references=False, seed=1, store=_EntryStore(case))


def _leg_pass_rule_sets(case, monkeypatch, tmp_path):
    """The pass rule of a set posterior's leg. It hands its working config to its check of each design before either
    check runs, so the seam is there, as the calibration's is; for "success" the design's file, its digest, the card's
    presence, the prior's loading and the two checks stand in too, each check giving back a record of the shape it
    writes, and the rule's record is written to the store's stand-in. Its own pre-spend refusal is a number of
    observations below 1."""
    from core import experiments
    from core.SBI import set_calibration, set_pass_rule, set_predictive

    cfg = _nad_cfg()

    def _design(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return "DESIGNS"

    calibration = SimpleNamespace(id="calibration", results={
        "passes": True, "parameters": [{"name": "k", "coverage": [{"level": 0.95, "coverage": 1.0, "line": 0.9}]}],
        "floor": {"parameters": ["k"], "spread": 0.5, "temperature": None}})
    predictive = SimpleNamespace(id="predictive", results={"passes": True, "flagged": 0, "observations": {"read": 2}})
    monkeypatch.setattr(set_pass_rule.experiments, "read_experiment",
                        lambda path: experiments.default_experiment(cfg.model, "x"))
    monkeypatch.setattr(set_calibration, "design_of", _design)
    monkeypatch.setattr(set_calibration, "design_digest", lambda experiment: "digest")
    monkeypatch.setattr(set_pass_rule.set_records, "load_training_prior", lambda store, c, ref: SimpleNamespace(id=ref))
    monkeypatch.setattr(set_pass_rule.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_calibration, "calibrate_sets", lambda *a, **k: calibration)
    monkeypatch.setattr(set_predictive, "predictive_check_sets", lambda *a, **k: predictive)
    posterior = SimpleNamespace(id="posterior", name="", manifest=SimpleNamespace(parents={"prior": "prior"}))
    observations = 0 if case == "refusal" else 2
    return cfg, lambda: set_pass_rule.pass_rule_sets(cfg, posterior, design="bench", observations=observations,
                                                     n_samples=4, predictive_observations=2, seed=1,
                                                     store=_EntryStore(case))


def _leg_step_check_sets(case, monkeypatch, tmp_path):
    """The step check of a set posterior's leg. It hands its working config to its check of the design before anything
    else, so the seam is there, as the calibration's is; for "success" the card's presence, the prior's loading, the
    observations drawn, simulated at both steps and read, and the flow's loss stand in too, two of the four observations
    readable so that no classifier is trained, and the record is written to the store's stand-in. Its own pre-spend
    refusal is a number of observations below 4."""
    from core import experiments
    from core.SBI import set_calibration, set_checks

    cfg = _nad_cfg()
    n = len(cfg.params_dict) + len(cfg.rescale_params)

    def _design(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return "DESIGNS"

    simulated = SimpleNamespace(rows=SimpleNamespace(theta=torch.zeros((4, n)), count=4),
                                readable=torch.tensor([True, True, False, False]),
                                batch=SimpleNamespace(groups=()), redrawn=0)
    monkeypatch.setattr(set_calibration, "design_of", _design)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_checks.set_records, "load_training_prior", lambda store, c, ref: SimpleNamespace(id=ref))
    monkeypatch.setattr(set_calibration, "drawn_observations",
                        lambda *a, **k: SimpleNamespace(redrawn=0, past_at_the_step=0))
    monkeypatch.setattr(set_calibration, "simulated_at", lambda *a, **k: simulated)
    monkeypatch.setattr(set_calibration, "read_observations", lambda *a, **k: (torch.zeros((4, 8)), []))
    posterior = SimpleNamespace(id="posterior", name="",
                                estimator=SimpleNamespace(loss=lambda theta, given: torch.zeros(theta.shape[0])),
                                manifest=SimpleNamespace(parents={"prior": "prior"},
                                                         body={"training": {"batch_frames": 1, "call_frames": 1}}))
    observations = 3 if case == "refusal" else 4
    design = experiments.default_experiment(cfg.model, "x")
    return cfg, lambda: set_checks.step_check_sets(cfg, posterior, design, observations=observations, seed=1,
                                                   store=_EntryStore(case))


def _leg_input_use_sets(case, monkeypatch, tmp_path):
    """The use of each part of the input's leg. It hands its working config to the loading of the prior the posterior
    was trained from before anything else, so the seam is there: the loading, standing in, writes on the config it is
    handed and, for "boom", raises after that write; for "success" the card's presence and its generators, the rows'
    draws, the simulation call and its batches, of which there are none, stand in too, and the record is written to the
    store's stand-in. Its own pre-spend refusal is a number of rows below 2."""
    import contextlib
    from core.SBI import set_calibration, set_checks, set_training

    cfg = _nad_cfg()

    def _prior(store, c, ref):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return SimpleNamespace(id=ref)

    class _Simulator:
        statistics = SimpleNamespace(drop=lambda: None)

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(set_checks.set_records, "load_training_prior", _prior)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_checks.rng, "seeded", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(set_calibration, "row_draws", lambda *a, **k: None)
    monkeypatch.setattr(set_training.Validation, "drawn", lambda *a, **k: SimpleNamespace(redrawn=0))
    monkeypatch.setattr(set_checks, "SetSimulator", _Simulator)
    monkeypatch.setattr(set_checks, "_batches", lambda simulator, validation: iter(()))
    monkeypatch.setattr(set_checks.hybrid, "device_of", lambda module: torch.device("cpu"))
    posterior = SimpleNamespace(id="posterior", name="", encoder=SimpleNamespace(parts={"response": ()}),
                                estimator=None, experiment=None, sets=(), family=None,
                                manifest=SimpleNamespace(parents={"prior": "prior"},
                                                         body={"training": {"batch_frames": 1, "call_frames": 1}}))
    rows = 1 if case == "refusal" else 2
    return cfg, lambda: set_checks.input_use_sets(cfg, posterior, rows=rows, seed=1, store=_EntryStore(case))


def _leg_round_sets(case, monkeypatch, tmp_path):
    """The narrowing round's leg. It hands its working config to the drawing of its region before anything is spent,
    so the seam is there: the drawing, standing in, writes on the config it is handed and, for "boom", raises after
    that write; for "success" the region's designs and the set trainer's training of the posterior stand in too, and
    the stage returns the record. Its own pre-spend refusal is a level that is not between 0 and 1."""
    from core.SBI import set_rounds, set_training

    cfg = _nad_cfg()

    def _region(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return SimpleNamespace(drawn=1, left_out=0)

    monkeypatch.setattr(set_rounds, "region_of", _region)
    monkeypatch.setattr(set_rounds, "designs_at", lambda *a, **k: None)
    monkeypatch.setattr(set_training, "trained_posterior", lambda *a, **k: SimpleNamespace(name="", id="posterior"))
    parent = SimpleNamespace(id="parent", name="", region=None, accepted=[], sets=(), experiment=None,
                             encoder=SimpleNamespace(learned=False),
                             manifest=SimpleNamespace(config={"model": cfg.model}, parents={"prior": "prior"}))
    observation = SimpleNamespace(id="observation", name="", digest="0" * 16, recordings=(),
                                  manifest=SimpleNamespace(config={"model": cfg.model},
                                                           body={"source": {"kind": "experimental"}}))
    level = 1.5 if case == "refusal" else 0.999
    return cfg, lambda: set_rounds.round_sets(cfg, parent, _prior_stub(), observation, hpd_level=level, seed=1,
                                              store=_EntryStore(case))


def _leg_average_sets(case, monkeypatch, tmp_path):
    """The average of set posteriors' leg. It reads its members' records, then hands its working config to the loading
    of its members before anything else, so the seam is there: the loading, standing in, writes on the config it is
    handed and, for "boom", raises after that write; for "success" the members' records stand in for the store's, and
    the record is written to the store's stand-in. Its own pre-spend refusal is one member, under the posterior."""
    from core.SBI import set_average, set_records

    cfg = _nad_cfg()
    n = len(cfg.params_dict) + len(cfg.rescale_params)

    def _loaded(store, c, ref, **_kwargs):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return SimpleNamespace(id=ref, name="", theta_mean=torch.zeros(n, dtype=torch.float64),
                               theta_std=torch.ones(n, dtype=torch.float64))

    class _Members(_EntryStore):
        def get(self, kind, ref):
            return SimpleNamespace(id=ref, name=ref, parents={"prior": "prior"}, fingerprints={},
                                   payloads={"set_posterior.pt": "0" * 64},
                                   body={"mode": "sets", "conditioning": {}, "transform": {}, "amortized": True,
                                         "truncation": None, "training": {"batch_frames": 2, "call_frames": 4}})

    monkeypatch.setattr(set_records, "load_set_posterior", _loaded)
    members = ["a"] if case == "refusal" else ["a", "b"]
    return cfg, lambda: set_average.average_sets(cfg, members, store=_Members(case))


def _leg_train_averaged_sets(case, monkeypatch, tmp_path):
    """The averaged set training's leg. One training is the set trainer's own, to which it hands its working config
    before anything else, so the seam is there: the trainer, standing in, writes on the config it is handed and, for
    "boom", raises after that write, and for "success" returns the record. Its own pre-spend refusal is a count of
    trainings of none, under the count, before anything is read."""
    from core.SBI import set_average, set_training

    cfg = _nad_cfg()

    def _trained(c, *a, **k):
        _leak(c)
        if case == "boom":
            _raise_injected()
        return SimpleNamespace(name="", id="posterior")

    monkeypatch.setattr(set_training, "train_sets", _trained)
    trainings = 0 if case == "refusal" else 1
    return cfg, lambda: set_average.train_averaged_sets(cfg, _prior_stub(), SimpleNamespace(name="family"),
                                                        trainings=trainings, seed=1, store=_EntryStore(case))


_UNTOUCHED_LEGS = {
    "build_set_prior": _leg_build_set_prior,
    "train_sets": _leg_train_sets,
    "time_sets": _leg_time_sets,
    "infer_sets": _leg_infer_sets,
    "infer_cell_sets": _leg_infer_cell_sets,
    "calibrate_sets": _leg_calibrate_sets,
    "predictive_check_sets": _leg_predictive_check_sets,
    "pass_rule_sets": _leg_pass_rule_sets,
    "step_check_sets": _leg_step_check_sets,
    "input_use_sets": _leg_input_use_sets,
    "round_sets": _leg_round_sets,
    "average_sets": _leg_average_sets,
    "train_averaged_sets": _leg_train_averaged_sets,
}

# The field each "refusal" leg's refusal carries, for EVERY entry. The leg used to accept any
# ValueError, so a leg's refusal could silently regress to a different one -- or to a bug that happens
# to raise ValueError -- and the pin would not notice. Each leg refuses ON PURPOSE, through the rule
# its own knob or input names: build_prior's and build_posterior's legs take their build branch
# deliberately, with a zero sweep-round count that the knob rules refuse before any prior is touched.
_REFUSAL_FIELDS = {
    "build_set_prior": "num_iterations",             # a sweep of no rounds, refused before anything is drawn
    "train_sets": "device",                          # a device that is not a card, refused before anything
    "time_sets": "device",                           # as the trainer's
    "infer_sets": "n_samples",
    "infer_cell_sets": "n_samples",
    "calibrate_sets": "observations",
    "predictive_check_sets": "observations",
    "pass_rule_sets": "observations",
    "step_check_sets": "observations",
    "input_use_sets": "rows",
    "round_sets": "hpd_level",                       # a level that is not between 0 and 1
    "average_sets": "posterior",                     # one member, where an average reads two or more
    "train_averaged_sets": "trainings",              # a count of trainings of none, refused before anything
}


def test_the_public_entries_carry_public_entry_and_nothing_else_does():
    """Every public stage works on a private copy of its config, and that copy is kept by ONE
    decorator on exactly the functions named below: the set trainer and the timing of a short set training,
    core/SBI/set_training.py, the inference from sets of recordings and from a cell simulated at a design,
    core/SBI/set_inference.py, the calibration of a set posterior at a design,
    core/SBI/set_calibration.py, the readable predictive check of a set posterior,
    core/SBI/set_predictive.py, the pass rule of a set posterior, core/SBI/set_pass_rule.py, the step check and
    the use of each part of the input of a set posterior, core/SBI/set_checks.py, the narrowing round of a set
    posterior, core/SBI/set_rounds.py, the average of set posteriors and the averaged training,
    core/SBI/set_average.py, and the prior of a model of one's own screened on its own kernel,
    core/SBI/set_prior.py. Read off the source
    (every `@public_entry` in CODE_ROOTS and CODE_FILES), not off `__wrapped__`, which any
    functools.wraps decorator sets: a public stage added without it hands its body the caller's config,
    and a helper given it copies again inside a stage that already holds a copy. The parametrised pin below runs one leg per
    name in this set, so the two cannot drift apart."""
    import ast
    repo = Path(__file__).resolve().parents[1]
    found = set()
    paths = [p for root in CODE_ROOTS for p in (repo / root).rglob("*.py")] + [repo / f for f in CODE_FILES]
    for path in sorted(paths):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                    ast.unparse(d) == "public_entry" for d in node.decorator_list):
                found.add((path.relative_to(repo).as_posix(), node.name))
    # The set trainer trains a posterior from sets of recordings drawn from an experiment's family, and the timing of a
    # short set training times its preparation, one pass and its validation, and estimates the training's length.
    want = {("core/SBI/set_training.py", n) for n in ("train_sets", "time_sets")}
    # The inference from sets of recordings reads bench recordings with a set posterior, or a cell's values simulated at
    # a design and read as recordings are.
    want |= {("core/SBI/set_inference.py", n) for n in ("infer_sets", "infer_cell_sets")}
    # The calibration of a set posterior simulates observations at a design and judges the posterior's coverage there.
    want |= {("core/SBI/set_calibration.py", "calibrate_sets")}
    # The readable predictive check judges a set posterior's draws against observations by statistics a person reads.
    want |= {("core/SBI/set_predictive.py", "predictive_check_sets")}
    # The pass rule judges a set posterior by a calibration and a predictive check at each of its designs, each written
    # as its own record, and the floor at the spontaneous pair.
    want |= {("core/SBI/set_pass_rule.py", "pass_rule_sets")}
    # The step check compares a set posterior's readings at the step and at half of it, and the input use how far its
    # loss rises when each part of its input is replaced by its mean.
    want |= {("core/SBI/set_checks.py", n) for n in ("step_check_sets", "input_use_sets")}
    # The narrowing round trains a set posterior on rows drawn inside a region of its parent at one observation.
    want |= {("core/SBI/set_rounds.py", "round_sets")}
    # The average of set posteriors writes several trainings of one design as one posterior drawing from each in turn,
    # and the averaged training trains them in turn, each from its own seed, then writes their average.
    want |= {("core/SBI/set_average.py", n) for n in ("average_sets", "train_averaged_sets")}
    # The prior of a model of one's own sweeps its own bounds box, each candidate screened on the model's own kernel.
    want |= {("core/SBI/set_prior.py", "build_set_prior")}
    assert found == want, f"missing {sorted(want - found)}; unexpected {sorted(found - want)}"
    assert set(_UNTOUCHED_LEGS) == {name for _, name in want}, sorted(set(_UNTOUCHED_LEGS) ^ {n for _, n in want})


@pytest.mark.parametrize("case", ("success", "refusal", "boom"))
@pytest.mark.parametrize("entry", sorted(_UNTOUCHED_LEGS))
def test_every_public_entry_leaves_the_callers_config_untouched(entry, case, monkeypatch, tmp_path):
    """No public stage writes on the config it is handed, however the call ends. The window builds ONE config at
    Build/Load prior and used to let every later run write onto it: a bench inference with three probes made the next
    simulated inference simulate three, and a refused inference left a cell's truth that the next training anchored
    its rotation on.

    Three endings per entry, because the decorator's copy has to hold on each: "success" returns; "refusal" is the
    entry's own pre-spend refusal, a Refusal carrying the field _REFUSAL_FIELDS names; "boom" raises _Injected AFTER a
    write on the stage's working config, _leak's at the first place the stage hands its config on (the store, a
    composed stage's stub). Every leg is stubbed below its first write."""
    watched, call = _UNTOUCHED_LEGS[entry](case, monkeypatch, tmp_path)
    snap = snapshot_cfg(watched)
    if case == "success":
        assert call() is not None
    elif case == "refusal":
        # A Refusal carrying the field the leg's own rule names -- not just some ValueError or other
        with pytest.raises(Refusal) as e:
            call()
        assert e.value.field == _REFUSAL_FIELDS[entry], (entry, e.value.field, str(e.value))
    else:
        with pytest.raises(_Injected):
            call()
    assert_cfg_unchanged(watched, snap)


def test_a_bad_or_taken_name_is_refused_with_the_name_field(store):
    """``assert_name_free`` raises ``Refusal(field="name")`` -- still a StoreError,
    so every ``except StoreError`` in the tree holds, but now carrying the key both front ends map
    to their own control: the Save box (core/gui/fields.py) and --name (core/tool/fields.py). The
    message itself names NO control; the tables do, so a renamed box cannot go stale here.
    ``rename`` shares the rule, so its two refusals carry the same field.
    """
    from core.artifacts import store as st
    from core.refusals import Refusal
    cfg = _nad_cfg()
    _prior_artifact(store, cfg, name="taken")
    for bad, why in (("taken", "already exists"), ("no spaces", "bad artifact name"),
                     ("20260910T120000", "shaped like an artifact id")):
        with pytest.raises(st.StoreError, match=why) as e:
            store.assert_name_free("prior", bad)
        assert isinstance(e.value, Refusal) and e.value.field == "name", (bad, e.value.field)
        for control in ("Save box", "--name", "GUI", "command line"):
            assert control not in str(e.value), (bad, control)
    with pytest.raises(st.StoreError, match="already exists") as e:
        store.create("prior", cfg, name="taken")
    assert e.value.field == "name", "create checks the same rule and must carry the same field"
    other = _prior_artifact(store, cfg, name="other")
    for bad in ("taken", ""):
        with pytest.raises(st.StoreError) as e:
            store.rename("prior", other.id, bad)
        assert e.value.field == "name", (bad, e.value.field)
    assert store.assert_name_free("prior", "") is None, "unnamed is always free"


def test_the_loaders_mismatch_refusals_name_their_artifact_field(store):
    """The store's load mismatches are Refusals with a field key where one control answers them. A
    prior, posterior or observation that does not belong to this
    configuration is answered by picking another one, so the refusal names that picker --
    ``prior``, ``posterior``, ``observation`` -- and the front-end tables render the sentence. The
    messages are unchanged (the mismatch-class tests above pin their words); only the type and the
    key are new. The observation is hand-written: its mode check fires before the payload is read,
    so no simulation is needed to provoke it, and it is written in one mode and loaded in the other
    exactly as test_generate_observations_writes_an_artifact_that_reinstalls_its_context does.
    """
    from core.refusals import Refusal
    cfg = _nad_cfg(chi_mode=True)
    _prior_artifact(store, cfg, name="hopf_prior", model="HOPF")
    with pytest.raises(Refusal, match="the model") as e:
        store.load_prior(cfg, "hopf_prior")
    assert e.value.field == "prior"
    _posterior_artifact(store, cfg, name="hopf_post", over={("config", "model"): "HOPF"})
    with pytest.raises(Refusal, match="trained for model") as e:
        store.load_posterior(cfg, "hopf_post")
    assert e.value.field == "posterior"
    plain = _nad_cfg()                                       # master.txt declares a drive -> forced mode
    with store.create("observation", plain, name="forced_obs") as w:
        w.body = {"mode": plain.observation_mode, "conditioning": mf.conditioning_block(plain),
                  "x_obs_digest": "d" * 16, "T_obs_cell": 1.0, "n_obs": 1, "forcing_vals": {},
                  "chi_obs_freqs": None, "source": {"kind": "simulated"}}
    with pytest.raises(Refusal, match="mode") as e:
        store.load_observation(cfg, "forced_obs")
    assert e.value.field == "observation"


def test_the_training_cache_header_keeps_the_rotation_eigenvalues_beside_the_rotation(tmp_path):
    """The header written before the first simulation stores the rotation's eigenvalues next to V, so a
    resumed run can record how strongly each direction is constrained without re-running the Fisher."""
    from core.SBI import training_checkpoint as tc
    Q, _ = torch.linalg.qr(torch.randn(3, 3))
    for ident, V, evals, want in (({"model": "a"}, Q, torch.tensor([3.0, 2.0, 1.0]), [3.0, 2.0, 1.0]),
                                  ({"model": "b"}, None, None, None)):
        d = tc.resolve_dir(ident, tmp_path)
        tc.create(d, ident, schedule_t_scales=torch.ones(2), schedule_Ts=torch.ones(2), inits=torch.zeros(1, 2),
                  V=V, fisher_eigenvalues=evals, probe=torch.zeros(0), run_size=1, n_runs=2)
        assert tc.read_header(d)["fisher_eigenvalues"] == want


def test_python_warnings_reach_the_artifact_log(store):
    """The buffer tees ``warnings.showwarning`` while a run is active: a PreflightWarning
    judgement or a library's RuntimeWarning is what a reviewer wants in the file, and neither is a
    logging record. The tee CALLS THE PREVIOUS HOOK -- here pytest.warns's recorder, in the window
    streams' own -- and puts it back afterwards, so the window and tool routes for warnings are
    unchanged and the two nest cleanly."""
    import re
    import warnings

    from core import runs
    from core.artifacts.store import LOG_FILE
    before = warnings.showwarning
    with pytest.warns(RuntimeWarning, match="shared with the desktop"):
        hook_under_pytest = warnings.showwarning
        with runs.capture_run():
            assert warnings.showwarning is not hook_under_pytest, "the buffer must tee the hook"
            warnings.warn("the card is shared with the desktop", RuntimeWarning)
            w = _make(store, "calibration", name="warned")
        assert warnings.showwarning is hook_under_pytest, "the tee must put pytest's hook back"
    assert warnings.showwarning is before
    text = (w.dir / LOG_FILE).read_text(encoding="utf-8")
    assert re.search(r"^\d\d:\d\d:\d\d warning RuntimeWarning: the card is shared with the desktop$",
                     text, re.M), text


def test_a_summary_says_whether_the_run_finished_for_every_kind(store):
    """``complete`` means "has a valid manifest"; ``finished`` means "the run finished". For six of
    the eight kinds they are the same fact -- ``ArtifactWriter._commit`` writes the manifest LAST, so a
    manifest exists only for a run that reached the end. For the two kinds whose body carries a
    ``complete`` flag they differ: ``training_checkpoint.create`` manifests the simulation cache BEFORE
    the first batch is simulated, and a kept training is manifested from its first saved pass. For
    both, ``body["complete"]`` is the field that says whether the run got to the end.

    ``complete`` is NOT redefined: ``list``'s secondary sort puts rows without it last, and this suite
    asserts on it. The honest question goes beside it instead -- and it is the one StorePicker.refresh
    asks: it skips every row that is not FINISHED.
    """
    from core import artifacts
    from core.SBI.training_checkpoint import identity_digest
    assert artifacts.KIND_DIRS is st.KIND_DIRS, \
        "re-exported from the package, so nothing outside the store imports the submodule for it"

    for kind, body in _bodies().items():
        w = _make(store, kind, name=f"n_{kind}", body=body)
        row = store.list(kind)[0]
        assert (row.id, row.complete, row.finished) == (w.id, True, True), kind
        assert (row.batches_done, row.batches_planned, row.rows) == (None, None, None), kind

    ident = {"format": "training-rows/2", "model": "X", "n_runs": 3, "prior_fingerprint": "c" * 16,
             "truncation": None}
    digest = identity_digest(ident)
    st.write_simulation_manifest(store.kind_dir("simulation") / digest, ident, batches_done=1)
    cache = store.list("simulation")[0]
    assert (cache.id, cache.complete) == (digest, True), "a cache is manifested from its first batch on"
    assert cache.finished is False, "... and it is not FINISHED until its rows are all there"
    assert (cache.batches_done, cache.batches_planned, cache.rows) == (1, 3, None), \
        "1 of the 3 batches the identity PLANS; the row counts land only at mark_complete"

    (store.kind_dir("inference") / "leftover__20260101T000000").mkdir(parents=True)
    leftover = [r for r in store.list("inference") if not r.complete]
    assert len(leftover) == 1 and leftover[0].finished is False, "no manifest, no finished run"


def test_a_cache_row_carries_its_progress_until_mark_complete_flips_it(store):
    """The same flag over a real checkpoint's whole life: ``create`` manifests it at zero batches,
    ``save`` refreshes ``batches_done``, and ``mark_complete`` is the only thing that makes it
    finished. The rows-per-batch come back as a TUPLE, so a front-end formatter can sum them without
    caring that the manifest stores a JSON list.

    ``batches_planned`` comes off the identity and never moves, so the progress cell reads
    ``0/3``, ``2/3``, ``3/3`` over this run's life -- and the row count is None for the first two,
    because ``save`` passes no rows."""
    from core.SBI import training_checkpoint as tc
    ident = {"format": "training-rows/2", "model": "X", "n_runs": 3, "run_size": 4,
             "prior_fingerprint": "d" * 16, "truncation": None}
    d = tc.resolve_dir(ident)                      # the ``store`` fixture is the process default
    tc.create(d, ident, schedule_t_scales=torch.ones(3), schedule_Ts=torch.ones(3),
              inits=torch.zeros(1, 2), V=None, probe=torch.zeros(7, 2, dtype=torch.float64),
              run_size=4, n_runs=3, hw=config.cpu_device())
    fresh = store.list("simulation")[0]
    assert (fresh.complete, fresh.finished, fresh.batches_done, fresh.batches_planned,
            fresh.rows) == (True, False, 0, 3, None)
    tc.save(d, from_batch=0, batch_k=2, rng=None, x_buf=torch.zeros(12, 5), th_buf=torch.zeros(12, 2),
            run_size=4)
    mid = store.list("simulation")[0]
    assert (mid.complete, mid.finished, mid.batches_done, mid.batches_planned,
            mid.rows) == (True, False, 2, 3, None), "2 of 3, and no row count from a save"
    tc.mark_complete(d, 3, rows=(12, 5))
    done = store.list("simulation")[0]
    assert (done.complete, done.finished, done.batches_done, done.batches_planned) == (True, True, 3, 3)
    assert done.rows == (12, 5) and isinstance(done.rows, tuple), done.rows
    assert done.dir_name == d.name == done.id, "the cache's folder IS its identity digest"


# ── the kept training (``fit``) ──────────────────────────────────────────────────────────────────


def test_a_kept_fit_is_listed_with_what_it_trains_for_its_passes_and_its_state(store):
    """A training kept partway is a record of its own kind, always unnamed, listed with the posterior it
    is to write, the passes it holds and one word for its state: the first that holds of a process
    training it now, a reason it cannot be resumed, its fit having ended, a stop on purpose; otherwise it
    stopped unexpectedly (a crash, a restart, a power cut, or an error the process recorded). The records
    that read running, cannot be resumed and finished also hold every state after their own word, as the
    training stage leaves them: its process records the fit ended and then the posterior written before
    it lets go of the lock, and a record whose posterior was written but could not be removed keeps both.
    Read in any other order, the words would call one of them wrong. Every record has a manifest, so each
    is complete; it is finished once its fit has ended."""
    from core.SBI.fit_state import STATE_WORDS, FitLock
    from tests._fixtures import build_fit_record

    asked = [(dict(stopped="on_purpose", posterior_name="kept_on_purpose"), "kept when stopped"),
             (dict(stopped="error", posterior_name="stopped_by_an_error"), "stopped unexpectedly"),
             (dict(stopped=None, posterior_name="said_nothing"), "stopped unexpectedly"),
             (dict(unresumable="its simulation set is gone", complete=True, posterior_name="gone"),
              "cannot be resumed"),
             (dict(complete=True, posterior_name="ended"), "finished"),
             (dict(unresumable="its posterior in_training is written", complete=True,
                   posterior_name="in_training"), "running")]
    made = {build_fit_record(store, **kw): (kw, word) for kw, word in asked}
    assert {word for _, word in made.values()} == set(STATE_WORDS), "every state word is reached"
    held, = [i for i, (_, word) in made.items() if word == "running"]
    lock = FitLock(store.path("fit", held))
    assert lock.acquire()
    try:
        rows = {r.id: r for r in store.list("fit")}
    finally:
        lock.release()

    assert set(rows) == set(made)
    for id_, (kw, word) in made.items():
        r = rows[id_]
        assert (r.fit_state, r.fit_passes, r.fit_for) == (word, 3, kw["posterior_name"]), id_
        assert r.complete is True and r.finished is kw.get("complete", False), (id_, word)
        assert (r.name, r.label) == ("", f"(unnamed {id_})")
        assert r.path.parent == store.kind_dir("fit") and store.kind_dir("fit").name == "fits"
        assert r.dir_name == f"{mf.UNNAMED_DIR}__{id_}"
    again, = [r for r in store.list("fit") if r.id == held]
    assert again.fit_state == "cannot be resumed", "the lock let go, the record reads as its body says"


def test_the_store_opens_no_writer_for_a_kept_fit(store):
    """A kept training is reopened by later processes and removed once its posterior is written, so the
    writer, which commits once at its end, cannot keep one: the store refuses to open a writer for the
    kind and names the function that writes its manifest instead."""
    with pytest.raises(st.StoreError, match="write_fit_manifest"):
        store.create("fit")
    assert not store.kind_dir("fit").exists(), "the refusal leaves nothing on disk"


def test_what_a_kept_fit_trains_on_is_refused_deletion(store):
    """A kept training names what it trains on and from -- its prior, its simulation set, and for a
    narrowing round its observation and parent posterior -- as its parents, so none of them can be
    deleted under it, each refusal naming it; nothing names a kept training, and once it is deleted each
    of the four deletes."""
    from tests._fixtures import build_fit_record
    cfg = _nad_cfg()
    prior = _prior_artifact(store, cfg, name="p")
    # another prior's fingerprint and no parent link, so the kept training is the only thing that
    # holds each of the four
    ident = {"format": "training-rows/2", "prior_fingerprint": "e" * 16, "n_runs": 4, "truncation": None}
    sim = st.write_simulation_manifest(store.kind_dir("simulation") / "abcdef012345", ident, batches_done=2)
    post = _posterior_artifact(store, cfg, name="parent")
    obs = _obs_artifact(store, cfg, name="seen", x_obs=torch.zeros(1, 4, dtype=torch.float64))
    targets = [("prior", prior.id), ("simulation", sim.id), ("posterior", post.id), ("observation", obs.id)]
    for kind, ref in targets:
        assert store.dependents(kind, ref) == [], kind

    fid = build_fit_record(store, parents={"prior": prior.id, "simulation": sim.id,
                                           "parent_posterior": post.id, "observation": obs.id})
    for kind, ref in targets:
        assert store.dependents(kind, ref) == [("fit", fid, "")], kind
        with pytest.raises(st.StoreError) as refused:
            store.delete(kind, ref)
        assert refused.value.field == "artifact", kind
        assert fid in str(refused.value), str(refused.value)
        assert store.get(kind, ref).id == ref, f"the refused {kind} is still there"
    assert store.dependents("fit", fid) == [], "nothing names a kept training"

    store.delete("fit", fid)
    for kind, ref in targets:
        store.delete(kind, ref)
        with pytest.raises(st.StoreError):
            store.get(kind, ref)


def test_a_running_kept_fit_is_refused_deletion_and_a_stopped_one_is_deleted(store):
    """A kept training a process holds is being written at every pass: deleting it is refused, with or
    without ``force``, saying a running process is training it, and every file is left as it was. Once
    the lock is let go it deletes."""
    from core.SBI.fit_state import FitLock
    from tests._fixtures import build_fit_record
    fid = build_fit_record(store)
    where = store.path("fit", fid)
    lock = FitLock(where)
    assert lock.acquire()
    try:
        before = {p.name: p.read_bytes() for p in where.iterdir() if p.name != "running.lock"}
        assert sorted(p.name for p in where.iterdir()) == ["manifest.json", "running.lock"]
        for force in (False, True):
            with pytest.raises(st.StoreError) as refused:
                store.delete("fit", fid, force=force)
            assert refused.value.field == "artifact", force
            assert "running process" in str(refused.value) and fid in str(refused.value), str(refused.value)
            assert sorted(p.name for p in where.iterdir()) == ["manifest.json", "running.lock"], force
            assert {n: (where / n).read_bytes() for n in before} == before, force
    finally:
        lock.release()
    store.delete("fit", fid)
    assert not where.exists()
    assert store.list("fit") == []


def test_a_kept_trainings_removal_holds_its_lock_so_no_resume_begins_while_it_runs(store, monkeypatch):
    """Deleting a kept training takes its lock, as a process that trains it does, and holds it while the record goes:
    a resume that tries to take the lock meanwhile (from a second window, or a shell) is refused, rather than beginning
    on a record whose files are being removed under it. A check that the lock is free, made before the removal, would
    leave that instant open. Once the record is gone the lock is let go, and nothing of the folder is left."""
    from core.SBI.fit_state import FitLock, running
    from tests._fixtures import build_fit_record
    fid = build_fit_record(store)
    where = store.path("fit", fid)
    taken, real_unlink = [], os.unlink

    def unlink(path, *args, **kwargs):
        if not taken:                                   # a resume, trying the lock as the first file goes
            other = FitLock(where)
            taken.append(other.acquire())
            other.release()
        return real_unlink(path, *args, **kwargs)

    failed = None
    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", unlink)
        try:
            store.delete("fit", fid)
        except st.StoreError as e:
            failed = e
    assert taken == [False], f"the lock was free while the kept training was being removed: {taken}"
    assert failed is None, failed
    assert not where.exists() and store.list("fit") == []
    assert not running(where)


def test_the_stores_patient_unlink_refuses_fewer_than_one_try_and_tries_again_when_a_file_is_held(
        tmp_path, monkeypatch):
    """The removal of one file, which takes a kept training's record out from under its lock, tries the removal
    ``retries`` times. Asked for no try at all it would remove nothing and say nothing, so fewer than one try is refused
    at the call, before anything is touched. A file another program holds for a moment (a virus scanner, an Explorer
    preview) is tried again, and goes."""
    held = tmp_path / "manifest.json"
    held.write_bytes(b"{}")
    for retries in (0, -1):
        with pytest.raises(ValueError, match="retries"):
            st._unlink_retry(held, retries=retries)
    assert held.read_bytes() == b"{}"
    tries, real_unlink = [], os.unlink

    def held_for_a_moment(path, *args, **kwargs):
        tries.append(Path(path))
        if len(tries) == 1:
            raise PermissionError(13, "The process cannot access the file because another process is using it",
                                  str(path))
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", held_for_a_moment)
        st._unlink_retry(held)
    assert tries == [held, held] and not held.exists()


def test_a_kept_trainings_removal_that_fails_past_its_manifest_leaves_a_leftover_and_no_kept_training(
        store, monkeypatch):
    """A kept training's removal takes its record out first, its manifest, under the training's lock, and then the
    rest of its folder. When the rest will not go (another program holds a file of it, on every try), the removal is
    refused in the store's words, naming what failed; the record is gone all the same, so no list of kept trainings
    names it and no resume can begin on it, and the store lists the folder as it lists any folder with no record, a
    leftover for a sweep to clear."""
    from core.SBI import fit_state, set_fit_state
    from tests._fixtures import build_set_fit_record
    fid = build_set_fit_record(store)
    assert [kept.id for kept in set_fit_state.kept_set_fits(store)] == [fid]
    where = store.path("fit", fid)
    (where / "state.pt").write_bytes(b"a pass another program holds")

    def held(path, *args, **kwargs):
        raise PermissionError(13, "The process cannot access the file because another process is using it",
                              str(Path(path) / "state.pt"))

    with monkeypatch.context() as patch:
        patch.setattr(st.shutil, "rmtree", held)
        with pytest.raises(st.StoreError) as refused:
            store.delete("fit", fid)
    assert refused.value.field == "artifact"
    assert str(refused.value).startswith(f"could not remove fit {fid} at {where}: PermissionError: "), refused.value
    assert where.is_dir() and not (where / "manifest.json").exists() and (where / "state.pt").exists()
    assert [kept.id for kept in set_fit_state.kept_set_fits(store)] == []
    row, = store.list("fit")
    assert (row.complete, row.reason, row.dir_name, row.path) == (False, st.NO_MANIFEST_REASON, where.name, where)
    assert not fit_state.running(where)


def test_write_fit_manifest_keeps_who_began_the_training_and_replaces_its_body(store):
    """A kept training's manifest is written again at every pass, and by every process that resumes it:
    the later writes replace the body and keep who began it -- its id, name and when, its note, the
    checkout, the machine, its input files, its settings, its parents and its fingerprints. A resume runs
    at a later checkout or on another machine, so what the beginning recorded is made, on disk, to differ
    from anything this process would work out for itself: a later write that worked any of it out again
    would show. A new folder is named and not made. A loss that is not a finite number cannot be
    recorded, so the writer must record None for one."""
    from core.artifacts import write_fit_manifest
    from tests._fixtures import _fit_body

    path = store.new_fit_dir()
    assert not path.exists(), "a new kept training's folder is named, not made"
    assert path.parent == store.kind_dir("fit") and path.name.startswith(f"{mf.UNNAMED_DIR}__")
    assert store.new_fit_dir() != path, "two folders named in the same second differ"

    first_body = _fit_body(passes=1, stopped=None, posterior_name="chi_post")
    first = write_fit_manifest(path, body=first_body, cfg=None, note="n", config={"hidden_features": 8},
                               parents={"prior": "p"})
    assert (first.kind, first.id, first.name) == ("fit", path.name.rpartition("__")[2], "")
    assert (first.note, first.config, first.parents) == ("n", {"hidden_features": 8}, {"prior": "p"})
    assert first.inputs == {"bounds": None, "cell": None, "units": None, "model": None}
    assert (first.payloads, first.figures, first.fingerprints) == ({}, [], {})
    assert first.prism["git_rev"] and first.env["python"]

    began = mf.validate({**first.to_dict(),
                         "prism": {"git_rev": "0" * 40, "git_dirty": True, "branch": "another-branch"},
                         "env": {**first.env, "hostname": "another-machine", "device_type": "cuda",
                                 "device_name": "another card"},
                         "inputs": {"bounds": {"path": "Models/nadrowski/bounds/master.txt", "sha256": "a" * 64},
                                    "cell": None, "units": None, "model": "nadrowski"},
                         "fingerprints": {"gmm": "b" * 16}})
    for key in ("prism", "env", "inputs", "fingerprints"):
        assert getattr(began, key) != getattr(first, key), key
    (path / st.MANIFEST).write_bytes(mf.to_json_text(began).encode("utf-8"))

    second_body = _fit_body(passes=2, stopped="on_purpose", posterior_name="chi_post")
    second = write_fit_manifest(path, body=second_body, note="another", config={"hidden_features": 16},
                                parents={}, fingerprints={"gmm": "c" * 16})
    for key in ("id", "name", "created", "note", "prism", "env", "inputs", "config", "parents",
                "fingerprints"):
        assert getattr(second, key) == getattr(began, key), key
    assert (first.body, second.body) == (first_body, second_body)
    assert store.get("fit", first.id).to_dict() == second.to_dict(), "the second is what is on disk"
    for m in (first, second):
        assert mf.validate(m.to_dict()).to_dict() == m.to_dict()

    unrecordable = _fit_body(passes=2)
    unrecordable["progress"]["last_validation_loss"] = float("nan")
    with pytest.raises(mf.ManifestError, match="non-finite"):
        mf.validate({**second.to_dict(), "body": unrecordable})


def test_write_fit_manifest_refuses_a_manifest_it_cannot_read_and_leaves_it(store, monkeypatch):
    """A kept training's manifest that is there and cannot be read is never written over: a fresh one
    would rewrite who began the training -- when, the checkout, the machine -- and, written with the body
    alone, drop the parents that keep what it trains on from being deleted. The writer refuses, naming
    the file and why, and writes nothing; the training's next save tries again. Three ways it cannot be
    read: another program holds it (a virus scanner or a preview pane, which passes), a hand edit saved it
    in another encoding, or a hand edit tore it. Only a manifest that is not there is written fresh."""
    from core.artifacts import write_fit_manifest
    from tests._fixtures import _fit_body

    path = store.new_fit_dir()
    fid = write_fit_manifest(path, body=_fit_body(passes=1), note="n", parents={"prior": "p"}).id
    mpath = path / st.MANIFEST
    began = mpath.read_bytes()
    read_text = Path.read_text

    def held(self, *args, **kwargs):
        if self == mpath:
            raise PermissionError(13, "the file is in use by another program", str(self))
        return read_text(self, *args, **kwargs)

    unreadable = [("held by another program", began, held, "PermissionError"),
                  ("saved in another encoding", began.decode("utf-8").encode("utf-16"), None,
                   "UnicodeDecodeError"),
                  ("torn", began[:40], None, "not valid JSON")]
    for how, on_disk, reader, says in unreadable:
        mpath.write_bytes(on_disk)
        with monkeypatch.context() as m:
            if reader is not None:
                m.setattr(Path, "read_text", reader)
            with pytest.raises(st.StoreError, match=says) as refused:
                write_fit_manifest(path, body=_fit_body(passes=2), note="n", parents={"prior": "p"})
        assert str(mpath) in str(refused.value), (how, str(refused.value))
        assert mpath.read_bytes() == on_disk, f"a manifest {how} is left as it was"
        assert [p.name for p in path.iterdir()] == [st.MANIFEST], f"nothing is written beside one {how}"

    mpath.unlink()
    again = write_fit_manifest(path, body=_fit_body(passes=2), note="n", parents={"prior": "p"})
    assert (again.id, again.body["progress"]["passes"]) == (fid, 2), "one that is not there is written fresh"
    assert store.get("fit", fid).to_dict() == again.to_dict()


def test_every_row_carries_its_own_directory_name(store, monkeypatch):
    """``dir_name`` is the folder, ALWAYS -- the handle ``remove_incomplete`` takes. ``id`` keeps the
    meaning it always had: the manifest id for a complete row, the directory name for an incomplete
    one, because ``get()``'s refusal already lists incomplete directory names and
    ``StorePicker`` keys on ``id``.

    The two disagree on a COMPLETE row too, and the listing is the first place it shows: ``rename``
    writes the new name into the manifest FIRST and moves the directory second, tolerating a
    PermissionError on the move because the manifest is what resolves. A held handle therefore leaves
    a row whose manifest says ``renamed__<id>`` in a folder still called ``p__<id>``.
    """
    w = _make(store, "calibration", name="p")
    row = store.list("calibration")[0]
    assert row.dir_name == w.dir.name == f"p__{w.id}" and row.id == w.id

    (store.kind_dir("calibration") / "half_written__20260101T000000").mkdir(parents=True)
    incomplete = [r for r in store.list("calibration") if not r.complete][0]
    assert incomplete.dir_name == "half_written__20260101T000000" == incomplete.id

    def _held(self, target):
        raise PermissionError("a preview window holds the folder open")

    monkeypatch.setattr(Path, "rename", _held)     # _atomic_write uses os.replace, so the manifest still lands
    store.rename("calibration", w.id, "renamed")
    monkeypatch.undo()
    assert store.get("calibration", w.id).dir_name == f"renamed__{w.id}", "the manifest took the name"
    moved = [r for r in store.list("calibration") if r.complete][0]
    assert (moved.name, moved.id) == ("renamed", w.id)
    assert moved.dir_name == f"p__{w.id}", "the folder did not move, and the listing says so"


def test_a_diagnostics_row_carries_its_variant_and_no_observation_mode(store):
    """A diagnostic records its mode under ``variant``, never under ``mode``. The reason is in
    ``core/artifacts/manifest.py``'s BODY_KEYS comment: ``Summary.mode`` is the OBSERVATION mode, so a
    listing that showed "jacobian" in that column would be reporting a conditioning geometry that does
    not exist. The listing surfaces ``variant`` beside it rather than changing that."""
    _make(store, "diagnostic", name="ident",
          body={"diagnostic": "identifiability", "variant": "jacobian", "settings": {}, "results": {}})
    row = store.list("diagnostic")[0]
    assert row.variant == "jacobian" and row.mode is None

    _make(store, "calibration", name="cal", body=_cal_body())
    assert store.list("calibration")[0].variant is None, "only a diagnostic has one"

    post = _make(store, "posterior", name="post", body=_bodies()["posterior"])
    prow = store.list("posterior")[0]
    assert prow.id == post.id and (prow.mode, prow.width, prow.amortized) == ("chi", 50, True)
    assert prow.variant is None
    assert (prow.batches_done, prow.batches_planned, prow.rows) == (None, None, None), \
        "progress is the simulation cache's alone"


def test_a_malformed_simulation_body_degrades_that_field_not_the_whole_row(store):
    """``manifest.validate`` checks the body's KEY-SET and top-level types only -- ``_check_finite``
    rejects a non-finite FLOAT, nothing else -- so a hand-edited or partially-written manifest can
    hold a non-numeric ``identity["n_runs"]`` or a non-numeric element of ``rows`` and still pass
    validation. ``list()`` must not raise on that: one corrupt cache directory would otherwise empty
    StorePicker.refresh's whole listing (it wraps ``list()`` in a bare
    ``except Exception: rows = []``). The malformed field degrades to None; every other field on the
    row -- including ``complete``, which still means "has a valid manifest" -- stays intact."""
    from core.SBI.training_checkpoint import identity_digest
    ident = {"format": "training-rows/2", "model": "X", "n_runs": 3, "prior_fingerprint": "e" * 16,
             "truncation": None}
    digest = identity_digest(ident)
    d = store.kind_dir("simulation") / digest
    st.write_simulation_manifest(d, ident, batches_done=2)

    mpath = d / "manifest.json"
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    doc["body"]["identity"]["n_runs"] = "not-a-number"     # corrupt the PLANNED total
    doc["body"]["rows"] = [10, "bad", 5]                   # one bad element spoils the whole tuple
    mpath.write_text(json.dumps(doc), encoding="utf-8")

    rows = store.list("simulation")                        # must not raise
    assert len(rows) == 1
    row = rows[0]
    assert (row.id, row.dir_name, row.complete, row.finished, row.batches_done) == \
        (digest, digest, True, False, 2), "everything the corrupt fields don't touch stays intact"
    assert row.batches_planned is None, "non-numeric n_runs degrades to None, not a raise"
    assert row.rows is None, "one non-numeric element spoils the tuple, not a partial conversion"


def test_read_log_tells_a_committed_run_from_a_silent_one_and_from_no_file_at_all(store):
    """What the log reader answers. The browser has to say something honest in each case, and one
    place works it out so the two front ends cannot disagree:

      * a committed artifact's records, verbatim, stamped ``HH:MM:SS level`` -- the format
        test_each_artifact_gets_the_log_of_the_entry_that_wrote_it pins BECAUSE this reader shows it;
      * ``("", False)``: the run said nothing, and silence is a record too;
      * ``(None, False)``: there is NO file. The simulation cache never gets one (no writer, a
        manifest refreshed batch by batch across resumes, one cache shared by every posterior that
        names it), and neither does an artifact written outside any run.
    """
    import logging
    import re

    from core import runs
    from core.SBI.training_checkpoint import identity_digest

    with runs.capture_run():
        logging.getLogger("core.SBI.set_training").info("said something")
        spoke = _make(store, "calibration", name="spoke")
    text, truncated = store.read_log("calibration", spoke.id)
    assert truncated is False
    assert re.fullmatch(r"\d\d:\d\d:\d\d info said something\n", text), repr(text)
    assert store.read_log("calibration", "spoke")[0] == text, "a name resolves like an id"

    with runs.capture_run() as run:
        quiet = _make(store, "calibration", name="quiet")
        assert run.lines == [], run.lines            # non-vacuous: nothing was said before the commit
    assert store.read_log("calibration", quiet.id) == ("", False)

    outside = _make(store, "calibration", name="outside")
    assert store.read_log("calibration", outside.id) == (None, False), "no run, no file"

    ident = {"format": "training-rows/2", "model": "X", "n_runs": 3, "truncation": None}
    digest = identity_digest(ident)
    st.write_simulation_manifest(store.kind_dir("simulation") / digest, ident, batches_done=1)
    assert store.read_log("simulation", digest) == (None, False), "the cache never carries one"

    # Both refusals are ITS OWN and carry field="artifact": routing through ``path()`` would
    # inherit a field-less refusal, and neither front end could then name the way out of it.
    with pytest.raises(st.StoreError, match="no complete calibration") as e:
        store.read_log("calibration", "nothing_by_that_name")
    assert e.value.field == "artifact"
    with pytest.raises(st.StoreError, match="unknown artifact kind") as e:
        store.read_log("priors", "spoke")
    assert e.value.field == "artifact"


def test_read_log_returns_the_tail_over_max_bytes(store):
    """The detail pane reads at most 1 MiB and a run of days writes more than that, so the TAIL is
    what matters -- the crash is at the end -- and ``truncated`` is how the pane knows to say so.
    At or above the file's own size nothing is cut and ``truncated`` stays False."""
    from core import runs
    with runs.capture_run():
        w = _make(store, "calibration", name="long")
    body = "head\n" + "x" * 40 + "\ntail\n"
    # newline="\n" so the byte offsets below are the ones this test means: write_text's default
    # newline=None would put CRLF on disk and every max_bytes leg would be cutting different bytes.
    (w.dir / st.LOG_FILE).write_text(body, encoding="utf-8", newline="\n")
    size = (w.dir / st.LOG_FILE).stat().st_size
    assert store.read_log("calibration", w.id) == (body, False)
    assert store.read_log("calibration", w.id, max_bytes=size) == (body, False)
    assert store.read_log("calibration", w.id, max_bytes=size + 10) == (body, False)
    assert store.read_log("calibration", w.id, max_bytes=5) == ("tail\n", True)
    # 0 asks for nothing and must GET nothing: ``data[-max_bytes:]`` would return the WHOLE file here
    assert store.read_log("calibration", w.id, max_bytes=0) == ("", True)
    # A tail cut through a multi-byte character is replaced, never raised: the pane must still render
    (w.dir / st.LOG_FILE).write_bytes("a\u00b5".encode("utf-8"))        # b'a\xc2\xb5'
    assert store.read_log("calibration", w.id, max_bytes=1) == ("\ufffd", True)
    # A file an older build wrote is CRLF on disk (write_text's default newline=None on Windows).
    # It reads back as LF, so one newline convention reaches the pane, the report and both front
    # ends whoever wrote the file.
    (w.dir / st.LOG_FILE).write_bytes(b"head\r\nmid\r\ntail\r\n")
    assert store.read_log("calibration", w.id) == ("head\nmid\ntail\n", False)


def _leftovers(store, kind="prior"):
    """The three shapes ``_entries`` classifies as incomplete, written into one kind: no manifest at
    all, a manifest that will not parse, and a manifest that parses but declares another kind. Also
    writes the real calibration whose manifest the third one copies. Returns the three names, sorted
    the way ``_entries`` walks them."""
    d = store.kind_dir(kind)
    d.mkdir(parents=True, exist_ok=True)
    (d / "no_manifest__20260101T000001").mkdir()
    torn = d / "unreadable__20260101T000002"
    torn.mkdir()
    (torn / st.MANIFEST).write_text("{not json", encoding="utf-8")
    wrong = d / "wrong_kind__20260101T000003"
    wrong.mkdir()
    other = _make(store, "calibration", name="elsewhere", body=_cal_body())
    (wrong / st.MANIFEST).write_bytes((other.dir / st.MANIFEST).read_bytes())
    return ["no_manifest__20260101T000001", "unreadable__20260101T000002",
            "wrong_kind__20260101T000003"]


_backdate = backdate_tree       # tests/_fixtures.py's; the recency guard, store.RECENT_WRITE_SECONDS


def test_remove_incomplete_refuses_everything_that_is_not_a_leftover(store, tmp_path):
    """``remove_incomplete`` is the COMPLEMENT of ``delete``: that one resolves through ``_find``,
    which returns only manifest-bearing entries, so it can only ever remove a real artifact and
    always runs the dependency check; this one asks ``_entries`` and removes only what came back
    WITHOUT a manifest. Neither can do the other's job, which is the safety property worth keeping.

    Four refusal classes, each a StoreError carrying ``field="artifact"`` so both front ends can name
    the way out of it from their own table."""
    real = _make(store, "calibration", name="keepme", body=_cal_body())
    (store.kind_dir("calibration") / "leftover__20260101T000000").mkdir(parents=True)
    (store.kind_dir("calibration") / "notadir.txt").write_text("x", encoding="utf-8")
    nested = store.kind_dir("calibration") / "sub" / "leftover__20260101T000000"
    nested.mkdir(parents=True)

    for kind, name, why in (
            ("priors", "leftover__20260101T000000", "unknown artifact kind"),   # not a kind at all
            ("calibration", "sub/leftover__20260101T000000", "not the name of a directory"),
            ("calibration", "sub\\leftover__20260101T000000", "not the name of a directory"),
            ("calibration", "..", "not the name of a directory"),
            ("calibration", "", "not the name of a directory"),
            ("calibration", str(tmp_path), "not the name of a directory"),      # an absolute path
            ("calibration", "/etc", "not the name of a directory"),             # ... posix-spelled
            ("calibration", "notadir.txt", "no directory named"),               # a plain file
            ("calibration", "never_existed", "no directory named"),
            ("calibration", real.dir.name, "holds a valid calibration manifest")):   # a REAL artifact
        with pytest.raises(st.StoreError, match=why) as e:
            store.remove_incomplete(kind, name)
        assert e.value.field == "artifact", (kind, name, e.value.field)

    assert real.dir.is_dir() and store.get("calibration", real.id).name == "keepme"
    assert (store.kind_dir("calibration") / "notadir.txt").is_file()
    assert nested.is_dir(), "a path was refused, not followed"
    assert (store.kind_dir("calibration") / "leftover__20260101T000000").is_dir(), \
        "none of the refusals removed anything"

    target = store.kind_dir("calibration") / "leftover__20260101T000000"
    _backdate(target)
    assert store.remove_incomplete("calibration", "leftover__20260101T000000") == target
    assert not target.exists()


def test_remove_incomplete_removes_only_a_directory_with_no_manifest_file_at_all(store):
    """The three shapes ``_entries`` classifies as incomplete are NOT the same thing, and only the
    first of them is a leftover this may remove: a crash before the manifest was written.

    A manifest that EXISTS but this build cannot parse, and one that declares another kind, both mean
    "something is here that I do not understand". The old rule was shown deleting a REAL calibration
    with its payload, because a manifest that is valid under a DIFFERENT SCHEMA reads as "no artifact
    here" -- and ``manifest.SCHEMA`` is a versioned constant that is expected to move.
    Those two are REPORTED: they keep their row in the listing, with their reason, and that is where
    they stay.
    """
    names = _leftovers(store, "prior")
    _backdate(store.kind_dir("prior"))
    reasons = {r.dir_name: r.reason for r in store.list("prior")}
    assert set(reasons) == set(names), reasons
    assert reasons[names[0]] == st.NO_MANIFEST_REASON
    assert "unreadable manifest" in reasons[names[1]]
    assert "declares kind 'calibration'" in reasons[names[2]]

    removed = store.remove_incomplete("prior", names[0])
    assert removed.name == names[0] and not removed.exists()

    for name in names[1:]:
        with pytest.raises(st.StoreError, match="carries a manifest.json") as e:
            store.remove_incomplete("prior", name)
        assert e.value.field == "artifact"
        assert reasons[name] in str(e.value), "the refusal must carry the listing's own reason"
        assert (store.kind_dir("prior") / name).is_dir(), f"{name} was removed"
    assert {r.dir_name for r in store.list("prior")} == set(names[1:]), \
        "the two that were refused must still be listed, with their reason"
    assert store.get("calibration", "elsewhere").name == "elsewhere", \
        "the real artifact whose manifest the wrong-kind folder copied is untouched"


def test_remove_incomplete_skips_a_directory_something_may_still_be_writing(store):
    """The recency guard. ``ArtifactWriter`` creates the directory FIRST and writes the manifest LAST,
    so for the whole of a run -- minutes for a prior, days for a training -- a live run's directory
    looks exactly like a leftover. A sweep from a SECOND process was shown removing one: the run died
    at its commit, and a running cache lost its committed shards. There is no cross-process lock; a
    directory whose TREE was touched in the last few minutes is refused instead, and the refusal says
    how old it is.

    The directory's own mtime is not the question: a long write to a file already inside it leaves
    the folder's mtime alone, so the guard reads the newest mtime in the whole tree.
    """
    d = store.kind_dir("prior")
    d.mkdir(parents=True, exist_ok=True)
    live = d / "inflight__20260101T000001"
    live.mkdir()
    (live / "prior.pt").write_bytes(b"a run still writing this")

    with pytest.raises(st.StoreError, match="may still be writing") as e:
        store.remove_incomplete("prior", live.name)
    assert e.value.field == "artifact" and live.is_dir()

    old = time.time() - 3600
    os.utime(live, (old, old))                  # the FOLDER is old; the payload inside it is not
    with pytest.raises(st.StoreError, match="may still be writing"):
        store.remove_incomplete("prior", live.name)
    assert live.is_dir()

    _backdate(live)
    assert store.remove_incomplete("prior", live.name) == live and not live.exists()


def test_sweep_incomplete_removes_exactly_the_entries_it_was_handed(store):
    """The sweep is BOUND to the list that was shown. It used to re-scan at removal time, so a
    directory that appeared while the confirmation sat open was deleted although the operator never
    saw it -- probed, and reported as "Removed 2 of 1 leftover directories". Now the caller computes
    the list, shows it, and hands exactly it here, and each entry goes by name through
    ``remove_incomplete`` -- so every refusal that call was hardened with applies, and the count in
    the caller's sentence is true by construction.
    """
    names = _leftovers(store, "prior")
    elsewhere = store.kind_dir("inference") / "orphan__20260101T000009"
    elsewhere.mkdir(parents=True)
    _backdate(store.root)

    assert store.sweep_incomplete([]) == ([], []), "an empty list removes nothing"

    appeared = store.kind_dir("prior") / "appeared_while_the_dialog_was_open"
    appeared.mkdir()
    _backdate(appeared)

    removed, failed = store.sweep_incomplete([("prior", names[0])])
    assert removed == [("prior", names[0])] and failed == []
    assert appeared.is_dir(), "a directory the operator never saw was removed"
    assert elsewhere.is_dir(), "a kind that was not handed in was swept anyway"

    # Anything the list names that is NOT removable comes back in `failed`, with remove_incomplete's
    # own refusal as the reason -- never as a raise that would cost the rest of the list.
    real = _make(store, "calibration", name="keepme", body=_cal_body())
    removed, failed = store.sweep_incomplete(
        [("calibration", real.dir.name), ("priors", "nosuchkind"), ("prior", names[1]),
         ("prior", "appeared_while_the_dialog_was_open")])
    assert removed == [("prior", "appeared_while_the_dialog_was_open")]
    assert [(k, d) for k, d, _ in failed] == [("calibration", real.dir.name), ("priors", "nosuchkind"),
                                              ("prior", names[1])]
    assert "holds a valid calibration manifest" in failed[0][2]
    assert "unknown artifact kind" in failed[1][2]
    assert "carries a manifest.json" in failed[2][2]
    assert real.dir.is_dir() and store.get("calibration", real.id).name == "keepme"


def test_sweep_incomplete_finishes_the_rest_when_one_directory_will_not_delete(store, monkeypatch):
    """The sweep is one action per kind, and per store. A directory that will not delete is
    REPORTED, never fatal: on Windows a held handle -- an Explorer preview, a virus scanner, a file
    this process still has open -- makes ``shutil.rmtree`` raise PermissionError, and
    ``_rmtree_retry`` waits 0.1 s and then 0.2 s before giving up. One such folder must not cost the
    operator the other six.

    The failure is INJECTED rather than provoked with a real handle, so the pin holds on any
    filesystem and costs no sleep."""
    names = _leftovers(store, "prior")
    orphan = store.kind_dir("inference") / "orphan__20260101T000009"
    orphan.mkdir(parents=True)
    real = _make(store, "calibration", name="keepme", body=_cal_body())
    _backdate(store.root)

    stuck = store.kind_dir("prior") / names[0]
    real_rmtree = st._rmtree_retry

    def _one_held(path, **kw):
        if Path(path) == stuck:
            raise PermissionError("another process holds this folder open")
        return real_rmtree(path, **kw)

    monkeypatch.setattr(st, "_rmtree_retry", _one_held)
    removed, failed = store.sweep_incomplete([("prior", names[0]), ("inference", orphan.name)])
    monkeypatch.undo()
    assert removed == [("inference", orphan.name)], "one held handle stopped the rest of the sweep"
    assert len(failed) == 1 and failed[0][:2] == ("prior", names[0])
    assert "another process holds this folder open" in failed[0][2]
    assert stuck.is_dir(), "the one it could not remove is still there"
    assert not orphan.exists()

    removed, failed = store.sweep_incomplete([("prior", names[0])])
    assert removed == [("prior", names[0])] and failed == []
    assert store.get("calibration", real.id).name == "keepme", "a real artifact is never swept"


def test_delete_refuses_with_the_artifact_field_and_says_force_true(store):
    """``delete``'s own two refusals carry ``field="artifact"`` too, because the fix for either is the
    same: pick a different artifact in the list. The WORDING is untouched --
    test_delete_refuses_naming_dependents_and_force_deletes already pins the message and the force
    path -- and this test pins only the key, plus the fact that the dependents message still names
    ``force=True``. Naming a Python keyword argument is not naming a control: no front end offers it,
    and whoever reads that line in ``log.txt`` needs to know what the escape hatch is called.
    """
    parent = _make(store, "posterior", name="mother", body=_bodies()["posterior"])
    child = _make(store, "inference", name="child", body={"results": {"n_samples": 5}},
                  parents={"posterior": parent.id})
    with pytest.raises(st.StoreError, match="refusing to delete") as e:
        store.delete("posterior", parent.id)
    assert e.value.field == "artifact" and "force=True" in str(e.value)
    assert parent.dir.is_dir() and child.dir.is_dir(), "a refusal removed nothing"

    with pytest.raises(st.StoreError, match="no complete calibration") as e:
        store.delete("calibration", "never_existed")
    assert e.value.field == "artifact"

    store.delete("inference", child.id)
    store.delete("posterior", parent.id)           # the dependent is gone; no force needed
    assert store.list("posterior") == [] and store.list("inference") == []


def _short_name(path: Path) -> "str | None":
    """The Windows 8.3 short name for ``path``'s own component, or None when this platform is not
    Windows, or the volume's 8dot3name generation is disabled (a per-volume policy) so no distinct
    short alias exists -- the leg that uses this skips cleanly rather than assume one exists."""
    if os.name != "nt":
        return None
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
    if not n:
        return None
    short = Path(buf.value[:n]).name
    return short if short.lower() != path.name.lower() else None


def test_remove_incomplete_cannot_be_defeated_by_an_alias_for_a_real_directory(store):
    """A plain string compare (``s.name == dir_name``) against ``_entries``'s listing can be
    defeated by any spelling Windows resolves to the SAME directory as a real artifact's -- a case
    variant, an 8.3 short name, or a trailing dot that Win32 strips -- deleting a complete, possibly
    dependency-bearing artifact while bypassing ``delete()``'s dependency check entirely. The fix
    drives the match off the filesystem's own identity (``os.path.samefile`` against each
    ``_entries`` row) rather than a string, so it cannot be fooled by a spelling; this test pins
    that every alias is refused and the artifact is untouched.
    """
    real = _make(store, "posterior", name="mother", body=_bodies()["posterior"])
    real_name = real.dir.name

    def _still_there():
        assert real.dir.is_dir() and store.get("posterior", real.id).name == "mother"

    aliases = [real_name.upper()]
    if real_name.lower() != real_name:
        aliases.append(real_name.lower())
    aliases.append(real_name + ".")
    for alias in aliases:
        with pytest.raises(st.StoreError, match="holds a valid posterior manifest") as e:
            store.remove_incomplete("posterior", alias)
        assert e.value.field == "artifact", (alias, e.value.field)
        _still_there()

    short = _short_name(real.dir)
    if short is not None:
        with pytest.raises(st.StoreError, match="holds a valid posterior manifest") as e:
            store.remove_incomplete("posterior", short)
        assert e.value.field == "artifact"
        _still_there()

    # The dependency-bearing artifact from the delete tests: remove_incomplete refuses it as a
    # COMPLETE artifact before dependents even enter into it -- it does not need the dependency
    # check to refuse it -- but it must never be reachable through this path either.
    child = _make(store, "inference", name="child", body={"results": {"n_samples": 5}},
                  parents={"posterior": real.id})
    with pytest.raises(st.StoreError, match="holds a valid posterior manifest") as e:
        store.remove_incomplete("posterior", real_name)
    assert e.value.field == "artifact"
    _still_there()
    assert child.dir.is_dir()


def test_remove_incomplete_wraps_an_rmtree_failure_as_a_fielded_refusal(store, monkeypatch):
    """A junction or symlink makes ``shutil.rmtree`` raise a plain OSError,
    which is not a ``Refusal`` and carries no field key -- a front end catching ``Refusal`` would
    see an unhandled crash instead. ``remove_incomplete`` must wrap it as a fielded ``StoreError``,
    the way ``sweep_incomplete`` already handles its own per-directory failures."""
    names = _leftovers(store, "prior")
    _backdate(store.kind_dir("prior"))
    target = store.kind_dir("prior") / names[0]

    def _boom(path, **kw):
        raise OSError("simulated junction failure")

    monkeypatch.setattr(st, "_rmtree_retry", _boom)
    with pytest.raises(st.StoreError, match="simulated junction failure") as e:
        store.remove_incomplete("prior", names[0])
    monkeypatch.undo()
    assert e.value.field == "artifact"
    assert target.is_dir(), "the injected failure must not have removed anything"


def test_remove_incomplete_refuses_to_report_success_when_the_directory_survives(store, monkeypatch):
    """A path trick (a trailing space or ``...`` that Win32 quietly resolves to nothing) can make
    ``shutil.rmtree`` raise ``FileNotFoundError``, which ``_rmtree_retry`` treats as "already gone"
    -- so a naive caller reports success on a directory it never touched. ``remove_incomplete`` must
    check for itself that the directory is actually gone before returning it. The failure is
    injected (a no-op fake ``_rmtree_retry``) so the pin holds on any filesystem."""
    names = _leftovers(store, "prior")
    _backdate(store.kind_dir("prior"))
    target = store.kind_dir("prior") / names[0]
    monkeypatch.setattr(st, "_rmtree_retry", lambda path, **kw: None)   # "succeeds" but removes nothing
    with pytest.raises(st.StoreError, match="was not removed") as e:
        store.remove_incomplete("prior", names[0])
    monkeypatch.undo()
    assert e.value.field == "artifact"
    assert target.is_dir(), "the monkeypatched rmtree never actually removed it"


def test_remove_incomplete_is_not_defeated_by_a_degenerate_inode_volume(store, monkeypatch):
    """``os.path.samefile`` identifies a file by ``(st_dev, st_ino)``; on a volume where
    every entry's ``st_ino`` is 0 -- FAT/exFAT, some network shares, and the artifacts root is
    relocatable to exactly such a drive -- EVERY comparison would report a match, so the loop would
    settle on whichever ``_entries`` row happens to come first rather than the one actually named,
    possibly deleting a directory that was never named at all. ``os.path.realpath`` is the second,
    independent check: it compares the resolved path STRING, which is not built from the (possibly
    all-zero) inode, so it disagrees with every wrong candidate even when ``samefile`` is fooled.

    Simulated by monkeypatching ``samefile`` to always return True (a real exFAT mount cannot be
    made in this environment): a leftover that sorts before the real, complete artifact must not be
    the one removed when the real artifact is what was actually named.
    """
    d = store.kind_dir("calibration")
    d.mkdir(parents=True, exist_ok=True)
    decoy = d / "aaa_leftover__20260101T000000"
    decoy.mkdir()
    real = _make(store, "calibration", name="keepme", body=_cal_body())
    monkeypatch.setattr(os.path, "samefile", lambda a, b: True)
    with pytest.raises(st.StoreError, match="holds a valid calibration manifest") as e:
        store.remove_incomplete("calibration", real.dir.name)
    monkeypatch.undo()
    assert e.value.field == "artifact"
    assert real.dir.is_dir() and store.get("calibration", real.id).name == "keepme"
    assert decoy.is_dir(), "a stubbed samefile match must not delete a directory that was never named"


def test_sweep_incomplete_reports_a_directory_the_removal_never_actually_touched_as_failed(store, monkeypatch):
    """The same false-success class fixed in ``remove_incomplete`` lives in its sibling. A directory
    that vanishes between ``_entries``' classification and the removal attempt -- or a path trick
    that makes ``shutil.rmtree`` raise ``FileNotFoundError``, which ``_rmtree_retry`` treats as
    "already gone" and swallows -- must not be reported as removed. Injected with a no-op fake
    ``_rmtree_retry`` so the pin holds on any filesystem.

    The sweep removes each entry BY NAME through ``remove_incomplete``, so the check is inherited
    rather than duplicated -- and the reason the sweep reports is that call's own refusal.
    """
    d = store.kind_dir("prior")
    d.mkdir(parents=True, exist_ok=True)
    for name in ("goes__20260101T000001", "survives__20260101T000002"):
        (d / name).mkdir()
    _backdate(d)
    real_rmtree = st._rmtree_retry
    survivor = d / "survives__20260101T000002"

    def _fake(path, **kw):
        if Path(path) == survivor:
            return None                 # "succeeds" but removes nothing
        return real_rmtree(path, **kw)

    monkeypatch.setattr(st, "_rmtree_retry", _fake)
    removed, failed = store.sweep_incomplete([("prior", "goes__20260101T000001"),
                                              ("prior", survivor.name)])
    monkeypatch.undo()
    assert removed == [("prior", "goes__20260101T000001")]
    assert len(failed) == 1 and failed[0][:2] == ("prior", survivor.name)
    assert "was not removed" in failed[0][2], failed
    assert survivor.is_dir(), "the one the fake rmtree never actually touched is still there"


def test_delete_verifies_the_directory_is_gone_and_wraps_a_removal_failure(store, monkeypatch):
    """``_rmtree_retry`` treats ANY ``FileNotFoundError`` as "it is already gone", including one
    raised from INSIDE the walk after part of the tree has been removed -- so ``delete`` returned
    normally and both front ends announced success over a half-removed artifact (probed: the
    directory survived, the manifest did not, and the artifact then listed as a leftover). And a
    ``PermissionError`` -- the ordinary Windows case, a handle held by a preview or a scanner --
    escaped ``artifacts rm`` past the ladder's ``Refusal`` rung as a raw traceback, for a condition
    that is just "try again in a moment".

    Both are what ``remove_incomplete`` and ``sweep_incomplete`` were given before it. ``delete`` is
    the ONLY one of the three that removes a real artifact, and it was the least guarded.
    """
    real = _make(store, "calibration", name="keepme", body=_cal_body())

    monkeypatch.setattr(st, "_rmtree_retry", lambda path, **kw: None)   # "succeeds", removes nothing
    with pytest.raises(st.StoreError, match="was not removed") as e:
        store.delete("calibration", "keepme")
    monkeypatch.undo()
    assert e.value.field == "artifact"
    assert real.dir.is_dir() and store.get("calibration", "keepme").name == "keepme"

    def _held(path, **kw):
        raise PermissionError("another process holds this folder open")

    monkeypatch.setattr(st, "_rmtree_retry", _held)
    with pytest.raises(st.StoreError, match="another process holds this folder open") as e:
        store.delete("calibration", "keepme")
    monkeypatch.undo()
    assert isinstance(e.value, Refusal) and e.value.field == "artifact"
    assert real.dir.is_dir(), "a failed removal must leave the artifact where it was"

    store.delete("calibration", "keepme")           # and an ordinary removal still works
    assert not real.dir.exists()


# ── The report renderers ─────────────────────────────────────────────────────────────────────────


def _chain(store, cfg) -> dict:
    """prior -> simulation cache -> posterior -> observation -> inference, wired through ``parents``.

    The cheapest thing the REAL writers accept: one 2-component GMM for the prior (so one step has
    input files, hashes, a payload digest and a fingerprint), and `_make`'s minimal bodies for the
    rest. Nothing here simulates, trains or infers -- the renderers are pure functions of manifests,
    so a chain built by hand exercises every branch a five-hour pipeline would.
    """
    from core.SBI.training_checkpoint import identity_digest
    # ``store``'s real clock has one-second resolution and ``_new_id`` only dedupes WITHIN a kind
    # (test_same_second_ids_get_a_suffix), so four artifacts of four DIFFERENT kinds created back to
    # back -- as this helper does, on purpose, to stay fast -- can land on the identical id string
    # by pure timing. That collision is invisible to the store (each kind is its own directory) but
    # would make this test's own "the prior appears once" check count an unrelated sibling that
    # happens to share the prior's stamp. Pin the clock and step it a full second between artifacts
    # so the four ids this chain hands out are always distinct, the same way
    # ``test_unnamed_artifacts_group_and_age_out`` pins it above. 2030, not 2026-01-01, so it cannot
    # collide with the orphan test's hardcoded missing-parent id "20260101T000000" right below.
    real_clock = store._clock
    tick = {"now": datetime(2030, 1, 1, tzinfo=timezone.utc)}
    store._clock = lambda: tick["now"]
    try:
        p = _prior_artifact(store, cfg, name="chain_prior")
        fp = store.get("prior", p.id).fingerprints["gmm"]
        ident = {"format": "training-rows/2", "model": cfg.model, "prior_fingerprint": fp,
                 "n_runs": 2, "run_size": 4, "truncation": None}
        sim = st.write_simulation_manifest(store.kind_dir("simulation") / identity_digest(ident), ident,
                                           parents={"prior": p.id}, batches_done=1, rows=[4])
        tick["now"] += timedelta(seconds=1)
        post = _make(store, "posterior", name="chain_post",
                     body={"mode": "chi", "conditioning": {"width": 50}, "transform": {}, "amortized": True,
                           "truncation": None, "training": {}},
                     parents={"prior": p.id, "simulation": sim.id})
        tick["now"] += timedelta(seconds=1)
        obs = _make(store, "observation", name="chain_obs",
                    body={"mode": "chi", "conditioning": {"width": 50}, "x_obs_digest": "0" * 16,
                          "T_obs_cell": 1.0, "n_obs": 10, "forcing_vals": {}, "chi_obs_freqs": None,
                          "source": {"kind": "simulated"}})
        tick["now"] += timedelta(seconds=1)
        inf = _make(store, "inference", name="chain_inf",
                    body={"results": {"n_samples": 5, "accepted": ["other_observation"]}},
                    parents={"posterior": post.id, "observation": obs.id})
    finally:
        store._clock = real_clock
    return {"prior": p.id, "simulation": sim.id, "posterior": post.id, "observation": obs.id,
            "inference": inf.id}


def test_render_manifest_names_every_fact_the_manifest_holds(store):
    """The manifest as text -- schema, id, name, created, note, the git revision and the
    environment, the input files WITH their hashes, the parents, the payloads with their digests, the
    figures and the body's knobs -- laid out deterministically, so the window's Save and the tool's
    ``artifacts show`` print the same bytes.

    Sorted where order is not meaning: ``to_json_text`` writes the file with ``sort_keys=True``, so a
    manifest read back from disk is already in that order, and sorting here is what makes a manifest
    built in memory print identically to the same manifest read back.
    """
    from core.artifacts import render_manifest
    cfg = _nad_cfg()
    p = _prior_artifact(store, cfg, name="rep_prior")
    m = store.get("prior", p.id)
    text = render_manifest(m)
    assert text.startswith(f"prior rep_prior  [{p.id}]\n"), text[:200]
    assert text.endswith("\n"), "a saved report ends with a newline"
    for line in (f"id:      {p.id}", "name:    rep_prior", f"created: {m.created}", "note:    (none)"):
        assert f"\n{line}\n" in text, line
    # the input files WITH their hashes, relative to Resources/ exactly as file_ref records them
    assert f"\n  bounds: Models/nadrowski/bounds/master.txt  sha256 {m.inputs['bounds']['sha256']}\n" in text
    assert "\n  cell: (none)\n" in text, "a bounds-built config has no cell, and the report says so"
    # the payload with its digest, and the GMM fingerprint
    assert f"\n  prior.pt  sha256 {m.payloads['prior.pt']}\n" in text
    assert f"\n  gmm: {m.fingerprints['gmm']}\n" in text
    assert "\nFigures\n  (none)\n" in text, "a prior written without a figure sink has none"
    assert "\nParents\n  (none)\n" in text
    # the knobs, and the body rendered as a sorted tree
    assert text.count("model: NADROWSKI") == 2, "once under Inputs, once under Knobs"
    assert "\n  gmm:\n    box:\n      log_mask: [" in text, text
    assert "\n    n_components: 2\n" in text and "\n  sweep: {}\n" in text
    # a long sequence is summarised, never inlined: a 13x13 rotation would bury every knob, and its
    # digest is printed two sections above
    from core.artifacts.report import _fmt_list
    assert _fmt_list([[0.0] * 13] * 13) == "[13 x 13 numbers]"
    assert _fmt_list(list(range(20))) == "[0, 1, 2, ... (20 entries)]"
    assert _fmt_list([]) == "[]" and _fmt_list([True, None]) == "[true, (none)]"
    assert render_manifest(m) == render_manifest(store.get("prior", p.id)), \
        "two calls, identical bytes -- and an in-memory manifest prints as a re-read one"


def test_render_lineage_walks_the_chain_and_prints_a_missing_parent(store):
    """The artifact, then its parents transitively through ``_PARENT_KEYS``, each artifact before
    its own parents so the chain reads newest first and oldest last. Each step names the kind, the
    name, the id, the creation time, the input files with their hashes, the knobs that decided it and
    any Accept it recorded.

    A parent a manifest names but the store does not hold prints as MISSING with its id and with who
    named it: dropping it would make a broken chain read as a complete one, which is the one thing a
    provenance report must never do.
    """
    from core.artifacts import render_lineage
    cfg = _nad_cfg()
    ids = _chain(store, cfg)
    text = render_lineage(store, "inference", ids["inference"])
    assert text.startswith(f"Lineage of inference chain_inf [{ids['inference']}]\n")
    steps = [ln for ln in text.splitlines() if ln[:1].isdigit()]
    assert [ln.split(". ", 1)[1].split(" ", 1)[0] for ln in steps] == [
        "inference", "observation", "posterior", "prior", "simulation"], steps
    # the prior is named by BOTH the posterior and the cache and appears ONCE (the visited set)
    assert text.count(f"[{ids['prior']}]  created ") == 1
    assert f"parents: prior={ids['prior']}, simulation={ids['simulation']}" in text
    # the step's own facts: its inputs with their hashes, its knobs, its Accept
    assert "    bounds: Models/nadrowski/bounds/master.txt  sha256 " in text
    assert "model=NADROWSKI" in text, "the knobs the prior ran under"
    assert "\n  accepted: other_observation\n" in text, "the escape hatch the inference recorded"
    assert "\n  knobs:\n    (none)\n" in text, "a manifest written with no config says so"
    assert text.endswith("\n") and render_lineage(store, "inference", ids["inference"]) == text

    # a parent nothing holds: MISSING, with its id and who named it
    orphan = _make(store, "posterior", name="orphan",
                   body={"mode": "chi", "conditioning": {"width": 50}, "transform": {}, "amortized": True,
                         "truncation": None, "training": {}},
                   parents={"prior": "20260101T000000"})
    text = render_lineage(store, "posterior", orphan.id)
    assert "2. MISSING prior [20260101T000000]" in text, text
    assert "named by posterior 'orphan' as 'prior'" in text
    assert str(store.kind_dir("prior")) in text

    # an unknown ref is the store's own refusal, unchanged
    with pytest.raises(st.StoreError, match="no complete posterior"):
        render_lineage(store, "posterior", "nope")


def test_the_lineage_report_prints_the_acceptance_a_calibration_and_a_narrowing_round_ran_under(store):
    """The report reads a calibration's acceptance from its results and a posterior's from its training
    block, and prints each on its own step."""
    from core.artifacts import render_lineage
    post = _make(store, "posterior", name="round",
                 body={"mode": "chi", "conditioning": {"width": 50}, "transform": {}, "amortized": True,
                       "truncation": None, "training": {"accepted": ["truncated"]}})
    cal = _make(store, "calibration", name="cal", body={"results": {"n_cal": 4, "accepted": ["truncated"]}},
                parents={"posterior": post.id})
    text = render_lineage(store, "calibration", cal.id)
    assert text.count("\n  accepted: truncated\n") == 2, text


def _obs_artifact(store, cfg, *, name, x_obs, digest=None):
    """An observation artifact whose payload is exactly the row handed in: the real writer, the real
    body, ``conditioning_block(cfg)`` for the geometry, and by default the row's own digest.

    Cheap ON PURPOSE. ``generate_observations`` simulates a trace and plots it, and neither guard
    below needs one: both fire after ``torch.load`` and before anything is used. ``digest`` records a
    digest OTHER than the row's, which is the only way to reach the digest guard without editing a
    committed manifest.
    """
    from core.Helpers import file_manager
    d = mf.tensor_digest(x_obs) if digest is None else digest
    with store.create("observation", cfg, name=name) as w:
        file_manager.atomic_torch_save({"x_obs": x_obs, "obs_data": torch.zeros(1, 4, dtype=torch.float64),
                                        "t_dim": torch.zeros(1, 4, dtype=torch.float64)},
                                       w.payload("observation.pt"))
        w.fingerprints["x_obs"] = d
        w.body = {"mode": cfg.observation_mode, "conditioning": mf.conditioning_block(cfg),
                  "x_obs_digest": d, "T_obs_cell": 1.0, "n_obs": 4, "forcing_vals": {},
                  "chi_obs_freqs": None, "source": {"kind": "simulated"}}
    return w


def test_load_observation_refuses_a_payload_that_disagrees_with_its_manifest(store):
    """The two guards AFTER ``torch.load``, each in isolation.

    Everything above them compares the MANIFEST -- the config's model, parameter order, mode, width and
    chi layout against what the manifest declares -- so a payload that is not the payload the manifest
    describes is invisible to all of them. The two are ordered: the digest first (the bytes are not the
    bytes), then the width (the shape is not the shape). Reaching the second therefore needs a row that
    hashes to what the manifest records, which is why the narrow artifact is written with its own
    digest rather than corrupted after the fact.

    The width guard carries ``field="observation"``, matching the Refusal above it; the digest guard
    carries none. That asymmetry was chosen on purpose, and pinning it is what makes changing it
    deliberate.
    """
    cfg = _nad_cfg()                                      # master.txt declares a drive -> forced mode
    W = int(mf.conditioning_block(cfg)["width"])
    _obs_artifact(store, cfg, name="intact", x_obs=torch.zeros(1, W, dtype=torch.float64))
    good = store.load_observation(cfg, "intact")
    assert good.width == W and int(good.x_obs.shape[-1]) == W, "the control leg: an intact artifact loads"

    # (1) the DIGEST guard. The manifest is untouched and the row on disk is the RIGHT width, so the
    # width guard below cannot be what fires -- only the bytes changed.
    payload = store.path("observation", "intact") / "observation.pt"
    torch.save({"x_obs": torch.ones(1, W, dtype=torch.float64),
                "obs_data": torch.zeros(1, 4, dtype=torch.float64),
                "t_dim": torch.zeros(1, 4, dtype=torch.float64)}, str(payload))
    with pytest.raises(st.StoreError, match="does not hash to the manifest's digest") as e:
        store.load_observation(cfg, "intact")
    assert "the artifact is inconsistent" in str(e.value) and "intact" in str(e.value)
    assert e.value.field is None, "no control answers 'the bytes on disk changed'"

    # (2) the WIDTH guard, reachable only once the digest agrees.
    _obs_artifact(store, cfg, name="narrow", x_obs=torch.zeros(1, W - 1, dtype=torch.float64))
    with pytest.raises(st.StoreError, match=f"holds a {W - 1}-wide conditioning row") as e:
        store.load_observation(cfg, "narrow")
    assert f"manifest declares {W}" in str(e.value)
    assert "compared the MANIFEST, not this row" in str(e.value)
    assert e.value.field == "observation", "the same key as the width Refusal above it"
    assert isinstance(e.value, Refusal), "a StoreError is a Refusal: the front ends route it as one"


# ── a name taken while a run goes on ─────────────────────────────────────────────────────────────────
# Three kinds are written at the end of a spend -- a prior after its sweep, a posterior after its training,
# an observation after its simulation -- so another record of the kind (another window, the command line)
# can take the name meanwhile, after the stage's entry found it free. Asked to, the write then saves the
# record without the name rather than lose the spend; the window asks, the command line never does.


def test_a_name_taken_during_the_run_is_refused_or_dropped_as_asked(store):
    """By default the write refuses a name another record of the kind holds, as every stage's entry
    does. Asked to drop it, it makes the record without a name, saved under its id with the note it was
    given (once its name is gone, the note is what says what the record is), and says so in one warning
    naming the name, the kind and the id; a name that is no name at all is still refused, a free one is
    kept, and nothing is said. The choice is the calling code's, never a person's, so one it does not know
    is refused with no field to name; and a record written as its run goes holds its name from its first
    moment, so dropping that name at its end is refused too."""
    import warnings
    from core.refusals import PreflightWarning
    held = _make(store, "posterior", name="taken", body=_post_body())
    for asked in ({}, {"if_name_taken": "refuse"}):
        with pytest.raises(st.StoreError, match="already exists") as refused:
            store.create("posterior", None, name="taken", **asked)
        assert refused.value.field == "name", asked
    with pytest.warns(PreflightWarning) as said:
        w = store.create("posterior", None, name="taken", note="the long training", if_name_taken="unnamed")
    assert [str(x.message) for x in said] == [
        f"the name 'taken' was taken by another posterior while this run was going, so this posterior is saved "
        f"without a name, under its id {w.id}; it can be named afterwards."]
    with w:
        w.body = _post_body()
        w.payload("results.json").write_text("{}", encoding="utf-8")
    assert (w.name, w.dir.name) == ("", f"_unnamed__{w.id}")
    assert store.get("posterior", w.id).name == "" and store.get("posterior", "taken").id == held.id
    assert store.get("posterior", w.id).note == "the long training"
    for bad, why in (("no spaces", "bad artifact name"), (held.id, "shaped like an artifact id")):
        with pytest.raises(st.StoreError, match=why) as refused:
            store.create("posterior", None, name=bad, if_name_taken="unnamed")
        assert refused.value.field == "name", bad
    with warnings.catch_warnings(record=True) as quiet:
        warnings.simplefilter("always")
        free = store.create("posterior", None, name="free", if_name_taken="unnamed")
    assert free.name == "free" and [x for x in quiet if issubclass(x.category, PreflightWarning)] == []
    for kind, value, words in (
            ("posterior", "later", "if_name_taken must be 'refuse' or 'unnamed', not 'later'"),):
        with pytest.raises(st.StoreError) as refused:
            store.create(kind, None, if_name_taken=value)
        assert (str(refused.value), refused.value.field) == (words, None), kind


def test_a_diagnostic_loads_without_a_config_and_blocks_deleting_what_it_names(store):
    """The whole contract of the diagnostic kind, which the window still reads as an earlier PRISM wrote it: its own
    directory and manifest body; a loader that takes a ref and NOTHING else, because there is no config to verify a
    measurement against and nothing is ever trained from one; and, because ``dependents`` walks every kind, the
    artifacts it names cannot be deleted out from under it without ``force``."""
    import inspect

    from core.artifacts import LoadedDiagnostic
    from core.artifacts.store import StoreError
    cfg = _nad_cfg()
    post = _posterior_artifact(store, cfg, name="p")
    with store.create("diagnostic", cfg, name="sbc_rep") as w:   # as the repeated calibration wrote one
        w.parents = {"posterior": post.id}
        w.config.update({"repeats": 2})
        w.body = {"diagnostic": "sbc", "variant": "k4", "settings": {"repeats": 2},
                  "results": {"n_valid": 8, "accepted": []}}

    assert store.kind_dir("diagnostic") == store.root / "diagnostics"
    assert w.dir.parent.name == "diagnostics" and w.dir.name == f"sbc_rep__{w.id}"

    assert list(inspect.signature(store.load_diagnostic).parameters) == ["ref"], \
        "load_diagnostic takes a ref only: no cfg to check against, no Accept to pass"
    d = store.load_diagnostic("sbc_rep")
    assert isinstance(d, LoadedDiagnostic) and d.kind == "diagnostic" and d.id == w.id
    assert (d.diagnostic, d.variant) == ("sbc", "k4")
    assert d.settings == {"repeats": 2} and d.results == {"n_valid": 8, "accepted": []}
    assert store.load_diagnostic(w.id).id == w.id                 # by id as well as by name
    with pytest.raises(StoreError, match="no complete diagnostic"):
        store.load_diagnostic("nope")

    assert store.dependents("posterior", post.id) == [("diagnostic", w.id, "sbc_rep")]
    with pytest.raises(StoreError, match="diagnostic sbc_rep"):
        store.delete("posterior", post.id)
    store.delete("posterior", post.id, force=True)
    assert store.load_diagnostic("sbc_rep").id == w.id            # the measurement itself survives
