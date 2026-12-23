"""Every record keeps a copy of the input files it was made from, beside its manifest (core/artifacts/copies.py).

Every file here is a copy of the suites' own, in a folder of the test's: a test edits it, or saves its model again, as a
person would.
"""
import hashlib
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry
from core.artifacts import ArtifactStore, copies, render_manifest, used
from core.SBI import set_average, set_inference, set_records
from core.SBI.set_fit_state import DESIGN, SetFitSession
from core.SBI.set_inference import GivenRecording
from tests._fixtures import TYPED_MODEL, _prior_artifact, one_variable_set_posterior, write_diagnostic

MODEL_FILE = f"{TYPED_MODEL}.json"


# ── a model of the test's own ────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def own(tmp_path, monkeypatch):
    """The hair bundle's folder copied into a folder of models of the test's own and registered from there, and a store:
    its ``folder``, the ``store``, and ``cfg()``, a configuration of it on its tier 1 ranges."""
    theirs = config.model_folder(TYPED_MODEL)
    monkeypatch.setattr(config, "RESOURCES_ROOT", tmp_path / "inputs")
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "inputs" / "Models")
    folder = config.model_folder(TYPED_MODEL)
    for file in theirs.rglob("*"):
        if file.is_file():
            to = folder / file.relative_to(theirs)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(file.read_bytes())
    before = registry.get(TYPED_MODEL)
    registry.load_user_models()

    def cfg(bounds: str = "master_tier1.txt", **how):
        hw = config.DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=8)
        return cli.make_sim_config(TYPED_MODEL, list(registry.get(TYPED_MODEL).labels),
                                   registry.state_dep_drift(TYPED_MODEL), str(config.bounds_folder(TYPED_MODEL) / bounds),
                                   hw=hw, **how)

    try:
        yield SimpleNamespace(folder=folder, store=ArtifactStore(tmp_path / "Artifacts"), cfg=cfg)
    finally:
        registry.unregister(TYPED_MODEL)
        if before is not None:
            registry.register(before)


def _changed(own, edit, *, units: "str | None" = None) -> None:
    """The model's file as ``edit`` leaves what it holds, ``units`` in its units file when given, and the model registered
    again: what a person's own hand on the two files comes to at PRISM's next start."""
    file = own.folder / MODEL_FILE
    doc = json.loads(file.read_text(encoding="utf-8"))
    edit(doc)
    file.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if units is not None:
        (own.folder / "units.txt").write_text(f"# Units\n{units}\n", encoding="utf-8")
    registry.load_user_models()
    assert registry.load_errors == []


def _experiment(name: str = "development"):
    return experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / f"{name}.json")


def _kept_training(store, cfg, *, passes: int = 1) -> SetFitSession:
    """A kept training as the set trainer keeps one: its session, ``passes`` passes saved, its lock held still."""
    identity = {"design": DESIGN, "prior": "p", "family": {}, "sets": [], "simulator": "s", "clock": "c", "code": {},
                "libraries": {}, "kernel": {}}
    from core.artifacts import manifest
    session = SetFitSession(store, identity=identity, region=None, posterior_name="post", note="", cfg=cfg,
                            config=manifest.config_from_cfg(cfg), parents={}, fingerprints={})
    for n in range(1, passes + 1):
        session.save_pass(_pass(n))
    return session


def _pass(n: int):
    return lambda: ({"passes": n, "summary": {"validation_loss": [1.0 / k for k in range(1, n + 1)]}},
                    {"started": time.time(), "settings": {"seed": 1}, "network": "net"})


def _recordings(folder: Path) -> list:
    """Two recordings of 1 s of the experiment, a spontaneous one and one at its tone, as files."""
    given = []
    for name, condition in (("quiet", None), ("tone", "tone")):
        path = folder / f"{name}.npy"
        np.save(path, 3.0 + np.random.default_rng(len(given)).normal(0.0, 0.5, 1000))
        given.append(GivenRecording(str(path), condition, 0.001))
    return given


def _held(store, kind: str, ident: str) -> dict:
    """The copies the record holds, by what each is of: its file's name there and its bytes; each named beside the file's
    path and digest, and counted among the payloads by that digest."""
    m, folder, held = store.get(kind, ident), store.path(kind, ident), {}
    for key, entry in m.inputs.items():
        if isinstance(entry, dict):
            data = (folder / entry["copy"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == entry["sha256"] == m.payloads[entry["copy"]], (kind, key)
            held[key] = (entry["copy"], data)
    return held


# ── what each record keeps ───────────────────────────────────────────────────────────────────────────────────────────
def test_every_kind_of_record_keeps_the_files_it_was_made_from(own, tmp_path):
    """A prior, a kept training, the posterior it becomes, an observation, an inference and a check each hold the model
    file, the bounds file and the units file they were made from, and each stage that was handed an experiment read from
    its file holds that file too: plain files under their own names, named in the record beside the path and the digest,
    and counted among its files. The record's model is named as it always was."""
    cfg, store, experiment = own.cfg(), own.store, _experiment()
    theirs = {key: (Path(path).name, Path(path).read_bytes()) for key, path in (
        ("model_file", own.folder / MODEL_FILE), ("bounds", own.folder / "bounds" / "master_tier1.txt"),
        ("units", own.folder / "units.txt"), ("experiment", own.folder / "experiments" / "development.json"))}
    without = {key: held for key, held in theirs.items() if key != "experiment"}

    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    assert _held(store, "prior", prior.id) == without
    assert store.get("prior", prior.id).inputs["model"] == TYPED_MODEL
    session = _kept_training(store, cfg.keeping(experiment), passes=2)
    assert _held(store, "fit", session.id) == theirs
    posterior = one_variable_set_posterior(store, cfg, prior)
    assert _held(store, "posterior", posterior.id) == theirs
    folder = {path.name for path in store.path("posterior", posterior.id).iterdir()}
    assert {MODEL_FILE, "master_tier1.txt", "units.txt", "development.json"} <= folder, folder

    inference = set_inference.infer_sets(cfg, posterior, _experiment(), _recordings(tmp_path), n_samples=4, store=store)
    assert _held(store, "inference", inference.id) == theirs
    assert _held(store, "observation", inference.manifest.parents["observation"]) == theirs
    average = set_average.average_sets(cfg, [posterior.id, one_variable_set_posterior(store, cfg, prior, name="two",
                                                                                      seed=8).id], store=store)
    assert _held(store, "posterior", average.id) == without
    check = write_diagnostic(store, cfg, diagnostic="sets", variant="step",
                             parents={"posterior": posterior.id, "prior": prior.id})
    assert _held(store, "diagnostic", check) == without
    cli.load_and_validate_gt(cfg, str(own.folder / "cells" / "master_spont_tier1.txt"))
    check = write_diagnostic(store, cfg, diagnostic="sets", variant="step",
                             parents={"posterior": posterior.id, "prior": prior.id})
    assert _held(store, "diagnostic", check)["cell"] == (
        "master_spont_tier1.txt", (own.folder / "cells" / "master_spont_tier1.txt").read_bytes())
    session.stopped(KeyboardInterrupt())


def test_the_posterior_takes_the_files_its_kept_training_held(own):
    """A training kept, its files edited, and resumed another day in a configuration that reads them anew: the posterior
    holds the files the training was begun with, as its kept record held them. What that record lacks, its files gone or
    changed since, is the configuration's."""
    experiment, store = _experiment(), own.store
    first = own.cfg()
    prior = store.load_prior(first, _prior_artifact(store, first, name="p").id)
    session = _kept_training(store, first.keeping(experiment))
    begun = _held(store, "fit", session.id)
    for name in ("bounds/master_tier1.txt", "units.txt"):
        with open(own.folder / name, "a", encoding="utf-8") as file:
            file.write("\n# a note written since\n")
    later = own.cfg()
    assert later.input_copies["bounds"][1] != begun["bounds"][1]

    def written(name: str) -> dict:
        shape = one_variable_set_posterior(store, later, prior, name=name, training={"fit_id": session.id})
        return _held(store, "posterior", shape.id)

    assert written("one") == begun
    (store.path("fit", session.id) / "units.txt").write_text("# Units\nm s\n", encoding="utf-8")
    assert written("two") == {**begun, "units": ("units.txt", later.input_copies["units"][1])}
    session.stopped(KeyboardInterrupt())


def test_a_copy_is_the_file_as_it_was_read(own, monkeypatch):
    """Each file is read once: what a record keeps are the bytes its values were read from, though the file was edited, or
    taken away, before the record was written, and the digest it records is theirs."""
    paths = {"model": own.folder / MODEL_FILE, "bounds": own.folder / "bounds" / "master_tier1.txt",
             "units": own.folder / "units.txt", "cell": own.folder / "cells" / "master_spont_tier1.txt"}
    held = {key: path.read_bytes() for key, path in paths.items()}
    read, whole = [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: (read.append(path), whole(path))[1])
    cfg = own.cfg()
    cli.load_and_validate_gt(cfg, str(paths["cell"]))
    monkeypatch.undo()
    assert sorted(map(str, read)) == sorted(str(paths[key]) for key in ("bounds", "units", "cell"))
    assert cfg.input_copies == {key: (paths[key].name, data) for key, data in held.items()}
    paths["bounds"].write_text("not a bounds file", encoding="utf-8")
    paths["units"].write_text("# Units\nm s N\n", encoding="utf-8")
    paths["model"].write_text("{}", encoding="utf-8")
    paths["cell"].unlink()
    check = write_diagnostic(own.store, cfg, diagnostic="sets", variant="step")
    assert {key: data for key, (_name, data) in _held(own.store, "diagnostic", check).items()} == {
        "model_file": held["model"], "bounds": held["bounds"], "units": held["units"], "cell": held["cell"]}
    cfg.clear_ground_truth()
    assert "cell" not in cfg.input_copies and "cell" not in cfg.sources


def test_files_of_one_name_are_told_apart(own):
    """Two files of one name, as the ranges, the cell and the experiment of a model saved in the window often have, are
    each kept, under the name with what it is after it; so is one that has the name of a file of the record's own, case
    aside, since Windows sees the two as one."""
    assert copies.names_for({"model_file": "M.json", "bounds": "default.json", "units": "units.json",
                             "cell": "Default.json", "experiment": "default.json"}) == {
        "model_file": "M.json", "bounds": "default-bounds.json", "units": "units.json", "cell": "Default-cell.json",
        "experiment": "default-experiment.json"}
    assert copies.names_for({"bounds": "RESULTS.json", "cell": "results-bounds.json", "experiment": "manifest.json",
                             "experiment_2": "log.txt"}, taken=("results.json",)) == {
        "bounds": "RESULTS-bounds-2.json", "cell": "results-bounds.json", "experiment": "manifest-experiment.json",
        "experiment_2": "log-experiment.txt"}
    for folder in ("bounds", "cells"):
        name = "master_tier1.txt" if folder == "bounds" else "master_spont_tier1.txt"
        (own.folder / folder / "results.txt").write_bytes((own.folder / folder / name).read_bytes())
    cfg = own.cfg("results.txt")
    cli.load_and_validate_gt(cfg, str(own.folder / "cells" / "results.txt"))
    held = _held(own.store, "diagnostic", write_diagnostic(own.store, cfg, diagnostic="sets", variant="step"))
    assert (held["bounds"][0], held["cell"][0]) == ("results-bounds.txt", "results-cell.txt")


def test_an_experiment_changed_in_the_program_keeps_no_file(own):
    """The experiment's file is kept for the very experiment that was read from it. One changed since, or made and never a
    file, has none: its record holds its text as it always did, and no file that says otherwise."""
    from dataclasses import replace
    read = _experiment()
    assert read.file == (str(own.folder / "experiments" / "development.json"),
                         (own.folder / "experiments" / "development.json").read_bytes())
    other = replace(read, about="another")
    assert other.file is None and read == replace(other, about=read.about)
    cfg = own.cfg()
    assert cfg.keeping(other).input_copies == cfg.input_copies and "experiment" not in cfg.sources
    kept = cfg.keeping(read, _experiment("bench"), read)
    assert [kept.input_copies[key][0] for key in ("experiment", "experiment_2")] == ["development.json", "bench.json"]
    assert "experiment_3" not in kept.input_copies and "experiment" not in cfg.input_copies, "the caller's was changed"
    assert "experiment_2" not in kept.keeping(read).input_copies and kept.keeping() is kept


def test_a_run_that_reads_an_experiment_names_it_whatever_it_is_handed_to(own):
    """A stage is handed its experiment beside its configuration: the copy of the configuration the run works on names the
    experiment's file among its inputs, and the caller's own configuration stays as it was."""
    from core.runs import public_entry

    @public_entry
    def stage(cfg, _prior, design=None):
        return cfg

    cfg, experiment = own.cfg(), _experiment()
    for held in (stage(cfg, None, experiment), stage(cfg, None, design=experiment), stage(cfg=cfg, _prior=experiment)):
        assert held.input_copies["experiment"] == ("development.json", experiment.file[1])
    assert "experiment" not in stage(cfg, None).input_copies and "experiment" not in cfg.input_copies


# ── a record without them, and a copy that is not there or not as it was ───────────────────────────────────────────────
def _without_copies(store, kind: str, ident: str) -> None:
    """The record as a PRISM before the copies wrote it: no copy, and none named."""
    folder = store.path(kind, ident)
    document = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    inputs = document["inputs"]
    for key in [key for key, entry in inputs.items() if isinstance(entry, dict)]:
        name = inputs[key].pop("copy")
        document["payloads"].pop(name)
        (folder / name).unlink()
        if key not in ("bounds", "units", "cell"):
            del inputs[key]
    (folder / "manifest.json").write_text(json.dumps(document), encoding="utf-8")


def _trained(own):
    """A prior, a posterior and the average of two, of the model as its folder stands."""
    cfg, store = own.cfg(), own.store
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    one, two = (one_variable_set_posterior(store, cfg, prior, name=name, seed=seed) for name, seed in (("a", 7), ("b", 8)))
    return prior, one, set_average.average_sets(cfg, [one.id, two.id], name="avg", store=store)


def test_a_record_without_copies_loads_as_it_did(own):
    """A record made before copies were kept has none: it loads, lists and reads as it did, for a model edited since as
    well, since nothing says what it was made with; and it counts as a use of the model of its name."""
    prior, one, average = _trained(own)
    for record in (prior, one, average):
        _without_copies(own.store, record.kind, record.id)
    _without_copies(own.store, "posterior", "b")
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    cfg = own.cfg()
    assert own.store.load_prior(cfg, prior.id).id == prior.id
    assert len(set_records.load_set_posterior(own.store, cfg, average.id).members) == 2
    assert {use.id for use in used.records_of_model(TYPED_MODEL, store=own.store)} >= {prior.id, one.id, average.id}
    text = render_manifest(own.store.get("prior", prior.id), own.store.path("prior", prior.id))
    assert "master_tier1.txt" in text and "kept" not in text.split("Inputs")[1].split("Parents")[0], text


def test_a_copy_that_cannot_be_written_never_loses_the_run(own, monkeypatch, caplog):
    """A copy that cannot be written is a line in the log and a gap named in the record, which is written whole all the
    same, with its other copies, for a record written at a run's end and for a training kept at every pass; and it loads,
    its model told by its name as a record's without copies is."""
    from core import runs
    cfg, store, whole = own.cfg(), own.store, Path.write_bytes

    def refuses(path, data):
        if path.name == MODEL_FILE:
            whole(path, data[:10])
            raise OSError(28, "No space left on device")
        return whole(path, data)

    monkeypatch.setattr(Path, "write_bytes", refuses)
    with pytest.warns(UserWarning, match=f"{MODEL_FILE}.*No space left"), runs.capture_run() as run_log:
        prior = _prior_artifact(store, cfg, name="p").id
    caplog.set_level(logging.INFO, logger="core")
    session = _kept_training(store, cfg, passes=2)
    said = [r.getMessage() for r in caplog.records if MODEL_FILE in r.getMessage()]
    assert len(said) == 1 and "No space left" in said[0], said
    session.stopped(KeyboardInterrupt())
    for kind, ident in (("prior", prior), ("fit", session.id)):
        m, folder = store.get(kind, ident), store.path(kind, ident)
        assert m.inputs["model_file"]["copy"] is None and len(m.inputs["model_file"]["sha256"]) == 64
        assert m.inputs["bounds"]["copy"] == "master_tier1.txt" and MODEL_FILE not in m.payloads
        assert not (folder / MODEL_FILE).exists() and (folder / "master_tier1.txt").is_file()
        assert "no copy of this file is kept" in render_manifest(m)
    assert MODEL_FILE in run_log.text() and "No space left" in (store.path("prior", prior) / "log.txt").read_text("utf-8")
    monkeypatch.undo()


def test_a_changed_copy_is_told(own):
    """A copy changed or taken away since it was written is told where its record is read out."""
    prior, _one, _average = _trained(own)
    folder = own.store.path("prior", prior.id)
    m = own.store.get("prior", prior.id)
    assert copies.changed(folder, m) == {} and "since" not in render_manifest(m, folder)
    kept = (folder / MODEL_FILE).read_bytes()
    (folder / MODEL_FILE).write_bytes(kept + b"\n")
    (folder / "units.txt").unlink()
    assert copies.changed(folder, m) == {MODEL_FILE: "changed since", "units.txt": "gone since"}
    text = render_manifest(m, folder)
    assert f"{MODEL_FILE}, changed since" in text and "units.txt, gone since" in text, text
