"""Every record keeps a copy of the input files it was made from, beside its manifest (core/artifacts/copies.py); and a
prior or a posterior is refused for a model whose equations or units have changed since (model_store.differs).

Every file here is a copy of the suites' own, in a folder of the test's: a test edits it, or saves its model again, as a
person would.
"""
import ast
import hashlib
import json
import logging
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry
from core.artifacts import ArtifactStore, copies, provenance, render_manifest, used
from core.Helpers import model_store
from core.refusals import Refusal
from core.SBI import (set_average, set_calibration, set_inference, set_pass_rule, set_prior, set_records, set_report,
                      set_rounds, set_training)
from core.SBI.set_fit_state import DESIGN, SetFitSession
from core.SBI.set_inference import GivenRecording
from tests._fixtures import TYPED_MODEL, _prior_artifact, one_variable_set_posterior, sets_draft, write_diagnostic

REPO = Path(__file__).resolve().parents[1]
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


def test_a_run_names_the_model_file_it_simulates(own):
    """A model may be saved again after a configuration was built on it: the copy a run works on names the model's file as
    it is registered at the run's start, which is the one the run simulates, and the caller's stays as it was built."""
    cfg = own.cfg()
    was = cfg.input_copies["model"]
    _changed(own, lambda doc: doc["params"]["k"].update(value=1.0))
    now = (own.folder / MODEL_FILE).read_bytes()
    held = cfg.copy_for_run()
    assert held.input_copies["model"] == (MODEL_FILE, now) != was and cfg.input_copies["model"] == was
    assert Path(held.sources["model"]) == own.folder / MODEL_FILE


#: A prior's build at the smallest sizes that still find a mixture, on the processor.
_SMALL = dict(global_batch_size=64, local_batch_size=32, num_iterations=2, n_max=150, step=0.01, min_cluster_size=5,
              min_samples=2, stability_units=5.0, seed=1)


def _drafted(own, experiment: str):
    """The configuration the window's second step builds for a draft of the model trained for ``experiment``."""
    return sets_draft(experiment=experiment).make_config(str(own.folder / "bounds" / "master_tier1.txt"),
                                                         hw=config.cpu_device())


def test_a_prior_keeps_the_experiment_its_frame_interval_came_from(own):
    """A prior built in the window is screened at the frames of the experiment the draft trains for: its record keeps that
    experiment's file as it was read then, whatever became of it before the build. One built where no experiment was read,
    as from the command line, or at another experiment's frames since, names none."""
    file = own.folder / "experiments" / "bench.json"
    was = file.read_bytes()
    cfg = _drafted(own, "bench")
    file.write_bytes(was + b"\n")
    built = set_prior.build_set_prior(cfg, store=own.store, **_SMALL)
    held = _held(own.store, "prior", built.id)
    assert held["experiment"] == ("bench.json", was) and set(held) == {"model_file", "bounds", "units", "experiment"}
    assert built.manifest.inputs["experiment"]["path"].endswith("experiments/bench.json")
    other = _drafted(own, "bench").at_frame_interval(cfg.frame_interval / 2)
    for without in (own.cfg(), _drafted(own, ""), other):
        built = set_prior.build_set_prior(without, store=own.store, **_SMALL)
        assert set(_held(own.store, "prior", built.id)) == {"model_file", "bounds", "units"}


def test_no_record_but_the_prior_keeps_the_experiment_the_prior_was_built_for(own, tmp_path):
    """The window hands every later stage the configuration its prior was built on. A stage that is handed an experiment
    keeps that one alone, and one that is handed none keeps none: only the prior's own record names the one it was built
    for."""
    cfg, store = _drafted(own, "bench"), own.store
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    one, two = (one_variable_set_posterior(store, cfg, prior, name=name, seed=seed) for name, seed in (("a", 7), ("b", 8)))
    made = set_inference.infer_sets(cfg, one, _experiment(), _recordings(tmp_path), n_samples=4, store=store)
    for kind, ident in (("posterior", one.id), ("inference", made.id), ("observation", made.manifest.parents["observation"])):
        held = _held(store, kind, ident)
        assert held["experiment"][0] == "development.json" and "experiment_2" not in held, (kind, held.keys())
    average = set_average.average_sets(cfg, [one.id, two.id], store=store)
    check = write_diagnostic(store, cfg, diagnostic="sets", variant="step",
                             parents={"posterior": one.id, "prior": prior.id})
    for kind, ident in (("posterior", average.id), ("diagnostic", check)):
        assert set(_held(store, kind, ident)) == {"model_file", "bounds", "units"}, kind


def test_the_pass_rule_and_the_report_keep_each_experiment_they_read_at(own, monkeypatch):
    """The pass rule reads a posterior at several experiments, and the identifiability report at those it is given: each
    record holds the file of every one, under its own name, beside the model's, the bounds' and the units'."""
    from tests.test_set_pass_rule import _SMALL as RULE, _Checks
    cfg, store = own.cfg(), own.store
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior = one_variable_set_posterior(store, cfg, prior)
    _Checks(SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=_experiment())).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, posterior, store=store, **RULE)
    names = {"model_file": MODEL_FILE, "bounds": "master_tier1.txt", "units": "units.txt"}

    def experiments_of(record) -> set:
        held = _held(store, "diagnostic", record.id)
        assert {key: name for key, (name, _data) in held.items() if not key.startswith("experiment")} == names
        found = {name for key, (name, _data) in held.items() if key.startswith("experiment")}
        assert all(data == (own.folder / "experiments" / name).read_bytes() for key, (name, data) in held.items()
                   if key.startswith("experiment"))
        return found

    assert experiments_of(rule) == {f"{name}.json" for name in set_pass_rule.DESIGNS}
    from tests.test_set_report import _SMALL as REPORT, _simulated
    monkeypatch.setattr(set_calibration, "simulated_observations",
                        lambda c, one, before, designs, **how: _simulated(c, one, before, designs, **how))
    report = set_report.report_sets(cfg, posterior, designs=("bench", "largest"), store=store, **REPORT)
    assert experiments_of(report) == {"bench.json", "largest.json"}


# ── the model a result was made with ─────────────────────────────────────────────────────────────────────────────────
def _trained(own):
    """A prior, a posterior and the average of two, of the model as its folder stands."""
    cfg, store = own.cfg(), own.store
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    one, two = (one_variable_set_posterior(store, cfg, prior, name=name, seed=seed) for name, seed in (("a", 7), ("b", 8)))
    return prior, one, set_average.average_sets(cfg, [one.id, two.id], name="avg", store=store)


def test_a_model_with_another_equation_is_refused_by_name(own):
    """A prior, a posterior and an average made with a model whose equation has changed since are each refused, under their
    own field: which record it is, what differs, and where the model it was made with is kept. Put back, they load."""
    prior, one, average = _trained(own)
    file = own.folder / MODEL_FILE
    held = file.read_bytes()
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    cfg = own.cfg()
    for record, field, what, load in (
            (prior, "prior", "prior", lambda: own.store.load_prior(cfg, prior.id)),
            (one, "posterior", "posterior", lambda: set_records.load_set_posterior(own.store, cfg, "a")),
            (average, "posterior", "posterior", lambda: set_records.load_set_posterior(own.store, cfg, "avg"))):
        with pytest.raises(Refusal) as refused:
            load()
        said = str(refused.value)
        assert refused.value.field == field and f"'{record.name}'" in said, said
        assert f"its equation for x is not the one this {what} was made with" in said, said
        assert str(own.store.path(record.kind, record.id)) in said and MODEL_FILE in said, said
    file.write_bytes(held)
    registry.load_user_models()
    cfg = own.cfg()
    assert own.store.load_prior(cfg, prior.id).id == prior.id
    assert len(set_records.load_set_posterior(own.store, cfg, "avg").members) == 2


def test_a_member_of_an_average_made_with_another_equation_is_refused(own):
    """An average is read through its trainings: one of them made with another equation refuses it, though the average's
    own copy is the model's, and names that training."""
    prior, one, average = _trained(own)
    folder = own.store.path("posterior", one.id)
    document = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    doc = json.loads((folder / MODEL_FILE).read_text(encoding="utf-8"))
    doc["variables"][1]["drift"] = "0"
    del doc["params"]["f_max"], doc["params"]["s"]
    data = json.dumps(doc).encode("utf-8")
    (folder / MODEL_FILE).write_bytes(data)
    document["payloads"][MODEL_FILE] = document["inputs"]["model_file"]["sha256"] = hashlib.sha256(data).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(Refusal, match="its equation for xa is not the one this posterior was made with") as refused:
        set_records.load_set_posterior(own.store, own.cfg(), "avg")
    assert refused.value.field == "posterior" and "'a'" in str(refused.value)


@pytest.mark.parametrize("units", ["units.txt", "lab.json"])
def test_the_import_a_refusal_describes_is_an_import_that_works(own, tmp_path, units):
    """The model a record was made with can be had again beside the one in use, as a model of another name, and the refusal
    says how: a folder built as its words say, from the files the record keeps and no other, is one an import takes. The
    units file goes there under the name an import looks for, whatever the one the record was made with was called."""
    from core.Helpers import input_files, model_import
    given = {}
    if units != "units.txt":
        given = {"units_override": str(tmp_path / units)}
        (tmp_path / units).write_text(input_files.units_text(("nm", "ms", "pN", "kHz")), encoding="utf-8")
    cfg = own.cfg(**given)
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg.keeping(_experiment()), name="p").id)
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    with pytest.raises(Refusal) as refused:
        own.store.load_prior(own.cfg(**given), prior.id)
    said = str(refused.value)
    how = re.search(r"put it in a folder with the record's units file, (\S+),(?: under the name (\S+),)? a folder named "
                    r"bounds that holds the record's bounds file, (\S+), and a folder named experiments that holds the "
                    r"experiment it was made for, (\S+), with the new name written in it too\.$", said)
    assert how and how[1] == units and how[2] == (None if units == "units.txt" else "units.json"), said
    record, folder = own.store.path("prior", prior.id), tmp_path / "made as it says"
    (folder / "bounds").mkdir(parents=True)
    (folder / "experiments").mkdir()
    made_for = json.loads((record / how[4]).read_text(encoding="utf-8"))
    (folder / "experiments" / how[4]).write_text(json.dumps({**made_for, "model": "EARLIERSPRING"}), encoding="utf-8")
    doc = json.loads((record / MODEL_FILE).read_text(encoding="utf-8"))
    (folder / "EARLIERSPRING.json").write_text(json.dumps({**doc, "name": "EARLIERSPRING"}), encoding="utf-8")
    (folder / (how[2] or how[1])).write_bytes((record / how[1]).read_bytes())
    (folder / "bounds" / how[3]).write_bytes((record / how[3]).read_bytes())
    found = model_import.read_folder(folder)
    assert (found.name, found.left_out) == ("EARLIERSPRING", ()), found


def test_the_refusal_names_each_experiment_under_the_name_its_file_had(own):
    """A record made at several experiments keeps each, and one whose file had the name of another file of the record's keeps
    it under a longer one: the refusal names them all, and says under which name the one has to go."""
    from core.artifacts.copies import _beside_it
    entry = {"path": "Models/m/experiments/default.json", "sha256": "0", "copy": "default-experiment.json"}
    inputs = {"units": {"path": "Models/m/units.txt", "sha256": "0", "copy": "units.txt"},
              "bounds": {"path": "Models/m/bounds/default.json", "sha256": "0", "copy": "default-bounds.json"},
              "experiment": entry, "experiment_2": {**entry, "path": "Models/m/experiments/bench.json", "copy": "bench.json"}}
    held = "the record's units file, units.txt, a folder named bounds that holds the record's bounds file, default-bounds.json, "
    assert _beside_it(SimpleNamespace(inputs=inputs), {}) == held + (
        "and a folder named experiments that holds the experiments it was made for, default-experiment.json under the name "
        "default.json and bench.json, with the new name written in each too")
    assert _beside_it(SimpleNamespace(inputs=inputs), {"bench.json": "gone since"}) == held + (
        "and a folder named experiments that holds the experiment it was made for, default-experiment.json under the name "
        "default.json, with the new name written in it too")


def test_a_refusal_says_what_an_import_needs_that_the_record_does_not_keep(own):
    """A record made on limits typed by hand and units given as words keeps neither file, and one whose copies were taken
    away since has them no longer: the refusal says what each has to hold, and names none."""
    from core.Helpers import file_manager
    of_files = own.cfg()
    parts = file_manager.parse_bounds_file(str(own.folder / "bounds" / "master_tier1.txt"))[:3]
    typed = cli.make_sim_config(TYPED_MODEL, list(of_files.labels), of_files.state_dep_drift, bounds_dicts=parts,
                                units_override=("nm", "ms", "pN", "kHz"), hw=config.cpu_device())
    without = _prior_artifact(own.store, typed, name="typed")
    emptied = _prior_artifact(own.store, of_files, name="emptied")
    for name in ("units.txt", "master_tier1.txt"):
        (own.store.path("prior", emptied.id) / name).unlink()
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    for prior, cfg in ((without, typed), (emptied, own.cfg())):
        with pytest.raises(Refusal) as refused:
            own.store.load_prior(cfg, prior.id)
        assert str(refused.value).endswith(
            "put it in a folder with a units file, units.txt, that says what its numbers are in, and a folder named bounds "
            "that holds a bounds file, which gives each of its parameters two limits."), str(refused.value)


def _loaded(own, tmp_path):
    """A prior, a posterior, the average it is one of and an observation of the model as its folder stands, each in use:
    loaded, and handed to a stage from then on. And each stage that is handed them, by a name of its own: the call, on the
    processor, which every one of them but the inference refuses under the device, once it takes what it is handed."""
    prior, one, average = _trained(own)
    cfg, store, experiment = own.cfg(), own.store, _experiment()
    recordings = _recordings(tmp_path)
    made = set_inference.infer_sets(cfg, one, experiment, recordings, n_samples=4, store=store)
    observation = set_inference.load_set_observation(store, cfg, made.manifest.parents["observation"])
    kept = {"store": store, "device": "cpu"}

    def stages(posterior, prior=prior, observation=observation) -> dict:
        return {
            "training": lambda: set_average.train_averaged_sets(cfg, prior, experiment, seed=1, **kept),
            "one training": lambda: set_training.train_sets(cfg, prior, experiment, seed=1, **kept),
            "round": lambda: set_rounds.round_sets(cfg, posterior, prior, observation, seed=1, **kept),
            "inference": lambda: set_inference.infer_sets(cfg, posterior, experiment, recordings, n_samples=4, store=store),
            "calibration": lambda: set_calibration.calibrate_sets(cfg, posterior, experiment, **kept),
            "pass rule": lambda: set_pass_rule.pass_rule_sets(cfg, posterior, **kept)}

    return SimpleNamespace(cfg=cfg, prior=prior, one=one, average=average, observation=observation, stages=stages)


def _files(store) -> dict:
    """Every file under the store, with its bytes."""
    return {path: path.read_bytes() for path in Path(store.root).rglob("*") if path.is_file()}


def _goes_on(stages: dict) -> None:
    """Each stage takes what it is handed: the inference to its end, and each of the others to its refusal of the
    processor, which it makes for any record at all."""
    for stage, start in stages.items():
        if stage == "inference":
            assert start().kind == "inference"
            continue
        with pytest.raises(Refusal) as refused:
            start()
        assert refused.value.field == "device", (stage, str(refused.value))


def test_what_is_in_use_is_refused_once_its_model_has_changed(own, tmp_path):
    """A prior and a posterior loaded before the model's equation changed, and handed to a stage after: a training, a
    narrowing round, an inference, a calibration and the pass rule each refuse, under the record's own field, naming it and
    what differs, before anything else is looked at, and nothing is written."""
    held = _loaded(own, tmp_path)
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    before = _files(own.store)
    for posterior in (held.one, held.average):
        for stage, start in held.stages(posterior).items():
            record, what = (held.prior, "prior") if "training" in stage else (posterior, "posterior")
            with pytest.raises(Refusal) as refused:
                start()
            said = str(refused.value)
            assert refused.value.field == what and f"{what.capitalize()} '{record.name}'" in said, (stage, said)
            assert f"its equation for x is not the one this {what} was made with" in said, (stage, said)
    assert _files(own.store) == before


def test_each_record_a_stage_is_handed_is_held_to_the_model(own, tmp_path):
    """Each prior and posterior among what a stage is handed is looked at, not the first alone: the prior beside a parent
    posterior, a training of an average, and a posterior that would confirm a report's claims, which is refused under its
    own field. The posterior before each keeps no copy here, so that the record looked at is the one refused."""
    held = _loaded(own, tmp_path)
    for record in (held.one, held.average):
        _without_copies(own.store, record.kind, record.id)
    cfg = own.cfg()
    bare, average = (set_records.load_set_posterior(own.store, cfg, one.id) for one in (held.one, held.average))
    other = average.members[1]
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    kept = {"store": own.store, "device": "cpu"}
    for start, field, name in (
            (held.stages(bare)["round"], "prior", "p"), (held.stages(average)["calibration"], "posterior", "b"),
            (lambda: set_report.report_sets(cfg, bare, threshold=0.5, confirming=(other,), **kept), "confirm", "b")):
        with pytest.raises(Refusal, match="its equation for x is not the one") as refused:
            start()
        assert refused.value.field == field and f"'{name}' was made with" in str(refused.value), str(refused.value)


def test_what_is_in_use_goes_on_while_its_model_is_the_same(own, tmp_path, recwarn):
    """With the model's file the very one the records keep, a stage goes on as it did and reads none of their copies,
    which may be gone since they were loaded; so it does once the file says the same in other words, and for records that
    keep no copy whatever the model says now, as for a record of another model, which each stage refuses itself."""
    held = _loaded(own, tmp_path)
    kept = own.store.path("posterior", held.one.id) / MODEL_FILE
    data = kept.read_bytes()
    kept.unlink()
    _goes_on(held.stages(held.one))
    assert [str(one.message) for one in recwarn if "copies" in str(one.message)] == []
    kept.write_bytes(data)
    _changed(own, lambda doc: doc["params"]["k"].update(value=1.0))
    _goes_on(held.stages(held.average))
    for record in (held.prior, held.one, held.average):
        _without_copies(own.store, record.kind, record.id)
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    cfg = own.cfg()
    prior = own.store.load_prior(cfg, held.prior.id)
    posterior = set_records.load_set_posterior(own.store, cfg, held.one.id)
    _goes_on(held.stages(posterior, prior))


def test_a_training_pressed_on_a_prior_of_a_model_revised_since_is_refused_where_it_is_seen(own, tmp_path, monkeypatch):
    """A model deleted on Your own models and one of the same name imported in its place, revised, while a prior made with
    the first is in use: the page says so and "Start training" is greyed. A start pressed on a page that has not read it
    ends in the refusal's words, in a question a person sees and on the page after it, and nothing is trained or
    written."""
    pytest.importorskip("PySide6")
    from core.artifacts import use_store
    from core.gui import outdated
    from core.gui.run.controller import controller
    from core.gui.screens import models_screen
    from tests._fixtures import (all_asked, answer_chooser, build_window, choose, erased, forget_asked, install_config,
                                 install_draft, qt_app)
    from tests._runs import turn_until
    revised = tmp_path / "revised" / TYPED_MODEL.lower()
    shutil.copytree(own.folder, revised)
    doc = json.loads((revised / MODEL_FILE).read_text(encoding="utf-8"))
    doc["variables"][0]["drift"] = "-(x_gs + 2*k*x) + F"
    (revised / MODEL_FILE).write_text(json.dumps(doc), encoding="utf-8")
    trained = []

    def trains(*_args, **_kwargs):
        trained.append(True)
        raise RuntimeError("a training was started")

    monkeypatch.setattr(set_training, "fit_identity", trains)     # what every training works out first, of an average or not
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    monkeypatch.setattr(models_screen.recycle_bin, "move_to_recycle_bin", erased)
    app = qt_app()
    with use_store(own.store):
        window = build_window()
        screen = window.part("inference")
        cfg = own.cfg()
        prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
        install_draft(screen, sets_draft())
        install_config(screen, cfg)
        screen.session.inf_prior = prior
        screen.refresh_gates()
        models = window.part("models")
        choose(monkeypatch, other=True)
        models._delete_user_model(TYPED_MODEL)
        assert not own.folder.exists() and registry.get(TYPED_MODEL) is None
        answer_chooser(monkeypatch, str(revised))
        models._import_pressed()
        assert registry.get(TYPED_MODEL).variables[0]["drift"] == doc["variables"][0]["drift"]
        choose(monkeypatch, default=True)
        forget_asked()
        page = screen.posterior_panel
        page.show_view("training")
        page.names.name.setText("trained")
        page.read_facts()
        said = "its equation for x is not the one this prior was made with"
        assert screen.session.inf_prior is prior and not page.foot.main_button.isEnabled()
        assert page.foot.reason.text() == "Cannot start yet: the prior in use was made with another model."
        monkeypatch.setattr(outdated, "read", lambda _session: {})
        page.read_facts()
        assert page.foot.main_button.isEnabled(), page.foot.reason.text()
        page.foot.main_button.click()
        turn_until(app, lambda: not controller().is_live(), 30.0)
        told, = all_asked()
        assert f"Prior 'p' was made with the model {TYPED_MODEL} as it was then" in told.sentence, told.sentence
        assert said in told.sentence
        assert any(said in fact.sentence.plain_text() for fact in page.foot.facts.rows()), "the page says nothing of it"
        assert trained == [] and controller().status.outcome is None
        assert own.store.list("posterior") == own.store.list("fit") == []
        forget_asked()


def _read(own) -> tuple:
    """The model file of the test's folder and the words of its units file, as ``differs`` takes them."""
    from core.Helpers import file_manager
    return (own.folder / MODEL_FILE).read_bytes(), file_manager.parse_units_file(str(own.folder / "units.txt"))


#: Each part a simulation reads, changed: the edit of the model file, the units file's words where they change, and what
#: is said of it.
PARTS = {
    "rate": (lambda doc: doc["variables"][2].update(drift="(p - c)/tau^2"), None,
             "its equation for c is not the one it was made with"),
    "noise": (lambda doc: doc["variables"][0].update(D="2/(n*beta)"), None,
              "its noise for x is not the one it was made with"),
    "start": (lambda doc: doc["variables"][2].update(init=1), None, "c starts at 1 now and started at 0"),
    "start drawn": (lambda doc: doc["variables"][0]["init"].update(hi=5), None,
                    "x starts at a whole number from 0 to 5 now and started at a whole number from 0 to 9"),
    "start otherwise": (lambda doc: doc["variables"][1].update(init={"draw": "uniform", "lo": -1, "hi": 1}), None,
                        "xa starts anywhere from -1 to 1 now and started at a whole number from 0 to 9"),
    "named expression": (lambda doc: doc["intermediates"][0].update(expr="exp(delta_E)"), None,
                         "its named expression a is not the one it was made with"),
    "constant": (lambda doc: doc["constants"]["k_B"].update(value=2e-23), None,
                 "k_B is a constant of 2e-23 J/K now and was 1.380649e-23 J/K"),
    "drive's unit": (lambda doc: doc["entry_points"][0].update(unit="pN"), None,
                     "the drive F is given in pN now and was in N"),
    "scale's working": (lambda doc: doc["entry_points"][0]["derived"].update(expr="2*n*beta*k_B*T/x_scale"), None,
                        "the scale f_scale is not worked out as it was"),
    "length": (lambda doc: None, "um ms pN kHz", "lengths are in um now and were in nm"),
    "time": (lambda doc: None, "nm s pN Hz", "times are in s now and were in ms"),
    "force": (lambda doc: None, "nm ms nN kHz", "forces are in nN now and were in pN"),
}


@pytest.mark.parametrize("part", PARTS)
def test_each_part_a_simulation_reads_is_told(own, part):
    """The one thing that changed is said, in the page's words, and nothing else; the other way round it is told as well."""
    edit, units, said = PARTS[part]
    was = _read(own)
    _changed(own, edit, units=units)
    now = _read(own)
    assert model_store.differs(now, was) == said
    assert model_store.differs(was, now) != "" and model_store.differs(now, now) == ""


def test_what_came_and_went_is_told_and_how_much_more_there_is():
    """A drive, a constant, a variable or a named expression only one of the two has is told by its name; so is a drive put
    on another scale. The first difference is said, with how many more there are."""
    def file(**parts) -> tuple:
        doc = {"schema_version": 4, "name": "M", "variables": [{"name": "x", "drift": "-k*x + F", "D": "0", "init": 0}],
               "entry_points": [{"name": "F", "unit": "N", "scale": "f_scale"}],
               "params": {"k": {"value": 0.5, "lo": 0.1, "hi": 1.0, "box": "linear"}},
               "rescale": {"x_scale": 1.0, "t_scale": 1.0}, **parts}
        return json.dumps(doc).encode("utf-8"), ("nm", "ms", "pN")

    plain = file()
    more = file(variables=[{"name": "x", "drift": "-k*x + F", "D": "0", "init": 0},
                           {"name": "y", "drift": "x", "D": "0", "init": 0}])
    assert model_store.differs(more, plain) == "it has a variable y now and had none"
    assert model_store.differs(plain, more) == "it has no variable y now and had one"
    named = file(variables=[{"name": "x", "drift": "-q + F", "D": "0", "init": 0}],
                 intermediates=[{"name": "q", "expr": "k*x"}])
    assert model_store.differs(named, plain) == ("its equation for x is not the one it was made with, and one more thing "
                                                 "differs")
    other = file(variables=[{"name": "x", "drift": "-k*x + G", "D": "k", "init": 2}],
                 entry_points=[{"name": "G", "unit": "N", "scale": "f_scale"}])
    assert model_store.differs(other, plain, made="this prior") == (
        "its equation for x is not the one this prior was made with, and 4 more things differ")
    moved = file(entry_points=[{"name": "F", "unit": "N", "scale": "g_scale"}])
    assert model_store.differs(moved, plain) == "the drive F is divided by g_scale now and was by f_scale"
    unscaled = file(entry_points=[{"name": "F"}])
    assert model_store.differs(unscaled, plain) == (
        "the drive F is a length per time now and was in N, and one more thing differs")

    def told(now: tuple, was: tuple) -> list:
        return model_store._other_equations(now[0], was[0], "it")

    own_scale = "the model's length scale over its time scale"
    assert told(unscaled, plain)[1:] == [f"the drive F is divided by {own_scale} now and was by f_scale"]
    assert told(plain, unscaled)[1:] == [f"the drive F is divided by f_scale now and was by {own_scale}"]
    # what only one of the two has is told whole both ways round, after the equation it changed
    x = "its equation for x is not the one it was made with"
    assert told(named, plain) == [x, "it has a named expression q now and had none"]
    assert told(plain, named) == [x, "it has no named expression q now and had one"]
    driven = file(variables=[{"name": "x", "drift": "-k*x + F + G", "D": "0", "init": 0}],
                  entry_points=[{"name": "F", "unit": "N", "scale": "f_scale"}, {"name": "G", "unit": "N",
                                                                                    "scale": "g_scale"}])
    assert told(driven, plain) == [x, "it has a drive G now and had none"]
    assert told(plain, driven) == [x, "it has no drive G now and had one"]
    worked = [{"name": "F", "unit": "N", "scale": "f_scale", "derived": {"expr": "c0", "inputs": {}}}]
    constant = file(entry_points=worked, constants={"c0": {"value": 2.0, "unit": "pN"}})
    other = file(entry_points=[{**worked[0], "derived": {"expr": "c1", "inputs": {}}}],
                 constants={"c1": {"value": 2.0, "unit": "pN"}})
    assert told(constant, plain)[0] == "it has a constant c0 now and had none"
    assert told(plain, constant)[0] == "it has no constant c0 now and had one"
    assert told(other, constant) == ["it has a constant c1 now and had none", "it has no constant c0 now and had one",
                                     "the scale f_scale is not worked out as it was"]


def test_a_label_a_usual_value_or_the_format_changes_nothing(own):
    """What a simulation does not read changes nothing: a usual value, a default range and its kind, the order of the
    keys, the layout, an equation spaced or a number written otherwise, a unit under its other name or one no number is
    in; nor does the model saved again by PRISM, in the form it writes today. The records made before all of it load."""
    prior, _one, _average = _trained(own)
    was = _read(own)

    def edit(doc):
        doc["params"]["k"].update(value=1.25, lo=0.02, hi=4.0)
        doc["params"] = dict(reversed(doc["params"].items()))
        doc["variables"][0].update(drift="F-( k * x+x_gs )", D="1.0/(n*beta)")
        doc["variables"][2].update(init=0.0, D="tau_c*p*(1.0 - p)/(n*tau**2)")
        doc["intermediates"][0]["expr"] = "exp(delta_E + 0.5*beta)"
        doc["constants"]["k_B"].update(value=1.380649e-5, unit="aJ/K")
        doc["rescale"] = {"t_scale": 0.004, "x_scale": 50.0}

    _changed(own, edit, units="millisecond nanometer pN")
    now = _read(own)
    assert now[0] != was[0] and model_store.differs(now, was) == "" == model_store.differs(was, now)

    doc = model_store.load_user_model(own.folder / MODEL_FILE)
    model_store.save_user_model(doc, ranges="again", units=("nm", "ms", "pN"))
    registry.load_user_models()
    saved = (own.folder / MODEL_FILE).read_bytes()
    assert json.loads(saved)["schema_version"] == model_store.SCHEMA_VERSION != json.loads(was[0])["schema_version"]
    assert model_store.differs((saved, ("nm", "ms", "pN", "kHz")), was) == ""
    cfg = own.cfg()
    assert own.store.load_prior(cfg, prior.id).id == prior.id
    assert set_records.load_set_posterior(own.store, cfg, "avg").name == "avg"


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


def test_units_other_than_those_in_use_are_not_blamed_on_the_model(own, tmp_path):
    """A record made with the model as it stands, in other units than those of the run it is handed to: the refusal names both
    and says that the units have to be given back, not that the model is another one or how to import it. In the window it
    is seen under the units of the first step, where they are given."""
    from core.gui import fields
    held = _loaded(own, tmp_path)
    cfg = own.cfg(units_override=("um", "ms", "pN", "kHz"))
    for start, record in (
            (lambda: own.store.load_prior(cfg, held.prior.id), held.prior),
            (lambda: set_records.load_set_posterior(own.store, cfg, "a"), held.one),
            (lambda: set_training.train_sets(cfg, held.prior, _experiment(), seed=1, store=own.store, device="cpu"),
             held.prior),
            (lambda: set_calibration.calibrate_sets(cfg, held.one, _experiment(), store=own.store, device="cpu"),
             held.one)):
        with pytest.raises(Refusal) as refused:
            start()
        assert (refused.value.field, str(refused.value)) == ("units", (
            f"{record.kind.capitalize()} '{record.name}' was made in other units than those in use: lengths are in um now "
            f"and were in nm. It was made in nm, ms, pN and kHz, and um, ms, pN and kHz are in use. It can be used again "
            f"once the units it was made in are in use."))
    assert "Units" in fields.fix_sentence("units", "training") and "step 1" in fields.fix_sentence("units", "training")


# ── a kept training ─────────────────────────────────────────────────────────────────────────────────────────────────
def _kept_as_stopped(own, cfg, prior, experiment):
    """A kept training of ``prior`` as a stop after its first pass leaves one, by the identity the trainer works out for
    it, so that it can be resumed; read as the list of kept trainings reads it."""
    from core.artifacts import manifest
    from core.SBI import set_fit_state
    cfg = cfg.keeping(experiment)
    identity = {**set_training.fit_identity(cfg, prior, experiment, seed=1), "network": {}, "kernel": {}}
    session = SetFitSession(own.store, identity=identity, region=None, posterior_name="kept", note="", cfg=cfg,
                            config=manifest.config_from_cfg(cfg), parents={"prior": prior.id}, fingerprints={})
    session.save_pass(_pass(1))
    session.stopped(KeyboardInterrupt())
    kept = set_fit_state.kept_set_fit(own.store, session.id)
    assert kept.can_resume, kept.why_not
    return kept


def _differs_to_the_trainer(own, kept, prior, *, units=None) -> list:
    """The parts of its identity a resume of ``kept`` would be refused by, with what steps 1 and 2 hold: ``units`` the units
    file step 1 names, None for the model's own."""
    experiment = _experiment()
    held = own.cfg(units_override=units).keeping(experiment)
    now = json.loads(json.dumps(set_training.fit_identity(held, prior, experiment, seed=1)))
    return [part for part in _HELD_PARTS if now[part] != kept.identity[part]]


def test_a_kept_trainings_row_says_that_its_model_has_changed_before_the_press(own, tmp_path):
    """A kept training trains on with the very model file it began with. Once that says something else, its row says so before
    any press, in the words a record made with another model is refused in, and offers no Resume; so it does once the file
    was saved again though it means the same, by a person's hand while PRISM is open too, before PRISM reads it; and once
    the model is gone. The row names the copy its record keeps, which put in the place of the model's file lifts it, and
    says that PRISM is to be started again, before and after it was put there. The press says the same, and none is offered
    where the trainer would refuse it. A record that keeps no such copy says that it cannot be resumed."""
    from core.gui.panels.inference import resume
    cfg = own.cfg()
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    kept = _kept_as_stopped(own, cfg, prior, _experiment())
    model, copy = own.folder / MODEL_FILE, Path(kept.path) / MODEL_FILE
    was = model.read_bytes()
    once = f"It can be resumed once the model's file is the copy its record keeps, {copy}, and PRISM is started again."
    again = ("The file of its model {} since it was kept, and a training is resumed only with the very file it began "
             "with. ")

    def row() -> str:
        offer, = resume.read_offers(own.store, tmp_path / "no history")
        pressed = resume.set_resume_problems(kept, draft=sets_draft(), prior=prior, store=own.store)
        assert " ".join(pressed) == offer.why_not, pressed
        assert (offer.button == "") == bool(offer.why_not)
        if registry.get(TYPED_MODEL) is not None and model.exists():
            assert bool(offer.why_not) or _differs_to_the_trainer(own, kept, prior) == []
        return offer.why_not

    def given_back():
        """The copy put in the place of the model's file, as the row says."""
        model.write_bytes(copy.read_bytes())
        assert row() == ("The file of its model is the one it was trained with again: start PRISM again, and it can be "
                         "resumed.")
        registry.load_user_models()
        assert row() == "" and _differs_to_the_trainer(own, kept, prior) == []

    assert row() == ""
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    assert row() == (f"Its model {TYPED_MODEL} has changed: its equation for x is not the one this training was made with. "
                     f"{once}")
    given_back()
    _changed(own, lambda doc: doc["params"]["k"].update(value=1.0))
    assert row() == again.format("was saved again") + once
    given_back()
    model.write_bytes(was + b"\n")                              # by hand, and not read by PRISM yet
    assert row() == again.format("was saved again") + once
    model.unlink()
    assert row() == again.format("was taken away") + once
    model.write_bytes(was)
    assert row() == ""
    registry.unregister(TYPED_MODEL)
    gone = f"Its model {TYPED_MODEL} is no longer in PRISM: import it again, under Your own models."
    assert row() == f"{gone} The files it was trained with are kept in its record's folder, {kept.path}."
    registry.load_user_models()
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    data = copy.read_bytes()
    copy.unlink()
    assert row() == (f"The file of its model {TYPED_MODEL} is not the one it was trained with, and its record's copy of that "
                     f"one is gone. This one cannot be resumed.")
    copy.write_bytes(data)
    model.write_bytes(was)
    registry.load_user_models()
    _without_copies(own.store, "fit", kept.id)
    from core.SBI import set_fit_state
    kept = set_fit_state.kept_set_fit(own.store, kept.id)
    assert row() == ""
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    assert row() == again.format("was saved again") + ("Its record keeps no copy of that file. This one cannot be resumed.")
    registry.unregister(TYPED_MODEL)
    assert row() == gone


def test_a_training_begun_after_a_change_prism_had_not_read_says_that_it_cannot_be_resumed(own, tmp_path):
    """A training begun by an earlier PRISM while the model's file was not the one PRISM had read keeps the one as its copy
    and names the other: no copy gives that one back, and none is promised to."""
    from core.gui.panels.inference import resume
    cfg = own.cfg()
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    model = own.folder / MODEL_FILE
    model.write_bytes(model.read_bytes() + b"\n")
    kept = _kept_as_stopped(own, cfg, prior, _experiment())
    model.write_bytes((Path(kept.path) / MODEL_FILE).read_bytes())
    registry.load_user_models()
    offer, = resume.read_offers(own.store, tmp_path / "no history")
    assert offer.why_not.endswith("Its record keeps no copy of that file. This one cannot be resumed."), offer.why_not


def test_no_training_is_begun_while_the_models_file_is_not_the_one_prism_read(own, tmp_path):
    """A model's file changed by hand while PRISM is open, or taken away: a training, one resumed and a narrowing round are
    each refused under the model before anything is read or written, saying to start PRISM again, since a training kept then
    would name one file and simulate the other. An inference, which keeps nothing to resume, goes on. With the file as PRISM
    read it, each goes on."""
    from core.gui import fields
    held = _loaded(own, tmp_path)
    kept = _kept_as_stopped(own, held.cfg, held.prior, _experiment())
    stages = held.stages(held.one)
    begins = {"training": stages["training"], "round": stages["round"],
              "resumed": lambda: set_average.train_averaged_sets(held.cfg, held.prior, _experiment(), store=own.store,
                                                                 device="cpu", resume_fit=kept.id)}
    file, before = own.folder / MODEL_FILE, _files(own.store)
    was = file.read_bytes()
    for now in (was + b"\n", None):
        file.unlink() if now is None else file.write_bytes(now)
        for stage, start in begins.items():
            with pytest.raises(Refusal) as refused:
                start()
            assert fields.fix_of(refused.value, here="training") == ""      # it says itself how to go on
            assert (refused.value.field, str(refused.value)) == ("model", (
                f"The file of the model {TYPED_MODEL}, {file}, was changed or taken away since PRISM read it, and a training "
                f"begun now could not be resumed. Start PRISM again, so that it reads the file as it is now.")), stage
        assert _files(own.store) == before
        assert stages["inference"]().kind == "inference"
        before = _files(own.store)
    file.write_bytes(was)
    _goes_on(begins)


@pytest.mark.parametrize("edit", ["a note", "other units", "gone", "its other format"])
def test_a_training_begun_with_the_models_own_units_goes_on_with_the_copy_its_record_keeps(own, tmp_path, edit):
    """A kept training begun with the model's own units file, that file saved again since, whatever it says now, or gone: its
    row offers Resume, since step 1 can hold the copy its record keeps; the press, with the model's own held, sends to that
    copy by its path; and with it chosen in step 1 nothing holds the press back, and the identity the trainer works out is
    the one the training began with. So it is for a round's, and for an average's Continue, which is held to what the
    units say."""
    from core.gui.panels.inference import resume
    from tests._fixtures import averaging_block, set_posterior_record
    cfg = own.cfg()
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    kept = _kept_as_stopped(own, cfg, prior, _experiment())
    first = own.store.get("posterior", set_posterior_record(
        own.store, cfg, prior=prior.id, name="avg_1", over={("config", "averaging"): averaging_block(1, 2, "avg")}).id)
    units = own.folder / "units.txt"
    if edit in ("gone", "its other format"):
        units.unlink()
    if edit == "its other format":
        (own.folder / "units.json").write_text(json.dumps({"units": ["nm", "ms", "pN", "kHz"]}), encoding="utf-8")
    if edit in ("a note", "other units"):
        units.write_text(_OTHER_WORDS if edit == "other units" else units.read_text(encoding="utf-8") + "# a note\n",
                         encoding="utf-8")
    registry.load_user_models()
    offers = {offer.kind: offer for offer in resume.read_offers(own.store, tmp_path / "no history")}
    assert [(offers[kind].button, offers[kind].why_not) for kind in ("resume", "average")] == [
        ("Resume", ""), ("Continue", "")]
    copy = Path(kept.path) / "units.txt"
    how = "is no longer there" if edit in ("gone", "its other format") else "was saved again since"

    def pressed(chosen) -> tuple:
        draft = sets_draft(units_override=chosen)
        rounds = resume.set_round_problems(kept, draft=draft, prior=prior, store=own.store)
        return (resume.set_resume_problems(kept, draft=draft, prior=prior, store=own.store),
                tuple(one for one in rounds if "units file" in one),
                resume.continue_problems(first, draft=draft, prior=prior, store=own.store))

    said = f"The units file it was begun with, units.txt, {how}. Choose the copy its record keeps, {copy}, in step 1 first."
    resumed, rounds, continued = pressed(None)
    assert resumed == rounds == (said,)
    theirs = own.store.path("posterior", first.id) / "units.txt"
    assert continued == ((said.replace(str(copy), str(theirs)),) if edit in ("other units", "gone") else ())
    assert pressed(str(copy)) == ((), (), ()) and _differs_to_the_trainer(own, kept, prior, units=str(copy)) == []
    assert pressed(str(theirs))[2] == ()


def test_an_experiment_gone_is_said_with_the_copy_the_record_keeps(own, tmp_path):
    """Step 1 holds the experiment a kept training was trained for, and its file is gone from the model's folder: the press
    says so and names the copy the record keeps, which put there lifts it. Of another experiment, which no record keeps, it
    says to put it back or to apply another."""
    from core.gui.panels.inference import resume
    from tests._fixtures import averaging_block, set_posterior_record
    cfg = own.cfg()
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    kept = _kept_as_stopped(own, cfg, prior, _experiment())
    first = own.store.get("posterior", set_posterior_record(
        own.store, cfg.keeping(_experiment()), prior=prior.id, name="avg_1",
        over={("config", "averaging"): averaging_block(1, 2, "avg")}).id)
    file = own.folder / "experiments" / "development.json"
    file.unlink()

    def pressed(draft) -> tuple:
        return (resume.set_resume_problems(kept, draft=draft, prior=prior, store=own.store),
                resume.continue_problems(first, draft=draft, prior=prior, store=own.store))

    gone = "The experiment file {} is no longer in the model's folder of experiments: "
    copies_ = [Path(kept.path) / "development.json", own.store.path("posterior", first.id) / "development.json"]
    assert pressed(sets_draft()) == tuple(
        (gone.format("development.json") + f"put the copy its record keeps, {copy}, there under that name first.",)
        for copy in copies_)
    file.write_bytes(copies_[0].read_bytes())
    assert pressed(sets_draft()) == ((), ())
    assert pressed(sets_draft(experiment="another"))[0] == (
        gone.format("another.json") + "put it back there, or apply another in step 1 first.",)


def test_an_average_to_continue_says_that_its_model_has_changed(own, tmp_path, monkeypatch):
    """The trainings an average has left are trained with the model its finished ones were: its row says once that model
    is another one now, before the press, and offers no Continue. A file saved again that means the same stops
    nothing."""
    from core.gui.panels.inference import resume
    from tests._fixtures import averaging_block, set_posterior_record
    cfg = own.cfg()
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    first = set_posterior_record(own.store, cfg, prior=prior.id, name="avg_1",
                                 over={("config", "averaging"): averaging_block(1, 2, "avg")})
    m = own.store.get("posterior", first.id)

    def row() -> str:
        offer, = resume.read_offers(own.store, tmp_path / "no history")
        pressed = resume.continue_problems(m, draft=sets_draft(), prior=prior, store=own.store)
        assert offer.kind == "average" and " ".join(pressed) == offer.why_not, pressed
        return offer.why_not

    assert row() == ""
    _changed(own, lambda doc: doc["params"]["k"].update(value=1.0))
    assert row() == ""
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    copy = own.store.path("posterior", first.id) / MODEL_FILE
    assert row() == (f"Its model {TYPED_MODEL} has changed: its equation for x is not the one this training was made with. "
                     f"It can be continued once the model's file is the copy its record keeps, {copy}, and PRISM is started "
                     f"again.")
    data = copy.read_bytes()
    copy.unlink()
    assert row() == (f"The file of its model {TYPED_MODEL} is not the one it was trained with, and its record's copy of that "
                     f"one is gone. It can be continued once the model's file is the one it was trained with.")
    copy.write_bytes(data)
    (own.folder / MODEL_FILE).write_bytes(data)
    assert row() == ("The file of its model is the one it was trained with again: start PRISM again, and it can be "
                     "continued.")
    registry.load_user_models()
    assert row() == ""
    registry.unregister(TYPED_MODEL)
    assert row() == (f"Its model {TYPED_MODEL} is no longer in PRISM: import it again, under Your own models. The files it was "
                     f"trained with are kept in its record's folder, {copy.parent}.")


#: The words of a units file chosen in step 1: the model's own words, and others.
_SAME_WORDS, _OTHER_WORDS = "# Units\nnm ms pN kHz\n# my own\n", "# Units\num ms pN kHz\n"
#: What a resume compares of the identity that steps 1 and 2 decide.
_HELD_PARTS = ("design", "prior", "family", "sets", "simulator", "clock")


def _held_choices(own, tmp_path, kept) -> dict:
    """What step 1 may hold of the units, each a draft's ``units_override`` by what it is: the model's own file; the file
    ``mine``; one of the same words, and one of others; the units typed; and the copy the record of ``kept`` keeps."""
    same, other = tmp_path / "elsewhere" / "same.txt", tmp_path / "elsewhere" / "other.txt"
    same.parent.mkdir(exist_ok=True)
    same.write_text("# Units\nnm ms pN kHz\n", encoding="utf-8")
    other.write_text("# Units\nmm ms pN kHz\n", encoding="utf-8")
    held = {"own": None, "mine": str(tmp_path / "my_units.txt"), "same": str(same), "other": str(other),
            "typed": ("nm", "ms", "pN", "kHz")}
    if kept.inputs["units"] is not None:                        # the units typed are no file, and leave no copy
        held["copy"] = str(Path(kept.path) / kept.inputs["units"]["copy"])
    return held


@pytest.mark.parametrize("words", [_SAME_WORDS, _OTHER_WORDS], ids=["the model's words", "other words"])
@pytest.mark.parametrize("began", ["mine", "own", "typed"])
def test_a_resume_is_held_to_the_units_step_1_held_as_the_trainer_holds_it(own, tmp_path, began, words):
    """A training begun with a units file chosen in step 1 is resumed with that file, whatever the model's own says: its row
    offers Resume, since step 1 can hold that file again, and the press holds it back exactly where the identity the
    trainer would work out for what step 1 holds now is another one, for the resume and for a round's alike. So it is for
    one begun with the model's own file, and with the units typed, once step 1 holds others. The sentence names what it was
    begun with, and what step 1 holds."""
    from core.gui.panels.inference import resume
    mine, experiment = tmp_path / "my_units.txt", _experiment()
    mine.write_text(words, encoding="utf-8")
    override = {"mine": str(mine), "own": None, "typed": tuple(words.split("\n")[1].split())}[began]
    cfg = own.cfg(units_override=override)
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    kept = _kept_as_stopped(own, cfg, prior, experiment)
    offer, = resume.read_offers(own.store, tmp_path / "no history")
    assert (offer.button, offer.why_not) == ("Resume", "")
    said = {}
    for which, chosen in _held_choices(own, tmp_path, kept).items():
        held = own.cfg(units_override=chosen)
        now = json.loads(json.dumps(set_training.fit_identity(held.keeping(experiment), prior, experiment, seed=1)))
        differs = [part for part in _HELD_PARTS if now[part] != kept.identity[part]]
        assert differs in ([], ["simulator"]), (which, differs)
        for told in (dict(cfg=held), {}):                       # what step 2 made of step 1, and step 1 alone
            pressed = resume.set_resume_problems(kept, draft=sets_draft(units_override=chosen), prior=prior,
                                                 store=own.store, **told)
            assert bool(pressed) == bool(differs) and len(pressed) <= 1, (which, told, pressed)
            rounds = resume.set_round_problems(kept, draft=sets_draft(units_override=chosen), prior=prior,
                                               store=own.store, **told)
            assert pressed == tuple(one for one in rounds if "no longer" not in one and "names no" not in one), rounds
        said[which] = " ".join(pressed)
    assert said[began] == "" and any(said.values())
    if began == "mine":
        assert said["copy"] == ""
        assert said["own"] == ("It was begun with the units file my_units.txt; step 1 holds the model's units file. Choose "
                               "that file in step 1 first.")
        assert said["other"] == ("It was begun with the units file my_units.txt; step 1 holds the units file other.txt. "
                                 "Choose that file in step 1 first.")
        assert "step 1 holds the units nm ms pN kHz, typed there." in said["typed"]
    elif began == "own":
        assert said["mine"] == ("It was begun with the model's units file; step 1 holds the units file my_units.txt. Choose "
                                "the model's in step 1 first.")
    else:
        assert said["mine"].startswith(f"It was begun with the units {' '.join(override)}, typed in step 1; step 1 holds")
        assert said["mine"].endswith("Type them there first.")


def test_the_resume_of_a_training_begun_with_a_units_file_chosen_in_step_1_is_pressed(own, tmp_path, monkeypatch):
    """The whole press, on the Training step: with the units file it was begun with chosen in step 1, "Resume" on the kept
    training's row hands the trainer the configuration in use, the file's units in it; with the model's own, the row says
    which file it was begun with, and nothing starts. The run is stood in for."""
    pytest.importorskip("PySide6")
    from core.artifacts import use_store
    from tests._fixtures import build_inference, install_config, install_draft, qt_app, recording_dispatch
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    qt_app()
    mine = tmp_path / "my_units.txt"
    mine.write_text(_OTHER_WORDS, encoding="utf-8")
    cfg = own.cfg(units_override=str(mine))
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    kept = _kept_as_stopped(own, cfg, prior, _experiment())
    with use_store(own.store):
        screen = build_inference()
        page, seen = screen.posterior_panel, recording_dispatch(monkeypatch)
        for chosen, held in ((None, own.cfg()), (str(mine), cfg)):
            install_draft(screen, sets_draft(units_override=chosen))
            install_config(screen, held)
            screen.session.inf_prior = prior
            screen.refresh_gates()
            page.show_view("training")
            page.read_facts()
            (_offer, parts), = page._kept_rows
            assert not parts["resume"].isHidden(), parts["why"].text()
            parts["resume"].click()
            if chosen is None:
                assert seen == [] and "It was begun with the units file my_units.txt" in parts["why"].text()
        (fn, args, call), = seen
        assert (fn, args[0], call["resume_fit"]) == (set_average.train_averaged_sets, cfg, kept.id)


def test_a_units_file_chosen_in_step_1_and_saved_again_since_sends_to_the_copy_the_record_keeps(own, tmp_path):
    """The file a training was begun with says something else now, though step 1 holds a file of that name: the sentence does
    not send the person to the file already chosen, but to the copy the record keeps, which lets it be resumed. What step 2
    made while the file said what it did is still what the training was begun with, and holds nothing back. So it is whatever
    step 1 holds, and once that file is gone. Two files of one name are told by their whole paths."""
    from core.gui.panels.inference import resume
    mine, experiment = tmp_path / "my_units.txt", _experiment()
    mine.write_text(_SAME_WORDS, encoding="utf-8")
    cfg = own.cfg(units_override=str(mine))
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    kept = _kept_as_stopped(own, cfg, prior, experiment)

    def pressed(chosen, **told) -> str:
        return " ".join(resume.set_resume_problems(kept, draft=sets_draft(units_override=None if chosen is None else
                                                                          str(chosen)), prior=prior, store=own.store, **told))

    namesake = tmp_path / "elsewhere" / "my_units.txt"
    namesake.parent.mkdir()
    namesake.write_text(_OTHER_WORDS, encoding="utf-8")
    assert str(mine) in pressed(namesake) and str(namesake) in pressed(namesake)
    copy = Path(kept.path) / kept.inputs["units"]["copy"]
    to_the_copy = f"Choose the copy its record keeps, {copy}, in step 1 first."
    mine.write_text(_OTHER_WORDS, encoding="utf-8")
    for chosen in (mine, namesake, None):
        assert pressed(chosen) == f"The units file it was begun with, my_units.txt, was saved again since. {to_the_copy}"
    assert pressed(copy) == "" and pressed(mine, cfg=cfg) == ""
    mine.unlink()
    for chosen in (mine, namesake, None):
        assert pressed(chosen) == f"The units file it was begun with, my_units.txt, is no longer there. {to_the_copy}"
    assert pressed(copy) == ""
    mine.write_text(_OTHER_WORDS, encoding="utf-8")
    copy.unlink()
    assert pressed(mine) == ("The units file it was begun with, my_units.txt, was saved again since, and its record keeps no "
                             "copy of it: put it back as it was first.")
    since = own.cfg(units_override=str(mine))                   # step 1 applied while the file said something else
    mine.write_text(_SAME_WORDS, encoding="utf-8")
    assert pressed(mine, cfg=since).endswith("says again what it did: apply step 1 again first.") and pressed(mine) == ""


@pytest.mark.parametrize("words", [_SAME_WORDS, _OTHER_WORDS], ids=["the model's words", "other words"])
def test_an_average_begun_with_a_units_file_chosen_in_step_1_is_continued_with_its_units(own, tmp_path, words):
    """The trainings an average has left are trained in the units its finished ones were, by what the units say and not by
    the file they stand in: begun with a file chosen in step 1, its row offers Continue whatever the model's own file says,
    and the press holds it back exactly where the records of its finished training would be refused."""
    from core.gui.panels.inference import resume
    from tests._fixtures import averaging_block, set_posterior_record
    mine = tmp_path / "my_units.txt"
    mine.write_text(words, encoding="utf-8")
    cfg = own.cfg(units_override=str(mine))
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    first = set_posterior_record(own.store, cfg, prior=prior.id, name="avg_1",
                                 over={("config", "averaging"): averaging_block(1, 2, "avg")})
    m = own.store.get("posterior", first.id)
    offer, = resume.read_offers(own.store, tmp_path / "no history")
    assert (offer.button, offer.why_not) == ("Continue", "")
    for which, chosen in _held_choices(own, tmp_path, SimpleNamespace(
            path=own.store.path("posterior", first.id), inputs=m.inputs)).items():
        held = own.cfg(units_override=chosen)
        try:
            copies.refuse_another_model(own.store.path("posterior", first.id), m, held, what="posterior", field="posterior")
            refused = False
        except Refusal as error:
            refused = error.field == "units"
            assert refused, error
        for told in (dict(cfg=held), {}):
            pressed = resume.continue_problems(m, draft=sets_draft(units_override=chosen), prior=prior, store=own.store,
                                               **told)
            assert bool(pressed) == refused and len(pressed) <= 1, (which, told, pressed)
            if refused:
                assert pressed[0].startswith("It was begun with the units file my_units.txt; step 1 holds "), pressed


def test_a_resume_is_refused_by_the_trainings_own_identity_once_its_model_changed(own):
    """The trainer holds a resume to what the training was begun with, itself: a model whose equation has changed since is
    another simulator to it, though its prior keeps no copy to be told by, and is refused under the kept training before
    any card is asked for; so is the same model saved again in another form, which says the same."""
    cfg, experiment = own.cfg(), _experiment()
    prior = own.store.load_prior(cfg, _prior_artifact(own.store, cfg, name="p").id)
    _without_copies(own.store, "prior", prior.id)
    prior = own.store.load_prior(cfg, prior.id)
    kept = _kept_as_stopped(own, cfg, prior, experiment)
    before = _files(own.store)
    for edit in (lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"),
                 lambda doc: (doc["variables"][0].update(drift="-(x_gs + k*x) + F"), doc["params"]["k"].update(value=1.0))):
        _changed(own, edit)
        with pytest.raises(Refusal) as refused:
            set_training.train_sets(own.cfg(), prior, experiment, seed=1, resume_fit=kept.id, store=own.store)
        assert (refused.value.field, str(refused.value)) == ("resume_fit", (
            f"The kept training {kept.id} cannot be resumed: it was trained on another simulator (model_file)."))
    assert _files(own.store) == before


# ── a copy that is not there, or not as it was ───────────────────────────────────────────────────────────────────────
def test_a_copy_that_cannot_be_written_never_loses_the_run(own, monkeypatch, caplog):
    """A copy that cannot be written is a line in the log and a gap named in the record, which is written whole all the
    same, with its other copies, for a record written at a run's end and for a training kept at every pass; and it loads
    while the model's file is the one it was made with. Once that is another file, what the record was made with cannot be
    known, though the model may mean the same: a prior, a posterior and an average are refused as they are loaded and in
    use, the steps say so, and an average begun offers no Continue. Put back, each loads again."""
    from core import runs
    from core.gui import outdated
    from core.gui.panels.inference import resume
    from tests._fixtures import averaging_block, set_posterior_record
    cfg, store, whole = own.cfg(), own.store, Path.write_bytes

    def refuses(path, data):
        if path.name == MODEL_FILE:
            whole(path, data[:10])
            raise OSError(28, "No space left on device")
        return whole(path, data)

    monkeypatch.setattr(Path, "write_bytes", refuses)
    with pytest.warns(UserWarning, match=f"{MODEL_FILE}.*No space left"), runs.capture_run() as run_log:
        prior = _prior_artifact(store, cfg, name="alone").id
        held, one, average = _trained(own)
        first = set_posterior_record(store, cfg, prior=held.id, name="avg_1",
                                     over={("config", "averaging"): averaging_block(1, 2, "begun")}).id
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
    monkeypatch.setattr(Path, "write_bytes", whole)             # and not undo, which would take the model's folder away too
    loads = {"prior": lambda: store.load_prior(own.cfg(), prior),
             "one": lambda: set_records.load_set_posterior(store, own.cfg(), one.id),
             "average": lambda: set_records.load_set_posterior(store, own.cfg(), average.id)}
    session_ = SimpleNamespace(draft=sets_draft(), cfg=own.cfg(), inf_prior=held, posterior=one)
    begun = store.get("posterior", first)
    was = (own.folder / MODEL_FILE).read_bytes()
    for edit in (None, lambda doc: doc["params"]["k"].update(value=1.0),
                 lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"), None):
        if edit is None:
            (own.folder / MODEL_FILE).write_bytes(was)
            registry.load_user_models()
            assert [load() is not None for load in loads.values()] == [True] * 3
            assert outdated.read(session_) == {} and resume.average_model_changed(store, begun) == ()
            continue
        _changed(own, edit)
        for load in (*loads.values(), lambda: copies.refuse_in_use(own.cfg(), {"posterior": average})):
            with pytest.raises(Refusal, match=f"what it held is not known: the record's copy of it, {MODEL_FILE} in .*, could "
                                              f"not be kept when it was written"):
                load()
        told = outdated.read(session_)
        assert set(told) == {"prior", "training"} and all(
            "could not be kept when it was written" in one.sentence for one in told.values()), told
        assert resume.average_model_changed(store, begun) == (
            f"The file of its model {TYPED_MODEL} is not the one it was trained with, and its record's copy of that one could "
            f"not be kept when it was written. It can be continued once the model's file is the one it was trained with.",)
        use = used.records_by_model(store=store)[TYPED_MODEL]
        assert {one.otherwise for one in use} == {""}, "a record whose copy cannot be compared counts by the model's name"


def test_a_changed_copy_is_told(own):
    """A copy changed or taken away since it was written is told where its record is read out, and in the log as the record
    is loaded for a model still the one it was made with. Where the model's file is another one now, what it was made with
    cannot be known, and the record is refused, naming the copy."""
    prior, _one, _average = _trained(own)
    folder = own.store.path("prior", prior.id)
    m = own.store.get("prior", prior.id)
    assert copies.changed(folder, m) == {} and "since" not in render_manifest(m, folder)
    kept = (folder / MODEL_FILE).read_bytes()
    (folder / MODEL_FILE).write_bytes(kept + b"\n")
    (folder / "units.txt").unlink()
    assert copies.changed(folder, m) == {MODEL_FILE: "changed since", "units.txt": "gone since"}
    text = render_manifest(m, folder)
    assert f"kept here as {MODEL_FILE}, changed since" in text and "units.txt, gone since" in text, text
    with pytest.warns(UserWarning, match=f"{MODEL_FILE}.*changed or taken away"):
        assert own.store.load_prior(own.cfg(), prior.id).id == prior.id
    _changed(own, lambda doc: doc["params"]["k"].update(value=1.0))
    with pytest.raises(Refusal, match=f"'p'.*{MODEL_FILE}.*changed") as refused:
        own.store.load_prior(own.cfg(), prior.id)
    assert refused.value.field == "prior"
    (folder / MODEL_FILE).write_bytes(kept)
    with pytest.warns(UserWarning, match="units.txt"):
        assert own.store.load_prior(own.cfg(), prior.id).id == prior.id


def test_a_lineage_says_which_record_keeps_each_copy(own):
    """A record shown by itself says that a copy is kept here, in the folder it is shown for. A lineage tells of several,
    each with a folder of its own: it says that a copy is kept with each, and tells one changed or gone since."""
    from core.artifacts import render_lineage
    prior, one, _average = _trained(own)
    own.store.path("prior", prior.id).joinpath("units.txt").unlink()
    kept = own.store.path("posterior", one.id) / MODEL_FILE
    kept.write_bytes(kept.read_bytes() + b"\n")
    text = render_lineage(own.store, "posterior", one.id)
    assert "kept here" not in text, text
    trained, from_prior = text.split("2. prior")
    assert f"a copy is kept with it, {MODEL_FILE}, changed since" in trained
    assert "a copy is kept with it, units.txt\n" in trained and "a copy is kept with it, units.txt, gone since" in from_prior
    assert f"a copy is kept with it, {MODEL_FILE}\n" in from_prior, from_prior


# ── what used a model ────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_record_made_with_other_equations_is_no_use_of_the_model(own):
    """A model is used by the records made with what it says now, and by those that hold no copy, by its name. Records made
    with other equations, or in other units, are told apart, and stop no change of the model: they hold their own."""
    from core.Helpers import model_draft
    prior, one, average = _trained(own)
    prior_, one_, average_ = ("prior", prior.id), ("posterior", one.id), ("posterior", average.id)
    every = {prior_, one_, average_, ("posterior", own.store.get("posterior", "b").id)}

    def use_it() -> set:
        return {(use.kind, use.id) for use in used.records_of_model(TYPED_MODEL, store=own.store)}

    def told() -> dict:
        return {(use.kind, use.id): use.otherwise for use in used.records_by_model(store=own.store)[TYPED_MODEL]}

    assert use_it() == every
    _without_copies(own.store, "posterior", one.id)
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
    session = _kept_training(own.store, own.cfg())
    training = ("fit", session.id)
    assert use_it() == {training, one_}
    assert told() == {**dict.fromkeys(every, "equations"), training: "", one_: ""}
    _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + k*x) + F"), units="um ms pN kHz")
    assert (told()[prior_], told()[training], told()[one_]) == ("units", "equations", "")
    session.stopped(KeyboardInterrupt())
    from core.artifacts import use_store
    own.store.delete("fit", session.id)
    own.store.delete("posterior", average.id)
    own.store.delete("posterior", one.id)
    with use_store(own.store):
        assert model_draft.open_draft(TYPED_MODEL, "master_tier1").used == ()


def test_a_record_made_in_units_chosen_for_the_run_uses_the_model(own, tmp_path):
    """Units chosen in step 1, in a file of another folder or typed there, are the run's and not the model's: a prior made in
    them is one of the model as it is, whose page stays closed to a change of it, and which a delete's question counts. The
    model's own units file, saved in other units since, tells the prior made in the earlier ones apart as it did."""
    from core.artifacts import use_store
    from core.Helpers import model_draft
    mine = tmp_path / "my_units.txt"
    mine.write_text(_OTHER_WORDS, encoding="utf-8")
    chosen = own.cfg(units_override=str(mine))
    prior = _prior_artifact(own.store, chosen, name="chosen").id
    assert [(use.id, use.otherwise) for use in used.records_of_model(TYPED_MODEL, store=own.store)] == [(prior, "")]
    with use_store(own.store):
        assert [use.id for use in model_draft.open_draft(TYPED_MODEL, "master_tier1").used] == [prior]
    theirs = _prior_artifact(own.store, own.cfg(), name="own").id
    (own.folder / "units.txt").write_text(_OTHER_WORDS, encoding="utf-8")
    assert {use.id: use.otherwise for use in used.records_by_model(store=own.store)[TYPED_MODEL]} == {
        prior: "", theirs: "units"}


def test_the_question_before_a_delete_counts_no_record_made_with_another_model(own):
    """Deleting a model leaves the records made with it in need of one of its name. One made with other equations needs
    another model already, so the question counts it among none."""
    pytest.importorskip("PySide6")
    from core.artifacts import use_store
    from tests._fixtures import build_part, qt_app
    from core.gui.screens.models_screen import ModelsScreen
    qt_app()
    cfg = own.cfg()
    _prior_artifact(own.store, cfg, name="p")
    with use_store(own.store):
        models = build_part(ModelsScreen, on_saved=lambda *_args: None)
        assert "Records holds one prior of it, which stays but needs a model of this name" in \
            models._what_a_delete_takes(TYPED_MODEL)
        _changed(own, lambda doc: doc["variables"][0].update(drift="-(x_gs + 2*k*x) + F"))
        assert "Records" not in models._what_a_delete_takes(TYPED_MODEL)
        _prior_artifact(own.store, own.cfg(), name="q")
        assert "Records holds one prior of it, which stays but" in models._what_a_delete_takes(TYPED_MODEL)


def test_the_list_of_models_tells_the_records_made_with_other_equations_apart():
    """Under a model, the records that used it are counted by what each is, and those made with other equations, or in other
    units, after them."""
    from core.artifacts.used import Use
    from core.gui.screens.models_screen import uses_sentences
    training, prior = Use("posterior", "a", "a"), Use("prior", "c", "c")
    old = Use("posterior", "d", "d", otherwise="equations")
    older = Use("prior", "e", "e", otherwise="units")
    assert [uses_sentences(uses) for uses in ((), (training, prior), (old,), (training, old, old, older))] == [
        [], ["Used by one training and one prior."], ["One training was made with other equations."],
        ["Used by one training.", "2 trainings were made with other equations.", "One prior was made in other units."]]


# ── no git ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_no_page_advises_a_commit():
    """A record holds the files it was made from, so nobody has to commit one for its sake: no text a person could be
    shown, any string of the program but its docstrings, asks for a commit or names a file as not committed."""
    said = []
    for path in sorted((REPO / "core").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        accounts = {id(node.body[0].value) for node in ast.walk(tree)
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.body and isinstance(node.body[0], ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in accounts:
                words = node.value.lower()
                if any(word in words for word in ("commit this", "commit it", "commit the", "not committed", "changed tree",
                                                  "uncommitted", "git add")):
                    said.append((path.name, node.lineno, node.value))
    assert said == [], said
    assert not hasattr(provenance, "uncommitted_under")
