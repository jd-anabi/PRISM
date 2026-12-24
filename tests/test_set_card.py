"""The card test of the sets-of-recordings design end to end (``python -m core sets smoke``, core/tool/sets.py).

WHAT THIS LOCKS DOWN.
On the card, the typed 3D model over its own tier-1 box, for its development experiment of the position alone and for the
one of the position and the open probability, its own tiny prior (a two-component mixture laid out as the
prior stage lays one out, marked as screened on the model's own kernel) installed in the test's own store and named by
--prior:
    * every stage the card test frames completes, framed on the console as today's smoke frames its stages: the prior
      loaded, a training of three passes, a calibration at a design, a step check, the use of each part of the input,
      an inference of recordings simulated at a design and written as the files an inference reads, a predictive check
      of that observation, a narrowing round of two passes around it, and an inference from the narrowed posterior, the
      round of two variables on recordings of both;
    * the recordings each inference wrote lie inside the card test's store, and read back give the digest its
      observation records;
    * the store holds one record of each kind for each [prism] line the card test printed, and nothing else: no kept
      training and no simulation set; the inference from the narrowed posterior records the consent it was read under.

Everything is written to a store of the test's own, under the suites' temporary root; the models are registered from
their files and taken out again.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from core import cli, config, registry
from core.artifacts import ArtifactStore
from core.SBI import set_inference
from core.tool import main
from tests._fixtures import _prior_artifact

_MODEL = "HAIRBUNDLEGATINGSPRING3D"
_STAGES = ("prior", "train", "sbc", "step", "input-use", "infer", "ppc", "round", "infer narrowed")
_REPORTED = re.compile(r"^\[prism\] (\w+) (\S+)  ")


@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model among them; the models this registered are
    taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _own_prior(root: Path) -> str:
    """The typed model's own tiny prior over its tier-1 box, marked as screened on its kernel, written to the store at
    ``root``; its id."""
    own = cli.make_sim_config(_MODEL, list(registry.get(_MODEL).labels), registry.state_dep_drift(_MODEL),
                              str(config.bounds_folder(_MODEL) / "master_tier1.txt"), hw=config.cpu_device())
    return _prior_artifact(ArtifactStore(root), own, name="the_models_own_prior").id


@pytest.mark.gpu
@pytest.mark.parametrize("trained_for, variables", [("development", ["x"]), ("development-two", ["x", "p"])],
                         ids=["one variable", "two variables"])
def test_the_new_designs_card_test_runs_end_to_end(models, tmp_path, capsys, trained_for, variables):
    """``sets smoke`` on the card, the model's own tiny prior named by --prior, in a store of the test's own: every stage
    framed and finished, the whole route said to have completed; each [prism] line names a record the store holds,
    and the store holds no record no line names but the prior installed; the recordings each inference read lie inside
    that store and give its observation's digest; the narrowed posterior's inference records its consent. For two
    variables each file holds both and the round's region names both; for one it names none."""
    root = tmp_path / "store"
    prior = _own_prior(root)
    capsys.readouterr()
    assert main(["sets", "smoke", "--model", _MODEL, "--bounds", str(config.bounds_folder(_MODEL) / "master_tier1.txt"),
                 "--experiment", trained_for, "--store-root", str(root), "--prior", prior, "--seed", "3"]) == 0
    out = capsys.readouterr().out
    for stage in _STAGES:
        assert f"\n=== {stage} ===\n" in out and f"\n[ok] {stage} in " in out, (stage, out[-4000:])
    assert "[smoke] ALL STAGES COMPLETED in " in out and "*** FAILED" not in out, out[-4000:]
    seconds = float(re.search(r"\[smoke\] ALL STAGES COMPLETED in ([0-9.]+)s", out).group(1))

    named = {}
    for line in out.splitlines():
        reported = _REPORTED.match(line)
        if reported:
            kind, directory = reported.groups()
            named.setdefault(kind, []).append(directory.rpartition("__")[2])
    assert Counter({kind: len(ids) for kind, ids in named.items()}) == Counter(
        posterior=2, calibration=2, diagnostic=2, observation=2, inference=2), named
    store = ArtifactStore(root)
    held = {kind: sorted(summary.id for summary in store.list(kind)) for kind in
            ("prior", "posterior", "observation", "calibration", "inference", "diagnostic", "fit")}
    assert held["prior"] == [prior], held
    assert held["fit"] == [] and not (root / "simulations").exists(), held
    for kind, ids in named.items():
        assert held[kind] == sorted(ids), (kind, held[kind], ids)
    assert all(summary.finished for kind in held for summary in store.list(kind)), held

    for observation in named["observation"]:
        body = store.get("observation", observation).body
        for one in body["source"]["recordings"]:
            assert Path(one["path"]).resolve().is_relative_to(root.resolve()), (observation, one["path"])
        traces = [torch.from_numpy(np.load(one["path"])) for one in body["source"]["recordings"]]
        assert [one["condition"] is None for one in body["source"]["recordings"]] == [True, True, False, False]
        assert set_inference.recordings_digest(traces) == body["x_obs_digest"], observation
        assert [one["variables"] for one in body["source"]["recordings"]] == [variables] * len(traces), observation
    regions = [store.get("posterior", ref).body.get("truncation") for ref in named["posterior"]]
    assert [region.get("variables") for region in regions if region] == [variables if len(variables) > 1 else None]
    inferences = [store.load_inference(ref) for ref in named["inference"]]
    accepted = sorted(str(inference.manifest.body["results"].get("accepted")) for inference in inferences)
    assert accepted == ["None", "['truncated']"], accepted
    assert seconds < 900, seconds
