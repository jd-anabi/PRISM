"""The drill that ends a training on sets of recordings like a power cut (tests/_set_fit_drill.py), and the command line's
resume of the training it kept (``python -m core sets train --resume-fit``).

WHAT THIS LOCKS DOWN.
On the card, the typed 3D model over its own tier-1 box, its own tiny prior (a two-component mixture laid out as the
prior stage lays one out, marked as screened on the model's own kernel) installed in a store of the test's own: a
training of the development family, a pass of 64 rows, a validation of 32 and three passes, from the seed 11, run
through the drill as a process of its own, ends with the drill's exit code right after its second pass is saved, its
last line that save's, and nothing is cleaned up:
    * the store keeps one set training, at pass 2, saved by one process and read as stopped unexpectedly, no stop
      recorded, its lock let go as its process died, so that it can be resumed; and no posterior;
    * the same command resuming it with another seed is refused, exit 1, in one sentence naming the kept training and
      the setting seed with the value it was kept with and the one given, and the kept training is left as it was;
    * the same command resuming it with no seed carries it on in another process: it says it resumes the kept training
      after pass 2, trains its third and last pass alone, and writes its posterior, whose record holds the seed kept,
      the three passes, the kept training it was resumed from and the two processes that trained it; and the kept
      training is gone.
The set trainer simulates its rows and trains on the card alone, so this runs only where a card is.

Everything is written to the test's own store under its temporary folder; the models are registered from their files and
taken out again.
"""
import os
import re
import subprocess
import sys

import pytest

from core import cli, config, registry
from core.artifacts import ArtifactStore
from core.SBI import set_fit_state
from core.tool import main
from tests._fixtures import _prior_artifact, models_of_your_own

_MODEL = "HAIRBUNDLEGATINGSPRING3D"
#: The drill's exit code for a process it ended (``ENDED`` in tests/_set_fit_drill.py, which this test runs rather than
#: imports: its import sets the drawing backend of the process that makes it).
_ENDED = 9
_DRILL = config.REPO_ROOT / "tests" / "_set_fit_drill.py"


def _refused(err: str) -> list:
    return [line for line in err.splitlines() if ": refused: " in line]


@pytest.mark.gpu
def test_a_set_training_ended_like_a_power_cut_is_resumed_by_the_command_line(tmp_path, monkeypatch, capsys):
    root = tmp_path / "store"
    bounds = str(config.bounds_folder(_MODEL) / "master_tier1.txt")
    argv = ["sets", "train", "--model", _MODEL, "--bounds", bounds, "--prior", "p", "--experiment", "development",
            "--pass-rows", "64", "--validation-rows", "32", "--max-passes", "3", "--name", "drilled"]
    with models_of_your_own():
        own = cli.make_sim_config(_MODEL, list(registry.get(_MODEL).labels), registry.state_dep_drift(_MODEL), bounds,
                                  hw=config.cpu_device())
        prior = _prior_artifact(ArtifactStore(root), own, name="p")
        store = ArtifactStore(root)

        # The drill: the training ended at once, nothing cleaned up, right after its second pass is saved.
        env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PRISM_ARTIFACTS=str(root), PYTHONIOENCODING="utf-8")
        drilled = subprocess.run([sys.executable, str(_DRILL), "--stop-after-pass", "2", *argv, "--seed", "11"],
                                 cwd=str(config.REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=900)
        said = drilled.stdout + "\n--- stderr\n" + drilled.stderr
        assert drilled.returncode == _ENDED, said
        lines = drilled.stdout.splitlines()
        assert [line for line in lines if line.startswith("[fit]")] == ["[fit] saved after pass 1.",
                                                                       "[fit] saved after pass 2."], said
        assert lines[-1] == "[fit] saved after pass 2." and not any("pass 3" in line for line in lines), said
        (kept,) = set_fit_state.kept_set_fits(store)
        assert (kept.passes, kept.state, kept.can_resume, kept.processes) == (2, "stopped unexpectedly", True, 1), kept
        assert (kept.stopped_on_purpose, kept.stop_reason, kept.save_error) == (None, None, None), kept
        assert kept.parents["prior"] == prior.id
        assert [row for row in store.list("posterior") if row.complete] == []

        # The same resume with another seed: refused, naming the seed, and nothing touched.
        monkeypatch.setenv("PRISM_ARTIFACTS", str(root))
        capsys.readouterr()
        assert main([*argv, "--seed", "12", "--resume-fit", kept.id]) == 1
        assert _refused(capsys.readouterr().err) == [
            f"prism sets: refused: The kept training {kept.id} cannot be resumed: its setting seed was 11 when it was "
            f"kept, and is 12 now. (--resume-fit)"]
        (still,) = set_fit_state.kept_set_fits(store)
        assert (still.id, still.passes, still.state, still.processes) == (kept.id, 2, "stopped unexpectedly", 1)
        assert [row for row in store.list("posterior") if row.complete] == []

        # The resume: carried on from pass 2 to its last pass, its posterior written and the kept training gone.
        assert main([*argv, "--resume-fit", kept.id]) == 0
        out = capsys.readouterr().out
        assert f"[sets] resuming the kept training {kept.id} after pass 2 (" in out, out
        assert re.findall(r"^\[sets\] pass (\d+):", out, flags=re.MULTILINE) == ["3"], out
        assert "[sets] the training stopped (max_passes) after 3 passes" in out, out
    posterior = store.get("posterior", "drilled")
    training = posterior.body["training"]
    assert (training["passes"], training["stop"], training["fit_id"], training["resumed_fit"],
            training["fit_processes"]) == (3, "max_passes", kept.id, True, 2), training
    assert posterior.config["seed"] == 11
    assert set_fit_state.kept_set_fits(store) == [] and list(store.list("fit")) == []
