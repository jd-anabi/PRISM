"""The helper processes joblib starts for a library PRISM calls (core/helper_processes.py), from a PRISM with no console.

WHAT THESE LOCK DOWN.
    * from a process with no console, as PRISM's window is started, work shared out inside ``with_streams`` comes back,
      where outside it every helper ends as it starts; and a helper that has its streams keeps them;
    * a prior's clusters are found inside it, so that a prior of a real size can be built from the window.
"""
import os
import subprocess
import sys
from pathlib import Path

import hdbscan
import joblib
import numpy as np
import pytest
import torch

from core import helper_processes
from core.SBI.Priors.prior import Prior

_SHARED_OUT = """
import contextlib, sys
sys.path.insert(0, sys.argv[1])
if __name__ == "__main__":
    import joblib
    from core import helper_processes
    said = [str(sys.stderr is None)]
    for inside in (contextlib.nullcontext, helper_processes.with_streams):
        try:
            with inside():
                said.append(str(joblib.Parallel(n_jobs=2)(joblib.delayed(abs)(-one) for one in range(4))))
        except Exception as exc:
            said.append(type(exc).__name__)
    with open(sys.argv[2], "w", encoding="utf-8") as told:
        told.write("\\n".join(said))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="a start with no console is Windows' own")
def test_work_shared_out_from_a_program_with_no_console_comes_back(tmp_path):
    script, told = tmp_path / "shared_out.py", tmp_path / "told.txt"
    script.write_text(_SHARED_OUT, encoding="utf-8")
    windowed = Path(sys.executable).with_name("pythonw.exe")
    subprocess.run([str(windowed), str(script), str(Path(__file__).resolve().parents[1]), str(told)],
                   creationflags=subprocess.DETACHED_PROCESS, timeout=120, check=True)
    assert told.read_text(encoding="utf-8").splitlines() == ["True", "TerminatedWorkerError", "[0, 1, 2, 3]"]


def test_a_stream_a_helper_has_stays_and_one_it_has_not_writes_to_nowhere(monkeypatch):
    had = sys.stdout
    monkeypatch.setattr(sys, "stderr", None)
    helper_processes.give_streams()
    assert sys.stdout is had and sys.stderr.name == os.devnull
    sys.stderr.close()


def test_a_priors_clusters_are_found_with_the_helpers_given_their_streams(monkeypatch):
    class Kept(Prior):
        """A prior whose sweep and walk keep the points handed to it."""
        def _global_map(self, *_args):
            return [tuple(row) for row in np.random.default_rng(0).uniform(0.2, 0.8, size=(200, 2))]

        def _local_map(self, _t, stable, *_args):
            return stable

    given = []

    def found(self, rows, y=None):
        given.append(joblib.parallel.get_active_backend()[0].backend_kwargs.get("initializer"))
        return np.zeros(len(rows), dtype=int)

    monkeypatch.setattr(hdbscan.HDBSCAN, "fit_predict", found)
    monkeypatch.setattr(Kept, "__abstractmethods__", frozenset())
    Kept().construct_prior(torch.zeros(3), 2, 10, 10, 1, [(0.0, 1.0), (0.0, 1.0)])
    assert given == [helper_processes.give_streams]
