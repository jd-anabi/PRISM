"""Root pytest configuration.

Lives at the repo root so it covers every test tree named in pytest.ini. It runs before any test module is
imported, which is the whole point:

* QT_QPA_PLATFORM=offscreen  -- headless Qt; a test module that imports PySide6 first would
  otherwise try to open a display.
* KMP_DUPLICATE_LIB_OK=TRUE  -- torch brings an OpenMP runtime of its own; where a second copy
  is loaded beside it (MKL's, in a conda environment), the first simulation can abort the
  interpreter with OMP Error #15 (no traceback) unless this is set.
* matplotlib.use("Agg")      -- no figure windows.
* PRISM_RESOURCES            -- the inputs the suites read: a copy of tests/inputs, the hair bundle's
  files, in a folder of this run's own. It is ASSIGNED, not defaulted, and before anything imports
  core.config, which reads it once: neither the models a person keeps in the repository's folder of
  inputs nor a folder exported in the shell reaches a test. A copy, so that a test that writes
  there, or a killed run, leaves tests/inputs as it is. The folder goes as the run ends.

Markers (registered in pytest.ini) are turned into skips here: `gpu` when CUDA is absent,
`display` when Qt is offscreen. Fixtures live in tests/conftest.py.
"""
import atexit
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _copy_of_the_inputs() -> Path:
    """A copy of tests/inputs in a new folder for temporary files, which goes as this process ends."""
    made = Path(tempfile.mkdtemp(prefix="prism-test-inputs-")).resolve()
    atexit.register(shutil.rmtree, made, ignore_errors=True)
    shutil.copytree(Path(__file__).resolve().parent / "tests" / "inputs", made, dirs_exist_ok=True)
    return made


os.environ["PRISM_RESOURCES"] = str(_copy_of_the_inputs())

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pytest  # noqa: E402


def pytest_collection_modifyitems(config, items):
    import torch

    if not torch.cuda.is_available():
        skip_gpu = pytest.mark.skip(reason="needs CUDA (torch.cuda.is_available() is False)")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip_gpu)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        skip_display = pytest.mark.skip(reason="needs a real display (QT_QPA_PLATFORM is offscreen)")
        for item in items:
            if "display" in item.keywords:
                item.add_marker(skip_display)
