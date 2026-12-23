"""The scratch store of the card test of sets of recordings, the check that keeps nothing but its result: a store of its
own, in a folder of the computer's temporary files made for the one run, handed to the stage as its store and removed
however the run ends. The process's store is never swapped for it, since every page reads that one, and nothing the
test makes reaches the records in use.

What it hands back is its result as names and numbers, which its run's history keeps. Every call runs on the worker's
thread.
"""
import gc
import logging
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from core.artifacts import ArtifactStore

log = logging.getLogger(__name__)

#: The name a scratch folder begins with, among the computer's temporary files.
SCRATCH_PREFIX = "prism_check_"
#: How many times in all, and how many seconds apart, a scratch folder's removal is tried before it is given up and
#: said: Windows may hold a file of it open for a moment after the run has let it go (a scanner, an indexer).
RMTREE_TRIES = 5
RMTREE_PAUSE_S = 0.2
#: What the run's text says, once, of a scratch folder that could not be removed.
LEFT_TEXT = "The scratch folder %s of a check that keeps nothing could not be removed (%s); it can be deleted by hand."


@contextmanager
def scratch_store(*, prefix: str = SCRATCH_PREFIX, pause=time.sleep):
    """A store of its own in a new temporary folder whose name begins ``prefix``, for the block; the folder removed
    when the block ends, however it ends (finished, failed, stopped). The caller drops its references to what the
    store loaded before the block ends. A removal Windows refuses is tried again, ``RMTREE_TRIES`` times in all,
    ``pause`` (``RMTREE_PAUSE_S`` seconds) between two, what is no longer referenced collected first; a folder that
    still cannot go is said once, as a warning that names it, and the block's own end passes on unchanged."""
    folder = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield ArtifactStore(folder)
    finally:
        _remove(folder, pause)


def _remove(folder: Path, pause) -> None:
    """Remove ``folder`` and all it holds, as ``scratch_store`` says; never raises."""
    error = None
    for tried in range(1, RMTREE_TRIES + 1):
        try:
            shutil.rmtree(folder)
            return
        except FileNotFoundError:
            return
        except OSError as refused:
            error = refused
            if tried < RMTREE_TRIES:
                gc.collect()                 # a record let go but still held in a cycle may hold a file of it open
                pause(RMTREE_PAUSE_S)
    if folder.exists():
        log.warning(LEFT_TEXT, folder, f"{type(error).__name__}: {error}")


@dataclass(frozen=True)
class CardCheck:
    """What a card test hands back: its result, names and numbers, which its run's history keeps. It names no record:
    those it made went with its scratch store."""
    check_result: dict


def card_test_seconds(seconds) -> dict:
    """The seconds of each stage a card test ran, as names and numbers: a stage whose seconds are no number is left
    out."""
    held = seconds if isinstance(seconds, dict) else {}
    return {str(stage): float(took) for stage, took in held.items()
            if isinstance(took, (int, float)) and not isinstance(took, bool)}


def set_card_check(cfg, experiment, *, seed: int, store_factory=scratch_store) -> CardCheck:
    """The card test of sets of recordings on ``cfg``, a configuration of a typed model of one's own over its own box, for
    ``experiment``, one of the model's, in a scratch store: the command line's run of it, a prior built on the model's own
    kernel, a training, its checks, its inferences and, for recordings of one variable, a narrowing round at small sizes,
    from the seed ``seed`` and the seeds after it, on the configuration's card. Nothing it makes outlives the run. Its
    result: each stage's seconds and the stages that ran. The set path is imported here, as the run starts, never as the
    window opens."""
    from core.tool.sets import smoke_sets
    hardware = getattr(cfg, "hw", None)
    device = str(getattr(hardware, "device", "cuda"))
    with store_factory() as store:
        done = smoke_sets(cfg, experiment, seed=seed, device=device, store=store)
        seconds = card_test_seconds(getattr(done, "seconds", None))
        del done                             # its records go with their folder: nothing of them is held on to
    return CardCheck({"seconds": seconds, "stages_run": list(seconds)})
