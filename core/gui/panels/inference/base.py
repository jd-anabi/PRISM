"""What the pages of a training and of a narrowing round share: the run itself, on sets of recordings, as they hand it
to the run's controller."""
from core.artifacts.provenance import _nvidia_smi_free_gib  # noqa: F401 -- re-exported for inference_tabs

from ...run.model import RunSpec


def set_training_spec(word: str, place: tuple, name: str, stop_button: str, *, trainings: int, wall_s: float,
                      max_passes: int, plan: dict | None = None, settings: dict | None = None,
                      facts: dict | None = None) -> RunSpec:
    """The run of an averaged training on sets of recordings, as its page knows it: ``trainings`` trained in turn, each
    for up to ``wall_s`` seconds and ``max_passes`` passes, writing its posterior and keeping its fit after every pass
    (no simulation set: its rows are drawn afresh); the patience the set trainer stops after; tried again by the window
    after the graphics card ran out of memory, as a training ("Training"), each try training nothing again that it
    finished: the training it kept resumed, the trainings left continued after the last finished, or its own call
    once more when it kept nothing. A narrowing round ("Narrowing round") is not tried again: its run page offers its
    Resume, which trains on in the region its kept round's record holds, and for a round of an average its Continue.
    What its history keeps of what it was started with, and the facts a pace is looked up by."""
    from core.gui.set_readings import STOP_AFTER
    return RunSpec(word, place, name=name, stop_button=stop_button, kinds=("posterior", "fit"), simulation_set=False,
                   retries=word == "Training", patience=STOP_AFTER, epoch_limit=max_passes, plan=plan,
                   settings=settings,
                   facts={**(facts or {}), "trainings": trainings, "wall_s": wall_s}, members=trainings)
