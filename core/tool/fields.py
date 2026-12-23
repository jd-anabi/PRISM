"""The command-line tool's half of the refusal-naming rule: which flag answers each refusal field.

A ``Refusal`` names the setting at fault by a key from ``core.refusals.FIELDS`` and says nothing
about any front end. ``main``'s ladder (``core/tool/__init__.py``) appends ``fix_sentence(e.field)``
to its ``refused:`` line, so the operator reads the flag to change next without the core knowing
that flags exist. This table is the ONLY place under ``core/tool`` where a refusal key is paired
with a flag: a renamed flag is renamed here, and ``tests/test_refusals.py`` pins every value against
``build_parser()``'s real option strings and the key set against the registry, both ways.

Torch-free and Qt-free on purpose -- it imports nothing from ``core`` -- because the ladder must be
able to print a refusal whose cause is that torch or the card was not available, and the suite
imports this module in a fresh interpreter and asserts that torch is absent afterwards.

``None`` marks a key no option string answers: the units (the tool declares none), ``artifact``, which the
``artifacts`` subcommand names POSITIONALLY
(``artifacts show <kind> <ref>``) -- there is no flag to print, and the refusal's own sentence already
quotes the ref -- the parts of a model being typed, the name its ranges are saved under and the name an experiment is,
which live on window-only screens, and
``plan``, a run plan: the tool reads no plan, so it is never a refusal of the tool's.
``experiment``, the experiment file, is ``sets train``'s and ``sets infer``'s ``--experiment``, which
names one of the model's experiments; ``design``, the experiment whose recordings a set posterior is
calibrated or checked at, is ``sets sbc``'s and ``sets ppc``'s ``--design``, which names one too.
``drive_phase``, the drive's phase at a recording's first frame, is ``None`` too: the window's Inference step
alone takes it.
One repeatable flag can carry several keys: ``--recording PATH=CONDITION[@S]`` answers every
check of a recording an inference from sets of recordings is given: its file, its condition, the count
of recordings, its length, its frame interval and its file's count of columns. ``--variables`` answers
both checks of the variables the recordings record: a name the posterior was not trained on, and a
subset its training never drew. ``sets train``'s wall-clock budget is given in
minutes by ``--budget-minutes``, which its handler hands the stage in seconds.
"""

FLAG: dict[str, str | None] = {
    "resume_fit": "--resume-fit",
    # a narrowing round
    "n_directions": "--directions",
    "hpd_level": "--level",
    "observation": "--observation",
    # the inference's draws
    "n_samples": "--n-samples",
    # the prior sweep
    "num_iterations": "--num-iterations",
    "sweep_batch": "--sweep-batch",
    "max_sets": "--max-sets",
    "walk_step": "--walk-step",
    "stability_units": "--stability-units",
    "min_cluster_size": "--min-cluster-size",
    "min_samples": "--min-samples",
    # consents and names
    "accept_truncated": "--accept-truncated",
    "accept_other_observation": "--accept-other-observation",
    "name": "--name",
    # the observation an inference makes, which sets infer names
    "observation_name": "--observation-name",
    # the artifact browser: `artifacts note <kind> <ref> --note TEXT`. The note text is a FLAG (and
    # not a positional) precisely so this table can name one; the artifact itself is positional.
    "artifact": None,
    "note": "--note",                                   # add_name_flags defines it beside --name
    # the model builder: a window-only screen, so no option string answers any of these
    "param_value": None, "param_min": None, "param_max": None, "init": None,
    "ranges": None,
    "equation": None, "expression": None, "drive": None, "constant": None, "scale": None,
    # the page an experiment is typed on: window-only too
    "experiment_name": None,
    # --seed: the sets family's
    "seed": "--seed",
    # inputs
    "bounds": "--bounds",
    "cell": "--cell",
    "units": None,
    "model": "--model",
    "device": "--device",
    "prior": "--prior",
    "posterior": "--posterior",
    # the drive's phase at the first frame of a table of recordings: the window's alone
    "drive_phase": None,
    # a run plan: the tool reads none
    "plan": None,
    # an experiment, which the sets family names by its name
    "experiment": "--experiment",
    # a training on sets of recordings: the set trainer's knobs, the statistic sets and the learned part
    "pass_rows": "--pass-rows",
    "validation_rows": "--validation-rows",
    "batch_frames": "--batch-frames",
    "call_frames": "--call-frames",
    "max_passes": "--max-passes",
    "wall_s": "--budget-minutes",     # given in minutes, handed to the stage in seconds
    "sets": "--set",
    "learned": "--no-learned",
    # an averaged training on sets of recordings: its count of trainings, and the finished one it continues after
    "trainings": "--trainings",
    "continue_after": "--continue-after",
    # an inference from sets of recordings: one flag carries each recording, so it answers every check of one
    "recording": "--recording",
    "recording_condition": "--recording",
    "recordings": "--recording",
    "recording_length": "--recording",
    "recording_interval": "--recording",
    "recording_columns": "--recording",     # a file of another count of columns than the variables recorded
    "frame_interval": "--frame-interval",   # the frame interval of every recording that gives none of its own
    # the variables the recordings record: a name the posterior was not trained on, and a subset it never drew
    "variables": "--variables",
    "variables_drawn": "--variables",
    # a calibration of a set posterior at a design: the experiment that gives it, named by its name, and its draws
    "design": "--design",
    "observations": "--observations",
    # the readable predictive check of a set posterior: the posterior draws each observation takes
    "draws": "--draws",
    # the pass rule of a set posterior: the observations each of its predictive checks simulates
    "predictive_observations": "--predictive-observations",
    # the use of each part of a set posterior's input: the held-out rows it reads
    "rows": "--rows",
    # the identifiability report: the replicates at each point, the route of the derivatives, the prior's points
    "replicates": "--replicates",
    "route": "--route",
    "prior_draws": "--prior-draws",
    # the trained identifiability report: the narrowing a claim reaches, and a posterior that confirms the claims
    "threshold": "--threshold",
    "confirm": "--confirm",
}


def fix_sentence(key: str | None) -> str:
    """``"(--t-obs)"`` for a key with a flag; ``""`` for ``field=None``, for a key with no flag and
    for a key this table does not know. Owns the parentheses, so the ladder's line reads
    ``refused: <message> (--t-obs)`` and simply ends at the message when there is nothing to add.
    Never raises: it runs while an error is being reported, and an unregistered key is the scan's
    job to catch (tests/test_refusals.py), not a reason to turn a refusal into a traceback."""
    if key is None:
        return ""
    flag = FLAG.get(key)
    return f"({flag})" if flag else ""
