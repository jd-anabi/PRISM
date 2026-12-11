"""The window's half of the refusal-naming rule: which control answers each refusal field.

A ``Refusal`` names the setting at fault by a key from ``core.refusals.FIELDS`` and never a box,
tab, button or flag. A step's page puts ``fix_sentence(exc.field, here=...)`` beneath the message in the shared
question (``StepPage._refusal``), Records and the model builder put it in the yellow "Check your inputs" box
(``widgets/refusal_box.py``), and a step's form labels each row ``label(key)`` (``Form.add``), as the model builder
labels its scale rows -- ``add_help_row(sform, label("x_scale"), ...)`` -- so a control is named in ONE place
and a renamed one cannot leave a stale sentence behind. ``add_help_row`` and a form's row apply
``labels.pretty_gui`` to whatever they are given (``core/gui/widgets/help_badge.py``), so the strings
here are the plain forms, a unit standing beside its field and never in its label, and the read-back
pin compares ``pretty_gui(label(key))`` against the QLabels shown at the place a tuple names.

Three shapes of entry:

* ``(place, label)`` for a box or a picker: ``place`` is a place of the window by its key in
  ``core/gui/keys.py`` -- a step ("infer") or a part that has no steps ("models") -- and the label is
  the row's own, as its form names it. A tuple of places is how one input names every
  place it appears, in the window's order (the parts as the rail lists them, a part's steps as it
  shows them): the batch count is in two of them.
* one sentence, for a consent, a dialog, a table, the name box, a value fixed by measurement, a
  control in Records, whose list and Note box are not form rows, or a plan, whose file is what is
  corrected; the sentence quotes the control's own text ("Load this posterior") and names its places
  as a box's sentence does.
* ``None`` for a key the window has no control for: the device, which the window never exposes, the settings of the
  checks that no check's form offers, the settings of today's design, which the window no longer trains (the kind of
  observation, its driven recordings, the rotation, the choice of continuing a simulation set and the consent to start
  one beside it, the batches, the network and the fit of its training and its narrowing round, and the expected
  epochs), checks (today's checks' sizes) or infers on (the recording length, the spontaneous and driven recordings and
  the drive's amplitude and frequency), the frames of a training on sets of recordings, which are measured on the
  card, the pass rule's sizes, which only its full sizes decide, and the settings of the predictive check that only the
  command line sets.

No setting stands only on the Training page any more (``ON_TRAINING_ALONE`` is empty): the page trains on sets of
recordings, and every setting of its training is a row a refusal names; today's resume policy, expected epochs and
rotation are settings the window no longer trains. The settings of each training of an average stand on the Training
step and, for the trainings of a narrowing round, on the Narrowing round step too.

A place is written in the words the rail's places are written in (``keys.place_words``), and several
are joined as ``keys.places_words`` joins them, so a place is named in one table and its joining is
written in one place. Every refusal the Inference page's table of recordings meets names the table's row, whichever
recording or box it names: the page marks the recording's own row with the sentence besides (its place opens the
sentence). ``tests/test_nav_and_gating.py`` pins the key set against the registry both ways, the places against the
built window, and the sentences verbatim.
"""
from core.refusals import FIELDS

from . import keys

_FIXED = "Fixed by measurement: it cannot be changed in the window."
#: The row of the Inference page's table of recordings, grouped by drive.
_TABLE = ("infer", "Recordings, grouped by drive")


def _in(place) -> str:
    """Where a control is, as a sentence says it: ``"in step 5, Inference"``, and for a tuple its places in
    their turn as ``keys.places_words`` joins them: ``"in step 3, Training, or step 6, Narrowing round"``,
    ``"in step 5, Inference, or in Records"``. KeyError for a place the window does not have."""
    return "in " + keys.places_words(place if isinstance(place, tuple) else (place,))


#: The two steps whose forms hold a training's settings: Training, and the Narrowing round, which trains as many
#: trainings as the posterior in use holds, each under the same rows.
_TRAINS = ("training", "narrowing")

CONTROL: dict[str, tuple[str | tuple[str, ...], str] | str | None] = {
    # the observation and the training budget of today's design, its recording length, its batches and its cadence,
    # which the window no longer trains
    "t_obs": None,
    "num_runs": None,
    "run_size_cap": None,
    "checkpoint_every": None,
    # the choice of continuing a saved simulation set, and the consent to start one beside it: a training on sets of
    # recordings keeps none
    "resume": None,
    "new_run": None,
    # the kept training to resume: the Training step lists every kept training with its Resume, and the Narrowing round
    # step every kept round
    "resume_fit": f"Look at the kept trainings {_in('training')}, or the kept narrowing rounds {_in('narrowing')}.",
    # an averaged training's settings, on the Training step's form; the narrowing round's on its own, its count of
    # trainings the posterior in use's
    "trainings": ("training", "Trainings to average"),
    "wall_s": (_TRAINS, "Time for each training"),
    "pass_rows": (_TRAINS, "Rows a training pass"),
    "validation_rows": (_TRAINS, "Validation rows"),
    "max_passes": (_TRAINS, "Most passes"),
    # the finished training of an average to continue after: the Training step lists each with its Continue, and the
    # Narrowing round step each round of an average
    "continue_after": f"Look at the kept trainings {_in('training')}, or the kept narrowing rounds {_in('narrowing')}: "
                      f"an average begun and not finished stands there with its Continue.",
    # the narrowing round
    "n_directions": ("narrowing", "Directions narrowed"),
    "hpd_level": ("narrowing", "Region level"),
    "observation": ("narrowing", "Observation"),
    # today's calibration, which the Checks step no longer runs, and the inference's size
    "n_cal": None, "cal_n_scales": None, "num_posterior_samples": None,
    "n_samples": ("infer", "Posterior draws"),
    # the prior sweep
    "num_iterations": ("prior", "Sweep rounds"),
    "sweep_batch": ("prior", "Candidates per round"),
    "max_sets": ("prior", "Stable sets to collect"),
    "walk_step": ("prior", "Random-walk step"),
    "stability_units": ("prior", "Stability test length"),
    "min_cluster_size": ("prior", "Smallest cluster"),
    "min_samples": ("prior", "Cluster density"),
    # the flow and its fit of today's design, which the window no longer trains
    "hidden_features": None, "num_transforms": None, "learning_rate": None, "stop_after_epochs": None,
    "max_num_epochs": None,
    # the rotation: a setting of today's design, which the window no longer trains
    "fisher_m": None, "fisher_dz": None, "fisher_points": None,
    # consents and names
    "accept_truncated": (f"Answer 'Load this posterior' in the question that loading a posterior from a narrowing "
                         f"round asks {_in('training')}."),
    "accept_other_observation": f"Answer the question that 'Run inference' asks {_in('infer')}.",
    # A name is typed in three boxes, and the sentence lists them: 'Name' on step 2 names the prior a build makes,
    # 'Name' on step 3 the posterior a training makes, and 'Name of the inference' on step 5 the inference.
    "name": (f"Choose another name in 'Name' {_in(('prior', 'training'))}, or in 'Name of the inference' "
             f"{_in('infer')}."),
    # the observation an inference makes, named beside the inference
    "observation_name": ("infer", "Name of the observation"),
    # Records. Sentences, not (place, label), although Records is a place: the list is not a box, and
    # the Note box sits in its action row, not in a form row the read-back pin reads.
    "artifact": f"Select an artifact in the list {_in('records')}.",
    "note": f"Change it in 'Note' {_in('infer')}, or in the Note box {_in('records')}.",
    # inputs. ``units`` is NOT widened -- one units control exists in the whole application (the choice of step 1);
    # everywhere else the units file is resolved from the model and there is no control to name.
    "bounds": ("prior", "Bounds file"),
    "cell": ("infer", "Cell file"),
    "units": ("model", "Units"),
    "model": ("model", "Model"),
    "device": None,
    "prior": ("prior", "Saved prior"),
    "posterior": ("training", "Saved posterior"),
    # recordings and the drive: today's design's recordings and drive, which the window no longer infers on, and the
    # drive's phase at the first frame of a table of recordings
    "recording_spont": None, "recording_forced": None, "recording_probe": None,
    "drive_amplitude": None, "drive_frequency": None, "chi_f0_si": None,
    "drive_phase": ("infer", "Drive phase at the first frame"),
    # the kind of observation, its driven recordings, and the rotation: settings of today's design, which the window no
    # longer trains
    "chi_mode": None, "chi_n_freqs": None, "chi_k_pad": None, "chi_max_cycles": None, "reparam_rotate": None,
    "chi_f0": _FIXED,
    "chi_freq_bounds": _FIXED,
    # a run plan: the thing to correct is the file, so the sentence names no box
    "plan": "Correct the file, then choose the plan again.",
    # the expected epochs of today's training, which the window no longer trains
    "expected_epochs": None,
    # the experiment a posterior is trained for, and what each recording is read by: the statistic sets and the learned
    # part, chosen in one row
    "experiment": ("model", "Experiment for training"),
    "sets": ("model", "Statistic sets"),
    "learned": ("model", "Statistic sets"),
    # the random seed of a training's run; a check's run draws its own, which its record names
    "seed": (_TRAINS, "Seed"),
    # the model builder, in Your own models. The parameter rows repeat per parameter, so the label is
    # the row's own ("value" / "min" / "max") and the message names which parameter.
    "param_value": ("models", "value"),
    "param_min": ("models", "min"),
    "param_max": ("models", "max"),
    "init": ("models", "init"),
    "x_scale": ("models", "x_scale (nm)"),
    "t_scale": ("models", "t_scale (s)"),
    # the checks' own settings, on the Checks step's form: the step check's observations at each step, and the rows
    # the use of each part of the input reads
    "observations": ("checks", "Observations at each step"),
    "rows": ("checks", "Held-out rows"),
    # today's checks' settings, which the Checks step no longer runs
    "n_sweep": None, "n_worst": None, "top_n": None, "probe_seed": None, "probe_lengths": None, "band_repeats": None,
    "mask_num_runs": None, "mask_run_size": None, "m": None, "m_noise": None, "rel": None, "repeats": None,
    "chi_k_fixed": None, "n_points": None, "drive_t_obs": None, "drive_repeats": None, "drive_detune": None,
    "drive_strengths": None,
    # the checks' settings no form offers: what decides a check's verdict
    "min_valid": None, "probe_multipliers": None, "probe_drives": None, "probe_cycle_caps": None, "cv_max": None,
    "phase_max": None, "snr_min": None, "sup_min": None, "band_peak_window": None, "free_min": None,
    "captured_max": None, "drive_peak_window": None, "clarity_min": None,
    # the frames of a training on sets of recordings, measured on the card; and the predictive check's sizes, which only
    # the command line sets
    "batch_frames": None, "call_frames": None, "draws": None, "predictive_observations": None,
    # an inference on sets of recordings: the table of recordings, every recording's frame interval, and the design a
    # cell is simulated at
    "recordings": _TABLE, "recording": _TABLE, "recording_condition": _TABLE, "recording_length": _TABLE,
    "recording_interval": _TABLE,
    "frame_interval": ("infer", "Frame interval of every recording"),
    "design": ("infer", "Design to simulate it at"),
}


#: The settings that stand on the Training page alone, for its own run: with no step named, no box is named for them.
#: None since the page trains on sets of recordings, whose every setting a refusal names.
ON_TRAINING_ALONE = frozenset()

#: What a page of the look says where the table's own sentence lists every old page's box.
ON_THIS_PAGE: dict[str, str] = {
    "name": "Choose another name in 'Name' on this page.",
    "accept_truncated": "Answer 'Load this posterior' in the question that loading a posterior from a narrowing round "
                        "asks on this page.",
    "note": "Change it in 'Note' on this page.",
    "accept_other_observation": "Answer the question that the start button asks on this page.",
    "resume_fit": "Look at the kept narrowing rounds on this page.",
}
#: The steps whose own question or box a sentence of ``ON_THIS_PAGE`` answers: on another page the table's sentence,
#: which names the step, is said. The name and the note stand on the four steps that make a record a person names (a
#: check's record is never named in the window); the kept narrowing rounds are listed on the Narrowing round step, the
#: kept trainings on Training, whose sentence is the table's.
_RECORDED = ("prior", "training", "infer", "narrowing")
ASKED_ON = {"accept_truncated": ("training",),
            "accept_other_observation": ("infer",), "name": _RECORDED, "note": _RECORDED, "resume_fit": ("narrowing",)}
#: What a part says of a setting it holds itself, where the table's sentence lists every place that holds it.
ON_A_PART = {("note", "records"): f"Edit it in the Note box {_in('records')}."}
#: What a step says of a refusal of its own run under a setting the table names on another step's form, which its page
#: does not show.
ON_A_STEP = {("design", "checks"): "Correct the design's file in the model's folder of experiments.",
             ("experiment", "infer"): "Change the recordings, grouped by drive, on this page: their drives are saved "
                                      "as an experiment."}


def label(key: str) -> str:
    """The row label of a box entry; a form labels its rows from it (``Form.add``).

    KeyError for a sentence or None entry (there is no single box to label) and for a key the
    registry does not know -- loud on purpose: this runs when a page is BUILT, so a wrong key fails
    at construction and never inside a refusal."""
    entry = CONTROL.get(key)
    if isinstance(entry, tuple):
        return entry[1]
    if key not in FIELDS:
        raise KeyError(f"{key!r} is not a registered refusal field (core.refusals.FIELDS)")
    raise KeyError(f"{key!r} has no box: its window control is {entry!r}")


def fix_sentence(key: str | None, here: str | None = None) -> str:
    """What the yellow box says under the message: ``"Set it in the 'Bounds file' box in step 2, Prior."``
    for a box entry, the sentence itself for a sentence entry, ``""`` for
    ``field=None``, a None entry or an unknown key. It runs while a refusal is being shown, so it never
    raises for a key of the table: every place the table names is a place of the window, and the pin
    renders every entry.

    ``here`` is the place a page of the look stands on, a step or a part, whose rows are named without the word for a
    box: ``"Set it in 'Batches' on this page."`` when the row stands there, and else
    ``"Set it in 'Batches' in step 3, Training, or step 6, Narrowing round."``; a sentence entry says what
    ``ON_THIS_PAGE`` gives for it, when it gives anything and the page is one ``ASKED_ON`` names for it, else the
    table's own; a part says ``ON_A_PART``'s sentence of what it holds itself, and a step ``ON_A_STEP``'s of a refusal
    of its own run under a setting its page does not show. With no ``here`` the table's own words stand, and no box of
    ``ON_TRAINING_ALONE`` is named."""
    if key is None or (here is None and key in ON_TRAINING_ALONE):
        return ""
    if (key, here) in ON_A_PART:
        return ON_A_PART[(key, here)]
    if (key, here) in ON_A_STEP:
        return ON_A_STEP[(key, here)]
    entry = CONTROL.get(key)
    if isinstance(entry, tuple):
        place, text = entry
        if here is None:
            return f"Set it in the '{text}' box {_in(place)}."
        return f"Set it in '{text}' " + ("on this page." if here in (place if isinstance(place, tuple) else (place,))
                                         else f"{_in(place)}.")
    if here is not None and key in ON_THIS_PAGE and here in ASKED_ON.get(key, (here,)):
        return ON_THIS_PAGE[key]
    return entry or ""
