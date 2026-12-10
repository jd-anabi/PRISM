"""Refusals: the one exception kind for "asked for, and will not be done", and the field rules that
raise it before anything is spent.

WHY ONE KIND. The window flattened every exception to a red "Error" box with a traceback behind
Details, and the tool guessed from the type: any ValueError printed as a refusal. A refusal and a
crash are different things -- one is answered by changing an input, the other by fixing the code --
so ``Refusal`` is the type both front ends route to the yellow "Check your inputs" box or the
``refused:`` line, and everything else stays a bug with a traceback.

WHY A FIELD KEY. The message is neutral: it names the setting in plain words, the allowed values,
what was given and the default, and never a box, tab, flag or button (a Python keyword may be named:
it is the core API's own word). Each front end appends its own "how to fix here" from a table keyed
by ``field`` (core/gui/fields.py, core/tool/fields.py), so a renamed control is renamed in one place
and a core message can never go stale about it.

WHY BLANK IS A REFUSAL. ``FloatField.value()`` returned 0 on a blank box and the old tabs clamped,
defaulted or forwarded the zero: a blank observation length reached ``math.log(0.0)`` AFTER the
simulation was spent, and the old TSNPE tab's blank direction count was refused with a sentence naming
neither the box nor the default. Here ``None`` is the blank and is refused as one, with the default
in the sentence; the two "0 = automatic" fields accept a typed 0 only.

TORCH-FREE, deliberately: this module imports only the standard library, so the window can run the
rules on the GUI thread at the click, the tool can run them before ``--help`` would cost a torch
import, and ``core.config`` (which imports torch) is never pulled in. The defaults are therefore
literal strings, pinned against ``core.config``'s constants by tests/test_refusals.py.
"""
import math
import os
import warnings
from dataclasses import dataclass
from typing import NoReturn


class Refusal(ValueError):
    """Something asked for that the program will not do.

    ``field`` names the setting at fault by a key every front end can map to its own control or flag
    (``FIELDS``); None for a refusal no single control answers. A ValueError, so the callers that
    still catch one keep working while the tree is converted; ``str(exc)`` is the message.
    """

    def __init__(self, message: str, *, field: str | None = None):
        super().__init__(message)
        self.message = message
        self.field = field


# The refusal's counterpart: what is judged rather than refused. It lives HERE, beside Refusal, and not
# in core.orchestrator (which re-exports this same class), so that a module that raises it need not pay
# for the SBI stack to do so: importing the orchestrator for one class costs about two seconds.
class PreflightWarning(UserWarning):
    """A judgement reported before or instead of refusing: out-of-distribution truth, a truth outside a
    non-amortized posterior's region, T_obs outside the training range, an HPD tighter than recommended,
    cell values the bounds ignore."""


# The GUI routes warnings.showwarning to the log pane at WARNING severity (core/gui/streams.py,
# redirect_streams), and pytest.warns can assert one. The "always" filter defeats Python's
# once-per-location registry: without it a second inference in the same session would stay silent about
# a repeated out-of-distribution truth, which is exactly the case an operator needs told twice. It is
# installed with the class, so every module that can raise one has it in force.
warnings.filterwarnings("always", category=PreflightWarning)


@dataclass(frozen=True)
class Field:
    """One setting the rules can refuse: its key, its neutral description (a lower-case noun phrase,
    spliced into "<What> must be ..." and "<What> is blank ...") and its default as the message shows
    it. ``default`` is None when the rule has no default: a consent, a file, a name, a fixed value."""
    key: str
    what: str
    default: str | None


# The registry: every key raised anywhere under core/ is here (an AST scan in tests/test_refusals.py
# pins it), and both front-end tables map every key here. Each default is the str() of the constant
# named beside it, so a message shows the default as the operator would type it.
FIELDS: dict[str, Field] = {f.key: f for f in (
    Field("t_obs", "the observation length, in seconds", "none: it must be given"),
    Field("num_runs", "the number of training batches", "5000"),                       # TRAINING_NUM_RUNS
    Field("run_size_cap", "the rows-per-batch cap (0 = automatic)", "0"),              # TRAINING_RUN_SIZE
    Field("n_directions", "the number of directions to truncate", "5"),                # truncate.DEFAULT_N_DIRECTIONS
    Field("hpd_level", "the HPD level", "0.999"),                                      # truncate.DEFAULT_HPD
    Field("n_cal", "the number of calibration datasets", "2000"),                      # SBC_N_CAL
    Field("cal_n_scales", "the number of calibration operating points", "200"),        # CAL_N_SCALES
    Field("num_posterior_samples", "the number of posterior samples per calibration dataset", "1000"),
    Field("n_samples", "the number of posterior samples", "1000"),                     # infer_and_visualize
    Field("num_iterations", "the number of prior-sweep rounds", "50"),                 # PRIOR_SWEEP_ITERATIONS
    Field("sweep_batch", "the candidates per sweep round (0 = automatic)", "0"),       # PRIOR_SWEEP_BATCH
    Field("max_sets", "the maximum number of accepted parameter sets", "175000"),      # PRIOR_SWEEP_MAX_SETS
    Field("walk_step", "the random-walk step", "0.01"),                                # PRIOR_SWEEP_STEP
    Field("stability_units", "the stability duration, in ND units", "1000"),           # STABILITY_SWEEP_ND_UNITS
    Field("min_cluster_size", "the minimum cluster size", "50"),                       # PRIOR_CLUSTER_MIN_SIZE
    Field("min_samples", "the minimum samples per cluster", "10"),                     # PRIOR_CLUSTER_MIN_SAMPLES
    Field("hidden_features", "the number of hidden features", "128"),                  # NSF_HIDDEN_FEATURES
    Field("num_transforms", "the number of flow transforms", "8"),                     # NSF_NUM_TRANSFORMS
    Field("learning_rate", "the learning rate", "0.001"),                              # TRAINING_LEARNING_RATE
    Field("stop_after_epochs", "the early-stop patience, in epochs", "20"),            # TRAINING_STOP_AFTER_EPOCHS
    # TRAINING_MAX_NUM_EPOCHS is the largest 32-bit integer, which the trainer reads as no cap at all,
    # so the default is said in words rather than printed as that number
    Field("max_num_epochs", "the maximum number of epochs", "no ceiling"),
    Field("fisher_m", "the Fisher ensemble size per perturbation", "48"),              # REPARAM_FISHER_M
    Field("fisher_dz", "the Fisher central-difference step", "0.1"),                   # REPARAM_FISHER_DZ
    Field("fisher_points", "the number of Fisher operating points", "8"),              # REPARAM_FISHER_POINTS
    Field("checkpoint_every", "the checkpoint cadence, in batches (0 = off)", "50"),   # TRAINING_CHECKPOINT_EVERY
    Field("resume", "the resume policy", "auto"),                                      # build_posterior
    Field("new_run", "consent to start a new simulation cache", None),
    Field("resume_fit", "the kept training to resume", None),
    Field("accept_truncated", "consent to load a non-amortized posterior", None),
    Field("accept_other_observation", "consent to infer on another observation", None),
    Field("name", "the artifact name", None),
    # the name of the observation an inference makes together with it, beside the inference's own name
    Field("observation_name", "the observation's name", None),
    Field("bounds", "the bounds file", None),
    Field("cell", "the cell file", None),
    Field("units", "the units", None),
    Field("recording_spont", "the passive recording", None),
    Field("recording_forced", "the driven recording", None),
    Field("recording_probe", "the probe recording", None),
    Field("drive_amplitude", "the drive amplitude", None),
    Field("drive_frequency", "the drive frequency", None),
    Field("drive_phase", "the drive phase", None),
    Field("chi_f0_si", "the physical chi drive amplitude, in newtons", None),
    Field("chi_n_freqs", "the number of chi probe frequencies", "6"),                  # CHI_N_FREQS
    Field("chi_k_pad", "the number of chi probe slots", "12"),                         # CHI_K_PAD
    Field("chi_max_cycles", "the chi lock-in ceiling, in cycles", "64.0"),             # CHI_MAX_CYCLES
    Field("chi_f0", "the chi drive amplitude (fixed by measurement)", None),
    Field("chi_freq_bounds", "the chi frequency band (fixed by measurement)", None),
    Field("device", "the compute device", "auto"),                                     # --device
    Field("model", "the model", None),
    Field("observation", "the observation", None),
    Field("posterior", "the posterior", None),
    Field("prior", "the prior", None),
    # the artifact browser: the artifact a browse action acts on, and its note
    Field("artifact", "the artifact", None),
    Field("note", "the note", None),
    # a run plan (core/plans.py): the file to correct, and the three settings a plan holds that no stage's
    # rule names. None has a default: a plan's own sentences say what a setting left out means.
    Field("plan", "the plan", None),
    Field("chi_mode", "the kind of observation", None),
    Field("reparam_rotate", "the rotation", None),
    Field("expected_epochs", "the expected number of epochs", None),
    # an experiment file (core/experiments.py): the thing to correct is the file, for its own problems and for a
    # condition or a channel the model cannot take
    Field("experiment", "the experiment file", None),
    # the random seed of a seeded calibration, of the command line's smoke run, of a training on sets of recordings and
    # of a calibration of a set posterior at a design
    Field("seed", "the random seed", "none: one is drawn and recorded"),
    # a training on sets of recordings (core/SBI/set_training.py): its knobs, the statistic sets it reads and the
    # choice of its learned part. The two frames' and the wall-clock budget's defaults are measured or stated where
    # they are given, the budget in minutes on the command line and in seconds to the stage, so none is written here.
    Field("pass_rows", "the rows of a training pass", "32768"),                       # set_training.PASS_ROWS
    Field("validation_rows", "the rows of the validation", "4096"),                   # set_training.VALIDATION_ROWS
    Field("batch_frames", "the frames of a training batch", None),
    Field("call_frames", "the frames of a simulation call", None),
    Field("max_passes", "the most training passes", "1000"),                          # set_training.MAX_PASSES
    Field("wall_s", "the wall-clock budget", None),
    Field("sets", "the statistic sets read", None),
    Field("learned", "the choice of the learned part", None),
    # an averaged training on sets of recordings (core/SBI/set_average.py): how many trainings are trained in turn and
    # averaged, and the finished training of an average stopped between two of its trainings to continue after
    Field("trainings", "the count of trainings", "1"),                             # set_average.train_averaged_sets
    Field("continue_after", "the finished training to continue after", None),
    # an inference from sets of recordings (core/SBI/set_inference.py): what is checked of each recording given, and
    # the frame interval given for those that give none of their own
    Field("recording", "the recording", None),
    Field("recording_condition", "the recording's condition", None),
    Field("recordings", "the recordings given", None),
    Field("recording_length", "the recording's length", None),
    Field("recording_interval", "the recording's frame interval", None),
    Field("frame_interval", "the frame interval of the recordings that give none of their own", None),
    # a calibration of a set posterior at a design (core/SBI/set_calibration.py): the experiment whose recordings are
    # the design, and the observations simulated there
    Field("design", "the design an experiment gives", None),
    Field("observations", "the number of simulated observations", "1000"),        # set_calibration.OBSERVATIONS
    # the readable predictive check of a set posterior (core/SBI/set_predictive.py): the posterior draws an observation
    # takes, whose default is a rule of its tests and not a constant
    Field("draws", "the number of posterior draws an observation", "a hundred times its tests, three a recording"),
    # the pass rule of a set posterior (core/SBI/set_pass_rule.py): the observations each of its predictive checks
    # simulates, its calibrations' observations and draws being the calibration's own keys
    Field("predictive_observations", "the number of observations each predictive check simulates", "100"),
    # the model builder. Window-only settings: core/tool/fields.py maps each to None.
    Field("param_value", "the parameter's value", None),
    Field("param_min", "the parameter's lower bound", None),
    Field("param_max", "the parameter's upper bound", None),
    Field("init", "the initial condition", None),
    Field("x_scale", "the length scale, in nm per non-dimensional unit", None),
    Field("t_scale", "the time scale, in seconds per non-dimensional time unit", None),
    # the diagnostics' knobs, each answered by a flag of its subcommand (core/tool/fields.py); the window's table
    # (core/gui/fields.py) says which of them a control of the window answers
    Field("repeats", "the number of SBC repeats", "10"),                               # sbc_repeats
    Field("n_points", "the number of operating points", "6"),                          # identifiability_laplace
    Field("n_worst", "the number of worst directions to report", "3"),                 # identifiability_rotation
    Field("top_n", "the number of top features per parameter", "4"),                   # identifiability_rotation
    Field("m", "the ensemble size", "32"),                                             # identifiability_laplace
    Field("m_noise", "the noise-floor ensemble size", "128"),                          # identifiability_laplace
    Field("rel", "the relative perturbation", "0.02"),                                 # identifiability_laplace
    Field("min_valid", "the minimum valid fraction", "0.5"),                           # identifiability_laplace
    Field("rows", "the number of rows", "200000"),                                     # channel_ablation
    Field("n_sweep", "the number of sweep points", "33"),                              # channel_ablation
    Field("chi_k_fixed", "the fixed chi probe count", None),
    # the probe checks' knobs, each answered by a flag of the probes subcommand, as the diagnostics' are. The four
    # grids and the phase threshold have no default value: without them the check follows a rule (the configured
    # band and drive, this cell's lengths, the configured cycle ceiling; the phase not judged), which the help
    # states in words.
    Field("probe_seed", "the probe check's random seed", "0"),                         # probe_band, probe_mask, probe_drive
    Field("probe_lengths", "the recording lengths, in seconds", None),
    Field("probe_multipliers", "the probe frequencies, as multiples of the peak frequency", None),
    Field("probe_drives", "the non-dimensional drive amplitudes", None),
    Field("band_repeats", "the number of noise repeats per point", "24"),              # probe_band
    Field("probe_cycle_caps", "the lock-in ceilings, in drive cycles", None),
    Field("cv_max", "the largest amplitude spread that passes", "0.2"),                # probe_band
    Field("phase_max", "the largest phase spread that passes, in radians", None),
    Field("snr_min", "the smallest signal over the lock-in floor that passes", "3.0"), # probe_band
    Field("sup_min", "the smallest own-peak power fraction that passes", "0.5"),      # probe_band
    Field("band_peak_window", "the own-peak window, as a fraction of the peak frequency", "0.1"),  # probe_band
    # the mask audit's own sizes: training's batch count and rows per batch keys state training's
    # defaults, which are not the audit's
    Field("mask_num_runs", "the number of training batches to audit", "12"),         # probe_mask
    Field("mask_run_size", "the rows per audited batch", "32"),                       # probe_mask
    # the drive check's own knobs: its recording length and repeat count are not training's or the
    # band check's, and without strengths it follows a rule (a fixed sixteen plus the configured chi drive)
    Field("drive_t_obs", "the driven recording length, in seconds", "5.0"),           # probe_drive
    Field("drive_repeats", "the number of noise repeats per drive strength", "16"),   # probe_drive
    Field("drive_detune", "the drive frequency, as a multiple of the peak frequency", "1.4"),  # probe_drive
    Field("drive_strengths", "the non-dimensional drive strengths", None),
    Field("free_min", "the own-peak power fraction that counts as free-running", "0.7"),       # probe_drive
    Field("captured_max", "the own-peak power fraction that counts as captured", "0.1"),       # probe_drive
    Field("drive_peak_window", "the own-peak window, as a fraction of the peak frequency", "0.02"),  # probe_drive
    Field("clarity_min", "the smallest peak clarity that counts as an oscillation", "3.0"),    # probe_drive
)}


def missing_values_phrase(label: str, missing) -> str:
    """"missing ND parameters the bounds file requires: k_gs, gamma" -- the ONE wording for a cell
    that does not supply something the bounds file declares.

    A fragment, deliberately: ``cli.validate_gt_file`` returns it as one of its problem strings,
    which the Inference step joins with "; ", while ``SimConfig._fill_checked`` puts "Cell file is " in
    front and a period after -- so the dry run and the refusal say the same words. ``label`` is used
    AS GIVEN (the callers pass the plural, "ND parameters") and is never pluralised here. Here rather
    than in ``core/cli.py`` because ``core/sim_config.py`` cannot import ``core/cli.py``.
    """
    return f"missing {label} the bounds file requires: {', '.join(str(n) for n in missing)}"


def describe(key: str) -> str:
    """The neutral noun phrase for a field key ("the observation length, in seconds"). KeyError on
    an unregistered key: a message can only be built for a field a front end can map to a control."""
    return FIELDS[key].what


def _what(key: str) -> str:
    """describe(key) as the start of a sentence."""
    what = describe(key)
    return what[0].upper() + what[1:]


def default_text(value: str) -> str:
    """" (default 5000)": the one form a default takes, in a refusal line and in the tool's help
    alike, so the two never print it two ways."""
    return f" (default {value})"


def default_clause(key: str) -> str:
    """" (default 5000)", or "" for a field with no default."""
    default = FIELDS[key].default
    return "" if default is None else default_text(default)


def refuse(key: str, message: str) -> NoReturn:
    """A Refusal for ``key`` with the field's default clause appended to the caller's own sentence,
    which carries its own period. For the refusals whose rule is not one of the ``require_*`` shapes
    below: a direction count above the latent width, a device that is not there."""
    raise Refusal(message + default_clause(key), field=key)


def _blank(key: str) -> NoReturn:
    raise Refusal(f"{_what(key)} is blank{default_clause(key)}.", field=key)


def require_given(key: str, value):
    """None (a blank box) is refused; anything else is returned as given, uncoerced and unjudged."""
    if value is None:
        _blank(key)
    return value


def require_finite(key: str, value) -> float:
    """A blank, NaN or an infinity is refused; the value is returned as a float. The one rule for a
    field that may be zero or negative (the drive phase)."""
    if value is None:
        _blank(key)
    v = float(value)
    if not math.isfinite(v):
        raise Refusal(f"{_what(key)} must be a finite number; got {value!r}{default_clause(key)}.", field=key)
    return v


def require_positive(key: str, value) -> float:
    """A blank, a non-finite value or one at or below 0 is refused; the value is returned as a float.
    Formatted with :g, so 5000.0 reads as 5000 and NaN as nan."""
    if value is None:
        _blank(key)
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise Refusal(f"{_what(key)} must be greater than 0; got {v:g}{default_clause(key)}.", field=key)
    return v


def require_at_least(key: str, value, minimum: int) -> int:
    """A blank, a number with a fractional part or a value below ``minimum`` is refused; the value is
    returned as an int. ``minimum`` is 1 for a count, 0 for the two "0 = automatic" fields and the
    checkpoint cadence, 2 for the minimum cluster size. The rule text is "at least <minimum>".

    A whole value of any kind passes as the int it is (10000, 10000.0, 1e4, a numpy integer); one with a
    fractional part, 10000.5, is refused rather than cut to 10000 without a word. A text is read by
    ``int()`` as it always was, so "7" passes and a text that is no whole number raises its bare error."""
    if value is None:
        _blank(key)
    v = int(value)
    if not isinstance(value, (str, bytes, bytearray)) and v != value:
        raise Refusal(f"{_what(key)} must be a whole number; got {value}{default_clause(key)}.", field=key)
    if v < minimum:
        raise Refusal(f"{_what(key)} must be at least {minimum}; got {v}{default_clause(key)}.", field=key)
    return v


def require_between(key: str, value, lo, hi, *, open_lo: bool = False, open_hi: bool = False) -> float:
    """A blank or a value outside [lo, hi] is refused (an open end excludes its bound; NaN fails
    every comparison and so is outside every interval); the value is returned as a float."""
    if value is None:
        _blank(key)
    v = float(value)
    inside = (lo < v if open_lo else lo <= v) and (v < hi if open_hi else v <= hi)
    if not inside:
        ends = " (exclusive)" if (open_lo or open_hi) else ""
        raise Refusal(f"{_what(key)} must be between {lo:g} and {hi:g}{ends}; got {v:g}"
                      f"{default_clause(key)}.", field=key)
    return v


def require_choice(key: str, value, choices: tuple) -> str:
    """A blank or a value outside ``choices`` is refused, the choices listed in the caller's order;
    the value is returned as a str."""
    if value is None:
        _blank(key)
    v = str(value)
    if v not in choices:
        raise Refusal(f"{_what(key)} must be one of {', '.join(choices)}; got {value!r}"
                      f"{default_clause(key)}.", field=key)
    return v


def require_file(key: str, path, what: str | None = None) -> str:
    """A blank path or one that names no file is refused; the path is returned as a str. ``what`` is
    the input kind the blank sentence names ("cell", "bounds", "passive recording"); without it the
    field's own description stands in. A directory is not the file."""
    if path is None or not os.fspath(path).strip():
        kind = what or describe(key)
        raise Refusal(f"{_what(key)} is blank: no {kind} file was given{default_clause(key)}.", field=key)
    p = os.fspath(path)
    if not os.path.isfile(p):
        raise Refusal(f"{_what(key)} was not found: {p!r}{default_clause(key)}.", field=key)
    return p


# The note limit, HERE and not in core/config.py: this module imports only the standard library on
# purpose (see the module docstring), the registry's own defaults are already literals pinned against
# config.py by tests/test_refusals.py, and a one-line description's length is not a science constant.
NOTE_MAX_CHARS = 200


def require_note(key: str, text: str) -> str:
    """The trimmed note, or a Refusal. One LINE, at most NOTE_MAX_CHARS characters; "" clears it.

    Surrounding whitespace is trimmed -- the one transformation this module allows, because it changes
    no meaning -- and everything else is refused rather than fixed: a line break or a tab left
    INSIDE the text refuses, and so does a note over the limit, whose message gives the limit and the
    length given. A blank box (None) and an all-whitespace note are not refusals: both mean "clear it"
    and both come back as "", which is what ``ArtifactStore.set_note`` writes for no note.
    """
    trimmed = "" if text is None else str(text).strip()
    if not trimmed:
        return ""
    if any(ch in trimmed for ch in "\n\r\t"):
        raise Refusal(f"{_what(key)} must be one line; got {trimmed!r}{default_clause(key)}.", field=key)
    if len(trimmed) > NOTE_MAX_CHARS:
        raise Refusal(f"{_what(key)} must be at most {NOTE_MAX_CHARS} characters; got "
                      f"{len(trimmed)}{default_clause(key)}.", field=key)
    return trimmed
