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
    (``FIELDS``); None for a refusal no single control answers. ``says_what_to_do`` marks one whose
    message says itself how to go on, where the setting named is not what is to be changed: a front
    end adds no place to it. A ValueError, so the callers that still catch one keep working while the
    tree is converted; ``str(exc)`` is the message.
    """

    def __init__(self, message: str, *, field: str | None = None, says_what_to_do: bool = False):
        super().__init__(message)
        self.message = message
        self.field = field
        self.says_what_to_do = says_what_to_do


# The refusal's counterpart: what is judged rather than refused. It lives HERE, beside Refusal, so that a
# module that raises it need not pay for the SBI stack to do so.
class PreflightWarning(UserWarning):
    """A judgement reported instead of refusing: a record's figure that could not be saved, and a record saved
    under its id because another took its name (both the store's)."""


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
    Field("n_directions", "the number of directions to truncate", "5"),                # truncate.DEFAULT_N_DIRECTIONS
    Field("hpd_level", "the HPD level", "0.999"),                                      # truncate.DEFAULT_HPD
    Field("n_samples", "the number of posterior samples", "1000"),                     # set_inference.N_SAMPLES
    Field("num_iterations", "the number of prior-sweep rounds", "50"),                 # PRIOR_SWEEP_ITERATIONS
    Field("sweep_batch", "the candidates per sweep round (0 = automatic)", "0"),       # PRIOR_SWEEP_BATCH
    Field("max_sets", "the maximum number of accepted parameter sets", "175000"),      # PRIOR_SWEEP_MAX_SETS
    Field("walk_step", "the random-walk step", "0.01"),                                # PRIOR_SWEEP_STEP
    Field("stability_units", "the stability duration, in ND units", "1000"),           # STABILITY_SWEEP_ND_UNITS
    Field("min_cluster_size", "the minimum cluster size", "50"),                       # PRIOR_CLUSTER_MIN_SIZE
    Field("min_samples", "the minimum samples per cluster", "10"),                     # PRIOR_CLUSTER_MIN_SAMPLES
    Field("resume_fit", "the kept training to resume", None),
    Field("accept_truncated", "consent to load a non-amortized posterior", None),
    Field("accept_other_observation", "consent to infer on another observation", None),
    Field("name", "the artifact name", None),
    # the name of the observation an inference makes together with it, beside the inference's own name
    Field("observation_name", "the observation's name", None),
    Field("bounds", "the bounds file", None),
    Field("cell", "the cell file", None),
    Field("units", "the units", None),
    # the name a model's ranges are saved under: that of the bounds file and of the cell a save writes
    Field("ranges", "the name of the ranges", None),
    Field("drive_phase", "the drive phase", None),
    Field("device", "the compute device", "auto"),                                     # --device
    Field("model", "the model", None),
    Field("observation", "the observation", None),
    Field("posterior", "the posterior", None),
    Field("prior", "the prior", None),
    # the artifact browser: the artifact a browse action acts on, and its note
    Field("artifact", "the artifact", None),
    Field("note", "the note", None),
    # a run plan (core/plans.py): the file to correct. No default: a plan's own sentences say what a setting left
    # out means.
    Field("plan", "the plan", None),
    # an experiment file (core/experiments.py): the thing to correct is the file, for its own problems and for a
    # condition or a channel the model cannot take
    Field("experiment", "the experiment file", None),
    # the name an experiment typed in the window is saved under (core/Helpers/experiment_draft.py)
    Field("experiment_name", "the experiment's name", None),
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
    # an inference from sets of recordings (core/SBI/set_inference.py): what is checked of each recording given, the
    # frame interval given for those that give none of their own, the variables the recordings record (a name the
    # posterior was not trained on, and a subset its training never drew), and a file's count of columns
    Field("recording", "the recording", None),
    Field("recording_condition", "the recording's condition", None),
    Field("recordings", "the recordings given", None),
    Field("recording_length", "the recording's length", None),
    Field("recording_interval", "the recording's frame interval", None),
    Field("frame_interval", "the frame interval of the recordings that give none of their own", None),
    Field("variables", "the variables the recordings record", None),
    Field("variables_drawn", "the variables the recordings record, as the training drew them", None),
    Field("recording_columns", "the recording's columns", None),
    # a calibration of a set posterior at a design (core/SBI/set_calibration.py): the experiment whose recordings are
    # the design, and the observations simulated there
    Field("design", "the design an experiment gives", None),
    Field("observations", "the number of simulated observations", "1000"),        # set_calibration.OBSERVATIONS
    # the readable predictive check of a set posterior (core/SBI/set_predictive.py): the posterior draws an observation
    # takes, whose default is a rule of its tests and not a constant
    Field("draws", "the number of posterior draws an observation",
          "a hundred times its tests, three a recording and variable read"),
    # the pass rule of a set posterior (core/SBI/set_pass_rule.py): the observations each of its predictive checks
    # simulates, its calibrations' observations and draws being the calibration's own keys
    Field("predictive_observations", "the number of observations each predictive check simulates", "100"),
    # the model builder. Window-only settings: core/tool/fields.py maps each to None.
    Field("param_value", "the parameter's value", None),
    Field("param_min", "the parameter's lower bound", None),
    Field("param_max", "the parameter's upper bound", None),
    Field("init", "the initial condition", None),
    Field("equation", "an equation of the model", None),
    Field("expression", "a named expression of the model", None),
    Field("drive", "a drive of the model", None),
    Field("constant", "a constant of the model", None),
    Field("scale", "a scale of the model", None),
    # the use of each part of a set posterior's input: the held-out rows it reads
    Field("rows", "the number of rows", "8192"),                                       # input_use_sets
    # the identifiability report's map and rough report (core/SBI/local_map.py): the replicates simulated at each
    # point, the route the derivatives are read by, and the points drawn from the prior beside the cells
    Field("replicates", "the replicates simulated at each point", "1024"),             # local_map.REPLICATES
    Field("route", "the route the derivatives are read by", "differences"),            # local_map.MAP_ROUTE
    Field("prior_draws", "the points drawn from the prior", "8"),                      # local_map.PRIOR_DRAWS
    # the trained identifiability report (core/SBI/set_report.py): the narrowing a claim that a variable is needed
    # reaches, none judging no claim, and a posterior trained without one variable, which confirms the claims on it
    Field("threshold", "the narrowing a claim reaches", None),
    Field("confirm", "the confirming posterior", None),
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

# The fewest and the most trainings an average holds, HERE for the same reason: the engine that averages and trains
# them (core/SBI/set_average.py), the window and a run plan each read them, and this is the one module all of them can
# import without torch. The most bounds the work, since every recording an average reads is read by each of its
# members' encoders; the fewest is two, since one training is no average.
FEWEST_AVERAGED = 2
MOST_TRAININGS = 8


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
