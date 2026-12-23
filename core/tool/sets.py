"""``python -m core sets <mode>``: training, inferring on and checking sets of recordings made under an experiment's
conditions.

``train`` trains a set posterior on a prior over the rows an experiment's family draws (core/SBI/set_training.py), or,
given ``--trainings``, several in turn, each from its own seed, and averages them (core/SBI/set_average.py);
``average`` averages several set trainings of one design into one posterior that draws from each in turn, written as a
posterior of its own (core/SBI/set_average.py), ``--posterior`` given once a member, the first's coordinates the
average's; ``infer`` draws from one given bench recordings, each under one of the experiment's conditions or under none,
or given a cell's values simulated at a design (core/SBI/set_inference.py), ``--experiment`` with ``--recording`` and
``--cell`` with ``--design`` one or the other; ``sbc`` calibrates one at a design, the recordings an experiment gives, on observations
simulated there (core/SBI/set_calibration.py); ``ppc`` checks one's draws against an observation by statistics a person
can read, at a design or on one observation an inference wrote (core/SBI/set_predictive.py), ``--design`` and
``--observation`` one or the other, and ``--observations`` and ``--no-references`` a usage error beside
``--observation``; ``pass-rule`` judges one by the pass rule, a calibration and a predictive check at each of its
designs, a design that is an earlier one's recordings read as that one and not checked again, each check's record
written and the rule's naming them, reported once each, in that order (core/SBI/set_pass_rule.py); ``step`` checks
whether one reads observations simulated at half the step as it reads them at the step, at a design, and ``input-use``
how far its loss rises when each part of the input its encoder reads is replaced by its mean (core/SBI/set_checks.py);
``round`` narrows one at an observation an inference wrote, training a posterior on rows drawn from the prior inside a
region along the posterior's own principal axes, at the observation's design, and an average into as many trainings as
it holds, averaged, its trainings reported before it (core/SBI/set_rounds.py); ``timing`` times a short set training,
its preparation, one pass and its validation, and estimates the training's length up to its cap, keeping no training and
no posterior (``set_training.time_sets``); and ``smoke`` runs the sets of recordings end to end at small sizes on the
card (THE CARD TEST below). Each mode is a parser of its own, as ``artifacts`` builds its modes (core/tool/browse.py),
so a flag that means nothing to a mode is an argparse error rather than a setting silently ignored; every parser of the
family is built with ``allow_abbrev=False``, so a prefix of a longer option is no option.

THE EXPERIMENT is named by its name: the file of that name, with ``.json``, in the model's folder of experiments, read
when the handler runs; or by the bench folder's name, a slash and its name (a backslash read as the slash), the file of
that name in the model's folder of bench experiments inside it (``config.bench_experiments_folder``). A name with any
other folder in it is a usage error. ``sbc``'s, ``ppc``'s and ``step``'s ``--design``, and ``infer``'s beside
``--cell``, name one the same way; a design file the reader refuses is refused under the design, since there it is the
design that is at fault. The pass rule's three designs need no file: each is made from the experiment the posterior was
trained for, and a file of its name stands for it only when it holds the same recordings, under the posterior's
variables and ranges (core/SBI/check_sets.py).

THE FLAGS. Every flag is one keyword of its stage, given only when the flag is, so that each default stays with the
stage that owns it. Three are not handed on as typed. ``--budget-minutes`` is given in minutes, and the handler hands
the trainer its budget in seconds, the unit the trainer takes; a budget that is not a finite number of minutes above 0
is refused here, before anything is loaded, in the minutes typed. Each ``--set`` is a statistic set's name, alone for
the whole set or followed by ``=`` and the numbers or groups chosen from it, separated by commas. And ``--seed``, when
not given, is drawn and handed on, so that the record names the seed the training ran
with; a resumed training's own is read from it instead, since a resume with another seed is refused, and a
continuation after a finished training of an average (``--continue-after``) hands none on, since the average's own
seeds are the ones its trainings left are trained from, and so does ``round``'s, a round of an average continued after
its last finished training. ``train``'s ``--trainings`` and ``--continue-after`` are handed on as typed, as is
``round``'s ``--continue-after``, and an average's trainings are reported before it. Each
``--recording`` is one recording: its file, then ``=`` and the condition it was recorded under (``spontaneous`` for
none), then, after ``@``, the seconds between its frames. The condition is after the last ``=`` and its frame interval
after the ``@`` that follows it, so a file's name may hold either. ``--frame-interval`` is the inference's own keyword,
the frame interval of each recording that gives none after ``@``, checked by the inference under a key of its own; a
recording given none by either the inference refuses. Since ``spontaneous`` stands for no condition, an experiment
holding a condition of that name is refused under the experiment, once it is read and before any recording is.
``sbc``'s, ``ppc``'s, ``pass-rule``'s, ``step``'s and ``input-use``'s ``--seed``, when not given, is not handed on: the
check draws one and records it. ``pass-rule``'s ``--design`` is handed on as typed, a name of the rule's own designs,
and when not given nothing is: the rule checks every design of the posterior.
``ppc``'s ``--no-references`` hands on ``references=False`` when given, and nothing otherwise; ``sbc``'s
``--half-step`` hands on ``half_step=True``, a calibration at half the step beside its control at the step, when
given, and nothing otherwise.
``round``'s ``--seed`` and ``--budget-minutes`` are ``train``'s, a resumed round's seed its own; its ``--hpd-level`` and
``--n-directions`` answer to ``--level`` and ``--directions`` too, the flags a refusal of the level or the count names.
``timing``'s flags are ``train``'s but ``--resume-fit``, ``--trainings`` and ``--continue-after``, since it times one
training and resumes nothing, and are handed on as ``train``'s are. ``infer``'s ``--observation-name`` is the name its
observation is written under, handed on only when given. ``infer``'s two forms are one or the other: recordings
(``--experiment`` and ``--recording``, ``--frame-interval`` theirs) or a cell simulated at a design (``--cell``, its
file handed on as typed, and ``--design``, ``--seed`` its simulation's, handed on only when given, so that the stage
draws one and records it); both, neither, a flag of one form without its other, ``--seed`` beside recordings and
``--frame-interval`` beside a cell are usage errors, and the cell's form is handed the configuration's device.

THE CONSENTS. ``--accept-truncated``, on every mode that loads a set posterior, ``infer``, ``sbc``, ``ppc``,
``pass-rule``, ``step``, ``input-use`` and ``round``, consents to reading a narrowed posterior, and on ``average`` to averaging the narrowed
trainings of one narrowing round into a narrowed average, whose record names it; ``--accept-other-observation``, on
the two modes that read recorded recordings, ``infer`` and ``ppc``, consents to a narrowed posterior's reading
recordings other than the observation its region was drawn around. When either is given, the loader is handed
``accept`` (``config_args.accept_from``), and so are ``infer``'s, ``ppc``'s and ``average``'s stages; when neither is,
nothing is handed on, so that a narrowed posterior is refused by its loader, or narrowed trainings by the average, each
saying what it needs. A narrowed average is read later only with the consent to read a narrowed posterior.

THE CONFIGURATION. ``config_args.add_config_flags`` adds no flag of the kind of observation, which is sets of
recordings alone, and the parsers' defaults build the configuration. The configuration's banner says the kind of
observation is sets of recordings.

THE MODEL. A model of one's own whose drives enter at its entry points is the family's own, and the configuration admits
it (``config_args.make_cfg``), as it does for ``prior``.
``sets train`` takes the prior ``prior`` builds for that model on its own kernel (``set_records.load_training_prior``),
and refuses one an earlier PRISM made.

THE CARD TEST (``smoke``, ``smoke_sets``). The model, the bounds file and the experiment that ``--model``, ``--bounds`` and
``--experiment`` name, all three or none; with none, the typed 3D model over its own tier-1 box and its development
experiment. Its prior is built on its own kernel over the same box at the build's own sizes (or the prior ``--prior``
names, loaded), then, in small sizes on the card, each stage a public stage of its own: a training of three passes on the
experiment's family; a calibration at the spontaneous pair and a step check at the usual set, ``bench``, both the sets the
pass rule reads for a posterior trained for the experiment (``check_sets.read``); the use of each part of the input;
recordings simulated at the usual set, written as the files ``sets infer`` reads and inferred from as ``sets infer``
infers, the observation that inference writes read back and its digest held to the recordings written; a predictive check
of that observation; a narrowing round of two passes around it; and an inference from the narrowed posterior on the same
files, the posterior read with the consent to read a narrowed one. A round narrows a posterior of one variable alone, so
for an experiment of several the card test leaves out the last two, and says so. Each stage is framed on the console
(its banner, then its seconds, or the stage it failed in), and each record it writes is reported. The stages' seeds are
the seed given and those after it, one a stage, so that no stage draws what another drew. It writes to a fresh temporary
store unless ``--store-root`` names one, and the recordings it simulates are written in a folder of their own inside
that store. It shows that the route runs on the card, not that anything is calibrated: at these sizes no check has
power.

Torch-free at import, like every parser module: the stage modules are imported inside the handlers, so ``--help``
costs no torch import.
"""
import logging
import math
import random
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from . import config_args, help_defaults
from .config_args import UsageError, add_config_flags, add_name_flags, knobs, report

log = logging.getLogger(__name__)

#: What Ctrl-C leaves behind in a training: the posterior is written only when the training ends, and the training
#: is kept, after its last saved pass, when a [fit] line says so.
TRAIN_INTERRUPT_NOTE = ("a training on sets of recordings writes its posterior only when it finishes. If a [fit] line "
                        "above says the training is kept as fit <id>, the same command with --resume-fit <id> "
                        "continues it from its last saved pass, and a training of an average goes on to the "
                        "trainings after it and the average (give no --seed, or that training's own); otherwise "
                        "nothing was kept, and the same command starts it again. An average stopped between two of "
                        "its trainings keeps those finished: the same command with --continue-after <id>, the last "
                        "finished, and no --seed, trains the rest and the average.")
#: What Ctrl-C leaves behind in an inference: its observation's record, when the stop falls between its two records.
INFER_INTERRUPT_NOTE = ("an inference from sets of recordings writes its observation's record and then its "
                        "inference's, each only once it is whole. A stop between the two leaves the observation alone: "
                        "python -m core artifacts list observation shows it, newest first, and python -m core artifacts "
                        "rm observation <id> removes it. The same command starts the inference again.")

#: What Ctrl-C leaves behind in a calibration: nothing, since its record is written only once it is whole.
SBC_INTERRUPT_NOTE = ("a calibration of a set posterior writes its record only once it is whole, so nothing was kept; "
                      "the same command starts it again.")
#: What Ctrl-C leaves behind in a predictive check: nothing, since its record is written only once it is whole.
PPC_INTERRUPT_NOTE = ("a predictive check of a set posterior writes its record only once it is whole, so nothing was "
                      "kept; the same command starts it again.")
#: What Ctrl-C leaves behind in the pass rule: the checks it finished, each its own record; its own record none.
PASS_RULE_INTERRUPT_NOTE = ("the pass rule of a set posterior writes each check's record as the check finishes and its "
                            "own record only once every design is checked, so the checks it finished are kept and the "
                            "rule's record is not: the [sets] lines above name each as it was written, and python -m "
                            "core artifacts list calibration shows them, newest first. The same command runs the rule "
                            "again, every check with it.")
#: What Ctrl-C leaves behind in a step check: nothing, since its record is written only once it is whole.
STEP_INTERRUPT_NOTE = ("a step check of a set posterior writes its record only once it is whole, so nothing was kept; "
                       "the same command starts it again.")
#: What Ctrl-C leaves behind in an input use: nothing, since its record is written only once it is whole.
INPUT_USE_INTERRUPT_NOTE = ("a check of a set posterior's use of each part of its input writes its record only once it "
                            "is whole, so nothing was kept; the same command starts it again.")
#: What Ctrl-C leaves behind in a narrowing round: as a training, its kept round after its last saved pass.
ROUND_INTERRUPT_NOTE = ("a narrowing round writes its posterior only when it finishes. If a [fit] line above says the "
                        "round is kept as fit <id>, the same command with --resume-fit <id> continues it from its last "
                        "saved pass, in the region its rows were drawn in, and a round of an average goes on to the "
                        "trainings after it and the average (give no --seed, or that training's own); otherwise "
                        "nothing was kept, and the same command starts it again, drawing the same region. A round of "
                        "an average stopped between two of its trainings keeps those finished: the same command with "
                        "--continue-after <id>, the last finished, and no --seed, trains the rest in the region the "
                        "finished ones were drawn in, never drawn again, and the average.")
#: What Ctrl-C leaves behind in an average: nothing, since its record is written only once it is whole.
AVERAGE_INTERRUPT_NOTE = ("an average of set posteriors writes its record only once it is whole, so nothing was kept; "
                          "the same command starts it again.")
#: What Ctrl-C leaves behind in a timing: nothing, since it keeps no training and writes its record only once whole.
TIMING_INTERRUPT_NOTE = ("the timing of a set training keeps no training and writes its record only once it is whole, "
                         "so nothing was kept; the same command starts it again.")
#: What Ctrl-C leaves behind in the card test: the records of the stages it finished, in its store.
SMOKE_INTERRUPT_NOTE = ("the card test of sets of recordings writes each stage's records as the stage ends, in the "
                        "store its [smoke] line names. The stage stopped kept nothing of its own, but a training or a "
                        "round stopped after a saved pass is kept, as a [fit] line above says. Nothing resumes the card "
                        "test: the same command runs it again, in a fresh store unless --store-root names one.")

_TRAIN = "sets train"
_INFER = "sets infer"
_SBC = "sets sbc"
_PPC = "sets ppc"
_PASS_RULE = "sets pass-rule"
_STEP = "sets step"
_INPUT_USE = "sets input-use"
_ROUND = "sets round"
_TIMING = "sets timing"
_SMOKE = "sets smoke"
_TRAIN_KNOBS = ("pass_rows", "validation_rows", "batch_frames", "call_frames", "max_passes", "resume_fit", "trainings",
                "continue_after")
_TIMING_KNOBS = tuple(knob for knob in _TRAIN_KNOBS if knob not in ("resume_fit", "trainings", "continue_after"))
_ROUND_KNOBS = ("hpd_level", "n_directions", "pass_rows", "validation_rows", "batch_frames", "max_passes",
                "resume_fit", "continue_after")

#: What the card test runs on when nothing is named: its model, the bounds file of the model's own folder it is configured
#: over and its prior built over, and the experiment it trains for.
SMOKE_MODEL, SMOKE_BOUNDS, SMOKE_EXPERIMENT = "HAIRBUNDLEGATINGSPRING3D", "master_tier1.txt", "development"
#: The two sets made from its experiment that it reads: the one it calibrates at, and the usual set, which its step check,
#: its inferences, its predictive check and its round are at.
SMOKE_DESIGNS = SMOKE_PAIR, SMOKE_BENCH = "spontaneous-pair", "bench"
#: Its stages, in their order, those of the narrowing round, which takes one variable, and its small sizes.
SMOKE_STAGES = ("prior", "train", "sbc", "step", "input-use", "infer", "ppc", "round", "infer narrowed")
SMOKE_ROUND_STAGES = ("round", "infer narrowed")
SMOKE_TRAINING = {"pass_rows": 256, "validation_rows": 128, "max_passes": 3}
SMOKE_CALIBRATION = {"observations": 8, "n_samples": 50}
SMOKE_STEP = {"observations": 8}
SMOKE_INPUT_USE = {"rows": 64}
SMOKE_SAMPLES = 200
SMOKE_ROUND = {"pass_rows": 256, "validation_rows": 128, "max_passes": 2}


def value_flag(p, leaf, *flags, help, **kw):
    """One flag of the mode ``leaf`` ("sets train"), by its name and any other it answers to, its help ending with
    the default clause the help table gives it, so that the table, not this module, states every default."""
    action = p.add_argument(*flags, help=help, **kw)
    clause = help_defaults.default_for(leaf, action)
    if clause:
        action.help = help + clause
    return action


# ── what a flag gives ────────────────────────────────────────────────────────────────────────────────────────────────
def experiment_name(name: str, flag: str = "--experiment", example: str = "development") -> str:
    """``flag``'s name of an experiment: its name, or the bench folder's name, a slash and its name, for one of the
    model's bench experiments (a backslash read as the slash), given back with the slash; a usage error for a name that
    is empty or holds any other folder."""
    from core.experiments import BENCH_FOLDER
    folder, slash, stem = str(name or "").replace("\\", "/").rpartition("/")
    if (slash and folder != BENCH_FOLDER) or not stem or stem in (".", "..") or Path(stem).name != stem:
        raise UsageError(f"{flag} {name!r}: name an experiment of the model's by its name, the name of its file "
                         f"in the model's folder of experiments without .json, with no folder but {BENCH_FOLDER}/ for "
                         f"a bench experiment: {example}, or {BENCH_FOLDER}/bench_1, say.")
    return f"{BENCH_FOLDER}/{stem}" if slash else stem


def _chosen_sets(specs) -> "tuple | None":
    """Each ``--set`` as the trainer takes it, ``(name, numbers or None)``; None when no ``--set`` was given."""
    if not specs:
        return None
    chosen = []
    for spec in specs:
        name, sep, parts = str(spec).partition("=")
        numbers = tuple(parts.split(",")) if sep else None
        if not name or (sep and not all(numbers)):
            raise UsageError(f"--set {spec!r}: write a statistic set's name, alone for the whole set, or followed by = "
                             f"and the numbers or groups chosen from it, separated by commas: generic, or "
                             f"generic=spectrum,peak.")
        chosen.append((name, numbers))
    return tuple(chosen)


def _given_recordings(specs):
    """Each ``--recording`` as the inference takes it, its frame interval None when it gives none after ``@``."""
    from core.SBI.set_inference import GivenRecording
    given = []
    for spec in specs:
        path, sep, rest = str(spec).rpartition("=")
        condition, at, seconds = rest.partition("@")
        interval = None
        if at:
            try:
                interval = float(seconds)
            except ValueError:
                interval = None
        if not sep or not path or not condition or (at and interval is None):
            raise UsageError(f"--recording {spec!r}: write the recording's file, then = and the condition it was "
                             f"recorded under (spontaneous for none), then, if --frame-interval does not give it, @ and "
                             f"the seconds between its frames: bench.npy=tone@0.001.")
        given.append(GivenRecording(path, None if condition == "spontaneous" else condition, interval))
    return given


def config_of(args):
    """The configuration the shared flags describe, a model of one's own with entry points among those it admits, and
    its banner: the model, the kind of observation, sets of recordings, the device, the bounds file and the parameters'
    order, which every command prints."""
    cfg = config_args.make_cfg(args)
    print(f"[cfg] model={cfg.model} mode=SETS device={cfg.hw.device}", flush=True)
    print(f"[cfg] bounds={args.bounds}", flush=True)
    print(f"[cfg] ND order:      {list(cfg.params_dict.keys())}", flush=True)
    print(f"[cfg] rescale order: {list(cfg.rescale_params.keys())}", flush=True)
    return cfg


def experiment_of(cfg, name: str):
    """The experiment ``name`` (``experiment_name``'s) of the configuration's model: in its folder of experiments, or
    in its folder of bench experiments for a name below it."""
    return config_args.read_experiment(cfg.model, name)


def _design(cfg, name: str):
    """The experiment named ``name`` read as a design, from the file of that name; a file the reader refuses refused
    under the design."""
    from core import experiments
    from core.refusals import Refusal
    try:
        return experiment_of(cfg, name)
    except experiments.ExperimentRefusal as error:
        raise Refusal(str(error), field="design") from None


def design_for(cfg, posterior, name: str):
    """The design named ``name`` (``experiment_name``'s) the posterior ``posterior`` is checked at, or a cell is
    simulated at for it: for a name below the bench folder, the bench experiment of that name (``_design``); else read
    as the pass rule reads each of its designs (``set_pass_rule.read_design``): from the model's folder of experiments,
    the file of that name when it is of the posterior's variables, else the one twin named after it that is; and, for
    one of the rule's three with no such file of the posterior's ranges and of that set's recordings, made from the
    experiment it was trained for."""
    if "/" in name:
        return _design(cfg, name)
    from core.SBI import set_pass_rule
    return set_pass_rule.read_design(cfg, posterior, name)


def _budget_s(minutes) -> "float | None":
    """``--budget-minutes`` in seconds, None when not given; refused, in the minutes typed, for one that is not a finite
    number of minutes above 0 or whose seconds are past a finite number."""
    if minutes is None:
        return None
    if not math.isfinite(minutes) or minutes <= 0 or not math.isfinite(minutes * 60.0):
        from core.refusals import Refusal
        raise Refusal(f"The wall-clock budget is a finite number of minutes above 0; got {minutes:g}.", field="wall_s")
    return minutes * 60.0


def consents_of(args) -> dict:
    """``{"accept": the consents given}`` when ``--accept-truncated`` or ``--accept-other-observation`` is given,
    nothing otherwise, so that each consent stays the loader's and the stage's to ask for."""
    if getattr(args, "accept_truncated", False) or getattr(args, "accept_other_observation", False):
        return {"accept": config_args.accept_from(args)}
    return {}


def _seed(args, store) -> "int | None":
    """``--seed``; a resumed training's or round's own when not given; None for a continuation after a finished training
    of an average, whose next training's seed is the average's; drawn when none of these is."""
    if args.seed is not None:
        return args.seed
    if getattr(args, "continue_after", None) is not None:
        return None
    seed = None
    if getattr(args, "resume_fit", None) is not None:
        from core.SBI import set_fit_state
        seed = (set_fit_state.kept_set_fit(store, args.resume_fit).identity.get("settings") or {}).get("seed")
    return random.randrange(2 ** 31) if seed is None else seed


def _refuse_a_condition_named_spontaneous(experiment) -> None:
    """Refuse, under the experiment, an experiment holding a condition named ``spontaneous``: a ``--recording``'s
    condition of that name stands for none, so no recording could be under it."""
    if any(condition.name == "spontaneous" for condition in experiment.conditions):
        from core.refusals import Refusal
        raise Refusal(f"The experiment '{experiment.name}' holds a condition named 'spontaneous', and a recording's "
                      f"condition spontaneous stands for no condition: rename the condition in the experiment's file.",
                      field="experiment")


# ── the handlers ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _fit(args, store, stage, names) -> int:
    """A training on sets of recordings or its timing, ``stage`` the stage the flags reach, read when called, and
    ``names`` its knobs handed on as typed: the prior loaded, the experiment read and the seed drawn when not given. An
    average's trainings are reported before it."""
    name = experiment_name(args.experiment)
    sets = _chosen_sets(args.sets)
    wall_s = _budget_s(args.budget_minutes)
    from core.SBI import set_models, set_records
    cfg = config_of(args)
    prior = set_records.load_training_prior(store, cfg, args.prior)
    experiment = experiment_of(cfg, name)
    set_models.refuse_mixed_units(cfg.model, experiment)      # the timing's stage is the trainer's own, which does not ask
    cfg = cfg.at_frame_interval(experiment.frame_interval)
    seed = _seed(args, store)
    given = knobs(args, *names)
    if sets is not None:
        given["sets"] = sets
    if wall_s is not None:
        given["wall_s"] = wall_s
    if seed is not None:
        given["seed"] = seed
    made = stage()(cfg, prior, experiment, learned=not args.no_learned, device=str(cfg.hw.device), name=args.name,
                   note=args.note, store=store, **given)
    report(*getattr(made, "members", ()), made)
    return 0


def _averaged_training():
    from core.SBI import set_average
    return set_average.train_averaged_sets


def _timed_training():
    from core.SBI import set_training
    return set_training.time_sets


def _train(args, store) -> int:
    return _fit(args, store, _averaged_training, _TRAIN_KNOBS)


def _timing(args, store) -> int:
    return _fit(args, store, _timed_training, _TIMING_KNOBS)


def _average(args, store) -> int:
    from core.SBI import set_average
    cfg = config_of(args)
    average = set_average.average_sets(cfg, args.posteriors, name=args.name, note=args.note, store=store,
                                       **consents_of(args))
    report(average)
    return 0


def _cell_form(args) -> bool:
    """Whether ``infer`` simulates a cell at a design (``--cell``, ``--design``) rather than reading recordings
    (``--experiment``, ``--recording``); a usage error for both forms or neither, a flag of one form without its other,
    and ``--seed`` beside recordings or ``--frame-interval`` beside a cell."""
    cell = args.cell is not None or args.design is not None
    recorded = args.experiment is not None or bool(args.recordings)
    if cell and recorded:
        raise UsageError("--cell and --design simulate a cell at a design, and --experiment and --recording read "
                         "recordings: give one or the other.")
    if not cell and not recorded:
        raise UsageError("give --experiment and --recording to read recordings, or --cell and --design to simulate a "
                         "cell at a design.")
    if cell:
        if args.cell is None:
            raise UsageError("--design names the design a cell is simulated at: give the cell's file with --cell.")
        if args.design is None:
            raise UsageError("--cell is simulated at a design: name it with --design.")
        if args.frame_interval is not None:
            raise UsageError("--frame-interval is the frame interval of recordings given: a cell is simulated at its "
                             "design's own.")
        return True
    if args.experiment is None:
        raise UsageError("--recording is read under an experiment: name it with --experiment.")
    if not args.recordings:
        raise UsageError("--experiment names the experiment recordings were made under: give each with --recording.")
    if args.seed is not None:
        raise UsageError("--seed seeds a cell's simulation: it means nothing beside recordings.")
    return False


def variables_of(args) -> dict:
    """``--variables`` as the inference and the checks at a design take it, ``{"variables": (name, ...)}`` in the order
    given, or nothing when it was not given, so that the stage reads every channel; a usage error for an empty name
    among them."""
    if args.variables is None:
        return {}
    names = tuple(part.strip() for part in str(args.variables).split(","))
    if not all(names):
        raise UsageError(f"--variables {args.variables!r}: name each variable read, comma-separated with no empty name "
                         f"among them: x,p, say.")
    return {"variables": names}


def _infer(args, store) -> int:
    variables = variables_of(args)
    if _cell_form(args):
        return _infer_cell(args, store, variables)
    name = experiment_name(args.experiment)
    given = _given_recordings(args.recordings)
    from core.SBI import set_inference, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    experiment = experiment_of(cfg, name)
    _refuse_a_condition_named_spontaneous(experiment)
    inference = set_inference.infer_sets(cfg, posterior, experiment, given, name=args.name, note=args.note,
                                         store=store, **knobs(args, "n_samples", "frame_interval", "observation_name"),
                                         **variables, **consents_of(args))
    return _inference_reported(store, inference)


def _infer_cell(args, store, variables: dict) -> int:
    name = experiment_name(args.design, "--design", "bench")
    from core.SBI import set_inference, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    design = design_for(cfg, posterior, name)
    inference = set_inference.infer_cell_sets(cfg, posterior, design, args.cell, device=str(cfg.hw.device),
                                              name=args.name, note=args.note, store=store,
                                              **knobs(args, "seed", "n_samples", "observation_name"),
                                              **variables, **consents_of(args))
    return _inference_reported(store, inference)


def _inference_reported(store, inference) -> int:
    """The observation an inference wrote reported, then the inference."""
    observation = inference.manifest.parents.get("observation")
    if observation:
        report(SimpleNamespace(kind="observation", path=store.path("observation", observation)))
    report(inference)
    return 0


def _sbc(args, store) -> int:
    name = experiment_name(args.design, "--design", "spontaneous-pair")
    variables = variables_of(args)
    from core.SBI import set_calibration, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    design = design_for(cfg, posterior, name)
    given = {**variables, **knobs(args, "observations", "n_samples", "seed")}
    if args.half_step:
        given["half_step"] = True
    calibration = set_calibration.calibrate_sets(cfg, posterior, design, device=str(cfg.hw.device), name=args.name,
                                                 note=args.note, store=store, **given)
    report(calibration)
    return 0


def _ppc(args, store) -> int:
    at_design = args.design is not None
    if not at_design and (args.observations is not None or args.no_references):
        raise UsageError("--observations and --no-references are settings of a check at a design: give them with "
                         "--design, not with --observation.")
    if not at_design and args.variables is not None:
        raise UsageError("--variables names the variables read at a design: give it with --design, not with "
                         "--observation, whose variables are its own.")
    variables = variables_of(args)
    name = experiment_name(args.design, "--design", "spontaneous-pair") if at_design else None
    from core.SBI import set_inference, set_predictive, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    given = {**knobs(args, "draws", "seed"), **consents_of(args)}
    if at_design:
        given["design"] = design_for(cfg, posterior, name)
        given.update(variables)
        given.update(knobs(args, "observations"))
        if args.no_references:
            given["references"] = False
    else:
        given["observation"] = set_inference.load_set_observation(store, cfg, args.observation)
    check = set_predictive.predictive_check_sets(cfg, posterior, device=str(cfg.hw.device), name=args.name,
                                                 note=args.note, store=store, **given)
    report(check)
    return 0


def _pass_rule(args, store) -> int:
    from core.SBI import set_pass_rule, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    rule = set_pass_rule.pass_rule_sets(cfg, posterior, device=str(cfg.hw.device), name=args.name, note=args.note,
                                        store=store, **knobs(args, "design", "observations", "n_samples",
                                                             "predictive_observations", "seed"))
    for entry in rule.results["designs"]:
        if entry.get("same_as"):                     # an earlier design's recordings: that one's checks, reported there
            continue
        # A design of a posterior of several variables names the checks of each subset of them it was read with.
        for one in entry.get("subsets", [entry]):
            report(*(SimpleNamespace(kind="calibration", path=store.path("calibration", one[check]))
                     for check in ("calibration", "predictive")))
    report(rule)
    return 0


def _step(args, store) -> int:
    name = experiment_name(args.design, "--design", "spontaneous-pair")
    variables = variables_of(args)
    from core.SBI import set_checks, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    design = design_for(cfg, posterior, name)
    check = set_checks.step_check_sets(cfg, posterior, design, device=str(cfg.hw.device), name=args.name,
                                       note=args.note, store=store, **variables, **knobs(args, "observations", "seed"))
    report(check)
    return 0


def _input_use(args, store) -> int:
    from core.SBI import set_checks, set_records
    cfg = config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    check = set_checks.input_use_sets(cfg, posterior, device=str(cfg.hw.device), name=args.name, note=args.note,
                                      store=store, **knobs(args, "rows", "seed"))
    report(check)
    return 0


def _round(args, store) -> int:
    wall_s = _budget_s(args.budget_minutes)
    from core.SBI import set_inference, set_records, set_rounds
    cfg = config_of(args)
    parent = set_records.load_set_posterior(store, cfg, args.posterior, **consents_of(args))
    prior = set_records.load_training_prior(store, cfg, args.prior)
    observation = set_inference.load_set_observation(store, cfg, args.observation)
    given = knobs(args, *_ROUND_KNOBS)
    if wall_s is not None:
        given["wall_s"] = wall_s
    posterior = set_rounds.round_sets(cfg, parent, prior, observation, seed=_seed(args, store),
                                      device=str(cfg.hw.device), name=args.name, note=args.note, store=store, **given)
    report(*getattr(posterior, "members", ()), posterior)
    return 0


# ── the card test ────────────────────────────────────────────────────────────────────────────────────────────────────
def _smoke(args, store) -> int:
    from core import config
    named = [args.model, args.bounds, args.experiment]
    if any(named) and not all(named):
        raise UsageError("--model, --bounds and --experiment go together: give all three, the model, its bounds file and "
                         f"its experiment, or none, for {SMOKE_MODEL} on its own {SMOKE_BOUNDS} and {SMOKE_EXPERIMENT}.")
    if not any(named):
        named = [SMOKE_MODEL, str(config.bounds_folder(SMOKE_MODEL) / SMOKE_BOUNDS), SMOKE_EXPERIMENT]
    model, box, name = named[0], named[1], experiment_name(named[2])
    cfg = config_of(SimpleNamespace(model=model, bounds=box, device=args.device))
    experiment = experiment_of(cfg, name)
    stages, made = smoke_stages(experiment), "(build the model's own on its kernel)"
    print(f"[smoke] stages={','.join(stages)} seed={args.seed} prior={args.prior or made} store={store.root}",
          flush=True)
    narrowed = (f", a predictive check and a round of {SMOKE_ROUND['max_passes']} passes" if "round" in stages
                else " and a predictive check")
    print(f"[smoke] a training of {SMOKE_TRAINING['max_passes']} passes of {SMOKE_TRAINING['pass_rows']} rows on the "
          f"'{experiment.name}' family; checks at '{SMOKE_PAIR}' and '{SMOKE_BENCH}'; inferences{narrowed} at "
          f"'{SMOKE_BENCH}'.", flush=True)
    began = time.time()
    given = {} if args.prior is None else {"prior": args.prior}
    done = smoke_sets(cfg, experiment, seed=args.seed, device=str(cfg.hw.device), store=store, **given)
    print(f"\n[smoke] ALL STAGES COMPLETED in {time.time() - began:.1f}s "
          f"({', '.join(f'{stage} {seconds:.0f}s' for stage, seconds in done.seconds.items())})")
    print("[smoke] This says the route of sets of recordings RUNS on the card. It says nothing about calibration: at "
          "these sizes no check has power.")
    return 0


def _reported(made):
    report(made)
    return made


def smoke_stages(experiment) -> tuple:
    """The stages the card test runs for ``experiment``, in their order: for several variables, all but the narrowing
    round, which narrows a posterior of one variable alone, and the inference from it."""
    return SMOKE_STAGES if len(experiment.channels) == 1 else tuple(
        stage for stage in SMOKE_STAGES if stage not in SMOKE_ROUND_STAGES)


def smoke_sets(cfg, experiment, *, prior: "str | None" = None, seed: int = 0, device: str = "cuda", store):
    """The card test of sets of recordings (the module's account) on ``cfg``, a typed model over its box, for
    ``experiment``, one of the model's, writing to ``store``: the prior ``prior`` names loaded, or one built for the model
    on its own kernel over the same box, at the seed ``seed``; then each stage (``smoke_stages``) on the card ``device`` at
    ``seed`` and the seeds after it, one for each of ``SMOKE_STAGES``, each framed on the console. Its round narrows as
    many directions as a round does by default, or as the box has parameters when that is fewer. Returns each stage's wall
    seconds (``seconds``), the records written and the recordings' digest.

    Refused before anything is spent: a device that is not a card, or no card, under the device; a seed out of range,
    for any stage, under the seed; and an experiment whose drives are given in several units, or whose ranges hold no
    such set, under the experiment."""
    import torch
    from core import config, rng
    from core.artifacts import Accept
    from core.config import named_device
    from core.refusals import Refusal
    from core.SBI import (check_sets, set_calibration, set_checks, set_inference, set_models, set_predictive, set_prior,
                          set_records, set_rounds, set_training, truncate)
    card = named_device(device)
    if card.type != "cuda" or not torch.cuda.is_available():
        raise Refusal(f"The card test of sets of recordings runs on the card alone; got the device {device!r}.",
                      field="device")
    rng.require_seed(seed)
    seeds = {stage: rng.require_seed(seed + number) for number, stage in enumerate(SMOKE_STAGES)}
    set_models.refuse_mixed_units(cfg.model, experiment)
    cfg = cfg.at_frame_interval(experiment.frame_interval)
    pair, bench = (check_sets.read(config.experiments_folder(cfg.model), name, experiment) for name in SMOKE_DESIGNS)
    _refuse_a_condition_named_spontaneous(bench)
    seconds, records = {}, []

    def run(stage, call):
        began = time.time()
        print(f"\n=== {stage} ===", flush=True)
        try:
            out = call()
        except BaseException:
            # The stage's banner before the traceback.
            print(f"\n[smoke] *** FAILED in stage {stage} ***", flush=True)
            raise
        seconds[stage] = time.time() - began
        print(f"[ok] {stage} in {seconds[stage]:.1f}s", flush=True)
        return out

    def kept(made):
        records.append(made)
        return _reported(made)

    def made_prior():
        if prior is not None:
            return set_records.load_training_prior(store, cfg, prior)
        built = kept(set_prior.build_set_prior(cfg, seed=seeds["prior"], fig_sink=config_args.close_sink,
                                               store=store))
        return set_records.load_training_prior(store, cfg, built.id)

    def inferred(posterior, recordings, written, stage):
        with rng.seeded(seeds[stage], card):
            inference = set_inference.infer_sets(cfg, posterior, bench, recordings, n_samples=SMOKE_SAMPLES,
                                                 store=store)
        ref = inference.manifest.parents["observation"]
        kept(SimpleNamespace(kind="observation", path=store.path("observation", ref)))
        kept(inference)
        observation = set_inference.load_set_observation(store, cfg, ref)
        digest = set_inference.recordings_digest(written)
        if observation.digest != digest:
            raise RuntimeError(f"the observation {ref} the inference wrote has the digest {observation.digest}, and "
                               f"the recordings written as its files give {digest}.")
        print(f"[smoke] the {len(written)} recordings written and read back give the observation's digest {digest}.",
              flush=True)
        return observation

    def simulated_and_inferred(posterior, loaded_prior):
        recordings, written = _simulated_recordings(cfg, posterior, loaded_prior, bench, seed=seeds["infer"],
                                                    device=device, folder=Path(tempfile.mkdtemp(
                                                        prefix="smoke-recordings-", dir=store.root)))
        return recordings, written, inferred(posterior, recordings, written, "infer")

    loaded_prior = run("prior", made_prior)
    posterior = run("train", lambda: kept(set_training.train_sets(
        cfg, loaded_prior, experiment, seed=seeds["train"], device=device, store=store, **SMOKE_TRAINING)))
    run("sbc", lambda: kept(set_calibration.calibrate_sets(
        cfg, posterior, pair, seed=seeds["sbc"], device=device, store=store, **SMOKE_CALIBRATION)))
    run("step", lambda: kept(set_checks.step_check_sets(
        cfg, posterior, bench, seed=seeds["step"], device=device, store=store, **SMOKE_STEP)))
    run("input-use", lambda: kept(set_checks.input_use_sets(
        cfg, posterior, seed=seeds["input-use"], device=device, store=store, **SMOKE_INPUT_USE)))
    recordings, written, observation = run("infer", lambda: simulated_and_inferred(posterior, loaded_prior))
    run("ppc", lambda: kept(set_predictive.predictive_check_sets(
        cfg, posterior, observation=observation, seed=seeds["ppc"], device=device, store=store)))
    if "round" in smoke_stages(experiment):
        directions = truncate.usual_directions(len(cfg.params_dict) + len(cfg.rescale_params))
        rounded = run("round", lambda: kept(set_rounds.round_sets(
            cfg, posterior, loaded_prior, observation, n_directions=directions, seed=seeds["round"], device=device,
            store=store, **SMOKE_ROUND)))
        # The narrowed posterior is read with the consent to read one, which its inference then records.
        run("infer narrowed", lambda: inferred(
            set_records.load_set_posterior(store, cfg, rounded.id, accept=Accept(truncated=True)), recordings, written,
            "infer narrowed"))
    else:
        log.info(f"[smoke] the experiment '{experiment.name}' records several variables "
                 f"({', '.join(channel.name for channel in experiment.channels)}), and a narrowing round narrows a "
                 f"posterior of one variable alone: the card test leaves out the round and the inference from it.")
    return SimpleNamespace(seconds=seconds, records=records, digest=observation.digest, recordings=recordings)


def _simulated_recordings(cfg, posterior, prior, design, *, seed: int, device: str, folder: Path):
    """One observation simulated at ``design`` for ``posterior``, from a truth drawn from ``prior``, on the card
    ``device`` at ``seed``, its recordings put back in the channel's units and written to ``folder`` as the files an
    inference reads, one ``.npy`` of float64 a recording: each as an inference is given it (``GivenRecording``), and
    the frames written, in the design's order. A recording that is not finite is refused here, by its number: the
    inference would refuse its file."""
    from core.SBI import set_calibration, set_inference
    designs = set_calibration.design_of(cfg, posterior, design)
    simulated = set_calibration.simulated_observations(cfg, posterior, prior, designs, count=1, name="smoke",
                                                       seed=seed, device=device)
    recordings, written = [], []
    for slot, (recording, (trace, finite)) in enumerate(zip(design.recordings,
                                                            set_calibration.channel_recordings(simulated.batch))):
        if not finite:
            raise RuntimeError(f"recording {slot + 1} of the observation simulated at the design '{design.name}' is not "
                               f"finite, so no inference could read its file; another seed draws another truth.")
        path = folder / set_inference.recording_file_name(slot + 1)
        path.write_bytes(set_inference.recording_file(trace))
        recordings.append(set_inference.GivenRecording(str(path), recording.condition, design.frame_interval))
        written.append(trace)
    return recordings, written


# ── the parsers ──────────────────────────────────────────────────────────────────────────────────────────────────────
#: How a flag names an experiment's file, in the model's folder of experiments or in its folder of bench experiments.
NAMED = "its file in the model's folder of experiments, without .json, or bench/ and its name for a bench experiment"
_EXPERIMENT_HELP = f"the experiment the recordings are made under, by its name: {NAMED}"
#: The help of ``--design`` on a check at a design and on a cell's inference: a design is read as the pass rule reads
#: each of its own.
_DESIGN_HELP = (f"the experiment whose recordings are the design, by its name: {NAMED}; the file of that name when it "
                "records the posterior's variables, else the one twin named after it, NAME-*.json, that does; "
                "spontaneous-pair, bench and largest need no file: each is made from the experiment the posterior was "
                "trained for, and a file of its name is read only when it holds the same recordings")


def accept_flags(p, *, other_observation: bool) -> None:
    """The consent to read a narrowed posterior and, for a mode that reads recorded recordings, the consent to read
    others than the observation its region was drawn around (the module's account)."""
    p.add_argument("--accept-truncated", action="store_true",
                   help="read a narrowed posterior, one a narrowing round trained inside a region drawn around one "
                        "observation: it is not amortized, and its samples hold for that observation's recordings "
                        "alone")
    if other_observation:
        p.add_argument("--accept-other-observation", action="store_true",
                       help="read, with a narrowed posterior, recordings other than the observation its region was "
                            "drawn around; recordings of another design than its round's are refused whatever is "
                            "given")


def _fit_flags(p, leaf: str, what: str) -> None:
    """The flags ``train`` and ``timing`` share, each stating its default from the help table under ``leaf`` ("sets
    train"); ``what`` is the training they set ("the training")."""
    add_config_flags(p)
    add_name_flags(p)
    p.add_argument("--prior", required=True, metavar="REF", help="the prior to train on: its name, or its id")
    p.add_argument("--experiment", required=True, metavar="NAME", help=_EXPERIMENT_HELP)
    value_flag(p, leaf, "--set", dest="sets", action="append", default=None, metavar="NAME[=PART,...]",
                help="a statistic set to read, alone for the whole set or followed by = and the numbers or groups "
                     "chosen from it, separated by commas; give it once a set. The between set reads pairs of "
                     "variables, so an experiment of one variable refuses it. The hand-made features depend on the "
                     "recordings reduced beside them, so a training that reads features reads, at an inference, "
                     "numbers that depend on the recordings given with each")
    p.add_argument("--no-learned", action="store_true",
                   help="read the statistic sets alone, and not the learned part, which reads each recording's "
                        "frames and spectrogram")
    value_flag(p, leaf, "--seed", type=int, default=None, metavar="N",
                help=f"the seed {what} draws its rows and its networks from")
    value_flag(p, leaf, "--budget-minutes", type=float, default=None, metavar="X",
                help=f"the wall-clock budget of {what}, in minutes")
    value_flag(p, leaf, "--pass-rows", type=int, default=None, metavar="N",
                help="the rows of a training pass, drawn fresh for each")
    value_flag(p, leaf, "--validation-rows", type=int, default=None, metavar="N",
                help="the rows of the validation, drawn once")
    value_flag(p, leaf, "--batch-frames", type=int, default=None, metavar="N",
                help="the most frames a training batch holds")
    value_flag(p, leaf, "--call-frames", type=int, default=None, metavar="N",
                help="the most frames a simulation call holds")
    value_flag(p, leaf, "--max-passes", type=int, default=None, metavar="N",
                help="the most training passes")


def _register_train(modes) -> None:
    text = "train a set posterior on a prior over the recordings an experiment's family draws"
    train = modes.add_parser("train", help=text, description=text, allow_abbrev=False)
    _fit_flags(train, _TRAIN, "the training")
    value_flag(train, _TRAIN, "--trainings", type=int, default=None, metavar="N",
                help="the trainings trained in turn, each from its own seed, the seed given and those after it, then "
                     "averaged into one posterior written under the name, the trainings under the name with _1, _2 "
                     "and so on; one to eight")
    value_flag(train, _TRAIN, "--resume-fit", default=None, metavar="REF",
                help="resume a kept set training, by its id, given the settings it was trained with; a training of "
                     "an average, resumed with its count of trainings or with none, goes on to the average")
    value_flag(train, _TRAIN, "--continue-after", default=None, metavar="REF",
                help="continue an average stopped between two of its trainings after the last finished, by its name "
                     "or its id, given the settings it was trained with: the rest are trained from the average's "
                     "seeds and under its names, then averaged")
    train.set_defaults(handler=_train, interrupt_note=TRAIN_INTERRUPT_NOTE)


def _register_average(modes) -> None:
    text = ("average several set trainings of one design into one posterior that draws from each in turn, written as a "
            "posterior of its own")
    average = modes.add_parser("average", help=text, description=text, allow_abbrev=False)
    add_config_flags(average)
    add_name_flags(average)
    average.add_argument("--posterior", dest="posteriors", action="append", required=True, metavar="REF",
                         help="a set posterior to average, by its name or its id; give it once a member, two to eight "
                              "of them, the first's coordinates the average's")
    accept_flags(average, other_observation=False)
    average.set_defaults(handler=_average, interrupt_note=AVERAGE_INTERRUPT_NOTE)


def _register_timing(modes) -> None:
    text = ("time a short set training, its preparation, one pass and its validation, and estimate the training's "
            "length up to its cap, keeping no training and no posterior")
    timing = modes.add_parser("timing", help=text, description=text, allow_abbrev=False)
    _fit_flags(timing, _TIMING, "the training timed")
    timing.set_defaults(handler=_timing, interrupt_note=TIMING_INTERRUPT_NOTE)


def _register_smoke(modes) -> None:
    text = ("run sets of recordings end to end at small sizes on the card: a training on the model's own prior, its "
            "checks, an inference of recordings written as files and, for recordings of one variable, a narrowing round "
            "and an inference from it")
    smoke = modes.add_parser("smoke", help=text, description=text, allow_abbrev=False)
    value_flag(smoke, _SMOKE, "--model", default=None, metavar="NAME",
                help="the model to run on, given with --bounds and --experiment or not at all")
    value_flag(smoke, _SMOKE, "--bounds", default=None, metavar="PATH",
                help="the model's bounds file, which its prior is built over, given with --model and --experiment")
    value_flag(smoke, _SMOKE, "--experiment", default=None, metavar="NAME",
                help=f"the experiment to train for, given with --model and --bounds, by its name: {NAMED}; the checks "
                     f"and the inferences are at the pair and the usual set made from it")
    value_flag(smoke, _SMOKE, "--device", choices=("auto", "cpu", "cuda"), default="auto",
                help="auto picks the card when CUDA is present with compute capability 8.0 or above, and cuda "
                     "requires it; the card test runs on the card alone, so any other device is refused")
    value_flag(smoke, _SMOKE, "--seed", type=int, default=0, metavar="N",
                help="the seed of the first stage, each stage after it drawing from the next")
    value_flag(smoke, _SMOKE, "--store-root", dest="store_root", default=None, metavar="PATH",
                help="the artifact store the card test writes, the recordings it simulates in a folder of their own "
                     "inside it")
    value_flag(smoke, _SMOKE, "--prior", default=None, metavar="REF",
                help="a prior in that store to load instead of building one, by its name or its id: one made for the "
                     "model itself on its kernel")
    # The one mode of the family with a root of its own: a fresh temporary store unless one is named
    # (core/tool/__init__.py reads this property).
    smoke.set_defaults(handler=_smoke, temp_store_root=True, interrupt_note=SMOKE_INTERRUPT_NOTE)


def _register_infer(modes) -> None:
    text = ("draw a set posterior's samples given bench recordings made under an experiment's conditions, or given a "
            "cell simulated at a design")
    infer = modes.add_parser("infer", help=text, description=text, allow_abbrev=False)
    add_config_flags(infer)
    add_name_flags(infer)
    infer.add_argument("--posterior", required=True, metavar="REF",
                       help="the set posterior to draw from: its name, or its id")
    infer.add_argument("--experiment", default=None, metavar="NAME",
                       help=_EXPERIMENT_HELP + "; with --recording, and not with --cell")
    infer.add_argument("--recording", dest="recordings", action="append", default=None,
                       metavar="PATH=CONDITION[@S]",
                       help="a recording: its file (a column a variable recorded, in the experiment's order: for one "
                            "variable a .npy of one dimension or a .csv whose last column is read, for several a .npy "
                            "of frames by variables or a .csv whose last columns are read), = and the experiment's "
                            "condition it was recorded under (spontaneous for none, so no condition of the "
                            "experiment's may be named spontaneous), and @ and the seconds between its frames; give "
                            "it once a recording, with --experiment")
    value_flag(infer, _INFER, "--frame-interval", type=float, default=None, metavar="S",
                help="the seconds between the frames of each recording that gives none after @")
    value_flag(infer, _INFER, "--variables", default=None, metavar="NAME[,NAME...]",
                help="the variables each recording records, among those the posterior was trained on, "
                     "comma-separated, in any order (a file holds them in the experiment's order), a subset its "
                     "training drew; with --cell, those its recordings keep")
    infer.add_argument("--cell", default=None, metavar="PATH",
                       help="a cell file whose values are simulated at --design, on the card, in place of recordings")
    infer.add_argument("--design", default=None, metavar="NAME",
                       help="the experiment whose recordings the cell is simulated at, by its name, read as sets sbc "
                            "reads its design; with --cell")
    value_flag(infer, _INFER, "--seed", type=int, default=None, metavar="N",
                help="the seed the cell's simulation draws its keys and its starts from; with --cell")
    value_flag(infer, _INFER, "--n-samples", type=int, default=None, metavar="N",
                help="the samples drawn from the posterior")
    value_flag(infer, _INFER, "--observation-name", default=None, metavar="TEXT",
                help="the name the observation of the recordings is written under; without it, it is unnamed")
    accept_flags(infer, other_observation=True)
    infer.set_defaults(handler=_infer, interrupt_note=INFER_INTERRUPT_NOTE)


#: The help of ``--variables`` on a check at a design.
_VARIABLES_READ = ("the variables each recording at the design keeps, among those the posterior was trained on, "
                   "comma-separated, in any order, a subset its training drew; the others are hidden, as a training "
                   "hides a variable its design does not keep")


def _register_sbc(modes) -> None:
    text = "calibrate a set posterior at a design, the recordings an experiment gives, on observations simulated there"
    sbc = modes.add_parser("sbc", help=text, description=text, allow_abbrev=False)
    add_config_flags(sbc)
    add_name_flags(sbc)
    sbc.add_argument("--posterior", required=True, metavar="REF",
                     help="the set posterior to calibrate: its name, or its id")
    sbc.add_argument("--design", required=True, metavar="NAME",
                     help=_DESIGN_HELP)
    value_flag(sbc, _SBC, "--variables", default=None, metavar="NAME[,NAME...]",
                help=_VARIABLES_READ)
    value_flag(sbc, _SBC, "--observations", type=int, default=None, metavar="N",
                help="the observations simulated at the design, their truths drawn from the posterior's prior")
    value_flag(sbc, _SBC, "--n-samples", type=int, default=None, metavar="N",
                help="the samples drawn from the posterior for each observation")
    value_flag(sbc, _SBC, "--seed", type=int, default=None, metavar="N",
                help="the seed the observations' truths, their simulation and the draws are drawn from")
    sbc.add_argument("--half-step", action="store_true",
                     help="calibrate at half the step: the truths drawn once inside the fine-step guard at half the "
                          "step, simulated at half the step and then at the step, the control, both read into the one "
                          "record, whose verdict is the reading at half the step's")
    accept_flags(sbc, other_observation=False)
    sbc.set_defaults(handler=_sbc, interrupt_note=SBC_INTERRUPT_NOTE)


def _register_ppc(modes) -> None:
    text = ("check a set posterior's draws against an observation by statistics a person can read, at a design or on "
            "one recorded observation")
    ppc = modes.add_parser("ppc", help=text, description=text, allow_abbrev=False)
    add_config_flags(ppc)
    add_name_flags(ppc)
    ppc.add_argument("--posterior", required=True, metavar="REF",
                     help="the set posterior to check: its name, or its id")
    read = ppc.add_mutually_exclusive_group(required=True)
    read.add_argument("--design", default=None, metavar="NAME",
                      help=f"{_DESIGN_HELP}; observations "
                           "are simulated there")
    read.add_argument("--observation", default=None, metavar="REF",
                      help="one observation an inference from sets of recordings wrote: its name, or its id")
    value_flag(ppc, _PPC, "--variables", default=None, metavar="NAME[,NAME...]",
                help="with --design, " + _VARIABLES_READ + "; an observation's are its own")
    value_flag(ppc, _PPC, "--observations", type=int, default=None, metavar="N",
                help="with --design, the observations simulated there, their truths drawn from the posterior's prior")
    ppc.add_argument("--no-references", action="store_true",
                     help="with --design, judge no reference: no white noise, no pure tone and no parameters outside "
                          "the box")
    value_flag(ppc, _PPC, "--draws", type=int, default=None, metavar="N",
                help="the posterior's draws given each observation, each simulated at its design")
    value_flag(ppc, _PPC, "--seed", type=int, default=None, metavar="N",
                help="the seed the observations, their draws and the references are drawn from")
    accept_flags(ppc, other_observation=True)
    ppc.set_defaults(handler=_ppc, interrupt_note=PPC_INTERRUPT_NOTE)


def _register_pass_rule(modes) -> None:
    text = ("judge a set posterior by the pass rule: a calibration and a predictive check at each of its designs, and "
            "how far it narrowed its parameters at the design that is judged at")
    rule = modes.add_parser("pass-rule", help=text, description=text, allow_abbrev=False)
    add_config_flags(rule)
    add_name_flags(rule)
    rule.add_argument("--posterior", required=True, metavar="REF",
                      help="the set posterior to judge: its name, or its id")
    value_flag(rule, _PASS_RULE, "--design", default=None, metavar="NAME",
                help="one of the rule's designs, spontaneous-pair, bench or largest, judged alone, the rule's verdict "
                     "left unstated")
    value_flag(rule, _PASS_RULE, "--observations", type=int, default=None, metavar="N",
                help="the observations each calibration simulates, their truths drawn from the posterior's prior")
    value_flag(rule, _PASS_RULE, "--n-samples", type=int, default=None, metavar="N",
                help="the samples each calibration draws from the posterior for each observation")
    value_flag(rule, _PASS_RULE, "--predictive-observations", type=int, default=None, metavar="N",
                help="the observations each predictive check simulates")
    value_flag(rule, _PASS_RULE, "--seed", type=int, default=None, metavar="N",
                help="the seed every check draws from")
    accept_flags(rule, other_observation=False)
    rule.set_defaults(handler=_pass_rule, interrupt_note=PASS_RULE_INTERRUPT_NOTE)


def _register_step(modes) -> None:
    text = ("check whether a set posterior reads observations simulated at half the step as it reads them at the step, "
            "at a design, the recordings an experiment gives")
    step = modes.add_parser("step", help=text, description=text, allow_abbrev=False)
    add_config_flags(step)
    add_name_flags(step)
    step.add_argument("--posterior", required=True, metavar="REF",
                      help="the set posterior to check: its name, or its id")
    step.add_argument("--design", required=True, metavar="NAME",
                      help=_DESIGN_HELP)
    value_flag(step, _STEP, "--variables", default=None, metavar="NAME[,NAME...]",
                help=_VARIABLES_READ)
    value_flag(step, _STEP, "--observations", type=int, default=None, metavar="N",
                help="the observations simulated at the design at both steps, their truths drawn from the "
                     "posterior's prior")
    value_flag(step, _STEP, "--seed", type=int, default=None, metavar="N",
                help="the seed the observations, their simulation and the classifier are drawn from")
    accept_flags(step, other_observation=False)
    step.set_defaults(handler=_step, interrupt_note=STEP_INTERRUPT_NOTE)


def _register_input_use(modes) -> None:
    text = ("check how far a set posterior's loss rises when each part of the input its encoder reads is replaced by "
            "its mean")
    input_use = modes.add_parser("input-use", help=text, description=text, allow_abbrev=False)
    add_config_flags(input_use)
    add_name_flags(input_use)
    input_use.add_argument("--posterior", required=True, metavar="REF",
                           help="the set posterior to check: its name, or its id")
    value_flag(input_use, _INPUT_USE, "--rows", type=int, default=None, metavar="N",
                help="the held-out rows of the posterior's family read, and the rows more each part's mean is taken "
                     "over")
    value_flag(input_use, _INPUT_USE, "--seed", type=int, default=None, metavar="N",
                help="the seed the rows and their simulation are drawn from")
    accept_flags(input_use, other_observation=False)
    input_use.set_defaults(handler=_input_use,
                           interrupt_note=INPUT_USE_INTERRUPT_NOTE)


def _register_round(modes) -> None:
    text = ("narrow a set posterior at an observation an inference wrote: train a posterior on rows drawn from the prior "
            "inside a region along the posterior's own principal axes, at the observation's design")
    rounds = modes.add_parser("round", help=text, description=text, allow_abbrev=False)
    add_config_flags(rounds)
    add_name_flags(rounds)
    rounds.add_argument("--posterior", required=True, metavar="REF",
                        help="the set posterior to narrow, the parent: its name, or its id")
    rounds.add_argument("--prior", required=True, metavar="REF",
                        help="the prior the parent was trained from: its name, or its id")
    rounds.add_argument("--observation", required=True, metavar="REF",
                        help="the observation an inference from sets of recordings wrote, which the region is drawn "
                             "around and whose design every row is at: its name, or its id")
    value_flag(rounds, _ROUND, "--hpd-level", "--level", dest="hpd_level", type=float, default=None, metavar="X",
                help="the share of the parent's draws at the observation the region holds, a central interval, along "
                     "each direction narrowed: above 0 and below 1")
    value_flag(rounds, _ROUND, "--n-directions", "--directions", dest="n_directions", type=int, default=None,
                metavar="K", help="the directions narrowed: the parent's best-constrained principal axes, from 1 to "
                                  "the box's parameters")
    value_flag(rounds, _ROUND, "--seed", type=int, default=None, metavar="N",
                help="the seed the round draws its rows and its networks from")
    value_flag(rounds, _ROUND, "--budget-minutes", type=float, default=None, metavar="X",
                help="the wall-clock budget of the round's training, in minutes")
    value_flag(rounds, _ROUND, "--pass-rows", type=int, default=None, metavar="N",
                help="the rows of a training pass, drawn fresh for each inside the region")
    value_flag(rounds, _ROUND, "--validation-rows", type=int, default=None, metavar="N",
                help="the rows of the validation, drawn once inside the region")
    value_flag(rounds, _ROUND, "--batch-frames", type=int, default=None, metavar="N",
                help="the most frames a training batch holds")
    value_flag(rounds, _ROUND, "--max-passes", type=int, default=None, metavar="N",
                help="the most training passes")
    value_flag(rounds, _ROUND, "--resume-fit", default=None, metavar="REF",
                help="resume a kept narrowing round, by its id, given the settings it was trained with")
    value_flag(rounds, _ROUND, "--continue-after", default=None, metavar="REF",
                help="continue a round of an average stopped between two of its trainings after the last finished, "
                     "by its name or its id, given the settings it was trained with: the rest are trained in the "
                     "region the finished ones were drawn in, from the round's seeds and under its names, then "
                     "averaged")
    accept_flags(rounds, other_observation=False)
    rounds.set_defaults(handler=_round, interrupt_note=ROUND_INTERRUPT_NOTE)


def register(sub) -> dict:
    """``{"sets": parent}``: the family's parent parser, its modes under ``mode``."""
    text = ("train, average, time, infer on and check sets of recordings made under an experiment's conditions, and "
            "run them end to end on the card")
    p = sub.add_parser("sets", help=text, description=text, allow_abbrev=False)
    modes = p.add_subparsers(dest="mode", required=True)
    _register_train(modes)
    _register_average(modes)
    _register_infer(modes)
    _register_sbc(modes)
    _register_ppc(modes)
    _register_pass_rule(modes)
    _register_step(modes)
    _register_input_use(modes)
    _register_round(modes)
    _register_timing(modes)
    _register_smoke(modes)
    # the metavar names the modes in a bare `sets` usage error, never the internal dest
    modes.metavar = "{" + ",".join(modes.choices) + "}"
    return {"sets": p}
