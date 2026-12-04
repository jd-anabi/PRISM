"""``python -m core sets <mode>``: training, inferring on and checking sets of recordings made under an experiment's
conditions.

``train`` trains a set posterior on a prior over the rows an experiment's family draws (core/SBI/set_training.py);
``infer`` draws from one given bench recordings, each under one of the experiment's conditions or under none
(core/SBI/set_inference.py); ``sbc`` calibrates one at a design, the recordings an experiment gives, on observations
simulated there (core/SBI/set_calibration.py); ``ppc`` checks one's draws against an observation by statistics a person
can read, at a design or on one observation an inference wrote (core/SBI/set_predictive.py), ``--design`` and
``--observation`` one or the other, and ``--observations`` and ``--no-references`` a usage error beside
``--observation``; ``step`` checks whether one reads observations simulated at half the step as it reads them at the
step, at a design, and ``input-use`` how far its loss rises when each part of the input its encoder reads is replaced by
its mean (core/SBI/set_checks.py); ``round`` narrows one at an observation an inference wrote, training a posterior
on rows drawn from the prior inside a region along the posterior's own principal axes, at the observation's design
(core/SBI/set_rounds.py). Each mode is a parser of its own, as ``artifacts`` builds its modes
(core/tool/browse.py), so a flag that means nothing to a mode is an argparse error rather than a setting silently
ignored; every parser of the family is built with ``allow_abbrev=False``, so a prefix of a longer option is no option.

THE EXPERIMENT is named by its name: the file of that name, with ``.json``, in the model's folder of experiments, read
when the handler runs. A name with a folder in it is a usage error. ``sbc``'s, ``ppc``'s and ``step``'s ``--design``
name one the same way; a design file the reader refuses is refused under the design, since there it is the design that
is at fault.

THE FLAGS. Every flag is one keyword of its stage, given only when the flag is, so that each default stays with the
stage that owns it. Three are not handed on as typed. ``--budget-minutes`` is given in minutes, and the handler hands
the trainer its budget in seconds, the unit the trainer takes; a budget that is not a finite number of minutes above 0
is refused here, before anything is loaded, in the minutes typed. Each ``--set`` is a statistic set's name, alone for
the whole set or followed by ``=`` and the numbers or groups chosen from it, separated by commas. And ``--seed``, when
not given, is drawn and handed on, as ``validate`` draws its own, so that the record names the seed the training ran
with; a resumed training's own is read from it instead, since a resume with another seed is refused. Each
``--recording`` is one recording: its file, then ``=`` and the condition it was recorded under (``spontaneous`` for
none), then, after ``@``, the seconds between its frames. The condition is after the last ``=`` and its frame interval
after the ``@`` that follows it, so a file's name may hold either. ``--frame-interval`` is the inference's own keyword,
the frame interval of each recording that gives none after ``@``, checked by the inference under a key of its own; a
recording given none by either the inference refuses. Since ``spontaneous`` stands for no condition, an experiment
holding a condition of that name is refused under the experiment, once it is read and before any recording is.
``sbc``'s, ``ppc``'s, ``step``'s and ``input-use``'s ``--seed``, when not given, is not handed on: the check draws one
and records it.
``ppc``'s ``--no-references`` hands on ``references=False`` when given, and nothing otherwise.
``round``'s ``--seed`` and ``--budget-minutes`` are ``train``'s, a resumed round's seed its own; its ``--hpd-level`` and
``--n-directions`` answer to ``--level`` and ``--directions`` too, the flags a refusal of the level or the count names.

THE CONSENTS. ``--accept-truncated``, on every mode that loads a set posterior, ``infer``, ``sbc``, ``ppc``, ``step``,
``input-use`` and ``round``, consents to reading a narrowed posterior; ``--accept-other-observation``, on the two modes
that read recorded recordings, ``infer`` and ``ppc``, consents to a narrowed posterior's reading recordings other than
the observation its region was drawn around. When either is given, the loader is handed ``accept``
(``config_args.accept_from``), and so are ``infer``'s and ``ppc``'s stages; when neither is, nothing is handed on, so
that a narrowed posterior is refused by its loader, which says what it needs.

NO CHI FLAGS. Recordings of an experiment are no chi observation: ``config_args.add_config_flags(..., chi=False)``
leaves out ``--chi``, ``--no-chi`` and ``--chi-k``, and the parsers' defaults build the configuration with chi mode off.
The configuration's banner says the kind of observation is sets of recordings.

THE MODEL. A model of one's own whose drives enter at its entry points is the family's own, and the configuration admits
it (``config_args.make_cfg(..., entry_points=True)``), where every other command refuses it. The prior stage makes no
prior for such a model, so ``sets train`` takes the prior it made for another model over the same box
(``set_records.load_training_prior``).

Torch-free at import, like every parser module: the stage modules are imported inside the handlers, so ``--help``
costs no torch import.
"""
import math
import random
from pathlib import Path
from types import SimpleNamespace

from . import config_args, help_defaults
from .config_args import UsageError, add_config_flags, add_name_flags, knobs, report

#: What Ctrl-C leaves behind in a training: the posterior is written only when the training ends, and the training
#: is kept, after its last saved pass, when a [fit] line says so.
TRAIN_INTERRUPT_NOTE = ("a training on sets of recordings writes its posterior only when it finishes. If a [fit] line "
                        "above says the training is kept as fit <id>, the same command with --resume-fit <id> "
                        "continues it from its last saved pass; otherwise nothing was kept, and the same command "
                        "starts it again.")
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
#: What Ctrl-C leaves behind in a step check: nothing, since its record is written only once it is whole.
STEP_INTERRUPT_NOTE = ("a step check of a set posterior writes its record only once it is whole, so nothing was kept; "
                       "the same command starts it again.")
#: What Ctrl-C leaves behind in an input use: nothing, since its record is written only once it is whole.
INPUT_USE_INTERRUPT_NOTE = ("a check of a set posterior's use of each part of its input writes its record only once it "
                            "is whole, so nothing was kept; the same command starts it again.")
#: What Ctrl-C leaves behind in a narrowing round: as a training, its kept round after its last saved pass.
ROUND_INTERRUPT_NOTE = ("a narrowing round writes its posterior only when it finishes. If a [fit] line above says the "
                        "round is kept as fit <id>, the same command with --resume-fit <id> continues it from its last "
                        "saved pass, in the region its rows were drawn in; otherwise nothing was kept, and the same "
                        "command starts it again, drawing the same region.")

_TRAIN = "sets train"
_INFER = "sets infer"
_SBC = "sets sbc"
_PPC = "sets ppc"
_STEP = "sets step"
_INPUT_USE = "sets input-use"
_ROUND = "sets round"
_TRAIN_KNOBS = ("pass_rows", "validation_rows", "batch_frames", "call_frames", "max_passes", "resume_fit")
_ROUND_KNOBS = ("hpd_level", "n_directions", "pass_rows", "validation_rows", "batch_frames", "max_passes",
                "resume_fit")


def _value_flag(p, leaf, *flags, help, **kw):
    """One flag of the mode ``leaf`` ("sets train"), by its name and any other it answers to, its help ending with
    the default clause the help table gives it, so that the table, not this module, states every default."""
    action = p.add_argument(*flags, help=help, **kw)
    clause = help_defaults.default_for(leaf, action)
    if clause:
        action.help = help + clause
    return action


# ── what a flag gives ────────────────────────────────────────────────────────────────────────────────────────────────
def _experiment_name(name: str, flag: str = "--experiment", example: str = "development") -> str:
    """``flag``'s name of an experiment; a usage error for a name that is empty or holds a folder."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise UsageError(f"{flag} {name!r}: name an experiment of the model's by its name, the name of its file "
                         f"in the model's folder of experiments without .json, with no folder: {example}, say.")
    return name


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


def _config(args):
    """The configuration the shared flags describe, a model of one's own with entry points among those it admits, and
    its banner: the model, the kind of observation, sets of recordings, the device, the bounds file and the parameters'
    order, which every command prints."""
    cfg = config_args.make_cfg(args, entry_points=True)
    print(f"[cfg] model={cfg.model} mode=SETS device={cfg.hw.device}", flush=True)
    print(f"[cfg] bounds={args.bounds}", flush=True)
    print(f"[cfg] ND order:      {list(cfg.params_dict.keys())}", flush=True)
    print(f"[cfg] rescale order: {list(cfg.rescale_params.keys())}", flush=True)
    return cfg


def _experiment(cfg, name: str):
    from core import config, experiments
    return experiments.read_experiment(config.experiments_folder(cfg.model) / f"{name}.json")


def _design(cfg, name: str):
    """The experiment named ``name`` read as a design; a file the reader refuses refused under the design."""
    from core import experiments
    from core.refusals import Refusal
    try:
        return _experiment(cfg, name)
    except experiments.ExperimentRefusal as error:
        raise Refusal(str(error), field="design") from None


def _budget_s(minutes) -> "float | None":
    """``--budget-minutes`` in seconds, None when not given; refused, in the minutes typed, for one that is not a finite
    number of minutes above 0 or whose seconds are past a finite number."""
    if minutes is None:
        return None
    if not math.isfinite(minutes) or minutes <= 0 or not math.isfinite(minutes * 60.0):
        from core.refusals import Refusal
        raise Refusal(f"The wall-clock budget is a finite number of minutes above 0; got {minutes:g}.", field="wall_s")
    return minutes * 60.0


def _accepted(args) -> dict:
    """``{"accept": the consents given}`` when ``--accept-truncated`` or ``--accept-other-observation`` is given,
    nothing otherwise, so that each consent stays the loader's and the stage's to ask for."""
    if getattr(args, "accept_truncated", False) or getattr(args, "accept_other_observation", False):
        return {"accept": config_args.accept_from(args)}
    return {}


def _seed(args, store) -> int:
    """``--seed``; a resumed training's or round's own when not given; drawn when neither is."""
    if args.seed is not None:
        return args.seed
    seed = None
    if args.resume_fit is not None:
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
def _train(args, store) -> int:
    name = _experiment_name(args.experiment)
    sets = _chosen_sets(args.sets)
    wall_s = _budget_s(args.budget_minutes)
    from core.SBI import set_records, set_training
    cfg = _config(args)
    prior = set_records.load_training_prior(store, cfg, args.prior)
    experiment = _experiment(cfg, name)
    seed = _seed(args, store)
    given = knobs(args, *_TRAIN_KNOBS)
    if sets is not None:
        given["sets"] = sets
    if wall_s is not None:
        given["wall_s"] = wall_s
    posterior = set_training.train_sets(cfg, prior, experiment, learned=not args.no_learned, seed=seed,
                                        device=str(cfg.hw.device), name=args.name, note=args.note, store=store,
                                        **given)
    report(posterior)
    return 0


def _infer(args, store) -> int:
    name = _experiment_name(args.experiment)
    given = _given_recordings(args.recordings)
    from core.SBI import set_inference, set_records
    cfg = _config(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **_accepted(args))
    experiment = _experiment(cfg, name)
    _refuse_a_condition_named_spontaneous(experiment)
    inference = set_inference.infer_sets(cfg, posterior, experiment, given, name=args.name, note=args.note,
                                         store=store, **knobs(args, "n_samples", "frame_interval"), **_accepted(args))
    observation = inference.manifest.parents.get("observation")
    if observation:
        report(SimpleNamespace(kind="observation", path=store.path("observation", observation)))
    report(inference)
    return 0


def _sbc(args, store) -> int:
    name = _experiment_name(args.design, "--design", "spontaneous-pair")
    from core.SBI import set_calibration, set_records
    cfg = _config(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **_accepted(args))
    design = _design(cfg, name)
    calibration = set_calibration.calibrate_sets(cfg, posterior, design, device=str(cfg.hw.device), name=args.name,
                                                 note=args.note, store=store,
                                                 **knobs(args, "observations", "n_samples", "seed"))
    report(calibration)
    return 0


def _ppc(args, store) -> int:
    at_design = args.design is not None
    if not at_design and (args.observations is not None or args.no_references):
        raise UsageError("--observations and --no-references are settings of a check at a design: give them with "
                         "--design, not with --observation.")
    name = _experiment_name(args.design, "--design", "spontaneous-pair") if at_design else None
    from core.SBI import set_inference, set_predictive, set_records
    cfg = _config(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **_accepted(args))
    given = {**knobs(args, "draws", "seed"), **_accepted(args)}
    if at_design:
        given["design"] = _design(cfg, name)
        given.update(knobs(args, "observations"))
        if args.no_references:
            given["references"] = False
    else:
        given["observation"] = set_inference.load_set_observation(store, cfg, args.observation)
    check = set_predictive.predictive_check_sets(cfg, posterior, device=str(cfg.hw.device), name=args.name,
                                                 note=args.note, store=store, **given)
    report(check)
    return 0


def _step(args, store) -> int:
    name = _experiment_name(args.design, "--design", "spontaneous-pair")
    from core.SBI import set_checks, set_records
    cfg = _config(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **_accepted(args))
    design = _design(cfg, name)
    check = set_checks.step_check_sets(cfg, posterior, design, device=str(cfg.hw.device), name=args.name,
                                       note=args.note, store=store, **knobs(args, "observations", "seed"))
    report(check)
    return 0


def _input_use(args, store) -> int:
    from core.SBI import set_checks, set_records
    cfg = _config(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **_accepted(args))
    check = set_checks.input_use_sets(cfg, posterior, device=str(cfg.hw.device), name=args.name, note=args.note,
                                      store=store, **knobs(args, "rows", "seed"))
    report(check)
    return 0


def _round(args, store) -> int:
    wall_s = _budget_s(args.budget_minutes)
    from core.SBI import set_inference, set_records, set_rounds
    cfg = _config(args)
    parent = set_records.load_set_posterior(store, cfg, args.posterior, **_accepted(args))
    prior = set_records.load_training_prior(store, cfg, args.prior)
    observation = set_inference.load_set_observation(store, cfg, args.observation)
    given = knobs(args, *_ROUND_KNOBS)
    if wall_s is not None:
        given["wall_s"] = wall_s
    posterior = set_rounds.round_sets(cfg, parent, prior, observation, seed=_seed(args, store),
                                      device=str(cfg.hw.device), name=args.name, note=args.note, store=store, **given)
    report(posterior)
    return 0


# ── the parsers ──────────────────────────────────────────────────────────────────────────────────────────────────────
_EXPERIMENT_HELP = ("the experiment the recordings are made under, by its name: its file in the model's folder of "
                    "experiments, without .json")


def _accept_flags(p, *, other_observation: bool) -> None:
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


def _register_train(modes) -> None:
    text = "train a set posterior on a prior over the recordings an experiment's family draws"
    train = modes.add_parser("train", help=text, description=text, allow_abbrev=False)
    add_config_flags(train, chi=False)
    add_name_flags(train)
    train.add_argument("--prior", required=True, metavar="REF", help="the prior to train on: its name, or its id")
    train.add_argument("--experiment", required=True, metavar="NAME", help=_EXPERIMENT_HELP)
    _value_flag(train, _TRAIN, "--set", dest="sets", action="append", default=None, metavar="NAME[=PART,...]",
                help="a statistic set to read, alone for the whole set or followed by = and the numbers or groups "
                     "chosen from it, separated by commas; give it once a set. Today's features depend on the "
                     "recordings reduced beside them, so a training that reads features reads, at an inference, "
                     "numbers that depend on the recordings given with each")
    train.add_argument("--no-learned", action="store_true",
                       help="read the statistic sets alone, and not the learned part, which reads each recording's "
                            "frames and spectrogram")
    _value_flag(train, _TRAIN, "--seed", type=int, default=None, metavar="N",
                help="the seed the training draws its rows and its networks from")
    _value_flag(train, _TRAIN, "--budget-minutes", type=float, default=None, metavar="X",
                help="the wall-clock budget of the training, in minutes")
    _value_flag(train, _TRAIN, "--pass-rows", type=int, default=None, metavar="N",
                help="the rows of a training pass, drawn fresh for each")
    _value_flag(train, _TRAIN, "--validation-rows", type=int, default=None, metavar="N",
                help="the rows of the validation, drawn once")
    _value_flag(train, _TRAIN, "--batch-frames", type=int, default=None, metavar="N",
                help="the most frames a training batch holds")
    _value_flag(train, _TRAIN, "--call-frames", type=int, default=None, metavar="N",
                help="the most frames a simulation call holds")
    _value_flag(train, _TRAIN, "--max-passes", type=int, default=None, metavar="N",
                help="the most training passes")
    _value_flag(train, _TRAIN, "--resume-fit", default=None, metavar="REF",
                help="resume a kept set training, by its id, given the settings it was trained with")
    train.set_defaults(handler=_train, chi_mode=False, chi_n_freqs=None, interrupt_note=TRAIN_INTERRUPT_NOTE)


def _register_infer(modes) -> None:
    text = "draw a set posterior's samples given bench recordings made under an experiment's conditions"
    infer = modes.add_parser("infer", help=text, description=text, allow_abbrev=False)
    add_config_flags(infer, chi=False)
    add_name_flags(infer)
    infer.add_argument("--posterior", required=True, metavar="REF",
                       help="the set posterior to draw from: its name, or its id")
    infer.add_argument("--experiment", required=True, metavar="NAME", help=_EXPERIMENT_HELP)
    infer.add_argument("--recording", dest="recordings", action="append", required=True,
                       metavar="PATH=CONDITION[@S]",
                       help="a recording: its file (.npy, or .csv whose last column is read), = and the experiment's "
                            "condition it was recorded under (spontaneous for none, so no condition of the "
                            "experiment's may be named spontaneous), and @ and the seconds between its frames; give "
                            "it once a recording")
    _value_flag(infer, _INFER, "--frame-interval", type=float, default=None, metavar="S",
                help="the seconds between the frames of each recording that gives none after @")
    _value_flag(infer, _INFER, "--n-samples", type=int, default=None, metavar="N",
                help="the samples drawn from the posterior")
    _accept_flags(infer, other_observation=True)
    infer.set_defaults(handler=_infer, chi_mode=False, chi_n_freqs=None, interrupt_note=INFER_INTERRUPT_NOTE)


def _register_sbc(modes) -> None:
    text = "calibrate a set posterior at a design, the recordings an experiment gives, on observations simulated there"
    sbc = modes.add_parser("sbc", help=text, description=text, allow_abbrev=False)
    add_config_flags(sbc, chi=False)
    add_name_flags(sbc)
    sbc.add_argument("--posterior", required=True, metavar="REF",
                     help="the set posterior to calibrate: its name, or its id")
    sbc.add_argument("--design", required=True, metavar="NAME",
                     help="the experiment whose recordings are the design, by its name: its file in the model's "
                          "folder of experiments, without .json")
    _value_flag(sbc, _SBC, "--observations", type=int, default=None, metavar="N",
                help="the observations simulated at the design, their truths drawn from the posterior's prior")
    _value_flag(sbc, _SBC, "--n-samples", type=int, default=None, metavar="N",
                help="the samples drawn from the posterior for each observation")
    _value_flag(sbc, _SBC, "--seed", type=int, default=None, metavar="N",
                help="the seed the observations' truths, their simulation and the draws are drawn from")
    _accept_flags(sbc, other_observation=False)
    sbc.set_defaults(handler=_sbc, chi_mode=False, chi_n_freqs=None, interrupt_note=SBC_INTERRUPT_NOTE)


def _register_ppc(modes) -> None:
    text = ("check a set posterior's draws against an observation by statistics a person can read, at a design or on "
            "one recorded observation")
    ppc = modes.add_parser("ppc", help=text, description=text, allow_abbrev=False)
    add_config_flags(ppc, chi=False)
    add_name_flags(ppc)
    ppc.add_argument("--posterior", required=True, metavar="REF",
                     help="the set posterior to check: its name, or its id")
    read = ppc.add_mutually_exclusive_group(required=True)
    read.add_argument("--design", default=None, metavar="NAME",
                      help="the experiment whose recordings are the design, by its name: its file in the model's "
                           "folder of experiments, without .json; observations are simulated there")
    read.add_argument("--observation", default=None, metavar="REF",
                      help="one observation an inference from sets of recordings wrote: its name, or its id")
    _value_flag(ppc, _PPC, "--observations", type=int, default=None, metavar="N",
                help="with --design, the observations simulated there, their truths drawn from the posterior's prior")
    ppc.add_argument("--no-references", action="store_true",
                     help="with --design, judge no reference: no white noise, no pure tone and no parameters outside "
                          "the box")
    _value_flag(ppc, _PPC, "--draws", type=int, default=None, metavar="N",
                help="the posterior's draws given each observation, each simulated at its design")
    _value_flag(ppc, _PPC, "--seed", type=int, default=None, metavar="N",
                help="the seed the observations, their draws and the references are drawn from")
    _accept_flags(ppc, other_observation=True)
    ppc.set_defaults(handler=_ppc, chi_mode=False, chi_n_freqs=None, interrupt_note=PPC_INTERRUPT_NOTE)


def _register_step(modes) -> None:
    text = ("check whether a set posterior reads observations simulated at half the step as it reads them at the step, "
            "at a design, the recordings an experiment gives")
    step = modes.add_parser("step", help=text, description=text, allow_abbrev=False)
    add_config_flags(step, chi=False)
    add_name_flags(step)
    step.add_argument("--posterior", required=True, metavar="REF",
                      help="the set posterior to check: its name, or its id")
    step.add_argument("--design", required=True, metavar="NAME",
                      help="the experiment whose recordings are the design, by its name: its file in the model's "
                           "folder of experiments, without .json")
    _value_flag(step, _STEP, "--observations", type=int, default=None, metavar="N",
                help="the observations simulated at the design at both steps, their truths drawn from the "
                     "posterior's prior")
    _value_flag(step, _STEP, "--seed", type=int, default=None, metavar="N",
                help="the seed the observations, their simulation and the classifier are drawn from")
    _accept_flags(step, other_observation=False)
    step.set_defaults(handler=_step, chi_mode=False, chi_n_freqs=None, interrupt_note=STEP_INTERRUPT_NOTE)


def _register_input_use(modes) -> None:
    text = ("check how far a set posterior's loss rises when each part of the input its encoder reads is replaced by "
            "its mean")
    input_use = modes.add_parser("input-use", help=text, description=text, allow_abbrev=False)
    add_config_flags(input_use, chi=False)
    add_name_flags(input_use)
    input_use.add_argument("--posterior", required=True, metavar="REF",
                           help="the set posterior to check: its name, or its id")
    _value_flag(input_use, _INPUT_USE, "--rows", type=int, default=None, metavar="N",
                help="the held-out rows of the posterior's family read, and the rows more each part's mean is taken "
                     "over")
    _value_flag(input_use, _INPUT_USE, "--seed", type=int, default=None, metavar="N",
                help="the seed the rows and their simulation are drawn from")
    _accept_flags(input_use, other_observation=False)
    input_use.set_defaults(handler=_input_use, chi_mode=False, chi_n_freqs=None,
                           interrupt_note=INPUT_USE_INTERRUPT_NOTE)


def _register_round(modes) -> None:
    text = ("narrow a set posterior at an observation an inference wrote: train a posterior on rows drawn from the prior "
            "inside a region along the posterior's own principal axes, at the observation's design")
    rounds = modes.add_parser("round", help=text, description=text, allow_abbrev=False)
    add_config_flags(rounds, chi=False)
    add_name_flags(rounds)
    rounds.add_argument("--posterior", required=True, metavar="REF",
                        help="the set posterior to narrow, the parent: its name, or its id")
    rounds.add_argument("--prior", required=True, metavar="REF",
                        help="the prior the parent was trained from: its name, or its id")
    rounds.add_argument("--observation", required=True, metavar="REF",
                        help="the observation an inference from sets of recordings wrote, which the region is drawn "
                             "around and whose design every row is at: its name, or its id")
    _value_flag(rounds, _ROUND, "--hpd-level", "--level", dest="hpd_level", type=float, default=None, metavar="X",
                help="the share of the parent's draws at the observation the region holds, a central interval, along "
                     "each direction narrowed: above 0 and below 1")
    _value_flag(rounds, _ROUND, "--n-directions", "--directions", dest="n_directions", type=int, default=None,
                metavar="K", help="the directions narrowed: the parent's best-constrained principal axes, from 1 to "
                                  "the box's parameters")
    _value_flag(rounds, _ROUND, "--seed", type=int, default=None, metavar="N",
                help="the seed the round draws its rows and its networks from")
    _value_flag(rounds, _ROUND, "--budget-minutes", type=float, default=None, metavar="X",
                help="the wall-clock budget of the round's training, in minutes")
    _value_flag(rounds, _ROUND, "--pass-rows", type=int, default=None, metavar="N",
                help="the rows of a training pass, drawn fresh for each inside the region")
    _value_flag(rounds, _ROUND, "--validation-rows", type=int, default=None, metavar="N",
                help="the rows of the validation, drawn once inside the region")
    _value_flag(rounds, _ROUND, "--batch-frames", type=int, default=None, metavar="N",
                help="the most frames a training batch holds")
    _value_flag(rounds, _ROUND, "--max-passes", type=int, default=None, metavar="N",
                help="the most training passes")
    _value_flag(rounds, _ROUND, "--resume-fit", default=None, metavar="REF",
                help="resume a kept narrowing round, by its id, given the settings it was trained with")
    _accept_flags(rounds, other_observation=False)
    rounds.set_defaults(handler=_round, chi_mode=False, chi_n_freqs=None, interrupt_note=ROUND_INTERRUPT_NOTE)


def register(sub) -> dict:
    """``{"sets": parent}``: the family's parent parser, its modes under ``mode``."""
    text = "train, infer on and check sets of recordings made under an experiment's conditions"
    p = sub.add_parser("sets", help=text, description=text, allow_abbrev=False)
    modes = p.add_subparsers(dest="mode", required=True)
    _register_train(modes)
    _register_infer(modes)
    _register_sbc(modes)
    _register_ppc(modes)
    _register_step(modes)
    _register_input_use(modes)
    _register_round(modes)
    # the metavar names the modes in a bare `sets` usage error, never the internal dest
    modes.metavar = "{" + ",".join(modes.choices) + "}"
    return {"sets": p}
