"""``python -m core identifiability <mode>``: how well the parameters of a model of one's own can be told apart, by
what a set posterior learned (core/SBI/set_report.py) or, at a few points of its box, by the representation it learned
or by statistics alone (core/SBI/local_map.py).

``report`` reads the trained report of a set posterior: at each design named, with each subset of its variables its
training drew, its calibration there, each parameter's narrowing and coverage, its principal directions against the
prior's spread, the log ratio of posterior to prior at the truths and how often its training drew such a design; and,
given a threshold, which variable is needed for which parameter, each claim read again with a posterior trained
without that variable. ``map`` reads the local map of a set posterior at a design: at each point, a cell or a draw of
the posterior's own prior, replicates are simulated at a small step of each parameter on either side, from common
random numbers, and at the point itself, from numbers of their own that the whitening is made from, and the
representation each member of the posterior reads (an average's every member, and their mean) gives the Fisher
information of each parameter and the directions the representation tells least. ``rough`` reads the rough report of
an experiment, with no training: the same at the experiment's own recordings, read by the generic set's numbers and,
for several variables, the between set's, at the cells and at draws of the box, drawn uniformly or from a prior named.
Each writes one record, a diagnostic, and the lines the map and the rough report say name, for every point read, each
parameter's information beside its standard error (by differences), the noise taken off it, the weakest direction
beside the angle its point's two halves put between it, and the parameters whose step changed the stride a recording
was simulated at. Each mode is a parser of its own, built with ``allow_abbrev=False``, so a flag that means nothing to
a mode is an argparse error and a prefix of a longer option is no option.

THE FLAGS. Every flag is one keyword of its stage, given only when the flag is, so that each default stays with the
stage that owns it. Each ``--cell`` is one cell's name, in the order given; without one, the stage reads every cell of
the model's folder that holds every parameter of the box. ``--variables`` is read as ``sets``' checks read it, the names
comma-separated. ``--seed``, when not given, is not handed on: the stage draws one and records it. The report's
``--design`` is given once a design, each named as ``sets sbc`` names one, and without one the stage reads the pass
rule's designs; each ``--confirm`` is one posterior trained without one variable, loaded by its reference with no
consent, and is read only with ``--threshold``. ``--route`` is the
route the derivatives are read by: ``differences``, a central difference at a step of each parameter, or ``cloud``,
a straight line fitted to calls at small random offsets of every parameter at once, which overstates the information
of a parameter the representation reads weakly, since the curvature of its response, common to a call's replicates,
is counted as information (the spread of the offsets squared). The map's ``--design`` names its design as ``sets sbc``
names one, and its ``--accept-truncated`` consents to reading a narrowed posterior, at its own region's prior; the
rough report's ``--experiment`` names its experiment as ``sets train`` names one, and its ``--prior`` is a prior
``prior`` built for the model, loaded as a training loads it.

Torch-free at import, like every parser module: the stage module is imported inside the handlers, so ``--help`` costs
no torch import.
"""
from . import sets
from .config_args import add_config_flags, add_name_flags, knobs, report

#: The routes the derivatives are read by, as the stage names them (``local_map.ROUTES``, which a test holds this to):
#: a central difference at a step of each parameter, or a straight line through a cloud of calls about the point.
ROUTES = ("differences", "cloud")

#: What Ctrl-C leaves behind: nothing, since each mode's record is written only once it is whole.
REPORT_INTERRUPT_NOTE = ("the identifiability report of a set posterior writes its record only once it is whole, so "
                         "nothing was kept; the same command starts it again.")
MAP_INTERRUPT_NOTE = ("the local map of a set posterior writes its record only once it is whole, so nothing was kept; "
                      "the same command starts it again.")
ROUGH_INTERRUPT_NOTE = ("the rough report of an experiment writes its record only once it is whole, so nothing was "
                        "kept; the same command starts it again.")

_REPORT = "identifiability report"
_MAP = "identifiability map"
_ROUGH = "identifiability rough"
_KNOBS = ("prior_draws", "seed", "replicates", "route")

#: How a flag names an experiment's file, in the model's folder of experiments or in its folder of bench experiments.
_NAMED = "its file in the model's folder of experiments, without .json, or bench/ and its name for a bench experiment"


# ── the handlers ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _cells(args) -> dict:
    """``{"cells": (name, ...)}`` in the order given, or nothing when no ``--cell`` was, so that the stage reads every
    cell of the model's folder that holds the box."""
    return {} if args.cells is None else {"cells": tuple(args.cells)}


def _report(args, store) -> int:
    designs = (None if args.designs is None
               else tuple(sets.experiment_name(one, "--design", "spontaneous-pair") for one in args.designs))
    from core.SBI import set_records, set_report
    cfg = sets.config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **sets.consents_of(args))
    confirming = tuple(set_records.load_set_posterior(store, cfg, ref) for ref in (args.confirm or ()))
    given = {**({} if designs is None else {"designs": designs}), **({"confirming": confirming} if confirming else {})}
    reported = set_report.report_sets(cfg, posterior, device=str(cfg.hw.device), name=args.name, note=args.note,
                                      store=store, **given,
                                      **knobs(args, "threshold", "observations", "n_samples", "seed"))
    report(reported)
    return 0


def _map(args, store) -> int:
    name = sets.experiment_name(args.design, "--design", "spontaneous-pair")
    variables = sets.variables_of(args)
    from core.SBI import local_map, set_records
    cfg = sets.config_of(args)
    posterior = set_records.load_set_posterior(store, cfg, args.posterior, **sets.consents_of(args))
    design = sets.design_for(cfg, posterior, name)
    mapped = local_map.map_sets(cfg, posterior, design, device=str(cfg.hw.device), name=args.name, note=args.note,
                                store=store, **variables, **_cells(args), **knobs(args, *_KNOBS))
    report(mapped)
    return 0


def _rough(args, store) -> int:
    name = sets.experiment_name(args.experiment)
    variables = sets.variables_of(args)
    from core.SBI import local_map, set_records
    cfg = sets.config_of(args)
    prior = {} if args.prior is None else {"prior": set_records.load_training_prior(store, cfg, args.prior)}
    experiment = sets.experiment_of(cfg, name)
    rough = local_map.rough_sets(cfg, experiment, device=str(cfg.hw.device), name=args.name, note=args.note,
                                 store=store, **prior, **variables, **_cells(args), **knobs(args, *_KNOBS))
    report(rough)
    return 0


# ── the parsers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _point_flags(p, leaf: str) -> None:
    """The flags both modes share, after what each reads: the variables, the points, the replicates and the route,
    each stating its default from the help table under ``leaf`` ("identifiability map")."""
    sets.value_flag(p, leaf, "--cell", dest="cells", action="append", default=None, metavar="NAME",
                    help="a cell to read at, by its name: its file in the model's folder of cells, without its "
                         "ending; give it once a cell. A cell whose values stand too near its box's edge, in the "
                         "coordinates the derivatives are taken in, is refused")
    sets.value_flag(p, leaf, "--prior-draws", type=int, default=None, metavar="N",
                    help="the points drawn from the prior beside the cells, each drawn again while it stands too near "
                         "the box's edge or takes the design's longest recording past the simulator's fine-step guard")
    sets.value_flag(p, leaf, "--seed", type=int, default=None, metavar="N",
                    help="the seed the prior's draws, the replicates' common random numbers and the cloud's offsets "
                         "are drawn from")
    sets.value_flag(p, leaf, "--replicates", type=int, default=None, metavar="N",
                    help="the replicates simulated at each point and at each of its steps, the steps from the same "
                         "random numbers; at least 8")
    sets.value_flag(p, leaf, "--route", choices=ROUTES, default=None,
                    help="the route the derivatives are read by: differences, a central difference at a step of each "
                         "parameter on either side, or cloud, a straight line fitted to calls at small random offsets "
                         "of every parameter at once, which overstates the information of a parameter read weakly, "
                         "since the curvature of its response, common to a call's replicates, is counted as "
                         "information")


def _register_report(modes) -> None:
    text = ("the identifiability report of a set posterior: at each design and each subset of its variables its "
            "training drew, what it learned of each parameter, and which variable it needs for which")
    reported = modes.add_parser("report", help=text, description=text, allow_abbrev=False)
    add_config_flags(reported)
    add_name_flags(reported)
    reported.add_argument("--posterior", required=True, metavar="REF",
                          help="the set posterior to report on: its name, or its id")
    sets.value_flag(reported, _REPORT, "--design", dest="designs", action="append", default=None, metavar="NAME",
                    help="a design to read the posterior at, by its name: its file in the model's folder of "
                         "experiments, without .json, the file of that name when it records the posterior's "
                         "variables, else the one twin named after it, NAME-*.json, that does; spontaneous-pair, bench "
                         "and largest need no file: each is made from the experiment the posterior was trained for, and "
                         "a file of its name is read only when it holds the same recordings. Give it once a design. A "
                         "bench experiment is refused")
    sets.value_flag(reported, _REPORT, "--threshold", type=float, default=None, metavar="X",
                    help="the narrowing, the posterior's spread over the prior's, at which a variable is claimed "
                         "needed for a parameter: when some design and subset holding it reach X or below and none "
                         "lacking it does; above 0 and at most 1. A narrowed posterior, read with its round's "
                         "variables alone, makes no claim")
    sets.value_flag(reported, _REPORT, "--confirm", action="append", default=None, metavar="REF",
                    help="a set posterior trained without one variable, from the same prior, on the posterior's "
                         "experiment with that variable taken out: its name, or its id; the claims on that variable "
                         "are read again with it at every design. Give it once a variable; read only with "
                         "--threshold")
    sets.value_flag(reported, _REPORT, "--observations", type=int, default=None, metavar="N",
                    help="the observations simulated at each design and subset, as a calibration simulates them")
    sets.value_flag(reported, _REPORT, "--n-samples", type=int, default=None, metavar="N",
                    help="the posterior draws of each observation")
    sets.value_flag(reported, _REPORT, "--seed", type=int, default=None, metavar="N",
                    help="the seed the observations, their draws, the prior's truths and the designs drawn are drawn "
                         "from, a calibration's at the same seed")
    sets.accept_flags(reported, other_observation=False)
    reported.set_defaults(handler=_report, interrupt_note=REPORT_INTERRUPT_NOTE)


def _register_map(modes) -> None:
    text = ("the local map of a set posterior at a design: at each point, how well the representation each member "
            "reads tells each parameter, from replicates simulated there and at a step of each parameter")
    mapped = modes.add_parser("map", help=text, description=text, allow_abbrev=False)
    add_config_flags(mapped)
    add_name_flags(mapped)
    mapped.add_argument("--posterior", required=True, metavar="REF",
                        help="the set posterior to map: its name, or its id")
    mapped.add_argument("--design", required=True, metavar="NAME",
                        help=f"the experiment whose recordings are the design, by its name: {_NAMED}; the file of "
                             f"that name when it records the posterior's variables, else the one twin named after it, "
                             f"NAME-*.json, that does; spontaneous-pair, bench and largest need no file: with none of "
                             f"the posterior's ranges, each is made from the experiment it was trained for")
    sets.value_flag(mapped, _MAP, "--variables", default=None, metavar="NAME[,NAME...]",
                    help="the variables each recording at the design keeps, among those the posterior was trained on, "
                         "comma-separated, in any order, a subset its training drew; the others are hidden, as a "
                         "training hides a variable its design does not keep")
    _point_flags(mapped, _MAP)
    sets.accept_flags(mapped, other_observation=False)
    mapped.set_defaults(handler=_map, interrupt_note=MAP_INTERRUPT_NOTE)


def _register_rough(modes) -> None:
    text = ("the rough report of an experiment, before any training: at each point, how well the generic set's "
            "statistics, and the between set's for several variables, tell each parameter")
    rough = modes.add_parser("rough", help=text, description=text, allow_abbrev=False)
    add_config_flags(rough)
    add_name_flags(rough)
    rough.add_argument("--experiment", required=True, metavar="NAME",
                       help=f"the experiment whose own recordings are simulated at each point, by its name: {_NAMED}")
    sets.value_flag(rough, _ROUGH, "--prior", default=None, metavar="REF",
                    help="the prior the points beside the cells are drawn from, one prior built for the model on its "
                         "own kernel: its name, or its id")
    sets.value_flag(rough, _ROUGH, "--variables", default=None, metavar="NAME[,NAME...]",
                    help="the variables each recording keeps, among those the experiment records, comma-separated, in "
                         "any order")
    _point_flags(rough, _ROUGH)
    rough.set_defaults(handler=_rough, interrupt_note=ROUGH_INTERRUPT_NOTE)


def register(sub) -> dict:
    """``{"identifiability": parent}``: the family's parent parser, its modes under ``mode``."""
    text = ("how well a model's parameters can be told apart: by what a set posterior learned, or at a few points of "
            "its box by its representation or by statistics alone")
    p = sub.add_parser("identifiability", help=text, description=text, allow_abbrev=False)
    modes = p.add_subparsers(dest="mode", required=True)
    _register_report(modes)
    _register_map(modes)
    _register_rough(modes)
    # the metavar names the modes in a bare `identifiability` usage error, never the internal dest
    modes.metavar = "{" + ",".join(modes.choices) + "}"
    return {"identifiability": p}

