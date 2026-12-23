"""``python -m core prior``: the stability-screened prior of a typed model of one's own, built over its own bounds file
with each candidate screened on the model's own kernel (``core.SBI.set_prior.build_set_prior``).

THE MODEL. The configuration admits a model of one's own whose drives enter at its entry points
(``config_args.make_cfg``), as the ``sets`` family's does, since a training on sets of recordings is what draws from
this prior; the build itself refuses a model that is not typed, and a bounds file of
another model's folder, each naming its flag. The prior it writes is marked as screened on the model's own kernel,
which is the mark a training on sets of recordings takes a prior by.

THE FLAGS. ``--bounds``, ``--model`` and ``--device``; ``--experiment``, the experiment the prior is for, named as ``sets
train`` names one, whose frame interval gives the screen the step its training takes (1 ms with none); ``--name``
and ``--note``; and the build's seven settings, each handed on only when given, so that each default stays with the
build, which reads it from config.py. Three go by another keyword in the build: ``--sweep-batch`` is the sweep's
candidates a round (``global_batch_size``), ``--max-sets`` the sets that stop the walk (``n_max``) and ``--walk-step``
the walk's step (``step``).

Torch-free at import, like every parser module: the build is imported inside the handler, so ``--help`` costs no torch
import.
"""
from core.refusals import default_clause

from . import config_args, sets
from .config_args import add_config_flags, add_name_flags, knobs, report

#: What Ctrl-C leaves behind in a prior's build: nothing, since its record is written only once it is whole.
INTERRUPT_NOTE = ("a prior's record is written only once the prior is whole, so nothing was kept; nothing resumes a "
                  "build, and the same command starts it again.")

#: Each setting's flag's destination, and the build's keyword for it.
KEYWORDS = {"num_iterations": "num_iterations", "sweep_batch": "global_batch_size", "max_sets": "n_max",
            "walk_step": "step", "stability_units": "stability_units", "min_cluster_size": "min_cluster_size",
            "min_samples": "min_samples"}


def register(subparsers) -> dict:
    """Add ``prior``; ``{name: subparser}`` for ``build_parser``."""
    text = ("build a typed model's stability-screened prior from a bounds file of its own, each candidate screened on "
            "the model's own kernel")
    p = subparsers.add_parser("prior", help=text, description=text)
    add_config_flags(p)
    sets.value_flag(p, "prior", "--experiment", default=None, metavar="NAME",
                    help="the experiment the prior is for, whose frame interval gives the screen its step, by its name: "
                         + sets.NAMED)
    add_name_flags(p)
    p.add_argument("--num-iterations", type=int, default=None, metavar="N",
                   help="stability sweep iterations" + default_clause("num_iterations"))
    p.add_argument("--sweep-batch", type=int, default=None, metavar="N",
                   help="candidate parameter sets per sweep iteration; 0 = automatic"
                        + default_clause("sweep_batch"))
    p.add_argument("--max-sets", type=int, default=None, metavar="N",
                   help="accepted sets the sweep stops at" + default_clause("max_sets"))
    p.add_argument("--walk-step", type=float, default=None, metavar="X",
                   help="flood-fill random-walk step, in physical parameter units: one absolute "
                        "size for every parameter, not a fraction of its range"
                        + default_clause("walk_step"))
    p.add_argument("--stability-units", type=float, default=None, metavar="X",
                   help="ND time units a candidate must stay bounded for"
                        + default_clause("stability_units"))
    p.add_argument("--min-cluster-size", type=int, default=None, metavar="N",
                   help="HDBSCAN minimum cluster size" + default_clause("min_cluster_size"))
    p.add_argument("--min-samples", type=int, default=None, metavar="N",
                   help="HDBSCAN's min_samples: neighbours a point needs to count as a cluster "
                        "core; larger declares more points noise" + default_clause("min_samples"))
    p.set_defaults(handler=_prior, interrupt_note=INTERRUPT_NOTE)
    return {"prior": p}


def _prior(args, store) -> int:
    from core.SBI import set_prior
    from core.SBI.frame_steps import TooSlow, in_ms
    cfg = config_args.make_cfg(args, None if args.experiment is None else sets.experiment_name(args.experiment))
    print(f"[cfg] model={cfg.model} device={cfg.hw.device}", flush=True)
    print(f"[cfg] bounds={args.bounds}", flush=True)
    print(f"[cfg] frames {in_ms(cfg.frame_interval)} apart, experiment={args.experiment or 'none'}", flush=True)
    print(f"[cfg] ND order:      {list(cfg.params_dict.keys())}", flush=True)
    print(f"[cfg] rescale order: {list(cfg.rescale_params.keys())}", flush=True)
    given = {KEYWORDS[knob]: value for knob, value in knobs(args, *KEYWORDS).items()}
    try:
        lp = set_prior.build_set_prior(cfg, name=args.name, note=args.note, fig_sink=config_args.close_sink, store=store,
                                       **given)
    except TooSlow as error:
        if args.experiment is not None:
            raise
        # The frames are then the default's and no experiment's, so the cure is the flag that is missing.
        raise TooSlow(f"{error} No experiment was given, so its frames are taken to be {in_ms(cfg.frame_interval)} apart: if "
                      f"it records at a longer interval, name the experiment it is for with --experiment.",
                      field=error.field) from None
    report(lp)
    return 0
