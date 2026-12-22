"""Shared flags, the config builder, the figure sink and the success line for ``python -m core``.

WHAT THIS REPLACES. ``scripts/_common.script_cfg`` built a config out of the environment --
CELL/BOUNDS/MODEL/CHI/CHI_K/TOBS_S -- which meant a run's inputs lived in a shell nobody recorded and
a forgotten ``BOUNDS`` silently smoke-tested a different box (the warning at the top of
scripts/smoke_train.py). Here every one of them is a flag, ``--bounds`` is required, and every flag
reaches its stage as a KEYWORD ARGUMENT: assigning a module constant would be a no-op, because a
stage binds config constants at import.

NOTHING IN THIS PACKAGE READS THE ENVIRONMENT (tests/test_tool.py pins it). The two roots and the two
core-level settings PRISM does read are named in the --help epilog.

Every ``core`` import that costs torch is inside a function: the parser is built before
``registry.load_user_models`` runs, and ``--help`` must not cost a torch import. ``core.refusals`` is
torch-free and is the one top-level exception, for ``UsageError``'s base, the note's length limit
and the default text every help ends with.
"""
from pathlib import Path

from core.refusals import NOTE_MAX_CHARS, Refusal, default_text


class UsageError(Refusal):
    """A bad flag COMBINATION or a flag's value argparse cannot judge (a recording written without its
    condition, a cell given without a design). Raised after parsing; exit code 2."""


#: ``--bounds``'s help on every subcommand that takes one.
BOUNDS_HELP = ("bounds file: which parameters are inferred, in what order, and the box. It must be the one "
               "any posterior this command loads was trained with -- the store refuses a posterior whose "
               "model, parameter order, box or mode differs from this file's, among other checks.")


def add_config_flags(p) -> None:
    """The config flags every subcommand that builds a configuration takes: ``--bounds``, ``--model`` and
    ``--device``.

    ``--bounds`` is required on all of them, and it is one rule rather than a default: the bounds file
    declares WHICH parameters are inferred and in what order, so an unset one used to resolve another box
    behind the operator's back.
    """
    p.add_argument("--bounds", required=True, metavar="PATH", help=BOUNDS_HELP)
    p.add_argument("--model", default=None, metavar="NAME",
                   help="model name" + default_text("the model folder the bounds file is in, upper-cased"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="auto picks the card when CUDA is present with compute capability 8.0 or "
                        "above, else Apple's MPS when present, else the CPU; cpu forces the CPU; "
                        "cuda requires the card and is refused when it is absent or below 8.0"
                        + default_text("%(default)s"))


def add_name_flags(p) -> None:
    """``--name`` and ``--note``."""
    p.add_argument("--name", default="", metavar="NAME",
                   help=("name the artifact this command writes ('' = unnamed). A taken "
                         "name is refused at the stage's entry, before anything is spent."))
    p.add_argument("--note", default="", metavar="TEXT",
                   help=f"free text recorded in the artifact's manifest: one line, at most "
                        f"{NOTE_MAX_CHARS} characters ('' = no note)")


def model_from_path(model, path) -> str:
    """``model``, else the model ``path`` names by where it stands, upper-cased: every input of a model
    is in the model's own folder, so a file in a folder named ``bounds`` (``Models/<model>/bounds/``)
    names the folder above that one, and a file in a folder of any other name names that folder, as a
    bounds file kept elsewhere always did. Read from the path alone. The rule ``model_for`` applies to
    ``--bounds``, written once so that a second path flag would not restate it."""
    folder = Path(path).parent
    if folder.name.lower() == "bounds":
        folder = folder.parent
    return str(model or folder.name).upper()


def model_for(args) -> str:
    """``--model``, else the model whose folder holds the ``--bounds`` file, upper-cased (the folder
    above ``Models/<model>/bounds/``), so a command never has to hard-code a model name."""
    return model_from_path(args.model, args.bounds)


def read_experiment(model: str, name: str):
    """The experiment ``name`` (``sets.experiment_name``'s) of ``model``: in its folder of experiments, or in its folder
    of bench experiments for a name below it."""
    from core import config, experiments
    folder, _slash, stem = name.rpartition("/")
    found = config.bench_experiments_folder(model) if folder else config.experiments_folder(model)
    return experiments.read_experiment(found / f"{stem}.json")


def make_cfg(args, experiment: "str | None" = None):
    """The SimConfig the shared flags describe, and nothing else: no truth loaded, nothing printed. ``experiment``, the
    name of the experiment it is for, gives it that experiment's frame interval, 1 ms with none: a command that reads its
    experiment later, or whose posterior has its own, puts it at that one's itself.

    A model of one's own whose drives enter at its entry points is admitted, since every command's stages drive a
    model there; a name that is no registered model of one's own with at least one ND parameter is refused, answered
    by ``--model``: the ladder then names the flag, as it does for every refusal."""
    from core import cli, config, registry
    from core.refusals import refuse
    model = model_for(args)
    spec = registry.get(model)
    runnable = spec is not None and spec.compiled is not None and len(spec.compiled.param_names) >= 1
    if not runnable:
        raise Refusal(
            f"'{model}' is not a model this command can run: it is no registered model of one's own with at least "
            f"one ND parameter (one saved in its folder under Resources/Models/). "
            f"Pass --model, or point --bounds at a file in Models/<model>/bounds/.", field="model")
    labels = spec.labels
    if args.device == "cuda":
        # detect_device()'s OWN DeviceConfig, never a hand-built one: its batch size and dtype enter
        # the simulation identity, so `cuda` and `auto` on a qualifying card share one cache.
        hw = config.detect_device()
        if hw.device.type != "cuda":
            refuse("device", f"The compute device 'cuda' is not available on this machine: CUDA is "
                             f"absent or the card's compute capability is below 8.0 "
                             f"(detected {hw.device.type}).")
    else:
        hw = config.cpu_device() if args.device == "cpu" else None
    given = {} if experiment is None else {"frame_interval": read_experiment(model, experiment).frame_interval}
    return cli.make_sim_config(model, labels, registry.state_dep_drift(model), args.bounds, hw=hw, **given)


def close_sink(title, fig) -> None:
    """The one figure sink every call is given. On a write path ``ArtifactWriter.fig_sink`` saves the
    PNG into the artifact and THEN forwards here, so the tool never has to know which stage draws."""
    from matplotlib import pyplot as plt
    plt.close(fig)


def knobs(args, *names) -> dict:
    """``{name: value}`` for every knob that was actually given.

    Forwarding an unset knob as None would work, but forwarding NOTHING is what keeps each default in
    the stage that owns it -- one place, read from config.py, rather than restated here.
    """
    return {n: getattr(args, n) for n in names if getattr(args, n, None) is not None}


def report(*artifacts) -> None:
    """One line per artifact this run wrote: kind, ``<name>__<id>``, and the path to it."""
    for a in artifacts:
        print(f"[prism] {a.kind} {a.path.name}  {a.path}", flush=True)


def accept_from(args):
    from core.artifacts import Accept
    return Accept(truncated=args.accept_truncated,
                  other_observation=getattr(args, "accept_other_observation", False))


