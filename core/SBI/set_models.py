"""The models a training on sets of recordings trains, read by the window's first step to list them.

THE TYPED MODELS (``is_typed``). A registered model of one's own that runs at its entry points (compiled, with at least
one non-dimensional parameter): its prior is screened on its own kernel, over a bounds file of its own folder, each
parameter under its own name (``core.SBI.set_prior.build_set_prior``), and the window's Prior step builds and loads such
a model's prior so.

THE MODELS (``typed_models``). Every typed model, with why none can be trained for one: it has no experiment at the top of
its folder of experiments (``core.config.experiments_folder``), or none it has can be used, one that does not read, or
one the model cannot be used with (``cannot_use``). ``trainable_models`` are the others. The registry and those files are
read, a model's until one can be used.

AN EXPERIMENT THE MODEL CANNOT BE USED WITH (``cannot_use``) records or drives what the model has not, shows what it
records in a scale the model has not, or drives it in several units. The window's first step, an import, the page a model
is typed on and the page an experiment is typed on ask it here, in one set of words. A scale the model file does not name
is the model's all the same where any of its bounds files gives it a range (``scales_ranged``): a training reads its scales
in the bounds file it runs with. Those files are read only once such a scale is met, and once for all the experiments of a
model.

Its head imports the standard library alone: ``core.config`` and ``core.registry``, the two modules it reads, import
torch, so they are imported inside the functions as they are called, and importing this module loads no torch. Nothing
here imports the set trainer, its records or the fused simulator, so the window's first step, its Prior step and its
remembered selections list the models without them; ``core.SBI.set_records`` takes ``trainable_models`` from here, for
the set path.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import cache

#: Why a model that has no experiment cannot be trained.
NO_EXPERIMENT = "{} has no experiment yet, and a training needs one."
#: Why one cannot be of whose experiments none can be used: how many it has, and the first with its fault.
NONE_USABLE = "No experiment of {} can be used. {}: {}"


def is_typed(model) -> bool:
    """Whether ``model`` (an engine name) is a typed model: a registered model of one's own that runs at its entry
    points (compiled, with at least one non-dimensional parameter), whose prior is screened on its own kernel. Reads the
    registry alone; False for a name the registry does not hold and for anything not a name."""
    if not isinstance(model, str) or not model:
        return False
    from core import registry
    spec = registry.get(model)
    compiled = getattr(spec, "compiled", None)
    return bool(spec is not None and spec.is_user_model and compiled is not None
                and len(getattr(compiled, "param_names", ())) >= 1)


def trainable_models() -> tuple[str, ...]:
    """The models a set training trains, in the registry's order: each typed model (``typed_models``) that has an experiment
    that can be used."""
    return tuple(name for name, why in typed_models() if not why)


def typed_models() -> tuple[tuple[str, str], ...]:
    """Every typed model (``is_typed``), in the registry's order, as (its name, why no training can be set up for it), ""
    for one that has an experiment that can be used."""
    from core import registry
    return tuple((name, _why_not(name)) for name in registry.user_model_names() if is_typed(name))


def _why_not(name: str) -> str:
    """Why no training can be set up for the typed model ``name``: "" at the first of its experiments that can be used."""
    from core import config
    folder = config.experiments_folder(name)
    try:
        files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix == ".json")
    except OSError:                          # a folder that cannot be listed holds no experiment to train for
        files = []
    first, ranged = "", scales_ranged(bounds_files(name))
    for path in files:
        why = experiment_trouble(name, path, ranged)
        if not why:
            return ""
        first = first or NONE_USABLE.format(name, path.stem, why)
    return first or NO_EXPERIMENT.format(name)


def experiment_trouble(model: str, path, ranged: "Callable | None" = None) -> str:
    """Why the experiment file ``path`` of the registered ``model`` cannot be trained for: what its reader refuses, or what
    the model has not, ``ranged`` as ``cannot_use`` takes it; "" when it can be."""
    from core import experiments, registry
    from core.refusals import Refusal
    try:
        return cannot_use(experiments.read_experiment(path), model, registry.get(model).compiled, ranged)
    except Refusal as refused:
        return refused.message


def bounds_files(name: str) -> Iterator:
    """The bounds files of the model ``name``, those in folders of their own among them, listed as the first is asked for."""
    from core import config
    folder = config.bounds_folder(name)
    yield from sorted(path for path in folder.rglob("*") if path.suffix.lower() in (".json", ".txt") and path.is_file())


def scales_ranged(files: Iterable) -> Callable:
    """Which scales the bounds ``files`` give a range, as a question a caller may ask as often as it likes: they are read
    the first time, and never when nobody asks. A file that cannot be read gives none, and says so where it is chosen."""
    @cache
    def asked() -> frozenset:
        from core.Helpers import file_manager
        found: set = set()
        for path in files:
            try:
                found.update(file_manager.parse_bounds_file(str(path))[1])
            except (ValueError, OSError):                       # a refusal is a ValueError too
                continue
        return frozenset(found)
    return asked


def cannot_use(experiment, name: str, compiled, ranged: "Callable | None" = None) -> str:
    """Why ``experiment``, one of the model ``name``, cannot be used with it: it records or drives what the model has not,
    shows it in a scale the model has not, or drives it in several units; "" when it can. ``ranged`` answers which scales
    the model's bounds files range (``scales_ranged``): those in its folder now when None, which a caller that asks of
    several experiments, or of a model whose files are not there yet, hands itself."""
    from core import drives
    for channel in experiment.channels:
        why = (cannot_record(channel.expr, name, compiled)
               or cannot_show(channel.name, channel.scale, name, compiled, ranged))
        if why:
            return why
    driven = [component.entry_point for condition in experiment.conditions for component in condition.components]
    unknown = [drive for drive in dict.fromkeys((*driven, *experiment.family.entry_points))
               if drive not in compiled.entry_names]
    if not unknown:
        return drives.one_unit(compiled, _driven_by(experiment))
    return f"It drives {_listed(unknown)}, and {name} has " + (
        f"the drives {_listed(compiled.entry_names)} alone." if len(compiled.entry_names) > 1 else
        f"one drive, {compiled.entry_names[0]}." if compiled.entry_names else "no drives.")


def refuse_mixed_units(model: str, experiment) -> None:
    """Refuse, under the experiment, ``experiment``, one of the registered ``model``, when its drives are given in several
    units, in the words ``cannot_use`` says of one: a training, and whatever simulates as one does, draws the amplitude of
    every drive from one range (``core.drives.one_unit``). For what a person reaches with no page before it that said so."""
    from core import drives, registry
    from core.refusals import Refusal
    driven = _driven_by(experiment)
    compiled = getattr(registry.get(model), "compiled", None) if len(set(driven)) > 1 else None
    why = "" if compiled is None else drives.one_unit(compiled, driven)
    if why:
        raise Refusal(why, field="experiment")


def refuse_a_file_changed(model: str) -> None:
    """Refuse, under the model, to begin a training of the registered ``model``, or to go on with one, while its file is not
    the one it was registered from: the training would simulate the one that was read and name the other, and could never
    be resumed. A model no file declares is not refused."""
    from core import registry
    from core.refusals import Refusal
    path, read = registry.source_of(model) or (None, None)
    if path is None:
        return
    try:
        same = path.read_bytes() == read
    except OSError:
        same = False
    if not same:
        raise Refusal(f"The file of the model {model}, {path}, was changed or taken away since PRISM read it, and a training "
                      f"begun now could not be resumed. Start PRISM again, so that it reads the file as it is now.",
                      field="model", says_what_to_do=True)


def _driven_by(experiment) -> tuple:
    """The drives ``experiment`` drives, those of its usual set first, then those its ranges draw."""
    return (*(component.entry_point for condition in experiment.conditions for component in condition.components),
            *experiment.family.driven)


def drives_of(model, experiment=None) -> "dict | None":
    """The drives a recording of the registered ``model`` may be driven by, each with the unit it is given in: those a
    training for ``experiment`` draws, in the experiment's order, or, with none, every drive the model has. None for no
    model, and for one that is not registered, whose drives nobody can tell."""
    from core import drives, registry
    compiled = getattr(registry.get(model), "compiled", None) if model else None
    if compiled is None:
        return None
    given = {entry.name: drives.given_in(entry) for entry in compiled.entry_points}
    return given if experiment is None else {name: given.get(name, "") for name in experiment.family.driven}


def has_several_drives(model) -> bool:
    """Whether the registered ``model`` has more than one drive, so that a page says which."""
    return len(drives_of(model) or ()) > 1


def never_read(experiment, model: str, ranged) -> dict:
    """Those of the scales ``ranged``, by their names, that nothing a training for ``experiment``, one of the registered
    ``model``, reads could tell: each is of drives alone that the experiment never draws, by their names, and no variable is
    shown in it. A posterior learns nothing of one, whatever its range."""
    from core import registry
    compiled = getattr(registry.get(model), "compiled", None)
    shown = {held for channel in experiment.channels for held in (channel.scale, channel.offset)}
    readers: dict = {}
    for entry in getattr(compiled, "entry_points", ()):
        for scale in dict.fromkeys((entry.scale, *entry.inputs)):
            readers.setdefault(scale, []).append(entry.name)
    return {scale: tuple(readers[scale]) for scale in ranged
            if scale in readers and scale not in shown and not set(readers[scale]) & set(experiment.family.driven)}


def cannot_show(what: str, scale, name: str, compiled, ranged: "Callable | None" = None) -> str:
    """Why ``what``, a variable an experiment of the model ``name`` records, cannot be shown in ``scale``: one the model has
    not; "" when it can, and for one shown in no unit, None. A model has its length and its time scale, those its drives are
    divided by, what one of these is worked out from, and every other scale one of its bounds files ranges, ``ranged`` as
    ``cannot_use`` takes it; which of them a run has is the bounds file's to say."""
    has = {"x_scale", "t_scale", *(one for entry in compiled.entry_points for one in (entry.scale, *entry.inputs))}
    if scale is None or scale in has or scale in (ranged or scales_ranged(bounds_files(name)))():
        return ""
    return f"It shows {what} in {scale}, which {name} does not have."


def cannot_record(what: str, name: str, compiled) -> str:
    """Why nothing of the model ``name`` can be recorded as ``what``, an expression: the names in it that are no quantity a
    recording is made of, that it does not read, the model's own reader having refused it in the words of its file, or that
    a number in it is none in single precision, in which a training computes it (``core.Models.cuda_model``); "" when it can
    be."""
    from core.Models import cuda_model
    from core.Models.user_model import RESERVED_NAMES, ModelParseError, compile_channel, identifiers
    try:
        compile_channel(compiled, "recorded", what)
    except ModelParseError:
        has = {*compiled.var_names, *compiled.param_names, *compiled.intermediate_names, *RESERVED_NAMES}
    else:
        try:
            cuda_model.model_source(compiled, [("recorded", what)])
        except ModelParseError as refused:
            if refused.field == "experiment":                    # keyed to the model, the fault is an equation's
                return (f"It records {what.strip()}, and a number in it is past what PRISM computes with, 3.4e38 at the "
                        f"most.")
        return ""
    missing = _listed(dict.fromkeys(one for one in identifiers(what) if one not in has))
    if not missing:
        return f"It records {what.strip() or 'nothing'}, which cannot be read."
    return (f"It records {missing}, which {name} does not have." if missing == what.strip() else
            f"It records {what.strip()}, and {name} has no {missing}.")


def _listed(words) -> str:
    """``words`` as a sentence lists them: "a", "a and b", "a, b and c"."""
    *first, last = [str(word) for word in words] or [""]
    return f"{', '.join(first)} and {last}" if first else last
