"""The models a training on sets of recordings trains, read by the window's first step to list them.

THE MODELS (``trainable_models``). A registered model of one's own that runs at its entry points (compiled, with at
least one non-dimensional parameter), shares its parameters with a built-in model (``twin_of``) and holds at least one
experiment file at the top of its folder of experiments (``core.config.experiments_folder``). Nothing but the registry
and that folder's listing is read.

THE TWINS (``TWINS``, ``twin_of``). The built-in model each such model shares its parameters with, by engine name: a set
training draws from the prior made for that model over the same box, screened by that model's stability screen
(``core.SBI.set_records.load_training_prior``). That screen takes the box's columns by their place in the twin's own
order, so such a model is configured over a bounds file of its twin's folder (``bounds_model``), whose files keep that
order.

THE TYPED MODELS (``is_typed``). A registered model of one's own that runs at its entry points, whose prior is screened
on its own kernel (``core.SBI.set_prior.build_set_prior``): the window's Prior step builds and loads such a model's prior
so.

Its head imports the standard library alone: ``core.config`` and ``core.registry``, the two modules it reads, import
torch, so they are imported inside ``trainable_models`` as it is called, and importing this module loads no torch.
Nothing here imports the set trainer, its records or the fused simulator, so the window's first step, its Prior step and
its remembered selections list the models without them; ``core.SBI.set_records`` takes the three names from here, for
the set path.
"""
from __future__ import annotations

#: The built-in model each model of one's own a set training trains shares its parameters with, by engine name.
TWINS = {"HAIRBUNDLEGATINGSPRING3D": "NADROWSKI"}


def twin_of(model) -> "str | None":
    """The built-in model ``model`` shares its parameters with (``TWINS``), or None for a model that has none."""
    return TWINS.get(str(model).upper()) if isinstance(model, str) else None


def bounds_model(model) -> "str | None":
    """The model whose folder of bounds files a configuration of ``model`` is built from: its twin's (``twin_of``), whose
    stability screen screens its prior and hands its model the box's columns by their place in the twin's own order, so
    that the box, the prior and every posterior list the parameters in that order; else ``model``'s own."""
    return twin_of(model) or model


def is_typed(model) -> bool:
    """Whether ``model`` (an engine name) is a typed model: a registered model of one's own that runs at its entry
    points (compiled, with at least one non-dimensional parameter), whose prior is screened on its own kernel. Reads the
    registry alone; False for a built-in model, for a name the registry does not hold and for anything not a name."""
    if not isinstance(model, str) or not model:
        return False
    from core import registry
    spec = registry.get(model)
    compiled = getattr(spec, "compiled", None)
    return bool(spec is not None and spec.is_user_model and compiled is not None
                and len(getattr(compiled, "param_names", ())) >= 1)


def trainable_models() -> tuple[str, ...]:
    """The models a set training trains, in the registry's order: each registered model of one's own that runs at its
    entry points (compiled, with at least one non-dimensional parameter), has a twin (``twin_of``) and holds at least one
    experiment file at the top of its folder of experiments (``config.experiments_folder``). Reads the registry and the
    folders' listings, nothing else."""
    from core import config, registry
    found = []
    for name in registry.user_model_names():
        spec = registry.get(name)
        compiled = getattr(spec, "compiled", None)
        if compiled is None or len(getattr(compiled, "param_names", ())) < 1 or twin_of(name) is None:
            continue
        folder = config.experiments_folder(name)
        try:
            held = folder.is_dir() and any(path.is_file() and path.suffix == ".json" for path in folder.iterdir())
        except OSError:                      # a folder that cannot be listed holds no experiment to train for
            held = False
        if held:
            found.append(name)
    return tuple(found)
