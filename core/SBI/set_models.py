"""The models a training on sets of recordings trains, read by the window's first step to list them.

THE TYPED MODELS (``is_typed``). A registered model of one's own that runs at its entry points (compiled, with at least
one non-dimensional parameter): its prior is screened on its own kernel, over a bounds file of its own folder, each
parameter under its own name (``core.SBI.set_prior.build_set_prior``), and the window's Prior step builds and loads such
a model's prior so.

THE MODELS (``trainable_models``). Each typed model that holds at least one experiment file at the top of its folder of
experiments (``core.config.experiments_folder``). Nothing but the registry and that folder's listing is read.

Its head imports the standard library alone: ``core.config`` and ``core.registry``, the two modules it reads, import
torch, so they are imported inside the functions as they are called, and importing this module loads no torch. Nothing
here imports the set trainer, its records or the fused simulator, so the window's first step, its Prior step and its
remembered selections list the models without them; ``core.SBI.set_records`` takes ``trainable_models`` from here, for
the set path.
"""
from __future__ import annotations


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
    """The models a set training trains, in the registry's order: each typed model (``is_typed``) that holds at least
    one experiment file at the top of its folder of experiments (``config.experiments_folder``). Reads the registry and
    the folders' listings, nothing else."""
    from core import config, registry
    found = []
    for name in registry.user_model_names():
        if not is_typed(name):
            continue
        folder = config.experiments_folder(name)
        try:
            held = folder.is_dir() and any(path.is_file() and path.suffix == ".json" for path in folder.iterdir())
        except OSError:                      # a folder that cannot be listed holds no experiment to train for
            held = False
        if held:
            found.append(name)
    return tuple(found)
