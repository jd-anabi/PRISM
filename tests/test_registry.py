"""The registry of models (core/registry.py): every model it lists is a model of one's own, typed in its file and
registered from it, as the window and the command line register them as they start; it lists no model of its own.

WHAT THIS LOCKS DOWN
    * Before any model is registered the registry lists none, and the configuration's live lists of models and labels
      are empty; registering the suites' hair bundle from its file lists it, with its labels, as a model of one's own
      whose kernel can simulate it, and taking it out again empties the lists once more.
    * A name the registry does not hold, a name an earlier PRISM shipped among them, is no model: it has no entry, is
      no model of one's own and has no drift that reads the state.
"""
from core import config, registry

_TYPED = "HAIRBUNDLEGATINGSPRING3D"


def test_the_registry_holds_typed_models_alone():
    """No model is listed until one is registered from its file; the suites' hair bundle, registered from its file,
    is listed with its labels as a model of one's own, and taking it out empties the lists; a name the registry does not
    hold, one an earlier PRISM shipped among them, has no entry."""
    held = [registry.get(name) for name in registry.user_model_names()]     # registered by tests before this one
    for spec in held:
        registry.unregister(spec.name)
    try:
        assert registry._SPECS == {} and config.VALID_MODELS == [] and config.VALID_LABELS == [], (
            "the registry lists a model no file declares", sorted(registry._SPECS))
        registry.load_user_models()
        spec = registry.get(_TYPED)
        assert spec is not None and spec.is_user_model and spec.compiled is not None, registry.load_errors
        assert all(entry.is_user_model for entry in registry._SPECS.values())
        assert config.VALID_LABELS[config.VALID_MODELS.index(_TYPED)] == spec.labels
        for name in ("NADROWSKI", "HOPF", "BP"):
            assert registry.get(name) is None and not registry.is_user_model(name), name
            assert not registry.state_dep_drift(name), name
            assert name not in config.VALID_MODELS, name
        for name in registry.user_model_names():
            registry.unregister(name)
        assert config.VALID_MODELS == [] and config.VALID_LABELS == []
    finally:
        for name in registry.user_model_names():
            registry.unregister(name)
        for spec in held:
            registry.register(spec)
