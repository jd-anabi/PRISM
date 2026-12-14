"""Runtime model registry: the models of one's own (Resources/Models/<name>/<NAME>.json), the typed models among them.

``config.VALID_MODELS`` / ``config.VALID_LABELS`` are two parallel lists of the registered models' names and
labels, which their readers index together, so ``register`` appends a model to both in place and ``unregister`` takes
it out of both. Loading is an explicit call (``load_user_models()``, from core.gui.app.build_app and core.tool.main),
never an import side effect: the GUI test suite constructs MainWindow directly and must keep seeing pristine registries.

``register`` puts a model into every model list. A training on sets of recordings takes only a typed model
(``core.SBI.set_models.is_typed``): one that runs at its entry points, with at least one non-dimensional parameter to
infer. A model of one's own starts from the initial conditions its definition declares, each a number or a range the
start is drawn from at random (``core.SBI.Priors.user_prior.drawn_inits``).
"""
from dataclasses import dataclass, field
from pathlib import Path

import torch

from core import config


@dataclass
class ModelSpec:
    name: str                          # canonical (uppercase) name as shown in every model dropdown
    labels: list                       # per-ND-param plot labels: the parameters' names
    state_dep_drift: bool = False      # True iff any D references state (multiplicative noise)
    is_user_model: bool = False
    n_vars: int = 0
    variables: list = field(default_factory=list)   # [{name, drift, D, init}]
    compiled: object = None            # user_model.CompiledUserModel
    spec_path: Path | None = None      # the Resources/Models/<name>/<NAME>.json source
    # ND parameter NAMES this model asks to be boxed in log space, read by reparam.nd_log_mask. Carried on the spec
    # because the saved doc is otherwise read and discarded at load time, leaving nothing downstream to ask.
    log_params: list = field(default_factory=list)


_SPECS: dict = {}

# (path, message) per model file that failed to load -- listed under Your own models, never raised.
load_errors: list = []


def get(name: str) -> "ModelSpec | None":
    return _SPECS.get(str(name).upper())


def is_user_model(name: str) -> bool:
    spec = get(name)
    return spec is not None and spec.is_user_model


def user_model_has_forcing(name: str) -> bool:
    """True if a user model declares an entry point, through which a drive enters its drifts; a
    version-3 model's drive per variable is read as an entry point on that variable."""
    spec = get(name)
    return bool(spec and spec.is_user_model and spec.compiled is not None and spec.compiled.entry_points)


def is_sbi_user_model(name: str) -> bool:
    """A model of one's own with NO entry point (spontaneous dynamics only) and at least one ND parameter to infer.
    A model with no parameter has nothing to infer and cannot build a stability-screened prior."""
    spec = get(name)
    return bool(
        spec and spec.is_user_model
        and not user_model_has_forcing(name)
        and spec.compiled is not None
        and len(spec.compiled.param_names) >= 1
    )


def state_dep_drift(name: str) -> bool:
    """The model's state-dependent-diffusion flag; False for a name the registry does not hold."""
    spec = get(name)
    return spec is not None and spec.state_dep_drift


def register(spec: ModelSpec) -> None:
    """Register (or re-register) a spec and keep the live VALID_MODELS/VALID_LABELS lists in sync: a new name is
    appended to both, a name already listed has its labels replaced in place."""
    _SPECS[spec.name] = spec
    if spec.name in config.VALID_MODELS:
        config.VALID_LABELS[config.VALID_MODELS.index(spec.name)] = spec.labels
    else:
        config.VALID_MODELS.append(spec.name)
        config.VALID_LABELS.append(spec.labels)


def unregister(name: str) -> None:
    """Remove a model of one's own from the registry and the live lists; a name the registry does not hold is left."""
    name = str(name).upper()
    spec = _SPECS.get(name)
    if spec is None or not spec.is_user_model:
        return
    del _SPECS[name]
    if name in config.VALID_MODELS:
        idx = config.VALID_MODELS.index(name)
        config.VALID_MODELS.pop(idx)
        config.VALID_LABELS.pop(idx)


def user_model_names() -> list:
    return [s.name for s in _SPECS.values() if s.is_user_model]


def load_user_models() -> None:
    """Scan config.MODELS_PATH (at CALL time -- tests monkeypatch the path) and register every valid
    saved model; collect per-file failures into ``load_errors``. Idempotent; never raises."""
    from core.Helpers import model_store
    from core.Models.user_model import build_compiled_step, build_corrected_step

    load_errors.clear()
    for path in model_store.list_user_models():
        try:
            doc = model_store.load_user_model(path)                 # the version-4 form, whatever the file's
            compiled = model_store.compile_model(doc)
            # Best-effort JIT fast paths, one for each step (used only on CUDA; None -> that step's eager loop,
            # euler or heun; a model that keeps the plain step builds no corrected one). Kept OUT of the
            # builder's validate (correctness-only) so the GUI thread never pays the torch.jit.script cost.
            compiled.compiled_step_fn = build_compiled_step(compiled)
            compiled.corrected_step_fn = build_corrected_step(compiled)
            register(ModelSpec(
                name=doc["name"],
                labels=list(compiled.param_names),
                state_dep_drift=compiled.state_dep_noise,   # multiplicative noise -> solver g(x) per step
                is_user_model=True,
                n_vars=len(compiled.var_names),
                variables=doc["variables"],
                compiled=compiled,
                spec_path=Path(path),
                log_params=model_store.nd_log_params(doc),
            ))
        except Exception as e:                                  # noqa: BLE001 -- one bad file must not
            load_errors.append((Path(path), str(e)))            # brick startup


def make_user_simulator(spec: ModelSpec, params: torch.Tensor, force: torch.Tensor,
                        inits: torch.Tensor, t: torch.Tensor, *, freqs_per_batch: int = 1,
                        segs: int = 1, batch_size: int = 1,
                        device: torch.device = torch.device('cpu')):
    """Construct a UserSimulator for a registered user-model spec (lazy import keeps registry light).
    ``freqs_per_batch`` packs several drive frequencies into one simulator call; it defaults to 1, and
    no caller packs any now."""
    from core.Simulator.user_simulator import UserSimulator
    if spec.compiled is None:
        raise RuntimeError(f"User model '{spec.name}' has no compiled definition.")
    return UserSimulator(spec.compiled, params, force, inits, t, freqs_per_batch=freqs_per_batch,
                         segs=segs, batch_size=batch_size, device=device)
