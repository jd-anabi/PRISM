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
    source: bytes | None = None        # that file as it was read for this: what every record of the model keeps a copy of
    # ND parameter NAMES this model asks to be boxed in log space, read by reparam.nd_log_mask. Carried on the spec
    # because the saved doc is otherwise read and discarded at load time, leaving nothing downstream to ask.
    log_params: list = field(default_factory=list)


_SPECS: dict = {}

# (path, message) of each file and folder among the models PRISM could read no model in, as they were read last: a model
# file that failed to load, and a folder that holds none (``folders_without_a_model``) -- listed under Your own models and
# named on Home, both from here, never raised.
load_errors: list = []

# What stood among the models as they were read last (``_standing``); None before the first reading (``load_what_came``).
_read_last: "tuple | None" = None
# Whether that reading met a model file it could not open, one another program held.
_held_by_another = False


def get(name: str) -> "ModelSpec | None":
    return _SPECS.get(str(name).upper())


def source_of(name: str) -> "tuple[Path, bytes] | None":
    """The path of the file the model ``name`` was registered from, and its bytes as they were read then; None for a name
    the registry does not hold, or one no file declares."""
    spec = get(name)
    source = getattr(spec, "source", None)
    return None if source is None else (Path(spec.spec_path), source)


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


def folders_without_a_model() -> list:
    """(path, message) of each folder among the models that holds files and no model file, the one named for the folder:
    the path is that file's, which is not there. A folder copied there by hand under another name, most often; or one the
    system will not list, with what it said. Where that is the folder of every model's, the path is its own."""
    from core.Helpers import model_store
    try:
        folders = model_store.folders_of_models()
    except (FileNotFoundError, NotADirectoryError):             # no model saved yet, or a file in the folder's place
        return []
    except OSError as error:
        return [(config.MODELS_PATH, f"the folder of your models cannot be looked in: {error.strerror or error}.")]
    found = []
    for folder, files in folders:
        missing = folder / f"{folder.name.upper()}.json"
        if isinstance(files, OSError):
            found.append((missing, f"the folder {folder.name} cannot be looked in: {files.strerror or files}."))
        elif files and f"{folder.name}.json".lower() not in (name.lower() for name in files):
            others = sorted(name for name in files if name.lower().endswith(".json"))
            found.append((missing,
                          f"the folder {folder.name} holds no such file, and a model's file has the name of its folder, in "
                          f"capitals." + (f" It holds {others[0]}: if that is the model, name the folder "
                                          f"{others[0][:-len('.json')].lower()}." if len(others) == 1 else "")))
    return found


def _standing() -> tuple:
    """What stands among the models now, by which one reading is told from the next: each model file, by its path, its size
    and when it was written; and each folder that holds none, with why."""
    from core.Helpers import model_store
    held = set()
    for path in model_store.list_user_models():
        try:
            told = Path(path).stat()
        except OSError:                                         # gone since it was listed
            continue
        held.add((str(path), told.st_size, told.st_mtime_ns))
    return frozenset(held), tuple(folders_without_a_model())


def load_what_came() -> bool:
    """The models' folder read again where what stands in it is not what stood there at the last reading: a model, or a
    folder PRISM cannot read one in, put there by hand while PRISM is open, changed or taken away. A model whose name none
    registered has is registered. One registered stays as it was read, whatever became of its file since, for what is in
    use was made with it: that its file can be read no longer is a line of ``load_errors``, beside the model. A file that
    could not be opened, one another program held, is tried again though nothing in the folder moved. Whether that
    changed what this module holds, a model or a line of ``load_errors``. A process that has not read the folder yet reads
    nothing here."""
    if _read_last is None or (_standing() == _read_last and not _held_by_another):
        return False
    names, said = user_model_names(), list(load_errors)
    _read_the_models(frozenset(names))
    return user_model_names() != names or load_errors != said


def load_user_models() -> None:
    """Scan config.MODELS_PATH (at CALL time -- tests monkeypatch the path) and register every valid
    saved model; collect what could not be read into ``load_errors``. Idempotent; never raises."""
    _read_the_models()


def _read_the_models(stay: frozenset = frozenset()) -> None:
    """The one reading of the models' folder, those named in ``stay`` left as they are registered: a file of theirs is read
    for what is wrong with it alone, and not at all while it holds what they were registered from."""
    global _read_last, _held_by_another
    from core.Helpers import model_store

    load_errors.clear()
    _read_last, _held_by_another = _standing(), False
    for path in model_store.list_user_models():
        held = get(Path(path).stem) if Path(path).stem.upper() in stay else None
        try:
            source = Path(path).read_bytes()
            if held is not None and source == held.source:
                continue
            doc = model_store.load_user_model(path, data=source)    # the current form, whatever the file's
            compiled = model_store.compile_model(doc)
            if held is not None:
                continue
            register(ModelSpec(
                name=doc["name"],
                labels=list(compiled.param_names),
                state_dep_drift=compiled.state_dep_noise,   # multiplicative noise
                is_user_model=True,
                n_vars=len(compiled.var_names),
                variables=doc["variables"],
                compiled=compiled,
                spec_path=Path(path),
                source=source,
                log_params=model_store.nd_log_params(doc),
            ))
        except Exception as e:                                  # noqa: BLE001 -- one bad file must not
            load_errors.append((Path(path), str(e)))            # brick startup
            _held_by_another = _held_by_another or isinstance(e, OSError)
    load_errors.extend(_read_last[1])
