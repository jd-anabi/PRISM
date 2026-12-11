"""What the window remembers is written here, and nowhere else: a setting of the Settings page when it is changed, and
later each pick when it comes into use. Every write reaches the settings file at once, so that a crash loses nothing
that was applied, and a session that only looks writes nothing.

A write that fails is said in the window's log, and its caller is told: what is remembered stops nothing that is being
done. Keys are passed by position: a settings key is no refusal's key.

What was in use last time is read here too, for Home: the picks the settings file remembers, each left out when it can
no longer be found as it was used, so that Home names exactly what one press can apply and load. Reading them writes
nothing.
"""
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePath
from types import SimpleNamespace

from PySide6.QtCore import QSettings

from core import config

from . import settings

log = logging.getLogger(__name__)

#: The model and the experiment for training the first step applied last, put back as choices at the next launch. An
#: older build's keys of the first step, under ``inference_config/``, are read by nothing.
SETS_MODEL_KEY = "inference_sets/model"
EXPERIMENT_KEY = "inference_sets/experiment"
#: What Home's "Continue with these" loads of a training on sets of recordings, each written by the press that brings
#: it into use: the bounds file, the saved prior, the saved posterior and the observation. The bounds file and the prior
#: are put back as the Prior step's choices at the next launch too, the file in the folder of bounds files the model
#: step 1 applied last is configured from. An older build's keys of the Prior step, under ``inference_prior/``, are
#: read by nothing.
SETS_BOUNDS_KEY = "inference_sets/bounds"
SETS_PRIOR_KEY = "inference_sets/prior"
SETS_POSTERIOR_KEY = "inference_sets/posterior"
SETS_OBSERVATION_KEY = "inference_sets/observation"
#: The size of the averaged training started last, written once its run has been started and put back in the Training
#: step's boxes at the next launch: the trainings averaged, and the time for each in seconds.
TRAININGS_KEY = "inference_sets/trainings"
WALL_S_KEY = "inference_sets/wall_s"
#: What the narrowing round started last started with, written once its run has been started and put back on the
#: Narrowing round step at the next launch: the observation it was drawn around, by its id, and the time for each
#: training in seconds. The keys an older build kept of today's narrowing round, under ``inference_tsnpe/``, are read by
#: nothing but the observation of today's design below.
ROUND_OBSERVATION_KEY = "inference_sets/round/observation"
ROUND_WALL_S_KEY = "inference_sets/round/wall_s"
#: The posterior of today's design that came into use last, written as it comes into use. A posterior trained on sets of
#: recordings is remembered under ``SETS_POSTERIOR_KEY`` as it comes into use, by the press that checks it and by the
#: press that infers with it, and that key is put back as the choice of the Training page's list of saved posteriors at
#: the next launch. The keys an older build kept of the
#: batches and the simulations per batch of a training of today's design, under ``inference_posterior/``, are read by
#: nothing.
POSTERIOR_KEY = "inference_posterior/posterior"
#: The observation of today's design that came into use last, by its id: written as a load puts it in use. An
#: observation of sets of recordings is remembered under ``SETS_OBSERVATION_KEY`` as it comes into use, as an
#: inference's run returns it, and Home's "Continue with these" loads it.
OBSERVATION_KEY = "inference_tsnpe/observation"
#: What an inference on sets of recordings started with, written once its run has been started and put back as choices
#: at the next launch: the mode; the table of recordings, its drives by their kinds and frequencies and its files with
#: their drives, as one text (JSON); the cell file of a simulated cell with the model it is a cell of, chosen again only
#: for that model; and the design it was simulated at. The amplitudes and the frame intervals are never written: they
#: open blank at every launch. The keys an older build kept of today's inference, under ``inference_infer/``, are read
#: by nothing.
SET_INFER_MODE_KEY = "inference_sets/infer/mode"
SET_RECORDINGS_KEY = "inference_sets/infer/recordings"
SET_CELL_KEY = "inference_sets/infer/cell"
SET_CELL_MODEL_KEY = "inference_sets/infer/cell_model"
SET_DESIGN_KEY = "inference_sets/infer/design"
#: The plan last used with a model, by its name, and when, each written with what comes into use or starts with it,
#: blank when that had no plan: the hint beside the list of plans on step 1. The model's name in lower case completes
#: each.
LAST_USED_KEY = "plans/last_used/{}"
LAST_USED_AT_KEY = "plans/last_used_at/{}"
#: The window's log, when the settings file could not be written: the file, and why.
NOT_WRITTEN_TEXT = "The settings file %s could not be written (%s): what was set holds until PRISM is closed."


def put(key: str, value: object) -> bool:
    """Remember ``value`` under ``key``, now. True when it reached the settings file."""
    return put_many(((key, value),))


def put_many(pairs: Iterable[tuple[str, object]]) -> bool:
    """Remember each ``(key, value)`` of ``pairs``, now, in one write of the file. True when they reached it."""
    store = None
    try:
        store = settings.settings()
        for key, value in pairs:
            store.setValue(key, value)
        store.sync()
    except Exception as error:               # noqa: BLE001 -- what is remembered stops nothing being done
        log.warning(NOT_WRITTEN_TEXT, "" if store is None else store.fileName(), f"{type(error).__name__}: {error}")
        return False
    if store.status() != QSettings.NoError:
        log.warning(NOT_WRITTEN_TEXT, store.fileName(), store.status().name)
        return False
    return True


# ── what was in use last time ──
@dataclass(frozen=True)
class Picks:
    """What was in use last time, each None when it can no longer be found as it was used: the model, by its engine
    name; the experiment it was trained for, by its file's stem; the bounds file, as step 2's list names it in the
    model's own folder; the saved prior and the saved posterior, by their ids, each with the words a sentence names it
    by ("the prior retrain_prior", "the unnamed posterior, 1 Oct 2026, 22:29"); the saved observation, by its id, with
    its words ("the observation cell_b"); and the plan last used with the model, by its name as the folder of plans
    lists it."""
    model: "str | None" = None
    experiment: "str | None" = None
    bounds: "str | None" = None
    prior: "str | None" = None
    posterior: "str | None" = None
    plan: "str | None" = None
    prior_words: str = ""
    posterior_words: str = ""
    observation: "str | None" = None
    observation_words: str = ""


def _manifest(store, kind: str, ident: str):
    """The manifest of the record ``ident`` of ``kind``, or None when it cannot be read: deleted, torn, or in a store
    that cannot be read."""
    try:
        return store.get(kind, ident)
    except Exception:                        # noqa: BLE001 -- a record that cannot be read is one that is gone
        return None


def _words_of(word: str, manifest) -> str:
    """How a sentence names a record by its manifest: "the prior retrain_prior", or "the unnamed prior, 1 Oct 2026,
    22:29"."""
    from . import record_words
    return record_words.phrase_of(word, SimpleNamespace(kind=manifest.kind, name=manifest.name, manifest=manifest))


def experiment_names(folder) -> tuple[str, ...]:
    """The experiments at the top of ``folder``, a model's folder of experiments, by their files' stems in the order of
    the alphabet: its own ``.json`` files, none of a folder inside it (the bench experiments stand in one). Empty for a
    folder that is not there or cannot be listed."""
    folder = Path(folder)
    try:
        return tuple(sorted((path.stem for path in folder.iterdir() if path.is_file() and path.suffix == ".json"),
                            key=lambda stem: (stem.casefold(), stem)))
    except OSError:
        return ()


def _trained_for(manifest, *, model: str, prior: str, experiment: str) -> bool:
    """Whether a posterior's record is a training on sets of recordings of ``model``, from the prior ``prior`` and for
    the experiment ``experiment``, as its load reads it."""
    body = manifest.body or {}
    named = ((body.get("conditioning") or {}).get("experiment") or {}).get("name")
    return ((manifest.config or {}).get("model") == model and (manifest.parents or {}).get("prior") == prior
            and body.get("mode") == "sets" and named == experiment)


def _observation_of(manifest, *, model: str, param_keys) -> bool:
    """Whether an observation's record is one of sets of recordings of ``model``, over the parameters ``param_keys`` in
    their order (the prior's): never when the prior's record names no parameters, whatever the observation's holds."""
    held = manifest.config or {}
    return (held.get("model") == model and (manifest.body or {}).get("mode") == "sets" and param_keys is not None
            and list(held.get("param_keys") or []) == list(param_keys))


def last_plan(model: str, name: str, *, plans_folder=None):
    """The plan ``name`` last used with ``model``, read and checked as step 1 reads a plan, in the model's folder of
    plans under ``plans_folder`` (the window's folder of plans unless one is handed), found without regard to case and
    named as the folder lists it: None when there is no name, or the plan is gone or has problems."""
    from core import plans as engine_plans
    from core.SBI import set_models
    from . import plans
    folder = plans.model_folder(plans.PLAN_FOLDER if plans_folder is None else plans_folder, model)
    path = plans.taken(folder, name) if name else None
    if path is None:
        return None
    try:
        return plans.read_checked(path, bounds_folder=config.bounds_folder(set_models.bounds_model(model)),
                                  experiments_folder=config.experiments_folder(model))
    except engine_plans.PlanRefusal:
        return None


def remembered_picks(*, store, plans_folder=None) -> Picks:
    """What was in use last time, read from the settings file, for Home to name and one press to apply and load: the
    model step 1 applied last, while a training on sets of recordings trains it (``set_models.trainable_models``; else
    nothing at all); the experiment applied with it, while the model's folder of experiments holds it at its top; the
    bounds file last in use, while the folder of bounds files that model is configured from (its twin's, whose
    stability screen screens its prior) lists it by exactly that name; the prior last in use, while the
    bounds file stands and its record, which can be read, was made on that very file, for the model or for the built-in
    model it shares its parameters with; the posterior last in use, while the prior and the experiment stand and its
    record, which can be read, is a training on sets of recordings of the model from that prior and for that
    experiment; the observation last in use, while the posterior stands and its record, which can be read, is one of
    sets of recordings of the model over the prior's parameters in their order; and the plan last used with the model,
    while its file is there and has no problem. A key nobody wrote yet reads as blank, and an older build's keys of the
    first step are read by nothing. Nothing is written, and nothing is read but the settings file, the model's folders
    of experiments and bounds files, three records' manifests and one plan file."""
    from core.Helpers import file_manager
    from core.SBI import set_models
    from .panels.inference.prior_tab import recorded_file
    qs = settings.settings()
    model = settings.get_str(qs, SETS_MODEL_KEY, "")
    if model not in set_models.trainable_models():
        return Picks()
    named = settings.get_str(qs, EXPERIMENT_KEY, "")
    experiment = named if named and named in experiment_names(config.experiments_folder(model)) else None
    bounds = prior = posterior = None
    prior_words = posterior_words = ""
    key, folder = settings.get_str(qs, SETS_BOUNDS_KEY, ""), config.bounds_folder(set_models.bounds_model(model))
    if key and Path(folder).is_dir() and key in file_manager.list_dir(str(folder)):
        bounds = key
    ident = settings.get_str(qs, SETS_PRIOR_KEY, "")
    manifest = _manifest(store, "prior", ident) if bounds and ident else None
    param_keys = None
    if (manifest is not None and (manifest.config or {}).get("model") in (model, set_models.twin_of(model))
            and recorded_file((manifest.inputs or {}).get("bounds")) == PurePath(bounds).as_posix()):
        prior, prior_words = ident, _words_of("prior", manifest)
        param_keys = (manifest.config or {}).get("param_keys")
    used = last_plan(model, settings.get_str(qs, LAST_USED_KEY.format(model.lower()), "").strip(),
                     plans_folder=plans_folder)
    ident = settings.get_str(qs, SETS_POSTERIOR_KEY, "")
    manifest = _manifest(store, "posterior", ident) if prior and experiment and ident else None
    if manifest is not None and _trained_for(manifest, model=model, prior=prior, experiment=experiment):
        posterior, posterior_words = ident, _words_of("posterior", manifest)
    observation, observation_words = None, ""
    ident = settings.get_str(qs, SETS_OBSERVATION_KEY, "")
    manifest = _manifest(store, "observation", ident) if posterior and ident else None
    if manifest is not None and _observation_of(manifest, model=model, param_keys=param_keys):
        observation, observation_words = ident, _words_of("observation", manifest)
    return Picks(model, experiment, bounds, prior, posterior, None if used is None else used.name, prior_words,
                 posterior_words, observation, observation_words)
