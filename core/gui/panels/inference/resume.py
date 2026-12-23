"""A kept training after a reopening: what the window reads to offer it, what stops its Resume before anything is read,
and its call, made from its own record and never from a form.

A kept training on sets of recordings is resumed in what steps 1 and 2 hold, never from a chain of loads: its model and
its experiment the ones step 1 holds, its prior the one in use, each checked before anything starts
(``set_resume_problems``); its call hands the averaged training every setting its record holds (``set_resume_call``),
since the trainer compares them with its record. A kept narrowing round is resumed the same way on the Narrowing round
step, in the region its rows were drawn in (``set_round_problems``, ``set_round_resume_call``). An average begun and not
finished is continued after its last finished training the same way (``continue_problems``, ``set_continue_call``), by
one press on its own step's list (``continue_an_average``). The posterior a round narrows and the observation it
trains around are handed to its run by their ids and read whole there, as it begins (``round_records``): the window's
thread reads their records' manifests alone. A kept training of the earlier design is offered by no step: Records lists
it and deletes it.
"""
from pathlib import Path

from core import config

from ... import continuing
from ...keys import place_words
from ...run import history
from ...run.retry import round_resume_seed
from ...step_facts import variables_words

#: What stops a Resume before anything is read: the prior it was trained with gone.
PRIOR_GONE_TEXT = "The prior it was trained with is no longer in Records."
#: What stops a kept narrowing round's Resume besides: the posterior it narrows, or its observation, gone.
PARENT_GONE_TEXT = "The posterior it narrows, {}, is no longer in Records."
OBSERVATION_GONE_TEXT = "The observation it was trained around is no longer in Records."
#: The same, for a record that names neither.
NO_PARENT_TEXT = "Its record names no posterior it narrows."
NO_OBSERVATION_TEXT = "Its record names no observation it was trained around."
#: What stops a narrowing round's Resume or Continue for good: the posterior it narrows is of several variables.
SEVERAL_VARIABLES_TEXT = ("The posterior it narrows was trained on the variables {}, and a narrowing round works for a "
                          "posterior of one variable only.")
#: What stops a Resume, or a Continue, of a training on sets of recordings before anything starts: what steps 1 and 2
#: hold that is not what it was trained with.
NO_EXPERIMENT_HELD_TEXT = "Apply its model, {}, with an experiment for training in step 1 first."
NO_MODEL_HELD_TEXT = "Apply its model, {}, in step 1 first."
OTHER_MODEL_TEXT = "It was trained for the model {}; step 1 holds {}."
EXPERIMENT_GONE_TEXT = "The experiment file {} is no longer in the model's folder of experiments."
OTHER_EXPERIMENT_TEXT = "Its average was trained for the experiment {}; step 1 holds {}."
NO_PRIOR_HELD_TEXT = "Load the prior it was trained with in step 2 first."
OTHER_PRIOR_TEXT = "It was trained with another prior than the one in use: load its own in step 2 first."
#: What stops a Resume, or a Continue, whatever steps 1 and 2 hold: its model gone, or another one now than it was
#: trained with (the words of what differs, and what gives it back); and for a Resume, a file of its model saved again.
MODEL_GONE_TEXT = "Its model {} is no longer in PRISM."
MODEL_CHANGED_TEXT = "Its model {} has changed: {}. {}"
MODEL_UNKNOWN_TEXT = ("The file of its model {} is not the one it was trained with, and the copy its record keeps of that "
                      "one {}. {}")
RESUMED_ONCE_TEXT = "It can be resumed once the model's file is the one its record keeps."
CONTINUED_ONCE_TEXT = "It can be continued once the model says what its record's copy says."
SAVED_AGAIN_TEXT = ("The {} of its model was saved again since it was kept. A training is resumed only with the very files "
                    "it began with, so this one cannot be resumed.")
#: What a step's Continue says of an average begun and not finished that another step continues.
CONTINUED_ON_TEXT = "It is continued on {}."


def same_model(one, other) -> bool:
    """Whether two names name one model, as a model's folder is found: case aside."""
    return str(one).upper() == str(other).upper()


def read_offers(store, folder) -> tuple:
    """What a reopened window can offer, read now: the kept trainings on sets of recordings of ``store`` (none read when
    the store lists no kept training of that design), the kept narrowing rounds among them, the averages begun and not
    finished, the run history in ``folder``, each kept training's prior as a sentence names it, and a kept narrowing
    round's observation and parent posterior the same way, each record read once; a kept training whose records its
    Resume loads are no longer in Records, from those same readings, or whose model has changed since or is gone
    (``cannot_be_resumed``), offers no Resume and says why, and so does an average begun and not finished.
    The one reading of these; its caller never asks while a run is live. What cannot be read offers nothing, and
    nothing raises."""
    from types import SimpleNamespace
    from ... import record_words
    try:
        listed = bool(store.list("fit"))
    except Exception:                        # noqa: BLE001 -- a store that cannot be read keeps nothing to offer
        listed = False
    set_rows, averages = [], []
    try:
        from core.SBI import set_fit_state
        if listed and any(_of_the_set_design(store, row, set_fit_state.DESIGN) for row in store.list("fit")):
            # The trainer's code is read only when a kept set training stands in the store; a kept narrowing round,
            # which holds the region its rows were drawn in, is offered on the Narrowing round step.
            set_rows = set_fit_state.kept_set_fits(store)
    except Exception:                        # noqa: BLE001 -- a store that cannot be read keeps nothing to offer
        set_rows = []
    try:
        if any(row.mode == "sets" for row in store.list("posterior")):
            from core.SBI import set_average
            averages = [(manifest, set_average.continued_as(manifest))
                        for manifest in set_average.unfinished_averages(store)]
    except Exception:                        # noqa: BLE001 -- a store that cannot be read begins no average
        averages = []
    try:
        runs = history.runs_of(Path(folder), records_root=str(store.root))
    except OSError:
        runs = []
    held: dict = {}

    def present(kind: str, ident: str):
        # Each record read once, with ``store.get``; raises, as it does, for one no longer in Records.
        if (kind, ident) not in held:
            try:
                held[kind, ident] = store.get(kind, ident)
            except Exception:                # noqa: BLE001 -- a record no longer in Records is said so
                held[kind, ident] = None
        if held[kind, ident] is None:
            raise LookupError(kind)
        return held[kind, ident]

    def label(kind: str, ident: str):
        try:
            manifest = present(kind, ident)
            return record_words.phrase_of(kind, SimpleNamespace(kind=kind, name=manifest.name, manifest=manifest))
        except Exception:                    # noqa: BLE001 -- a record no longer in Records is said so
            return None

    return continuing.offers(runs, records_root=str(store.root),
                             prior_label=lambda ident: label("prior", ident), label=label,
                             gone=lambda row: cannot_be_resumed(row, present), set_rows=set_rows, averages=averages,
                             otherwise=lambda manifest: average_model_changed(store, manifest))


def _of_the_set_design(store, row, design: str) -> bool:
    """Whether the kept training ``row`` lists is one of the design ``design``, read off its record's identity; False for
    a record that cannot be read."""
    try:
        identity = store.get("fit", row.id).body.get("identity")
    except Exception:                        # noqa: BLE001 -- removed since it was listed
        return False
    return isinstance(identity, dict) and identity.get("design") == design


def _in_records(present, kind: str, ident) -> bool:
    """Whether the record ``ident`` of ``kind`` is in Records, as ``present`` finds it (``store.get``, or a reading of
    it), which raises for one that is not; an id that is no name is in no Records."""
    if not isinstance(ident, str) or not ident:
        return False
    try:
        present(kind, ident)
    except Exception:                        # noqa: BLE001 -- deleted, torn, or never named
        return False
    return True


def prior_gone(kept, present) -> tuple[str, ...]:
    """The prior the kept training ``kept`` names gone from Records, as its sentence; none while ``present`` finds
    it."""
    prior = (getattr(kept, "parents", None) or {}).get("prior")
    return () if _in_records(present, "prior", prior) else (PRIOR_GONE_TEXT,)


def round_records_gone(kept, present) -> tuple[str, ...]:
    """The posterior the kept narrowing round ``kept`` narrows and the observation it was trained around, each gone from
    Records by the id its record names, as its sentence: the posterior named by that id, which is all that is known of
    a record that is gone; a record that names no such id says so."""
    found = []
    parents = getattr(kept, "parents", None) or {}
    for kind, key in (("posterior", "parent_posterior"), ("observation", "observation")):
        ref = parents.get(key)
        if not isinstance(ref, str) or not ref:
            found.append(NO_PARENT_TEXT if kind == "posterior" else NO_OBSERVATION_TEXT)
        elif not _in_records(present, kind, ref):
            found.append(PARENT_GONE_TEXT.format(ref) if kind == "posterior" else OBSERVATION_GONE_TEXT)
    return tuple(found)


def of_several_variables(parents, present) -> tuple[str, ...]:
    """That the posterior a narrowing round narrows, the one its record's ``parents`` name, was trained on several
    variables, which no round narrows, as its sentence, by the experiment that posterior's own record holds; none for
    one of a single variable, and for one ``present`` does not find, which is said gone."""
    try:
        held = present("posterior", (parents or {})["parent_posterior"])
        names = [channel["name"] for channel in held.body["conditioning"]["experiment"]["channels"]]
    except Exception:                        # noqa: BLE001 -- gone, or a record that names no variables
        return ()
    return (SEVERAL_VARIABLES_TEXT.format(variables_words(names)),) if len(names) > 1 else ()


def _model_now(kept, *, once: str) -> tuple[str, ...]:
    """That the model of ``kept``, a kept training or a finished one's record with its folder ``path``, is no longer in
    PRISM, or is another one now than it was trained with, by the copy its record keeps (``copies.another_model``), as its
    sentence, ``once`` saying what gives it back. The units count where they were read from a file, against the model's
    units file as it says now: units typed for the run are held to the run."""
    from core import registry
    from core.artifacts import copies
    model = (getattr(kept, "config", None) or {}).get("model")
    if not isinstance(model, str) or not model:
        return ()
    if registry.get(model) is None:
        return (MODEL_GONE_TEXT.format(model),)
    inputs, own = getattr(kept, "inputs", None) or {}, kept.config.get("units") or ()
    if not isinstance(inputs, dict) or getattr(kept, "path", None) is None:
        return ()
    found = copies.another_model(kept.path, kept, model, _units_now(model) if isinstance(inputs.get("units"), dict) else own,
                                 made="this training")
    if found is None:
        return ()
    kind, said = found
    return ((MODEL_UNKNOWN_TEXT if kind == "untold" else MODEL_CHANGED_TEXT).format(model, said, once),)


def _units_now(model: str) -> tuple:
    """The words of the model's units file as it is now; none for one that cannot be read."""
    from core.Helpers import file_manager
    try:
        return tuple(file_manager.parse_units_file(str(config.units_file(model))))
    except (OSError, ValueError):            # a refusal is a ValueError too
        return ()


def model_changed(kept) -> tuple[str, ...]:
    """What of its model stops the Resume of the kept training ``kept`` whatever steps 1 and 2 hold, as its sentence: the
    model gone, or another one now (``_model_now``); and, since the trainer holds a resume to the very files the training
    began with, the model's file or its units file saved again since, though it means the same, by the digests its
    identity holds."""
    found = _model_now(kept, once=RESUMED_ONCE_TEXT)
    identity = getattr(kept, "identity", None) or {}
    began = identity.get("simulator")
    if found or not isinstance(began, dict):
        return found
    import hashlib
    from core import registry
    model = began.get("model")
    source = registry.source_of(model) if isinstance(model, str) else None
    if source is None:
        return ()
    try:
        units = config.units_file(model).read_bytes()
    except (OSError, ValueError):            # a refusal, of a file that stands in two formats, is a ValueError too
        units = None
    for part, data, words in (("model_file", source[1], "file"), ("units", units, "units file")):
        if isinstance(began.get(part), str) and data is not None and hashlib.sha256(data).hexdigest() != began[part]:
            return (SAVED_AGAIN_TEXT.format(words),)
    return ()


def average_model_changed(store, manifest) -> tuple[str, ...]:
    """What of its model stops the Continue of an average whose last finished training is the record ``manifest`` of
    ``store``, as its sentence: the model gone, or another one now. The trainings left are begun anew, so a file saved
    again that means the same stops none of them."""
    from types import SimpleNamespace
    try:
        folder = store.path("posterior", manifest.id)
    except Exception:                        # noqa: BLE001 -- a record not there is said by who reads it
        return ()
    return _model_now(SimpleNamespace(path=folder, config=manifest.config, inputs=manifest.inputs),
                      once=CONTINUED_ONCE_TEXT)


def records_gone(kept, present) -> tuple[str, ...]:
    """What of the records the Resume of ``kept`` loads is no longer in Records, each a sentence, as ``present``
    (``store.get``, or a reading of it) finds them: its prior; for a kept narrowing round, then the posterior it narrows
    and its observation, and that the posterior is of several variables, when it is there and is
    (``of_several_variables``). No file is read and no device is asked."""
    found = prior_gone(kept, present)
    if getattr(kept, "region", None) is not None:
        found += round_records_gone(kept, present) + of_several_variables(getattr(kept, "parents", None), present)
    return found


def cannot_be_resumed(kept, present) -> tuple[str, ...]:
    """What stops the Resume of ``kept`` whatever steps 1 and 2 hold, each a sentence: what of the records it loads is no
    longer in Records (``records_gone``), then what became of its model (``model_changed``). The one rule its press
    refuses by and the reading of what is offered says before any press; no device is asked."""
    return records_gone(kept, present) + model_changed(kept)


# ── a training on sets of recordings ──
def _sets_of(entries) -> tuple:
    """The statistic sets a record names, each ``[name, version, numbers]`` or ``{"name", "numbers"}``, as the trainer
    takes them: each a set's name and its numbers in their order."""
    found = []
    for entry in entries or ():
        if isinstance(entry, dict):
            name, numbers = entry.get("name"), entry.get("numbers")
        elif isinstance(entry, (list, tuple)) and len(entry) == 3:
            name, _version, numbers = entry
        else:
            continue
        if isinstance(name, str) and name:
            found.append((name, tuple(numbers) if isinstance(numbers, list) and numbers else None))
    return tuple(found)


def _knobs_of(config: dict) -> dict:
    """The sizes a record's configuration holds of its training: the time, the rows of a pass and of the validation, the
    most passes; each left out where the record holds none."""
    return {key: config[key] for key in ("wall_s", "pass_rows", "validation_rows", "max_passes")
            if config.get(key) is not None}


def set_resume_call(kept) -> dict:
    """The keywords the window's Resume of the kept set training ``kept`` hands the averaged training beside its three
    arguments: the count of trainings its place in an average holds (1 for one of its own), the kept training, the
    statistic sets and the learned part its identity holds, and the sizes its record holds, which the trainer compares
    with its record; its seed and its frames are its record's own, read by the trainer."""
    config = getattr(kept, "config", None) or {}
    identity = getattr(kept, "identity", None) or {}
    block = config.get("averaging") if isinstance(config.get("averaging"), dict) else {}
    trainings = block.get("trainings") if type(block.get("trainings")) is int else 1
    call = {"trainings": trainings, "resume_fit": getattr(kept, "id")}
    sets = _sets_of(identity.get("sets"))
    if sets:
        call["sets"] = sets
    learned = config.get("learned", (identity.get("settings") or {}).get("learned"))
    if isinstance(learned, bool):
        call["learned"] = learned
    call.update(_knobs_of(config))
    return call


def set_round_resume_call(kept) -> dict:
    """The keywords the window's Resume of the kept set narrowing round ``kept`` hands the round beside its four
    arguments: the kept training named; the level and the directions of the region its rows were drawn in, which the
    round refuses beside another; the seed its run's page would hand (``retry.round_resume_seed``): none for a training
    of an average, its own seed, which its identity holds, for a round of one training; and the sizes its record
    holds."""
    config = getattr(kept, "config", None) or {}
    region = getattr(kept, "region", None)
    region = region if isinstance(region, dict) else {}
    settings_ = (getattr(kept, "identity", None) or {}).get("settings")
    call = {"resume_fit": getattr(kept, "id"), "hpd_level": region.get("level"),
            "n_directions": region.get("n_directions"),
            "seed": round_resume_seed(settings_.get("seed") if isinstance(settings_, dict) else None,
                                      of_an_average=bool(config.get("averaging")))}
    call.update(_knobs_of(config))
    return call


def set_round_problems(kept, *, draft, prior, store) -> tuple[str, ...]:
    """What stops the Resume of the kept set narrowing round ``kept`` before anything is read, each a sentence: step 1
    holding no model or another model; its prior gone from Records, none in use, or another in use; the posterior
    it narrows and the observation it trains around gone from Records (``round_records_gone``); and its model gone, or
    changed since (``model_changed``). The round trains for its parent's experiment, whatever step 1 holds."""
    model = (getattr(kept, "config", None) or {}).get("model")
    found = []
    held_model = getattr(draft, "model", None)
    if held_model is None:
        found.append(NO_MODEL_HELD_TEXT.format(model))
    elif not same_model(held_model, model):
        found.append(OTHER_MODEL_TEXT.format(model, held_model))
    prior_id = (getattr(kept, "parents", None) or {}).get("prior")
    if not _in_records(store.get, "prior", prior_id):
        found.append(PRIOR_GONE_TEXT)
    elif prior is None:
        found.append(NO_PRIOR_HELD_TEXT)
    elif getattr(prior, "id", None) != prior_id:
        found.append(OTHER_PRIOR_TEXT)
    return tuple(found) + round_records_gone(kept, store.get) + model_changed(kept)


def _trained_knobs(manifest) -> dict:
    """The sizes the finished training ``manifest`` was trained with, where its training block holds them (its time in
    its recipe), which a continuation after it is held to; its configuration's where the block holds none."""
    config = getattr(manifest, "config", None) or {}
    training = (getattr(manifest, "body", None) or {}).get("training")
    training = training if isinstance(training, dict) else {}
    recipe = training.get("recipe") if isinstance(training.get("recipe"), dict) else {}
    held = {"wall_s": recipe.get("wall_s"), **{key: training.get(key)
                                                for key in ("pass_rows", "validation_rows", "max_passes")}}
    return {**_knobs_of(config), **{key: value for key, value in held.items() if value is not None}}


def set_continue_call(manifest, route: str = "training") -> dict:
    """The keywords the window's Continue of an average begun and not finished hands its route beside its arguments:
    the finished training it continues after (``manifest``, its record) and the sizes it was trained with, which a
    continuation is held to; for an averaged training (``route`` "training") the count of trainings its place holds and
    the statistic sets and the learned part its conditioning holds; for a narrowing round of an average ("round") the
    level and the directions its record holds, its sets and its count being its parent's."""
    config = getattr(manifest, "config", None) or {}
    body = getattr(manifest, "body", None) or {}
    conditioning = body.get("conditioning") if isinstance(body.get("conditioning"), dict) else {}
    block = config.get("averaging") if isinstance(config.get("averaging"), dict) else {}
    call = {"continue_after": getattr(manifest, "id"), **_trained_knobs(manifest)}
    if route == "round":
        for key in ("hpd_level", "n_directions"):
            if config.get(key) is not None:
                call[key] = config[key]
        return call
    if type(block.get("trainings")) is int:
        call["trainings"] = block["trainings"]
    sets = _sets_of(conditioning.get("sets"))
    if sets:
        call["sets"] = sets
    if isinstance(conditioning.get("learned"), bool):
        call["learned"] = conditioning["learned"]
    return call


def _held_problems(model, prior_id, *, draft, prior, store) -> list:
    """What steps 1 and 2 hold that a training of ``model`` from the prior ``prior_id`` cannot be resumed or continued
    in: no experiment, another model, an experiment file gone, the prior gone from Records, or another prior in use."""
    found = []
    experiment = getattr(draft, "experiment", "") or ""
    held_model = getattr(draft, "model", None)
    if not experiment:
        found.append(NO_EXPERIMENT_HELD_TEXT.format(model))
    elif not same_model(held_model, model):
        found.append(OTHER_MODEL_TEXT.format(model, held_model))
    elif not (config.experiments_folder(held_model) / f"{experiment}.json").is_file():
        found.append(EXPERIMENT_GONE_TEXT.format(f"{experiment}.json"))
    if not _in_records(store.get, "prior", prior_id):
        found.append(PRIOR_GONE_TEXT)
    elif prior is None:
        found.append(NO_PRIOR_HELD_TEXT)
    elif getattr(prior, "id", None) != prior_id:
        found.append(OTHER_PRIOR_TEXT)
    return found


def _experiment_of_finished(store, ids) -> "str | None":
    """The experiment the first of the finished trainings ``ids`` was trained for, by its name; None for none."""
    for ref in ids or ():
        try:
            held = store.get("posterior", ref)
        except Exception:                    # noqa: BLE001 -- a training gone is the trainer's to refuse
            continue
        name = ((held.body.get("conditioning") or {}).get("experiment") or {}).get("name")
        if isinstance(name, str) and name:
            return name
    return None


def set_resume_problems(kept, *, draft, prior, store) -> tuple[str, ...]:
    """What stops the Resume of the kept set training ``kept`` before anything starts, each a sentence: step 1 holding
    no experiment, another model or an experiment whose file is gone, or, for a training of an average, another
    experiment than its finished trainings were trained for; its prior gone from Records, none in use, or another in
    use; and its model gone, or changed since (``model_changed``). A library or the training code changed is the kept
    training's own ``why_not``."""
    config = getattr(kept, "config", None) or {}
    found = _held_problems(config.get("model"), (getattr(kept, "parents", None) or {}).get("prior"), draft=draft,
                           prior=prior, store=store)
    block = config.get("averaging") if isinstance(config.get("averaging"), dict) else {}
    named = _experiment_of_finished(store, block.get("finished"))
    experiment = getattr(draft, "experiment", "") or ""
    if named is not None and experiment and named != experiment:
        found.append(OTHER_EXPERIMENT_TEXT.format(named, experiment))
    return tuple(found) + model_changed(kept)


def continue_problems(manifest, *, draft, prior, store) -> tuple[str, ...]:
    """What stops the Continue of an average begun and not finished before anything starts, each a sentence, as
    ``set_resume_problems`` says them: its model, its experiment (the one its finished training was trained for) and
    its prior against what steps 1 and 2 hold; and its model gone, or another one now (``average_model_changed``)."""
    config = getattr(manifest, "config", None) or {}
    conditioning = (getattr(manifest, "body", None) or {}).get("conditioning") or {}
    found = _held_problems(config.get("model"), (getattr(manifest, "parents", None) or {}).get("prior"), draft=draft,
                           prior=prior, store=store)
    named = (conditioning.get("experiment") or {}).get("name")
    experiment = getattr(draft, "experiment", "") or ""
    if isinstance(named, str) and named and experiment and named != experiment:
        found.append(OTHER_EXPERIMENT_TEXT.format(named, experiment))
    return tuple(found) + average_model_changed(store, manifest)


def round_records(store, cfg, posterior_ref: str, observation_ref: str, *, field: str) -> tuple:
    """The posterior a round narrows and the observation it trains around, as its run is handed them: each by its id,
    its record's manifest read now, for the words that name it, and read whole on the run's own thread as the run
    begins (``ReadInTheRun``), as the set path reads it, a failure to read it refused under ``field``, the kept round or
    the training continued after, so that its row says it. Raises what the store raises for a record not there."""
    from functools import partial
    from core.SBI import set_inference, set_records
    from ...worker import ReadInTheRun
    parent = ReadInTheRun("posterior", posterior_ref, partial(set_records.load_set_posterior, store, cfg, posterior_ref),
                          manifest=store.get("posterior", posterior_ref), field=field)
    observation = ReadInTheRun("observation", observation_ref,
                               partial(set_inference.load_set_observation, store, cfg, observation_ref),
                               manifest=store.get("observation", observation_ref), field=field)
    return parent, observation


def continue_an_average(page, ident: str, *, cfg, prior, round_with=None, otherwise=None) -> bool:
    """"Continue" on an average begun and not finished, the same press on the Training step's list and on the Narrowing
    round step's (``page``, which says on its rows): the record of its last finished training, ``ident``, read again;
    the route its record names, each continued on its own step's page alone, so that its run stands there, else where
    it is continued said on its row; what stops it (step 1's model or experiment, step 2's prior, or, for a round, the
    several variables of the posterior it narrows) said on its row; then the route continued after it. A narrowing
    round of an average is the round, handed the posterior it narrows and the observation its record names, each read
    in the run (``round_records``), with no seed, on the card: ``round_with(parent, observation, call)``, the Narrowing
    round step's own dispatch of the round, ``call`` holding the rest of the round's arguments; an averaged training is
    ``otherwise(manifest)``, which only the Training step gives. The page's ``_last_resumed`` is the record's id before
    anything is dispatched, so a refusal of the call, or of the reading of either record in the run, is said on its
    row; a record no longer there is said there at the press. True when its run was started."""
    from core.artifacts import default_store
    from core.SBI import set_average
    from ...run.controller import controller
    if controller().is_live():
        return False
    store = default_store()
    try:
        manifest = store.get("posterior", ident)
    except Exception as error:           # noqa: BLE001 -- gone or torn since the list was read
        page.say_on_row(ident, str(getattr(error, "message", None) or error))
        return False
    rounds = set_average.continued_as(manifest) == "round"
    if (round_with if rounds else otherwise) is None:
        page.say_on_row(ident, CONTINUED_ON_TEXT.format(place_words("narrowing" if rounds else "training")))
        return False
    problems = continue_problems(manifest, draft=page._draft(), prior=prior, store=store)
    if rounds:
        problems += of_several_variables(manifest.parents, store.get)
    if problems:
        page.say_on_row(ident, " ".join(problems))
        return False
    page._last_resumed = ident
    if not rounds:
        return otherwise(manifest)
    try:
        parents = manifest.parents or {}
        parent, observation = round_records(store, cfg, parents["parent_posterior"], parents["observation"],
                                            field="continue_after")
    except Exception as error:           # noqa: BLE001 -- a record not there is said on the row
        page.say_on_row(ident, str(getattr(error, "message", None) or error))
        return False
    return round_with(parent, observation, {"seed": None, "device": "cuda", "if_name_taken": "unnamed",
                                            **set_continue_call(manifest, "round")})
