"""What the session holds that can no longer be gone on from, because its model is not what it was: read here once, and said
by the rail, by Home and by every step before a press.

A model of one's own can be deleted, saved again, or imported under the same name while step 1 holds it, and while a prior
or a posterior made with it is in use. A run would refuse such a record (``core.artifacts.copies.refuse_in_use``); what is
read here says it before the press, by the same comparison. Three things are told, each under the step that holds it:

``model``     the model applied is no longer in PRISM, or the units of its file have changed since the step was applied;
``prior``     the prior in use was made with the model as it was, and it is another one now;
``training``  the same of the posterior in use, or of a training it averages.

Reading a session changes nothing, and never raises on what a field holds.
"""
from dataclasses import dataclass

from . import keys, record_words
from .step_facts import Fact

#: What the steps after say in the place of what they need: the step whose choice has to be made again.
NEEDS_A_MODEL, NEEDS_THE_STEP = "Needs a model", "Needs step 1 applied again"
NEEDS_A_PRIOR, NEEDS_A_POSTERIOR = "Needs a prior", "Needs a posterior"
GONE_WORDS, GONE_BLOCKS = "Not in PRISM", "its model is no longer in PRISM"
#: What every step says of it, what is in use standing meanwhile and gone on from once it is there again.
GONE_TEXT = ("The model {} is no longer in PRISM. Import it again, under Your own models, to go on from what is in use, or "
             "apply another in step 1, Model and options.")
#: The same where PRISM holds no other model: of the steps after the first, and where the two ways to give it one stand on
#: the page itself, which are the first step and Home.
LAST_GONE_TEXT = ("The model {} is no longer in PRISM, which holds no other. Import it again to go on from what is in use, or "
                  "type one, in step 1, Model and options.")
GONE_HERE_TEXT = "The model {} is no longer in PRISM. Import it again to go on from what is in use."
#: Every step after the first while PRISM holds no model at all.
NO_MODEL_TEXT = "Needs a model: PRISM holds none. Type or import one in step 1, Model and options."
NO_MODEL_BLOCKS = "needs a model"
UNITS_WORDS, UNITS_BLOCKS = "Units changed", "the units of its model have changed"
UNITS_TEXT = ("The units of the model {} have changed since step 1 was applied: {}. What is in use was made in the units as "
              "they were. Apply step 1, Model and options, again to take them as they are now.")
UNITS_HEADING = "Next: apply the model and options again"
OTHER_WORDS = "Model changed"
OTHER_BLOCKS = "the {} in use was made with another model"
OTHER_TEXT = ("The {} in use, {}, was made with the model {} as it was then, and that model is another one now: {}. Make or "
              "load another, or change the model back to what it was.")
UNTOLD_TEXT = ("The {} in use, {}, was made with another file of the model {} than there is now, and what it held is not known: "
               "the record's copy of it {}. Make or load another, or put the file it was made with back.")
OTHER_UNITS_WORDS, OTHER_UNITS_BLOCKS = "In other units", "the {} in use was made in other units"
OTHER_UNITS_TEXT = ("The {} in use, {}, was made in other units than those in use: {}. Make or load another, or apply step 1, "
                    "Model and options, with the units it was made in.")


@dataclass(frozen=True)
class Outdated:
    """Why what a step holds can no longer be gone on from: in the few ``words`` of the rail, in the ``sentence`` of "Before
    you start" and of Home, and in what ``blocks`` a start, beside the main button; what the steps after it ``needs`` in its
    place; the ``heading`` of Home's next step where the step's own does not say it; and what the step itself says ``here``
    where that is not the sentence."""
    words: str
    sentence: str
    blocks: str
    needs: str
    heading: str = ""
    here: str = ""


def no_model() -> bool:
    """Whether PRISM holds no model at all."""
    from core import registry
    return not registry.user_model_names()


def none_to_infer() -> bool:
    """Whether no model PRISM holds can be used by a step: it holds none, or none has a parameter to infer."""
    from core import registry
    from core.SBI import set_models
    return not any(set_models.is_typed(name) for name in registry.user_model_names())


def gone_here(session) -> str:
    """That the model ``session`` holds is no longer in PRISM, as a page says it on which the ways to give PRISM a model
    stand; "" for one that is, and with none applied."""
    from core import registry
    model = getattr(getattr(session, "draft", None), "model", None)
    return GONE_HERE_TEXT.format(model) if isinstance(model, str) and model and registry.get(model) is None else ""


def units_now(model: str) -> tuple:
    """The words of the model's units file as it stands; none for one that cannot be read."""
    from core import config
    from core.Helpers import file_manager
    try:
        return tuple(file_manager.parse_units_file(str(config.units_file(model))))
    except (OSError, ValueError):            # a refusal is a ValueError too
        return ()


def read(session) -> dict:
    """What of ``session`` can no longer be gone on from, each an ``Outdated`` by the key of the step that holds it; none
    with no model applied. The models are asked of the registry, and the units file and the records' copies are read."""
    from core import registry
    model = getattr(getattr(session, "draft", None), "model", None)
    if not isinstance(model, str) or not model:
        return {}
    if registry.get(model) is None:
        return {"model": Outdated(GONE_WORDS, (LAST_GONE_TEXT if no_model() else GONE_TEXT).format(model), GONE_BLOCKS,
                                  NEEDS_A_MODEL, here=gone_here(session) if no_model() else "")}
    found, cfg = {}, getattr(session, "cfg", None)
    units = _other_units(session.draft, cfg, model)
    if units:
        found["model"] = Outdated(UNITS_WORDS, UNITS_TEXT.format(model, units), UNITS_BLOCKS, NEEDS_THE_STEP, UNITS_HEADING)
    for step, slot, what, needs in (("prior", "inf_prior", "prior", NEEDS_A_PRIOR),
                                    ("training", "posterior", "posterior", NEEDS_A_POSTERIOR)):
        told = _made_otherwise(getattr(session, slot, None), cfg, model, what, needs)
        if told is not None:
            found[step] = told
    return found


def facts_for(step: str, told: dict, *, applied: bool, none_held: bool) -> tuple:
    """What ``told``, as ``read`` gives it, and PRISM's holding no model (``none_held``) say in "Before you start" of the step
    ``step``, with whether they are all it says there. A step after the one that holds what can no longer be gone on from
    cannot start; that one says why and can, since what it makes or loads takes its place: so does the first step of a
    model gone or of its units, another being applied there, or the same again. With no model to go on with,
    nothing else of a step after it is worth saying: none is ``applied``, or the one applied is gone and PRISM holds no
    other."""
    first = told.get("model")
    if step == "model":
        return () if first is None else (Fact("warn", first.here or first.sentence),), False
    if none_held and (first is not None or not applied):
        return (Fact("lock", NO_MODEL_TEXT, NO_MODEL_BLOCKS) if first is None else
                Fact("lock", first.sentence, first.blocks),), True
    if first is not None:
        return (Fact("lock", first.sentence, first.blocks),), False
    said = []
    for held in ("training", "prior"):       # the posterior first: what stops the steps after it is said once
        if held in told and keys.step_number(held) <= keys.step_number(step):
            own = held == step
            said.append(Fact("warn" if own else "lock", told[held].sentence, "" if own else told[held].blocks))
            if not own:
                break
    return tuple(said), False


def _other_units(draft, cfg, model: str) -> str:
    """How the units of the model's file differ from those the configuration in use was made in; "" where they do not, where
    step 1 took other units than the file's, and with no configuration, which takes the file as it stands when it is made."""
    from core import registry
    from core.Helpers import model_store
    held, spec = tuple(getattr(cfg, "units_dict", None) or ()), registry.get(model)
    if not held or getattr(draft, "units_override", None) is not None or getattr(spec, "source", None) is None:
        return ""
    now = units_now(model)
    if not now or now == held:
        return ""
    try:
        return model_store.differs((spec.source, now), (spec.source, held))
    except ValueError:
        return ""


def _made_otherwise(record, cfg, model: str, what: str, needs: str) -> "Outdated | None":
    """That ``record``, the ``what`` in use, or a training it averages, was made with the model as it was and not as it is;
    None where the two mean the same to a simulation, and for a record that does not tell."""
    from core.artifacts import copies
    units = getattr(cfg, "units_dict", None)
    if not units:
        return None
    for one in copies.records_among(record):
        if one.manifest.config.get("model") != model:
            continue                         # another model's: the step that reads it refuses it in its own words
        told = copies.another_model(one.path, one.manifest, model, units, made=f"this {what}")
        if told is None:
            continue
        kind, said = told
        named = (what, record_words.label_of(record))
        if kind == "units":
            return Outdated(OTHER_UNITS_WORDS, OTHER_UNITS_TEXT.format(*named, said), OTHER_UNITS_BLOCKS.format(what), needs)
        return Outdated(OTHER_WORDS, (UNTOLD_TEXT if kind == "untold" else OTHER_TEXT).format(*named, model, said),
                        OTHER_BLOCKS.format(what), needs)
    return None
