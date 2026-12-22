"""A model brought in from a folder: what of the folder PRISM can use, and its copy into the folder of every model's.

    found = read_folder(folder)         reads alone: what would come in, and what would not, each with why
    place = import_folder(found)        copies what comes in, whole or not at all

THE FOLDER. A model's folder holds its model file (NAME.json), its units file, and the folders bounds, cells, plans and
experiments, with bench inside the last. Those files come in, and no others. The model file says which model it is: the
folder may have any name, as a copy of one has.

REFUSED WHOLE, under the model, when nothing could be done with what came in: no model file or two of them, units that
do not read, no bounds file a run could use, a model of that name there already, or a folder of that name that holds a
file or a link. Every other file is judged by itself, by what would read it later (a bounds file by
``model_store.bounds_trouble``, a plan and an experiment by their own readers), and one that will not do is left out and
named, with why.

NOTHING IS CHANGED. A file comes in with the bytes it has, a model file of an earlier version among them: a training kept
partway is held to the digest of the model file it was made from.

NOTHING IS HALF DONE. The copy is made in a folder beside the model's place, each file held to the sha256 of the file
as it was read and judged, and renamed into place once it is whole; whatever fails, that folder goes, or is named when
it cannot be taken away.
"""
import hashlib
import json
import os
import shutil
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from core import config, experiments, plans
from core.Helpers import file_manager, input_files, model_store
from core.refusals import Refusal

#: The kinds of file a model's folder holds beside its model file and its units file, in the order they are counted, with
#: the words for one of each.
_COUNTED = (("bounds", "bounds file"), ("cells", "cell file"), ("plans", "plan"), ("experiments", "experiment"),
            ("bench", "bench experiment"), ("", "other file"))
#: The endings of a bounds, a cell and a units file.
_INPUT_ENDINGS = (".json", ".txt")
#: How many times a step Windows may refuse for a moment is tried, a virus scanner holding what was just written, and the
#: seconds waited after the first refusal, twice them after the second.
_TRIES, _WAIT_S = 3, 0.1

_NO_PLACE = "PRISM keeps no such file in a model's folder."
_NO_FOLDER = "PRISM keeps no such folder in a model's folder, so nothing in it came in."
_A_LINK = "It is a link to a folder elsewhere, so nothing in it came in."
_CAPITALS = "Its ending is in capitals, and PRISM lists an experiment only when it ends in .json, in small letters."
_NOT_TEXT = "It is not UTF-8 text."
#: The folders inside a model's, by the names one of them picked in its place is known by.
_INSIDE = ("bounds", "cells", "plans", "experiments", experiments.BENCH_FOLDER)


@dataclass(frozen=True)
class ModelFolder:
    """A folder an import can take: the ``name`` of its model, in capitals; the ``folder``; the ``files`` that come in,
    each by its path in the folder, the model file first; what is ``left_out``, each a file, or a folder left out
    whole, by its path in the folder, and a sentence saying why; and the ``digests``, the sha256 of each of ``files``, in
    their order, taken before the file was judged, so that a copy that fits it is a copy of what was judged."""
    name: str
    folder: Path
    files: tuple[Path, ...]
    left_out: tuple[tuple[str, str], ...]
    digests: tuple[str, ...]


# ── reading a folder ─────────────────────────────────────────────────────────────────────────────────────────────────
def read_folder(folder) -> ModelFolder:
    """What an import of ``folder`` would bring in; a ``Refusal`` under the model when it could bring in none. It writes
    nothing."""
    folder = Path(folder)
    if not folder.is_dir():
        raise _refused(f"There is no folder '{folder}'.")
    models, no_models = _model_files(folder)
    if not models:
        raise _refused(_no_model_file(folder, no_models))
    if len(models) > 1:
        raise _refused(f"'{folder.name}' holds more than one model file, "
                       f"{listed(path.name for path, *_read in models)}, and a model's folder holds one. Give "
                       f"each model a folder of its own, then import each.")
    (model_file, model_digest, doc, compiled), = models
    name = _new_name(doc["name"])
    _refuse_a_place_taken(name)
    units_file, units_digest, units = _units(folder)

    def of_the_model(path) -> str:
        """Why the experiment ``path`` cannot be of this model, "" when it can."""
        try:
            experiment = experiments.read_experiment(path, model=name)
        except experiments.ExperimentRefusal:
            return _no_experiment(path, name)
        return experiment_trouble(experiment, name, compiled)

    judged: dict[str, Callable] = {
        "bounds": lambda path: model_store.bounds_trouble(doc, path, units),
        "cells": lambda path: cell_trouble(path, name, compiled),
        "plans": lambda path: plans.read_plan(path) and "",
        "experiments": of_the_model, "bench": of_the_model}
    files, digests, left_out = [], [], []
    for relative, path in _entries(folder):
        kind, digest = _kind(relative, name), ""
        if path in (model_file, units_file):
            continue
        if path.is_dir():
            why = _A_LINK if model_store.is_link(path) else _NO_FOLDER
        elif kind in judged:
            digest, why = _judged(judged[kind], path)
        elif _is_an_experiment_in_capitals(relative):
            why = _CAPITALS
        else:
            why = no_models.get(path.name, _NO_PLACE) if len(relative.parts) == 1 else _NO_PLACE
        if why:
            left_out.append((relative.as_posix(), why))
        else:
            files.append(relative)
            digests.append(digest)
    if not any(_kind(relative, name) == "bounds" for relative in files):
        raise _refused(_no_bounds(folder, name, left_out))
    return ModelFolder(name, folder, tuple(path.relative_to(folder) for path in (model_file, units_file)) + tuple(files),
                       tuple(left_out), (model_digest, units_digest, *digests))


def _refused(message: str) -> Refusal:
    return Refusal(message, field="model")


def _model_files(folder: Path) -> tuple[list, dict]:
    """The files at the top of ``folder`` that read as a model's, each as (path, its sha256, its document, the model
    compiled), and why each other JSON file there does not, by its name. A units file is no model file and is not judged
    as one, but for the one case where it reads as one: a model of the name that would make its file the units file,
    which is refused by that name."""
    found, others = [], {}
    for path in _listing(folder):
        if path.suffix.lower() != ".json" or not path.is_file():
            continue
        try:
            digest, doc = _digest(path), model_store.load_user_model(path)
            found.append((path, digest, doc, model_store.compile_model(doc)))
        except OSError as error:
            others[path.name] = _unread(error)
        except Exception as error:                              # noqa: BLE001 -- a file of any shape at all
            others[path.name] = _sentence(f"It does not read as a model: {error}")
    return found, others


def _no_model_file(folder: Path, others: dict) -> str:
    """Why ``folder``, which holds no model file, is not the one to pick, and which is, when there is one: a model's
    folder inside it, or the model's folder it stands in, as its bounds and its cells do."""
    others = {name: why for name, why in others.items() if Path(name).stem.lower() != "units"}
    inside = [f"'{path.name}' holds {doc['name']}" for path in _listing(folder) if path.is_dir()
              for _file, _digest_of_it, doc, _compiled in _model_files_quietly(path)]
    if config.MODELS_PATH.is_dir() and folder.samefile(config.MODELS_PATH):
        said = "This is the folder PRISM keeps all your models in, and no model file, NAME.json, stands in it."
    else:
        said = f"'{folder.name or folder}' holds no model file, NAME.json, at its top."
    if inside:
        return f"{said} Pick one model's own folder: inside this one, {listed(inside)}."
    full = Path(os.path.abspath(folder))
    within = full.name.lower() in _INSIDE                    # what such a folder holds is no model file, and goes unsaid
    for above in full.parents[:2] if within else ():
        for _file, _digest_of_it, doc, _compiled in _model_files_quietly(above):
            return (f"{said} It is one of the folders inside a model's own. Pick that one, '{above.name}', which holds "
                    f"{doc['name']}.")
    if others and not within:
        return " ".join([said, *(f"{name}: {why}" for name, why in others.items())])
    return f"{said} Pick the folder the model file stands in, beside its units file and its bounds folder."


def _model_files_quietly(folder: Path) -> list:
    """The model files at the top of ``folder``; none for a folder that cannot be listed."""
    try:
        return _model_files(folder)[0]
    except Refusal:
        return []


def _new_name(name: str) -> str:
    """The name of a model that comes in, refused as any new model's is, but for what to do about it: an import asks for
    no name, so there is none to choose here. Where the name is held by a model whose own file does not load, it is that
    one that has to go."""
    try:
        return model_store.new_model_name(name)
    except Refusal as refused:
        if _stands_and_does_not_load(name):
            raise _refused(f"A model named {name} is there already, and its file does not load. To bring this one in, "
                           f"first move the folder of that one out of the folder of your models: "
                           f"{config.model_folder(name)}") from None
        raise _refused(f"{refused.message.removesuffix(' Choose another name.')} An import keeps the name its model "
                       f"file gives: to bring it in under another, change the name in that file and in each of its "
                       f"experiments, and the file's own name with it.") from None


def _stands_and_does_not_load(name: str) -> bool:
    """Whether a model file of the name ``name`` stands among the models, one that does not read as a model."""
    for path in model_store.list_user_models():
        if path.stem.upper() == name.upper():
            try:
                model_store.compile_model(model_store.load_user_model(path))
            except Exception:                                   # noqa: BLE001 -- a file of any shape at all
                return True
    return False


def _refuse_a_place_taken(name: str) -> None:
    """Refuse when the folder of the model ``name`` is there and holds a file or a link, or is no folder of PRISM's own.
    One that holds only folders is what a model that went left, and takes no name."""
    place = config.model_folder(name)
    if model_store.is_link(place) or (place.exists() and (not place.is_dir() or any(
            files or links for _at, files, links in model_store.walk_folder(place)))):
        raise _refused(f"Something named '{place.name}' stands already where the model's folder would, and holds no "
                       f"model file: {place}. Move or rename it first, so that nothing in it is lost.")


def _units(folder: Path) -> tuple[Path, str, tuple]:
    """The units file of ``folder``, its sha256 and its units, refused when there is none, or both formats of it, or when
    its units are not ones a run could take."""
    from core import cli                         # it imports the configuration's builder, which reads the models
    path = None
    try:
        path = input_files.named(folder, "units", "units")
        if path is None:
            raise _refused(f"'{folder.name}' holds no units file: units.json or units.txt says what the numbers of a "
                           f"model's files are in.")
        path = next((entry for entry in _listing(folder) if entry.name.lower() == path.name), path)
        digest, words = _digest(path), file_manager.parse_units_file(path)
        cli.units_to_factors(words)
        return path, digest, words
    except OSError as error:
        raise _refused(_unread(error, path.name if path else "The folder's units file")) from None
    except Exception as error:                                  # noqa: BLE001 -- pint alone raises several kinds
        if path is None:
            raise _refused(str(error)) from None
        raise _refused(_sentence(f"The units in {path.name} cannot be used: {error}")) from None


def _no_bounds(folder: Path, name: str, left_out: list) -> str:
    """Why no bounds file of ``folder`` will do, each with its reason on a line of its own, a folder of bounds that is a
    link among them."""
    whys = [f"{file}: {why}" for file, why in left_out if _kind(Path(file), name) == "bounds"
            or (why == _A_LINK and Path(file).parts[0].lower() == "bounds")]
    if not whys:
        return (f"'{folder.name}' holds no bounds file. {name} cannot be trained without one: a file in the folder "
                f"bounds that gives each of its parameters two limits.")
    return "\n".join([f"No bounds file of '{folder.name}' can be used with {name}.", *whys])


# ── judging one file ─────────────────────────────────────────────────────────────────────────────────────────────────
def _judged(judge: Callable, path: Path) -> tuple[str, str]:
    """The sha256 of the file ``path``, taken first, and what ``judge`` says is wrong with it, in one sentence or two on
    one line; "" for nothing. Whatever is raised is what is wrong: a file of any shape at all may stand there."""
    digest = ""
    try:
        digest = _digest(path)
        return digest, _sentence(judge(path))
    except OSError as error:
        return digest, _unread(error)
    except plans.PlanRefusal as refused:
        first, *more = refused.problems
        return digest, _sentence(first.message) + (
            f" That is the first of its {len(more) + 1} problems." if more else "")
    except UnicodeDecodeError:
        return digest, _NOT_TEXT
    except Exception as error:                                  # noqa: BLE001 -- said, not raised
        return digest, _sentence(str(error) or type(error).__name__)


def _unread(error: OSError, what: str = "It") -> str:
    """That the system would not let ``what`` be read, in the system's own words for why, and without its number."""
    return f"{what} could not be read ({error.strerror or type(error).__name__}). Another program may hold it open."


def cell_trouble(path: Path, name: str, compiled) -> str:
    """Why the cell file ``path`` cannot be used with the model ``name``; "" when it can: it gives a value for every
    parameter of the equations. What else it gives is read by no equation, a scale it lacks is one the bounds file chosen
    with it may not range, and the starts it gives, or does not, are read by no simulation."""
    values = file_manager.parse_values_file(path)[1]
    missing = [parameter for parameter in compiled.param_names if parameter not in values]
    if missing:
        return f"It gives no value for {listed(missing)}, which the equations of {name} name."
    return ""


def _no_experiment(path: Path, name: str) -> str:
    """Why the file ``path``, which the reader of experiments refused as one of the model ``name``, is none, in words of
    the import's own: the reader's name the parts of the file, for the person who is correcting one."""
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError:
        return _NOT_TEXT
    except (ValueError, RecursionError):
        return "It is not JSON, the text an experiment is kept in."
    model = document.get("model") if isinstance(document, dict) else None
    if isinstance(model, str) and model.strip() and model.upper() != name.upper():
        return f"It is an experiment of {model.upper()}, not of {name}."
    return "It does not read as an experiment: something in it is missing, misspelt or not allowed."


def experiment_trouble(experiment, name: str, compiled) -> str:
    """Why ``experiment``, one of the model ``name``, records or drives what the model has not; "" when it does not."""
    from core.Models.user_model import ModelParseError, compile_channel
    for channel in experiment.channels:
        try:
            compile_channel(compiled, channel.name, channel.expr)
        except ModelParseError:
            return _cannot_record(channel.expr, name, compiled)
    driven = [component.entry_point for condition in experiment.conditions for component in condition.components]
    unknown = [drive for drive in dict.fromkeys((*driven, *experiment.family.entry_points))
               if drive not in compiled.entry_names]
    if not unknown:
        return ""
    return f"It drives {listed(unknown)}, and {name} has " + (
        f"the drives {listed(compiled.entry_names)} alone." if len(compiled.entry_names) > 1 else
        f"one drive, {compiled.entry_names[0]}." if compiled.entry_names else "no drives.")


def _cannot_record(what: str, name: str, compiled) -> str:
    """Why nothing of the model ``name`` can be recorded as ``what``, an expression its reader refused: the names in it that
    are no quantity a recording is made of, or that it does not read. The reader's own words are those of the file."""
    from core.Models.user_model import RESERVED_NAMES, identifiers
    has = {*compiled.var_names, *compiled.param_names, *compiled.intermediate_names, *RESERVED_NAMES}
    missing = listed(dict.fromkeys(one for one in identifiers(what) if one not in has))
    if not missing:
        return f"It records {what.strip() or 'nothing'}, which cannot be read."
    return (f"It records {missing}, which {name} does not have." if missing == what.strip() else
            f"It records {what.strip()}, and {name} has no {missing}.")


# ── what stands in a model's folder ──────────────────────────────────────────────────────────────────────────────────
def _kind(relative: Path, name: str) -> str:
    """The kind of the file at ``relative`` in the folder of the model ``name``, by its place and its ending: "model",
    "units", or one of ``_COUNTED``, "" for one PRISM keeps no such file as. Each is what the window lists: bounds and
    cells at any depth, plans and experiments at the top of their folders, bench experiments at the top of theirs.
    The case of a folder's name and of an ending does not matter, but for an experiment's ending, ``.json``, which its
    list reads as it is written."""
    *folders, file = relative.parts
    folders, ending = [folder.lower() for folder in folders], Path(file).suffix.lower()
    if not folders:
        if file.lower() == f"{name}.json".lower():
            return "model"
        return "units" if Path(file).stem.lower() == "units" and ending in _INPUT_ENDINGS else ""
    if folders[0] in ("bounds", "cells"):
        return folders[0] if ending in _INPUT_ENDINGS else ""
    if folders == ["plans"]:
        return "plans" if ending == ".txt" else ""
    if folders == ["experiments"]:
        return "experiments" if Path(file).suffix == ".json" else ""
    if folders == ["experiments", experiments.BENCH_FOLDER]:
        return "bench" if ending == ".json" else ""
    return ""


def _is_an_experiment_in_capitals(relative: Path) -> bool:
    """Whether the file at ``relative`` in a model's folder would be an experiment but for the capitals of its ending."""
    return (_kind(relative, "") == "" and
            _kind(relative.with_suffix(relative.suffix.lower()), "") == "experiments")


def _looked_into(folders: tuple) -> bool:
    """Whether the folder at ``folders``, its names from the model's folder down, may hold a file PRISM keeps."""
    folders = tuple(folder.lower() for folder in folders)
    return folders[0] in ("bounds", "cells") or folders in (
        ("plans",), ("experiments",), ("experiments", experiments.BENCH_FOLDER))


def _entries(folder: Path, above: tuple = ()) -> Iterator[tuple[Path, Path]]:
    """Every file of ``folder`` in a place that may hold one PRISM keeps, and every folder that is no such place, not
    looked into, each as (its path from the top, its path), by name. A link to a folder is not followed."""
    for path in _listing(folder):
        here = (*above, path.name)
        if path.is_dir() and not model_store.is_link(path) and _looked_into(here):
            yield from _entries(path, here)
        else:
            yield Path(*here), path


def _listing(folder: Path) -> list[Path]:
    """What stands at the top of ``folder``, by name without regard to case; refused when it cannot be listed."""
    try:
        return sorted(folder.iterdir(), key=lambda path: (path.name.casefold(), path.name))
    except OSError as error:
        raise _refused(f"The folder '{folder}' cannot be read: {error.strerror or error}.") from None


def contents(files: Iterable[Path], name: str) -> str:
    """``files``, each by its path in the folder of the model ``name``, counted by kind in words: "its model file, its
    units file, 3 bounds files and one plan"; "" for none."""
    counts = Counter(_kind(Path(file), name) for file in files)
    said = [words for kind, words in (("model", "its model file"), ("units", "its units file")) if counts[kind]]
    return listed(said + [counted(counts[kind], words) for kind, words in _COUNTED if counts[kind]])


def counted(count: int, words: str) -> str:
    """How many there are of what ``words`` names one of: "no drives", "one drive", "2 drives"."""
    return f"one {words}" if count == 1 else f"{count or 'no'} {words}s"


def listed(words: Iterable) -> str:
    """``words`` as a sentence lists them: "a", "a and b", "a, b and c"; "" for none."""
    *first, last = [str(word) for word in words] or [""]
    return f"{', '.join(first)} and {last}" if first else last


def _sentence(words: str) -> str:
    """``words`` on one line, closed with a full stop; "" for none."""
    words = " ".join(words.split())
    return words if not words or words.endswith((".", "!", "?")) else f"{words}."


# ── the copy ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def import_folder(found: ModelFolder) -> Path:
    """Copy what ``found`` brings in into the model's own folder, and return that folder. The name and the place are
    looked at again first, since a model may have come in between, and each copy is held to the file as it was read.
    Whatever fails, nothing of the copy is left, or the ``Refusal`` names the folder that could not be taken away; it is
    under the model and says that nothing was imported and why. No model is registered here."""
    name = _new_name(found.name)
    _refuse_a_place_taken(name)
    place, first = config.model_folder(name), not config.MODELS_PATH.is_dir()
    # A name no list of models reads, since no model file is named for it; and one of its own each time, so that what an
    # import stopped by a power cut left is in nobody's way.
    beside = config.MODELS_PATH / f".importing-{place.name}-{uuid.uuid4().hex[:8]}"
    try:
        beside.mkdir(parents=True)
        for relative, digest in zip(found.files, found.digests, strict=True):
            copy = beside / _in_place(relative, name)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found.folder / relative, copy)
            if _digest(copy) != digest:
                changed = _digest(found.folder / relative) != digest
                raise _refused(f"Nothing was imported: {relative.as_posix()} was changed after it was read. Import the "
                               f"folder again." if changed else
                               f"Nothing was imported: the copy of {relative.as_posix()} came out different from the "
                               f"file.")
        _remove_folders(place)
        _patiently(lambda: os.rename(beside, place))
    except BaseException as error:
        _patiently(lambda: shutil.rmtree(beside), raises=False)
        if first:
            _patiently(config.MODELS_PATH.rmdir, raises=False)
        if not isinstance(error, (OSError, Refusal)):
            raise
        said = str(error) if isinstance(error, Refusal) else (
            f"Nothing was imported: '{found.folder.name}' could not be copied into {place.parent} "
            f"({error.strerror or error}).")
        if beside.exists():
            said += f" What was copied by then could not be taken away again, and can be deleted by hand: {beside}"
        raise _refused(said) from error
    return place


def _in_place(relative: Path, name: str) -> Path:
    """Where the file at ``relative`` in the folder picked stands in the model's own: the model file and the units file
    under the names PRISM looks for, the folders' names in lower case, everything else as it was."""
    kind = _kind(relative, name)
    if kind == "model":
        return Path(config.model_file(name).name)
    depth = 2 if kind == "bench" else 1
    return Path(*(part.lower() for part in relative.parts[:depth]), *relative.parts[depth:])


def _digest(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _remove_folders(folder: Path) -> None:
    """Take away ``folder``, which holds folders alone, with them, the deepest first. Each goes by itself, so that a file
    or a link that came in meanwhile is never taken with them."""
    for at, _files, _links in reversed(list(model_store.walk_folder(folder))):
        os.rmdir(at)


def _patiently(step: Callable, *, raises: bool = True) -> None:
    """Do ``step``, tried again when Windows refuses it for a moment. With ``raises`` off a step that fails for good is
    let be: it only tidies, and what made it necessary is what is told."""
    for attempt in range(1, _TRIES + 1):
        try:
            step()
            return
        except OSError as error:
            if attempt == _TRIES or not isinstance(error, PermissionError):
                if raises:
                    raise
                return
        time.sleep(_WAIT_S * attempt)
