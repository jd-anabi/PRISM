"""The copies a record keeps of the files it was made from: the model's file, the bounds, the units and the cell file, and a
run's experiments, each a plain file in the record's folder that a person can open.

A record names each of its input files by its path and its digest, and a path says where a file stood, not what it said: a
file edited since, or gone with its model's folder, would leave the record naming something nobody can read. So a copy of
each is written beside the manifest, from the very bytes its values were read from (``SimConfig.input_copies``), whatever
became of the file while the run went on. The manifest names it as ``copy`` beside the path and the digest, and counts it
among the record's files (``payloads``) by that digest, so that a copy changed since is told (``changed``).

A copy has the file's own name (``names_for``). It is never what a run is lost for: one that cannot be written is said, and
named as a gap in the record, ``copy`` None (``keep``). A record made before copies were kept has no ``copy`` at all, and
reads as it always did.

The model's copy says what the record was made with (``another_model``, ``refuse_another_model``): a prior and a posterior
mean nothing for a model whose equations or units have changed since, though it has the same name and the same parameters.
What the two files mean is compared, never their bytes (``core.Helpers.model_store.differs``). Of a record whose copy could
not be written nothing says what it was made with but the digest: it is read while the model's file is that very one.

A training resumed after its experiment's file was edited, in what no training reads of it, its usual set or what it says
of itself, leaves a posterior that holds two unlike texts of it: this copy, the one the training was begun with, and
``experiment.json`` (``core.SBI.set_records``), the one it was resumed with, which is the one that is read.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import warnings
from pathlib import Path, PurePath

from core.refusals import PreflightWarning, Refusal

from . import provenance as prov

#: The inputs of a record made with no configuration.
NO_INPUTS = {"bounds": None, "cell": None, "units": None, "model": None}
#: The names in a record's folder that are the store's own, whatever its kind.
_STORES_OWN = ("manifest.json", "log.txt", "figures")


def names_for(files: dict, taken=()) -> dict:
    """The name of the copy of each of ``files``, a file's name by what it is of: its own, unless two of them share it, case
    aside, as the bounds file and the cell file of a model often do, or the record has a file of that name itself
    (``taken``, and the store's own). It then says what it is of after its name: ``default-bounds.json``, and with a
    number where a file of that name stands there too."""
    lower = [name.lower() for name in files.values()]
    used = {name.lower() for name in (*_STORES_OWN, *taken)}
    alone = {key for key, name in files.items() if name.lower() not in used and lower.count(name.lower()) == 1}
    names = {key: files[key] for key in alone}
    used |= {name.lower() for name in names.values()}
    for key, name in files.items():
        if key in alone:
            continue
        stem, ending = PurePath(name).stem, PurePath(name).suffix
        of, number = f"{stem}-{key.split('_')[0]}", 1
        while (made := f"{of}{'' if number == 1 else f'-{number}'}{ending}").lower() in used:
            number += 1
        names[key] = made
        used.add(made.lower())
    return names


def keep(folder, cfg, *, taken=(), instead: "dict | None" = None) -> "tuple[dict, dict, list]":
    """A copy of each file ``cfg`` was built from written into the record's ``folder``, ``taken`` the names of the record's
    own files there; ``instead``, files another record held (``held_by``), each in place of ``cfg``'s of its key. As a
    manifest holds them: its ``inputs``, each file with its path, its digest and the name of its ``copy``, None where there
    is none; and the copies by name with their digests, which its ``payloads`` count. Last, the copies that could not be
    written, each its file's path and why: it is the caller's to say, and never raised, since a run must not be lost for
    one."""
    if cfg is None:
        return dict(NO_INPUTS), {}, []
    inputs = prov.inputs_from_cfg(cfg, missing_ok=True)
    held = {key: data for key, (_path, data) in prov.held_files(cfg).items()}
    for key, (entry, data) in (instead or {}).items():
        inputs[key], held[key] = entry, data
    names = names_for({key: PurePath(inputs[key]["path"]).name for key, data in held.items() if data is not None}, taken)
    kept, unwritten = {}, []
    for key, data in held.items():
        entry = inputs[key] = {**inputs[key], "copy": None}
        if data is None:
            continue
        to = Path(folder) / names[key]
        try:
            to.write_bytes(data)
        except Exception as error:                  # noqa: BLE001 -- the copy, never the run
            unwritten.append((entry["path"], f"{type(error).__name__}: {error}"))
            with contextlib.suppress(OSError):
                to.unlink(missing_ok=True)
            continue
        entry["copy"] = names[key]
        kept[names[key]] = entry["sha256"]
    return inputs, kept, unwritten


def unwritten_said(unwritten: list) -> str:
    """The sentence of the copies ``keep`` could not write."""
    return ("no copy could be kept of " + ", ".join(f"{path} ({why})" for path, why in unwritten)
            + "; the record is written without, and says so.")


def _digest_in(folder, name: str) -> "str | None":
    """The digest of the record's file ``name``, None for one that cannot be read."""
    try:
        return prov.sha256_file(Path(folder) / name)
    except OSError:
        return None


def held_by(store, kind: str, ref: str) -> dict:
    """The input files the record ``ref`` of ``kind`` holds whole, by what each is of: how its manifest names it, by its
    path and its digest, and its bytes. One changed since, or that cannot be read, is none of them; nothing is raised."""
    try:
        m, folder = store.get(kind, ref), store.path(kind, ref)
    except Exception:                               # noqa: BLE001 -- a record that cannot be read holds nothing
        return {}
    held = {}
    for key, entry in m.inputs.items():
        name = entry.get("copy") if isinstance(entry, dict) else None
        if name:
            try:
                data = (folder / name).read_bytes()
            except OSError:
                continue
            if hashlib.sha256(data).hexdigest() == entry.get("sha256"):
                held[key] = ({part: entry[part] for part in ("path", "sha256")}, data)
    return held


def changed(folder, m) -> dict:
    """The copies of the record of manifest ``m``, in ``folder``, that are not as they were written, by name: "changed
    since", or "gone since" for one that is no longer there."""
    told = {}
    for key in sorted(m.inputs):
        entry = m.inputs[key]
        name = entry.get("copy") if isinstance(entry, dict) else None
        if name and _digest_in(folder, name) != m.payloads.get(name):
            told[name] = "changed since" if (Path(folder) / name).exists() else "gone since"
    return told


def models_own_units(entry, model) -> bool:
    """Whether the units file a record names, ``entry`` among its inputs, is the own one of the model ``model``, in either
    format it may stand in, and not another a run was given; False for units given as words, which no file holds."""
    from core import config
    path = entry.get("path") if isinstance(entry, dict) else None
    if not isinstance(path, str) or not path:
        return False
    whole = Path(config.RESOURCES_ROOT) / path                  # a path outside the inputs is whole as it stands
    return (whole.name.lower() in ("units.json", "units.txt")
            and os.path.normcase(whole.parent.resolve()) == os.path.normcase(config.model_folder(model).resolve()))


def _beside_it(m, told: dict) -> str:
    """What an import (``model_import.read_folder``) needs in a folder beside the model file of the record of manifest
    ``m``, in words: the record's own units file and bounds file by the names of its copies, and for one it keeps no copy
    of, or none as it was written (``told``, as ``changed`` tells them), what the file has to hold. A units file is looked
    for under one name alone, so one of another name is said to go under it. Then the experiments the record was made for,
    which a training of the model needs, those it keeps, each under the name its file had: each names its model, and an
    import takes those of the model imported."""
    held = {}
    for key in ("units", "bounds"):
        entry = m.inputs.get(key)
        name = entry.get("copy") if isinstance(entry, dict) else None
        held[key] = name if name not in told else None
    units, bounds = held["units"], held["bounds"]
    if units is None:
        first = "a units file, units.txt, that says what its numbers are in,"
    else:
        name = "units.json" if PurePath(units).suffix.lower() == ".json" else "units.txt"
        first = f"the record's units file, {units}," + ("" if units.lower() == name else f" under the name {name},")
    second = "a folder named bounds that holds " + (f"the record's bounds file, {bounds}" if bounds else
                                                    "a bounds file, which gives each of its parameters two limits")
    made_for = []
    for key, entry in m.inputs.items():
        name = entry.get("copy") if key.startswith("experiment") and isinstance(entry, dict) else None
        if name and name not in told:
            was = PurePath(entry["path"]).name
            made_for.append(name if name.lower() == was.lower() else f"{name} under the name {was}")
    if not made_for:
        return f"{first} and {second}"
    several = len(made_for) > 1
    return (f"{first} {second}, and a folder named experiments that holds the experiment{'s' * several} it was made for, "
            f"{_listed(made_for)}, with the new name written in {'each' if several else 'it'} too")


def another_model(folder, m, model: str, units, *, made: str = "it") -> "tuple[str, str] | None":
    """How the model ``model``, as it is registered now with its numbers in ``units``, differs to a simulation from the one
    the record of manifest ``m`` in ``folder``, ``made`` in words, was made with, by the copy the record keeps of its file
    and the units it was made in: "equations" or "units", the last when the units alone do, with what differs
    (``model_store.differs``); or "untold", the model's file being another one and the copy of no use, with why: gone, changed,
    or never kept, since it could not be written. None when the two mean the same, and for a record made before copies were
    kept or a model no file declares, which nothing here tells."""
    from core import registry
    from core.Helpers import model_store
    entry, spec = m.inputs.get(prov.MODEL_FILE), registry.get(model)
    if not isinstance(entry, dict) or "copy" not in entry or spec is None or spec.source is None:
        return None
    was, name = spec.source, entry["copy"]
    if hashlib.sha256(was).hexdigest() != entry.get("sha256"):
        if not name:
            return "untold", "could not be kept when it was written"
        try:
            was = (Path(folder) / name).read_bytes()
        except OSError:
            return "untold", "is gone"
        if hashlib.sha256(was).hexdigest() != entry.get("sha256"):
            return "untold", "was changed since it was written"
    two = (spec.source, tuple(units)), (was, tuple(m.config.get("units") or ()))
    try:
        said = model_store.differs(*two, made=made)
        return (model_store.told_apart(*two), said) if said else None
    except ValueError as error:                     # a refusal is a ValueError too
        return "untold", f"cannot be read ({str(error).rstrip('.')})"


def _listed(words) -> str:
    """``words`` in a sentence: "nm, ms and pN"."""
    *before, last = [str(word) for word in words]
    return f"{', '.join(before)} and {last}" if before else last


def refuse_another_model(folder, m, cfg, *, what: str, field: str, in_use: bool = False) -> None:
    """Refuse, under ``field``, the record of manifest ``m`` in ``folder``, a ``what``, for the model of ``cfg`` where that
    model means something else to a simulation now than the one the record was made with (``another_model``): saying what
    differs, where the model it was made with is kept, and how to have it again. Where the units alone differ, the model
    is the one it was made with and is not blamed: the refusal is the units', and names those it was made in beside those
    of ``cfg``. A copy that is not as it was written is warned of, and refuses the record only where the comparison needs
    it: the model's file being the very one the record was made with, it does not. A record ``in_use`` was read before, and
    its copies told of then: no copy of it is read while the model's file is the one it was made with, and none is warned
    of."""
    entry, folder = m.inputs.get(prov.MODEL_FILE), Path(folder)
    name = entry.get("copy") if isinstance(entry, dict) else None
    label = f"{what.capitalize()} '{m.name or m.id}'"
    kind, said = another_model(folder, m, cfg.model, cfg.units_dict, made=f"this {what}") or ("", "")
    if kind == "untold":
        named = name or PurePath(entry["path"]).name
        raise Refusal(f"{label} was made with another file of the model {cfg.model} than the one in use, and what it held is "
                      f"not known: the record's copy of it, {named} in {folder}, {said}. It can be used again once the model's "
                      f"file is the one it was made with.", field=field)
    if kind == "units":
        raise Refusal(f"{label} was made in other units than those in use: {said}. It was made in "
                      f"{_listed(m.config['units'])}, and {_listed(cfg.units_dict)} are in use. It can be used again once "
                      f"the units it was made in are in use.", field="units")
    if kind:
        raise Refusal(f"{label} was made with the model {cfg.model} as it was then, and that model is another one now: "
                      f"{said}. The record's folder, {folder}, holds the model file it was made with, {name}. The {what} "
                      f"can be used again once the model says what that file and the record's units say. That file can "
                      f"also be imported as a model of another name, for what is made with it from then on: write the new "
                      f"name in it and in the file's own name, and put it in a folder with "
                      f"{_beside_it(m, changed(folder, m))}.", field=field)
    told = {} if in_use or not name or not _is_registered(cfg.model) else changed(folder, m)
    if told:
        warnings.warn(f"{label}: the copies its record keeps of {', '.join(told)} were changed or taken away since it was "
                      f"written. It is read all the same: its model is the one in use.", PreflightWarning, stacklevel=3)


def _is_registered(model: str) -> bool:
    """Whether a file declares the model ``model``, so that its records are told by what it says."""
    from core import registry
    return registry.source_of(model) is not None


#: What a run is handed by one of these names is refused under a field of its own, not under what it is.
_FIELD_OF = {"confirming": "confirm"}


def refuse_in_use(cfg, given: dict) -> None:
    """``refuse_another_model`` for each prior and posterior among what a run of ``cfg`` is ``given``, by its argument's
    name or its place: a result loaded stays in use while its model is saved again, or is deleted and another imported
    under its name, and the run would then simulate the one with what was learned of the other. Those of a sequence are
    each looked at, and an average's members with it. A record of another model by name is left to the stage, which refuses
    it in its own words."""
    for name, value in given.items():
        for record in records_among(value):
            if record.manifest.config.get("model") == cfg.model:
                refuse_another_model(record.path, record.manifest, cfg, what=record.kind,
                                     field=_FIELD_OF.get(name, record.kind), in_use=True)


def records_among(value):
    """Each prior and posterior read from the store that ``value`` is, or holds as a sequence, and each training an average
    among them averages; nothing for anything else."""
    from .store import Loaded                       # the store reads its records with this module
    for one in value if isinstance(value, (list, tuple)) else (value,):
        if isinstance(one, Loaded) and one.kind in ("prior", "posterior"):
            yield one
            yield from records_among(tuple(getattr(one, "members", None) or ()))
