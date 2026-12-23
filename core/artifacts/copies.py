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
"""
from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path, PurePath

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
