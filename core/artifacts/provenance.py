"""Who produced an artifact, from what, on which machine: git, package versions, input file hashes."""
from __future__ import annotations

import hashlib
import platform
import socket
import subprocess
import sys
from pathlib import Path

UNKNOWN_GIT = {"git_rev": "unknown", "git_dirty": None, "branch": "unknown"}


def _git(args, root) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:                        # noqa: BLE001 -- no git binary, a hung index, a timeout
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info(root) -> dict:
    """``{git_rev, git_dirty, branch}`` for the repo containing ``root``; UNKNOWN_GIT outside one.
    Never raises: provenance must not be the thing that loses a multi-day run."""
    rev = _git(["rev-parse", "HEAD"], root)
    if not rev:
        return dict(UNKNOWN_GIT)
    status = _git(["status", "--porcelain"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root) or "unknown"
    return {"git_rev": rev, "git_dirty": None if status is None else bool(status), "branch": branch}


def uncommitted_under(folder) -> "tuple[str, ...] | None":
    """Every file under ``folder`` that git does not hold as committed: changed, added, deleted or never added (an
    ignored file is none of them), each by its path under ``folder`` with forward slashes, in their order; ``()`` when
    every file there is committed, and None outside a repository or when git cannot be asked. Asking writes nothing in
    the repository, not even git's own index. A record made by a run is stamped dirty while any of them stands, so the
    window names them before a long run. Never raises."""
    try:
        here = Path(folder).resolve()
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(here), capture_output=True, text=True,
                             timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if top.returncode != 0 or not top.stdout.strip():
            return None
        root = Path(top.stdout.strip()).resolve()
        # --no-optional-locks: git refreshes its index as it reads a file whose time changed and whose text did not,
        # which writes the index and moves what the window watches of the repository; asked with it, git writes nothing
        out = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=all",
                              "--", "."],
                             cwd=str(here), capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:                        # noqa: BLE001 -- no folder, no git binary, a hung index, a timeout
        return None
    if out.returncode != 0:
        return None
    found, entries, at = [], out.stdout.split("\0"), 0
    while at < len(entries):
        entry, at = entries[at], at + 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if "R" in status or "C" in status:
            at += 1                          # a rename or a copy names the path it came from next
        try:
            found.append((root / path).resolve().relative_to(here).as_posix())
        except (ValueError, OSError):        # outside the folder, or a path this system cannot name
            continue
    return tuple(found)


def device_name(hw) -> str:
    dev = getattr(hw, "device", None)
    if getattr(dev, "type", None) == "cuda":
        try:
            import torch
            return torch.cuda.get_device_name(dev)
        except Exception:                    # noqa: BLE001 -- torch.cuda.get_device_name can fail for any driver or enumeration reason
            return "cuda"
    return str(getattr(dev, "type", dev) or "cpu")


def _version(mod: str) -> str:
    try:
        return str(__import__(mod).__version__)
    except Exception:                        # noqa: BLE001 -- an optional package that is absent
        return "absent"


def env_info(hw) -> dict:
    return {
        "python": sys.version.split()[0], "torch": _version("torch"), "sbi": _version("sbi"),
        "PySide6": _version("PySide6"), "numpy": _version("numpy"),
        "os": f"{platform.system()} {platform.release()}", "hostname": socket.gethostname(),
        "device_type": str(getattr(getattr(hw, "device", None), "type", "cpu")),
        "device_name": device_name(hw), "dtype": str(getattr(hw, "dtype", "unknown")),
    }


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _shown(path, relative_to=None) -> str:
    """A file's path as a record names it, the same for a file that is there and one that is gone: resolved, and relative
    to ``relative_to`` when it lies under it."""
    whole = Path(path).resolve()
    if relative_to is not None:
        try:
            return whole.relative_to(Path(relative_to).resolve()).as_posix()
        except ValueError:
            pass
    return str(whole)


def file_ref(path, relative_to=None, *, missing_ok: bool = False) -> dict:
    """``{"path": <relative when under relative_to, else absolute>, "sha256": ...}``. Refuses a missing
    file: an artifact must never claim an input it could not read.

    ``missing_ok`` records ``sha256: None`` instead of raising, for the ONE caller that must not fail:
    the writer's commit at the END of a run. A bounds or cell file edited or moved during a multi-day
    training run would otherwise turn the commit itself into the thing that loses the run -- an
    unhashed input is a gap in the provenance, not a reason to throw the artifact away. Every other
    caller checks its inputs BEFORE the spend, where refusing is the right answer.
    """
    p = Path(path)
    if not p.is_file():
        if not missing_ok:
            raise FileNotFoundError(f"input file not found: {p}")
        return {"path": _shown(p, relative_to), "sha256": None}
    return {"path": _shown(p, relative_to), "sha256": sha256_file(p)}


#: The key a record's inputs name the model's file under: ``model`` among them is the model's name, as it always was.
MODEL_FILE = "model_file"


def held_files(cfg) -> dict:
    """The files a config was built from, each under the key a record's inputs name it by: its path, and its bytes as they
    were read for the config (``SimConfig.input_copies``), None where the config holds none for the file it names."""
    copies = getattr(cfg, "input_copies", None) or {}
    found = {}
    for key, path in (getattr(cfg, "sources", None) or {}).items():
        if path:
            name, data = copies.get(key) or (None, None)
            found[MODEL_FILE if key == "model" else key] = (path, data if name == Path(path).name else None)
    return found


def inputs_from_cfg(cfg, *, missing_ok: bool = False) -> dict:
    """The model's name, and the files the config was built from (``SimConfig.sources``), hashed: its bounds, cell and units
    files, each None for one it has not, its model file and a run's experiments. A file whose bytes the config holds is
    told by those, the ones its values were read from, whatever stands there now; any other is read here, where
    ``missing_ok`` passes through to :func:`file_ref` -- see there for why the writer's commit uses it."""
    from core import config
    out = {"model": cfg.model, "bounds": None, "cell": None, "units": None}
    for key, (path, data) in held_files(cfg).items():
        out[key] = (file_ref(path, relative_to=config.RESOURCES_ROOT, missing_ok=missing_ok) if data is None else
                    {"path": _shown(path, config.RESOURCES_ROOT), "sha256": hashlib.sha256(data).hexdigest()})
    return out


def _nvidia_smi_free_gib() -> "float | None":
    """Free VRAM in GiB according to ``nvidia-smi``, or None if it cannot be read.

    DELIBERATELY NOT ``torch.cuda.mem_get_info``: that overstates free VRAM on Windows by roughly the
    size of the desktop (measured 15037 MiB against nvidia-smi's 5814 at the same instant), and it is
    the number that green-lit the batch which killed the first chi retrain.
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=2.0,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if out.returncode != 0:
            return None
        return float(out.stdout.strip().splitlines()[0]) / 1024.0
    except Exception:                        # noqa: BLE001 -- no driver, no binary, a timeout: all "unknown"
        return None
