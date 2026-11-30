"""The fused simulator's kernel on the processor: the card's printed C (core/Solvers/fused.py), compiled for the
processor by Zig's C compiler, which the Python package ``ziglang`` ships, loaded with ctypes and run on every core.

THE SAME TEXT. A copy is compiled from the processor's prelude (``PRELUDE``), then ``fused.template`` (the model's two
functions, the random numbers, the drive and ``prism_record``, one recording's whole run), then the processor's own
entry point, which runs each recording of a slice of the call over the parameters the card's entry point takes and
exactly as the card runs one from a thread (``fused._one_recording``): the same global index, the same inputs, the same
places in the outputs. So for the same key the copy draws the card's Philox words, turned into normals by its own maths
library; and the host's work around a launch is the card's (``fused._simulated``): the same refusals and checks, the
same memory budget, on the processor, and a ``fused.Result`` on the processor.

THE PRELUDE defines in plain C what the printed text asks of a target (core/Models/cuda_model.py and fused.py list it):
PRISM_FN as static inline; prism_sq, prism_cube and prism_sign as on the card; rsqrtf as one over the square root, each
rounded once; prism_umulhi as the high word of a 64-bit product; prism_mul_rn and prism_sub_rn as a plain product and a
plain difference, each rounded once, the whole text under ``#pragma STDC FP_CONTRACT OFF``; and prism_sinpi and
prism_sincospi, their argument reduced exactly to a quarter turn, sin and cos of pi times it by their series in double,
then rounded once to single precision, which puts them within one unit of float32's last place. The text is compiled
with contraction off (no product is fused into a sum unless the text asks for it with fmaf) and without fast maths,
optimised for the machine's own instruction set, since the library is built on the machine that runs it. The other
maths functions are those of the C library Zig links for the processor, neither NVIDIA's nor the ones torch's kernels
call, so a value may part from the card's or from torch's in its last bits.

THE FOLDER. ctypes loads a library from a file, so each process compiles into a folder of its own under the system's
temporary folder (``tempfile.gettempdir()``), made at its first build and named ``prism-kernels-`` and eight random
characters: each source and its library, Zig's two caches (``ZIG_GLOBAL_CACHE_DIR`` and ``ZIG_LOCAL_CACHE_DIR``, set in
the compiler's environment alone, never in this process's), and a file ``alive`` held open while the process runs.
Nothing persists between processes, so each process's first compile also builds Zig's C library for the processor
(about 15 s on the machine this was written on; a later source well under a second), and nothing is added to the
configuration's roots. A library cannot be deleted while it is loaded; so as the process exits its libraries are
released and the folder removed, unless a call or a compile is still running, and a process that ends otherwise
(stopped by force) leaves its folder: the first build of the next process removes every such folder, one whose
``alive`` is no longer held, never one whose process runs. Zig is run as ``python -m ziglang`` with its arguments as a
list, which no shell reads, and the library is loaded by its full path, so a folder whose path holds spaces or letters
outside ASCII is no different.

THE THREADS. A call's recordings are shared out in contiguous slices over ``os.cpu_count()`` threads, each running the
entry point on its slice; ctypes lets go of Python's lock for a call into a library, so the slices run at once. A
recording's noise depends on its global index alone, so how the slices fall changes no number.
"""
from __future__ import annotations

import _ctypes
import atexit
import contextlib
import ctypes
import functools
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch

from core.Models.user_model import CompiledUserModel
from core.SBI.clock import FrameClock
from core.Solvers import fused, nvrtc

#: The seconds one compile may take before it is stopped and refused. A process's first, which builds Zig's C library
#: for the processor, took about 15 s on the machine this was written on, and each later one about 0.2 s.
COMPILE_SECONDS = 300.0

_PREFIX = "prism-kernels-"
_ALIVE = "alive"
_NAME = fused._NAME
# Optimised, a shared library, no product fused into a sum unless the text asks for it, and no fast maths.
_FLAGS = ["-O2", "-shared", "-ffp-contract=off", "-fno-fast-math"]
_SUFFIX = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

#: The processor's prelude: what the printed text asks of a target, in plain C.
PRELUDE = """\
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#if defined(_WIN32)
#define PRISM_EXPORT __declspec(dllexport)
#else
#define PRISM_EXPORT __attribute__((visibility("default")))
#endif
#define PRISM_FN static inline
PRISM_FN float prism_sq(float b) { return b * b; }
PRISM_FN float prism_cube(float b) { return b * b * b; }
PRISM_FN float prism_sign(float a) { return (float)((0.0f < a) - (a < 0.0f)); }
PRISM_FN float prism_rsqrt(float a) { return 1.0f / sqrtf(a); }
#define rsqrtf prism_rsqrt
PRISM_FN unsigned int prism_umulhi(unsigned int a, unsigned int b) {
  return (unsigned int)(((unsigned long long)a * (unsigned long long)b) >> 32);
}
PRISM_FN float prism_mul_rn(float a, float b) { return a * b; }
PRISM_FN float prism_sub_rn(float a, float b) { return a - b; }
/* sin(pi a) into *s and cos(pi a) into *c. The argument is reduced exactly to r = a - k / 2, |r| <= 1/4, k the whole
   number nearest 2 a (r is a itself where k is 0, which keeps the sign of a zero); sin(pi r) and cos(pi r) are their
   series in double, to r^15 and r^16, past which a term is below 2^-53 of the value; each is turned by k quarter turns
   and rounded once to single precision. Not a number, or an infinity, gives not a number. */
PRISM_FN void prism_sincospi(float a, float* s, float* c) {
  const float k = rintf(2.0f * a);
  const float r = k == 0.0f ? a : a - 0.5f * k;
  const double x = (double)r, x2 = x * x;
  const double sp = x * (0x1.921fb54442d18p+1 + x2 * (-0x1.4abbce625be53p+2 + x2 * (0x1.466bc6775aae2p+1
                    + x2 * (-0x1.32d2cce62bd86p-1 + x2 * (0x1.50783487ee782p-4 + x2 * (-0x1.e3074fde8871fp-8
                    + x2 * (0x1.e8f434d018d63p-12 + x2 * -0x1.6fadb9f155744p-16)))))));
  const double cp = 1.0 + x2 * (-0x1.3bd3cc9be45dep+2 + x2 * (0x1.03c1f081b5ac4p+2 + x2 * (-0x1.55d3c7e3cbffap+0
                    + x2 * (0x1.e1f506891babbp-3 + x2 * (-0x1.a6d1f2a204a8cp-6 + x2 * (0x1.f9d38a3763cc3p-10
                    + x2 * (-0x1.b6e24f44b128fp-14 + x2 * 0x1.20c62c2f2d7f5p-18)))))));
  const float q = k - 4.0f * floorf(0.25f * k);
  if (q == 1.0f) { *s = (float)cp; *c = (float)(0.0 - sp); }
  else if (q == 2.0f) { *s = (float)(0.0 - sp); *c = (float)(0.0 - cp); }
  else if (q == 3.0f) { *s = (float)(0.0 - cp); *c = (float)sp; }
  else { *s = (float)sp; *c = (float)cp; }
}
PRISM_FN float prism_sinpi(float a) {
  float s, c;
  prism_sincospi(a, &s, &c);
  return s;
}
"""


class CompileError(RuntimeError):
    """The copy could not be built or loaded, whatever the cause, so that a caller has one error to turn into a
    refusal: the process's folder or a source in it could not be made or written, Zig's C compiler could not be
    started, could not compile the source or did not finish in time, or the library it made could not be loaded. An
    error of the system's is chained as the cause. ``log`` is the compiler's own report, each error with its file, line
    and the line itself; empty when the failure came before the compiler wrote one."""

    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


# ── Zig ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _python() -> str:
    """The interpreter that runs Zig: this one, or, in place of the window's pythonw.exe, which has no console, the
    python.exe beside it, a console program, so that Zig and every process it starts share its hidden console rather
    than each opening one on the screen."""
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe" and executable.with_name("python.exe").exists():
        return str(executable.with_name("python.exe"))
    return str(executable)


def _stop(process: subprocess.Popen) -> None:
    """Stop ``process`` and every process it started: on Windows by ending its tree, elsewhere its session."""
    if os.name == "nt":
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
        with contextlib.suppress(OSError):
            subprocess.run([str(taskkill), "/F", "/T", "/PID", str(process.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW, check=False)
    else:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        process.kill()


def _run_zig(arguments: list[str], *, timeout: float, cwd: Path | None = None,
             env: dict[str, str] | None = None) -> tuple[int, str]:
    """Zig run as ``python -m ziglang`` with ``arguments``: its exit code and its report, all it wrote, as text. A
    CompileError when it cannot be started, and when it is still running after ``timeout`` seconds, stopped then with
    every process it started."""
    try:
        process = subprocess.Popen([_python(), "-m", "ziglang", *arguments], cwd=cwd, env=env,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   creationflags=_NO_WINDOW, start_new_session=os.name != "nt")
    except OSError as err:
        raise CompileError(f"Zig's C compiler could not be started: {err}") from err
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop(process)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.communicate(timeout=30.0)
        raise CompileError(f"Zig's C compiler did not finish within {timeout:g} s, and was stopped.") from None
    return process.returncode, output.decode("utf-8", errors="replace")


@functools.cache
def available() -> bool:
    """Whether Zig's C compiler runs here: ``python -m ziglang version`` exits cleanly. Asked once a process."""
    try:
        code, _ = _run_zig(["version"], timeout=60.0)
    except (OSError, CompileError):
        return False
    return code == 0


def _compile(source: str, folder: Path) -> ctypes.CDLL:
    """``source`` compiled by Zig's C compiler into a library in ``folder``, where Zig keeps its caches too, and the
    library loaded by its full path. A CompileError when the source cannot be written, when Zig cannot be started,
    when it cannot compile the source (carrying its report) or does not finish within ``COMPILE_SECONDS``, or when the
    library cannot be loaded."""
    name = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    c_file, library = folder / f"{name}.c", folder / f"{name}{_SUFFIX}"
    try:
        c_file.write_text(source, encoding="utf-8")
    except OSError as err:
        raise CompileError(f"The kernel's source could not be written for the processor's compiler: {err}") from err
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(folder / "zig-global"),
               ZIG_LOCAL_CACHE_DIR=str(folder / "zig-local"))
    code, report = _run_zig(["cc", *_FLAGS, "-o", str(library), str(c_file)], timeout=COMPILE_SECONDS, cwd=folder,
                            env=env)
    if code != 0:
        raise CompileError(f"Zig's C compiler could not compile the kernel for the processor:\n{report}", report)
    try:
        return ctypes.CDLL(str(library))
    except OSError as err:
        raise CompileError(f"The kernel compiled for the processor could not be loaded: {err}") from err


# ── the process's folder ──────────────────────────────────────────────────────────────────────────────────────────────
def _hold(path: Path):
    """``path`` opened and held for the life of the process: on Windows a file held open cannot be removed, and
    elsewhere it is locked as well."""
    handle = open(path, "wb")
    if os.name != "nt":
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def _ended(folder: Path) -> bool:
    """Whether the process that made ``folder`` has ended: its ``alive`` is no longer held (on Windows it can be
    removed, and is; elsewhere its lock can be taken), or it holds none and has not changed for a minute (its process
    ended before holding one, or after removing it)."""
    alive = folder / _ALIVE
    try:
        if os.name == "nt":
            alive.unlink()
        else:
            import fcntl
            with open(alive, "rb") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        try:
            return time.time() - folder.stat().st_mtime > 60.0
        except OSError:
            return False
    except OSError:
        return False
    return True


def _sweep(root: Path) -> None:
    """Remove from ``root`` the folders of processes that ended without removing theirs, as far as it can: a folder
    that cannot be read is left, and the build goes on."""
    with contextlib.suppress(OSError):
        for folder in root.glob(_PREFIX + "*"):
            if folder.is_dir() and not folder.is_symlink() and _ended(folder):
                shutil.rmtree(folder, ignore_errors=True)


def _release(library: ctypes.CDLL) -> None:
    """Let go of a loaded library, so that its file can be deleted."""
    if os.name == "nt":
        _ctypes.FreeLibrary(library._handle)
    else:
        _ctypes.dlclose(library._handle)


class _Workspace:
    """The process's own folder under the system's temporary folder, made at its first build, once the folders of
    processes that ended are removed: the sources compiled there and the libraries loaded from there, by source, one
    compile at a time; Zig's caches; and ``alive``, held while the process runs. The calls running in a library are
    counted (``running``), so that the release at exit never takes a library from under a call."""

    def __init__(self):
        """A CompileError, the system's error chained, when the folder cannot be made or held."""
        root = Path(tempfile.gettempdir())
        _sweep(root)
        try:
            self.folder = Path(tempfile.mkdtemp(prefix=_PREFIX, dir=root))
        except OSError as err:
            raise CompileError(f"The processor's kernels have no folder to be compiled in under {root}: {err}") from err
        try:
            self._alive = _hold(self.folder / _ALIVE)
        except OSError as err:
            shutil.rmtree(self.folder, ignore_errors=True)
            raise CompileError(f"The processor's kernels' folder {self.folder} could not be held: {err}") from err
        self._owner = os.getpid()
        self._libraries: dict[str, ctypes.CDLL] = {}
        self._compiling = threading.Lock()
        self._state = threading.Lock()
        self._calls = 0
        self._closed = False

    def load(self, source: str) -> ctypes.CDLL:
        """``source``'s library, compiled and loaded the first time it is asked for."""
        with self._compiling:
            library = self._libraries.get(source)
            if library is None:
                if self._closed:
                    raise CompileError("The processor's kernels were released as the process exits: nothing more is "
                                       "compiled.")
                library = self._libraries[source] = _compile(source, self.folder)
            return library

    @contextlib.contextmanager
    def running(self):
        """A call running in one of the libraries, for the block."""
        with self._state:
            if self._closed:
                raise RuntimeError("The processor's kernels were released as the process exits: nothing more runs on "
                                   "them.")
            self._calls += 1
        try:
            yield
        finally:
            with self._state:
                self._calls -= 1

    def close(self) -> None:
        """Release the libraries and remove the folder, as the process exits; but while a call runs in a library, or a
        compile is under way, leave them, and the folder to the first build of the next process."""
        if os.getpid() != self._owner:                  # a copy of this process made by fork, whose folder it is not
            return
        with self._state:
            if self._closed or self._calls:
                return
            self._closed = True
        if not self._compiling.acquire(blocking=False):
            return
        try:
            for library in self._libraries.values():
                _release(library)
            self._libraries.clear()
        finally:
            self._compiling.release()
        self._alive.close()
        # A file just written may be held a moment longer by a program that reads new files (a scanner for viruses):
        # a few tries, then whatever is left goes to the next process's first build.
        for _ in range(5):
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                return
            time.sleep(0.1)


_WORKSPACE: _Workspace | None = None
_MAKING = threading.Lock()


def _workspace() -> _Workspace:
    """The process's folder, made at its first build."""
    global _WORKSPACE
    with _MAKING:
        if _WORKSPACE is None:
            _WORKSPACE = _Workspace()
        return _WORKSPACE


def _at_exit() -> None:
    if _WORKSPACE is not None:
        _WORKSPACE.close()


atexit.register(_at_exit)


def load(source: str) -> ctypes.CDLL:
    """``source``, C for the processor (``PRELUDE`` first, the functions to be called marked PRISM_EXPORT), compiled by
    Zig's C compiler in the process's folder and loaded: once a process for each source. A CompileError for any failure
    to compile or load it (``CompileError`` names them), carrying the compiler's report when the source cannot be
    compiled."""
    return _workspace().load(source)


# ── a kernel ──────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Kernel:
    """A typed model's simulation kernel compiled for the processor and loaded: its generated ``source`` and its entry
    point's ``function``; the step it takes (``corrected``) and its drive layout, ``components`` places at each entry
    point a recording, none for spontaneous recordings; its sizes, the model's variables, parameters and entry points
    and the channels it records; what it was built from, the model and the channels, from which its other layouts are
    built; and the process's folder its library was loaded from. It draws its own unit normals."""
    source: str
    function: ctypes._CFuncPtr = field(repr=False, compare=False)
    corrected: bool
    components: int
    n_vars: int
    n_params: int
    n_entries: int
    n_channels: int
    compiled: CompiledUserModel = field(repr=False, compare=False)
    channels: tuple = field(repr=False, compare=False)
    workspace: _Workspace = field(repr=False, compare=False)
    device: ClassVar[torch.device] = torch.device("cpu")
    normals_from_buffer: ClassVar[bool] = False


# The entry point's C types, in the order of its parameters (``fused._ENTRY_PARAMETERS``), then its slice's first and
# last recordings.
_ARGTYPES = ([ctypes.c_void_p] * 11
             + [ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
             + [ctypes.c_int, ctypes.c_int])


def _entry(compiled: CompiledUserModel, n_channels: int, components: int) -> str:
    """The processor's entry point: the call's recordings ``first`` to ``last``, ``last`` left out, each run as the
    card's entry point runs one from a thread, over the same parameters."""
    return f"""\
PRISM_EXPORT void {_NAME}(
{fused._ENTRY_PARAMETERS}, int first, int last) {{
  int t;
  if (last > count) last = count;
  for (t = first; t < last; ++t) {{
{fused._one_recording(compiled, n_channels, components)}  }}
}}
"""


# Every copy built in this process, by its source: one copy is compiled once. And each copy's other drive layouts, by
# its source and the layout's components, so that a call finds its layout without generating a source.
_BUILT: dict[str, Kernel] = {}
_LAYOUTS: dict[tuple[str, int], Kernel] = {}


def _kernel(compiled: CompiledUserModel, channels: list[tuple[str, str]], *, corrected: bool,
            components: int) -> Kernel:
    """The copy of this recipe, compiled and loaded the first time it is asked for in the process."""
    components = fused._components(compiled, components)
    source = (PRELUDE + fused.template(compiled, channels, corrected=corrected, components=components)
              + _entry(compiled, len(channels), components))
    kernel = _BUILT.get(source)
    if kernel is None:
        workspace = _workspace()
        function = workspace.load(source)[_NAME]
        function.argtypes, function.restype = _ARGTYPES, None
        kernel = Kernel(source=source, function=function, corrected=bool(corrected), components=components,
                        n_vars=len(compiled.var_names), n_params=len(compiled.param_names),
                        n_entries=len(compiled.entry_points), n_channels=len(channels), compiled=compiled,
                        channels=tuple(channels), workspace=workspace)
        _BUILT[source] = kernel
    return kernel


def _with_components(kernel: Kernel, components: int) -> Kernel:
    """``kernel``'s drive layout for recordings of ``components`` places at each entry point: the same model, channels
    and step, built once in the process, the first time a call asks for it."""
    components = fused._components(kernel.compiled, components)
    if components == kernel.components:
        return kernel
    key = (kernel.source, components)
    layout = _LAYOUTS.get(key)
    if layout is None:
        layout = _kernel(kernel.compiled, list(kernel.channels), corrected=kernel.corrected, components=components)
        _LAYOUTS[key] = layout
    return layout


def build(compiled: CompiledUserModel, channels: list[tuple[str, str]], *, corrected: bool) -> Kernel:
    """The simulation kernel of ``compiled`` recording ``channels`` ((name, expression) pairs, in their order), on the
    corrected step or the plain one, compiled for the processor by Zig's C compiler and loaded: the card's kernel's
    text with the processor's prelude and entry point. Kept for the process: a second call with the same generated
    source returns the same kernel. The kernel returned is its spontaneous layout; a call driven by a packed drive runs
    the layout of its components (``_with_components``), built from it the first time a call asks for it.

    A ValueError for ``corrected`` on a model that keeps the plain step (``fused._check_step``). What the printer
    refuses (a constant with no value in single precision) is refused under the model before anything is compiled, or
    under the experiment when it stands in a recorded channel. A CompileError for any failure to build or load the copy
    (``CompileError`` names them), carrying Zig's own report when the text cannot be compiled."""
    fused._check_step(compiled, corrected)
    return _kernel(compiled, [(str(name), str(text)) for name, text in channels], corrected=corrected, components=0)


# ── a call ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _threads(count: int) -> int:
    """The threads a call of ``count`` recordings is shared over: one a processor core, and no more than its
    recordings."""
    return max(1, min(os.cpu_count() or 1, int(count)))


def _argument(position: int, arg):
    """One argument of a call as the entry point takes it: a tensor (on the processor, contiguous float32) by the
    address of its data, an unsigned word (``nvrtc.U32``) by its value, an int or a float as it is, the entry point's
    C types converting it."""
    if isinstance(arg, torch.Tensor):
        if arg.device.type != "cpu" or arg.dtype != torch.float32 or not arg.is_contiguous():
            raise ValueError(f"Argument {position} of the processor's kernel is a tensor on {arg.device} of "
                             f"{arg.dtype}, but the kernel reads float32 on the processor, in one block.")
        return arg.data_ptr()
    if isinstance(arg, nvrtc.U32):
        return arg.value
    return arg


def _launch(layout: Kernel, count: int, args: list) -> None:
    """A call's ``count`` recordings shared out in contiguous slices over the threads, each thread running ``layout``'s
    entry point on its slice; ``args`` the entry point's arguments in their order, the slice's first and last
    recordings added. It returns when every slice is done."""
    values = [_argument(position, arg) for position, arg in enumerate(args)]
    threads = _threads(count)
    bounds = [count * k // threads for k in range(threads + 1)]
    with layout.workspace.running():
        if threads == 1:
            layout.function(*values, 0, count)
            return
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="prism-kernel") as pool:
            slices = [pool.submit(layout.function, *values, bounds[k], bounds[k + 1]) for k in range(threads)]
            for done in slices:
                done.result()


def simulate(kernel: Kernel, *, params: torch.Tensor, inits: torch.Tensor, clk: FrameClock, recordings_per_row: int,
             drive: torch.Tensor | None, channel_scale: torch.Tensor, channel_offset: torch.Tensor,
             measurement_noise: torch.Tensor, key: fused.Key, noise_key: fused.Key, row0: int = 0,
             normals: torch.Tensor | None = None) -> fused.Result:
    """``fused.simulate`` on the processor: ``params.shape[0]`` rows of ``recordings_per_row`` recordings each on the
    record clock ``clk``, a ``fused.Result``, float32 on the processor, its recordings shared out over the processor's
    cores. The arguments are ``fused.simulate``'s, on any device (they are moved to the processor), and so are the
    refusals, the checks and the memory budget, read for the processor: a fixed budget there, within the learned cap
    and the memory limit, against which ``fused.rows_that_fit`` sizes a caller's calls. A call whose allocation the
    processor's memory refuses, though within that budget, raises an out-of-memory error (``torch.OutOfMemoryError``,
    chained from torch's own), as on the card, and leaves the learned cap as it was, that cap being the card's. The
    copy draws its own unit normals, so ``normals`` is refused; it is a parameter only so that a call is the card's
    call."""
    return fused._simulated(kernel, _with_components, _launch, params=params, inits=inits, clk=clk,
                            recordings_per_row=recordings_per_row, drive=drive, channel_scale=channel_scale,
                            channel_offset=channel_offset, measurement_noise=measurement_noise, key=key,
                            noise_key=noise_key, row0=row0, normals=normals)
