"""PRISM's binding to NVIDIA's runtime compiler and to the CUDA driver, over the libraries torch ships and loads: CUDA
C++ compiled to PTX at run time (``compile_ptx``), the PTX loaded as a module (``load``), and one of its kernels
launched on torch's current stream (``Function``).

WHY ITS OWN. torch ships NVRTC, NVIDIA's runtime compiler (``nvrtc64_<major>0_0.dll`` beside its own libraries), and a
private helper around it, which neither passes an unsigned 32-bit word to a kernel nor makes a CUDA context current on a
thread that has run nothing on the card. Any other route needs a new dependency, or a host compiler that a user's
machine need not have. So this module is ctypes over the two libraries that helper reaches (``torch.cuda._utils``):
NVRTC to compile, the driver to load and to launch.

WHAT IS COMPILED. ``compile_ptx`` compiles for the card's architecture (or the one named) as C++17, contracting a
product and a sum into one fused multiply-add as the compiler does by default unless ``fmad`` is off, and never with
fast maths: each float operation and function then rounds as torch's own kernels' do (an exactly rounded division and
square root, the smallest numbers kept rather than flushed to zero).

THE VERSIONS. ``version`` says NVRTC's version, and ``driver_version`` the card's display driver's, read through NVIDIA's
management library, which ships with the driver (``nvml.dll``, ``libnvidia-ml.so.1``): the compiler a kernel's PTX
comes from and the driver that compiles that PTX for the card, which a kept set training records with its kernels
(core/SBI/set_training.py).

DOUBLE PRECISION. A card computes double precision at a small fraction of its single-precision rate, and the fused
simulator computes in single precision; a double literal or a double function slipped into a kernel would make it
slower and compute otherwise, unseen. ``double_precision_lines`` lists the PTX lines that declare or use a double.
``unexpected_double_precision`` lists those left once the three instructions inside NVIDIA's own sinf, cosf and tanf
are set aside, once for each call: the conversion of a 64-bit integer to a double, its product by that routine's
constant (pi/2 times 2^-64) and the conversion of the product to a float, on a branch taken only for an argument past
about 105,000. torch's own sin runs the same code, so a model may call sin, cos and tan; anything else fails the scan,
which core/Solvers/fused.py runs on every kernel's PTX as the kernel is built.

LOADING AND LAUNCHING. ``load`` loads PTX into the primary context of torch's current device, the context torch itself
computes in, and returns the kernel as a ``Function``, launched as ``fn(grid, block, args)`` on torch's current stream
for that device. A thread that has run nothing on the card holds no current context, as a run's worker that builds its
kernel first has not; so the load and each launch make torch's context current for their own work and put the thread's
binding back after it. A module stays loaded for the life of the process: a kernel is built once in a process and kept.
"""
import contextlib
import ctypes
import functools
import re
from dataclasses import dataclass

import torch

_P, _VOID = ctypes.POINTER, ctypes.c_void_p


class CompileError(RuntimeError):
    """NVRTC could not compile a source, or compiled one to PTX that computes in double precision where no kernel of the
    fused simulator may (core/Solvers/fused.py scans each kernel's PTX as it is built). ``log`` is the compiler's own
    report, each error with its file, line and the line itself; empty when the failure came before the compiler wrote
    one, or was none of the compiler's."""

    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


@functools.cache
def _nvrtc() -> ctypes.CDLL:
    """NVRTC as torch finds it, each function this module calls declared with its C types. A ``CompileError``, its
    cause chained, when the library cannot be found or loaded, lacks a function this module calls, or torch's helper is
    not where this module looks for it, so that a caller has one error to take."""
    try:
        from torch.cuda._utils import _get_nvrtc_library
        # torch's helper loads a new ctypes.CDLL at every call (in torch 2.9, which the environment pins), and this
        # module keeps the one it was handed, so the C types below are declared on an object only this module holds. A
        # torch whose helper handed every caller one shared object would carry them into torch's own calls of NVRTC.
        lib = _get_nvrtc_library()
        signatures = {
            "nvrtcCreateProgram": [_P(_VOID), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, _P(ctypes.c_char_p),
                                   _P(ctypes.c_char_p)],
            "nvrtcCompileProgram": [_VOID, ctypes.c_int, _P(ctypes.c_char_p)],
            "nvrtcGetProgramLogSize": [_VOID, _P(ctypes.c_size_t)],
            "nvrtcGetProgramLog": [_VOID, _P(ctypes.c_char)],
            "nvrtcGetPTXSize": [_VOID, _P(ctypes.c_size_t)],
            "nvrtcGetPTX": [_VOID, _P(ctypes.c_char)],
            "nvrtcDestroyProgram": [_P(_VOID)],
            "nvrtcVersion": [_P(ctypes.c_int), _P(ctypes.c_int)],
        }
        for name, argtypes in signatures.items():
            getattr(lib, name).argtypes = argtypes
            getattr(lib, name).restype = ctypes.c_int
        lib.nvrtcGetErrorString.argtypes = [ctypes.c_int]
        lib.nvrtcGetErrorString.restype = ctypes.c_char_p
    except (AttributeError, ImportError, OSError) as err:
        raise CompileError(f"NVRTC, the runtime compiler torch ships, could not be loaded: {type(err).__name__}: "
                           f"{err}") from err
    return lib


def _nvrtc_check(result: int, what: str) -> None:
    if result != 0:
        raise CompileError(f"NVRTC could not {what}: {_nvrtc().nvrtcGetErrorString(result).decode()}.")


def _program_log(program: ctypes.c_void_p) -> str:
    lib = _nvrtc()
    size = ctypes.c_size_t()
    _nvrtc_check(lib.nvrtcGetProgramLogSize(program, ctypes.byref(size)), "measure its log")
    log = ctypes.create_string_buffer(size.value)
    _nvrtc_check(lib.nvrtcGetProgramLog(program, log), "read its log")
    return log.value.decode("utf-8", errors="replace")


def compile_ptx(source: str, name: str, *, fmad: bool = True, arch: str | None = None) -> bytes:
    """``source`` (CUDA C++) compiled to PTX by NVRTC for the card's architecture, or for ``sm_<arch>`` when ``arch`` is
    given ("120"), as C++17, with fused multiply-adds unless ``fmad`` is off, and without fast maths. ``name`` names the
    program (its file is ``<name>.cu`` in the compiler's report). A source the compiler cannot read raises
    ``CompileError`` holding the compiler's log; so does any other failure of NVRTC's."""
    lib = _nvrtc()
    if arch is None:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
    options = [f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17",
               f"--fmad={'true' if fmad else 'false'}".encode()]
    program = ctypes.c_void_p()
    _nvrtc_check(lib.nvrtcCreateProgram(ctypes.byref(program), source.encode(), f"{name}.cu".encode(), 0, None, None),
                 f"create the program {name}")
    try:
        if lib.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)) != 0:
            log = _program_log(program)
            raise CompileError(f"NVRTC could not compile {name}:\n{log}", log)
        size = ctypes.c_size_t()
        _nvrtc_check(lib.nvrtcGetPTXSize(program, ctypes.byref(size)), f"measure the PTX of {name}")
        ptx = ctypes.create_string_buffer(size.value)
        _nvrtc_check(lib.nvrtcGetPTX(program, ptx), f"read the PTX of {name}")
        return ptx.value
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


# ── the versions a kernel is compiled and loaded under ───────────────────────────────────────────────────────────────
def version() -> str:
    """NVRTC's version, as its major and minor numbers ("13.0"): the compiler every kernel's PTX comes from. A
    ``CompileError`` when NVRTC cannot be loaded or does not say."""
    lib = _nvrtc()
    major, minor = ctypes.c_int(), ctypes.c_int()
    _nvrtc_check(lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)), "say its version")
    return f"{major.value}.{minor.value}"


# NVIDIA's management library, which ships with the display driver, under its name on each system.
_NVML = ("nvml.dll", "libnvidia-ml.so.1")


@functools.cache
def driver_version() -> "str | None":
    """The card's display driver's version, as NVIDIA's management library reads it ("610.88"): the driver that loads a
    kernel's PTX and compiles it for the card. None when the library cannot be loaded or does not say (no NVIDIA driver
    here). Read once in the process: a driver is not changed under a running one."""
    for name in _NVML:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        try:
            lib.nvmlInit_v2.restype = ctypes.c_int
            lib.nvmlSystemGetDriverVersion.argtypes = [ctypes.c_char_p, ctypes.c_uint]
            lib.nvmlSystemGetDriverVersion.restype = ctypes.c_int
            lib.nvmlShutdown.restype = ctypes.c_int
            if lib.nvmlInit_v2() != 0:
                return None
            try:
                text = ctypes.create_string_buffer(96)
                if lib.nvmlSystemGetDriverVersion(text, len(text)) != 0:
                    return None
                return text.value.decode("ascii", errors="replace") or None
            finally:
                lib.nvmlShutdown()
        except AttributeError:
            return None
    return None


# ── double precision in PTX ───────────────────────────────────────────────────────────────────────────────────────────
_DOUBLE = re.compile(r"\.f64\b")
# An instruction: an optional predicate guard, the opcode, its operands up to the semicolon.
_INSTRUCTION = re.compile(r"(?:@!?%\w+\s+)?([\w.]+)\s+([^;]*);")
# The constant NVIDIA's sinf, cosf and tanf multiply a 64-bit fixed-point fraction by, in their reduction of a large
# argument: pi/2 times 2^-64, as PTX writes a double.
_TRIG_CONSTANT = "0d3BF921FB54442D19"


def double_precision_lines(ptx: bytes) -> list[str]:
    """The lines of ``ptx`` that declare or use a double (``.f64``), stripped, comments left out."""
    text = ptx.decode("utf-8", errors="replace")
    return [line.strip() for line in text.splitlines() if _DOUBLE.search(line.split("//", 1)[0])]


def unexpected_double_precision(ptx: bytes) -> list[str]:
    """``double_precision_lines`` of ``ptx`` but the three instructions inside NVIDIA's sinf, cosf and tanf, each once
    for each call: ``cvt.rn.f64.s64`` into a register, ``mul.f64`` of that register by the routine's constant, and
    ``cvt.rn.f32.f64`` of the product, each found by the register it writes or reads. Empty for a kernel computing in
    single precision alone, sin, cos and tan allowed."""
    lines = double_precision_lines(ptx)
    parsed = []
    for line in lines:
        match = _INSTRUCTION.match(line)
        parsed.append((match.group(1), [o.strip() for o in match.group(2).split(",")]) if match else ("", []))
    allowed: set[int] = set()

    def first(opcode: str, operand: int, register: str) -> int | None:
        return next((k for k, (op, operands) in enumerate(parsed) if k not in allowed and op == opcode
                     and len(operands) == 2 and operands[operand] == register), None)

    for k, (op, operands) in enumerate(parsed):
        if op != "mul.f64" or len(operands) != 3 or _TRIG_CONSTANT not in operands[1:]:
            continue
        product, wide = operands[0], operands[2] if operands[1] == _TRIG_CONSTANT else operands[1]
        widened, narrowed = first("cvt.rn.f64.s64", 0, wide), first("cvt.rn.f32.f64", 1, product)
        if widened is not None and narrowed is not None:
            allowed |= {widened, k, narrowed}
    return [line for k, line in enumerate(lines) if k not in allowed]


# ── loading and launching ─────────────────────────────────────────────────────────────────────────────────────────────
@functools.cache
def _driver() -> ctypes.CDLL:
    """The CUDA driver as torch finds it, each function this module calls declared with its C types. A
    ``RuntimeError``, this module's error for the driver, its cause chained, when the library cannot be found or
    loaded, lacks a function this module calls, or torch's helper is not where this module looks for it."""
    try:
        from torch.cuda._utils import _get_cuda_library
        # As for NVRTC: torch's helper loads a new ctypes.CDLL at every call (in torch 2.9, which the environment
        # pins), and this module keeps the one it was handed, so the C types below are declared on an object only this
        # module holds; a torch whose helper shared one object would carry them into torch's own calls of the driver.
        lib = _get_cuda_library()
        signatures = {
            "cuDeviceGet": [_P(ctypes.c_int), ctypes.c_int],
            "cuDevicePrimaryCtxRetain": [_P(_VOID), ctypes.c_int],
            "cuCtxGetCurrent": [_P(_VOID)],
            "cuCtxSetCurrent": [_VOID],
            "cuModuleLoadData": [_P(_VOID), _VOID],
            "cuModuleGetFunction": [_P(_VOID), _VOID, ctypes.c_char_p],
            "cuModuleUnload": [_VOID],
            "cuLaunchKernel": [_VOID] + [ctypes.c_uint] * 7 + [_VOID, _P(_VOID), _P(_VOID)],
            "cuGetErrorName": [ctypes.c_int, _P(ctypes.c_char_p)],
            "cuGetErrorString": [ctypes.c_int, _P(ctypes.c_char_p)],
        }
        for name, argtypes in signatures.items():
            getattr(lib, name).argtypes = argtypes
            getattr(lib, name).restype = ctypes.c_int
    except (AttributeError, ImportError, OSError) as err:
        raise RuntimeError(f"The CUDA driver could not be loaded as torch finds it: {type(err).__name__}: "
                           f"{err}") from err
    return lib


def _driver_check(result: int, what: str) -> None:
    if result != 0:
        lib = _driver()
        name, text = ctypes.c_char_p(), ctypes.c_char_p()
        lib.cuGetErrorName(result, ctypes.byref(name))
        lib.cuGetErrorString(result, ctypes.byref(text))
        raise RuntimeError(f"CUDA could not {what}: {(name.value or b'error').decode()} "
                           f"({(text.value or b'no description').decode()}).")


_PRIMARY: dict[int, ctypes.c_void_p] = {}


def _primary_context(device: int) -> ctypes.c_void_p:
    """The primary context of ``device``, the one torch computes in, retained once for the life of the process."""
    if device not in _PRIMARY:
        lib = _driver()
        handle, context = ctypes.c_int(), ctypes.c_void_p()
        _driver_check(lib.cuDeviceGet(ctypes.byref(handle), device), f"find the card {device}")
        _driver_check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), handle), "retain the card's context")
        _PRIMARY[device] = context
    return _PRIMARY[device]


@contextlib.contextmanager
def _current(context: ctypes.c_void_p):
    """``context`` current on the calling thread for the block, and the thread's own binding put back after it: none at
    all in a thread that has run nothing on the card."""
    lib = _driver()
    previous = ctypes.c_void_p()
    _driver_check(lib.cuCtxGetCurrent(ctypes.byref(previous)), "read the thread's context")
    if previous.value == context.value:
        yield
        return
    _driver_check(lib.cuCtxSetCurrent(context), "make torch's context current")
    try:
        yield
    finally:
        lib.cuCtxSetCurrent(previous)


@dataclass(frozen=True)
class U32:
    """An unsigned 32-bit word for a kernel's argument (a plain int is passed as a signed one), from 0 to 2^32 - 1."""
    value: int

    def __post_init__(self):
        if isinstance(self.value, bool) or not isinstance(self.value, int) or not 0 <= self.value < 2 ** 32:
            raise ValueError(f"An unsigned 32-bit word is a whole number from 0 to {2 ** 32 - 1}; got {self.value!r}.")


class Function:
    """A kernel loaded on the card, launched as ``fn(grid, block, args)``: ``grid`` the blocks and ``block`` the threads
    a block, each three ints, and ``args`` the kernel's arguments in its order, each a tensor on the kernel's card and
    contiguous (passed as a pointer to its data), an int (a signed 32-bit word), a float (a float32) or ``nvrtc.U32``
    (an unsigned 32-bit word). Before anything is launched it refuses a tensor away from the kernel's card or not
    contiguous, an int past a signed 32-bit word, and anything that is none of the four. It cannot know the kernel's
    parameters, so an argument of another type or size than the parameter in its place (a float64 tensor, a tensor too
    short), or too few or too many arguments, reach the launch: its caller hands it the kernel's own
    (``core.Solvers.fused``). The launch is queued on torch's current stream for the card and returns at once, as
    torch's own kernels do."""

    def __init__(self, name: str, device: int, context: ctypes.c_void_p, function: ctypes.c_void_p):
        self.name = name
        self._device = torch.device("cuda", device)
        self._context = context
        self._function = function

    def _argument(self, position: int, arg):
        if isinstance(arg, torch.Tensor):
            if arg.device != self._device:
                raise ValueError(f"Argument {position} of {self.name} is a tensor on {arg.device}, but the kernel runs "
                                 f"on {self._device} and reads that card's memory alone.")
            if not arg.is_contiguous():
                raise ValueError(f"Argument {position} of {self.name} is a tensor that is not contiguous, but the "
                                 f"kernel reads a tensor's data as one block.")
            return ctypes.c_void_p(arg.data_ptr())
        if isinstance(arg, U32):
            return ctypes.c_uint32(arg.value)
        if isinstance(arg, bool) or not isinstance(arg, (int, float)):
            raise TypeError(f"Argument {position} of {self.name} is {type(arg).__name__}, but a kernel takes a tensor, "
                            f"an int, a float or an unsigned word (nvrtc.U32).")
        if isinstance(arg, int):
            if not -2 ** 31 <= arg < 2 ** 31:
                raise ValueError(f"Argument {position} of {self.name}, {arg}, is past a signed 32-bit int.")
            return ctypes.c_int32(arg)
        return ctypes.c_float(arg)

    def __call__(self, grid: tuple[int, int, int], block: tuple[int, int, int], args: list) -> None:
        values = [self._argument(position, arg) for position, arg in enumerate(args)]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(value) for value in values)) if values else None
        stream = torch.cuda.current_stream(self._device).cuda_stream
        with _current(self._context):
            _driver_check(_driver().cuLaunchKernel(self._function, *grid, *block, 0, ctypes.c_void_p(stream), pointers,
                                                   None), f"launch {self.name}")


def load(ptx: bytes, name: str) -> Function:
    """The kernel ``name`` of ``ptx``, loaded on torch's current card in the context torch computes in."""
    device = torch.cuda.current_device()
    context = _primary_context(device)
    lib = _driver()
    image = ctypes.create_string_buffer(ptx)              # the driver reads PTX as text, ended by a zero byte
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    with _current(context):
        _driver_check(lib.cuModuleLoadData(ctypes.byref(module), ctypes.cast(image, ctypes.c_void_p)),
                      f"load the PTX of {name}")
        result = lib.cuModuleGetFunction(ctypes.byref(function), module, name.encode())
        if result != 0:
            lib.cuModuleUnload(module)
            _driver_check(result, f"find the kernel {name} in its PTX")
    return Function(name, device, context, function)
