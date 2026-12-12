"""The memory planner: how much of a device one simulation may plan to occupy, the cap it learns from out-of-memory
errors, and the few helpers a simulation call recovers with.

WHAT IT ANSWERS. ``sim_memory_budget_elements`` is the budget, in elements of a dtype, that a call plans against: the
free memory the device reports, less its headroom (``config.memory_budget_elements`` at ``_SIM_MEM_FRACTION``), within
the learned cap and the operator's memory limit (``vram_ceiling_gib``). ``peak_sim_elements``, ``largest_segment`` and
``sim_keep_elements`` count what one row of a simulation holds at its peak, so that a front end showing what a batch
costs reads the formula the planner reads. ``is_oom`` says whether a failure, or anything it was raised from, is a
device out-of-memory error; ``short_err`` gives a failure in one line that never raises; ``release_device_memory``
hands back the cuFFT plans and torch's cached blocks, never raising.

THE LEARNED CAP. On Windows the free memory the driver reports is optimistic by roughly the size of the desktop, so
the planner learns the card's real ceiling from outcomes: an allocation of N elements that did not fit caps the budget
at ``_BUDGET_OOM_BACKOFF`` times N (``budget_note_oom``), a running minimum; after ``_BUDGET_RECOVER_AFTER`` clean
units of work the cap is raised by ``_BUDGET_RECOVER_STEP`` (``budget_note_ok``). The state is this process's alone and
is never written anywhere: the right cap depends on what else holds the card now. A unit of work is a whole batch: a
call made inside a tagged training batch (``set_batch_tag``) counts only when it says it is the batch's own
(``batch_level``), so that the steps inside one batch never count as several.

THE ENVIRONMENT. ``PRISM_VRAM_CEILING_GIB`` (``VRAM_CEILING_ENV``) overrides the configuration's memory limit and is
read afresh at every plan; ``PRISM_MEM_LOG_EVERY``, the batches between the memory lines a long training writes, is
read once, when this module is imported (``MEM_LOG_EVERY``). This module imports nothing of the code that trains, so
that every simulation call, the window and the command line reach it alone.
"""
import logging
import math
import os

import torch

from core import config
from core.config import CHUNK_LEN

log = logging.getLogger(__name__)

# Fraction of the available pool one simulation batch may plan to use. Higher than config's default (0.6) because a
# planner counts the major tensors explicitly rather than guessing, and because splitting a simulation costs wall-clock
# time: the guard exists to turn a hard out-of-memory error into a slowdown, so it engages only when a batch genuinely
# will not fit.
_SIM_MEM_FRACTION = 0.85


# ── The LEARNED memory budget ─────────────────────────────────────────────────────────────────────
#
# WHY A LEARNED CAP EXISTS AT ALL: on Windows, the free-memory reading is a lie, and it is the input a plan is made
# from. config.memory_budget_elements reads torch.cuda.mem_get_info(), and under WDDM the OS virtualises VRAM --
# other processes' surfaces are EVICTABLE, so the driver reports them to you as free. Measured at one instant on a
# 16 GB RTX 5070 Ti with an ordinary desktop running (2026-08-10): mem_get_info said 15037 MiB free while nvidia-smi
# said 5814 MiB. Optimistic by 9.2 GiB, which is exactly the desktop.
#
# The planner then green-lights a batch the driver can only satisfy by EVICTING the browser, and returns
# cudaErrorMemoryAllocation only when eviction cannot keep up -- which is why that failure arrives as a raw driver
# AcceleratorError rather than torch.OutOfMemoryError, and why it lands hours into a run rather than immediately. No
# amount of tuning _SIM_MEM_FRACTION fixes a wrong input.
#
# So: stop treating the reading as authoritative and learn the real ceiling from OUTCOMES. AIMD, on the budget in
# ELEMENTS rather than on the batch width -- width is the wrong variable, because whether a batch fits is width x
# GEOMETRY and the plan already handles geometry (a 2048-row batch at n_fine=40k fits comfortably; the same width at
# 283k does not). Adapting width would fight the plan and oscillate; adapting its budget composes with it.
#
# Deliberately process-local and NOT persisted: the right cap depends on what else is on the card right now, which is
# a property of this run, not of the machine.
_BUDGET_CAP_ELEMENTS = None          # None = no learned cap yet; trust memory_budget_elements alone
_BUDGET_OOM_BACKOFF = 0.8            # on an OOM at N elements, cap to 0.8*N -- we KNOW N did not fit
_BUDGET_RECOVER_AFTER = 32           # consecutive clean batches before probing upward again
_BUDGET_RECOVER_STEP = 1.1           # ...and how far. Additive-ish increase, multiplicative decrease.
_budget_clean_runs = 0


def _budget_cap() -> float:
    """The learned element cap, or +inf before anything has failed."""
    return math.inf if _BUDGET_CAP_ELEMENTS is None else _BUDGET_CAP_ELEMENTS


def learned_cap() -> int | None:
    """The learned element cap, or None before anything has failed: what a memory line reports as the cap."""
    return _BUDGET_CAP_ELEMENTS


def budget_note_oom(elements: int) -> None:
    """Record that an allocation of ``elements`` did NOT fit, and tighten the cap below it."""
    global _BUDGET_CAP_ELEMENTS, _budget_clean_runs
    _budget_clean_runs = 0
    if elements <= 0:
        return
    cap = int(elements * _BUDGET_OOM_BACKOFF)
    _BUDGET_CAP_ELEMENTS = cap if _BUDGET_CAP_ELEMENTS is None else min(_BUDGET_CAP_ELEMENTS, cap)


def budget_note_ok(*, batch_level: bool = False) -> None:
    """Record a clean unit of work; after enough of them, probe the cap upward.

    The recovery half matters as much as the backoff: a desktop that was holding 6 GB when the first OOM landed may
    have closed a browser since, and without this the run would stay throttled to that moment for days. It probes
    multiplicatively but is re-clamped by memory_budget_elements on every plan, so it can never climb past what the
    (optimistic) reading allows anyway -- the cap only ever makes the plan MORE conservative than that reading, never
    less.

    THE UNIT IS THE TRAINING BATCH, NOT THE SIMULATION CALL: one batch of a training may make several simulation calls,
    and counting calls probed the cap upward every few batches instead of every _BUDGET_RECOVER_AFTER=32 -- the 0.8x
    backoff unwound in a few batches and the throttle never held, which is why a busy card produced repeated OOMs
    instead of settling into a slower surviving state. Hence: inside a tagged training batch (``set_batch_tag``) only
    the batch-level call counts, one per completed batch. Outside one the tag is "" and every call counts -- those
    callers have no batch to speak of.
    """
    global _BUDGET_CAP_ELEMENTS, _budget_clean_runs
    if _BATCH_TAG and not batch_level:
        return                   # inside a training batch: the batch tail does the accounting
    if _BUDGET_CAP_ELEMENTS is None:
        return
    _budget_clean_runs += 1
    if _budget_clean_runs >= _BUDGET_RECOVER_AFTER:
        _budget_clean_runs = 0
        _BUDGET_CAP_ELEMENTS = int(_BUDGET_CAP_ELEMENTS * _BUDGET_RECOVER_STEP)


# ── Where are we? ─────────────────────────────────────────────────────────────────────────────────
# The window's log shows warnings and failures without tracebacks, and a retrain once died with a bare "CUDA error:
# out of memory" that could not be placed beyond "inside the per-batch loop". One string per batch removes that class
# of forensics. A module global rather than a parameter because the consumers (the recovery notes) have no business
# taking a batch index; single-writer by construction (one training at a time per process), and its consumers are log
# strings and the unit of work above.
_BATCH_TAG = ""


def batch_tag() -> str:
    """The training batch being generated, or a neutral label outside one."""
    return _BATCH_TAG or "simulation"


def set_batch_tag(tag: str) -> None:
    """Name the training batch being generated, or "" once none is: the batch the recovery notes name, and inside
    which only a batch-level clean unit counts (``budget_note_ok``)."""
    global _BATCH_TAG
    _BATCH_TAG = str(tag)


# 21 lines over a 5000-batch run. PRISM_MEM_LOG_EVERY overrides it for a diagnostic run: when a run is dying at batch
# 93, a line every 250 batches has told you nothing at all. Read once, here, at import.
_MEM_LOG_DEFAULT = 250


def _mem_log_every(raw: str | None) -> int:
    """The batches between memory lines that the variable's text ``raw`` sets: a whole number of at least 1.

    Unset or blank is the default. Anything else -- a word, 0, a negative, a fraction -- is taken as unset and said
    in one warning, never raised: this is read as the module is imported, where a word stopped the program loading,
    and a 0 divided by zero at the second batch.
    """
    if raw is None or not raw.strip():
        return _MEM_LOG_DEFAULT
    try:
        every = int(raw)
    except ValueError:
        every = 0
    if every >= 1:
        return every
    log.warning(f"PRISM_MEM_LOG_EVERY={raw!r} is not a whole number of at least 1; ignoring it and writing a "
                f"memory line every {_MEM_LOG_DEFAULT} batches")
    return _MEM_LOG_DEFAULT


#: The batches between the memory lines a long training writes, from PRISM_MEM_LOG_EVERY as it stood when this module
#: was imported.
MEM_LOG_EVERY = _mem_log_every(os.environ.get("PRISM_MEM_LOG_EVERY"))


def is_oom(err: BaseException) -> bool:
    """Is this failure -- or anything it was raised FROM -- a device out-of-memory?

    THREE FORMS ARRIVE HERE AND THEY ARE NOT ONE CLASS:
      * ``torch.OutOfMemoryError``  -- PyTorch's caching allocator could not serve a request.
      * ``torch.AcceleratorError``  -- a RAW driver cudaErrorMemoryAllocation, from an allocation PyTorch does not own
        (a cuFFT plan, a cuBLAS workspace, the allocator's own cudaMalloc for a new segment) or, on Windows/WDDM, a
        lost eviction race against the desktop.
      * either of the above wrapped in another error (a simulation's own, chained to its cause), which is how anything
        raised inside a simulator reaches its caller.

    ``torch.OutOfMemoryError`` and ``torch.AcceleratorError`` both derive DIRECTLY from RuntimeError and neither
    subclasses the other, so no single isinstance() covers both -- hence the message test as well as the type test.
    Being loose is the SAFE direction here: the only thing a caller does with a True is retry smaller, which costs a
    little wall-clock on a false positive, whereas a false negative costs the whole run. ``seen`` guards a cause cycle,
    which would otherwise hang.
    """
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if isinstance(err, torch.OutOfMemoryError):
            return True
        if "out of memory" in str(err).lower():
            return True
        err = err.__cause__ or err.__context__
    return False


def release_device_memory(device: torch.device, *, plans: bool = True) -> None:
    """Hand back what is reclaimable on ``device``: the cuFFT plan cache (unless ``plans`` is False), then torch's
    cached blocks. BEST EFFORT: this function NEVER raises.

    WHY THE GUARD EXISTS. A retrain once died with a raw ``AcceleratorError: CUDA error: out of memory`` raised BY
    ``torch.cuda.empty_cache()`` inside its out-of-memory recovery -- the error was caught correctly and the run was
    killed by its own recovery. A release that cannot free anything is INFORMATION, not a reason to abandon a long run.
    ``except Exception``, NEVER ``BaseException``: a cooperative cancel derives from BaseException precisely so that it
    sails through handlers like this one.

    TWO RESOURCES, TWO GUARDS, because they fail independently: the cuFFT plan cache, which lives OUTSIDE the caching
    allocator so that ``empty_cache`` cannot touch it, cleared first; then the allocator's cached-but-unused segments,
    last, so that what the clear lets go is in what it returns. Each runs inside its guard, the lookup of the plan
    cache included: on a process whose card cannot be reached that lookup itself raises. A hot loop that reuses its
    plans from one sub-batch to the next passes ``plans=False``: clearing them there would destroy the reuse the loop
    exists to get.

    CALL IT OUTSIDE THE ``except`` BLOCK, always. While the caught error is still bound its traceback owns the frames of
    the failed attempt, which own their tensors, so releasing there frees nothing.
    """
    if device.type != "cuda":
        return

    def _try(fn, what):
        try:
            fn()
        except Exception as e:               # noqa: BLE001 -- see the docstring
            log.warning(f"{batch_tag()}: {what} failed during recovery and was ignored ({short_err(e, 120)})")

    if plans:
        _try(lambda: torch.backends.cuda.cufft_plan_cache.clear(), "cuFFT plan-cache clear")
    _try(torch.cuda.empty_cache, "empty_cache()")


def short_err(err: BaseException, limit: int = 200) -> str:
    """``"TypeName: first line of the message"``, safely, for a log line.

    ``str(err).splitlines()[0]`` RAISES IndexError ON AN EMPTY MESSAGE, because "".splitlines() is [] rather than [""].
    That is not hypothetical here: ``is_oom`` returns True on the TYPE test alone (torch.OutOfMemoryError), so a
    zero-message out-of-memory error reaches the recovery notes -- where an IndexError would REPLACE the out-of-memory
    error with a confusing traceback from inside the handler, and where ``release_device_memory``'s own error path would
    break its "never raises" contract.
    """
    # THE REGRESS STOPS HERE. This function is called from inside the `except` clause of every best-effort guard, so
    # if IT can raise, all of them can. `str(err)` is not free: an exception whose __str__ raises (or whose args hold
    # an object with a broken __repr__) takes the guard down with it. So this one has no error path of its own: it is
    # total, and the type name is always available without touching the payload.
    try:
        text = str(err)
    except Exception:                        # noqa: BLE001 -- see above
        return type(err).__name__
    lines = text.splitlines()
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:limit]}" if first else type(err).__name__


def sim_keep_elements(n_fine: int, steady_idx: int, n_out: int) -> int:
    """Elements ONE simulated row keeps until its simulation returns: the post-transient output copy."""
    return n_out * max(0, n_fine - steady_idx)


def largest_segment(n_fine: int, steady_idx: int) -> int:
    """Rows of the largest segment the solver integrates in one go, in a run of ``n_fine`` fine points whose first
    ``steady_idx`` steps are the settling: the recorded part is cut into segments of at most CHUNK_LEN steps, but the
    settling is one segment of ``steady_idx + 1`` rows however long it is (``FrameClock.segments``), so whichever of
    the two is the larger, neither more than the run's points. Counting CHUNK_LEN alone would plan a settling longer
    than it -- 200,000 steps, on a box whose time scales are in seconds -- as a smaller buffer than it is."""
    return max(min(n_fine, CHUNK_LEN), min(n_fine, steady_idx + 1))


def peak_sim_elements(batch_size: int, n_fine: int, steady_idx: int, n_vars: int, n_ch: int,
                      n_out: int) -> int:
    """Device elements a simulation batch holds at its PEAK, for one geometry.

    PUBLIC because a front-end that wants to show a user what a batch costs must read the same formula the planner
    does. A second copy in the window would drift from the planner the first time either is tuned, and a display that
    reassures you about a number the planner does not use is worse than no display.

    The (n_vars, T) solution buffer and the (n_ch, T) drive are live throughout. The solver's (seg, n_vars) buffer,
    ``seg`` its largest segment (``largest_segment``), and the (n_out, T - steady_idx) copy are NOT concurrent with each
    other -- the copy is taken after the last segment is released -- so the peak takes their max, not their sum.
    Summing over-counts by ~20% at the training geometry.
    """
    seg = largest_segment(n_fine, steady_idx)
    return (n_vars * n_fine + n_ch * n_fine
            + max(n_vars * seg, sim_keep_elements(n_fine, steady_idx, n_out))) * batch_size


VRAM_CEILING_ENV = "PRISM_VRAM_CEILING_GIB"


def vram_ceiling_from_text(raw: str) -> float | None:
    """The ceiling in GiB that the variable's text ``raw`` sets, 0 for none (0 and a negative mean no limit); None
    when the text holds no number the planner can plan with: a blank or a word, an infinity or a NaN, or so many GiB
    that their count of bytes is not finite, which the plan's arithmetic cannot turn into a whole number of bytes.

    The one reading of the variable: the planner's here, and the window's when it says what is in force. The rule is
    the window's field's own for a limit typed there. A NaN is caught before the ``max``, since ``max(0.0, nan)`` is
    0.0 and would read it as no limit.
    """
    try:
        gib = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(gib) or not math.isfinite(max(0.0, gib) * 2 ** 30):
        return None
    return max(0.0, gib)


def vram_ceiling_gib() -> float:
    """The hard per-batch VRAM ceiling in GiB: the env override when it holds a number
    (``vram_ceiling_from_text``), else the config constant.

    0 means off. See sim_memory_budget_elements for what it does and does not buy. The constant is taken as written,
    not held to the variable's rule: only a value that is no number at all is caught below, so an infinity or a NaN
    that a hand edit of ``core/config.py`` puts there is not (a NaN reads as no limit, and an infinity reaches the
    plan's arithmetic, which cannot count it in bytes).
    """
    raw = os.environ.get(VRAM_CEILING_ENV)
    if raw is not None and raw.strip():
        gib = vram_ceiling_from_text(raw)
        if gib is not None:
            return gib
        log.warning(f"{VRAM_CEILING_ENV}={raw!r} is not a number; ignoring it and using "
                    f"config.SIM_VRAM_CEILING_GIB instead")
    # Guarded for the same reason as the env branch: this runs inside the PLANNER, on every batch, and a config.py
    # edited to a non-numeric value would otherwise raise there rather than at the point of the mistake.
    try:
        return max(0.0, float(getattr(config, "SIM_VRAM_CEILING_GIB", 0.0) or 0.0))
    except (TypeError, ValueError):
        log.warning(f"config.SIM_VRAM_CEILING_GIB is not a number; treating the ceiling as off")
        return 0.0


def sim_memory_budget_elements(device: torch.device, dtype: torch.dtype) -> int:
    """The element budget a simulation plans against -- free-memory reading, the 0.85 headroom fraction, and the
    LEARNED cap, all folded in.

    Public for the same reason as `peak_sim_elements`: a front-end showing "will this fit?" must compare against the
    planner's budget, not against a raw `mem_get_info` reading. That reading still overstates free VRAM on Windows by
    roughly the size of the desktop (measured 15037 MiB against nvidia-smi's 5814), which is why the learned cap exists
    -- so treat anything derived from this as an UPPER bound on what is really available.

    THREE TERMS, AND EACH ANSWERS A DIFFERENT QUESTION. The reading says what the driver claims is free (optimistic).
    The LEARNED cap says what has actually failed (reactive -- it can only know after something died). The CEILING
    says what the OPERATOR knows in advance: on a day the desktop will be busy, it makes the planner split from the
    first batch rather than discover the ceiling hours in. Read live off the module, never imported: ``from .config
    import NAME`` binds at import, so an importer would never see a per-run assignment to config.SIM_VRAM_CEILING_GIB.

    THE CEILING NEEDS HEADROOM TO CAP TO, and it is not a substitute for freeing VRAM. What it buys is stopping a run
    that HAS headroom from silently spilling into WDDM's shared-memory pool, where a batch does not fail -- it pages,
    at up to a 9x wall-clock penalty (measured 2026-08-27: 21.67 GiB completed on this 15.92 GiB card). Free the memory
    first, then set this to about (nvidia-smi free) - 1 GiB.

    ``PRISM_VRAM_CEILING_GIB`` overrides the config constant, so a single run can be throttled without editing a
    tracked file -- read live from the environment on every batch plan (unlike ``PRISM_MEM_LOG_EVERY``, which is read
    once, when this module is imported). A value that holds no number it can plan with (a word, an infinity, a NaN,
    more GiB than can be counted in bytes) is ignored with a note rather than crashing a long run on a typo.
    """
    budget = min(config.memory_budget_elements(device, dtype, _SIM_MEM_FRACTION), _budget_cap())
    ceiling_gib = vram_ceiling_gib()
    if ceiling_gib > 0:
        bytes_per_elem = 4 if dtype == torch.float32 else 8
        budget = min(budget, int(ceiling_gib * 2 ** 30) // bytes_per_elem)
    return budget
