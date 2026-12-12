"""
Configuration constants, device detection, and data carriers for the SBI pipeline.
"""
import os
from dataclasses import dataclass

from functools import lru_cache
from pathlib import Path, PurePosixPath

import torch

# === CACHING-ALLOCATOR POLICY ===
# MEASURED 2026-08-28, on the real chi training loop at run_size=2048: this recovers ~6 GiB of usable
# VRAM on a 16 GiB card, and it is the difference between a run that survives and one that wedges.
#
# THE PROBLEM. `n_fine` swings from a median ~40k to a p99 ~283k, so consecutive training batches ask
# the allocator for wildly different large blocks. One big batch carves segments that later small
# batches cannot reuse, and `empty_cache()` can only return a segment that is ENTIRELY free -- a
# single live block pins the whole thing. Measured over 21 batches with PRISM_MEM_LOG_EVERY=1:
#
#     batch   peak allocated   peak reserved   free VRAM
#     b8           8.50 GiB        8.66 GiB     8.14 GiB   <- the big batch carves the segments
#     b14          0.67 GiB        6.39 GiB     8.14 GiB
#     b21          0.37 GiB        6.39 GiB     8.14 GiB   <- 6.39 GiB held to serve 0.37 GiB
#
# The reserved floor never came back down, and free VRAM never recovered past 8.14 GiB. That is what
# left a stuck run holding 15310 MB of a 16303 MB card while every other process on the machine held
# ~270 MB combined -- it was waiting for memory it was sitting on.
#
# THE FIX, and the same 21 batches with it: free VRAM holds at 14.10 GiB for the whole run, and
# reserved tracks the load instead of a floor (b21: 0.73 GiB against 6.39). `roundup_power2_divisions`
# collapses that continuum of block sizes onto a handful, so segments are reusable across batches;
# `garbage_collection_threshold` makes the allocator reclaim proactively rather than only when an
# allocation is already failing.
#
# ⚠ THE VARIABLE NAME IS A TRAP, and the deprecation warning is wrong on this build (torch
# 2.9.0+cu130). `PYTORCH_ALLOC_CONF` -- the name torch TELLS you to use -- is SILENTLY IGNORED here:
# an unrecognised option inside it raises nothing at all. `PYTORCH_CUDA_ALLOC_CONF` is the one that
# is actually parsed (an unrecognised option raises `Unrecognized CachingAllocator option`), while
# printing "PYTORCH_CUDA_ALLOC_CONF is deprecated, use PYTORCH_ALLOC_CONF instead". Verify with an
# invalid value before believing any future experiment on either name; an hour was lost to a
# "negative result" that was really a no-op.
#
# NOT `expandable_segments`, which would be the ideal fix and is a measured no-op on this Windows
# build (measured): it needs CUDA's VMM API, which cu130-on-Windows does not
# expose. These two options are pure allocator POLICY and are not platform-gated.
#
# SET HERE rather than in run.bat so the command-line tool, the window and the tests all get it.
# Safe this late: the config is parsed at the FIRST CUDA ALLOCATION, not at `import torch` -- verified
# by setting an invalid value after importing torch and watching it still raise. `setdefault`, so
# anything the operator exports wins.
PYTORCH_ALLOC_CONF_ENV = "PYTORCH_CUDA_ALLOC_CONF"     # NOT PYTORCH_ALLOC_CONF -- see above
PYTORCH_ALLOC_CONF_DEFAULT = "roundup_power2_divisions:8,garbage_collection_threshold:0.6"
os.environ.setdefault(PYTORCH_ALLOC_CONF_ENV, PYTORCH_ALLOC_CONF_DEFAULT)

# === DEVICE DETECTION ===
@dataclass
class DeviceConfig:
    """Hardware configuration: device, dtype, and batch size."""
    device: torch.device
    dtype: torch.dtype
    batch_size: int

def detect_device() -> DeviceConfig:
    """Detect the best available compute device and set dtype / batch size accordingly."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        major, minor = torch.cuda.get_device_properties(dev).major, torch.cuda.get_device_properties(dev).minor
        if (major, minor) < (8, 0):
            dev = torch.device("cpu")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    dtype = torch.float32

    if dev.type == "cuda" and dtype == torch.float32:
        batch_size = 2 ** 11
    elif dev.type == "cuda" and dtype == torch.float64:
        batch_size = 2 ** 10
    else:
        batch_size = 2 ** 6

    return DeviceConfig(device=dev, dtype=dtype, batch_size=batch_size)


def cpu_device() -> DeviceConfig:
    """
    Force a CPU DeviceConfig.

    Used by the FDT and parameter-sweep branches. Their Euler-Maruyama solver is a
    sequential Python time loop over small ensembles (M ~ 256, state dim 3-5), so
    each step is a handful of tiny tensor ops. On GPU this is kernel-launch-bound
    (per-step time is ~constant regardless of M) and benchmarks ~3.4x SLOWER than
    CPU at M=256; the CPU<->GPU crossover is near M ~ 4096, far above FDT ensemble
    sizes. SBI (large batch_size, huge simulation volume) is left on detect_device().
    """
    return DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=2 ** 6)


# Fraction of currently-FREE device memory a single simulation batch may plan to occupy. The rest
# absorbs PyTorch internals, allocator fragmentation, and the intermediates that are not counted in
# the caller's per-sample estimate.
CUDA_MEM_FRACTION = 0.6


def memory_budget_elements(device: torch.device, dtype: torch.dtype,
                           fraction: float = CUDA_MEM_FRACTION) -> int:
    """
    How many tensor ELEMENTS one batch may plan to hold on ``device``.

    On CUDA this reads the actually-free memory, so it adapts to whatever else is resident -- which
    matters on a desktop GPU where the compositor and browsers can hold 1-2 GB. CPU/MPS get fixed
    conservative caps.

    Originally FDT-only (core/FDT/campaigns.py); lifted here because the SBI path needs the same
    budget and was instead relying on CHUNK_LEN / N_ND_MAX, which are batch-size-blind STEP counts
    and so cannot bound bytes at all.
    """
    bytes_per_elem = 4 if dtype == torch.float32 else 8
    if device.type == "cuda":
        # EVERY READ HERE IS A DRIVER CALL AND EVERY ONE CAN FAIL on a card that is already refusing
        # service -- which is exactly when this runs, because each OOM retry re-enters _max_sim_batch
        # to re-plan. pipeline._free_gib_note guards the identical mem_get_info call for the same
        # reason; this one was bare, so a failed reading killed the run instead of producing a
        # conservative plan. Falling back to the CPU cap is the safe direction: it makes the planner
        # split more, which costs wall-clock and cannot lose data.
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            # mem_get_info reports the DRIVER's view, in which every block PyTorch has cached counts
            # as used -- even the ones it has already freed and will hand straight back. Add that
            # reusable pool back, or the budget collapses as soon as the caching allocator has warmed
            # up, and a loop that re-plans against it degenerates to a batch of one (looks hung).
            reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            budget_bytes = int((free_bytes + max(0, reusable)) * fraction)
        except Exception:                    # noqa: BLE001 -- see above
            budget_bytes = 1 * 1024 ** 3     # a deliberately small, always-safe plan
    elif device.type == "cpu":
        budget_bytes = 4 * 1024 ** 3   # 4 GB conservative cap for CPU
    else:
        budget_bytes = 1 * 1024 ** 3   # 1 GB for MPS / other
    return max(1, budget_bytes // bytes_per_elem)


# Hard ceiling, in GiB, on what ONE simulation batch may plan to hold on the GPU. 0 = off, which is
# the historical behaviour: trust memory_budget_elements' reading and let the memory planner's learned cap
# tighten it after the fact.
#
# WHY A MANUAL CEILING EXISTS ALONGSIDE A LEARNED ONE. The learned cap (memory._BUDGET_CAP_ELEMENTS)
# is REACTIVE: it only tightens once something has already failed, and on a card shared with a
# Windows desktop the first failure can land hours into a multi-day run. mem_get_info cannot warn it
# in advance, because under WDDM other processes' surfaces are evictable and get reported to you as
# free -- measured 15037 MiB reported against nvidia-smi's 5814 on this machine. This knob
# is the PROACTIVE half: on a day you know the desktop will be busy, state the real budget up front
# and the planner splits from batch 0 instead of discovering it the hard way.
#
# Set it to roughly (what nvidia-smi reports free) - 1 GiB for the CUDA context. Costs wall-clock --
# splitting is k x time on the batches it touches -- and buys a run that does not die.
#
# READ LIVE via `config.SIM_VRAM_CEILING_GIB`, never `from .config import SIM_VRAM_CEILING_GIB`:
# an imported name is a SNAPSHOT and assigning to it later is a silent no-op.
#
# DELIBERATELY NOT PART OF THE TRAINING CHECKPOINT IDENTITY. It changes the memory PLAN, not the
# rows: a split batch is row-aligned and produces the same training distribution. Putting it in the
# identity digest would rename the checkpoint directory every time the knob moved, and a resumable
# multi-day run would silently restart from zero -- the exact failure that orphaned 884 batches on
# 2026-08-27.
# Override for one run without editing this file: PRISM_VRAM_CEILING_GIB=6.5 (the planner reads it
# live from the environment via memory.vram_ceiling_gib, on every batch plan -- unlike
# PRISM_MEM_LOG_EVERY, which is read once, when core.SBI.memory is imported).
SIM_VRAM_CEILING_GIB = 0.0


# === PATHS ===
# Inputs (the hand-edited files, one folder for each model) live at <repo-root>/Resources, resolved
# from THIS FILE'S location -- never from the working directory, which used to decide it and moved
# the store with whatever directory the app was launched from. PRISM_RESOURCES overrides.
REPO_ROOT = Path(__file__).resolve().parent.parent
RESOURCES_ROOT = Path(os.environ.get("PRISM_RESOURCES") or (REPO_ROOT / "Resources"))
# The folder of every model's folder. Each model's inputs are in Resources/Models/<model>/, the folder
# named for the model in lower case: its model file (a model of one's own; the built-ins have none),
# units.txt, and the folders bounds/, cells/, plans/ and experiments/. The functions below name them
# and read MODELS_PATH when they are called, so a test moves every input by rebinding this one name.
MODELS_PATH = RESOURCES_ROOT / "Models"


def model_folder(model) -> Path:
    """The folder of every input of ``model``: under MODELS_PATH, named for the model in lower case."""
    return MODELS_PATH / str(model).lower()


def bounds_folder(model) -> Path:
    """The folder of ``model``'s bounds files."""
    return model_folder(model) / "bounds"


def cells_folder(model) -> Path:
    """The folder of ``model``'s cell files."""
    return model_folder(model) / "cells"


def units_file(model) -> Path:
    """``model``'s units file."""
    return model_folder(model) / "units.txt"


def plans_folder(model) -> Path:
    """The folder of ``model``'s run plans."""
    return model_folder(model) / "plans"


def experiments_folder(model) -> Path:
    """The folder of ``model``'s experiment files."""
    return model_folder(model) / "experiments"


def bench_experiments_folder(model) -> Path:
    """The folder of ``model``'s bench experiments, each written from a table of bench recordings
    (``experiments.bench_experiment``): inside its folder of experiments, named as ``experiments.BENCH_FOLDER``
    names it, so that a listing of that folder's own files reads none of them."""
    return experiments_folder(model) / "bench"


def model_file(name) -> Path:
    """The model file of the model of one's own ``name``: in its folder, named for the model in capitals."""
    return model_folder(name) / f"{str(name).upper()}.json"


#: The folder each kind of input stood in before every model's inputs moved into the model's own folder, each holding
#: one folder for each model, and the folder of that kind in a model's folder now.
_EARLIER_FOLDERS = {"Bounds": "bounds", "Cells": "cells", "Plans": "plans"}


def resolve_recorded(path: str) -> Path:
    """The file a record names by ``path``, where it is now. A record names an input by its path relative to
    RESOURCES_ROOT, and one written before every model's inputs moved into the model's own folder names it where it
    stood then: ``Bounds/<model>/<file>`` is now ``Models/<model>/bounds/<file>``, and likewise a cell under
    ``Cells/`` and a plan under ``Plans/``; ``Units/<model>/units.txt`` is ``Models/<model>/units.txt``; and
    ``Models/<NAME>.json`` is ``Models/<name>/<NAME>.json``. Read so, an earlier record's hashes are compared with the
    file it was made from. A path of the layout of now, and any other, is joined onto RESOURCES_ROOT as a record's
    paths always were, an absolute one staying itself. Either separator is read."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    if len(parts) > 2 and parts[0] in _EARLIER_FOLDERS:
        moved = ("Models", parts[1], _EARLIER_FOLDERS[parts[0]], *parts[2:])
    elif len(parts) == 3 and parts[0] == "Units" and parts[2] == "units.txt":
        moved = ("Models", parts[1], parts[2])
    elif len(parts) == 2 and parts[0] == "Models" and PurePosixPath(parts[1]).suffix.lower() == ".json":
        moved = ("Models", PurePosixPath(parts[1]).stem.lower(), parts[1])
    else:
        return RESOURCES_ROOT / path
    return RESOURCES_ROOT.joinpath(*moved)


def artifacts_root() -> Path:
    """Where generated artifacts live: PRISM_ARTIFACTS, else <repo-root>/Artifacts. A FUNCTION, read
    at every call, so a test or a script can point one process at a sandbox without rebinding
    module names (the `from .config import X` snapshot trap)."""
    return Path(os.environ.get("PRISM_ARTIFACTS") or (REPO_ROOT / "Artifacts"))


# === PARAMETER LABELS (for plotting) ===
HOPF_LABELS = [r"$\mu$", r"$\beta$", r"$\sigma_x$", r"$\sigma_y$"]
BP_LABELS = [r"$\tau_{hb}$", r"$\tau_m$", r"$\tau_{gs}$", r"$\tau_t$",
             r"$C_{min}$", r"$S_{min}$", r"$S_{max}$", r"$Ca^2_m$", r"$Ca^2_{gs}$",
             r"$U_{gs,\ max}$", r"$\Delta G$", r"$k_{gs, \text{ ratio}}$",
             r"$\chi_{hb}$", r"$\chi_a$", r"$x_c$", r"$\eta_{hb}$", r"$\eta_{a}$"]
NADROWSKI_LABELS = [r"$\kappa$", r"$\tilde{\lambda}$", r"$\varphi$", r"$\tilde{\tau}$", r"$\tilde{\tau}_c$",
                    r"$S$", r"$\Delta \tilde{G}$", r"$\beta$", r"$N$", r"$\tilde{T}$"]

VALID_MODELS = ["BP", "NADROWSKI", "HOPF"]
VALID_LABELS = [BP_LABELS, NADROWSKI_LABELS, HOPF_LABELS]

# === FORCING PARAMETER UNITS (single source of truth) ===
# SI unit per forcing-parameter name, used to convert an experimenter's values into cell-file units.
# "Hz" is SPECIAL-CASED at the conversion site: a drive frequency is INVERSE CELL TIME by construction
# (forcing.py evaluates sin(2*pi*freq*t_dim) with t_dim in cell time units), so it converts via
# SimConfig.freq_si_to_cell -- never by matching a declared frequency token, which resolves to 1.0
# against an `ms` cell. None = dimensionless (phase, in radians).
# The display map is DERIVED from this one so the prompt/label hints can never drift from the
# authoritative conversion table (they were separately maintained and had already started to).
FORCING_SI_UNITS = {"amp": "N", "amp_y": "N", "freq": "Hz", "phase": None, "offset": "N"}
FORCING_DISPLAY_UNITS = {n: ("rad" if u is None else u) for n, u in FORCING_SI_UNITS.items()}

# === ENSEMBLE CONSTANTS ===
UNIQUE_FREQS = 2 ** 6
K_B = 1.380649e-23  # m^2 kg s^-2 K^-1

# === EXPERIMENTAL CONSTANTS (in seconds, converted to cell file units during setup) ===
DT_EXP_S = 1e-3        # 1000 FPS camera frame interval
T_MIN_EXP_S = 1.0      # shortest expected recording (1 s)
T_MAX_EXP_S = 60.0     # longest expected recording (1 min)

# === SIMULATION COST CONSTANTS ===
# CUDA Graphs for the Euler-Maruyama step loop. ~88% of solver wall-clock was CPU kernel-LAUNCH
# overhead: measured on the real Nadrowski step, 54.87 us/step eager against 6.65 us/step replayed
# from a captured graph at batch 2048 (8.25x), 7.80x at 8192. The solver is the whole run -- training
# generation alone is ~97% of a production retrain -- so this is the single largest lever in the
# project. Read LIVE via `config.SOLVER_CUDA_GRAPHS` (never `from .config import`, which snapshots),
# so a test or a debugging session can turn it off in-process.
#
# Set False to force the eager TorchScript loop. Behaviour is otherwise identical; the graph path
# falls back to eager on its own if capture fails for any reason.
SOLVER_CUDA_GRAPHS = True
SOLVER_GRAPH_CHUNK = 50     # Euler steps captured per graph. Amortises replay overhead without
                            # making the captured region large enough to matter for memory: the
                            # static output block is (CHUNK, batch, d) = ~1.2 MB at batch 2048.
SOLVER_GRAPH_CACHE_MAX = 8  # distinct (step, shape, dt) graphs kept alive. The pipeline uses one
                            # width plus the OOM halving ladder, so ~5 in practice. Graph memory
                            # lives in a PRIVATE pool that torch.cuda.empty_cache() cannot reclaim,
                            # which is why this is bounded rather than unlimited.
CHUNK_LEN = 100_000    # fine integration steps per segment (per-chunk memory cap)
N_ND_MAX = 300_000     # max total fine integration steps per batch (pre-filter ceiling)
PPC_BIN_SIZE = 50      # samples per mini-batch for posterior-predictive-check simulation
# --- SBC calibration batching -------------------------------------------------------------------
# These two are INDEPENDENT knobs and it matters which one you turn.
#
# The SDE solver is a kernel-launch-bound sequential time loop, so a batch of 10 and a batch of 256
# cost the SAME wall-clock. Calibration cost is therefore driven by the NUMBER OF BATCHES, not the
# number of samples:   sim cost  ~  CAL_N_SCALES x (1 + K in chi mode)
#                      samples   =  CAL_N_SCALES x cal_run_size      (run_size is nearly free)
#                      SBC cost  ~  n_cal                            (run_sbc draws + check_sbc C2ST)
#
# CAL_N_SCALES is also the (t_scale, T) DIVERSITY count: gen_training_data draws one Sobol pair per
# batch and OVERRIDES t_scale to it for every row, so all rows in a batch share one t_scale truth and
# their SBC ranks are not independent. t_scale's effective sample size is CAL_N_SCALES, NOT n_cal.
# Lowering it buys wall-clock at the direct expense of the parameter chi(omega) mode exists to pin.
#
# Defaults below reproduce the historical behaviour EXACTLY at SBC_N_CAL=2000 (200 pairs x 10), so
# results stay comparable with the keeper posterior's K=10 x n_cal=2000 characterization. To spend
# the free GPU capacity, raise SBC_N_CAL and leave CAL_N_SCALES alone (200 x 64 = 12800 samples costs
# the same simulation time as today, only more downstream SBC). To make a chi-mode validate tractable
# -- it pays CAL_N_SCALES x (K+1) simulations, ~7x at K=6 -- lower CAL_N_SCALES and say so in the
# write-up, because that is a different measurement, not a faster one.
CAL_N_SCALES = 200     # (t_scale, T) pairs per calibration set == number of batches == sim cost
CAL_RUN_SIZE = 10      # FLOOR on samples per pair (the historical fixed value)
CAL_RUN_SIZE_MAX = 256 # ceiling on samples per pair; the solver is flat in batch size up to ~2048
SBC_N_CAL = 2000       # calibration datasets for SBC in validate(). n_cal=1000 was under-powered:
                       # the K=10 repeat study (`python -m core sbc --repeats 10`) showed mild marginal
                       # miscalibration only surfaces reliably at n_cal>=2000 (KS power grows with n_cal).
TRAINING_NUM_RUNS = 5000  # number of (t_scale_k, T_k) batches per training round (data budget)
TARP_NUM_BINS = 30     # bins of the calibration's joint coverage test (TARP), FIXED. Part of the verdict
                       # rule, not a knob: its KS p-value compares the binned coverage curve with the
                       # diagonal point by point, so more bins make the same miscalibration fail harder.
                       # sbi 0.26's own default grows with the set (n // 10: 200 bins at n_cal 2000, and 0,
                       # a crash, below ten datasets), which would tie the pass mark to n_cal.

# --- Training-data checkpointing ------------------------------------------------------------------
# Write a resumable checkpoint every N training batches; 0 disables it entirely.
#
# Deliberately NOT sharing memory.MEM_LOG_EVERY (250). That one is a DISPLAY volume, tuned to give
# ~21 [mem] lines over a 5000-batch run; tying durability to it means a later decision to log less
# often silently multiplies the crash-loss window. Two meanings, two knobs.
#
# The cost model at 2048 rows per batch, chi width 122 (+13 latent targets):
#     per checkpoint   50 x 2048 x 135 x 4 B          ~=  55 MB written, well under 1 s on NVMe
#     overhead         against 50 batches x ~20 s     ~=  under 0.1 % of wall-clock
#     expected loss    half an interval on a crash    ~=  8 minutes of simulation
#     whole run        100 checkpoints                ~=  5.2 GiB on disk
# Anything from 25 to 100 is defensible; 50 sits in the flat part of both curves. Checkpointing every
# batch is 100x the write volume to buy back 8 minutes on a multi-day run, which is not a trade.
TRAINING_CHECKPOINT_EVERY = 50

# --- Batch-level OOM retry (2026-08-27) --------------------------------------------------------
# The LAST line of defence, below _gen_obs_retry (halves the simulator batch) and _rows_with_oom_retry
# (halves the training batch's rows). Both of those shrink the work; this one instead WAITS and runs
# the same batch again, because the failure they cannot fix is the one where the card is simply full
# of somebody else's surfaces right now -- a browser opening a video, a game launcher waking up. That
# is transient by nature and the correct response is a pause, not a smaller batch.
#
# The re-run restores the RNG snapshot taken just before the batch's rows are simulated (after its
# thetas are drawn), so when the restore succeeds it consumes randomness as the failed attempt did.
# It is best-effort, not a correctness gate: a re-run whose restore failed, or that the halving
# ladders split differently, is a different but equally valid iid draw, and the checkpoint records
# the actual RNG state at each batch boundary either way. See the retry loop in gen_training_data.
#
# 0 attempts disables it and restores the pre-2026-08-27 behaviour (fail as soon as both halving
# ladders are exhausted).
TRAINING_BATCH_RETRY_ATTEMPTS = 3
# Seconds to wait before each retry. Escalating, because a desktop that is busy now is usually busy
# for seconds-to-minutes: 15 s catches a transient, 3 min catches a browser finishing a page load.
# Longer than the last entry is not worth it -- at that point the card is genuinely committed
# elsewhere and a human should decide, which is what the failure lets them do. The list is indexed by
# attempt and the last value repeats if ATTEMPTS exceeds its length.
TRAINING_BATCH_RETRY_DELAYS_S = (15.0, 60.0, 180.0)

TRAINING_RUN_SIZE = 0   # CEILING on simulations per training batch; 0 = follow DeviceConfig.batch_size.
                        #
                        # DEFAULTS TO OFF, and should normally stay off. Batch width is nearly free in
                        # SIMULATION wall-clock -- the SDE solver is a kernel-launch-bound sequential
                        # time loop, so a batch costs about the same whatever its width (measured on a
                        # 5070 Ti at n_fine=100k: 7.37 s at 2048 against 7.74 s at 1024, i.e. the
                        # SMALLER batch is slightly slower). Lowering this therefore does not speed the
                        # simulation up; it trades training rows for peak VRAM at roughly 1:1 (the
                        # flow's fit, which grows with the rows, is the one stage it shortens), and
                        # TRAINING_NUM_RUNS has to rise to compensate, which DOES cost wall-clock
                        # proportionally.
                        #
                        # It is an ESCAPE HATCH, not the memory fix. The memory fix is per-geometry: a
                        # training batch's cost is width x n_fine, and n_fine swings from a median ~40k to
                        # a p99 ~283k, so at a fixed width the tail is ~7x the median. pipeline's
                        # _max_sim_batch already sizes each batch against its OWN geometry, and its
                        # learned budget plus _gen_obs_retry handle the tail by SPLITTING -- which costs
                        # k x wall-clock on the few percent of batches that need it rather than on all of
                        # them. Reach for this only if the retry notices show splitting on a large
                        # fraction of batches, i.e. the card is tighter than the split machinery can
                        # absorb.
                        #
                        # A CEILING, NOT A REPLACEMENT (unlike PRIOR_SWEEP_BATCH, which replaces).
                        # Three pipeline tests shrink a run by writing
                        # cfg.hw.batch_size directly; a replacing knob would override them and quietly
                        # drive the CPU test suite at this width -- landing as "the tests got slow", not
                        # as an error. The asymmetry is principled: the prior sweep is iteration-bounded,
                        # so a LARGER batch there is free accuracy and worth allowing; training is never
                        # helped by a batch wider than the hardware default, since that is the thing that
                        # OOMs.

# === NEURAL POSTERIOR & TRAINING HYPERPARAMETERS ===
# Capacity / convergence knobs for the SBI posterior. Raise the flow capacity and/or the
# training budget to address broad SBC under-calibration; defaults match sbi's own.
DENSITY_ESTIMATOR = "nsf"                # flow family: "nsf" (neural spline flow) or "maf"
NSF_HIDDEN_FEATURES = 128                 # hidden units per flow transform (sbi default 50)
NSF_NUM_TRANSFORMS = 8                   # number of flow transforms (sbi default 5)
NSF_NUM_BINS = 10                        # spline bins per transform, NSF only (sbi default 10)
TRAINING_NUM_ROUNDS = 1                  # 1 = amortized NPE; >1 = sequential NPE near the observation
TRAINING_BATCH_SIZE = 512                # density-estimator minibatch size
TRAINING_LEARNING_RATE = 1e-3            # Adam learning rate (sbi default)
TRAINING_STOP_AFTER_EPOCHS = 20          # early-stopping patience in epochs (sbi default)
TRAINING_MAX_NUM_EPOCHS = 2_147_483_647  # epoch ceiling handed to sbi, which trains at most N+1
                                         # (sbi's default: effectively unbounded)
TRAINING_SHOW_SUMMARY = True             # print sbi's train/validation-loss summary (check convergence)

# === PROGRESS BARS ===
# The per-time-segment bar (core/Simulator/simulator.py) wraps segs in {1,2,3} -- a three-step bar that
# tells a user nothing, while nesting a whole extra level under the training-data bar.
# core.gui.app.build_app() sets this True; the command-line tool never touches it and keeps both
# bars.
# Read this through the MODULE (`from core import config; config.QUIET_SEGMENT_BAR`) -- a
# `from core.config import QUIET_SEGMENT_BAR` snapshots the value at import and would freeze it False.
QUIET_SEGMENT_BAR = False

# The SDE solver's per-step bar (core/Solvers/sdeint.py) is f"{SOLVER_BAR_DESC} (batch={batch_size})".
# The GUI finds it by this desc prefix -- keyed on the DESC, never on the row, because the bar's tqdm
# `pos` is 0, 1 or 2 depending on which phase and which panel is running.
#
# WHAT THE GUI DOES WITH IT: exclude it, and only that. Its total is in the tens of thousands, so it
# would win the election of the row that measures the run (core.gui.run.model.driving_row) every time.
# The window's sign of life is the solver's own count of steps, core.progress.SOLVER, because a solver
# call shorter than its own bar's mininterval never paints a rate at all, which is exactly what CUDA
# graphs made happen.
#
# The bar nevertheless stays ENABLED under the GUI, unlike QUIET_SEGMENT_BAR above: its redraws are the
# stop's most frequent checkpoint inside a batch (core/Solvers/sdeint.py, _step_bar).
SOLVER_BAR_DESC = "step"

# === DECORRELATING REPARAMETERIZATION (flow calibration via latent rotation) ===
# When the inferred params are well-identified but strongly correlated (e.g. kappa~x_scale at
# |cos|=0.95), the flow mis-calibrates the thin diagonal ridge. Rotating the flow's latent
# coordinate into the simulation-based Fisher eigenbasis makes that posterior axis-aligned so the
# flow can calibrate it -- no information loss, no model/stats change. REPARAM_ROTATE=False (V=I)
# is exactly the current pipeline, so the rotation is fully optional and model-agnostic.
REPARAM_ROTATE = True   # True = rotate into the Fisher eigenbasis; False = plain pipeline.
REPARAM_FISHER_M = 48    # ensemble per latent-perturbation for the simulation-based Fisher estimate.
REPARAM_FISHER_DZ = 0.1  # latent-space central-difference step for the Fisher Jacobian.
# Operating points (GT + prior draws) over which the simulation Fisher is AVERAGED to build the
# rotation V. >1 makes the single linear rotation valid prior-wide, not just at GT (a GT-only V
# re-correlates the curved degeneracies off-GT). 1 = GT-only (the original behavior).
REPARAM_FISHER_POINTS = 8

# === LOG-SPACE BOX (linearize the multiplicative degeneracies before rotating) ===
# ND/rescale params (by cell-file key) whose box bijection is GEOMETRIC (log) instead of linear.
# In log coords the products kappa*x_scale (amplitude) and lambda*t_scale (timescale) become SUMS,
# so the single linear Fisher rotation can decorrelate them across the whole prior. Only params with
# a strictly positive lower bound are eligible (others fall back to linear with a warning). Empty
# list = pure linear box (legacy). The chosen mask is recorded in each posterior manifest's
# transform block so eval reconstructs the exact training box regardless of this setting. REBUILD
# the ND prior after changing this (the latent GMM is fit in the box's coordinate).
REPARAM_LOG_PARAMS = []   # ALL-LINEAR box. Log-scaling
                          # f_scale (REPARAM_LOG_PARAMS=["f_scale"]) was TRIED as a fix for its mild
                          # linear-box SBC tilt (GT=10 at box-fraction 0.009 = flat sigmoid tail; see
                          # archive/scripts/diagnose_fscale.py), but the posterior trained under it was WORSE --
                          # bad TARP / expected-coverage and a worse f_scale SBC rank -- so it was
                          # discarded and this was reverted to []. Keep the DEGENERACY params
                          # (k, lam, x_scale, t_scale) LINEAR too (log OVER-MIXED those in posterior_6302026).
                          # f_scale is a RESCALE param, so toggling it here does NOT rebuild the ND prior:
                          # nd_log_mask stays all-False, and a linear ND prior already matches this
                          # box.

# === CONDITIONING REPAIR =========================================================================
# Knots in the per-channel rank-Gaussian standardizer EmbeddedNet fits over the summary block.
# The transform IS the (knot, probit) pair, so this is its resolution: 1024 knots put the finest
# quantile step at ~0.1%, which resolves every point mass measured on the 10.24M-row cache (the
# smallest flagged one is E2_log_h2 at 2.8%) with two decades of margin, for 50x1024 floats (the 49
# summary columns and log T).
RANK_GAUSS_KNOTS = 1024

# Per-column winsorisation of the SUMMARY BLOCK before the flow sees it, replacing train_nn's global
# `abs(data) < 1e15` ROW filter. A row filter is the wrong instrument: one pathological channel threw
# away every other value in its row, and at 1e15 it caught 10 rows in 10.24M while the outliers under
# the threshold survived and dragged A1_mean's fitted std to 4.19e11, against a physical range of
# about 1e3.
#   ⚠ THE SUMMARY BLOCK ONLY, NEVER THE CHI BLOCK. A pad slot is exactly 0.0 in all six channels and
#   is required to be BITWISE inert (pinned by tests/test_chi_set_encoder.py). Clipping a probe column whose 0.1th
#   percentile is non-zero would move that 0.0 and silently turn every pad into a phantom probe.
WINSOR_PCT = (0.001, 0.999)

# === MULTI-FREQUENCY SUSCEPTIBILITY chi(omega) MODE (stronger unique handles on t_scale, lam, f_scale) ===
# When CHI_MODE is on, the forced conditioning is a K-frequency susceptibility CURVE chi(omega)
# instead of a single-frequency Group-G lock-in. Per observation the drive is K SINGLE-TONE
# recordings at omega_k = CHI_FREQ_BOUNDS-spaced multipliers * Omega_0, where Omega_0 is the
# spontaneous-oscillation peak measured from the passive trace (mirrors the FDT pipeline's
# data-driven grid; see core/FDT/spectral.gen_freqs_log / find_spectral_peak). Each chi(omega_k)
# enters as six channels in one of CHI_K_PAD slots (the SET CONDITIONING block below), routed through
# the EmbeddedNet's second pathway (forcing_dim = CHI_ELEM_W x CHI_K_PAD, 72 at these values). A single
# passive trace only sees the products D*A_nd (amplitude) and (lambda_hb/k_gs)*tau_nd (timescale); the
# chi(omega) SHAPE over frequency carries lambda and f_scale in its phase and t_scale in its magnitude,
# but it does not separate k from x_scale (identifiability jacobian: |cos| 0.95-0.97 under chi, 0.98
# forced). CHI_MODE=False = the exact current pipeline
# (single-frequency forcing, or spontaneous-only), so this is fully optional and additive.
CHI_MODE = False
CHI_N_FREQS = 6                # K: number of single-tone drive frequencies (recordings) per observation.
CHI_FREQ_BOUNDS = (0.03, 0.3)  # log-spaced multipliers of the measured spontaneous peak Omega_0 spanned
                               # by the K-frequency grid (mirrors FDTConfig.freq_bounds).
                               #
                               # SUB-RESONANCE ONLY, and that is a MEASUREMENT, not a preference.
                               # scripts/chi_f0_sweep.py at 7433ced^ (archived) on the master cell (M=24
                               # seeds), sweeping drive
                               # amplitude against probe frequency, found |chi| reproducible ONLY below
                               # ~0.25x Omega_0:
                               #     0.05x  CV 0.026     0.1x  CV 0.029     0.2x  CV 0.055   (usable)
                               #     0.3x   CV 0.22      0.5x  CV 0.21      0.7x  CV 0.47    (not)
                               #     1x / 2x / 10x: CV 0.36-0.73 at EVERY amplitude tried (0.01 .. 0.3)
                               # and the high-multiplier CV did NOT improve from T_obs 5 s to 25 s,
                               # where a noise-limited lock-in would fall by sqrt(5) ~ 2.2x.
                               # That was first read as a frequency limit -- same theta, different
                               # noise seed, genuinely different chi -- and for the probes inside
                               # the band the reading was later overturned. Every in-band probe that
                               # failed at full length had been locked in over more than about 31
                               # drive cycles (a fixed 5 s slice reaches the cycle wall soonest at
                               # the high multipliers), and re-locking the same trace over a prefix
                               # of at most 20 cycles recovers every one of them: a drive-cycle
                               # limit of the lock-in, not a frequency limit, and CHI_MAX_CYCLES
                               # below is the fix. Capped, the band's interior (0.03-0.14x) clears
                               # outright, and its top edge 0.3x stays marginal on phase coherence.
                               # At and above resonance it is different: the drive entrains the
                               # bundle, or its response is smaller than the bundle's own activity,
                               # and no shortening fixes that. Entrainment's knee sits at
                               # 0.35-0.4x, which is why the top edge stays at 0.3.
                               #
                               # The old (0.1, 10.0) put 8 of 10 probes at K=10 above ~0.25x
                               # Omega_0 -- each costing a full simulation per observation, and each
                               # locked in with no cycle ceiling. That is the direct explanation for
                               # posterior_chi_08042026 (archived): flat SBC and a clean PPC, because
                               # the flow correctly learned those features carry nothing, while
                               # every ND marginal stayed at the prior.
                               #
                               # MEASURED since, with `python -m core identifiability jacobian` (master
                               # cell, T_obs 4.5 s, forced mode against chi at six probes): the band carries
                               # SHAPE as well as magnitude. The phase channels carry lam and f_scale and
                               # the magnitude channel t_scale, and every parameter's unique handle
                               # improves, f_scale's in substance though its score falls (forced mode
                               # barely measures f_scale, so its higher forced score is noise being
                               # unique). It does not separate k from x_scale (|cos| 0.97 under chi,
                               # 0.98 forced; 0.95 under chi in an earlier map at another band, probe
                               # count and T_obs): both move the trace's mean, which a sub-resonance
                               # susceptibility does not touch. Compare such maps only at matched T_obs.
CHI_K_MAX = 24         # upper bound on CHI_K_PAD accepted by the GUI -- a CAPACITY knob. It used to
                       # bound K itself; under the set layout K is a property of an OBSERVATION and is
                       # bounded by the pad, not by this.

# === chi(omega) SET CONDITIONING (layout 2) ===
# The chi block is a PADDED SET of probes, not a fixed 3K grid. Probe j occupies pad slot j as six
# channels (u, log|chi|, cos, sin, logcyc, mask); the probe's FREQUENCY is carried explicitly in
# channel 0 rather than being implied by its slot index. That is the whole point: the number of
# probes and where they sit in frequency both become free, so a bench session that achieved 7
# recordings at whatever frequencies it could manage conditions the same trained network as a
# simulated 12-probe sweep.
#
# CHI_K_PAD IS FROZEN INTO EVERY ARTIFACT. sbi's reshape_to_batch_event bakes condition_shape into the
# saved posterior, so raising it later invalidates every chi posterior -- which is why the manifest
# records it and the load path refuses a mismatch (a message, not a shape assert hours into a run).
# The encoder's parameter count does NOT depend on it (phi/rho are per-element and pooled), so a
# generous pad costs only 6*K_PAD input columns. Choose once.
CHI_LAYOUT = 2         # layout version, recorded in the manifest. 1 = the retired fixed-3K grid.
CHI_ELEM_W = 6         # channels per pad slot. A LITERAL -- never derive it from the channel tuple.
CHI_K_PAD = 12         # pad capacity -> block width 72, conditioning width 49 + 1 + 72 = 122
CHI_K_MIN_TRAIN = 2    # floor of the per-batch probe-count draw
CHI_MIN_CYCLES = 2.0   # a probe is MASKED (never moved, never dropped) below this many drive cycles
                       # inside the segment it was locked in over. A lock-in over a fraction of a cycle
                       # returns the demeaned trace's residual drift plus spontaneous 1/f content:
                       # finite, in range, and REPRODUCIBLE -- which is exactly why it survived the
                       # chi_f0_sweep CV screen at 0.05x. It is not a susceptibility. 2.0 rather than a
                       # larger floor because measurement refuses one: at T=5s, mult=0.03 the probe has
                       # 3.39 cycles and the BEST |chi| CV in the sweep (0.024), so a floor of 8 would
                       # delete the best probe in the experiment.
CHI_MAX_CYCLES = 64.0  # CEILING on the drive cycles a probe is locked in over. The counterpart to
                       # CHI_MIN_CYCLES above.
                       # This is NOT a filter: no probe is masked or dropped by it. It shortens the
                       # SEGMENT the lock-in runs over, which is a property of the measurement, so
                       # every path applies it: training, the Fisher rotation, the PPC and the
                       # simulated observation through gen_chi_raw, and the experimental path through
                       # chi.probe_verdict, which truncates a longer recording to its first
                       # cfg.chi_max_cycles drive cycles (the run's lock-in ceiling, this value by
                       # default). Applying it in one caller would make the network condition on a
                       # different observable than it was trained on, which is silent.
                       # WHY 64. `python -m core probes band` with a grid of ceilings (48 runs, the
                       # band's probes, its five lengths up to the training ceiling, on the master cell
                       # and its tier-1 twin) re-locks the same traces at every ceiling: on the record
                       # clock every longer lock-in reads cleaner, up to the whole of the longest
                       # recording (180 drive cycles at the band's top). Worst |chi| CV over the points
                       # a ceiling shortens, and the worst driven/undriven:
                       #   8 -> 0.062, 12    20 -> 0.041, 20    36 -> 0.029, 29    64 -> 0.023, 39
                       #   128 -> 0.017, 50
                       # (On the simulator's older clock, which ran a cell a few per cent off its own
                       # time scale, the CV climbed past about 30 cycles, to 0.456 at 36, and the ceiling
                       # was 20, below that climb: the climb was that clock's frequency mismatch, which a
                       # long lock-in reads as decay.) What a long read costs is frequency selectivity: a
                       # response whose frequency is off by a fraction e reads at |sinc(pi n e)| of its
                       # size over n cycles, and on a bench recording e is how far the camera's frame
                       # interval is from the one assumed (1 % off reads 0.45 at 64 cycles, 0.94 at 20;
                       # 0.1 % off reads 0.993 at 64). So a long read needs the frame interval to be
                       # exact: a bench recording is to be read at its camera's own measured frame
                       # interval before any inference on it. 64 rather than more because the gain
                       # flattens (CV 0.023 at 64, 0.017 at 128) while that cost keeps growing with n.
                       # It is frozen into the artifact for the same reason the band is: a posterior
                       # trained at one ceiling and evaluated at another sees different logcyc values
                       # for the same recording. The manifest carries it and the load path checks it.
CHI_UHAT_MAX = 1.25    # band-normalised |u_hat| beyond which a probe is masked (packer) or refused
                       # (experimental path). Replaces clamping, which silently moved probes.
# Encoder geometry. Functions of CHI_ELEM_W and design choice ONLY -- never of CHI_K_PAD, or the
# parameter count would change with the pad and no two pads could share a checkpoint.
CHI_PHI_DIM = 64
CHI_BIN_DIM = 16
CHI_SET_OUT = 64
CHI_RHO_HIDDEN = 128
CHI_KNOTS = (-1.0, 0.0, 1.0)   # fixed band-normalised quadrature knots (Nadaraya-Watson)
CHI_KNOT_SIGMA = 0.6
CHI_KNOT_SHRINK = 0.5          # shrinkage of an under-covered knot toward zero
CHI_F0 = 0.15                  # ND drive amplitude for every chi probe. Driving at a FIXED ND amplitude
                               # (dimensional amp = CHI_F0 * f_scale, which build_nondim divides back to
                               # CHI_F0) keeps the lock-in SNR uniform across the f_scale prior, and models
                               # an experimentalist who scales the physical drive to the cell. chi =
                               # redimensionalized response / dimensional drive, so it still carries
                               # x_scale/f_scale.
                               #
                               # CHOSEN BY MEASUREMENT, not by a linearity argument. An ACTIVE (spontaneously
                               # oscillating) bundle has NO clean linear-response regime near its own
                               # frequency -- a weak drive is not "more linear", it is simply swamped by the
                               # spontaneous oscillation, and the lock-in then measures noise divided by a
                               # small number. The criterion that matters is REPRODUCIBILITY: chi must be a
                               # stable function of theta, not of the noise seed. Measured on cell_2 at
                               # T_obs ~ 8 s, M = 8 seeds (|chi| coefficient of variation):
                               #     ND 0.05 -> 0.21 at Omega_0, 0.17 at 0.3x, but 0.62 at 3x  (unusable
                               #                high-frequency probes -- and the grid runs to 10x)
                               #     ND 0.2  -> 0.04 at Omega_0, 0.04 at 0.3x, 0.17 at 3x       (usable
                               #                everywhere; retains a ~10x |chi| range across frequency,
                               #                which IS the shape information the flow conditions on)
                               #     ND >=0.5 -> even steadier, but entrainment saturates |chi| (9.2 -> 1.4
                               #                at Omega_0 from 0.05 -> 1.0), compressing its theta-dependence
                               #
                               # RE-MEASURED 2026-08-05 on the master cell (scripts/chi_f0_sweep.py at
                               # 7433ced^), over
                               # the SUB-RESONANCE band this grid now spans. Two bounds, not one:
                               #   too small -> CV rises (0.05x: CV 0.090 at F0=0.05 vs 0.026 at F0=0.15)
                               #   too large -> the drive ENTRAINS the bundle, which abandons its own rhythm
                               #                and follows the drive, so chi reports the drive back to
                               #                itself. Onset at 1.4x detune is F0 = 0.2 -- the OLD default.
                               # 0.15 is the largest amplitude that is still reproducible everywhere in the
                               # band while leaving the bundle running free (own peak >= 84% of undriven at
                               # every probe from 0.05x to 0.2x). FIXED BY MEASUREMENT: the "Model and
                               # options" step shows it read-only and every config carries this value (a run
                               # under any other is refused; there is no override), so it changes
                               # only by editing this line, deliberately, for every future run;
                               # re-measure for a cell with a very different Q or noise level.

# Cycles of the observation's own oscillation shown in the time-domain posterior-overlay figures. The
# window is derived per observation from its measured peak frequency, so this stays meaningful whatever
# t_scale is: enough cycles to judge frequency and waveform, few enough that individual cycles are legible.
EYE_TEST_CYCLES = 15

# === TRANSIENT (Case A: clip initial conditions settling) ===
TRANSIENT_ND_UNITS = 100  # ND time units of transient to discard; ~20 e-folds of the slowest
                          # bounded mode (tau_c up to ~5.0) in ND Nadrowski cell files.

# === PRIOR STABILITY SCREENING ===
STABILITY_SWEEP_ND_UNITS = 1000  # ND time units used to screen parameter stability during
                                # prior construction (global + local sweeps). Short enough
                                # to be cheap, long enough for instabilities to manifest.

PRIOR_SWEEP_ITERATIONS = 50     # sweep ROUNDS inside gen_prior's global stability map. Total
                                # candidates screened = PRIOR_SWEEP_BATCH x this, and each round pays
                                # a trajectory over the whole of STABILITY_SWEEP_ND_UNITS whatever
                                # the batch is (the global map and the local walk both integrate the
                                # full stability grid) -- so rounds cost wall-clock and batch costs
                                # memory. Was a bare literal
                                # at the gen_prior call site until 2026-08-10.
                                # (Prior.construct_prior passes batch*iterations down as `batch_size`,
                                # so the subclasses' `batch_size % num_iterations` guard is vacuous by
                                # construction -- do not rely on it to catch a bad value here.)

PRIOR_SWEEP_BATCH = 0           # candidates per prior sweep; 0 = follow HardwareConfig.batch_size

# --- the LOCAL sweep (the flood-fill), promoted out of hiding 2026-08-27 ------------------------
# Both were invisible: n_max was a LITERAL inside pipeline.gen_prior that silently overrode
# construct_prior's own default, and `step` was never threaded through gen_prior at all, so
# construct_prior's default always won no matter what a caller asked for. The same defect class
# PRIOR_SWEEP_ITERATIONS was promoted out of.
PRIOR_SWEEP_MAX_SETS = 175_000  # accepted parameter sets that STOP the local flood-fill. This is the
                                # point cloud HDBSCAN clusters and the GMM is fitted to, so it buys
                                # COVERAGE of the stable manifold rather than statistical precision --
                                # a 10-D GMM with a few components needs nothing like this many points.
PRIOR_SWEEP_STEP = 0.01         # random-walk stride, in PHYSICAL parameter units, for the flood-fill's
                                # perturbation. Too small and the walk never leaves its seed points;
                                # too large and it steps across the manifold instead of tracing it.
# The local sweep runs on the same device as the global one. It used to be pinned to the CPU by a
# hardcode in every subclass (they were @staticmethod, so they could not see self.device) -- measured
# 6.32 s per iteration on the CPU against 0.357 s on CUDA, 17.7x, and the local sweep is the dominant
# cost of a prior build. Falls back to the CPU automatically when CUDA is not available.
PRIOR_SWEEP_ON_ACCELERATOR = True

# --- the CLUSTERING stage, which is not the sweep -------------------------------------------
# HDBSCAN runs over the accepted point cloud in LATENT space and its label count becomes the
# GMM's component count -- so these two decide how many modes the prior has, which is a
# different question from how the manifold was mapped. Both were hardcoded in
# prior.construct_prior. min_cluster_size is the floor on what counts as an island of stable
# parameters; min_samples is how conservative the density estimate is (higher = more points
# declared noise, and so a different cluster count). The labels set only the component count:
# the GMM is then fitted to every accepted point, noise included.
PRIOR_CLUSTER_MIN_SIZE = 50
PRIOR_CLUSTER_MIN_SAMPLES = 10
                                # (the historical behaviour, and still the right default -- the sweep
                                # wants the largest batch that fits).
                                #
                                # IT EXISTS BECAUSE SHARING hw.batch_size WITH TRAINING IS A TRAP.
                                # That one number used to drive both, so shrinking it for a quick run
                                # made the PRIOR worse without making it faster: the sweep is
                                # iteration-bounded, so a smaller batch runs the same 50 rounds and
                                # merely accepts fewer points each. Measured: 527 s at
                                # batch 2048, versus >70 min and STILL UNFINISHED at batch 32. Set
                                # this only to bound prior-sweep MEMORY; to make a smoke run cheap,
                                # shrink the training batch instead and leave this at 0.

@lru_cache(maxsize=1)
def unit_registry():
    """The process-wide pint UnitRegistry: ONE instance per process, held by the lru_cache.

    Constructing one parses pint's full unit-definition file (~100-300 ms). Every config builder and
    every diagnostic parses units at least once per cell, and the unit readers (cli.units_to_factors
    among them) used to mint a fresh registry on each call. Quantities from different registries cannot be
    combined, so a single shared instance is also the safer arrangement.

    SimConfig._ureg caches this same instance per config. A deep copy does not know that: it would
    duplicate the registry (measured: 19 ms and a transient 9.6 MB per copy), which is why
    SimConfig.copy_for_run pops `_ureg` off its shallow copy before deep-copying and lets the copy
    recompute it -- to this instance.
    """
    import pint
    return pint.UnitRegistry()


# The data carriers live in core/sim_config.py; re-exported here PERMANENTLY -- every
# consumer does `from core.config import SimConfig` and this line is what keeps that true.
from core.sim_config import SimConfig  # noqa: E402
