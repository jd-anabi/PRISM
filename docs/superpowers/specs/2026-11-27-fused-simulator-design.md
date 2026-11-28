# The fused simulator for typed models: design

**Date:** 27 November 2026. **Status:** the owner's nine decisions answered on 27 November (section 9); read by a
builder's check; for the owner's approval. Written in the session opened from `docs/superpowers/prompts/2026-11-23-fused-simulator-design.md`
(everything below its `---` line), as phase 2 of the observation design
(`docs/superpowers/specs/2026-11-23-observations-as-data-design.md`, decision 1 and section 6), read against HEAD
`eb4929de`. The measurements, their scripts and the session's ledger (`progress.md`) are in the untracked workspace
`.superpowers/sdd/2026-11-27-fused-simulator-design/`.

## 1. Intent

The owner's words: "I do eventually want to phase out the built-in models and have all models be built using the
user-model grammar, while maintaining, or exceeding, the speed of the pre-built model simulators", and of this
simulator, "It's only going to be user-typed models and the speed up will be substantial".

Every model is a typed model, and in the end one simulator serves them all: a kernel generated from the model's
grammar and the experiment it is observed in, on the card (CUDA) and, from the same printed text, on the processor.
One thread a recording, the whole record clock inside the kernel, the noise drawn in registers, the drive evaluated
inline, and only the frames written. It feeds the new design's trainings with fresh rows on every pass.

**Goals.** At least the built-in simulators' speed for typed models (section 3: tens to hundreds of times today's);
the same law as today's simulator; every typed model checked automatically, since nobody hand-checks a model; one
simulator in the end, today's removed with phase 4's deletions.

**Non-goals.** Typing or retiring a model (the observation design's phases 0 and 4); the training's geometry, its
network and its trainer (the observation design's, phases 3 and 4); the built-in models (the kernel is for typed
models only).

**Anti-goals.** A kernel that computes another equation than the one typed (a printer drifting from the grammar's
semantics, a step drifting from today's); a silent change to anything a user can run today; a speed-up that holds
only on the shipped model; a slip into double precision on the card that nobody sees.

## 2. The facts it rests on (re-verified at `eb4929de`)

- **Today's loop.** `core/Solvers/sdeint.py`: one TorchScript step a call, replayed from a CUDA graph of
  `SOLVER_GRAPH_CHUNK` = 50 steps (`_acquire_graph`; its capture runs three warm-up passes that draw from the CUDA
  generator; its entry holds its step, so a re-saved model never replays an old graph). `Simulator.simulate` keeps
  every fine point, `(variables, rows, fine points)`, and the frames are taken afterwards, so the planner
  (`pipeline._max_sim_batch`, `peak_sim_elements`, `largest_segment`) budgets several values a fine point a row and
  splits long batches. The TorchScript step itself goes through torch's own fuser on the card (section 3).
- **The steps** (`build_compiled_step`, `build_corrected_step`, `core/Models/user_model.py`): plain
  `(x + f dt) + (g dW) sqdt`; corrected `e0 = (g dW) sqdt`, `xp = (x + f dt) + e0`,
  `x' = (x + (0.5 (f + f_end)) dt) + 0.5 (e0 + (g_end dW) sqdt)`, the drive read at the step's start and its end;
  g = sqrt(2 D + 0) for additive noise, sqrt(clamp(2 D + 0, 0)) when any noise strength reads the state. Corrected
  wherever no variable's noise names itself (`admits_corrected_step`); plain otherwise and in the prior's screens.
- **The record clock** (`core/SBI/clock.py`, `RECORD_CLOCK = "frame-exact/2"`): a settling of `n_transient` steps at
  `dt_nd_min`, then `stride` steps of `step` a frame; the kept frames are fine indices `n_transient + f * stride`; the
  drive's clock starts at the first kept frame. Today's solver integrates `stride - 1` steps past the last frame.
- **The identity** (`core/artifacts/identity.py`): `FORMAT = "training-rows/5"`, with `RECORD_CLOCK`. One simulation
  set is on disk, no kept training.
- **The named training code** (`fit_state.FIT_CODE`, 17 names) holds none of the simulator.
- **Devices.** `config.detect_device`: the card at compute capability 8.0 or more (2,048 rows a batch), else MPS or the
  processor (64). The processor runs today's eager step loop. No C or C++ compiler is installed on this machine (no
  MSVC, clang or gcc); NVIDIA's nvcc 12.9 is, which needs one for processor code.
- **Where steps are built.** `registry.load_user_models` builds the TorchScript steps at model load, on the window's
  thread (at startup, `core/gui/app.py:178`, and after a builder save), not off it as the prompt assumed.
- **The compiler.** torch 2.9.0+cu130 ships NVIDIA's runtime compiler, NVRTC (`torch/lib/nvrtc64_130_0.dll`), and a
  private helper around it (`torch.cuda._compile_kernel`, `torch/cuda/_utils.py`). No CuPy, cuda-python, Triton or
  numba is installed.
- **Gone:** the modules of FDT, the reduction map and the live simulation. A few comments still name FDT
  (`core/config.py:92-117`, `:504-505`, allowlisted by `tests/test_source_hygiene.py:392-394`), and the store's
  handling of an `fdt/` folder an older PRISM left is tested on purpose; neither touches the simulator.
- **Phase 1's reference path,** `core/SBI/recordings.py` `simulate_recordings`, simulates an observation's recordings
  for a typed model through today's simulator; no front end calls it yet.

## 3. The measurements

On the RTX 5070 Ti (70 SMs, sm_120), each run with the card to itself, from commands run in the session; scripts and
JSON in the workspace (`measurements/`, `spike/`).

**The geometry** (the training's draw for the 3D model's box, as M1 reproduced it: t_scale log-uniform on 1-40 ms,
T on 1-60 s, kept when the fine steps are at most 300,000; 85 % kept): fine steps median 44,854, 99th percentile
283,997, mean 71,457; frames median 5,685, 99th percentile 55,268, mean 11,038. Timed at the kept draw nearest the
median (t_scale 6.96 ms, stride 6, 6,809 frames) and nearest the 99th percentile (3.55 ms, stride 12, 23,333 frames).

**Today's graphed path** (`measurements/baseline.py`, `baseline_rows.py`; `pipeline.gen_obs` as training calls it,
replayed calls):

| Typed 3D model, corrected step | Median length | 99th percentile |
|---|---|---|
| 2,048 rows, production limit (6 GiB) | 0.74 s (16.5 us a step) | 17.7 s (split into 4 x 512; 7.0 GiB) |
| 4,096 rows, production limit | 0.76 s | - |
| 8,192 rows, production limit | 2.93 s (split into 4 x 2,048) | - |
| 8,192 rows / 2,048 rows, no limit | 0.81 s (9.6 GiB) | 9.0 s (split into 2 x 1,024 by free memory; 9.3 GiB) |

A call costs nearly the same at 2,048, 4,096 or 8,192 rows: today's path is bound by launching work, not by its
arithmetic. Plain step at 2,048 rows: 0.46 s / 11.7 s. The built-in 3D model, at 2,048 rows: corrected 0.64 s /
15.4 s, plain 0.43 s / 9.7 s, so the typed model costs 1.08 to 1.21 times the built-in on today's path. A driven
recording costs what a spontaneous one does (its drive tensor built in 1-3 ms). On the processor, the typed model at
64 rows on the eager loop: 376 us a step (5.9 us a row-step).

**The spike's kernel** (`spike/fused.py`, throwaway: a printer and a kernel generator for typed models, compiled
with NVRTC through ctypes over the library torch ships, launched on torch's stream; its checks written first and
watched failing, `spike/test_fused.py`, 23 tests, all green after the review's fixes). Its speed (`spike/bench.py`;
the same cell and geometry; CUDA events, the least of 3 launches; unchanged after the fixes):

| Corrected step | Median length | 99th percentile |
|---|---|---|
| 2,048 rows of 1 recording | 18.1 ms | 113 ms |
| 2,048 rows of 8 recordings (spontaneous / driven) | 20.5 / 24.4 ms | 129 / 154 ms |
| 2,048 rows of 16 recordings | 30.7 / 35.6 ms | - |
| 2,048 rows of 32 recordings | 57.7 / 66.6 ms | - |

**Against today**, two ways. *Per call at the training geometry* (2,048 rows, the production limit; the prompt's
measure): 41 times at the median length and 156 times at the 99th percentile, for one recording a row. *Recordings a
second, each path at its best batch*: at the median length today manages about 10,100 (8,192 rows, past the
production limit) or 5,400 (4,096 rows, within it) and the kernel 920,000 to 1,070,000 (32,768 recordings a launch),
so 91 to 105 times, or 170 to 200 times within the limit; at the 99th percentile today 226 or 116 a second and the
kernel 106,000 to 127,000, so 470 to 560 times, or 920 to 1,100. The plain step is 20 % faster than the corrected on
the kernel; compiling without fused multiply-adds costs 2 to 5 %. A launch of 2,048 recordings leaves the card mostly
idle (0.20 ns a thread-step); 16,000 or more fill it (0.021 ns spontaneous, 0.024 driven). A launch holds only its
output: 851 MiB for 2,048 rows x 16 recordings x 6,809 frames in float32 (`spike/diag_memory.py`). NVRTC takes 28 to
128 ms a kernel, loading 1 to 60 ms; 56 to 64 registers a thread.

**The law** (`spike/law.py`; phase 0's law check, its statistics copied unchanged, the kernel as the second side): the
typed 3D model at phase 0's eight parameter sets, spontaneous and driven by the entrained tone, 2,048 recordings of
10 s a side, the corrected step. **PASS: 544 statistics** (24 spectral bands from 1 to 450 Hz, 7 quantiles, the mean,
the spread and, driven, the lock-in amplitude and phase), **none at or past |z| 4.5, the largest 2.81**; every
recording finite on both sides.

**On shared normals** (`spike/pathwise.py`; a whole 10 s recording, 256 rows, the master cell; today's side is the
model's compiled TorchScript step, the function the CUDA graph replays, looped in Python, reading the same unit normals
as the kernel and, driven, the kernel's own drive, so that the comparison is of the step alone): the plain step equals
today's to the bit at every frame, spontaneous and driven, when the kernel is compiled with the compiler's default
contraction into fused multiply-adds (today's TorchScript step goes through torch's fuser, which contracts in the same
places). The corrected step equals it to the bit at 85 % (spontaneous) and 93 % (driven) of the frames, within 0.55 %
of the trace's spread at the rest. Without contraction the printed expressions equal today's closures
(`_compile_tree`) to the bit instead. Against today's path as it runs, a driven recording also differs by today's own
float32 drive error, which the kernel removes (decision 7).

**The noise** (`spike/diag_normals.py`, 16.8 M of the kernel's normals): mean, variance, skew and excess kurtosis
within 1.5 standard errors of the standard normal's; KS distance 0.0005 (p 0.55); the counts past 3, 4 and 5 as
expected; every correlation (successive steps, neighbouring recordings, the two of a pair) within 2 standard errors.
Philox gives Random123's three published known answers.

**Double precision, by function** (`spike/diag_f64.py`, `diag_f64_all.py`): of the grammar's functions only sin, cos
and tan put double-precision instructions in a kernel: three each, inside NVIDIA's own code, on a branch taken only
for an argument past about ±105,000 (torch's own sin runs the same code). asin, acos, atan, sinh, cosh, tanh, exp,
log, sqrt, every form of power, Abs and sign put none, nor do the kernel's own drive and noise functions.

**The drive.** Today's tone is formed in float32: its error reaches 0.027 % of the amplitude over 10 s at 31.64 Hz,
0.14 % at 226 Hz, and 0.82 % over 60 s at 226 Hz (`spike/drive_error.py`). The kernel forms the phase exactly
(section 6C): within 2e-6 of the amplitude over 60 s at 226 Hz.

**The fresh-simulation figure** (`spike/fresh_pass.py`; arithmetic on the measured numbers). One pass of fresh
simulations at full size, a million rows of 16 recordings (the caps' average) at the length draw:

| | One pass |
|---|---|
| The kernel | 24 s (spontaneous) to 28 s (driven) of card time |
| The network, the same pass (M1's encoders, both branches, forward and backward; re-timed in this session within 3 % of M1) | 327 s |
| Today's path at the training geometry (2,048 rows, the production limit; a fifth of the calls split) | 5.1 card hours |
| Today's path at its best batch (its best measured 2.2 ns a row-step for every recording: a bound it cannot reach at long recordings) | at least 0.7 card hours |

So fresh simulations add about a tenth to each pass of a training. The generic statistics (the observation design's
part D) are then recomputed with each pass's rows instead of stored; their budget there, no more per recording than
the encoder's forward pass (about a third of M1's forward and backward), puts them at most at about 60 s a pass, a
fifth more.

**The review** (one Opus reader, `superpowers:requesting-code-review`, on the printer, the kernel, the launch and the
checks): nothing critical; Philox, the steps, the clock, the noise law, the launch's arguments and the PTX confirmed
by its own checks. What it found was fixed and re-checked: a leading run of numbers in a sum or product was rounded to
float32 term by term where the closures combine it in double (now folded in double, then rounded once); torch's
power rule at its edges (exponent 0 gives 1, 1 the base, and 2, 3 and -2 are recognised after rounding to float32);
the drive's phase product given explicit rounding (`__fmul_rn`, `__fsub_rn`), so that no compiler pass may fuse it;
and the checks tightened (a synthetic model using every function and every power case, rows at ±0, a tolerance per
column, recordings of one row that must differ, Philox's known answers, the drive with an offset and a force scale).
Its comparison point, that a speed-up against 2,048 rows overstates the gap to today's best batch, is the table
above.

## 4. Go or no-go

**Go.** The owner's threshold: ten times a call at the training geometry (decision 1). The kernel is 41 times at its
least favourable case (one recording a row at the median length) and 156 times at the 99th percentile; against
today's best batch, 91 to 560 times (170 to 1,100 within the production limit); its recordings pass the law check
against today's.

## 5. Approaches considered

- **How it is compiled.** NVRTC at run time (chosen: no host compiler, and torch ships it), against Triton
  (triton-windows needs MSVC, and expresses array programs, not a per-thread time loop), a torch C++/CUDA extension
  (MSVC and a matched nvcc on every machine), CuPy's `RawKernel` or cuda-python (NVRTC behind a new dependency), or
  torch's private helper as it is. Chosen: PRISM's own small binding over the library torch ships (decision 3).
- **The kernel's shape.** One thread a recording, the state in registers, the whole time loop inside (chosen, the
  prompt's), against one launch a step over all rows (today's, bound by launches and by moving the state through
  memory each step) and a graph of fused steps (removes the launches, not the traffic, and still keeps every point).
- **The processor.** A processor copy of the kernel (chosen, decision 6) from the same printed C, compiled by Zig's C
  compiler shipped as a Python package (chosen), against numba (a second printer to keep equal to the first) and a
  compiler each user installs (none is on this machine).
- **What a training reads.** Fresh rows on every pass (chosen, decision 2) against a kept set simulated once, which
  the observation design had decided while simulation was expensive.

## 6. The design, part by part

### A. Where it sits and when it is chosen

- New modules: `core/Models/cuda_model.py` (the printer and a model's device functions, beside `_print_torch`'s
  module), `core/Solvers/nvrtc.py` (the binding: compile, load, launch), `core/Solvers/fused.py` (the kernel's
  template, its launch, its planner), and the processor copy's target (`core/Solvers/cpu_kernel.py`: the same text for
  Zig's compiler, loaded with ctypes). Nothing in `core/Solvers/sdeint.py` or `core/Simulator/` changes in phase 2.
- **Chosen where frames are made, not where a step is chosen.** The kernel returns frames, not every fine point, so it
  stands in for `gen_obs` plus the frames plus the channels plus the measurement noise. In phase 2 it is taken by
  `recordings.simulate_recordings` (which no front end calls yet) through an argument (the engine: the card's kernel,
  the processor copy, or today's simulator; by default the kernel on the card and the copy on the processor), and by
  the call phase 3's trainer makes (section 6F). Today's paths (`gen_obs` for today's training, the observation, the
  prior's screen, the predictive check) keep today's simulator until phase 4, so nothing a user can run today
  computes anything different.
- **Built before anything is spent, in the calling thread** (a run's worker), not at model load, which runs on the
  window's thread: at the start of the public entry, with its other pre-spend checks, the kernel is generated,
  compiled, loaded and test-launched on a few rows. One kernel for each model, step, channel set and drive layout, kept
  in memory for the process, keyed by its generated text; no disk cache for the card's (section 10).
- **Failures** (decision 9). A model the printer refuses (a non-finite constant) is a `Refusal` keyed to the model,
  before anything is spent, on either target (one printer serves both). If the card's kernel cannot be compiled,
  loaded or test-launched, a small job (an observation's recordings, a check) falls back to the processor copy with a
  warning record in its own run's log, and a training is refused before it starts, with a clear message. A failure in
  the middle of a run (a fault on the card is asynchronous and usually leaves the card unusable for the rest of the
  process) stops the run with a clear error; a training then resumes from its last save. Out of memory is not a
  failure: the planner splits the rows (section 6E), with today's halving retry and learned cap. Until phase 4 a caller
  may still ask for today's simulator by the argument.

### B. The printer

One printer for both targets, a sibling of `_print_torch` over exactly its node set: a number folds to a literal; a
symbol to its slot (`x{j}`, `p{k}`, `f{k}`, `i{m}`, never a user's name); Add and Mul fold left to right; Pow; the
whitelisted functions. Float32 throughout:
- **A literal** is the float32 torch rounds a Python float scalar to (the nearest float32 to the double), printed by
  its shortest round-trip decimal with an `f` suffix. A leading run of numbers in a sum or product is folded first in
  double, as the closures fold it, and rounded once. A non-finite constant, or one that overflows float32, is refused
  (section 6A).
- **Pow** takes torch's own rules for a number exponent: 0 gives 1, 1 the base; 0.5, -0.5 and -1 (tested on the
  double) `sqrtf`, `rsqrtf` and a reciprocal; 2, 3 and -2 (tested once rounded to float32) products; otherwise
  `powf`. A number base or a symbol exponent: `powf`.
- **Abs** `fabsf`; **sign** torch's `(0 < a) - (a < 0)` (so sign(0) = 0 and sign(NaN) = 0).
- **Intermediates** that are numbers are folded as `_step_sources` folds them; the rest are printed once each, in
  declared order, shared by every expression that reads them; a channel computes, at a frame, only those it needs.
- **The noise law** as the TorchScript step's: `sqrtf(2 D + 0)` for additive noise, `sqrtf(clamp(2 D + 0, 0))`, NaN
  kept, when any noise strength reads the state.
- **No double precision on the card:** the check scans each kernel's PTX and allows exactly NVIDIA's three
  instructions inside sin, cos and tan (decision 8); anything else fails it.
- The two targets differ only in a short prelude: the card's intrinsics (`__umulhi`, `sinpif`, `sincospif`,
  `__fmul_rn`) against their C equivalents for the processor.

### C. The kernel

- **One thread a recording.** A launch covers rows x recordings; a thread reads its row's parameters into registers,
  its starts, its drive's settings and its channels' scales and offsets. A launch should hold 16,000 recordings or
  more to fill the card; a row of one recording is launched with several batches' rows together.
- **The record clock inside the loop, as today's:** the kernel takes the clock it is handed (`frame_clock`, or
  `rows_clock` for rows at their own time scales: one stride for the call, a step per row), the settling at
  `dt_nd_min`, then `stride` steps a frame, a frame written after each `stride` steps, and no step past the last frame.
  The step and its root are each rounded once from double, as `sdeint.step_tensors`. (A stride per row would be a new
  clock, with a new `RECORD_CLOCK` name; not in phase 2.)
- **A guard:** a recording whose fine steps from the first frame reach 2^24 (where the drive's exact phase stops being
  exact, and a float32 step count stops counting) is refused before anything is spent, under the experiment. The 3D
  model's box stays far below it (2.4 M at most); a box with a wider span of time scales could reach it.
- **The steps** exactly as section 2 states them, in that order of operations, compiled with the compiler's default
  contraction; the corrected step wherever the model admits it, the plain otherwise.
- **The noise:** counter-based Philox4x32-10 normals in registers (section 6D), Box-Muller in float32.
- **The drive**, inline from each recording's condition: at each entry point the sum of its components, divided by
  that entry point's own scale for the row (named in the box, derived, or the default, as `drives.entry_scales` gives
  it). A tone's phase is formed in cycles, exactly (decision 7): each component's cycles per fine step (recorded and
  settling), computed in double on the host and split into a float and the float of the rest; at fine step n, the
  cycles are the product rounded explicitly, its exact error (by `fmaf`), its fractional part and the small terms;
  then `sinpif`. Right to about 1e-7 of a cycle below the guard's 2^24 steps. A triangle is formed exactly from the
  same cycle fraction. A step switches on at the first fine point at or after its onset, as today's `t >= onset`
  picks it, that index computed in double on the host; an exponential's exponent counts from its exact onset, formed
  as the tone's phase is.
- **What it writes:** each channel's value at every frame, `scale * value + offset` per row, plus its measurement
  noise (white, Gaussian, its own stream), in float32, frame-major so that writes are coalesced (the caller sees
  `(recordings, channels, frames)`); the drive at every frame, from the same arithmetic, for the network's drive
  channel; and the final state.
- **Lengths:** each thread may have its own frame count and output offset.

### D. The random-number contract

- Each call draws its 64-bit Philox key from torch's processor generator, on either target (two 32-bit words, handed
  to the kernel by value, so the card waits for nothing): two calls differ, and restoring the generator reproduces a
  call bit for bit. The card and the processor copy then draw the same normals for the same call (equal to the last
  bits of their maths libraries). No graph capture draws anything, so a seeded run is reproducible whatever ran before
  it (phase 1's first remedy). A fixed set's key comes from its seed instead.
- The counter is (fine step, block, the recording's global index, stream): a recording's normals depend only on the
  key, its place and the step, so a batch split into parts reproduces the whole batch bit for bit and the planner may
  split freely. Stream 0 is the dynamics'; stream 1, the measurement noise's, is keyed by the caller's noise seed
  (`simulate_recordings`' `noise_seed`, as phase 1 has it), so that the noise stays seeded apart from the dynamics.

### E. Memory and the planner

A launch holds its output (rows x recordings x channels x frames, 4 bytes) and the final state; no time segments, no
fine-point buffer, no drive tensor. Rows are split to fit the budget, which changes no number (section 6D). At 2,048
rows, 32 recordings and the 99th percentile's 55,268 frames the output is 13.5 GiB in float32, so such batches split.

### F. What a training reads: fresh rows

Decision 2. Every pass simulates new rows: phase 2 provides the call the trainer makes (rows' parameters, starts and
designs in; frames on the card, the drive at the frames and the final states out), and the trainer (phase 3) calls it
each pass. A fixed set for validation and calibration is fixed by its seed, not stored: the random-number contract
makes it bit for bit the same each time it is simulated on one target (about 25 ms a thousand rows of 16 recordings
on the card), and the same normals on the other. Nothing large is stored; the observation design's kept set of traces
(part D's float16 storage, its commits and its extension) is not built. A stopped training resumes from its saved
generator states.

This amends the observation design: its decision 6 and part D's "What a training reads" (fresh rows, not a kept set),
part D's "Their computation" (the generic statistics are computed with each pass's rows, not once and stored), and the
wording of its phases 2 and 3 (phase 3 trains on fresh rows). When the new design's trainings arrive (phases 3 and 4),
`CLAUDE.md`'s lines on a fit saved "when its rows are in a kept simulation set" and a resume that "reads the simulation
set back first" become false for them and are edited then, on the owner's yes.

### G. Records and identity

The new design's records (a training's rows, its fixed set's seed) name the simulator by a version (`fused/1`, raised
by hand when the simulated law changes, as `RECORD_CLOCK` is), with the record clock and the step (decision 5, the
observation design's part H). Today's identity and today's stored sets are untouched.

### H. Retiring today's simulator

With phase 4's deletions (decision 4): the prior's stability screen, the simulated observation, the predictive check,
calibration and the diagnostics move to the kernel; then `core/Solvers/sdeint.py`, the simulator classes and the
TorchScript steps go. The checks then compare the kernel against a small reference written for the tests: the model's
own closures, stepped one step at a time in plain Python, simple enough to trust by reading.

## 7. Verification, for every typed model

Automatic, since nobody hand-checks a model; each written red first in the build, as the spike's were.
1. **Pointwise:** an evaluation kernel prints every drift, noise strength, intermediate and channel, evaluated at
   random states, parameters and drives in the box, at ±0 and at the smallest numbers, against today's closures:
   equal to the bit compiled without contraction, within float32's tolerance (per column) with it. Every shipped
   typed model, and a synthetic model that uses every function and every power case of the grammar, runs of numbers,
   a number intermediate, and noise strengths that go negative and NaN.
2. **The step on shared normals:** the kernel reading the normals today's compiled step is handed, a short
   integration of each shipped model, driven and not: plain equal to the bit, corrected within a float32 tolerance.
   After phase 4, against the test reference.
3. **The random-number contract:** two calls differ; the recordings of one row differ; a restored generator
   reproduces a call bit for bit; a batch split in two equals the batch run whole; Philox's known answers.
4. **Failures** (decision 9): a refused constant is a `Refusal` keyed to the model before anything is spent; a forced
   failure to compile, load or test-launch on the card sends a small job to the processor copy with a warning in its
   run's log and refuses a training before it starts; a forced failure mid-run stops it with a clear error.
5. **Double precision:** none in any shipped model's PTX, both steps, but NVIDIA's three instructions in sin, cos and
   tan; the scan finds a slip in a kernel that has one.
6. **The drive** against the exact tone over a long recording, with an offset and a force scale, to 2e-6 of its
   amplitude; a step's onset at its whole index.
7. **The processor copy:** pointwise against the closures on the processor (a float32 tolerance: its maths library is
   not NVIDIA's); the same Philox words as the card's; on shared normals within a float32 tolerance of the card's
   kernel; in law against it (below).
8. **The law:** phase 0's statistics, |z| < 4.5, the typed 3D model spontaneous and driven, the card's kernel against
   today's simulator (until phase 4) and the processor copy against the card's kernel: in the fast gate at a reduced
   size (gpu-marked, about half a minute of the card), and at full size in the phase's card check.
9. **Printer units**, on the processor: each node's printed text, the literal rule, a refused constant.
10. **Speed:** the speed table of section 3 again, and the processor copy against today's processor path at 64 rows
    (its bar: at least ten times, the card's own; section 10).
The fast gate runs 1 to 9 (the card's parts gpu-marked). The card smoke gate and the slow set do not change in phase 2
(today's paths, which they exercise, do not change); the phase's card check is a set of command lines in its
workspace, each under an hour, its results recorded with the phase's gates, as phase 1's was. The gates are rewritten
with phase 4's deletions. `CLAUDE.md`'s sentence that counts the gpu-marked tests by file gains the new file, on the
owner's yes, in the plan.

## 8. What must not change

The plain and corrected steps as today's simulator computes them, the record clock and float32 on the card; the
training's geometry and the network (the observation design's); the named training code (the simulator stays out of
`FIT_CODE`); anything a user can run today (today's paths keep today's simulator until phase 4); no long run (the
owner's, from the window); nothing shippable cites this document or the working record; a model file's format changes
only with the owner's approval (none is needed); a new dependency only as approved (Zig's compiler, decision 6),
declared in `pyproject.toml` and pinned in `uv.lock` and `requirements.txt` (the test that holds the two equal
covers it).

## 9. The owner's decisions (27 November 2026)

Each put with a recommendation, in plain words, in three batches.

| # | Question | Answer |
|---|---|---|
| 1 | The go or no-go threshold | Ten times a call at the training geometry (recommended): **go**. |
| 2 | What a training of the new design reads | Fresh rows on every pass (recommended), with a small fixed set for checking and calibration. |
| 3 | How PRISM reaches NVRTC | Its own small binding over the library torch ships (recommended). |
| 4 | Whether today's simulator stays permanently | Asked first whether it would go in the end ("are we not getting rid of the old simulator when we are done?"); on the explanation, it is removed with phase 4's deletions (recommended), the checks then comparing against a small test reference and a failed card kernel falling back to the processor copy. |
| 5 | Where the kernel is named | In the new design's records (recommended); today's identity untouched. |
| 6 | Whether the processor needs the speed-up | Yes, a processor copy (against the recommendation, the card only); built with Zig's C compiler shipped as a Python package (recommended among three routes). |
| 7 | The drive's phase | Formed exactly on the kernel (recommended). |
| 8 | sin, cos and tan and the double-precision check | Asked why double precision is not allowed, and whether exp or tanh carry it too; on the explanation (single precision as today's simulator computes, double about 64 times slower on this card; measured: only sin, cos and tan carry it), the check allows exactly those three functions' instructions (recommended). |
| 9 | A failure on the card (raised by the builder's check of this document, at a training's size) | As proposed (recommended): built and test-launched before anything is spent; a small job falls back to the processor copy, a training is refused up front; a failure mid-run stops with a clear error, a training resuming from its last save. |

## 10. Calls made without the owner

- The re-verification of the prompt's facts done inline rather than shared out to agents: each was a single lookup.
- The kernel compiled with the compiler's default contraction: it then equals today's graphed plain step to the bit.
- No disk cache for compiled kernels (a departure from the prompt's item 10): NVRTC takes 0.03 to 0.13 s a kernel and
  the driver caches the machine code it builds; cost if wrong, a fraction of a second a kernel a process.
- Compiled on first use in the calling thread, not at model load (model load runs on the window's thread).
- The kernel taken where frames are made, not where a step is chosen (a departure from the prompt's item 10, forced by
  the kernel returning frames).
- The fixed validation set fixed by its seed rather than stored.
- The call's key drawn from torch's processor generator on both targets, so that the card and the processor copy draw
  the same normals; the measurement noise keyed by the caller's noise seed, as phase 1 keeps it apart.
- The record clock as today's (one stride a call, a step per row); a stride per row left for a later, named clock.
- The kernel writes the drive at the frames too, so the network's drive channel carries the exact phase.
- A step's onset at its whole fine index, an exponential's exponent from its exact onset; each entry point divided
  by its own scale.
- The guard at 2^24 fine steps, refused before anything is spent.
- The processor copy's bar: at least ten times today's processor path at 64 rows, the card's own bar (an estimate from
  the arithmetic puts it far above). Its compiled library, which ctypes must load from disk, goes in a folder of the
  process's own under the system's temporary folder, with Zig's cache pointed there too; nothing persists between
  processes and no new root is added to `core/config.py`.
- The gates unchanged in phase 2 (section 7): the kernel's checks join the fast gate, the full-size law and the speed
  table are the phase's card check.

## 11. Left to the builder

The modules' exact boundaries; the launch's block size; how a launch packs rows of one recording; per-thread lengths
and output offsets; the processor copy's threading (threads over slices of recordings through ctypes, or threads in
C) and Zig's compiler flags; the reduced size of the slow set's law check; the planner's exact formula; the exact
call phase 3's trainer makes.

## 12. The build, in outline (for the plan)

Phase 2's tasks, each built by one Opus builder and read by Sonnet and Opus, then the three-reader review of the
phase, one fix wave and its re-read, and the gates on the final head (the fast gate, the card smoke gate, the slow
set): the printer and its checks (1, 9); the binding, the double-precision check and the failures (4, 5); the kernel
on the card with the random-number contract, the drive and the step checks (2, 3, 6); the processor copy and its
dependency (7, 10); the integration into `simulate_recordings` and the call for phase 3's trainer, with the planner and
the reduced law check (8); the guide's pages and the card check. `CLAUDE.md`'s lines that change (the gpu-marked
tests by file; the environment's list of libraries, which gains Zig's compiler) are proposed in the plan for the
owner's yes. Three comments phase 1 parked for this phase go to
the builder of the integration: `tests/test_recordings.py:552`'s docstring, `tests/conftest.py:126-127`'s and
`core/SBI/recordings.py:32-36`'s module docstring (one noise generator a call, not a recording).
