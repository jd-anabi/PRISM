# The observation design's phase 2: the fused simulator for typed models — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (the owner's method: one Opus builder per task, two readers per task, Sonnet and Opus; the three-reader review once at the phase's end, one fix wave and its re-read; the gates on the final head). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A simulator generated from each typed model's grammar and run as one fused kernel: on the card through NVRTC, and from the same printed C on the processor through Zig's C compiler. One thread a recording, the record clock inside the kernel, Philox normals in registers, the drive inline with its phase formed exactly, only the frames written. It becomes the engine of `simulate_recordings` (the new design's path, which no front end calls yet), and the call phase 3's trainer makes for fresh rows on every pass. Today's paths keep today's simulator.

**Architecture:** `core/Models/cuda_model.py` prints a model's drift, noise, intermediates and channels as float32 C (a sibling of `_print_torch`). `core/Solvers/nvrtc.py` compiles to PTX with the NVRTC library torch ships, scans the PTX for double precision, and loads and launches on torch's stream. `core/Solvers/fused.py` holds the kernel's template (the record clock, both steps, Philox, the drive, the channels), its launch and its planner. `core/Solvers/cpu_kernel.py` compiles the same template for the processor with `python -m ziglang cc` and runs it on every core through ctypes. `core/SBI/recordings.py` gains the engine argument and the failure rules.

**Tech Stack:** Python 3.12.12 (`.venv`), torch 2.9.0+cu130 (NVRTC `nvrtc64_130_0.dll` in `torch/lib`; `torch.cuda._utils` for the module load and the launch), sympy 1.14.0, ctypes, pytest 9.1.1; new: `ziglang` (Zig's C compiler, a Python package), pinned.

**Spec:** `docs/superpowers/specs/2026-11-27-fused-simulator-design.md` (approved 27 November 2026, commit `89ac9745`), all of it; the observation design `docs/superpowers/specs/2026-11-23-observations-as-data-design.md`, as the spec amends it (its section 6F). The spike this builds from, with its checks, is in the untracked workspace `.superpowers/sdd/2026-11-27-fused-simulator-design/spike/` (`fused.py`, `test_fused.py`): a reference for the arithmetic, not code to copy unread.

**Approved by the owner on 27 November 2026** ("Approve it"), with `CLAUDE.md`'s two passages as proposed ("Yes, as proposed").

**This phase adds a dependency** (`ziglang`, the owner's decision 6). It edits no model file format and no named training code: nothing in `fit_state.FIT_CODE` or `FIT_CONSTANTS` changes.

## The questions for the owner

None open: the nine decisions are the spec's section 9. **`CLAUDE.md`'s two passages** below were put to the owner with this plan and approved as proposed; each is edited in the task that makes it true, in its own commit.

1. *Environment* (Task 3), the parenthesis after "uv's own CPython 3.12.12": add ", `ziglang` <version> (Zig's C compiler, which compiles the simulation kernel for the processor; nothing to install by hand)".
2. *Tests* (Task 5), the parenthesis listing the gpu-marked tests by file: add the new files and their counts as built (`tests/test_kernel_printer.py`, `tests/test_fused_kernel.py`, `tests/test_cpu_kernel.py`, and the gpu-marked additions to `tests/test_recordings.py`).

## Calls made without the owner (the spec's section 10, and these)

1. The evaluation kernel (the pointwise check's) lives in the tests, not in `core/`: only tests call it.
2. `simulate_recordings` is the call phase 3's trainer makes; no second entry point is added (its `recordings=` already takes a batch's slots, its `rescale` the batch's time scale).
3. One launch covers every recording slot of a call that shares a clock; slots of different lengths launch apart (the builder may merge them with per-thread lengths, the spec's section 6C).
4. Zig's compiler is pinned at the newest release that is at least two weeks old on the day of Task 3, read from PyPI.

## Global Constraints

- **Nothing a user can run today computes anything different:** `gen_obs`, training, the observation, the prior's screen, the predictive check, chi and forced mode keep today's simulator; `core/Solvers/sdeint.py` and `core/Simulator/` are not edited. Only `simulate_recordings` (no front end calls it) takes the new engine.
- **The arithmetic** (the spec's sections 2 and 6B-6C): the plain step `(x + f dt) + (g dW) sqdt`; the corrected step `e0 = (g dW) sqdt`, `xp = (x + f dt) + e0`, `x' = (x + (0.5 (f + f_end)) dt) + 0.5 (e0 + (g_end dW) sqdt)`; g = `sqrtf(2 D + 0)` additive, `sqrtf(clamp(2 D + 0, 0))` (NaN kept) when any noise strength reads the state; the record clock as `core/SBI/clock.py` gives it; the step and its root each rounded once from double. Float32 on the card; no double precision in its PTX but NVIDIA's three instructions inside sin, cos and tan (decision 8).
- **The random numbers** (6D): Philox4x32-10, counter (fine step, block, the recording's global index, stream); the call's key two 32-bit words drawn from torch's processor generator (or from a seed); stream 1, the measurement noise, keyed by the caller's `noise_seed`.
- **Knobs and refusals:** every knob an argument, never a config write; no public stage mutates its configuration; every pre-spend refusal a `core.refusals.Refusal` with a field key (`model` for a constant the printer refuses, `experiment` for the 2^24 guard, as named in the tasks); stage messages are `logging` records.
- **Nothing shippable cites the working record:** no file under `core/`, `tests/` or `docs/guide/`, nor the prose files, names the spec, this plan, STATE, a phase or a decision number, "spike" or "kernel check" labels; reasons are written out in words (`tests/test_source_hygiene.py`).
- **Paths:** the processor copy's library and Zig's caches go in one folder of the process's own under `tempfile.gettempdir()`; no new root in `core/config.py`, nothing persists between processes; no literal `Resources/` or `Artifacts/` path.
- **The suites and the card:** one pytest process at a time, no source edit while a suite runs, long suites in the background, logged. No `uv sync`, `uv lock`, `uv add` or `uv run` while a suite or the window runs. Each run on the card an hour or less, from the command line, with the card to itself; a script that imports torch runs with a timeout and `KMP_DUPLICATE_LIB_OK=TRUE`. Card tests are `pytest.mark.gpu`. Nothing under `Artifacts/` is written.
- **Builders and commits:** per commit, the suites edited and their direct importers; the broad set (`pytest -m "not slow"` over the files the task touches and their importers) once, before the task's last code commit. Commits on local `main`, one per logical step, short messages ending with the Co-Authored-By line, never amended; the owner pushes. Files written with the Write and Edit tools. The clock is read before a time is written. Commands below run from the repository's root as `& .\.venv\Scripts\python.exe -m pytest <files> -q`.

## Review Focus

1. A state that blows up mid-recording (a division by a variable that reaches 0, an overflow) must give non-finite frames where today's simulator gives them, leave every other recording of the call untouched, and neither crash nor hang. *Task 2: `test_a_recording_that_blows_up_spoils_only_itself`.*
2. A condition with an offset and no amplitude (or an amplitude of 0 with an offset) must still drive the model: no shortcut may take "amplitude 0" for "no drive". *Task 2: `test_an_offset_alone_drives_the_model`.*
3. A batch the planner splits must be split by rows, never inside a row's recordings, and must equal the batch run whole, bit for bit; a row run alone at its global place must equal that row of the batch. *Task 2: `test_a_split_batch_equals_the_whole`, `test_a_row_run_alone_at_its_place_equals_that_row`.*
4. Measurement noise of 0 must draw nothing and leave the channels bit for bit the noiseless run's; noise above 0 must have its standard deviation and never move the dynamics' noise. *Task 2: `test_measurement_noise_is_its_own_stream`.*
5. The processor copy's temporary folder may sit under a path with spaces or letters outside ASCII (a user's profile); compiling and loading must work there. *Task 3: `test_the_copy_compiles_under_a_path_with_spaces_and_accents`.*

---

### Task 1: The printer and the compiler

**Files:**
- Create: `core/Models/cuda_model.py`, `core/Solvers/nvrtc.py`, `tests/test_kernel_printer.py`.

**Interfaces:**
- Consumes: `core.Models.user_model` (`CompiledUserModel`, `_compile_tree`, `_FUNCS`, `_CONSTANTS`, `_parse_one`, `compile_channel`, `ModelParseError`).
- Produces:
  - `cuda_model.f32_literal(value: float) -> str`: the nearest float32 to the double, its shortest round-trip decimal, an `f` suffix, a negative one in parentheses; a non-finite value or a float32 overflow raises `ModelParseError(..., field="model")`.
  - `cuda_model.print_c(expr: sympy.Expr, name_src: dict[str, str]) -> str`, the rules of the spec's section 6B (a leading run of numbers folded in double through `_compile_tree` and rounded once; torch's Pow rules: 0 -> `1.0f`, 1 -> the base, 0.5 / -0.5 / -1 tested on the double -> `sqrtf` / `rsqrtf` / a reciprocal, 2 / 3 / -2 tested after rounding to float32 -> `prism_sq` / `prism_cube` / one over `prism_sq`, else `powf`; `fabsf`; `prism_sign`).
  - `cuda_model.channel_exprs(compiled, channels: list[tuple[str, str]]) -> list[sympy.Expr]` (refuses what `compile_channel` refuses).
  - `cuda_model.model_source(compiled, channels) -> str`: the device functions `prism_eval(const float* x, const float* f, const float* p, float* dx, float* g, float* dd, float* im)` and `prism_channels(const float* x, const float* p, float* ch)`, intermediates once each in declared order, number intermediates folded as `_step_sources` folds them; target-neutral C (the target's prelude supplies `prism_sq`, `prism_cube`, `prism_sign`).
  - `nvrtc.CompileError(RuntimeError)` carrying NVRTC's log.
  - `nvrtc.compile_ptx(source: str, name: str, *, fmad: bool = True, arch: str | None = None) -> bytes` (`--gpu-architecture=sm_<arch>`, `--std=c++17`, `--fmad=`; no fast math; the card's architecture when `arch` is None).
  - `nvrtc.double_precision_lines(ptx: bytes) -> list[str]` and `nvrtc.unexpected_double_precision(ptx: bytes) -> list[str]` (the lines left once NVIDIA's three instructions inside sin, cos and tan are allowed: `cvt.rn.f64.s64`, `mul.f64` by that routine's constant, `cvt.rn.f32.f64`, each once per call site).
  - `nvrtc.load(ptx: bytes, name: str) -> nvrtc.Function`, called as `fn(grid, block, args)` on torch's current stream; `args` take tensors (pointers), `int` (32-bit), `float` (32-bit) and `nvrtc.U32(value)` (an unsigned 32-bit word).

- [ ] **Step 1: Write the failing tests** in `tests/test_kernel_printer.py` (the gpu ones marked `gpu`). On the processor:
  - `test_a_literal_is_the_float32_torch_rounds_to`: `f32_literal(0.1) == "0.1f"`, `f32_literal(-0.5) == "(-0.5f)"`, `f32_literal(2.0) == "2.0f"`, `f32_literal(1e-30) == "1e-30f"`; `float(np.float32(...))` of each equals `float(np.float32(value))`.
  - `test_a_constant_that_is_not_finite_is_refused`: `inf`, `nan`, `1e39` raise a `Refusal` with `field == "model"`.
  - `test_a_leading_run_of_numbers_is_folded_in_double`: `print_c(sympify("1 + pi + x"), {"x": "x0"})` is `"(4.1415925f + x0)"` (the float32 of 1.0 + math.pi, not of 1.0f + 3.1415927f); the same for `2*pi*a*y`.
  - `test_each_power_takes_torchs_rule`: for exponents 0, 1, 0.5, -0.5, -1, 2, 3, -2, 2.0000000001, 2.5 and a symbol, the printed text is `1.0f`, the base, `sqrtf(`, `rsqrtf(`, `(1.0f / `, `prism_sq(`, `prism_cube(`, `(1.0f / prism_sq(`, `prism_sq(`, `powf(`, `powf(` respectively.
  - `test_no_users_name_is_printed`: no variable, parameter, intermediate or entry name of the shipped models occurs in `model_source`.
  On the card:
  - `test_printed_expressions_equal_the_closures_without_contraction` and `test_printed_expressions_match_the_closures_with_contraction`, for the three shipped typed models and a synthetic one: the spike's `test_fused.py` checks of those names, with their synthetic model (every whitelisted function and Pow case, leading runs, a number intermediate, a noise going negative and one going NaN) and their rows at +-0 and +-1e-30; the evaluation kernel's template a helper of the test file. Exact (`torch.equal`, NaN where NaN) without contraction; per column `|got - want| <= 1e-5 |want| + 1e-6 max|want|` with it.
  - `test_no_double_precision_but_nvidias_trigonometry`: `unexpected_double_precision` of each shipped model's `model_source` wrapped in a one-thread kernel is `[]`; a kernel calling `sinf` has exactly three `double_precision_lines` and no unexpected one; `y[i] = x[i] * 0.1 + 1.0` has unexpected ones.
  - `test_a_compile_error_carries_nvrtcs_log`: a source with a syntax error raises `CompileError` whose text holds the bad token.
- [ ] **Step 2: Run** `tests/test_kernel_printer.py -q`. Expected: they fail (no module).
- [ ] **Step 3: Implement** `core/Models/cuda_model.py` and `core/Solvers/nvrtc.py` (NVRTC by ctypes over `torch.cuda._utils._get_nvrtc_library()`; the module load and the launch over `torch.cuda._utils._get_cuda_library()`, the stream `torch.cuda.current_stream().cuda_stream`).
- [ ] **Step 4: Run** `tests/test_kernel_printer.py tests/test_source_hygiene.py tests/test_user_model.py -q`. Expected: all pass. **Commit**: "A C printer for typed models, and the runtime compiler".

### Task 2: The kernel on the card

**Files:**
- Create: `core/Solvers/fused.py`, `tests/test_fused_kernel.py`.

**Interfaces:**
- Consumes: Task 1; `core.SBI.clock.FrameClock` (its `stride`, `step`, `n_transient`, `transient_step`, `n_points`, `dt_exp`, `t_scale`, `per_row`); `drives.Component`, `drives.entry_scales`, `drives.component_in_cell_units`.
- Produces:
  - `fused.MAX_FINE_STEPS = 2 ** 24`; `fused.SIMULATOR_VERSION = "fused/1"` (raised by hand when the simulated law
    changes, as `RECORD_CLOCK` is).
  - `fused.Key = tuple[int, int]`; `fused.draw_key() -> Key` (two words from `torch.randint` on torch's processor generator); `fused.key_from_seed(seed: int) -> Key`.
  - `fused.build(compiled, channels, *, corrected: bool, fmad: bool = True, normals_from_buffer: bool = False) -> fused.Kernel`, cached in memory by its generated source; refuses (via Task 1) what the printer refuses; `corrected=True` on a model that keeps the plain step raises `ValueError`.
  - `fused.pack_drive(compiled, conditions: list[list[drives.Component] | None], scales: torch.Tensor, clk: FrameClock, rows: int, recordings_per_row: int) -> torch.Tensor`: each thread's components (sin, triangular, step, exponential) at each entry point, in cell units, with a tone's cycles per fine step (recorded and settling) split into two floats from double, a step's onset as the first fine index at or after it, an exponential's exact onset; `scales` one per row and entry point, as `drives.entry_scales` gives them.
  - `fused.simulate(kernel, *, params: Tensor (rows, P), inits: Tensor (rows * recs, V), clk: FrameClock, recordings_per_row: int, drive: Tensor | None, channel_scale: Tensor (rows, C), channel_offset: Tensor (rows, C), measurement_noise: Tensor (C,), key: Key, noise_key: Key, row0: int = 0, normals: Tensor | None = None) -> fused.Result`; `Result(channels: Tensor (rows * recs, C, frames), drive: Tensor (rows * recs, E, frames), final: Tensor (rows * recs, V))`, float32 on the card. Refuses before launching, `Refusal(field="experiment")`, a clock whose fine steps from the first frame reach `MAX_FINE_STEPS`.
  - `fused.peak_elements(rows: int, recordings: int, channels: int, entries: int, frames: int, n_vars: int) -> int` and `fused.rows_that_fit(...) -> int` against `pipeline.sim_memory_budget_elements(device, dtype)`; `simulate` splits rows to fit and halves on an out-of-memory, the result unchanged.

- [ ] **Step 1: Write the failing tests** in `tests/test_fused_kernel.py` (marked `gpu`):
  - `test_philox_gives_random123s_known_answers` (the three vectors of the spike's test).
  - `test_two_calls_draw_different_noise`, `test_the_recordings_of_one_row_draw_different_noise`, `test_restoring_the_generator_reproduces_a_call_bit_for_bit` (torch's processor generator state), `test_a_seed_reproduces_a_call_bit_for_bit` (`key_from_seed`).
  - `test_a_split_batch_equals_the_whole` (Review Focus 3: a budget forced small through `pipeline`'s budget cap so `simulate` splits; `torch.equal`) and `test_a_row_run_alone_at_its_place_equals_that_row` (`row0=k`).
  - `test_the_plain_step_is_todays_to_the_bit` and `test_the_corrected_step_follows_todays`: for each shipped model (the corrected step where it admits it), 300 fine steps (100 settling, then 50 frames 4 apart), 512 rows, spontaneous and driven, the kernel reading the normals and the drive today's compiled step (`compiled_step_fn`, `corrected_step_fn`) is handed in a loop, the compiled step called twice on throwaway inputs first (torch's executor profiles a scripted function's first runs before it fuses it): plain `torch.equal`; corrected `rtol=atol=1e-4`. A plain step that is not equal to the bit is a finding for the owner, not a tolerance to widen.
  - `test_each_drive_kind_follows_its_exact_form`: over 60 s at stride 12 and t_scale 3.55 ms, a tone (226 Hz), a triangle, a step (onset 1.2345 s) and an exponential (decaying, onset 2 s, tau 0.7 s), each with an offset and a force scale of 4, against the exact float64 forms on the double times: within `2e-6 * amp / scale`; the step switches at the first fine point at or after its onset; today's float32 tone (`drives.carrier`) misses the bound by less than 2 %.
  - `test_a_recording_past_the_guard_is_refused`: a clock of `MAX_FINE_STEPS` fine steps raises `Refusal`, `field == "experiment"`, before any launch (the launch monkeypatched to fail).
  - `test_a_recording_that_blows_up_spoils_only_itself` (Review Focus 1): a typed model `dx/dt = 1/x` from x = 1e-3 beside rows from x = 1: the first rows' frames non-finite from where they blow up, the others finite and equal to a run without them.
  - `test_an_offset_alone_drives_the_model` (Review Focus 2): a condition of amplitude 0 and offset 0.5 gives a different trajectory from no condition, equal to a constant drive of 0.5 over the scale.
  - `test_measurement_noise_is_its_own_stream` (Review Focus 4): noise 0 gives the noiseless channels bit for bit; noise 2.0 changes the channels by a standard deviation within 3 % of 2.0 and leaves `final` bit for bit.
  - `test_the_drive_at_the_frames_is_the_one_simulated`: `Result.drive` equals the drive the kernel used at each kept frame (the probe of the spike's `drive_probe`, at the frame indices).
- [ ] **Step 2: Run** `tests/test_fused_kernel.py -q`. Expected: they fail (no module).
- [ ] **Step 3: Implement** `core/Solvers/fused.py`: the card's prelude (`__umulhi`, `sinpif`, `sincospif`, `__fmul_rn`, `__fsub_rn`), the template of the spike's `_kernel_body` extended to the four kinds and several components an entry point, written frame-major and returned as views `(recordings, channels, frames)`, launched with block 128.
- [ ] **Step 4: Run** `tests/test_fused_kernel.py tests/test_kernel_printer.py tests/test_drives.py tests/test_gpu_paths.py -q`. Expected: all pass. **Commit**: "The fused simulation kernel on the card".

### Task 3: The processor copy

**Files:**
- Create: `core/Solvers/cpu_kernel.py`, `tests/test_cpu_kernel.py`.
- Modify: `pyproject.toml`, `uv.lock`, `requirements.txt` (the dependency); `CLAUDE.md` (passage 1, on the owner's yes).

**Interfaces:**
- Consumes: Tasks 1-2 (the template, `pack_drive`, `Key`, `MAX_FINE_STEPS`, `Result`).
- Produces:
  - `cpu_kernel.available() -> bool` (`python -m ziglang version` runs).
  - `cpu_kernel.build(compiled, channels, *, corrected: bool) -> cpu_kernel.Kernel`: the same printed C with the processor's prelude (`__umulhi` by a 64-bit product, a `sinpif`/`sincospif` accurate to 2 float32 units, `rsqrtf` as `1 / sqrtf`, the explicitly rounded product under `#pragma STDC FP_CONTRACT OFF`), compiled by `python -m ziglang cc -O2 -shared` into the process's own folder under `tempfile.gettempdir()` (with `ZIG_GLOBAL_CACHE_DIR` and `ZIG_LOCAL_CACHE_DIR` pointed there), loaded with ctypes; cached in memory by its source.
  - `cpu_kernel.simulate(...)`, `fused.simulate`'s signature and `Result` on the processor (float32), the recordings shared out over `os.cpu_count()` threads (ctypes releases the GIL).

- [ ] **Step 1: Add the dependency:** with no suite and no window running, `uv add "ziglang==<version>"` (call 4), then the same pin in `requirements.txt` in its style. Run `tests/test_install_files.py -q`. Expected: pass. **Commit**: "Zig's C compiler, for the simulation kernel on the processor".
- [ ] **Step 2: Write the failing tests** in `tests/test_cpu_kernel.py`:
  - `test_printed_expressions_match_the_closures_on_the_processor`: the Task 1 checks' points and synthetic model, compiled for the processor, against the closures on the processor tensors, per column within `1e-5 |want| + 1e-6 max|want|`.
  - `test_the_copy_draws_the_cards_philox_words` (`gpu`): Random123's known answers, and the card's words for 1,000 counters, equal.
  - `test_the_copy_follows_the_card_on_shared_normals` (`gpu`): the typed 3D model, 256 rows, the Task 2 short integration, both steps: the copy's frames within `rtol=atol=1e-4` of the card's.
  - `test_the_copy_compiles_under_a_path_with_spaces_and_accents` (Review Focus 5): `tempfile.tempdir` pointed at a folder named `"temp folder é"` for the test; build and run one recording.
  - `test_the_copy_keeps_the_random_contract`: two calls differ; a seed reproduces a call bit for bit; a split batch equals the whole.
- [ ] **Step 3: Run** them. Expected: they fail (no module).
- [ ] **Step 4: Implement** `core/Solvers/cpu_kernel.py`.
- [ ] **Step 5: Run** `tests/test_cpu_kernel.py tests/test_fused_kernel.py tests/test_install_files.py -q`. Expected: all pass. **Commit**: "The simulation kernel on the processor". Then, on the owner's yes, `CLAUDE.md`'s passage 1 in its own commit ("CLAUDE.md: Zig's compiler in the environment").

### Task 4: The engine of an observation's recordings

**Files:**
- Modify: `core/SBI/recordings.py`, `tests/test_recordings.py` (its `:552` docstring among them), `tests/conftest.py:126-127` (its comment).

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces:
  - `simulate_recordings(..., engine: str = "auto", fallback: bool = True, seed: int | None = None)`, the rest unchanged. `engine`: `"auto"` (the card's kernel on CUDA, the processor copy on the processor), `"card"`, `"processor"`, `"today"` (today's simulator, as phase 1 built it). `seed`: the dynamics' key `fused.key_from_seed(seed)` (a fixed set); `None` draws it (`fused.draw_key()`). Stream 1's key is `fused.key_from_seed(noise_seed)`.
  - Before anything is spent: the kernel built and test-launched on two rows. On the card, if that fails: with `fallback` the call runs on the processor copy and logs one warning record in its run; without it, a `Refusal(field="model")` saying the card's kernel could not be built and why. A failure in a launch after that raises `SimulationError` (`core/Simulator/simulator.py`'s), naming the engine.
  - `SimulatedRecording` gains `simulator: str`: `"fused/1"` (either kernel; `fused.SIMULATOR_VERSION`) or `"today"`; its `drive` on the kernels is `Result.drive` in each entry point's unit.

- [ ] **Step 1: Write the failing tests** in `tests/test_recordings.py`:
  - Phase 1's tests that compare with today's simulator to the bit take `engine="today"`; the parked docstring says what the rule holds for (a box a person adds is not held to it in every case) and the module docstring of `recordings.py:32-36` says one noise generator a call.
  - `test_the_kernel_records_what_today_records_in_law` (`gpu`, about 30 s of the card): the typed 3D model at the master cell and two of phase 0's sets, 1,024 recordings of 4 s a side, spontaneous and at the tone: the spectrum's log in 12 bands, the 5 quantiles, the mean, the spread and the lock-in, every `|z| < 4.5`, the card's kernel against `engine="today"` and the processor copy against the card's.
  - `test_each_engine_gives_the_same_shapes_and_frames`: `"card"`, `"processor"` and `"today"` give channels and drives of one shape and frame count, each recording's `simulator` named.
  - `test_a_card_kernel_that_cannot_be_built_falls_back_for_a_small_job` and `test_a_card_kernel_that_cannot_be_built_refuses_without_fallback`: with `nvrtc.compile_ptx` monkeypatched to raise, `fallback=True` runs on the processor copy and logs one warning record; `fallback=False` raises `Refusal` with `field == "model"` before anything is simulated.
  - `test_a_seed_fixes_the_recordings`: two calls with `seed=7` (and one numpy generator seeded alike) are equal bit for bit on one engine.
- [ ] **Step 2: Run** `tests/test_recordings.py -q`. Expected: the new ones fail.
- [ ] **Step 3: Implement** the engine in `core/SBI/recordings.py`: one launch per recording slot over all rows (call 3), the channels' scale and offset from the box per row as today, the planner of Task 2.
- [ ] **Step 4: Run** `tests/test_recordings.py tests/test_fused_kernel.py tests/test_cpu_kernel.py tests/test_drives.py tests/test_experiments.py -q`, then the broad set once. Expected: all pass. **Commit**: "The fused kernel as the recordings' engine".

### Task 5: The guide pages

**Files:**
- Modify: `docs/guide/architecture.md` (the four modules, where the engine is chosen, the failures), `docs/guide/testing.md` (the new tests, their counts, the card check's command lines), `docs/guide/rules-and-traps.md` (a guard line for each Review Focus item and the double-precision rule, with its test), `docs/guide/getting-started.md` and `README.md` (Zig's compiler comes with `uv sync`; no compiler to install), `docs/guide/science.md` (the drive's phase formed exactly; the kernel's law against today's); `CLAUDE.md` (passage 2, on the owner's yes).

- [ ] **Step 1:** Write the pages from the code as built, each sentence checked against it.
- [ ] **Step 2:** Run `tests/test_docs.py tests/test_source_hygiene.py -q`. Expected: all pass. **Commit**: "The guide: the fused simulator". Then, on the owner's yes, passage 2 in its own commit.

### Task 6: The check on the card

**Files:** the workspace's `measurements/` only (`.superpowers/sdd/<the build's workspace>/measurements/`: the scripts, their logs and `results.md`). No repository file.

- [ ] **Step 1: Write the scripts**, each under an hour, the card to itself, `PRISM_VRAM_CEILING_GIB=6`, no store:
  - (a) the full law: the spike's `law.py` through `simulate_recordings` (`engine="card"` against `engine="today"`), phase 0's eight sets, 2,048 recordings of 10 s, 544 statistics, `|z| < 4.5`;
  - (b) the processor copy against the card's kernel in law at 256 recordings of 10 s, the cell's set;
  - (c) the speed: the spec's section 3 tables again through `simulate_recordings`, and the processor copy against today's processor path at 64 rows (its bar: ten times).
- [ ] **Step 2: Run them** in the background with timeouts, logged; write the numbers into `results.md` with the commands and the clock's times. A failed comparison goes to the owner before anything changes.

### The phase's end

- [ ] **The three-reader review** of the whole phase (`git diff 89ac9745..HEAD`, the check's `results.md` beside it), then one fix wave and its re-read, through superpowers:requesting-code-review and superpowers:receiving-code-review.
- [ ] **The gates**, each result read and named (superpowers:verification-before-completion): the quiet fast gate in one process, in the background, logged; the card smoke gate with run 5's drill exactly as `docs/guide/testing.md` gives them, `$LASTEXITCODE` after each (the phase adds code that moves tensors); the slow set only if `git diff --stat 89ac9745..HEAD -- core/` shows a file its three tests run; no diagnostic card (`core/diagnostics` is not touched).
- [ ] **New times of record** in `docs/guide/testing.md` and STATE's gate table together.
- [ ] **STATE and the memory updated;** the owner's report: what landed, the checks' numbers with their commands, the gates and their times, the calls made without the owner, and what is left for the owner (push; the next phase's prompt).
