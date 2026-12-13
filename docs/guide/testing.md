# Testing

Checked against commit ff7f5cb7.

This page is for whoever changes the code: the interpreter and the environment a check needs, the
test gates and their markers, the two runs on the graphics card that no suite replaces, the command
lines that run the fused simulator's and the hybrid representation's card tests alone, with the
statistic sets' speed on the card, what a green suite does not certify, and notes for writing
tests. What each flag means is on [The command-line tool](command-line.md), and the rules the tests
pin are on [Rules and traps](rules-and-traps.md).

## Environment and interpreter

- The interpreter is `.venv\Scripts\python.exe`, the Python of the environment `uv sync --locked`
  builds in the repository's folder: Python 3.12.12, on uv's own CPython, with the same library
  versions as the conda environment PRISM ran in until November 2026 (torch 2.9.0+cu130 and PySide6
  6.9.3 among them), and one library that environment did not have, `ziglang` 0.17.1, Zig's C
  compiler, with which the fused simulator compiles its kernel for the processor
  ([The fused simulator](architecture.md#the-fused-simulator)). The `python` on PATH is a different
  interpreter, with none of the dependencies.
  Every `python` on this page means `.venv`'s; the card's command lines below call it `$py`.
- sbi 0.26.1 is installed, as `requirements.txt` pins it, with its two new dependencies, skorch and
  tabulate (since 1 October 2026; sbi 0.25.0 before). A later upgrade must check again that sbi's
  trainer still summarises each pass and still prints its epoch counter: the training stage wraps that
  summary to save the fit and to say each epoch in one record (`core.SBI.train`), and a stop asked for
  in the window while the flow trains is taken at the next line the run writes, the epoch's record or
  sbi's counter; with neither, the stop waits for the whole fit instead of one epoch
  ([The window](architecture.md#the-window)). It must also keep `tests/test_fit_saving.py` green:
  saving a training as it goes and resuming it read and write sbi's private trainer attributes (the
  per-pass summary, the network builder, the counters, the best weights and the histories), and that
  file's resume tests are the alarm for an sbi whose trainer no longer resumes the very fit it stopped.
  Calibration TARP numbers from before the 0.26.1 upgrade
  are not comparable with those after it
  ([Reading calibration honestly](science.md#reading-calibration-honestly)).
- Run every check from the repository root. The code finds its two roots from its own location
  ([Inputs and records](getting-started.md#inputs-and-records)), but the command lines here give their
  input files as paths relative to the root.

## Environment variables

What each variable sets is under [Environment variables](command-line.md#environment-variables); this
is who sets which, for a check.

- `KMP_DUPLICATE_LIB_OK=TRUE` is needed by anything that imports torch
  ([Launching PRISM](getting-started.md#launching-prism) says why). The root `conftest.py` defaults
  it for pytest; both entry modules set it before torch is imported, the tool's (`core.__main__`) and
  the window's (`core.gui.__main__`, as it is imported); and `run.bat` and `run.sh` set it for the
  window too. A bare `python -c` or a script sets neither this nor the next one: set them yourself
  there.
- `QT_QPA_PLATFORM=offscreen` is for headless checks that import PySide6, and only those. The root
  `conftest.py` defaults it; the launchers do not set it, because the window needs a real platform
  plugin.
- `PRISM_RESOURCES` and `PRISM_ARTIFACTS` move the inputs root and the records root
  ([Inputs and records](getting-started.md#inputs-and-records) says when each is read, and which root
  each run writes to). Point `PRISM_ARTIFACTS` at a scratch folder, or wrap the code in
  `core.artifacts.use_store`, to keep a check's records out of the real `Artifacts/`. Inside a running
  process, the default store keeps the root it was first built with, so set the variable before
  anything builds it, or use `core.artifacts.use_store`.
- `PRISM_VRAM_CEILING_GIB` and `PRISM_MEM_LOG_EVERY` are set by nothing here: export them yourself.
  (The window's memory limit, kept in Settings, is put back after every test, so a test cannot
  leave one for the next.)
  [Environment variables](command-line.md#environment-variables) says when each is read, which is
  why setting the second inside a running window changes nothing.
- `PYTORCH_CUDA_ALLOC_CONF` is given an allocator policy by `core/config.py` when it is imported,
  unless one is already exported ([Memory and devices](rules-and-traps.md#memory-and-devices)).

## Test gates and markers

The configuration is in three files: `pytest.ini` (the test folders and the markers), the root
`conftest.py` (the environment defaults and the marker skips) and `tests/conftest.py` (the fixtures
and the session guards).

- **The fast gate** is `python -m pytest -m "not slow" -q`, run as one process, with a target of 16
  minutes. One process, because the session installs its temporary records root once: only a single
  process can catch code that swaps the default store and never puts it back, and a gate split
  across processes hides it. Its time of record is taken in one process on a quiet machine, nothing
  else running: at commit 008342f6, on 11 December 2026, in the uv environment, 4720 passed, 14 skipped
  (the display-marked tests) and 3 deselected (the slow set) in 1 h 8 min 18 s, in the morning, the
  card present, so the gpu-marked tests ran on it; the target of 16 minutes is no longer met. At
  commit 1498fddb, on 8 December, 5133 had taken 1 h 4 min 8 s; at commit 84bb1a27, on 2 December, at night, 4695 had taken 1 h 5 min 46 s; at commit
  187fcfc6, on the evening of 30 November, 4599 had taken 1 h 25 min 43 s; at commit fa3704ea, on
  26 November, 4482 had taken 1 h 25 min 30 s; at commit f84224e9, on 25 November, 4371 had taken
  1 h 14 min 29 s; and at commit f91ac4c9, on 23 November, 4320 had taken
  1 h 21 min 58 s, on an evening the computer ran slower: one of the
  slowest, run in the conda environment and the uv environment back to back that evening, took 117 s
  in both, against 84 s on 21 November. Every simulation in it takes the corrected step, which costs
  about twice the plain step's arithmetic. At f91ac4c9, `--durations=15` named its slowest, all in
  `tests/test_user_sbi.py` but two:
  `test_train_and_validate_without_a_loaded_cell` (272 s),
  `test_calibration_theta_star_lies_inside_the_region_when_one_is_given` (185 s),
  `test_chi_fisher_rotation_builds_over_the_chi_feature_set` (121 s),
  `test_gen_training_data_is_reproducible_from_a_seed_in_every_mode` (118 s),
  `tests/test_fit_saving.py::test_the_stop_the_training_stage_raises_names_the_training_it_kept` (111 s),
  `test_a_resume_keeps_the_stratification_schedule_identical` (93 s),
  `tests/test_tool.py::test_smoke_runs_the_four_stages_and_the_resume_drill_is_loud` (91 s) and
  `test_no_forcing_user_model_full_sbi_pipeline` (91 s).
- **The full run** is `python -m pytest`; budget about three and a half hours, and log it to a file.
  `python -m pytest -m slow --collect-only -q` lists the slow set, the real simulations the fast gate
  leaves out.
- **The slow set**, `python -m pytest -m slow`, is three tests:
  `tests/test_user_sbi.py::test_chi_mode_full_sbi_pipeline`,
  `tests/test_tier1.py::test_smoke_runs_every_stage_on_the_tier1_box` and
  `tests/test_diagnostics.py::test_probes_band_gives_the_same_criteria_on_the_master_cell_and_its_tier1_twin`.
  At commit 008342f6, on 11 December 2026, it ran in 2 h 20 min 23 s, timed whole, without per-test
  times; at commit 1498fddb, on 8 December, in 1 h 17 min 41 s.
  At commit fa3704ea, on 26 November 2026, in the uv environment, it ran in 2 h 39 min 18 s, and these
  three took 6494 s (the chi pipeline), 3028 s (the tier-1 `smoke`) and 18 s (the probes' twin-cell
  check), every simulation in them on the corrected step. At f84224e9, on 25 November, they had taken
  7043 s, 2826 s and 18 s (2 h 45 min 4 s); at f91ac4c9, on 23 November, 4716 s, 3006 s and 18 s
  (2 h 9 min 12 s); and on 21 November, in the conda environment, 3948 s, 2012 s and 13 s
  (1 h 39 min 49 s). The chi pipeline runs on the processor, and its time follows the computer's state
  more than the other two: nothing it runs differs between f91ac4c9 and f84224e9, and its observation,
  timed four times on each of the two commits, alternated, took 17.1 s and 17.2 s on average.
- **The markers**, registered in `pytest.ini` and turned into skips by the root `conftest.py`:
  - `slow`: left out of the fast gate;
  - `gpu`: needs CUDA, and is skipped when `torch.cuda.is_available()` is false; with a card
    present, the gpu-marked tests run on it inside every fast gate: four in `tests/test_gpu_paths.py`
    (an inference on the card, a training stopped on it and resumed, and a kept training and a kept
    narrowing round of today's design each resumed by its name alone, as the command line resumes
    them, all tiny), ten in
    `tests/test_user_sbi.py` (among them that two batches at different steps share one graph
    capture, and that the corrected step's graph equals its eager loop), one in
    `tests/test_diagnostics.py`, the fused simulator's: 19 in `tests/test_kernel_printer.py`,
    all 37 of `tests/test_fused_kernel.py`, 5 in `tests/test_cpu_kernel.py` and 17 in
    `tests/test_recordings.py` ([The kernel's card tests](#the-kernels-card-tests)), and the hybrid
    representation's, the set simulation call's, the set encoder's, the set trainer's, the
    inference's from sets of recordings, the calibration's of a set posterior, its predictive
    check's, its step check's and input use's, its pass rule's, its narrowing round's, the averaged
    set posterior's, the card test's of the whole route, and the prior's screened on the model's own
    kernel: 8 in
    `tests/test_statistic_sets.py`, 5 in
    `tests/test_driven_numbers.py`, 10 in `tests/test_statistics_graphs.py`, 29 in
    `tests/test_training_rows.py`, 1 in `tests/test_hybrid.py`, 23 in `tests/test_set_simulation.py`,
    10 in `tests/test_set_encoder.py`, 11 in `tests/test_set_training.py`, 2 in
    `tests/test_set_inference.py`, 2 in `tests/test_set_calibration.py`, 1 in
    `tests/test_set_predictive.py`, 2 in `tests/test_set_checks.py`, 2 in
    `tests/test_set_pass_rule.py`, 4 in `tests/test_set_rounds.py`, 3 in `tests/test_set_average.py`,
    1 in `tests/test_set_card.py` and 2 in `tests/test_set_prior.py`
    ([The representation's card tests](#the-representations-card-tests)); 209 in all, in twenty-four
    suites;
  - `display`: needs a real screen, and is skipped offscreen. In PowerShell,
    `$env:QT_QPA_PLATFORM = "windows"; python -m pytest -m display; Remove-Item Env:QT_QPA_PLATFORM`
    runs these on the real screen, since the root `conftest.py` only defaults the variable; they
    create hidden native windows, and nothing shows. There are 14: two in `tests/test_look.py`, five
    in `tests/test_pages.py` (the buttons of Training, Inference, the Narrowing round and Checks, each
    held inside the smallest window, and every list of Model and options, Prior and Training shown
    whole at the window's opening size, all with the screen's own metrics)
    and seven in `tests/test_user_models.py`. Four of them
    make for real the requests a run makes of Windows, each on a window never shown, and release each:
    keeping the computer awake, the reason against ending the session, the taskbar's flash, and the
    answer to Windows' question whether the session may end.
- **The window's suites.** The look's, with no engine: `tests/test_look.py`.
  The shell: `tests/test_shell.py` (the rail, the places, the keys, Home, "Continue with these", the
  reopening's offers, one PRISM at a time) and `tests/test_step_chain.py` (the torch-free rules of the
  places and the six steps' states). The run: `tests/test_run_states.py` (its model, controller and
  page, and that nothing of the run's page is hidden under a form at any width),
  `tests/test_run_text.py`, `tests/test_stop_and_close.py` and `tests/test_retry.py`. The kept
  training: `tests/test_fit_saving.py`. The rebuilt steps: `tests/test_pages.py` (the pieces every
  rebuilt page is made of: a fact and its order, the form, "In use", the foot, when a page reads and
  how it hosts a run, and the Tab walk), `tests/test_plans.py` (the plan reader, and the window's lists,
  fills and saves of plans, every step's among them), `tests/test_before_you_start.py` (what each step
  says before it starts, as values) and `tests/test_applied_and_pending.py` (what a step holds against
  what its page shows, the load view, the kept trainings and the kept narrowing rounds, Continue and
  Resume, and the Inference and Narrowing round steps' forms and results). Step 4 has a suite of its
  own, `tests/test_checks.py`: of today's twelve checks, which the step no longer lists and whose
  records a past run's history of today's design still names, what each is, how a record of a
  deciding check is read, and the comparison of a training's unusable driven recordings with its
  prior's audit, which a past run's view reads back; the scratch store of the checks that keep
  nothing; then the checks of a posterior trained on sets of recordings: what each is, how the pass
  rule's record decides a design and how the informing checks read, the headline over the designs and
  the summary the chain and Home read, the card test in a scratch store; and the page: each design's
  block and its result page, the table of the checks that inform, what each press dispatches and
  remembers, the two sizes, how the page is made, and what it never says. Every step that runs
  something on sets of recordings is pinned with the engine standing in: the call each press
  dispatches, with the settings it was handed, and what the step does with the record it returns. The shared stand-ins and builders are
  `tests/_fixtures.py` (`build_window`, `build_part`, `build_inference`, `build_run_host`),
  `tests/_runs.py` (the stand-in run and the window's clock moved by hand), `tests/_dialogs.py` (the
  record of every question, plain Windows message, file chooser and opening),
  `tests/_built.py` (the record of every window and part the builders made, deleted when the test
  ends) and `tests/_window_helpers.py`.
- **The suites of models of your own.** `tests/test_user_models.py`: the compiler of a model's texts
  (the named intermediates, the entry points, the derived scales and the constants, with their
  rules), the generated steps, the model file's versions (the strict reader of version 4, the check
  and the migration of versions 1 to 3, the save, which writes version 4) and the model builder, its
  read-only opening among them; it also holds tests of the program's look, its icons, its start and
  the requests a run makes of Windows, its seven display-marked tests among them.
  `tests/test_drives.py`: a drive at an entry point (`core.drives`) and the conversion of physical
  units into a cell's (`core.Helpers.units`); it writes no file, and registers the two models it
  simulates in memory and takes them out again.
  `tests/test_typed_hair_bundle.py`: the shipped typed 3D hair-bundle model against the built-in
  Nadrowski model, by name (its input files, its starts in every place one is made, its drift, its
  noise, its two generated steps, the corrected step, its drive on the force-scale and the
  temperature boxes, and a short run on the record clock); it writes no file, registers the models
  of your own from their files as the window
  does, and takes out at its end those it registered.
  `tests/test_stepping.py`: the plain stepping of a typed model (`core.Models.stepping`, the fused
  simulator's reference), on the processor: in single precision its whole path is today's compiled
  step's, bit for bit, on both steps, for the typed 3D model and the printer's synthetic model; in
  double precision a path from each shipped cell of the typed 3D model is finite and moves; and the
  corrected step asked of a model whose noise names its own variable is refused. It writes no file,
  and registers the models of your own from their files and takes out at its end those it
  registered.
  `tests/test_experiments.py`: the experiment file (`core.experiments`): the strict reader and every
  problem it names by its place, the reader's rules across the file's parts and against its family,
  the writer, which reads its own text back, the default experiment and the five shipped
  experiments; the bench experiment written from a table in canonical form, its conditions named for
  their tones, the training's channel, frame interval and family held, the same text reused and
  another of its name refused, its folder inside the model's folder of experiments, and a row at
  another frame interval, of too few frames or of frames not whole, or a tone on a family of no one
  entry point refused naming its place; it imports no torch at its top, and writes only into a
  folder of the test's own.
  `tests/test_design_draws.py` (16 tests): the designs a training draws from an experiment's family
  (`core.SBI.design_draws`): every draw within the family's caps; at fixed seeds, the counts against
  the exact law of uniform counts cut by the cap on the recordings in all, the kinds against their
  weights, the settings in their boxes (log-uniform on a log box) and the lengths uniform on their
  grid; the same generator giving the same designs; a family with no spontaneous recording and one
  with no condition; an experiment's own design; a slot's components as a drive's; the tones; the
  tags and their indifference to the order of components; the grid of lengths; and every refusal.
  It writes no file and runs nothing on the card.
  `tests/test_memory_planner.py` (37 tests): the memory planner (`core.SBI.memory`), by which every
  simulation call plans its memory: it imports nothing of today's training; an out-of-memory error
  recognised in each of its forms, a cause cycle among them; the learned cap learning from a failure
  and recovering after clean batches, credited once a training batch; the peak's formula, a long
  settling counted as one segment, and the largest segment of a record clock; the memory limit
  bounding the plan, the environment's variable over the constant, and a value that is no finite
  number, or no number, passed over with a warning; the short form of an error; the release of the
  card's memory, its plans before its cache and nothing on the processor, which never raises; and
  the memory line's cadence, read once, when the planner is imported. It writes no file and runs
  nothing on the card.
  `tests/test_recordings.py` (52 tests, 17 of them on the card): an observation's recordings
  simulated from an experiment (`core.SBI.recordings`). On today's simulator, asked for by name,
  against the observation and the forced drive the simulated observation makes today, with its
  noise and its draws; on every engine, the refusals before anything is simulated, and the same
  shapes from each; on the fused simulator's kernels, the law against today's simulator, the
  card's side with no fallback, the default engine by device, the step each model takes, each
  row's own time scale, scales and offsets, the starts, the seed, the measurement noise's own key
  and shape, the launches of different lengths and their global indices, the guard, the whole
  call's memory counted before anything is built (and, on the card, its peak within the count),
  every launch's layout test-launched before any launch, and what a kernel that cannot be built, a
  card whose free memory cannot be read, an out-of-memory error in reading it or in the card's test
  launch, or a launch that fails, does, the error it is raised as the fused simulator's own; and the
  memory planner's count of a long settling for every box on disk, the check
  of the files that reach an experiment's drives (the recordings path, the trainer's and the set
  simulation calls, the design draws, the set trainer, its records, the inference from sets of
  recordings, the fused simulator and the command line's `sets` family, and no other), and the
  check that no module of the path that trains on simulated recordings, the memory planner among
  them, reads another module's private name. It writes
  nothing but today's observations, into a store of the test's own, and the processor's kernels, into the
  process's own temporary folder, and it registers the models of your own from their files and
  takes out at its end those it registered.
- **The fused simulator's suites.** `tests/test_kernel_printer.py` (27 tests, 19 of them on the
  card): the C printer's rules node by node, on the processor, and a library the binding cannot
  load raised as the binding's own error, with no card; and on the card the printed text
  compiled by NVRTC, against the plain stepping's arithmetic (`core.Models.stepping`), itself held
  to today's compiled step's sources, at random points of each shipped typed model's box and of a synthetic model that uses every function and every power of
  the grammar, the scan of a model's PTX for double precision, a compile error's log, and each kind
  of argument reaching a kernel, from a thread that has run nothing on the card as from any other.
  `tests/test_fused_kernel.py` (37 tests, all on the card): the kernel's step against the plain
  stepping on shared normals, to the bit compiled without the contraction into fused multiply-adds
  and within 1e-4 with it, its random numbers (Random123's published answers, two calls, a
  restored generator, a seed, a split batch and a row alone at its place), its memory budget, each
  drive kind against its exact form, an offset alone, the drive at the frames, the guard, a
  recording that blows up, the measurement noise's own stream and shape, the double-precision scan
  of every shipped model's whole kernel and of each kernel as it is built, its refusal counting the
  lines it found in words that fit the count, what the kernel would misread, and the mixed-clock
  entry, each recording of a launch of three strides by three lengths the one a launch of its own
  stride and length gives, and its guard.
  `tests/test_cpu_kernel.py` (25 tests, 5 of them on the card): the processor's
  copy, its printed arithmetic against the same reference, Random123's published answers and the
  card's Philox words, the counter's second block, the measurement noise kept off the dynamics'
  normals under one key, the random contract however a call's recordings fall into the threads'
  slices, its drive against the card's checks' exact forms, its frames against the card's on
  shared normals, a temporary folder, `TEMP` with it, under a path with a space and an accent, the
  folders of ended processes, its memory budget with a packed drive counted, the guard and what it
  would misread, and Zig's failures, each a `CompileError`, a compile past its time stopped at once.
  The three share `tests/_kernels.py`, beside `tests/_fixtures.py`: the shipped typed models
  registered from their files and taken out again (`shipped_models`), the synthetic model, the
  points the printed expressions are checked at and the reference they are checked against, the
  typed 3D model's parameters, starts, record clock and recording conditions, the card's short
  integration on which a kernel's step is checked, the drives checked against their exact forms on
  either target, with those forms, and Random123's published answers. `tests/test_recordings.py`,
  above, runs the kernels through the recordings path.
- **The hybrid representation's suites** ([The hybrid representation](architecture.md#the-hybrid-representation)).
  `tests/test_statistic_sets.py` (41 tests, 8 of them on the card): the generic set's first 47
  numbers against independent float64 computations of their definitions in numpy and scipy, and
  against known answers; its properties (an offset or a scale, a stationary recording's start, a
  batch against its rows one at a time, float32 against float64) and its edges (a constant
  recording, a non-finite one, no peak); version 3 opening with version 2's numbers, bit for bit;
  today's features bit for bit as today's code computes them, their computation importing nothing
  of today's training; what a set is given and its refusals;
  and choosing (a subset bringing its flags, the groups, the order chosen, the refusals naming the
  nearest names). `tests/test_driven_numbers.py` (22 tests, 5 of them on the card): the generic
  set's 26 driven numbers against known answers (a linear filter's gain and phase, a quadratic
  nonlinearity's second harmonic, a locked tone's coherence and an unlocked neighbour's) and against
  an independent float64 computation (numpy's least squares and FFT) on random tones, on the
  processor and on the card; their flags (a multiple at the Nyquist limit, a component of no
  amplitude or of another kind, two regressors closer than a bin, a constant response, a spontaneous
  recording) and their edges (a response or a drive that is not finite, the drive whether or not it
  holds a tone); and their properties (the tones' order, two at one frequency among them, a batch
  against its rows one at a time, float32 against float64, nothing read back to the processor on the
  card). `tests/test_statistics_graphs.py` (13 tests, 10 of them on the card): the generic set
  computed by captured graphs, a sub-batch at a time, bit for bit as the direct computation computes
  it (1 to 1,000 recordings of 1,000 and 10,000 frames, and 1,000 of 8,577, of every kind,
  spontaneous and driven, with and without tones, and on one entry point; parts of it beside today's
  features; a choice without the driven numbers, which are then not computed); a short last
  sub-batch; the width read at a bucketed bin, bit for bit the exact one's, on the processor too;
  nothing read back inside a captured part; the sub-batches sized by frames; a shape replayed
  without a second capture; the graphs captured again when cuFFT's plan cache has let their plans
  go, whatever transforms ran in between, and the numbers computed directly while it is full;
  `drop`; and the processor's call and the refusals.
  `tests/test_training_rows.py` (36 tests, 29 of them on the card): the trainer's
  simulation call for the typed 3D model on its spontaneous master box: a pass the same however
  memory cuts it, with measurement noise and without; each row on its own clock and at its place,
  the strides, and the step divisor; the keys, a fixed set's apart from a training's, and the seeds
  a fixed set takes; the card prepared by the recordings call's own function; the reduction against
  the kernel's own output,
  the caller's order and the reduction of recordings a caller holds; a pass that reads no set; what
  is not finite; what is refused or raised before anything is spent, a time scale too short for its
  stride among it; and the memory, a pass's one credit inside a training batch among it.
  `tests/test_hybrid.py` (30 tests, 1 of them on the card): the network, its scaling, the trainer,
  the evaluation and the two checks, on synthetic rows of an autoregressive recording whose
  coefficient is the parameter, and what the trainer reads of a recording imported without the
  trainer's simulation call. `tests/test_set_simulation.py` (29
  tests, 23 of them on the card): the set simulation call for the typed 3D model on its master box,
  six rows of the development family's designs at 240 and 480 frames: a batch the same however
  memory cuts it, with measurement noise, reading the generic set and today's features; a part as
  long as the budget holds, and under the memory limit as long as the limit holds beside the
  batch's results, a launch's and a reduction's out-of-memory error each halving what
  failed, one recording that does not fit, and a length reduced in several sub-batches; each
  recording at its own length, with its row's parameters, in the order of its global place; the
  drive returned against its condition's carriers, every kind of component among them, an
  exponential at its own sign whatever its value; every layout the experiment's own designs take
  launched when the call is prepared; a spontaneous recording's drive and driven numbers 0; a tone
  read at its frequency in the cell's time unit; the keys; a recording that blows up beside
  neighbours it leaves as they were; one launch when the batch fits; an observed recording reduced
  as a simulated one, bit for bit, what `reduce_group` refuses, `normalised` writing nothing it is
  handed, and the reference amplitude where the family draws none; a time scale too short for its
  stride and results that do not fit, each before anything is drawn; two channels, a processor
  and an entry point the model does not declare refused; and the step divisor: a divisor of 1
  today's call bit for bit, on a clock computed apart from the call, a divisor of 2 doubling each stride and the settling's steps and halving
  each step, the kernel's printed source the same at both, and a divisor that is not a whole number
  from 1 refused. `tests/test_set_encoder.py` (50 tests, 10
  of them on the card): the set encoder ([The set encoder](science.md#the-set-encoder)) on synthetic
  batches laid out as the set simulation call lays one out, of the development family's designs at
  600 and 1,000 frames: its branches and its clipping the hybrid representation's, each branch
  reading a recording as the hybrid's does given its weights, bit for bit; the order of a row's
  recordings, an empty slot, bit for bit, and the same batch giving the same bits, each on the
  processor and on the card; a recording that is not finite out of the pool and out of its count, a
  row with none finite unreadable, and rows of one recording and of thirty-two; the pool and the
  element's parts, the tag and the length among them; a group's tracks made once; the
  representation's width; a number whose flag is 0 exactly 0 after scaling, the scaling of a flagged
  number, each number's flag from its set, and a number two flags mark refused; the drive reaching
  the representation; the range the training read empty at first, widened by each batch's finite
  recordings, raw, a number whose flag is 0 left out, left as it is by every reading, and carried by
  the encoder's state; the lengths of a run read in one launch read from each convolution's own
  geometry, and a branch that reading cannot read (a layer other than a GELU, a convolution not
  padded with zeros, a spectrogram convolution that does not keep its length) refused when the
  encoder is built; the most a recording is padded, in whole frames; a box of lengths or a group too
  short for the spectrogram, tags of another shape than the batch's, a group whose length is not its
  traces' or its drive's, a batch without its designs, and what else the encoder cannot read,
  refused; each part of the input replaced by a value where it is read, in the padded reading too,
  changing only what reads it, none replaced reading as before, bit for bit, a part that cannot be
  replaced refused, each part's sums over the recordings that read it, and a set chosen twice two
  parts, the second named by its turn, each replaced changing only its own numbers; and, on the card, a batch
  read as on the processor and steps of training. `tests/test_set_training.py` (90 tests, 11 of them on the card): the set trainer, its kept
  trainings and its posterior's record ([The set trainer](architecture.md#the-set-trainer)), for the
  typed 3D model on its master box and its development family cut to recordings of 1 to 2 s: on the
  card, a training batch of the frames measured fitting its share of the room measured in, and a
  call of the frames measured fitting beside such a batch in that room, a tiny training in calls of
  several batches writing its posterior and removing its kept fit, the validation set the same bits
  every pass, a training stopped after a pass resumed to the same bits and the same histories with
  both its frames read from the kept fit, and to the same range of what it read, bit for bit, a row
  with no finite recording left out and counted, a short fit's timing keeping no training and no
  posterior and estimating the passes up to the fewer of the most passes and those its wall-clock cap
  allows, and
  a resume held to the kernels it was kept with once the set simulation call is built (a kernel of
  another source and NVRTC of another version refused, another driver warned about); on the
  processor, a resume refused for a changed code, family or prior, for the kinds of component holding
  their settings in another order, and for a kernel, a set of layouts or NVRTC other than the kept
  training's, naming what changed, a kept training whose record holds no list of its kernels
  refused as kept without that record, and another driver warned about with the resume going on;
  the recording the step is measured beside padded in whole frames; the range the training read
  widened by each training batch and by nothing else (the scaling's pass, the validation, the
  representation, the elements, a check of a batch's recordings), the best state put back with the
  range of every pass; the element spread's thresholds fitted on the validation set; a timing's
  estimate running to the first pass that ends past its cap, one at least, the most passes when they
  come first and the cap on a tie, and a timed loss that is not finite recorded as none and warned
  about; and a set posterior of another format refused by its format; each
  of the trainer's settings (the rows of a pass and of the validation, the frames of a batch and of a
  call, the passes, the wall-clock budget, a number or a set unknown, nothing left to read) refused
  under its own key before anything runs; a family too short for its readers refused, a family
  whose longest recording next to none of the box's time scales lets run inside the fine-step guard
  refused, and the share of the prior the redraw past that guard cuts said once when the training
  is prepared; a room that cannot hold a training batch of the family's longest row refused when the
  frames are measured, a pass's calls and their batches, each call simulated once under keys of its
  own and cut into its batches, the card's cached memory let go before each call with every call
  before it let go; today's lists of kept trainings skipping a set fit, a kept set training's lines
  naming no simulation set, and today's posterior loader refusing a set posterior; the posterior's
  record holding the family, the sets, the simulator and the clock; the prior made for the model on
  its own kernel taken, one an earlier PRISM made refused as such (the built-in model's over the same
  box, the model's own unmarked, another model's), a marked one of another model or over another box
  refused naming what differs (the model, an end, the order, the log mask), and the identity and the
  record naming the model the prior was made for; the set loader refusing another mode, model,
  set or order of inferred parameters, box, simulator, clock or set version, and a record that lacks
  one of its parts, naming it; a choice of sets that cannot be read said in one sentence; the time
  scales drawn again past the guard, rows given their designs drawing none and changing nothing else,
  the z-scoring, and the code a kept set training is held to, the trainer's and the code it runs,
  each name kept as it was loaded whichever of the trainer, the inference and the round's module a
  fresh interpreter imports first, the place in an average among it; the built-in sizes a pass of
  32,768 rows, a validation of 4,096 and a cap of six hours; a training of an average holding its
  place in its kept fit and its posterior, a kept training resumed in no other place, nor one kept
  in none resumed in one; and a narrowing round's rows: the prior restricted to its region the base prior's log density
  inside and minus infinity outside, its draws holding no history, a region that keeps none of the
  prior refused, and every row, at the round's fixed design, inside the region, a row past the guard
  drawn again whole and counted.
  `tests/test_set_inference.py` (63 tests, 2 of them on the card): the inference from sets of
  recordings, which the command line's [sets infer](command-line.md#sets-infer) runs: bench recordings read with a set posterior of the typed 3D model's development family cut to
  recordings of 1 to 2 s, its networks fresh: on the processor, a tone read in cycles per unit of the
  cell's time; a recording's drive its condition's at its own frame times, a spontaneous one's 0;
  an observation's recordings reduced as a group of their own, one group a length, each at its own
  frame interval, a recording's numbers the ones it reduces to alone; a length between the grid's
  read; the observation's record holding each recording's file, hash, condition, channel, frame
  interval and length, and the inference's its samples and each recording's in-distribution
  reading; a recording past the scaling's range warned about by its excursion and the inference
  run, one far from the training's elements warned about by its distance, a number past the range
  the training read by any amount, down to the least a float32 can lie past it, named with its value
  and the range (a number whose flag is down never read; a warning naming five at most and counting
  the rest; a number whose range the training never read named so), a recording flagged by each
  part alone warned about with both records written and the range left as it was, a recording that
  is not finite read as nothing and the next keeping its own reading, and a posterior with no
  element spread checking the range alone and saying so; each check of a recording (a missing file, a file of two columns, of
  numbers not finite or of text, a condition unknown or one whose settings lie outside the family,
  more recordings than a set holds, too few frames, too few for the learned part, a length past the
  family's longest, no frame interval or one off the experiment's) refusing before anything is
  reduced, naming the recording; an
  experiment that records otherwise than the posterior's, the counts a set is held to at their
  fewest, a condition from a family that draws spontaneous recordings alone and one of more
  components than the family draws, each refused the same way; the frame interval given for the
  recordings that give none theirs, a recording's own kept, and refused under its own key; a
  recording that reduces to numbers not all finite refused, nothing written; the copy of the results
  written by the atomic writer, and a stop between the two records leaving the observation;
  today's observation loader refusing an observation of sets; and an observation of sets read back
  with its recordings, their conditions, frame intervals, lengths and files, one whose file of
  recordings was changed refused by its digest, one of another model or mode refused, and one whose
  file of recordings is garbage, cut short or of another shape, or whose record lacks a part or holds
  one of another shape, refused, each under the observation; and a narrowed set posterior reading recordings other than the observation its
  region was drawn around only with the consent to, the reading warned about and the consent
  recorded, and never recordings of another design, whatever is given, naming the recording, before
  anything is written; the observation written under the name given for it, and a taken name refused
  under it before any recording is read; a cell simulated at a design refused, before anything is
  simulated or written, for a cell file that is not there, a value off the box or one missing, a
  design outside the family, a device that is not the card, a seed out of range and a number of
  samples below 1, each under its own key, and for a time scale that would take the design's longest
  recording past the fine-step guard, under the cell, naming it. On the card, a
  posterior a tiny training wrote read back there and drawn from for two recordings, every sample
  inside the box; and a cell simulated at a design and read as files are.
  `tests/test_set_calibration.py` (37 tests, 2 of them on the card): the calibration of a set
  posterior at a design, which the command line's [sets sbc](command-line.md#sets-sbc) runs
  ([Calibration at a design, and the floor](science.md#calibration-at-a-design-and-the-floor)), for
  a set posterior of the typed 3D model's development family cut to recordings of 1 to 2 s, its
  networks fresh: on the processor, a check's seeds sharing no stream with a training's, its
  validation's or another check's; its truths the trainer's rows at the check's seed, a time scale
  past the guard drawn again and counted, at the design given, the check's generator read for no
  design; the guard at half the step reading twice the fine steps, every row past it at the step
  past it there and more besides, a divisor that is not a whole number from 1 refused, and the truths
  drawn at half the step none past it, the ones drawn again counted with, beside them, the fewer the
  guard at the step would have drawn again too; a truth covered at a level inside the central interval of that mass, both ends included,
  and a level's line four binomial errors under it, or under a calibrated posterior's expected
  coverage where few draws put that under the level; a flow draw that is not finite left out of its
  observation's ranks and spread and counted, an observation with none left unranked, and with every
  draw finite the ranks, spreads and results as they always were, bit for bit; the floor averaged
  over the box's parameters but
  the temperature, reported apart; an observation none of whose recordings is finite left out and
  counted, and the record's parents, its design, its seed and its results; a seed of None drawn and
  recorded; the settings, the device, the seed and a design outside the family each refused under
  its own key before anything is simulated; a design's recordings one row of the posterior's family,
  and one outside it (a condition, a length, a count, a frame interval) refused under the design,
  naming the recording; what the truths drew again past the guard named for what was drawn,
  time scales for an amortized posterior and whole rows for a narrowed one; a calibration at half
  the step drawing its truths once inside the guard at half the step and simulating the same draws
  at half the step and then at the step, its control, both ranked on the same truths from one seed
  and read into one record that says so, an observation unreadable at either step left out of both
  and counted, each reading's in-distribution shares counting the recordings finite at both steps
  alone, each recording's reading naming its observation's row whatever batch read it, and what was
  drawn again counted at both steps; without it, a calibration as it
  always was, bit for bit, its reading frozen from a call made before the half step was built; and
  each of the set trainer's three refusals of a narrowing round's region reaching a calibration, at
  either step, under the posterior, its reason kept apart from the advice to raise the level, which
  is left out whatever its words; and a narrowed average, two trainings of one round averaged,
  drawing its truths inside the round's region at its design, at the step and at half of it; and a
  truth given rather than drawn simulated from the check's generator, torch's left as they were, its
  row the trainer's, and held to the trainer's own fine-step guard at every time scale. On the
  card, a tiny
  training's posterior calibrated at a design of a spontaneous recording and a tone, its observations
  simulated twice from one seed to the same bits, and calibrated there at half the step.
  `tests/test_set_predictive.py` (22 tests, 1 of them on the card): the readable predictive check of
  a set posterior, which the command line's [sets ppc](command-line.md#sets-ppc) runs
  ([The readable predictive check](science.md#the-readable-predictive-check)): on the processor,
  observations exchangeable with their draws flagged at most 1 % of the time over 2,000 trials, an
  exact posterior's own observations (a normal prior and normal noise, the draws from the posterior
  given each) flagged at most 1 % and three binomial errors over 300 trials at each of two prior
  spreads, and an observation with a tone its draws lack flagged at the smallest p-value;
  the observed judged by the reference its draws are, any of them swapped with it permuting the
  discrepancies and nothing else, bit for bit; a draw or a statistic that is not finite left out and
  counted, a test's draws left out those not finite among the draws it went through to read its full
  count, and a figure's band read over the draws its recording's tests read, a draw drawn again after
  them read by neither; a draw a test lost drawn again after the main draws, so that a test that lost one of its
  600 can flag again, a check that loses none asking for its main draws alone and judging as it
  always did, and a test still short after five rounds recorded as one that cannot flag, warned of
  and counted; three tests a recording, the draws at least a hundred a test, fewer refused under the
  draws before anything is simulated, and the other settings each under its own key; the readable
  statistics of a recording the same alone and in a batch, bit for bit, at 1,500 and 10,000 frames,
  in the recording's units, and the same read from a reduced recording as from the recording; the
  record at a design, its p-values, its verdict, its figures and its parents, and at a recorded
  observation, which is a parent, one recorded on another channel's scale refused under the
  observation; what the observations drew again named for what was drawn; a narrowed posterior
  reading a recorded observation as an inference does, another digest only with the consent to,
  warned about and the consent recorded, and another design never, each refusal before anything is
  drawn; and its streams its own. On the card, a tiny training's posterior checked at a design
  of a spontaneous recording and a tone, 2 observations of 600 draws, the references on.
  `tests/test_set_checks.py` (13 tests, 2 of them on the card): the step check and the use of each
  part of the input of a set posterior, which the command line's [sets step](command-line.md#sets-step)
  and [sets input-use](command-line.md#sets-input-use) run
  ([The step check of a set posterior](science.md#the-step-check-of-a-set-posterior),
  [The use of each part of the input](science.md#the-use-of-each-part-of-the-input)), for a set
  posterior of the typed 3D model's development family cut to recordings of 1 to 2 s, its networks
  fresh: on the processor, the classifier stopping on its held-out part when its loss has not
  improved for five epochs, keeping its best weights, within three binomial errors of chance on one
  set of representations split in two at least 19 times in 20 seeds, and telling a shifted set
  apart; the paired difference over the observations both of whose readings are finite, its mean,
  its standard error and whether it lies beyond three of them; a step check whose observations are
  made up, its truths, keys and starts drawn once with the guard read at half the step, an
  observation with no finite recording at either step and a log density that is not finite each left
  out and counted, and its record; the input use's arithmetic on rows and networks standing in, each
  part's mean over the stand-in rows, the rows read, the loss as read and each part's rise over the
  rows both of whose losses are finite; an average's input use read member by member on the same rows,
  drawn and simulated once, each member's means its own, its truths in its own coordinates and its
  loss and rises recorded by its place and its id, and one training's record the one it always held,
  read as the first member of an average reads; what each check drew again named for what was drawn, time
  scales for an amortized posterior and whole rows for a narrowed one, the step check's beside the
  count of them the guard at the step would have drawn again too; and each check's settings, the
  device, the seed and a design outside the family each refused under its own key before anything is
  drawn; and a set posterior
  choosing the generic set twice written and read back, its two choices two parts named apart, each
  replaced changing only its own numbers where they are read. On the card, a tiny
  step check of 8 observations at a design of a spontaneous recording and a tone, and an input use
  of 64 rows of each draw; and an input use of an average of it and a second training, 64 rows of each
  draw read by each member.
  `tests/test_set_pass_rule.py` (9 tests, 2 of them on the card): the pass rule of a set posterior,
  which the command line's [sets pass-rule](command-line.md#sets-pass-rule) runs
  ([The pass rule](science.md#the-pass-rule)), for a set posterior of the typed 3D model's
  development family, its networks fresh: on the processor, the calibration and the predictive check
  standing in, each writing its record as the check writes its own: a design passing only when both
  its checks do, the four combinations read, with its least coverage at 0.95 and its line; the floor
  judged at the spontaneous pair on a box of tier-1's twelve alone, a reading at its bar holding and
  one past it not, and reported, not judged, at another design or on another box; the rule stated
  only when every design ran, in their order; a rule read at any smaller size not full size; a
  narrowed posterior judged at its round's design alone, built from its region, any design named for
  it refused; each check's record written unnamed from one seed, and the rule's naming them as
  parents under keys the store will not delete them under; and every refusal before any check runs.
  On the card, a tiny pass rule of the posterior at the spontaneous pair, 8 observations of 50 draws
  and 2 predictive observations; and a tiny pass rule of a tiny round's narrowed posterior at its
  round's design, at the same sizes.
  `tests/test_set_rounds.py` (41 tests, 4 of them on the card): the narrowing round of a set
  posterior, which the command line's [sets round](command-line.md#sets-round) runs
  ([Narrowing a set posterior](science.md#narrowing-a-set-posterior)), for a set posterior of the
  typed 3D model's development family cut to recordings of 1 to 2 s, its networks fresh: on the
  processor, the region's axes the principal axes of draws of a known covariance in the parent's
  coordinates, the best constrained first, their signs fixed, the same from the same digest, a draw
  that is not finite left out and counted; a region refused against a parent of another id or
  z-scoring, and a kept round resumed from another parent, level or observation refused, nothing
  drawn or trained; a level outside (0, 1), a count of directions outside 1 to the box's parameters,
  another prior, a parent or an observation of another model, a narrowed parent around another
  observation and a device that is not the card each refused under its own key before anything is
  spent, and a level below 0.99 warned about; a region that keeps none of the prior, too little for
  its rows to be drawn, or too little inside the fine-step guard refused under the level before
  anything is drawn to train on; a kept round resumed only as a round, and a kept training of the
  family only as a training; a narrowed posterior's record, which reads back only
  with the consent to read one, a region whose parent is not its record's or that cannot be read
  refused under the posterior; the truth of a simulated observation placed along each direction and
  one outside warned about by its number, and a simulated cell's observation, its recordings files of
  its record, read by a round for its truth as any simulated observation is; and a narrowed posterior's calibration, predictive check,
  step check and input use drawing their truths inside the region at its round's design, another
  design refused naming the recording, and a region they cannot draw from refused under the
  posterior, a flag each of their modes takes. On the card, a tiny training, a simulated observation
  at a design of a spontaneous recording and a tone of 1 s, and a round of two passes on it, every
  row it simulated at that design and, but for round-off at the region's edges, inside the region,
  its posterior read back narrowed and an inference run with it on the observation's own recordings;
  and a round stopped after its first pass is saved, kept, and resumed in its region to its end. A
  round of an average, the trainer standing in: its region drawn once from the average's draws, in
  the first member's coordinates, the average its parent; as many trainings as the average has
  members trained in it in turn, each from its own seed under the round's name and its number, then
  averaged into a narrowed average under the round's own consent, which its record names, read back
  only with the consent; a round of it stopped in its second training resumed from the kept training
  in the region its record holds, drawing none, to the average, the seeds, names and places of a
  round never stopped, and refused another seed, another name and a training finished before it
  narrowed in another region; a round of it stopped between its first and second trainings listed,
  its record a round's, and continued after the first in the region that training's record holds,
  drawing none, to the average of a round never stopped, and each continuation that cannot be made
  refused before anything is trained (beside a resume, a parent of one training, not there, a
  training of an average that is no round's, a region that cannot be read, an earlier training in
  another region, another parent, level, count of directions or observation, another seed, name or
  size); a round continued or resumed with another record of the same recordings refused under the
  observation before any training, since its average names one; a training continued after, or one
  finished before a kept round, whose file is not the one written, and an averaged training's,
  refused before any training; a round of one training as it always was; and a further round of a
  narrowed average around its own observation alone. On the card, an average of two tiny trainings
  narrowed at a simulated observation, two passes a member, into a narrowed average of two members,
  read back with the consent; and a round of an average of two tiny trainings stopped between its two
  trainings and continued after the first, on real records, to its narrowed average.
  `tests/test_set_average.py` (72 tests, 3 of them on the card): the averaged set posterior, which the
  command line's [sets average](command-line.md#sets-average) writes
  ([An averaged set posterior](science.md#an-averaged-set-posterior)), for set posteriors of the
  typed 3D model's development family cut to recordings of 1 to 2 s, their networks fresh, each of
  its own seed and z-scoring: on the processor, the record, its members its parents beside the prior,
  each named by its id, its name and its file of states' digest, its batch sizes the members' least
  divided by their count, read back by its name holding its members; an inference with an average,
  its observation as wide as the members' widths together; the first member's draws its own, bit for
  bit, another member's put in the first member's coordinates, each draw's member chosen with equal
  chance within four binomial errors over 30,000 draws, the same seed the same draws; the density the
  members' densities averaged, worked by hand; the encoder joining the members' readings in their
  order; a recording outside when any member's reading says so; one member, more than eight, a member
  named twice (both references named), one not there, an average, and members of another experiment,
  other statistic sets, another encoder or another prior, each refused under the posterior with
  nothing written; each refusal of
  members not of one design, and each of an average's reading, standing alone by its own message; a
  refused average saying nothing of its own; the trainings of one narrowing round, narrowed in one
  region, averaged into a narrowed average only with the consent to read a narrowed posterior,
  refused under it without it, its record naming it, read only with the consent, and narrowed
  members of different regions or observations, of two records of the same recordings among them, or
  narrowed beside amortized ones, refused from their records; an average whose member was changed or
  deleted refused naming it, and a member the store will not delete while an average names it; the
  command line's `sets average`, each refusal of its members naming `--posterior` and narrowed members
  averaged only with `--accept-truncated`; and a posterior of one training read, drawn from and its
  density given bit for bit
  as before. The averaged training, the trainer standing in and writing its records as the trainer
  does (the wall-clock budget in its training's recipe alone): one training handed to the trainer as
  it was; K trainings in turn from the seed given and those after it, or K drawn distinct, named
  after the average, each holding its place, then averaged; a count of trainings that is not a whole
  number from 1 to 8 refused before anything is loaded; a taken name of the average's or a
  training's refused before the first training, or, when taken names are written unnamed, each
  written unnamed and said, every place recording the names and the name asked for; its lines; a
  stop during a training keeping it and those finished, a stop between two keeping the finished, and
  a failure while averaging carrying every training, continued after the last to the average alone;
  a kept training resumed to the average with the seeds and names of a run that never stopped,
  refused with another count, seed or name, when a training finished before it is gone or
  unreadable, and when the experiment was renamed or its file changed since, before anything is
  trained; a continuation after the last finished training, and each of its refusals (not there,
  a training of its own, its average written, a training finished before it gone, a later one
  finished, the next kept, another count, seed, name, prior, experiment file, set, learned part, size
  or budget, beside a resume); a name left out left out again, continued or resumed, as a run never
  stopped leaves it out; and the averages begun and not written listed, the newest training of each,
  none of an average written, one whose earlier training is gone or whose next is kept, a training of
  a narrowing round of an average among them, its record a round's and each entry's route named
  (`continued_as`), whose continuation and the resume of whose round's kept training an averaged
  training refuses, a round's going on as a round. On the card, two
  tiny trainings averaged, calibrated at a design of a spontaneous recording and a tone, 8
  observations of 50 draws, and checked by the predictive check,
  2 observations, and by the step check, 8, each record's parent the average; two tiny trainings of
  one average stopped between the two and continued after the first on its own record to the
  average, the members, seeds and names of a run never stopped; and two tiny trainings
  of one average stopped right after the second's first pass is saved and resumed from it to the
  average.
  `tests/test_set_card.py` (1 test, on the card): the card test of the whole route, which the command
  line's [sets smoke](command-line.md#sets-smoke) runs, end to end in a store of the test's own, the
  model's own tiny prior installed there and named by `--prior`: every stage framed and finished, each
  record a `[prism]` line names held by the store and none other but the prior, no kept training and
  no simulation set, the recordings each inference read giving its observation's digest, and the
  inference from the narrowed posterior recording its consent.
  `tests/test_set_prior.py` (12 tests, 2 of them on the card): the prior of a model of one's own
  screened on its own kernel, for the typed 3D model over its own bounds files: the screen's horizon
  and fine step today's screen's, whatever the number of segments; its spontaneous cell kept and the
  same cell with the motor's time constant at the box's low end dropped, as their plain stepping in
  double precision from the same start stays finite and diverges, on the processor and on the card;
  a fixed set of candidates kept and dropped alike over the master box and over a copy with its
  non-dimensional lines reversed in a model folder of its own, each candidate in each file's order,
  and the copy's prior naming its parameters in the copy's order and read back over it; a tiny prior's
  record read back whole by the set training's loader, its manifest marking the kernel's screen, the
  simulator, the sets kept and every knob with the seed, its figure written; the configuration handed
  in left as it was; one seed one prior; a bounds file of the folder of the built-in model whose
  parameters the typed model shares refused under the bounds
  and a built-in model under the model, a screen of no fine step and one past the kernel's fine-step
  guard under its length, each before anything is screened; and the module of the prior of a model of
  one's own naming no simulator. On the card, a tiny prior built there read back by the loader.
  None but `tests/test_set_training.py`, `tests/test_set_inference.py`,
  `tests/test_set_calibration.py`, `tests/test_set_predictive.py`, `tests/test_set_checks.py`,
  `tests/test_set_pass_rule.py`, `tests/test_set_rounds.py`, `tests/test_set_average.py`,
  `tests/test_set_card.py` and `tests/test_set_prior.py` writes a file: each writes to the suites'
  temporary store, or
  `tests/test_set_checks.py`, `tests/test_set_pass_rule.py`, `tests/test_set_average.py`,
  `tests/test_set_card.py` and `tests/test_set_prior.py` to stores of their own in temporary folders, and the inference's, the predictive check's, the round's and the average's suites their
  recordings into a folder of the test's own too, the round's suite its kept rounds into a store there,
  and the card test its recordings inside its store;
  `tests/test_training_rows.py`, `tests/test_set_simulation.py`, `tests/test_set_training.py`,
  `tests/test_set_inference.py`, `tests/test_set_calibration.py`, `tests/test_set_predictive.py`,
  `tests/test_set_checks.py`, `tests/test_set_pass_rule.py`, `tests/test_set_rounds.py`,
  `tests/test_set_average.py`, `tests/test_set_card.py` and `tests/test_set_prior.py` register the models of your own from their files and take out at their end
  those they registered.
- **Counting.** `python -m pytest --collect-only -q` counts the tests. Count them; never trust a
  number written down.
- **One pytest process at a time.** Two would share the card and the test model the fixtures install
  in the real `Resources/` ([Writing tests](#writing-tests)), and one's teardown would remove the
  other's files.
- **Never edit a source file while a suite runs.** Several tests read source with
  `inspect.getsource`, which reads the file as it is now with the line numbers the function was loaded
  with, so an edit mid-run produces a failure that is not real.
- **The session guards**, autouse fixtures in `tests/conftest.py` that stand for the whole process:
  - `_sandbox_default_store`: a temporary records root for the whole session, and a check at teardown
    that the real `Artifacts/` gained nothing;
  - `_checkpointing_off_unless_asked`: training keeps no simulation cache, so a complete cache left by
    one test cannot skip another's generation; a test that wants a cache passes `checkpoint_every` to
    `build_posterior`;
  - `_settings_home`: a temporary settings file for the session, so no panel reads the real
    `PRISM.ini` and no test writes it; at teardown the real file must be unchanged and its folder must
    hold exactly what it held (`tests/_settings_folder.py`), so a PRISM opened while a suite runs
    fails the run with its `PRISM.lock`;
  - `_no_modal_dialogs`: a message box or the window's shared question records itself
    (`tests/_dialogs.py`) and returns at once with no answer, which the questions read as their safe
    answer, because offscreen a modal dialog nobody expected stalls the run instead of failing it; a test
    that wants an answer gives one with `tests/_dialogs.choose`;
  - `_no_file_choosers`: the two file choosers the window calls, to save and to open, record the call
    and answer "cancelled" unless the test answered them (`answer_chooser`), for the same reason;
  - `_no_native_boxes`: the plain Windows message the entry module shows when PRISM cannot start
    (`core.gui.__main__._native_box`) keeps its words and shows nothing, on the real screen as much as
    off it, since it waits for a person's OK;
  - `_no_folders_opened`: the window opens a file or a folder through one call, `QDesktopServices.openUrl`;
    for the whole session it is `tests/_dialogs.opener`, which keeps what would have been opened and
    opens nothing, so an "Open" button pressed in a test shows no window on the screen;
  - `_no_plans_written`: the window's own folder of plans is a folder of the session's, empty at the
    end, so that no test lists or writes the plans a person saved in the models' folders (a test that
    writes a plan binds a folder of its own with `monkeypatch`);
  - `_no_inputs_written`: the program's inputs a person edits by hand, everything under
    `Resources/` (the inputs' root, `core.config.RESOURCES_ROOT`, which holds `Resources/Models`
    alone), every model's folder whole, hold at the end of the session exactly what they held at its
    start, the same paths with the same bytes, so that a model, an input file, a plan or an experiment
    saved by hand while a suite runs fails it, and so does a test model a test left there
    ([Writing tests](#writing-tests)), or a file a test wrote beside `Resources/Models`, in a folder
    of the earlier layout such as `Resources/Bounds`; a failure names the root and the paths that
    changed, never what a file holds;
  - `_no_sbi_logs`: `<repo>/sbi-logs` must not exist, checked at setup as well as teardown, so a
    leftover tree makes every run error before its first test.
- **One session fixture is no guard and sets nothing**, `_long_lived_objects_set_aside`: it takes one
  full collection and sets everything then alive (about half a million objects: torch, the toolkit,
  the program and the suites' own modules) aside from the collector of cycles, so that the full
  collection a test's end asks for walks only what the tests made. An object alive then and dropped
  later in a cycle is never collected in that process (memory only).
- **The module check**, `_no_panel_outlives_its_module`: once a module's tests and fixtures have all
  ended, the set of panels every run locks (`RunHost._instances`) holds no panel it did not hold
  when the module began. A panel left there would be locked and freed by every later module's runs,
  and refreshed at their end through whatever records that module has in use.
- **The per-test fixtures**, autouse for every test. Four set a test up or put something back:
  - `_isolated_settings`: a fresh settings file for each test, then the session's again;
  - `_clear_shown`: the record of dialogs holds this test's alone;
  - `_layout_room_put_back`: the room the screen offers the window, which the look's two layout
    thresholds are held to, is put back to none after each test;
  - `_memory_limit_put_back`: the memory limit the window assigns on `core.config`, the one setting it
    assigns there, is put back as the test found it, and the keep-awake switch is put back on.

  The other ten fail a test at its teardown:
  - `_every_file_chooser_is_answered`: a file chooser the test opened and did not answer;
  - `_every_native_box_is_read`: a plain Windows message the test did not read
    (`tests/_dialogs.native_boxes()`), a start that failed where none was expected;
  - `_every_opening_is_read`: a file or folder the window handed to the computer to open that the
    test did not read (`tests/_dialogs.opened()`);
  - `_streams_put_back`: the standard streams left bound to a window's log, as the entry module binds
    them when PRISM starts with no console, or the window's folder of plans left bound to another
    than the session's; they are put back first;
  - `_application_font_put_back`: the application's font left set by a test, once the font it began
    with is in force again (a test that began with no application is held to the font the toolkit
    gives a new one), because the program's fonts registered again under a changed font would take its
    family for the toolkit's own;
  - `_clipboard_kept`: the clipboard left holding other text than at the test's start (a test that
    presses a "Copy" takes the text first and puts it back), compared only where one application stood
    at both ends, read and never written, its text never said;
  - `_drawing_code_raises_nothing`: an error the window's own drawing code caught and recorded while
    the test ran (`core.gui.reported`); a test that causes one on purpose does it inside
    `reported.expected()`;
  - `_built_widgets_let_go`: a run still live at the test's end, which is asked to stop and waited
    for; then every window, part, inference screen and bare run host the builders of
    `tests/_fixtures.py` made is deleted, so none outlives its test, and the process's run controller
    is put back as the next test must find it;
  - `brought_forward`: the test ends holding the claim of a start of PRISM, its lock and its
    listener, which is let go first. In a test not marked for the real screen it also stands in for
    bringing a window to the front and letting a process take it, keeping each call;
  - `windows_asked`: the test ends with the computer still kept awake, a reason against ending the
    session still registered, or Windows reached by a test not marked for the real screen. It stands
    in for every request PRISM makes of Windows for a run (`core/gui/this_computer.py`: staying
    awake, the reason, the taskbar's flash and the watch on Windows' end of a session), each answering
    that Windows took it and each call kept; a test marked for the real screen makes them for real.

  A test reads what the last two kept by asking for them by name.
- **The source scans**, which read files rather than run code:
  - `tests/test_source_hygiene.py`: no scanned file cites a working document or a label one coined
    ([Rules the code keeps](rules-and-traps.md#rules-the-code-keeps) lists what it scans, under the
    comment policy);
  - `tests/test_artifact_store.py::test_no_literal_resource_paths_outside_config`: no code outside
    `core/config.py` builds a literal `Resources/` or `Artifacts/` path;
  - `tests/test_record_clock.py::test_every_simulation_in_core_hands_gen_obs_a_clock_or_a_step`: every
    `gen_obs` call under `core/` names the run's record clock or its step
    ([The record clock](architecture.md#the-record-clock));
  - `tests/test_user_sbi.py::test_each_built_in_model_takes_the_step_its_noise_admits_and_the_screen_the_plain_one`
    (in part): every call of the simulator under `core/` hands it a plan, but the prior's stability
    screens, which keep the plain step
    ([The solver, CUDA graphs and reproducibility](architecture.md#the-solver-cuda-graphs-and-reproducibility)),
    and the calls of the fused simulator's kernels (`fused.simulate`, `cpu_kernel.simulate`), which
    count their own memory and take no plan, the trainer's simulation call holding one of them;
  - `tests/test_recordings.py::test_only_the_recordings_path_reaches_the_drives_of_an_experiment`:
    under `core/`, the files that import `core.drives`, directly or through other files that do, are
    exactly `core/SBI/recordings.py`, the trainer's simulation call `core/SBI/training_rows.py`, the
    set simulation call `core/SBI/set_simulation.py`, the design draws `core/SBI/design_draws.py`,
    the set trainer `core/SBI/set_training.py`, its records `core/SBI/set_records.py`, the average
    `core/SBI/set_average.py`, the inference from sets of recordings `core/SBI/set_inference.py`, the
    calibration `core/SBI/set_calibration.py`, the predictive check `core/SBI/set_predictive.py`, the
    pass rule `core/SBI/set_pass_rule.py`, the step check and the input use `core/SBI/set_checks.py`,
    the narrowing round `core/SBI/set_rounds.py`, the fused simulator's two modules, and the
    command line's `sets` family `core/tool/sets.py` with, through it, the tool's package
    `core/tool/__init__.py` and its entry `core/__main__.py` (a module taken from a package names that
    module alone, so the tool's other modules are not counted through the package); the two calls,
    the set trainer and the inference are the files that import `core.SBI.recordings`, and the set
    trainer is the one file that imports the trainer's call, so of the front ends the command line's
    `sets` family and the window's steps run the fused simulator, and seven of the window's files
    enter the path of `core.drives`, each where a press runs: the card test of sets of recordings
    through `core/SBI/set_records.py` and `core/tool/sets.py`; the Prior step through
    `core/SBI/set_records.py`; the Inference step through `core/SBI/set_inference.py` and
    `core/SBI/set_predictive.py`; the Training step through `core/SBI/set_average.py`,
    `core/SBI/set_records.py`, `core/SBI/set_rounds.py` and `core/SBI/set_inference.py`; the reading
    of what a reopened window offers through `core/SBI/set_average.py`; the Checks step through
    `core/SBI/set_pass_rule.py`, `core/SBI/set_checks.py` and `core/SBI/set_training.py`; and the
    Narrowing round step through `core/SBI/set_rounds.py`, `core/SBI/set_inference.py` and
    `core/SBI/set_records.py` ([The fused simulator](architecture.md#the-fused-simulator));
  - `tests/test_recordings.py::test_no_module_reads_another_modules_private_name`: no module of the
    path that trains a posterior on recordings simulated on the card (the list in that file, which
    such a module joins as it lands) reads another module's private name, however it imports it,
    but today's training module's memory helpers, which keep their names while today's training
    runs on it;
  - `tests/test_docs.py`: every relative link in this guide and the root `README.md` resolves, every
    page opens with its commit stamp, and the command-line page names every subcommand and flag, with
    each default as its `--help` states it.
- **The two child canaries**, each a test that runs one walk of the window alone in a process of its
  own and requires that process to end as a test run ends:
  `tests/test_pages.py::test_the_walk_of_the_whole_list_run_alone_ends_its_process_cleanly` and
  `tests/test_checks.py::test_the_checks_walk_run_alone_ends_its_process_cleanly`. A check's page
  made with no parent, standing while the program's style sheet was changed and let go after its window,
  once corrupted the process's memory as it ended (the exit code `0xC0000374`). The child sees the
  graphics card as the run that starts it does, and the fault showed only with the card visible: with
  the card hidden (`CUDA_VISIBLE_DEVICES=-1`) these two pass whether or not the fault is there, so they
  watch for it only in a run with the card visible, as the recorded fast gate is. Each is a canary of
  that crash and no more: it does not make the crash happen, and the rule that every page a step shows
  in its own place, a design's result page among them, is made inside the step's page is held by the
  test of how the pages are made.

## The card smoke gate

The suites run on the CPU apart from the gpu-marked tests, so a tensor built on the wrong device
passes them and fails only on the card. After touching code that moves tensors, and before any
full-size run, run these five command lines on the card, then run 5's resume drill
(`tests/_fit_drill.py`, which ends a training like a power cut right after a chosen pass is saved),
from the repository root, and check `$LASTEXITCODE` after each one. Replace `<scratch>` with a
folder outside the repository.

```powershell
$py = ".\.venv\Scripts\python.exe"
$B  = "--bounds","Resources/Models/nadrowski/bounds/master.txt"
$C  = "--cell","Resources/Models/nadrowski/cells/master_spont.txt"
$S  = "<scratch>"
# run 1: chi; builds and names smoke_prior/smoke_posterior; writes the simulation cache
& $py -m core smoke --chi --t-obs 4.5 @B @C --checkpoint --save --store-root "$S/smoke"
# run 2: same store, same --num-runs; must resume
& $py -m core smoke --chi --t-obs 4.5 @B @C --checkpoint --store-root "$S/smoke" --prior smoke_prior --stages prior,posterior --resume require
# run 2b: one setting away; must exit 1 naming n_runs
& $py -m core smoke --chi --t-obs 4.5 @B @C --checkpoint --store-root "$S/smoke" --prior smoke_prior --stages prior,posterior --num-runs 2
# run 3: forced mode, its own store
& $py -m core smoke --no-chi --t-obs 4.5 @B --cell Resources/Models/nadrowski/cells/master_weak.txt --checkpoint --save --store-root "$S/smoke_chi0"
# run 4: the tier-1 box (temperature inferred, the force scale derived) at the larger network, its own store
& $py -m core smoke --chi --t-obs 4.5 --bounds Resources/Models/nadrowski/bounds/master_tier1.txt --cell Resources/Models/nadrowski/cells/master_spont_tier1.txt --hidden-features 256 --num-transforms 10 --checkpoint --save --store-root "$S/smoke_t1"
# run 5: a chi training ended like a power cut right after its third pass is saved, then resumed by the tool, its own store
& $py tests/_fit_drill.py --end-after-pass 3 smoke --chi --t-obs 4.5 @B @C --checkpoint --save --store-root "$S/smoke_fit" --stages prior,posterior --max-epochs 30
$env:PRISM_ARTIFACTS = "$S/smoke_fit"
$F = [regex]::Match((& $py -m core artifacts list fit | Out-String), '\(unnamed (\d{8}T\d{6}(-\d+)?)\)').Groups[1].Value
& $py -m core train --resume-fit $F --chi @B --prior smoke_prior
& $py -m core artifacts list fit
Remove-Item Env:PRISM_ARTIFACTS
```

Pass criteria, read off `$LASTEXITCODE` and the printed lines after each command:
- runs 1, 3 and 4: `$LASTEXITCODE` 0, no OOM lines, stage timings near the last recorded card
  run; on the two chi runs (1 and 4) the training `[chi] masked probes` run-total line (the one
  scoped to every committed batch of the simulation cache; the calibration stage logs a second
  one, scoped to this process only, which is not the criterion) within ±12 pp of 37 %;
- runs 1, 3 and 4, also: one `[fit] saved after pass N.` per pass, each followed by that epoch's
  record `[fit] epoch N: …`, and `artifacts list fit` against each store
  (`$env:PRISM_ARTIFACTS` set to it) prints `nothing here yet`;
- run 2: prints `Reusing the Fisher rotation stored with the training checkpoint` and
  `[checkpoint] resuming at batch 4/4`, `$LASTEXITCODE` 0;
- run 2b: `$LASTEXITCODE` 1, the refusal names `n_runs`, no `[fisher]` line, no new directory
  under `$S/smoke/simulations/`;
- run 4, also: both `[tier1]` lines, `rescale order: ['x_scale', 't_scale', 'T']` in the banner,
  and `smoke_posterior`'s `manifest.json` lists `T` in `body.transform.param_keys` and carries a
  `config.tier1` block;
- run 5: the drill's `$LASTEXITCODE` 9 first (any other code and `$F` may be empty, so the resume
  line means nothing), its last `[fit]` line `[fit] saved after pass 3.`, and the first listing
  one row, 3 passes, `stopped unexpectedly`; the resume's `$LASTEXITCODE` 0, no OOM lines,
  `[fit] resuming the kept training <F> after pass 3`, `Reusing the Fisher rotation stored with
  the training checkpoint`, no `[fisher]` line, `[checkpoint] resuming at batch 4/4`, then
  `[fit] saved after pass 4.` onward and `[prism] posterior smoke_posterior__<id>`; the last
  listing prints `nothing here yet`; `smoke_posterior`'s `manifest.json` reads
  `body.training.resumed_fit: true`, `fit_processes: 2`, `fit_id: <F>`. Expected after the
  drill's cut: torch's allocator note and joblib's warnings about leaked memory-mapping folders.
  Run 5 shows that the training resumes from its kept pass; that the resumed fit is the same fit
  is shown by the processor's standing checks and the gpu-marked card test, not by run 5.

`--bounds` is required: the same-named sibling rule would otherwise resolve the 12-dim
spontaneous box. After a change under `core/diagnostics` that moves tensors, also run the
diagnostic card, each command with `$env:PRISM_ARTIFACTS` set to the store named. Against
`$S/smoke`: `sbc --chi @B --posterior smoke_posterior --repeats 1 --n-cal 20`,
`identifiability jacobian --chi @B @C --t-obs 4.5` and `ablation --chi @B --posterior
smoke_posterior`. Against `$S/smoke_chi0`: `identifiability laplace --no-chi @B --posterior
smoke_posterior --cell Resources/Models/nadrowski/cells/master_weak.txt --t-obs 4.5`. Against
`$S/smoke_t1`: `identifiability jacobian --chi --bounds
Resources/Models/nadrowski/bounds/master_tier1.txt --cell
Resources/Models/nadrowski/cells/master_spont_tier1.txt --t-obs 4.5` (its temperature column is a
measurement, not a failure). Against an empty scratch store: `probes band @B @C` and `probes drive
@B @C`. Against `$S/smoke`: `probes mask @B --prior smoke_prior`. Each exits 0 and writes one
record under `diagnostics/`. Delete `$S` afterwards.

What each run checks, and what passing looks like:

- **Run 1**, chi mode on the master box and the spontaneous master cell, builds a prior and a
  posterior, names them `smoke_prior` and `smoke_posterior` (`--save`), and writes a simulation cache
  (`--checkpoint`) into `$S/smoke`. It passes with exit 0, no out-of-memory line, stage timings near
  the last card run's (below), and the masked-probe criterion.
- **Run 2** loads `smoke_prior` from the same store, at the same batch count, and runs only the prior
  and posterior stages with `--resume require`. It must resume: it prints
  `Reusing the Fisher rotation stored with the training checkpoint (4/4 batches — COMPLETE, so generation will be skipped) — NOT recomputing it: …`
  and `[checkpoint] resuming at batch 4/4 from <dir> (reusing the stored rotation V)`, and exits 0.
  It is the card's check that a resume reuses the stored rotation instead of computing a new one
  ([Randomness and reproducibility](rules-and-traps.md#randomness-and-reproducibility) says why that
  matters).
- **Run 2b** asks for 2 batches against the 4-batch cache: one setting away. It must be refused before
  the Fisher step and before any simulation, with exit 1, a refusal that reads
  `differs only in n_runs: this run 2, that cache 4` and ends `(--new-run)`, no `[fisher]` line, and no
  new directory under `$S/smoke/simulations/`
  ([Training-cache flags](command-line.md#training-cache-flags)).
- **Run 3**, forced mode (`--no-chi`) on the weakly driven master cell, in a store of its own. It
  passes with exit 0 and no out-of-memory line; there are no probes, so no masked-probe line.
- **Run 4**, the tier-1 box, with temperature inferred and the force scale derived from it, at the
  retrain's network of 256 hidden features × 10 transforms, in a store of its own. It passes with
  exit 0, no out-of-memory line, the masked-probe criterion, both `[tier1]` lines, the rescale order
  above in the `[cfg]` banner, and the two manifest entries the criteria name
  ([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)). Its
  calibration verdict means nothing at this size ([smoke](command-line.md#smoke)).
- **Run 5**, a chi training in a store of its own, run through `tests/_fit_drill.py`, which ends
  `python -m core` at once right after the third pass of its fit is saved, with nothing cleaned up,
  as a crash or a power cut would (exit 9). The training is kept, `stopped unexpectedly` after 3
  passes; `train --resume-fit` then reads its simulation set back, goes on from pass 4 to the end,
  writes `smoke_posterior` with `resumed_fit: true` and `fit_processes: 2`, and removes the kept
  training. It is the card's check that a training stopped on the card resumes there
  ([train](command-line.md#train) has the kept training's flag and refusals). The `$F` line takes
  the kept training's id from the listing; an empty `$F` would drop out of the resume line, which is
  why the drill's exit code is read first.
- **Run 4's resume** is not part of the recipe. The last card run also ran run 4 again against its
  own store, which checks that a resumed tier-1 run carries the stored rotation's eigenvalues: it
  printed `[checkpoint] the stored rotation's eigenvalues come with it (…)`, and the record kept
  them. Repeat it after a change to the resume path:

```powershell
& $py -m core smoke --chi --t-obs 4.5 --bounds Resources/Models/nadrowski/bounds/master_tier1.txt --cell Resources/Models/nadrowski/cells/master_spont_tier1.txt --hidden-features 256 --num-transforms 10 --checkpoint --store-root "$S/smoke_t1" --prior smoke_prior --stages prior,posterior --resume require
```

**Why `--bounds` names the master box.** `smoke` always takes `--bounds`, and the choice matters:
the cell `master_spont.txt` also has a bounds file of its own name, the 12-parameter spontaneous box
([Which bounds file a cell is checked against](recordings.md#which-bounds-file-a-cell-is-checked-against)).
Named here, that box would, in chi mode, report the same mode and the same conditioning width, and
drop `f_scale` without a word.

**The masked-probe criterion.** The training run's `[chi] masked probes` run-total line, the one
scoped to every committed batch of the simulation cache, must be within ±12 points of 37 %; the
calibration stage logs a line of its own, scoped to its own process, which is not the criterion.
[Chi probe design](science.md#chi-probe-design) says where 37 % comes from and why the band is that
wide. A single run's count can also move by one row's probes from process to process on the card, so
an exact count is never the criterion.

**The last card run**, on 1 October 2026 (sbi 0.26.1, the prior's current construction), for the
timings, in seconds per stage:

| run | prior | posterior | validate | infer | masked probes |
|---|---|---|---|---|---|
| 1 | 118 | 139 | 23 | 56 | 230 of 704 (32.7 %) |
| 3 | 117 | 41 | 10 | 21 | |
| 4 | 117 | 227 | 28 | 65 | 227 of 704 (32.2 %) |

Run 2 exited 0 in 7 s and run 2b exited 1 in 5 s; run 4's resume exited 0 in 7 s. The posterior
stage's time is mostly the Fisher step, whose cost follows its operating points, draws from the
prior: run 4's took 209 s of its 227, run 1's 119 of 139. Each run's prior logged
`[prior] stability sweep: kept 101779 of 102400 candidates over 40000 steps` and
`[prior] fill: kept 73939 new sets from 74752 steps (680 outside the box, 133 unstable); 175718 sets in all`
(`smoke` seeds the build, so the three agree) and `Found 2 clusters (in latent space)`.

The gate ran again on 22 October 2026, when the kept training's saving and resuming were added, on a
day the processor ran slower (each prior stage about 20 s longer): run 1 139 / 141 / 24 / 58 s and
run 4 137 / 230 / 31 / 67 s, with the same masked-probe counts as above; run 3 137 / 43 / 13 / 23 s;
run 2 exited 0 in 10 s and run 2b exited 1 in 7 s; run 5's drill ran about 7 minutes to its cut
after pass 3, and its resume exited 0 in about 16 s.

It ran again at commit e17f1ec, once the window's runs were rebuilt, and every check held: run 1
118 / 141 / 21 / 57 s, run 3 117 / 42 / 10 / 21 s and run 4 119 / 232 / 28 / 66 s, with the same
masked-probe counts as above; each `[fit] saved after pass N.` followed by that epoch's
`[fit] epoch N: …` record; run 2 exited 0 in 9 s and run 2b exited 1 in 6 s; run 5's drill ran about
7 minutes to its cut after pass 3, and its resume exited 0 in 12 s; the diagnostic card's eight
commands each exited 0 and wrote one record. The whole gate took 31 minutes.

It ran again at commit e9c6b5c, on 16 November 2026, on a day the processor ran slower (each prior
stage about 20 s longer), and every check held: run 1 141 / 142 / 24 / 58 s, run 3 142 / 43 / 13 /
23 s and run 4 141 / 233 / 32 / 68 s, with the same masked-probe counts as above; run 2 exited 0 in
10 s and run 2b exited 1 in 7 s; run 5's drill ran about 7 minutes to its cut after pass 3, and its
resume exited 0 in 14 s; the diagnostic card's eight commands each exited 0 and wrote one record.
The gate took 26 minutes and the diagnostic card 7.

It ran again at commit cfcf9d61, on 18 November 2026, the first card run on the record clock
([The record clock](architecture.md#the-record-clock)), and every check held: run 1 139 / 156 / 25 /
61 s with 229 of 704 probes masked (32.5 %), run 3 133 / 48 / 13 / 22 s and run 4 136 / 253 / 32 /
66 s with 198 of 704 masked (28.1 %). The masked-probe counts moved with the rows, run 1's from 230
and run 4's from 227 (32.2 %), both inside the criterion's band, and the posterior stage ran 5 to
20 s longer than at the run before. Run 2 exited 0 in 10 s and run 2b exited 1 in 7 s; run 5's drill
ran 438 s to its cut after pass 3, and its resume exited 0 in 14 s; each prior logged the same
stability sweep (101779 of 102400) and fill (73939) as above. The diagnostic card's eight commands
each exited 0 and wrote one record. `probes band` held the band (0.03, 0.3) and the drive 0.15 for
the master cell, as before; `probes drive` read the cell captured at 0.15 as before, free-running at
amplitude 0.2 and captured at 1.5 at frequency 0.03164, the configured drive's own-peak ratio 0.032
(0.027 before). The gate took 26 minutes and the diagnostic card 9.

It ran again at commit f810224e, on 21 November 2026, the first card run of record on the corrected
step, and every check held: run 1 121 / 250 / 32 / 101 s with 221 of 704 probes masked (31.4 %), run 3
119 / 77 / 13 / 36 s and run 4 119 / 420 / 44 / 114 s with 192 of 704 masked (27.3 %). Every stage that
simulates ran longer by the corrected step's cost (run 1's posterior from 156 to 250 s, run 4's from 253
to 420 s); the prior stages did not, since the prior's screen keeps the plain step. The masked-probe counts
moved with the rows, both inside the criterion's band. Run 2 exited 0 in 9 s and run 2b exited 1 in
6 s; run 5's drill ran 429 s to its cut after pass 3, and its resume exited 0 in 13 s. The diagnostic
card's eight commands each exited 0 and wrote one record, and `probes band` held the band (0.03, 0.3)
and the drive 0.15 for the master cell. The gate took 32 minutes and the diagnostic card 14.

It ran again at commit f84224e9, on 25 November 2026, once a model file could declare intermediates,
entry points, constants and random starts, and every check held: run 1 141 / 249 / 33 / 100 s with 207
of 704 probes masked (29.4 %), run 3 145 / 74 / 13 / 35 s and run 4 144 / 414 / 44 / 107 s with 225 of
704 masked (32.0 %). Both counts are the ones the first card run in the uv environment gave, at commit
f91ac4c9 on 23 November: the built-in computes what it did. Run 2 exited 0 in 9 s and run 2b exited 1
in 5 s; run 5's drill ran 443 s to its cut after pass 3, and its resume exited 0 in 13 s. The gate
took 33 minutes; the diagnostic card was not run, since nothing under `core/diagnostics` changed.

It ran again at commit fa3704ea, on 26 November 2026, once every model's inputs had moved into one
folder per model and an observation's recordings could be simulated from an experiment file, and
every check held: run 1 140 / 242 / 32 / 96 s with 207 of 704 probes masked (29.4 %), run 3
145 / 72 / 13 / 34 s and run 4 145 / 394 / 43 / 106 s with 225 of 704 masked (32.0 %). Both counts
are the ones commit f84224e9 gave on 25 November: the built-in computes what it did. Run 2 exited 0
in 7 s and run 2b exited 1 in 5 s; run 5's drill ran 449 s to its cut after pass 3, and its resume
exited 0 in 12 s. The gate took 33 minutes; the diagnostic card was not run, since nothing under
`core/diagnostics` changed.

It ran again at commit 187fcfc6, on 30 November 2026, once typed models had the fused simulator,
which nothing the gate runs reaches, and every check held: run 1 147 / 242 / 32 / 96 s with 207 of
704 probes masked (29.4 %), run 3 142 / 72 / 13 / 34 s and run 4 143 / 397 / 43 / 106 s with 225 of
704 masked (32.0 %). Both counts are the ones commit fa3704ea gave on 26 November: the built-in
computes what it did. Run 2 exited 0 in 7 s and run 2b exited 1 in 4 s; run 5's drill ran 443 s to
its cut after pass 3, and its resume exited 0 in 11 s. The gate took 33 minutes; the diagnostic card
was not run, since nothing under `core/diagnostics` changed.

It ran again at commit 84bb1a27, on 2 December 2026, once the hybrid representation had landed,
which nothing the gate runs reaches, and every check held: run 1 120 / 257 / 33 / 103 s with 207 of
704 probes masked (29.4 %), run 3 118 / 75 / 12 / 35 s and run 4 119 / 414 / 44 / 114 s with 225 of
704 masked (32.0 %). Both counts are the ones commit 187fcfc6 gave on 30 November: the built-in
computes what it did. Run 2 exited 0 in 7 s and run 2b exited 1 in 5 s; run 5's drill ran 429 s to
its cut after pass 3, and its resume exited 0 in 13 s. All five posteriors are stamped 84bb1a27, not
dirty. The gate took 32 minutes; the diagnostic card was not run, since nothing under
`core/diagnostics` changed.

sbi 0.26 warns when its calibration tests get fewer than 100 datasets, so runs 1, 3 and 4, which
calibrate on 40, each log `Number of TARP samples should be on the order of 100s to give reliable results.`
beside the SBC-count warnings; at that size the calibration means nothing anyway
([smoke](command-line.md#smoke)).

On the master and tier-1 boxes, where nearly the whole box is stable, the prior stage may instead
log `warning: No clusters found. Defaulting to 1 cluster`, which is expected there
([The prior](science.md#the-prior)). Run 3, in forced mode, also logs sbi's report of the training
data's constant columns (`Data has constant values in dimension(s) …`), which is accurate and
harmless: those columns carry nothing.

Delete the scratch folder when the gate, and the diagnostic card if you run it, are done:
`Remove-Item -Recurse -Force $S`.

## The diagnostic card

The diagnostics under `core/diagnostics` simulate on the card too, and the smoke gate does not reach
them. After changing code there that moves tensors, run the diagnostic card once the smoke gate has
passed, against the stores it left. The recipe above gives the card as a paragraph; this expands that
paragraph into command lines, with `$py`, `$B`, `$C` and `$S` as the recipe sets them. Check
`$LASTEXITCODE` after each: every one exits 0 and writes one record under `diagnostics/` in the store
`PRISM_ARTIFACTS` names. The empty scratch store the probe checks write into is `$S/probes`, which
the first of them creates.

```powershell
$env:PRISM_ARTIFACTS = "$S/smoke"
& $py -m core sbc --chi @B --posterior smoke_posterior --repeats 1 --n-cal 20
& $py -m core identifiability jacobian --chi @B @C --t-obs 4.5
& $py -m core ablation --chi @B --posterior smoke_posterior
$env:PRISM_ARTIFACTS = "$S/smoke_chi0"
& $py -m core identifiability laplace --no-chi @B --posterior smoke_posterior --cell Resources/Models/nadrowski/cells/master_weak.txt --t-obs 4.5
$env:PRISM_ARTIFACTS = "$S/smoke_t1"
& $py -m core identifiability jacobian --chi --bounds Resources/Models/nadrowski/bounds/master_tier1.txt --cell Resources/Models/nadrowski/cells/master_spont_tier1.txt --t-obs 4.5
$env:PRISM_ARTIFACTS = "$S/probes"
& $py -m core probes band @B @C
& $py -m core probes drive @B @C
$env:PRISM_ARTIFACTS = "$S/smoke"
& $py -m core probes mask @B --prior smoke_prior
Remove-Item Env:PRISM_ARTIFACTS
```

The last line puts the shell back on the real records root. What each should show:

- `sbc` and `ablation` at these sizes show only that the code runs: one repeat of 20 calibration
  datasets has no power, and a flow trained on four batches has no channel table worth reading.
- The two `identifiability jacobian` maps print the probe budget and the recording-length line
  ([identifiability jacobian](command-line.md#identifiability-jacobian)). The tier-1 map has a
  temperature column: it is a measurement, not a failure
  ([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)).
- `identifiability laplace` prints its table of standard deviations at the cell's truth and at
  draws from the smoke prior; at this size it shows that the forced-mode path runs.
- `probes band`: the configured band (0.03, 0.3) and the configured drive 0.15 both hold for the
  master cell, and the 0.6× control is captured at every length.
- `probes drive`: free-running at about 0.02, and captured from 0.15 on the check's default grid,
  which contains 0.15. On the original sixteen-strength grid, which has no point between 0.1 and 0.2,
  capture reads 0.2; [Chi probe design](science.md#chi-probe-design) has both readings.
- `probes mask` over `smoke_prior`: masked probes within ±12 points of 37 %, the cycle floor the
  only cause (35.1 %, 753 of 2,144, on the record clock, 18 November 2026; 38.8 % on the old clock,
  1 October 2026; 35.1 % on 29 September, over a prior of the older construction).

Then delete the scratch folder, as the recipe says.

## The kernel's card tests

Nothing the card smoke gate runs reaches the fused simulator
([The fused simulator](architecture.md#the-fused-simulator)): no stage simulates on it, and of its
three callers, `simulate_recordings`, the trainer's simulation call and the set simulation call, a
front end calls one alone, the set simulation call, which the command line's
[sets train](command-line.md#sets-train) runs through the set trainer, and the window calls none.
Its card tests are the 78 gpu-marked tests of the four suites written for it and
for `simulate_recordings`, which run inside every fast gate when a card is present.
After touching `core/Models/cuda_model.py`, `core/Solvers/nvrtc.py`, `core/Solvers/fused.py`,
`core/Solvers/cpu_kernel.py` or `core/SBI/recordings.py`, run them alone, from the repository root:
`python -m pytest -m gpu tests/test_kernel_printer.py tests/test_fused_kernel.py tests/test_cpu_kernel.py tests/test_recordings.py -q`.
The trainer's simulation call and the set simulation call run the card's kernel and the recordings
call's helpers too, and the statistic sets compile their own kernels through `core/Solvers/nvrtc.py`,
so after touching
`core/Solvers/nvrtc.py`, `core/Solvers/fused.py` or `core/SBI/recordings.py` run
[the representation's card tests](#the-representations-card-tests) as well.

- `tests/test_kernel_printer.py`, 19: the printed text compiled by NVRTC against the plain
  stepping's arithmetic, the scan of the PTX for double precision, the compiler's log, and the
  arguments a kernel takes.
- `tests/test_fused_kernel.py`, all 37: the kernel itself, its PTX scanned as it is built among
  them, the refusal of a PTX that computes in double counting the lines it found, and the mixed-clock
  entry against a launch of each stride and length, each recording at its own parameters and its
  frames past its own left unwritten, and its guard.
- `tests/test_cpu_kernel.py`, 5: the processor's copy drawing the card's Philox words, and its frames
  against the card's on shared normals, on both steps, spontaneous and driven.
- `tests/test_recordings.py`, 17: the card's engine, the default engine on a CUDA device, the
  processor's copy asked for on one, the fallback and the refusal when the card's kernel cannot be
  compiled, its PTX holds double precision, it cannot be test-launched or the card's free memory
  cannot be read, an out-of-memory error in reading the card's free memory or in its test launch
  raised as it is, with the fallback and without it, a driven layout that cannot be built found
  before any launch, a call's peak on the card within its count, and the law against today's
  simulator
  ([The fused simulator against today's](science.md#the-fused-simulator-against-todays)); the card's
  engine and the law with no fallback, so that each runs on the card's kernel or fails.

Run alone on 4 December 2026, the 78 card tests took 34 s; on 2 December, at commit 84bb1a27, the 74
there were then took 39 s; on 30 November, the 70 there were then took 35 s. Each of the four files, run whole on 30 November,
took: `tests/test_kernel_printer.py` about 5 s; `tests/test_fused_kernel.py` about 5 s once the driver
holds the kernels' machine code, and about 10 s on its first run after a change to the kernel's
text, while the driver compiles the new PTX; `tests/test_cpu_kernel.py` about a minute, most of it
three cold compiles of Zig's C library, about 15 s each: a process's first build, and the builds of
the test of the accented path and of the child process, each in a folder of its own; and
`tests/test_recordings.py` about two minutes, of which the law test takes about 11 s once the
process has built the processor's copy.

## The representation's card tests

The six modules of the hybrid representation, `core/SBI/statistic_sets.py`,
`core/SBI/generic_set.py`, `core/SBI/statistics_graphs.py`, `core/SBI/training_rows.py`,
`core/SBI/hybrid.py` and `core/SBI/hybrid_training.py`, the set simulation call,
`core/SBI/set_simulation.py`, the set encoder, `core/SBI/set_encoder.py`, the set trainer's
three, `core/SBI/set_training.py`, `core/SBI/set_fit_state.py` and `core/SBI/set_records.py`, the
inference from sets of recordings, `core/SBI/set_inference.py`, the calibration of a set
posterior, `core/SBI/set_calibration.py`, its readable predictive check,
`core/SBI/set_predictive.py`, its step check and use of each part of the input,
`core/SBI/set_checks.py`, its pass rule, `core/SBI/set_pass_rule.py`, its narrowing round,
`core/SBI/set_rounds.py`, the averaged set posterior, `core/SBI/set_average.py`, and the prior of a
model of one's own screened on its own kernel, `core/SBI/set_prior.py`, are reached, of the front
ends,
by the command line's [sets](command-line.md#sets) family and by the window's steps 2 to 6, each
where its press runs: the Prior step's build and load (`build_set_prior`, `load_training_prior`), the
Training step's averaged training and average, the Checks step's pass rule, step check, input use,
timing and card test, the Inference step's two forms and its predictive check, and the Narrowing
round step's round, with each kept training's Resume and each average's Continue
([The set path](architecture.md#the-window) in Architecture;
[The hybrid representation](architecture.md#the-hybrid-representation),
[The set simulation call](architecture.md#the-set-simulation-call),
[The set encoder](science.md#the-set-encoder), [The set trainer](architecture.md#the-set-trainer)),
and nothing the card smoke gate runs reaches them; the command line's card test of them,
[sets smoke](command-line.md#sets-smoke) (`core/tool/sets.py`), runs them end to end. Their card
tests are the 116 gpu-marked tests of their seventeen suites, the card test's own among them, which run
inside every fast gate when a card is present. After touching one of the nineteen, or
`core/tool/sets.py`, `core/Solvers/nvrtc.py`, `core/Solvers/fused.py` or `core/SBI/recordings.py`,
which they run on the card, run them alone, from the repository root:
`python -m pytest -m gpu tests/test_statistic_sets.py tests/test_driven_numbers.py tests/test_statistics_graphs.py tests/test_training_rows.py tests/test_hybrid.py tests/test_set_simulation.py tests/test_set_encoder.py tests/test_set_training.py tests/test_set_inference.py tests/test_set_calibration.py tests/test_set_predictive.py tests/test_set_checks.py tests/test_set_pass_rule.py tests/test_set_rounds.py tests/test_set_average.py tests/test_set_card.py tests/test_set_prior.py -q`.

- `tests/test_statistic_sets.py`, 8: on the card, the generic set's two kernels compiled and loaded,
  with no warning record (a source that stopped compiling would leave torch's operations computing
  the same numbers, and every other card test passing); float32 within each number's tolerance of
  float64; a batch against its rows one at a time, its halves and its frame-major copy, bit for bit, and
  1,024 recordings of 1,000 frames against their halves; a recording that is not finite, in either
  set, a row of NaN beside neighbours it leaves as they were; today's features bit for bit as today's
  code computes them on the card; version 3's first 47 numbers bit for bit version 2's; and each set
  at the shortest and the longest recording, the generic set driven too, 1,024 recordings of 1,000
  frames and as many of 60,000 as the card's memory budget holds at the most either set was measured
  to hold, 93 bytes a frame a recording, at most 1,024 (so a card short of memory runs fewer rather
  than failing), finite, of its width, with no out-of-memory error.
- `tests/test_driven_numbers.py`, 5: on the card, each driven number against its independent float64
  computation at 1,000 and 10,000 frames (the card's FFT is cuFFT's); the driven numbers of a batch
  against its rows one at a time and its halves, bit for bit, at 1,000, 1,001 and 10,000 frames;
  float32 within each number's tolerance of float64; and the driven numbers computed with torch's
  synchronisation check set to raise, so that nothing reads a value back to the processor.
- `tests/test_statistics_graphs.py`, 10: on the card, the graphed generic set bit for bit the direct
  computation's at 1, 7, 256 and 1,000 recordings of 1,000 and 10,000 frames (one sub-batch each,
  5,120 and 512 recordings, filled up with zeros, but the 1,000 of 10,000 frames, which take two),
  and at 1,000 recordings of 8,577 frames, one of the lengths where cuFFT's workspace grows (596 a
  sub-batch, the second short), every kind of recording among them, spontaneous, driven with tones,
  driven without and driven on one entry point; parts of it beside today's features, and a choice
  without the driven numbers, which are then not computed; a short last sub-batch, at 1,000 and
  4,097 frames; the width read at a bucketed bin, bit for bit the exact one's; both parts captured
  and replayed with torch's synchronisation check set to raise; the sub-batches' rows at three
  lengths of a small budget; a shape seen before replayed without a capture; cuFFT's plan cache
  cleared between two calls (the graphs captured again, where a replay would reach freed memory),
  then full (the numbers computed directly, one warning record), then given room again; the cache
  cleared, then a direct computation's own transforms run (one driven recording of 30,030 frames)
  before the next call, which captures its graphs again all the same; and `drop`.
- `tests/test_training_rows.py`, 29: the trainer's simulation call for the typed 3D model on its
  spontaneous master box, on recordings of 1 s (1,000 frames) and at most nineteen rows a pass: a
  pass the same however memory cuts it, the strides and the clocks, the step divisor, the keys, the
  reduction against the kernel's own output and in the caller's order, what is not finite, a card
  that cannot run its kernel or is short of memory, the card prepared by the recordings call's own
  function, the refusals of a divisor, a time scale and a shape, the guard, a time scale too short for
  its stride refused as the guard refuses, a part's peak within its count, the halving, one credit a
  pass, inside a training batch too, and one row that does not fit.
- `tests/test_hybrid.py`, 1: a tiny training on the card with the recipe's own flow, its rows in
  pinned memory as a pass leaves them, its evaluation drawing on the card and its spread fitted
  there.
- `tests/test_set_simulation.py`, 23: the set simulation call for the typed 3D model on its master
  box, six rows of the development family's designs at 240 and 480 frames: a batch the same however
  memory cuts it, reading the generic set and today's features (two tests); a part as long as the
  budget holds, and under the memory limit as long as the limit holds beside the batch's results; a
  launch's and a reduction's out-of-memory error, each halving what failed; one
  recording that does not fit, by the count, in its launch and in its reduction; a length reduced in
  several sub-batches, whole and in parts whose ends fall inside them; each recording's length, place
  and row's parameters; the drive returned against its condition's carriers, every kind of component
  among them, and an exponential at its own sign whatever its value; every layout the experiment's
  own designs take launched when the call is prepared; a spontaneous recording's zero drive; a tone
  read at its frequency; the keys; a recording that blows up; one launch; an observed recording
  reduced as a simulated one, bit for bit; a time scale too short for its stride, and results
  that do not fit, each before anything is drawn; and the step divisor (three tests): a divisor of 1
  the call's own bits, on a clock computed apart from the call, a divisor of 2 doubling each stride and the settling's steps and halving each
  step, its recordings at the same lengths and places, and the kernel's printed source the same at
  both.
- `tests/test_set_encoder.py`, 10: on the card, another order of a row's recordings within 1e-6
  and an empty slot bit for bit; the same batch read as the same bits twenty times, from the batch
  and from copies of it, its elements too, sixty-four rows of up to thirty-two recordings, where a
  sum taken by the card's atomic additions differs at the first read again; a batch whose lengths
  are read in runs, each padded to its longest, read as the reading of one length at a time reads
  it, with the learned part at the encoder's waste and at one that reads every length in one run,
  and without it (three tests), and a recording of 1,000 frames read alike alone and in one run
  beside two of 10,000, each within 1e-5 with TF32 off; a batch read in runs giving the same bits
  read again, under cuDNN's deterministic algorithms; a recording that is not finite reaching no
  other element of its run; and the encoder reading a batch of eight rows within 1e-4 of the
  processor (about 1e-6 apart as measured), float32 throughout, every weight's gradient finite and
  not 0 throughout at the first step, forty steps of Adam bringing a loss below half its first
  value, and the scaling's buffers unmoved.
- `tests/test_set_training.py`, 11: the set trainer for the typed 3D model on its master box, its
  development family cut to recordings of 1 to 2 s: the frames a training batch holds, measured
  where the memory limit leaves 256 MiB beside what the set call holds beside its parts, a power of
  two whose forward and backward over the family's shortest recordings, with the batch's copy of
  its recordings, stay inside the batch's share of that room; the frames a simulation call holds,
  measured with them, whole batches, whose results, allocated as the set call allocates them, and
  such a batch's forward and backward beside them stay inside that room; and, at a pass of 64 rows,
  a validation of 32 and two passes, in calls of 2^19 frames and batches of 2^17, a training
  writing its posterior, which loads back whole, and removing its kept fit; the validation set,
  two calls of several batches, simulated again every pass and once more for the element spread,
  the same bits each time, and the first pass's calls, which the scaling is fitted on, simulated
  twice, the same bits; a training stopped after its first pass resumed, both its frames read from
  the kept fit while the card's memory reads twice as much, to the same bits as the training that
  never stopped, at two calls a pass or more, each of more than one batch, and to the same losses,
  rows and recordings left out and time scales drawn again, pass by pass, and to the same range of
  what it read, bit for bit (two tests); a row none of whose
  recordings is finite left out of the loss and counted, and each recording that is not finite
  counted; and, once the set simulation call is built, the kernels it records (each layout's source
  the call built, the first the mixed-clock kernel, NVRTC's version and the driver's), a kept
  training of another kernel's source or of another NVRTC refused and marked as one that cannot be
  resumed, and one kept under another driver warned about, its preparation going on (three tests);
  and, at the same sizes, a short fit's timing, twice: its preparation, the scaling's simulation, one
  pass and its validation each timed, a diagnostic written and read back, no kept training and no
  posterior, and the passes estimated up to the fewer of the most passes and those the wall-clock cap
  allows, stopped by the most passes at a cap of 55 minutes and by the cap at 30 s.
- `tests/test_set_inference.py`, 2: a tiny training of the development family cut to recordings of
  1 to 2 s (a pass of 64 rows, a validation of 32, two passes), its posterior read back on the card,
  and two recordings, one spontaneous and one a tone, giving 64 samples, every one finite and inside
  the box; and a tiny training's posterior, as above, drawn from given the tier-1 cell's values
  simulated at a design of a spontaneous recording of 1.5 s and a tone of 2 s, its observation
  holding the truth, the cell, the design and the seed and its recordings as files, each parameter's truth beside its quantiles, the
  same summary and samples given those files as recordings, and the same seed simulating the same
  bits.
- `tests/test_set_calibration.py`, 2: a tiny training's posterior, as above, read back on the card and
  calibrated at a design of a spontaneous recording of 1.5 s and a tone of 2 s, 8 observations of 50
  draws each; the observations simulated twice from one seed, the same bits, their recordings on the
  processor, the longest first; and the same calibrated at half the step, its reading and its
  control at the step reading the same observations, every coverage from 0 to 1.
- `tests/test_set_predictive.py`, 1: a tiny training's posterior, as above, read back on the card and
  checked at a design of a spontaneous recording of 1.5 s and a tone of 2 s, 2 observations of 600
  draws each, the least for their 6 tests, and the references on: every p-value from one over 601 to
  1, each reference's flagged share from 0 to 1, the pure tone at 31.64 Hz, one observation outside
  the box a parameter, and the figures written.
- `tests/test_set_checks.py`, 2: a set posterior of the development family cut to recordings of 1 to
  2 s, its networks fresh, read back on the card: a step check of 8 observations at a design of a
  spontaneous recording of 1.5 s and a tone of 2 s, its observations read and left out making 8, and
  an input use of 64 held-out rows, each part replaced by its mean over 64 rows more, every part the
  encoder reads named in its order with a finite rise. And the same posterior and a second training of
  its design, its networks from another seed and its own z-scoring, averaged and read back on the
  card: an input use of 64 held-out rows read by each member, each member named by its place and its
  id with a finite loss and every part its encoder reads, each with a finite rise.
- `tests/test_set_pass_rule.py`, 2: a set posterior of the development family, its networks fresh,
  read back on the card and judged at the spontaneous pair alone: a calibration of 8 observations of
  50 draws and a predictive check of 2 observations, each written as its own record and named by the
  rule's as its parent, the floor judged on the tier-1 box, the design's verdict its checks' and the
  floor's, the rule unstated and not full size. And a tiny training's posterior cut to recordings of
  1 to 2 s, a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a
  round of two passes on it, its narrowed posterior read back on the card and judged at the same
  sizes with no design named: its one entry at the round's design, its two checks' records named,
  and the rule stated.
- `tests/test_set_rounds.py`, 3: a tiny training's posterior, as above, a simulated observation at a
  design of a spontaneous recording and a tone of 1 s, and a round of two passes on it (a pass of 64
  rows, a validation of 32) along the parent's five best-constrained axes at 0.999: every row the
  round simulated at that design and, of each call's rows, more than 99 % read back inside the region
  (the rest a rounding outside its edges), its posterior read back narrowed, with the consent, its
  record holding the shares of the prior it keeps and the truth's place along each direction, and an
  inference with it on the observation's own recordings, the consent recorded; and the same round
  stopped like a Ctrl-C right after its first pass is saved, kept after one pass with its region, and
  resumed from the kept round, drawing no region, to its end, its record saying it was resumed after
  two passes and the kept round let go. And an average of two tiny trainings from the seed 11, a
  simulated observation at a design of a spontaneous recording and a tone of 1 s, and a round of it
  from the seed 12, two passes a member: a narrowed average of two members, `r_1` and `r_2` from the
  seeds 12 and 13, each narrowed in the one region drawn from the average, read back only with the
  consent; the whole under 30 minutes. And an average of two such trainings of one pass, a simulated
  observation as above, and a round of it from the seed 12, one pass a member, stopped like a Ctrl-C
  between its two trainings, the first finished in the region drawn from the average, no training
  kept, and listed among the averages begun and not written; continued after the first on its record
  as the trainer wrote it, with no seed given and drawing no region, the second trained from the
  seed 13 as `r_2` in the first's region and the two averaged as `r`, its record naming the round's
  consent, and nothing listed after; the whole under 30 minutes.
- `tests/test_set_average.py`, 3: two tiny trainings of the development family cut to recordings of
  1 to 2 s (a pass of 64 rows, a validation of 32, two passes), from two seeds, averaged and read
  back on the card, its batch the members' halved; a calibration of 8 observations of 50 draws, a
  predictive check of 2 observations and a step check of 8, its observations read and left out making
  8, at a design of a spontaneous recording of 1.5 s and a tone of 2 s, each record's parent the
  average; the whole under 30 minutes. And two such trainings of one average, from the seed 11,
  stopped like a Ctrl-C right after the second's first pass is saved, the first finished and the
  second kept in its place; resumed from the kept training with no seed given, the second going on
  from its kept pass and the two averaged, read back with both as its members and no kept training
  left; the whole under 30 minutes. And two such trainings of one pass, from the seed 11, stopped like
  a Ctrl-C between the two, the first finished and no training kept; continued after the first on its
  record as the trainer wrote it, with no seed given, the second trained from the seed 12 as `avg_2`
  and the two averaged as `avg`, the members, seeds and names of a run never stopped; the whole under
  30 minutes.
- `tests/test_set_card.py`, 1: the command line's `sets smoke` for the typed 3D model over its own
  tier-1 box, its own tiny prior installed in the test's own store and named by `--prior`: a training of three passes of 256 rows on the development family's own lengths
  (1 to 10 s), a calibration at the spontaneous pair, a step check, an input use, an inference of four
  bench recordings of 10 s simulated and written as `.npy` files, a predictive check of its
  observation, a round of two passes around it and an inference from the narrowed posterior, each
  stage framed and finished; each `[prism]` line a record the store holds, and no other record but
  the prior; the files each inference read giving its observation's digest; the narrowed posterior's
  inference recording its consent; and the whole under 15 minutes.
- `tests/test_set_prior.py`, 2: the typed 3D model's spontaneous cell kept and the same cell with
  the motor's time constant at the box's low end dropped by the fused simulator's screen, as their
  plain stepping in double precision from the same start stays finite and diverges; and a tiny prior
  built on the card over the master box, read back by the set training's loader and marked as the
  kernel's screen.

Run whole on 1 December 2026, each of the three files took under half a minute. Run alone on
2 December 2026, at commit 84bb1a27, the 34 card tests there were then took 29 s; on 3 December, at
commit 8f0b2f37, the 87 took 2 min 49 s; on 3 December, the calibration's card test alone took
20 s, its training included, and the predictive check's, run with its suite, 27 s, its training
included; on 4 December, the 100 took 3 min 32 s, the step check's and input use's card test 13 s;
and later on 4 December, the round's suite among them, the 101 took 3 min 56 s, the round's card
test 20 s, its parent's training included; and later still that day, the timing's test and the
card test of the whole route among them, the 103 took 4 min 42 s, the timing's test 21 s and the
card test of the whole route 24 s. On 7 December, the averaged set posterior's card test alone took
52 s, its two trainings included; on 8 December, at commit 1498fddb, the 105 took 5 min 43 s;
and on 9 December, the pass rule's suite among them, the 113 took 9 min 9 s, the pass rule's card
test 23 s and the input use of an average 32 s; on 11 December, at commit 008342f6, the 114 took
9 min 49 s.

**The statistic sets' speed.** Measured on 1 December 2026 on the card (an RTX 5070 Ti), at a batch
of 1,024 float32 recordings of a noisy oscillation (a cosine at 0.02 cycles a frame whose phase
diffuses, with noise added), each set computed whole, its time a recording, the generic set at its
version 2 (version 1 took 12.2, 18.5 and 95.8 µs, its peak's width read at one smoothing):

| frames | the generic set | today's features (groups A to F) | the generic set's peak memory |
|---|---|---|---|
| 1,000 | 25.0 µs | 32 µs | 92 MiB, 94 bytes a frame a recording |
| 10,000 | 32.8 µs | 36 µs | 666 MiB, 68 bytes a frame a recording |
| 60,000 | 142.0 µs | 198 µs | 3,987 MiB, 68 bytes a frame a recording |

At 1,000 frames the generic set's time goes to dozens of small launches more than to arithmetic: the
peak, its width and its clarity together the most (8.4 µs a recording, the width's ladder of
smoothings among them), then the bands' and the roll-off's, and the bicoherence's (about 2.5 and
1.7). At 60,000 it went to the peak, its width and its clarity (58.9 µs a recording, most of it the
width's smoothings over every bin or every second), the band-pass and its inverse FFT (21.7), the
sort for the quantiles (16.2), the FFT and its power (10.3), the autocorrelation's inverse FFT
(8.9), the two kernels (8.1 and 7.1), the
standardisation (5.3), the bicoherence (4.8), and the bands and the roll-off (4.0). At 1,000 frames
a timing can double from one run to the next with what else the card, shared with the desktop, does.
Before its two kernels, torch's operations alone took 13.5, 26.7 and 147.1 µs at the three lengths
(version 1). All 47 numbers are kept, and their speed is given here as measured. The comparison
measured both sets again at the same batch and lengths, beside the hybrid network's own forward
pass, and set a pass's simulation and statistics beside its network pass
([The comparison with the hand-made features](science.md#the-comparison-with-the-hand-made-features)).
The speeds of record are that second measurement's, after the comparison's ten trainings, on
2 December 2026, which supersede the table's: the generic set took 18.49, 35.88 and 140.18 µs a
recording at 1,000, 10,000 and 60,000 frames, and today's features 23.18, 30.60 and 193.03 µs,
against the network's forward pass of 0.88, 6.37 and 38.62 µs (forward and backward, 3.69, 15.49
and 90.62): the generic set 21.0, 5.6 and 3.6 times the forward pass. Its peak memory was 0.09, 0.65
and 3.89 GiB, the forward pass's 0.04, 0.41 and 2.42 GiB. The same measurement before the ten gave
the generic set 17.19, 31.49 and 142.27 µs, the figure at 10,000 frames moving by about 10 % from
one run to the next. Inside a pass the set costs more: at a pass's own sub-batch of 256
recordings of 10,000 frames it took 152.6 µs a recording alone, and a sub-batch's reduction 139.6
µs reading it against 2.60 µs reading nothing, a batch of 256 recordings costing about what one of
1,024 does (about 37 to 39 ms). A fresh pass of 87,914 rows, drawn, simulated and reduced, took
17.3 s reading the generic set and 3.8 s reading nothing, the statistics' share 13.5 s, against 5.5
to 5.7 s for the network's pass over the same rows (7.9 s the first time, cuDNN choosing its
kernels) and 0.4 s for the validation loss; in the fresh-rows training a pass took 18.0 s on
average, and an epoch with its pass 24.0 s.

The generic set's version 3 adds the driven numbers. Measured on 2 December 2026 on the card, at a
batch of 1,024 float32 recordings driven by two tones on one entry point, the driven numbers alone
took 8.2 and 22.4 µs a recording at 1,000 and 10,000 frames, against version 2's 22.0 and 34.3 µs in
the same run (0.37 and 0.65 of it). At 60,000 frames version 3 of a driven batch peaked at about 78
bytes a frame a recording, the recordings and the drive held: version 2's own peak, the driven
numbers' being about 50. The driven numbers read the drive only at the tones' entry points, so that
what they hold beside the drive does not grow with its entry points: with a drive of six, the tones
on two of them, version 3 peaked at about 98 bytes, version 2's peak and the drive's 24, the driven
numbers' being about 77, and they took 26 µs a recording at 10,000 frames, against version 2's 32.
Once version 2 read the peak's width last, the spectrum's power held through the band-pass and the
transform let go before the width, its peak moved by 4 bytes a frame either way, the same day: up on
recordings whose peaks lie low (version 3 of the driven batch about 82 bytes, and 102 with a drive of
six), down on recordings whose peaks lie high (version 2 alone at 4 to 64 recordings of 60,000
frames, half of them white noise: 89 to 91 bytes, from 97 to 99.5); the time a batch was the same
within the run's noise.

Computed by the graphs (`core/SBI/statistics_graphs.py`, a sub-batch of 5,120,000 frames at a
time), on 2 December 2026 on the card, at a full sub-batch of the noisy oscillation, the generic set
took 2.69 and 22.67 µs a recording at 1,000 and 10,000 frames, and 4.62 and 41.32 driven by two tones
on one entry point; with half the recordings white noise, whose peaks lie anywhere and so lengthen
the width's ladder, 3.58 and 44.94, and 4.68 and 41.04 driven. At sub-batches of twice as many
frames, the same day, the graphs took 2.73 and 21.40 µs, and 4.82 and 40.91 driven, against the
direct computation's 3.33 and 42.90, and 5.58 and 67.29, in the same run (half of them white noise,
3.58 and 43.44, against 4.61 and 58.29). Their memory, and why the sub-batch is not the larger one,
are in [The hybrid representation](architecture.md#the-hybrid-representation).

## What a green suite does not certify

- **The GPU path.** With a card present, the gpu-marked tests run on it inside every fast gate. Those
  of today's simulator (`tests/test_gpu_paths.py`, and some in `tests/test_user_sbi.py` and
  `tests/test_diagnostics.py`) run nothing at real size, and they read no real bounds or cell file:
  a tiny test model stands in. The card smoke gate covers those. The fused simulator's read the
  shipped models' own files, but at small sizes, the largest, the law test, simulating 1,024
  recordings of 4 s a condition on each engine; and the smoke gate does not reach the kernel
  ([The kernel's card tests](#the-kernels-card-tests)). The hybrid representation's run the
  trainer's simulation call on at most nineteen rows of 1 s and the network on a tiny training of
  synthetic rows, and only the statistic sets at a real size, up to 1,024 recordings of 60,000
  frames, as many as the card's memory budget holds; the set simulation call's run six rows of
  designs at 240 and 480 frames, never the development family's lengths of 1,000 to 10,000; the set
  encoder's read up to sixty-four rows of recordings of 600 and 1,000 frames, and train on eight;
  the set trainer's train on passes of 64 rows of recordings of 1 to 2 s, and the inference's read
  two recordings with such a training's posterior; the card test of the whole route trains on the
  development family's own lengths, but on passes of 256 rows, three of them; the checks', the pass
  rule's, the narrowing round's and the average's run on such tiny trainings' posteriors;
  the smoke gate reaches none of these modules, and only a training at full size, such as the
  comparison's ([The comparison with the hand-made features](science.md#the-comparison-with-the-hand-made-features))
  or the averaged trainings of the development experiment [The retrain runbook](retrain.md) names,
  runs them at real size ([The representation's card tests](#the-representations-card-tests)). No
  suite runs the window's steps on the card: every window suite stands the engine in, so a press of
  the window on sets of recordings at full size is certified by a run from the window alone.
- **TorchScript's first runs** are not bitwise-reproducible on CUDA; warm up before any bitwise
  comparison
  ([The solver, CUDA graphs and reproducibility](architecture.md#the-solver-cuda-graphs-and-reproducibility)).
- **A seeded run on CUDA or across devices.** On today's simulator a seed repeats an experiment on
  one device and gives a bitwise repeat on the CPU only; the suites' reproducibility checks of it
  run on the CPU (same link). On the fused simulator a key made from a seed repeats a call bit for
  bit on the card as on the processor, but the card and the processor's copy, on the same key, are
  not each other to the bit: over a short integration they agree within 1e-4, and over recordings
  of seconds the suites compare them in law
  ([The fused simulator against today's](science.md#the-fused-simulator-against-todays)).
- **Calibration at small sizes.** SBC at smoke or test sizes has no power: a pass or a FAIL there says
  only that the code ran ([Reading calibration honestly](science.md#reading-calibration-honestly)).
- **The step's accuracy.** `tests/test_record_clock.py` pins the record clock's arithmetic: the
  stride and the recorded step at every time scale, the transient at the certified step, the drive's
  origin at the first frame, a probe and a forced drive read at their known phase, the schedule's
  filter and the batch loop agreeing. `tests/test_user_sbi.py` pins the corrected step's order two
  with the noise off, its prediction equal to the plain step bit for bit, and its drive read at both
  ends of every step across seams. No suite measures how far either step's own error moves a feature;
  that was measured by hand, and is stated in [Nondimensionalisation](science.md#nondimensionalisation).
- **The window on a screen.** Offscreen tests cannot see layout, painting or a native dialog. Window
  features are checked by hand on a real screen, and the display-marked tests run only with
  `QT_QPA_PLATFORM=windows`.

## Writing tests

- **Stand-ins, not real simulations.** The fast gate has little headroom under its target, so a new
  fast test uses stand-ins. `tests/_fixtures.py` holds them: `stubbed_training` (a training stage that
  stops before the network), `stub_calibration_battery` (everything a calibration simulates or
  samples) and `stand_in_gen_obs` (a cheap simulator of the right shape); and `build_tiny_run`, behind the `tiny_run` fixture, when a test needs a real
  prior and posterior at tiny size.
- **A run in a window test is the stand-in run** of `tests/_runs.py` (`StandIn`, `start_run`,
  `running`): a plain function the real worker runs through a page's real `dispatch`, saying what
  the test tells it to, line by line, and ending as the test says. The window's clock is moved by
  hand (`Clock`) and the event loop turned until something is so (`turn_until`), never by a sleep;
  `build_run_host` (`tests/_fixtures.py`) makes a bare page to host it, and the window's suites share
  their other helpers in `tests/_window_helpers.py`.
- **The test model lives in the real `Resources/` while it is installed.** `install_sbitest`
  (`tests/_fixtures.py`), which `build_tiny_run` calls, and `sbitest_installed`, through which
  `tests/test_tool.py`'s module fixture installs it, write a one-variable model, SBITEST, into its own
  folder, `Resources/Models/sbitest/`: `bounds/`, `cells/`, `units.txt` and `SBITEST.json`, so that
  the tool can be driven with real `--bounds` and `--cell` files. Its teardown removes them in a
  `finally`, and the folder with them, `sbitest_installed` takes them out however its block ends, and
  an install that fails partway takes out what it wrote. An install registers every model
  file on disk (`core.registry.load_user_models`), and its teardown takes out the test model alone,
  so the shipped models of your own, SHM, SHM2 and the typed 3D hair-bundle model, stay registered
  for the rest of the process, and every model list a later test builds lists them, the typed model's
  name of 24 characters among them. Other suites write throwaway models
  there the same way: `tests/test_user_models.py`'s UMTEST models, and `tests/test_user_sbi.py`'s full
  user-model pipeline. The session guard `_no_inputs_written` fails a run that ends with any of them
  left. A killed run never reaches the `finally` and leaves them behind: delete whatever `git status`
  lists as untracked under `Resources/`. They are not inputs. Until then every install of the test model
  refuses before it writes anything, naming the files it found there.
- **A widget that was never shown** reports a placeholder size from `width()`: 640×480 for one built
  without a parent, 100×30 for one built inside another. The suites run offscreen and show nothing,
  so assert on `sizeHint()`, `minimumSizeHint()` or `maximumWidth()`, or show the widget, resize it
  and pump the events first (`qt_app` and `pump` in `tests/_fixtures.py`).
- **Assert order, not adjacency.** `src.index(a) < src.index(b)` survives a line inserted between the
  two; a check that they are neighbours does not.
- **Do not edit a test to make a refactor pass.** When a behaviour test fails under a change that
  should not change behaviour, decide which of the two is right, and suspect the change first. A test
  that reads source, below, is the one kind a rename breaks by design.
- **A test that reads source must keep seeing the words it looks for.** Several tests read the source
  of a function, so a rename or a rewording fails them by design; change the test in the same commit.
  Assert on code through `code_only` (`tests/_fixtures.py`), which strips comments and docstrings: a
  comment that documents a fix contains the very text the check forbids.
- **Pin that a knob reaches its target, not just the signature.** A setting a function accepts and
  never passes on satisfies a signature check. Follow it to where it is used, as
  `tests/test_applied_and_pending.py::test_start_hands_the_averaged_training_every_setting_as_typed`
  does: it sets the Training step's fields, presses its button, and asserts the values arrive as the
  averaged training's keyword arguments, each as typed.
- **Slow-mark a real simulation that takes more than about a minute** (`@pytest.mark.slow`), so the
  fast gate stays fast.
