# Testing

Checked against commit 752323ee.

This page is for whoever changes the code: the interpreter and the environment a check needs, the
test gates and their markers, the card tests the fast gate runs, the command lines that run the
fused simulator's and the hybrid representation's card tests alone, with the statistic sets' speed
on the card, what a green suite does not certify, and notes for writing tests. What each flag means is on [The command-line tool](command-line.md), and the rules the tests
pin are on [Rules and traps](rules-and-traps.md).

## Environment and interpreter

- The interpreter is `.venv\Scripts\python.exe`, the Python of the environment `uv sync --locked`
  builds in the repository's folder: Python 3.12.12, on uv's own CPython, with the same library
  versions as the conda environment PRISM ran in until November 2026 (torch 2.9.0+cu130 and PySide6
  6.9.3 among them), and one library that environment did not have, `ziglang` 0.17.1, Zig's C
  compiler, with which the fused simulator compiles its kernel for the processor
  ([The fused simulator](architecture.md#the-fused-simulator)). The `python` on PATH is a different
  interpreter, with none of the dependencies.
  Every `python` on this page means `.venv`'s.
- sbi 0.26.1 is installed, as `requirements.txt` pins it, with its two new dependencies, skorch and
  tabulate (since 1 October 2026; sbi 0.25.0 before), and nflows 0.14. The set trainer trains in a
  loop of its own; sbi builds the flow it trains (`posterior_nn`, in
  `core.SBI.hybrid_training.build_flow`). A kept training records the versions of torch, sbi and
  nflows and a digest of five files of sbi's trainer and network builders
  (`core.SBI.fit_state.libraries`), and is resumed only under the same, so an upgrade leaves every
  kept training unresumable: finish one first. An upgrade must keep the set path's suites green,
  `tests/test_set_training.py`'s resume to the same bits among them, and `tests/test_fit_saving.py`,
  whose test of the libraries pins their versions. The earlier design's TARP numbers from before the
  0.26.1 upgrade are not comparable with those after it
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
  ([Inputs and records](getting-started.md#inputs-and-records) says when each is read, and which
  root each run writes to). Point `PRISM_ARTIFACTS` at a scratch folder, or wrap the code in
  `core.artifacts.use_store`, to keep a check's records out of the real `Artifacts/`. Inside a
  running process, the default store keeps the root it was first built with, so set the variable
  before anything builds it, or use `core.artifacts.use_store`. A pytest run clears
  `PRISM_ARTIFACTS` for its whole session (`_environment_settings_cleared`, beside
  [the session guards](#test-gates-and-markers)): the suites install a records root of their own,
  and a test that needs the variable sets it itself. `PRISM_RESOURCES` it assigns, whatever the shell
  exports: the suites read [a copy of their own inputs](#test-gates-and-markers), never the models you
  keep.
- `PRISM_VRAM_CEILING_GIB` is set by nothing here: export it yourself for a script or a run of the
  tool. A pytest run clears it for its whole session, whatever the shell exports, so the suites and the
  card tests among them run with no memory limit unless a test sets one. (The window's memory limit,
  kept in Settings, is put back after every test, so a test cannot leave one for the next.)
  [Environment variables](command-line.md#environment-variables) says when it is read.
- `PYTORCH_CUDA_ALLOC_CONF` is given an allocator policy by `core/config.py` when it is imported,
  unless one is already exported ([Memory and devices](rules-and-traps.md#memory-and-devices)).

## Test gates and markers

The configuration is in three files: `pytest.ini` (the test folders and the markers), the root
`conftest.py` (the environment defaults, the suites' inputs and the marker skips) and
`tests/conftest.py` (the fixtures and the session guards).

The suites' inputs are the hair bundle's eighteen files in `tests/inputs`: its model file, its units, three
bounds files, four cells and nine experiments. For each run the root `conftest.py` copies them into a
new folder for temporary files, names that folder in `PRISM_RESOURCES` before anything imports
`core.config`, and removes it as the run ends (one a killed run left goes as a later run starts, once a
day old). So a run finds the same model on every computer, with
your own models in `Resources/`, with none, or with no such folder. The files are held to their bytes
by their digests (`tests/test_suite_inputs.py`), and `.gitattributes` keeps git from changing their
line ends.

- **The fast gate** is `python -m pytest -m "not slow" -q`, run as one process, with a target of 16
  minutes. One process, because the session installs its temporary records root once: only a single
  process can catch code that swaps the default store and never puts it back, and a gate split
  across processes hides it. Its time of record is taken in one process on a quiet machine, nothing
  else running: at commit ed6c78e6, on 24 December 2026, in the uv environment, 4970 passed and 14
  skipped (the display-marked tests) in 46 min 54 s, in the afternoon, the card present, so the gpu-marked
  tests ran on it; the target of 16 minutes is not met. At commit 594b3794, the same morning, 4939 had
  taken 45 min 6 s; at commit 131932d0, on 23 December, in the
  evening, 4936 had taken 45 min 36 s; at commit 004c1e5e, on 23 December, at night,
  4803 had taken 43 min 27 s, with a few short scripts on the processor beside it for part of the time;
  at commit 23479c7b, on 21 December, just before midnight, 4485 had taken 37 min 10 s; at commit
  ec0360f2, on 19 December, just after midnight, 4085 had taken 34 min 55 s; at commit 98bb2201, on 18
  December, at midday, 3946 had taken 33 min 18 s; at commit 86c365f0, on 17
  December, in the afternoon, 3941 had taken 32 min 34 s; at commit 5233ed17, on 16 December, in
  the morning, 3851 had taken 32 min 17 s; at commit 34d23b80, on 15 December, at
  night, 3799 had taken 28 min 25 s; at commit 008342f6, on 11 December, 4720 had
  taken 1 h 8 min 18 s, 3 deselected (the slow set of the design before sets of recordings); at
  commit 1498fddb, on 8 December, 5133 had taken 1 h 4 min 8 s; at commit 84bb1a27, on 2 December, at night, 4695 had taken 1 h 5 min 46 s; at commit
  187fcfc6, on the evening of 30 November, 4599 had taken 1 h 25 min 43 s; at commit fa3704ea, on
  26 November, 4482 had taken 1 h 25 min 30 s; at commit f84224e9, on 25 November, 4371 had taken
  1 h 14 min 29 s; and at commit f91ac4c9, on 23 November, 4320 had taken
  1 h 21 min 58 s, on an evening the computer ran slower: one of the
  slowest, run in the conda environment and the uv environment back to back that evening, took 117 s
  in both, against 84 s on 21 November. Every recording simulated in it takes the corrected step
  where its model admits it ([Nondimensionalisation](science.md#nondimensionalisation)), which costs
  about twice the plain step's arithmetic. At f91ac4c9, `--durations=15` named its slowest, every one
  a real simulation of the design before sets of recordings, gone with that design.
- **The full run** is `python -m pytest`. With the slow set empty it runs what the fast gate runs;
  log it to a file all the same.
- **The slow set**, `python -m pytest -m slow`, holds no test: the three it held were real
  simulations of the design before sets of recordings and went with that design, so
  `python -m pytest -m slow` collects nothing and exits with code 5. The marker stays registered, so
  that the fast gate's command line stays as it is, and a real simulation that takes more than about
  a minute is marked with it ([Writing tests](#writing-tests)).
- **The markers**, registered in `pytest.ini` and turned into skips by the root `conftest.py`:
  - `slow`: left out of the fast gate; it marks no test now (the slow set, above);
  - `gpu`: needs CUDA, and is skipped when `torch.cuda.is_available()` is false; with a card
    present, the gpu-marked tests run on it inside every fast gate: the fused simulator's, 15 in
    `tests/test_kernel_printer.py`,
    all 37 of `tests/test_fused_kernel.py`, 5 in `tests/test_cpu_kernel.py` and 1 in
    `tests/test_recordings.py` ([The kernel's card tests](#the-kernels-card-tests)), and the hybrid
    representation's, the set simulation call's, the set encoder's, the set trainer's, the
    inference's from sets of recordings, the calibration's of a set posterior, its predictive
    check's, its step check's and input use's, its pass rule's, its narrowing round's, the averaged
    set posterior's, the card test's of the whole route, the drill's of a training ended like a power
    cut, the prior's screened on the model's own kernel, the identifiability report's local
    map's and trained report's, and those of models that are not the hair bundle: 9 in
    `tests/test_statistic_sets.py`, 5 in `tests/test_between_set.py`, 5 in
    `tests/test_driven_numbers.py`, 10 in `tests/test_statistics_graphs.py`, 41 in
    `tests/test_set_simulation.py`,
    10 in `tests/test_set_encoder.py`, 14 in `tests/test_set_training.py`, 3 in
    `tests/test_set_inference.py`, 2 in `tests/test_set_calibration.py`, 1 in
    `tests/test_set_predictive.py`, 2 in `tests/test_set_checks.py`, 3 in
    `tests/test_set_pass_rule.py`, 8 in `tests/test_set_rounds.py`, 3 in `tests/test_set_average.py`,
    2 in `tests/test_set_card.py`, 1 in `tests/test_set_fit_drill.py`, 2 in
    `tests/test_set_prior.py`, 2 in `tests/test_local_map.py`, 1 in `tests/test_set_report.py`, 1 in
    `tests/test_any_model.py` and 5 in `tests/test_four_models.py`
    ([The representation's card tests](#the-representations-card-tests)); 188 in all, in
    twenty-five suites ([The card tests in the fast gate](#the-card-tests-in-the-fast-gate));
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
  own, `tests/test_checks.py`: the scratch store of the card test; then the checks of a posterior
  trained on sets of recordings: what each is, how the pass
  rule's record decides a design and how the informing checks read, the headline over the designs and
  the summary the chain and Home read, the card test in a scratch store; and the page: each design's
  block and its result page, the table of the checks that inform, what each press dispatches and
  remembers, the two sizes, how the page is made, and what it never says.
  `tests/test_report_page.py` (64 tests): the identifiability report's page and step 1's rough
  report: what the view says of a record's results, with what a record could not read never a number,
  and what makes a figure read otherwise than it looks said beside it (a claim its confirming posterior
  refutes, a log ratio that left observations out, a coverage below its line, a time scale drawn
  again, a reading that is biased or a lower bound, what an information is measured against, the
  record's limits); that the report's row counts its claims by how they stand; what each page offers,
  refuses under its own rows and hands its stage, each design offered by a name the posterior that
  confirms reads too, and a posterior to confirm asked for only where one can answer; which record
  is the current one, what is said of one read at other recordings than its designs hold now, and of a
  point whose cell's file has changed; what is put back when the posterior, the experiment or a file
  changes, and said, and that a thing left unticked stays so when it goes and returns; that with a
  run live, when nothing is read, the page opened offers what the last reading found with every
  choice as it stood, and a record whose designs no reading has looked at since it was made says so,
  and is not said to be of other recordings; that a posterior brought into use then is never shown
  as the last one; and that nothing of either page is remembered. Every step that runs
  something on sets of recordings is pinned with the engine standing in: the call each press
  dispatches, with the settings it was handed, and what the step does with the record it returns. The shared stand-ins and builders are
  `tests/_fixtures.py` (`build_window`, `build_part`, `build_inference`, `build_run_host`),
  `tests/_runs.py` (the stand-in run and the window's clock moved by hand), `tests/_dialogs.py` (the
  record of every question, plain Windows message, chooser, opening and move to the Recycle Bin),
  `tests/_built.py` (the record of every window and part the builders made, deleted when the test
  ends) and `tests/_window_helpers.py`.
- **The suites of models of your own.** `tests/test_user_models.py`: the compiler of a model's texts
  (the named intermediates, the entry points, the derived scales and the constants, with their
  rules), the generated steps, the model file's versions (the strict readers of versions 4 and 5, the
  check of versions 1 to 3 and the migrations), the save, which writes version 5 with JSON bounds, cell
  and units files, what it refuses, and that one that fails half way leaves every file as it was, and
  why a run could not use a bounds file; it also holds tests of the program's look, its icons, its start
  and the requests a run makes of Windows, its seven display-marked tests among them.
  `tests/test_suite_inputs.py` (9 tests): the inputs the suites read: the copy made for the run and no
  other folder, whatever the shell exports; the eighteen files, byte for byte; the guard that watches
  the inputs you keep, which opens none of them; the models a test registers, gone as it ends; and no
  folder of models at all, which lists no model and is made by the first import or the first save.
  `tests/test_input_files.py` (106 tests): the bounds, cell and units files as JSON: read back as their
  text is, a file typed wrongly refused with its place, a text bounds file with a comment that would
  hide a name refused, one whose limits hold a letter typed for a digit among them, a name in both
  formats refused wherever it is read, and PRISM writing over none but the files it wrote and nobody
  changed since.
  `tests/test_model_draft.py` (147 tests): a model as the page it is typed on holds it, with no window:
  the hair-bundle model typed in from nothing is the model of its file, down to the kernel's text; four
  other models typed, saved and read back; what PRISM proposes and that nothing typed is lost; what a
  save may change, what a copy takes, and what holds the units; what was typed since a model was opened;
  the advice on an equation that cannot be read; the trial.
  `tests/test_builder_page.py` (79 tests): that page itself: the tables following the equations as they
  are typed, every part of a model through its control, each error under its own row, a save refused
  while a run is live, a used model opening closed, and nothing cut at the window's least size.
  `tests/test_model_import.py` (65 tests): a model's folder imported byte for byte, whole or not at all,
  what is left out named with why, what used a model, and the delete, which sends the whole folder or
  nothing.
  `tests/test_experiment_draft.py` (34 tests): an experiment as the page it is typed on holds it, with
  no window: the hair bundle's experiments typed in from nothing are those of their files; the ranges
  proposed from the usual set, following it until one is typed; what a training cannot read refused
  under its own row; the sets shown beside the ranges the training's own draws; which experiments stay
  as they are; and a save writing one file, never one a person wrote.
  `tests/test_experiment_page.py` (61 tests): that page itself, and the ways to it from the list of your
  own models and from step 1: every part of an experiment through its control, a number half typed left
  as it stands and gone with its experiment, one typed in a unit that has changed since said (an
  amplitude, an end of a range, a noise), a save refused, an experiment a training was made for opening
  closed and its copy open, and nothing cut at the window's least size.
  `tests/test_input_copies.py` (64 tests): the copy a record keeps of each file it was made from, as it
  was read, whatever became of the file since; a copy that cannot be written, or was changed, said and
  never a run lost for it; and a prior or a posterior refused, as it is loaded and as a run is handed
  it, once its model's equations have changed or other units are in use, with what differs, how to have
  the model again, and the same said on the row of a kept training before its Resume, which is held to the
  units step 1 holds as the trainer holds it.
  `tests/test_empty_start.py` (42 tests): PRISM with no model: Home's two ways to one and the way from there
  to a first result, a folder it cannot read a model in said, the first model in and the last one out, what
  every step, Records and Help say, the way from nothing to the start of a training by keys, and nothing cut
  at both sizes; a model deleted or changed, or its units alone, while a prior or a posterior made with it
  is in use, said on every step before a press; limits typed for one model not standing for another; a
  model's file another program holds read once it is let go; and what was typed and not saved asked about
  as PRISM closes.
  `tests/test_any_model.py` (45 tests, 1 of them on the card): any typed model at the frames its own
  experiment records: the frame interval reaching the configuration, the prior's screen and every
  record, a prior screened at another interval said so, a temperature under whatever name the model
  gives it, a step coarse for the model said, and drives of two units refused by every command that
  trains.
  `tests/test_any_model_window.py` (74 tests): the window's steps and the card test on such a
  model: step 5's drives by their names and in their units, a drive typed for another posterior asked
  about, the interval that follows the posterior in use, a recording outside the lengths the training
  read, what steps 1 to 4 say of the model, a timing made before its experiment changed, and step 6's
  directions.
  `tests/test_four_models.py` (5 tests, all on the card): four small models taken through the window's
  own steps, 1 to 6 ([The representation's card tests](#the-representations-card-tests)), and a time
  scale drawn again; the models are in `tests/_four_models.py`. The list of your own models, its
  import and its delete are in
  `tests/test_shell.py`. `tests/test_registry.py`: the registry holds the models of your own alone,
  none until they are loaded from their files. `tests/test_model_store.py`: the names a model may be
  saved under, a name of a model an earlier PRISM shipped among them.
  `tests/test_drives.py`: a drive at an entry point (`core.drives`) and the conversion of physical
  units into a cell's (`core.Helpers.units`); it writes no file, and registers the two models it
  simulates in memory and takes them out again.
  `tests/test_typed_hair_bundle.py`: the file of the typed 3D hair-bundle model loads and
  registers with every part it declares, its parameters named as its master box names them; it
  writes no file, registers the models of your own from their files as the window does, and takes
  out at its end those it registered.
  `tests/test_stepping.py`: the plain stepping of a typed model (`core.Models.stepping`, the fused
  simulator's reference), on the processor: in single precision its whole path is finite and moves,
  and one step is the path's first, bit for bit, on both steps, for the typed 3D model and the
  printer's synthetic model; in double precision a path from each cell of the typed 3D model
  is finite and moves; and the corrected step asked of a model whose noise names its own variable is
  refused. It writes no file, and registers the models of your own from their files and takes out at
  its end those it registered.
  `tests/test_experiments.py`: the experiment file (`core.experiments`): the strict reader and every
  problem it names by its place, the reader's rules across the file's parts and against its family,
  the writer, which reads its own text back, the default experiment and the hair bundle's
  nine, the four of two variables among them; the variables a stage records (every channel
  unless a subset is named, in the channels' order) and the subsets a family can draw, each holding
  every channel kept at 1; the bench experiment written from a table in canonical form, its conditions named for
  their tones, the training's channel, frame interval and family held, the same text reused and
  another of its name refused, its folder inside the model's folder of experiments, and a row at
  another frame interval, of too few frames or of frames not whole, or a tone on a family of no one
  entry point refused naming its place; it imports no torch at its top, and writes only into a
  folder of the test's own.
  `tests/test_design_draws.py` (21 tests): the designs a training draws from an experiment's family
  (`core.SBI.design_draws`): every draw within the family's caps; at fixed seeds, the counts against
  the exact law of uniform counts cut by the cap on the recordings in all, the kinds against their
  weights, the settings in their boxes (log-uniform on a log box) and the lengths uniform on their
  grid; the same generator giving the same designs; a family with no spontaneous recording and one
  with no condition; each design's kept variables, drawn after the lengths and each at its chance, a
  family whose every variable is kept at 1 drawing bit for bit the designs it drew before the mask,
  and the mask following its rows wherever rows are cut, joined or repeated; an experiment's own
  design, every variable kept unless a subset is named; a slot's components as a drive's; the
  tones; the tags and their indifference to the order of components; the grid of lengths; and every
  refusal.
  It writes no file and runs nothing on the card.
  `tests/test_memory_planner.py` (21 tests): the memory planner (`core.SBI.memory`), by which every
  simulation call plans its memory: a process that imports it holds none of the earlier design's
  hand-made summaries (`core.SBI.summaries`); an out-of-memory error
  recognised in each of its forms, a cause cycle among them; the learned cap learning from a failure
  and recovering after clean units of work; the memory limit bounding the plan, the environment's
  variable over the constant, and a value that is no finite number, or no number, passed over with a
  warning; the short form of an error; and the release of the card's memory, its plans before its
  cache and nothing on the processor, which never raises. It writes no file and runs nothing on the
  card.
  `tests/test_recordings.py` (4 tests, 1 of them on the card): the recordings path's helpers
  (`core.SBI.recordings`): the card's one preparation building the kernel on the corrected step
  unless a noise names its own variable, each channel's scale and offset from the box; and the
  check of the files that reach an experiment's drives (the recordings path, the keys, the set
  simulation call, the design draws, the set trainer, its records, the inference from sets of
  recordings, the identifiability report's local map and trained report, the fused simulator and the
  command line's
  `sets` and `identifiability` families, and no other), and the
  check that no module of the path that trains on simulated recordings, the memory planner among
  them, reads another module's private name. It writes
  nothing but the two small test models' files, into a folder of its own, and it registers the
  models of your own from their files, the two small ones beside them, and takes out at its end
  those it registered.
- **The fused simulator's suites.** `tests/test_kernel_printer.py` (23 tests, 15 of them on the
  card): the C printer's rules node by node, on the processor, and a library the binding cannot
  load raised as the binding's own error, with no card; and on the card the printed text
  compiled by NVRTC, against the plain stepping's arithmetic (`core.Models.stepping`), at random
  points of the typed 3D model's box and of a synthetic model that uses every function and
  every power of the grammar, the scan of a model's PTX for double precision, a compile error's log, and each kind
  of argument reaching a kernel, from a thread that has run nothing on the card as from any other.
  `tests/test_fused_kernel.py` (37 tests, all on the card): the kernel's step against the plain
  stepping on shared normals, to the bit compiled without the contraction into fused multiply-adds
  and within 1e-4 with it, its random numbers (Random123's published answers, two calls, a
  restored generator, a seed, a split batch and a row alone at its place), its memory budget, each
  drive kind against its exact form, an offset alone, the drive at the frames, the guard, a
  recording that blows up, the measurement noise's own stream and shape, the double-precision scan
  of the typed 3D model's whole kernel and of each kernel as it is built, its refusal counting the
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
  The three share `tests/_kernels.py`, beside `tests/_fixtures.py`: the typed 3D model
  registered from its file and taken out again (`typed_models`), with the two small test models
  of `tests/_fixtures.py` written under a temporary folder and registered beside it
  (`kernel_models`), the synthetic model, the
  points the printed expressions are checked at and the reference they are checked against, the
  typed 3D model's parameters, starts, record clock and recording conditions, the card's short
  integration on which a kernel's step is checked, the drives checked against their exact forms on
  either target, with those forms, and Random123's published answers. `tests/test_recordings.py`,
  above, builds the card's kernel through the card's one preparation.
- **The hybrid representation's suites** ([The hybrid representation](architecture.md#the-hybrid-representation)).
  `tests/test_statistic_sets.py` (50 tests, 9 of them on the card): the generic set's first 47
  numbers against independent float64 computations of their definitions in numpy and scipy, and
  against known answers; its properties (an offset or a scale, a stationary recording's start, a
  batch against its rows one at a time, float32 against float64) and its edges (a constant
  recording, a non-finite one, no peak); version 3 opening with version 2's numbers, bit for bit;
  today's features as today's code computes them, handed over unchanged, and their numbers on a
  fixed batch pinned bit for bit, a digest for each group and one for the flags; what a set is given
  and its refusals;
  choosing (a subset bringing its flags, the groups, the order chosen, the refusals naming the
  nearest names); and the columns of several variables (for one variable the chosen sets' own names,
  flags, numbers and parts; for two each variable's numbers, named with it, then a presence flag a
  variable; each variable's numbers its sets' on its own recordings, bit for bit, on the card through
  the generic set's graphs replaying one shape's for both; a number no flag of its set marks marked by
  its variable's presence, a hidden variable's numbers, flags and presence 0; and the refusals).
  `tests/test_between_set.py` (20 tests, 5 of them on the card): the between set's spectra against
  `scipy.signal.welch` and `scipy.signal.csd` summed over each band's bins, its coherence in a band of
  one bin against `scipy.signal.coherence`, and its cross-correlation against `numpy.correlate`, all
  in float64; known answers (two independent noises within the coherence's bias at the segments used,
  a noise and its linear filter, a delayed copy); its properties (an offset or a scale of either
  recording, a batch against its rows one at a time, its halves and its frame-major copy, float32
  against float64, each on the processor and on the card) and its edges (a constant recording, a
  frame that is not finite, the shortest recording of the development family's grid and one shorter
  than a segment, a pair with a variable hidden reading 0 and its flag 0); the set in the registry;
  the columns of several variables placing each pair's numbers after the variables' own, in the
  experiment's order; the refusals of a set of pairs where no pair is read; and its peak on the card
  within what the set simulation call counts a sub-batch's reduction of two variables at.
  `tests/test_driven_numbers.py` (22 tests, 5 of them on the card): the generic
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
  `tests/test_training_rows.py` (3 tests): the keys of a training's passes and the generator a
  fixed set draws from, the seeds a fixed set takes among them; it runs nothing on the card.
  `tests/test_hybrid.py` (9 tests): the flat input and the in-distribution check, on synthetic
  rows, and what the check reads of a recording imported without the simulation; it runs nothing on
  the card. `tests/test_set_simulation.py` (52
  tests, 41 of them on the card): the set simulation call for the typed 3D model on its master box,
  six rows of the development family's designs at 240 and 480 frames: a batch the same however
  memory cuts it, with measurement noise, reading the generic set and today's features; a part as
  long as the budget holds, and under the memory limit as long as the limit holds beside the
  batch's results, a launch's and a reduction's out-of-memory error each halving what
  failed, one recording that does not fit, and a length reduced in several sub-batches; each
  recording at its own length, with its row's parameters, in the order of its global place; an
  experiment of one channel's recordings on a variables axis of one, every field the bytes the call
  gave before the axis was there, and designs of other variables refused; an experiment of two
  variables, x then the open probability p, each at its own scale, offset and noise, x the call of x
  alone, bit for bit, and the bytes that call gave before several variables were simulated, p
  without noise the call of p alone; a variable a design hides simulated, then zeroed with its
  numbers, flags and presence, the recording otherwise as with it kept, and a frame of it that is not
  a number marking the recording not finite only where it is kept; a call of two variables the
  same however memory cuts it; the memory counted for one variable the integers it was, growing
  with a second; and a batch of some variables widened into more, the lacking one hidden, and
  into columns that read pairs, each pair it holds kept and every other pair 0; the
  drive returned against its condition's carriers, every kind of component among them, an
  exponential at its own sign whatever its value; every layout the experiment's own designs take
  launched when the call is prepared; a spontaneous recording's drive and driven numbers 0; a tone
  read at its frequency in the cell's time unit; the keys; a recording that blows up beside
  neighbours it leaves as they were; one launch when the batch fits; an observed recording reduced
  as a simulated one, bit for bit, what `reduce_group` refuses, `normalised` writing nothing it is
  handed, and the reference amplitude where the family draws none; a time scale too short for its
  stride and results that do not fit, each before anything is drawn; a processor and an entry point
  the model does not declare refused; what the model, the box or the units cannot
  take refused before the card is touched, a constant the printer refuses, a card that cannot run its
  kernel refused under the model and an out-of-memory error preparing it raised as it is; a box's
  offsets refused for a driven batch, a recording past the guard, each recording's own start, a
  constant recording, and a batch one unit of work for the learned cap; and the step divisor: a divisor of 1
  the call given none, bit for bit, on a clock computed apart from the call, a divisor of 2 doubling each stride and the settling's steps and halving
  each step, the kernel's printed source the same at both, and a divisor that is not a whole number
  from 1 refused. `tests/test_set_encoder.py` (59 tests, 10 of them on the card): the set encoder
  ([The set encoder](science.md#the-set-encoder)) on synthetic batches laid out as the set
  simulation call lays one out, of the development family's designs at 600 and 1,000 frames: its
  branches and its clipping of their widths, kernels, strides and percentiles, each branch reading a
  recording's trace or the log of one plus its spectrogram's magnitudes, bit for bit; a variables
  axis of one read as a trace was, bit for bit, and a group of another count of variables refused;
  the order of a row's recordings, an empty slot, bit for bit, and the same batch giving the same
  bits, each on the processor and on the card; a recording that is not finite out of the pool and
  out of its count, a row with none finite unreadable, and rows of one recording and of thirty-two;
  the pool and the element's parts, the tag and the length among them; a group's tracks made once;
  the representation's width; a number whose flag is 0 exactly 0 after scaling, and a variable a
  recording hides entering the element as exactly 0, its numbers, the pair's and its presence flag;
  the scaling of a flagged number, each number's flag from its set, and a number two flags mark
  refused; the drive reaching the representation; the range the training read empty at first,
  widened by each batch's finite recordings, raw, a number whose flag is 0 left out, left as it is
  by every reading, and carried by the encoder's state; the lengths of a run read in one launch read
  from each convolution's own geometry, and a branch that reading cannot read (a layer other than a
  GELU, a convolution not padded with zeros, a spectrogram convolution that does not keep its
  length) refused when the encoder is built; the most a recording is padded, in whole frames; a box
  of lengths or a group too short for the spectrogram, tags of another shape than the batch's, a
  group whose length is not its traces' or its drive's, a batch without its designs, and what else
  the encoder cannot read, refused; each part of the input replaced by a value where it is read, in
  the padded reading too, changing only what reads it, none replaced reading as before, bit for bit,
  a part that cannot be replaced refused, each part's sums over the recordings that read it, and a
  set chosen twice two parts, the second named by its turn, each replaced changing only its own
  numbers; and, on the card, a batch read as on the processor and steps of training.
  `tests/test_set_training.py` (108 tests, 14 of them on the card): the set trainer, its kept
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
  range of every pass; the trainer's rules on a stand-in training that simulates nothing (a pass
  better than the best by more than the least change kept as the best, both counts of passes
  without an improvement started again, one within it no improvement; the rate halved after the
  recipe's passes, the halving counted once a pass runs at it; the stop for patience first, never
  halving on that pass, then past the wall-clock cap, warned, then at the most passes; the best
  state put back at the end with the range every pass read, the last state kept, warned, when no
  validation loss was finite; a kept pass putting back the counts, the best and the rate); the element spread's thresholds fitted on the validation set; a timing's
  estimate running to the first pass that ends past its cap, one at least, the most passes when they
  come first and the cap on a tie, and a timed loss that is not finite recorded as none and warned
  about; and a set posterior of another format refused by its format; a refusal of a narrowing
  round's region copied and unpickled whole, its reason and its advice kept; a malformed device
  name refused under the device by every set stage before anything is built; each
  of the trainer's settings (the rows of a pass and of the validation, the frames of a batch and of a
  call, the passes, the wall-clock budget, a number or a set unknown, nothing left to read) refused
  under its own key before anything runs; a family too short for its readers refused, a family
  whose longest recording next to none of the box's time scales lets run inside the fine-step guard
  refused, and the share of the prior the redraw past that guard cuts said once when the training
  is prepared; a room that cannot hold a training batch of the family's longest row refused when the
  frames are measured, a pass's calls and their batches, each call simulated once under keys of its
  own and cut into its batches, the card's cached memory let go before each call with every call
  before it let go; a kept set training listed and found by its id, its lines naming no simulation
  set, and a set record's configuration naming no key of the earlier design's; the posterior's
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
  `tests/test_set_inference.py` (84 tests, 3 of them on the card): the inference from sets of
  recordings, which the command line's [sets infer](command-line.md#sets-infer) runs: bench recordings read with a set posterior of the typed 3D model's development family cut to
  recordings of 1 to 2 s, its networks fresh: on the processor, a tone read in cycles per unit of the
  cell's time; a recording's drive its condition's at its own frame times, a spontaneous one's 0;
  an observation's recordings reduced as a group of their own, one group a length, each at its own
  frame interval, a recording's numbers the ones it reduces to alone; a length between the grid's
  read; the observation's record holding each recording's file, hash, condition, variables, frame
  interval and length, and the inference's its samples and each recording's in-distribution
  reading; a recording past the scaling's range warned about by its excursion and the inference
  run, one far from the training's elements warned about by its distance, a number past the range
  the training read by any amount, down to the least a float32 can lie past it, named with its value
  and the range (a number whose flag is down never read; a warning naming five at most and counting
  the rest; a number whose range the training never read named so), a recording flagged by each
  part alone warned about with both records written and the range left as it was, a recording that
  is not finite read as nothing and the next keeping its own reading, and a posterior with no
  element spread checking the range alone and saying so; recordings of one variable read, digest,
  batch, tags and representation, bit for bit as before an observation could hold several, against a
  literal; a posterior of two variables, x and the open probability p, reading an observation of x
  alone with p hidden (its trace, offset, log scale and numbers 0, its presence flag down) and x's
  numbers those a posterior of x alone reads; a `.npy` of frames by variables and a `.csv`'s last
  columns read in the experiment's order whatever the order the variables are named in; a file of
  another count of columns than the variables (a 1-D `.npy` or a one-column `.csv` for two, a `.npy`
  of three columns) refused under the recording's columns naming the recording and both counts; a
  subset that leaves out the variable kept in every design refused, naming it, and a variable the
  posterior was not trained on, one named twice, none and the names given as one text refused under
  the variables; the observation's record holding its channels and variables, read back with them,
  and one written before an observation held several variables read as recording its one channel;
  the frames of one file counted, for as many variables as it is read for, by the reading an
  inference makes, what it refuses refused alike under the same key, and one reading giving the
  frames and, for a `.csv`, its count of columns, a `.npy` giving none; the run's line and the
  observation's record saying of each `.csv` how many columns it held, of which the last were read, and
  a record made before that reading the same; an empty `.csv` refused as empty, and one whose first
  line is no numbers refused saying that a header line begins with `#`;
  the in-distribution warning naming the variable a number, offset or log scale past its range is of;
  each check of a recording (a missing file, a file of two columns, of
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
  and an observation of sets read back
  with its recordings, their conditions, frame intervals, lengths and files, one whose file of
  recordings was changed refused by its digest, one of another model refused, one of another mode
  refused as one an earlier PRISM made, and one whose
  file of recordings is garbage, cut short or of another shape, or whose record lacks a part or holds
  one of another shape, refused, each under the observation; and a narrowed set posterior reading recordings other than the observation its
  region was drawn around only with the consent to, the reading warned about and the consent
  recorded, and never recordings of another design, whatever is given, naming the recording, before
  anything is written; the observation written under the name given for it, and a taken name refused
  under it before any recording is read; a cell simulated at a design refused, before anything is
  simulated or written, for a cell file that is not there, a value off the box or one missing, a
  design outside the family, a device that is not the card, a seed out of range and a number of
  samples below 1, each under its own key, and for a time scale that would take the design's longest
  recording past the fine-step guard, under the cell, naming it; and the writer of an observation
  refusing recordings whose columns are not its variables, before anything is written. On the card, a
  posterior a tiny training wrote read back there and drawn from for two recordings, every sample
  inside the box; a cell simulated at a design and read as files are; and a cell simulated at a
  design for a posterior of two variables, recorded and read for the position alone and for both.
  `tests/test_set_calibration.py` (47 tests, 2 of them on the card): the calibration of a set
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
  drawn again counted at both steps, the reading at half the step and its control read as pinned on
  a small batch; each batch read let go before the next is copied, each batch of draws before the
  next is drawn, and at half the step the recordings of half the step before those at the step are
  simulated; the guard a truth is held to the trainer's fine-step guard at the trainer's clock,
  holding nothing else and finding past it the rows the trainer's draws find; without it, a
  calibration as it always was, each parameter's ranks in the bins and its floor to the bit, read
  from a call made before the half step was built; and
  each of the set trainer's three refusals of a narrowing round's region reaching a calibration, at
  either step, under the posterior, its reason kept apart from the advice to raise the level, which
  is left out whatever its words; and a narrowed average, two trainings of one round averaged,
  drawing its truths inside the round's region at its design, at the step and at half of it; and a
  truth given rather than drawn simulated from the check's generator, torch's left as they were, its
  row the trainer's, and held to the trainer's own fine-step guard at every time scale; and a batch
  of two variables put back in each kept channel's units, a column a variable for a recording that
  keeps both and one trace for one that keeps x alone; a calibration of one variable, named or not,
  the same bits as a call made before several variables were read, its floor and its keys too; and a
  calibration of a posterior of two variables at a subset, through the design its family reads:
  every recording keeping the subset and the hidden variable simulated and put to 0, its trace, its
  offset, its log scale and its numbers, the subset recorded in its channels' order, and a subset the
  training never drew, a variable it was not trained on and a name alone each refused under the
  variables before anything is simulated; and a hook handed to the ranking shown every batch of
  draws, with the first observation of the batch and its finite mask, its draws summing to the
  observations times the draws, the ranks, spreads and finite counts the same bits as without it,
  some draws not finite. On the
  card, a tiny
  training's posterior calibrated at a design of a spontaneous recording and a tone, its observations
  simulated twice from one seed to the same bits, and calibrated there at half the step.
  `tests/test_set_predictive.py` (27 tests, 1 of them on the card): the readable predictive check of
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
  and counted; three tests a recording, and three a recording and variable it keeps, the draws at
  least a hundred a test, fewer refused under the draws before anything is simulated, and the other
  settings each under its own key; the readable
  statistics of a recording the same alone and in a batch, bit for bit, at 1,500 and 10,000 frames,
  in the recording's units, and the same read from a reduced recording as from the recording; each
  variable a batch of two keeps read for its readable statistics, bit for bit, from its traces as a
  block of their own with no warning, and given its own mean and deviation, a batch whose rows keep
  other variables than each other refused; a check of
  a posterior of two variables judging each recording on each variable it keeps, at a design, and at
  an observation of a subset reading its own variables, the variables beside an observation refused
  under them; the
  record at a design, its p-values, its verdict, its figures and its parents, and at a recorded
  observation, which is a parent, one recorded on another channel's scale refused under the
  observation; what the observations drew again named for what was drawn; a narrowed posterior
  reading a recorded observation as an inference does, another digest only with the consent to,
  warned about and the consent recorded, and another design never, each refusal before anything is
  drawn; and its streams its own. On the card, a tiny training's posterior checked at a design
  of a spontaneous recording and a tone, 2 observations of 600 draws, the references on.
  `tests/test_set_checks.py` (16 tests, 2 of them on the card): the step check and the use of each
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
  replaced changing only its own numbers where they are read; a step check of a posterior of two
  variables at a subset, its observations keeping it, its settings recording it, and a subset the
  training never drew refused before anything is written; and an input use of a posterior of two
  variables naming each variable's whole a part beside its own parts, each with a finite rise, its
  rows keeping the variables its family draws, and, once narrowed around an observation of one of them,
  naming no part of the other, which every row hides. On the card, a tiny
  step check of 8 observations at a design of a spontaneous recording and a tone, and an input use
  of 64 rows of each draw; and an input use of an average of it and a second training, 64 rows of each
  draw read by each member.
  `tests/test_check_sets.py` (37 tests): the three sets a posterior is checked on (`core.SBI.check_sets`):
  made from the hair bundle's experiments, they are the files kept beside it, recording for recording;
  made from any ranges, they lie inside them, the nearest where the ranges hold no such set; a file read
  in a set's place only when it holds that very set; a set equal to an earlier one checked once; a drive
  none of the three is driven on said; where
  0.69 is judged and where a posterior must only have learned something, its time scale read against the
  part of its range its recordings leave it; and what the records keep and the pages say of all this.
  `tests/test_set_pass_rule.py` (19 tests, 3 of them on the card): the pass rule of a set posterior,
  which the command line's [sets pass-rule](command-line.md#sets-pass-rule) runs
  ([The pass rule](science.md#the-pass-rule)), for a set posterior of the typed 3D model's
  development family, its networks fresh: on the processor, the calibration and the predictive check
  standing in, each writing its record as the check writes its own: a design passing only when both
  its checks do, the four combinations read, with its least coverage at 0.95 and its line; the floor
  judged at the spontaneous pair on a box of tier-1's twelve alone, a reading at its bar holding and
  one past it not, and reported, not judged, at another design or on another box; the rule stated
  only when every design ran, in their order; a rule read at any smaller size not full size; a
  narrowed posterior judged at its round's design alone, built from its region, and, one of two
  variables, with its round's variables alone, any design named for it refused; each check's record
  written unnamed from one seed, and the rule's naming them as
  parents under keys the store will not delete them under; each check's record named by a line as it
  is written, so that a rule out of the card's memory at a later design leaves those written named;
  and every refusal before any check runs; a design of any name but the rule's three read from the file
  named for it when its channels are the posterior's, whatever else is named after it, else from the
  one twin named after it whose channels are, a twin that cannot be read skipped with a warning, none or
  two twins refused naming the files read and each twin that cannot be read, with what is wrong in it; a
  posterior of two variables read at each design with every subset its training drew, the whole set
  first, its checks' records named under keys the store will not delete them under and its lineage
  read; and the rule passing only when every design passes with every subset, a design read as the
  subset that fails it, the floor judged at the spontaneous pair with each.
  On the card, a tiny pass rule of the posterior at the spontaneous pair, 8 observations of 50 draws
  and 2 predictive observations; a tiny pass rule of a tiny round's narrowed posterior at its
  round's design, at the same sizes; and a tiny pass rule of a posterior of two variables at the
  spontaneous pair's twin with each subset, at the same sizes.
  `tests/test_set_rounds.py` (54 tests, 8 of them on the card): the narrowing round of a set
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
  posterior, a flag each of their modes takes. For a parent of the position x and the open probability
  p, around an observation of x alone and around one of both: the region's record naming the variables
  the observation records, one of a parent of one variable naming none, its digest what it always was;
  every row keeping exactly those variables; the narrowed posterior reading recordings of them alone,
  any others refused, naming both, wherever another design is; its checks keeping them when none are
  named; and a kept round going on at them. On the card, a tiny training, a simulated observation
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
  read back with the consent; a round of an average of two tiny trainings stopped between its two
  trainings and continued after the first, on real records, to its narrowed average; and a round of
  an average of two tiny trainings stopped right after its second training's first pass is saved,
  resumed from the kept training in its kept region, drawing none, to its narrowed average; and a tiny
  training of x and p narrowed around an observation of x alone and around one of both, each read by
  every check, and an average of two such narrowed around the one of x alone, stopped and resumed.
  `tests/test_set_average.py` (75 tests, 3 of them on the card): the averaged set posterior, which the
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
  averaged only with `--accept-truncated`; the fewest and the most trainings an average holds one
  number each, read by the engine, the window, a run plan and the store's keys, and said in words by
  the command line's help; and a posterior of one training read, drawn from and its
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
  its count given or left as it is, refused with another count, seed or name, when a training finished before it is gone or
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
  `tests/test_set_card.py` (2 tests, on the card): the card test of the whole route, which the command
  line's [sets smoke](command-line.md#sets-smoke) runs, for the development experiment of one variable
  and for that of two, end to end in a store of the test's own, the
  model's own tiny prior installed there and named by `--prior`: every stage framed and finished, each
  record a `[prism]` line names held by the store and none other but the prior, no kept training and
  no simulation set, the recordings each inference read giving its observation's digest, and the
  inference from the narrowed posterior recording its consent.
  `tests/test_set_fit_drill.py` (1 test, on the card): a training on sets of recordings ended like a
  power cut by the drill, `tests/_set_fit_drill.py`, and resumed by the command line's
  [sets train](command-line.md#sets-train)
  ([The card tests in the fast gate](#the-card-tests-in-the-fast-gate)), for the typed 3D model over
  its own tier-1 box, the model's own tiny prior installed in a store of the test's own: the drill
  ending its process, exit 9, right after the second of three passes is saved, its last line that
  save's; the training kept at pass 2, stopped unexpectedly, resumable, and no posterior; the same
  resume with another seed refused, exit 1, naming the seed with the value kept and the one given,
  the kept training left as it was; and the resume, in another process, saying it resumes after
  pass 2, training the third pass alone and writing the posterior, whose record holds the seed kept,
  the kept training it was resumed from and its two processes, the kept training gone.
  `tests/test_set_prior.py` (15 tests, 2 of them on the card): the prior of a model of one's own
  screened on its own kernel, for the typed 3D model over its own bounds files: the screen's horizon
  every interval of its grid, at the first segment's single-precision step, whatever the number of
  segments; its spontaneous cell kept and the
  same cell with the motor's time constant at the box's low end dropped, as their plain stepping in
  double precision from the same start stays finite and diverges, on the processor and on the card;
  a fixed set of candidates kept and dropped alike over the master box and over a copy with its
  non-dimensional lines reversed in a model folder of its own, each candidate in each file's order,
  and the copy's prior naming its parameters in the copy's order and read back over it; a tiny prior's
  record read back whole by the set training's loader, its manifest marking the kernel's screen, the
  simulator, the sets kept and every knob with the seed, its figure written; the configuration handed
  in left as it was; one seed one prior; a bounds file of another model's folder refused under the
  bounds and a model with no parameter to infer, the small test model, under the model, a screen of
  no fine step and one past the kernel's fine-step
  guard under its length, each before anything is screened; and the module of the prior of a model of
  one's own naming no simulator. On the card, a tiny prior built there read back by the loader.
  `tests/test_helper_processes.py` (3 tests): the helper processes a library starts to share out its
  work (`core/helper_processes.py`): from a real start with no console, as the window's, the work
  failing outside the context and coming back inside it; a stream a helper has left as it is, one it
  has not writing to nowhere; and a prior's clusters found inside that context.
  `tests/test_identifiability.py` (25 tests): the identifiability report's arithmetic
  (`core.SBI.identifiability`), in double precision with no simulation: the typed 3D model's tier-1
  box read in the log of each parameter whose low end is above 0 and as it is for `s` and
  `delta_E`, which reach 0, the cell's values coming back from the coordinates, a parameter read
  in its log refused at or below 0 and a value that is not finite refused; the covariance of
  replicates that outnumber the numbers by three their sample covariance, unshrunk, and of fewer
  replicates shrunk towards its diagonal by Schäfer and Strimmer's analytic weight, against the
  test's own float64 reference of the weight, positive definite; the whitening dropping a number
  that does not vary and whitening the rest to the identity times its factor, (R − W − 2)/(R − 1),
  with its relative error, sqrt(2/(R − W − 4)), recorded where the covariance is taken as it is (no
  bound at four replicates over the numbers or fewer, none where it is shrunk), and a whitening of
  each half of the replicates where each half outnumbers the numbers by five or more, none
  otherwise or where shrunk; a number that repeats another or sums two others left out and counted
  apart from those dropped at every one of 50 seeds, whatever the rounding, the three kept whitened
  as they are alone, and a reader with such a number reading what it reads without it;
  the whitened squared length of a fixed vector unbiased, over seeded Gaussian replicates of a known
  covariance, for the squared length its true precision gives; central differences of a reader linear in the
  parameters under common numbers giving its whitened Jacobian and Fisher matrix exactly, all of it
  the mean's, with no noise, and with independent replicates the noise and the mean's corrected
  Fisher matrix against the test's own reference; with the halves, each diagonal entry the mean
  over pairs of distinct replicates of one kernel, the mean's and the scatter's, the scatter's noise
  taken off what every pair adds, and its standard error Hoeffding's unbiased variance of that mean
  beside the scatter's whitening error, the inverse Wishart's, against the test's own loops over
  pairs, triples and quadruples and its own arithmetic; with no halves, under a whitening taken as
  it is, one shrunk and one made by hand, the scatter not read, the reason given word for word, and
  each entry the mean's part alone with its error, against the same loops, and over 400 seeded
  points each of 8 numbers over 16 replicates and of 32 over 48 that error finite and covering the
  mean's part at two errors at least 90 times in 100; over 200 seeded points,
  a scale of the noise reading 2W, its log variance W/2, a parameter of the mean its own and one of
  both their sum, off the diagonal too, each within four standard errors; and, over 300 seeded
  points of 16 numbers and 256 replicates, each entry's mean within four standard errors of its
  truth and its error covering it at two errors at least 90 times in 100, its mean within a quarter
  of the entry's spread, for parameters learned through the mean, a scale of the noise, its spread
  along one direction, both, weakly both, and one that only turns the noise; a cloud fitted with an
  intercept for each replicate recovering a linear
  reader's Jacobian with no residual, its Fisher matrix unbiased over 300 seeded clouds whether the
  residuals are independent or each replicate keeps a slope of its own, a parameter the reader does
  not see read at 0 and no pair read as tied, offsets that do not span every parameter refused, and
  its correction, the slopes' covariance clustered by replicate times R/(R − 1), against the test's
  own float64 loops to 1e-12; the weakest direction the smallest eigenvalue's, each component over
  its parameter's spread, the largest +1, for a Fisher matrix off the axes too, its eigenvector over
  the spreads; the angles between spans, 0 for one span and 90 degrees for orthogonal ones, and
  between two matrices' weakest one, two and three directions; a
  step and a count given as numpy's numbers taken, a truth value refused; and a posterior's
  covariance against its prior's read as the generalised eigenvectors, narrowest first: the axes for
  a diagonal pair, narrowed to 0.1, 0.5 and 1, and for a mixed pair two combinations whose spreads
  fall by their narrowings, covariances of other shapes or numbers that are not finite refused.
  `tests/test_local_map.py` (29 tests, 2 of them on the card): the local map's blocks
  (`core.SBI.local_map`) for the typed 3D model at its spontaneous cell on its tier-1 box, eight
  replicates at the two-variable bench experiment's design cut to its two spontaneous recordings of
  500 frames: on the processor, through the processor's copy of the kernel standing in for the set
  simulation call, one parameter set simulated twice under one common draw the same bits, each call's
  starts drawn from a generator made anew at the draw's word; a call of rows at two parameter sets
  refused before anything is simulated, and one of equal rows reaching the simulator with each
  parameter where it reads it; replicates differing, and a step of 1e-5 in any parameter's
  coordinate, which leaves every stride as it was, moving each replicate's statistics, but under
  1 % of how far one replicate lies from the next, the temperature, which only scales a drive,
  alone moving nothing; the statistics reader's layout, each slot's numbers, offsets and log scales
  in the design's order; the representation reader equal to the bit to the calibration's reading of
  a tiny posterior of two variables; and a row with a recording that is not finite read by neither
  reader. The points: the cells the box reads, counted once, and then the prior's draws; a cell too
  near its box's edge refused under the cell, naming the parameter, and a name that is no cell's
  refused; a cell file that does not parse left out and warned of; the margin from the box's edge
  the route's farthest step, a difference's or a cloud's three spreads; a draw too near the edge
  drawn again from the same stream and counted, and draws that every one take the design past the
  fine-step guard refused under their count after a hundred draws again; and the box drawn, 20,000
  rows, each parameter inside it, uniform, and log-uniform where it is put in a log box. The
  derivatives: a replicate a reader cannot read in any call left out of every call of its point, by
  either route, the point's own call under random numbers of its own, and each reading taken again
  over the first and the last half of the replicates, under the same whitening; a reader whose
  numbers keep none leaving the point unread, naming the reader, and one with a number that repeats
  another read as without it, that number counted; and, over 60 seeded points of a stand-in reader,
  a parameter that moves only the replicates' noise reading 2W from the scatter and nothing from the
  mean, and one that moves the mean its own and nothing from the scatter, each within four standard
  errors, since the whitening is made from the point's own call. On the processor's stand-in for the
  set simulation call, the map of a tiny posterior and the rough report of the bench experiment cut
  to two spontaneous recordings of 1 s, at its cell and a draw of the box, and with a prior's draw:
  each record a diagnostic of the sets of recordings, listed with its variant and its design,
  holding the box's parameters in order, each point's values, information with its error, noise
  taken off, Fisher matrix, the numbers left out, noise angles, strides and the call its whitening
  was made from, each reading the mean's part alone and saying why (eight replicates shrink every
  covariance), the limits word for word, the line for a reading with no halves among them, and the
  angles between the cell and the draw recomputed from their Fisher matrices; the rough report by a
  cloud, its calls, its residual, no error, the mean's part alone and the cloud's limit word for
  word; a parameter's error with no bound recorded as none and said as unbounded, beside a reading
  whose covariance was shrunk saying it is the mean's alone; with a reader told, 32 replicates, a
  point whose whitening has halves recording its
  scatter, the halves' freedoms and its two parts summing to the matrix, and one whose halves fall
  short recording the mean's part alone with finite errors and why, each the reading taken from the
  same numbers; a step that changes the stride named in the record; a point whose numbers repeat one
  another read with the count said, and points whose numbers keep none or whose replicates are all
  unusable recorded unread while the run goes on, and an average's member named; the map of an
  average one entry a member, each the member's own map, and their mean, the members' mean's parts
  and the first member's reason, the stage's lines naming the numbers read and left out, each
  information with its error, that it is the mean's alone and why, the noise taken off, the noise
  angle and the stride; and each refusal
  before anything is simulated, under its key. On the card, one parameter set simulated twice by the
  set simulation call itself under one common draw, the same bits; and a tiny map and rough report
  through the set simulation call, each reading finite, its two parts summing to it or the mean's
  part alone and why, the map's prior draw not read.
  `tests/test_set_report.py` (29 tests, 1 of them on the card): the trained identifiability report
  (`core.SBI.set_report`), for a set posterior of the typed 3D model's two-variable development
  family, x kept in every design and p in half, and one of x alone from the same prior, their
  networks fresh: on the processor, the simulation standing in, each observation's truths the
  calibration's own draws: a variable claimed needed for a parameter only where some pair of a design
  and a subset holding it reaches the threshold, at it or below, and no readable pair lacking it does,
  one lacking it at the threshold leaving no claim, and one that every readable pair holds listed as
  not judged; a pair lacking it whose narrowing of a parameter is None or not a number deciding
  nothing of that parameter, no claim made on it with no other, the parameter listed as not judged
  for the variable, and the variable listed as not judged when no pair lacking it reads any
  parameter; a claim naming the pairs lacking its variable that read nothing of its parameter, and
  each pair holding it saying whether its design was drawn rarely; a claim confirmed above the
  threshold at every design, not confirmed where it is reached at one, and unconfirmed with no
  confirming posterior or a design it could not read; the log ratio the mean of the finite
  differences with its standard error, those left out counted, and the line said of a subset saying
  how many were left out and that the mean then overstates the bound; the flow's draws that are not
  finite warned of at each subset read; the prior's density at a truth the latent prior's less the log of
  the share inside the fine-step guard, the set trainer's own share; the posterior's log density the
  flow's at the truth less the log of the posterior's spread, by hand for a normal flow read two rows
  at a time; and a report's log ratio, for that flow and a mean and spread other than 0 and 1, the
  hand's at each truth, the prior's read at the truth put back by the mean and spread, to 1e-9; the
  drawn share counting designs
  of the same variables and as many recordings, over 100,000 designs from the report's own
  generator, against a hand count, and drawn once a report; the posterior covariance in log
  coordinates the draws' own, mapped by hand, to 1e-9, handed on before the prior's covariance at
  the design; each parameter's spread under that covariance in the record, a design whose truths are
  spread otherwise holding its own, and in all else the fields a report held before its record held any,
  every number of them to the bit that of the same report read with no spread; every subset the training drew read, at the calibration's own name and seed, and
  one never drawn listed not readable with nothing simulated for it; each parameter's narrowing,
  coverage and verdict a calibration's of the same design and subset at the same seed, bit for bit;
  a confirming posterior of another prior, of an experiment whose one channel is recorded otherwise,
  with both variables or none taken out, a second for one variable, or one reading a design with
  other recordings, refused under the confirming posterior saying which rule refused it, and designs
  given as a text, as no name, with a name twice, not a name or a bench design's under the design,
  before anything is simulated or written; a threshold of 0, below 0, above 1, infinite, not a number
  or a truth value refused under the threshold, and a confirming posterior with no threshold, a
  threshold of 1 taken; the record a diagnostic of the sets of recordings, listed with its variant
  and its design, its parents the posterior, its prior and the confirming posterior under
  `confirming_p`, which then cannot be deleted, a claim made at a threshold set between two of a
  parameter's narrowings, each claim's status the confirmation of the confirming posterior's own
  calibration, said in a line of its own; the report's limits written into it, word for word;
  and a narrowed posterior, its round at two spontaneous recordings of 1.5 s in a region of two
  directions: the prior's density there the region's, minus infinity outside it, less the logs of the
  share of the prior the region keeps and of the share inside it within the guard, the set trainer's
  own two shares, to 1e-4; read at its round's design alone, named round, with its round's
  variables alone, both or x, the other subsets listed not readable, drawn share 1, recorded as the
  round's, its consent in the record, no claim made; and designs named for it refused under the design, a confirming posterior
  for it (it makes no claim to confirm) and a narrowed confirming posterior each under the
  confirming posterior, before anything is simulated. On the card, a tiny report of the two-variable posterior at the spontaneous pair, confirmed
  by the posterior of x alone, every number finite or none.
  None but `tests/test_set_training.py`, `tests/test_set_inference.py`,
  `tests/test_set_calibration.py`, `tests/test_set_predictive.py`, `tests/test_set_checks.py`,
  `tests/test_set_pass_rule.py`, `tests/test_set_rounds.py`, `tests/test_set_average.py`,
  `tests/test_set_card.py`, `tests/test_set_fit_drill.py`, `tests/test_set_prior.py`,
  `tests/test_local_map.py` and `tests/test_set_report.py` writes a file: each writes to the suites'
  temporary store, or
  `tests/test_set_checks.py`, `tests/test_set_pass_rule.py`, `tests/test_set_average.py`,
  `tests/test_set_card.py`, `tests/test_set_fit_drill.py`, `tests/test_set_prior.py`, `tests/test_local_map.py` and `tests/test_set_report.py` to stores of their own in temporary folders (the drill's process into the drill's suite's), and the inference's, the predictive check's, the round's and the average's suites their
  recordings into a folder of the test's own too, the round's suite its kept rounds into a store there,
  and the card test its recordings inside its store;
  `tests/test_set_simulation.py`, `tests/test_set_training.py`,
  `tests/test_set_inference.py`, `tests/test_set_calibration.py`, `tests/test_set_predictive.py`,
  `tests/test_set_checks.py`, `tests/test_set_pass_rule.py`, `tests/test_set_rounds.py`,
  `tests/test_set_average.py`, `tests/test_set_card.py`, `tests/test_set_fit_drill.py`, `tests/test_set_prior.py`, `tests/test_local_map.py` and `tests/test_set_report.py` register the models of your own from their files and take out at their end
  those they registered.
- **Counting.** `python -m pytest --collect-only -q` counts the tests. Count them; never trust a
  number written down.
- **One pytest process at a time.** Two would share the card and its memory, and each would slow the
  other.
- **Never edit a source file while a suite runs.** Several tests read source with
  `inspect.getsource`, which reads the file as it is now with the line numbers the function was loaded
  with, so an edit mid-run produces a failure that is not real.
- **One session fixture clears two settings of the environment**, `_environment_settings_cleared`,
  the first fixture set up: `PRISM_ARTIFACTS` and `PRISM_VRAM_CEILING_GIB` are cleared for the whole
  session and put back at its end, so that a run reads neither whatever the shell exports, as the gate
  of record runs. Exported, the memory limit's number takes precedence over the limit Settings keeps
  and greys its options, which the tests of that group expect only when they set it; and the records'
  root would move the folder `_sandbox_default_store` watches. A test or a fixture that needs either
  sets it with `monkeypatch`. The clearing is the session's and not each test's, because the tool's
  suite sets the records' root for its whole module, and a clearing at each test's start would take it
  away and let the tool write into the real `Artifacts/`.
- **The session guards**, autouse fixtures in `tests/conftest.py` that stand for the whole process:
  - `_sandbox_default_store`: a temporary records root for the whole session, and a check at teardown
    that the real `Artifacts/` gained nothing, read once the environment's settings are cleared;
  - `_settings_home`: a temporary settings file for the session, so no panel reads the real
    `PRISM.ini` and no test writes it; at teardown the real file must be unchanged and its folder must
    hold exactly what it held (`tests/_settings_folder.py`), so a PRISM opened while a suite runs
    fails the run with its `PRISM.lock`;
  - `_no_modal_dialogs`: a message box or the window's shared question records itself
    (`tests/_dialogs.py`) and returns at once with no answer, which the questions read as their safe
    answer, because offscreen a modal dialog nobody expected stalls the run instead of failing it; a test
    that wants an answer gives one with `tests/_dialogs.choose`;
  - `_no_file_choosers`: the three choosers the window calls, to save a file, to open one and to pick a
    folder, record the call and answer "cancelled" unless the test answered them (`answer_chooser`), for
    the same reason;
  - `_no_native_boxes`: the plain Windows message the entry module shows when PRISM cannot start
    (`core.gui.__main__._native_box`) keeps its words and shows nothing, on the real screen as much as
    off it, since it waits for a person's OK;
  - `_no_folders_opened`: the window opens a file or a folder through one call, `QDesktopServices.openUrl`;
    for the whole session it is `tests/_dialogs.opener`, which keeps what would have been opened and
    opens nothing, so an "Open" button pressed in a test shows no window on the screen;
  - `_nothing_recycled`: the one call that moves anything to the Recycle Bin
    (`core.gui.recycle_bin.move_to_recycle_bin`) is `tests/_dialogs.recycle_guard`, which keeps the path,
    moves nothing and raises, so that no test's delete reaches the Recycle Bin of whoever runs the
    suites; a test that deletes a model puts a stand-in there with `monkeypatch`;
  - `_no_plans_written`: the window's own folder of plans is a folder of the session's, empty at the
    end, so that no test lists or writes the plans a person saved in the models' folders (a test that
    writes a plan binds a folder of its own with `monkeypatch`);
  - `_inputs_are_a_copy`: every test fails before it starts unless the inputs this process reads
    (`core.config.RESOURCES_ROOT`) are the copy made for the run; the repository's own `Resources/` never
    passes;
  - `_real_inputs_left_alone`: the inputs you keep, everything under `Resources/`, stand at the end of
    the session as they stood at its start, told by the paths there, the files' sizes and the times they
    were last written: no file of yours is opened. A model, an input file, a plan or an experiment saved
    by hand while a suite runs fails it, and so does a `Resources/` that appears meanwhile; none at all is
    fine. A failure names the paths that changed;
  - `_no_inputs_written`: the copy the suites read, everything under its root, every model's folder
    whole, holds at the end of the session exactly what it held at its start, the same paths with the
    same bytes, so that a file a test wrote there, in a model's folder or beside `Models`, in a folder of
    the earlier layout such as `Bounds`, fails it; a failure names the root and the paths that changed,
    never what a file holds;
  - `_no_model_saved_among_the_inputs`: a model saved, deleted or imported in that copy, or in your own
    `Resources/`, is refused before anything is touched, though a test that took it out again would
    leave the folder as it was: every other test reads it. A test that saves or deletes one binds
    `config.MODELS_PATH` to a folder of its own first ([Writing tests](#writing-tests)), and one that
    did not fails at its end (`_every_model_saved_in_a_folder_of_the_tests_own`), whatever caught the
    refusal;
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
- **The per-test fixtures**, autouse for every test. Five set a test up or put something back:
  - `_isolated_settings`: a fresh settings file for each test, then the session's again;
  - `_clear_shown`: the record of dialogs holds this test's alone;
  - `_models_read_by_no_test_before`: a test begins as a process that has read no folder of models yet,
    so that a window with no model registered does not read in, at its next move, the models of the
    suites' inputs; and the models it registered go as it ends, so that no later suite passes on them;
  - `_layout_room_put_back`: the room the screen offers the window, which the look's two layout
    thresholds are held to, is put back to none after each test;
  - `_memory_limit_put_back`: the memory limit the window assigns on `core.config`, the one setting it
    assigns there, is put back as the test found it, and the keep-awake switch is put back on.

  The other eleven fail a test at its teardown:
  - `_every_file_chooser_is_answered`: a file chooser the test opened and did not answer;
  - `_every_native_box_is_read`: a plain Windows message the test did not read
    (`tests/_dialogs.native_boxes()`), a start that failed where none was expected;
  - `_every_opening_is_read`: a file or folder the window handed to the computer to open that the
    test did not read (`tests/_dialogs.opened()`);
  - `_every_recycling_is_stood_in_for`: a move to the Recycle Bin the test put no stand-in for, whether
    or not what the guard raised was caught;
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
  - `tests/test_recordings.py::test_only_the_recordings_path_reaches_the_drives_of_an_experiment`:
    under `core/`, the files that import `core.drives`, directly or through other files that do, are
    exactly `core/SBI/recordings.py`, the keys of a training's passes `core/SBI/training_rows.py`, the
    set simulation call `core/SBI/set_simulation.py`, the design draws `core/SBI/design_draws.py`,
    the set trainer `core/SBI/set_training.py`, its records `core/SBI/set_records.py`, the average
    `core/SBI/set_average.py`, the inference from sets of recordings `core/SBI/set_inference.py`, the
    calibration `core/SBI/set_calibration.py`, the predictive check `core/SBI/set_predictive.py`, the
    pass rule `core/SBI/set_pass_rule.py`, the step check and the input use `core/SBI/set_checks.py`,
    the narrowing round `core/SBI/set_rounds.py`, the prior built on a model's own kernel
    `core/SBI/set_prior.py`, the identifiability report's local map `core/SBI/local_map.py` and its
    trained report `core/SBI/set_report.py`, the fused simulator's two modules, four that ask in what
    unit a run reads a drive and simulate nothing with it (the model and the experiment as the pages they
    are typed on hold them, `core/Helpers/model_draft.py` and `core/Helpers/experiment_draft.py`, the
    import of a model's folder `core/Helpers/model_import.py`, and the list of the models a training
    trains `core/SBI/set_models.py`), and the command
    line's `sets` family `core/tool/sets.py`, its `identifiability` family
    `core/tool/identifiability.py` and its `prior` `core/tool/prior.py` with, through them, the
    tool's package `core/tool/__init__.py` and its entry `core/__main__.py` (a module taken from a
    package names that module alone, so the tool's other modules are not counted through the
    package); the set simulation call, the set trainer and the inference are the files that import
    `core.SBI.recordings`, and the set trainer, the calibration, the predictive check and the local map
    are the four files that import the keys, so of the front ends the command line's
    `sets` family and the window's steps run the fused simulator, and seventeen of the window's files
    enter the path of `core.drives`: seven only through the four that ask for a unit, none of them
    simulating with it (the page a model is typed on, the rows of its tables, the page an experiment is
    typed on, what the two pages share, the list of your own models, the steps' own page and what the
    window remembers); and ten each where a press runs, and two of the steps, the plans and
    the table of recordings where they read a file: the card test of sets of recordings through
    `core/tool/sets.py`; the Prior step through `core/SBI/set_prior.py` and `core/SBI/set_records.py`; the Inference step
    through `core/SBI/set_inference.py`, `core/SBI/set_predictive.py` and, for the designs it reads,
    `core/SBI/set_pass_rule.py`; its table of recordings through `core/SBI/set_inference.py`, which
    counts each file's frames; the Training step through `core/SBI/set_average.py` and
    `core/SBI/set_records.py`; the reading
    of what a reopened window offers through `core/SBI/set_average.py`, `core/SBI/set_records.py` and
    `core/SBI/set_inference.py`; step 1 through
    `core/SBI/local_map.py`; the Checks step through
    `core/SBI/set_pass_rule.py`, which also reads its designs, `core/SBI/set_checks.py`,
    `core/SBI/set_training.py`, `core/SBI/set_report.py`, `core/SBI/local_map.py` and
    `core/SBI/set_records.py`; the window's plans through `core/SBI/set_training.py`, for the words
    that refuse a set of pairs for an experiment of one variable; and the Narrowing round step
    through `core/SBI/set_rounds.py` and `core/SBI/set_inference.py`
    ([The fused simulator](architecture.md#the-fused-simulator));
  - `tests/test_recordings.py::test_no_module_reads_another_modules_private_name`: no module of the
    path that trains a posterior on recordings simulated on the card (the list in that file, which
    such a module joins as it lands, the memory planner and the fused simulator's reference among
    them) reads another module's private name, however it imports it; the scan is held to a file
    written for it, in which it finds a read of each kind it looks for and nothing else;
  - `tests/test_docs.py`: every relative link in this guide and the root `README.md` resolves, every
    page opens with its commit stamp, and the command-line page names every subcommand and flag, with
    each default as its `--help` states it.
- **The child canary**, a test that runs one walk of the window alone in a process of its own and
  requires that process to end as a test run ends:
  `tests/test_checks.py::test_the_checks_walk_run_alone_ends_its_process_cleanly`. A check's page
  made with no parent, standing while the program's style sheet was changed and let go after its window,
  once corrupted the process's memory as it ended (the exit code `0xC0000374`). The child sees the
  graphics card as the run that starts it does, and the fault showed only with the card visible: with
  the card hidden (`CUDA_VISIBLE_DEVICES=-1`) it passes whether or not the fault is there, so it
  watches for it only in a run with the card visible, as the recorded fast gate is. It is a canary of
  that crash and no more: it does not make the crash happen, and the rule that every page a step shows
  in its own place, a design's result page among them, is made inside the step's page is held by the
  test of how the pages are made.

## The card tests in the fast gate

The fast gate is the one gate, the card's tests among it. The suites run on the processor apart from
the gpu-marked tests, so a tensor built on the wrong device passes the rest and fails only on the
card; with a card present, the gpu-marked tests run on it inside every fast gate, at small sizes,
with no memory limit, since a pytest run clears `PRISM_VRAM_CEILING_GIB` for its session
([the markers](#test-gates-and-markers) count them by suite;
[What a green suite does not certify](#what-a-green-suite-does-not-certify) says what they leave
out). The kernel's card tests and the representation's card tests, below, are the fast gate's own
card tests run alone: a quick check after a change to their code, not a gate.

Among them is the drill of a training ended like a power cut, `tests/test_set_fit_drill.py`. It runs
`tests/_set_fit_drill.py`, which runs `python -m core` with the arguments it is given and, the moment
the training's chosen pass is saved whole (its state, its record and its line), ends the process at
once, with exit code 9 and nothing cleaned up: no stop is recorded, so the kept training reads as
stopped unexpectedly, and its lock is let go by the system as the process dies. A power cut also
loses what the system had not yet written to disk; every file a resume reads is flushed to disk
before it is renamed into place, so the drill stands for one. The test ends a training of the
development family (three passes of 64 rows) after its second pass, then resumes it with the command
line's [sets train](command-line.md#sets-train) `--resume-fit`: with another seed it is refused,
exit 1, the refusal naming the seed, and with none it is carried on, in another process, from its
kept pass to its last, its posterior written. A training stopped on purpose and resumed in one
process is pinned by the set trainer's, the averaged training's and the narrowing round's card tests
([The representation's card tests](#the-representations-card-tests)). To run the drill by hand,
with `PRISM_ARTIFACTS` naming a scratch store that holds the prior the training names and
`PRISM_RESOURCES` naming `tests/inputs`, which the drill reads when nothing is named and the resume must
be told: `python tests/_set_fit_drill.py --stop-after-pass 2 sets train <its flags>`, then
`python -m core sets train <the same flags> --resume-fit <id>`, the id the kept training's, which
`python -m core artifacts list fit` shows.

## The kernel's card tests

The fused simulator's one caller on the card, the set simulation call
([The fused simulator](architecture.md#the-fused-simulator)), is reached by a front end through the
stages of sets of recordings that simulate, the set trainer among them, which the command line's
[sets](command-line.md#sets) family and the window's steps run
([The representation's card tests](#the-representations-card-tests)); the prior's screen runs the
kernel too, with no drive. Its card tests are the 58 gpu-marked tests of the four suites written for
it and for the card's one preparation, which run inside every fast gate when a card is present.
After touching `core/Models/cuda_model.py`, `core/Solvers/nvrtc.py`, `core/Solvers/fused.py`,
`core/Solvers/cpu_kernel.py` or `core/SBI/recordings.py`, run them alone, a quick check of the
change rather than a gate, from the repository root:
`python -m pytest -m gpu tests/test_kernel_printer.py tests/test_fused_kernel.py tests/test_cpu_kernel.py tests/test_recordings.py -q`.
The set simulation call runs the card's kernel and the recordings path's helpers too, and the
statistic sets compile their own kernels through `core/Solvers/nvrtc.py`, so after touching
`core/Solvers/nvrtc.py`, `core/Solvers/fused.py` or `core/SBI/recordings.py` run
[the representation's card tests](#the-representations-card-tests) as well.

- `tests/test_kernel_printer.py`, 15: the printed text compiled by NVRTC against the plain
  stepping's arithmetic, the scan of the PTX for double precision, the compiler's log, and the
  arguments a kernel takes.
- `tests/test_fused_kernel.py`, all 37: the kernel itself, its PTX scanned as it is built among
  them, the refusal of a PTX that computes in double counting the lines it found, and the mixed-clock
  entry against a launch of each stride and length, each recording at its own parameters and its
  frames past its own left unwritten, and its guard.
- `tests/test_cpu_kernel.py`, 5: the processor's copy drawing the card's Philox words, and its frames
  against the card's on shared normals, on both steps, spontaneous and driven.
- `tests/test_recordings.py`, 1: the card's one preparation building the kernel on the corrected
  step unless a noise names its own variable, and on the entry asked for.

Run alone on 15 December 2026, the 58 card tests took 24 s (`tests/test_recordings.py` was then
cut to its helpers, its law test, which compared the processor's copy with the card's kernel in law,
and its engines' tests taken out with the call they ran); on 4 December, the 78 there were then took
34 s. Each of the four files, run whole on 30 November, took: `tests/test_kernel_printer.py` about
5 s; `tests/test_fused_kernel.py` about 5 s once the driver holds the kernels' machine code, and
about 10 s on its first run after a change to the kernel's text, while the driver compiles the new
PTX; and `tests/test_cpu_kernel.py` about a minute, most of it three cold compiles of Zig's C
library, about 15 s each: a process's first build, and the builds of the test of the accented path
and of the child process, each in a folder of its own.

## The representation's card tests

The seven modules of the hybrid representation, `core/SBI/statistic_sets.py`,
`core/SBI/generic_set.py`, `core/SBI/between_set.py`, `core/SBI/statistics_graphs.py`,
`core/SBI/training_rows.py`,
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
and the command line's card test of them, [sets smoke](command-line.md#sets-smoke)
(`core/tool/sets.py`), runs them end to end. The identifiability report's local map,
`core/SBI/local_map.py`, runs the set simulation call too and reads a set posterior as the
calibration does; the trained identifiability report, `core/SBI/set_report.py`, reads a set
posterior through the calibration; and the command line's `identifiability` family
(`core/tool/identifiability.py`) runs the trained report, the local map and the rough report. Their
card tests are the 130 gpu-marked tests of their twenty-one suites, the card test's own, the drill's,
the local map's, the trained report's and those of models that are not the hair bundle among them,
which run inside every fast gate when a card is present. After touching one of the twenty-two, or
`core/tool/sets.py`, `core/tool/identifiability.py`, `core/Solvers/nvrtc.py`,
`core/Solvers/fused.py` or `core/SBI/recordings.py`, which they run on the card, run them alone, a
quick check of the change rather than a gate, from the repository root:
`python -m pytest -m gpu tests/test_statistic_sets.py tests/test_driven_numbers.py tests/test_statistics_graphs.py tests/test_set_simulation.py tests/test_set_encoder.py tests/test_set_training.py tests/test_set_inference.py tests/test_set_calibration.py tests/test_set_predictive.py tests/test_set_checks.py tests/test_set_pass_rule.py tests/test_set_rounds.py tests/test_set_average.py tests/test_set_card.py tests/test_set_fit_drill.py tests/test_set_prior.py tests/test_between_set.py tests/test_local_map.py tests/test_set_report.py tests/test_any_model.py tests/test_four_models.py -q`.

- `tests/test_statistic_sets.py`, 9: on the card, the generic set's two kernels compiled and loaded,
  with no warning record (a source that stopped compiling would leave torch's operations computing
  the same numbers, and every other card test passing); float32 within each number's tolerance of
  float64; a batch against its rows one at a time, its halves and its frame-major copy, bit for bit, and
  1,024 recordings of 1,000 frames against their halves; a recording that is not finite, in either
  set, a row of NaN beside neighbours it leaves as they were; today's features handed over as today's
  code computes them on the card; version 3's first 47 numbers bit for bit version 2's; and each set
  at the shortest and the longest recording, the generic set driven too, 1,024 recordings of 1,000
  frames and as many of 60,000 as the card's memory budget holds at the most either set was measured
  to hold, 93 bytes a frame a recording, at most 1,024 (so a card short of memory runs fewer rather
  than failing), finite, of its width, with no out-of-memory error; and two variables' numbers each
  their sets' on their own recordings, bit for bit, through the sets and through the generic set's
  graphs, which replay one shape's for both.
- `tests/test_between_set.py`, 5: on the card, the between set's float32 within its tolerance of the
  float64 references; a batch of pairs against its rows one at a time, its halves and its frame-major
  copy, bit for bit, at 1,000, 10,000 and 60,000 frames, a constant pair and one not finite among
  them, and 1,024 pairs of 1,000 frames against their halves; a frame that is not finite in either
  recording a row of NaN beside neighbours it leaves as they were; the shortest recording of the
  development family's grid finite; and the most it holds of the card, 1,024 pairs of 1,000 frames
  and as many of 60,000 as the budget holds at 48 bytes a frame a recording, within that figure,
  what the set simulation call counts a sub-batch's reduction of two variables at.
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
- `tests/test_set_simulation.py`, 41: the set simulation call for the typed 3D model on its master
  box, six rows of the development family's designs at 240 and 480 frames: a batch the same however
  memory cuts it, reading the generic set and today's features (two tests); a part as long as the
  budget holds, and under the memory limit as long as the limit holds beside the batch's results; a
  launch's and a reduction's out-of-memory error, each halving what failed; one
  recording that does not fit, by the count, in its launch and in its reduction; a length reduced in
  several sub-batches, whole and in parts whose ends fall inside them; each recording's length, place
  and row's parameters; one variable on a variables axis of one, the bytes the call gave before it,
  and designs of other variables refused; two variables, x the call of x alone and the bytes that
  call gave before, p its own; a hidden variable simulated, then zeroed; a call of two variables the
  same however memory cuts it; the memory counted for one variable and for two; the drive returned against its condition's carriers, every kind of component
  among them, and an exponential at its own sign whatever its value; every layout the experiment's
  own designs take launched when the call is prepared; a spontaneous recording's zero drive; a tone
  read at its frequency; the keys; a recording that blows up; one launch; an observed recording
  reduced as a simulated one, bit for bit; a time scale too short for its stride, and results
  that do not fit, each before anything is drawn; a card that cannot run its kernel refused under the
  model (four tests), an out-of-memory error preparing it raised as it is, a constant the printer
  refuses, a box's offsets refused for a driven batch (two tests), a recording past the guard, each
  recording's own start, a constant recording, and a batch one unit of work for the learned cap; and
  the step divisor (three tests): a divisor of 1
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
- `tests/test_set_training.py`, 14: the set trainer for the typed 3D model on its master box, its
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
  allows, stopped by the most passes at a cap of 55 minutes and by the cap at 30 s; a training of the
  development experiment of two variables, x and p, given no choice of sets, at the same sizes: the
  generic set read on each and the between set on the pair, its posterior written and loaded back
  whole with an encoder of two variables, the frames measured for that encoder on the card, and,
  stopped after its first pass, resumed to the same bits as the training that never stopped (two
  tests); and a block seeded on the processor leaving every card's generator as it found it.
- `tests/test_set_inference.py`, 3: a tiny training of the development family cut to recordings of 1
  to 2 s (a pass of 64 rows, a validation of 32, two passes), its posterior read back on the card,
  and two recordings, one spontaneous and one a tone, giving 64 samples, every one finite and inside
  the box; and a tiny training's posterior, as above, drawn from given the tier-1 cell's values
  simulated at a design of a spontaneous recording of 1.5 s and a tone of 2 s, its observation
  holding the truth, the cell, the design and the seed and its recordings as files, each parameter's
  truth beside its quantiles, the same summary and samples given those files as recordings, and the
  same seed simulating the same bits; and a posterior of two variables, its networks fresh, read
  back on the card and the same cell simulated at the same design for the position alone and for
  both, its observation recording the variables named, each recording one trace or two columns, and
  read a reading a recording.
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
- `tests/test_set_pass_rule.py`, 3: a set posterior of the development family, its networks fresh,
  read back on the card and judged at the spontaneous pair alone: a calibration of 8 observations of
  50 draws and a predictive check of 2 observations, each written as its own record and named by the
  rule's as its parent, the floor judged on the tier-1 box, the design's verdict its checks' and the
  floor's, the rule unstated and not full size. And a tiny training's posterior cut to recordings of
  1 to 2 s, a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a
  round of two passes on it, its narrowed posterior read back on the card and judged at the same
  sizes with no design named: its one entry at the round's design, its two checks' records named,
  and the rule stated. And a posterior of two variables of the development family's twin, its
  networks fresh, read back on the card and judged at the spontaneous pair's twin with x and p and
  with x alone at the same sizes: its entry at the twin, each subset's two checks' records named, and
  the rule unstated.
- `tests/test_set_rounds.py`, 8: a tiny training's posterior, as above, a simulated observation at a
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
  consent, and nothing listed after; the whole under 30 minutes. And an average of two such trainings
  of one pass, a simulated observation as above, and a round of it, two passes a member, stopped like
  a Ctrl-C right after its second training's first pass is saved, the first finished in the region
  drawn from the average and the second kept after one pass in that region; resumed from the kept
  training with no seed and no name given, drawing no region, the second trained to its end in the
  kept region and the two averaged as `r`, the members, seeds, names and places of a round never
  stopped, the kept training let go and nothing listed after; the whole under 30 minutes. And three of
  a tiny training of two variables, x kept in every design and p in half: a round of two passes around
  an observation simulated of x alone, where p is hidden in every row, and one around an observation of
  both, every row each simulates keeping exactly the observation's variables, its losses, networks,
  scaling and element spread finite, the numbers of p, and of the pair, held at 0 where it is hidden,
  an inference on the observation's own recordings with each one's in-distribution reading finite, and
  the calibration, the predictive check, the step check, the use of the input, the pass rule, the
  identifiability report and the local map each run at the round's design with its variables; and a
  round of an average of two such trainings around the observation of x alone, stopped right after its
  second training's first pass is saved and resumed to its narrowed average, which refuses recordings of
  both.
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
- `tests/test_set_card.py`, 2: the command line's `sets smoke` for the typed 3D model over its own
  tier-1 box, its own tiny prior installed in the test's own store and named by `--prior`: a training of three passes of 256 rows on the development family's own lengths
  (1 to 10 s), a calibration at the spontaneous pair, a step check, an input use, an inference of four
  bench recordings of 10 s simulated and written as `.npy` files, a predictive check of its
  observation, a round of two passes around it and an inference from the narrowed posterior, each
  stage framed and finished, and the same for the development family of two variables, its files, its
  round and its narrowed posterior of both; each `[prism]` line a record the store holds, and no
  other record but the prior; the files each inference read giving its observation's digest; the narrowed posterior's
  inference recording its consent; and each whole under 15 minutes.
- `tests/test_four_models.py`, 5: four small models that are not the hair bundle, each typed, saved,
  given an experiment and taken through the window's own six steps on the card, by the window's own
  presses, at small sizes: one with no drive, filmed every 10 ms, whose three sets to check on are one
  and the same; one of two variables, both recorded; one pushed by a force; and one pushed by two,
  filmed at 2,400 frames a second. Each trains, is checked at its own three sets, infers recordings
  simulated at its usual set and read from files, and narrows around them, the round of the one of two
  variables keeping both; every record is read back and every page is read. Nothing is
  asked of what they learned: a training of three passes knows nothing. About 1 min 45 s in all. And
  the one with no drive on a wider range of time scales, filmed for a minute: a training's rows, its
  validation's and a check's truths that a long recording rules out are drawn again on the card, and
  counted.
- `tests/test_any_model.py`, 1: the times a prior's screen steps along, made on the card without the
  configuration's whole grid and held to it bit for bit, for the hair bundle's boxes, at a frame interval
  that is no short decimal and for a slow model.
- `tests/test_set_fit_drill.py`, 1: the command line's `sets train` for the typed 3D model over its
  own tier-1 box, its own tiny prior installed in the test's own store and named by `--prior`: a
  training of three passes of 64 rows, and a validation of 32, on the development family's own
  lengths (1 to 10 s), run through the drill as a process of its own and ended like a power cut right
  after its second pass is saved; the same resume with another seed refused, naming it; and the
  resume carrying the training on, in another process, to its third pass and its posterior
  ([The card tests in the fast gate](#the-card-tests-in-the-fast-gate)).
- `tests/test_set_prior.py`, 2: the typed 3D model's spontaneous cell kept and the same cell with
  the motor's time constant at the box's low end dropped by the fused simulator's screen, as their
  plain stepping in double precision from the same start stays finite and diverges; and a tiny prior
  built on the card over the master box, read back by the set training's loader and marked as the
  kernel's screen.
- `tests/test_local_map.py`, 2: one point's replicates, eight rows of the typed 3D model at its
  spontaneous cell at two spontaneous recordings of 500 frames, simulated twice by the set
  simulation call under one common draw, the same bits in every field of every group; and the map
  of a tiny posterior of two variables at its own design, at the cell the box reads and one prior
  draw, and the rough report of the bench experiment cut to two spontaneous recordings of 1 s at its
  cell, eight replicates a call through the set simulation call itself: the map's prior draw not
  read, the tiny posterior's fresh encoder giving every replicate there one representation, and so
  no pair of points; each record written, each reading's Fisher matrix finite and of the box's
  parameters, its parts from the mean and from the scatter summing to it or the mean's part alone
  and why, each parameter's information, standard error and noise taken off beside it, and the
  stride each point ran at
  recorded.
- `tests/test_set_report.py`, 1: the trained identifiability report of a posterior of two variables,
  read back on the card, at the spontaneous pair, eight observations of 50 draws each, with a
  threshold and confirmed by a posterior of x alone from the same prior: x and p and x alone read and
  p alone listed as not readable, every subset read holding its parameters, its principal
  directions narrowest first, its log ratio over the observations read and its share of designs
  drawn; the confirming posterior read at the design of its own variables; and the record naming all
  three posteriors' parents, its numbers all finite or none.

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
9 min 49 s. On 14 December the drill's card test alone took 20 s, its two processes' trainings
included; on 16 December, the local map's suite among them, the 118 there were before the trained
report's card test and the map's second took 13 min 13 s.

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

- **The GPU path.** With a card present, the gpu-marked tests run on it inside every fast gate. The
  fused simulator's read the hair bundle's own files, but at small sizes
  ([The kernel's card tests](#the-kernels-card-tests)). The hybrid representation's run the network
  on a tiny training of synthetic rows, and only the statistic sets at a real size, up to 1,024 recordings of 60,000
  frames, as many as the card's memory budget holds; the set simulation call's run six rows of
  designs at 240 and 480 frames, never the development family's lengths of 1,000 to 10,000; the set
  encoder's read up to sixty-four rows of recordings of 600 and 1,000 frames, and train on eight;
  the set trainer's train on passes of 64 rows of recordings of 1 to 2 s, and the inference's read
  two recordings with such a training's posterior; the card test of the whole route trains on the
  development family's own lengths, but on passes of 256 rows, three of them, and the drill on
  passes of 64; the checks', the pass rule's, the narrowing round's and the average's run on such
  tiny trainings' posteriors; the local map's simulates one point's eight replicates at two
  recordings of 500 frames; and only a training at full size, such as the
  comparison's ([The comparison with the hand-made features](science.md#the-comparison-with-the-hand-made-features))
  or the averaged trainings of the development experiment [The retrain runbook](retrain.md) names,
  runs them at real size ([The representation's card tests](#the-representations-card-tests)). No
  suite runs the window's steps on the card: every window suite stands the engine in, so a press of
  the window on sets of recordings at full size is certified by a run from the window alone.
- **A seeded run on CUDA or across devices.** On the fused simulator a key made from a seed repeats
  a call bit for bit on the card as on the processor, but the card and the processor's copy, on the
  same key, are not each other to the bit: over a short integration they agree within 1e-4
  (`tests/test_cpu_kernel.py::test_the_copy_follows_the_card_on_shared_normals`); their comparison
  in law over recordings of seconds is in
  [The fused simulator against today's](science.md#the-fused-simulator-against-todays).
- **Calibration at small sizes.** SBC at smoke or test sizes has no power: a pass or a FAIL there says
  only that the code ran ([Reading calibration honestly](science.md#reading-calibration-honestly)).
- **The step's accuracy.** `tests/test_record_clock.py` pins the record clock's arithmetic: the
  stride and the recorded step at every time scale, the recorded step never coarser than the
  certified one, the transient at the certified step and the drive starting at the first frame, a
  clock of one stride with a step per row, each row settling at its own time scale and every row
  sharing the recorded times (the step divisor is the set simulation call's, pinned in
  `tests/test_set_simulation.py`), the strides' ratios taken below 2 to the 63 and refused past it,
  and the drive builder taking the clock's times. `tests/test_stepping.py` pins the plain stepping's
  corrected step at order two with the noise off, and the kernel's suites hold the kernel's steps to
  the stepping's ([The kernel's card tests](#the-kernels-card-tests)). No suite measures how far
  either step's own error moves a feature; that was measured by hand, and is stated in
  [Nondimensionalisation](science.md#nondimensionalisation).
- **The window on a screen.** Offscreen tests cannot see layout, painting or a native dialog. Window
  features are checked by hand on a real screen, and the display-marked tests run only with
  `QT_QPA_PLATFORM=windows`.

## Writing tests

- **Stand-ins, not real simulations.** The fast gate already runs past its target of 16 minutes
  ([Test gates and markers](#test-gates-and-markers)), so a new fast test uses stand-ins. `tests/_fixtures.py` holds them: the records a store's tests write by hand
  (`_prior_artifact`, `_posterior_artifact`, `build_fit_record`, `build_set_fit_record`), and the
  stand-in run of the window's tests (below).
- **A run in a window test is the stand-in run** of `tests/_runs.py` (`StandIn`, `start_run`,
  `running`): a plain function the real worker runs through a page's real `dispatch`, saying what
  the test tells it to, line by line, and ending as the test says. The window's clock is moved by
  hand (`Clock`) and the event loop turned until something is so (`turn_until`), never by a sleep;
  `build_run_host` (`tests/_fixtures.py`) makes a bare page to host it, and the window's suites share
  their other helpers in `tests/_window_helpers.py`.
- **The test model lives in a copy of the inputs.** `install_sbitest`
  (`tests/_fixtures.py`) and `sbitest_installed`, through which
  `tests/test_tool.py`'s module fixture installs it, write a one-variable model, SBITEST, into its own
  folder, `sbitest/`: `bounds/`, `cells/`, `units.json` and `SBITEST.json`, so that
  the tool can be driven with real `--bounds` and `--cell` files. The folder stands in the copy of every
  model's folder that the fixture made first (`inputs_of_your_own`), and the module's tests read the copy.
  Its teardown removes the files the
  install wrote, by name, in a
  `finally`, and each folder left empty with them, and leaves any other file where it is;
  `sbitest_installed` takes them out however its block ends, and
  an install that fails partway takes out what it wrote. An install registers every model
  file on disk (`core.registry.load_user_models`), and its teardown takes out the test model alone; the
  others go with `models_of_your_own`, which the module's fixture holds around it.
  Every other suite that saves, imports or deletes a model does so in a folder of models of the test's
  own too (`config.MODELS_PATH`, moved with `monkeypatch`): the inputs every suite reads are one copy,
  and the session guard `_no_model_saved_among_the_inputs` refuses a save or a delete there. An
  install that finds any file in the test model's folder refuses before it writes anything, naming it.
- **A window test asks for its model.** A test begins with no model of the suites registered, as a PRISM
  with none, and what it registers goes as it ends
  ([the per-test fixtures](#test-gates-and-markers)). One whose pages need a model lists it itself: the
  fixture `typed_listed` (`tests/conftest.py`) or `models_of_your_own` (`tests/_fixtures.py`) registers the
  suites' hair bundle, `TYPED_MODEL` by name, or it installs a small one of its own. A test that took
  "the first model of the list" would read whatever stands there.
- **Comparing with an older commit.** PRISM once shipped the hair bundle, so checking out a commit from then,
  or a `git bisect` that crosses it, writes over your own model files of the same names and removes them on
  the way back ([Keeping a copy of your models](getting-started.md#keeping-a-copy-of-your-models)). Bisect
  in a second clone, or export one commit with `git archive`.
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
