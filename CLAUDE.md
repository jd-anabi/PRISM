# PRISM — instructions for Claude Code

Read `docs/STATE.md` first: it is the moving state (what is done, what is owed and in what order,
what is on disk, the last gate). Update it at the end of every session.

## Environment

- Interpreter: the repository's uv environment, `.venv\Scripts\python.exe`, which `uv sync` builds from
  `pyproject.toml` and `uv.lock` on uv's own CPython 3.12.12 (torch 2.9.0+cu130, PySide6 6.9.3, sbi 0.26.1
  with skorch and tabulate, nflows 0.14, `ziglang` 0.17.1 (Zig's C compiler, which compiles the simulation
  kernel for the processor; nothing to install by hand), and every other library held at the version the
  conda env `biophys-env` ran). The `python` on PATH is NOT this env and has none of the dependencies. No
  `uv sync`, `uv lock`, `uv add` or `uv run` (which syncs first) while a suite or the window runs from
  `.venv`: it rewrites the environment under them. `requirements.txt` is the pip route, held equal to the
  lock by a test. uv is installed by winget; a shell older than that install finds it at
  `%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe`.
- Anything that imports torch needs `KMP_DUPLICATE_LIB_OK=TRUE` (torch ships Intel's OpenMP runtime;
  with a second copy loaded beside it, as MKL's was under conda, the first simulation aborts with OMP
  Error #15 and no traceback; every entry point keeps setting it), and any
  HEADLESS check that imports PySide6 also needs `QT_QPA_PLATFORM=offscreen`. The root
  `conftest.py` defaults both; `run.bat` and `run.sh` set `KMP_DUPLICATE_LIB_OK` only, because the
  GUI needs a real platform plugin; the two entry modules (`python -m core.gui`, `python -m core`)
  set `KMP_DUPLICATE_LIB_OK` and the Agg backend themselves, before any torch import. A bare
  `python -c` or script sets neither.
- CUDA is available (RTX 5070 Ti, 16 GB shared with the desktop). Read free VRAM with
  `nvidia-smi --query-gpu=memory.used --format=csv`, never `torch.cuda.mem_get_info()` (it
  overstates free memory by the desktop's share).
- The GUI: `run.bat` (double-click it, or type it in a shell, as `.\run.bat` in PowerShell) starts PRISM with no console and
  returns at once; a second start brings the open window to the front. `docs/guide/getting-started.md`,
  "Launching PRISM", says which Python it finds, the desktop shortcut `PRISM.lnk` it makes once (with
  the mark `shortcut-made` beside the settings file), `run.bat --where` and `run.bat --make-shortcut`
  (neither starts anything), and where the output goes: a run's full text in the dated file its page
  opens, in the `runs` folder beside the settings file (`%APPDATA%\PRISM`), everything else the window
  prints, and a crash, in `window-log.txt` there, which the plain Windows message of a start that
  failed names. `PRISM_DESKTOP` (the shortcut's folder) is for the
  launcher's tests alone. The shortcut starts PRISM with Explorer's environment, so a
  `PRISM_ARTIFACTS` or `PRISM_VRAM_CEILING_GIB` set in a shell reaches the window only through
  `run.bat` started from that shell. A direct launch keeps its console:
  `& .\.venv\Scripts\python.exe -m core.gui`, from the repository's folder.
- The command-line tool is `python -m core <subcommand>` (`core/tool/`; `--help` lists them). Every
  tool flag maps 1:1 onto a stage argument; the tool reads no environment but the two roots and
  rebinds no module constant. Paths do not depend on the working directory: `core/config.py`
  resolves `RESOURCES_ROOT` (inputs; `PRISM_RESOURCES` overrides) and `artifacts_root()` (generated
  artifacts; `PRISM_ARTIFACTS` overrides) from its own location. Point `PRISM_ARTIFACTS` at a scratch
  directory, or use `core.artifacts.use_store`, to keep a check away from the real `Artifacts/`.
- One core-level environment setting stays an environment setting, deliberately, and is named in the
  tool's `--help` epilog: `PRISM_VRAM_CEILING_GIB`, read live on each batch plan.

## Tests

`docs/guide/testing.md` is the reference: the fast gate and its times of record, the markers, the card
tests the fast gate runs, every session guard and per-test check in `tests/conftest.py`. The rules:

- The fast gate is ONE `pytest -m "not slow"` process (its target of 16 minutes has not been met
  since stage 2; the times of record are in `docs/STATE.md`'s gate table). The `slow` marker stays
  registered and marks no test: `pytest -m slow` collects nothing and exits 5, so the full run,
  `pytest`, runs what the fast gate runs. Count with `pytest --collect-only -q`.
- Markers: `slow`; `gpu` (skipped when CUDA is absent); `display` (skipped offscreen). The
  display-marked tests run on the real screen with `QT_QPA_PLATFORM=windows pytest -m display`
  (the root conftest only DEFAULTS the variable); they create hidden native windows, nothing shows;
  four of them make PRISM's real Windows requests for a run (keeping the computer awake, the reason
  against shutting down, the taskbar's flash, the answer to Windows' end of session) on those hidden
  windows, and release each at once.
- Do not edit a source file while a suite is running. Several tests assert on
  `inspect.getsource`, which reads the file as it is now with the line numbers the function was
  loaded with; an edit mid-run produces a failure that is not real. Never run two pytest
  processes at once.
- The suites run against a temp artifact root (`tests/conftest.py` installs it once per process
  and asserts at teardown that the real `Artifacts/` gained nothing). Only a SINGLE-process run
  can catch code that swaps the default store and never restores it; splitting the gate into
  several processes hides that, so the recorded gate is one `pytest -m "not slow"` invocation.
  A tool call cannot hold a run longer than ten minutes: start long runs in the background,
  logging to a file, and touch no source until they exit.
- `tests/conftest.py` clears `PRISM_ARTIFACTS` and `PRISM_VRAM_CEILING_GIB` for every pytest session,
  whatever the shell exports; a test that needs one sets it with `monkeypatch`. The root
  `conftest.py` points `PRISM_RESOURCES` at a copy of `tests/inputs` (the hair bundle's 18 files) made
  for the run, so that no test reads the models kept in `Resources/`.
- Three of the session guards in `tests/conftest.py` bite from outside a test: the
  real settings folder must hold at teardown exactly what it held, so a PRISM opened while a suite
  runs fails the run with its `PRISM.lock`; everything under `Resources/` must stand as it
  stood, told by its paths, the files' sizes and the times they were last written (no file there is
  opened; no folder at all is fine, one that appears is not), so a model, an input file, a plan or an
  experiment saved by hand while a suite runs fails it; and `<repo>/sbi-logs` must not exist, checked at setup too, so a leftover tree
  makes every pytest run error before the first test.
- A green suite does not certify the GPU path at real size. The gpu-marked tests run on the card
  inside every fast gate when CUDA is present (15 in `tests/test_kernel_printer.py`, 37 in
  `tests/test_fused_kernel.py`, 5 in `tests/test_cpu_kernel.py`, 1 in `tests/test_recordings.py`, 9 in
  `tests/test_statistic_sets.py`, 5 in `tests/test_between_set.py`, 5 in `tests/test_driven_numbers.py`, 10 in
  `tests/test_statistics_graphs.py`, 41 in `tests/test_set_simulation.py`, 10 in `tests/test_set_encoder.py`,
  14 in `tests/test_set_training.py`, 3 in `tests/test_set_inference.py`, 2 in `tests/test_set_calibration.py`,
  1 in `tests/test_set_predictive.py`, 2 in `tests/test_set_checks.py`, 3 in `tests/test_set_pass_rule.py`, 8 in
  `tests/test_set_rounds.py`, 3 in `tests/test_set_average.py`, 2 in `tests/test_set_card.py`, 1 in
  `tests/test_set_fit_drill.py`, 2 in `tests/test_set_prior.py`, 2 in `tests/test_local_map.py`, 1 in
  `tests/test_set_report.py`, 1 in `tests/test_any_model.py` and 5 in `tests/test_four_models.py`; 188 in
  all), but they are not a
  substitute: the fused simulator's read the hair bundle's files in `tests/inputs`, at small sizes; the hybrid representation's
  run its statistic sets at a real size; the set path's run its prior, its trainer, its inference, its
  checks, its pass rule, its narrowing round, its average, a training ended like a power cut by a
  drill (`tests/_set_fit_drill.py`, which `tests/test_set_fit_drill.py` runs) and the identifiability
  report, local map and rough report only at small sizes; and the
  window's steps run on the card for four small typed models alone, at the smallest sizes their forms
  take (`tests/test_four_models.py`). The fast gate is the one gate. After a change to the fused
  simulator's modules or to the set path, run their card tests alone as a quick check, not a gate
  (`docs/guide/testing.md` gives each one command line, `sets smoke` among the set path's, which
  needs `--model`, `--bounds` and `--experiment`).
- A foreground `python` check that imports torch and touches the prior or checkpoint machinery
  can hang the tool call for good. Write such checks to a script and run them with a timeout.
- Do not pipe large Python or Markdown through a bash heredoc (`cat <<EOF`); it dies on
  multi-line content here. Write the file with the Write tool and run it.

## Rules that are load-bearing

- Every knob is an ARGUMENT, never a config write. A module that imports a config constant by name
  (`from core.config import X`) binds it at import, so assigning `config.X` at runtime changes nothing
  and the run silently uses the default. Each tunable travels as an argument (the window's Prior step
  hands `set_prior.build_set_prior` each of its settings by keyword); tests pin this.
- No public stage, composition or diagnostic mutates the configuration it is handed:
  `core.runs.public_entry` copies it on entry. A caller that wants what a stage wrote reads the
  artifact.
- Every pre-spend refusal is a `core.refusals.Refusal` with a field key; the front ends name
  the control or flag from their own tables (`core/gui/fields.py`, `core/tool/fields.py`). In
  the converted modules no message names a box, tab, flag or button. Stage messages are
  `logging` records at info/warning/error; never print or log inside a kept training's save
  (`core.SBI.fit_state.save_state`, which runs whole in the deferred-cancel section).
- Nothing shippable cites the working record: no file under `core/` or `tests/`, nor
  `conftest.py`, `README.md`, `requirements.txt`, `pyproject.toml`, `uv.lock`, `.python-version`,
  `pytest.ini`, `run.bat`, `run.sh` or
  `docs/guide/`, may cite the handoff, `docs/STATE.md`, this file, the specs or the plans, or their
  labels (piece numbers, "§N", decision, ruling and review ids, "Task N", trap ids, walkthrough row
  ids). A provenance tag is deleted; a reason given by reference is written out in words.
  `tests/test_source_hygiene.py` enforces it; a legitimate new token shaped like a label (a paper's
  section, a new feature id) gets an allowlist entry there in the commit that introduces it. The
  working record may cite code and each other; no test or code reads it.
- The inference steps remember SELECTIONS — the model and the experiment for training (put back only
  for a model a training on sets of recordings trains), the bounds file and the saved prior (each as it
  comes into use), the saved posterior (the one trained on sets of recordings that came into use last),
  the observation an inference made last and the one the narrowing round started last was drawn around,
  the cell file (kept with its model), the mode, the set a cell is simulated at, the recordings'
  files with their drives, each by its name, its model, its kind and its frequencies, and the variables an observation's recordings record
  (put back only for a posterior of the same variables) — plus the Training step's trainings to average
  and time for each, and the narrowing round's time for each. The recordings' amplitudes and frame
  intervals are not remembered: both open blank at every launch, and the frame intervals are filled
  with that of the experiment the posterior in use was trained for only while the table holds no file
  and no person has set them. Every science knob opens at its built-in
  value on every launch (step 1's statistic sets and learned part; the Training step's rows a pass,
  validation rows, most passes and seed; the Checks step's observations at each step and held-out rows,
  and its report page's sets, threshold, points, draws and the map's set; the rough report's
  variables, points and draws; the prior's sweep knobs, the region level and the directions narrowed,
  which open at no more than the model has parameters); a
  consent is never persisted — it is answered by the session that runs. A stale key an older build left
  in `PRISM.ini` is ignored, not restored. The plan picker is not remembered: it opens on "No plan" at
  every launch, and only the name of the plan last used with each model, and when, is kept, for the
  picker's hint. Nor are the report page's confirming posteriors, which open on "None", nor the rough
  report's bounds file, which opens on the one step 2 remembers and moves nothing there.
- `Resources/Models/<model>/` holds one model's inputs: its model file, its units file
  (`units.json` or `units.txt`), and the folders `bounds/`, `cells/`, `plans/` and `experiments/`. PRISM
  ships no model: each is typed or imported in the window, and is the owner's own. A bounds, cell or units
  file is read as JSON or as text, by its ending (`core/Helpers/input_files.py`); a name that stands in
  both is refused, naming both. The bounds file
  declares WHICH parameters are inferred and over what box; a typed model reads its parameters by
  name, whatever the file's order, and its prior is screened on its own kernel; a prior an earlier
  PRISM made is refused; a cell's model comes from the folder above its `cells/`; a run
  plan is `Models/<model>/plans/<name>.txt`, read by `core/plans.py`, an experiment
  `Models/<model>/experiments/<name>.json`, typed on its page of the window or by hand, and a bench
  experiment, which the Inference step writes
  from its table of recordings as each inference on recordings starts,
  `Models/<model>/experiments/bench/<observation>.json`; like the bounds and cell files they are
  ignored by git, and a record does not need them kept: each holds a copy of the files it was made from
  (no plan is shipped; the first is saved from the window).
  Everything generated lives
  under `Artifacts/<kind>/<name>__<id>/` with a `manifest.json`, a copy of each input file it was made
  from, the model's file, the bounds, the units, the cell and the experiment, as it was read when the run
  began (`core/artifacts/copies.py`), and a `log.txt` of that run's records
  — every `core` record and Python warning since the outermost public entry began, stamped
  `HH:MM:SS info/warning/error` (`core/runs.py`). The store's code is `core/artifacts/`; the
  `Artifacts/` tree is gitignored. The kinds are priors, posteriors, observations, calibrations,
  inferences, diagnostics and fits (a training kept partway; removed when its posterior is written);
  an `fdt/` folder an older PRISM left, and a `simulations/` folder its training cache left, are no
  kind, and the store never lists or touches them. A record an earlier PRISM made, told by its marks
  (`core/artifacts/earlier.py`), never by its model's name, is listed and deleted as any record is;
  every loader of a prior, a posterior or an observation refuses it in one sentence before anything is
  unpickled, and Records and `artifacts show` say that sentence for every kind. Every stage writes its
  artifact at completion and returns a `Loaded*` wrapper, except a kept training (`fit`), which is
  saved after every pass. Save is a rename;
  loading refuses a mismatch in what it compares (`docs/guide/architecture.md`'s "The artifact
  store" lists the checks and the keys no loader compares yet — the open list's load-check audit), a
  prior or a posterior among them for a model whose equations or units have changed since, told by the
  record's copy (a label, a usual value, a default range or the file's format is no change; a record made
  before copies were kept is read by its model's name),
  and `Accept(truncated, other_observation)` are the only escape hatches (each use is recorded
  downstream). No code outside `core/config.py` builds a literal `Resources/` or `Artifacts/` path
  (a test pins it).
- A run plan fills the forms of every step, 1 to 6, only when a press asks it to: the picker's "Fill
  the forms from this plan", or Home's "Continue with these" when a plan was in use last time; a plan
  is never applied at launch, the picker opens on "No plan", and only the name of the plan last used
  with each model, and when, is remembered, for the picker's hint.
- The narrowing-round safety rules (where each is enforced and the test that pins it) and the traps
  that still bite are in `docs/guide/rules-and-traps.md`; the reasoning behind the science settings
  is in `docs/guide/science.md`. The handoff they were written from is archived (see `docs/STATE.md`).
- Long PRISM runs — a training, a narrowing round, a full-size calibration: hours or days on the
  card — are started from the window, by the owner (the owner, 2026-10-05, who stopped a
  console-run retrain about 63 hours into its fit rather than finish it there). This is not about
  pytest runs, which stay command lines. Before any long run, assume the window
  and confirm it with the owner; give a run's steps as on-screen controls (step, field, button);
  use the command line only for what the window cannot do, and say so when that is the case.
  `docs/guide/retrain.md` is the window route for the next full-size training, the average of three
  trainings of a model imported or typed first, the hair bundle its example, its pass rule and its
  narrowing round; it
  keeps on the command line only what the window cannot do (the set path's card tests, the calibration
  at half the step, git, and `nvidia-smi` while a run is live).
  - A long run has the card to itself: while one is live, no pytest (the fast gate runs its
    gpu-marked tests on the card) and no second window (opening the window touches the card).
  - A full-size generation on this card needs the memory limit set (with none the 1 October run died
    at batch 237; at 6 GiB 9,500 batches went through): it is set once in Settings, "This computer",
    is remembered for this computer, and is shown in the Training step's "Before you start";
    `PRISM_VRAM_CEILING_GIB`, set in the environment the window starts in, takes precedence over it
    when it holds a number. A run started from the command line reads the variable only.
  - While a long run is live, edit no file under `core/` (whether an import late in a run can read
    an edited file is not established), and note `git rev-parse HEAD` when it starts: a posterior
    stamps the checkout's git revision and dirty flag when it is written at the end, so a commit of
    any file during the run, documents included, moves that stamp.
  - A set training (the Training step's averaged training, the Narrowing round step's round, or
    `python -m core sets train`) trains every batch on fresh rows, simulated in calls of many batches,
    and keeps no simulation set: its fit is saved after every pass whatever its settings (a pass is
    about 75 s at the sizes the Training step opens at), as a `fit` record (under `Artifacts/fits/`)
    whose identity names its design and, for one of an average, its place in it; any stop loses at
    most the pass in progress.
  - A kept training on sets of recordings is resumed from the window: "Resume the training" on the
    run's page of a training that stopped or failed inside one of its trainings, and "Continue" there
    of an average stopped between two of them, until PRISM is closed, and after a reopening Resume or
    Continue on the Training step's list of kept trainings and on Home, in what steps 1 and 2 hold (its
    model, the units it was begun with, an experiment and its own prior; its row says what differs before anything starts); a kept
    narrowing round likewise, after a reopening on the Narrowing round step's list of kept rounds and
    on its run's past view, Home's "Open Narrowing round" leading to that list. A kept training an earlier
    PRISM made (one of the design before sets of recordings, a narrowing round's among them) is listed
    on no step of the window and resumed by no command: Records lists it, under "Unfinished
    trainings", and deletes it, as does `artifacts rm fit <id>`. A kept set training is resumed by
    the window's Resume or by `sets train --resume-fit <id>`, given the same `--prior`, `--experiment`,
    `--set` and settings it was trained with, while the code `set_fit_state.SET_FIT_CODE` names, the
    libraries, the card's kernel sources and NVRTC's version are what it was trained with, and its
    model's file and units file are, byte for byte, those it was begun with (its record keeps a copy of
    both, to be put back) (an edit
    inside that code, even a comment, makes every set training kept before it unresumable; another
    display driver is warned about, not refused); it reads nothing back and makes its next pass at
    once. A kept narrowing round of a set posterior is resumed by the window's Resume or by
    `sets round --resume-fit <id>`, given the same `--posterior`, `--observation`, `--level` and
    `--directions` it was drawn with, in the region read from its record, never drawn again, under the
    same code rule as a kept set training.
- Git: work directly on the local `main` branch — no feature branches, no worktrees (decided
  2026-09-11). Claude makes the local commits, one per logical step, never amended, ending with the
  Co-Authored-By line the harness provides. Commit messages are SHORT: a one-line subject, a brief
  body only when the subject cannot carry the why. The user pushes and handles every other remote
  operation. Undo an edit with `git stash`, never `git checkout -- <file>`, and read `git status`
  before touching a file you did not create: `checkout --` once discarded about seventy lines of
  uncommitted test work. Never `git clean -x`, and never check out, reset to or bisect across a commit
  older than `24bd1fad` in this checkout: the first removes `Resources/Models/`, the others write over
  the owner's files and remove them on the way back. Read an older file with `git show`, or export the
  commit with `git archive`.
- Archiving a file means MOVING it on disk into the gitignored `archive/` and then `git rm
  --cached` — never `git mv`, which would re-create a tracked-but-ignored file. A script that was
  folded into a subcommand is `git rm`'d instead: git history is its archive.

## Where things are

- `docs/STATE.md` — the moving state. Read first, update last.
- `docs/superpowers/specs/` — approved designs; `plans/` — implementation plans; `notes/` — findings a
  later chat starts from (among them the code audit's list); `prompts/` — the hand-off prompts for the
  chats that follow.
- `.superpowers/sdd/<date>-<slug>/` — a piece's gitignored execution workspace: the ledger
  (`progress.md`), the task briefs and reports, the review reports and the per-task gate logs; the
  window redesign's is `2026-10-06-window-redesign`, with one folder per stage (`stage-N/`).
  Untracked, so no git command finds them.
- `docs/checklists/display-walkthrough.md` — GUI features never exercised on a real screen.
- `docs/guide/` — the reader pages, starting at its `README.md`: getting started, the window, the
  command line, bringing recordings, the science, the architecture, the rules and traps, testing,
  and the retrain runbook. They cite no working document (the source scan walks them), and each
  opens with the commit it was checked against.
- `tests/` — the suites, one file per area, each named for what it tests (`docs/guide/testing.md`
  describes the window's). `_fixtures.py` holds the
  shared stand-ins, the builders every window test goes through (`build_window`, `build_part`,
  `build_inference`, `build_run_host`), the tiny real prior+posterior, and `CODE_ROOTS` plus
  `CODE_FILES`, the directories and top-level files the source scans walk. `inputs/` holds the hair
  bundle's 18 files the suites read, held to their bytes (`tests/test_suite_inputs.py`, and
  `.gitattributes`, which keeps their line ends).
- `core/tool/` — the command-line tool: `python -m core --help` lists every subcommand (`prior`, a
  typed model's prior built on its own kernel; the sets of recordings `sets`
  (train/average/infer/sbc/ppc/pass-rule/step/input-use/round/timing/smoke); the identifiability report
  `identifiability` (report/map/rough); and `artifacts`
  (list/show/note/rm/sweep/summary)). `scripts/` is
  gone: git history and the gitignored `archive/scripts/` keep its scripts. The Records screen is the
  store's front end in the window, over the same `core/artifacts/` engine the tool's `artifacts`
  family reads.
