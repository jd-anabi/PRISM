# The empty start, stage 3: the empty first launch — Implementation Plan

**Status:** built on the owner's word of 22 December 2026, "Keep going through the night, finish all three stages",
given after they were told that this plan waits for them. Its design is the approved one. What still needs their own yes
is listed under "Held for the owner".

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (the leaner way: one Opus
> builder a task, two readers, Sonnet and Opus, a text-only task one Sonnet reader; the three-reader review once at the
> stage's end; one fix wave and its re-read; the fast gate on the stage's final head). Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** PRISM ships no model: it opens empty and says what to do first, every result keeps a copy of the files it was
made from, and the guide takes a person from nothing to the full-size run.

**Architecture:** The suites get their own copy of the hair bundle first, so that the owner's folder can leave git
without a test noticing. Then a configuration holds the bytes of the files it was built from, and every record writes
them beside its manifest; a loader compares what the model means, not its bytes. Then the first-launch pages. The guide
comes last, checked against what stands.

**Tech Stack:** Python 3.12 (`.venv\Scripts\python.exe`), PySide6 6.9.3, torch 2.9.0, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-21-empty-start-design.md` (the authority). Section 4, "Stage 3", is this
plan's whole scope; sections 2, 5, 6 and 7 also bind. The picture is the workspace's `layouts/pics/s1.png`. The
mechanism for the suites is the workspace's `audit-tests.md`; M9 and M12 are `audit-any-model.md`'s.

**Base:** stage 2's gated head. Scripts, logs and scratch stores live in the workspace
`.superpowers/sdd/2026-12-21-empty-start/`, never in the repository.

## Global Constraints

- **The owner's files.** No task's builder writes, moves or deletes anything under `Resources/`. The copy to
  `Documents\PRISM models\` and the untracking are the controller's own step, between Tasks 1 and 2.
- **Protected code.** No edit, not even a comment, inside what `core/SBI/set_fit_state.py`'s `SET_FIT_CODE` names. The
  kept training's identity (`set_training.fit_identity`, protected) reads `provenance.inputs_from_cfg(...)["units"]
  ["sha256"]`: that key stays and keeps its meaning.
- **The hair bundle's numbers stay:** the kernels' digests and the 465 numbers are the same after every task.
- A record made before this stage, with no copies in it, loads, lists and reads as it did.
- A run is never lost to its own bookkeeping: a copy that cannot be written is a warning in the log and a gap named in
  the record, as an input that cannot be hashed is today.
- Words on a page are plain: no field name of the code, no key of a file, no advice to use git.
- Every knob an argument; every refusal a `Refusal` with a field key, classified in `core/gui/fields.py`,
  `core/tool/fields.py` and `core/plans.py`; nothing shippable cites the working record.
- One pytest process at a time; no source edit while one runs; commits on `main`, short messages.
- `CLAUDE.md` is not touched; a sentence this stage makes untrue is added to the workspace's `claude-md-lines.md`.

## Gone over again on 23 December, for what stage 2 changed

- `sets smoke` already takes `--model`, `--bounds` and `--experiment`, all three or none, and the window's card test runs on
  the model, the ranges and the experiment in use. What is left is its default, the hair bundle's three names. (Task 3)
- A posterior's record already holds its experiment's whole text, and every check's record its set's: a loader, the checks
  and "used" go on reading those. The copy of the experiment's file lies beside them, for a person. (Task 2)
- The two typed pages share `core/gui/screens/typed_page.py`, and with it the question asked before what was typed is lost:
  closing PRISM asks through it. (Task 3)
- `check_readings.TIMED_MODEL` and `check_sets`' twelve parameter names stay: they say what a time and a bar were measured
  on, not what is shipped. (Task 3)
- `tests/test_four_models.py` and `tests/_four_models.py` go through every step on the card for four typed models: Task 2 runs
  them, since each of their records then holds its copies.

## Held for the owner

Emptying or changing `Resources/Models/` on disk; every line of `CLAUDE.md`; opening PRISM on the real screen; the push.

## Review Focus

1. **A file edited while a run is live.** The record keeps the file as it was read when the run's configuration was
   made, not as it stands at the end. (Task 2)
2. **A model whose label, usual value or default ranges changed after a training,** or that was saved again as JSON: its
   posteriors still load. One whose equation, constant, drive or unit changed: refused, saying what differs. (Task 2)
3. **No `Resources/Models` folder at all,** as on a fresh clone, and one that holds only a folder PRISM cannot read:
   every page opens. (Tasks 1 and 3)
4. **The last model deleted while its posterior is in use:** Home, step 1 and Records say what is left, and nothing
   offers a step that cannot start. (Task 3)
5. **A model imported on another computer** follows `retrain.md` word for word to the start of the run. (Task 4)

---

### Task 1: The suites' own copy of the hair bundle

**Files:**
- Create: `tests/inputs/Models/hairbundlegatingspring3d/` (the 18 files, byte for byte), `tests/test_suite_inputs.py`
- Modify: root `conftest.py`, `tests/conftest.py`, `tests/_fixtures.py`, `tests/_set_fit_drill.py`,
  `tests/test_artifact_store.py`, and any test that names the real folder

**Interfaces:**
- The root `conftest.py` makes a temporary folder, copies `tests/inputs` into it and ASSIGNS `PRISM_RESOURCES` before
  anything imports `core.config`; it removes the folder at exit.
- `tests/conftest.py`: the session fails at once if `config.RESOURCES_ROOT` is the repository's `Resources`; the guard on
  the inputs a test writes watches the copy; a second guard watches the repository's `Resources` by listing, size and
  time alone, reads no byte of it, and takes a missing folder as fine.
- `_set_fit_drill.py`, run by hand, uses the same copy.

- [ ] **Step 1: Write the failing tests** in `tests/test_suite_inputs.py`: `test_the_suites_read_their_own_copy`;
  `test_the_copy_holds_the_eighteen_files`; `test_an_exported_root_never_reaches_a_test` (a child pytest with
  `PRISM_RESOURCES` set to another folder); `test_the_real_folder_is_watched_and_never_read`;
  `test_a_missing_models_folder_lists_no_model` (registry, `set_models.typed_models`, the import, the first save, which
  makes the folder).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement**; run them and every suite that names an input file. Expected: PASS.
- [ ] **Step 4: Commit:** `The suites run on their own copy of the hair bundle's files`

**The controller's step, after this task's review:** copy `Resources/Models/hairbundlegatingspring3d` whole to
`Documents\PRISM models\`, compare the two byte for byte, and only then `git rm -r --cached Resources/Models` with
`/Resources/Models/` in `.gitignore`. Check that the 18 files still stand on disk with the same bytes. Commit: `No model
is shipped: Resources/Models leaves git (a checkout across this commit can remove the files there)`. Then, in an export of
that commit with no `Resources/`, run `test_suite_inputs.py`, `test_shell.py`, `test_tool.py` and `test_docs.py`.

### Task 2: A copy of the files with every result

**Files:**
- Modify: `core/registry.py`, `core/cli.py`, `core/sim_config.py`, `core/artifacts/provenance.py`, `store.py`,
  `manifest.py`, `used.py`, `report.py`; `core/Helpers/model_store.py`; `core/SBI/set_records.py`, `set_inference.py`;
  `core/gui/step_facts.py`, `core/gui/panels/inference/step_page.py`, `posterior_tab.py`, `tsnpe_tab.py`,
  `config_tab.py`; the Records page
- Test: `tests/test_input_copies.py`; the suites of what goes

**Interfaces:**
- `ModelSpec.source: bytes | None`, the model file as it was read when the model was registered.
- `SimConfig.input_copies: dict` of `model`, `bounds`, `units`, `cell` to `(file name, bytes)`, read once by
  `cli.make_sim_config` and the cell's reader, from the same bytes the values are read from.
- Every record whose stage has a configuration holds those files in its folder; its manifest's `inputs` names each copy
  beside the path and `sha256` it has today, and `payloads` counts it, so that a changed copy is told. A kept training
  holds them from its first save, and the posterior it becomes takes them from it. The experiment is kept the same way
  wherever a stage reads one.
- `model_store.differs(one, other) -> str`: "" when two model files, with their units, mean the same to a simulation:
  each variable's rate, noise and start, the named expressions, the constants, the drives with what each is divided by,
  how each scale is worked out, and the units. Else what differs, in the page's words. A label, a usual value, a default
  range, a comment, the order of keys and the file's format are no difference.
- `store.load_prior` and `set_records.load_set_posterior` (an average's members too) refuse, under their own field, a
  record whose copy differs from the model in use. A record with no copy is read as today.
- `used.records_of_model` counts a record whose copy means what the model means now, and one with no copy by its name;
  one whose copy differs is told apart ("made with other equations").
- `provenance.uncommitted_under`, the page's asking of git, and the two sentences that advise a commit go, with their
  tests.
- `artifacts show` and Records name the copies; Records opens the record's folder as it does today.

- [ ] **Step 1: Write the failing tests:** `test_every_kind_of_record_keeps_the_files_it_was_made_from` (prior,
  posterior, kept training, observation, inference, a check); `test_a_copy_is_the_file_as_it_was_read`, edited between the
  configuration and the commit; `test_a_model_with_another_equation_is_refused_by_name`, and one a word for each part
  `differs` reads; `test_a_label_a_usual_value_or_the_format_changes_nothing`;
  `test_a_record_without_copies_loads_as_it_did`; `test_a_copy_that_cannot_be_written_never_loses_the_run`;
  `test_a_changed_copy_is_told`; `test_no_page_advises_a_commit`; the protected digests equal the base's.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement**; run them and every suite that imports a module changed. Expected: PASS.
- [ ] **Step 4: Commit:** `Every record keeps the files it was made from`, `A result is refused for a model whose
  equations or units have changed`, and `No page asks for a commit`

### Task 3: The first launch

**Files:**
- Modify: `core/gui/screens/home_screen.py`, `help_screen.py`, `artifact_screen.py`, `models_screen.py`,
  `core/gui/panels/inference/config_tab.py`, `core/gui/main_window.py`, `core/gui/chain.py`, `core/tool/sets.py`
- Test: `tests/test_empty_start.py`, `tests/test_shell.py`, `tests/test_tool.py`

**What it does:**
- **Home with no model** (picture 1): "Start with a model"; **Type a model**, the main button, and **Import a model…**,
  each with its sentence; "From here to a first result", three rows with what each needs; the latest records. A folder
  PRISM cannot read as a model is no model, and Home says that one stands there. A model that comes, by a save, an
  import or by hand, brings the usual Home at the next reading.
- **Home with a model and nothing made yet** keeps its two choices, its words no longer of hair bundles alone, and adds
  the experiment when the model has none that reads.
- **Step 1 with no model** says so and offers both ways; the steps after it say they need a model.
- **Records and Help with none** say what they will hold, and that a record can be read without its model.
- **Closing PRISM** with something typed in the builder or the experiment form and not saved asks, with the words the
  page itself asks with: keep typing, or close without saving. Not at the end of a Windows session.
- **`sets smoke`** with none of `--model`, `--bounds` and `--experiment` refuses, naming them: its default was the shipped
  model's three names. Whoever ran it bare (the runbook, `CLAUDE.md`'s pointer, the tests) names them now.
- No name of a shipped model stays in `core/` (`chain.py:28` and what a search finds), except inside protected code and
  where it says what a number was measured on.

- [ ] **Step 1: Write the failing tests:** `test_an_empty_prism_opens_on_the_two_ways_in`;
  `test_from_nothing_to_the_start_of_a_training`: by keys, a model typed, an experiment typed, step 1, a prior and the
  training's start, its stages stubbed; `test_importing_the_first_model_brings_the_usual_home`;
  `test_the_last_model_deleted_brings_the_empty_home`; `test_every_part_opens_with_no_models_folder`;
  `test_closing_with_something_typed_asks`; `test_smoke_with_no_flags_names_them`; nothing cut at the opening and the
  least size.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement**; run them and the window's suites. Expected: PASS.
- [ ] **Step 4: Draw** Home, step 1, Your own models, Records and Help with no model, at both sizes, light and dark, into
  `stage-3/pics/`.
- [ ] **Step 5: Commit:** `PRISM opens empty and says what to do first`, `Closing PRISM asks about what was typed and not
  saved`, and `The card test of the command line takes its model from its flags`

### Task 4: The guide, `retrain.md` first

**Files:** `docs/guide/*.md`, `README.md`, comments in `core/` outside protected code that say "shipped"; no other code.

- **`retrain.md`** begins with **Import a model…** (the owner's folder in `Documents\PRISM models\`) or a model and an
  experiment typed; then the prior, the training, its checks, the average and the pass rule, for one variable or two,
  each as step, field and button; the narrowing round for one variable only. Times are given only where they were
  measured, with what they were measured on. No git.
- **`getting-started.md`:** from an empty PRISM to a first result, in a person's order.
- Every sentence `audit-tests.md` lists under 5, and every one carried in `stage-1/`, `stage-2/` and this stage's
  reports; the limits of the spec's section 6, each where a person meets it; how to keep a copy of one's models, now that
  git does not, and that a checkout of an older commit can overwrite or remove the files of `Resources/Models/`.
- `testing.md`: the suites' copy, the two guards, the new files.

- [ ] **Step 1:** Work the lists off; follow `retrain.md` against the drawn pages and `--help`, control by control.
- [ ] **Step 2: Run** `test_docs.py` and `test_source_hygiene.py`. Expected: PASS.
- [ ] **Step 3: Commit:** `Guide: the full-size run from a model typed or imported`, and `Guide: PRISM ships no model`

### After the tasks

The three-reader review of the stage, one fix wave and its re-read. The fast gate on the final head. By the controller,
offscreen on a scratch store and an empty inputs folder: the hair bundle imported from the copy in `Documents`, a tiny
prior and a training of a few passes on the card, its checks, one inference. Then the records, the `CLAUDE.md` lines and
the questions held for the owner.
