# The empty start, stage 1: models — Implementation Plan

**Status:** approved by the owner on 21 December 2026 ("Approve the plan").

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (the leaner way: one Opus
> builder a task, two readers, Sonnet and Opus, a text-only task one Sonnet reader; the three-reader review once at the
> stage's end; one fix wave and its re-read; the fast gate on the stage's final head). Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** A person types any typed model into one page, or imports a model's folder, and PRISM keeps every part of it,
writing its bounds, cells and units as JSON and still reading them as text.

**Architecture:** The files come first: one reader for both formats, then the model file's version 5 and a save that
overwrites nothing it did not write. The window comes after: the list of models with Import, Open the folder and Delete,
then the builder page (picture 2B). What the page holds, judges and writes lives in a module without Qt, so that it is
tested without a window. No task changes a number the engine computes.

**Tech Stack:** Python 3.12 (`.venv\Scripts\python.exe`), PySide6 6.9.3, sympy, pint, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-21-empty-start-design.md` (approved by the owner on 21 December; the
authority). Section 4, "Stage 1", is this plan's whole scope; sections 2, 5, 6 and 7 also bind. The picture is
`.superpowers/sdd/2026-12-21-empty-start/layouts/pics/s3.png` (2B), made by `layouts/make.py`.

**Base:** this plan's commit. Scripts, logs and scratch stores live in the workspace
`.superpowers/sdd/2026-12-21-empty-start/`, never in the repository.

## Global Constraints

- **Protected code.** No edit, not even a comment, inside what `core/SBI/set_fit_state.py`'s `SET_FIT_CODE` names. Near
  this stage's files that is `model_store.is_random_start`, `user_prior.declared_inits` and `drawn_inits`,
  `experiments.subset_of`, `units.dimension`, `_token_dimensions`, `_first_of`, `_power`, `cell_unit` and `to_cell`, and
  the whole of `core/Models/cuda_model.py`. They may be called. If one must change, stop and ask the owner.
- **The owner's files.** Nothing under `Resources/` is written, moved or deleted, by a test or by hand. Every test that
  saves, imports or deletes points `config.MODELS_PATH` at a temporary folder.
- **A save drops nothing and overwrites nothing PRISM did not write** (the spec's words are the rule).
- One name means one file: `NAME.txt` and `NAME.json` never stand side by side by PRISM's doing, and a folder holding
  both is refused, naming them.
- Every model file of versions 1 to 4 reads as it does today, and reading a file never rewrites it.
- Units are a length, a time and a force. Words on a page are plain: no field name of the code, no key of a file.
- Every knob an argument; every refusal a `Refusal` with a field key, classified in `core/gui/fields.py`,
  `core/tool/fields.py` and `core/plans.py`; nothing shippable cites the working record.
- Saving, importing and deleting are refused while a run is live, as Save and Delete are today.
- One pytest process at a time; no source edit while one runs; commits on `main`, short messages.
- `CLAUDE.md` is not touched; a sentence this stage makes untrue is added to the workspace's `claude-md-lines.md`.

## Review Focus

1. **A half-typed equation.** Deleting `beta` to retype it must not lose the value and range typed for `beta`. (Task 4)
2. **New units under old numbers.** Choosing `um` for a model whose other bounds and cell files are in `nm` would change
   what those files mean, so it is refused, naming them. (Tasks 2 and 4)
3. **JSON typed by hand:** a name given twice, `NaN`, `true` for a number, a trailing comma. Each is refused with the
   file and the place; Python's own reader takes the first three silently. (Task 1)
4. **The wrong folder picked at Import:** PRISM's models folder itself, a folder one level too high, a renamed copy, or
   one holding `desktop.ini`. Each imports rightly or says which folder to pick; nothing is half copied. (Task 3)
5. **A name that collides without looking so:** `units` (its model file would be `units.json` on Windows), another case
   of a model that is there, or a leftover folder without a model file. (Tasks 2 and 3)

---

### Task 1: Bounds, cells and units as JSON, read wherever text is

**Files:**
- Create: `core/Helpers/input_files.py`, `tests/test_input_files.py`
- Modify: `core/Helpers/file_manager.py` (the three parsers), `core/config.py` (`units_file`), `core/cli.py`
  (`resolve_units_file`), `core/SBI/local_map.py` (`_cell_path`, `points_of`),
  `core/gui/panels/inference/report_page.py` (`cells_read`), `core/gui/panels/inference/config_tab.py`
  (`UNITS_FILTER`), and every sentence that names `.txt` for these files (`help_text.py`, `core/tool/identifiability.py`)

**Interfaces:**
- Produces, in `core.Helpers.input_files`:
  - `bounds_text(parameters, scales, drives) -> str`, each a mapping `name -> (lo, hi)` in its order
  - `cell_text(initial, parameters, scales, drives) -> str`, each a mapping `name -> number`
  - `units_text(tokens) -> str`
  - `read_json_bounds(path, *, strict=True)`, `read_json_values(path)`, `read_json_units(path)`: the tuples
    `parse_bounds_file`, `parse_values_file` and `parse_units_file` return
  - `refuse_two_formats(path, field) -> None`: a `Refusal` naming both files when the other format's twin is there
  - `may_write(path, text) -> str | None`: why PRISM does not write this `.json`, or None
  - `listed(folder) -> list[Path]`: the `.txt` and `.json` files at its top, by name
  - `named(folder, stem, field) -> Path | None`: the one file of that name, a `Refusal` when both formats are there
- `parse_bounds_file`, `parse_values_file` and `parse_units_file` keep their signatures and take either format, by the
  file's ending. `config.units_file(model)` gives `units.json` when it is there, else `units.txt` when that is there,
  else `units.json`.

**The formats** (exact; order matters and is kept; `drives` may be left out):

```json
{"parameters": {"k": [0.01, 5.0]}, "scales": {"x_scale": [10.0, 100.0]}, "drives": {}, "written_by_prism": "<sha256>"}
{"initial": {"x_init": 0.0}, "parameters": {"k": 0.8}, "scales": {"x_scale": 62.14}, "drives": {}, "written_by_prism": "<sha256>"}
{"units": ["nm", "ms", "pN", "kHz"], "written_by_prism": "<sha256>"}
```

`written_by_prism` is the sha256 of the rest of the document as canonical JSON. A reader ignores it; `may_write` reads
it: a file without it, or whose digest no longer fits, was typed or changed by hand. A file typed by hand needs none.

- [ ] **Step 1: Write the failing tests** in `tests/test_input_files.py`:
  - `test_the_hair_bundles_files_read_the_same_as_json`: for each of the 3 bounds, 4 cell and 1 units files, the values
    written with the text functions into a temporary folder and read back equal the text file's, names, numbers and
    order.
  - `test_a_json_file_typed_wrongly_is_refused_with_its_place`: for a name given twice, `NaN`, `true`, a text for a
    number, one limit, an unknown key and a trailing comma: a `Refusal` with field `bounds`, `cell` or `units`, whose
    message holds the file's name and the name at fault (the line for text that is not JSON).
  - `test_a_name_in_both_formats_is_refused_naming_both`: for bounds, a cell and units, through the parsers, through
    `cli.resolve_units_file` and through a cell named at the local map.
  - `test_prism_overwrites_only_what_it_wrote`: `may_write` gives None for no file, for a file it wrote and for equal
    values typed by hand; a sentence for a `.txt` twin, for a hand-changed file and for one it never wrote.
  - `test_a_cell_is_found_by_its_name_in_either_format`: `local_map` and `report_page.cells_read` list and read a JSON
    cell beside text ones.
- [ ] **Step 2: Run them:** `pytest tests/test_input_files.py -v`. Expected: FAIL, no module `input_files`.
- [ ] **Step 3: Implement** the module, then the dispatch in the three parsers. Duplicates are caught with
  `object_pairs_hook`, `NaN` and infinities with `parse_constant`. With `strict=False` a malformed entry is left out, and
  text that is not JSON is still refused (both callers already catch it).
- [ ] **Step 4: Run** the new file, then `tests/test_plans.py`, `test_report_page.py`, `test_set_prior.py` and
  `test_refusals.py`. Expected: PASS.
- [ ] **Step 5: Commit:** `Read bounds, cells and units as JSON or text`

---

### Task 2: The model file's version 5, and a save that drops nothing

**Files:**
- Modify: `core/Helpers/model_store.py`, `core/gui/screens/model_builder_screen.py` (only what the new form of
  `rescale` breaks; Task 4 rewrites it)
- Test: `tests/test_user_models.py`, `tests/_fixtures.py`

**Interfaces:**
- Consumes: Task 1's text functions and `may_write`.
- Produces:
  - `SCHEMA_VERSION = 5`; `to_version_5(doc4) -> dict`; `load_user_model(path)` returns version 5 for every version.
  - `declared_scales(doc) -> dict[str, str]`: each scale the model declares, with its unit, in order: `x_scale`,
    `t_scale`, then for each entry point its own `scale`, or its derived scale's inputs.
  - `new_model_name(name) -> str`: `validate_name`, and a refusal (field `model`) of `UNITS` and of a name whose model
    file is there, in any case.
  - `save_user_model(doc, *, ranges="default", units=None, drives=None) -> Path`
  - `bounds_trouble(doc, path, units) -> str`: why a bounds file cannot be used with this model; "" for none.
  - `T_SCALE_TOP_S = 2 * T_SCALE_MAX_S`, the most a time scale's upper limit may be.
- Removes: `builder_view` and `version_4_parts` go with Task 4, not here.

**Version 5** is version 4 with one part changed: `rescale` holds an entry for each scale instead of two bare numbers.

```json
"rescale": {"x_scale": {"value": 62.14, "lo": 10.0, "hi": 100.0, "unit": "nm"},
            "t_scale": {"value": 3.73, "lo": 1.0, "hi": 40.0, "unit": "ms"},
            "T": {"value": 300.0, "lo": 280.0, "hi": 310.0, "unit": "K"}}
```

`x_scale` and `t_scale` are required; any other key must be in `declared_scales`, or be a derived scale's own name, which
a bounds file may range in place of its inputs (`master.txt` does). A unit must have its scale's dimension, and an
input's unit must be the one it declares. Limits are positive, `lo < hi`, the value inside. Version 4 migrates in
memory to half and twice its value, in `nm` and `s`; a scale version 4 gives no value for stays absent. The ranges in the
model file are where a new bounds file starts; a training reads the bounds file alone, as today.

**The save** writes `bounds/<ranges>.json`, `cells/<ranges>.json`, `units.json`, then the model file last. `units` is the
units file's words (None: the two scales' units and `pN`); a scale in another unit is converted into them. `drives` is a
section to carry over unchanged. A file already holding the same values is not written. Before anything is written it
refuses, under `ranges`, a name `may_write` refuses in either folder, and, under `units`, units other than the model's
present ones while the model holds any other bounds or cell file.

- [ ] **Step 1: Write the failing tests** in `tests/test_user_models.py`:
  - `test_a_version_4_scale_migrates_to_half_and_twice_its_value`
  - `test_a_version_5_file_is_checked_strictly`: one case for each rule above, the message naming the scale.
  - `test_every_part_of_a_model_survives_a_save`: the hair bundle's document with `T` added, saved to a temporary
    folder and loaded, is equal in every part; its `log` readings too.
  - `test_a_save_writes_json_and_leaves_other_files_alone`: a hand-changed `wide.json`, a `default.txt` and a plan stand
    byte for byte after a save under another name.
  - `test_a_save_refuses_a_name_that_is_not_its_own`: `default.txt` there, and `default.json` changed by hand: refused
    under `ranges`, and no file of the folder changed.
  - `test_units_cannot_change_under_other_files`: refused under `units`, naming the files.
  - `test_the_name_units_is_refused`, `test_a_taken_name_is_refused_in_any_case`
  - `test_bounds_trouble_names_what_is_missing`: a missing parameter, an unknown one, and `t_scale` from 0.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `bounds_trouble` refuses what a run refuses and no more: it builds the configuration as a run
  does (`cli.make_sim_config`, the processor as its device), compares the parameters' names with the model's, and holds
  the limits to the Prior step's rule. That rule (`limit_problems`, `two_limits`) moves from
  `core/gui/widgets/param_grid.py` into `input_files`, and `param_grid` imports it, since `core/Helpers` may not import
  the window.
- [ ] **Step 4: Bring the older tests over.** Only what the format changes: `default.txt` to `default.json`, `units.txt`
  to `units.json`, the form of `rescale`, version 5 for 4. No assertion on a value is loosened; the report lists each
  test changed and why.
- [ ] **Step 5: Run** `tests/test_user_models.py`, `test_typed_hair_bundle.py`, `test_set_prior.py`,
  `test_artifact_consistency.py`. Expected: PASS.
- [ ] **Step 6: Commit:** `Model files hold a range and a unit for every scale; a save overwrites only its own files`

---

### Task 3: Your own models: import, open the folder, delete, and what is used

**Files:**
- Create: `core/Helpers/model_import.py`, `core/artifacts/used.py`, `core/gui/recycle_bin.py`,
  `tests/test_model_import.py`
- Modify: `core/gui/screens/models_screen.py` (redrawn in the window's look), `core/gui/file_chooser.py` (a chooser of
  a folder), `core/Helpers/model_store.py` (`delete_user_model`), `core/experiments.py` (`read_experiment` alone),
  `tests/conftest.py`

**Interfaces:**
- Consumes: Task 1's readers; Task 2's `load_user_model`, `new_model_name`, `bounds_trouble`.
- Produces:
  - `model_import.read_folder(folder) -> ModelFolder`, frozen: `name: str`, `folder: Path`, `files: tuple[Path, ...]`
    (relative, to copy), `left_out: tuple[tuple[str, str], ...]` (a file and why). A `Refusal` (field `model`) otherwise.
  - `model_import.import_folder(found: ModelFolder) -> Path`: the model's new folder.
  - `used.records_of_model(model, *, store=None) -> tuple[Use, ...]`, `Use(kind, id, label)`, newest first: the
    posteriors, kept trainings and priors whose record names the model. A record an earlier PRISM made is left out, since
    nothing can use it.
  - `recycle_bin.move_to_recycle_bin(path) -> bool`: `QFile.moveToTrash`, tried on this computer on 21 December.
  - `delete_user_model(name, *, recycle: Callable[[Path], bool]) -> None`: the whole folder or nothing; a `Refusal`
    (field `model`) when `recycle` gives False, or when the folder is a link.

**Import's rules.** The model file is the one JSON file at the folder's top that reads as a model; the folder's own name
does not matter. The units must read. Bounds are checked with `bounds_trouble`; a cell must parse and give every
parameter of the model; plans and experiments go through `read_plan` and `read_experiment`, bench experiments too, and an
experiment must name this model and record what it has. `read_experiment` holds a file to the name of the folder it
stands in, which a renamed copy breaks, so it gains `model=None`, the model to hold it to instead. Refused whole: no model file or more than one, units that do not
read, no usable bounds file, the name taken, a folder of that name holding any file. Anything else is named and left out.
The files are copied into a folder beside their place, compared by sha256, and renamed into place, so a failure leaves
nothing.

**The page.** Its actions are **Type a model** and **Import a model…**. Each row holds the name; a line such as "3
variables, 10 parameters, one drive. Used by 2 trainings."; and **Open**, **Open the folder**, **Delete**. A file that
failed to load is named with its reason, as today. With no model: "No model yet. Type one, or import a model's folder."
After an import the page says what came in and names each file left out. Delete's question names the folder's contents by
count, says it goes to the Recycle Bin, and for a used model that its records stay but need a model of this name.

- [ ] **Step 1: Write the failing tests** in `tests/test_model_import.py`:
  - `test_the_hair_bundles_folder_imports_byte_for_byte`: the 18 files, from a copy in a folder of another name.
  - `test_an_import_names_what_it_leaves_out`: a broken experiment, a bounds file without `beta`, `desktop.ini`.
  - `test_an_import_is_refused_whole`: one case for each refusal; the models folder's listing is unchanged after each.
  - `test_the_wrong_folder_says_which_to_pick`: the models folder itself, and a folder holding the model's folder.
  - `test_a_copy_that_fails_leaves_nothing`: the third copy raises; no new folder stands.
  - `test_used_reads_priors_posteriors_and_kept_trainings`: one of each, one of another model, one made earlier.
  - `test_delete_sends_the_whole_folder_or_nothing`: a stand-in that gives True, then one that gives False.
  - In `tests/test_shell.py`, the page: its two actions, a row's three buttons, the empty page, the refusal of each
    action while a run is live, the question's words for a used model.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Guard the tests:** an automatic fixture in `tests/conftest.py` makes `move_to_recycle_bin` raise unless
  a test puts a stand-in there, as the guard on modal dialogs does, and the folder chooser's dialog is replaced for the
  whole session, as the two file dialogs are: one nobody answers would stall the run.
- [ ] **Step 4: Implement** the three modules, then the page, from `widgets/page.py` and `widgets/ask.py`.
- [ ] **Step 5: Run** the new file, `tests/test_shell.py`, `test_user_models.py`, `test_artifact_browser.py`,
  `test_nav_and_gating.py`. Expected: PASS.
- [ ] **Step 6: Commit:** `Import a model's folder, open it, and delete it to the Recycle Bin`

---

### Task 4: The builder page

**Files:**
- Create: `core/Helpers/model_draft.py` (no Qt), `core/gui/screens/model_rows.py` (the page's row widgets),
  `tests/test_model_draft.py`, `tests/test_builder_page.py`
- Rewrite: `core/gui/screens/model_builder_screen.py`
- Modify: `core/Helpers/model_store.py` (drop `builder_view` and `version_4_parts`), `core/gui/fields.py`,
  `core/tool/fields.py` and `core/plans.py` (the key `ranges`; labels without fixed units)

**Interfaces:**
- Consumes: Task 2's save, `declared_scales`, `new_model_name`, `bounds_trouble`; Task 3's `records_of_model`.
- Produces, in `core.Helpers.model_draft`:
  - `Draft`, a dataclass of what the page holds: `name`, `variables`, `intermediates`, `entry_points`, `constants`,
    `params`, `scales` (each `name -> {"value", "lo", "hi"}`, `params` with `"box"` too), `units` (length, time, force),
    `more_units`, `ranges`, `drives`, `original` (the model it was opened from, or None).
  - `open_draft(name, ranges=None) -> Draft`: the model with the named bounds file's ranges; None takes `default`, else
    the first by name.
  - `read_draft(draft) -> Reading`: `parameters` and `scales` found, in order; `lines`, each `Line(kind, sentence,
    field, row)` with kind `ok`, `warn` or `err`; `doc`, None while any line is `err`.
  - `save_draft(draft) -> str`: the model's name. Raises `Refusal`.
  - `KNOWN_CONSTANTS = {"k_B": {"value": 1.380649e-23, "unit": "J/K"}}`
- `ModelBuilderScreen` keeps `on_saved`, `on_back`, `reset()`, `load_existing(name)` and `name_edit`, which the window
  and its tests use.

**What the page does** (picture 2B; `Columns` makes it one column when narrow):

- **Reading as it is typed.** `form.READ_AFTER_MS` after the last key, the equations are read and the tables follow. A
  parameter that leaves the equations leaves the table, but its values are kept until the page is left, and come back
  with it. While an equation does not read, the tables stay as they were and its row says why.
- **Starts.** A number; "a whole number from … to …"; "any number from … to …".
- **A drive** is divided by: "the model's own scale", "a scale of its own" (its name, `f_scale` at first), or "an
  expression" (its scale's name, the expression, a unit for each input, `K` at first). `k_B` is known without typing it;
  any other constant an expression needs is typed in a table of its own, with its unit.
  A drive's unit is a choice that can be typed in; one the model's units cannot express is said under it.
- **Read as.** Each parameter is read "plain" or "on a log scale", with the line "This changes how the training reads the
  parameter. Draws stay even across the range."
- **A proposed range is said.** A new parameter opens at 1, from 0 to 2; a scale at half to twice its value. While one
  still holds its proposal, "Before you save" says so under Attention, naming it.
- **Before you save** says: the equations read, with their counts and which variable a recording measures; a trial of 100
  steps at the finest step stays finite, its starts drawn from a fixed seed; the time scale's upper limit is under
  `T_SCALE_TOP_S`; each other bounds file and each experiment that would no longer fit the equations, by name; which
  files a save writes.
- **Saving** writes the model through `save_user_model`. A new model also gets `experiments/default.json`
  (`experiments.default_experiment`); a save that renames the first variable writes it again if it is still PRISM's own
  text. A changed name saves a copy: the ranges shown, the cell, the units, and each experiment the copy can record, under
  the copy's name; the page says that other bounds files and plans stay with the original.
- **A used model** opens as saved, every field closed, with "Used by the training '…', so it stays as it is." Two
  buttons: **Save a copy…**, which asks for the name and opens the fields, and **Add ranges…**, which asks for a name,
  opens the ranges alone, and writes that one bounds file. No bounds file of a used model is ever overwritten.
- **A bounds file with less or more than the page shows.** A scale the file lacks is shown blank and "not in this file"; a
  bounds file that ranges a derived scale itself shows that scale in place of its inputs; a `drives` section is kept and
  the page says so. A value the model file does not hold is proposed as the middle of its range, and said.

- [ ] **Step 1: Write the failing tests of the draft** in `tests/test_model_draft.py`:
  - `test_the_hair_bundle_typed_in_equals_its_file`: a `Draft` filled by hand from the file's texts and
    `master_tier1.txt`'s ranges, saved and loaded: the same kernel text (`cuda_model`), compiled names in order, bounds
    values, units and constants in the cell's units.
  - `test_four_other_models_are_typed_saved_and_read`: one variable and no drive; two variables on the default drive
    scale; a force with its own scale; two drives.
  - `test_a_parameter_that_comes_back_keeps_its_values`
  - `test_a_proposed_range_is_said_until_it_is_changed`
  - `test_the_lines_name_what_no_longer_fits`: another bounds file, an experiment, after an equation changes.
  - `test_a_new_model_is_listed_at_step_1`: `set_models.trainable_models()` holds it after `save_draft`.
  - `test_a_copy_takes_its_experiments_and_leaves_the_original_alone`: the original's files byte for byte.
  - `test_a_used_model_gains_ranges_and_nothing_else`: one new file, every other one byte for byte.
  - `test_each_of_the_owners_bounds_files_opens`: `master`, `master_spont` and `master_tier1`, with the scales each has.
- [ ] **Step 2: Run them.** Expected: FAIL, no module `model_draft`.
- [ ] **Step 3: Implement `model_draft.py`**; run its tests. Expected: PASS.
- [ ] **Step 4: Commit:** `A model as the builder holds it: read, judged and saved without a window`
- [ ] **Step 5: Write the failing tests of the page** in `tests/test_builder_page.py`:
  - `test_the_parameters_follow_the_equations`: `mu*x - x^3` typed, one read later one row `mu`.
  - `test_typing_the_hair_bundle_on_the_page_gives_its_draft`: every field set through its control.
  - `test_a_refusal_stands_under_its_own_row`, `test_a_used_model_opens_closed_and_says_why`
  - `test_a_model_opened_after_a_used_one_is_open`, `test_a_save_is_refused_while_a_run_is_live`
  - `test_units_are_closed_while_other_files_are_in_them`: closed, naming how many files.
  - `test_no_control_is_cut_at_the_least_size`: no sideways scroll at the opening and the least size.
- [ ] **Step 6: Run them.** Expected: FAIL.
- [ ] **Step 7: Implement the page.** Tests in `test_user_models.py` that pin "Set variables", "Detect parameters",
  "Validate" or read-only opening go; the report names each and the new test that holds what it protected.
- [ ] **Step 8: Run** both new files, `tests/test_user_models.py`, `test_shell.py`, `test_nav_and_gating.py`,
  `test_refusals.py`, `test_typed_hair_bundle.py`. Expected: PASS.
- [ ] **Step 9: Draw** the page empty, with the hair bundle, used, and with an equation that does not read, at both sizes,
  light and dark, into the workspace's `stage-1/pics/`.
- [ ] **Step 10: Commit:** `The builder page: equations and parameters side by side, every part of a model`

---

### Task 5: The guide, for what stage 1 changed

**Files:** `docs/guide/recordings.md` (the four kinds of file; "Defining a model of your own"; the model file's
version), `window.md` (Your own models), `getting-started.md` (what the builder writes), `architecture.md` (the modules),
`rules-and-traps.md` (the builder's two rules, their new guards and tests), `command-line.md` (a file in either format),
`testing.md` (the new test files). Not the empty start itself, nor `retrain.md`: they are stage 3's.

- [ ] **Step 1:** Find every sentence Tasks 1 to 4 made untrue: search the guide for `.txt`, `units.txt`, `version 4`,
  `read-only`, `Open model builder`, `Validate`, `Detect`, `builder_view`, `half to twice`.
- [ ] **Step 2:** Rewrite them, with one example of each JSON file, taken from a real save.
- [ ] **Step 3: Run** `pytest tests/test_source_hygiene.py tests/test_docs.py`. Expected: PASS.
- [ ] **Step 4: Commit:** `Guide: typing and importing a model, and the JSON files`

---

## The controller's checks

- **Before Task 1:** `controller-checks.ps1` on the base (kernel digests, the 465 numbers, the collect count, the real
  store and `Resources/`), and the usage card. **After every task:** the same, all equal but the count; the usage card
  before each agent.
- **After Tasks 3 and 4:** the pages drawn and read by the controller, light and dark, at the opening and least sizes.
- **At the end:** the three-reader review, one fix wave and its re-read, then the fast gate alone on the final head
  through the workspace's copy of `fast_gate.ps1`; its time goes into `testing.md` and STATE's table together.

## Self-review

- **Spec, stage 1:** the builder page and drives, Task 4; scales and units, Tasks 2 and 4; whose ranges, Task 4; JSON and
  text, Task 1; a save drops nothing, Tasks 2 and 4; import and open the folder, Task 3; Delete, Task 3; decision 7,
  Tasks 3 and 4. Section 5's "typed equals its file" and the four other models' files, Task 4; their runs through the
  steps are stage 2's.
- **Names** used across tasks are the ones each Interfaces block gives.

## Calls this plan makes that the spec left open

- **One name for the ranges and the usual values** (`bounds/wide.json` with `cells/wide.json`). Cost: a cell more than
  needed.
- **A hand-edited file is told by a digest PRISM writes into its own files.** Cost: one odd line in each.
- **The units close once a model has other files in them.** Cost: a copy to make to change units late.
- **A copy takes the experiments, not the other bounds files or the plans.** Cost: those are copied by hand.
- **An import is also refused by a leftover folder of that name.** Cost: one folder to move first.
- **Records an earlier PRISM made do not lock a model.** Cost: none known; nothing can use them.
- **An older PRISM cannot read a model saved from now on** (version 5). An imported file stays as it is.
