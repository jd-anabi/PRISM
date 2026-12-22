# The empty start, stage 2: experiments, and any model through the steps — Implementation Plan

**Status:** approved by the owner on 22 December 2026 ("Approve the plan").

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (the leaner way: one Opus
> builder a task, two readers, Sonnet and Opus, a text-only task one Sonnet reader; the three-reader review once at the
> stage's end; one fix wave and its re-read; the fast gate on the stage's final head). Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** A person types an experiment into a form, and any typed model trains, is checked and infers in the window as
the hair bundle does, judged on sets of recordings PRISM makes from that experiment.

**Architecture:** The engine comes first: the experiment's own frame interval everywhere, and a prior's screen that
looks at every variable. Then the three check sets, made from the posterior's experiment in one module without torch,
with the learning bar that goes with them. The form follows, its logic without Qt as the builder's is; then the
window's words and lists. Last, four other models go through every step at a tiny size on the card.

**Tech Stack:** Python 3.12 (`.venv\Scripts\python.exe`), PySide6 6.9.3, torch 2.9.0, sympy, pint, pytest. No new
dependency.

**Spec:** `docs/superpowers/specs/2026-12-21-empty-start-design.md` (the authority). Section 4, "Stage 2", is this
plan's whole scope; sections 2, 5, 6 and 7 also bind. The picture is the workspace's `layouts/pics/s4.png` (3A). The
labels B, M and L are `audit-any-model.md`'s, in the workspace, where each fault is told with its file and line.

**Base:** this plan's commit. Scripts, logs and scratch stores live in the workspace
`.superpowers/sdd/2026-12-21-empty-start/`, never in the repository.

## Global Constraints

- **Protected code.** No edit, not even a comment, inside what `core/SBI/set_fit_state.py`'s `SET_FIT_CODE` names: among
  others the whole of `design_draws`, `set_simulation` and `cuda_model`, `experiments.subset_of`, and the parts of
  `drives`, `units`, `recordings` and `set_training` it lists. They may be called. If one must change, stop and ask.
- **The hair bundle's numbers stay.** The kernels' digests and the 465 numbers are the same after every task. A number
  that must change is named to the owner before it does.
- **The owner's files.** Nothing under `Resources/` is written, moved or deleted, by a test or by hand.
- **A pass never means less without saying so:** 0.69 is judged only where it was measured, and every page and record
  that shows a verdict says which bar it was held to.
- The three check sets keep their names (`spontaneous-pair`, `bench`, `largest`) and their places in the records.
- A record an earlier build of this version made still loads and reads as it did.
- Units are a length, a time and a force. Words on a page are plain: no field name of the code, no key of a file; a
  variable by its name, never "channel".
- Every knob an argument; every refusal a `Refusal` with a field key, classified in `core/gui/fields.py`,
  `core/tool/fields.py` and `core/plans.py`; nothing shippable cites the working record.
- One pytest process at a time; no source edit while one runs; commits on `main`, short messages.
- `CLAUDE.md` is not touched; a sentence this stage makes untrue is added to the workspace's `claude-md-lines.md`.

## Review Focus

1. **Frames that are not a short decimal:** 2,400 a second. The interval typed as `0.416667` ms in the form, then in
   the recordings table, is one interval, and a recording of it is accepted. (Tasks 1 and 3)
2. **A usual set the ranges do not hold:** a range narrowed after the set was typed, or a set of one recording. The form
   says so under the row; a check set is held inside the ranges and never refused by the family. (Tasks 2 and 3)
3. **An experiment changed after its training.** The checks read the posterior's own copy, so a set never changes under
   a posterior; the form refuses the change and offers a copy. (Tasks 2 and 3)
4. **A model never driven, and a drive in m/s.** No control offers a drive to the first; no word calls the second's
   amplitude newtons. (Task 4)
5. **A half-typed number,** as in the builder: the form's own reading never changes a field whose text is no number.
   (Task 3)

---

### Task 1: The experiment's frame interval, and a prior's screen for any model

**Files:**
- Modify: `core/cli.py` (`make_sim_config`), `core/gui/session.py`, `core/tool/config_args.py`, `core/tool/` (`prior`
  takes `--experiment`), `core/sim_config.py`, `core/SBI/set_prior.py`, `core/SBI/derived.py`,
  `core/artifacts/manifest.py`, `core/SBI/set_predictive.py`, `core/SBI/set_checks.py`, `core/experiments.py`
  (`bench_experiment`), `core/Helpers/labels.py`, `core/Helpers/model_draft.py` (the time scale's line)
- Create: `core/SBI/frame_steps.py` (without torch), `tests/test_any_model.py`

**Interfaces:**
- `cli.make_sim_config(..., frame_interval: float | None = None)`, in seconds; None is `DT_EXP_S`, today's 1 ms.
- `frame_steps.coarse_step(frame_interval, longest_time_scale) -> str`: the sentence when one frame is more than
  `COARSE_STEP = 0.1` of the model's longest time scale, else "". Both in seconds.
- `SimConfig.assumed_params` and `derived.uses_derived_f_scale` keep their names and read the model's entry points: a
  derived scale's inputs declared in K, whatever they are called.

**What changes:**
- **M1, B7.** Steps 1 and 2, every record and the command line take the interval of the experiment in use. The prior's
  screen steps as the training will. A prior screened at another interval than the experiment's is loaded, and said
  under Attention with both intervals.
- **The time scale's limit** on the builder page is judged at the longest interval of the model's experiments, 1 ms with
  none, and becomes Attention there, with the model store's own two refusals of it, and the page's trial
  steps at that interval; step 1 refuses it, under the
  ranges, once the experiment is known.
- **M4.** The screen keeps a candidate when every variable is finite at its end. The hair bundle's accepted candidates
  stay the same, bit for bit at a fixed seed; a test pins it.
- **M8.** The screen's grid is built from the step and the length asked for, with the numbers of today's grid wherever
  today's is long enough.
- **M7, M10, M14, B6** as the audit says: the reference tone without one of its own is 0.0633 of the frame rate's half
  (31.64 Hz at 1 ms, the same number); a table's interval is compared at `set_inference`'s tolerance and opens filled in
  with the experiment's.

- [ ] **Step 1: Write the failing tests** in `tests/test_any_model.py`:
  - `test_a_configuration_takes_the_experiments_frame_interval`: 10 ms gives `dt_exp` 10 in a model of ms, and
    `steady_idx` of a `t_scale` up to 5 s raises nothing.
  - `test_the_hair_bundles_configuration_is_what_it_was`: every number of it, at 1 ms, given or not.
  - `test_a_prior_is_screened_at_the_step_its_training_takes`
  - `test_a_model_whose_second_variable_alone_grows_is_screened_out`: `y` with rate `y`, not read by `x`.
  - `test_the_hair_bundles_screen_keeps_what_it_kept`: a fixed seed, 512 candidates, the same booleans.
  - `test_a_slow_model_is_screened_over_its_whole_length`: `t_scale` to 1.4 s, 1,000 units, not 86.
  - `test_a_temperature_is_what_the_model_declares`: an input named `Temp` in K is one; a parameter named `T` in no
    derived scale is not.
  - `test_the_reference_tone_follows_the_frames`: 31.64 Hz at 1 ms exactly; under half the frame rate at 50 ms.
  - `test_a_model_never_driven_has_no_drive_among_its_inputs`
  - `test_an_interval_of_no_short_decimal_is_typed_back`: `0.416667` ms for 1/2400 s, in `bench_experiment`.
  - `test_a_coarse_step_is_said`: at 0.5, not at the hair bundle's 0.025.
- [ ] **Step 2: Run them.** Expected: FAIL, `make_sim_config` takes no `frame_interval`.
- [ ] **Step 3: Implement**; run them, `test_typed_hair_bundle.py`, `test_set_prior.py`, `test_set_predictive.py`,
  `test_set_checks.py`, `test_tool.py`. Expected: PASS.
- [ ] **Step 4: Commit:** `The experiment's frame interval reaches the configuration, the prior and every record`, and
  `A prior's screen looks at every variable, over the whole length`

---

### Task 2: The check sets, made from the experiment, and the learning bar

**Files:**
- Create: `core/SBI/check_sets.py` (without torch), `tests/test_check_sets.py`
- Modify: `core/SBI/set_pass_rule.py`, `set_report.py`, `set_calibration.py`, `set_predictive.py`, `set_checks.py`,
  `local_map.py` (their records), `core/gui/panels/inference/infer_tab.py` and `validate_tab.py` (the sets with no
  posterior in use), `check_results.py`, `core/gui/check_readings.py`, `core/tool/sets.py`

**Interfaces:**
- `check_sets.NAMES = ("spontaneous-pair", "bench", "largest")`
- `check_sets.made(name, experiment) -> Experiment`: the set, named `name`, over the experiment's own ranges.
- `check_sets.equal(one, other) -> bool`: the same recordings under the same drives.
- `set_pass_rule.read_design(cfg, posterior, name)` keeps its signature: the file of that name, or its one twin, when it
  records the same variables over the same ranges at the same interval as `posterior.experiment`; for one of `NAMES`
  otherwise the made set; any other name as today.
- Every record that names a design keeps its whole text beside `name` and `sha256`, as `text`.
- A design's entry in the pass rule's record gains `same_as` (an earlier set's name, or None), and its `floor` gains
  `rule` (`"measured"`, `"learned"` or None) and `best` (`{"parameter", "narrowing"}`). A record without them reads as
  it does today.

**The sets.** The usual length is the longest of the usual set's recordings.
- `spontaneous-pair`: two spontaneous recordings of the usual length.
- `bench`: the experiment's own recordings, the usual set.
- `largest`: `S` spontaneous recordings, the most the ranges draw, lowered until one drive fits when a drive is drawn at
  all; then `C` drives, the most that fit in what is left at the fewest recordings each; each recorded as many times as
  still fits. Each recording has the longest length the ranges allow. The drives are single tones, spread evenly on a
  log scale over the frequency's range, both ends among them, at four figures, at the usual set's amplitude (the middle
  of the range with none), on the model's drives in turn.
- Each is held inside the ranges, so that the family never refuses it. When the ranges cannot hold a pair (one recording
  at most, or always a drive), the set is the nearest they hold, and its row says what it is.

**The bar.** 0.69 is judged on tier-1's twelve parameters at two spontaneous recordings of 10 s, as today. For any other
posterior the bar is judged at the usual set, or at the earlier set equal to it: it holds when the parameter that
narrowed most is at 0.9 or under of its starting range's spread. A narrowed posterior's is reported, not judged, as
today. The page gives every parameter's narrowing, and says: "No bar was measured for this model. It must have learned
something: at least one parameter's answers narrower than 0.9 of its range."

**An equal set** is not checked again by the pass rule: its entry names the earlier one and passes with it. It is still
offered to the step check, the map and the simulated cell. A posterior never driven
passes on its spontaneous sets, and the page says it was never checked on driven ones.

- [ ] **Step 1: Write the failing tests** in `tests/test_check_sets.py`:
  - `test_the_sets_made_from_development_are_todays_three_files`: the conditions and recordings of each file, the tones
    to four figures; and from `development-two`, its three twins'.
  - `test_every_made_set_lies_inside_its_ranges`: 200 families drawn at a fixed seed, each set through
    `set_calibration.design_of` with no refusal.
  - `test_a_file_over_other_ranges_is_not_read_as_the_set`; `test_a_file_over_the_same_is`
  - `test_a_set_equal_to_an_earlier_one_is_checked_once`: two spontaneous recordings only: one calibration, two entries.
  - `test_the_measured_bar_is_judged_where_it_was_measured`: tier-1 at the pair of 10 s; not at a pair of 5 s; not on
    eleven parameters.
  - `test_the_learning_bar_reads_the_parameter_that_narrowed_most`: 0.95 everywhere fails, one at 0.6 passes.
  - `test_a_record_made_before_reads_as_it_did`: a pass rule's record without the new keys, on the page.
  - `test_a_record_keeps_the_sets_text`: read back as the same experiment, for each kind that names a set.
  - `test_a_confirming_posterior_is_read_at_the_reports_own_set`: one variable fewer, the same recordings.
- [ ] **Step 2: Run them.** Expected: FAIL, no module `check_sets`.
- [ ] **Step 3: Implement**; run them and every suite that imports a module changed. Expected: PASS.
- [ ] **Step 4: Commit:** `The three check sets are made from the experiment a posterior was trained for`, and
  `A model 0.69 was not measured on must have learned something`

---

### Task 3: The experiment form

**Files:**
- Create: `core/Helpers/experiment_draft.py` (no Qt), `core/gui/screens/experiment_screen.py`,
  `tests/test_experiment_draft.py`, `tests/test_experiment_page.py`
- Modify: `core/gui/screens/models_screen.py` and `core/gui/panels/inference/config_tab.py` (the ways in),
  `core/SBI/set_models.py`, `core/Helpers/model_import.py`, `core/drives.py` (one new function), `core/artifacts/used.py`

**Interfaces:**
- Consumes: Task 2's `check_sets`; `experiments.read_experiment`, `experiment_text`; `design_draws.length_grid`,
  `draw_designs`.
- Produces, in `core.Helpers.experiment_draft`, as `model_draft` does: `ExperimentDraft`, `open_experiment(model, name)`,
  `new_experiment(model)`, `read_experiment_draft(draft) -> Reading`, `save_experiment_draft(draft) -> str`,
  `proposed_ranges(draft)`, and `sets_it_might_draw(experiment, seed) -> tuple` of three.
- `used.records_of_experiment(model, experiment) -> list`: the posteriors and kept trainings that hold the same
  experiment, by its text and not its file's name.
- `drives.one_unit(model, entry_points, words) -> str`: "" when they share one, else the sentence naming each.
- `set_models.typed_models() -> tuple` of `(name, why)`: every typed model, `why` "" when it can be trained.

**What the page does** (picture 3A; one column when narrow):

- **The usual set first:** a row of spontaneous recordings, and a row a drive: which drive (only when the model has two
  or more), its frequency, amplitude and unit, how many recordings, the length of each. Then the ranges.
- **The ranges are proposed from the usual set** as the spec's section 4 gives them, follow it while they are PRISM's own,
  and stay once typed. Lengths are never under 513 frames; frequencies stay under half the frame rate.
- **Rarely changed,** closed at first: tones at once, 1 to 2; phase, any; constant force, none; how often each variable
  is recorded, 1 for the first and 0.5 for any other.
- **Beside them,** three sets really drawn from the ranges by the training's own code at a seed, with **Draw again**, and
  the three sets the training will be checked on, from `check_sets.made`.
- **Before you save** gives the reader's and the trainer's refusals, each also under its row; drives of mixed
  units, which an import and step 1 refuse in the same words; a coarse step (Task 1); no measurement noise typed; and the file a save
  writes. The three check sets' names are refused.
- **A used experiment** opens as saved, closed, naming the training; **Save a copy…** alone opens it. A file that holds
  another kind of drive opens as saved and closed, and says which kind.
- **The ways in:** step 1, **Open** and **New…** beside the experiment's list; Your own models, **Experiments** on a
  model's row. **Back** returns to where the person came from, with the saved experiment chosen in step 1.
- **Step 1 lists every typed model.** One with no experiment that reads says so and offers **New experiment** (M13).
- Saving is refused while a run is live, and over a file PRISM did not write, as the builder's is.

- [ ] **Step 1: Write the failing tests of the draft:**
  - `test_development_typed_in_equals_its_file`: the same `Experiment` in every field but `about`; `development-two` too.
  - `test_the_ranges_proposed_from_the_usual_set`: 2 spontaneous and 2 at 31.64 Hz, 2e-12 N, 10 s, gives 0–8, 0–12, 1–6,
    1–32, 1–10 s, 3.164–316.4 Hz, 1e-13–6e-12 N; with no drive, no drive's range; 40 recordings raise the most to 40.
  - `test_a_range_typed_stays_and_one_proposed_follows`
  - `test_lengths_and_frequencies_a_training_can_read`: at 10 ms, 5.13 s at least and under 50 Hz.
  - `test_the_sets_drawn_are_the_trainings_own`: equal to `draw_designs` at that seed.
  - `test_drives_of_two_units_are_refused_and_named`; `test_the_three_names_are_refused`
  - `test_used_reads_the_experiments_text`: renamed on disk it is still used; edited it is not.
  - `test_an_experiment_of_steps_opens_closed`
  - `test_mixed_units_are_refused_by_the_form_an_import_and_step_1`: one sentence, three places.
- [ ] **Step 2: Run them, implement `experiment_draft.py`, run them.** Expected: FAIL, then PASS.
- [ ] **Step 3: Commit:** `An experiment as the form holds it: proposed, judged and saved without a window`
- [ ] **Step 4: Write the failing tests of the page:** by keys, every control of `development` set to its draft; a number
  half typed through a reading (`-`, `1e-`, `.`, `6,5`); a refusal under its own row; a used one closed; one opened after
  it open; a save refused while a run is live; the ways in and back; nothing cut at the opening and the least size.
- [ ] **Step 5: Run them, implement the page, run them,** with `test_shell.py`, `test_nav_and_gating.py`,
  `test_refusals.py`, `test_pages.py`, `test_applied_and_pending.py`. Expected: FAIL, then PASS.
- [ ] **Step 6: Draw** the page new, with `development`, with `development-two`, used and with a refusal, at both sizes,
  light and dark, into `stage-2/pics/`.
- [ ] **Step 7: Commit:** `The experiment form: the usual set, how far sets may differ, and three it might draw`

---

### Task 4: The window's steps, and the card test, for the model in use

**Files:**
- Modify: `core/gui/widgets/recording_groups.py`, `core/experiments.py` (`Tone`, `bench_experiment`),
  `core/gui/panels/inference/infer_tab.py`, `prior_tab.py`, `config_tab.py`, `core/gui/step_facts.py`,
  `check_catalogue.py`, `check_readings.py`, `core/gui/fields.py`, `core/gui/screens/home_screen.py`,
  `core/tool/sets.py` (`smoke_sets`), `core/gui/check_scratch.py`
- Test: `tests/test_any_model_window.py`

**Interfaces:**
- `experiments.Tone(frequency, amplitude, phase=0.0, entry_point=None)`; None is the family's only one.
- `smoke_sets(cfg, experiment, *, prior=None, seed=0, device="cuda", store)`; the command line's `sets smoke` takes
  `--model`, `--bounds` and `--experiment`, all three or none; none is today's hair bundle run.

**What changes:**
- **B3, M2.** A drive's row shows its own unit (`drives.given_in`); with two drives, which one; with none, no **Add a
  drive**. "Fill the table" leaves a drive the table cannot show, and says which.
- **M3, M5.** Steps 1 and 2 say a coarse step under Attention. The force scale's warning is decided by whether the
  experiment draws a drive.
- **M11.** Each sentence the audit lists says what is true of the model in use; a time measured on the hair bundle is
  given only for it.
- **Left from stage 1,** small ones of the builder page (its last review, `stage-1/fix-wave-rereview.md`, "New breakage"):
  a cell's starts, which no run reads, are neither named under Attention nor a reason to refuse a save; a blank drive row
  is nothing typed; a save that wrote nothing says so and not "Saved"; a text file an earlier PRISM wrote is not called "a
  file you wrote"; a scale under a comment is refused in its other two spellings; the test guard's three gaps; the lines
  over the usual width.
- **The card test** runs on the model, bounds and experiment in use, and at the made pair and usual set; for several
  variables it leaves out its narrowing round, and says so in the window and on the command line.

- [ ] **Step 1: Write the failing tests:** a model on the default drive scale shows `m/s` in the table and in every
  sentence of step 5; a model with no drive has no **Add a drive**; with two drives, tones on the second reach the
  observation's experiment on that drive; `test_no_page_names_the_hair_bundle_for_another_model`, which draws each step's
  page for a one-variable model and finds none of `hair`, `bundle`, `31.64`, `stereocilia`; the card test's stages for one
  variable and for two, with its stages stubbed.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement**; run them and the window's suites. Expected: PASS.
- [ ] **Step 4: Draw** each step's page for a one-variable model with no drive and for two drives, light and dark, into
  `stage-2/pics/`.
- [ ] **Step 5: Commit:** `Every step speaks of the model in use`, and `The card test runs on the model in use`

---

### Task 5: Four other models through every step, and the guide

**Files:**
- Create: `tests/test_four_models.py` (gpu-marked; a small file of the four models' texts beside it)
- Modify: `docs/guide/recordings.md` (the experiment form), `window.md`, `science.md` (the check sets and the bar),
  `architecture.md`, `rules-and-traps.md`, `command-line.md`, `testing.md`. Not the empty start, nor `retrain.md`.

**The four:** one variable with no drive, at 10 ms frames; two variables on the default drive scale; a force with its own
scale; two drives of one unit, at 1/2400 s frames. Each is typed through the drafts, not written by hand.

- [ ] **Step 1: Write the test**, one a model, on the card at the card test's sizes: save the model and its experiment,
  build the prior, train three passes, the pass rule at every set, an inference on simulated recordings written as files,
  the input use, and the narrowing round where it is offered; each record reads back, and each step's page shows it. It
  says nothing of calibration: no check has power at these sizes. Under 6 minutes in all, measured.
- [ ] **Step 2: Run it.** A fault it finds is mended in the task whose code it is in, with a test of its own.
- [ ] **Step 3: The guide.** Find every sentence Tasks 1 to 4 made untrue and rewrite it; one example of an experiment's
  file, from a real save.
- [ ] **Step 4: Run** `pytest tests/test_source_hygiene.py tests/test_docs.py`. Expected: PASS.
- [ ] **Step 5: Commit:** `Four other models go through every step on the card`, and
  `Guide: the experiment form, the check sets and the learning bar`

---

## The controller's checks

- **Before Task 1 and after every task:** `controller-checks.ps1`, all equal but the count; the usage card before each
  agent. After Task 2, the hair bundle's three made sets compared with its files by hand.
- **After Tasks 3 and 4:** the pages drawn and read by the controller, light and dark, at the opening and least sizes.
- **At the end:** the three-reader review, one fix wave and its re-read, then the fast gate alone on the final head; its
  time goes into `testing.md` and STATE's table together. Task 5's test adds its minutes to every gate from then on.

## Calls this plan makes that the spec left open

- **The usual length is the longest of the usual set's.** Cost if wrong: a pair longer than most of the recordings.
- **The largest set's recordings are as long as the ranges allow.** Cost: more memory in the checks of an experiment
  that allows 60 s.
- **A coarse step is said from a tenth of the longest time scale.** Cost: a line too early or too late; nothing stops.
- **Every record keeps the set's text, made or read from a file.** Cost: a few kilobytes a record.
- **A variable other than the first is recorded in half the sets.** Cost: a number the person changes.
- **The time scale's limit becomes Attention on the model's page.** It depends on the experiment, which may not exist
  yet. Cost: a model saved that step 1 then refuses.
- **The four models' test runs in the fast gate.** Cost: up to six minutes more a gate.
