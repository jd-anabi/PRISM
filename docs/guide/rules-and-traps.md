# Rules and traps

Checked against commit 752323ee.

This page is for whoever changes the code. It holds the rules the code keeps, each with where it is
enforced; the safety rules of a narrowing round, as a table, and of a set posterior's, as another;
and the traps: mistakes that once
failed without a word, grouped by subsystem, each with the guard that now stands in the way. Code is
cited by module and function name, a test as `tests/<file>.py::<name>`. The design is in
[Architecture](architecture.md), the reasons behind the science settings in
[The science behind the settings](science.md), every flag and refusal in
[The command-line tool](command-line.md) and every control in [The window](window.md); this page
links to them rather than repeating them.

## Rules the code keeps

**The model contract.** A model is its model file: `core.Models.user_model.parse_user_model` compiles
its texts into a `CompiledUserModel`, `core.Models.cuda_model` prints that as the fused simulator's
C, and `core.Models.stepping` evaluates the same expressions in torch as the kernel's reference
([The fused simulator](architecture.md#the-fused-simulator)).

- A parameter's column is its place in the model's own order (`CompiledUserModel.param_names`, the
  order its texts first name the parameters in), in the kernel and in the stepping alike; a box that
  lists the parameters in another order has its columns put in the model's order by name before
  anything is simulated (`UserPrior.columns`, `core.SBI.set_training.to_typed`).
- The first variable is the model's observable: the prior's stability screen keeps a candidate by
  it. An experiment's recorded channels are expressions of the model's variables
  ([An experiment's recordings](architecture.md#an-experiments-recordings)).
- The drive enters at the entry points the drifts name, or, for a model that declares none, after
  each variable's drift, as wide as the force-channel rule below says.
- The step is the caller's, never derived from times: a recording's record clock hands the
  settling's step and the recorded step ([The record clock](architecture.md#the-record-clock)). A
  recording takes the corrected step (stochastic Heun) for a model whose noise for no variable names
  that variable, directly or through the named intermediates it reads
  (`CompiledUserModel.self_dependent_noise`), and the plain Itô Euler–Maruyama step otherwise; the
  prior's stability screen takes the plain step for every model.

**The force-channel rule.** How wide a drive tensor must be is a property of the model's drift, not
of the drive a cell declares: a model's compiled definition's `n_drive_channels`, one per entry
point when it declares entry points, and otherwise one per state variable, each added after that
variable's drift. The
prior's stability screen on a typed model's own kernel (`core/SBI/set_prior.py`) hands no drive,
its recordings spontaneous; a driven recording's drive is built that wide (`core.drives`). Pinned by
`tests/test_user_models.py::test_a_model_without_entry_points_keeps_one_drive_channel_per_variable`,
`::test_a_model_with_entry_points_reads_its_drive_where_the_drifts_name_it` and
`tests/test_drives.py::test_a_drive_sums_its_components_and_divides_by_its_scale`.

**The bounds, cell and units files.** The bounds file declares which parameters are inferred, in
what order and over what box, and so the observation mode; a cell file holds values and initial
conditions only; the units file declares what the numbers mean and never converts them.
`SimConfig.inject_ground_truth` (`core.sim_config`) refuses a cell that lacks an inferred parameter the
bounds file declares, or puts one outside its box (field `cell`), and ignores and reports the values
the bounds file does not declare, so one cell serves several bounds files. Every inference command is
given its bounds file, and no run looks one up from a cell alone. The formats and the check are in
[Input files](recordings.md#input-files) and
[Which bounds file a cell is checked against](recordings.md#which-bounds-file-a-cell-is-checked-against).
Pinned by `tests/test_artifact_consistency.py::test_every_master_cell_injects_under_every_mode`.

**JSON or text, one name one file.** Each of the three is read as JSON or as text, told by its ending
(`core.Helpers.input_files` and `core.Helpers.file_manager`), and gives the same values either way. A
name that stands in both formats is refused wherever it is read, naming both
(`input_files.refuse_two_formats`, `named`), and PRISM writes over only a file it wrote that nobody
changed since, told by the digest each of its files ends with (`input_files.may_write`). Pinned by
`tests/test_input_files.py::test_the_hair_bundles_files_read_the_same_as_json`,
`::test_a_name_in_both_formats_is_refused_naming_both` and `::test_prism_overwrites_only_what_it_wrote`.

**Everything is non-dimensional.** Drift and noise are written without units. Physics enters only
through the rescale parameters `x_scale`, `t_scale` and `f_scale`, which are inferred with the rest,
not derived, apart from the two exceptions [Nondimensionalisation](science.md#nondimensionalisation)
lists. Nothing non-dimensionalises a value automatically, and a frequency is cycles per cell time
unit throughout, converted from hertz by `SimConfig.freq_si_to_cell` alone.

**Every setting is an argument, never a configuration edit.** The front ends pass every setting to
the stage, because assigning a `core.config` constant after the stages are imported changes nothing
they read ([Stages and compositions](architecture.md#stages-and-compositions) says why). The one
run setting the window writes into `core.config` is the memory limit, which the batch planner reads
through the module every time it plans; it is kept in Settings, under This computer, remembered for
the computer it was set on and applied as the program starts, and exactly one module of the window
assigns it (`core/gui/memory_limit.py`). It changes how a batch is split and never what is
simulated or any simulation set's identity. The variable `PRISM_VRAM_CEILING_GIB`, when it holds a
number, takes precedence over it, and what the window says is in force is the planner's own answer,
so a screen and a run cannot disagree; in a run of the tool only the variable sets it, the tool never
assigning the constant, which keeps `core/config.py`'s value (0)
([Memory planning](architecture.md#memory-planning-and-out-of-memory-recovery)). Pinned by
`tests/test_applied_and_pending.py::test_start_hands_the_averaged_training_every_setting_as_typed`,
`tests/test_settings_persistence.py::test_one_module_of_the_window_assigns_the_memory_limit` and
`tests/test_settings_persistence.py::test_the_limit_in_force_is_the_planners_own_answer_over_a_table_of_texts`.

**Every public entry works on a private copy of its configuration.** `core.runs.public_entry` hands
every public stage, composition and diagnostic `cfg.copy_for_run()`, so the caller's
configuration is unchanged whether the run succeeds, is refused or crashes. No stage mutates what it
is handed: a caller that
wants what a stage produced reads the record, or the `Loaded*` wrapper the stage returns. Pinned by
`tests/test_artifact_store.py::test_every_public_entry_leaves_the_callers_config_untouched` and
`tests/test_artifact_store.py::test_the_public_entries_carry_public_entry_and_nothing_else_does`.

**Every pre-spend refusal names its setting by a field key.** A bad input is refused before anything
is spent, as a `core.refusals.Refusal` whose `field`, when one setting is at fault, is a key
registered in `core.refusals.FIELDS`. The core's message names the setting in words and never a box,
tab, flag or button; each front end appends the control or flag that answers the key from its own
table (`core/gui/fields.py`, and `FLAG` in `core/tool/fields.py`). A programming error is a plain
exception, never a refusal. Known gaps, which are not the rule, include:

- a store lookup's error for a reference that resolves to no record carries no field in the loaders
  (`core.artifacts.store.ArtifactStore.load_prior`, `load_calibration`, `load_inference`,
  `load_diagnostic`) and in `get`, `path` and `rename`;
  `set_note`, `delete` and `read_log` name the field `artifact`;
- a units-file refusal carries the field `units`, which no flag answers;
- the key of a run plan, `plan`, maps to no flag in the tool's table: the tool reads no plan, so it
  is never a refusal of the tool's. A rebuilt step names the row for
  every key it can receive, and a plan's own problems are told in the reader's sentences with their
  line (`core.plans.PlanRefusal`);
- `experiment`, the key of an experiment file's refusals and of what a model cannot take of one when
  its recordings are simulated, and the keys of a training and an inference on sets of recordings
  (the rows of a pass and of the validation, the two frames budgets, the passes, the wall-clock
  budget, the statistic sets, the learned part, the count of trainings an average is trained from,
  the finished training of one to continue after, and the five of a bench recording) map to the flags
  of the tool's [sets](command-line.md#sets) family (`core/tool/fields.py`) and, in the window's table
  (`core/gui/fields.py`), to the controls of the steps that take them: the experiment and the
  statistic sets to step 1's rows, the training's sizes to the Training step's and the Narrowing
  round step's, the bench recordings to the rows of step 5's table, the finished training to
  continue after to the kept trainings' lists. The two frames budgets, which the card measures for
  each training, and the predictive check's sizes, which only the command line sets, map to no
  control of the window, so a refusal under one names no row.

How the tool prints each is in [Exit codes](command-line.md#exit-codes). A key whose last raiser goes
leaves the four tables that hold it (the registry, the tool's flags, the window's controls and the
plans' table) in the same change. Pinned by
`tests/test_refusals.py::test_every_field_key_has_a_flag_and_every_key_literal_under_core_is_registered`,
`tests/test_nav_and_gating.py::test_every_field_key_has_a_window_control_and_the_fix_sentences_name_it`,
`tests/test_refusals.py::test_every_registered_key_is_raised_or_read_by_surviving_code`
and `tests/test_refusals.py::test_every_domain_error_is_a_refusal_and_carries_a_field`.

**A narrowed parent is refused around another observation, with no escape hatch.**
A set narrowing round ([sets round](command-line.md#sets-round)) refuses a narrowed parent posterior
with any observation but its own, before the region is drawn, and no acceptance answers it: a narrowed posterior is valid only
near its own observation, so a region drawn from it anywhere else is drawn where its flow
extrapolates. Draw the round around the parent's own observation, or start from an amortized
posterior. Pinned with the observation-digest rule
([Narrowing-round safety rules for a set posterior](#narrowing-round-safety-rules-for-a-set-posterior)).

**A persisted value that defines what is measured is compared with `core/config.py` before the
spend.** A remembered preference is harmless; a remembered measurement definition outlives the change
to `core/config.py` that retired it, which once cost a multi-day run
([What the window remembers](window.md#what-the-window-remembers)). So the inference steps remember
selections (the model and the experiment for training, the bounds file, the pickers of saved records,
the cell file with its model, the mode, the recordings' files, their drives' kinds and frequencies
and the variables they record, the design, the training budget and the narrowing round's) and no
science setting: every
science setting opens at `core/config.py` on every launch (step 1's statistic sets at the generic
numbers whole and the learned part, with the numbers between variables for an experiment of
several), the recordings' amplitudes open blank at every launch, and so does every frame interval where
files are put back, the box of every recording's opening at the interval the posterior in use was
trained for only while the table holds no file, a plan fills a
form only when asked and only its name and time are remembered, as a hint, a consent is answered by
the session that runs. A setting persisted in future that defines the measurement needs a comparison
with `core/config.py` before the first simulation, as the earlier design's chi band and drive had.
Pinned by
`tests/test_settings_persistence.py::test_science_knobs_open_at_config_and_are_not_written`,
`tests/test_settings_persistence.py::test_the_config_tab_science_knobs_open_at_config_and_are_not_written`,
`tests/test_nav_and_gating.py::test_amplitudes_and_frame_intervals_open_blank_and_are_never_written`
and `tests/test_settings_persistence.py::test_the_written_keys_are_exactly_the_remembered_table`.

**A pre-flight reads its configuration from the same place as the run it clears.** Smoke runs that
built their configuration from `core/config.py` were once green while the window, restoring its own
saved band, was about to train on another: no measurement of a pre-flight can reveal that. So both
front ends build their configuration through `core.cli.make_sim_config` (the window through
`core.gui.session.ConfigDraft`, the tool through `core.tool.config_args.make_cfg`), the checks of a
run live on the stages both call, and `sets smoke` runs the same stages.

**The comment policy.** A comment states its reason in words, and cites functions, not line
numbers; nothing scans for line numbers, and some comments still carry them. It cites no planning
or working document, nor any label one of them coined, and that half is enforced:
`tests/test_source_hygiene.py::test_no_scanned_file_cites_a_working_document` reads the comments
and strings under `core/` and `tests/`, the root `conftest.py`, `README.md`, `requirements.txt`,
`pyproject.toml`, `uv.lock`, `.python-version`, `pytest.ini`, `run.bat`, `run.sh` and every page of
this guide, and
`tests/test_source_hygiene.py::test_no_test_name_carries_a_process_label` the test names. A
legitimate token shaped like a label goes on the scan's allowlist in the commit that introduces it.
Compress a comment, but never delete a measured number, a note that something was tried and
regressed, an ordering requirement, or a note that something looks removable and is not: each exists
because something died without it. Several tests read the parsed source and the order of the calls
inside a function, so a rename or a reordering can fail them by design, and a test that pins an
order asserts the order, never that two calls are neighbours
([Writing tests](testing.md#writing-tests)).

## Narrowing-round safety rules for a set posterior

A set posterior's narrowing round (`core.SBI.set_rounds.round_sets`,
[sets round](command-line.md#sets-round)) keeps nine rules, which the earlier design's narrowing round
kept before it ([Narrowing rounds](science.md#narrowing-rounds)), on a path of its own, with no
rotation: its region is cut along the parent's own principal axes
([Narrowing a set posterior](science.md#narrowing-a-set-posterior)). This table says how the set path
keeps each rule, where it is enforced and the test that pins it.

| rule | as the set path keeps it | where it is enforced | the test that pins it |
|---|---|---|---|
| **The truncated-prior rule** | the round's rows, and its flow's z-scoring, are drawn from the prior restricted to the region, nothing reweighted | `core.SBI.set_training.RegionPrior`: the base prior's log density inside the region and −∞ outside, drawn by rejection, holding no history, so a resumed round draws what the round that never stopped drew; `set_training.RowDraws` draws its z-scoring and every row from it when it is given a region; `set_training.trained_posterior` refuses, before any row is drawn to train on, a region that keeps none of the prior, too little of it for the rejection's most rounds to be expected to draw the z-scoring's rows, or too little inside the fine-step guard | `tests/test_set_training.py::test_the_truncated_prior_is_the_base_density_inside_and_minus_inf_outside`; `tests/test_set_training.py::test_every_row_lies_inside_the_region_redrawn_rows_included`; `tests/test_set_rounds.py::test_a_round_refuses_a_region_it_cannot_draw_its_rows_from_before_any_spend` |
| **The observation-digest rule** | a region is drawn around a stored observation `sets infer` wrote, its draws seeded from the observation's digest; a narrowed parent around another observation is refused | `set_rounds.region_of` reads the observation's record, which `core.SBI.set_inference.load_set_observation` checks against its digest; `round_sets` refuses a narrowed parent whose region was drawn around another digest; the record names the observation among its parents and its digest among its fingerprints; `core.SBI.set_records.load_set_posterior` refuses a region whose parent is not its record's | `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend` (the narrowed parent around another observation); `tests/test_set_rounds.py::test_a_narrowed_set_posterior_loads_only_with_accept_truncated` |
| **The narrowed-model rule** | a narrowed set posterior's record says `amortized: false`; it loads only with the consent to read a narrowed posterior, reads another observation only with the consent to read one, and never reads another design, nor recordings of other variables than its round's | `set_records.write_set_posterior` (the flag and the region); `set_records.load_set_posterior` (refused without `Accept(truncated=True)`); `set_inference.narrowed_reading`, run by `infer_sets`, by `infer_cell_sets` and by `core.SBI.set_predictive.predictive_check_sets` on a recorded observation (another observation refused without `Accept(other_observation=True)`, another design, and other variables, refused whatever is accepted, `set_inference.refuse_another_design`); `core.SBI.set_calibration.design_of` (both refused for a check); each consent recorded in the reading's `results.accepted` | `tests/test_set_rounds.py::test_a_narrowed_set_posterior_loads_only_with_accept_truncated`; `tests/test_set_inference.py::test_a_narrowed_set_posterior_reads_another_observation_only_with_accept_other_observation_and_records_it`; `tests/test_set_inference.py::test_a_narrowed_set_posterior_never_reads_another_design`; `tests/test_set_rounds.py::test_a_narrowed_posterior_of_several_variables_reads_its_rounds_variables_alone`; `tests/test_set_predictive.py::test_a_narrowed_posterior_reads_a_recorded_observation_as_an_inference_does`; `tests/test_tool.py::test_the_sets_consents_reach_the_loader_and_the_stage_only_when_given` |
| **The eigenbasis rule** | the region is cut along the parent's own principal axes in the coordinates its flow was trained in, the best constrained first, the rest left full width | `set_rounds.principal_region`: the draws' covariance, its eigenvectors in ascending variance, each made to point where its largest entry is positive, intervals on the first K only; `round_sets` refuses more directions than the box's parameters | `tests/test_set_rounds.py::test_the_axes_are_the_draws_principal_axes_in_the_parents_coordinates`; `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend` |
| **The unweighted-draws rule** | the region comes from 20,000 unweighted draws of the parent, a draw that is not finite left out and counted | `set_rounds.drawn_at`, seeded from the observation's digest, the level, the count of directions and the number of draws; `set_rounds.principal_region` takes per-direction quantiles, with no ranking step | `tests/test_set_rounds.py::test_the_axes_are_the_draws_principal_axes_in_the_parents_coordinates` (the same draws from the same digest) |
| **The generous-region rule** | a 99.9 % region by default, below 0.99 warned, and the truth's place and the share of the prior kept recorded | `truncate.DEFAULT_HPD`; `round_sets` refuses a level outside (0, 1), warns below 0.99 and, for an observation whose record holds the truth it was simulated from, records its place along each direction narrowed (`set_rounds.SetRegion.containment`) in the posterior's `training.round.truth`, warning of each direction it lies outside; `set_training.trained_posterior` logs and records the share of the prior the region keeps (`training.round.prior_kept`) | `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend`; `tests/test_set_rounds.py::test_round_sets_warns_below_0_99`; `tests/test_set_rounds.py::test_a_round_reports_whether_the_truth_lies_inside_each_direction`; `tests/test_set_rounds.py::test_a_tiny_round_runs_on_the_card` (the shares recorded) |
| **The cost-on-screen rule** | the round's cost is logged before anything is simulated, and the window's Narrowing round step says it before the press | `set_training.trained_posterior` logs the round's line (its rows a pass, its validation rows, its most passes, its budget in minutes and its seed), the share of the prior the region keeps and the set trainer's batch line before any row is drawn to train on; the Narrowing round step's "Before you start" (`core.gui.step_facts.round_facts`) says what the round uses, its trainings and their total time on the card, a level under 0.99, that the posterior made replaces the one in use, and the memory limit | structural, no dedicated test |
| **The region-carries-its-basis rule** | the region records the parent's axes, its z-scoring and its id, the observation's digest, the design, for a parent of several variables those the observation records, and the prior's fingerprint; a round reuses them and never recomputes them; no direction is skipped, since a row past the guard is drawn again whole | `set_rounds.SetRegion` (its body in the record, `as_body` and `from_body`); `SetRegion.check_basis` (another parent, or another z-scoring, bit for bit, refused); `round_sets` refuses a parent of another prior, and a resumed round, or a round of an average continued after its last finished training, of another level, count of directions or observation, or one whose finished trainings were narrowed around another observation record (`set_average.refuse_another_observation`, the comparison the round's average makes); the region's digest in the kept training's identity (`set_training.fit_identity`), so a kept round resumes in its own region alone; a kept round is resumed only as a round, and a kept training of the family only as a training (`set_training.trained_posterior`, `round_sets`); `set_training.RowDraws` draws a row past the guard again whole | `tests/test_set_rounds.py::test_a_region_is_refused_in_another_basis`; `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend` (another prior); `tests/test_set_rounds.py::test_a_kept_round_resumes_only_as_a_round_and_a_kept_training_only_as_one`; `tests/test_set_rounds.py::test_a_round_continuation_that_cannot_be_made_is_refused_before_anything_is_trained`; `tests/test_set_rounds.py::test_a_round_continued_or_resumed_with_another_observation_record_is_refused_before_any_training`; `tests/test_set_rounds.py::test_a_kept_round_stopped_after_a_pass_resumes_to_its_end` (on the card); `tests/test_set_training.py::test_every_row_lies_inside_the_region_redrawn_rows_included` |
| **The calibrate-on-the-region rule** | a narrowed posterior's calibration, predictive check, step check and input use draw their truths from the region, at the round's design and with its variables | `set_calibration.row_draws` hands `RowDraws` the posterior's region and its round's design (`set_rounds.designs_at`), for the calibration's and the predictive check's truths at a design, the step check's at half the step and the input use's rows; `set_calibration.design_of` refuses another design; `set_calibration.drawn_inside` refuses, under the posterior, a region its truths or rows cannot be drawn inside | `tests/test_set_rounds.py::test_a_calibration_of_a_narrowed_posterior_draws_its_truths_inside_the_region`; `tests/test_set_rounds.py::test_a_checks_region_it_cannot_draw_from_is_refused_under_a_flag_its_mode_takes` |

**A round of an average.** An averaged parent is narrowed as one posterior: its region is drawn
once, from the average's draws, in its first member's coordinates, and as many trainings as it has
members are trained in that one region, each from its own seed, then averaged into a narrowed
average. Each rule above holds for each of its trainings, and three more hold the round together:
every training of one round is narrowed in the same region, around the same observation record (a
continuation after the last finished training reads the region from that training's record and
never draws it again, and a finished training narrowed in another region or around another record of
the observation is refused, `set_average.refuse_another_observation`); the narrowed average is read
only with the consent to read a narrowed posterior, which its record names among its members'
(`accepted: ["truncated"]` among its `averaged`); and a kept training of a round of an average is
resumed, and the round continued, only as a round (`sets round --resume-fit`, `--continue-after`),
never as a training of the family. Pinned by
`tests/test_set_rounds.py::test_a_round_continuation_that_cannot_be_made_is_refused_before_anything_is_trained`
and
`tests/test_set_rounds.py::test_a_round_continued_or_resumed_with_another_observation_record_is_refused_before_any_training`.
In the window, the Narrowing round step trains as many trainings as the posterior in use averages
("Trainings: 3, as the posterior in use"), never typed, and lists a round of an average stopped
between two trainings with **Continue**.

As for the earlier design's rounds, nothing keeps a rate of truths outside the region across rounds, and a round
around a bench recording has no truth to check.

## Traps

Each trap is one rule, the silent failure it prevents, and the guard that now stands in the way,
cited by module and function. Where nothing guards it, the trap says "No guard". The design around
each group is on the page linked at its head.

### The window: threads, figures and paths

How `core/gui/` runs a stage off the GUI thread is in [The window](architecture.md#the-window).

- **Keep a worker's reference until it finishes.** Otherwise Qt drops the worker's queued result and
  `finished` signals and the run never ends. Guard: the run controller
  (`core.gui.run.controller.RunController.dispatch`), which keeps the run's worker, with auto-delete
  off, until the run has ended and its signals have been heard; never start a raw `Worker` outside
  it.
- **Never paint a figure built on a worker.** Painting one in a live canvas deadlocks on
  matplotlib's global lock, with no traceback. Guard: `base_panel._png_fig_sink`, which renders each
  figure to PNG on the worker.
- **Force the Agg backend first.** Under Agg a stray `plt.show()` in a stage is a no-op, which is
  what makes a stage safe to run on a worker thread. Guard: each entry module calls
  `matplotlib.use("Agg")` before any module that draws is imported, `core.__main__` before its first
  `core` import and `core.gui.__main__.main` before it imports the window (`core.gui.app`); do not
  move either line. The first place is pinned by
  `tests/test_tool.py::test_the_tool_reads_no_environment_and_writes_no_knob`, the second by
  `tests/test_shell.py::test_the_windows_entry_draws_with_agg_before_it_imports_the_window`,
  and `tests/test_figures.py::test_nothing_changes_the_figure_settings_but_the_windows_theme_as_it_starts`
  holds these two calls as the only ones.
- **One run in the whole window.** A run redirects `sys.stdout` and `sys.stderr` for the whole
  process, so two at once would corrupt both. Guard: the process has one run controller
  (`core.gui.run.controller.controller()`), which starts nothing while a run is live, and the
  `_REDIRECT` lock in `core.gui.streams` declines a second redirect with a warning
  ([One run at a time](window.md#one-run-at-a-time)). Pinned by
  `tests/test_run_states.py::test_one_run_at_a_time_in_the_whole_program`.
- **Save a figure with `visualizers.save_figure`, never `savefig`.** matplotlib bakes artist colours
  when a figure is built but reads the saved background when it is saved, so a change of its settings
  between the two splits one figure across two palettes; when the window rewrote them at every change
  of appearance, a long run that straddled one saved unreadable figures. Nothing changes them during
  a run now: the window writes its figure settings once, as the application is built, and the tool
  writes none. Guard: `core.Helpers.visualizers.save_figure` pins the save to the figure's own
  colours, for anything that ever changes them.
  Pinned by `tests/test_figures.py::test_a_theme_flip_between_build_and_save_cannot_split_a_figure`.
- **Drop and report non-finite draws before a quantile.** `torch.quantile` spreads one non-finite
  entry across the whole reduction and refuses an input over 2**24 elements; one divergent draw in a
  thousand once erased a predictive band with no message. Guard: the predictive check on sets of
  recordings (`core.SBI.set_predictive`) judges and bands only the draws all of whose numbers are
  finite, counts those it leaves out (`judged`), and takes the band's quantiles in chunks under the
  size limit (`_band`). Report the count: it is a finding about the posterior. Pinned by
  `tests/test_set_predictive.py::test_a_draw_or_a_statistic_that_is_not_finite_is_left_out_and_counted`.
- **Detach a pop-out figure from pyplot and import the Qt backend lazily.** Unpickling a figure
  registers it with pyplot again, where it leaks and `Worker.run`'s `plt.close("all")` tears it down
  under the viewer. Guard: `core.gui.widgets.figure_window.build_interactive_window` destroys what
  the unpickle registered; `InteractiveFigureWindow.__init__` imports the Qt canvas only when a
  figure pops out, so headless tests never pull it in (never call `plt.show()` or
  `matplotlib.use()` there); and `FigureStack._windows` holds each pop-out, or it is collected as
  soon as it is shown. Pinned by
  `tests/test_figures.py::test_pop_out_of_a_pickle_builds_a_qtagg_canvas_and_keeps_pyplot_clean`.
- **Inputs live in per-model folders.** A picker left on another model's folder offers the wrong
  files. Guard: `ArtifactPicker.repoint`, called whenever a picker's model changes; records are
  listed by the store, not by folder.

- **A library's helper processes have no streams when PRISM has no console.** joblib's helpers turn a crash reporter
  on as they start, which needs an error stream: started from `pythonw`, as the launchers start the window, each ended
  at once, and a prior of the usual size failed at its clusters with "A worker process managed by the executor was
  unexpectedly terminated", while every start from a console, the suites' among them, was fine. Its variable
  `PYTHONFAULTHANDLER` is no remedy: the helpers end sooner. Guard: a library that shares work out by joblib is called
  inside `core.helper_processes.with_streams()`
  (`tests/test_helper_processes.py::test_work_shared_out_from_a_program_with_no_console_comes_back`).

### Progress and stopping

The design is in [The window](architecture.md#the-window); these are the rules it depends on.

- **Classify each chunk tqdm writes; never scan for line ends.** A line-based reader turned every
  redraw of a nested bar into a log line. Guard: `core.gui.vt.StreamRouter.feed`, which places a
  paint by the up-move that follows it, reads a bare `"\r"` as row 0, and leaves a bare `"\n"` to
  later evidence; `StreamRouter._settle_closing` resolves a `close(leave=True)`, which is otherwise
  byte-identical to a move down and leaves a finished bar pegged at 100 %.
- **Never give the redirected stream a `fileno()` or an `encoding`.** tqdm probes for both, and
  finding them changes the width and the glyphs of the frames `vt` parses. No guard: the invariant
  is stated on `core.gui.streams._SignalStream`.
- **The 15 Hz pump is load-bearing.** tqdm's `set_description` and `reset` redraw with no time gate,
  and the prior sweeps call both every iteration; unthrottled, the redraws flood the GUI's event
  queue. Guard: `streams._Pump` publishes at `PUMP_HZ`, and its final publish runs on its own thread
  (`_Pump.stop`), since from the GUI thread it would jump ahead of queued ticks and scramble the log.
- **Key rows by tqdm position, never by description.** The prior sweeps rewrite their description
  with a live counter, so a description-keyed map would mint a row per iteration. Guard:
  `StreamRouter._key`.
- **A run is measured by the live row with the largest total above 1.** The outermost bar wraps a
  single step, and a deeper bar of a few steps would sweep the run's count through them every few
  seconds. Guard: `core.gui.run.model.driving_row`. Pinned by
  `tests/test_vt_progress.py::test_the_row_that_drives_is_the_largest_non_degenerate_total`.
- **Whether a run spent anything is told by its stages and the store alone.** A refusal made once
  something is spent ends the run as failed and keeps its files; one made before is no run. Guard:
  `RunController._spent` reads a stage after the run's first begun (`RunModel.began_after_first`) or a
  record of a kind the run writes made since its start, and nothing else. `vt.parse_rate` still
  inverts tqdm's `s/it`, though nothing acts on the rate now. Pinned by
  `tests/test_run_states.py::test_a_refusal_after_something_was_spent_ends_the_run_as_failed` and
  `tests/test_run_states.py::test_whether_something_was_spent_is_told_by_the_stages_and_the_records_alone`.
- **Reset tqdm's lock after a cancel.** tqdm's `refresh()` releases its write lock by hand, so a
  cancel raised inside a redraw leaks it and the next bar deadlocks. Guard: `redirect_streams` calls
  `streams.reset_tqdm_lock` when the token fired. Pinned by
  `tests/test_worker_dispatch.py::test_cancel_token_latches_and_leaves_tqdm_usable`.
- **Keep tqdm's monitor off.** A stop raised inside a redraw abandons tqdm's lock, and a monitor
  that wakes between the stop and the reset would wait on it for good; tqdm's exit handler joins the
  monitor, so the process would hang at exit: the suite's, and a closed window's, which would stay
  alive, unseen. Guard:
  `core.gui.streams` sets `tqdm.std.tqdm.monitor_interval` to 0 when it is imported, before any bar
  is made. Pinned by
  `tests/test_worker_dispatch.py::test_tqdm_monitor_is_off_once_the_streams_module_is_imported` and
  `tests/test_worker_dispatch.py::test_a_run_stopped_inside_a_redraw_lets_the_process_end`.
- **Raise the cancel only on the owner thread, and never swallow it.** The window's own thread also
  writes to the stream, as tqdm's monitor thread did before it was turned off; consuming the token
  there would raise where nothing catches it and lose the cancel. Guard: `CancelToken.check` raises
  only on the thread `arm()` recorded. `WorkerCancelled` derives from `BaseException` so that it
  passes every `except Exception`; never catch it and carry on: a handler that must see a cancel
  catches `BaseException` and re-raises.
  Pinned by
  `tests/test_worker_dispatch.py::test_cancel_is_not_consumed_by_a_non_worker_thread` and
  `tests/test_worker_dispatch.py::test_worker_cancelled_passes_through_except_exception`.

### Settings persistence and the inference screen

What the window remembers, and why, is in
[What the window remembers](window.md#what-the-window-remembers); the steps and their gates are in
[The Parameter inference steps](window.md#the-parameter-inference-steps).

- **The restore order.** A picker's saved key re-applied before its folder is rescanned is wiped by
  the rescan. Guard: `ArtifactPicker.repoint` points, rescans, then re-applies.
- **A picker's key is its relative path, restored with a missing-item guard.** An index shifts as
  files are added, and restoring a vanished entry would blank the combo. Guard: `ArtifactPicker.key`
  and `ArtifactPicker.restore_key`. Pinned by
  `tests/test_settings_persistence.py::test_missing_picker_key_restores_to_default_not_blank`.
- **The gating table, narrowing round included.** Checks and the narrowing round gate on the prior
  loaded in step 2, Prior, never on the drive prior
  ([The Parameter inference steps](window.md#the-parameter-inference-steps) says why). Guard:
  `InferenceScreen.refresh_gates`, re-run after every stage, and each page's own reading, which says
  what its start waits for under "Before you start" (the narrowing round's observation among it).
  Pinned by
  `tests/test_nav_and_gating.py::test_every_step_opens_and_its_state_follows_the_session` (the checks
  become startable on the inference prior alone); the guard itself, that `refresh_gates` works out
  each step's gate once and says the new states once, is
  `tests/test_step_chain.py::test_refresh_gates_says_the_new_states_once_and_the_rail_and_home_hear_them`.
- **A new draft replaces the session; installing a configuration edits it.** Mixing them up discards
  the session's prior, posterior and observation, or the draft in the middle of a stage.
  `InferenceScreen.new_draft` replaces the session, because another model or unit system invalidates
  every record it holds; step 2's configuration comes into use with its prior, in place, through
  `take_prior`. Guard: step 1
  asks before a new draft
  releases anything ([The dialogs](window.md#the-dialogs)). Pinned by
  `tests/test_nav_and_gating.py::test_apply_confirms_before_it_discards_the_session`.
- **Pickers follow the built configuration's model.** A picker on the wrong model's folder offers
  cells or bounds for another parameter set. Guard: `InferPanel.read_disk` repoints the cell picker,
  and `PriorPanel.on_draft_set` the bounds picker. Pinned by
  `tests/test_nav_and_gating.py::test_inference_pickers_repoint_from_draft_and_config`.
- **A typed model's prior is screened on its own kernel, each parameter by its name.** The earlier
  design's prior stage screened a box with the earlier simulator, which hands its model the box's columns by their
  place, so a prior it made for the built-in model whose parameters the typed 3D model shares, over
  the typed model's own bounds files, which list the same parameters in another order, screened every
  candidate with the parameters in the wrong places, and refused nothing. Guard: the Prior step and
  the command line's `prior` build a typed model's prior on the model's own kernel
  (`core.SBI.set_prior.build_set_prior`), which hands each candidate's columns to the kernel by name
  and refuses a bounds file of another model's folder; a set training takes only a prior whose record
  marks that screen (`core.SBI.set_records.load_training_prior`), and refuses one an earlier PRISM
  made as one this PRISM cannot read (`core.artifacts.earlier`). Pinned by
  `tests/test_set_prior.py::test_the_screen_takes_each_parameter_by_its_name_whatever_the_files_order`
  and `tests/test_set_training.py::test_a_prior_an_earlier_prism_made_is_refused_as_one_this_prism_cannot_read`.
- **Hand entry edits numbers, never the schema.** Parameter names and order belong to the model and
  bind by position. Guard: the bounds grid always loads from the selected file
  (`core.gui.widgets.param_grid`) and is never persisted.
- **The control lock covers every panel.** A model changed on a sibling step mid-run would repoint
  pickers and re-seed inputs under the running worker. Guard: the run controller calls
  `set_controls_enabled(False)` on every panel in `RunHost._instances` at a run's start and frees
  them at its end (`core.gui.run.controller.RunController.dispatch`), and a part built while a run is
  live comes up locked (`MainWindow._wire`). Pinned by
  `tests/test_run_states.py::test_a_part_built_during_a_run_asks_the_controller_and_comes_up_locked`.
- **Nothing computes or reads beside a live run.** A rebuilt step reads the saved records, the
  history and the card only when it is shown, after a pause in typing, at a run's end, on a store
  change, on "Check again" and at the press; its constructor reads nothing and starts no timer, a
  step first opened during a run reads nothing until the run ends. Settings reads the card's free
  memory only when its button is pressed, on a thread of its own, whose answer comes back by a plain
  list and a timer, never by a signal of an object that may be gone. Two openings are the
  exceptions, because a person opens them: Home reads the run histories and each kind's
  manifests, and Records lists the kind on show. Guard: `StepPage`'s `read_facts`, `read_soon` and the
  `stale` mark. Pinned by
  `tests/test_pages.py::test_a_page_is_built_with_no_reading_and_no_running_timer`,
  `tests/test_pages.py::test_no_reading_happens_between_a_runs_start_and_its_end` and
  `tests/test_shell.py::test_a_first_opening_during_a_run_reads_nothing_and_reads_at_its_end`.
- **A record comes into use only when its run has returned it.** A slot of the session
  (the prior, the posterior, the configuration) written before the run returns would leave a
  half-built session when the run fails, is stopped or is taken back. Guard: the one way a record
  comes in is `InferenceScreen.take_prior`, `take_posterior` and `take_observation`, called from a
  run's result, never
  from its start; `new_draft`, step 1's Apply, runs nothing and replaces the session. Pinned by
  `tests/test_applied_and_pending.py::test_a_build_that_ends_any_way_but_well_leaves_what_was_held` and
  `tests/test_applied_and_pending.py::test_a_training_that_ends_any_way_but_well_leaves_what_was_held`.
- **A rebuilt page asks through the one shared dialog, and a test cannot stall on a box.** A rebuilt
  page asks, tells and refuses through `core.gui.widgets.ask` alone and keeps no message box of the
  toolkit's own, and Your own models does as a rebuilt page does. Records still uses instances of the
  toolkit's message box. Guard: the session fixture `_no_modal_dialogs` records every message box and every
  question with its words and answers each at once with no button, the safe answer, so an unexpected
  one cannot stall a run. A test reads what was asked with `tests/_dialogs.asked()`. Pinned by
  `tests/test_applied_and_pending.py::test_a_rebuilt_page_keeps_no_message_box`. A held Enter does not
  answer a question the same press opened (`tests/test_shell.py::test_a_question_keeps_its_own_enter`).
- **The run's page is never hidden under the form.** On a step the run's page takes the place of the
  form. A page that cut the run's page off at a narrow window would hide the stop button of a run
  that costs hours. Guard: the step page's own layout. Pinned by
  `tests/test_run_states.py::test_nothing_of_the_run_page_is_cut_on_a_step_page_at_any_width` and
  `tests/test_run_states.py::test_nothing_of_the_run_page_is_hidden_at_150_percent_display_scaling`.
- **Enter presses the button that shows the focus ring, and never repeats.** A held Enter that
  landed on "Stop" would stop a run, and one that landed on a question's default would answer it.
  Guard: `MainWindow.keyPressEvent` ignores a repeat and presses only a push button with the ring,
  and the application's filter takes a repeated Enter whose control stands in a dialog. Pinned by
  `tests/test_shell.py::test_enter_presses_the_button_that_shows_the_ring` and
  `tests/test_shell.py::test_a_held_enter_cannot_land_on_the_stop_button`.
- **A plan is read strictly, by an engine module that imports nothing heavy.** A reader that skipped
  what it did not know would let a mistyped name decide days of work; a plan with any problem is
  refused whole, and every registered setting is either allowed in a plan or refused for a stated
  reason. Guard: `core.plans.read_plan`. Pinned by
  `tests/test_plans.py::test_every_registered_key_is_allowed_or_refused_for_a_stated_reason` and
  `tests/test_plans.py::test_the_plan_reader_imports_neither_torch_nor_the_toolkit_nor_the_configuration`.
- **A Resume is offered only where the record says it can be resumed.** A kept training on sets
  of recordings resumes only while its prior, its experiment's family, its statistic sets, the
  model's file and the units file step 1 holds, each byte for byte, its settings, the code that trains
  the network, the libraries, the card's kernel sources and NVRTC's version are what it was trained with.
  So any save of its model stops it, a label's among them. Its record holds a copy of both files: the
  model's lifts it once it stands in the model's folder and PRISM is started again, the units file's once it
  is chosen in step 1, whether the units file it was begun with was the model's own or not
  ([After a reopening](getting-started.md#a-first-run-in-the-window)). A **Continue** begins
  its trainings anew, and is held to what the files say alone. A kept training an earlier
  PRISM made is listed on no step, since the window no longer trains its design: Records lists it and
  deletes it. Guard:
  `core.gui.panels.inference.resume.set_resume_problems` (and `set_round_problems` for a kept round)
  is asked before anything is read, and a kept training that cannot resume says why on its row and
  offers only Delete. Pinned by
  `tests/test_applied_and_pending.py::test_a_kept_set_training_that_cannot_be_resumed_says_why_on_its_row_and_its_resume_starts_nothing`,
  `tests/test_input_copies.py::test_a_kept_trainings_row_says_that_its_model_has_changed_before_the_press` and
  `::test_a_resume_is_held_to_the_units_step_1_held_as_the_trainer_holds_it`.
- **A painted device reads the look's table, and whatever the engine draws is drawn light.** A colour
  written into a painter, or a figure that followed the appearance, would split a stored figure
  across two palettes. Guard: every painter (`core/gui/paint.py`, the time axis, the marks) reads
  `core/gui/design.py`, and `core/gui/mpl_theme.py` writes matplotlib's settings once, as the
  application is built, in the light side of the look in either appearance. Pinned by
  `tests/test_look.py::test_the_tick_box_and_the_radio_dot_are_painted_from_the_table` and
  `tests/test_figures.py::test_nothing_changes_the_figure_settings_but_the_windows_theme_as_it_starts`.
- **`core/gui/panels/inference_tabs.py` is a re-export shim.** The six steps' panels live in
  `core/gui/panels/inference/`, one module per step. Deleting the shim fails the suites, which import
  through it, but Help, which reads its help text by string path, skips it without a word. No guard
  beyond those imports.
- **Read a numeric box through `value_or_none()`.** `FloatField.value()` and `IntField.value()`
  (`core.gui.widgets.labeled_inputs`) read a blank or half-typed box as 0, a legal value for several
  boxes; `value_or_none()` returns None, which the tab refuses as blank. No guard: each tab must
  choose the call.
- **Help text lives in the panel module's `HELP` dict.** Each row of a step's form takes its badge's
  text as `HELP[key]` (`core.gui.widgets.form.Form.add`, its `help_text`), and Help assembles its
  reference from each section
  module's `HELP`, so text written only into a call shows as a badge and never reaches that
  reference, as the one badge of the page a model is typed on does not. No guard: the panels follow the
  convention.

### Labels and units

These are conventions, and no guard enforces them.

- **Time axes are in seconds**, converted where the data are made
  (an experiment holds each recording's length and its frame interval in seconds,
  `core.experiments`). Never relabel the t_scale
  parameter's axis in seconds: its value is in the cell's time unit per model unit
  (`core.Helpers.labels.rescale_axis_label`).
- **`SimConfig.inferred_labels` returns LaTeX**, which matplotlib renders; Qt cannot, so the window's
  own labels are Qt's rich text (`labels.pretty_gui`), and a log line that prints a parameter's label
  shows the raw `$...$`.
- **Most figures are non-dimensional** and say "(ND)"; only the dimensional trace axes carry units.

### User-defined models

The rules themselves are in
[Defining a model of your own](recordings.md#defining-a-model-of-your-own); these are their guards.

- **Numbers are stripped before parameter names are found.** Otherwise the `e` of a number's
  exponent (`1e-3`) or the `x1F` of a hex literal becomes a dead parameter that shifts every
  positional binding after it. Guard:
  `core.Models.user_model.identifiers`.
- **`E` is an ordinary parameter; `pi` is the only constant.** Guard: `user_model._CONSTANTS`.
- **A typed model's parameters are bound by name, never by place.** A bounds file may list them in
  any order: the prior screens each candidate with its columns put in the model's own order by name
  (`UserPrior.columns`), and the set path hands the simulation each parameter by its name
  (`core.SBI.set_training.to_typed`). Guard:
  `core.SBI.set_prior.build_set_prior`, which refuses a box that does not name the model's parameters.
- **A save is whole or not at all.** The registry knows a model by its model file alone, and a bounds
  file, a cell and a units file of one save beside a model file of another would read as one model. Guard:
  `core.Helpers.model_store.save_user_model` writes the model file last, and a write that fails puts
  every file back byte for byte (`write_all`), or names each file it could not put back. Pinned by
  `tests/test_user_models.py::test_a_save_that_fails_half_way_leaves_the_folder_as_it_was` and
  `::test_a_file_a_failed_save_cannot_put_back_is_named`.
- **A file a person wrote is never written over.** Its numbers may have taken a day to choose, and a
  record names the file by its bytes. Guard: a save asks `core.Helpers.input_files.may_write` of its
  bounds, cell and units files, and is refused, with another name of ranges to be chosen, for one that
  was typed or changed by hand or that stands as text, unless it holds the same values already; and
  `core.Helpers.model_draft` refuses a save once the model file or the bounds file of the ranges shown is
  not the one it opened. Where nothing was typed, there is nothing to write and no refusal. Pinned by
  `tests/test_input_files.py::test_prism_overwrites_only_what_it_wrote`,
  `tests/test_model_draft.py::test_a_model_an_earlier_prism_saved_needs_another_name_for_changed_ranges`,
  `::test_a_save_is_refused_once_the_bounds_file_is_not_the_one_opened` and
  `::test_a_cell_or_bounds_file_a_person_wrote_is_no_error_until_something_is_typed`.
- **A comment never hides a line of a bounds file.** In a text file any `#` line ends the section above it, so
  a comment above a scale would leave that scale out of the box without a word. Guard:
  `core.Helpers.file_manager.parse_bounds_file` refuses a name with brackets under a `#` line that names no
  section, naming both lines, in its strict way of reading and in the other. Pinned by
  `tests/test_input_files.py::test_a_comment_inside_a_part_of_a_text_bounds_file_hides_no_name`.
- **A person's models are in no repository.** Git passes over `Resources/Models/`, so nothing PRISM does
  keeps a second copy of a model but the records made with it, and a git command can take one away: a
  `git clean -x` removes the folder, and checking out, or bisecting across, a commit from before PRISM
  stopped shipping a model writes that commit's files over a person's of the same names and removes them on
  the way back. Work on such a commit in a second clone, or read one file of it with `git show`. A person's
  own copy is the model's folder, kept elsewhere ([Keeping a copy of your
  models](getting-started.md#keeping-a-copy-of-your-models)). The suites read a copy of their own, in
  `tests/inputs/`, and never a person's folder. Pinned by
  `tests/test_suite_inputs.py::test_the_real_folder_is_watched_and_never_read` and
  `::test_a_save_in_a_persons_own_folder_is_refused_before_it_happens`.
- **A result is read only with the model it was made with.** A model keeps its name while its equations
  change, and a posterior read with another model's equations gives numbers that look like any. Guard: each
  record holds a copy of the files it was made from (`core.artifacts.copies.keep`), and the loaders of a
  prior and of a posterior on sets of recordings, an average's trainings with it, compare the copy with the
  model as it is (`core.artifacts.copies.refuse_another_model`), as does each public entry, of what it is
  handed (`refuse_in_use`, in `core.runs.public_entry`). What the files say is compared and never their
  bytes (`core.Helpers.model_store.differs`): the equations, the noises, the starts, the named expressions,
  the constants, the drives, the scales and the units, and no label, usual value or range. Two equations
  are the same when they are the same sum of the same terms, in any order and spacing; one worked over by
  hand is another. A record that keeps no copy is told by its model's name alone; one whose copy of the model
  could not be written, by the digest of the file it was made from. An observation is not
  compared: it holds recordings, and the posterior it is read with is. Pinned by
  `tests/test_input_copies.py::test_a_model_with_another_equation_is_refused_by_name`,
  `::test_each_record_a_stage_is_handed_is_held_to_the_model`, `::test_each_part_a_simulation_reads_is_told`,
  `::test_a_label_a_usual_value_or_the_format_changes_nothing` and
  `::test_a_record_without_copies_loads_as_it_did`.
- **No run that trains starts on a file PRISM did not read.** A model PRISM holds stays as it was read while
  its file may be edited. A training begun then would simulate the model as it was read, and keep a copy of
  that, while its own record names the edited file by its digest: stopped partway, it could not be resumed
  where the edit changed what a simulation reads. Guard:
  `core.SBI.set_models.refuse_a_file_changed`, which an averaged training and a narrowing round call once, as
  the run starts, before anything is spent. Pinned by
  `tests/test_input_copies.py::test_no_training_is_begun_while_the_models_file_is_not_the_one_prism_read`.
- **A copy that cannot be written loses no run.** Copies are written as a record is committed, at the end
  of what may have been days; a full disk or a file held open there must not cost the result. Guard:
  `core.artifacts.copies.keep` says what it could not copy and goes on. Pinned by
  `tests/test_input_copies.py::test_a_copy_that_cannot_be_written_never_loses_the_run`.
- **A model a record was made with is never changed.** A prior, a posterior and a kept training name
  their model by its name, and would be refused with the model as it had become. A record made with other
  equations than the model has now, or in units its own units file gave and gives no longer, is refused
  already, and holds nothing back (`Use.otherwise`); one made in units chosen for its run counts. Guard:
  `core.Helpers.model_draft.save_draft` reads the records again (`core.artifacts.used`) and writes one
  new bounds file of such a model, or refuses. Pinned by
  `tests/test_model_draft.py::test_a_used_model_gains_ranges_and_nothing_else` and
  `::test_a_model_used_since_it_was_opened_is_not_written_over`, and
  `tests/test_input_copies.py::test_a_record_made_with_other_equations_is_no_use_of_the_model` and
  `::test_a_record_made_in_units_chosen_for_the_run_uses_the_model`.
- **A number is never left under another unit than the one it was typed in.** The bounds and cell
  files and an experiment's amplitudes hold bare numbers, so a change of the model's units, or of a
  drive's, would make every file that is not written in the same save say something else. Guard:
  `core.Helpers.model_store.writes_of_save` refuses other units while other files are read in them or a
  drive's limits are carried over, and `core.Helpers.model_draft` refuses them under a run plan that names
  units too, another unit of a drive, or of
  its scale, while a file holds numbers in it, and lets a copy take no experiment and no cell whose
  numbers would mean something else there. Pinned by
  `tests/test_user_models.py::test_units_cannot_change_under_other_files`,
  `::test_drives_are_never_carried_into_other_units` and
  `tests/test_model_draft.py::test_a_drives_unit_stays_while_an_experiment_gives_its_amplitudes_in_it`,
  `::test_a_drives_scale_keeps_its_unit_while_a_file_holds_numbers_in_it` and
  `::test_a_copy_takes_no_experiment_whose_numbers_would_mean_something_else`.
- **What a person typed is remembered as typed, never told from the number.** A typed 10 looks like the
  10 PRISM proposes, and a proposal made again would put another number in its place without a word.
  Guard: `core.Helpers.model_draft.note_typed`, which the page calls for each number a person typed, and
  which every later proposal asks. Pinned by
  `tests/test_builder_page.py::test_a_number_a_person_typed_is_never_proposed_afresh`.
- **An import takes a folder whole or not at all, and changes no byte.** A kept training is held to the
  digest of the model file it was made from, and half a model would load. Guard:
  `core.Helpers.model_import.import_folder` copies into a folder beside the model's place, holds each
  copy to the digest its file was read with, and renames it. Pinned by
  `tests/test_model_import.py::test_the_hair_bundles_folder_imports_byte_for_byte`,
  `::test_a_copy_that_fails_leaves_nothing` and
  `::test_a_file_that_changed_after_it_was_read_refuses_the_import`.
- **A delete goes to the Recycle Bin, and what became of the folder is read from the folder.** What
  Windows answers does not say whether all of a folder went. Guard:
  `core.Helpers.model_store.delete_user_model` hands the whole folder over and looks at it before and
  after; one that still stands is told, and its model stays on the list, and one that is gone without
  Windows' yes is told too, since it may not be in the Recycle Bin. In the suites nothing reaches
  the Recycle Bin ([the session guards](testing.md#test-gates-and-markers)). Pinned by
  `tests/test_model_import.py::test_a_delete_says_what_became_of_the_folder`,
  `tests/test_shell.py::test_a_folder_that_still_stands_keeps_its_model_on_the_list` and
  `::test_a_folder_that_went_without_a_yes_is_told_and_leaves_the_list`.
- **Re-fire a panel's model hook only on a real change.** The hooks reset the pickers, so firing
  after every save or delete would discard picker selections across the window. Guard:
  `MainWindow._refresh_model_combos`.
- **No model is saved, imported or deleted while a run is live.** Each registers the models of one's own
  again and
  refreshes every model list, which would fight the lock a run holds over the window's controls, and
  that lock does not reach a screen that is not a panel; and the run may be reading the model's files.
  Guard: `ModelBuilderScreen._save` and the import and the delete of `ModelsScreen` (`_held_off`) ask the
  run controller (`controller().is_live()`), the last two again once their question is answered. Pinned
  by `tests/test_builder_page.py::test_a_save_is_refused_while_a_run_is_live` and
  `tests/test_shell.py::test_a_live_run_holds_off_an_import_and_a_delete_but_not_the_builder`.
- **A misspelt part of a model file is refused, never read as a part left out.** A model read
  without its `entry_points` would read its drive's name as a parameter and take the drive per
  variable; an entry point read with its `unit` and without its `scale` would be
  on the default scale, its drive a length per time, a force read as a velocity. Guard:
  `core.Helpers.model_store._check_version_4`, which version 5 is checked by too in every part but its
  scales, refuses every key its version does not define, naming it,
  a variable's `forcing`, a drift or a noise strength that is not text, and an entry point that
  declares a unit without a scale, a scale without a unit, or a derived scale without its scale; and
  `_check_scales` a scale no part of the model declares, one without its range or its unit, and a
  derived scale beside what it is derived from.
  Pinned by `tests/test_user_models.py::test_a_version_4_file_is_checked_strictly`,
  `::test_a_version_5_file_is_checked_strictly` and
  `::test_a_derived_scale_is_not_ranged_beside_what_it_is_derived_from`.
- **A derived scale of the wrong dimension is refused when the model is compiled.**
  `n*beta*k_B*T`, without its `/x_scale`, is an energy where a force is wanted, and would put every
  drive on its entry point off by the length scale's magnitude. Guard:
  `core.Models.user_model._derived_scale` reads the scale's dimension with
  `core.Helpers.units.expression_dimension` and refuses one unlike its entry point's unit, naming
  both. Pinned by `tests/test_user_models.py::test_a_derived_scale_must_have_its_entry_points_dimension`.
- **A drive is never divided by a scale the bounds file does not give.** Any other would divide
  every drive on the entry point by the wrong amount. Guard: `core.drives.scale_source` refuses
  (field `bounds`) a named scale the bounds file gives neither by its column nor by every input of
  its derived expression, and `entry_drive` reads the scale of every entry point a component drives
  before it builds a tensor; an entry point nothing drives needs none. Pinned by
  `tests/test_drives.py::test_the_box_chooses_each_entry_points_scale`.
- **A drive is never divided by a scale that is not a finite number above 0.** A scale of 0 makes
  the drive infinite, one below 0 turns it the other way and one not finite makes it undefined, and
  each would reach the simulator as numbers, not as a refusal: an `f_scale` column of 0, or a
  derived scale that a constant of 0 makes 0, both compile and read. Guard: `core.drives.entry_scale`
  refuses (field `bounds`) a scale that is not finite and above 0 in some row, naming the entry
  point, the scale and the first row at fault, and `entry_drive` reads every scale a component
  needs before it builds a carrier. Pinned by
  `tests/test_drives.py::test_a_scale_that_is_zero_negative_or_not_finite_is_refused`.
- **A derived scale's input is declared in the cell's unit for its dimension.** The input is read
  from the bounds file as it stands, so a `T` declared in `mK`, `degC` or `degF`, or a length in `um`
  on a cell of nanometres, would put every drive on its entry point off by the ratio, or the offset,
  between the two units, with no error. Guard: `core.Models.user_model._derived_scale` refuses a
  temperature not declared in kelvin when the model is compiled, and `core.drives._check_inputs`,
  which `entry_drive` and `entry_scales` reach with the units file's tokens before any tensor is
  built, refuses (field `units`) an input whose unit is not the cell's for its dimension
  (`core.Helpers.units.cell_unit`, compared by `units.same_unit`); a derived scale asked for without
  the tokens is a `ValueError`, so none is built unchecked. Pinned by
  `tests/test_user_models.py::test_a_temperature_input_of_a_derived_scale_is_declared_in_kelvin` and
  `tests/test_drives.py::test_a_derived_scales_inputs_are_declared_in_the_cells_units`.
- **Units that cannot express a drive's setting or a constant are refused before anything is
  built.** A drive in newtons has no value in a cell whose units name no force. Guard:
  `core.Helpers.units.cell_unit` (field `units`), which `core.drives.component_in_cell_units` and
  `constants_in_cell_units` reach before any tensor is built. Pinned by
  `tests/test_drives.py::test_physical_units_convert_into_the_cells_by_dimension`.
- **A frequency is per cell time, never read off the frequency token.** A declared Hz matched against
  a cell of milliseconds would make every drive a thousand times too fast. Guard: `units.cell_unit`
  builds a frequency's unit from the time token, as `SimConfig.freq_si_to_cell` does. Pinned by
  `tests/test_drives.py::test_a_frequency_converts_bit_for_bit_as_the_cells_frequency_factor_does`.
- **No cycle among intermediates.** An intermediate that read itself or one listed after it would
  have no value to read. Guard: `core.Models.user_model.parse_user_model` refuses it, naming both.
  Pinned by `tests/test_user_models.py::test_an_intermediate_may_use_only_those_listed_before_it`.
- **An intermediate that nothing reads is refused.** It would change nothing, and a parameter it
  alone names would stay a column of the bounds file, so a training would spend a dimension of its
  hours inferring a parameter whose posterior is its prior, and nothing would say so. Guard:
  `parse_user_model` refuses an intermediate that no drift, no noise strength and no intermediate
  listed after it reads, directly or through another, naming it. Pinned by
  `tests/test_user_models.py::test_an_intermediate_that_nothing_reads_is_refused`.
- **A name means one thing.** A name declared for two kinds of thing would bind one of them in the
  other's place. Guard: `parse_user_model` refuses a name used for two kinds of thing, naming both
  uses, and lets several entry points share a scale or an input only when they declare it alike;
  `_check_version_4` refuses a parameter's box named like a part, which the compiler never reads.
  Pinned by `tests/test_user_models.py::test_a_name_may_be_used_only_once`,
  `::test_entry_points_may_share_a_scale_or_an_input_they_declare_alike` and
  `::test_a_version_4_file_is_checked_strictly`.
- **A drive enters only through a drift, and a constant only through a derived scale.** An entry
  point in a noise strength would let the drive move the noise, and a constant in a drift would put a
  physical unit into the non-dimensional equations. Guard: `parse_user_model` refuses both, an entry
  point or a constant that nothing names, and a derived scale that names anything but the
  parameters, `x_scale`, `t_scale`, its own inputs and the constants. Pinned by
  `tests/test_user_models.py::test_entry_points_appear_only_in_drifts`,
  `::test_constants_appear_only_in_derived_scales` and
  `::test_a_derived_scale_names_only_parameters_scales_inputs_and_constants`.
- **The noise flags are read through the intermediates.** Read off a noise's own text, a noise that
  reaches its own variable through an intermediate would take the corrected step and integrate
  another equation than the one typed; and an additive noise's amplitude, computed once at a zero
  state from the noise as typed, would read an intermediate where it may have no value, so that the
  CPU's loop and the card's generated step computed two noises for one model. Guard:
  `parse_user_model` writes each intermediate out in its place before it sets `state_dep_noise` and
  `self_dependent_noise`, and compiles an additive noise from that written-out form. Pinned by
  `tests/test_user_models.py::test_noise_read_through_intermediates_sets_the_noise_flags` and
  `::test_an_additive_noise_reads_its_intermediates_written_out`.
- **An older model file is refused wherever it was, in the same words, and reading it rewrites
  nothing.** Migrated first, a malformed driven drift would parse otherwise (the bracket the
  migration adds can close an unbalanced one), and the drive settings the old rules check would be
  gone. Guard: `core.Helpers.model_store._current_form` checks an older file by the version-3 rules
  and compiles a driven one as it is written before `to_version_4` and `to_version_5` migrate it, in
  memory; a version-4 file is checked by its own rules before `to_version_5` does. Pinned by
  `tests/test_user_models.py::test_a_version_3_file_is_checked_by_its_own_rules_before_it_migrates`,
  `::test_a_version_3_drift_with_a_drive_is_compiled_as_written_before_it_migrates`,
  `::test_reading_a_model_file_rewrites_nothing_on_disk`,
  `::test_a_version_3_drive_becomes_an_entry_point_on_its_variable` and, for the entry point's name,
  `::test_a_migrated_entry_point_never_takes_a_taken_name`.
- **`is_sbi_user_model` keeps a model with a drive out, as the earlier design's inference did.**
  That inference built no drive at an entry point, so a model that declares one was kept out. Guard:
  `core.registry.user_model_has_forcing`, true for a model that declares an entry point (a version-3
  drive is read as one), which `is_sbi_user_model` refuses. Pinned by
  `tests/test_user_models.py::test_a_model_with_a_drive_is_still_refused_by_inference`. Neither decides
  what is trained now: the window's step 1 lists every typed model with a parameter
  (`core.SBI.set_models.typed_models`) and applies one with an experiment that can be used, and the
  command line's [prior](command-line.md#prior) and [sets](command-line.md#sets) family, which drive
  a model at its entry points, admit one (`core.tool.config_args.make_cfg`). Pinned by
  `tests/test_tool.py::test_the_sets_family_runs_a_model_of_ones_own_whose_drives_enter_at_entry_points`.
- **The page a model is typed on never drops a part it cannot show.** A save writes only what the page
  holds. Every part of a model file has its field there now, random starts, named intermediates, entry
  points and constants among them, and a model file that holds anything more opens closed, only shown.
  Guard: `core.Helpers.model_draft.open_draft` compares what the page would hold with the file
  (`Draft.not_shown`), and a save of such a draft is refused; what a save would leave out for another
  reason, such as the numbers of a scale nothing uses any more, is said before it. Pinned by
  `tests/test_builder_page.py::test_an_opened_model_is_shown_with_every_part`,
  `::test_a_model_the_page_cannot_show_opens_closed`, and
  `tests/test_model_draft.py::test_a_model_file_the_page_cannot_show_is_told_and_never_saved` and
  `::test_what_a_save_leaves_out_of_a_file_is_told`.
- **A drawn start is drawn in one call for the variables that share a form and a range, and a start
  that is a number draws nothing.** Drawn from another stream, or one variable at a time, a model
  would start otherwise under the same seed than the records made before; and a model whose
  starts are all numbers that drew anything would move every draw after it, so that its runs were
  no longer what they were. Guard: `core.SBI.Priors.user_prior.drawn_inits`, which every place a
  start is made calls with the stream given there (numpy's global stream in the prior's sweep and
  walk, and the numpy generator handed to the simulation of recordings, `core.SBI.set_simulation`),
  which draws the variables that share a form and a range
  together in one call, and which, for a model whose starts are all numbers, returns the declared
  starts as before and calls no stream; `model_store._check_start` refuses any other start when the
  file is read. Pinned by
  `tests/test_set_prior.py::test_drawn_starts_that_share_a_form_and_a_range_are_drawn_together_from_the_generator_given`,
  `::test_the_starts_of_a_model_whose_starts_are_all_numbers_are_its_declared_ones`,
  `tests/test_set_simulation.py::test_each_recording_starts_at_its_own_drawn_in_the_order_of_its_place` and
  `tests/test_user_models.py::test_a_variable_may_start_at_random_from_a_range`.
- **A whole start's bounds are whole numbers numpy can draw on every computer.** numpy's `randint`
  draws a C long, 32 bits wide on Windows, so a bound past −2147483648 to 2147483647 would pass the
  reader and fail at the first draw, in numpy's own words, in the middle of a prior's build or a
  training. Guard: `core.Helpers.model_store._check_start` refuses such a bound when the file is
  read, naming the variable and the key, on every computer alike, so that a model file reads the
  same everywhere. Pinned by `tests/test_user_models.py::test_a_variable_may_start_at_random_from_a_range`,
  which draws a start from both edges.
- **A model without intermediates or entry points computes as it always did.** Every model saved
  before version 4 without a drive is one. Guard: `CompiledUserModel.implicit_drive`, under which
  the plain stepping (`core.Models.stepping`) and the simulation kernel's printed model
  (`core.Models.cuda_model`) add each variable's channel after its drift, as they always did. Pinned
  by `tests/test_user_models.py::test_a_model_without_entry_points_keeps_one_drive_channel_per_variable`.
- **The typed 3D hair-bundle model's files are written by hand.** Its parameters stand in another
  order than the built-in Nadrowski model's, which it replaced, and its files are read by name, so a
  value written under the wrong name is the slip left, with no error. No guard in the code:
  `tests/test_typed_hair_bundle.py` checks its
  parameters' names against its master box, and the simulation kernel's suites check its arithmetic
  against the plain stepping.

### Experiments and their recordings

What an experiment file holds is in [The experiment file](recordings.md#the-experiment-file), and
how its recordings are simulated in
[An experiment's recordings](architecture.md#an-experiments-recordings).

- **A recording holds a whole number of frames, at least two, at a frame interval above 0.** A
  length between two frames would be cut to the shorter one without a word. Guard:
  `core.experiments.read_experiment` refuses (field `experiment`), when the file is read, a length
  that is not a whole number of frame intervals, to within a billionth of its count of frames, or
  that holds fewer than two, naming the recording's length by its place (`recordings[1].length`),
  and a frame interval that is not a finite number above 0, naming `frame_interval`; and the design
  of an experiment's own recordings (`core.SBI.design_draws.designs_of`) takes the lengths a caller
  names in whole frames, and refuses one of fewer than two as a caller's mistake, a `ValueError`.
  Pinned by `tests/test_experiments.py::test_a_recording_is_a_whole_number_of_frames`,
  `tests/test_experiments.py::test_every_problem_is_named_by_its_place` (its frame intervals of 0,
  −1, NaN and infinity) and
  `tests/test_design_draws.py::test_what_cannot_be_drawn_designed_or_tagged_is_a_value_error`.
- **A condition drives only an entry point the model declares.** A model that declares none has a
  drive channel per variable, added after that variable's drift, which a
  condition must never reach, and a component on an entry point the model does not declare has
  nothing to drive. Guard: `core.SBI.recordings.refuse_conditions`, which the set simulation call
  runs before anything else it refuses and before the card is touched, refuses (field
  `experiment`) a condition with a component on an entry point the model does not declare, and any
  condition for a model that declares none, naming the condition, the entry point and the model.
  Pinned by `tests/test_set_simulation.py::test_what_the_model_the_box_or_the_units_cannot_take_is_refused_before_the_card_is_touched`.
- **A channel is scaled and offset only by a parameter the bounds file declares.** Otherwise the
  channel has no value to be multiplied or shifted by. Guard:
  `recordings.refuse_channel_parameters` refuses (field `bounds`), before the card is touched, a
  channel whose `scale`, or whose `offset` given as a name, is no parameter the bounds file declares
  among its dimensional parameters, naming the channel and the parameter. Pinned by
  `tests/test_set_simulation.py::test_what_the_model_the_box_or_the_units_cannot_take_is_refused_before_the_card_is_touched`.
- **A measurement noise of 0 draws nothing, and no noise is below 0.** A noise of 0 that drew would
  move the noise of every channel drawn after it, and a noise drawn from torch's global generator
  would move every simulation after it. Guard: the kernel draws it from a stream of its own, under
  the call's `noise_key` ([The fused simulator](#the-fused-simulator), below), so a noise above 0
  never moves the dynamics; and `read_experiment`
  refuses (field `experiment`) a noise that is not a finite number at least 0, naming the channel's
  `noise` by its place. Pinned
  by `tests/test_fused_kernel.py::test_measurement_noise_is_its_own_stream` and
  `tests/test_experiments.py::test_every_problem_is_named_by_its_place` (its negative and NaN
  noises).
- **An onset lies inside every recording of its condition, and a growing exponential is bounded.**
  An onset at or past the end of a recording drives nothing that recording holds, and an exponential
  grown too far is a drive that is no finite number. Guard: `read_experiment` refuses (field
  `experiment`), when the file is read, a negative onset, named by its place
  (`conditions[1].components[0].onset`); an onset at or past the end of the shortest recording of
  its condition, naming the condition and that recording; a growing exponential that would grow by
  more than e^50 from its onset to the end of its condition's longest recording, naming the
  condition; and a family whose boxes could draw one that would, from the earliest onset to the end
  of the longest length at the shortest time constant, named `family.boxes.exponential`. Pinned by
  `tests/test_experiments.py::test_an_onset_lies_inside_every_recording_of_its_condition` and
  `tests/test_experiments.py::test_a_growing_exponential_is_bounded`.
- **An experiment's drive takes no `t_offset` and no `f_offset`.** The force builder
  (`core.forcing.build_nondim_force_tensor`) adds each row's `t_offset`, when the bounds file
  declares one, to a drive's times, and takes each row's `f_offset` off a drive before dividing it
  by the force scale. An experiment's drive reads neither:
  `core.drives.carrier` hands the force builder an index that names neither, and evaluates a step
  and an exponential on the clock's times itself, and the fused simulator's packed drive
  (`core.Solvers.fused.pack_drive`) holds only the components' settings and each entry point's
  scale. So on a box that declared either, the column would be inferred and never read, with no sign
  of it. Guard: `core.drives.entry_drive` refuses (field `bounds`),
  before it builds anything, a box that declares `t_offset` or `f_offset` whenever it is handed a
  component, naming the column and how an experiment says the same: a shift in time is a tone's
  phase, or a step's or an exponential's onset, and a constant force a tone's offset.
  The set simulation call builds a drive at a single time on each entry point a batch drives before
  anything is drawn or launched, so a batch that drives a recording on such a box is refused before
  anything is spent, and a batch of spontaneous recordings alone, which reads neither, is not. No
  bounds file of the hair bundle declares either, nor one the window writes for a model typed there. Pinned by
  `tests/test_set_simulation.py::test_a_box_s_offsets_are_refused_for_a_driven_batch`.

### The fused simulator

How its kernel is built and run is in [The fused simulator](architecture.md#the-fused-simulator),
and what it computes against the earlier simulator in
[The fused simulator against today's](science.md#the-fused-simulator-against-todays).

- **A recording that blows up spoils its own frames alone.** A state that reaches a division by 0 or
  an overflow gives frames that are not finite, as the plain stepping gives them; in a kernel that
  simulates a whole batch it must leave every other recording of the call as it would be without it,
  and neither crash nor hang. Guard: each recording is one thread's (`core.Solvers.fused`'s entry
  point runs `prism_record` for it), its state held in that thread's registers and run for the
  clock's fixed count of steps whatever its values, with no test of a value that could stop it or
  touch another recording. Pinned by
  `tests/test_fused_kernel.py::test_a_recording_that_blows_up_spoils_only_itself`, which also checks
  that the frames that are not finite are those the plain stepping (`core.Models.stepping`, the
  kernel's reference) makes not finite on the same normals, and that the rows that stay finite equal,
  bit for bit, those rows run without the others.
- **An offset alone drives the model.** A tone of amplitude 0 with an offset, or any component whose
  amplitude is 0, is still a drive: a shortcut that took an amplitude of 0 for no drive would drop
  the offset, and the condition would drive nothing, without a word. Guard:
  `core.Solvers.fused.pack_drive` marks each component by its kind, never by its amplitude, and the
  kernel's drive (`prism_drive`, in `fused.DRIVE_SOURCE`) sums every place whose kind is not 0, an
  empty place being kind 0. Pinned by
  `tests/test_fused_kernel.py::test_an_offset_alone_drives_the_model`, in which a tone of amplitude
  0 and offset 0.5 drives the model bit for bit as a step of 0.5 switched on before the run does.
- **A batch is split by whole rows, each at its global place.** A call is held whole, so a batch too
  large for the memory is split by its caller; a part run at another place, or a row's recordings
  run apart, would draw other normals and give other recordings, with nothing to show it. Guard:
  `core.Solvers.fused.simulate` takes rows of `recordings_per_row` recordings, so a call is cut only
  between rows, and refuses one over the memory budget before anything is allocated, naming the rows
  that fit (`fused.rows_that_fit` sizes a call in whole rows); a recording's normals depend only on
  the key, its global index, `(row0 + r) * recordings_per_row + s`, and the step, so a part run at its
  rows' `row0` draws what those rows drew in the whole; and the set simulation call launches each
  part of a batch at its own places (below). Pinned by
  `tests/test_fused_kernel.py::test_a_split_batch_equals_the_whole` and
  `::test_a_row_run_alone_at_its_place_equals_that_row`, bit for bit, driven recordings included;
  and on the processor by `tests/test_cpu_kernel.py::test_the_copy_keeps_the_random_contract`.
- **A set's batch is one order of global places, cut only between them.** The set simulation call
  runs recordings of every stride and length in one launch of the mixed-clock entry; were a
  recording's place to depend on how memory cut the batch, or on which recordings shared its launch,
  a batch cut otherwise, after another reading of the free memory or a halving, would draw other
  normals and give other recordings, with nothing to show it. Guard:
  `core.SBI.set_simulation.SetSimulator.simulate` puts every recording of a batch in one order, by
  its count of frames, the longest first, then by its row's stride, the most fine steps a frame
  first, then by row, then by slot, its global index being its place in that order; it cuts the
  batch only into parts of consecutive places, each launched by `fused.simulate_mixed` at its first
  place (`row0`), which draws the recording at its row `i` at `row0 + i`; it draws the starts once a
  batch, in place order; it packs each recording's drive on the clock of its own stride and
  length, whatever part it falls in; and it reduces each length a sub-batch of the statistics' at a
  time counted from the length's first place, each once the part holding its last recording is
  simulated, so that a set whose numbers depend on the recordings computed beside them (today's
  features) reads the same sub-batches however the batch is cut. Pinned by
  `tests/test_set_simulation.py::test_a_batch_is_the_same_bit_for_bit_however_memory_cuts_it`
  (whole, and in parts of 7 and of 1 recording, with measurement noise, reading the generic set and
  today's features), `::test_a_length_reduced_in_several_sub_batches_is_the_same_bit_for_bit` (parts
  whose ends fall inside sub-batches) and
  `tests/test_fused_kernel.py::test_a_mixed_launch_equals_one_launch_a_stride_and_length_bit_for_bit`
  (each recording of a mixed launch the one a launch of its own stride and length gives at the same
  global place).
- **A card short of memory is no card that cannot run its kernel.** An out-of-memory error in the
  card's test launch, taken for a card that cannot run its kernel, would refuse a call where fewer
  rows would run; and a card whose free memory cannot be read, run on all the same, would meet the
  small budget the planner keeps for a card it cannot read. Guard:
  `core.SBI.recordings.card_kernel`, the card's one preparation, which the set simulation call runs,
  reads the card's free memory before it builds, a reading that fails being the card's failure (a
  refusal under the model), and raises an out-of-memory error from reading the free memory, or from
  building or test-launching the card's kernel, as it is. Pinned by
  `tests/test_set_simulation.py::test_a_card_that_cannot_run_its_kernel_refuses_the_call_under_the_model` and
  `::test_an_out_of_memory_error_preparing_the_card_is_raised_as_it_is`.
- **The measurement noise is a stream of its own.** It is the instrument's noise, not the cell's:
  drawn at the dynamics' counters it would repeat normals the dynamics drew, and a channel without
  noise must stay exactly the noiseless one. Guard: the kernel (`prism_record`, in
  `fused.template`) draws it at stream 1 of the counter, under `noise_key`, at the frame and the
  recording's global index, only when some channel's noise is above 0, and adds it only to a channel
  whose noise is above 0; the dynamics draw at stream 0 under the call's key. A caller hands
  `noise_key` apart from the dynamics' key; one key given as both is one key, and then the counter's
  stream word alone keeps the noise off the dynamics' normals. A channel's noise and a variable's normals past the fourth
  come from the counter's second block. Pinned by
  `tests/test_fused_kernel.py::test_measurement_noise_is_its_own_stream` (a channel without noise bit
  for bit the noiseless one beside a channel with a noise of 2.0, whose standard deviation is within
  3 % of 2.0 and whose shape a Kolmogorov-Smirnov test does not tell from a normal law's, and the
  final states bit for bit),
  `tests/test_cpu_kernel.py::test_the_measurement_noise_is_not_the_dynamics_normals_under_one_key`
  and `::test_the_counter_s_block_word_reaches_a_fifth_variable_and_a_fifth_channel`.
- **The processor's copy compiles under a path with spaces and accents.** A user's temporary folder
  may sit under a profile whose name holds a space or a letter outside ASCII, and a compile that
  failed there would fail on that machine alone. Guard: `core.Solvers.cpu_kernel._run_zig` runs Zig
  as `python -m ziglang` with its arguments as a list, which no shell reads; `cpu_kernel._compile`
  writes the source in UTF-8 and loads the library by its full path. Pinned by
  `tests/test_cpu_kernel.py::test_the_copy_compiles_under_a_path_with_spaces_and_accents`, whose
  temporary folder is `temp folder é`, named by `TEMP`, `TMP` and `TMPDIR`, which Zig's compiler
  inherits and writes its own temporary files in (handed them without the accent, it cannot
  compile).
- **No double precision in a kernel but the three instructions inside NVIDIA's sin, cos and tan.**
  A card computes double precision at a small fraction of its single-precision rate, and the kernels
  compute in single precision, so a double literal or function slipped into a kernel makes
  it slower and computes otherwise, unseen. Guard: the printer writes every number as a float32
  literal with an `f` suffix (`core.Models.cuda_model.f32_literal`); and
  `core.Solvers.nvrtc.unexpected_double_precision` lists the lines of a kernel's PTX that use a
  double, but the conversion, the product and the conversion back inside NVIDIA's own sinf, cosf and
  tanf, once for each call, which torch's own sin runs too; and `core.Solvers.fused._kernel` runs it
  on each kernel's PTX as the kernel is built, before it is loaded or kept, raising
  `nvrtc.CompileError` naming the lines, on which the card's one preparation refuses the call under
  the model. Pinned by
  `tests/test_kernel_printer.py::test_no_double_precision_but_nvidias_trigonometry` (each model's
  printed code, and the scan finding a slip, alone or beside a sine),
  `tests/test_fused_kernel.py::test_the_kernel_carries_no_double_precision_but_nvidias_trigonometry`
  (the whole kernel of the suites' hair bundle and of each of their small models, on both steps, its noise
  drawn or read from a buffer,
  spontaneous and with one and with three components a recording),
  `::test_a_kernel_whose_ptx_computes_in_double_is_refused_as_it_is_built`,
  `::test_the_double_precision_scan_says_one_line_for_one` (the refusal's count of the lines, in
  words that fit it), and the `scan` case of
  `tests/test_set_simulation.py::test_a_card_that_cannot_run_its_kernel_refuses_the_call_under_the_model`.

### The hybrid representation

How the statistic sets, the network and its trainer are built is in
[The hybrid representation](architecture.md#the-hybrid-representation), and the reasons in
[The statistic sets](science.md#the-statistic-sets) and
[The hybrid representation](science.md#the-hybrid-representation). The command line's
[sets](command-line.md#sets) family reaches them, through the set modules built on them, and so do
the window's Training, Checks, Inference and Narrowing round steps.

- **A set is the same, bit for bit, however it is cut.** The set simulation call cuts a batch into
  parts by the memory it finds, which another reading of the free memory, or a halving after an
  out-of-memory error, changes from batch to batch; a cut that moved a recording's numbers would give
  a training other rows from the same seed, with nothing to show it. Guard: the generic set computes
  every number of a row from that row alone (`core.SBI.generic_set.row_sums`, sums in an order fixed
  by the length; numpy's FFTs and arc tangent on the processor; on the card, its two kernels, one
  block a row); and the set simulation call launches each part at its own places and reduces each
  length a sub-batch of the statistics' at a time counted from the length's first place, whatever
  the cut ([A set's batch is one order of global places](#the-fused-simulator), above), which keeps
  today's features, which are not batch-invariant, the same too. Pinned by
  `tests/test_statistic_sets.py::test_a_batch_gives_what_its_rows_give_one_at_a_time` (on the
  processor and on the card, 1,024 rows against their halves among them),
  `tests/test_set_simulation.py::test_a_batch_is_the_same_bit_for_bit_however_memory_cuts_it`,
  `::test_a_part_whose_launch_runs_out_of_memory_is_halved_and_changes_no_number` and
  `::test_a_reduction_that_runs_out_of_memory_is_halved_and_changes_no_number`.
- **Every row runs its own clock.** A clock that gave the rows of a launch one stride, the shortest
  time scale's, would make rows of several strides launched together on it take
  steps they do not need, and each row's step would depend on which rows shared its launch: a cut for
  memory would change its recording. Guard: the set simulation call takes each row's stride by
  `clock.strides_for` (each ratio's `clock.stride_for` in one tensor operation) and runs every
  recording at its own row's stride and step in one launch of the mixed-clock entry
  (`fused.MixedClock`), whichever recordings share its launch; a step divisor multiplies each stride
  and divides each step. Pinned by
  `tests/test_set_simulation.py::test_each_recording_has_its_own_length_and_its_rows_parameters`,
  `::test_a_divisor_of_two_doubles_each_stride_and_halves_each_step`,
  `tests/test_record_clock.py::test_strides_for_takes_ratios_below_two_to_the_63_and_refuses_the_rest`
  and `tests/test_fused_kernel.py::test_a_mixed_launch_equals_one_launch_a_stride_and_length_bit_for_bit`.
- **The clipping is frozen at the training rows' percentiles.** A scaling that moved with the
  network's weights would clip and standardise a recording otherwise from one pass to the next, and
  otherwise at inference than the network learned to read, and the excursion check would measure
  against a range the network no longer clips at, without a word. Guard:
  `core.SBI.set_encoder.fit_set_scaling` fits each input's 0.1 and 99.9 percentiles, and the clipped
  values' mean and standard deviation, once, over a training's finite recordings; `SetEncoder` holds
  them as buffers alone, which are no parameters and which no training step moves; and the element
  spread measures the excursions against the scaling the encoder holds (`SetEncoder.scaling`, read
  back from its buffers, so that a state loaded into the encoder brings its own and no second copy is
  left behind). Pinned by
  `tests/test_set_encoder.py::test_the_set_scaling_reads_a_flagged_number_where_its_flag_is_up` (the
  percentiles over the finite recordings alone, and a batch with none finite refused), and
  `::test_the_encoder_trains_forward_and_backward_on_the_card` (the buffers unmoved by Adam's steps,
  on the card).
- **A recording that is not finite is dropped and counted.** A recording that blew up has frames
  that are not numbers, and a constant one a log scale of minus infinity; read as rows, either would
  reach the scaling's percentiles, the flow's loss, whose gradient would carry the NaN into every
  weight, and the spread's covariance; and today's statistics map a value that is not finite to 0,
  so the row's flags would read as valid ([Conditioning features](science.md#conditioning-features)).
  Guard: a frame that is not finite makes a set's row NaN, its neighbours left as they were
  (`generic_set._standardised` zeroes it before the generic set computes anything, and the
  features' function hands today's code zeros in its place and makes its row NaN after); the
  set simulation call marks a recording not finite when its offset, its log scale or a number is
  not, as a frame that is not finite makes its offset (`set_simulation.SetGroup.finite`); and the scaling and the spread read finite rows alone, each refusing
  with a `ValueError` a set with none to read. Pinned by
  `tests/test_statistic_sets.py::test_a_non_finite_recording_gives_a_row_of_nan`,
  `tests/test_set_simulation.py::test_a_recording_that_blows_up_is_marked_and_its_neighbours_kept`,
  `::test_a_constant_recording_is_marked_not_finite_and_its_neighbours_kept`,
  `tests/test_set_encoder.py::test_the_set_scaling_reads_a_flagged_number_where_its_flag_is_up` and
  `tests/test_hybrid.py::test_the_spread_reads_finite_rows_only_and_refuses_when_none_are_left`.
- **The inputs' excursion check stands behind the clipping.** The clipping maps an input beyond the
  training rows' range to the range's edge, so a recording whose amplitude lies outside the box,
  which only its log scale carries, or whose flag takes a value the training rows did not hold,
  reads in the representation as an ordinary recording at the edge, and its Mahalanobis distance
  cannot flag it. Guard: `core.SBI.hybrid.excursions` measures how far each of a recording's
  numbers, its offset and its log scale lies beyond the scaling's range, in units of the range's
  width, the largest of them, a range of no width (a number that never moved over the training rows)
  taken as one unit wide, so that a rare flag's other value lies a finite way out and cannot make the
  threshold infinite; `fit_spread` sets its threshold at the 99.9th percentile over the validation's
  finite rows, beside the distance's; a threshold that is not finite is said in a warning record;
  and a score that is not finite, a NaN representation of a finite row's or an excursion against a
  bound that is not a number, reads infinite, where as NaN it would lie past no threshold and make a
  validation's threshold NaN. Pinned by
  `tests/test_hybrid.py::test_an_input_beyond_the_training_range_is_flagged_by_its_excursion`
  (a log scale beyond the range read by the network exactly as one at its edge, and flagged),
  `::test_a_number_constant_over_the_training_rows_is_measured_one_unit_wide`,
  `::test_a_threshold_that_is_not_finite_is_said_in_a_warning` and
  `::test_a_finite_row_whose_score_is_not_finite_lies_infinitely_far`.

### Memory and devices

The planner, the ladders and the recovery order are in
[Memory planning and out-of-memory recovery](architecture.md#memory-planning-and-out-of-memory-recovery).

- **`torch.cuda.mem_get_info()` overstates free memory on Windows.** Under WDDM it counts other
  processes' evictable surfaces as free, so a batch sized from it plans against memory it does not
  have and fails as a raw driver `AcceleratorError`. Read `nvidia-smi` when measuring by hand.
  Guard: `config.memory_budget_elements` is only a hint, `memory._BUDGET_CAP_ELEMENTS` learns the
  real ceiling from failures, and `memory.is_oom` accepts the raw error.
- **The learned cap is credited once a unit of work, not once a call.** After an out-of-memory error
  the learned cap climbs back a step only after so many clean units of work. Credited once a call,
  the many calls of a unit let it back up within a few units, and the throttle never held: a chi
  batch of the earlier design's training made 1 + K calls, and a busy card failed again every few batches; the
  set simulation call makes many parts a batch, and on a card whose free memory reads high a part
  would fail, and be run again, every few batches for the whole training. Guard: the set simulation
  call credits once a batch, however many its parts (`core.SBI.set_simulation`;
  [Memory planning](architecture.md#memory-planning-and-out-of-memory-recovery)). Pinned by
  `tests/test_set_simulation.py::test_a_batch_is_one_unit_of_work_for_the_learned_cap_however_many_its_parts`.
- **The allocator variable is `PYTORCH_CUDA_ALLOC_CONF`.** On this build (torch 2.9.0) the name
  torch's own deprecation warning recommends is ignored without a word. Guard: `core.config` sets
  this one with `setdefault` at import, so an operator's export wins. Test any allocator experiment
  with a deliberately invalid value first.

### Randomness and reproducibility

What a seed buys, and on which devices, is in
[Seeding and reproducibility](architecture.md#seeding-and-reproducibility).

The traps of the earlier design's randomness (its chi probes' own generator, its training's initial states
drawn from numpy's global stream, its Fisher rotation, which a resume reused from its cache, and its cache's
shards) went with it. A set training's draws are the seeds its record names
([Seeding and reproducibility](architecture.md#seeding-and-reproducibility)).

### Module layout

- **`core/config.py`'s constants are snapshotted at import**, so assigning `config.NAME` later is a
  silent no-op for a module that imported it by name, and moving a constant can change which value
  a caller sees ([Stages and compositions](architecture.md#stages-and-compositions) has the
  mechanism). No guard; the three fixes in use are not interchangeable: read through the module at
  the moment of use, for a process-wide
  switch (`config.SIM_VRAM_CEILING_GIB`); carry it on the configuration,
  for anything a trained record must describe (the fields a record names); or take it as an
  argument that defaults to the constant, for a per-run setting (the stages' arguments).
- **An edit inside the code a kept training names makes every kept training unresumable.**
  `core.SBI.set_fit_state.SET_FIT_CODE` names the functions and classes that build or train the
  network; a kept training records a digest of each as the process loaded it, with the libraries,
  the card's kernel sources and NVRTC's version. Any edit inside one of them, a comment included, or
  another library refuses every resume of a training kept before it, naming what changed; an edit
  outside them changes nothing. Guard: the refusal itself, made before anything is read
  (`tests/test_set_training.py::test_a_resume_refuses_a_changed_code_digest`). Before editing them,
  look for a kept training you mean to resume (the Training step's list of kept trainings, or
  `artifacts list fit`) and finish it first.
- **A transform pickled inside a posterior must not be torch's own inverse.** A posterior is saved
  whole, its training prior inside it, and torch's `t.inv` holds the transform it inverts in an
  attribute torch clears whenever a transform is pickled: a prior built on it comes back from disk
  unable to draw a single point (the Laplace diagnostic once failed so on every stored posterior).
  Guard: `core.SBI.reparam.kept_inverse`, which the latent rescale prior is built on, computing the
  same numbers; `tests/test_artifact_store.py` draws from a posterior read back from disk.

### Reading diagnostics

How the earlier design's tests were read is in
[Reading calibration honestly](science.md#reading-calibration-honestly); these two readings hold for a
set posterior's calibration and predictive check too. No guard enforces them.

- **A flat SBC is not informativeness**: a posterior that returns the prior is flat by
  construction.
- **The best-fit table is not recovery**: its score says a draw sits inside the predictive cloud,
  not that it matches the truth.
