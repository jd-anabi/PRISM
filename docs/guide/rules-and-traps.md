# Rules and traps

Checked against commit ff7f5cb7.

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

**The model and solver contract.** There is no model base class (`core/Models/__init__.py` is
empty): a model is whatever the simulator and the solver can call, and a break in the contract fails
silently.

- `f(x, t)` is the drift, `(batch, d)` in and out. `t` is the solver's integer step index within the
  current time segment, not a time, and the drive is folded into the drift, which reads
  `self.force[:, channel, t]`: added to a drift by every built-in model and by a model of your own
  that declares no entry point, and read wherever its drifts name an entry point by one that
  declares some. There is no separate force method. `Simulator.simulate`
  (`core.Simulator.simulator`) slices the drive to each segment, so that index reads the right
  values.
- `g()`, or `g(x)` when the noise depends on the state (`state_dep_drift=True`), returns a
  `(batch, d)` vector of diagonal noise amplitudes, which the solver (`core.Solvers.sdeint`)
  multiplies elementwise; a noiseless channel is 0. `core.Models.bp_model_steady.BPModelSteady.g`
  still returns full `(batch, d, d)` matrices, which the solver does not consume: do not copy it. No
  shipped bounds file reaches it, because every BP box declares 17 parameters, which selects the full
  model (`core.Simulator.bp_simulator.BPSimulator`).
- `force` is a plain attribute that the simulator overwrites once per segment
  (`self.sde.force = ...`); assigning the simulator's own `force` property instead rebuilds the
  whole model. The model also carries `device`, to which the solver moves the initial state.
- Construction is positional, so the parameter order in the bounds file must equal the model's
  argument order. Each built-in simulator's `_set_up_model` calls
  `Model(*torch.unbind(params, dim=1), force, ...)`, and a failed construction raises
  `core.Simulator.simulator.SimulationError`, chained to its cause.
  `core.Simulator.user_simulator.UserSimulator` hands the same columns, in the same order, to
  `UserModel` as one tuple after the compiled definition, and raises a plain `RuntimeError`.
- The observable is state column 0 on every path: most `core.SBI.pipeline.gen_obs` callers ask for
  `var_idx=0`, so that only that variable is copied; the identifiability Jacobians take row 0 of the
  full result; and the prior screens index row 0 of what
  `Simulator.simulate` returns. A user model's first variable is its observable.
- The solver takes its step from its caller; it never derives one from times. A run on a recording's
  frames hands `Simulator.simulate` the record clock's plan, the transient at `dt_nd_min` and the
  recorded part at its own step, and `core.SBI.pipeline.gen_obs` refuses a call that names neither a
  clock nor a step, so a step read off the time grid cannot slip back in. Handed a plan, it takes the
  corrected step (stochastic Heun) for a model that declares `admits_corrected_step` and the plain Itô
  Euler–Maruyama step for any other; a new model, or a model of your own whose noise for a variable
  names that variable, directly or through the named intermediates it reads, keeps the plain step.
  Only the prior's stability screens, which hand no plan,
  take the plain step for every model and read the step once from the grid's first interval
  ([The solver, CUDA graphs and reproducibility](architecture.md#the-solver-cuda-graphs-and-reproducibility),
  [The record clock](architecture.md#the-record-clock)).
- On CUDA a model that has a TorchScript `compiled_step` (and, for the corrected step,
  `compiled_corrected_step`) takes the compiled path (`sdeint.Solver.euler_compiled`,
  `heun_compiled`), which never calls `f`: it passes `compiled_params()` into the step by position,
  the same tuple into both steps, so that tuple's order is load-bearing and a new parameter is only
  ever appended (`NadrowskiModel.compiled_params`). A reordering binds parameters to the wrong names with no error,
  and the CPU suites, which run the plain loop, never see it.

**The force-channel rule.** `core.forcing.n_force_channels` is the one answer to how wide a drive
tensor must be, and it is a property of the model's drift, not of the drive a cell declares: one
channel for Nadrowski and BP; two for Hopf, whose drift reads channel 1 whether or not the cell
declares a second amplitude; for a user model, its compiled definition's `n_drive_channels`, one per
entry point when it declares entry points, and otherwise one per state variable, each added after
that variable's drift, the drive chi mode fills on the first variable's channel. A tensor sized from
the cell's drive is too narrow for Hopf, and one sized by the number of state variables made the
largest tensor of a training batch three times too big for Nadrowski and five times for BP. The
prior stage's stability screen of a user model (`core.SBI.prior_screen.simulator_screen`) hands
every simulation a zero drive of that width; the screen on a typed model's own kernel
(`core/SBI/set_prior.py`) hands none, its recordings spontaneous. Pinned by
`tests/test_user_models.py::test_the_drive_width_follows_the_entry_points`.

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

**Everything is non-dimensional.** Drift and noise are written without units. Physics enters only
through the rescale parameters `x_scale`, `t_scale` and `f_scale`, which are inferred with the rest,
not derived, apart from the two exceptions [Nondimensionalisation](science.md#nondimensionalisation)
lists. Nothing non-dimensionalises a value automatically, and a frequency is cycles per cell time
unit throughout, converted from hertz by `SimConfig.freq_si_to_cell` alone.

**The conditioning layout.** Every conditioning row is
`[41 summary features | 8 valid flags | log T_obs | forcing or chi block]`, and one constructor builds
it, `core.SBI.statistics.conditioning_rows`, which training, the simulated and experimental
observations and the posterior predictive check all call. In the chi block a dead slot, a pad or a
masked probe, is exactly 0.0 in all six channels (`core.SBI.chi.pack_probe_block`), so it is bitwise
inert and no finite-value filter drops its row; a probe that failed is masked, never packed as a
live-looking value. The widths and the reasons are in
[Conditioning features](science.md#conditioning-features). Pinned by
`tests/test_chi_set_encoder.py::test_packer_round_trips_and_masks_failures` and
`tests/test_chi_set_encoder.py::test_a_failed_probe_is_masked_not_a_phantom`.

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
([Memory planning](architecture.md#memory-planning-and-out-of-memory-recovery)). The simulation
pipeline also reads two environment variables of its own
([Environment variables](command-line.md#environment-variables)). Pinned by
`tests/test_user_sbi.py::test_build_posterior_takes_the_budget_as_arguments_because_the_constants_are_snapshotted`,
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

- plain `ValueError`s: a narrowing round's refusal when every direction loads on
  t_scale (`core.SBI.truncate.region_from_posterior`, reached before any simulation), and the
  simulation cache reader's refusals that the `ablation` diagnostic reaches (two shards that overlap,
  a shard of the wrong size, fewer batches than committed: `core.SBI.training_checkpoint.load_rows`).
  The `ablation` diagnostic's own refusals about its simulation cache and its network
  (`core.diagnostics.ablation.channel_ablation`) and the Laplace identifiability check's refusal of a
  posterior with no latent training prior (`core.diagnostics.identifiability`, refused only for more
  than one evaluation point) are each a `Refusal` with the field `posterior`, so the window names the
  control and the tool ends the line with `(--posterior)`. A narrowing round's
  refusal of a narrowed parent drawn around another observation is a `Refusal` with the field
  `observation`, and ends with `(--observation)`. The command-line tool's refusal of an unsupported
  model (`core.tool.config_args.make_cfg`) is a `Refusal` with the field `model`, and ends with
  `(--model)`. Pinned by
  `tests/test_tool.py::test_an_unsupported_model_is_a_refusal_naming_the_model_flag`,
  `tests/test_diagnostics.py::test_the_input_use_check_refuses_with_the_posterior_field_before_anything_is_spent`,
  `tests/test_diagnostics.py::test_the_input_use_check_holds_no_plain_value_error`,
  `tests/test_diagnostics.py::test_identifiability_across_the_prior_refuses_a_posterior_with_no_training_prior`
  and
  `tests/test_conditioning_repair.py::test_a_non_amortized_parent_is_refused_on_another_observation`;
- a store lookup's error for a reference that resolves to no record carries no field in the loaders
  (`core.artifacts.store.ArtifactStore.load_prior`, `load_posterior`, `load_observation`,
  `load_calibration`, `load_inference`, `load_diagnostic`) and in `get`, `path` and `rename`;
  `set_note`, `delete` and `read_log` name the field `artifact`;
- a units-file refusal carries the field `units`, which no flag answers;
- the four keys of a run plan (`plan`, `chi_mode`, `reparam_rotate`, `expected_epochs`) map to no flag
  in the tool's table (`--chi` sets chi mode, but no refusal of the tool's carries the key): the tool
  reads no plan, so none of them is ever a refusal of the tool's. A rebuilt step names the row for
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

How the tool prints each is in [Exit codes](command-line.md#exit-codes). Pinned by
`tests/test_refusals.py::test_every_field_key_has_a_flag_and_every_key_literal_under_core_is_registered`,
`tests/test_nav_and_gating.py::test_every_field_key_has_a_window_control_and_the_fix_sentences_name_it`
and `tests/test_refusals.py::test_every_domain_error_is_a_refusal_and_carries_a_field`.

**No chi override for anything that trains or infers.** The chi band, the chi drive amplitude and
the cycle floor below which a probe is masked come only from `core/config.py` (`CHI_FREQ_BOUNDS`,
`CHI_F0`, `CHI_MIN_CYCLES`); no front end sets them for a run.

- `core.SBI.run_guards._assert_chi_config_is_deliberate` refuses a chi configuration whose band or
  drive differs from `core/config.py`'s, with no override: `build_prior` and `build_posterior` run it
  before the first simulation, `probe_mask` before its audit, and `ArtifactStore.load_posterior`
  before any comparison and before the payload is read. A different band or drive means editing
  `core/config.py` deliberately. The probe count is not checked, on purpose: it is what one
  observation supplies, and training draws its own for every batch.
- The window offers no chi setting: it trains no posterior of today's design
  ([The inference settings](window.md#the-inference-settings)).
- `ArtifactStore.load_posterior` refuses a chi posterior whose band, drive, lock-in ceiling or slot
  count differs from the loading configuration's.
- The cycle floor is outside the cache's identity and every record a load compares
  ([The artifact store](architecture.md#the-artifact-store)); see
  [The chi probe set and its Fisher](#the-chi-probe-set-and-its-fisher).
- The `probes` checks may take their own frequency, drive and ceiling grids because they only
  measure: none of their grids reaches a configuration or the training generator
  ([probes](command-line.md#probes)).

Pinned by
`tests/test_artifact_consistency.py::test_a_chi_run_at_a_non_default_band_is_refused_before_the_simulation_spend`,
`tests/test_artifact_store.py::test_load_posterior_refuses_a_chi_posterior_trained_at_another_drive`,
`tests/test_nav_and_gating.py::test_the_chi_drive_and_band_stay_fixed_and_no_draft_carries_them`
and
`tests/test_diagnostics.py::test_a_probes_run_leaves_a_training_configuration_and_config_py_untouched`.

**A narrowed parent is refused around another observation, with no escape hatch.**
`core.orchestrator.tsnpe_round` refuses a narrowed parent posterior with any observation but its
own, before the region is drawn, and no acceptance answers it: a narrowed posterior is valid only
near its own observation, so a region drawn from it anywhere else is drawn where its flow
extrapolates. Draw the round around the parent's own observation, or start from an amortized
posterior. Pinned by
`tests/test_conditioning_repair.py::test_a_non_amortized_parent_is_refused_on_another_observation`.

**A persisted value that defines what is measured is compared with `core/config.py` before the
spend.** A remembered preference is harmless; a remembered measurement definition outlives the change
to `core/config.py` that retired it, which once cost a multi-day run
([What the window remembers](window.md#what-the-window-remembers)). So the inference steps remember
selections (the model and the experiment for training, the bounds file, the pickers of saved records,
the cell file with its model, the mode, the recordings' files and their drives' kinds and
frequencies, the design, the training budget and the narrowing round's) and no science setting: every
science setting opens at `core/config.py` on every launch (step 1's statistic sets at the generic
numbers whole and the learned part), the recordings' amplitudes and frame intervals open blank at
every launch, a plan fills a form only when asked and only its name and time are remembered, as a hint, a
consent is answered by the session that runs, and step 1 no longer shows the band and drive,
which stay fixed in `core/config.py`. `_assert_chi_config_is_deliberate`
compares them with `core/config.py`, not with another record, before the first simulation. A setting
persisted in future that defines the measurement needs the same comparison. Pinned by
`tests/test_settings_persistence.py::test_science_knobs_open_at_config_and_are_not_written`,
`tests/test_settings_persistence.py::test_the_config_tab_science_knobs_open_at_config_and_are_not_written`,
`tests/test_nav_and_gating.py::test_amplitudes_and_frame_intervals_open_blank_and_are_never_written`
and `tests/test_settings_persistence.py::test_the_written_keys_are_exactly_the_remembered_table`.

**A pre-flight reads its configuration from the same place as the run it clears.** Smoke runs that
built their configuration from `core/config.py` were once green while the window, restoring its own
saved band, was about to train on another: no measurement of a pre-flight can reveal that. So the
band and drive check lives on the path both front ends share (`core.SBI.run_guards`, run by the
stages in `core.orchestrator`) and compares against `core/config.py`; both front ends build their
configuration through `core.cli.make_sim_config` (the window through `core.gui.session.ConfigDraft`,
the tool through `core.tool.config_args.make_cfg`); and `smoke` runs the same stages.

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

## Narrowing-round safety rules

A narrowing round (TSNPE, `core.orchestrator.tsnpe_round`) draws a region around one observation
from a posterior and trains a new posterior on the prior restricted to it
([tsnpe](command-line.md#tsnpe)). The reasoning behind each rule is in
[Narrowing rounds](science.md#narrowing-rounds); this table says what each prevents, where the code
enforces it and the test that pins it.

| rule | what it prevents | where it is enforced | the test that pins it |
|---|---|---|---|
| **The truncated-prior rule:** a narrowing round draws from the prior restricted to the region, never from the posterior | tempering: intervals that narrow round after round with no new information, while SBC stays flat | `core.orchestrator.build_posterior` wraps the training prior in `core.SBI.truncate.TruncatedLatentPrior`, which rejection-samples the prior and whose `log_prob` is the prior's inside the region and −∞ outside; `tsnpe_round` hands the stage only the region | `tests/test_conditioning_repair.py::test_the_proposal_is_the_TRUNCATED_PRIOR_and_not_the_posterior`; `tests/test_conditioning_repair.py::test_the_truncated_prior_is_the_base_density_inside_and_minus_inf_outside` |
| **The observation-digest rule:** a round refuses unless the stored observation matches | a region, which deletes support for good, drawn around data nobody recorded, or a narrowed posterior that can never be checked against its own observation | `orchestrator.build_truncation_region` takes a stored observation record and re-checks its digest; `build_posterior` refuses a region that names no observation before any simulation; `tsnpe_round` refuses a narrowed parent with another observation; `ArtifactStore.load_posterior` refuses a narrowed record whose region names none | `tests/test_artifact_store.py::test_a_round_whose_region_names_no_observation_is_refused_before_the_spend`; `tests/test_conditioning_repair.py::test_a_non_amortized_parent_is_refused_on_another_observation` |
| **The narrowed-model rule:** a narrowed posterior is marked as such and never loads or infers as a broad one | a flow that saw rows only inside its region, extrapolating with confidence everywhere else | `core.artifacts.manifest.validate` (the amortized flag must agree with the region); `ArtifactStore.load_posterior` (refused without `Accept(truncated=True)`); `orchestrator.infer_and_visualize` and `simulated_inference` (another observation refused without `Accept(other_observation=True)`); `orchestrator.build_experiment_observation`, its `drawn_around` handed on by `experimental_inference` (recordings that build another observation refused once built, before it is written, without the same acceptance); each acceptance is recorded | `tests/test_artifact_store.py::test_a_posterior_manifests_amortized_flag_must_agree_with_its_region`; `tests/test_artifact_store.py::test_a_non_amortized_posterior_needs_accept_and_the_flag_is_recorded`; `tests/test_artifact_store.py::test_simulated_inference_refuses_a_non_amortized_posterior_before_it_simulates`; `tests/test_artifact_store.py::test_recordings_for_another_observation_of_a_narrowed_posterior_are_refused_before_it_is_written`; `tests/test_artifact_store.py::test_a_narrowed_posteriors_own_recordings_built_again_pass_and_others_are_refused`; `tests/test_tool.py::test_validate_refuses_a_non_amortized_posterior_without_accept_truncated` |
| **The eigenbasis rule:** the region is cut in the rotation's leading directions, flat ones left full width | barely constrained directions cut on noise | `core.SBI.truncate.region_from_posterior` takes intervals on the leading directions of the parent's latent only; `build_posterior` wraps the truncated prior around the rotated latent prior; `tsnpe_round` refuses more directions than the latent has | `tests/test_conditioning_repair.py::test_the_region_is_built_over_the_leading_fisher_directions_only`; `tests/test_conditioning_repair.py::test_tsnpe_round_refuses_bad_direction_counts_and_hpd_levels_before_any_spend` |
| **The unweighted-draws rule:** the region comes from unweighted posterior draws, not best fits | a second, undeclared likelihood, with the discrepancy measure as a hidden setting | `truncate.region_from_posterior` takes per-direction quantiles of the flow's own draws (20,000, seeded from the observation), with no ranking step | structural, no dedicated test |
| **The generous-region rule:** a 99.9 % region, with the truth-outside rate watched | a tight region deleting support no later round can recover | `truncate.DEFAULT_HPD`; `tsnpe_round` refuses a level outside (0, 1) and warns below 0.99; `build_posterior` reports, for a round around a simulated cell, whether the truth lies inside each truncated direction (`TruncationRegion.containment`), records it in `training.truth_containment` and warns when it is outside, and logs the fraction of the prior the region kept | `tests/test_conditioning_repair.py::test_tsnpe_round_refuses_bad_direction_counts_and_hpd_levels_before_any_spend`; `tests/test_conditioning_repair.py::test_a_tight_hpd_warns_through_the_preflight_channel_and_still_runs`; `tests/test_conditioning_repair.py::test_a_narrowing_round_reports_and_records_whether_the_truth_lies_inside_each_direction`; `tests/test_conditioning_repair.py::test_a_region_reports_containment_per_truncated_direction` |
| **The cost-on-screen rule** | a round, a full simulation campaign, started without its cost in view | today's design is trained and narrowed from the command line alone, where `build_posterior` logs its `[budget]` line on every training run, a round's among them; the window trains and narrows only on sets of recordings, whose cost line is in the table below | `tests/test_artifact_store.py::test_the_budget_line_prints_with_default_arguments` |
| **The region-carries-its-basis rule:** the child reuses the parent's rotation, never recomputes it, skips directions loaded on t_scale, and names its base prior | a region drawn in one rotation and enforced in another: one such round kept 0.01 % of its parent posterior and lost the truth | `build_truncation_region` records the parent's rotation, a probe of its training bijection, the observation's digest and the parent's prior fingerprint; `build_posterior` trains in that rotation without running the Fisher and refuses a basis mismatch (`TruncationRegion.check_basis`), a rotation setting that disagrees, a resumed cache from another region or rotation (`TruncationRegion.check_checkpoint_V`) and another prior (`run_guards._assert_prior_matches_region`); `region_from_posterior` skips a direction loaded on t_scale above `truncate.t_scale_loading_max` | `tests/test_conditioning_repair.py::test_a_region_measured_in_one_basis_is_refused_in_a_sign_flipped_one`; `tests/test_conditioning_repair.py::test_build_truncation_region_records_the_parents_basis`; `tests/test_conditioning_repair.py::test_a_truncated_round_refuses_a_prior_other_than_the_parents`; `tests/test_conditioning_repair.py::test_a_t_scale_loaded_direction_is_excluded_from_the_region`; `tests/test_user_sbi.py::test_a_tsnpe_round_reuses_the_parents_basis_and_refuses_every_mismatch`; `tests/test_user_sbi.py::test_a_truncated_round_routes_to_its_own_checkpoint_and_the_amortized_digest_is_untouched` |
| **The calibrate-on-the-region rule** | a calibration drawn from the full prior, which reports a miscalibration that is not one | `orchestrator._calibration_prior`, shared by `validate_calibration` and `core.diagnostics.sbc_repeats`, restricts the rotated calibration prior to the region after checking its basis; `orchestrator._sbc_reference_sample` draws the rank test's reference from that same proposal, t_scale override included | `tests/test_user_sbi.py::test_calibration_theta_star_lies_inside_the_region_when_one_is_given`; `tests/test_diagnostics.py::test_the_calibration_draw_is_three_helpers_with_the_stratification_seam` |

Three rules are still only prose; nothing in the code enforces them.

- **The rate of truths outside the region.** Each round reports and records its own answer, per
  direction, but nothing keeps a rate across rounds, and a round around a bench recording has no
  truth to check.
- **A region cut in the box when the parent has no rotation.** A parent trained with the rotation
  off yields a region on its latent box axes, taken in the bounds file's order (t_scale's own axis
  skipped), not ranked by how well each is constrained; `build_posterior` checks only that the
  round's rotation setting agrees with the region's, so nothing refuses or warns.
- **The −log P(A) inflation, printed, not corrected.** A narrowed posterior's informativeness is
  measured against the full prior; `validate_calibration` prints the inflation beside the kept
  fraction, from the rejection sampler's acceptance before the t_scale override, and records the
  total unadjusted.

## Narrowing-round safety rules for a set posterior

A set posterior's narrowing round (`core.SBI.set_rounds.round_sets`,
[sets round](command-line.md#sets-round)) keeps the nine rules above on a path of its own, with no
rotation: its region is cut along the parent's own principal axes
([Narrowing a set posterior](science.md#narrowing-a-set-posterior)). This table says how the set path
keeps each rule, where it is enforced and the test that pins it; today's rounds keep them as the table
above says.

| rule | as the set path keeps it | where it is enforced | the test that pins it |
|---|---|---|---|
| **The truncated-prior rule** | the round's rows, and its flow's z-scoring, are drawn from the prior restricted to the region, nothing reweighted | `core.SBI.set_training.RegionPrior`: the base prior's log density inside the region and −∞ outside, drawn by rejection, holding no history, so a resumed round draws what the round that never stopped drew; `set_training.RowDraws` draws its z-scoring and every row from it when it is given a region; `set_training.trained_posterior` refuses, before any row is drawn to train on, a region that keeps none of the prior, too little of it for the rejection's most rounds to be expected to draw the z-scoring's rows, or too little inside the fine-step guard | `tests/test_set_training.py::test_the_truncated_prior_is_the_base_density_inside_and_minus_inf_outside`; `tests/test_set_training.py::test_every_row_lies_inside_the_region_redrawn_rows_included`; `tests/test_set_rounds.py::test_a_round_refuses_a_region_it_cannot_draw_its_rows_from_before_any_spend` |
| **The observation-digest rule** | a region is drawn around a stored observation `sets infer` wrote, its draws seeded from the observation's digest; a narrowed parent around another observation is refused | `set_rounds.region_of` reads the observation's record, which `core.SBI.set_inference.load_set_observation` checks against its digest; `round_sets` refuses a narrowed parent whose region was drawn around another digest; the record names the observation among its parents and its digest among its fingerprints; `core.SBI.set_records.load_set_posterior` refuses a region whose parent is not its record's | `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend` (the narrowed parent around another observation); `tests/test_set_rounds.py::test_a_narrowed_set_posterior_loads_only_with_accept_truncated` |
| **The narrowed-model rule** | a narrowed set posterior's record says `amortized: false`; it loads only with the consent to read a narrowed posterior, reads another observation only with the consent to read one, and never reads another design | `set_records.write_set_posterior` (the flag and the region); `set_records.load_set_posterior` (refused without `Accept(truncated=True)`); `set_inference.narrowed_reading`, run by `infer_sets`, by `infer_cell_sets` and by `core.SBI.set_predictive.predictive_check_sets` on a recorded observation (another observation refused without `Accept(other_observation=True)`, another design refused whatever is accepted, `set_inference.refuse_another_design`); `core.SBI.set_calibration.design_of` (another design refused for a check); each consent recorded in the reading's `results.accepted` | `tests/test_set_rounds.py::test_a_narrowed_set_posterior_loads_only_with_accept_truncated`; `tests/test_set_inference.py::test_a_narrowed_set_posterior_reads_another_observation_only_with_accept_other_observation_and_records_it`; `tests/test_set_inference.py::test_a_narrowed_set_posterior_never_reads_another_design`; `tests/test_set_predictive.py::test_a_narrowed_posterior_reads_a_recorded_observation_as_an_inference_does`; `tests/test_tool.py::test_the_sets_consents_reach_the_loader_and_the_stage_only_when_given` |
| **The eigenbasis rule** | the region is cut along the parent's own principal axes in the coordinates its flow was trained in, the best constrained first, the rest left full width | `set_rounds.principal_region`: the draws' covariance, its eigenvectors in ascending variance, each made to point where its largest entry is positive, intervals on the first K only; `round_sets` refuses more directions than the box's parameters | `tests/test_set_rounds.py::test_the_axes_are_the_draws_principal_axes_in_the_parents_coordinates`; `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend` |
| **The unweighted-draws rule** | the region comes from 20,000 unweighted draws of the parent, a draw that is not finite left out and counted | `set_rounds.drawn_at`, seeded from the observation's digest, the level, the count of directions and the number of draws; `set_rounds.principal_region` takes per-direction quantiles, with no ranking step | `tests/test_set_rounds.py::test_the_axes_are_the_draws_principal_axes_in_the_parents_coordinates` (the same draws from the same digest) |
| **The generous-region rule** | a 99.9 % region by default, below 0.99 warned, and the truth's place and the share of the prior kept recorded | `truncate.DEFAULT_HPD`; `round_sets` refuses a level outside (0, 1), warns below 0.99 and, for an observation whose record holds the truth it was simulated from, records its place along each direction narrowed (`set_rounds.SetRegion.containment`) in the posterior's `training.round.truth`, warning of each direction it lies outside; `set_training.trained_posterior` logs and records the share of the prior the region keeps (`training.round.prior_kept`) | `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend`; `tests/test_set_rounds.py::test_round_sets_warns_below_0_99`; `tests/test_set_rounds.py::test_a_round_reports_whether_the_truth_lies_inside_each_direction`; `tests/test_set_rounds.py::test_a_tiny_round_runs_on_the_card` (the shares recorded) |
| **The cost-on-screen rule** | the round's cost is logged before anything is simulated, and the window's Narrowing round step says it before the press | `set_training.trained_posterior` logs the round's line (its rows a pass, its validation rows, its most passes, its budget in minutes and its seed), the share of the prior the region keeps and the set trainer's batch line before any row is drawn to train on; the Narrowing round step's "Before you start" (`core.gui.step_facts.round_facts`) says what the round uses, its trainings and their total time on the card, a level under 0.99, that the posterior made replaces the one in use, and the memory limit | structural, no dedicated test |
| **The region-carries-its-basis rule** | the region records the parent's axes, its z-scoring and its id, the observation's digest, the design and the prior's fingerprint; a round reuses them and never recomputes them; no direction is skipped, since a row past the guard is drawn again whole | `set_rounds.SetRegion` (its body in the record, `as_body` and `from_body`); `SetRegion.check_basis` (another parent, or another z-scoring, bit for bit, refused); `round_sets` refuses a parent of another prior, and a resumed round, or a round of an average continued after its last finished training, of another level, count of directions or observation, or one whose finished trainings were narrowed around another observation record (`set_average.refuse_another_observation`, the comparison the round's average makes); the region's digest in the kept training's identity (`set_training.fit_identity`), so a kept round resumes in its own region alone; a kept round is resumed only as a round, and a kept training of the family only as a training (`set_training.trained_posterior`, `round_sets`); `set_training.RowDraws` draws a row past the guard again whole | `tests/test_set_rounds.py::test_a_region_is_refused_in_another_basis`; `tests/test_set_rounds.py::test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend` (another prior); `tests/test_set_rounds.py::test_a_kept_round_resumes_only_as_a_round_and_a_kept_training_only_as_one`; `tests/test_set_rounds.py::test_a_round_continuation_that_cannot_be_made_is_refused_before_anything_is_trained`; `tests/test_set_rounds.py::test_a_round_continued_or_resumed_with_another_observation_record_is_refused_before_any_training`; `tests/test_set_rounds.py::test_a_kept_round_stopped_after_a_pass_resumes_to_its_end` (on the card); `tests/test_set_training.py::test_every_row_lies_inside_the_region_redrawn_rows_included` |
| **The calibrate-on-the-region rule** | a narrowed posterior's calibration, predictive check, step check and input use draw their truths from the region, at the round's design | `set_calibration.row_draws` hands `RowDraws` the posterior's region and its round's design (`set_rounds.designs_at`), for the calibration's and the predictive check's truths at a design, the step check's at half the step and the input use's rows; `set_calibration.design_of` refuses another design; `set_calibration.drawn_inside` refuses, under the posterior, a region its truths or rows cannot be drawn inside | `tests/test_set_rounds.py::test_a_calibration_of_a_narrowed_posterior_draws_its_truths_inside_the_region`; `tests/test_set_rounds.py::test_a_checks_region_it_cannot_draw_from_is_refused_under_a_flag_its_mode_takes` |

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

As for today's rounds, nothing keeps a rate of truths outside the region across rounds, and a round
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
- **Give a table cell an explicit background, never `"none"`.** A transparent cell shows the figure's
  background behind text coloured for the axes, and once left the best-fit table blank. Guard:
  `visualizers._param_table` pins every cell to the axes surface. Pinned by
  `tests/test_figures.py::test_the_parameter_table_is_readable_against_its_own_cells`.
- **Drop and report non-finite draws before a quantile.** `torch.quantile` spreads one non-finite
  entry across the whole reduction and refuses an input over 2**24 elements; one divergent draw in a
  thousand once erased a predictive band with no message. Guard: `core.SBI.overlay.psd_band` drops
  non-finite rows and returns how many, `overlay.cycle_average` masks them before binning, and
  `overlay._column_quantile` works in chunks under the size limit. Report the count: it is a finding
  about the posterior. Pinned by
  `tests/test_nav_and_gating.py::test_a_divergent_draw_does_not_erase_the_whole_psd_band` and
  `tests/test_nav_and_gating.py::test_the_cycle_average_masks_non_finite_samples_instead_of_binning_them`.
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

### Progress, the solver's sign of life and stopping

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
  single step, and the deepest, the segment bar, would sweep the run's count from 0 to 3 every few
  seconds. When nothing reports a percentage, as during sbi's training, the fit is found through
  sbi's printed epoch counter; without it the longest phase would say nothing. Guard:
  `core.gui.run.model.driving_row` and `fit_counter`. Pinned by
  `tests/test_vt_progress.py::test_the_row_that_drives_is_the_largest_non_degenerate_total` and
  `tests/test_vt_progress.py::test_the_fit_is_found_through_the_training_librarys_epoch_counter`.
- **The solver's sign of life is the step counter, never the bar's text.** A solver call shorter
  than its bar's refresh interval never paints a rate, which CUDA graphs made the norm. Guard: the
  run's controller hands the run's model `core.progress.SOLVER`'s count on every tick
  (`RunModel.solver`), and a count that moved is a sign of life. The solver bar is found by its
  description (`config.SOLVER_BAR_DESC`) only to keep it from measuring the run, which it would
  otherwise do every time; and it stays enabled, because the stop's checkpoint and the run's silence
  warning depend on its writes. `vt.parse_rate` still inverts tqdm's `s/it`, though nothing acts on
  the rate now. Pinned by
  `tests/test_vt_progress.py::test_a_moving_solver_count_is_a_sign_of_life_with_no_bar_drawn` and
  `tests/test_vt_progress.py::test_the_solver_bar_never_drives_and_never_counts_a_run`.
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
  catches `BaseException` and re-raises, as the cache commit in `pipeline.gen_training_data` does.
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
- **A typed model's prior is screened on its own kernel, each parameter by its name.** Today's prior
  stage screened a box with today's simulator, which hands its model the box's columns by their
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
  toolkit's own. Records and Your own models still use instances of the toolkit's
  message box. Guard: the session fixture `_no_modal_dialogs` records every message box and every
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
  model's file, the units file, its settings, the code that trains the network, the libraries, the
  card's kernel sources and NVRTC's version are what it was trained with; a kept training of today's
  design is listed on no step, since the window no longer trains that design: Records lists it and
  deletes it. Guard:
  `core.gui.panels.inference.resume.set_resume_problems` (and `set_round_problems` for a kept round)
  is asked before anything is read, and a kept training that cannot resume says why on its row and
  offers only Delete. Pinned by
  `tests/test_applied_and_pending.py::test_a_kept_set_training_that_cannot_be_resumed_says_why_on_its_row_and_its_resume_starts_nothing`.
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
- **Help text lives in the panel module's `HELP` dict.** Each badge takes it as `HELP[key]` through
  `core.gui.widgets.help_badge.add_help_row`, and Help assembles its reference from each section
  module's `HELP`, so text written only into a call shows as a badge and never reaches that
  reference. No guard: the panels follow the convention.

### Labels and units

These are conventions, and no guard enforces them.

- **Time axes are in seconds**, converted where the data are made
  (`orchestrator.generate_observations` builds its time axis in seconds). Never relabel the t_scale
  parameter's axis in seconds: its value is in the cell's time unit per model unit
  (`core.Helpers.labels.rescale_axis_label`).
- **`SimConfig.inferred_labels` returns LaTeX**, which matplotlib renders; Qt cannot, so the window's
  own labels are Qt's rich text (`labels.gui_forcing_label`), and a log line that prints a parameter's label
  shows the raw `$...$`.
- **Most figures are non-dimensional** and say "(ND)"; only the dimensional trace axes carry units.

### User-defined models

The rules themselves are in
[Defining a model of your own](recordings.md#defining-a-model-of-your-own); these are their guards.

- **Numbers are stripped before parameter names are found.** Otherwise the `e` of a number's
  exponent (`1e-3`) or the `x1F` of a hex literal becomes a dead parameter that shifts every
  positional binding after it. Guard:
  `core.Models.user_model._identifiers`.
- **`E` is an ordinary parameter; `pi` is the only constant.** Guard: `user_model._CONSTANTS`.
- **The model's parameter order must equal its bounds file's.** Otherwise every value binds to the
  wrong parameter with no error. Guard: `core.SBI.run_guards._assert_user_model_in_sync` refuses a
  drifted file.
- **A save commits with its JSON.** The registry knows a model by its JSON alone, so a save that
  failed part-way must never leave a JSON behind. Guard: `core.Helpers.model_store.save_user_model`
  writes the bounds, cell and units files first and the JSON last.
- **Re-fire a panel's model hook only on a real change.** The hooks reset the pickers, so firing
  after every save or delete would discard picker selections across the window. Guard:
  `MainWindow._refresh_model_combos`.
- **The builder refuses while a run is live.** A save registers the models of one's own again and
  refreshes every model list, which would fight the lock a run holds over the window's controls, and
  that lock does not reach a screen that is not a panel; Validate refuses alike, so that the two
  buttons answer the same. Guard: `ModelBuilderScreen._validate` and `_save` ask the run controller
  (`controller().is_live()`), as Your own models does before it deletes a model.
- **A misspelt part of a model file is refused, never read as a part left out.** A model read
  without its `entry_points` would read its drive's name as a parameter and take the drive per
  variable that chi mode fills; an entry point read with its `unit` and without its `scale` would be
  on the default scale, its drive a length per time, a force read as a velocity. Guard:
  `core.Helpers.model_store._check_version_4` refuses every key version 4 does not define, naming it,
  a variable's `forcing`, a drift or a noise strength that is not text, and an entry point that
  declares a unit without a scale, a scale without a unit, or a derived scale without its scale.
  Pinned by `tests/test_user_models.py::test_a_version_4_file_is_checked_strictly`.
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
  `::test_the_additive_noise_cache_reads_the_noise_through_its_intermediates`.
- **An older model file is refused wherever it was, in the same words, and reading it rewrites
  nothing.** Migrated first, a malformed driven drift would parse otherwise (the bracket the
  migration adds can close an unbalanced one), and the drive settings the old rules check would be
  gone. Guard: `core.Helpers.model_store._version_4_form` checks an older file by the version-3 rules
  and compiles a driven one as it is written before `to_version_4` migrates it, in memory. Pinned by
  `tests/test_user_models.py::test_a_version_3_file_is_checked_by_todays_rules_before_it_migrates`,
  `::test_a_version_3_drift_with_a_drive_is_compiled_as_written_before_it_migrates`,
  `::test_reading_a_model_file_rewrites_nothing_on_disk`,
  `::test_a_version_3_drive_becomes_an_entry_point_on_its_variable` and, for the entry point's name,
  `::test_a_migrated_entry_point_never_takes_a_taken_name`.
- **A model with a drive stays out of today's parameter inference.** Today's inference builds no
  drive at an entry point, so a model that declares one is kept out until it does. Guard:
  `core.registry.user_model_has_forcing`, true for a model that declares an entry point (a version-3
  drive is read as one), which `is_sbi_user_model` refuses. Pinned by
  `tests/test_user_models.py::test_a_model_with_a_drive_is_still_refused_by_inference`. The command
  line's [sets](command-line.md#sets) family, which drives a model at its entry points, admits one
  (`core.tool.config_args.make_cfg(..., entry_points=True)`), and every other command still refuses
  it. Pinned by
  `tests/test_tool.py::test_the_sets_family_runs_a_model_of_ones_own_whose_drives_enter_at_entry_points`.
- **The builder never drops a part it cannot show.** A save writes only what the form holds, so a
  model with random starts, intermediates, entry points or constants saved from it would lose them.
  Guard: `model_store.builder_view` and `ModelBuilderScreen.load_existing` open such a model
  read-only, every input, Validate and Save disabled, a drawn start shown in words in its box. Pinned
  by `tests/test_user_models.py::test_the_builder_opens_a_model_that_uses_version_4_parts_read_only`,
  `::test_a_random_start_opens_the_builder_read_only` and
  `::test_the_builder_opens_a_version_4_file_without_those_parts_for_editing`.
- **A drawn start is drawn where and as the built-ins draw theirs, and a start that is a number
  draws nothing.** Drawn from another stream, or one variable at a time, a model that declares the
  built-in's rule would start otherwise than the built-in under the same seed; and a model whose
  starts are all numbers that drew anything would move every draw after it, so that its runs were
  no longer what they were. Guard: `core.SBI.Priors.user_prior.drawn_inits`, which every place a
  start is made calls with the stream the built-in draws from there (numpy's global stream in
  training and in the prior's sweep and walk, a `RandomState(0)` in the Fisher rotation and an
  observation with no cell), which draws the variables that share a form and a range together in one
  call, and which, for a model whose starts are all numbers, returns the declared starts as before
  and calls no stream; `model_store._check_start` refuses any other start when the file is read.
  Pinned by `tests/test_typed_hair_bundle.py::test_the_typed_copy_starts_as_the_built_in_does`,
  `tests/test_user_models.py::test_a_fixed_start_is_unchanged` and
  `::test_a_variable_may_start_at_random_from_a_range`.
- **A whole start's bounds are whole numbers numpy can draw on every computer.** numpy's `randint`
  draws a C long, 32 bits wide on Windows, so a bound past −2147483648 to 2147483647 would pass the
  reader and fail at the first draw, in numpy's own words, in the middle of a prior's build or a
  training. Guard: `core.Helpers.model_store._check_start` refuses such a bound when the file is
  read, naming the variable and the key, on every computer alike, so that a model file reads the
  same everywhere. Pinned by `tests/test_user_models.py::test_a_variable_may_start_at_random_from_a_range`,
  which draws a start from both edges.
- **A model without intermediates or entry points computes as it always did.** Every model saved
  before version 4 without a drive is one, and chi mode drives it. Guard:
  `CompiledUserModel.implicit_drive`, under which `UserModel.f` and the generated steps
  (`core.Models.user_model._step_lines`) add each variable's channel after its drift, as they always
  did. Pinned by
  `tests/test_user_models.py::test_the_generated_steps_of_a_model_without_the_new_parts_are_unchanged`,
  which compares the source TorchScript prints for such a model's two steps with the source recorded
  before intermediates and entry points existed, so a torch upgrade that prints it otherwise fails it
  with no change of arithmetic, and by
  `::test_a_model_without_entry_points_keeps_one_drive_channel_per_variable`.
- **The typed 3D hair-bundle model is the built-in Nadrowski model, by name.** Its file and its
  input files are written by hand, its parameters in another order than the built-in's, so a slip
  would bind a value to the wrong name with no error. No guard in the code:
  `tests/test_typed_hair_bundle.py` compares its files with the built-in's, and its starts, drift,
  noise, generated steps, drive and a short run with the built-in's, by name.

### Experiments and their recordings

What an experiment file holds is in [The experiment file](recordings.md#the-experiment-file), and
how its recordings are simulated in
[An experiment's recordings](architecture.md#an-experiments-recordings).

- **A recording holds a whole number of frames, at least two, at a frame interval above 0.** A
  length between two frames would be cut to the shorter one without a word. Guard:
  `core.experiments.read_experiment` refuses (field `experiment`), when the file is read, a length
  that is not a whole number of frame intervals, to within a billionth of its count of frames, or
  that holds fewer than two, naming the recording's length by its place (`recordings[1].length`),
  and a frame interval that is not a finite number above 0, naming `frame_interval`; and
  `core.SBI.recordings.simulate_recordings` holds recordings handed in its place to the same rule,
  and refuses one that breaks it as a caller's mistake, a `ValueError`, rather than cut it short.
  Pinned by `tests/test_experiments.py::test_a_recording_is_a_whole_number_of_frames`,
  `tests/test_experiments.py::test_every_problem_is_named_by_its_place` (its frame intervals of 0,
  −1, NaN and infinity) and `tests/test_recordings.py::test_each_recording_has_its_own_length`.
- **A condition drives only an entry point the model declares.** A model that declares none has the
  drive chi mode fills, one channel per variable added after that variable's drift, which a
  condition must never reach, and a component on an entry point the model does not declare has
  nothing to drive. Guard: `core.SBI.recordings.refuse_conditions`, which `simulate_recordings`
  runs before anything else it refuses and before any tensor is built, refuses (field
  `experiment`) a condition with a component on an entry point the model does not declare, and any
  condition for a model that declares none, naming the condition, the entry point and the model.
  Pinned by `tests/test_recordings.py::test_a_condition_the_model_cannot_take_is_refused`.
- **A channel is scaled and offset only by a parameter the bounds file declares.** Otherwise the
  channel has no value to be multiplied or shifted by. Guard:
  `recordings.refuse_channel_parameters` refuses (field `bounds`), before anything is simulated, a
  channel whose `scale`, or whose `offset` given as a name, is no parameter the bounds file declares
  among its dimensional parameters, naming the channel and the parameter. Pinned by
  `tests/test_recordings.py::test_a_channel_scale_the_box_lacks_is_refused`.
- **A measurement noise of 0 draws nothing, and no noise is below 0.** A noise of 0 that drew would
  move the noise of every channel drawn after it, and a noise drawn from torch's global generator
  would move every simulation after it. Guard: on today's simulator, `recordings._channel` adds a
  channel's noise only when it is above 0, from the noise's own generator
  (`recordings._noise_generator`, seeded with the caller's `noise_seed`), never torch's global one,
  so a channel of noise 0 is the noiseless one, bit for bit, and a noise above 0 leaves the
  simulations' draws as they were; on a kernel, the kernel draws it from a stream of its own, keyed
  by `noise_seed` ([The fused simulator](#the-fused-simulator), below); and `read_experiment`
  refuses (field `experiment`) a noise that is not a finite number at least 0, naming the channel's
  `noise` by its place. The seed is 0 unless given, so calls left on it draw the same noise. Pinned
  by `tests/test_recordings.py::test_noise_of_zero_draws_nothing` and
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
- **An experiment's drive takes no `t_offset` and no `f_offset`.** The forced mode adds each row's
  `t_offset`, when the bounds file declares one, to its drive's times, and takes each row's
  `f_offset` off its drive before dividing it by the force scale
  (`core.forcing.build_nondim_force_tensor`). An experiment's drive reads neither:
  `core.drives.carrier` hands the force builder an index that names neither, and evaluates a step
  and an exponential on the clock's times itself, and the fused simulator's packed drive
  (`core.Solvers.fused.pack_drive`) holds only the components' settings and each entry point's
  scale. So on a box that declared either, the column would be inferred and never read, and a
  driven recording driven otherwise than the forced mode's run of the same settings, with no sign of
  it. Guard: `core.drives.entry_drive` refuses (field `bounds`),
  before it builds anything, a box that declares `t_offset` or `f_offset` whenever it is handed a
  component, naming the column and how an experiment says the same: a shift in time is a tone's
  phase, or a step's or an exponential's onset, and a constant force a tone's offset.
  `simulate_recordings` builds each condition its design records once, before the first recording
  is simulated, so a design that drives a recording on such a box is refused before anything is
  spent, and a design of spontaneous recordings alone, which reads neither, is not. No shipped
  bounds file declares either. Pinned by
  `tests/test_recordings.py::test_a_box_s_offsets_are_refused_for_a_driven_recording`.

### The fused simulator

How its kernel is built and run is in [The fused simulator](architecture.md#the-fused-simulator),
and what it computes against today's simulator in
[The fused simulator against today's](science.md#the-fused-simulator-against-todays).

- **A recording that blows up spoils its own frames alone.** A state that reaches a division by 0 or
  an overflow gives frames that are not finite, as today's simulator gives them; in a kernel that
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
  rows' `row0` draws what those rows drew in the whole; and `core.SBI.recordings.simulate_recordings`
  gives each launch of a call global indices none of its earlier launches took. That call itself
  takes no `row0`: every call's launches take their global indices from 0, so it cannot be split at
  a global place, and a seeded set is one call, or parts under seeds of their own; two calls under
  one seed draw the same normals at the same places. Pinned by
  `tests/test_fused_kernel.py::test_a_split_batch_equals_the_whole` and
  `::test_a_row_run_alone_at_its_place_equals_that_row`, bit for bit, driven recordings included;
  on the processor by `tests/test_cpu_kernel.py::test_the_copy_keeps_the_random_contract`; and, for
  the launches of one call, by
  `tests/test_recordings.py::test_recordings_of_different_lengths_draw_different_noise`, at three
  rows, where the next launch's first row found by rounding down would overlap the last's.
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
- **A call of `simulate_recordings` is counted whole before anything is spent.** The kernel's own
  check counts one launch's outputs. A call holds every launch's recordings, each cut out of its
  launch's frame-major outputs as a tensor of its own while those are still held, its drive put
  through double, so at its peak about twice the kernel's count (6,972 MiB against 3,405 measured,
  past an operator's memory limit of 6 GiB); and a design of two lengths spent its first launch
  before the second's check could refuse it. Guard: `core.SBI.recordings._CallPeak`, before the
  card's kernel is built, and before the processor's copy is built (on a fallback too), counts the
  whole call against the budget its kernel's own check reads on that device
  (`memory.sim_memory_budget_elements`, the memory limit within it) and raises
  `torch.OutOfMemoryError` naming the rows that fit, nothing built, drawn or noted in the learned
  cap. Pinned by
  `tests/test_recordings.py::test_a_call_past_its_memory_budget_is_refused_whole_before_anything_is_spent`
  and, on the card, `::test_a_call_holds_no_more_on_the_card_than_its_count`.
- **A card short of memory is no card that cannot run its kernel.** An out-of-memory error in the
  card's test launch, taken for a card that cannot run its kernel, would send a small job to the
  processor's copy, or refuse it, and refuse a training, where fewer rows would run; and a card whose
  free memory cannot be read, run on all the same, would meet the small budget the planner keeps for
  a card it cannot read. Guard: `core.SBI.recordings.card_kernel`, the card's one preparation, which
  the recordings call and the trainer's simulation call share, reads the card's free memory before it
  builds, a reading that fails being the card's failure (the recordings call's fallback, or the
  refusal under the model), and raises an out-of-memory error from reading the free memory, or from
  building or test-launching the card's kernel, as it is, with the fallback or without it; the
  trainer's call, which has no fallback, refuses the training under the model for a card that cannot
  run its kernel. Pinned by
  `tests/test_recordings.py::test_a_card_whose_memory_cannot_be_read_falls_back_to_the_processor`,
  `::test_an_out_of_memory_error_in_the_test_launch_is_an_out_of_memory_error`,
  `::test_an_out_of_memory_error_reading_the_card_s_memory_is_an_out_of_memory_error`,
  `tests/test_training_rows.py::test_the_row_maker_and_the_recordings_call_prepare_the_card_by_one_function`,
  `::test_a_card_that_cannot_build_its_kernel_refuses_the_training`,
  `::test_an_out_of_memory_error_in_the_test_launch_is_an_out_of_memory_error` and
  `::test_an_out_of_memory_error_reading_the_card_s_memory_is_an_out_of_memory_error`.
- **The measurement noise is a stream of its own.** It is the instrument's noise, not the cell's:
  drawn at the dynamics' counters it would repeat normals the dynamics drew, and a channel without
  noise must stay exactly the noiseless one. Guard: the kernel (`prism_record`, in
  `fused.template`) draws it at stream 1 of the counter, under `noise_key`, at the frame and the
  recording's global index, only when some channel's noise is above 0, and adds it only to a channel
  whose noise is above 0; the dynamics draw at stream 0 under the call's key. `simulate_recordings`
  makes `noise_key` from the caller's `noise_seed` (`fused.key_from_seed`), whatever key the dynamics
  take; one number given as both seeds makes one key, and then the counter's stream word alone keeps
  the noise off the dynamics' normals. A channel's noise and a variable's normals past the fourth
  come from the counter's second block. Pinned by
  `tests/test_fused_kernel.py::test_measurement_noise_is_its_own_stream` (a channel without noise bit
  for bit the noiseless one beside a channel with a noise of 2.0, whose standard deviation is within
  3 % of 2.0 and whose shape a Kolmogorov-Smirnov test does not tell from a normal law's, and the
  final states bit for bit),
  `tests/test_recordings.py::test_the_measurement_noise_is_keyed_by_its_own_seed` (its shape too),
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
  A card computes double precision at a small fraction of its single-precision rate, and today's
  simulator computes in single precision, so a double literal or function slipped into a kernel makes
  it slower and computes otherwise, unseen. Guard: the printer writes every number as a float32
  literal with an `f` suffix (`core.Models.cuda_model.f32_literal`); and
  `core.Solvers.nvrtc.unexpected_double_precision` lists the lines of a kernel's PTX that use a
  double, but the conversion, the product and the conversion back inside NVIDIA's own sinf, cosf and
  tanf, once for each call, which torch's own sin runs too; and `core.Solvers.fused._kernel` runs it
  on each kernel's PTX as the kernel is built, before it is loaded or kept, raising
  `nvrtc.CompileError` naming the lines, which a call's fallback takes and on which the trainer's
  simulation call refuses the training. Pinned by
  `tests/test_kernel_printer.py::test_no_double_precision_but_nvidias_trigonometry` (each model's
  printed code, and the scan finding a slip, alone or beside a sine),
  `tests/test_fused_kernel.py::test_the_kernel_carries_no_double_precision_but_nvidias_trigonometry`
  (every shipped model's whole kernel, on both steps, its noise drawn or read from a buffer,
  spontaneous and with one and with three components a recording),
  `::test_a_kernel_whose_ptx_computes_in_double_is_refused_as_it_is_built`,
  `::test_the_double_precision_scan_says_one_line_for_one` (the refusal's count of the lines, in
  words that fit it), and the `scan` cases of
  `tests/test_recordings.py::test_a_card_kernel_that_cannot_be_built_falls_back_for_a_small_job`
  and `::test_a_card_kernel_that_cannot_be_built_refuses_without_fallback`.

### The hybrid representation

How the statistic sets, the trainer's simulation call, the network and its trainer are built is in
[The hybrid representation](architecture.md#the-hybrid-representation), and the reasons in
[The statistic sets](science.md#the-statistic-sets) and
[The hybrid representation](science.md#the-hybrid-representation). The command line's
[sets](command-line.md#sets) family reaches them, through the set modules built on them, and so do
the window's Training, Checks, Inference and Narrowing round steps.

- **A set is the same, bit for bit, however it is cut.** The trainer's call cuts a pass into parts by
  the memory it finds, which another reading of the free memory, or a halving after an out-of-memory
  error, changes from pass to pass; a cut that moved a recording's numbers would give a training
  other rows from the same seed, with nothing to show it. Guard: the generic set computes every
  number of a row from that row alone (`core.SBI.generic_set.row_sums`, sums in an order fixed by
  the length; numpy's FFTs and arc tangent on the processor; on the card, its two kernels, one block
  a row); and `core.SBI.training_rows.RowSimulator` launches each part at its rows' global places
  and cuts and halves parts in whole sub-batches of `training_rows.SUB_BATCH` recordings, counted
  from each stride's first row, so that a recording's batch-mates in a set never depend on the cut,
  which keeps today's features, which are not batch-invariant, the same too. Pinned by
  `tests/test_statistic_sets.py::test_a_batch_gives_what_its_rows_give_one_at_a_time` (on the
  processor and on the card, 1,024 rows against their halves among them),
  `tests/test_training_rows.py::test_a_set_is_the_same_bit_for_bit_however_it_is_cut` and
  `::test_a_part_whose_allocation_fails_is_halved_and_changes_no_number`, each with measurement noise
  and without.
- **Every row runs its own clock.** `core.SBI.clock.rows_clock` gives the rows it is handed one
  stride, the shortest time scale's, so rows of several strides launched together would take steps
  they do not need, and each row's step would depend on which rows shared its launch: a cut for
  memory would change its recording. Guard: `RowSimulator.simulate` orders a pass's rows stably by
  stride (`clock.strides_for`, each row's `clock.stride_for` in one tensor operation), a row's global
  index its place in that order, and launches each stride apart on its rows'
  `rows_clock`, asserting that the launch's stride is theirs, so that each row runs the clock
  `clock.frame_clock` gives it at its own time scale, as it would alone. Not to the last bit at
  every frame interval: `rows_clock` takes the frame interval over a tensor of time scales, which
  torch computes as the tensor's reciprocal times the interval, two roundings where `frame_clock`
  divides once, so a row's step in double precision is `frame_clock`'s exactly only when the frame
  interval is a power of two, as the tests' 1 is; in single precision, which the kernel reads, the
  step and the stride agree but at rare rounding ties. Pinned by
  `tests/test_training_rows.py::test_each_row_runs_the_clock_it_would_run_alone`,
  `::test_rows_of_another_stride_leave_a_strides_rows_unchanged`,
  `::test_a_passes_strides_equal_stride_for_row_by_row` and
  `::test_the_step_divisor_halves_every_fine_step`.
- **The clipping is frozen at the training rows' percentiles.** A scaling that moved with the
  network's weights would clip and standardise a recording otherwise from one pass to the next, and
  otherwise at inference than the network learned to read, and the excursion check would measure
  against a range the network no longer clips at, without a word. Guard:
  `core.SBI.hybrid.fit_scaling` fits each input's 0.1 and 99.9 percentiles, and the clipped values'
  mean and standard deviation, once, over a training's finite rows (the fixed set's own, or the first
  pass's for fresh rows); `HybridEmbedding` holds them as buffers alone, which are no parameters and
  which no training step moves; and `fit_spread` measures the excursions against the scaling the
  network holds (`HybridEmbedding.scaling`, read back from its buffers, so that a state loaded into
  the network brings its own and no second copy is left behind). Pinned by
  `tests/test_hybrid.py::test_the_scaling_clips_at_the_percentiles_and_is_frozen` (an input far past
  the bound read exactly as one at it, and the buffers unmoved by an optimiser's step),
  `::test_the_embedding_reads_its_scaling_from_its_buffers_alone` and
  `::test_the_scaling_ignores_non_finite_rows_and_refuses_when_none_are_left`.
- **A recording that is not finite is dropped and counted.** A recording that blew up has frames
  that are not numbers, and a constant one a log scale of minus infinity; read as rows, either would
  reach the scaling's percentiles, the flow's loss, whose gradient would carry the NaN into every
  weight, and the spread's covariance; and today's statistics map a value that is not finite to 0,
  so the row's flags would read as valid ([Conditioning features](science.md#conditioning-features)).
  Guard: a frame that is not finite makes a set's row NaN, its neighbours left as they were
  (`generic_set._standardised` zeroes it before the generic set computes anything, and the
  features' function hands today's code zeros in its place and makes its row NaN after); the
  trainer's call marks a row not finite when a frame, its offset, its log scale or a number is not
  (`reduced.Reduced.finite`); and the scaling, the spread, the trainer and the evaluation read
  finite rows alone, the trainer counting each row it drops (`Trained.info["dropped"]`), each refusing
  with a `ValueError` a set with none to read. Pinned by
  `tests/test_statistic_sets.py::test_a_non_finite_recording_gives_a_row_of_nan`,
  `tests/test_training_rows.py::test_a_recording_that_blows_up_is_marked_not_finite`,
  `::test_a_constant_recording_is_marked_not_finite`,
  `tests/test_hybrid.py::test_fresh_rows_are_asked_for_once_a_pass` (each pass's rows that are not
  finite dropped and counted, the validation's among them),
  `::test_the_scaling_ignores_non_finite_rows_and_refuses_when_none_are_left` and
  `::test_the_spread_reads_finite_rows_only_and_refuses_when_none_are_left`.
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

### The chi probe set and its Fisher

The chi block's design and measurements are in [Chi probe design](science.md#chi-probe-design) and
[Conditioning features](science.md#conditioning-features). `tests/test_chi_set_encoder.py` runs in
seconds with no simulation: run it first after touching anything chi.

- **Three feature sets, and conflating them is invisible.** The conditioning block, six channels in
  each padded slot (`core.SBI.chi.CHI_COND_CHANNELS`), is what the network reads. The Fisher set,
  three channels per probe and no pads (`chi.CHI_FISHER_CHANNELS`, built by `chi.fisher_features`),
  is what the Fisher rotation and the identifiability diagnostics differentiate. The diagnostics'
  feature rows in chi mode (`core.diagnostics.feature_sets.feature_labels`) are the summary features
  without Group G, plus the Fisher set. The frequency, cycle-count and mask channels stay out of the
  Fisher set. The frequency channel barely varies with the parameters and the mask steps, and in a
  standardised Jacobian either is an amplifier; the cycle count, below the ceiling, duplicates a
  summary feature exactly, so K probes weight that one direction K-fold, and at the ceiling it barely
  varies. Guard: `chi.fisher_features` takes one argument, so a mis-wired channel is a `TypeError`.
  Pinned by
  `tests/test_chi_set_encoder.py::test_fisher_features_takes_one_argument_and_its_channels_are_what_they_claim`
  and `tests/test_diagnostics.py::test_the_chi_feature_set_drops_group_g_and_adds_the_fisher_block`.
- **The Fisher needs `resolution_filter=False` and a seeded chi block.** The cycle-floor filter
  depends on each row's peak frequency, hence on the parameters, so a probe can cross it between the
  two arms of a central difference and put about 1e9 into the Jacobian; and the chi block runs its
  own simulations, so an unseeded one gives the two arms different noise. Guard:
  `core.SBI.decorrelate.build_latent_fisher_rotation` and the Jacobian in
  `core.diagnostics.identifiability` pass `resolution_filter=False` and seed before the chi block;
  the lock-in ceiling stays on.
- **Never a per-column z-score under chi.** It breaks the probe set's permutation invariance and
  amplifies the mask column ([Conditioning features](science.md#conditioning-features)). Guard:
  `core.SBI.train.train_nn` derives sbi's `z_score_x` from `EmbeddedNet.owns_standardization`,
  never from a separate argument.
- **The mask gate on both sides of the element network.** A network with a bias maps a zero slot to
  something non-zero, so a gate before it alone lets dead slots in, and the embedding drifts with the
  pad width. Guard: `core.SBI.chi_encoder.ChiSetEncoder.pool` multiplies by the mask before and after
  `phi`. Pinned by `tests/test_chi_set_encoder.py::test_post_gate_is_present`.
- **No max-pool and no BatchNorm.** The expected maximum of n draws grows with n, so a masked max
  shifts every channel with the probe count; BatchNorm breaks because sbi runs the network on one CPU
  row when it builds the flow, and a single observation must match its row of a batch. Guard:
  `ChiSetEncoder`. Pinned by
  `tests/test_chi_set_encoder.py::test_no_batchnorm_and_single_row_matches_batch`.
- **Width cannot identify the layout.** Six channels in five slots and three in ten are both 30
  columns, an exact collision with the retired layout, so a width check alone would pass a posterior
  of the wrong layout. Guard: `ArtifactStore.load_posterior` checks the manifest's `chi_layout`, the
  slot count and the channel width before it compares the conditioning width.
- **The slot capacity is frozen into every record.** sbi bakes the conditioning shape into a saved
  posterior, so raising `CHI_K_PAD` means retraining, and an unchecked change would surface as a
  shape error hours into a run; it costs only input columns, so choose it generously once. Guard: it
  is recorded with every chi posterior and observation, the loaders refuse another, and the
  simulation cache's identity carries it.
- **The lock-in ceiling is per row, inside the probe loop.** The ceiling (64 cycles,
  [Chi probe design](science.md#chi-probe-design)) defines the measurement, so training, the Fisher,
  the predictive check and the experimental path must all apply it the same way. A single duration
  for a whole batch is a regression: keyed on the fastest row, it once left about 48 % of rows with no live
  probe. Faced with a chi failure, ask for the cycle count before the frequency. Guard:
  `core.SBI.chi_probes.gen_chi_raw` caps each row from its own probe frequency, the experimental path
  truncates a longer recording to the same cap (`chi.probe_verdict`), and `SimConfig.__post_init__`
  refuses a ceiling at or below the cycle floor. Pinned by
  `tests/test_user_sbi.py::test_lock_in_per_row_durations_match_locking_each_row_alone`,
  `tests/test_user_sbi.py::test_lock_in_duration_is_capped_at_chi_max_cycles` and
  `tests/test_user_sbi.py::test_chi_max_cycles_must_clear_the_min_cycles_floor`.
- **Hertz go through `SimConfig.freq_si_to_cell`.** Matching a declared "Hz" token instead is a
  thousand-fold error on a millisecond cell that lands as a valid χ far off resonance
  ([Nondimensionalisation](science.md#nondimensionalisation) says why). Guard: `chi.probe_verdict` and the bench-recording builders
  (`core.SBI.observations.build_experiment_obs`, `build_experiment_obs_chi`) convert through it, and
  `SimConfig.check_unit_consistency` warns when the units file's frequency token is not the
  reciprocal of its time token.
- **Never clip the chi block.** A clip would move pads off 0.0 into phantom probes
  ([Conditioning features](science.md#conditioning-features)). Guard:
  `core.SBI.summaries.winsorize_summary_block` takes the summary width and touches nothing past it.
  Pinned by
  `tests/test_conditioning_repair.py::test_winsorisation_leaves_the_chi_block_BITWISE_untouched`.
- **A new statistics channel reaches the Fisher too.** A channel added to `summaries.gen_stats`
  reaches every caller; decide for each whether it builds a conditioning row, which is joined to
  log T_obs and wants the channel, or a Jacobian, which does not. Guard:
  `summaries.gen_stats_features`, the one name for the features without the valid flags, which every
  Jacobian calls (`decorrelate.build_latent_fisher_rotation`, `core.diagnostics.identifiability`).
- **A near-constant channel inflates a standardised Jacobian.** The Fisher divides each feature's
  difference by its ensemble spread, floored at 1e-9 (`decorrelate.build_latent_fisher_rotation`):
  an exactly constant channel is harmless, 0 over 1e-9 being 0, and a nearly constant one is an
  amplifier. A capped probe's cycle channel once reached a Jacobian entry of 2.0e4 against 289 for
  the largest real feature. No guard: apply that test to any channel added to any Fisher here.
- **Binary flags stay out of the Fisher.** A valid flag is constant almost everywhere and then steps
  by 1 between the two arms at some operating point, which the 1e-9 floor turns into about 1e9.
  Guard: the Fisher's three simulation paths call `gen_stats_features`, which drops the flags; the
  chi mask is left out of the Fisher set for the same reason.
- **After changing a constant or a feature definition that no loader compares, retrain against a
  new simulation cache, and reuse neither the old cache nor the posteriors and observations made
  before the change.** The cycle floor comes first: it is outside the cache's identity and every
  record a load compares ([The artifact store](architecture.md#the-artifact-store)), so a plain
  retrain finds the old cache under the same identity and reuses rows simulated at the old floor,
  while an old
  posterior, or a chi observation whose probes were masked at the old floor, loads beside the new
  configuration without a word. The prior is unaffected: its stability screen does not read the
  floor. Three routes:
  - Build a new prior. A new fit changes `prior_fingerprint`, so the cache is keyed afresh. When the
    prior is the only difference, the first training run is refused as one setting away from the old
    cache and goes ahead on consent (`--new-run`).
  - Remove the old cache. `--resume never` refuses rather than start over it
    ([Training-cache flags](command-line.md#training-cache-flags)), and
    [artifacts rm](command-line.md#artifacts-rm) refuses while any record names it as a parent, so
    delete from the leaves up: the calibrations, inferences, diagnostics and narrowing rounds built
    on each posterior trained from the cache, then those posteriors and the kept trainings that name
    the cache (`artifacts rm fit <ref>`; one a process is training is refused until it stops), then
    `artifacts rm simulation <ref>`. Each refusal lists the records that still name it as a parent.
  - Keep the old records, and train with `train --checkpoint-every 0`, which reads and writes no
    simulation cache. The run then cannot be resumed, `--resume require` and `--resume never` are
    refused beside it, its fit is not saved as it goes either, so a stop while the flow trains loses
    the whole fit, and the posterior names no cache as a parent. The window has no control for
    the checkpoint cadence. The old cache stays on disk: a later run at the default cadence with the
    same identity finds it and reuses its rows, so remove it, or build a new prior, before that run.

  The window offers the first two routes, through step 2, Prior, and a delete on the Records screen.

  A feature change must also bump `core.SBI.statistics.FEATURE_SET_VERSION`, which re-keys every
  cache but is not compared when a posterior or an observation loads. No guard stands here yet:
  [The artifact store](architecture.md#the-artifact-store) lists every key a record carries that no
  loader compares.

### Memory and devices

The planner, the ladders and the recovery order are in
[Memory planning and out-of-memory recovery](architecture.md#memory-planning-and-out-of-memory-recovery).

- **`torch.cuda.mem_get_info()` overstates free memory on Windows.** Under WDDM it counts other
  processes' evictable surfaces as free, so a batch sized from it plans against memory it does not
  have and fails as a raw driver `AcceleratorError`. Read `nvidia-smi` when measuring by hand.
  Guard: `config.memory_budget_elements` is only a hint, `memory._BUDGET_CAP_ELEMENTS` learns the
  real ceiling from failures, and `memory.is_oom` accepts the raw error.
- **An unwrapped out-of-memory error rules out the solver.** Guard: `Simulator.__sols` wraps what
  the solver raises in a `SimulationError` that names the model, the method and the step count, so a
  bare `CUDA error: out of memory` came from the batch's own tensors: read the prefix before
  theorising. sbi's `append_simulations` is outside every retry, which is why `train.train_nn` keeps
  the training data on the CPU and caps sbi's standardisation check
  (`train._capped_zscore_check`).
- **A recovery path logs before it releases and never raises; the batch-level retry restores
  first.** A release that raised inside a recovery once hid the out-of-memory error it was
  recovering from, and a release before a wait once gave away the memory the restore then needed.
  Guard: every ladder logs its notice before it releases, and releases through
  `pipeline._release_device_memory`, which never raises. The batch-level retry in
  `pipeline.gen_training_data` also restores the random streams first (`pipeline._try_rng_restore`),
  then releases, then waits. A diagnostic inside a recovery is best-effort (`pipeline._log_memory`).
  Pinned by `tests/test_user_sbi.py::test_the_oom_notice_is_printed_before_the_release`,
  `tests/test_user_sbi.py::test_the_release_path_survives_a_failing_empty_cache` and
  `tests/test_user_sbi.py::test_the_rng_restore_happens_before_the_release_and_the_wait`.
- **The learned cap is credited once a unit of work, not once a call.** After an out-of-memory error
  the learned cap climbs back a step only after so many clean units of work. Credited once a call,
  the many calls of a unit let it back up within a few units, and the throttle never held: a chi
  batch of today's training makes 1 + K calls, and a busy card failed again every few batches; the
  trainer's simulation call makes dozens of parts a pass, and on a card whose free memory reads high
  a part would fail, and be run again, every few passes for the whole training. Guard: today's
  training credits once a batch (`pipeline.gen_training_data`, `_budget_note_ok(batch_level=True)`;
  [Memory planning](architecture.md#memory-planning-and-out-of-memory-recovery)), and the trainer's
  simulation call once a pass, however many its parts (`core.SBI.training_rows.RowSimulator.simulate`).
  Pinned, for the trainer's call, by
  `tests/test_training_rows.py::test_a_pass_is_one_unit_of_work_for_the_learned_cap_however_many_its_parts`.
- **Never wait on memory you hold yourself.** A run once waited indefinitely for memory its own
  process held. Guard: `pipeline._we_are_the_holder`, on which the batch-level retry goes straight
  back to the halving ladders and `pipeline.retry_on_oom` retries at once, instead of waiting. Pinned
  by `tests/test_user_sbi.py::test_the_retry_does_not_wait_when_THIS_process_holds_the_card` and
  `tests/test_user_sbi.py::test_retry_on_oom_notices_releases_and_honours_the_holder_gate`.
- **The allocator variable is `PYTORCH_CUDA_ALLOC_CONF`.** On this build (torch 2.9.0) the name
  torch's own deprecation warning recommends is ignored without a word. Guard: `core.config` sets
  this one with `setdefault` at import, so an operator's export wins. Test any allocator experiment
  with a deliberately invalid value first.

### Randomness and reproducibility

What a seed buys, and on which devices, is in
[The solver, CUDA graphs and reproducibility](architecture.md#the-solver-cuda-graphs-and-reproducibility).

- **Resolve the solver at call time.** A module-level instance would be built at import, and a test
  that patches the class would silently stop applying. Guard: `Simulator.__sols` builds
  `sdeint.Solver()` on every call. Pinned by
  `tests/test_user_sbi.py::test_solver_failure_raises_instead_of_killing_the_process`.
- **`SimConfig.chi_mode` is a plain `False`.** The other chi fields read `core/config.py` when a
  configuration is built; `chi_mode` does not, so a `SimConfig` built by hand is never in chi mode.
  No guard: build configurations through `core.cli.make_sim_config`, the one bridge from
  `config.CHI_MODE`.
- **Seed immediately before the chi block.** A common-random-number scheme that seeds only before
  the passive run gives its two arms different probe noise, and the result looks plausible and means
  nothing. Guard: the Fisher rotation and the identifiability Jacobian seed before the chi block, and
  training's probe draw uses a dedicated generator (`chi_gen` in `pipeline.gen_training_data`,
  seeded with a fixed value on every call), never the global stream those seeds would disturb.
- **numpy draws training's initial states.** `pipeline._training_inits` draws the built-in models'
  initial states with `np.random.randint`, and a model of your own's drawn starts from the same
  global stream (`user_prior.drawn_inits`), which `torch.manual_seed` does not touch, so a claim that
  a seeded run reproduces needs both seeded. Guard: `core.rng.seeded` seeds both, and a resume reads
  the initial states from the cache's header rather than drawing them again. Pinned by
  `tests/test_user_sbi.py::test_gen_training_data_is_reproducible_from_a_seed_in_every_mode`.
- **Warm TorchScript up, three runs, before a bitwise comparison.** On CUDA a scripted step's first
  runs are not bitwise-reproducible against later ones, so an unwarmed comparison measures the
  compiler, not the change: ask whether the baseline reproduces against itself before concluding a
  change broke it.
  No guard in the code; the warm-up is shown in
  `tests/test_user_sbi.py::test_the_cuda_graph_step_matches_the_eager_step_bitwise`.
- **Start both sides of a card comparison in the same state of the solver's graph cache.** The
  first simulation of a step at a shape of state captures the solver's CUDA graph, and the capture's
  three warm-up passes draw from the card's generator before it
  (`core.Solvers.sdeint._acquire_graph`), so under one seed a run that captures and one that replays
  a graph already captured draw different noise: 43.2 nm apart at the largest, over 10 s of the
  typed model's spontaneous recording. Compare both sides capturing
  (`core.Solvers.sdeint.drop_graph_cache()` before each) or both replaying (a run of the same shape
  before them). No guard in the code; the reason is in
  [The solver, CUDA graphs and reproducibility](architecture.md#the-solver-cuda-graphs-and-reproducibility).
- **The rotation is not reproducible across processes, so a resume reuses the stored one.** The
  Fisher draws its operating points from the caller's unseeded global stream, so a restarted process
  computes another rotation, and resumed rows would sit in a different coordinate from their stored
  targets. Guard: `orchestrator.build_posterior` resolves the cache before the rotation and reuses
  the rotation in its header; a narrowing round reuses its parent's
  ([Training-cache flags](command-line.md#training-cache-flags)). The card
  drill is in [The card smoke gate](testing.md#the-card-smoke-gate).
- **A hybrid training repeats itself only when its network was built alike.**
  `core.SBI.hybrid_training.train` seeds torch's and numpy's generators for the call (the flow's
  own first weights, whatever a call for fresh rows draws) and puts them back after, and draws each
  pass's order from a generator of its own, seeded alike; but the hybrid network draws its own
  first weights when the caller builds it, before the call: built under no seed, two trainings from
  one seed start apart and end apart, with nothing to say why. No guard in the code: build the
  network under the seed too (`core.rng.seeded`), as
  `tests/test_hybrid.py::test_a_training_repeats_itself_from_its_seed` does. On the card a training
  does not repeat bit for bit even so.
- **`torch.save` of a view writes the whole storage.** A row slice of a preallocated buffer is
  already contiguous, so `.contiguous()` does not help; without `.clone()` every cache commit would
  write the whole multi-GiB buffer, which shows only as slow checkpointing. Guard:
  `core.SBI.training_checkpoint.save` clones each slice. Pinned by
  `tests/test_user_sbi.py::test_checkpoint_shards_do_not_serialize_the_whole_accumulator`.

### Rotations and narrowing rounds

The narrowing-round rules themselves are in the table above.

- **The rotation holds its eigenvectors in columns, and only `reparam.rotation_of` decodes it.** The
  rotated latent prior samples `w = z @ V` and the training transform stores the rotation
  transposed. A second reader once saved the rotation transposed, and every rotated posterior the
  window saved reloaded through the wrong bijection, with nothing to say so. Guard:
  `core.SBI.reparam.rotation_of` is the one place the convention is read, and
  `ArtifactStore.load_posterior` checks a posterior's rotation against the one pickled inside it
  (`reparam.assert_rotation_consistent`). An identity matrix is blind to a transpose, so an
  orientation test needs a non-symmetric rotation. Pinned by
  `tests/test_conditioning_repair.py::test_reparam_is_the_only_reader_of_the_rotation_matrix` and
  `tests/test_artifact_store.py::test_manifest_V_must_equal_the_rotation_in_the_pickled_prior`.
- **Calibrate on the truncated prior.** Calibrated against the full prior, a narrowed posterior
  reports a miscalibration that is not one. Guard: `validate_calibration` takes no region and reads
  it off the loaded posterior (`orchestrator._calibration_prior`), so calibrate the narrowed
  posterior itself, loaded with its acceptance.
- **The region belongs to the simulation cache's identity.** Otherwise a round at its parent's
  budget would resume, or reuse whole, the amortized run's rows while saying it was restricted.
  Guard: `SimulationIdentity` carries the region (None for an amortized run), so a round has a cache
  of its own; `training_checkpoint.near_miss_siblings` ignores a cache that differs in the region
  alone. The amortized identity's digest is pinned to a fixed value, and any change to the
  identity's fields re-keys every cache on disk. Pinned by
  `tests/test_user_sbi.py::test_a_truncated_round_routes_to_its_own_checkpoint_and_the_amortized_digest_is_untouched`.
- **A direction loaded on t_scale turns the restriction into a reweighting.** Training overwrites
  every row's t_scale with its batch's after the draw, which carries rows out of a box along such a
  direction, and NPE does not correct a reweighting. Guard: `truncate.region_from_posterior` skips a
  direction whose t_scale loading exceeds `truncate.t_scale_loading_max` (1/√d), and the kept
  fraction is reported after the override as well as before it
  ([Narrowing rounds](science.md#narrowing-rounds)). Pinned by
  `tests/test_conditioning_repair.py::test_a_t_scale_loaded_direction_is_excluded_from_the_region`
  and
  `tests/test_user_sbi.py::test_the_reported_kept_fraction_is_measured_after_the_t_scale_override`.
- **torch's sigmoid inverse clamps at the box edge.** `SigmoidTransform`'s inverse clamps to just
  inside (0, 1) on torch 2.9, so the box round trip never gives an infinite latent target; do not
  write code or a bug report that assumes it can. Guard: that clamp is torch's, pinned by
  `tests/test_user_sbi.py::test_box_roundtrip_never_yields_a_nonfinite_latent_target`, so a torch
  upgrade that drops it fails a test instead of a training run.
- **A fitted posterior used as the next prior is tempering.** Fit a density to one round's posterior
  and use it as the next round's prior at the same observation, and every round multiplies the
  likelihood in again: intervals shrink with no new information, and SBC, which checks the flow
  against its own proposal, stays flat. Guard: `truncate.TruncatedLatentPrior`, which restricts the
  prior and never reshapes it (the truncated-prior rule above).

### Module layout

- **The façade re-imports are load-bearing.** A consumer that bypasses `core.SBI.pipeline`'s
  re-imports fails silently, as the patch stops landing. No guard:
  [Two notes](architecture.md#two-notes) gives the rule and the other modules that follow it.
- **`core/config.py`'s constants are snapshotted at import**, so assigning `config.NAME` later is a
  silent no-op for a module that imported it by name, and moving a constant can change which value
  a caller sees ([Stages and compositions](architecture.md#stages-and-compositions) has the
  mechanism). No guard; the three fixes in use are not interchangeable: read through the module at
  the moment of use, for a process-wide
  switch (`config.QUIET_SEGMENT_BAR`, `config.SIM_VRAM_CEILING_GIB`); carry it on the configuration,
  for anything a trained record must describe (the chi fields, `reparam_rotate`); or take it as an
  argument that defaults to the constant, for a per-run setting (the stages' arguments).
- **An edit inside the code a kept training names makes every kept training unresumable.**
  `core.SBI.fit_state.FIT_CODE` names the functions and classes that build or train the network and
  `FIT_CONSTANTS` the configuration constants they read; a kept training records a digest of each as
  the process loaded it, with the versions of torch, sbi and nflows. Any edit inside one of them, a
  comment included, a changed constant or another library refuses every resume of a training kept
  before it, naming what changed; an edit outside them changes nothing. Guard: the refusal itself,
  made before anything is read (`fit_state.kept_fits`, the training stage's checks), and
  `tests/test_fit_saving.py::test_the_named_training_code_is_as_recorded`, which holds each named
  function and class to its digest, so that an edit inside one fails the fast gate first; an edit
  meant changes the digests there in the same commit. Before editing them, look for a kept training
  you mean to resume (`artifacts list fit`) and finish it first.
- **A transform pickled inside a posterior must not be torch's own inverse.** A posterior is saved
  whole, its training prior inside it, and torch's `t.inv` holds the transform it inverts in an
  attribute torch clears whenever a transform is pickled: a prior built on it comes back from disk
  unable to draw a single point (the Laplace diagnostic once failed so on every stored posterior).
  Guard: `core.SBI.reparam.kept_inverse`, which the latent rescale prior is built on, computing the
  same numbers; `tests/test_artifact_store.py` draws from a posterior read back from disk.

### Reading diagnostics

How to read each test is in
[Reading calibration honestly](science.md#reading-calibration-honestly). No guard enforces these
readings; the calibration verdict's caveat line states the third on every run.

- **A flat SBC is not informativeness**: a posterior that returns the prior is flat by
  construction.
- **The best-fit table is not recovery**: its score says a draw sits inside the predictive cloud,
  not that it matches the truth.
- **The calibration's operating points are t_scale's effective sample size**, so lowering their
  count buys a different, weaker calibration, not the same one faster
  ([Settings that are not speed dials](window.md#settings-that-are-not-speed-dials)).
- **A pooled SBC over mixed probe counts can hide a miscalibration** that differs by count
  ([sbc](command-line.md#sbc) holds the count).
