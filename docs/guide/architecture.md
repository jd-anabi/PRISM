# Architecture

Checked against commit ff7f5cb7.

This page is for whoever maintains the code: how `core/` is laid out, how a run flows through it,
and why the load-bearing parts are built the way they are. Code is cited by module and function name.
The facts a user needs live on their own pages and are linked from here, not repeated:
[Getting started](getting-started.md) for the records, their kinds, names and ids and where each run
saves; [The command-line tool](command-line.md) for every flag, output, refusal and exit code;
[The window](window.md) for every control; [The science behind the settings](science.md) for why each
setting has its value.

## Module map

Every module under `core/`, one line each, grouped by package. A package's `__init__.py` is left out
when it holds nothing but a docstring.

### Entry points

- `core/__main__.py`: `python -m core`. Sets `KMP_DUPLICATE_LIB_OK` and matplotlib's Agg backend
  before anything imports torch, then exits with `core.tool.main`'s return code.
- `core/gui/__main__.py`: `python -m core.gui`. Imports only `os` and `sys`, and sets
  `KMP_DUPLICATE_LIB_OK` as it is imported. Its `main` binds the standard streams to
  `window-log.txt` beside the settings file when PRISM starts with no console or detached
  (`PRISM_DETACHED`), switches matplotlib to the Agg backend, makes the application and claims the
  one PRISM (`one_instance`): a second start ends there, handed over to the open one or giving up.
  Only then does it import the window (`core.gui.app.build_app`), which loads torch and the engine,
  and show it.

### The top of `core`

- `config.py`: the constants every default comes from, device detection (`detect_device`,
  `cpu_device`), the inputs root and the records root, the folders of a model's inputs, each a
  function of the model's name that reads the folder of every model's when it is called
  (`model_folder`, `bounds_folder`, `cells_folder`, `units_file`, `plans_folder`,
  `experiments_folder`, `model_file`), the place now of an input a record named before every
  model's inputs moved into the model's own folder (`resolve_recorded`), the memory-budget reading
  (`memory_budget_elements`) and the allocator policy; it re-exports `SimConfig`.
- `sim_config.py`: the `SimConfig` data carrier: the box, the observation mode, the simulator's
  rescale index, the tier-1 helpers and `copy_for_run`.
- `cli.py`: the configuration builder both front ends share (`make_sim_config`), the units file
  found for a model, the unit conversion factors, and a cell file checked against the configuration in
  use and its values put in (`validate_gt_file`, `load_and_validate_gt`).
- `orchestrator.py`: the stages and the compositions that chain them
  ([Stages and compositions](#stages-and-compositions)).
- `plans.py`: run plans (`read_plan`, `plan_text`, `Plan`, `PlanRefusal`): the reader of the text
  file of the inference steps' settings at `Resources/Models/<model>/plans/<name>.txt`, strict about
  every line, and its inverse, which reads its own text back before returning it. It imports the
  standard library and `core.refusals` only, so the window can read a plan on its own thread; no
  stage and no part of the command-line tool reads one ([Run plans](recordings.md#run-plans)).
- `experiments.py`: experiment files (`read_experiment`, `experiment_text`, `default_experiment`,
  `Experiment`, `ExperimentRefusal`): what is recorded of a model of one's own and how, at
  `Resources/Models/<model>/experiments/<name>.json`, named by the file's stem: the frame interval,
  the channels, the conditions (each a named sum of components, a carrier of a kind of `SETTINGS`
  on one entry point), the recordings of one observation and the family of designs a training
  draws from, all in physical units, none of which it converts. The reader is strict, as a run
  plan's is: every problem is named by its place in the file (`channels[0].noise`), all of them in
  one `ExperimentRefusal` (field `experiment`), and a value refused is not judged again. It checks
  the parts against each other (a whole number of frames in every recording, an onset inside every
  recording of its condition, a growing exponential within e^50, the stated design inside its
  family) and leaves what the model can take to the recordings path
  ([An experiment's recordings](#an-experiments-recordings)). The writer reads its own text back
  before returning it. A table of bench recordings is an experiment of its own (`bench_experiment`,
  `Tone`, `BenchRecording`), written in the model's `experiments/bench/` folder
  (`write_bench_experiment`), the same text there reused and another refused
  ([The bench experiment](recordings.md#the-bench-experiment)). It imports the standard library and
  `core.refusals` only, so an experiment can be read before torch is imported; of the front ends,
  the command line's [sets](command-line.md#sets) family reads one, and the window's step 1 lists
  the experiments at the top of the model's folder and reads them, to say the family of the one
  chosen ([The experiment file](recordings.md#the-experiment-file)).
- `runs.py`: the run boundary: `public_entry`, the per-run buffer that becomes `log.txt`, and the
  deferred-cancel sections; sets the `core` logger's level once, at import.
- `refusals.py`: `Refusal`, `PreflightWarning`, the field registry (`FIELDS`) and the rules that
  refuse a bad input before anything is spent; it imports only the standard library.
- `rng.py`: the one seeding context (`seeded`), the seed rule (`require_seed`) and a calibration's
  derived seed (`calibration_seed`).
- `logging_root.py`: the one root-logger handler both front ends install, so a library's record is
  shown once and a `core` record is never shown twice.
- `registry.py`: the model registry: the three built-in models, the user models loaded from the
  inputs root (each model file read in the version-4 form and compiled), and whether the inference
  chain accepts a user model (`is_sbi_user_model`: no entry point, and at least one parameter).
- `forcing.py`: the drive builders (`build_nondim_force_tensor`, `build_nondim_sin_force_tensor`),
  the zero drive, the drive-channel rule (`n_force_channels`, which for a user model is its compiled
  definition's `n_drive_channels`) and the check that raises `RuntimeError` on an inferred rescale
  index (`require_simulator_index`).
- `drives.py`: a typed model's drive, the drive at each entry point of a user model
  (`entry_drive`): the sum of its components (`Component`, each a carrier of a kind of
  `experiments.SETTINGS` with exactly that kind's settings), divided by the entry point's scale,
  which the bounds file chooses (`scale_source`: its column of the scale's name, else the derived
  expression when it declares every input of it, else `x_scale / t_scale` on the default scale; a
  named scale it gives neither way is refused, field `bounds`, before any tensor is built, a derived
  scale's input declared in another unit than the cell's for its dimension is refused, field `units`,
  from the units file's tokens, and a scale that is not a finite number above 0 in some row is
  refused, field `bounds`, before any carrier is built). `carrier` builds each component at the
  drive's times, counted from the first kept frame: a tone, `sin` or `triangular`, with
  `forcing.build_nondim_force_tensor` at a force scale of 1, so that it is the forced mode's drive,
  written once, and runs through the settling; a `step`, its amplitude from its onset on, and an
  `exponential`, `amp * exp(sign * (t - onset) / tau)` from its onset on, by itself, each 0 before
  its onset and with no offset (the forced mode keeps its own step and exponential, each with an
  offset and the step's onset named `t0`, in `core/forcing.py`, for the built-in models). An
  experiment's condition becomes its components through `condition_components`, their settings
  still in the file's physical units, and a component's settings and the model's constants are put
  into the cell's units (`component_in_cell_units`, `constants_in_cell_units`). It reads no
  `t_offset` and no `f_offset` column, and `entry_drive` refuses a box that declares either, field
  `bounds`, when it is handed a component. The window does not reach it yet; the command line's
  [sets](command-line.md#sets) family does, through the recordings path (`core.SBI.recordings`) and
  the set modules, and so do the suites.
- `progress.py`: `SOLVER`, the step counter the solver publishes, which a run's page reads as the
  solver's sign of life.

### `core/SBI`

- `pipeline.py`: the façade: today's simulator's batch split, the out-of-memory ladders, `gen_obs`,
  `gen_training_data` and the per-batch probe tally; it re-imports the memory planner's names.
- `memory.py`: the memory planner: the budget a simulation plans against, the cap it learns from
  out-of-memory errors, the memory limit, the peak's arithmetic, and the helpers a simulation call
  recovers with ([Memory planning and out-of-memory recovery](#memory-planning-and-out-of-memory-recovery));
  it imports nothing of today's training.
- `clock.py`: the record clock, how a simulated cell is put on a recording's frames: `FrameClock`
  (the stride, the recorded step, the transient, the segments, the frames and the drive's times),
  its constructors `frame_clock` and `rows_clock`, the schedule's filter arithmetic
  (`training_n_fine`), the bench warning's bound (`shortest_trained_t_scale`) and `RECORD_CLOCK`, the
  name the simulation set's identity carries
  ([The record clock](#the-record-clock)).
- `train.py`: the sbi training call (`train_nn`) and its typed plan (`TrainingPlan`).
- `summaries.py`: `gen_stats`, per-column winsorisation and the count of pathological trajectories.
- `statistics.py`: the hand-made summary features, their valid flags, `FEATURE_SET_VERSION` and
  `conditioning_rows`, the one constructor of a conditioning row.
- `chi.py`: the χ(ω) arithmetic: probe placement, the peak-frequency estimator, the lock-in and the
  probe-set packer (`pack_probe_block`); no simulation.
- `chi_probes.py`: the probe loop (`gen_chi_raw`, `gen_chi_block`) and `ProbeRecord`.
- `chi_encoder.py`: the permutation-invariant encoder of the probe set.
- `embedded_network.py`: `EmbeddedNet`, the flow's embedding network, which in chi mode standardises
  the whole conditioning row itself.
- `reparam.py`: the bijection between the latent coordinates and the box, the rotated latent prior,
  and `TransformedPosterior`.
- `decorrelate.py`: the simulated Fisher matrix and its eigenbasis, the rotation the flow trains in.
- `derived.py`: the force scale derived from temperature on a tier-1 box, and `for_simulation`.
- `truncate.py`: TSNPE: the truncation region and the truncated latent prior.
- `training_checkpoint.py`: the simulation cache on disk: its header, state and shards, the resume
  check (`verify`), the set-aside of uncommitted shards (`set_aside_uncommitted`), the search for
  caches one setting away and what differs in each (`sibling_differences`; `orchestrator.training_reading`
  computes the same from its two halves).
- `fit_state.py`: a kept training on disk: its header, its two generations of state, its lock, and
  the digests of the code, the constants and the libraries that make up its identity (`FIT_CODE`,
  `FIT_CONSTANTS`; `code_digests` imports each named module as it is named and nothing else, and
  `canonical` is the form two identities are compared in), and each epoch's record
  (`fit_epoch_line`, `epochs_since_best`), which `train.py` re-imports. `kept_fits` lists the kept
  trainings with the facts a window offers them by: how and when each stopped, its processes, its
  wall time and a failed save; it skips a record whose identity names a design, a set training's,
  which `set_fit_state.py` lists. Its session
  (`FitSession`) is the one a trainer of another design keeps its fits through, with that design's
  identity and its own lines of a resume and of a stop before the first pass.
- `run_guards.py`: the checks that stop an expensive run before the spend; it re-imports the prior's
  fingerprint from `prior_parts.py`.
- `prior_parts.py`: what the store puts a saved prior back together from (the rescale block's prior,
  the drive's prior and `ProductPrior`), the prior's fingerprint (`gmm_fingerprint`), a model's log
  box (`log_params_for`) and the drive block's width with chi off (`expected_forcing_dim`); it imports
  nothing of today's training, so loading a prior loads none of it.
- `prior_screen.py`: `gen_prior`, the entry to the stability screen, and `simulator_screen`, today's
  simulator's screen of a model of one's own, which `gen_prior` hands that model's prior.
- `observations.py`: conditioning observations built from bench recordings, and `RecordingSet`.
- `recordings.py`: an observation's recordings simulated from an experiment, for a model of one's
  own (`simulate_recordings`, `SimulatedRecording`), on the engine the call names: by default the
  fused simulator's kernel, on the card or as its copy on the processor, and today's simulator,
  through `gen_obs`, only when it is asked for by name; it writes nothing
  ([An experiment's recordings](#an-experiments-recordings)).
- `statistic_sets.py`: the named, versioned statistic sets a posterior can read off a batch of one
  channel's recordings (`StatisticSet`, `SETS`): the generic set's 73 numbers (`GENERIC`) and
  today's features, groups A to F with their flags (`FEATURES`); what a set is given of a batch
  (`SetInput`); a choice of sets, each whole or some of its numbers by name or by group (`choose`,
  `Chosen`); and a choice's numbers for a batch (`compute`), each row's its own whatever batch it is
  in ([The hybrid representation](#the-hybrid-representation)).
- `generic_set.py`: the generic set's code: version 2's 47 numbers off the response alone
  (`version_2`, in two parts, every number but the peak's width and then the width,
  `before_the_width` and `with_the_width`), the 26 driven numbers read at the tones of a driven
  recording's drive (`driven_numbers`), and version 3, the two joined (`version_3`).
- `statistics_graphs.py`: a choice's numbers with the generic set computed on the card a sub-batch at
  a time, each shape's computation captured once as two CUDA graphs and replayed
  (`GraphedStatistics`, `sub_batch_rows`, `widest_bucket`), bit for bit `statistic_sets.compute`'s
  ([The hybrid representation](#the-hybrid-representation)).
- `reduced.py`: what the trainer reads of a recording (`Reduced`), in a module of its own that
  imports nothing of PRISM, so that the network and the trainer read it without importing the
  trainer's simulation call.
- `training_rows.py`: the trainer's simulation call (`RowSimulator`): a training's rows simulated on
  the card by the fused simulator, each on the record clock of its own time scale, in parts within
  the memory budget, and each recording reduced on the card at once to what the trainer reads
  (`Reduced`); recordings a caller already holds reduced the same way (`reduce_recordings`); a
  pass's keys and a fixed set's (`pass_keys`, `set_keys`, `fixed_generator`). It refuses what the
  model, the box or the units cannot take with the recordings call's own helpers, and only the set
  trainer imports it, for a pass's keys and a fixed set's generator.
- `design_draws.py`: the designs a training draws, a row a design and a slot a recording
  (`Designs`): each row's drawn from an experiment's family by the caller's generator
  (`draw_designs`), its lengths from a grid over the family's box of lengths (`length_grid`); the
  design of an experiment's own recordings (`designs_of`); and what is read of a recording's drive,
  its tones, for the generic set's driven numbers (`Designs.tones`), and each component's tag, for
  the network (`tag_features`). It simulates nothing, and only the set simulation call, the set
  trainer and the inference from sets of recordings import it
  ([Drawing designs from a family](recordings.md#drawing-designs-from-a-family)).
- `set_simulation.py`: the set simulation call (`SetSimulator`): a batch of designs, each row's
  recordings at their own lengths and under their own drives, simulated on the card in one launch of
  the fused simulator's mixed-clock entry, cut only by memory, each recording on the record clock of
  its row's time scale, and reduced on the card a length at a time (`SetBatch`, `SetGroup`); the
  reduction an observation's recordings go through too (`reduce_group`), the normalisation the
  trainer's call shares (`normalised`), the amplitude a drive is read over
  (`reference_amplitudes`), and what a part is counted at beside its kernel's outputs
  (`beside_bytes`: what the statistics' graphs hold of the card, `STATISTICS_BYTES`, and a
  sub-batch's reduction), which the set trainer counts too. It writes nothing; the command line's
  [sets](command-line.md#sets) family reaches it, and so do the window's steps, through the set
  stages ([The set simulation call](#the-set-simulation-call)).
- `set_encoder.py`: the set encoder (`SetEncoder`), the network that reads a batch's rows of
  recordings as sets: each recording an element, from the hybrid network's two branches over its
  trace and its drive's tracks, the chosen sets' numbers, its offset and its log scale, its
  condition's tag and the log of its length, and a row's elements pooled by their mean, their
  maximum and their count, each element written at its own row and slot and the slots summed in
  order; a batch's lengths read in runs (`read_buckets`: a run takes each next length up to 1.4
  times its shortest, `READ_WASTE`), each run in one launch of each layer over its recordings padded
  to its longest, each layer set to 0 past each recording's own length, the time pools over its own
  positions and its spectrogram reflected at its own end, so that it reads as it does alone, each
  layer's lengths read from its convolution and each branch checked once, when the encoder is
  built, to be what that reading reads; the most a recording is padded, in whole frames
  (`most_padded`), which the set trainer's room counts; its scaling (`fit_set_scaling`), the hybrid
  network's with a flagged number fitted where its flag is 1; the range its training read
  (`seen_lo`, `seen_hi`, widened by `widen` from each training batch, read by `range_read`), part
  of its state; and each chosen number's flag (`flags_of`). It writes nothing; the command line's
  [sets](command-line.md#sets) family reaches it, and so do the window's steps, through the set
  stages ([The set encoder](science.md#the-set-encoder)).
- `set_training.py`: the set trainer (`train_sets`): a posterior trained on rows each a set of
  recordings, drawn fresh every batch from an experiment's family (`RowDraws`), simulated by the set
  simulation call in calls of many training batches (`pass_calls`, `cut_call`), read by the set
  encoder and learnt by sbi's spline flow, its fit kept after every pass; the frames a training
  batch and a call hold, measured once (`measured_frames`), and the identity a kept set training is
  held to (`fit_identity`); and a training's place in an average of several trained in turn
  (`Averaging`), which its kept fit and its posterior record. The command line's
  [sets train](command-line.md#sets-train) and the window's Training step reach it, through the
  averaged training of `set_average.py`, and the Checks step's timing through `time_sets`
  ([The set trainer](#the-set-trainer)).
- `set_fit_state.py`: a set training's kept fit, a `fit` record whose identity names its design
  (`DESIGN`), kept through today's session with this design's parts (`SetFitSession`); the code it
  is held to (`SET_FIT_CODE`, `present_code`); and the list of those kept (`kept_set_fits`,
  `kept_set_fit`).
- `set_records.py`: a set posterior's record, a `posterior` of the mode `"sets"`
  (`write_set_posterior`), read back with its checks (`load_set_posterior`, `LoadedSetPosterior`);
  the prior a set training draws from, one made for the configuration's model on its own kernel
  (`load_training_prior`), one an earlier PRISM made refused as such (`core.artifacts.earlier`); the
  networks built in their recorded shapes (`build_networks`); and the
  element spread, the
  in-distribution check fitted on each recording's element vector (`element_rows`,
  `fit_element_spread`). A record that averages several trainings it hands to `set_average.py`.
  It takes the models a set training trains from `set_models.py`.
- `set_models.py`: the typed models (`is_typed`), each registered model of your own that runs at
  its entry points, whose prior is screened on its own kernel; and the models a set training trains
  (`trainable_models`), each typed model that holds an experiment at the top of its folder of
  experiments. It reads the registry and the folders' listings only, and its head imports the
  standard library alone (the registry and the configuration, which import torch, are imported as
  it is called), so the window's step 1, its Prior step and its remembered selections list the
  models without the set trainer, its records or the fused simulator.
- `set_average.py`: an averaged set posterior (`average_sets`), several set trainings of one design
  written as one `posterior` record of the mode `"sets"` that names them as its parents, `member_1`
  to `member_8`, and holds no file of its own; read back by `set_records.load_set_posterior`
  through `read_averaged`, its members on `LoadedSetPosterior.members`, its encoder each member's
  joined (`AveragedEncoder`) and its flow drawing each draw from one member chosen with equal chance
  and averaging their densities, in the first member's coordinates (`AveragedFlow`); and the
  averaged training (`train_averaged_sets`): one training the set trainer's own, or several of one
  design trained in turn, each from its own seed and holding its place in the average, then
  averaged (`train_in_turn`), a stop between two continued after the last finished
  (`continue_after`; `continued_record` and `continued_turn`, which a narrowing round of an average
  continued after its last finished training shares, `set_rounds.round_sets`) and the averages begun
  and not written listed (`unfinished_averages`), a round's among them, `continued_as` saying of each
  which continues it; narrowed trainings are averaged only with the consent to read a narrowed
  posterior, which the average's record names, and only when narrowed around one observation record
  (`refuse_another_observation`, which a round continued or resumed makes before any training). The
  command line's [sets average](command-line.md#sets-average) and
  [sets train](command-line.md#sets-train) reach it, and so does the window's Training step, its
  averaged training, **Average these** and its list of averages begun
  ([An averaged set posterior](science.md#an-averaged-set-posterior)).
- `set_prior.py`: the prior of a model of one's own screened on its own kernel (`build_set_prior`),
  over the model's own bounds file in the file's order: today's sweep, walk, clusters and mixture,
  each knob an argument, each candidate simulated by the fused simulator on a card or its processor
  copy otherwise (`KernelScreen`), on the plain step, with no drive, from the starts the model
  declares, over today's screen's horizon at its fine step (`horizon`), and kept when its first
  variable is finite at the horizon's end, which a plain step makes the same as finite at every step;
  a seed draws the whole build. Its record is a `prior` whose body's `stability` marks the screen
  (`"screen": "kernel"`) and the simulator, read back by `store.load_prior`. A bounds file of another
  model's folder, that of the built-in model whose parameters the typed 3D model shares among them, is
  refused under the bounds. The window's Prior step runs it for a typed model, and so does the
  command line's [prior](command-line.md#prior).
- `set_inference.py`: the inference from sets of recordings (`infer_sets`): bench recordings, each
  made under one of an experiment's conditions or under none (`GivenRecording`), checked before
  anything is reduced (`checked`), reduced together as one row's set, a group of each length
  (`observed_batch`), read by a set posterior with each recording's in-distribution reading
  (`read`; its three parts, the element's distance, the excursion and the numbers past the range
  the training read, `in_distribution`, `Reading`, `PastRange`) and drawn from (`draws`); the
  observation, of the mode `"sets"`, under the name given for it, and the inference
  written as records. A cell's values simulated once at a design, on the card (`infer_cell_sets`,
  through `core.SBI.set_calibration.simulated_truth`), are read and drawn from as recordings given
  are, its recordings written as `.npy` files of the observation's record and its truth, its cell,
  its design and its seed in its source. The command line's
  [sets infer](command-line.md#sets-infer) reaches it, and so does the window's Inference step, in
  both its forms.
- `hybrid.py`: the hybrid network (`HybridEmbedding`), a trace branch and a spectrogram branch
  joined with the chosen sets' numbers, the offset and the log scale; its frozen scaling (`Scaling`,
  `fit_scaling`), read back from the network's buffers; the flat input it reads (`pack`); and the
  in-distribution check (`Spread`, `fit_spread`, `distances`, `excursions`).
- `hybrid_training.py`: a posterior trained with the hybrid network as its flow's embedding (`train`,
  `Recipe`, `Rows`, `Trained`, `FLOW`, the flow built by `build_flow`), its evaluation on held-out
  rows (`evaluate`, `log_densities`) and the step check (`step_check`).
- `ppc.py`: the posterior predictive check's bin-by-bin simulation loop.
- `overlay.py`: the figures that set posterior-predictive traces against the observation.
- `analysis.py`: the calibration data generator (`gen_cal_data`), the predictive-check statistic and
  the informativeness measure.
- `Priors/prior.py`: `Prior`, the stability-screened prior: a global census of the box, a random
  walk inside the box that densifies it (`_walk`, shared by every model), HDBSCAN, then a Gaussian
  mixture (`construct_prior`).
- `Priors/nadrowski_prior.py`: the Nadrowski model's census, and the simulation its walk tests each
  step with.
- `Priors/hopf_prior.py`: the Hopf model's census and walk simulation.
- `Priors/bp_prior.py`: the BP model's census and walk simulation.
- `Priors/user_prior.py`: the same sweep and walk for a model of one's own (`UserPrior`), which
  simulates nothing itself: each candidate is judged by the screen it is handed (`finite`), its
  columns put in the model's own order by name when the box lists them in another; and
  `drawn_inits`, a user model's starts wherever one is made: each a number, or drawn from its range
  where and as the built-ins draw theirs.
- `Priors/log_uniform.py`: a log-uniform distribution that sbi's `MultipleIndependent` can move
  between devices.
- `Priors/sbi_prior_wrapper.py`: gives sbi a mean and a standard deviation for a prior it can only
  sample.
- `Priors/Scaling Priors/scaling_prior.py`: the rescale block's prior, uniform or log-uniform per
  parameter.
- `Priors/Forcing Priors/forcing_prior.py`: the drive parameters' prior.
- `Priors/Product Prior/product_prior.py`: `ProductPrior`, the ND prior and the rescale prior as one
  distribution.

### `core/Simulator`, `core/Solvers` and `core/Models`

- `Simulator/simulator.py`: `Simulator`, which integrates a batch segment by segment, each segment
  at the step its plan hands it, and picks the rule (`heun` or `heun_compiled` for a model that admits
  the corrected step and is handed a plan, `euler` or `euler_compiled` otherwise), and `SimulationError`.
- `Simulator/nadrowski_simulator.py`: binds the Nadrowski parameter columns, by position, to
  `NadrowskiModel`.
- `Simulator/hopf_simulator.py`: the same for `HopfModel`.
- `Simulator/bp_simulator.py`: the same for the BP model, choosing the full or the steady-state form
  by the number of parameters.
- `Simulator/user_simulator.py`: the same for a user model.
- `Solvers/sdeint.py`: the solver, two rules each in two forms: the plain Itô Euler–Maruyama step
  (`euler`, a Python loop, and `euler_compiled`, a TorchScript step replayed from CUDA graphs where it
  can be) and the corrected step, stochastic Heun (`heun` and `heun_compiled`, the same two forms); all
  take the step from their caller (`step_tensors`).
- `Solvers/nvrtc.py`: PRISM's binding, through ctypes, to NVIDIA's runtime compiler and to the CUDA
  driver, over the libraries torch ships: CUDA C++ compiled to PTX at run time (`compile_ptx`, whose
  failure is a `CompileError` holding the compiler's log; a library it cannot load is a
  `CompileError` for the compiler and a `RuntimeError` for the driver), the PTX loaded into the
  context torch computes in (`load`), a kernel launched on torch's current stream (`Function`, which
  refuses before the launch a tensor away from the kernel's card or not contiguous, an int past 32
  bits and anything that is none of a tensor, an int, a float and `nvrtc.U32`, but cannot know the
  kernel's parameter types or count, so its caller hands it the kernel's own), and the scan of a
  kernel's PTX for double precision (`unexpected_double_precision`), which `fused` runs on every
  kernel as it is built.
- `Solvers/fused.py`: the fused simulator on the card, for a model of one's own: every recording of
  a call simulated by one thread of one kernel, generated from the model and compiled at run time
  (`build`, `simulate`, `Result`), with its keys (`draw_key`, `key_from_seed`), its packed drive
  (`pack_drive`), its memory (`peak_elements`, `rows_that_fit`), its guard (`MAX_FINE_STEPS`) and the
  name its recordings carry (`SIMULATOR_VERSION`); the mixed-clock entry, each recording of a
  launch at a stride and a length of its own (`MixedClock`, `simulate_mixed`, `build`'s `mixed`)
  ([The fused simulator](#the-fused-simulator)); and `SimulationError`, the error a launch that fails
  is raised as, its own and not today's simulator's error of that name (importing the fused
  simulator brings the drives with it, which only the recordings' path may reach).
- `Solvers/cpu_kernel.py`: the fused simulator's kernel on the processor: the card's kernel's text
  compiled by Zig's C compiler, which the `ziglang` package ships, loaded with ctypes and run over the
  processor's cores (`build`, `simulate`), in a folder of the process's own under the system's
  temporary folder; `available` asks whether the compiler runs, and every failure to build or load a
  copy is a `CompileError`.
- `Models/nadrowski_model.py`: the Nadrowski model's drift and noise, its two TorchScript steps
  (`compiled_step`, `compiled_corrected_step`) and its declaration that it admits the corrected step
  (`admits_corrected_step`).
- `Models/hopf_model.py`: the same for the Hopf normal form.
- `Models/bp_model.py`: the BP model in full; it has no TorchScript step, so BP runs the plain Python
  loop on every device.
- `Models/bp_model_steady.py`: the BP model with its fourth time constant at zero.
- `Models/user_model.py`: a user model: its texts compiled with sympy (`parse_user_model`) into a
  `CompiledUserModel`: the variables' drifts and noise strengths, the named intermediates they read,
  the entry points (`EntryPoint`, each with its unit, its scale and its derived scale, whose
  dimension is checked against the unit through `core.Helpers.units`) and the constants; `UserModel`,
  the torch model that meets the solver's contract, with one drive channel per entry point, read
  where the drifts name it, or, for a model that declares none, one per variable added after its
  drift; its two generated TorchScript steps; whether it admits the corrected step
  (`self_dependent_noise`, read through the intermediates); and `compile_channel`, which compiles
  an experiment's recorded channel, an expression that may name the model's variables,
  intermediates and parameters and no other name but the functions and `pi` (an entry point, a
  constant, `x_scale` or `t_scale` is refused, field `experiment`), into a function of a whole
  trajectory, `(rows, variables, frames)`, and its rows' parameters, which computes only the
  intermediates the channel needs and returns `(rows, frames)`; and `compile_expression`, one
  expression compiled into the same closures over a list of names.
- `Models/cuda_model.py`: a model of one's own printed as C in single precision, for the fused
  simulator: its drifts, noise amplitudes, intermediates and recorded channels as two functions
  (`model_source`, through the printer `print_c`), in the arithmetic of the model's compiled step,
  one text that compiles both for the card and for the processor after a prelude of the target's
  own (`CARD_PRELUDE` is the card's).
- `Models/stepping.py`: the plain stepping of a model of one's own, the fused simulator's reference:
  its expressions, in the forms the printer prints, compiled as closures and evaluated in eager
  torch (`evaluate`: the intermediates, drifts, noise strengths and amplitudes at a point), and
  stepped one fine step at a time on unit normals handed in, in the kernel's order of operations
  (`step`, and `integrate` for a whole path, `(rows, variables, steps + 1)`), the step one value or
  one for each row, in the state's dtype. The corrected step asked of a model whose noise names its
  own variable is a `ValueError`, as the kernel's build refuses it. The kernel's suites hold the
  kernel to it, and the model builder's Validate and Save integrate a model with it, 100 plain steps
  in double precision on seeded normals, before a model is saved.

### `core/artifacts`

- `__init__.py`: the package's public names, re-exported from the modules below.
- `store.py`: `ArtifactStore`, `ArtifactWriter`, the loaders, `Accept`, `KIND_DIRS` and the default
  store (`default_store`, `use_store`, `resolve_store`).
- `manifest.py`: the manifest's schema: the header keys, each kind's body keys, `validate`, and the
  config and conditioning blocks.
- `identity.py`: `SimulationIdentity`, the simulation cache's identity, and its `FORMAT`.
- `provenance.py`: who made a record and from what: git, package versions, input files and their
  hashes.
- `earlier.py`: records made by an earlier PRISM: the one sentence every refusal of one ends in
  (`EARLIER_PRISM`, given by `refused_as_earlier` under the field that names the record), and the
  test that tells one by its marks (`todays_design`: a prior whose body's `stability` does not mark
  its model's own kernel's screen, `"screen": "kernel"`, or a record one of whose parents is of an
  earlier PRISM). It imports nothing but the refusal, so that any front end and any stage may ask
  it; `set_records.load_training_prior`, the Prior step and the window's remembered prior ask it.
- `report.py`: the two text renderers, a record's manifest (`render_manifest`) and its lineage
  (`render_lineage`).

### `core/diagnostics`

- `__init__.py`: re-exports the five diagnostics, the three probe checks and the card test.
- `sbc.py`: SBC repeated on one posterior: the spread of each parameter's KS p-value, optionally one
  probe count at a time (`sbc_repeats`).
- `identifiability.py`: what a posterior kept (`identifiability_rotation`) and whether the data
  carry the information at all (`identifiability_laplace`, `identifiability_jacobian`).
- `ablation.py`: which conditioning channels the flow can see (`channel_ablation`).
- `feature_sets.py`: the features a configuration's diagnostics are built over, and the guards that
  refuse a configuration they do not cover.
- `probes.py`: the probe checks (`probe_band`, `probe_mask`, `probe_drive`): they measure the chi
  probe settings on a lab's cell and change none of them.
- `probe_math.py`: the pure helpers the probe checks share: recording geometry, default grids and
  spectrum measures.
- `card.py`: the card test (`card_test`): the `smoke` command's four stages, the prior, the training,
  the calibration and a simulated inference, run end to end at tiny sizes as one step, which
  `smoke` calls; it prints nothing of its own and tells its caller each stage's start and end.
- `rng.py`: the old address of `core.rng.seeded`, kept as a re-export of the same object, which the
  card test reads each time it runs.

### `core/tool`

- `__init__.py`: `build_parser` and `main`: parse, choose the store root, run one handler, turn the
  outcome into an exit code.
- `prior.py`: `prior`, a typed model's prior built on its own kernel (`set_prior.build_set_prior`).
- `stages.py`: `train`, `validate`, `infer` and `tsnpe`, one thin handler per stage.
- `diagnostics.py`: `sbc`, `identifiability` and `ablation`.
- `sets.py`: the `sets` family: training and inferring on sets of recordings.
- `probes.py`: the `probes` family.
- `smoke.py`: `smoke`, every stage end to end at tiny sizes.
- `browse.py`: the `artifacts` family: read, annotate and tidy the store.
- `config_args.py`: the shared flag groups, the configuration builder (`build_cfg`), `knobs`, the
  figure sink and the success line.
- `fields.py`: which flag answers each refusal field (`FLAG`).
- `help_defaults.py`: the one table of how each flag's help states its default.
- `logging_console.py`: the two console handlers: information to stdout, warnings and errors to
  stderr.

### `core/gui`

- `app.py`: builds the program: the `QApplication` and `MainWindow`, the root-logger handler, the
  figure settings (`mpl_theme.install`), the watch on Windows' end of a session, and a last-resort
  exception hook that shows an unhandled error in the window's question. It applies the memory limit
  remembered for this computer (`memory_limit.apply_remembered`) before the window is made, so no
  batch is planned without it.
- `main_window.py`: `MainWindow`: the rail and, beside it, the page of the part in sight (Home,
  Parameter inference, Records, Your own models, Settings and Help), each part but Home built the
  first time it is opened; `go_to` moves
  between them (the inference screen's `navigate` signal asks it to open another place), and a close it accepts
  saves the panels' state. It carries out Home's presses that do more than open a place: "Continue
  with these" and the reopening's offers (`_action`), reads the room again when the window moves to
  another screen, and ends a chain of loads when the window closes or Windows ends the session.
- `screens/shell.py`: the window's two regions, the rail and the stack of the parts' pages, and the
  page a part shows in its place when it could not be built.
- `screens/home_screen.py`: Home: the next step with its one main button (which may be "Continue
  with these" or a reopening's offer), where each step of parameter inference stands, what each part
  is for, the newest records and the latest runs.
- `screens/inference_screen.py`: Parameter inference: six steps over one shared `SbiSession`, each a
  page of its own, and the step gates (`refresh_gates`). It owns what the six pages share: the one way
  a record comes into use (`take_prior`, `take_posterior`, `take_observation`; `new_draft` replaces
  the session), which choices are changed and not applied (`pending`), the plan in use (`plan_source`,
  `take_plan`), the chain of loads (`load_chain`), the offers a reopened window makes (`read_offers`,
  `continue_from`, `continue_round`, `resume_kept`, `resume_round`) and Home's "Continue with these"
  (`continue_with`).
- `screens/artifact_screen.py`: the part Records, over `core.artifacts`.
- `screens/models_screen.py`: Your own models: the list of the user models, and the model builder.
- `screens/model_builder_screen.py`: the user-model builder. It has no drive boxes and writes the
  model file's version 4; a model that uses random starts, named intermediates, entry points or
  constants opens read-only (`model_store.builder_view`).
- `screens/settings_screen.py`: Settings: the appearance, and This computer: the memory limit and
  the keep-awake switch, each remembered for this computer (`memory_limit.py`), with the free
  graphics-card memory read on request and what the last run on this computer measured.
- `screens/help_screen.py`: Help: the reference assembled from each part's help text, and the
  window's keys.
- `panels/run_host.py`: `RunHost`, the mixin that makes a page the host of a run: `dispatch()` to the
  run controller, the set of pages every run locks, and the moves of the run's page in and out of the
  page's column, its figures with it. A page lists it first among its bases.
- `panels/base_panel.py`: the sink that renders a run's figures to PNG on the worker
  (`_png_fig_sink`), and the warning said once for each figure that could not be shown
  (`FigureNotShown`).
- `panels/inference_tabs.py`: the import surface of the six inference steps' panels; Help reads it by
  string path.
- `panels/inference/base.py`: what a training's page and a narrowing round's share: the run itself,
  on sets of recordings, as the page hands it to the controller (`set_training_spec`).
- `panels/inference/step_page.py`: `StepPage(RunHost, QWidget)`, what the rebuilt steps are made of: a
  heading, "In use", a form, and the foot ("Before you start", the reason, "Check again" and the one
  main button). A page says what it supplies (`main_words`, `main_pressed`, `read_disk`,
  `selection_rows`, `plan_fields`, `plan_read`); the base reads the saved records only when the page
  is shown, after a pause in typing, at a run's end, on a store change, on "Check again" and at the
  press, and never while a run is live.
- `panels/inference/resume.py`: a kept training or a kept narrowing round on sets of recordings after
  a reopening: the one reading of the offers, what stops a Resume or a Continue before anything is
  read (a record it names gone, another model held in step 1), and the call made from the kept
  record, never from a form; the one Continue of an average begun and not finished, which the
  Training step's list and the Narrowing round step's both press.
- `panels/inference/config_tab.py`: step 1, Model and options: the model, its options, the units
  (the model's file, units typed, or a units file of any folder) and the plan row.
- `panels/inference/prior_tab.py`: step 2, Prior, in two views (a saved prior; a new one), which builds
  the configuration as it reads and dispatches `build_prior`; for a typed model it lists the model's
  own bounds files, builds its prior on its own kernel (`set_prior.build_set_prior`) and reads the
  prior in use, built or saved, by `set_records.load_training_prior`, a saved one an earlier PRISM made
  said so and not loaded (`core.artifacts.earlier`), importing the set path only as such a build or
  load runs.
- `panels/inference/posterior_tab.py`: step 3, Training, in two views (a training; a saved
  posterior): the form of an averaged training on sets of recordings, which dispatches
  `set_average.train_averaged_sets`, the list of kept trainings and of averages to continue, the
  table of the model's set posteriors with what the pass rule said of each, the load of one by
  `set_records.load_set_posterior`, and the average of saved trainings (`set_average.average_sets`),
  importing the set path only as such a run starts.
- `panels/inference/validate_tab.py`: step 4, Checks (`ValidatePanel`), the checks of a posterior
  trained on sets of recordings: the pass rule's headline over a block for each of its three designs
  (side by side while the width holds them, one above another when it does not; a narrowed
  posterior's round design in a block of its own), the table of the checks that inform and the
  tool, a design's result page in the step's place, and the starts of the checks: each press hands
  its stage the session's configuration and dispatches it (`set_pass_rule.pass_rule_sets`,
  `set_checks.step_check_sets` and `input_use_sets`, `set_training.time_sets` at the Training
  step's settings, or `check_scratch.set_card_check`), importing the set path only as such a run
  starts. A check's press of the posterior remembers it, for the Training step's list and Home's
  "Continue with these".
- `panels/inference/check_page.py`: a design's block and its result page: the calibration's coverage
  at four levels and the narrowing of each parameter, the floor, the predictive check with its
  references and its figures. Made inside the step's page, out of sight until opened, and reading
  nothing.
- `panels/inference/check_forms.py`: the step's two sizes (the step check's observations at each
  step and the input use's held-out rows), read through the rules their stages apply again, what a
  press hands its stage by the stage's own argument names, and the run a press starts.
- `panels/inference/check_results.py`: a check's result as a widget, from its record's manifest and
  its folder, or from its run in the history: the verdict, the table and the figures, each captioned
  in the window's words.
- `panels/inference/infer_tab.py`: step 5, Inference, of a posterior trained on sets of recordings,
  in two modes: your recordings, the table of `widgets/recording_groups.py`, whose drives it writes as
  a bench experiment under the observation's name before it dispatches `set_inference.infer_sets`; or
  a simulated cell at one of the pass rule's designs, by `infer_cell_sets`. Once the run has ended it
  says the result: each parameter's range, each recording inside or outside what the training saw,
  the next steps, and beneath them the observation's predictive check
  (`set_predictive.predictive_check_sets`), which informs.
- `panels/inference/tsnpe_tab.py`: step 6, Narrowing round, which dispatches `set_rounds.round_sets`
  around an observation on sets of recordings, as many trainings as the posterior in use averages:
  the round's facts and form (the region's level and directions, the time for each training and the
  Training step's sizes), the list of observations, the list of kept rounds with Resume (`resume_fit`)
  when nothing stops it and Delete, a round of an average begun and not finished with its Continue,
  and the round's result and next steps.
- `panels/inference/help_text.py`: the steps' help text, keyed by field.
- `run/controller.py`: the one run of the process (`controller()`): its start, its worker, the lock on
  every panel, its two files, its stop, its tries and its end.
- `run/model.py`: a run as the window reads it (`RunModel`): its state, sentence, stage line, time
  axis, health and messages, read from its lines and progress rows with no window and no thread;
  what the page knows of a run (`RunSpec`) and what the shell reads of it (`RunStatus`).
- `run/readings.py`: the one table of the engine's lines the run's page reads, each matched on its
  whole shape, and the window's own sentence for each warning and error it can say.
- `run/view.py`: the run's page (`RunView`), drawn from the run's model, with its stop button.
- `run/questions.py`: what a stop and a close ask, the question of keeping a training a stop kept,
  and the reason Windows is given not to end the session while a run is live.
- `run/ends.py`: how a run ended, in words, the rail's foot in each state of a run, and the sentence
  that says what the last run on this computer did and measured.
- `run/retry.py`: a failure as the run's page says it, and the window's tries after the card ran out
  of memory.
- `run/loss.py`: the fit's loss by epoch, drawn by the window itself from the epoch records.
- `run/history.py`: a run's history file, `<run id>.json` in the folder `runs` beside the settings
  file, written whole, by the window alone, and its readers: the last run on this computer, the last
  that measured its batches, the pace of a training of a given size, and every run the offers read.
- `run/textfile.py`: a run's dated text file, `<run id>.txt` beside it: every finished line the run
  writes, stamped, as it is written.
- `chain.py`: the six steps' rules, with no widget: what each holds or waits for, the step in hand,
  and Home's next step, with the sentence that names what was in use last time.
- `keys.py`: the window's places and keys as tables, with no widget: the parts in the rail's order,
  the six steps, and the keys that open each.
- `session.py`: `SbiSession` and `ConfigDraft`, what the six inference steps share.
- `step_facts.py`: what a step says before it starts, as values with no widget and no engine: a fact
  (a marker with its lead word and sentence, blocking or not), the order facts stand in, the reason
  beside the main button, where a field's value came from, how long something takes, and the words
  of each step's facts. A fact that blocks and a marker that says it does not agree are refused as
  the fact is made.
- `check_catalogue.py`: what each check is, as values (today's twelve, which the window no longer
  runs, and the eight of a set posterior): its key and place, its name and sentence, its group and
  role, the words of its buttons and the kind of record it writes. It and the next two import no toolkit, no torch and no engine setting.
- `check_lineage.py`: which records count for what is in use (matched by id, never by name; the
  newest that counts decides), the state each check's row of a set posterior reads and the headline
  over its designs; with the one reading of the disk the screen makes.
- `check_readings.py`: how a check's record is read: the state each deciding check's record reads,
  by the rules each is judged by (the engine decides the frequency band and the calibration; the
  others are judged here, each number a named constant), the comparison of the share of unusable
  driven recordings a training's set holds with the audit, and the sentence and table of each
  check's result; and of a set posterior's: each design's figures and each section of its result
  page.
- `set_readings.py`: how the Training step reads a posterior trained on sets of recordings, with no
  toolkit and no torch: its kind (one training, an average of several, narrowed), the experiment it
  was trained for, its place in an average, the window's built-in sizes of a training, and what the
  pass rule's newest records at full size say of it at each design (a narrowed posterior's round
  design alone decides).
- `check_scratch.py`: the temporary store of the checks that keep nothing but a result (today's
  timing of a short fit and card test, and the card test of sets of recordings), made for the one
  run and removed however it ends, so
  that the process's store is never swapped and nothing either check makes reaches the records in
  use.
- `plans.py`: plans in the window: a model's plans listed, one read with the two checks its reader
  cannot make (the bounds file is in the model's folder, the units resolve), one saved, the forms of
  every step filled from one, and the origin of each field's value. The folder is handed in, so a
  test never lists or writes the real one.
- `remembered.py`: where the rebuilt steps and Settings' This computer write what they remember (each write reaches
  the settings file at once), and the picks Home offers to continue with, each left out when it can
  no longer be found as it was used.
- `memory_limit.py`: the memory limit and the keep-awake wish, each stored under this computer's
  name; the one module that assigns `config.SIM_VRAM_CEILING_GIB`, and the planner's own answer to
  what is in force.
- `continuing.py`: what a reopened window can offer, from the run history and the kept trainings,
  with no toolkit, no engine and no reading of its own: Resume for a kept training on sets of
  recordings, named by which training of how many it is, Continue for an average begun and not
  finished, a kept training or a kept narrowing round of today's design with Delete alone; and Resume
  for a kept narrowing round on sets of recordings, with a sentence of what it trains around, or,
  when a record it names is gone, the reason in its place (`records_gone` in
  `panels/inference/resume.py`), which the Narrowing round step lists. No run history offers
  anything to continue: a training on sets of recordings keeps no simulation set.
- `load_chain.py`: a chain of loads, each started once the run of the one before has returned its
  record, stopped with a reason when one cannot go on.
- `worker.py`: `Worker`, which runs a callable on the global thread pool with its output routed to Qt
  signals and, given the run's text file, every line written there.
- `streams.py`: the routing of a run's output to its lines, its progress rows and its text file,
  `CancelToken` and `WorkerCancelled`.
- `vt.py`: turns what tqdm writes into progress rows and log lines.
- `one_instance.py`: one PRISM at a time: the lock beside the settings file, and the local server a
  second start knocks on.
- `this_computer.py`: every request PRISM makes of Windows for a run (staying awake, the reason not
  to end the session, the taskbar's flash), and the watch on Windows' end of a session.
- `texts.py`: how the window writes a date, a number and a length of time, the same whatever
  Windows' regional setting.
- `record_words.py`: what a record is called on screen, the same in every list, table and sentence.
- `reported.py`: drawing code that reports its own errors (`reported`).
- `file_chooser.py`: the one place PRISM's own code opens a file chooser (`choose_file`).
- `fields.py`: which control answers each refusal field.
- `settings.py`: the one `QSettings` store and its typed helpers.
- `design.py`: the look's one table of colours, type and sizes, and the palette and style sheet built
  from it.
- `style.py`: `PrismStyle`, Fusion with what a style sheet cannot do, and the focus ring.
- `paint.py`: the painters of the look's small marks: the tick box, the radio dot, the markers and
  the glyphs.
- `theming.py`: the appearance (Follow Windows, Light, Dark), and the one place that applies it.
- `fonts.py`: the window's lettering: Inter, a book face and a fixed-width face (the bundled Cascadia
  Mono), made in code.
- `icons.py`: the bundled icon font.
- `mpl_theme.py`: matplotlib's process-wide settings for every figure the engine builds, written once
  as the application is built: the light side of the look in either appearance, so a change of
  appearance leaves them, and every figure saved, as they were.
- `app_icon.py`: the application icon, loaded from its PNG set.
- `assets/app/build_app_icon.py`: renders the icon's editable SVG source to the PNGs that ship.
- `assets/icons/build_prism_icons.py`: generates the five-glyph icon font.
- `widgets/rail.py`: the rail: PRISM's name, a row for each part, the six steps under their part
  while it is open, and the run's state at its foot.
- `widgets/page.py`: the devices every page is built from: the sentence in the book face, the
  heading, the page with a middle that scrolls, and two columns that become one.
- `widgets/form.py`: a page's form: its rows (a label, a field, a unit and where the value came from,
  with one line under the field), the fold "Rarely changed", and the name and note of the record a
  run makes, with the name checked as it is typed.
- `widgets/facts.py`: the foot of a page: "Before you start", the reason, "Check again" and the one
  main button. The foot never scrolls; the facts scroll inside a height of their own.
- `widgets/in_use.py`: the head of a page's scrolling body: what the step holds, how many choices
  below are changed and not applied, and the page's own line.
- `widgets/ask.py`: the one dialog the window asks and tells through: a question, a notice, a refusal
  or a failure.
- `widgets/marker.py`: the state marker, as a widget and as an icon.
- `widgets/message_row.py`: a message row: a marker and one sentence in the book face.
- `widgets/rule_table.py`: a table with three ruled lines, and none between its rows or columns.
- `widgets/list_detail.py`: a list and the detail of one of its items: the list alone, the detail
  beside it while the page is wide enough for both, or in its place with a link back to the list.
- `widgets/result_region.py`: what a page says after its run: a verdict, sentences, a ruled table,
  captioned pictures, lines to copy and up to two next-step buttons that carry what the step they
  open is to take. Hidden while it holds nothing.
- `widgets/ruled.py`: a block with a ruled line along its top or bottom edge, and the section heading
  built on it.
- `widgets/time_axis.py`: a run's time axis, as plain numbers, the widget that paints them and the
  line of words under it.
- `widgets/choice.py`: the drop-down of the look, as wide as its longest item up to a cap, with its hint
  drawn in the palette's hint colour.
- `widgets/artifact_picker.py`: the input-file picker (`ArtifactPicker`) and its store twin
  (`StorePicker`).
- `widgets/recording_groups.py`: step 5's table of recordings grouped by drive: the spontaneous
  recordings, then a group a drive of one tone or two, each file with its frame interval, numbered in
  the order made; what it holds as typed, what it is remembered by (never an amplitude or a frame
  interval), and the rows of the bench experiment it is written as.
- `widgets/artifact_table.py`: Records' table and its one row formatter.
- `widgets/log_pane.py`: a read-only pane of text lines: a run's full text on its page.
- `widgets/figure_stack.py`: a page's figures, as tabs of pictures, each with "Pop out"; while a run's
  page holds the stack, only that run's figures are in sight, and while a run is live a figure pops
  out as its picture.
- `widgets/figure_window.py`: a figure popped out into a window of its own: an interactive copy,
  unpickled on the GUI thread, with matplotlib's toolbar, whose icons follow the theme (`retheme`)
  and whose Zoom and Pan show while they are on; or, for a figure held only as a picture, a zoomable
  picture. An interactive window shows its picture while a run is live (`hold`).
- `widgets/refusal_box.py`: the one "Check your inputs" box.
- `widgets/param_grid.py`: grids for typing bounds and cell values.
- `widgets/labeled_inputs.py`: the typed numeric fields and file pickers.
- `widgets/source_toggle.py`: a switch between a file and typed values.
- `widgets/help_badge.py`: the "?" badge beside a setting.
- `widgets/field_row.py`: labelled fields in one row.
- `widgets/forms.py`: the one place a form layout is built.
- `widgets/adaptive_stack.py`: a stacked widget sized to the visible page, not the tallest.

### `core/Helpers`

- `file_manager.py`: parsing the bounds, cell and units files (a model file is `model_store`'s);
  atomic saves; listing an input folder; the prior's mixture on disk.
- `helpers.py`: `rescale`, and `get_even_ids`, the segment boundaries.
- `labels.py`: the symbols and unit annotations of plots and the window.
- `model_store.py`: the model file of a user model: the strict reader of version 4
  (`_check_version_4`), the check of a version-1-to-3 file by the rules it always met and its
  migration to version 4 in memory (`to_version_4`), the compile of a loaded file (`compile_model`),
  the model builder's view (`builder_view`, which says why a model opens read-only) and the save,
  which writes version 4 and the model's first bounds, cell and units files, the JSON last.
- `units.py`: physical dimensions and the cell's units, through pint (`config.unit_registry()`):
  `dimension` and `expression_dimension`, with which the compiler checks a derived scale against its
  entry point's unit, and `cell_unit` and `to_cell`, which put a physical value into the cell's units
  by its dimension, from the units file's tokens (a mass as force × time² / length, a temperature in
  kelvin, a frequency per cell time, from the time token, as `SimConfig.freq_si_to_cell` takes it);
  units that cannot express a value are refused, field `units`.
- `visualizers.py`: shared plotting: `save_figure`, the predictive-check, overlay and loss figures,
  and `emit_figure`.
- `plot_colours.py`: the four named colours every figure the engine draws takes a colour from; it
  imports nothing.

### Two notes

- **`core.SBI.pipeline` is a façade.** Its extracted siblings (`train`, `prior_screen`,
  `chi_probes`, `summaries`, and the sine drive builder from `core.forcing`) are re-imported at the
  end of the module, because tests rebind names on it: a test that rebinds `pipeline.<name>` changes
  what code reads through the module at call time, and nothing else. So every consumer must read
  these names as `pipeline.<name>`, and the siblings that call back into the façade (`train`,
  `chi_probes` and `summaries`) do so through the module object (`_pipeline.<name>`), never through a
  `from` import. A consumer that bypasses the seam fails silently: the patch stops landing, and tests
  go slow or quiet, not red. Deleting a re-import fails when the name is next read:
  - a `NameError` from the façade's own code, which uses several as module globals (among them
    `gen_stats`, `gen_chi_block`, `_subset_probe_rows`, `build_nondim_sin_force_tensor`,
    `count_pathological`, and `_PATHO_MAG` only in its `[patho]` lines, the last of them after
    generation ends);
  - an `AttributeError` for a consumer that reads `pipeline.<name>`;
  - an `ImportError` for one that imports it.

  Two re-imports, `VALID_PRIORS` and `_ZSCORE_CHECK_MAX_ROWS`, are read by nothing through the
  façade. The same re-export pattern holds in `core/config.py` (its re-export of `SimConfig`), in
  `inference_tabs.py`, at the end of `core/orchestrator.py` (the bench-recording builders, which the
  suites patch there) and in `core/diagnostics/rng.py`. Deleting one of those fails loudly too, with
  one exception: Help reads `core/gui/panels/inference_tabs.py`'s `HELP` by string path and skips
  it when it is absent.

## Stages and compositions

**The flow.** A bounds file and a units file become one configuration, and four stages in
`core.orchestrator` run on it in order:

```
bounds + units -> cli.make_sim_config (a bounds-only configuration) -> build_prior
               -> build_posterior -> validate_calibration -> infer_and_visualize
```

A cell's truth enters only where it is needed, through `cli.load_and_validate_gt`: inside
`simulated_inference` (which takes hand-entered values through `SimConfig.inject_ground_truth`
instead), in the tool's `build_cfg(load_gt=True)` (the Laplace and Jacobian identifiability checks
and the probe checks' `band` and `drive`). A narrowing round
puts back its observation's recorded truth (`LoadedObservation.install`), which it uses only to
report whether the truth lies inside the region. The training rows never depend on the cell.

- `build_prior` builds the stability-screened prior over the ND box (`pipeline.gen_prior`) and
  writes a prior record.
- `build_posterior` trains a neural posterior in latent coordinates and writes a posterior record.
  With the rotation on, a fresh run first computes the Fisher rotation (`decorrelate`). A resume, or
  a refit of a complete cache, reuses the rotation stored in its simulation cache's header, and a
  narrowing round reuses the parent's rotation carried in its region, so neither runs the Fisher.
  Then `train.train_nn`, handed a `TrainingPlan`, runs `pipeline.gen_training_data` and trains the
  flow on its rows. Each batch takes one (t_scale, T_obs) pair from a Sobol schedule, shared by every
  row of the batch, simulates at a fine ND step and downsamples to the experiment's sampling; in chi
  mode each batch draws its probe count, placement and lock-in lengths, and
  `chi_probes.gen_chi_block` builds the probe block. `statistics.conditioning_rows` assembles every
  row.
- `validate_calibration` runs SBC and the joint coverage test (TARP) on data simulated from the
  posterior's own prior (`analysis.gen_cal_data`, which calls `gen_training_data` with no cache) and
  writes a calibration record.
- `infer_and_visualize` samples the posterior for one observation, draws the corner plot, runs the
  posterior predictive check (`ppc`) and the overlay figures, and writes an inference record.

**The observation builders** each write an observation record, which an inference and a narrowing
round name as a parent. `generate_observations` simulates a cell's ground truth at a fine step and
downsamples it as training does a row; `build_experiment_observation` builds one from bench
recordings (`RecordingSet`, through the builders in `core.SBI.observations`).

**The compositions** chain stages for the front ends and refuse every bad input before the first of
them spends anything.

- `simulated_inference`: the sample count, the observation length, the name and the cell are checked
  first, then `generate_observations` and `infer_and_visualize`; it returns both records.
- `experimental_inference`: the same for recordings, through `build_experiment_observation`.
- `build_truncation_region`: the narrowing round's region, drawn from a posterior around a recorded
  observation.
- `tsnpe_round`: `build_truncation_region`, then `build_posterior(truncation=region)` on the same
  prior; the proposal is the truncated prior, never the posterior.
- Four readers once served the window, and none does now, its steps training on sets of recordings;
  none is a public entry: they copy nothing and write nothing.
  `training_preview` reports what `build_posterior` would do at a budget (the width, the peak memory
  against the planner's budget, whether it resumes) and never raises. `training_reading` is its half
  that asks the graphics card nothing: whether the simulation cache would resume, the batches saved,
  the other saved sets and everything each differs in (the same facts as
  `training_checkpoint.sibling_differences`, worked out from its two helpers), and the preview calls
  it. `matching_fits` names the kept trainings `build_posterior` could resume instead of the training
  at hand, from the same settings the stage compares; it never raises. `fresh_run_near_misses` is the
  older reader of the near-miss question of [The artifact store](#the-artifact-store).

A composition looks its stages up in the module's globals at call time, so a patched stage takes
effect inside it.

**`core.runs.public_entry`.** Every public stage, composition and diagnostic carries this
decorator, and nothing else does
(`test_the_public_entries_carry_public_entry_and_nothing_else_does` in
`tests/test_artifact_store.py` pins the set).

- It hands the function a private copy of its configuration, and no stage mutates what it is handed
  ([Rules the code keeps](rules-and-traps.md#rules-the-code-keeps) gives the rule). The window builds
  one configuration and runs every stage from it; before the copy, one run's values (a recording's
  probe count, a cell's truth) leaked into the next.
- It runs the call inside `capture_run()`, which buffers every `core` record and Python warning from
  the moment the outermost entry began; a composition and the stages it calls share one buffer.
  `ArtifactWriter` writes that buffer as the record's `log.txt`.

**Every knob travels as an argument, never as a configuration edit.** `core.orchestrator` imports
its defaults by name (`from .config import TRAINING_NUM_RUNS, ...`), which binds each one in its
own namespace when the module is first imported. Assigning `core.config.TRAINING_NUM_RUNS` later
changes nothing the stage reads, and the run uses the default without a word. So the front ends pass
every setting to the stage, some by keyword and some by position (the tool's `train` handler loads
its prior by `orchestrator.build_prior(cfg, args.prior, False, ...)`). The window assigns two module
constants, and both
are read through the module at the moment of use: `config.QUIET_SEGMENT_BAR`, which silences the
per-segment progress bar, and `config.SIM_VRAM_CEILING_GIB`, the memory ceiling of
[Memory planning](#memory-planning-and-out-of-memory-recovery). Neither is a science setting.

**Refusals.** A bad input is refused before anything is spent, as a `core.refusals.Refusal` that
names its setting by a field key each front end maps to its own control or flag
([Rules the code keeps](rules-and-traps.md#rules-the-code-keeps) gives the rule and its known
gaps). A judgement that does not stop the run is a `PreflightWarning`.

**Messages** are `logging` records at info, warning or error, on children of the `core` logger, whose
level `core.runs` sets once. The handlers belong to the front ends: the window's
`streams._PumpLogHandler` for one run, the tool's `logging_console.console_handlers` for one handler
call, `runs._RunLogHandler` for the record's `log.txt`, and `core.logging_root`'s one root handler for
library records. A judgement or a count that must not stop the run is a Python warning (a
`PreflightWarning` among them, or the masked-probe notice), and the run log captures those too. The
only prints left under `core` are the command-line tool's own output (its banner, record and success
lines, and the `artifacts` family's listings) and the two asset build scripts under
`core/gui/assets`.

**The force scale on a tier-1 box.** A bounds file that declares temperature in place of the force
scale puts T in the force scale's column, and the force scale is derived from it
([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)).
Everything that simulates must hand the simulator the derived block and the simulator's index, which
names that column `f_scale`.

- `derived.for_simulation(cfg, params_nd, rescale)` is the one call that the simulating
  diagnostics (`identifiability`) and the probe checks use.
- Training, the observation builder, the posterior predictive check and the Fisher rotation make the
  same substitution inline, with `derived.to_sim_rescale` and the simulator's index,
  `cfg.sim_rescale_idx`. `gen_training_data`, which is handed index dictionaries rather than a
  configuration, calls `derived.sim_rescale_idx`, the function behind that property.
- The drive builder (`forcing.build_nondim_force_tensor`, which `build_nondim_sin_force_tensor`
  delegates to) and the probe loop (`chi_probes.gen_chi_raw`) both raise `RuntimeError`, through
  `forcing.require_simulator_index`, on an index that names T and no `f_scale`, before they build a
  drive or simulate anything.

**The probe observer and the per-batch probe tally.**

- `gen_training_data(probe_observer=...)` takes an optional callable that receives one
  `chi_probes.ProbeRecord` per committed chi row range, in batch order: the rows' own peak
  frequencies, each probe's log frequency over that peak (`u`), the log of the cycles it was locked
  in over (`logcyc`), each probe's verdict and the packer's mask, all detached copies on the CPU.
  The probe checks' `mask` mode is its user. Attached, it adds one peak estimate per range on the
  device, so on a card short of memory the rows match an unobserved run bit for bit only when no
  halving happens.
- The tally is `pipeline._BatchProbeLedger`, installed as `pipeline._ACTIVE_LEDGER` for the life of
  one chi-mode `gen_training_data` call. It is a module global for the reason the batch tag is one:
  its producer, `gen_chi_block`, sits several calls below the batch loop.
- `gen_chi_block` reports each row range's masked and simulated probe counts with `add`, which
  drops any pending report for an overlapping range, so a batch re-run in halves is counted once.
  The batch-level retry calls `discard` before it re-runs an abandoned attempt. The batch loop calls
  `commit` only after it has stored the batch's rows, which is also when the observer is handed the
  batch's records.
- A cache commit stores the per-batch counts in `state.pt` as `"chi_masked"`
  (`training_checkpoint.save`) only when the tally covers every committed batch
  (`pipeline._chi_counts`). A resume restores them when they describe exactly the committed batches;
  otherwise, after a resume of a cache committed without counts or with a list of another length,
  the tally starts at the resume point, and that cache stores no counts from then on.
- At the end of the call the tally logs the masked-probe run total, the `[chi] masked probes` line,
  and names its scope: every committed batch of the simulation cache, only the batches this process
  generated, or this process alone when there is no cache. The calibration logs one of its own,
  scoped to this process. The line scoped to every committed batch is the one the card smoke gate
  reads ([The card smoke gate](testing.md#the-card-smoke-gate)).

## The artifact store

What a record is, the eight kinds, names and ids, and where each run saves are in
[The artifact store](getting-started.md#the-artifact-store) on the getting-started page. This section
is how the store is built, in `core/artifacts/`.

- **One directory per record, found by its manifest.** A record lives in
  `<records root>/<KIND_DIRS[kind]>/<name>__<id>/`. The store indexes by reading manifests, never by
  parsing directory names, so a hand-renamed folder still resolves and a parent is named by its id.
- **The manifest** (`manifest.json`) has a fixed set of header keys (`HEADER_KEYS`) and a body whose
  keys are a closed set for each kind (`BODY_KEYS`, in `core.artifacts.manifest`). `validate` refuses
  a key that is missing or unknown, a schema other than the current one, a non-finite number, and a
  posterior whose amortized flag disagrees with its truncation region. Small tensors are recorded as
  float64 lists; large payloads stay binary beside the manifest, with their sha256 in `payloads`. A
  stage's settings start from `config_from_cfg` and it adds its resolved knobs; a posterior's and an
  observation's conditioning geometry, and the record clock its rows were simulated on, is
  `conditioning_block`.
- **Writing.** `ArtifactStore.create` refuses a taken name and returns an `ArtifactWriter`. The writer
  creates the directory on entry and hands out payload and figure paths (`payload`, `figure_path`);
  at the commit it hashes the payloads, writes `log.txt`, then the manifest, last and atomically.
  Any exception removes the directory. A directory with no manifest is
  therefore incomplete by definition, and it is the only record directory a sweep removes. Every
  sweep also clears the loose files inside the kind directories it covers (`remove_loose`); the
  all-kinds sweep alone also clears the legacy `crossval/` directory, which sits beside the kind
  directories at the records root (`legacy_dirs`, `remove_legacy`). Anything written in the last
  five minutes is refused as possibly live (`RECENT_WRITE_SECONDS`).
- **Saving is a rename.** `ArtifactStore.rename` rewrites the manifest's name, then renames the
  directory. A directory rename that Windows refuses is tolerated, because the manifest is what
  resolves.
- **A record is not removed while another names it.** `ArtifactStore.delete` refuses a record that
  another names among its parents, naming each such record (`dependents`), and `artifacts summary`'s
  lineage follows the same keys. The keys that can name a record of each kind are `_PARENT_KEYS`:
  a posterior is named as `posterior`, as `parent_posterior` (a narrowing round's parent) and, by an
  averaged set posterior, as `member_1` to `member_8`, its members in their order, so that no member is
  removed under the average that reads it; a calibration is named, by the pass rule of a set
  posterior, as `calibration_<design>` and `predictive_<design>`, the calibration and the predictive
  check it read at each design (`spontaneous-pair`, `bench`, `largest`, and a narrowed posterior's
  `round`; `core.SBI.set_pass_rule`'s `parent_key`), so that no check is removed under the rule that
  read it.
- **A folder an older build left is no kind.** A folder `fdt/` beside the kind directories, where an
  older PRISM kept its effective-temperature records, is neither a kind nor a legacy directory: no
  listing, load or sweep reads, names or removes it.
- **The simulation cache** has no writer. `gen_training_data` commits it through
  `training_checkpoint.save` at its cadence (every 50 batches by default), at the end of generation,
  and on the way out of a cancel or a crash, and `store.write_simulation_manifest` keeps its
  manifest. `header.pt` is written once: the identity,
  the (t_scale, T_obs) schedule, the initial conditions, the rotation and its eigenvalues, and a probe
  of the bijection. `state.pt` holds `batches_done` (the commit point), `complete`, the restore point
  and, when the tally covered every batch, `"chi_masked"`. The shards are written once. A commit
  writes and flushes the shards, copies `state.pt` to `state.prev.pt`, then replaces `state.pt`, all
  inside `runs.cancel_deferred()`, so a cancel cannot land between the shards and the state that
  points at them. A complete cache is kept: it lets the flow be retrained without simulating again.
  A shard that ends past `batches_done` was written by a save that stopped before its commit. Every
  load skips it (`training_checkpoint.load_rows`). Before its first commit, a training run moves
  every such shard, `x_` and `th_` alike, into a new numbered folder `uncommitted/<n>/` beside
  `shards/` (`training_checkpoint.set_aside_uncommitted`), which no load reads; nothing is deleted.
  The exception is a resume that read its count from `state.prev.pt` (`training_checkpoint.peek`
  reports which file it read): `state.pt` may commit those shards, so the run moves nothing and
  warns, if any lie past the count. `load_rows` refuses two shards whose ranges overlap, naming both
  and the folder to move the stray one into.
- **The cache's identity** (`core.artifacts.identity.SimulationIdentity`, `FORMAT` =
  `"training-rows/5"`) names its directory by a 12-character digest of these fields: the format; the
  model; the prior's fingerprint; the observation mode; the parameter keys and both boxes; the log-box
  parameters; the rotation switch; the rows per batch and the batch count; the time grid's settings;
  whether the box declares a drive; the summary flags and `feature_set_version`; in chi mode the
  layout, slots, channel width, drive, band and lock-in ceiling; the device type and number type; the
  truncation region, None when the run is amortized; `units_sha256`, the units declaration's
  fingerprint; and `record_clock`, the clock its rows are simulated on and the step that integrates it
  (`core.SBI.clock.RECORD_CLOCK`, `"frame-exact/2"`).
  - Bumping `statistics.FEATURE_SET_VERSION` re-keys every cache: a changed feature definition behind
    an unchanged label would otherwise resume onto rows that meant something else.
  - The record clock moved the format from `"training-rows/3"` to `"training-rows/4"`. Rows made on
    the older clock held each cell at a time scale near its own, with its drive's clock started before
    the first frame ([The record clock](#the-record-clock)), so the same settings now simulate other
    rows. The format and the clock move together, so a set made before differs in two fields: it is
    never one setting away, never resumed, and the window's list of saved sets says it was "Made by
    another version of PRISM" (`core.gui.fields.IDENTITY_ROWS`). It is kept as it is.
  - The corrected step moved the format from `"training-rows/4"` to `"training-rows/5"`, and the
    record clock's name from `"frame-exact/1"` to `"frame-exact/2"`: rows made before took the plain
    step at every step, where a row now takes the corrected step wherever its model admits it
    ([The solver, CUDA graphs and reproducibility](#the-solver-cuda-graphs-and-reproducibility)), so
    the same settings simulate other rows. The two move together, for the reason above, and a
    posterior trained on rows of `"frame-exact/1"` is refused at load, as one of any other clock is.
  - The prior's fit (`prior_fingerprint`) is part of the identity because a resume under another
    prior would splice rows drawn from two priors into one training set, silently changing the
    proposal the flow trains against.
  - Everything in it is known before the Fisher runs, because the digest names the directory the
    rotation is stored in.
  - The flow's network settings are not in it, nor the Fisher settings, the checkpoint cadence or the
    memory ceiling, so a complete cache can be refit at another capacity, and a resumed run reuses the
    stored rotation
    ([Training-cache flags](command-line.md#training-cache-flags)).
  - On a resume, `training_checkpoint.verify` re-checks the header field by field and names the field
    that differs, and the bijection probe catches a changed box.
- **A kept training** (`fit`) is a training saved partway; it has no writer, like the simulation set,
  and names its prior and simulation set (and, for a narrowing round, its observation and parent
  posterior) as parents, so none of them can be deleted under it; a running one cannot be deleted. Its
  removal (`ArtifactStore.delete`) takes its lock and holds it while the record goes, so that no
  resume can begin on it meanwhile.
  - It is saved after every pass while its rows are in a kept simulation set (`core.SBI.fit_state`):
    a header written once with its identity (the rows, the batches, the settings, a digest of the code
    that builds or trains the network as the process loaded it (the functions and classes
    `fit_state.FIT_CODE` names: an edit inside one, a comment included, makes every training kept
    before it unresumable), the constants that code reads, the libraries as the process loaded them
    (`fit_state.loaded_libraries`) and the network's shape), and
    two generations of its state, `state.pt` and `state.prev.pt`, rotated by renaming inside a
    deferred-cancel section, so a save torn at any step leaves a whole pass. An operating-system lock on
    `running.lock`, held while a process trains it and let go by the system when that process dies, says
    it is running.
  - It is resumed by its id (`build_posterior(resume_fit=...)`, `--resume-fit`), on its own record's
    settings. Before anything is read, the lock must be free and the identity unchanged: a difference in
    a setting the call gives is refused naming it, one in the code, a constant, a library or the
    simulation set is refused naming what changed. Once the rows are read back, the restore rebuilds the
    split from the generator state kept when the fit began and the network from the training rows, and
    compares the validation rows, the network's shape and its fitted standardisers with the kept ones;
    a kept training that fails is marked as one that cannot be resumed, and nothing else of it changes.
    The resumed fit saves into the same record, which is removed once its posterior is written.
  - A set training's kept fit (`core.SBI.set_fit_state`) is a record of the same kind and layout,
    saved through the same session after every pass whatever its settings, since its rows are drawn
    fresh every batch and no simulation set holds them; its one parent is its prior. Its identity
    names its design (`"sets/1"`), then the prior, the family, the statistic sets, the simulator, the
    record clock, the settings (the frames a training batch and a simulation call hold among them),
    the code `set_fit_state.SET_FIT_CODE` names, the libraries, the network's shape and the kernels
    (a digest of each kernel's source the set simulation call built, NVRTC's version and the card's
    driver's); its state
    holds the encoder, the flow, the optimiser, the best state, the histories and the counters, and
    the state of every generator the next pass draws from, so that a resume makes the next pass at
    once and reads nothing back. Today's lists of kept trainings skip it (`fit_state.kept_fits`, and
    through it `matching_kept_fits` and `kept_fit`), and `set_fit_state.kept_set_fits` lists it, which
    the Training step's list of kept trainings reads beside today's
    ([The set trainer](#the-set-trainer)).
- **Loading** refuses these mismatches: the manifest's checks run before the payload is read, and
  the payload's own checks after it.
  - `load_prior`: the model, the ND parameter set and its order, the ND box and the log-box mask; then
    the payload's mixture must be the one the manifest fingerprinted. The mode is not checked, so one
    prior serves every mode over its box.
  - `load_posterior`: first `run_guards._assert_chi_config_is_deliberate` (a chi configuration's band
    and drive must be `core/config.py`'s); then the model, the parameter set and its order, both
    boxes and the mode; in chi mode the layout, the slots, the channel width, the band, the lock-in
    ceiling and the drive (`chi_f0`); the conditioning width; the record clock (a record that names
    none, made before the clock was recorded, or names another is refused); then the trained network's
    own view of its mode and block width, its rotation against the prior pickled inside it, and the
    amortization gate. A set posterior is refused by its mode.
  - `set_records.load_set_posterior`, a set posterior's: under the posterior, before any file but the
    manifest is read, another mode, another model, another set of inferred parameters or another
    order of them, another box, another simulator version, record clock or step divisor, and a
    statistic set this version does not know, computes under another version or holds other numbers
    of; then each file against the digest the manifest holds. An averaged set posterior holds no file:
    each member is read by its id through the same loader, with every check it makes, and a member no
    longer in the store, whose file of states is not the digest the average recorded, whose
    conditioning no longer is the average's, or which is narrowed in another region than the
    average's, is refused under the posterior, naming the member; a narrowed average asks the consent
    to read a narrowed posterior first, as a narrowed posterior of one training does.
  - `load_observation`: the model, the parameter order, the mode, the width, and in chi mode the
    layout and slots; then the payload must hash to the manifest's digest and have the declared width.
  - Recorded but never compared on load:
    - a posterior's and an observation's `feature_set_version` and `summary_flags`; only a change of
      width is caught;
    - an observation's box (the configuration block);
    - an observation's chi drive, band and lock-in ceiling (a posterior's are compared), so a
      narrowing round can be drawn around an observation made at another drive;
    - an observation's record clock (a posterior's is compared, an observation's is not);
    - a posterior's and an observation's time grid (the configuration block) and units file hash
      (`inputs`); only the simulation cache's identity carries them.
  - Recorded in no record a load compares (only a `probes` diagnostic record carries them):
    - the cycle floor below which a probe is masked (`CHI_MIN_CYCLES`, read by
      `chi_probes.gen_chi_raw` when it runs);
    - the smallest probe count training draws (`CHI_K_MIN_TRAIN`, read by `gen_training_data`).

    Neither is part of `SimulationIdentity` or recorded in a posterior's manifest, so a change to
    either is not caught at load, and a retrain could reuse a cache simulated under the old value.
- **The two acceptances.** `Accept(truncated, other_observation)` holds the only escape hatches on
  the load path, and a loaded posterior carries the ones it was loaded under (`accepted`). Each use is
  recorded where the number it produced lives: an inference's `results.accepted` (with its own
  `other_observation`), a calibration's `results.accepted`, a narrowing round's child posterior's
  `training.accepted` (the ones its parent was loaded under), and the `results.accepted` of each
  diagnostic that loads a posterior.
- **The near-miss refusal is exactly one field.** Before the Fisher and before any simulation,
  `build_posterior` looks for committed caches whose identity differs from this run's in exactly one
  field (`training_checkpoint.near_miss_siblings`; `truncation` alone never counts). It refuses
  (field `new_run`) unless the caller consents with `new_run=True`. A cache one setting away is
  almost always the same experiment with something nudged by accident, and the digest would turn the
  nudge into a silent restart from zero; two or more fields usually is a different experiment, so the
  run proceeds with a warning naming the first field each other cache differs in
  (`describe_siblings`). The Training step asks the same question in advance, from `training_reading`'s
  `sibling_diffs`, which name each such set and everything it differs in (`fresh_run_near_misses` is the
  older reader of the same question). The flags are in
  [Training-cache flags](command-line.md#training-cache-flags).
- **Reports.** `core.artifacts.report` renders a record as text (`render_manifest`) and its lineage
  back through its parents (`render_lineage`), for both front ends. Both are pure functions of the
  manifests, deterministic, and written to files, never stored as a kind.
- **The default store.** Every stage that writes a record takes `store=` and starts with
  `resolve_store(store)`. The tool
  passes the store at every call inside `use_store`, which puts the previous default back on exit;
  nothing calls `set_default_store` in a run.

## The command-line tool

[The command-line tool](command-line.md) owns every subcommand, flag, output, refusal and exit code.
This section is how `core/tool/` is put together.

- **One module per family**, each with a `register` function that `core.tool.build_parser` calls:
  `prior`, `stages`, `sets`, `diagnostics`, `probes`, `smoke` and `browse` (for `artifacts`). `config_args`, `fields`, `help_defaults` and `logging_console` are
  shared.
- **Parsers are built torch-free.** Each handler imports its heavy modules inside its own body;
  `fields` imports nothing, and `help_defaults` only `core.refusals` and `fields`; `main` loads the
  user models only after the parse. So `--help` never imports torch.
- **Knobs are forwarded only when given** (`config_args.knobs`), so each default lives in the stage
  that owns it, read from `core/config.py` or the stage's signature. The exceptions are
  `validate --seed` and `sets train --seed`: the handler always passes a seed, drawing one with
  `random.randrange(2**31)` when none is given (a resumed set training's own instead), so the record
  names the seed it ran with. `sets train --budget-minutes` is refused by the handler, in the
  minutes typed, when it is not a finite number of minutes above 0, and handed to the trainer in
  seconds. `sets infer --frame-interval` is the inference's own keyword, checked there under its own
  key, so a refusal of it names that flag and not `--recording`.
  `smoke` passes its own small sizes.
- **`core.tool.main(argv)` returns an exit code** and never calls `sys.exit`, because the suite runs
  it in process. It parses (argparse's own exit becomes 0 or 2), chooses the store root, installs the
  root-logger sink, judges `--note` once, and runs the handler inside `use_store(ArtifactStore(root))`
  and the console handlers. The ladder that follows: Ctrl-C gives 130, with the family's
  `interrupt_note` or the resume advice; a `UsageError` gives 2, caught before `Refusal`, which it
  subclasses; a `Refusal` gives 1, with `fields.fix_sentence(field)` appended; a bare `ValueError` or
  `FileNotFoundError` gives 1, with its class and innermost frame; anything else prints its traceback
  and gives 1. `core.__main__` exits with the code. The printed shapes are in
  [Exit codes](command-line.md#exit-codes).
- **`core/tool/fields.py`** is the only place a refusal key is paired with a flag (`FLAG`);
  `tests/test_refusals.py` pins every value against the parser's real option strings, and the key
  set against the refusal registry, both ways.
- **The console handlers** (`logging_console.console_handlers`) live for one handler call:
  information to stdout as the bare message, warnings and errors to stderr with the level as a prefix.
  Each resolves its stream when it emits, because the suite swaps the streams per test. Library
  records reach stderr through `main`'s root-logger sink. The tool's own output (its banner, record
  and success lines, and the `artifacts` family's listings) is printed, never logged
  ([Conventions](command-line.md#conventions)).
- **`help_defaults`** is the one table of the default clauses: every value flag of every subcommand
  has an entry, and a flag added without one fails the help-walking test, which names the subcommand
  and the flag. `tests/test_docs.py` checks that the command-line page states each default as the
  help does.
- **`smoke` has its own store root**, keyed on `args.temp_store_root`, a property only `smoke`'s
  parser sets. Without `--store-root` it makes a fresh temporary root per run
  (`tempfile.mkdtemp`), and a failed run's root that is still empty is removed with `rmdir`, which
  cannot remove anything that was written. The key is `smoke`'s own property rather than the
  flag's presence or the subcommand's name, so that no other command's root is ever made or removed
  by it.

## The window

The screens and their controls are on [The window](window.md). This section is how `core/gui/` runs a
stage without freezing, shows its output and stops it.

- **Parts and panels.** `MainWindow` is the rail down the window's left edge beside the page of the
  part in sight (`screens/shell.py`); every part but Home is built the first time it is opened. The
  six steps of parameter inference share one `SbiSession`, owned by `InferenceScreen`, which works out
  each step's state and greys each step's own buttons through `refresh_gates`. Every page that runs
  something is a run host (`RunHost`, in `panels/run_host.py`, listed first among its bases); each of
  the six steps is a `StepPage`. A host has a
  results column that holds the page's figures and, while a run of
  the page shows, the run's page in their place (`core.gui.run.view.RunView`), and `dispatch()`, which
  hands the call to the process's one run controller (`core.gui.run.controller.controller()`). The
  controller starts nothing while a run is live, so one run is live in the whole window
  ([One run at a time](window.md#one-run-at-a-time)); the `_REDIRECT` lock in `streams` is the
  backstop.
- **The six steps** are one `StepPage` each, over the shared `InferenceScreen`. A page
  never reads the disk or the card in its constructor and never while a run is live: it marks itself
  stale and reads as it is shown, so that what the foot says is always the reading it names. A step
  holds a record only after a run has returned it (`take_prior`, `take_posterior` and
  `take_observation` are the one way in; `new_draft`, step 1's Apply, runs nothing), so a build or a
  training that ends any way but well leaves what was held. A choice on a
  form that differs from what the step holds is said "Changed, not applied" and tells the rail
  (`pending`). A refusal the engine gives at a press is shown on its row and blocks the start until the
  facts are next read, since what cures it may be on another page.
- **The set path.** Each step reaches the engine of sets of recordings where its press runs, never
  at its module's top, so that only a press reaches the drives of an experiment
  (`tests/test_recordings.py::test_only_the_recordings_path_reaches_the_drives_of_an_experiment`
  names the window's seven files that do, and where): the Prior step's build and
  load call `set_prior.build_set_prior` and `set_records.load_training_prior`; the Training step
  dispatches `set_average.train_averaged_sets`, or `set_average.average_sets` for **Average these**;
  the Checks step `set_pass_rule.pass_rule_sets`, `set_checks.step_check_sets`,
  `set_checks.input_use_sets`, `set_training.time_sets` and, for the card test,
  `check_scratch.set_card_check`, which runs the command line's `sets smoke` in a scratch store; the
  Inference step `set_inference.infer_sets`, `set_inference.infer_cell_sets` and, for the check of
  its observation, `set_predictive.predictive_check_sets`; the Narrowing round step
  `set_rounds.round_sets`. A Resume dispatches the same call with `resume_fit`, and a Continue with
  `continue_after`, each with the settings the kept record holds. Step 1 imports `set_models`, which
  imports no torch, and `statistic_sets`, and Home's launch (`remembered.py`) `set_models` alone.
- **Checks.** Step 4 reads what a set posterior's checks need once, at the page's reading, and
  works every block and row from it (`check_lineage`): a design's result page is made then, from the
  newest records at full size that count, and never while a run is live. Every check runs on the
  session's configuration, which is never written. The card test runs in a scratch store
  (`check_scratch`) and keeps a result in the run's history, never a record.
- **Plans, Home's continuing and the offers.** A plan fills the forms of every step only when asked:
  the plan row's fill, or Home's "Continue with these" when a plan was in use last time; no plan is
  applied at launch and only the name and time of the plan last used with each model are remembered.
  "Continue with these" applies step 1, then loads the prior, the posterior and the observation
  through a `LoadChain`, which starts each link once the run of the one before has returned its
  record and stops with a reason when one cannot go on. The offers are worked out from the run
  histories and the kept trainings by `continuing.py` and read, never while a run is live, by
  `resume.read_offers`. A Resume or a Continue of a kept training or a kept narrowing round asks for
  its model held in step 1, loads what its own record names, and runs with the settings that record
  holds, never with the forms'.
- **The memory limit and the keep-awake wish** are Settings' own, kept under this computer's name in
  `core/gui/memory_limit.py`. The limit is the one window setting that reaches a stage through
  `core.config` instead of an argument, because the planner reads it live; the wish is acted on by
  the run controller, at once on a live run.
- **The run controller** (`core/gui/run/controller.py`) runs a call on a worker, locks the controls of
  every panel in `RunHost._instances` at the start and frees them at the end, feeds the run's model
  (`run/model.py`, which reads the run's state, stage, health and messages from its lines and
  progress rows, with no window and no thread) and draws the run's page from it. For every run that
  keeps files it writes two, named by the run's id, in the folder `runs` beside the settings file:
  the dated text file of every line the run writes (`run/textfile.py`) and the history file
  (`run/history.py`), which Home and the rail's foot read, in a later launch too. A run that only
  loads a record keeps no file and has no page of its own.
  - While a run is live the computer is kept awake and Windows is given the reason not to end the
    session (`core/gui/this_computer.py`); the window's taskbar button flashes when the run comes to
    need someone, and at an end that waits to be seen.
  - The stop button asks first what the stop keeps, unless the stop loses nothing (`run/questions.py`;
    a training's button reads "Stop training…"). A stop asked for is taken at the run's next point
    where a stop is taken, and can be withdrawn until then; a training saving its posterior is not
    stopped. Once a training's stop has landed, its page asks "Keep this training so you can resume it
    later?".
  - The window never closes under a live run (`MainWindow.closeEvent`): the close asks, and "Stop the
    run and close" stops the run, then closes the window and every figure window once the run has
    stopped; a run that fails instead leaves the window open.
  - A failure is a state of the run's page, never a box (`run/retry.py`). After the card ran out of
    memory, an averaged training the Training step starts on sets of recordings is tried again, three
    times in a row at most, after pauses of one, three and ten minutes, each try training nothing again
    that it finished: the training it kept is resumed, or the trainings left are continued after the
    last one finished, or, when it kept neither, its own call is made once more. A narrowing round,
    and a round of an average, is never tried again, and its failure is said at once. The page of a
    narrowing round that failed or was stopped, like an averaged training's, offers "Resume the
    training" for the training it kept, or "Continue" after its last finished training.
  - When Windows asks to end the session, a close asks nothing and, with a run live, Windows is told
    that PRISM blocks the end. "Shut down anyway" stops the run as a person's stop would, its history
    saying that Windows shut down, and the window waits for the run's end
    (`MainWindow.session_asked`, `session_ending`).
- **Worker threads.** `Worker` is a `QRunnable` on the global thread pool.
  - The run controller keeps the run's worker, with auto-delete off, until the run has ended and its
    signals have been heard; otherwise Qt deletes the signal sender as soon as `run()` returns and
    drops the result still queued. At the run's end it lets go of the run's call and its arguments,
    which would otherwise pin the configuration, the prior and the posterior for the life of the
    process, unless the page offers to continue or resume that run.
  - A figure is rendered to PNG on the worker (`base_panel._png_fig_sink`), and pickled for the
    pop-out window; the GUI thread shows the image and never paints a figure built on the worker,
    which deadlocks on matplotlib's global lock.
  - `core.gui.__main__.main` switches matplotlib to its Agg backend before it imports the window, and
    so before any module that draws, so a stray `plt.show()` in a stage is a no-op on a worker thread.
- **Stream routing.** `streams.redirect_streams` swaps `sys.stdout` and `sys.stderr` for two
  `_SignalStream`s, puts `_PumpLogHandler` on the `core` logger, and routes Python warnings to the
  run's lines; each finished line also goes, as it is written, to the run's text file. Each stream
  feeds a `vt.StreamRouter`, which classifies each atomic chunk tqdm writes rather than scanning for
  line ends: a paint sits at row n exactly when the next chunk is an up-move of n. A daemon `_Pump`
  publishes to Qt at 15 Hz; that pump is load-bearing, because tqdm redraws without any time gate on
  every `set_description` and `reset`. `_SignalStream` must never gain a `fileno()` or an `encoding`
  attribute: tqdm probes for both, and finding them changes the frames `vt` parses.
- **What the run's page reads.** A run is measured by the live row with the largest total above 1,
  the solver's own row left out (`run.model.driving_row`). When nothing reports a percentage, as
  during sbi's training, whose only output is a printed epoch counter, the model finds the fit
  through that counter (`run.model.fit_counter`) and through the training stage's record of each
  epoch (`run/readings.py` reads every engine line it knows by its whole shape).
  - The solver's sign of life is `core.progress.SOLVER`, the step count the solver publishes, read on
    the controller's one-second tick, and never the solver bar's text: a solver call shorter than the
    bar's refresh interval never paints a rate, which is what CUDA graphs made happen.
  - The solver bar is found by its description (`config.SOLVER_BAR_DESC`) only to keep it from
    measuring the run. It stays enabled, unlike the segment bar `config.QUIET_SEGMENT_BAR` silences,
    because the cooperative stop and the run's silence warning both depend on its writes.
- **Stopping** is cooperative, through a `streams.CancelToken`.
  - Its checkpoints are `_SignalStream.write`, `_SignalStream.record` and `_PumpLogHandler.emit`:
    every print, tqdm redraw, library record and `core` record of the run passes through one of them,
    sbi's per-epoch print and the training stage's record of each epoch included.
  - The raise is `WorkerCancelled`, which derives from `BaseException`, so it passes every
    `except Exception` in the pipeline and in sbi; `Worker.run` catches it by name.
  - Latency is about a second almost everywhere, and longer only where a run writes nothing for a
    while: up to one training epoch while the flow trains, the calibration's C2ST block, and in the
    repeated calibration each repeat's ranks (sbi's `run_sbc`) and its check (the reference sample,
    then sbi's `check_sbc` with its C2ST), each run to its end once begun, with a line before each: a
    stop waits for the one in progress.
    `pipeline._cancellable_wait` sleeps in one-second slices and logs every five, so a waiting retry
    is cancellable too.
  - A stop asked for can be withdrawn until it is taken (`CancelToken.withdraw`): the token reads the
    request again under its lock before it raises, so a withdraw and a raise are one decision.
  - tqdm's `refresh()` releases its write lock by hand, so a stop raised inside a redraw leaks the
    lock and the next bar would deadlock; `redirect_streams` calls `reset_tqdm_lock` when the token
    fired. tqdm's monitor thread is off (`core.gui.streams` sets its `monitor_interval` to 0 when
    imported): one that woke before the reset would wait on the abandoned lock for good, and tqdm's
    exit handler joins it, so the process would never end.
  - The token raises only on its owner thread: the window's own thread also writes to the stream,
    the redirect being process-wide, and consuming the token there would lose the stop.
  - A stop is deferred, never discarded, inside a `runs.cancel_deferred()` section and while the
    thread is handling an exception (`runs.cancel_is_deferred`), so it can neither split a checkpoint
    commit nor replace a crash that is still unwinding.
  - A hard stop, running each job in its own process so it can be killed at once, was considered and
    declined in favour of the cooperative one.
- **Settings persistence.** `core/gui/settings.py` is the one `QSettings` store and its typed helpers,
  which survive the store's string round-trip; `use_ini_file` points it at a test's file. The restore
  order for a picker lives in one place, `ArtifactPicker.repoint`: point at the folder, rescan, then
  re-apply the saved key, because a rescan wipes a selection restored first. What is remembered, and
  why, is in [What the window remembers](window.md#what-the-window-remembers). The six steps and
  This computer write what they remember through `core/gui/remembered.py`, each when it is applied,
  started or changed and never at closing, so that a crash loses nothing that was applied; the
  appearance is written as soon as it is chosen; what the window writes as it closes is its geometry
  and the Records screen's selections.
- **`core/gui/fields.py`** is the window's half of the refusal-naming rule: which control answers each
  refusal field. On a step the refusal is told in the one shared question and stands on the page
  after it, on the row it names (`fix_sentence(key, here)` gives the sentence for the page the
  control is on); Records and the model builder still show the yellow "Check your inputs" box.
- **Icons ship as PNGs.** The Qt here has no SVG image plugin, so an icon loaded from an SVG file is
  silently empty; `assets/app/build_app_icon.py` renders the SVG source to the PNGs `app_icon` loads,
  and the small glyphs are a bundled icon font.
- **No third-party widget library.** The Fluent look is the app's own (`design`, `theming`):
  qfluentwidgets was rejected because it is GPLv3.

## The solver, CUDA graphs and reproducibility

- **The solver.** `core.Solvers.sdeint` integrates the stochastic differential equations with
  diagonal noise by one of two rules:
  - **the plain step**, Itô Euler–Maruyama: x′ = x + f(x, Fᵢ) dt + g(x) dW;
  - **the corrected step**, stochastic Heun: the plain step as a prediction x*, then
    x′ = x + (f(x, Fᵢ) + f(x*, Fᵢ₊₁)) dt / 2 + (g(x) + g(x*)) dW / 2, on the same increment. Its
    prediction is the plain step bit for bit (on the CPU), it draws the same one normal per variable
    per step, and it reads the drive at the step's start and at its end. It corrects the drift to second
    order. For the linear test equation its stable region contains the plain step's; the drifts are
    nonlinear, so that is a reason to expect it stable wherever the plain step is, not a proof. A test
    checks its noise, averaged at the step's two ends, against the formula on one fixed increment
    (`tests/test_user_sbi.py::test_the_corrected_steps_noise_is_the_mean_of_its_two_ends_on_one_increment`).
- **Which rule.** `Simulator.simulate` handed a plan, as every simulated row is, takes the corrected
  step for a model that declares `admits_corrected_step` and the plain step for any other; handed none,
  as the prior's stability screens call it, it takes the plain step for every model, so the screen and
  the prior stay as they were. A model admits the corrected step when no variable's noise depends on
  that variable itself: then the Itô–Stratonovich correction, half of g ∂g/∂x in each component, is
  zero, and averaging the noise over the step integrates the same equation as the plain step. The
  Nadrowski model (its channel's noise depends on the bundle and the motor only) and the Hopf model
  (constant noise) declare it; a test checks Nadrowski's declaration against its noise by autograd at
  random states, and Hopf's by its noise taking no state. BP declares nothing, and keeps the plain
  step. A user model admits it unless some variable's D names that variable itself, directly or
  through the named intermediates it reads, each written out in its place
  (`CompiledUserModel.self_dependent_noise`, read off the typed expressions when the model is parsed);
  one that does keeps the plain step. The typed 3D hair-bundle model's channel noise reads the
  channels' open probability, an intermediate that depends on the bundle and the motor and never on
  the channels' own variable, so it admits the corrected step.
- **Which form.** `Simulator` takes the TorchScript form of its rule (`euler_compiled` with the model's
  `compiled_step`, `heun_compiled` with its `compiled_corrected_step`) when the device is CUDA and the
  model exposes it (Nadrowski, Hopf, and a user model whose steps could be generated; never BP), and
  the Python loop (`euler`, `heun`) otherwise.
- **The caller hands the step; the solver never derives one from times.** `Simulator.simulate` takes
  a plan, `[(a, b, dt), ...]`: segment k takes b − a steps of dt from the state at index a, the
  segments contiguous over the grid, each at its own constant step (the record clock's plan is the
  transient at `dt_nd_min`, then the recorded segments at the recorded step;
  [The record clock](#the-record-clock)). Every solver method takes the step as an argument,
  and `step_tensors` makes it and its square root `(B, 1)` tensors of the state's dtype, one value per
  row, each computed in double and rounded once, so a step given as a float and the same step given as
  a tensor give the same numbers. Only `Simulator.simulate` handed no plan, as the prior's stability
  screens call it, still reads a step from the grid: once, from its first interval, and uses it in
  every segment (`legacy_plan`).
- **CUDA graphs.** `euler_compiled` and `heun_compiled` capture `SOLVER_GRAPH_CHUNK` (50) steps into a
  CUDA graph and replay it; the last steps that do not fill a chunk run the TorchScript step without a
  graph, and so does the whole of a call shorter than one chunk. The corrected step's capture holds one
  drive point more than its steps, step j reading points j and j + 1, and each replay is filled with
  one point more than it integrates
  (`tests/test_user_sbi.py::test_the_corrected_steps_cuda_graph_matches_its_eager_loop_bitwise`,
  gpu-marked). `config.SOLVER_CUDA_GRAPHS` turns the
  graphs off, and is read at each call. The reason: TorchScript removes Python overhead but not
  kernel-launch overhead, and launch overhead was 88 % of solver time. Per step, at a batch of 2,048,
  54.87 µs became 6.65 µs (8.25×); end to end, a simulator call at a batch of 2,048 and 100,000
  steps went from 5,520 ms to 698 ms, a 7.9× gain. The physics checks on the graphed path are in
  [The solver's physics check](science.md#the-solvers-physics-check).
- **Rank a speed-up against a production run, not a smoke run.** Of a production retrain's
  simulation:
  - training generation is about 97 %;
  - the calibration about 3 %;
  - the Fisher rotation 1 to 2 %;
  - `gen_stats`' 41 features about 0.3 %, about 7.5 minutes over the whole run.

  So the Fisher's call structure and the duplicate FFTs in `core.SBI.statistics` are together worth
  about 20 minutes of roughly 38 hours. On a four-batch smoke run the Fisher dominates instead, which
  is why it looks like the target.
- **The graph path's invariants.**
  - The parameters, and the time step and its square root, are static buffers copied in on every
    call, never captured by reference, which is what lets one capture serve every batch; a captured
    reference would replay one model's physics, or one batch's step, for the next batch, silently.
  - The cache is a module-level dictionary, `_GRAPH_CACHE`, keyed on the compiled step function, the
    batch shape, the drive channels, the chunk, the number type and the device (`_graph_key`), and
    bounded at `SOLVER_GRAPH_CACHE_MAX` (8) because graph memory lives in private pools `empty_cache`
    cannot reclaim. The time step is not in the key, so batches at different time scales, whose
    recorded steps differ, share one capture per batch width
    (`test_two_batches_at_different_steps_share_one_capture`, gpu-marked). The cache is not held on
    `Solver`, which is built once per segment and must stay patchable
    (`test_the_graph_cache_is_not_hung_off_the_solver_class`).
  - The graphed path advances the progress bar and the step counter together, by the chunk, through
    `sdeint._advance`; never call `bar.update` alone. The ungraphed loops count through
    `sdeint._step_iter`.
  - The state is carried forward inside the graph: its state buffer is both the capture's input and
    its output, so consecutive chunks need no copy between replays.
- **A capture failure falls back to the ungraphed TorchScript loop**, with a warning, for the rest
  of the process (`_acquire_graph`): a solver that refuses to run is worse than a slow one. On an
  out-of-memory path `drop_graph_cache` releases the captured graphs, because the halving retry is
  about to capture another at the smaller width.
- **`Solver()` is built on every call, on purpose.** `Simulator.__sols` constructs it once per
  segment, so resolving `sdeint.Solver` at call time is the seam a test uses to swap the solver out
  (`test_solver_failure_raises_instead_of_killing_the_process`). A solver failure is raised as a
  `SimulationError` chained to its cause.
- **The segment seam.** Segment k starts from the state at the previous segment's last index and is
  handed the drive from that index through its last, one point more than its steps; it integrates its
  own steps and writes only its new states. So index g holds the state after g steps in every segment,
  the plain step from g reads drive index g, the corrected step from g reads drive indices g and g + 1
  (the drive at a seam ends one segment's last step and starts the next one's first), and a run cut
  into segments equals one long run, bit for bit on the CPU with the same draws in the same order
  (`tests/test_user_sbi.py::test_a_segmented_run_equals_one_long_run_bitwise`,
  `::test_the_corrected_step_reads_the_drive_at_both_ends_across_seams`). A corrected run handed a
  drive with fewer points than its grid raises an error (`ValueError`) before it integrates: a
  programming error, which no setting reaches. Before the record
  clock every seam repeated a sample, and every segment after the first took a step read off its own
  float32 slice of the grid, up to 0.4 % away from the first segment's.
- **Seeding.** `core.rng.seeded(seed, device)` seeds torch and numpy for a block and restores both
  afterwards; `smoke`, every diagnostic that draws (SBC, the Laplace and Jacobian checks, the probe
  checks) and a seeded calibration run inside it. A run is seeded once and its
  streams run on: seeding each stage would start draws that must be independent from the same state.
  A seeded calibration derives its own seed (`calibration_seed`), so it never replays the strata of a
  training run seeded with the same number.
- **Runs are not bitwise-reproducible on CUDA or across devices.** A kernel's reduction order is not
  fixed; the graphed path draws its noise in a different order from the ungraphed loop; and on a card
  the planner and the halving ladders split a batch by the memory free at that moment, which redraws
  its noise in other blocks. And the first simulation of a step at a shape of state captures the
  solver's CUDA graph, whose three warm-up passes draw from the card's generator before the capture
  (`core.Solvers.sdeint._acquire_graph`), so under one seed a run that captures and one that replays
  a graph already captured draw different noise: 43.2 nm apart at the largest, over 10 s of the typed
  model's spontaneous recording. A seed buys a repeatable experiment on one device, on a card only
  from one state of the graph cache, and a bitwise repeat on the CPU only
  ([Randomness and reproducibility](rules-and-traps.md#randomness-and-reproducibility)).
- **TorchScript is not bitwise-reproducible on its first runs.** Its profiling executor runs the first
  calls of a scripted step unoptimised, then fuses them, and the fused kernel differs by about one
  unit in the last place: three ungraphed runs of one deterministic model gave a first run that
  differed from the second, and a second equal to the third. What that asks of a bitwise comparison
  is in [Randomness and reproducibility](rules-and-traps.md#randomness-and-reproducibility). The
  TorchScript path runs only on CUDA, so the CPU suite's reproducibility checks are untouched.

## The record clock

`core.SBI.clock` puts a simulated cell on a recording's frames; what it means for the science, and
what the recorded step costs in accuracy, is in
[Nondimensionalisation](science.md#nondimensionalisation). Every simulation that makes a recording
runs on one: training's rows, a simulated observation and its central trajectories, the posterior
predictive check's bins, the Fisher rotation, the identifiability checks, the probe checks and an
experiment's recordings ([An experiment's recordings](#an-experiments-recordings)).

- **A `FrameClock`** holds the stride s, the recorded step h (one value, or one per row), the
  transient (`steady_idx` steps of `dt_nd_min`), the frame count, the frame interval and the longest
  recorded segment (`CHUNK_LEN`, handed in by the caller). From them it gives `n_fine` (the
  transient plus s steps per frame), `segments()` (the transient as one segment, however long, then
  the recorded part in segments of at most `CHUNK_LEN` steps, the solver's plan), `frames(x)`
  (`x[..., ::s][..., :N]`, since `gen_obs` already drops the transient), `nd_grid()` (the model time
  of every fine step, for a clock with one step) and `drive_times()`.
- **The constructors.** `frame_clock(dt_exp, t_scale, n_points, dt_nd_min, steady_idx, chunk_len, *,
  stride=None)` builds one batch's clock, at a given stride when asked. `rows_clock(dt_exp, t_scales,
  n_points, dt_nd_min, steady_idx, chunk_len)` gives several rows one stride, from the smallest of
  their time scales, and each row its own step. A predictive-check bin runs its draws on one. The
  Fisher rotation's and the identifiability checks' central differences take its stride for a point
  and all its arms, each arm then on `frame_clock(..., stride=)`, so every arm takes the same number
  of steps and its seed gives it the same draws. A per-row step travels with its rows through
  `gen_obs`' split and its out-of-memory halving.
- **The drive's times** (`drive_times()`) are (j − n_tr) · `dt_nd_min` · t_scale through the
  transient and (j − n_tr) · `dt_exp` / s after it: zero at the first kept frame, negative before.
  The force builder (`core.forcing.build_nondim_force_tensor` and its sine wrapper) takes them as
  `t_dim=` and adds each row's `t_offset` when the index it is handed names one, as a box's does
  when the bounds file declares it. For a drive at an entry point, `core.drives.carrier` hands them
  to the builder for a tone, at an index that names no `t_offset`, and evaluates a step and an
  exponential on them itself, so that drive reads no `t_offset`, and `core.drives.entry_drive`
  refuses a box that declares one. The builder's older path from model
  time, `t_dim` left out, is taken by no caller under `core/` now, only by tests.
- **`gen_obs` requires a clock (`clock=`) or a step (`dt=`)** and refuses a call with neither, or
  with both. With a clock, the grid's length, `steady_idx` and the segment count must be the clock's,
  so a call site handing a stale geometry fails there instead of running on a plausible step.
  `tests/test_record_clock.py::test_every_simulation_in_core_hands_gen_obs_a_clock_or_a_step` scans
  every call under `core/`.
- **One arithmetic for the filter and the loop.** The schedule's filter computes every candidate's
  `n_fine` with `training_n_fine`, in float64 from the schedule's float32 values, exactly as the batch
  loop's `frame_clock` does; the probe checks' geometry (`core.diagnostics.probe_math`) reads the same
  clock; and the bench's out-of-distribution warning names the shortest time scale the filter admits
  for a recording's length (`shortest_trained_t_scale`).
- **`RECORD_CLOCK`** (`"frame-exact/2"`) names this clock and the step that integrates it, and is
  recorded in the simulation set's identity and in a posterior's and an observation's conditioning
  block ([The artifact store](#the-artifact-store)). A change to what a row holds under this clock
  takes a new name, and the format with it: `"frame-exact/1"` was this clock with the plain step at
  every step.

## An experiment's recordings

`core.SBI.recordings.simulate_recordings` simulates what an experiment records of a model of one's
own ([The experiment file](recordings.md#the-experiment-file)), on the engine the call names, and
writes nothing. Nothing in the window or the command line calls it yet; `tests/test_recordings.py`
does.

- **One call, one design.** `simulate_recordings(spec, experiment, nd, nd_idx, rescale,
  rescale_idx, *, recordings=None, inits=None, rng=None, noise_seed=0, tokens, t_scale_hi,
  device="cpu", dtype=torch.float32, engine="auto", fallback=True, seed=None)` simulates one
  observation of the experiment's design, or of the `recordings` handed in its place, for each row
  of a box's parameters: `nd` the model's own, in its order, and `rescale` the box's dimensional
  ones, by the box's own index and in the cell's units. It returns a `SimulatedRecording` for each
  recording, in the design's order, on `device` and in `dtype`. A `spec` that is not a model of
  one's own is a `ValueError`.
- **The engine** is one of `recordings.ENGINES`. `"auto"`, the default, is the fused simulator's
  kernel on the card when `device` is a CUDA device and its copy on the processor for any other
  device ([The fused simulator](#the-fused-simulator)); `"card"` and `"processor"` name one of the
  two; and `"today"` is today's simulator, through `pipeline.gen_obs` on the record clock, which
  runs only when it is asked for by name: no failure falls back to it. The
  kernels simulate in single precision alone, and their recordings are moved to the device asked
  for. An engine none of the four, a `dtype` other than `torch.float32` on a kernel, and a `seed` on
  today's simulator, which draws from torch's global generators and has no key a seed could make,
  are each a `ValueError`, a caller's mistake. Each recording names the simulator that made it
  (`SimulatedRecording.simulator`): `fused.SIMULATOR_VERSION`, `"fused/1"`, on either kernel, and
  `"today"` on today's.
- **Each recording on a record clock of its own** ([The record clock](#the-record-clock)) at its own
  length. Its frames are its length over the frame interval, rounded, since a length that is a whole
  number of frames often divides to just under it (0.043 s over 1 ms). The fine step and the
  settling are worked out as `SimConfig.dt_nd_min` and `SimConfig.steady_idx` work out theirs, from
  the experiment's frame interval in the cell's time unit and the box's longest time scale
  (`t_scale_hi`). One row runs on `clock.frame_clock`, so that one spontaneous recording of one row
  on today's simulator is the trace `orchestrator.generate_observations` simulates of the same cell
  at the same count of frames, bit for bit
  (`tests/test_recordings.py::test_one_spontaneous_recording_is_today_s_observation`): on the CPU,
  and on the card when both start in the same state of the solver's graph cache
  ([The solver, CUDA graphs and reproducibility](#the-solver-cuda-graphs-and-reproducibility)).
  `generate_observations` counts its frames by truncation where this path rounds, and divides the
  length by the frame interval after putting both in the cell's time unit and over the cell's time
  scale, so whether a length falls just under a whole number of frames there depends on the cell;
  where it does, its observation holds one frame fewer. More rows run on `clock.rows_clock`, each at
  its own time scale, as the predictive check runs them. Today's simulator simulates the recordings
  one at a time, in the design's order. On a kernel the recordings that share a count of frames share
  a clock and are simulated in one launch, each row's recordings together, in the design's order, and
  recordings of another length are launched apart, in the order the design first names their length.
- **Two drives, one for the simulator and one for the record.** On today's simulator the simulator is
  handed the non-dimensional drive: `forcing.zero_force`, as wide as the model reads one, for a
  spontaneous recording, and for a driven one its condition's components put into the cell's units
  (`drives.component_in_cell_units`) and built at the entry points by `drives.entry_drive` at the
  clock's drive times, through the settling. For a tone at the same settings, on a box that declares
  neither `t_offset` nor `f_offset`, it is the drive the forced mode builds (bit for bit on the
  master box, `tests/test_recordings.py::test_a_driven_recording_takes_today_s_forced_drive`); a box
  that declares either is refused for a driven recording. On a kernel the same components, in the
  cell's units, are packed for it (`fused.pack_drive`), each entry point's scale read as
  `drives.entry_drive` reads it, and evaluated inside it at every fine step, a tone's phase formed
  exactly; a spontaneous recording evaluates no drive. A `SimulatedRecording` holds the drive at its
  frames, in each entry point's own unit, newtons for a force, and 0 for a spontaneous recording: on
  today's simulator its condition as the file gives it, evaluated by `drives.carrier` in physical
  units at the frames' times, in seconds from the first frame; on a kernel the drive the kernel read
  at each frame, each entry point's sum over its scale, times that scale and put back into the entry
  point's unit, in double and rounded once. Neither engine reads a box's `t_offset` or `f_offset`,
  which the forced mode applies to its drive
  ([Experiments and their recordings](rules-and-traps.md#experiments-and-their-recordings)).
- **The channels.** On today's simulator every variable is kept (`var_idx=None`, which the memory
  planner counts as one row per variable), and each channel's expression is evaluated on the frames
  (`user_model.compile_channel`), times its scale, plus its offset, by `helpers.rescale`, then its
  noise is added. Each of the three makes a new tensor, since a channel of one variable is a view of
  the kept states and one of a parameter a view of the parameters. On a kernel each channel is
  computed inside it at every frame, times its row's scale plus its row's offset, taken from the box
  as today's arithmetic takes them (`recordings.channel_columns`), then its noise is added. A
  recording's channels are `(rows, channels, frames)`, each in its unit, its scale's, which the box
  holds in the cell's units; its drive is `(rows, entry points, frames)`.
- **The order of random draws.** On today's simulator, recording by recording, in the design's
  order: its starts, unless `inits` gives every recording's (`user_prior.drawn_inits`, from the
  numpy generator `rng`, numpy's global one when none is given, as training draws its starts); then
  its simulation, from torch's global generator; then its noise, channel by channel, from one
  `torch.Generator` for the whole call, seeded with `noise_seed`, which each recording's and each
  channel's noise draws on from where the last left it. On a kernel, once the kernel is built and
  test-launched, which draws nothing: every recording's starts, in the same order from the same
  generator; then the call's key, made from `seed` (`fused.key_from_seed`), a fixed set, or without
  one drawn from torch's processor generator (`fused.draw_key`). Each recording's dynamics draw from
  that key at counters of their own, and its measurement noise from a key of its own made from
  `noise_seed`, so that the noise never moves the dynamics; and every launch of a call draws at
  global indices none of the call's earlier launches took, so that no two recordings of a call draw
  the same normals ([The fused simulator](#the-fused-simulator)). On either engine a noise of 0 draws
  nothing, and a noise above 0 leaves the simulations' draws as they would be without it.
  `noise_seed` is 0 unless given, so every call left on it draws the same measurement noise at the
  same places; and on a kernel two calls with one `seed` from the same starts give the same
  recordings, bit for bit (`tests/test_recordings.py::test_a_seed_fixes_the_recordings`), so a
  `seed` fixes a set only with its starts fixed too (`inits`, or a seeded `rng`) and its
  `noise_seed`. A call takes no `row0`: every call's launches take their global indices from 0, so
  two calls under one `seed` draw the same normals at the same places, and a seeded set is one call,
  or parts under seeds of their own. A call returns the recordings alone, with no final states
  (`fused.simulate`'s `Result.final` holds a kernel's).
- **What is refused, before anything is simulated**, in this order, on every engine: a condition
  with a component on an entry point the model does not declare, and any condition for a model that
  declares none, whose drive is the one channel per variable that chi mode fills (field
  `experiment`, naming the condition, the entry point and the model); a channel's expression that
  `compile_channel` refuses (field `experiment`); a channel scaled or offset by a parameter the box
  does not declare among its dimensional parameters (field `bounds`, naming the channel and the
  parameter); units that cannot express the frame interval, a setting or a constant a drive needs
  (field `units`); a settling of `N_ND_MAX` fine steps or more (field `experiment`, naming the frame
  interval and the box's longest time scale); and whatever a driven recording's drive would be
  refused for on the box (a box that declares `t_offset` or `f_offset`, field `bounds`, naming the
  column; a scale the box gives neither way, a derived scale's input declared in another unit than
  the cell's, a scale that is not a finite number above 0 in some row), the drive of each condition
  the design records being built once, at a single time, before the first recording is simulated.
  Then, on a kernel, before anything is spent or drawn: a recording whose fine steps reach
  `fused.MAX_FINE_STEPS`, 2^24, on either side of its first frame, whichever recording of the
  design it is (field `experiment`); a call past the memory budget, counted whole, an out-of-memory
  error; and a kernel that cannot be built and test-launched; each below. A recording handed in
  that names no condition of the experiment or holds no whole number of frames, and parameters or
  starts of the wrong shape, are a `ValueError`, a caller's mistake.
- **The call's memory, counted whole.** Before either kernel is built, `recordings._CallPeak` counts
  the call against the budget its kernel's own check reads on the kernel's device
  (`memory.sim_memory_budget_elements`, within the learned cap and the operator's memory limit):
  the most any launch holds while it runs and its recordings are cut from it (`fused.peak_elements`
  of the launch, its packed drive counted, and, while a slot of it is cut, that slot's channels
  copied and its drive held twice in double), and, when the recordings are kept on that device,
  every recording once cut and every start. Past the budget the call raises
  `torch.OutOfMemoryError`, naming the rows that fit the whole call, before anything is built, drawn
  or launched, and notes nothing in the learned cap; nothing splits a call. On a fallback the
  processor's copy is counted against the processor's budget before it is built, the error naming
  the card's failure. Left out of the count: the parameters, the scales and the steps, a few numbers
  a row, and a packed drive's making in double on the processor, which outruns what the count holds
  to spare only in recordings of a few frames driven by several components. Pinned by
  `tests/test_recordings.py::test_a_call_past_its_memory_budget_is_refused_whole_before_anything_is_spent`
  (the count to the element, on a design of two lengths whose longest launch alone fits the kernel's
  own count) and, on the card, `::test_a_call_holds_no_more_on_the_card_than_its_count` (64 rows of
  three recordings: the count 3.43 MiB, the peak measured over the call 2.76 MiB, the kernel's own
  count 0.98 MiB).
- **Built and test-launched before anything is spent.** `recordings._ready` builds the kernel from
  the call's own model and channels (the card's by `recordings.card_kernel`, the card's one
  preparation, which the trainer's simulation call shares), on the step today's simulator takes for
  the model (the corrected step unless some variable's noise names that variable,
  `CompiledUserModel.self_dependent_noise`, which
  `tests/test_recordings.py::test_the_call_builds_the_step_today_s_simulator_takes` pins with no
  card), and test-launches it (`recordings.trial_launch`) on two rows of the call's first row's
  parameters, from starts of 0, every channel at a scale of 1 and an offset of 0 with the call's
  measurement noise, every entry point at a scale of 1, under keys of 0, on a clock of one settling
  step and two frames, once for each launch the call will make, so that each launch's drive layout
  is compiled and run before any launch is made for real
  (`::test_every_launch_s_drive_layout_is_test_launched_before_any_launch`). The test-launch draws
  from no generator, and on the card it waits for its launches, so that a fault in one is raised
  there.
- **When a kernel cannot be built.**
  - The card's kernel that cannot be built or test-launched (no CUDA device, a card whose free
    memory cannot be read, NVRTC refusing its source, the scan of its PTX finding double precision,
    the driver refusing to load or launch it: a `RuntimeError` or an `OSError` from the reading, the
    build or the test-launch) sends the call to the processor's copy when `fallback` allows, as it
    does unless the caller turns it off: once the copy is built and test-launched the call logs one
    warning record saying why, and its recordings are simulated on the copy, so that a small job,
    such as an observation's recordings, still runs without the card
    (`tests/test_recordings.py::test_a_card_kernel_that_cannot_be_built_falls_back_for_a_small_job`).
    Without `fallback` the call is refused under the model (field `model`), saying why, before any
    start is drawn (`::test_a_card_kernel_that_cannot_be_built_refuses_without_fallback`).
    `recordings.card_kernel` reads the card's free memory (`torch.cuda.mem_get_info`) before it
    builds, and takes a reading that fails for a card that cannot run its kernel, so that a small
    job runs on the processor's copy rather than on the card against the small budget the planner
    keeps for a card it cannot read
    (`::test_a_card_whose_memory_cannot_be_read_falls_back_to_the_processor`).
  - An out-of-memory error in reading the card's free memory, or in building or test-launching the
    card's kernel, says that the card is short of memory, not that it cannot run the kernel: it is
    raised as it is, with `fallback` or without it, as a launch's is, for the caller to simulate
    fewer rows, with no warning record and the processor's copy not built
    (`::test_an_out_of_memory_error_in_the_test_launch_is_an_out_of_memory_error`, and for the
    reading `::test_an_out_of_memory_error_reading_the_card_s_memory_is_an_out_of_memory_error`).
  - The processor's copy that cannot be built or test-launched (Zig's C compiler missing or refusing
    its source, its library not loading, its test-launch failing) is refused under the model,
    saying why, and naming the card's failure too when it came after one, with no warning record
    that the copy ran (`::test_a_processor_copy_that_cannot_be_built_is_refused`). Nothing falls
    back to today's simulator.
  - A constant the printer refuses is no failure of a kernel's: it is refused as the printer refuses
    it, on either target, under the model, or under the experiment in a recorded channel, before
    anything is compiled
    (`::test_a_constant_the_printer_refuses_is_refused_before_anything_is_simulated`).
- **When a launch fails.** Once the kernel was built and test-launched, a launch that fails stops the
  call with `SimulationError` (`core.Solvers.fused`), naming the engine it failed on, the error
  chained. An out-of-memory error (`memory.is_oom`) reaches the caller as it is, for it to
  simulate fewer rows, and so does a `ValueError`, a refusal or a caller's mistake that the
  kernel's checks find before anything is launched
  (`::test_a_launch_that_fails_after_the_test_launch_stops_the_call_naming_its_engine`). A launch is
  held whole too, every row of it at once: one whose outputs pass the memory budget raises an
  out-of-memory error, naming the rows that fit, before anything is allocated
  ([The fused simulator](#the-fused-simulator)).

## The fused simulator

`core.Solvers.fused`, on the card, and `core.Solvers.cpu_kernel`, on the processor, simulate the
recordings of a model of one's own in one kernel, generated from the model's grammar and compiled at
run time, over `core.Models.cuda_model`, which prints the model as C, and `core.Solvers.nvrtc`, which
compiles and launches that C on the card. Under `core/`, only `simulate_recordings`
([An experiment's recordings](#an-experiments-recordings)), the trainer's simulation call
(`core.SBI.training_rows`, [The hybrid representation](#the-hybrid-representation)) and the set
simulation call (`core.SBI.set_simulation`, [The set simulation call](#the-set-simulation-call)) run
them, and of the front ends the command line's [sets train](command-line.md#sets-train) and the
window's Training step, whose averaged training runs the set trainer, run any of the three, the set
simulation call, through the set trainer: everything else a user runs today, the observation, the
built-in models' prior screens, the predictive check, chi, the forced mode and a narrowing round of
today's design, keeps today's simulator (`core.Simulator`, `core.Solvers.sdeint`), which the fused
simulator leaves as it was; the prior of a typed model, screened on its own kernel
(`core.SBI.set_prior`), which the window's Prior step and the command line's
[prior](command-line.md#prior) build, runs the fused simulator, which today's prior stage does not. `tests/test_recordings.py::test_only_the_recordings_path_reaches_the_drives_of_an_experiment`
holds that line: under `core/`, the files that import `core.drives`, directly or through other
files that do, are exactly `core/SBI/recordings.py`, the trainer's call `core/SBI/training_rows.py`,
the set simulation call `core/SBI/set_simulation.py`, the design draws `core/SBI/design_draws.py`,
which give a drawn design's components as a drive's and simulate nothing, the set trainer
`core/SBI/set_training.py`, which runs the set simulation call, its records
`core/SBI/set_records.py`, which read the simulator's version, the inference from sets of
recordings `core/SBI/set_inference.py`, which reduces bench recordings as the set call reduces its
own and simulates nothing, the prior of a model of one's own screened on its own kernel
`core/SBI/set_prior.py`, which runs the fused simulator with no drive, the fused simulator's two
modules, and the command line's `sets` family `core/tool/sets.py` and its `prior`
`core/tool/prior.py`, which builds the prior on the model's own kernel, with, through them, the
tool's package `core/tool/__init__.py`, which registers them, and `core/__main__.py`, which takes
the tool's entry from the package (a module taken
from a package names that module alone, so the tool's other modules, which take their siblings from
the package, are not counted through it); the two calls, the set trainer, which reads a family's settling
as they do, and the inference, which reads each recording's drive at its own frame times, are the
files that import `core.SBI.recordings`, and the set trainer is the one file that imports the
trainer's call; so no file under `core/` but these imports the fused simulator. Seven of the
window's files enter the path of `core.drives`, each where a press runs: the card test of sets of
recordings through `core/tool/sets.py` (the command line's own run of it, in a scratch store); the
Prior step through `core/SBI/set_prior.py`, as its build of a typed model's prior on the model's
own kernel runs, which drives nothing, and `core/SBI/set_records.py`, as its load of the prior a set
training draws from runs, which reads no drive; the Inference step through `core/SBI/set_inference.py` (its
inference on recordings or on a simulated cell) and `core/SBI/set_predictive.py` (the predictive
check of the observation it made); the Training step through `core/SBI/set_average.py` (its averaged
training and its average of saved trainings), `core/SBI/set_records.py` (its load of a set
posterior), and `core/SBI/set_rounds.py` with `core/SBI/set_inference.py` (the Continue of a
narrowing round's unfinished average, which reads the observation it narrows around); the reading
of what a reopened window offers through `core/SBI/set_average.py`, which lists the averages begun
and not finished; the Checks step through `core/SBI/set_pass_rule.py`, `core/SBI/set_checks.py` and
`core/SBI/set_training.py` (the timing of a short fit); and the Narrowing round step through
`core/SBI/set_rounds.py` (its round, and its kept rounds' Resume and Continue),
`core/SBI/set_inference.py` (its load of the observation a round narrows around) and
`core/SBI/set_records.py` (the load of the posterior a kept round narrows). The rest of the window
reaches it through those.

- **One thread a recording.** A thread reads its row's parameters, its start, its drive's settings
  and its row's recorded step into registers, and runs the whole record clock there
  ([The record clock](#the-record-clock)): the settling, `n_transient` steps of `transient_step`,
  then `stride` steps of its row's step before each frame after the first, and no step past the last
  frame (today's solver integrates `stride - 1` more, which no frame keeps). At each frame it writes
  each recorded channel, `scale * value + offset` for its row plus its measurement noise, and the
  drive at that fine point; at the end, its final state. It keeps no time segment, no buffer of fine
  points and no drive tensor. The frames are written frame-major, so that the writes of a warp are
  coalesced, and a call returns them as views (`fused.Result`: `channels`,
  `(recordings, channels, frames)`; `drive`, `(recordings, entry points, frames)`; and `final`,
  `(recordings, variables)`), the recordings in the order of their global index.
- **The model, printed** (`cuda_model.model_source`): its drifts and noise amplitudes, with the
  intermediates they read, as `prism_eval`, and its recorded channels as `prism_channels`, two C
  functions in single precision. Their arithmetic is today's compiled step's, the TorchScript step
  today's simulator integrates on the card: each expression in the form that step computes, each
  intermediate whose value is a number written into its readers as the step writes it, a noise
  strength that is a number doubled in double, and the step's noise law, `sqrt(2 D + 0)`, taken as
  `sqrt(max(2 D + 0, 0))` with a NaN kept for a model whose noise reads its state
  ([The fused simulator against today's](science.md#the-fused-simulator-against-todays) says what
  that equals). The printer (`cuda_model.print_c`) writes a number as the float32 torch rounds it
  to, with an `f` suffix; folds a leading run of numbers in a sum or a product in double, as the
  closures fold it; writes a symbol as its slot, never as the name the user typed; and writes a power
  by torch's own rule for its exponent. A constant with no value in single precision is refused
  before anything is compiled, under the model, or under the experiment in a recorded channel. The
  text is C that compiles both as CUDA C++ under NVRTC and as plain C, and each target's prelude
  defines the few helpers it spells its own way.
- **The steps** are today's compiled steps' arithmetic, in their order of operations: the plain step
  `x' = (x + f dt) + (g dW) sqdt`, and the corrected step `e0 = (g dW) sqdt`,
  `xp = (x + f dt) + e0`, `x' = (x + (0.5 (f + f_end)) dt) + 0.5 (e0 + (g_end dW) sqdt)`, where `f`
  and `g` are the drift and the noise amplitude as printed, `f_end` and `g_end` the same at `xp`
  under the drive at the step's end, and `sqdt` the step's square root; the step and its square root
  are each rounded once to single precision from double, as `sdeint.step_tensors` rounds them.
  `simulate_recordings` builds a kernel on the step its model takes on today's simulator, the
  corrected one unless some variable's noise names that variable; asking `build` for the corrected
  step on such a model is a `ValueError`. On the card the kernel is compiled with the compiler's
  default contraction into fused multiply-adds, as today's compiled step is fused there.
- **The random numbers.** Philox4x32-10, a counter-based generator, with Random123's constants, its
  words drawn in registers and turned into normals by Box-Muller in single precision. The counter is
  four words: the fine step, counted from the settling's first; the block of four normals within
  that step; the recording's global index; and the stream, 0 for the dynamics, under the call's
  `key`, and 1 for the measurement noise, under `noise_key`, its first word then the frame. So a
  recording's normals depend only on the key, its global index and the step, never on how a batch is
  split or on which recordings run beside it. The global index of the recording in slot `s` of the
  call's row `r` is `(row0 + r) * recordings_per_row + s`: a row's recordings are contiguous, and a
  row run alone at `row0 = k` draws what row `k` of the batch draws. A caller that makes several
  calls under one key must give each call global indices no other call under that key uses, or two
  recordings would draw the same normals; `simulate_recordings` does so for the launches of one
  call. A key is two unsigned 32-bit words, drawn from torch's processor generator
  (`fused.draw_key`), so that two calls draw different noise and restoring that generator
  reproduces a call, or made from a seed (`fused.key_from_seed`), which draws nothing from torch's
  generators. A key made from a seed reproduces a call bit for bit
  (`tests/test_fused_kernel.py::test_a_seed_reproduces_a_call_bit_for_bit`), and the copy on the
  processor keeps the same contract however a call's recordings fall into its threads' slices
  (`tests/test_cpu_kernel.py::test_the_copy_keeps_the_random_contract`).
- **The drive** is evaluated inside the kernel at every fine step from each recording's packed
  components (`fused.pack_drive`): at each entry point the sum of its components, in their order,
  divided by that entry point's scale for the row; an entry point no component drives holds the
  scale 1 and reads 0. A component's time is counted from the first kept frame, negative through the
  settling, as `FrameClock.drive_times` counts it, and its form is exact where today's
  single-precision times drift: a tone's phase is formed in cycles, from its cycles a fine step,
  computed in double on the host and split into a float and the float of the rest; a step switches
  on at the first fine point at or after its onset, that point found in double on the host; and an
  exponential counts from its exact onset
  ([The fused simulator against today's](science.md#the-fused-simulator-against-todays) has the
  measurement). A component is marked by its kind, an empty place by kind 0, and none is skipped
  because its amplitude is 0. A kernel serves one drive layout, the most components a recording has
  at one entry point, compiled in as a number so that each recording's settings are held in
  registers through its run: `build` gives the spontaneous layout, which evaluates no drive at all,
  and a driven call compiles its layout the first time a call asks for it in the process.
- **Two targets, one text.** A kernel's source is a target's prelude, then `fused.template` (the
  model's two functions, the random numbers, the drive and `prism_record`, one recording's whole
  run), then the target's own entry point, which runs `prism_record` for each recording it is given,
  with that recording's global index, its own inputs and its places in the outputs. On the card,
  `fused.build` compiles it with NVRTC to PTX for the card's architecture, as C++17 and never with
  fast maths, and loads it into the context torch computes in, made current for the load and for
  each launch, so that a thread that has run nothing on the card, as a run's worker that builds its
  kernel first has not, can build and launch one (`core.Solvers.nvrtc`); a call is one launch, one
  thread a recording in blocks of 128, queued on torch's current stream. On the processor,
  `cpu_kernel.build` compiles the same text after a prelude in plain C with Zig's C compiler, which
  the `ziglang` package installs with the environment: optimised for the machine's own instruction
  set, with no product contracted into a sum unless the text asks for it and without fast maths. It
  loads the library with ctypes and shares a call's recordings out in contiguous slices over
  `os.cpu_count()` threads. The host's work around a launch is one code path for both
  (`fused._simulated`): the same guard, refusals and checks, the same memory budget, the same
  `Result`. Each target compiles a kernel once a process for its generated source, and keeps it.
- **The card and its copy.** For one key the copy draws the card's Philox words, word for word, and
  turns them into normals with its own maths library: sin and cos of pi times a number by their
  series in double, rounded once, and the other functions from the C library Zig links. So the two
  are not each other to the bit: over the card's short integration of the typed 3D model the copy's
  frames, the drive at them and its final states follow the card's within 1e-4
  (`tests/test_cpu_kernel.py::test_the_copy_draws_the_cards_philox_words`,
  `::test_the_copy_follows_the_card_on_shared_normals`), and over recordings of seconds the two are
  compared in law ([The fused simulator against today's](science.md#the-fused-simulator-against-todays)).
  Off the card the copy is held on its own: to Random123's published answers
  (`::test_the_copy_gives_random123s_known_answers`) and to the card's checks' exact forms of the
  drive, at their bound (`::test_the_copy_s_drive_follows_its_exact_forms`).
- **The processor's folder.** ctypes loads a library from a file, so each process compiles into a
  folder of its own under the system's temporary folder (`tempfile.gettempdir()`), named
  `prism-kernels-` and eight random characters and made at its first build: each source and its
  library, Zig's two caches, and a file, `alive`, held open while the process runs. Nothing persists
  between processes, so a process's first build also builds Zig's C library for the processor,
  about 15 s, and leaves the folder at about 70 MiB; a later source takes well under a second. A
  compile still running after `cpu_kernel.COMPILE_SECONDS`, 300 s, is stopped, with every process it
  started, at once (`tests/test_cpu_kernel.py::test_a_compile_past_its_time_is_stopped`, its error
  within 10 s where Zig's first compile takes about 15). As the process exits its libraries are
  released and its folder is removed, unless a call or a compile is still running; a process that
  ends otherwise, stopped by force, leaves its folder, and the next process's first build removes
  every folder whose `alive` is no longer held, never one whose process runs
  (`::test_a_finished_process_leaves_no_folder_behind`). Zig is run as `python -m ziglang` with its
  arguments as a list, which no shell reads, and the library is loaded by its full path, so a
  temporary folder under a path that holds spaces or letters outside ASCII is no different; nor is a
  `TEMP` there, in which Zig's compiler, inheriting it, writes its own temporary files
  (`::test_the_copy_compiles_under_a_path_with_spaces_and_accents`). Nothing is added to the
  configuration's roots.
- **Memory.** A call holds its outputs, its starts and its packed drive (`fused.peak_elements`: for
  each recording its channels and its drive at every frame, its start and its final state, and, told
  the drive's `components`, at each entry point its scale and nine numbers a component, which
  outweigh a short recording's frames; the parameters and the channels' scales and offsets, a few
  numbers a row, are left out). Its outputs are its result, so a call is held
  whole, in one launch: no split inside a call could lower what it holds. Before allocating anything,
  `simulate` checks the call against the budget today's planner plans against on the kernel's device
  (`memory.sim_memory_budget_elements`: on the card the free memory reported less its headroom, on
  the processor a fixed 4 GiB, either within the learned cap and the memory limit); over it, it
  raises `torch.OutOfMemoryError`, which `memory.is_oom` recognises, naming the rows asked for and
  the rows that fit, having allocated nothing and noted nothing. The split to fit is the caller's: it
  sizes its calls by `fused.rows_that_fit` (told the components too), splitting a batch by whole
  rows, each call at its rows' global place (`row0`), which changes no number
  (`tests/test_fused_kernel.py::test_a_split_batch_equals_the_whole`;
  `tests/test_cpu_kernel.py::test_a_packed_drive_is_counted_in_a_call_s_memory`). On the card, an
  out-of-memory in allocating a call, where the free memory was read too high, is noted in the
  learned cap with the call's elements and raised
  ([Memory planning](#memory-planning-and-out-of-memory-recovery)). On the processor, torch's
  allocator refuses in a plain `RuntimeError`, which `memory.is_oom` does not recognise, so a
  call's allocation it refuses is raised as an out-of-memory error, chained from torch's own, and the
  learned cap, which is the card's, is left as it was; the cap and the memory limit, the card's,
  bound the processor's budget too. Its callers hold more. A call of `simulate_recordings` cuts each
  recording out of a launch's frame-major outputs as a tensor of its own while those outputs are
  still held, and puts its drive into its unit through double, so at its peak it holds them about
  twice (measured on 30 November 2026 on an RTX 5070 Ti, before the call was
  counted whole: 6,972 MiB against the kernel's 3,405 MiB, at 2,048 rows of 32 recordings of 6,809
  frames, past the memory limit of 6 GiB it ran under, which now refuses such a call before it
  starts), and it costs 1.12 to 2.79 times its kernel's launch, the most at many recordings a row
  (154.7 ms against 55.5 ms there): the cut about 0.2 ms a million recording-frames, and a set-up of
  6.5 to 14 ms a call, mostly unit conversions. `fused.peak_elements`, by which `rows_that_fit`
  sizes a call and `simulate` checks it, counts the kernel's own hold alone, so
  `simulate_recordings` counts its whole call before anything is built, and the memory limit bounds
  it ([An experiment's recordings](#an-experiments-recordings), "The call's memory, counted whole").
  The trainer's simulation call counts each part of a pass whole in the same way, its kernel's
  outputs, the recordings copied out of them and the reduction's working memory
  ([The hybrid representation](#the-hybrid-representation), "The memory").
- **The guard.** A recording whose fine steps reach `fused.MAX_FINE_STEPS`, 2^24, on either side of
  its first frame is refused under the experiment, before anything is allocated or launched, saying
  how to bring it under the bound (`fused.refuse_past_the_guard`): below 2^24 a single-precision
  count of the steps is exact, and so is a tone's phase, to about 1e-7 of a cycle. A time scale so
  short that a frame holds 2^63 certified steps or more has a stride no 64-bit whole number holds
  (`clock.strides_for` takes the ratios below `clock.STRIDES_BELOW`, 2^63, and is a `ValueError` past
  them); the trainer's call and the set call refuse it first, under the experiment, by this guard on
  that recording's own clock, its stride taken exactly in Python's whole numbers
  (`tests/test_training_rows.py::test_a_time_scale_too_short_for_its_stride_is_refused_as_the_guard_refuses`,
  and the test of that name in `tests/test_set_simulation.py`).
- **The mixed clock.** `build(..., mixed=True)` compiles a second entry point beside today's, whose
  source `mixed=False` prints byte for byte as before: one recording a thread, by the same
  `prism_record`, but each recording's stride and count of frames read from two arrays of whole
  numbers beside the step it reads today, so that one launch runs recordings of every stride and
  length. Its clock (`fused.MixedClock`) holds each recording's stride, frames, recorded step (in
  model time) and time scale (in the cell's time unit), and the settling (its steps, of a step in
  model time) and the frame interval (in the cell's time unit) they share; `MixedClock.run(i, j)` is
  the `FrameClock` of recordings that share a stride and a count of frames, the clock their drive is
  packed on. `fused.simulate_mixed` launches it, one recording a row, the recording at row `i`
  drawing its normals at the global index `row0 + i`. Its outputs are frame-major over its longest
  recording's frames, and a recording's frames past its own are never written and never read; each
  recording is held to the guard before anything is allocated (`fused.refuse_mixed_past_the_guard`);
  and the call is counted at `peak_elements(n, 1, channels, entry points, longest, variables,
  components=K)` against the budget `simulate` reads. So a recording of a mixed launch is, bit for
  bit, the one today's entry gives in a launch of its own stride and length at the same global place:
  its channel, its drive at the frames and its final state
  (`tests/test_fused_kernel.py::test_a_mixed_launch_equals_one_launch_a_stride_and_length_bit_for_bit`,
  three strides by three lengths, spontaneous and driven, with measurement noise, each recording at
  its own value of a parameter, and outputs allocated full of NaN holding NaN past each recording's
  frames after the launch; `::test_a_mixed_call_refuses_a_recording_past_the_guard`). The mixed
  entry draws its own normals, so it is never built to read them from a buffer; `simulate` refuses a
  mixed kernel and `simulate_mixed` one that is not, each a `ValueError`. Only the set simulation
  call launches it.
- **When a build fails.** On the card, NVRTC's failure is an `nvrtc.CompileError` holding the
  compiler's log, a kernel whose PTX computes in double precision an `nvrtc.CompileError` naming the
  lines (below), NVRTC or the driver that the binding cannot load (the library missing, a function
  it calls missing from it, torch's helper not where the binding looks) an `nvrtc.CompileError` or a
  `RuntimeError`, chained from its cause
  (`tests/test_kernel_printer.py::test_a_library_that_cannot_be_loaded_is_the_binding_s_own_error`),
  and the driver's failure to load or launch a kernel a `RuntimeError` naming the
  driver's error. On the processor every failure to build or load the copy (its folder or its source
  not made or written, Zig not started, not compiling or not finishing in time, the library not
  loading) is a `cpu_kernel.CompileError`, chained from the system's error, which carries Zig's own
  report when the text cannot be compiled. `simulate_recordings` turns each into a fallback or a
  refusal ([An experiment's recordings](#an-experiments-recordings)), and the trainer's simulation
  call, which has no fallback, into a refusal of the training
  ([The hybrid representation](#the-hybrid-representation)).
- **No double precision but NVIDIA's trigonometry.** A card computes double precision at a small
  fraction of its single-precision rate, and today's simulator computes in single precision, so a
  double literal or function slipped into a kernel would make it slower and compute otherwise,
  unseen. `nvrtc.unexpected_double_precision` lists the lines of a kernel's PTX that use a double,
  but the three instructions inside NVIDIA's own sinf, cosf and tanf, on a branch taken only for an
  argument past about 105,000. `fused._kernel` runs it on every kernel's PTX, each drive layout's
  included, as it is compiled, before it is loaded or kept, and raises `nvrtc.CompileError` naming
  the lines and counting them in words that fit the count ("at 1 line:", "at 2 lines:"), which a
  call's fallback takes as it takes any failure to build
  (`tests/test_fused_kernel.py::test_a_kernel_whose_ptx_computes_in_double_is_refused_as_it_is_built`,
  `::test_the_double_precision_scan_says_one_line_for_one`);
  the suites also hold every shipped model's kernel to the scan
  ([The fused simulator](rules-and-traps.md#the-fused-simulator) in Rules and traps).
- **The name on its recordings.** Every recording a kernel makes names its simulator,
  `fused.SIMULATOR_VERSION`, `"fused/1"`, raised by hand when the simulated law changes, as the
  record clock's name is (`clock.RECORD_CLOCK`).

## The hybrid representation

Six modules build a new way for a posterior to read one spontaneous recording of one channel:
`core.SBI.statistic_sets` and `core.SBI.generic_set`, the numbers computed from a recording (the
generic set's code in the second), and `core.SBI.statistics_graphs`, the same numbers with the
generic set's computed on the card by captured graphs; `core.SBI.training_rows`, a
training's rows simulated and reduced on the card; `core.SBI.hybrid`, the network and its checks;
and `core.SBI.hybrid_training`, the trainer, its evaluation and the step check. The command line's
[sets](command-line.md#sets) family reaches them, through the set modules built on them, and so do
the window's steps ([The window](#the-window), "The set path"); none writes a file, and the suites run them
([The representation's card tests](testing.md#the-representations-card-tests)). What they compute,
and how the representation was set against the hand-made features, is in
[The statistic sets](science.md#the-statistic-sets),
[The hybrid representation](science.md#the-hybrid-representation) and
[The comparison with the hand-made features](science.md#the-comparison-with-the-hand-made-features).
The trainer's call reaches the drives
of an experiment, and the one file under `core/` that imports it is the set trainer, which draws its
pass keys as the call does ([The fused simulator](#the-fused-simulator) says why that is held), so
the `Reduced` it returns lives in a module of its own (`core/SBI/reduced.py`, which imports nothing of PRISM), which the
network and the trainer import and annotate with
(`tests/test_hybrid.py::test_reduced_imports_without_the_row_maker`).

- **A statistic set** (`statistic_sets.StatisticSet`) is a name; a version, raised by hand when what
  the set computes changes, as `fused.SIMULATOR_VERSION` is; the names of its numbers, in order, its
  validity flags among them; which numbers each flag marks; groups, each a shortcut for several of
  its names; and a function of a batch's `statistic_sets.SetInput` to `(rows, numbers)` float32 on
  the recordings' device, which computes in the recordings' own precision and leaves them as they
  were. A `SetInput` holds the recordings' raw response, `(rows, frames)` in the channel's units; the
  frame interval in the cell's time unit; and, for driven recordings, the drive at each entry point,
  `(rows, entry points, frames)`, and each recording's tones, `(rows, 2, 2)` float64, a frequency in
  cycles per unit of the frame interval's time and an entry point's index each, NaN where there is
  none; it is checked when made, a `ValueError` for what does not fit. Two sets ship: `generic`,
  version 3, 73 numbers computed the same way for any model (`core.SBI.generic_set`: version 2's 47
  off the response alone, `version_2`, then 26 read at the tones of the drive, the group `driven`,
  `driven_numbers`), a spontaneous recording reading the 26 as 0; and `features`, version
  `statistics.FEATURE_SET_VERSION`, today's groups A to F, 30 features, then their eight flags,
  computed by calling today's code unchanged (`summaries.gen_stats` on the spontaneous recordings,
  as today's training computes them), group G's eleven columns, the response to a tone, left out.
  The features' function imports `summaries` inside it, and `summaries` imports nothing of today's
  training (it releases a sub-batch's memory through the memory planner, `core.SBI.memory`), so
  computing the features set loads no pipeline, trainer or orchestrator
  (`tests/test_statistic_sets.py::test_computing_the_features_set_imports_nothing_of_todays_training`).
- **A choice** (`statistic_sets.choose`) is a set whole, or the numbers named one by one or by
  group, a flag coming with the numbers it marks, the columns in the set's order (`Chosen`). An
  unknown set or name is a `ValueError` naming the known names, the nearest first; an empty choice is
  a `ValueError` too. `compute` computes each set of a choice once, however often it is chosen, and
  joins the chosen columns in the order chosen; an empty list gives `(rows, 0)`. A recording with a
  frame that is not finite gives a row of NaN, and its neighbours the numbers they would have without
  it.
- **A batch is its rows, bit for bit.** The generic set computes every number of a row from that row
  alone, by operations whose result for one element does not depend on how many rows there are:
  elementwise arithmetic, sorting, the largest and the smallest, gathers, counts in integers, FFTs,
  and sums in an order fixed by the length alone (`generic_set.row_sums`: windows of 64 summed in
  turn, then their sums, by average pooling with a divisor of 1; the peak width's smoothings,
  `generic_set._smoothings`, from blocks whose sums are two of the last level's). torch's own
  reductions are not used for a sum: on the card the order in which they add a row depends on how
  many rows there are. On the processor the FFTs and the arc tangent are numpy's: torch's FFT there
  gives a row alone other
  bits than the same row in a batch, and torch's arc tangent computes the last elements of a buffer
  otherwise than the rest. A batch in another layout, a frame-major block handed over transposed as
  a simulator's output is, is copied into rows once (`generic_set.checked`). The driven numbers'
  fits are solved by Gauss-Jordan elimination, elementwise, every other sum taken a term at a time in
  a fixed order. So a batch cut into parts of any size gives the same numbers, on either device
  (`tests/test_statistic_sets.py::test_a_batch_gives_what_its_rows_give_one_at_a_time`). Today's
  features are not held to it: today's code computes in sub-batches of 256 rows, so a row's features
  depend on the rows reduced beside it, and in their ill-conditioned numbers can move far past their
  last bits when those change.
- **On the card**, for float32 recordings, two kernels compiled at run time through
  `core.Solvers.nvrtc` take the sums over frames that torch's operations would take in dozens of
  passes over the whole batch: `frame_sums`, the moments of the standardised recording, its
  increments' and its crossings'; and `analytic_sums`, the envelope's, the instantaneous frequency's
  and the phase walk's. Each runs one block of 256 threads a row, in orders fixed by the row's length,
  so that a row's sums are its own; each computes a frame's float32 quantities as torch's path does,
  without fused multiply-adds (a frame's powers it takes in double), and sums in double precision. The
  spectrum, the FFTs, the band-pass, the sort and the bicoherence stay torch's. The processor, float64
  recordings and a card where NVRTC cannot compile the kernels (one warning record,
  `generic_set._card_kernels`) take torch's path for everything, and the two paths agree within
  float32's rounding. The driven numbers are torch's operations in float64 on either device, and read
  no value back to the processor; version 2 reads one, the batch's highest peak bin, which cuts the
  ladder of smoothings the peak's width is read at, between its two parts: every number but the
  width (`generic_set.before_the_width`), then the width (`generic_set.with_the_width`), at any bin
  from the highest up, each giving the same bits. At its peak the generic set holds about 78 bytes a
  frame a recording on the card, the recordings among them, and 82 with a drive of one entry point
  beside them, about 4.7 GiB for 1,024 recordings of 60,000 frames; each further entry point adds
  only its own 4 bytes, the driven numbers reading the drive at the tones' entry points alone. That
  is at 10,000 and 60,000 frames; at 1,000 each figure is about 25 bytes higher (1,024 recordings or
  10,240), and at some lengths whose doubled length has a large prime factor cuFFT's workspace takes
  the peak to about 127 bytes (1,193 recordings of 8,577 frames, the doubled length 2 x 3 x 3 x 953):
  at 8 of 16 lengths log-spaced from 1,000 to 10,000 frames, the generic set holding about 68 to 103
  at the other 8 (1,585 frames, twice it 2 x 5 x 317, about 74).
- **The graphs** (`statistics_graphs.GraphedStatistics`, made for a choice, a device and a budget of
  frames) compute a choice's numbers bit for bit as `statistic_sets.compute` does, the generic set's
  on the card a sub-batch at a time. A batch is cut into sub-batches of as many recordings as the
  budget's frames hold (`sub_batch_rows`; by default `FRAMES_PER_SUB_BATCH`, 5,120,000 frames:
  5,120 recordings of 1,000 frames or 512 of 10,000; at least one), the last filled up with
  recordings of zeros whose numbers are dropped, so that every sub-batch of a length has one shape:
  each row's numbers being its own, the zeros change no other row's bits. A shape (its rows and
  frames, and, when the choice holds the driven numbers, the drive's entry points and precision,
  whether tones are given and the frame interval they are read at) is captured once as two CUDA
  graphs and replayed. The first computes every number but the peak's width, the driven numbers when
  the choice holds them (a choice without them does not compute them) and the sub-batch's highest
  peak bin, which is read back through pinned memory, the processor waiting on an event: the one
  wait a sub-batch has. The second reads the width at that bin rounded up to a power of two
  (`widest_bucket`, one graph for each power met): a longer ladder adds smoothings that no row
  reads, and a wider window of the floor columns of infinity that sort past a row's own, so the
  bits are those of the exact bin
  (`tests/test_statistics_graphs.py::test_a_bucketed_widest_reads_the_same_bits_as_the_exact_one`).
  Each part runs once on a stream of its own before it is captured, so that the card's kernels, the
  constants that `generic_set` and `statistic_sets` copy to the card once a process (the
  bicoherence's pairs, the band-pass's doubling, a choice's columns) and cuFFT's plans exist before
  the capture, which is made in thread-local mode, so that another thread's work on the card neither
  fails it nor is failed by it. An instance's graphs share one memory pool, which holds their
  temporaries, and one buffer, which holds a sub-batch's recordings, drive and tones, what the first
  part hands the second and the numbers, each graph reading and writing its own views of it: nothing
  a graph leaves in the pool outlives its replay, replays are never concurrent, and each sub-batch's
  numbers are copied out before the next is filled in. The buffer grows when a shape needs more,
  every graph then dropped and captured again; `drop` lets the graphs, their pool and the buffer go.
  A graph replays the cuFFT plans it captured, which torch's plan cache can let go (cleared, as an
  out-of-memory recovery clears it, or evicted while it is full); so each call first runs a marker
  FFT that nothing else in PRISM asks for, a two-dimensional one (torch makes it one plan of its
  own, and every other transform PRISM makes is one-dimensional), and a marker's plan let go, or a
  changed capacity, has every graph captured again, while a cache with room for fewer than eight
  plans has the numbers computed directly, with one warning record. On the processor, for float64
  recordings, for a batch of no recordings or of fewer than 4 frames and for a choice without the
  generic set, the call is `compute`; today's features are computed directly over the whole batch.
  Measured on 2 December 2026 on the card, at a full sub-batch of the default budget of noisy
  oscillations (a cosine at 0.02 cycles a frame whose phase diffuses, with noise), the graphs took
  2.69 and 22.67 µs a recording at 1,000 and 10,000 frames, and driven by two tones on one entry
  point 4.62 and 41.32; with half the recordings white noise, whose peaks lie anywhere, 3.58 and
  44.94, and 4.68 and 41.04 driven; a capture took 21 to 55 ms. At the development family's 16
  lengths (whole frames, log-spaced from 1,000 to 10,000), driven and spontaneous, an instance held
  1.14 GiB from the longest length down (its pool 1.06, its buffer 0.07) and 1.21 GiB from the
  shortest up (its pool 1.13), torch's reserved memory peaking at 2.11 and 2.19 GiB with the batch
  and each capture's warm-up, which runs outside the pool. The default is that budget because twice
  it held 2.25 and 2.43 GiB, for 2.73 and 21.40 µs a recording, and 4.82 and 40.91 driven, at most
  6 % faster; and half of it held 0.58 GiB from the longest length down, for 26.25 µs a recording at
  10,000 frames. A sub-batch's own computation, made directly, holds 0.59 GiB at its peak at 8,577
  frames, or at any of the 8 lengths of the 16 where cuFFT's workspace grows (0.35 at 10,000
  frames), and the pool keeps blocks of the sizes every shape asked for.
- **The trainer's simulation call** (`training_rows.RowSimulator`) is prepared once a training, for a
  model of one's own and an experiment of exactly one spontaneous recording of one channel; any other
  model or experiment, or a device that is not a card, is a `ValueError`, a caller's mistake. What the
  model, the box or the units cannot take is refused as `simulate_recordings` refuses it, by that
  call's own helpers and in its order, before the card is touched
  ([An experiment's recordings](#an-experiments-recordings)), and the recording's count of frames,
  its fine step and its settling are that call's. Then the card's kernel is built, on the step today's
  simulator takes for the model, and test-launched on two rows (`recordings.trial_launch`), by the
  card's one preparation, which the recordings call shares (`recordings.card_kernel`,
  `tests/test_training_rows.py::test_the_row_maker_and_the_recordings_call_prepare_the_card_by_one_function`),
  with no fallback to the processor's copy: a card that cannot run its kernel (no CUDA device, a free
  memory that cannot be read, NVRTC refusing the source, the driver refusing to load or launch it)
  refuses the training under the model (field `model`) before it starts; but an out-of-memory error
  in any of these, the reading of the free memory included, says that the card is short of memory,
  and is raised as it is. Last, the reduction's working memory is measured on the card ("The
  memory", below).
- **A pass** (`RowSimulator.simulate`) simulates one recording for each row of the parameters, from
  starts drawn from the numpy generator given (`user_prior.drawn_inits`, in the caller's order), its
  dynamics under the pass's key and its measurement noise under the pass's noise key, and returns a
  `Reduced` in the caller's row order. A training draws each pass's two keys from a generator of its
  own, seeded by its seed (`pass_keys`, four 32-bit words), so that its passes differ and the training
  repeats itself, torch's own generators left as they were; a fixed set takes its keys from a
  generator of its own (`set_keys`, `fixed_generator`), seeded from its seed through a salt: the seed
  read modulo 2^64, as torch reads one, times 0x9E3779B97F4A7C15 plus 0x632BE59BD9B4E019, modulo
  2^63. Both numbers are odd, so the salted seed less the seed is odd and the two differ in their
  lowest 32 bits, the only bits torch's processor generator is seeded from: a fixed set's generator
  is never the one a training seeded alike draws its keys from, and the two may share a seed
  (`tests/test_training_rows.py::test_the_fixed_set_keys_differ_from_a_trainings_pass_keys_at_the_same_seed`).
  A fixed set's seed is a whole number torch's generators take, from −2^63 to 2^64 − 1, and a bool,
  a float or a number past either end is refused; seeds that differ only above their lowest 32 bits
  give one fixed set, as they give one training
  (`tests/test_training_rows.py::test_a_fixed_set_s_seed_is_a_whole_number_torch_s_generators_take`).
  A `step_divisor` multiplies every stride and the settling's steps and divides their steps, in one
  division each (`clock.rows_clock`'s own `step_divisor`, so that a divided clock is the one built at
  the divided step, `tests/test_record_clock.py::test_a_divided_clock_equals_one_built_at_the_divided_step`),
  for the step check's halving at 2. A recording whose fine steps reach `fused.MAX_FINE_STEPS` on
  either side of its first frame is refused under the experiment before anything is drawn or
  launched; parameters of the wrong shape, a time scale that is not a finite number above 0 and a
  divisor that is not a whole number from 1 are each a `ValueError`.
- **Every row runs its own clock.** A row's stride is the whole number of fine steps a frame its own
  time scale needs (`clock.stride_for`). The pass's rows are ordered stably by stride, a row's global
  index, at which its normals are drawn, being its place in that order, and the rows of one stride
  share a launch on `clock.rows_clock`, which gives the launch that stride and each row its own step:
  so every row runs the clock `clock.frame_clock` gives it at its own time scale, as it would run
  alone, with no step it does not need. Its settling and frames are that clock's exactly; its stride
  and step come from the frame interval over a tensor of time scales, which torch takes as the
  tensor's reciprocal times the interval, two roundings where `frame_clock` divides once, so that its
  step in double precision is `frame_clock`'s exactly only at a frame interval that is a power of two
  (the tests' is 1), and its step in single precision, which the kernel reads, and its stride are
  `frame_clock`'s but at rare rounding ties (none in a million time scales from 1 to 40 at frame
  intervals of 0.001, 0.37 and 1/3). Two things would go wrong otherwise. `rows_clock` gives
  the rows it is handed the stride of the shortest time scale among them, so rows of several strides
  in one launch would take steps they do not need, and a launch lasts as long as its longest thread;
  and which rows shared a launch would set each row's step, so that a cut for memory, after another
  reading of the free memory or a halving, would change a recording. Grouped by stride, a stride's
  rows are cut into parts at their global places, and rows of a longer stride, after them, leave them
  as they were, so no cut changes a number
  (`tests/test_training_rows.py::test_each_row_runs_the_clock_it_would_run_alone`,
  `::test_rows_of_another_stride_leave_a_strides_rows_unchanged`). Rows that share a time scale, as
  each batch of today's training does, share one stride, and so the clock today's training gives
  their batch.
- **The memory.** A stride's rows are simulated in parts, each launched at its rows' global place. A
  part's whole peak is counted against the budget the kernel's own check reads
  (`memory.sim_memory_budget_elements`: the free memory reported, less its headroom, within the
  learned cap and the memory limit): for each row its kernel's outputs, start and final state
  (`fused.peak_elements`) and its recording copied out of the frame-major output; and the
  reduction's working memory, a fixed part and a share for each recording of one sub-batch at most,
  measured when the call is prepared, from torch's own peak count of what one recording and one
  sub-batch of synthetic recordings of the experiment's length allocate while the code a pass runs
  reduces them, times 1.25 (`training_rows._MARGIN`): a part's sub-batch may hold another number of
  recordings than the two measured, and a training's recordings may take a little more than synthetic
  ones (`tests/test_training_rows.py::test_a_part_holds_no_more_on_the_card_than_its_count`). A part
  is as many whole sub-batches of `training_rows.SUB_BATCH` (256) recordings, counted from its
  stride's first row, as the budget holds; when it holds less than one, as many rows as it holds, up
  to that sub-batch's end. One row the budget does not hold raises `torch.OutOfMemoryError` before
  anything of the part is spent. An allocation that fails anywhere in a part (the kernel's outputs,
  the copy, the reduction) is noted in the learned cap and halves the part, in whole sub-batches down
  to one and only then in rows, with a warning record, and the halves run again
  (`::test_a_part_whose_allocation_fails_is_halved_and_changes_no_number`); one row that still cannot
  be allocated raises `torch.OutOfMemoryError`, whatever form the card's failure took
  (`::test_one_row_that_does_not_fit_raises_out_of_memory`). An out-of-memory error at any point, the
  reading of the free memory and the test launch included, reaches the caller as an out-of-memory
  error, never as a failure of the card.
- **One credit a pass.** A pass that completes is one unit of work for the learned cap, however many
  its parts, as a training batch is for today's training (`memory.budget_note_ok`, once at the end
  of `simulate`): counted a part at a time, the dozens of parts of each pass would let the cap up
  within a few passes, and on a card whose free memory reads high a part would fail, and be run
  again, every few passes for the whole training
  (`::test_a_pass_is_one_unit_of_work_for_the_learned_cap_however_many_its_parts`;
  [Memory planning](#memory-planning-and-out-of-memory-recovery) has the cap). The pass notes its
  unit as a training batch notes its own (`batch_level=True`), so that a pass run while today's
  training has a batch tagged still counts, where a simulation call inside the batch does not
  (`::test_a_pass_inside_a_training_batch_still_notes_its_peak`).
- **The reduction.** Each part is reduced on the card at once, a sub-batch at a time from its first
  row, and copied to the processor at its rows' places in the caller's order, each sub-batch's
  results let go before the next is reduced, for the part's count holds one sub-batch's working
  memory (`::test_a_sub_batch_is_let_go_before_the_next_is_reduced`); its kernel's output is
  let go once each recording is copied out of it. A recording gives (`reduced.Reduced`) its
  trace, the recording less its mean over its population standard deviation, both taken in double
  precision and the trace rounded once to single precision (0 throughout where that deviation is not
  above 0: a constant recording, or one with a frame that is not finite); its offset, the mean; its
  log scale, the log of the deviation; the chosen sets' numbers, at the frame interval in the cell's
  time unit; whether all of these are finite; and its final state. Every sum over frames is taken in
  an order fixed by the recording's length alone (`generic_set.row_sums`), so that a recording's
  trace, offset and log scale are its own whatever batch it is in. Since parts are cut in whole
  sub-batches aligned to each stride's first row, a recording's batch-mates in the statistic sets
  never depend on how memory cut the pass: a pass is the same, bit for bit, however it is cut, for
  any set, today's features included, with measurement noise and without
  (`::test_a_set_is_the_same_bit_for_bit_however_it_is_cut`). Below one sub-batch (a budget that
  holds less than one, or a halving past one), the traces, offsets, log scales, marks and final
  states, and a batch-invariant set's numbers, stay the same, bit for bit; today's features depend on
  the recordings reduced beside each there, and in their ill-conditioned numbers can move far past
  their last bits. A pass's traces are pinned processor memory allocated on each call (torch
  keeps freed pinned blocks and hands them back), so that a `Reduced` a caller holds is never
  overwritten by a later call. `reduce_recordings` reduces recordings a caller already holds by the
  same code, in sub-batches from its first row, with no final states
  (`::test_the_pass_s_own_recordings_reduce_to_the_pass_bit_for_bit`).
- **The network** (`hybrid.HybridEmbedding`) reads the flat input `hybrid.pack` lays out: each row's
  trace, then its numbers, then its offset and its log scale, so that its last columns are in the
  scaling's order. Rows whose traces are in pinned memory, as a pass leaves them, are gathered into
  pinned memory and copied to a card without waiting. Two learned branches read the trace, each
  pooled by its mean and its maximum over time: one-dimensional convolutions over the trace itself
  (widths 16, 32, 64, 64, 64 and 64, each of kernel 9 and stride 4, each followed by a GELU), and
  convolutions over time of its log-magnitude spectrogram (a short-time Fourier transform of windows
  of 1,024 frames, 256 apart, under a Hann window, the log of one plus each magnitude, its 513
  frequency bins the channels; widths 128, 64 and 64, kernel 3, each followed by a GELU). Beside the
  four pooled codes, the numbers, the offset and the log scale, each clipped at the scaling's bounds
  and standardised, are joined and mapped by `Linear(-, 128)`, GELU, `Linear(128, width)` to the
  representation, 32 wide by default. Without its learned part (`learned=False`) the network reads
  the scaled numbers, offset and log scale alone; a choice with neither the learned part nor a
  number, and a scaling of another width, are each a `ValueError`.
- **The scaling** (`hybrid.fit_scaling`) is each number's, the offset's and the log scale's 0.1 and
  99.9 percentiles over a training's finite rows (the fixed set's own, or the first pass's for fresh
  rows), numpy's linear percentile in double precision, and the clipped values' mean and population
  standard deviation, a deviation of 0 read as 1; with no finite row it is a `ValueError`. The network
  holds it as buffers alone, which are no parameters, so that a training moves its parameters alone
  (`tests/test_hybrid.py::test_the_scaling_clips_at_the_percentiles_and_is_frozen`), and reads the
  `Scaling` it reports, against whose range the in-distribution check measures, back from them, so
  that a state loaded into it brings its own
  (`::test_the_embedding_reads_its_scaling_from_its_buffers_alone`).
- **The in-distribution check** has two parts (`hybrid.fit_spread`, `distances`, `excursions`): the
  representation's mean and covariance over a training's finite rows, and a recording's squared
  Mahalanobis distance from them; and how far each of a recording's numbers, its offset and its log
  scale lies beyond the scaling's range, in units of the range's width (a range of no width taken as
  one unit wide), the largest of them. Each threshold is the 99.9th percentile of its score over a
  validation's finite rows; a threshold that is not finite is said in a warning record; a row that is
  not finite lies infinitely far by both, and so does a finite row whose score is not finite (a
  network that returns NaN for it), which as NaN would lie past no threshold and make a validation's
  threshold NaN (`tests/test_hybrid.py::test_a_finite_row_whose_score_is_not_finite_lies_infinitely_far`).
  `fit_spread` is a `ValueError` when no row of either set is finite, when the training's finite rows
  are no more than the representation is wide, or when their covariance cannot be inverted, the
  linear algebra's error its cause (`::test_a_covariance_that_cannot_be_inverted_is_refused`). Outside a
  training the representations are computed 1,024 rows at a time, the network in evaluation mode for
  them and put back as it was, and the scores in double precision on the processor. Why there are two
  parts is in [The hybrid representation](science.md#the-hybrid-representation).
- **The trainer** (`hybrid_training.train`) trains sbi's neural spline flow (`FLOW`: 128 hidden
  features, 8 transforms, 10 bins), built by `posterior_nn` with the network as its embedding and no
  standardisation of its own (`build_flow`), on the processor from the first 512 finite rows of the
  first pass, then moved to the device. It trains on the coordinates the caller hands it
  (`Rows.theta`: the latent box coordinates, z-scored by constants the caller fixes), by its
  `Recipe`: Adam at 1e-3 over every parameter of the flow and the network; each pass in an order
  drawn anew from a generator of the training's own, in batches of 2,048 rows, each batch's gradients
  clipped to a norm of 5; the validation loss after each pass; the learning rate halved after 5
  passes without an improvement of more than 1e-4 since the last improvement or halving, a halving
  counted (`Trained.info["lr_halvings"]`) once a pass has run at its rate, one made after the last
  pass not (`tests/test_hybrid.py::test_lr_halvings_count_only_halvings_a_pass_used`); and a stop
  after 20 passes without an improvement, after 1,000 passes, or at the wall-clock cap (3,300 s by
  default), counted from the call's start, fresh
  rows' making included, and read after each pass, so that a training may run past it by up to a
  pass, a stop there said in a warning record; at the end the best state is put back. The rows are a
  fixed set (`Rows`), read each pass in a new order, or a call that makes each pass's rows, called
  with the pass's place from 0 (fresh rows), the last pass's rows let go before the next pass's are
  asked for, so that the trainer holds no two passes' rows at once; a caller that hands back the
  rows it fitted its scaling on, as the first pass's, still holds them while pass 1's are made. A row
  that is not finite (a frame, its offset, its log scale, a number or a coordinate) is dropped from
  its pass and from the validation, and counted (`Trained.info["dropped"]`: a fixed set's once,
  fresh rows' every pass); a pass or a validation with no finite row is a `ValueError`. Torch's
  and numpy's generators are seeded for the call (`core.rng.seeded`) and put back after it; a training
  repeats itself, bit for bit on the processor, when its network was built alike, the network's first
  weights being drawn when the caller builds it; on the card a training does not repeat bit for bit.
- **The evaluation** (`evaluate`, `log_densities`), on a test's finite rows: each row's held-out log
  density, less the z-scoring's log spread (the sum of the logs of the standard deviations the
  coordinates were divided by); their mean, their median, and the mean's standard error over the
  test's batches, a batch's rows sharing a time scale; and, on every fifth finite row, 500 draws of
  the posterior by default: each parameter's coverage at 0.5, 0.8, 0.9 and 0.95, the share of rows
  whose truth lies within the central interval of that mass; the mean of the coverages' distances
  from their levels; the least coverage at 0.9; and each parameter's narrowing, the draws' standard
  deviation averaged over the rows.
- **The step check** (`step_check`) reads the same parameter rows, simulated at the clock's step and
  at half of it (a `step_divisor` of 2), through the trained network, on the rows finite at both
  steps, and trains a small classifier (two hidden layers of 64, by Adam for 200 passes) on one half
  of the rows to tell the two steps apart, scoring it on the other half, both ways, on the processor.
  It passes when the accuracy is at most 0.5 plus three binomial errors at chance; beside it stands
  the mean log density of the same rows at each step.

## The set simulation call

`core.SBI.set_simulation` simulates the batches a set's trainer reads: for each row of the box's
parameters its design (`core.SBI.design_draws`), the row's recordings at their own lengths and under
their own drives, simulated on the card by the fused simulator's mixed-clock entry
([The fused simulator](#the-fused-simulator), "The mixed clock"), each on the record clock of its
row's time scale, and each reduced on the card to what the trainer reads. The command line's
[sets](command-line.md#sets) family calls it, `sets train` to simulate its rows and `sets infer` to
reduce bench recordings (`reduce_group`), and so do the window's Training, Checks, Inference and
Narrowing round steps through the same stages; it writes no file, and the suites run it
([The representation's card tests](testing.md#the-representations-card-tests)).

- **Prepared once** (`SetSimulator`), for a model of one's own and an experiment of one channel,
  whose family the batches' designs are drawn from. What the model, the box or the units cannot take
  is refused as `simulate_recordings` refuses it, by that call's own helpers and in its order, before
  the card is touched; an entry point the family names that the model does not declare is refused
  under the experiment, as a condition on one is, whether or not the family draws a condition, each
  of its entry points being a track of every recording's drive returned
  (`tests/test_set_simulation.py::test_an_entry_point_of_the_family_the_model_does_not_declare_is_refused`).
  Another number of channels than one, a device that is not a card and a `part_rows` that is not a
  whole number from 1 are each a `ValueError`. The kernel of the mixed-clock entry is built and
  test-launched for every drive layout a batch may launch (none, and up to the most components at one
  entry point that a condition the family draws may hold or one of the experiment's own conditions
  holds, which an experiment made in code may hold past its family's:
  `::test_every_layout_the_experiment_s_own_designs_take_is_launched_when_prepared`) by the card's one
  preparation, which the recordings call and the trainer's call share (`recordings.card_kernel`),
  with no fallback to the processor's copy: a card that cannot run it refuses the call under the
  model. The factors a setting of each kind the family draws on each of its entry points is put into
  the cell's units by, those `drives.component_in_cell_units` multiplies it by, are found then and
  kept: reading the units again for each pack of a batch took about half of a batch's time at 256
  and 1,024 rows. Last the statistics' graphs are made (`GraphedStatistics`), and held until
  `statistics.drop`.
- **The order.** `SetSimulator.simulate` puts every recording of a batch in one order: by its count
  of frames, the longest first; then by its row's stride, the most fine steps a frame first; then by
  row; then by slot. A recording's place in that order is its global index, at which its normals are
  drawn. A batch is one `fused.simulate_mixed` call, cut only by memory into parts of consecutive
  places, each launched at its first place (`row0`), so that no cut changes a recording
  (`::test_a_batch_is_the_same_bit_for_bit_however_memory_cuts_it`, whole and in parts of 7 and of 1
  recording, reading the generic set and reading today's features). Each recording carries its row's
  parameters, channel scale and offset, stride and step: the stride `clock.strides_for` gives the
  frame interval over the row's time scale, over the fine step, and the step that interval over the
  stride, as `clock.rows_clock` takes them; a row whose stride no 64-bit whole number holds is
  refused first ([The fused simulator](#the-fused-simulator), "The guard"); the starts are drawn once
  a batch, a recording each, in the order of their places. The longest recordings come first, so
  that the launch's first blocks hold its longest threads.
- **The drive.** A recording's components are its design's, in its condition's order, each entry
  point's sum divided by its row's scale there (`recordings.entry_scales`), as the recordings call
  drives a recording. They are packed by `fused.pack_drive` once for each run of places that share a
  stride and a count of frames and, within it, for the recordings of each structure of components
  (their kinds, entry points and an exponential's sign, read by its value, in order:
  `::test_an_exponential_is_driven_at_its_own_sign_whatever_its_value`), on that run's clock
  (`MixedClock.run`), each pack padded with empty places to the batch's widest. What a drive is
  refused for on the box is refused as the recordings call refuses it, by a drive at a single time
  on each entry point the batch drives (`drives.entry_drive`), before anything is drawn or launched.
  The drive returned is, at each of the family's entry points in its order, the drive the kernel read
  at each frame, put back into the entry point's own unit (`recordings.into_entry_units`) and over
  its reference amplitude (`reference_amplitudes`: the largest limit, in size, of the amplitude of
  any kind the family draws, 1 for a family that draws none or whose amplitudes are all 0:
  `::test_the_reference_amplitude_is_1_where_the_family_draws_no_amplitude`), so that its numbers
  are of order one; a spontaneous recording's is 0. A design's tones, in hertz, are read in cycles
  per unit of the cell's time
  (`::test_the_drive_returned_is_the_conditions_carrier_at_the_frames`, every kind of component
  among them; `::test_a_tone_is_read_at_its_frequency_in_the_cell_s_time_unit`).
- **The memory.** The kernel's outputs run over a part's longest recording for every recording of
  it, so a part of `n` is counted at `fused.peak_elements(n, 1, 1, entry points, its first
  recording's frames, variables, components=K)`, K the batch's widest drive, and beside it what the
  statistics' graphs hold (`STATISTICS_BYTES`, 2.25 GiB: their pool's free blocks and what a
  length's first run leaves cached, which the budget counts as free though nothing but the graphs can
  use them; torch's peak of reserved memory was 2.11 to 2.19 GiB with every length of the
  development family's grid captured) and what one sub-batch holds while it is copied out of a
  part's outputs or reduced (24 bytes a frame, and 16 for each of the family's entry points, times
  1.25). That is checked against the budget the kernel's own check reads
  (`memory.sim_memory_budget_elements`), read again for each part, and `part_rows`, when given,
  makes no part longer: a part holds as many recordings as the budget holds at its first, and no more
  (`::test_a_part_holds_as_many_recordings_as_the_budget_holds_at_its_first`). The batch's results
  are allocated before anything is drawn, so that a batch whose results the card cannot hold raises
  its out-of-memory error with nothing drawn from the generator
  (`::test_a_batch_whose_results_do_not_fit_raises_before_anything_is_drawn`), and each part's budget
  has them taken off: the free memory the card reports leaves them out by itself, and the memory
  limit, which reads nothing of the card, has their count taken off it
  (`::test_under_the_memory_limit_a_part_leaves_the_batchs_results_their_room`), so that a caller
  holding a batch of many recordings' results keeps within the limit. An out-of-memory error in a
  part is noted in the learned cap and halves it, with a warning record, the halves run again
  (`::test_a_part_whose_launch_runs_out_of_memory_is_halved_and_changes_no_number`); one recording
  that does not fit raises `torch.OutOfMemoryError`
  (`::test_one_recording_that_does_not_fit_raises_out_of_memory`); a batch that completes is one unit
  of work for the cap.
- **The reduction.** A part copies each recording's frames and drive out of its outputs into the
  batch's results, at its place, and lets its outputs go. Each length is reduced a sub-batch of the
  statistics' at a time (`statistics_graphs.sub_batch_rows`), counted from its first place, each
  sub-batch as soon as the part that holds its last recording is simulated, by `reduce_group`, which
  inference reduces an observation's recordings by: the chosen sets' numbers, read off the raw
  recording, its drive and its tones; then the recording normalised (`normalised`, its frames less
  their mean over their population standard deviation, which the trainer's call normalises its
  recordings by too, and which never writes what it is handed:
  `::test_normalised_writes_nothing_it_is_handed`); its offset and log scale; and whether all of
  these are finite (`::test_an_observed_recording_reduces_as_a_simulated_one`, bit for bit;
  `::test_a_recording_that_blows_up_is_marked_and_its_neighbours_kept`). `reduce_group` refuses, as a
  `ValueError` before any number is computed, a drive that is not (n, entry points, frames) float32
  on the recordings' device and tones that are not (n, 2, 2) float64 on it
  (`::test_reduce_group_refuses_a_drive_and_tones_that_are_not_its_inputs`). A sub-batch holds the
  same recordings however memory cuts the batch into parts, so a batch is the same, bit for bit,
  however it is cut, for any set: today's features too, whose numbers depend on the recordings
  computed beside them (`::test_a_batch_is_the_same_bit_for_bit_however_memory_cuts_it`;
  `::test_a_length_reduced_in_several_sub_batches_is_the_same_bit_for_bit`, with parts whose ends
  fall inside sub-batches). An out-of-memory error in a reduction halves its sub-batch, with a
  warning record, and the halves are reduced again, down to one recording, whose error is raised; the
  learned cap is left as it is, since a part's size changes no sub-batch; there the generic set's
  numbers stay the same, bit for bit, and a set whose numbers depend on the recordings beside them
  may differ (`::test_a_reduction_that_runs_out_of_memory_is_halved_and_changes_no_number`). A batch
  comes back as a `SetBatch`, a `SetGroup` for each length, the longest first, every field on the
  card.
- **Its speed.** Measured on 2 December 2026 on the card (an RTX 5070 Ti, quiet) at the development
  family's draws: recordings of its 16 lengths from 1,000 to 10,000 frames, about 17.3 a row and
  4,000 frames each on average, the entrained cell's parameters at time scales drawn log-uniformly
  from 1 to 40 ms, about 11 fine steps a frame; five batches at each size, after a warm-up.

  | rows a batch | a batch | rows a second | the kernel | the reduction | the drive's packing | the rest |
  |---:|---:|---:|---:|---:|---:|---:|
  | 64 | 915 ms | 70 | 28 % | 58 % | 6 % | 7 % |
  | 256 | 1,024 ms | 250 | 28 % | 47 % | 12 % | 13 % |
  | 1,024 | 1,433 ms | 715 | 21 % | 52 % | 12 % | 15 % |
  | 2,048 | 2,032 ms | 1,008 | 16 % | 61 % | 9 % | 14 % |
  | 4,096 | 2,857 ms | 1,434 | 12 % | 67 % | 6 % | 14 % |

  The launch lasts about as long as its longest thread, a recording of 10,000 frames at up to 40
  fine steps a frame: 259 ms at 64 rows, 353 ms at 4,096. The reduction pays a whole sub-batch,
  padded with zeros, for each sub-batch of each length: at 64 rows, 16 sub-batches of 5,120,000 frames
  for 4.4 million frames of recordings, at 4,096 rows about 63 for 287 million. The drive is packed
  in at most about 1,250 calls a batch, one for each run of a stride and a length and each structure
  of components in it. So a batch is best as large as the memory allows.

## The set trainer

`core.SBI.set_training` trains a posterior on rows each a set of recordings (`train_sets`): a row's
parameters drawn from the prior, its design from an experiment's family, its recordings simulated by
the set simulation call ([The set simulation call](#the-set-simulation-call)) and read by the set
encoder ([The set encoder](science.md#the-set-encoder)), and sbi's neural spline flow
(`hybrid_training.FLOW`) conditioned on the encoder's representation. Its fit is kept after every
pass (`core.SBI.set_fit_state`) and its posterior written as a record of its own
(`core.SBI.set_records`). The command line's [sets train](command-line.md#sets-train) calls it,
through the averaged training (`core.SBI.set_average.train_averaged_sets`), and so does the window's
Training step, through the same call; the suites run it
([The representation's card tests](testing.md#the-representations-card-tests)). Every knob is an
argument, and the store's records are the only files it writes.

- **Refused before anything is spent:** a device that is not a card (under the device); a seed out
  of its range; a model that is not one of one's own (under the model); an experiment of another
  model or of more than one channel, a family whose shortest recording the readers chosen cannot
  read (513 frames with the learned part, whose spectrogram's windows of 1,024 frames are padded by
  half a window reflected from the recording; 4 without), a family past the fine-step guard at the
  box's longest time scale, a family whose longest recording so few of the box's time scales let
  run inside the guard that one of the rows of a pass and of the validation would draw its time
  scale 1,000 times over with none inside, with a chance above one in a million (the share counted
  on 65,536 time scales drawn from the box, seeded alike every time: `RowDraws.inside_share`), and
  an experiment that cannot be written as its file (under the experiment); a box whose
  non-dimensional parameters are not the model's (under the bounds); a prior over other parameters
  (under the prior); a taken name; and a kept training that is not there, cannot be resumed or was
  trained otherwise (under the kept training). A knob that is not a number of its kind is refused
  under its own key (the rows of a pass and of the validation, the two frames budgets, the passes
  and the wall-clock budget); a statistic set or a number of one this version does not know, or an
  empty choice of one, under the sets; and a choice with nothing to read, no statistic set's numbers
  and no learned part, under the learned part. When the frames are measured, before any row is
  drawn to train on, a room the memory limit leaves that cannot hold a training batch of the
  family's longest row is refused under the device.
- **Its prior** (`set_records.load_training_prior`). The prior made for the configuration's model
  by this PRISM on the model's own kernel, each parameter under its own name
  (`set_prior.build_set_prior`, which the window's Prior step and the command line's
  [prior](command-line.md#prior) run), its record's body marking that screen: today's loader loads
  it, and refuses one made for another model, or one whose non-dimensional parameters, their order,
  their ends or its log mask are not the box's. A prior without the mark was made by an earlier
  PRISM, today's prior stage among them, which screened a box with today's simulator and handed its
  model the box's columns by their place: it is refused under the prior as one this PRISM cannot
  read (`core.artifacts.earlier`), whatever model it was made for, before anything else is compared.
  The training's identity
  and the posterior's record (its conditioning's `prior`) name the model the prior was made for.
- **A row.** Its parameters are drawn from the prior's latent product
  (`latent_prior_and_transform`): the prior's mixture, in the coordinates it was fitted in, for the
  non-dimensional parameters, and the box's prior of the dimensional ones pulled back through their
  part of the box, as today's training assembles its latent prior; the box's bijection takes them
  to the simulator's parameters (`to_typed`). The flow learns the latent coordinates z-scored by the
  mean and the standard deviation of 65,536 draws made from the seed when the training begins
  (`RowDraws.z_score`). Its design is drawn from the family (`design_draws.draw_designs`), each
  recording at a length of the family's grid. A time scale at which the row's longest recording
  would pass the fine-step guard, or whose frame would hold 2^63 certified steps or more, is drawn
  again from its own marginal until none does, the rest of the row kept, and counted
  (`RowDraws.chunk`; a family whose time scales 1,000 rounds leave past the guard is refused under
  the experiment, a chance the check made before anything is spent keeps below one in a million).
  The share of the box's time scales that would take the family's longest recording past the guard,
  by which drawing again cuts the prior a row of that recording is drawn from, is logged once, as
  the training is prepared. The drives are scaled as the recordings call scales them, by the row's own dimensional
  parameters; the prior record's forcing part is never read.
- **The calls and the batches.** A pass's rows are drawn 64 at a time into a queue. A simulation
  call takes rows from its front while their frames stay within `call_frames`, the rows of a
  training batch at least, and is simulated once, under one pair of keys
  (`training_rows.pass_keys`); its rows are then trained on in their order, in training batches of
  rows whose frames stay within `batch_frames`, a row at least, each batch its own rows' recordings
  of the call (`cut_call`) and one step of the optimiser. A pass ends at its rows, the queue's rest
  dropped (`pass_calls`). A call costs its launches once for all its batches, so a call of many
  batches spends far less a row than a call of one. Before each call is simulated, every call
  before it is let go, its batches with it, and then the card's cached memory: what torch's
  allocator keeps of a call, cut into blocks by its batches' steps, is not found whole by the next
  call's results and launches, which would take more of the card beside it
  (`::test_each_call_is_let_go_and_the_cards_cache_with_it_before_the_next_is_simulated`). The
  designs and the keys come from the training's own generator, seeded from the seed, the
  recordings' starts from a `numpy` generator seeded alike, and the parameters from torch's
  generators, seeded for the call (`core.rng.seeded`).
- **The frames a batch and a call hold** (`measured_frames`), when not given, are measured once, in
  the room the memory limit (`memory.sim_memory_budget_elements`) leaves beside what the set call
  holds beside its parts (`set_simulation.beside_bytes`: the statistics' graphs and a sub-batch's
  reduction). A training batch's step is the encoder's and the flow's forward and backward,
  measured on synthetic recordings of the family's shortest length, where a recording's own part
  (its element, its tags, its row of the flow) weighs most on each frame, read beside one padded as
  far as the encoder pads any of the family's lengths, in whole frames
  (`set_encoder.most_padded`), in one run with it, so that a batch of any lengths, and its runs'
  padding, is counted at most: once to let go what a first call takes for good, then at two sizes,
  as the trainer's call measures its reduction's working memory; their fixed part and share a
  frame, times 1.25, and the batch's copy of its recordings out of its call. A call's results are
  each frame's trace and drive and each recording's numbers and place, counted at the same length.
  The batch is the largest power of two of frames whose step fits `BATCH_SHARE` of the room, and
  the call as many whole batches as the rest of the room holds of a call's results, one at least:
  a call's results are held beside each step of its batches, while its launches, which the set call
  cuts into parts against the memory limit less the results it holds, run with no step held. A row
  longer than a batch is a batch of its own, so the rest is counted beside a batch of the family's
  longest row (`longest_row`: the most recordings a design of the family holds, each of its longest
  length) when that is the longer; a room that cannot hold such a batch, its step, its copy and its
  call's results, is refused under the device, the room and what the row needs said.
  `BATCH_SHARE` is 0.7: a step costs about the same whatever its size (0.16 to 0.21 s from 60 to
  240 rows of the development family, measured when the encoder read a length a launch), and a
  call's launches about the same whatever its rows (0.5
  to 1 s), so a row costs least where the two, each paid once for the rows it serves, are paid
  least often together in the room they share, at a step of about seven tenths of it ("Its cost"
  below gives the splits measured). Both are recorded in the kept fit's settings and in the
  posterior, and a resume reuses them whatever the card's memory reads then, so that it makes the
  calls and the batches of the training that never stopped.
- **The validation.** `validation_rows` rows drawn once, their designs, keys and the seed of their
  starts from a generator of their own (`training_rows.fixed_generator`), cut into calls and each
  call into batches as a pass's are (`split_calls`, `split_batches`), and simulated again every pass
  from the same keys and starts: the same rows in the same calls, read in the same batches, so the
  same bits every pass, whichever sets are read, today's features too, whose numbers depend on the
  recordings reduced beside them.
- **The scaling** (`set_encoder.fit_set_scaling`) is fitted on the first pass's finite recordings:
  the first pass's calls are simulated once for their numbers, every generator put back as it was,
  and then again to train on, the same rows in the same calls, so the same bits.
- **The training.** The flow is built on the representation with no standardisation of it
  (`set_records.build_networks`); the encoder is applied outside the flow, and both are trained
  through the flow's loss by Adam over every parameter of both (the scaling is no parameter). The
  recipe is the hybrid representation's (`SetRecipe`): a learning rate of 1e-3, gradients clipped to
  a norm of 5, the rate halved after 5 passes without an improvement of more than 1e-4 in the
  validation loss since the last improvement or halving, a stop after 20 passes without one, after
  `max_passes` passes, or at the wall-clock cap (21,600 s, six hours), counted over every process that trained
  the fit, each from its start, and read after each pass; the best state is put back at the end,
  with the range the training read as every pass widened it. Each training batch widens that range
  (`SetEncoder.widen`) before its step, and nothing else moves it. A
  recording that is not finite is out of its row's pool and counted; a row with no finite recording
  is left out of the loss and counted, every pass's and the validation's. The training runs with
  cuDNN's deterministic algorithms, put back after it, so that a training resumed from a pass
  repeats the one that never stopped, bit for bit, its range with it.
- **The kept fit.** After every pass the fit is saved, each pass's line said first
  ([The artifact store](#the-artifact-store), "A kept training"): the encoder, the flow, the
  optimiser, the best state, the histories and the counters, and the state of every generator the
  next pass draws from (the training's, the starts', and torch's on the processor and the card). A
  resume (`resume_fit`) is refused, naming the kept training, before anything is built when its
  prior, family, sets, simulator, clock or settings differ from the kept ones, or when the code or
  the libraries have changed (`set_fit_state.kept_set_fits` says why it cannot be resumed). The code
  is what `set_fit_state.SET_FIT_CODE` names, each name's own source digested: every function and
  class of the trainer; the set encoder, the design draws, the set simulation call, the generic
  set, the statistic sets and their graphs, the fused simulator, the module that prints its kernel
  and the record clock, each whole, their helpers and constants with them; and the shared functions
  and classes the trainer's draws, its simulation call, the features it reads and its networks run,
  and those that build a narrowing round's one design from its region's record (the round's
  designs, each recording's condition rebuilt from its own),
  each with the helpers it calls in its own module (the module's docstring says what is left out,
  and why); the one constant the design draws read, each kind of component's settings in their
  order (`experiments.SETTINGS`), is held by value in the family's part. Once the networks are
  built, networks of another shape mark the kept training as one that cannot be resumed; once the
  set simulation call is built, so do a kernel whose source differs from the kept one's, another
  count of kernels, or kernels compiled by another NVRTC, each refused naming what changed (and a
  record that holds no list of its kernels, refused as kept without that record), while
  another driver of the card is warned about and the training goes on. A stop or a failure once a
  pass is kept leaves the kept training, which
  the exception carries as `kept_fit`. A training of an average holds its place there
  (`set_training.Averaging`: the average's name, the count, its number, every training's seed, the
  ids of those finished before it, every training's name and the name asked for) in its kept fit's
  configuration and its posterior's, under
  `averaging`; a kept training is resumed only in the place it was kept in, or as a training of its
  own when it was kept in none, refused under the kept training otherwise. Two of the session's lines are the set trainer's own, since
  it keeps no simulation set: a resume says the pass it starts after and that nothing is read back
  first, and a stop before the first pass was kept says only that no kept training was made.
- **The end.** The element spread (`hybrid.fit_spread`, on each recording's element vector) is
  fitted on the validation set's recordings (`set_records.element_rows`, `fit_element_spread`), the
  posterior's record written, and the kept fit removed. The record's body has the mode `"sets"`; its
  conditioning holds the prior's id and the model it was made for, the experiment's name, frame
  interval, channels and family as its file holds them, the statistic sets with their versions and numbers, whether the learned part is read, the
  encoder's and the flow's shapes, the simulator's version (`fused.SIMULATOR_VERSION`), the record
  clock (`clock.RECORD_CLOCK`) and the step divisor (1), the grid of lengths and the
  representation's width; its transform holds the box, no rotation, and the z-scoring; it is
  amortized, with no truncation; its training block says how the training went (the recipe, the
  seed, the passes, the best loss and the stop, the minutes and each pass's seconds, the frames a
  training batch and a simulation call hold, each pass's batches and the batches each of its calls
  was cut into, the recordings and rows left out, the time scales drawn again, and the kept fit's
  id). Beside the manifest, `set_posterior.pt` (of format 2, `set_records.FORMAT`: the networks'
  states, the encoder's holding the range its training read, the z-scoring and the spread; a file
  of another format is refused under the posterior, naming its format) and `experiment.json` (the
  experiment's file).
- **Its cost.** Measured on 3 December 2026 on the card (an RTX 5070 Ti, quiet), the memory limit at
  6 GiB, on the typed 3D model's development family (recordings of 1 to 10 s at 1 ms, about 17 a row,
  69,500 frames a row on average), the generic set and the learned part read, a stand-in prior; the
  encoder and the flow measured at 165 bytes a frame of recordings of 1,000 frames.
  - Before calls of many batches, a call was one training batch, measured at 16,777,216 frames
    (2^24), about 237 rows. At a pass of 16,384 rows and a validation of 2,048, a row cost 4.6 ms
    to simulate (66 ns a frame: at about 237 rows a call the set simulation call runs at about 250
    rows a second, [The set simulation call](#the-set-simulation-call), "Its speed") and about
    0.9 ms to read and train on; the pass took 100 s with its validation, about 590,000 rows an
    hour, and the scaling's own simulation of the first pass 78 s. Torch's peak was 1.70 GiB
    allocated and 3.60 GiB reserved. At the defaults of that time (a pass of 262,144 rows and a
    validation of 8,192) a pass would have taken about 25 minutes and the first about 21 more for the
    scaling, so the wall-clock cap of that time, 3,300 s, ended a training after its second pass.
    The defaults are now a pass of 32,768 rows, a validation of 4,096 and a cap of six hours, the
    sizes the development training passed its bar at.
  - With calls of many batches, at a pass of 32,768 rows, a validation of 4,096 and two passes, the
    batch was measured at 8,388,608 frames (2^23, about 121 rows) and a call at 234,881,024 (28
    batches' frames, about 3,400 rows, which their lengths cut into 29 batches): ten calls a pass. A
    row cost 0.88 ms to simulate (12.6 ns a frame) and 1.5 ms to read and train on; a pass took 83
    to 88 s with its validation, about 1.38 million rows an hour, and the preparation 35 s, 33 of
    them the scaling's simulation of the first pass. Torch's peak was 3.92 GiB allocated and 5.24
    GiB reserved, the statistics' graphs' pool among it; before the card's cached memory was let go
    before each call, a call of about 5,000 rows had reached 9.55 GiB reserved under the 6 GiB
    limit. At the defaults a pass would take about 11 minutes and the scaling about 4 more, so the
    cap ends a training after its fifth pass. The training step, about 0.18 s a batch, is now most
    of a row's cost.
  - The other splits, measured alike: at 2^22 frames a batch (82 batches a call, about 4,900 rows)
    a row cost 0.83 ms to simulate and 2.7 ms to read and train on, about 940,000 rows an hour; at
    2^24 (one batch a call, as before) 4.6 ms and 0.9 ms, about 560,000 rows an hour, or 590,000
    with the measurement's own readings of the card at each of its 137 calls a pass taken off.
  - Where a step's time goes, measured on 3 December 2026 alike: the card was busy about 32 ms of a
    step's 0.16 s; the rest was the processor issuing its 8,600 launches: the encoder's, reading a
    length at a time (16 a batch), about 1,500 forward, the flow's about 1,600, and the backward
    through both about 5,400. Reading several lengths a launch (`set_encoder.READ_WASTE` 0.4: six
    runs, a recording padded at most 1.36 times, about 6,300 launches a step), the room counting the
    padding, the batch stayed 2^23 frames and a call held 21 batches against 28; a pass of 32,768
    rows took 67 to 69 s against 77 to 79 s, about 1.73 million rows an hour against 1.51 (1.59 and
    1.39 with the validation), three runs of each.

## Memory planning and out-of-memory recovery

The memory planner is `core.SBI.memory`: the budget, the learned cap, the memory limit, the
peak's arithmetic, the test of an out-of-memory error (`is_oom`), a failure in one line
(`short_err`), the release of the cuFFT plans and the allocator's cache (`release_device_memory`)
and the memory lines' cadence. It imports nothing of today's training, so every simulation call,
the window and the command line reach it alone. Today's training's recovery, everything else
here unless named otherwise, is in `core.SBI.pipeline`, which re-imports the planner's names under
the names its own code reads. The settings (`SIM_VRAM_CEILING_GIB`, the batch-retry attempts and
delays, the allocator policy) are in `core/config.py`; the planner's constants (`_SIM_MEM_FRACTION`,
the learned budget's back-off and recovery, `MEM_LOG_EVERY`) are module constants of
`core.SBI.memory`, and `_MIN_SIM_CHUNK` and `_FORCE_BUILD_PEAK_MULTIPLE` of `core.SBI.pipeline`.

- **The planner.** `gen_obs` asks `_max_sim_batch` for the largest batch whose peak fits the budget.
  - The peak is `peak_sim_elements`: the solution buffer and the drive, which live throughout, plus
    the larger of the solver's segment buffer and the kept copy. It is public so the narrowing round's
    memory line reads the same formula.
  - The segment buffer is the largest segment the solver integrates in one go (`largest_segment`):
    the recorded part is cut into segments of at most `CHUNK_LEN` steps, but the settling is one
    segment of `steady_idx + 1` time points however long it is, so the larger of the two, neither
    more than the run's fine points. Counted as `CHUNK_LEN` alone, a settling longer than it (200,000
    steps on a box whose time scales are in seconds, as the boxes of the shipped models SHM and SHM2
    are) would be planned as a smaller buffer than it is. Every place that counts the buffer calls it:
    `peak_sim_elements`, the charge an out-of-memory error teaches the learned cap
    (`_gen_obs_retry`) and a training batch's cost per parameter row (`_per_row`, in
    `gen_training_data`) (`tests/test_memory_planner.py::test_the_settling_counts_as_one_segment`,
    `::test_the_planner_counts_the_largest_segment_of_the_clock` against the record clock's own plan,
    and `tests/test_recordings.py::test_the_settling_counts_as_one_segment` for every box on disk).
  - The budget is `sim_memory_budget_elements`: `config.memory_budget_elements` (the free memory plus
    the allocator's reusable cache, times `_SIM_MEM_FRACTION`, 0.85; a failed reading falls back to a
    small, safe 1 GiB), capped by the learned cap below, then by `vram_ceiling_gib()` when that is
    above 0. The ceiling is `PRISM_VRAM_CEILING_GIB` when it holds a number the planner can plan
    with, else `config.SIM_VRAM_CEILING_GIB`, and is read on every plan. `vram_ceiling_from_text`
    reads the variable for the planner and the window alike: a word, an infinity, a NaN or more GiB
    than can be counted in bytes is no number there, and is passed over with a warning, as the
    window's own field refuses it. The window sets that constant in one
    place, `core/gui/memory_limit.py` (`apply_remembered` as the program starts, `set_memory_limit`
    from Settings, This computer), from the limit remembered for the computer it runs on; the
    command-line tool never assigns it, so it keeps `config.py`'s value (0) and only the variable sets
    it. The screens say what is in force
    from the planner's own answer (`memory_limit_in_force`), so the screen and the run cannot
    disagree, and the limit changes how a batch is split and never what is simulated. How to size
    it is in [The inference settings](window.md#the-inference-settings).
  - A batch that does not fit is split into power-of-two chunks, because the solver specialises on the
    batch width, no smaller than `_MIN_SIM_CHUNK` (256), each writing into one preallocated result.
    When not even a 256-row chunk fits beside the result, the batch runs as asked, and an
    out-of-memory error is left to the ladders below.
    Off CUDA the planner never splits.
- **The learned budget.** On Windows, `torch.cuda.mem_get_info` counts other processes' evictable
  surfaces as free (measured: 15,037 MiB reported against the 5,814 MiB `nvidia-smi` showed), so the
  reading is only an upper bound. `_BUDGET_CAP_ELEMENTS` learns the real ceiling from outcomes:
  - an out-of-memory error at N elements caps the budget at 0.8 N (`budget_note_oom`); the row
    ladder charges it at `_per_row`, the element cost of one row at that batch's geometry;
  - after 32 clean units the cap rises by 10 % (`budget_note_ok`), still clamped by the reading;
  - the credit is per batch: inside `gen_training_data`, which tags its batch
    (`memory.set_batch_tag`), only the batch tail's `budget_note_ok(batch_level=True)` counts, once per completed batch, because a chi batch makes
    1 + K `gen_obs` calls and counting those unwound the back-off in about three batches;
  - the trainer's simulation call credits once a pass, however many its parts, for the same reason,
    as a batch's tail does (`batch_level=True`), so that a pass counts inside a tagged batch too
    (`training_rows.RowSimulator.simulate`; [The hybrid representation](#the-hybrid-representation));
  - it adapts the budget in elements, not the batch width, because whether a batch fits depends on its
    geometry, which the planner already handles; and it is never persisted, because the right cap
    depends on what else is on the card now.
- **The drive's build peak.** `_FORCE_BUILD_PEAK_MULTIPLE` is 4: building a drive holds four
  tensors the size of the one it returns (measured 4.10× on the card). `_per_row` charges it, so an
  out-of-memory error teaches the cap what really failed.
- **The ladders.** Each catches `RuntimeError` alone, so a `WorkerCancelled` passes straight through,
  and re-raises anything that is not an out-of-memory error at once, traceback intact. `is_oom`
  accepts `torch.OutOfMemoryError`, a raw driver `AcceleratorError`, and either wrapped in a
  `SimulationError`.
  - `_gen_obs_retry`, inside `gen_obs`, halves the simulator batch and re-runs it, down to 256 rows;
    a per-row step is halved with its rows.
  - `_rows_with_oom_retry` halves a training batch's rows and re-runs everything for them (the
    spontaneous run, the statistics, every probe). It catches what the simulator-level split cannot
    see: the drive tensors and the stitched result. The halves share the batch's
    (t_scale, T_obs) and its probe set, so together they are the batch that would have been produced,
    apart from how its noise was drawn.
  - `retry_on_oom`, for newer call sites, waits and retries: the Fisher rotation wraps each operating
    point in it (`decorrelate`; there `cudaErrorUnknown` is retryable too, and an exhausted point is
    skipped) and the posterior predictive check each bin (`ppc`).
- **The batch-level retry**, inline in `gen_training_data`, is the outermost: when both halving
  ladders are exhausted it waits and re-runs the whole batch, up to `TRAINING_BATCH_RETRY_ATTEMPTS`
  (3) times, waiting `TRAINING_BATCH_RETRY_DELAYS_S` (15, 60 and 180 s) before each. Tests assert the
  order of its statements on the parsed source, so it stays inline.
- **Restore, then release, then wait.** The retry restores the random streams first, from a snapshot
  taken just before the rows were made: a few KB, served from the allocator's cache while the process
  still holds it. It then hands the cache back (`_release_device_memory`), logs one `[mem]` line, and
  only then waits. Released first, the few KB became a fresh driver request on a contended card, and
  that request killed a run. The restore is best-effort (`_try_rng_restore`): skipping it makes the
  re-run a different, equally valid draw.
- **Notice first, release outside the handler.** Every ladder logs its warning before it releases,
  and releases after the `except` clause has closed, when the failed attempt's tensors are gone.
  `_release_device_memory` never raises: the allocator cache, the cuFFT plan cache and the captured
  graphs are released under separate guards; the planner's own release (`memory.release_device_memory`),
  which empties the allocator's cache last, hands back the plans and the cache alone, since the
  captured graphs are today's solver's. The plan cache and the graphs go first and the
  allocator's cache last, so that what the graph drop lets go is in what it returns: emptied first,
  the dropped graphs' pools stayed reserved until the next capture emptied the cache as it began
  (`torch.cuda.graph` does), and the `[mem]` line, `_we_are_the_holder`, the wait and the retry's
  own allocations that follow a release ran with them still held. It is a few MiB a graph, at most
  eight. A hot loop passes `plans=False, graphs=False`, and the per-batch tail clears the cuFFT plan
  cache but keeps the captured graphs.
- **The rows matter more than the restore point.** Resuming without a restore point draws fresh
  noise from that batch on, a reproducibility loss; a skipped write throws away hours of simulation.
  So a failed per-batch snapshot leaves that batch with no restore point rather than a wrong one
  (`_pending_rng` is paired with its batch index), a failed snapshot at a cadence boundary defers the
  write to the next one, and the rescue write on a cancel or crash commits the completed batches
  without a restore point rather than skipping them.
- **`_we_are_the_holder`.** Waiting helps only when someone else holds the memory. When this process's
  reserved pool is larger than every other process's usage combined, the retry goes straight back to
  the halving ladders instead of sleeping; a run was once found waiting for memory it held itself,
  about 15 GiB. The captured graphs could not have been that memory: the cache holds at most eight,
  whose static buffers come to about 1.7 MB each at 2,048 rows, and even at a generous 20 MB per
  private pool the total is about 174 MB, so the graph cache cannot be the memory a stalled batch
  waits for.
- **WDDM spills into shared memory.** On Windows a batch larger than the card's memory pages into
  shared system memory instead of failing: a 21.67 GiB allocation completed on a 15.92 GiB card,
  9× slower than unpressured. So a slow run is the warning sign, long before any out-of-memory error,
  and the `[mem]` line's peak reserved is what shows it. What does kill a run is a transient, a moment
  when the desktop takes the memory, which is why waiting beats shrinking; the ceiling's value is
  keeping a batch inside the card's own memory.
- **The `[mem]` line** (`_log_memory`) reports peak allocated and peak reserved, then resets both
  peaks: on batch 0, every `PRISM_MEM_LOG_EVERY` batches (its default is under
  [Environment variables](command-line.md#environment-variables)), and after every out-of-memory
  error that reaches the batch-level retry or `retry_on_oom`. Peak reserved against peak allocated
  separates a batch too big for the card from an allocator that cannot hand memory back. It is
  best-effort: a diagnostic must never kill the run.
- **The allocator policy.** `core.config` gives `PYTORCH_CUDA_ALLOC_CONF` an allocator policy when
  it is imported, unless one is exported (the value is under
  [Environment variables](command-line.md#environment-variables)). It recovers about 6 GiB: a
  batch's fine-step count runs from a median of about 40,000 to a 99th percentile of about 283,000,
  and without the policy one large batch carved segments the smaller ones could not reuse. The trap
  in the variable's name is in [Memory and devices](rules-and-traps.md#memory-and-devices).
- **Accepted gaps.**
  - The prior's stability sweep simulates through `Simulator.simulate` directly
    (`core/SBI/Priors/*_prior.py`), so no out-of-memory ladder protects it.
  - The Fisher rotation wraps each feature evaluation in `torch.random.fork_rng`, whose exit restores
    the card's generator state, a device call, while an out-of-memory error unwinds; on a starved card
    that restore can fail, and its error then replaces the out-of-memory traceback.
  - On a resume, copying the stored initial states to the device and restoring the generators run
    before the generation loop's `try`, so a failure there gets no rescue write; nothing has been
    generated yet, so it costs only a restart (`core.SBI.pipeline.gen_training_data`).
