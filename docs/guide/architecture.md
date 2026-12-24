# Architecture

Checked against commit 752323ee.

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
  `cpu_device`, and `named_device`, which turns a device's name into the device), the inputs root and the records root, the folders of a model's inputs, each a
  function of the model's name that reads the folder of every model's when it is called
  (`model_folder`, `bounds_folder`, `cells_folder`, `units_file`, `plans_folder`,
  `experiments_folder`, `model_file`), the place now of an input a record named before every
  model's inputs moved into the model's own folder (`resolve_recorded`), the memory-budget reading
  (`memory_budget_elements`) and the allocator policy; it re-exports `SimConfig`.
- `sim_config.py`: the `SimConfig` data carrier: the box, the observation mode, the indices of its
  parameters by name, Boltzmann's constant in the cell's units and `copy_for_run`.
- `cli.py`: the configuration builder both front ends share (`make_sim_config`), the units file
  found for a model in either format (`resolve_units_file`), the unit conversion factors, and a cell file checked against the configuration in
  use and its values put in (`validate_gt_file`, `load_and_validate_gt`).
- `plans.py`: run plans (`read_plan`, `plan_text`, `Plan`, `PlanRefusal`): the reader of the text
  file of the inference steps' settings at `Resources/Models/<model>/plans/<name>.txt`, strict about
  every line, and its inverse, which reads its own text back before returning it. It imports the
  standard library and `core.refusals` only, so the window can read a plan on its own thread; no
  stage and no part of the command-line tool reads one ([Run plans](recordings.md#run-plans)).
- `experiments.py`: experiment files (`read_experiment`, `experiment_text`, `default_experiment`,
  `Experiment`, `ExperimentRefusal`): what is recorded of a model of one's own and how, at
  `Resources/Models/<model>/experiments/<name>.json`, named by the file's stem: the frame interval,
  the channels, the conditions (each a named sum of components, a carrier of a kind of `SETTINGS` on
  one entry point), the recordings of one observation and the family of designs a training draws
  from, all in physical units, none of which it converts. The reader is strict, as a run plan's is:
  every problem is named by its place in the file (`channels[0].noise`), all of them in one
  `ExperimentRefusal` (field `experiment`), and a value refused is not judged again. A file's model is
  the one whose folder it stands in, unless the caller names another, as an import does of a folder not
  yet in its place. It checks the
  parts against each other (a whole number of frames in every recording, an onset inside every
  recording of its condition, a growing exponential within e^50, the stated design inside its
  family) and leaves what the model can take to the recordings path
  ([An experiment's recordings](#an-experiments-recordings)). The writer reads its own text back
  before returning it. Each channel is a variable an observation may record: a stage records every
  one unless a subset is named when it runs (`subset_of`, the names in the channels' order), and the
  subsets a family's `keep` can draw each hold every channel kept at 1 (`drawn_subsets`). A table of
  bench recordings is an experiment of its own (`bench_experiment`, `Tone`, `BenchRecording`),
  written in the model's `experiments/bench/` folder (`write_bench_experiment`), the same text there
  reused and another refused ([The bench experiment](recordings.md#the-bench-experiment)). It
  imports the standard library and `core.refusals` only, so an experiment can be read before torch
  is imported; of the front ends, the command line's [sets](command-line.md#sets) family reads one,
  and the window's step 1 lists the experiments at the top of the model's folder and reads them, to
  say the family of the one chosen ([The experiment file](recordings.md#the-experiment-file)).
- `runs.py`: the run boundary: `public_entry`, the per-run buffer that becomes `log.txt`, and the
  deferred-cancel sections; sets the `core` logger's level once, at import.
- `refusals.py`: `Refusal`, `PreflightWarning`, the field registry (`FIELDS`) and the rules that
  refuse a bad input before anything is spent, and the fewest and the most trainings an average
  holds (`FEWEST_AVERAGED`, `MOST_TRAININGS`), which the engine, the window and a run plan read;
  it imports only the standard library.
- `rng.py`: the one seeding context (`seeded`) and the seed rule (`require_seed`).
- `logging_root.py`: the one root-logger handler both front ends install, so a library's record is
  shown once and a `core` record is never shown twice.
- `helper_processes.py`: the context a library's shared-out work is called in (`with_streams`), which gives each
  of joblib's helper processes the standard streams a PRISM started with no console has not; it imports only the
  standard library until then, since a helper imports it as it starts.
- `registry.py`: the model registry: the models of your own loaded from the inputs root (each model
  file read in the version-5 form and compiled), and nothing else; what was put there or taken away since,
  read as the window moves (`load_what_came`), a model already registered staying as it was read, with a line
  of `load_errors` where its file can be read no longer; `config.VALID_MODELS` and
  `config.VALID_LABELS` list the models it holds and their labels, empty until it loads them.
- `forcing.py`: the tone builder (`build_nondim_force_tensor`, a sine or a triangle wave), the
  kinds an older model file's per-variable forcing may name and their settings (`FORCE_KINDS`,
  `FORCING_PARAM_NAMES`), which the model file's reader checks such a file against, and the check
  that raises `RuntimeError` on an inferred rescale index (`require_simulator_index`).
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
  `forcing.build_nondim_force_tensor` at a force scale of 1, written once, and runs through the
  settling; a `step`, its amplitude from its onset on, and an
  `exponential`, `amp * exp(sign * (t - onset) / tau)` from its onset on, by itself, each 0 before
  its onset and with no offset (an older model file's per-variable forcing gave a step and an
  exponential an offset each and named the step's onset `t0`; the force builder of `core/forcing.py`
  builds the tones alone). An
  experiment's condition becomes its components through `condition_components`, their settings
  still in the file's physical units, and a component's settings and the model's constants are put
  into the cell's units (`component_in_cell_units`, `constants_in_cell_units`). It reads no
  `t_offset` and no `f_offset` column, and `entry_drive` refuses a box that declares either, field
  `bounds`, when it is handed a component. The window reaches it through its steps on sets of
  recordings (the Training, Checks, Inference and Narrowing round steps), and the command line's
  [sets](command-line.md#sets) family likewise, each through the recordings path
  (`core.SBI.recordings`) and the set modules; so do the suites. The page a model is typed on asks it
  one thing, the unit a drive is given in (`given_in`).

### `core/SBI`

- `memory.py`: the memory planner: the budget a simulation plans against, the cap it learns from
  out-of-memory errors, the memory limit, the peak's arithmetic, and the helpers a simulation call
  recovers with ([Memory planning and out-of-memory recovery](#memory-planning-and-out-of-memory-recovery));
  it imports nothing of the earlier design's training.
- `clock.py`: the record clock, how a simulated cell is put on a recording's frames: `FrameClock`
  (the stride, the recorded step, the transient, the frames and the drive's times),
  its constructor `frame_clock`, and `RECORD_CLOCK`, the name a set training's identity
  carries
  ([The record clock](#the-record-clock)).
- `summaries.py`: `gen_stats`, the hand-made features of spontaneous recordings, in sub-batches the memory
  planner sizes.
- `statistics.py`: the hand-made summary features (groups A to F), their valid flags and `FEATURE_SET_VERSION`.
- `reparam.py`: the bijection between the latent coordinates and the box, the parameters it puts in log
  space, and its inverse kept whole when pickled (`kept_inverse`).
- `derived.py`: whether a box is a tier-1 box, the one that infers temperature in place of the force
  scale (`uses_derived_f_scale`), and why; the force scale itself is derived where a drive is built,
  from the typed model's entry point's declared scale (`core/drives.py`).
- `truncate.py`: a narrowing round's two defaults, the credible mass of its region (`DEFAULT_HPD`) and
  the directions it narrows (`DEFAULT_N_DIRECTIONS`).
- `fit_state.py`: a kept training on disk: its header, its two generations of state, its lock, and
  the digests of the code and the libraries that make up its identity (`code_digests` imports each
  named module as it is named and nothing else, and `canonical` is the form two identities are
  compared in), and the facts a window offers a kept training by: how and when it stopped, its
  processes, its wall time and a failed save (`KeptFit`). Its session (`FitSession`) is the one a
  trainer on sets of recordings keeps its fits through, with that design's identity and its own lines
  of a resume and of a stop before the first pass; `set_fit_state.py` lists the kept trainings.
- `prior_parts.py`: what the store puts a saved prior back together from (the rescale block's prior
  and `ProductPrior`), the prior's fingerprint (`gmm_fingerprint`), a model's log
  box (`log_params_for`); it imports
  nothing of the earlier design's training, so loading a prior loads none of it.
- `recordings.py`: what the set simulation call shares with the set trainer and the inference from
  sets of recordings: the refusals of what a model, a box or units cannot take
  (`refuse_conditions`, `refuse_channel_parameters`, `settling`), the card's one preparation
  (`card_kernel`), each channel's scale and offset (`channel_columns`) and the drive's scales and
  units (`entry_scales`, `into_entry_units`, `drive_at_frames`); it writes nothing
  ([An experiment's recordings](#an-experiments-recordings)).
- `statistic_sets.py`: the named, versioned statistic sets a posterior can read off a batch of one
  channel's recordings, or of a pair of channels' (`StatisticSet`, `SETS`): the generic set's 73
  numbers (`GENERIC`), today's features, groups A to F with their flags (`FEATURES`), and the between
  set, which its own module registers; what a set is given of a batch
  (`SetInput`); a choice of sets, each whole or some of its numbers by name or by group (`choose`,
  `Chosen`); a choice's numbers for a batch (`compute`), each row's its own whatever batch it is
  in; each chosen number's flag (`flags_of`); and how the numbers of recordings of several variables
  are laid out (`Columns`, `columns_of`, the pairs of variables in their order `pairs_of`) and
  computed (`compute_columns`), a set of pairs read on each pair
  ([The hybrid representation](#the-hybrid-representation)).
- `between_set.py`: the between set (`BETWEEN`), a set of pairs: 19 numbers read off a pair of a
  recording's variables, the coherence in 9 bands from Welch's spectra (`spectra`), the
  cross-correlation at 9 lags (`cross_correlation`) and the pair's flag (`compute`)
  ([The between set](science.md#the-between-set) in The science).
- `generic_set.py`: the generic set's code: version 2's 47 numbers off the response alone
  (`version_2`, in two parts, every number but the peak's width and then the width,
  `before_the_width` and `with_the_width`), the 26 driven numbers read at the tones of a driven
  recording's drive (`driven_numbers`), and version 3, the two joined (`version_3`).
- `statistics_graphs.py`: a choice's numbers with the generic set computed on the card a sub-batch at
  a time, each shape's computation captured once as two CUDA graphs and replayed
  (`GraphedStatistics`, `sub_batch_rows`, `widest_bucket`), bit for bit `statistic_sets.compute`'s
  ([The hybrid representation](#the-hybrid-representation)).
- `reduced.py`: what the in-distribution check reads of a recording (`Reduced`), in a module of its
  own that imports nothing of PRISM, so that the check reads it without importing the simulation.
- `training_rows.py`: the keys of a training's passes (`pass_keys`) and the generator a fixed set
  draws from (`fixed_generator`); it simulates nothing, and only the set trainer, the calibration and
  the predictive check import it.
- `design_draws.py`: the designs a training draws, a row a design and a slot a recording
  (`Designs`): each row's drawn from an experiment's family by the caller's generator
  (`draw_designs`), its lengths from a grid over the family's box of lengths (`length_grid`), and
  last the variables it keeps, a mask over the experiment's channels (`Designs.kept`; every tensor
  field a cut of rows, a join and a repeat carry is listed in `DESIGN_FIELDS`); the design of an
  experiment's own recordings, every variable kept unless a subset is named (`designs_of`); and
  what is read of a recording's drive,
  its tones, for the generic set's driven numbers (`Designs.tones`), and each component's tag, for
  the network (`tag_features`). It simulates nothing, and only the set simulation call, the set
  trainer and the inference from sets of recordings import it
  ([Drawing designs from a family](recordings.md#drawing-designs-from-a-family)).
- `set_simulation.py`: the set simulation call (`SetSimulator`): a batch of designs, each row's
  recordings at their own lengths and under their own drives, simulated on the card in one launch of
  the fused simulator's mixed-clock entry, cut only by memory, each recording on the record clock of
  its row's time scale, and reduced on the card a length at a time (`SetBatch`, `SetGroup`); the
  reduction an observation's recordings go through too (`reduce_group`), the normalisation
  (`normalised`), a batch of some variables laid out in the columns of more (`widened`), the
  amplitude a drive is read over
  (`reference_amplitudes`), and what a part is counted at beside its kernel's outputs
  (`beside_bytes`: what the statistics' graphs hold of the card, `STATISTICS_BYTES`, and a
  sub-batch's reduction), which the set trainer counts too. It writes nothing; the command line's
  [sets](command-line.md#sets) family reaches it, and so do the window's steps, through the set
  stages ([The set simulation call](#the-set-simulation-call)).
- `set_encoder.py`: the set encoder (`SetEncoder`), the network that reads a batch's rows of
  recordings as sets: each recording an element, from two convolutional branches over its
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
  of its state; and each chosen number's flag (`flags_of`, the statistic sets'). It writes nothing; the command line's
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
  its entry points, whose prior is screened on its own kernel; each of them with why no training can
  be set up for it (`typed_models`), and those one can (`trainable_models`): a typed model with an
  experiment at the top of its folder that can be used. Whether one can be is asked of the model
  itself (`cannot_use`): the variables it records, the scale each is shown in, which the model must
  hold or one of its bounds files range, and the drives, all in one unit; and the refusal of a training
  whose model's file is not the one PRISM read (`refuse_a_file_changed`). It reads the registry, the
  experiments and the bounds files, and its head imports the standard library alone (the registry and
  the configuration, which import torch, are imported as it is called), so the window's step 1, its
  Prior step and its remembered selections list the models without the set trainer, its records or the
  fused simulator.
- `check_sets.py`: the three sets of recordings a posterior is checked on, made from the experiment it
  was trained for (`made`, for each of `NAMES`); a file of the model's read in a set's place when it
  holds that very set (`read`); whether two sets are the same recordings (`equal`), and which set a
  record was read at (`recorded_at`); the drives an experiment's ranges draw that none of the three is
  driven on (`never_driven`); and where the bar on a posterior's narrowing is judged, and which bar it
  is (`bar_of`, `judged`). It imports no torch, so the experiment page shows
  the sets while the ranges are typed ([The pass rule](science.md#the-pass-rule)).
- `frame_steps.py`: what an experiment's frame interval does to a simulation's steps, and the
  sentences that say so: a time scale too long for a simulation to settle at those frames
  (`longest_time_scale`, `too_slow`), a coarse step (`coarse_step`), and a prior screened at other
  frames than a training records (`screened_at`, `other_interval`). The model page, the steps, the
  command line and a training's log say them in the same words.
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
  over the model's own bounds file in the file's order: the earlier prior stage's sweep, walk, clusters and mixture,
  each knob an argument, each candidate simulated by the fused simulator on a card or its processor
  copy otherwise (`KernelScreen`), on the plain step, with no drive, from the starts the model
  declares, over the earlier screen's horizon at its fine step (`horizon`), and kept when its first
  variable is finite at the horizon's end, which a plain step makes the same as finite at every step;
  a seed draws the whole build. Its record is a `prior` whose body's `stability` marks the screen
  (`"screen": "kernel"`) and the simulator, read back by `store.load_prior`. A bounds file of another
  model's folder is refused under the bounds. The window's Prior step runs it for a typed model, and
  so does the command line's [prior](command-line.md#prior).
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
- `identifiability.py`: the identifiability report's arithmetic, numpy in double precision on the
  processor: each parameter's coordinate, its log where its box's low end is above 0 and itself
  where the box reaches 0 (`logged`, `coordinates`, `physical_from`); a reader's whitening at a
  point (`whitening`), the numbers that do not vary over its replicates dropped and the rest
  whitened by the inverse Cholesky factor of their covariance, shrunk towards its diagonal by
  Schäfer and Strimmer's analytic weight where the replicates do not outnumber them by three
  (`shrunk_covariance`), and otherwise scaled by the square root of (R − W − 2)/(R − 1), for R
  replicates and W numbers kept, so that the inverse of a sample covariance, which overstates the
  precision by the inverse of that factor for Gaussian replicates, is read without that bias
  (`Whitening.factor`), as long as the replicates the whitening is made from are not the ones whose
  differences and spread it whitens, with its relative error, sqrt(2/(R − W − 4)), beside it
  (`Whitening.relative_error`; none for a covariance shrunk, whose reading is biased by a factor
  no reading knows); a number the numbers kept before it explain to a share of 1e-10 of its variance
  (`UNEXPLAINED_FLOOR`), one that repeats another or sums others, left out by a pivoted pass in the
  numbers' order and counted apart from those dropped (`Whitening.repeated`), the factor and its
  error those of the numbers kept; and, where the covariance is taken as it is and each half of the
  replicates outnumbers the numbers kept by five or more, a whitening of each half, each scaled by
  its own factor (`Whitening.halves`). Then the derivatives by central differences under common
  random numbers (`difference_reading`), the Fisher matrix a normal reader's, its mean's part, the
  mean differences' products with the replicates' noise taken off, and its scatter's part, half the
  trace of the covariance's slopes read under the two halves' whitenings, each slope from one
  replicate and the pair of slopes from two distinct replicates, so that neither a replicate's own
  noise nor the whitening's own sampling is squared into it (with no halves, taken as it is or
  shrunk, the scatter is not read and the reading is the mean's part alone with the mean's error,
  `scatter_unread` saying why, since one whitening read twice squares its own sampling into the
  scatter with no honest error); each
  diagonal entry's standard error Hoeffding's unbiased variance of a mean over pairs of distinct
  replicates, beside the whitenings' own sampling, the inverse Wishart's; and by a cloud of offsets
  fitted with an intercept for each replicate, its
  Fisher matrix corrected by the slopes' covariance clustered by replicate, since under common random
  numbers each replicate keeps a slope of its own (`cloud_reading`), with no error, and the mean's
  part alone; and the Fisher matrix, a lower bound on what the reader carries where the higher
  moments of its numbers move, read as
  its eigenvalues, its weakest directions (each component over its parameter's spread: a power of the
  parameter where its coordinate is a log, a linear coefficient of it for `s` and `delta_E`, read as
  they are), and the angles between two spans of directions and between two matrices' weakest one,
  two and three directions (`eigenvalues`, `directions`, `angles`, `weakest_angles`); and a posterior's
  covariance read against its prior's in the same coordinates, its principal directions the
  generalised eigenvectors, narrowest first, each narrowing the square root of its eigenvalue, the
  posterior's spread of that combination over the prior's (`generalised_directions`). It simulates
  nothing and imports no torch.
- `local_map.py`: the blocks the identifiability report simulates with: one point's replicates, rows
  of one set simulation call at one design, every row one parameter set, every call of a point's
  neighbours under the same keys and the same starts (`Common`, `common_numbers`,
  `Replicates`); a call of rows at different parameter sets is refused, since the set simulation
  call orders a call's recordings by their stride before their row and would move replicates
  between places. And the two readers of a simulated batch, a set posterior's representation as
  the calibration reads it (`RepresentationReader`), and the rough statistics laid out slot by
  slot, each recording's numbers, offsets and log scales (`StatisticsReader`), each counting a row
  usable only when every one of its recordings is finite. A replicate keeps its normals at a
  neighbour whose time scale leaves every recording's stride as it was. Then the points: the cells
  of the model's folder that hold the box, each read once, and draws of a prior, or of the box
  drawn uniformly as its bijection places it (`BoxDraws`), each drawn again while it stands within
  the route's farthest step of its box's edge, in its coordinate (a difference's step, or a cloud's
  three spreads of its offsets), or takes the design's longest recording past the simulator's
  fine-step guard (`points_of`; a cell file that does not parse is left out and warned of), and each
  coordinate's spread over 65,536 draws (`coordinate_spread`); the derivatives at a point, every
  reader's from the same calls, by central differences or by a cloud of offsets, a replicate left
  out of every reading when any reader cannot use it, or reads a number of it that is not finite, in
  any call, with the stride each call ran at, and each reading taken again over the first and the
  last half of the replicates, under the same whitening, for its noise angles (`derivatives`; a
  reader whose whitening keeps no number leaves its point unread, `NotRead`).
  Each reader is whitened by the point's own call, made at the point under
  common numbers of its own, drawn after the steps': whitened by the steps' own replicates, a
  parameter that moves only the replicates' noise (a time scale, a scale, a temperature) would have
  its differences move along the replicates the whitening was made from, the noise taken off its
  information would read as the inverse-Wishart factor times itself, and the rest would count as
  information. Each point's record says which call it was whitened by (`whitening_call`).
  Differences are the default, since a cloud counts the curvature of the
  response, which a call's replicates share, as information and so overstates what is learned of a
  parameter learned weakly; and the two public stages, the
  local map of a set posterior at a design, read by each member's representation, and the rough
  report of an experiment, read by the statistics before any training (`map_sets`, `rough_sets`),
  each written as a diagnostic of the sets of recordings, of its variant `local map` or
  `rough report`, with each point's Fisher matrix and its parts from the mean and from the scatter,
  the halves' freedoms the scatter was read under or why it was not, each parameter's information
  beside its parts, its standard error and the noise taken off it, the numbers left out for
  repeating others, its eigenvalues, weakest directions and noise angles, the parameters whose step
  changed a stride, and the angles between the points' weakest directions; a record with a reading
  of the mean's part alone carries a limit saying so (`CLOUD_LIMIT` by a cloud, `NO_HALVES_LIMIT`
  where a whitening had no halves). The command line's
  [identifiability](command-line.md#identifiability) family reaches them, and so does the window: the
  map through the Checks step's report page, the rough report through step 1's.
- `set_report.py`: the trained identifiability report of a set posterior (`report_sets`), a
  diagnostic of the sets of recordings of its variant `identifiability report`. At each design named
  (the pass rule's three by default, read by `set_pass_rule.read_design`; a narrowed posterior's
  round's alone) and each subset of the posterior's variables, the whole set first, the posterior is
  read as its calibration reads it, through `set_calibration.simulated_observations`,
  `read_observations` and `ranked_results` at the calibration's own check name, seed and sizes, so
  that each parameter's narrowing and coverage are the calibration's to the bit; a subset its
  training never drew (`experiments.drawn_subsets`; a narrowed posterior's round drew its
  observation's variables alone) is listed not readable and nothing is simulated for it. The ranking shows every batch of
  draws to a hook (`ranked`'s `each`), which gathers each observation's draws' mean and covariance in
  the identifiability report's coordinates (`Moments`); their mean covariance against the covariance
  of 65,536 truths drawn as the observations are gives the principal directions, and that covariance
  each parameter's spread, recorded beside which are read in their logs, as a map's record holds it
  (a design whose truths are spread otherwise holds its own). The log ratio at
  each truth is the flow's log density, put into the latent coordinates by the log of the posterior's
  spread, less the prior's (`prior_log_density`: the latent prior's, a narrowed posterior's region's
  less the log of the share it keeps, less the log of the share whose time scale keeps the design's
  longest recording inside the fine-step guard, both measured from a fixed seed); how often the
  training drew such a design is read from 100,000 designs of its family, drawn once a report
  (`drawn_share`; a narrowed posterior's share is its round's, 1). Given a threshold, the claims that
  a variable is needed for a parameter, and the variables and parameters that cannot be judged, are
  pure functions of the narrowings (`needed_claims`, `confirmations`; a narrowed posterior, read with
  its round's variables alone, makes none), each claim read
  again with a posterior trained without that variable, from the same prior and on the posterior's
  experiment with that variable alone taken out, checked before anything is simulated. The record
  names each confirming posterior among its parents, and writes its limits word for word (`LIMITS`).
  The command line's [identifiability report](command-line.md#identifiability-report) reaches it, and
  so does the Checks step's report page.
- `hybrid.py`: what the set encoder keeps of the hybrid representation: the scaling's type
  (`Scaling`), the convolutions its learned branches are built of (`convolutions`), the flat input
  of a recording's reduced rows (`pack`), and the in-distribution check (`Spread`, `fit_spread`,
  `distances`, `excursions`).
- `hybrid_training.py`: the flow a set posterior is trained with (`FLOW`, sbi's neural spline flow)
  and its building on an embedding handed in (`build_flow`, which `set_records.build_networks` calls).
- `Priors/prior.py`: `Prior`, the stability-screened prior: a global census of the box, a random
  walk inside the box that densifies it (`_walk`, shared by every model), HDBSCAN, then a Gaussian
  mixture (`construct_prior`).
- `Priors/user_prior.py`: the sweep and walk for a model of one's own (`UserPrior`), which
  simulates nothing itself: each candidate is judged by the screen it is handed (`finite`), its
  columns put in the model's own order by name when the box lists them in another; and
  `drawn_inits`, a user model's starts wherever one is made: each a number, or drawn from its range.
- `Priors/log_uniform.py`: a log-uniform distribution that sbi's `MultipleIndependent` can move
  between devices.
- `Priors/Scaling Priors/scaling_prior.py`: the rescale block's prior, uniform or log-uniform per
  parameter.
- `Priors/Product Prior/product_prior.py`: `ProductPrior`, the ND prior and the rescale prior as one
  distribution.

### `core/Solvers` and `core/Models`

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
  ([The fused simulator](#the-fused-simulator)).
- `Solvers/cpu_kernel.py`: the fused simulator's kernel on the processor: the card's kernel's text
  compiled by Zig's C compiler, which the `ziglang` package ships, loaded with ctypes and run over the
  processor's cores (`build`, `simulate`), in a folder of the process's own under the system's
  temporary folder; `available` asks whether the compiler runs, and every failure to build or load a
  copy is a `CompileError`.
- `Models/user_model.py`: a user model: its texts compiled with sympy (`parse_user_model`) into a
  `CompiledUserModel`: the variables' drifts and noise strengths, the named intermediates they read,
  the entry points (`EntryPoint`, each with its unit, its scale and its derived scale, whose
  dimension is checked against the unit through `core.Helpers.units`) and the constants, with one
  drive channel per entry point, read where the drifts name it, or, for a model that declares none,
  one per variable added after its drift; whether it admits the corrected step
  (`self_dependent_noise`, read through the intermediates); and `compile_channel`, which compiles
  an experiment's recorded channel, an expression that may name the model's variables,
  intermediates and parameters and no other name but the functions and `pi` (an entry point, a
  constant, `x_scale` or `t_scale` is refused, field `experiment`), into a function of a whole
  trajectory, `(rows, variables, frames)`, and its rows' parameters, which computes only the
  intermediates the channel needs and returns `(rows, frames)`; and `compile_expression`, one
  expression compiled into the same closures over a list of names.
- `Models/cuda_model.py`: a model of one's own printed as C in single precision, for the fused
  simulator: its drifts, noise amplitudes, intermediates and recorded channels as two functions
  (`model_source`, through the printer `print_c`), in the arithmetic of the plain stepping,
  one text that compiles both for the card and for the processor after a prelude of the target's
  own (`CARD_PRELUDE` is the card's).
- `Models/stepping.py`: the plain stepping of a model of one's own, the fused simulator's reference:
  its expressions, in the forms the printer prints, compiled as closures and evaluated in eager
  torch (`evaluate`: the intermediates, drifts, noise strengths and amplitudes at a point), and
  stepped one fine step at a time on unit normals handed in, in the kernel's order of operations
  (`step`, and `integrate` for a whole path, `(rows, variables, steps + 1)`), the step one value or
  one for each row, in the state's dtype. The corrected step asked of a model whose noise names its
  own variable is a `ValueError`, as the kernel's build refuses it. The kernel's suites hold the
  kernel to it, and the trial of a model typed in the window runs on it
  (`core.Helpers.model_draft`): 100 plain steps in double precision on seeded normals, at each
  reading of a sound model and again before its save.

### `core/artifacts`

- `__init__.py`: the package's public names, re-exported from the modules below.
- `store.py`: `ArtifactStore`, `ArtifactWriter`, the loaders, `Accept`, `KIND_DIRS` and the default
  store (`default_store`, `use_store`, `resolve_store`).
- `manifest.py`: the manifest's schema: the header keys, each kind's body keys, `validate`, and the
  config block.
- `provenance.py`: who made a record and from what: git, package versions, input files and their
  hashes.
- `copies.py`: the copies a record keeps of the files it was made from (`keep`, each under the name
  `names_for` gives it), which of them are changed or gone since (`changed`), and what they are for: whether
  the model of a prior or a posterior is another one now (`another_model`), the refusal of one whose model
  is, as it is loaded (`refuse_another_model`) and as a run is handed it (`refuse_in_use`)
  ([The artifact store](#the-artifact-store)).
- `earlier.py`: records made by an earlier PRISM: the one sentence every refusal of one ends in
  (`EARLIER_PRISM`, given by `refused_as_earlier` under the field that names the record), and the
  test that tells one by its marks (`is_earlier`), never by a model's name: a prior whose body's
  `stability` does not mark its model's own kernel's screen (`"screen": "kernel"`); a posterior or an
  observation whose body's mode is not `"sets"`; a calibration or a diagnostic whose body's results'
  mode is not `"sets"`; and a record of any kind (an inference and a kept training carry no mark of
  their own) one of whose parents is of an earlier PRISM. It imports nothing but the refusal, so that
  any front end and any stage may ask it; the store's `made_earlier` hands each record its parents,
  read from the store, and theirs in turn, and the loaders, Records and `artifacts show` ask it, as do
  the Prior step and the window's remembered prior.
- `report.py`: the two text renderers, a record's manifest (`render_manifest`) and its lineage
  (`render_lineage`).
- `used.py`: what used a model: the priors, the posteriors and the kept trainings whose record names
  it, the newest first (`Use`, `records_of_model`, and `records_by_model` for every model at once). A
  record an earlier PRISM made is no use, and one made with other equations or units than the model has now
  is told apart, since it cannot be used with it (`Use.otherwise`). Your own
  models counts by it, and the page a model is typed on opens a used model closed by it. And what used
  an experiment (`records_of_experiment`), which the page an experiment is typed on opens it closed by:
  the posteriors whose own copy of their experiment is the one asked about, an average asked through its
  trainings; and the kept trainings, which hold their experiment's ranges and no more, told by those
  (`Use.by_ranges`). It reads each manifest once for an answer, and the posteriors' copies of their
  experiments.

### `core/tool`

- `__init__.py`: `build_parser` and `main`: parse, choose the store root, run one handler, turn the
  outcome into an exit code.
- `prior.py`: `prior`, a typed model's prior built on its own kernel (`set_prior.build_set_prior`).
- `sets.py`: the `sets` family: training and inferring on sets of recordings.
- `identifiability.py`: the `identifiability` family: the trained report of a set posterior, the local
  map and the rough report.
- `browse.py`: the `artifacts` family: read, annotate and tidy the store.
- `config_args.py`: the shared flag groups, the configuration builder (`make_cfg`), `knobs`, the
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
  is for, the newest records and the latest runs; and, while PRISM holds no model, the two ways to one
  (`widgets/ways_in.py`), what stands among the models that it cannot read, and the way to a first
  result.
- `screens/inference_screen.py`: Parameter inference: six steps over one shared `SbiSession`, each a
  page of its own, and the step gates (`refresh_gates`). It owns what the six pages share: the one way
  a record comes into use (`take_prior`, `take_posterior`, `take_observation`; `new_draft` replaces
  the session), which choices are changed and not applied (`pending`), the plan in use (`take_plan`), the chain of loads (`load_chain`), the offers a reopened window makes (`read_offers`,
  `resume_kept`, `resume_set`, `resume_round`) and Home's "Continue with these"
  (`continue_with`).
- `screens/artifact_screen.py`: the part Records, over `core.artifacts`.
- `screens/models_screen.py`: Your own models: the list of the models typed or imported, each with what
  it holds and what used it, its import and its delete, over the page a model is typed on and the page
  an experiment is typed on, one page of the three at a time. It asks before another model or
  experiment takes a page where something was typed and not saved (each page's `unsaved`), and says what
  is not saved to the window as it closes (`unsaved`).
- `screens/typed_page.py`: what those two pages share (`TypedPage`): each holds what is typed as a
  draft, hands a copy of it to a thread of its own a moment after the last key, drops a reading that was
  overtaken, and shows what the reading found, each error under its row and in the list before the save;
  a save reads the page as it stands at the press, and none is made while a run is live.
- `screens/model_builder_screen.py`: the page a model is typed on (`ModelBuilderScreen`), over a
  `model_draft.Draft`. A used model opens closed, with **Save a copy…** and **Add ranges…**.
- `screens/experiment_screen.py`: the page an experiment is typed on (`ExperimentScreen`), over an
  `experiment_draft.ExperimentDraft`, with the sets of recordings its ranges might draw and those its
  training will be checked on beside what is typed. Your own models and step 1 open it. An experiment a
  training was made for opens closed, with **Save a copy…**.
- `screens/experiment_rows.py`: the rows of that page: a variable that is recorded, a drive of the
  usual set, a range, and the sets drawn beside them.
- `screens/model_rows.py`: the rows of that page and its two tables of numbers: a variable, a named
  expression, a drive, a constant, and a parameter's or a scale's numbers.
- `screens/settings_screen.py`: Settings: the appearance, and This computer: the memory limit and
  the keep-awake switch, each remembered for this computer (`memory_limit.py`), with the free
  graphics-card memory read on request and what the last run on this computer ran with.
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
  Training step's list presses for an averaged training's and the Narrowing round step's for a
  round's, each refusing the other's, so that the run stands on its own step's page.
- `panels/inference/config_tab.py`: step 1, Model and options: the model, its options, the units
  (the model's file, units typed, or a units file of any folder) and the plan row; and, from the
  button under the experiment, the rough report's page in the form's place, read from files and
  records, whose press dispatches `local_map.rough_sets` with no prior.
- `panels/inference/rough_page.py`: the rough report's page (`RoughPage`): the bounds file, the
  variables, the points and the draws, and the latest rough report of the experiment and the bounds
  file it stands at. It reads nothing and starts nothing: step 1 hands it what it offers.
- `panels/inference/prior_tab.py`: step 2, Prior, in two views (a saved prior; a new one), which builds
  the configuration as it reads (`configuration_on`, which step 1's rough report makes its own by);
  for a typed model it lists the model's own bounds files, builds its
  prior on its own kernel (`set_prior.build_set_prior`) and reads the prior in use, built or saved, by
  `set_records.load_training_prior`, a saved one an earlier PRISM made said so and not loaded
  (`core.artifacts.earlier`), importing the set path only as such a build or load runs. For a model
  step 1 holds that is no longer in PRISM, it says so and builds and loads nothing.
- `panels/inference/posterior_tab.py`: step 3, Training, in two views (a training; a saved
  posterior): the form of an averaged training on sets of recordings, which dispatches
  `set_average.train_averaged_sets`, the list of kept trainings and of averages to continue, the
  table of the model's set posteriors with what the pass rule said of each, the load of one by
  `set_records.load_set_posterior`, and the average of saved trainings (`set_average.average_sets`),
  importing the set path only as such a run starts. For a model step 1 holds that is no longer in PRISM, it
  says so and trains and loads nothing.
- `panels/inference/validate_tab.py`: step 4, Checks (`ValidatePanel`), the checks of a posterior
  trained on sets of recordings: the pass rule's headline over a block for each of its three sets
  (side by side while the width holds them, one above another when it does not; a narrowed
  posterior's round design in a block of its own), the table of the checks that inform and the
  tool, a design's result page in the step's place, and the starts of the checks: each press hands
  its stage the session's configuration and dispatches it (`set_pass_rule.pass_rule_sets`,
  `set_checks.step_check_sets` and `input_use_sets`, `set_training.time_sets` at the Training
  step's settings, or `check_scratch.set_card_check`), importing the set path only as such a run
  starts, or to read each design as the checks of the posterior in use read it
  (`set_pass_rule.read_design`: the set made from the posterior's own experiment, or the file that
  holds that set).
  Under that table, "What the data can tell" opens the report's page in the step's place, whose two
  presses dispatch `set_report.report_sets` and `local_map.map_sets`. A
  check's press of the posterior remembers it, for the Training step's list and Home's "Continue
  with these".
- `panels/inference/check_page.py`: a design's block and its result page: for a posterior of several
  variables a line for each set of them the design was decided for, the calibration's coverage
  at four levels and the narrowing of each parameter, the floor, the predictive check with its
  references and its figures. Made inside the step's page, out of sight until opened, and reading
  nothing.
- `panels/inference/report_page.py`: the identifiability report's page (`ReportPage`): the report's
  designs, its threshold and, for each variable the training left out of some designs, a posterior to
  confirm; the map's points, draws and design; and the latest
  report and map of the posterior in use. It reads nothing and starts nothing: the step hands it what
  it offers (`Offered`), and a choice a change of the posterior puts back is said on it. The points'
  rows and their rules, which the rough report's page shares, are here.
- `panels/inference/check_forms.py`: the step's two sizes (the step check's observations at each
  step and the input use's held-out rows), read through the rules their stages apply again, what a
  press hands its stage by the stage's own argument names, and the run a press starts.
- `panels/inference/check_results.py`: a check's result as a widget, from its record's manifest and
  its folder, or from its run in the history: the verdict, the table and the figures, each captioned
  in the window's words.
- `panels/inference/infer_tab.py`: step 5, Inference, of a posterior trained on sets of recordings,
  in two modes: your recordings, the table of `widgets/recording_groups.py`, whose drives it writes
  as a bench experiment under the observation's name before it dispatches
  `set_inference.infer_sets`; or a simulated cell at one of the pass rule's designs, each read as
  the checks read it (`set_pass_rule.read_design`), by `infer_cell_sets`. With a posterior of
  several variables it asks which of them the recordings record, and hands those to either run. Once
  the run has ended it says the result: each parameter's range, each recording inside or outside
  what the training saw, the variables the observation records where its experiment has several, the
  next steps, and beneath them the observation's predictive check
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
  axis, an averaged training's strips and passes, and its messages, read from its lines and progress
  rows with no window and no thread;
  what the page knows of a run (`RunSpec`) and what the shell reads of it (`RunStatus`).
- `run/readings.py`: the one table of the engine's lines the run's page reads, each matched on its
  whole shape, and the window's own sentence for each warning and error it can say.
- `run/view.py`: the run's page (`RunView`), drawn from the run's model, with its stop button.
- `run/questions.py`: what a stop and a close ask, the question of keeping a training a stop kept,
  and the reason Windows is given not to end the session while a run is live.
- `run/ends.py`: how a run ended, in words, the rail's foot in each state of a run, and the sentence
  that says what the last run on this computer ran with and whether it ran out of memory.
- `run/retry.py`: a failure as the run's page says it, and the window's tries after the card ran out
  of memory.
- `run/loss.py`: a training's validation loss by pass, its best pass ringed and an earlier training's
  best a dotted line, drawn by the window itself from its pass records.
- `run/history.py`: a run's history file, `<run id>.json` in the folder `runs` beside the settings
  file, written whole, by the window alone, and its readers: the last run on this computer, how long the
  last finished run of a kind took, and every run the offers read.
  Every reader passes over a file it cannot read, and a training's or a narrowing round's file of the
  design before sets of recordings, which holds no `sets` entry.
- `run/textfile.py`: a run's dated text file, `<run id>.txt` beside it: every finished line the run
  writes, stamped, as it is written.
- `chain.py`: the six steps' rules, with no widget: what each holds or waits for, the step in hand,
  and Home's next step, with the sentence that names what was in use last time.
- `outdated.py`: what a step holds that can no longer be gone on from, because its model is gone, has
  other units, or has other equations than a prior or a posterior in use was made with (`read`), with the
  words the rail, Home and "Before you start" say it in, the same on all six steps. It compares as the refusals of
  `core/artifacts/copies.py` do, before a press rather than at one.
- `keys.py`: the window's places and keys as tables, with no widget: the parts in the rail's order,
  the six steps, and the keys that open each.
- `session.py`: `SbiSession` and `ConfigDraft`, what the six inference steps share, and the statistic
  sets step 1 opens at for an experiment of one variable or of several (`usual_sets`).
- `step_facts.py`: what a step says before it starts, as values with no widget and no engine: a fact
  (a marker with its lead word and sentence, blocking or not), the order facts stand in, the reason
  beside the main button, where a field's value came from, how long something takes, and the words
  of each step's facts. A fact that blocks and a marker that says it does not agree are refused as
  the fact is made.
- `check_catalogue.py`: what each check of a set posterior is, as values: its key and place, its
  name and sentence, its group and role, the words of its buttons and the kind of record it writes. It and the next two import no toolkit, no torch and no engine setting.
- `check_lineage.py`: which records count for what is in use (matched by id, never by name; the
  newest that counts decides; of the identifiability report, the local map and the rough report, the
  newest whose experiments, a report's confirming posteriors' among them, and bounds file, hold what
  they held when it was made, or were not looked at since, which it then says, and no rough report
  whose points were drawn from a prior), the cells
  whose files no longer hold what a map's points were read at (`cells_since`), the state each
  check's row of a set posterior reads and the headline over its designs; with the one reading of the
  disk the screen makes.
- `check_readings.py`: how a check's record is read, by rules that live here, each number a named
  constant: the marker each state is drawn with, and of a set posterior's checks: each design's figures
  of the pass rule, the records of the checks that inform, and what a stop of the pass rule or of the
  card test keeps.
- `set_readings.py`: how the Training step reads a posterior trained on sets of recordings, with no
  toolkit and no torch: its kind (one training, an average of several, narrowed), the experiment it
  was trained for, its place in an average, the window's built-in sizes of a training, and what the
  pass rule says of it at each design: the newest reading at full size of the recordings that design
  holds now, under whatever name it was read (a narrowed posterior's round design alone decides).
- `check_scratch.py`: the temporary store of the card test of sets of recordings, the check that
  keeps nothing but its result, made for the one run and removed however it ends, so that the
  process's store is never swapped and nothing the test makes reaches the records in use.
- `plans.py`: plans in the window: a model's plans listed, one read with the checks its reader
  cannot make (the bounds file and the experiment are in the model's folders, the units resolve, the
  statistic sets are known and can read the experiment's recordings), one saved, the forms of
  every step filled from one, and the origin of each field's value. The folder is handed in, so a
  test never lists or writes the real one.
- `remembered.py`: where the rebuilt steps and Settings' This computer write what they remember (each write reaches
  the settings file at once), and the picks Home offers to continue with, each left out when it can
  no longer be found as it was used.
- `memory_limit.py`: the memory limit and the keep-awake wish, each stored under this computer's
  name; the one module that assigns `config.SIM_VRAM_CEILING_GIB`, and the planner's own answer to
  what is in force.
- `continuing.py`: what a reopened window can offer, from the run history and the kept trainings on
  sets of recordings, with no toolkit, no engine and no reading of its own: Resume for a kept training
  on sets of recordings, named by which training of how many it is, Continue for an average begun and
  not finished; and Resume for a kept narrowing round on sets of recordings, with a sentence of what it trains around, or,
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
- `file_chooser.py`: the one place PRISM's own code opens a chooser, for a file (`choose_file`) or a
  folder (`choose_folder`).
- `recycle_bin.py`: the one place PRISM's own code moves anything to the Recycle Bin
  (`move_to_recycle_bin`).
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
- `widgets/ways_in.py`: the two ways to give PRISM a model, as Home and step 1 offer them while it holds
  none: **Type a model** and **Import a model…**, each with its sentence.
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
- `widgets/result_region.py`: what a page says after its run: a verdict, sentences, a ruled table,
  captioned pictures, lines to copy and up to two next-step buttons that carry what the step they
  open is to take. Hidden while it holds nothing.
- `widgets/ruled.py`: a block with a ruled line along its top or bottom edge, and the section heading
  built on it.
- `widgets/time_axis.py`: a run's time axis, as plain numbers, the widget that paints them and the
  line of words under it.
- `widgets/member_strips.py`: the strips of an averaged training's run page, one a training and the
  averaging last, with the line above them that says where the whole run stands.
- `widgets/choice.py`: the drop-down of the look, as wide as its longest item up to a cap, with its hint
  drawn in the palette's hint colour.
- `widgets/artifact_picker.py`: the input-file picker (`ArtifactPicker`) and its store twin
  (`StorePicker`).
- `widgets/tick_list.py`: a list of tick boxes as one field of a form (`TickList`): what it offers is
  listed again without losing what a person ticked, what was left unticked is kept past the list it
  stood in, and it says which ticked ones are gone.
- `widgets/identifiability_view.py`: a record of the identifiability report, the local map or the
  rough report as tables and sentences (`IdentifiabilityView`), read from its results alone; what a
  record could not read is said, never shown as a number, what makes a figure read otherwise than it
  looks is said beside it, and the limits the record holds stand behind a link.
- `widgets/recording_groups.py`: step 5's table of recordings grouped by drive: the spontaneous
  recordings, then a group a drive of one tone or two, each file with its frame interval, numbered in
  the order made; what it holds as typed, what it is remembered by (never an amplitude or a frame
  interval), and the rows of the bench experiment it is written as, each file's frames counted as an
  inference reads them for as many variables as the recordings record; and under a `.csv` of several
  columns, which are read as which variable, as a warning where they may hold another.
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
- `widgets/param_grid.py`: the grid for typing a prior's bounds by hand.
- `widgets/labeled_inputs.py`: the typed numeric fields and file pickers.
- `widgets/help_badge.py`: the "?" badge beside a setting.
- `widgets/field_row.py`: labelled fields in one row.
- `widgets/forms.py`: the one place a form layout is built.
- `widgets/adaptive_stack.py`: a stacked widget sized to the visible page, not the tallest.

### `core/Helpers`

- `file_manager.py`: parsing the bounds, cell and units files (`parse_bounds_file`,
  `parse_values_file`, `parse_units_file`; a model file is `model_store`'s): the text format here, JSON
  handed to `input_files`; atomic saves; listing an input folder; the prior's mixture on disk.
- `helpers.py`: `rescale`, and `get_even_ids`, the segment boundaries.
- `input_files.py`: the bounds, cell and units files as JSON: the strict readers (`read_json_bounds`,
  `read_json_values`, `read_json_units`), which give what the text readers give; the texts PRISM writes
  (`bounds_text`, `cell_text`, `units_text`), each held to the reader's own rules and ending with
  `written_by_prism`, a digest of the rest; the refusal of a name that stands in both formats
  (`refuse_two_formats`, `named`); and which file PRISM may write over (`may_write`: one that is its own
  by that digest, or that holds the same values). It imports the standard library and
  `core.refusals` only, but for the text readers, where it compares a file with another.
- `labels.py`: the symbols and unit annotations of plots and the window.
- `model_draft.py`: a model as the page it is typed on holds it, with no window (`Draft`, its numbers
  None while blank): opened from its files (`open_draft`, `with_ranges`), read and judged
  (`read_draft`, which gives a `Reading`: the parameters and scales found, a proposal for each number
  nobody gave, and the lines said before a save, each error with its row) and saved (`save_draft`); and
  whether anything was typed since it was opened or saved (`has_changed`).
  What a save may change, what a copy takes, and what holds the units are decided here. It asks
  `core.drives` in what unit a run reads a drive, and simulates none.
- `experiment_draft.py`: an experiment as the page it is typed on holds it, with no window
  (`ExperimentDraft`): opened from its file (`open_experiment`) or begun (`new_experiment`), its ranges
  proposed from the usual set (`proposed_ranges`), read and judged with the sets a training might draw
  and those it is checked on (`read_experiment_draft`), and saved as one file
  (`save_experiment_draft`). What stays as it is, and which file a save may write over, are decided
  here.
- `model_import.py`: a model's folder brought in: `read_folder` reads alone and says what would come in
  and what would not, each with why, and `import_folder` copies it, each file held to the digest it was
  read with, into a folder beside its place that is then renamed, whole or not at all.
- `model_store.py`: the model file of a user model: the strict reader of version 5
  (`_check_version_5`) and of version 4 (`_check_version_4`), the check of a version-1-to-3 file by the
  rules it always met, the migrations in memory (`to_version_4`, `to_version_5`), the compile of a
  loaded file (`compile_model`), why a run could not use a bounds file with a model (`bounds_trouble`),
  the save (`save_user_model`), which writes version 5 with a bounds file, a cell and a units
  file, the model file last, and puts every file back when a write fails (`write_all`), and the delete
  (`delete_user_model`), which hands the whole folder to what it is given, the window's Recycle Bin, and
  looks at the folder afterwards to say what became of it.
- `units.py`: physical dimensions and the cell's units, through pint (`config.unit_registry()`):
  `dimension` and `expression_dimension`, with which the compiler checks a derived scale against its
  entry point's unit, and `cell_unit` and `to_cell`, which put a physical value into the cell's units
  by its dimension, from the units file's tokens (a mass as force × time² / length, a temperature in
  kelvin, a frequency per cell time, from the time token, as `SimConfig.freq_si_to_cell` takes it);
  units that cannot express a value are refused, field `units`.
- `visualizers.py`: `save_figure`, the one saver of a figure, and the prior's corner plot
  (`visualize_dist`).

### A note

- **Re-exports.** `core/config.py` re-exports `SimConfig`, and `inference_tabs.py` re-exports the
  pages' names, because consumers and tests read them there. Deleting one fails loudly, with one
  exception: Help reads `core/gui/panels/inference_tabs.py`'s `HELP` by string path and skips it when
  it is absent.

## Stages and compositions

**The flow of the earlier design.** Its stages (a prior, a training over a simulation cache with an
optional Fisher rotation, a calibration, an inference from one observation and a narrowing round)
went with its training engine, `core/orchestrator.py` and `core/SBI/pipeline.py` among it; git
history keeps them. The stages of sets of recordings are in [The set trainer](#the-set-trainer) and
the modules that follow it.

**`core.runs.public_entry`.** Every public stage and composition carries this decorator, and
nothing else does (`test_the_public_entries_carry_public_entry_and_nothing_else_does` in
`tests/test_artifact_store.py` pins the set).

- It hands the function a private copy of its configuration, and no stage mutates what it is handed
  ([Rules the code keeps](rules-and-traps.md#rules-the-code-keeps) gives the rule). The window builds
  one configuration and runs every stage from it; before the copy, one run's values (a recording's
  probe count, a cell's truth) leaked into the next.
- Before that, it refuses a prior or a posterior among what it is handed that was made with other equations
  or units than its model has now, so that a run started from a window that loaded one before the model was
  saved again spends nothing on it (`core.artifacts.copies.refuse_in_use`). And it names the files of the
  experiments it is handed among those the run is made from, so that every record the run writes keeps a
  copy of them (`core.runs._for_run`).
- It runs the call inside `capture_run()`, which buffers every `core` record and Python warning from
  the moment the outermost entry began; a composition and the stages it calls share one buffer.
  `ArtifactWriter` writes that buffer as the record's `log.txt`.

**Every knob travels as an argument, never as a configuration edit.** A module that imports a
constant by name (`from core.config import CHUNK_LEN`, as `core.SBI.memory` does) binds it in its
own namespace when the module is first imported. Assigning `core.config.CHUNK_LEN` later
changes nothing that module reads, and the run uses the default without a word. So the front ends pass
every setting to the stage, some by position (the Prior step reads a saved prior with
`set_records.load_training_prior(store, cfg, ref)`) and some by keyword (the window's Prior step,
`core/gui/panels/inference/prior_tab.py`, hands `set_prior.build_set_prior` each of its seven
settings by keyword). The window assigns one module constant, read through the module at the moment
of use: `config.SIM_VRAM_CEILING_GIB`, the memory ceiling of
[Memory planning](#memory-planning-and-out-of-memory-recovery). It is no science setting.

**Refusals.** A bad input is refused before anything is spent, as a `core.refusals.Refusal` that
names its setting by a field key each front end maps to its own control or flag
([Rules the code keeps](rules-and-traps.md#rules-the-code-keeps) gives the rule and its known
gaps). A judgement that does not stop the run is a `PreflightWarning`.

**Messages** are `logging` records at info, warning or error, on children of the `core` logger, whose
level `core.runs` sets once. The handlers belong to the front ends: the window's
`streams._PumpLogHandler` for one run, the tool's `logging_console.console_handlers` for one handler
call, `runs._RunLogHandler` for the record's `log.txt`, and `core.logging_root`'s one root handler for
library records. A judgement or a count that must not stop the run is a Python warning (a
`PreflightWarning` among them), and the run log captures those too. The
only prints left under `core` are the command-line tool's own output (its banner, record and success
lines, and the `artifacts` family's listings) and the two asset build scripts under
`core/gui/assets`.

**The force scale on a tier-1 box.** A bounds file that declares temperature in place of the force
scale puts T in the force scale's column, and the force scale is derived from it
([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)).
A typed model's drive reads the box's own index, temperature and all, and derives the scale itself.

- An entry point's scale is the box's column of the scale's name when the box declares one, and
  otherwise the entry point's derived expression, evaluated from the box when the box declares every
  input of it: the force the bath temperature implies, `n*beta*k_B*T/x_scale`, on a box that declares
  T in place of `f_scale` (`drives.scale_source`, `drives.entry_scale`). A box that gives the scale
  neither way is refused under the bounds, before any tensor is built.
- The tone builder (`forcing.build_nondim_force_tensor`), which the drive calls at a force scale of 1
  with an index of its own that names `f_scale`, raises `RuntimeError`, through
  `forcing.require_simulator_index`, on an index that names T and no `f_scale`, before it builds a
  drive.

## The artifact store

What a record is, the seven kinds, names and ids, and where each run saves are in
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
  stage's settings start from `config_from_cfg` and it adds its resolved knobs. That block names the
  model, the parameters and their boxes, the log-box parameters, the time grid's settings, whether the
  box declares a drive, the units, the device and the number type, and, on a box that derives the
  force scale from the temperature, the tier-1 block; it names no key of the design before sets of
  recordings (its observation mode, its rotation switch, its frequency-response settings), and a
  record's mode, where its kind has one, is its body's. A posterior's and an observation's
  conditioning on sets of recordings is the set path's own (`set_records`, `set_inference`).
- **Writing.** `ArtifactStore.create` refuses a taken name and returns an `ArtifactWriter`. The writer
  creates the directory on entry and hands out payload and figure paths (`payload`, `figure_path`);
  at the commit it writes `log.txt`, then a copy of each file the record was made from, hashes them and
  the payloads, and writes the manifest, last and atomically.
  Any exception removes the directory. A directory with no manifest is
  therefore incomplete by definition, and it is the only record directory a sweep removes. Every
  sweep also clears the loose files inside the kind directories it covers (`remove_loose`); the
  all-kinds sweep alone also clears the legacy `crossval/` directory, which sits beside the kind
  directories at the records root (`legacy_dirs`, `remove_legacy`). Anything written in the last
  five minutes is refused as possibly live (`RECENT_WRITE_SECONDS`).
- **The copies of its inputs.** Each file a record was made from is written beside its manifest from the
  very bytes its values were read from, whatever became of the file while the run went on
  (`core.artifacts.copies.keep`): the model's file, the bounds, the units, the cell file and the run's
  experiments, each under its own name, or `default-bounds.json` and `default-cell.json` where two share
  one. The manifest's `inputs` name each as `copy`, beside its path and digest, and count it among the
  payloads. A copy that cannot be written is named as a gap, `copy` null, and never costs the run. A record
  without copies, made before they were kept, reads as it always did.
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
  `round`; `core.SBI.set_pass_rule`'s `parent_key`), and, for a posterior of several variables, the
  same with the subset read after an at sign (`calibration_bench@x+p`), which `kind_of_parent_key`
  reads as a calibration's key, so that no check is removed under the rule that read it; and a
  posterior is named, by the trained identifiability report, as `confirming_` and the variable it was
  trained without (`confirming_p`; the store's `CONFIRMING`), which `kind_of_parent_key` reads as a
  posterior's key, so that no confirming posterior is removed under the report that read it.
- **A folder an older build left is no kind.** A folder `fdt/` beside the kind directories, where an
  older PRISM kept its effective-temperature records, is neither a kind nor a legacy directory: no
  listing, load or sweep reads, names or removes it; nor is a folder `simulations/`, where an earlier
  PRISM kept the training cache of its design (each set in a folder named by its identity's digest,
  with a manifest of the kind `simulation`, which this one does not know).
- **A kept training** (`fit`) is a training saved partway; it has no writer, and names its prior
  (and, for a narrowing round, its observation and parent posterior) as parents, so none of them can be deleted under it; a running one cannot be deleted. Its
  removal (`ArtifactStore.delete`) takes its lock and holds it while the record goes, so that no
  resume can begin on it meanwhile.
  - A kept training of the earlier design was saved after every pass while its rows were in a kept
    simulation set; that training went with the earlier design's training engine, and Records lists such a record
    and deletes it. Its state is two generations, `state.pt` and `state.prev.pt`, rotated by renaming
    inside a deferred-cancel section, so a save torn at any step leaves a whole pass; an
    operating-system lock on `running.lock`, held while a process trains it and let go by the system
    when that process dies, says it is running (`core.SBI.fit_state`).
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
    once and reads nothing back. `set_fit_state.kept_set_fits` lists it, which the Training step's list
    of kept trainings reads ([The set trainer](#the-set-trainer)).
- **Loading** refuses these mismatches: the manifest's checks run before the payload is read, and
  the payload's own checks after it.
  - A record an earlier PRISM made (`ArtifactStore.made_earlier`, by the marks `earlier.py` reads) is
    refused first by every loader of a prior, a posterior or an observation, in one sentence under the
    field of its kind ("The posterior 'p' was made by an earlier PRISM, which this one cannot read."),
    before any payload is read: the twin's priors and the built-in models' among them, every posterior
    and observation of the earlier design, and a set posterior trained from such a prior. It is listed and
    deleted as any record is, and Records and `artifacts show` say that sentence first, above its
    manifest.
  - The model, for a prior and a posterior, is held to its equations and units as well as its name: where
    the record keeps a copy of its model's file, what the two files say is compared, never their bytes
    (`core.artifacts.copies.refuse_another_model`, over `core.Helpers.model_store.differs`). A model that
    says something else to a simulation is refused under the record; the same model in other units is
    refused under `units`. A record with no copy is held to the name alone; one whose copy could not be
    written, to the digest of the file it was made from.
  - `load_prior`: the model, the ND parameter set and its order, the ND box and the log-box mask; then
    the payload's mixture must be the one the manifest fingerprinted.
  - `set_records.load_set_posterior`, a set posterior's: under the posterior, before any file but the
    manifest is read, another model, another set of inferred parameters or another
    order of them, another box, another simulator version, record clock or step divisor, and a
    statistic set this version does not know, computes under another version or holds other numbers
    of; then each file against the digest the manifest holds. An averaged set posterior holds no file:
    each member is read by its id through the same loader, with every check it makes, and a member no
    longer in the store, whose file of states is not the digest the average recorded, whose
    conditioning no longer is the average's, or which is narrowed in another region than the
    average's, is refused under the posterior, naming the member; a narrowed average asks the consent
    to read a narrowed posterior first, as a narrowed posterior of one training does.
  - `set_inference.load_set_observation`, an observation of sets: under the observation, another model, a
    record that lacks a part it reads, a file of recordings that cannot be read or does not hold what its
    record describes, and recordings that do not give its digest again.
  - Recorded but never compared on load:
    - a posterior's and an observation's `feature_set_version` and `summary_flags`; only a change of
      width is caught;
    - an observation's box (the configuration block);
    - an observation's record clock (a posterior's is compared, an observation's is not);
    - a posterior's and an observation's time grid (the configuration block);
    - an observation's model beyond its name, and its units: what is read with it is the posterior, which is
      held to both.
- **The two acceptances.** `Accept(truncated, other_observation)` holds the only escape hatches on
  the load path, and a loaded posterior carries the ones it was loaded under (`accepted`). Each use is
  recorded where the number it produced lives: an inference's `results.accepted` (with its own
  `other_observation`), a calibration's `results.accepted`, a narrowing round's child posterior's
  `training.accepted` (the ones its parent was loaded under), and, in a diagnostic record an earlier
  PRISM wrote, its `results.accepted`.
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
  `prior`, `sets`, `identifiability` and `browse` (for `artifacts`); `identifiability` builds its
  modes with the `sets` family's helpers for the configuration, an experiment's name, the variables
  and the consents. `config_args`, `fields`, `help_defaults` and `logging_console` are
  shared.
- **Parsers are built torch-free.** Each handler imports its heavy modules inside its own body;
  `fields` imports nothing, and `help_defaults` only `core.refusals` and `fields`; `main` loads the
  user models only after the parse. So `--help` never imports torch.
- **Knobs are forwarded only when given** (`config_args.knobs`), so each default lives in the stage
  that owns it, read from `core/config.py` or the stage's signature. The exceptions are the `--seed`
  of `sets train`, `sets timing` and `sets round`: the handler always passes a seed, drawing one with
  `random.randrange(2**31)` when none is given (a resumed training's or round's own instead), so the
  record names the seed it ran with. `sets train --budget-minutes` is refused by the handler, in the
  minutes typed, when it is not a finite number of minutes above 0, and handed to the trainer in
  seconds. `sets infer --frame-interval` is the inference's own keyword, checked there under its own
  key, so a refusal of it names that flag and not `--recording`.
  `sets smoke` passes its own small sizes.
- **`core.tool.main(argv)` returns an exit code** and never calls `sys.exit`, because the suite runs
  it in process. It parses (argparse's own exit becomes 0 or 2), chooses the store root, installs the
  root-logger sink, judges `--note` once, and runs the handler inside `use_store(ArtifactStore(root))`
  and the console handlers. The ladder that follows: Ctrl-C gives 130, with the command's
  `interrupt_note` (every command's parser sets one; `core.tool.INTERRUPT_NOTE` stands in for one that
  would not); a `UsageError` gives 2, caught before `Refusal`, which it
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
- **`sets smoke` has its own store root**, keyed on `args.temp_store_root`, a property only
  `sets smoke`'s parser sets. Without `--store-root` it makes a fresh temporary root per run
  (`tempfile.mkdtemp`), and a failed run's root that is still empty is removed with `rmdir`, which
  cannot remove anything that was written. The key is `sets smoke`'s own property rather than
  the flag's presence or the subcommand's name, so that no other command's root is ever made or removed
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
  at its module's top, so that the window opens without it
  (`tests/test_recordings.py::test_only_the_recordings_path_reaches_the_drives_of_an_experiment`
  names the window's files that reach the drives of an experiment through it, and where). Three
  readings reach it too: the Checks and the Inference step's of the designs, with a set posterior in
  use (`set_pass_rule.read_design`); the table of recordings' of each file's frames and columns
  (`set_inference.recording_read`); and a plan's, when it names the numbers between variables for
  an experiment of one, refused in the trainer's words (`set_training.chosen_sets`). The presses:
  the Prior step's build and load call `set_prior.build_set_prior` and
  `set_records.load_training_prior`; the Training step dispatches `set_average.train_averaged_sets`,
  or `set_average.average_sets` for **Average these**; the Checks step
  `set_pass_rule.pass_rule_sets`, `set_checks.step_check_sets`, `set_checks.input_use_sets`,
  `set_training.time_sets`, on the identifiability report's page `set_report.report_sets`, after
  `set_records.load_set_posterior` for each posterior that confirms a claim, and
  `local_map.map_sets`, and, for the card test, `check_scratch.set_card_check`, which runs the
  command line's `sets smoke` in a scratch store; the Inference step `set_inference.infer_sets`,
  `set_inference.infer_cell_sets` and, for the check of its observation,
  `set_predictive.predictive_check_sets`; the Narrowing round step `set_rounds.round_sets`. A Resume
  dispatches the same call with `resume_fit`, and a Continue with `continue_after`, each with the
  settings the kept record holds. Step 1's press of the rough report dispatches
  `local_map.rough_sets`. At its module's top step 1 imports `set_models`, which imports no torch, and
  `statistic_sets`, and Home's launch (`remembered.py`) `set_models` alone.
- **Checks.** Step 4 reads what a set posterior's checks need once, at the page's reading, and
  works every block and row from it (`check_lineage`): a design's result page is made then, from the
  newest records at full size of the recordings the design holds now, and never while a run is live.
  Every check runs on the session's configuration, which is never written. The card test runs in a
  scratch store (`check_scratch`) and keeps a result in the run's history, never a record.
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
  (`run/model.py`, which reads the run's state, stage, passes and messages from its lines and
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
    where a stop is taken, and can be withdrawn until then; a stop asked while a training saves its
    posterior is asked and taken as any other, and the record is saved whole or not at all, by a
    rename. Once a training's stop has landed, its page asks "Keep this training so you can resume it
    later?".
  - The window never closes under a live run (`MainWindow.closeEvent`): the close asks, and "Stop the
    run and close" stops the run, then closes the window and every figure window once the run has
    stopped; a run that fails instead leaves the window open. What was typed under Your own models and not
    saved is asked about once that is answered and before the run is asked to stop, so that a close which
    waits loses nothing unasked (`MainWindow._typing_may_go`); with no run live it is the only question.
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
  - A record handed to a run by its id (`worker.ReadInTheRun`) is read on the worker's thread before
    the call, a failure to read it refused under the field it names; a run's `then` hears the call's
    result on the worker's thread before `on_result` hears it on the window's.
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
- **What the run's page reads.** A run is measured by the live row with the largest total above 1
  (`run.model.driving_row`). A training on sets of recordings reports no percentage: the model follows
  it through the set trainer's own lines, a training of an average begun and each pass ended
  (`run/readings.py` reads every engine line it knows by its whole shape). Whether a run has spent
  anything, which decides whether a refusal it makes is a failure, is read from its stages and the
  store alone: a stage after its first begun, or a record of a kind it writes made since its start.
- **Stopping** is cooperative, through a `streams.CancelToken`.
  - Its checkpoints are `_SignalStream.write`, `_SignalStream.record` and `_PumpLogHandler.emit`:
    every print, tqdm redraw, library record and `core` record of the run passes through one of them,
    a set training's line of each pass included.
  - The raise is `WorkerCancelled`, which derives from `BaseException`, so it passes every
    `except Exception` in the set path and in the libraries; `Worker.run` catches it by name.
  - Latency is about a second almost everywhere, and longer only where a run writes nothing for a
    while: a stop asked for then waits for the run's next line, which a set training writes at least
    once a pass.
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
  control is on). The page a model is typed on says it under its own row and in "Before you save", and
  in that question when a save fails. Records still shows the yellow "Check your inputs" box.
- **Icons ship as PNGs.** The Qt here has no SVG image plugin, so an icon loaded from an SVG file is
  silently empty; `assets/app/build_app_icon.py` renders the SVG source to the PNGs `app_icon` loads,
  and the small glyphs are a bundled icon font.
- **No third-party widget library.** The Fluent look is the app's own (`design`, `theming`):
  qfluentwidgets was rejected because it is GPLv3.

## Seeding and reproducibility

- **Seeding.** `core.rng.seeded(seed, device)` seeds torch and numpy for a block and restores both
  afterwards; the set path's stages that draw (the prior's build, the training's draws, the
  calibration, the checks, the predictive check and the narrowing round's draws), the inferences of
  `sets smoke` run inside it. A run is seeded once and its streams run on: seeding each stage would
  start draws that must be independent from the same state.
- **What a seed repeats.** The fused simulator draws its noise from a counter-based generator under a
  key, and a key made from a seed repeats a call bit for bit, on the card and on the processor
  ([The fused simulator](#the-fused-simulator)); the card and the processor's copy, on one key, are
  not each other to the bit. A training repeats itself bit for bit on the processor only
  ([The hybrid representation](#the-hybrid-representation)), so a seed buys a repeatable experiment
  on one device, and a bitwise repeat on the processor
  ([Randomness and reproducibility](rules-and-traps.md#randomness-and-reproducibility)).

## The record clock

`core.SBI.clock` puts a simulated cell on a recording's frames; what it means for the science, and
what the recorded step costs in accuracy, is in
[Nondimensionalisation](science.md#nondimensionalisation). Every simulation that makes a recording
runs on one: an experiment's recordings, a set training's rows and a predictive check's among them
([An experiment's recordings](#an-experiments-recordings)).

- **A `FrameClock`** holds the stride s, the recorded step h (one value, or one per row), the
  transient (`steady_idx` steps of `dt_nd_min`), the frame count and the frame interval. From them
  it gives `n_fine` (the transient plus s steps per frame), `frames(x)` (`x[..., ::s][..., :N]`, for a trajectory whose
  transient is already dropped) and `drive_times()`. Only the tests read those now: the fused
  simulator reads the clock's fields (its stride, its transient, its frame count and its frame
  interval) and forms the drive's times as `drive_times()` forms them.
- **The constructor.** `frame_clock(dt_exp, t_scale, n_points, dt_nd_min, steady_idx, *,
  stride=None)` builds the clock of recordings at one time scale, at a given stride when asked: the
  clock the fine-step guard reads, in the set simulation call and in the set trainer before it
  simulates anything. The set simulation call takes each recording's stride and step, and a step
  divisor, by its own arithmetic (`clock.strides_for`), and hands the drive's packer a clock of one
  stride and a step and a time scale for each recording (a `FrameClock` whose step is a tensor).
- **The drive's times** (`drive_times()`) are (j − n_tr) · `dt_nd_min` · t_scale through the
  transient and (j − n_tr) · `dt_exp` / s after it: zero at the first kept frame, negative before.
  The force builder (`core.forcing.build_nondim_force_tensor`) takes them as
  `t_dim=` and adds each row's `t_offset` when the index it is handed names one, as a box's does
  when the bounds file declares it. For a drive at an entry point, `core.drives.carrier` hands them
  to the builder for a tone, at an index that names no `t_offset`, and evaluates a step and an
  exponential on them itself, so that drive reads no `t_offset`, and `core.drives.entry_drive`
  refuses a box that declares one. The builder's older path from model
  time, `t_dim` left out, is taken by no caller under `core/` now, only by tests.
- **`RECORD_CLOCK`** (`"frame-exact/2"`) names this clock and the step that integrates it, and is
  recorded in a set training's identity and in a set posterior's record; a set posterior whose record
  names another clock is refused when it is read (`set_records`), so that no training simulated on
  another clock is ever continued or read as one ([The artifact store](#the-artifact-store)). A change
  to what a row holds under this clock takes a new name: `"frame-exact/1"` was this clock with the
  plain step at every step.

## An experiment's recordings

What an experiment records of a model of one's own ([The experiment file](recordings.md#the-experiment-file))
is simulated on the card by the set simulation call, a batch of designs at a time
([The set simulation call](#the-set-simulation-call)). `core.SBI.recordings` holds what that call
shares with the set trainer and the inference from sets of recordings, and writes nothing. There is
no processor's copy to fall back to: the set call runs on the card alone.

- **What is refused, before the card is touched**, in the set call's order: a condition with a
  component on an entry point the model does not declare, and any condition for a model that
  declares none, whose drive is the one channel per variable (`recordings.refuse_conditions`, field
  `experiment`, naming the condition, the entry point and the model); a channel's expression that
  `compile_channel` refuses (field `experiment`); a channel scaled or offset by a parameter the box
  does not declare among its dimensional parameters (`recordings.refuse_channel_parameters`, field
  `bounds`, naming the channel and the parameter); units that cannot express the frame interval, a
  setting or a constant a drive needs (field `units`); a scale the box gives neither way for an entry
  point the family draws on (field `bounds`); and a settling of `N_ND_MAX` fine steps or more
  (`recordings.settling`, field `experiment`, naming the frame interval and the box's longest time
  scale), which gives the fine step and the settling's steps as `SimConfig.dt_nd_min` and
  `SimConfig.steady_idx` give theirs. Pinned by
  `tests/test_set_simulation.py::test_what_the_model_the_box_or_the_units_cannot_take_is_refused_before_the_card_is_touched`.
- **The card's one preparation** (`recordings.card_kernel`). The card's free memory is read first
  (`torch.cuda.mem_get_info`); then the kernel of the model recording the experiment's channel is
  built (`fused.build`), on the corrected step unless some variable's noise names that variable
  (`CompiledUserModel.self_dependent_noise`,
  `tests/test_recordings.py::test_the_card_s_kernel_takes_the_corrected_step_unless_a_noise_names_its_own_variable`),
  and test-launched (`recordings.trial_launch`) on two rows of the first row's parameters, from starts
  of 0, every channel at a scale of 1 and an offset of 0 with the call's measurement noise, every
  entry point at a scale of 1, under keys of 0, on a clock of one settling step and two frames, once
  for each drive layout the call will launch, so that each layout is compiled and run before
  anything is spent
  (`tests/test_set_simulation.py::test_every_layout_the_experiment_s_own_designs_take_is_launched_when_prepared`).
  The test launch draws from no generator, and it waits for its launches, so that a fault in one is
  raised there.
- **When the card cannot run its kernel** (no CUDA device, a card whose free memory cannot be read,
  NVRTC refusing its source, the scan of its PTX finding double precision, the driver refusing to load
  or launch it: a `RuntimeError` or an `OSError` from the reading, the build or the test launch), the
  call is refused under the model (field `model`), saying why, the card's failure the refusal's cause
  (`tests/test_set_simulation.py::test_a_card_that_cannot_run_its_kernel_refuses_the_call_under_the_model`).
  A card whose free memory cannot be read is taken for one that cannot run its kernel, rather than
  run against the small budget the planner keeps for a card it cannot read. An out-of-memory error in
  reading the card's free memory, or in building or test-launching the kernel, says that the card is
  short of memory, not that it cannot run the kernel: it is raised as it is, for the caller to
  simulate fewer rows (`::test_an_out_of_memory_error_preparing_the_card_is_raised_as_it_is`). A
  constant the printer refuses is no failure of the card's: it is refused as the printer refuses it,
  under the model, or under the experiment in a recorded channel, before anything is compiled
  (`::test_a_constant_the_printer_refuses_is_refused_under_the_experiment`).
- **The channels.** Each channel is computed inside the kernel at every frame, times its row's scale
  plus its row's offset, both taken from the box (`recordings.channel_columns`: the column the scale
  names, 1 for a channel without one, and the column the offset names or the number it is;
  `tests/test_recordings.py::test_each_channel_takes_its_rows_scale_and_offset_from_the_box`), then
  its measurement noise is added.
- **The drive.** A driven recording's components, put into the cell's units
  (`drives.component_in_cell_units`), are packed for the kernel (`fused.pack_drive`), each entry
  point's sum divided by its row's scale there, read as `drives.entry_drive` reads it
  (`recordings.entry_scales`), and evaluated inside it at every fine step, a tone's phase formed
  exactly; a spontaneous recording packs none. A box that declares `t_offset` or `f_offset`, which an
  experiment's drive never reads, is refused under the bounds for a batch that drives a recording,
  naming the column
  (`tests/test_set_simulation.py::test_a_box_s_offsets_are_refused_for_a_driven_batch`;
  [Experiments and their recordings](rules-and-traps.md#experiments-and-their-recordings)). The
  drive the kernel read at the frames is put back into each entry point's own unit by
  `recordings.into_entry_units`; a recording's drive evaluated outside a kernel, in the experiment's
  physical units, as the inference reads a bench recording's, is `recordings.drive_at_frames`.

## The fused simulator

`core.Solvers.fused`, on the card, and `core.Solvers.cpu_kernel`, on the processor, simulate the
recordings of a model of one's own in one kernel, generated from the model's grammar and compiled at
run time, over `core.Models.cuda_model`, which prints the model as C, and `core.Solvers.nvrtc`, which
compiles and launches that C on the card. Under `core/`, only the set simulation call
(`core.SBI.set_simulation`, [The set simulation call](#the-set-simulation-call)) runs them, through
the card's one preparation ([An experiment's recordings](#an-experiments-recordings)), and of the
front ends the command line's [sets train](command-line.md#sets-train) and the window's Training
step, whose averaged training runs the set trainer, run it, through the set trainer; the prior of a typed model, screened on its own kernel
(`core.SBI.set_prior`), which the window's Prior step and the command line's
[prior](command-line.md#prior) build, runs the fused simulator too. The earlier simulator went with the
models PRISM once built in; the trial of a model typed in the window integrates it with the plain
stepping (`core.Models.stepping`). `tests/test_recordings.py::test_only_the_recordings_path_reaches_the_drives_of_an_experiment`
holds that line: under `core/`, the files that import `core.drives`, directly or through other
files that do, are exactly `core/SBI/recordings.py`, the keys of a training's passes
`core/SBI/training_rows.py`, which import the fused simulator for the type of a key,
the set simulation call `core/SBI/set_simulation.py`, the design draws `core/SBI/design_draws.py`,
which give a drawn design's components as a drive's and simulate nothing, the set trainer
`core/SBI/set_training.py`, which runs the set simulation call, its records
`core/SBI/set_records.py`, which read the simulator's version, the inference from sets of
recordings `core/SBI/set_inference.py`, which reduces bench recordings as the set call reduces its
own and simulates nothing, the prior of a model of one's own screened on its own kernel
`core/SBI/set_prior.py`, which runs the fused simulator with no drive, the identifiability
report's local map `core/SBI/local_map.py`, which runs the set simulation call at one design and
reads a set posterior as the calibration does, the trained identifiability report
`core/SBI/set_report.py`, which reads a set posterior through the calibration, what trains on, checks
or averages those, `core/SBI/set_average.py`, `core/SBI/set_calibration.py`,
`core/SBI/set_predictive.py`, `core/SBI/set_checks.py`, `core/SBI/set_pass_rule.py` and
`core/SBI/set_rounds.py`, the fused simulator's two
modules, four that ask `core.drives` in what unit a run reads a drive, and simulate nothing with it:
the model and the experiment as the pages they are typed on hold them,
`core/Helpers/model_draft.py` and `core/Helpers/experiment_draft.py`, an import of a model's folder
`core/Helpers/model_import.py`, and the list of the models a training trains `core/SBI/set_models.py`;
and the command line's
`sets` family `core/tool/sets.py`, its `identifiability` family
`core/tool/identifiability.py`, which runs the trained report, the local map and the rough report,
and its `prior`
`core/tool/prior.py`, which builds the prior on the model's own kernel, with, through them, the
tool's package `core/tool/__init__.py`, which registers them, and `core/__main__.py`, which takes
the tool's entry from the package (a module taken
from a package names that module alone, so the tool's other modules, which take their siblings from
the package, are not counted through it); the set simulation call, the set trainer, which reads a
family's settling as it does, and the inference, which reads each recording's drive at its own frame
times, are the files that import `core.SBI.recordings`, and the set trainer, the calibration, the
predictive check and the local map, which draw their keys from them, are the four files that import
the keys; so no
file under `core/` but these imports the fused simulator. Seventeen of the
window's files enter the path of `core.drives`. Seven of them only through the four that ask for a
unit: the page a model is typed on, the rows of its tables, the page an experiment is typed on, what
the two pages share, the list of Your own models, the steps' own page and what the window remembers.
The other ten enter it where a press runs or a file is read: the card
test of sets of recordings through `core/tool/sets.py` (the command line's own run of it, in a scratch store); the
Prior step through `core/SBI/set_prior.py`, as its build of a typed model's prior on the model's
own kernel runs, which drives nothing, and `core/SBI/set_records.py`, as its load of the prior a set
training draws from runs, which reads no drive; the Inference step through `core/SBI/set_inference.py` (its
inference on recordings or on a simulated cell), `core/SBI/set_predictive.py` (the predictive
check of the observation it made) and `core/SBI/set_pass_rule.py` (the designs a cell can be simulated
at); its table of recordings through `core/SBI/set_inference.py` (the
count of each file's frames); the Training step through `core/SBI/set_average.py` (its averaged
training and its average of saved trainings) and `core/SBI/set_records.py` (its load of a set
posterior); the reading
of what a reopened window offers through `core/SBI/set_average.py`, which lists the averages begun
and not finished, and `core/SBI/set_records.py` with `core/SBI/set_inference.py`, which read the
posterior a kept or unfinished round narrows and the observation it narrows around; step 1 through `core/SBI/local_map.py` (its rough report); the Checks step through
`core/SBI/set_pass_rule.py`, `core/SBI/set_checks.py`, `core/SBI/set_training.py` (the timing of a short fit),
`core/SBI/set_report.py` and `core/SBI/local_map.py` (the identifiability report and the local map),
and `core/SBI/set_records.py` (its load of a posterior that could confirm a claim); the window's plans through
`core/SBI/set_training.py` (the words that refuse a set of pairs for an experiment of one variable);
and the Narrowing round step through
`core/SBI/set_rounds.py` (its round, and its kept rounds' Resume and Continue) and
`core/SBI/set_inference.py` (its load of the observation a round narrows around). The rest of the window
reaches it through those.

- **One thread a recording.** A thread reads its row's parameters, its start, its drive's settings
  and its row's recorded step into registers, and runs the whole record clock there
  ([The record clock](#the-record-clock)): the settling, `n_transient` steps of `transient_step`,
  then `stride` steps of its row's step before each frame after the first, and no step past the last
  frame. At each frame it writes
  each recorded channel, `scale * value + offset` for its row plus its measurement noise, and the
  drive at that fine point; at the end, its final state. It keeps no time segment, no buffer of fine
  points and no drive tensor. The frames are written frame-major, so that the writes of a warp are
  coalesced, and a call returns them as views (`fused.Result`: `channels`,
  `(recordings, channels, frames)`; `drive`, `(recordings, entry points, frames)`; and `final`,
  `(recordings, variables)`), the recordings in the order of their global index.
- **The model, printed** (`cuda_model.model_source`): its drifts and noise amplitudes, with the
  intermediates they read, as `prism_eval`, and its recorded channels as `prism_channels`, two C
  functions in single precision. Their arithmetic is the plain stepping's (`core/Models/stepping.py`,
  the small reference the kernel is checked against): each intermediate whose value is a number
  written into its readers, a noise strength that is a number doubled in double, and the stepping's
  noise law, `sqrt(2 D + 0)`, taken as
  `sqrt(max(2 D + 0, 0))` with a NaN kept for a model whose noise reads its state
  ([The fused simulator against today's](science.md#the-fused-simulator-against-todays) says what
  that equals). The printer (`cuda_model.print_c`) writes a number as the float32 torch rounds it
  to, with an `f` suffix; folds a leading run of numbers in a sum or a product in double, as the
  closures fold it; writes a symbol as its slot, never as the name the user typed; and writes a power
  by torch's own rule for its exponent. A constant with no value in single precision is refused
  before anything is compiled, under the model, or under the experiment in a recorded channel. The
  text is C that compiles both as CUDA C++ under NVRTC and as plain C, and each target's prelude
  defines the few helpers it spells its own way.
- **The steps** are the plain stepping's arithmetic, in its order of operations: the plain step
  `x' = (x + f dt) + (g dW) sqdt`, and the corrected step `e0 = (g dW) sqdt`,
  `xp = (x + f dt) + e0`, `x' = (x + (0.5 (f + f_end)) dt) + 0.5 (e0 + (g_end dW) sqdt)`, where `f`
  and `g` are the drift and the noise amplitude as printed, `f_end` and `g_end` the same at `xp`
  under the drive at the step's end, and `sqdt` the step's square root; the step and its square root
  are each rounded once to single precision from double, as the plain stepping rounds them.
  The card's one preparation (`recordings.card_kernel`) builds a kernel on the corrected step unless
  some variable's noise names that variable; asking `build` for the corrected step on such a model is a `ValueError`, as asking the
  stepping for it is. Compiled without the contraction into fused multiply-adds, the kernel steps as
  the plain stepping does in single precision, to the bit; every call's kernel is compiled with the
  compiler's default contraction, and stays within 1e-4 of it over the suites' runs
  (`tests/test_fused_kernel.py::test_the_plain_step_is_the_steppings`).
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
  recordings would draw the same normals; the set simulation call launches each part of a batch at
  its own places. A key is two unsigned 32-bit words, drawn from torch's processor generator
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
  `simulate` checks the call against the budget the planner plans against on the kernel's device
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
  bound the processor's budget too. Its callers hold more. `fused.peak_elements`, by which
  `rows_that_fit` sizes a call and `simulate` checks it, counts the kernel's own hold alone, so the
  set simulation call counts each part of a batch whole, its kernel's outputs beside the batch's
  results and the reduction's working memory
  ([The set simulation call](#the-set-simulation-call)).
- **The guard.** A recording whose fine steps reach `fused.MAX_FINE_STEPS`, 2^24, on either side of
  its first frame is refused under the experiment, before anything is allocated or launched, saying
  how to bring it under the bound (`fused.refuse_past_the_guard`): below 2^24 a single-precision
  count of the steps is exact, and so is a tone's phase, to about 1e-7 of a cycle. A time scale so
  short that a frame holds 2^63 certified steps or more has a stride no 64-bit whole number holds
  (`clock.strides_for` takes the ratios below `clock.STRIDES_BELOW`, 2^63, and is a `ValueError` past
  them); the set call refuses it first, under the experiment, by this guard on that recording's own
  clock, its stride taken exactly in Python's whole numbers
  (`tests/test_set_simulation.py::test_a_time_scale_too_short_for_its_stride_is_refused_as_the_guard_refuses`).
- **The mixed clock.** `build(..., mixed=True)` compiles a second entry point beside the one-stride
  entry, whose source `mixed=False` prints byte for byte as before: one recording a thread, by the
  same `prism_record`, but each recording's stride and count of frames read from two arrays of whole
  numbers beside the step it reads, so that one launch runs recordings of every stride and length. Its clock (`fused.MixedClock`) holds each recording's stride, frames, recorded step (in
  model time) and time scale (in the cell's time unit), and the settling (its steps, of a step in
  model time) and the frame interval (in the cell's time unit) they share; `MixedClock.run(i, j)` is
  the `FrameClock` of recordings that share a stride and a count of frames, the clock their drive is
  packed on. `fused.simulate_mixed` launches it, one recording a row, the recording at row `i`
  drawing its normals at the global index `row0 + i`. Its outputs are frame-major over its longest
  recording's frames, and a recording's frames past its own are never written and never read; each
  recording is held to the guard before anything is allocated (`fused.refuse_mixed_past_the_guard`);
  and the call is counted at `peak_elements(n, 1, channels, entry points, longest, variables,
  components=K)` against the budget `simulate` reads. So a recording of a mixed launch is, bit for
  bit, the one the one-stride entry gives in a launch of its own stride and length at the same global
  place:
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
  report when the text cannot be compiled. The card's one preparation turns the card's into a
  refusal of the call ([An experiment's recordings](#an-experiments-recordings)); the prior's screen
  on the model's own kernel runs the processor's copy where there is no card.
- **No double precision but NVIDIA's trigonometry.** A card computes double precision at a small
  fraction of its single-precision rate, and the fused simulator computes in single precision, so a
  double literal or function slipped into a kernel would make it slower and compute otherwise,
  unseen. `nvrtc.unexpected_double_precision` lists the lines of a kernel's PTX that use a double,
  but the three instructions inside NVIDIA's own sinf, cosf and tanf, on a branch taken only for an
  argument past about 105,000. `fused._kernel` runs it on every kernel's PTX, each drive layout's
  included, as it is compiled, before it is loaded or kept, and raises `nvrtc.CompileError` naming
  the lines and counting them in words that fit the count ("at 1 line:", "at 2 lines:"), which a
  the card's one preparation refuses as it refuses any failure to build
  (`tests/test_fused_kernel.py::test_a_kernel_whose_ptx_computes_in_double_is_refused_as_it_is_built`,
  `::test_the_double_precision_scan_says_one_line_for_one`);
  the suites also hold the kernel of their hair bundle, and of each of their small models, to the scan
  ([The fused simulator](rules-and-traps.md#the-fused-simulator) in Rules and traps).
- **The name on its recordings.** Every recording a kernel makes names its simulator,
  `fused.SIMULATOR_VERSION`, `"fused/1"`, raised by hand when the simulated law changes, as the
  record clock's name is (`clock.RECORD_CLOCK`).

## The hybrid representation

Six modules build a new way for a posterior to read one spontaneous recording of one channel:
`core.SBI.statistic_sets` and `core.SBI.generic_set`, the numbers computed from a recording (the
generic set's code in the second), and `core.SBI.statistics_graphs`, the same numbers with the
generic set's computed on the card by captured graphs; `core.SBI.training_rows`, the keys of a
training's passes; `core.SBI.hybrid`, the network and its checks;
and `core.SBI.hybrid_training`, the flow a posterior is trained with. The command line's
[sets](command-line.md#sets) family reaches them, through the set modules built on them, and so do
the window's steps ([The window](#the-window), "The set path"); none writes a file, and the suites run them
([The representation's card tests](testing.md#the-representations-card-tests)). What they compute,
and how the representation was set against the hand-made features, is in
[The statistic sets](science.md#the-statistic-sets),
[The hybrid representation](science.md#the-hybrid-representation) and
[The comparison with the hand-made features](science.md#the-comparison-with-the-hand-made-features).
The simulation reaches the drives of an experiment
([The fused simulator](#the-fused-simulator) says why that is held), so the `Reduced` the
in-distribution check reads lives in a module of its own (`core/SBI/reduced.py`, which imports
nothing of PRISM), which the hybrid module imports and annotates with
(`tests/test_hybrid.py::test_reduced_imports_without_the_simulation`).

- **A statistic set** (`statistic_sets.StatisticSet`) is a name; a version, raised by hand when what
  the set computes changes, as `fused.SIMULATOR_VERSION` is; the names of its numbers, in order, its
  validity flags among them; which numbers each flag marks; groups, each a shortcut for several of
  its names; and a function of a batch's `statistic_sets.SetInput` to `(rows, numbers)` float32 on
  the recordings' device, which computes in the recordings' own precision and leaves them as they
  were. A `SetInput` holds the recordings' raw response, `(rows, frames)` in the channel's units; the
  frame interval in the cell's time unit; and, for driven recordings, the drive at each entry point,
  `(rows, entry points, frames)`, and each recording's tones, `(rows, 2, 2)` float64, a frequency in
  cycles per unit of the frame interval's time and an entry point's index each, NaN where there is
  none; it is checked when made, a `ValueError` for what does not fit. PRISM has three sets: `generic`,
  version 3, 73 numbers computed the same way for any model (`core.SBI.generic_set`: version 2's 47
  off the response alone, `version_2`, then 26 read at the tones of the drive, the group `driven`,
  `driven_numbers`), a spontaneous recording reading the 26 as 0; and `features`, version
  `statistics.FEATURE_SET_VERSION`, today's groups A to F, 30 features, then their eight flags,
  computed by `summaries.gen_stats` on the spontaneous recordings, as the design before sets of recordings
  computed them, without the group G it had (eleven columns, the response to a tone); and
  `between`, version 1, a set of pairs (`StatisticSet.pairs`), whose function takes two `SetInput`s,
  a pair's first variable's and its second's, and gives 19 numbers (`core.SBI.between_set`; [The
  between set](science.md#the-between-set) in The science); `compute` refuses it, and
  `compute_columns` reads it on each pair of a recording of several variables.
  The features' function imports `summaries` inside it, which releases a sub-batch's memory through
  the memory planner, `core.SBI.memory`.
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
- **The keys** (`core.SBI.training_rows`). A training draws each call's dynamics key and
  measurement-noise key from a generator of its own, seeded by its seed (`pass_keys`, four 32-bit
  words), so that its calls differ and the training repeats itself, torch's own generators left as
  they were
  (`tests/test_training_rows.py::test_a_trainings_keys_repeat_at_its_seed_and_differ_at_another`); a
  fixed set, such as a training's validation rows, takes its keys from a generator of its own
  (`fixed_generator`), seeded from its seed through a salt: the seed read modulo 2^64, as torch reads
  one, times 0x9E3779B97F4A7C15 plus 0x632BE59BD9B4E019, modulo 2^63. Both numbers are odd, so the
  salted seed less the seed is odd and the two differ in their lowest 32 bits, the only bits torch's
  processor generator is seeded from: a fixed set's generator is never the one a training seeded
  alike draws its keys from, and the two may share a seed
  (`tests/test_training_rows.py::test_the_fixed_set_keys_differ_from_a_trainings_pass_keys_at_the_same_seed`).
  A fixed set's seed is a whole number torch's generators take, from −2^63 to 2^64 − 1, and a bool,
  a float or a number past either end is refused; seeds that differ only above their lowest 32 bits
  give one fixed set, as they give one training
  (`tests/test_training_rows.py::test_a_fixed_set_s_seed_is_a_whole_number_torch_s_generators_take`).
- **The flat input** (`hybrid.pack`) holds each row's trace, then its numbers, then its offset and
  its log scale, so that its last columns are in the scaling's order; the element spread's reader
  (`set_records.ElementReader`) reads it
  (`tests/test_hybrid.py::test_the_flat_input_holds_trace_numbers_offset_and_scale`). Rows whose
  traces are in pinned memory are gathered into pinned memory and copied to a card without
  waiting.
- **The scaling** (`hybrid.Scaling`), against whose range the in-distribution check measures, is the
  set encoder's: fitted by `set_encoder.fit_set_scaling` over a training's finite recordings and held
  in the encoder's buffers, which no training step moves
  (`tests/test_set_encoder.py::test_the_set_scaling_reads_a_flagged_number_where_its_flag_is_up`).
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
- **The flow** (`hybrid_training.FLOW`, `build_flow`) is sbi's neural spline flow (128 hidden
  features, 8 transforms, 10 bins), built by `posterior_nn` with an embedding handed in and no
  standardisation of its own, on the processor, then moved to the device. A set posterior's flow is
  built so with no embedding of its own, conditioned on the set encoder's representation
  (`set_records.build_networks`; [The set trainer](#the-set-trainer)).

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

- **Prepared once** (`SetSimulator`), for a model of one's own and an experiment, whose family the
  batches' designs are drawn from and each of whose channels is a variable every recording records,
  at its own scale and offset with its own measurement noise
  (`tests/test_set_simulation.py::test_a_call_of_two_variables_records_each_with_its_own_scale_offset_and_noise`).
  What the model, the box or the units cannot take
  is refused by the recordings path's helpers, before the card is touched
  ([An experiment's recordings](#an-experiments-recordings)); an entry point the family names that the model does not declare is refused
  under the experiment, as a condition on one is, whether or not the family draws a condition, each
  of its entry points being a track of every recording's drive returned
  (`::test_an_entry_point_of_the_family_the_model_does_not_declare_is_refused`).
  A device that is not a card and a `part_rows` that is not a whole number from 1 are each a
  `ValueError`. The kernel of the mixed-clock entry is built and
  test-launched for every drive layout a batch may launch (none, and up to the most components at one
  entry point that a condition the family draws may hold or one of the experiment's own conditions
  holds, which an experiment made in code may hold past its family's:
  `::test_every_layout_the_experiment_s_own_designs_take_is_launched_when_prepared`) by the card's one
  preparation (`recordings.card_kernel`), with no fallback to the processor's copy: a card that
  cannot run it refuses the call under the model. The factors a setting of each kind the family draws on each of its entry points is put into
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
  stride; a row whose stride no 64-bit whole number holds is
  refused first ([The fused simulator](#the-fused-simulator), "The guard"); the starts are drawn once
  a batch, a recording each, in the order of their places. The longest recordings come first, so
  that the launch's first blocks hold its longest threads.
- **The drive.** A recording's components are its design's, in its condition's order, each entry
  point's sum divided by its row's scale there (`recordings.entry_scales`). They are packed by `fused.pack_drive` once for each run of places that share a
  stride and a count of frames and, within it, for the recordings of each structure of components
  (their kinds, entry points and an exponential's sign, read by its value, in order:
  `::test_an_exponential_is_driven_at_its_own_sign_whatever_its_value`), on that run's clock
  (`MixedClock.run`), each pack padded with empty places to the batch's widest. What a drive is
  refused for on the box is refused by a drive at a single time on each entry point the batch drives (`drives.entry_drive`), before anything is drawn or launched.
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
  it, so a part of `n` is counted at `fused.peak_elements(n, 1, channels, entry points, its first
  recording's frames, the model's variables, components=K)`, K the batch's widest drive, and beside it what the
  statistics' graphs hold (`STATISTICS_BYTES`, 2.25 GiB: their pool's free blocks and what a
  length's first run leaves cached, which the budget counts as free though nothing but the graphs can
  use them; torch's peak of reserved memory was 2.11 to 2.19 GiB with every length of the
  development family's grid captured) and what one sub-batch holds while it is copied out of a
  part's outputs or reduced (24 bytes a frame for each channel, and 16 for each of the family's
  entry points, times 1.25: `beside_bytes`). For one channel these are the integers the call counted
  before it recorded several
  (`::test_the_memory_counted_for_one_variable_is_the_same_integers_and_grows_with_the_variables`).
  That is checked against the budget the kernel's own check reads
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
  inference reduces an observation's recordings by: the chosen sets' numbers, read off each raw
  variable's own frames, its drive and its tones, laid out in the columns of the recording's
  variables (`statistic_sets.compute_columns`: for one variable the sets' own numbers, for several
  each variable's, then a presence flag a variable; [Several variables](science.md#several-variables)),
  the generic set's graphs called once a variable; then each variable of the recording normalised
  (`normalised`, its frames less their mean over their population standard deviation, which never
  writes what it is handed: `::test_normalised_writes_nothing_it_is_handed`); each variable's offset
  and log scale; a variable the design hides, simulated as a kept one is, then put to 0, its trace,
  offset, log scale and numbers, its presence flag among them
  (`::test_a_hidden_variable_is_simulated_then_zeroed_and_its_numbers_and_flags_are_0`); and whether
  all of these are finite, for every variable the recording's design keeps
  (`::test_an_observed_recording_reduces_as_a_simulated_one`, bit for bit;
  `::test_a_recording_that_blows_up_is_marked_and_its_neighbours_kept`). `reduce_group` refuses, as a
  `ValueError` before any number is computed, recordings that are not (n, variables, frames) float32
  or that hold another count of variables than its columns, or than one without them, a drive
  that is not (n, entry points, frames) float32 on the recordings' device, tones that are not
  (n, 2, 2) float64 on it and kept variables that are not (n, variables) bool on it
  (`::test_reduce_group_refuses_recordings_a_drive_tones_and_kept_variables_that_are_not_its_inputs`).
  A sub-batch holds the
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
  card. A group's fields, which `set_simulation.GROUP_FIELDS` names in order for whatever moves,
  cuts or joins groups (the set trainer's cut of a call into its batches, the calibration's and the
  checks' copies, inference's join of an observation's recordings), are each recording's row and
  slot; its trace, on a variables axis, (n, variables, frames); its drive; the chosen sets' numbers;
  its offset and its log scale, one for each variable, (n, variables); which variables its design
  keeps (`kept`, (n, variables) bool, its row's `Designs.kept`); and whether it is finite. The
  variables are the experiment's channels', in their order, and designs that keep other variables
  are a `ValueError` before anything is drawn
  (`::test_designs_of_other_variables_than_the_experiments_are_refused`). An experiment of one
  channel lays its recordings on a variables axis of one, its one variable kept, and every field
  holds the bytes the call gave before the axis was there
  (`::test_one_variable_lays_its_recordings_on_a_variables_axis_of_one_with_the_same_bytes`, the
  bench design's digests frozen there). An experiment of several lays each channel at its place, the
  first channel's every field the call of it alone, bit for bit, the kernel's dynamics drawn from
  normals no channel counts and each channel's measurement noise from its own normal of a frame's
  (`::test_a_call_of_two_variables_records_each_with_its_own_scale_offset_and_noise`), the same
  however memory cuts it
  (`::test_a_call_of_two_variables_is_the_same_bits_however_memory_cuts_it`). A batch of some
  variables is laid out in the columns of more by `widened`, each variable it lacks hidden in every
  recording
  (`::test_a_subset_batch_widened_into_two_variables_holds_zeros_and_hidden_for_the_one_it_lacks`),
  and, where the columns read pairs, each pair it holds kept and every other pair 0
  (`::test_a_batch_widened_into_columns_that_read_pairs_holds_each_pair_it_records_and_0_for_every_other`).
  The calibration's and the predictive check's readers of a recording's one variable refuse a batch
  of several. The set encoder reads the axis of one variable as it read a trace
  (`tests/test_set_encoder.py::test_the_encoder_reads_a_variables_axis_of_one_as_it_read_a_trace`)
  and refuses a group of another count of variables
  (`tests/test_set_encoder.py::test_a_group_of_another_count_of_variables_than_one_is_refused`).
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
  model, a family whose shortest recording the readers chosen cannot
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
  and the wall-clock budget); a statistic set or a number of one this version does not know, an
  empty choice of one, or a set of pairs of variables (the between set) chosen for an experiment of
  one variable, under the sets; and a choice with nothing to read, no statistic set's numbers
  and no learned part, under the learned part. When the frames are measured, before any row is
  drawn to train on, a room the memory limit leaves that cannot hold a training batch of the
  family's longest row is refused under the device.
- **Its prior** (`set_records.load_training_prior`). The prior made for the configuration's model
  by this PRISM on the model's own kernel, each parameter under its own name
  (`set_prior.build_set_prior`, which the window's Prior step and the command line's
  [prior](command-line.md#prior) run), its record's body marking that screen: the loader loads
  it, and refuses one made for another model, or one whose non-dimensional parameters, their order,
  their ends or its log mask are not the box's. A prior without the mark was made by an earlier
  PRISM, the earlier design's prior stage among them, which screened a box with the earlier simulator and handed its
  model the box's columns by their place: it is refused under the prior as one this PRISM cannot
  read (`core.artifacts.earlier`), whatever model it was made for, before anything else is compared.
  The training's identity
  and the posterior's record (its conditioning's `prior`) name the model the prior was made for.
- **A row.** Its parameters are drawn from the prior's latent product
  (`latent_prior_and_transform`): the prior's mixture, in the coordinates it was fitted in, for the
  non-dimensional parameters, and the box's prior of the dimensional ones pulled back through their
  part of the box, as the earlier design's training assembles its latent prior; the box's bijection takes them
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
  the training is prepared. The drives are scaled by the row's own dimensional parameters
  (`recordings.entry_scales`); the prior record's forcing part is never read.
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
  (`tests/test_set_training.py::test_each_call_is_let_go_and_the_cards_cache_with_it_before_the_next_is_simulated`). The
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
  as a reduction's working memory is measured; their fixed part and share a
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
  designs, each recording's condition rebuilt from its own, and the variables it keeps named from
  its experiment, `experiments.subset_of`),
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

The memory planner is `core.SBI.memory`: the budget, the learned cap, the memory limit, the test
of an out-of-memory error (`is_oom`), a failure in one line (`short_err`) and the release of the
cuFFT plans and the allocator's cache (`release_device_memory`, which never raises). Every simulation
call, the window and the command line reach it alone. The settings (`SIM_VRAM_CEILING_GIB`, the
allocator policy) are in `core/config.py`; the planner's constants (`_SIM_MEM_FRACTION`, the learned
budget's back-off and recovery) are module constants of `core.SBI.memory`.

- **The planner.** Each simulation call on the fused simulator reads the budget
  (`memory.sim_memory_budget_elements`: on the card the free memory reported, less its headroom, on
  the processor a fixed budget, either within the learned cap and the memory limit) and sizes its parts
  against it, each in its own way:
  - The set simulation call (`core.SBI.set_simulation`) counts a part at `fused.peak_elements` for
    its first, longest, recording, plus what is held beside it (the statistics' graphs and one
    sub-batch's reduction). It reads the budget again for each part, and under the memory limit takes
    the batch's results, allocated first, off it.
  - The prior's screen on the model's own kernel (`set_prior.KernelScreen`) splits its candidates with
    `fused.rows_that_fit`.

  Each of the two raises an out-of-memory error before anything is spent when not one row fits; the
  card's one preparation (`core.SBI.recordings`) raises an out-of-memory error as it is, for the
  caller to simulate fewer.
- **The halving.** A part of the set simulation call that runs out of memory on the card is noted
  in the learned cap, logged as a warning, its memory released (`release_device_memory`, after the
  warning) and run again in two halves, down to one recording, where the error is raised as
  `torch.OutOfMemoryError`.
- **The learned budget.** On Windows, `torch.cuda.mem_get_info` counts other processes' evictable
  surfaces as free (measured: 15,037 MiB reported against the 5,814 MiB `nvidia-smi` showed), so the
  reading is only an upper bound. `_BUDGET_CAP_ELEMENTS` learns the real ceiling from outcomes:
  - an out-of-memory error at N elements caps the budget at 0.8 N (`budget_note_oom`);
  - after 32 clean units the cap rises by 10 % (`budget_note_ok`), still clamped by the reading;
  - the credit is per unit of work, not per part: the set simulation call credits once a batch,
    however many its parts (`set_simulation`), because counting the parts let the cap back up within
    a few units and the back-off never held;
  - it adapts the budget in elements, not the batch width, because whether a batch fits depends on its
    geometry, which the planner already handles; and it is never persisted, because the right cap
    depends on what else is on the card now.
- **WDDM spills into shared memory.** On Windows a batch larger than the card's memory pages into
  shared system memory instead of failing: a 21.67 GiB allocation completed on a 15.92 GiB card,
  9× slower than unpressured. So a slow run is the warning sign, long before any out-of-memory error,
  and the allocator's peak reserved memory is what shows it. What does kill a run is a transient, a moment
  when the desktop takes the memory; the ceiling's value is keeping a batch inside the card's own
  memory.
- **The allocator policy.** `core.config` gives `PYTORCH_CUDA_ALLOC_CONF` an allocator policy when
  it is imported, unless one is exported (the value is under
  [Environment variables](command-line.md#environment-variables)). It recovers about 6 GiB: a
  batch's fine-step count runs from a median of about 40,000 to a 99th percentile of about 283,000,
  and without the policy one large batch carved segments the smaller ones could not reuse. The trap
  in the variable's name is in [Memory and devices](rules-and-traps.md#memory-and-devices).
- **The earlier design's recovery** (its halving ladders, its batch-level retry that restored the
  random streams before it released and waited, and its wait that knew when this process held the
  memory itself) went with its training engine; git history keeps it.
