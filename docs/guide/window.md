# The window

Checked against commit b2d73c2.

This page describes the window as it was before its steps were rebuilt, so its tabs and controls are
not today's; the window's own pages and [Getting started](getting-started.md#a-first-run-in-the-window)
describe today's.

This page describes the PySide6 window screen by screen: what each screen is for, every setting on
the Parameter Inference tabs and what it really changes, what the window remembers between sessions,
and which models each screen accepts. [Launching PRISM](getting-started.md#launching-prism) says how
to start the window, and [A first run in the window](getting-started.md#a-first-run-in-the-window)
walks through the inference tabs once, in order.

## Screens

The window always opens on Home. Home offers two sections (`core.gui.screens.home_screen.SECTIONS`);
a back arrow under the PRISM title returns to Home from any of them. A gear at the bottom left of
every screen opens the appearance menu and, through **Full settings…**, the Settings screen.

| section | its tabs (`core.gui.main_window.MainWindow`) | what it is for |
|---|---|---|
| Parameter Inference | Config, Prior, Posterior, Validate, Infer, TSNPE | the inference chain, described below |
| Artifacts | none: one screen | browses the record store, as [Browsing the store](getting-started.md#browsing-the-store) describes |

Two more screens are not on Home: the gear's **Full settings…** opens Settings, and Settings opens
the model builder.

- **Settings**: the appearance (Follow system, Light, Dark or Auto (time of day), the Windows accent
  colour, the Inter font), the list of user-defined models with **Open model builder**, **Edit** and
  **Delete**, and a help reference assembled from each section's help text.
- **The model builder** defines a user model and writes its files into the inputs root;
  [Defining a model of your own](recordings.md#defining-a-model-of-your-own) describes it.

### The Parameter Inference tabs

The six tabs share one session: the configuration, the prior, the posterior and the observation
currently loaded (`core.gui.screens.inference_screen.InferenceScreen`). A tab is greyed until the
session holds what it needs, and hovering over a greyed tab says what is missing, by this rule
(`InferenceScreen.refresh_gates`):

| tab | what it does | enabled when |
|---|---|---|
| Config | records the model-level choices (the model, the experiment its posterior is trained for, the statistic sets and the learned part, the units) and applies them with **Apply model and options** | always |
| Prior | picks the bounds file, which builds the configuration and selects the observation mode, then builds or loads the prior with **Build / Load prior**; for a model trained on sets of recordings, from its twin's folder of bounds files, the prior built for the twin and screened by its stability screen | a model has been applied |
| Posterior | trains or loads a posterior with **Train / Load posterior** | **Build / Load prior** has built the configuration; training also needs a loaded prior, loading a saved posterior does not |
| Validate | checks a posterior trained on sets of recordings: the pass rule at each design, and the checks that inform | a prior; a posterior trained on sets of recordings for the pass rule and the two checks of it |
| Infer | runs a posterior trained on sets of recordings on your recordings, grouped by drive, or on a cell simulated at one of the pass rule's designs, with **Run inference**, and records the observation | a posterior trained on sets of recordings |
| TSNPE | a narrowing round on sets of recordings around one observation with **Start the narrowing round**, training as many trainings as the posterior in use averages (`set_rounds.round_sets`) | a posterior trained on sets of recordings and the prior it was trained with; the button also needs an observation in the tab's Observation picker, which lists the store's observations on sets of recordings of the model in use (the Infer tab writes one each time it runs) |

Validate needs the prior loaded on the Prior tab, not the drive prior: a configuration whose bounds
file declares no Forcing section has no drive prior (`core.orchestrator.build_forcing_prior`), and
requiring it once made Validate unreachable for every model with no forcing. When a stage
greys the tab you are on, the screen falls back to Config.

**The prior picker does not load a prior.** Choosing an entry in the Prior tab's Prior picker changes
nothing until you press **Build / Load prior**: the session's prior is set only when that stage
completes (`PriorPanel._on_prior`), and **Train / Load posterior** trains on that prior, whatever
the picker shows (`PosteriorPanel._build_posterior`). The line under the picker describes the entry
it shows, not the prior the session holds.

**The Posterior tab's three lines** under the training budget update as you type: the number of
simulations the budget buys, the worst-case peak memory of one batch against what the planner has
free, and whether training resumes a simulation cache or starts a new one. The last line is the
check to read before a long run: it must begin "Resumes" when you mean to continue one.
[The artifact store](getting-started.md#the-artifact-store) describes the cache.

### One run at a time

Only one run can be live in the whole window, because a run's output is captured process-wide
(`core.gui.run.controller`, the one run controller of the process).

- While a run is live, every panel's controls are locked, and the run has its own page, which takes
  the place of its panel's results: its stages, where it stands, its health, its messages and the
  figures it made. Its stop button stays live, and you can still move between the window's parts.
- The foot of the rail says what is running ("Training is running"); pressing it, or Ctrl+R, goes to
  the run's page. Once a run has ended, its page, the foot and Home say how and when it ended until
  it is seen.
- A stop asks first what it keeps, unless it loses nothing: on a training the button reads
  **Stop training…** and its question says what is kept, **Keep training** being the default. A stop
  is a request: it is taken at the run's next line of output, and during the fit when the epoch in
  progress ends, and until then **Don't stop after all** withdraws it. A training saving its
  posterior is not stopped. Once a training's stop has landed, its page asks "Keep this training so
  you can resume it later?". An averaged training takes a stop when the pass in progress ends,
  before that pass is saved, and its page says under "If you stop now" what a stop would keep and
  lose.
- Closing the window during a run asks first. **Keep running** is the default; **Stop the run and
  close** stops the run and closes the window, with every figure window, once the run has stopped,
  and until then the run's page offers to withdraw the stop and the close. A run that fails instead
  leaves the window open.
- The model builder refuses to validate or save, and Your own models refuses to delete a user model,
  while a run is live. Records has its own rule, in
  [Browsing the store](getting-started.md#browsing-the-store).

### The dialogs

- **Applying a model to a session that holds work.** When the session holds a configuration, a
  prior, a posterior or an observation, **Apply model and options** first asks "Start a new
  session?", listing them. **Keep this session** is the default; **Apply and start a new session**
  releases them. Nothing is deleted either way: each stays on disk and can be picked again. The
  line under the button says the same before you press it.
- **A training run one setting away from a cache.** When **Train / Load posterior** would start a
  new simulation cache while a committed one differs from this run in exactly one setting, the
  Posterior tab asks "This starts a NEW run", naming that cache, its batch count, the setting and
  both values. **Cancel** is the default. **Start a new run anyway** gives the consent the stage
  needs (`build_posterior(new_run=True)`; on the command line, `--new-run`); without it the stage
  refuses the same near miss itself. A narrowing round on sets of recordings keeps no simulation
  cache, so the TSNPE tab asks nothing of one and holds no tick for it; on the command line
  `tsnpe --new-run` still gives today's round that consent.
- **Loading a narrowed posterior.** Picking a posterior that a narrowing round trained and pressing
  **Train / Load posterior** asks "Load a NON-AMORTIZED posterior?". The dialog names the region's
  HPD level, its directions and the observation it was drawn around, and says what follows: Validate
  restricts its prior to the region, Infer asks before it runs on any other observation, and a
  further round can be drawn only around this posterior's
  own observation. **Cancel** is the default; **Load it** is the command line's
  `--accept-truncated`.
- **Run on another observation?**, a question the Infer step asks at every run of a narrowed posterior,
  "Cancel" preselected: **Run inference anyway** runs it on an observation other than its region's
  (`--accept-other-observation`), for that run alone. A simulated cell asks it for any narrowed
  posterior: simulating the cell draws new noise, so the observation can never be the region's own.
  The predictive check of the observation the result stands on asks it too, when that observation is
  not the region's. How each acceptance is recorded is in
  [The artifact store](getting-started.md#the-artifact-store).

### What a run shows

Each step has its own lines under its figures; while a run of the step shows, the run's page stands in
their place, with the figures the run made under its messages, which appear as the stage draws them.
**Show the full text** shows every line the run wrote, and the run's page opens its dated text file,
kept in the folder `runs` beside the settings file.

- **An averaged training** shows, in place of the stages and the run's time axis, a strip per
  training and the averaging last, each training done this run or in progress with its own short time
  axis: each training done with its passes and how it stopped, the one in progress with its pass, how
  long it has run, its pace and when it should end, those to come up to their time and when they
  begin. Its plot is the validation loss of the training in progress by pass, with the best an
  earlier training reached as a dotted line.
- **Validate** draws a fresh seed for each check's run, and the check's record keeps it; there is no
  Seed box, and the window remembers no seed. To repeat a calibration of today's design, which only
  the command line runs, pass its recorded seed to the command line's `validate --seed N`
  ([validate](command-line.md#validate)). The log ends on the stage's `[verdict]` record: a head line
  with PASS or FAIL, the rule and the seed; one row per inferred parameter with its rank test's KS p
  and whether it passes, temperature marked "(assumed input)" on a box that declares temperature
  in place of the force scale; the joint coverage row; and a caveat about t_scale's test. The tab
  then adds its own line naming the verdict and the seed it drew. A FAIL is a result, not an error.
- **Infer** logs a summary of the posterior (the 5 %, 50 % and 95 % quantiles of each parameter) and
  draws a corner plot; on a box that declares temperature in place of the force scale, both mark it
  "T (assumed input, K)" (`core.sim_config.SimConfig.report_labels`). [The tier-1 constraint and
  temperature](science.md#the-tier-1-constraint-and-temperature) explains why.
- **TSNPE**, for a round drawn around an observation simulated from a known cell, logs for every
  truncated direction whether the cell's truth lies inside or outside the region, with its interval,
  and records the same answers on the new posterior; a truth outside also raises a warning.

## The inference settings

Every setting on these tabs reaches its stage as an argument, never as an assignment to a
`core.config` constant ([Stages and compositions](architecture.md#stages-and-compositions) says
why). The VRAM ceiling is the one exception, described after the table.

In the table, **flag** is the command-line tool's flag; **argument** is the parameter that receives
the value: a stage's in `core.orchestrator`, `core.cli.make_sim_config`'s for a setting that shapes
the configuration, or a field of `core.SBI.observations.RecordingSet` for a recording. **Default**
is the value a box opens at and a flag falls back to: `core/config.py`'s constant, or, where there
is none, the stage's own (the HPD level and the direction count come from `core.SBI.truncate`).
"Part of the cache's identity" means that changing the setting makes a training run start a new
simulation cache instead of resuming the old one.

| tab | field | flag | argument | default | what it really changes |
|---|---|---|---|---|---|
| Config | Model | `--model` | `make_sim_config(model)` | window: the first model a training on sets of recordings trains, today HAIRBUNDLEGATINGSPRING3D, or the model applied last while it is still listed; tool: the model folder the bounds file is in, upper-cased | Which model's equations are simulated and inferred. Each press of **Apply model and options** starts a new session, even with the same model; when the session holds work it asks first ([the dialogs](#the-dialogs)). |
| Config | Units | none: the tool always reads the model's units file | `make_sim_config(units_override=)` | the model's units file | Declares what the numbers in the bounds and cell files mean. It never converts them, so a change reinterprets the files rather than rescaling them. Part of the cache's identity. |
| Config | Experiment for training | `sets train --experiment` | `train_sets(experiment)` | development | The experiment file, at the top of the model's folder of experiments, whose family of recordings the posterior is trained on; the step says that family in one line under the list. A file in a folder inside it, as the bench experiments are, is not listed. |
| Config | Statistic sets, the learned part | `sets train --set`, `--no-learned` | `train_sets(sets=, learned=)` | the generic numbers whole and the learned part | What each recording is read by: the generic numbers, whole or one of their groups; the learned part, which reads each recording's frames and spectrogram; today's hand-made features. A choice that reads nothing is refused. It opens at its default at every launch. |
| none | The kind of observation, the driven recordings' settings, the Fisher rotation | `--chi` / `--no-chi`, `--chi-k`; none for the slots, the lock-in ceiling and the rotation | `make_sim_config(chi_mode=, chi_n_freqs=, chi_k_pad=, chi_max_cycles=, reparam_rotate=)` | off; 6; 12; 64.0; on | Settings of today's design, which the window no longer trains: the step offers none of them. A Resume or a Continue of a run of today's design applies that run's own, and the step says the model it holds is that run's. The drive amplitude F₀ and the band stay fixed in `core/config.py` (`CHI_F0`, `CHI_FREQ_BOUNDS`). |
| Config | VRAM ceiling per batch (GiB, 0 = off) | none: the `PRISM_VRAM_CEILING_GIB` environment variable | none: the field sets `core.config.SIM_VRAM_CEILING_GIB` | 0 (off) | A hard ceiling on the card memory one simulation batch may plan to hold. See below the table. |
| Prior | Bounds | `--bounds` | `make_sim_config(bounds_file)`; with **Edit values**, `bounds_dicts=` | none | Which parameters are inferred, in what order and over what box, and so the observation mode. **Edit values** starts from the selected file and lets you change only the numbers. For a model trained on sets of recordings, today the typed 3D model, the list holds its twin's, the Nadrowski model's, bounds files (`core.SBI.set_models.bounds_model`) and the line under it says why: the twin's stability screen, which screens the model's prior, takes the parameters by their place in its own order, which its files keep and the model's own do not; `ConfigDraft.make_config` refuses a file of any other folder under the bounds. The line under the list then says no kind of observation: the experiment says what is read. |
| Prior | Prior | `--prior` on `train`; `prior` always builds | `build_prior(ref, build_new)`; for a model trained on sets of recordings, `build_prior(set_records.twin_config(cfg), None, True)` and the loads `set_records.load_training_prior(store, cfg, ref)` | a saved one when one is saved, else a new build | A saved prior to load, on the step's view "Use a saved prior", or a new one built, on its view "Build a new prior"; choosing a saved prior does nothing until the view's main button is pressed. For a model trained on sets of recordings a build runs the prior stage for its twin over the box of the file selected, and the prior it makes, like a saved prior made for the twin or for the model over the same box, comes into use read as the model's set training takes it; **Before you start** says the prior is screened by the twin's stability screen until PRISM screens with the model's own simulator. |
| Prior | Global rounds | `--num-iterations` | `build_prior(num_iterations=)` | 50 | The rounds of the global census; the candidates screened are the rounds times the candidates per round, and each round integrates its candidates over the whole Stability duration, as the random walk does, so rounds cost time. |
| Prior | Candidates per round (0 = auto) | `--sweep-batch` | `build_prior(sweep_batch=)` | 0: the hardware batch | Not a speed dial: see [below](#settings-that-are-not-speed-dials). |
| Prior | Max accepted sets | `--max-sets` | `build_prior(max_sets=)` | 175000 | The accepted sets that stop the random walk: the point cloud the prior is fitted to. Not a speed dial. |
| Prior | Random-walk step | `--walk-step` | `build_prior(walk_step=)` | 0.01 | The size of the random walk's step, in the parameters' own units: the same absolute size for every non-dimensional parameter, not a fraction of each one's range. Too small and the walk never leaves its seed points; too large and it steps across the stable region instead of tracing it. |
| Prior | Stability duration (ND units) | `--stability-units` | `build_prior(stability_units=)` | 1000 | Not a speed dial. |
| Prior | Min cluster size | `--min-cluster-size` | `build_prior(min_cluster_size=)` | 50 | Not a speed dial. |
| Prior | Min samples | `--min-samples` | `build_prior(min_samples=)` | 10 | Not a speed dial. |
| Posterior | Posterior | `--posterior` on the commands that load one; `train` always trains | `build_posterior(ref, train_new)` | a new training | A saved posterior to load, on the step's view "Use a saved posterior", or a new one trained on the prior in use, on its training view. |
| Posterior | Batches | `--num-runs` | `build_posterior(num_runs=)` | 5000 | The training batches to simulate. Every row of a batch shares one (t_scale, T_obs) operating point, so the batch count is the training set's operating-point diversity as well as its size, and it is what wall-clock scales with. Part of the cache's identity. |
| Posterior | Max rows per batch (0 = auto) | `--run-size` | `build_posterior(run_size_cap=)` | 0: the hardware batch | A memory escape hatch, not a speed control. The hardware batch is 2,048 rows on a CUDA card and 64 elsewhere; the solver is bound by kernel launches, so a narrower batch is not faster (measured: 7.37 s at 2,048 rows against 7.74 s at 1,024), and a lower cap trades training rows for peak memory about one for one. Part of the cache's identity. |
| Posterior | Hidden features | `--hidden-features` | `build_posterior(hidden_features=)` | 128 | The flow's width: hidden units per spline transform. Not part of the cache's identity, so a complete cache can retrain the flow at another width without simulating again. |
| Posterior | Transforms | `--num-transforms` | `build_posterior(num_transforms=)` | 8 | The flow's depth: the number of spline transforms. Retrainable against a complete cache, as the width is. |
| Posterior | Learning rate | `--learning-rate` | `build_posterior(learning_rate=)` | 0.001 | Adam's learning rate for the flow. |
| Posterior | Early-stop patience | `--stop-after-epochs` | `build_posterior(stop_after_epochs=)` | 20 | The epochs training waits for a better validation loss before it stops. |
| Posterior | Ensemble per perturbation | `--fisher-m` | `build_posterior(fisher_m=)` | 48 | The ensemble per latent perturbation in the Fisher estimate; its cost is linear in this. Ignored on a resumed run ([below](#the-fisher-settings-on-a-resumed-run)). |
| Posterior | Central-difference step | `--fisher-dz` | `build_posterior(fisher_dz=)` | 0.1 | The latent central-difference step of the Fisher's Jacobian. Ignored on a resumed run. |
| Posterior | Operating points | `--fisher-points` | `build_posterior(fisher_points=)` | 8 | The operating points the Fisher is averaged over. Averaging is what makes one linear rotation valid across the whole prior. Ignored on a resumed run. |
| Validate | Observations at each step | `sets step --observations` | `step_check_sets(observations=)` | 2000 | The observations the step check reads at each step. |
| Validate | Held-out rows | `sets input-use --rows` | `input_use_sets(rows=)` | 8192 | The held-out rows the use of each part of the input reads. |
| command line only | none | `--n-cal` | `validate_calibration(n_cal=)` | 2000 | The datasets drawn from the prior and simulated for the rank test (SBC) and the joint coverage test (TARP). |
| command line only | none | `--cal-n-scales` | `validate_calibration(cal_n_scales=)` | 200 | t_scale's effective sample size in the calibration. Not a speed dial. |
| command line only | none | `--seed` | `validate_calibration(seed=)` | one is drawn and recorded | The calibration set's seed. On one device the same seed repeats the calibration: bit for bit on the CPU, not bitwise on a CUDA card. |
| Infer | Run on | `sets infer --recording` or `--cell` | `set_inference.infer_sets` or `infer_cell_sets` | Your recordings | "Your recordings" runs the posterior on the table of recordings grouped by drive; "A simulated cell" simulates a cell file of the model in use at a design, on the card, and runs on what it simulated. |
| Infer | Frame interval of every recording, in ms | `sets infer --frame-interval` (in s) | `GivenRecording(frame_interval=)` | blank at every launch | Fills every file's own frame interval box as it is typed; a file's box can then differ. Each must be the frame interval of the experiment the posterior was trained for. |
| Infer | Recordings, grouped by drive | `sets infer --recording PATH=CONDITION@S`, repeated | `infer_sets(experiment, recordings)` | one blank spontaneous row | "Spontaneous recordings" first, then a group a drive, one tone or two, each its frequency in Hz and its amplitude in N (blank at every launch); each file under its drive, with its frame interval. The files are numbered in the order they were made, the place a refusal names a recording by. The drives are saved as a bench experiment named after the observation, in the model's folder `experiments/bench/`, when the inference starts; **Fill the table** fills the drives from one saved before. |
| Infer | Cell file, with **Edit the values by hand** | `sets infer --cell` | `infer_cell_sets(cell=)` | none | The model's own cells; the link opens the file in the computer's editor, and the page reads its values again. |
| Infer | Design to simulate it at | `sets infer --design` | `infer_cell_sets(design=)` | The bench design | One of the pass rule's three designs, read from the model's folder of experiments. |
| Infer | Posterior draws (rarely changed) | `sets infer --n-samples` | `infer_sets(n_samples=)` | 1,000 | The samples drawn from the posterior. |
| Infer | Drive phase at the first frame (rarely changed) | none | `experiments.Tone(phase=)` | 0 rad | The phase every tone of the table is at on a recording's first frame. |
| TSNPE | Observation | `sets round --observation` | `round_sets(observation)` | none | The observation on sets of recordings the region is drawn around. Pressing **Start the narrowing round** loads it (`set_inference.load_set_observation`) before anything is spent. |
| TSNPE | Region level | `sets round --level` | `round_sets(hpd_level=)` | 0.999 | The share of the parent's draws at the observation the region holds, a central interval along each direction narrowed. Generous on purpose: narrowing deletes prior support that no later round can recover. A level below 0.99 warns. |
| TSNPE | Directions narrowed | `sets round --directions` | `round_sets(n_directions=)` | 5 | The parent's best-constrained principal axes the region narrows; the rest keep the full prior width. At most the model's parameters. |
| TSNPE | Trainings (shown, never typed) | none | the parent's members | the parent's count | As many trainings as the posterior in use averages, each trained in the region. |
| TSNPE | Time for each training | `sets round --budget-minutes` | `round_sets(wall_s=)` | 6 h | As on the Training step, for each of the round's trainings. |
| TSNPE | Rows a training pass, Validation rows, Most passes, Seed (rarely changed) | `sets round --pass-rows`, `--validation-rows`, `--max-passes`, `--seed` | `round_sets(pass_rows=, validation_rows=, max_passes=, seed=)` | as on the Training step; the seed drawn and recorded | As on the Training step, for each of the round's trainings. |
| command line only | none | `--checkpoint-every` | `build_posterior(checkpoint_every=)`, `tsnpe_round(checkpoint_every=)` | 50 | Batches between commits of the simulation cache; 0 keeps no cache, so nothing can resume. The window always uses the default. |
| command line only | none | `--resume` | `build_posterior(resume=)`, `tsnpe_round(resume=)` | auto | What a training run does with its own cache: see [Training-cache flags](command-line.md#training-cache-flags). The window always uses auto. |
| command line only | none | `--max-epochs` | `build_posterior(max_num_epochs=)`, `tsnpe_round(max_num_epochs=)` | no ceiling | A ceiling on training epochs; see [train](command-line.md#train) for how many run and which network is kept. |
| command line only | none | `--posterior-samples` | `validate_calibration(num_posterior_samples=)` | 1000 | Posterior draws per calibration dataset. |
| command line only | none | `--n-samples` | `simulated_inference(n_samples=)`, `experimental_inference(n_samples=)` | 1000 | Posterior draws for the corner plot, the posterior predictive check and the summary. |
| command line only | none | `--device` | the configuration's device (`core.tool.config_args.make_cfg`) | auto | Where the run computes: see [Configuration flags](command-line.md#configuration-flags). The window always takes auto. |

A narrowing round started from the TSNPE tab is one on sets of recordings: each of its trainings
trains on rows drawn afresh inside the region at every pass, keeps no simulation cache, and keeps its
fit after every pass for its Resume. Today's narrowing round (`tsnpe`) is the command line's alone:
it takes `--hidden-features`, `--num-transforms`, `--learning-rate`, `--stop-after-epochs`,
`--max-epochs`, `--checkpoint-every` and `--resume`, and no Fisher flag.

**The VRAM ceiling** is the one field on these tabs that assigns a `core.config` attribute
(`SIM_VRAM_CEILING_GIB`, in `ConfigPanel._apply_vram_ceiling`). The assignment works because the
batch planner reads the ceiling afresh every time it plans a batch
(`core.SBI.pipeline.vram_ceiling_gib`), not through a binding made at import. It caps what one
simulation batch may plan to hold on the card; a batch that would need more is split, which costs
wall-clock. It cannot free memory: with nothing free, not even the smallest chunk fits and the batch
runs as asked. What it buys is keeping a run that has headroom inside the card's own memory, where
otherwise Windows pages the batch into shared system memory and it runs up to nine times slower with
nothing in the log to say why. Set it to about the free memory `nvidia-smi` reports, minus about
1 GiB for the CUDA context; 0, the default, is right on an idle card. On the command line the same
ceiling is the `PRISM_VRAM_CEILING_GIB` environment variable, which the planner reads in the same
way; when it holds a number it wins over the field, and the note under the field says so. The field opens
at the environment variable's value when that is set, else at 0.

## Settings that are not speed dials

Five of the settings look like a trade of time for precision, and are not: each changes the prior
or the measurement. [The prior](science.md#the-prior) and
[Reading calibration honestly](science.md#reading-calibration-honestly) give the science behind them.

- **Candidates per round** (Prior tab, `--sweep-batch`). The global census runs a fixed number of
  rounds (Global rounds), and each round integrates its candidates over the whole Stability
  duration whatever the round's width, so a narrower round screens fewer candidates in about the
  same time. Half this number is also the batch of the random walk, which runs until Max accepted
  sets are accepted. Shrinking it makes the prior worse without making it faster: measured in August
  2026, when the walk still ran on the CPU, a prior build took 527 s at 2,048 candidates per round,
  and at 32 it was still unfinished after more than 70 minutes.
- **Stability duration** (Prior tab, `--stability-units`). How long, in non-dimensional time units,
  the census and the random walk integrate each candidate. It defines
  what "stable" means: a longer screen rejects slow instabilities that a shorter one accepts, so it
  moves the prior's support, not only the time the sweep takes.
- **Min cluster size and Min samples** (Prior tab, `--min-cluster-size`, `--min-samples`). HDBSCAN
  clusters the accepted point cloud, and the number of clusters it finds is passed straight to the
  Gaussian mixture as its component count (`core.SBI.Priors.prior.Prior.construct_prior`), so these
  two decide how many modes the prior has. Measured on a small prior build of the older
  construction (before 30 September 2026, when the walk still left clumps; [The prior](science.md#the-prior)),
  changing nothing else: a minimum cluster size of 5 gave 15 components, and 60 gave 1. Min samples sets how conservative
  HDBSCAN's density estimate is, and so how many points it calls noise and how many clusters it
  finds; the mixture itself is then fitted to every accepted point, noise included. A different
  component count is a different prior, not a faster one.
- **The (t_scale, T_obs) operating points** (`validate --cal-n-scales`). Every calibration
  dataset in one batch shares that batch's t_scale, so the rank test for t_scale rests on as many
  independent values as there are operating points (200 by default), not on the 2,000 datasets. This
  number is t_scale's effective sample size: lowering it does not buy the same calibration faster,
  it buys a different and weaker one. The verdict's caveat line says so on every calibration.
- **Max accepted sets** (Prior tab, `--max-sets`). The accepted sets are the point cloud HDBSCAN
  clusters and the mixture is fitted to. Past the census, the random walk adds points within a few
  steps of those already accepted, so where nearly the whole box is stable, as on the master and
  tier-1 boxes, more of them re-weight the stable region rather than extend it. They do not buy
  statistical precision: a mixture of a few components needs nothing like 175,000 points.

## The Fisher settings on a resumed run

A training run whose settings match a committed simulation cache resumes it; the Posterior tab's
checkpoint line says so before you press **Train / Load posterior**. With the Fisher rotation on, a
resumed run reuses the rotation stored in the cache's header and does not run the Fisher step
(`core.orchestrator.build_posterior`). That is required, not an optimisation
([Randomness and reproducibility](rules-and-traps.md#randomness-and-reproducibility) says why). The
log says "Reusing the Fisher rotation stored with the training checkpoint".

- **The three Fisher settings do nothing on a resume.** Ensemble per perturbation, Central-difference
  step and Operating points (`--fisher-m`, `--fisher-dz`, `--fisher-points`) are not part of the
  cache's identity, so changing them does not stop a resume, and the resumed run ignores them. The
  posterior's record stores all three as empty (null): they are written only when the Fisher ran in
  that process, and a freshly computed set of eigenvalues is the one witness that it did.
- **The rotation's eigenvalues carry over.** They say how strongly each rotated direction is
  constrained, and the cache header stores them beside the rotation, under `"fisher_eigenvalues"`
  (`core.SBI.training_checkpoint.create`), so a resumed posterior records them. A cache written
  before the header kept them has no such key: the run still resumes, its log says the checkpoint
  stores no rotation eigenvalues, and the posterior records them as unknown.
- **Today's narrowing round takes no Fisher settings at all.** It trains in its parent posterior's
  rotation, the one its region was measured in, and records the parent's eigenvalues; `tsnpe` has no
  Fisher flags. The TSNPE tab runs a round on sets of recordings, which has no rotation and no Fisher
  boxes.
- With the rotation off, no Fisher runs and the three settings are recorded as empty too.

## What the window remembers

The window keeps what it remembers in `PRISM.ini`, a Qt settings file in your user settings folder
(`%APPDATA%\PRISM\` on Windows, `~/.config/PRISM/` on macOS and Linux; `core.gui.settings.settings`).
The window writes its size and position, and Records its kind and its table's sort, when the window
closes (`MainWindow._save_state`); each step of Parameter inference writes what it remembers as it comes
into use, and the appearance is written as soon as you change it. A key
an older build wrote and this one does not read is ignored, never restored.

| screen or tab | kept from the last session | opens fresh on every launch |
|---|---|---|
| Config | the model; the experiment for training | the statistic sets and the learned part; the units source and the typed units; the VRAM ceiling |
| Prior | the Bounds and Prior pickers, as they came into use with a model trained for an experiment (`inference_sets/bounds`, `inference_sets/prior`; a draft of today's design, which no press of the window applies any more, remembers neither) | the seven sweep and clustering boxes; the bounds grid, which always opens on its file |
| Posterior | the Posterior picker, at the posterior a check was last started on (`inference_sets/posterior`); Trainings to average and Time for each training, as an averaged training starts (`inference_sets/trainings`, `inference_sets/wall_s`) | the rows under "Rarely changed" (the rows of a pass, the validation rows and the most passes) and the seed, which is never remembered |
| Validate | the posterior a check of it was last started on, as its press starts it (`inference_sets/posterior`) | both boxes; the seed is drawn for each run |
| Infer | the mode; the table's drives, by their kinds and frequencies, and its files (`inference_sets/infer/recordings`); the cell file, for the model it was chosen for; the design; all written as an inference starts (`inference_sets/infer/`) | every amplitude and every frame interval, the box of every recording's among them; the draws and the drive's phase; the names and the note; the consent of a narrowed posterior, asked at every run |
| TSNPE | the Observation picker and Time for each training, as a round starts (`inference_sets/round/observation`, `inference_sets/round/wall_s`; the keys an older build kept of today's round are read by nothing) | Region level and Directions narrowed; the rows under "Rarely changed" (the rows of a pass, the validation rows and the most passes) and the seed, which is never remembered |
| Artifacts | the kind and the table's sort | nothing |
| the window | its size and position, the appearance | the screen: it always opens on Home |

On the Parameter Inference tabs, then, the window remembers selections (the pickers, the model, the
experiment for training, the recordings' files and their drives' frequencies), and the training
budget; the amplitudes and the frame intervals of the recordings open blank, and every other setting
opens at its default on every launch. The reasons, one per rule:

- **A science setting on the inference tabs is never remembered**, because a remembered one
  outlives a change to `core/config.py`: a chi band retired in `core/config.py` was once restored
  from saved settings on every launch and trained a run of about five days on the old band. The
  window now neither writes nor reads the band or the drive amplitude, and the stages refuse a band
  or amplitude that differs from `core/config.py`'s.
- **A consent is never remembered**: the new-simulation tick and **Run on a different observation**
  are answered by the session that runs, so a yes given once cannot silence a later refusal.
- **A seed is never remembered**: a remembered seed would silently make every run a repeat of the
  last one.
- **A record name and a note are never remembered**: a remembered name would be refused as taken at
  the next launch's first run.
- **The VRAM ceiling is never remembered**: a forgotten ceiling does not fail, it makes every later
  run split its batches and take several times longer, with nothing in the log to explain it.
- **Hand-edited grids are re-derived**: the bounds and cell value grids start from the selected
  file, because a value saved against another cell or model would be a wrong bound or a mis-bound
  parameter.

## Supported models

This section names the parts of today's window. The three built-in models, BP, NADROWSKI and HOPF,
are the first entries of `core.config.VALID_MODELS`. Every model of your own that loads is added to
that list (`core.registry.load_user_models`), so it appears in every model list: one saved in the
model builder, one whose model file was written by hand, and the three that ship with PRISM, SHM,
SHM2 and the typed 3D hair-bundle model, HAIRBUNDLEGATINGSPRING3D
([The typed 3D hair-bundle model](recordings.md#the-typed-3d-hair-bundle-model)). Not every part
accepts every model.

| part | built-in models | user models | on the command line |
|---|---|---|---|
| Parameter inference | none on step 1's list, which says they are trained by today's design, from the command line; a Resume or a Continue of a run of today's design applies its model, which the list then holds while the step does | only one a training on sets of recordings trains (`core.SBI.set_records.trainable_models`): one that runs at its entry points, shares its parameters with a built-in model (today the typed 3D model, with Nadrowski) and has an experiment file at the top of its folder of experiments. With none, step 1 says so under **Before you start** and beside **Apply model and options** | `prior`, `train`, `validate`, `infer`, `tsnpe`, `smoke`, `sbc`, `identifiability`, `ablation` and `probes` take all three built-in models and a model of your own that declares no entry point and has at least one non-dimensional parameter (`core.registry.is_sbi_user_model`), refused in `core.tool.config_args.make_cfg` with the field `model`; `probes drive` also needs a bounds file with a Forcing section ([probes drive](command-line.md#probes-drive)) |
| Records | all | all | `artifacts` |
| Your own models | none | all, each with **Edit** and **Delete**; **Edit** opens a model that uses random starts, named intermediates, entry points or constants read-only | none |

The model builder makes no model with a drive: it has no drive boxes, and a model it saves declares
no entry point ([Defining a model of your own](recordings.md#defining-a-model-of-your-own)).

Today's design was tuned on the Nadrowski model. Every model step 1 lists is a model of your own, and
the calibration is not pre-tuned for one: validate such a posterior before you trust it.
