# Observed variables beyond the first, and the identifiability report: design (phase 5 of the observation design)

**Date:** 15 December 2026. **Status:** draft for the owner's approval. Written in phase 5's design session from
`docs/superpowers/prompts/2026-12-15-observation-design-phase-5.md`, read against HEAD `1261138f`. It amends the
observation design (`docs/superpowers/specs/2026-11-23-observations-as-data-design.md`, parts E and F, part I's lines on
the report, section 6's phase 5) and inherits phase 4's specs (`2026-12-02-sets-and-deletions-design.md`, its non-goals
and decision 13; `2026-12-07-averaged-set-posterior-design.md`; `2026-12-08-window-on-sets-design.md`;
`2026-12-11-deletions-design.md`, its decision 9 and non-goals). "Variable" below means an observed variable, which the
code and the experiment file call a channel.

## 1. Intent

The owner's words, 23 November, at the observation design's start: "you choose which variables are observables, and
which are latent, to then see which parameters (or parameter combinations) are constrained by which sets of data, to
then make a quantitative claim about which variables in whichever model you are working with, are needed to identify
every (or some subset) [of] parameters".

Today PRISM observes one variable, the bundle's position `x`. In the typed 3D model, n, temp and tau_c appear in no drift
term: the position sees them only through the noise of the model's other two equations (the guide's "Identifiability
limits"). A second observed variable is the one route the model offers to them. The open probability `p` mixes the
bundle and the motor (`p = 1/(1 + a·exp(−beta·(x − xa)))`) and drives the calcium feedback `c`, whose noise carries tau_c
and n; a transduction current goes as `p`. The report is how to tell, before a bench session, whether a given choice of
variables and recordings would reach them.

**Goals.**
1. A set posterior trains and infers on several observed variables, hiding some at random in training, so that one
   trained network reads any subset of the variables its training drew.
2. The trained report: for named designs, each parameter's and each principal direction's expected narrowing against the
   prior, the expected log ratio of posterior to prior, calibration, and, given a threshold, which variables are needed
   for which parameters.
3. The local map and the rough report: which combinations of parameters the data barely see, at chosen points, from the
   trained representation and, before any training, from the generic statistics.
4. All of it from the command line (`identifiability`) and from the window (a page of its own, the rough version at
   step 1, recordings of several variables at step 5).

**Non-goals.** The empty start (its own piece, next); user-written statistics; the owner's full-size run; any long run;
a frame interval per variable (one per experiment, as today); a recording whose variables differ from its observation's
others (decision 4); driven statistics for steps and exponentials.

**Anti-goals: failures even if it runs.**
- A one-variable experiment computing anything different from today, bit for bit.
- A report that promises more than a bench gives: a noiseless second variable in the shipped experiment, or a claim
  about a design or a subset of variables the training never drew, read as if it had.
- A "needed" claim made without its confirming training, or without the threshold the owner gave.
- A statistic between two variables computed wrong and never noticed.
- A local map built on finite differences whose noise was assumed to cancel and never measured.

## 2. The owner's decisions (15 December 2026)

Put in three dialogs, each question with a plain background and a recommendation. The first dialog's questions on the
second variable were withdrawn when the owner asked why a second variable was in question at all; the scope was put
again with the 23 November goal quoted.

| # | Question | Answer |
|---|---|---|
| 1 | How much of phase 5 | Both halves: training on more than one observed variable, and the report (the recommendation). |
| 2 | Which designs the report compares | Designs the owner names as experiment files, each read with every subset of its variables; the pass rule's three by default (the recommendation). |
| 3 | When a variable counts as "needed" | No fixed default: the threshold is given each time the report is run; with none given, the report makes no "needed" claim (the recommendation was 0.5 as a changeable default). |
| 4 | Where the local map is taken | The three shipped cells plus eight draws from the prior, the points a setting (the recommendation). |
| 5 | Where the report lives in the window | A page of its own, opened from the Checks step, with the rough version offered at step 1 beside the experiment picker (the recommendation). |
| 6 | The stages | Three, all built in this session, stopping at a clean state if the weekly bar nears 95 % (the recommendation). |
| 7 | How the map measures derivatives | Measure first whether finite differences under common random numbers cancel the noise; fall back to a fitted line through a cloud of nearby parameter sets if not (the recommendation). |

The calls stated to the owner in the dialogs and not corrected (each the session's, section 8): the test variable is
the open probability `p` itself, expression `p` at scale 1, standing for a transduction current the bench divides by
the cell's maximum current, so that it adds no parameter; its measurement noise 0.05, on the open probability's range
of 0 to 1; every recording of one observation holds the same variables, and training hides a
variable for a whole observation; the bar of section 5, stage 1, I; the statistics between variables a set of their own.

## 3. What exists today

- **The experiment file** (`core/experiments.py`) reads several channels, each with its expression, scale, offset and
  measurement noise, and the family's `keep`, each channel's chance of being kept, at least one at 1.
- **The fused simulator** (`core/Solvers/fused.py`) records several channels, each with its row's scale and offset and
  its own noise; `fused.peak_elements` already counts channels.
- **The set simulation call, the set trainer and set inference** each refuse an experiment of more than one channel
  (`set_simulation.py`, `set_training.py`, `set_inference.py`); the design draws (`design_draws.py`) do not read `keep`.
- **The statistic sets** (`statistic_sets.py`) read one channel's recordings; the generic set is version 3, 73 numbers.
- **The set encoder** (`set_encoder.py`) reads one response track and one drive track per entry point in its trace
  branch, the response's spectrogram in its other, one offset and one log scale.
- **No kept training** exists in the real store or in stage 2's development store (`python -m core artifacts list fit`,
  both, 15 December, "nothing here yet"): an edit inside `set_fit_state.SET_FIT_CODE` orphans nothing. Stage 2's
  development posteriors (`dev-store/`) need not load afterwards and are never deleted or moved.
- **The three identifiability checks** of the earlier design were retired in stage 4 until this report (phase 4's
  decision 13); the `identifiability` command name is free.

## 4. Approaches considered

- **The scope** (decision 1). (a) Both halves (chosen): only they answer which variables are needed. (b) The report on
  the position alone, variables beyond it later: about half the work, and it cannot say what a second variable gives.
- **The stages** (decision 6). (a) Three (chosen): variables through training, the report's engine, the window and
  guide; each its own plan, review and fast gate. (b) Two, the engine whole then the window: one very large review.
  (c) Stage 1 only, then a stop for the owner's look.
- **The map's derivatives** (decision 7). (a) Finite differences under common random numbers, measured first (chosen,
  with (b) as its fallback): cheap if the noise cancels. (b) A fitted line through a cloud of nearby parameter sets, each
  with its own noise: about ten times the simulations, no assumption. (c) Derivatives through the plain stepping
  (`core/Models/stepping.py`) by automatic differentiation: slow and memory-heavy over 10,000-frame recordings, and a
  pathwise derivative over a long oscillating trajectory may grow without bound; not taken.
- **Where variables are hidden** (the session's call, put to the owner and not corrected). (a) Per observation
  (chosen): "the position alone over 16 recordings" stays a common training case. (b) Per recording: such a design would
  be drawn with chance (1 − keep)^16, almost never.
- **The statistics between variables** (the session's call). (a) A set of their own, `between`, version 1 (chosen): the
  generic set stays version 3, so a one-variable training's numbers, identity and bits are today's. (b) The generic set's
  version 4: every one-variable training's identity would change for numbers that are always zero there.

## 5. The design, by stage

### Stage 1: several observed variables through the set path

**A. The experiment, the hiding and the design draws.** A design holds, beside its recordings, the set of variables its
observation records, the same for every recording (decision of section 2). The draw keeps each variable with its
`keep` chance, independently, from the design's generator in a fixed order after the counts; the reader's rule that at
least one variable's chance is 1 stands, so at least one is always kept. An experiment's own recordings, and a design
named for a check or the report, record every variable unless a subset is named. The experiment file gains no field: a
subset is named when a stage runs, as a list of the experiment's channel names (`--variables x` on the command line,
the window's choice in its own controls), all of them when none is named. Each row's kept variables travel with its
design as a mask (rows, variables). The tags do not change.

**B. The set simulation call** records every variable of the experiment for every row, each with its row's scale and
offset and its own measurement noise, and returns traces (recordings, variables, frames); a hidden variable is
simulated and then zeroed (simulating it costs the kernel a small share; skipping it would change the kernel's work by
row). The memory planning counts variables times frames, in the call's parts and in the trainer's batch sizes, so that a
pass is the same, bit for bit, however memory cuts it. An experiment of one variable gives today's call, bit for bit.

**C. The statistic sets.** A set computes on one variable at a time: the generic set (version 3, unchanged) runs on each
kept variable's recordings, its numbers joined variable by variable; a hidden variable's numbers are 0 with their flags
0. **The between set** (`between`, version 1), new: for each pair of variables, in the experiment's order, the coherence
in log-spaced bands and the cross-correlation at a few lags each way (bands and lags the builder's, from the generic
set's own), each pair with a flag that is 1 when both are kept; every number 0, its flag 0, otherwise. Its computation
follows the generic set's rules: on the card, batched, float32, one real FFT per recording and variable shared with the
generic set where it can be, within the same per-recording budget. Each formula is written red first against an
independent float64 reference (scipy's `coherence` and `csd`, numpy's `correlate`) on known answers: two independent
noises (coherence near 0, within its bias at the segment count used), a linear filter of one noise by a known transfer
function (coherence 1 in the noiseless limit, the cross-spectrum's phase), a delayed copy (the cross-correlation's
peak at the delay); offset and scale invariance; batch invariance; float32 against float64; a constant trace, a
non-finite one, the shortest recording. A reader is told to check each formula against its reference. The between set
is chosen by default for an experiment of several variables and refused for one of one.

**D. The set encoder.** Each recording's element reads every variable: the trace branch takes the kept variables'
standardised traces and the drive tracks as input channels (variables, then entry points); the spectrogram branch
takes each variable's log-magnitude spectrogram, the variables' bins stacked as its input channels; each variable's
offset and log scale, and its chosen numbers, are scaled by their own scaling, never per slot or across variables; the
between set's numbers join them. For an experiment of several variables, a presence flag per variable joins the
element. A hidden variable's trace, spectrogram, numbers, offset and log scale enter as exactly 0, its presence 0. An
experiment of one variable builds the same layers in the same order, draws the same initial weights and computes the
same bits as today: no presence flag, the same channel counts. The in-distribution warning reads each kept variable's
numbers, offset and log scale against the range the training read for that variable.

**E. The trainer.** The training identity holds the family's content, `keep` included, as it does now; the scaling is
fitted per variable. Before any edit to the trainer, its halving, patience, wall-clock and best-state rules get the
tests they lack (stage 4's leftover), red where a rule is not yet pinned. `set_fit_state.SET_FIT_CODE` takes the new
and changed names; no kept training exists, so nothing is orphaned.

**F. Inference, the observation record and the bench experiment.** An observation names the variables it records, the
same for every recording; a recording's file holds one column per variable, in the experiment's order (a `.npy` of two
dimensions, frames by variables, or a `.csv`'s last columns; one dimension, or the last column, for one variable, as
today). Before anything runs: a variable the posterior was not trained on is refused, naming it; a subset of variables
the training never drew (a variable whose `keep` was 1 left out) is refused, naming the variable the training always
saw; a file with another number of columns than its variables is refused, naming the recording. Each refusal is a
`Refusal` with its own field key. The observation record holds the variables its recordings record; the bench
experiment's format does not change: it holds the posterior's channels and family, as now, and the subset lives in the
observation record alone. The in-distribution warning names the variable as
well as the recording.

**G. The checks.** Calibration at a design (`set_calibration`), the readable predictive check (`set_predictive`, each
recording's readable statistics per kept variable, its number of tests counting variables), the step check, input use
(each variable a part of the input) and the pass rule each take the design's subset of variables, all of them by
default. The pass rule of a posterior of several variables is read at each of the three designs with every subset its
training drew.

**H. The shipped development experiment of two variables** (`development-two.json`, beside `development.json`): the
development experiment with a second channel `p`, expression `p`, scale 1, offset 0, noise 0.05; `keep` 1 for `x` and
0.5 for `p`, so that half the rows record the position alone and half both, and "the open probability alone" is never
drawn (the report lists that subset as not readable from such a posterior). The pass rule's three designs get their
two-variable twins the same way.

**I. The development trainings and the bar.** On the card, from the command line, one at a time, the card to themselves,
an hour each, nothing written under `Artifacts/` (a scratch store in this phase's workspace):
- three trainings on `development-two` (seeds 1 to 3), averaged;
- three trainings on `development` (seeds 1 to 3), the position alone, averaged, on the same code.

The bar, every figure from a command run in the session:
1. **Read on the position alone, no worse than a training on the position alone.** At each of the three designs, the
   held-out observations are simulated once, from the position-only design experiments, by seed, and read by both
   averages, the two-variable one with `p` hidden. The two-variable average's mean held-out log density at the true
   parameters must be at least the position-only average's less the seeds' spread (the largest less the least of the
   three position-only single trainings' means at that design). "An hour" is an hour of wall clock on each side, as
   the owner's rule says; each training's passes and rows are reported beside its score, so that a miss shows whether
   the budget explains it.
2. **The pass rule** met by the two-variable average at the three designs, with the position alone and with both.
3. **Reported, not judged:** each parameter's narrowing at each design with each subset; n, temp and tau_c named.

A miss comes to the owner before anything more changes.

**J. Stage 4's leftovers that ride along**, where stage 1 touches the same code: the names nothing reads
(`FrameClock.chunk_len`, `prior_parts.build_forcing_prior` and its class, the drive module's step and exponential kinds,
`simulate_recordings`, `RowSimulator`); identifiers and test names that still say "todays"; and the failure at 28 % of
one stage-4 run with `PRISM_ARTIFACTS` and `PRISM_VRAM_CEILING_GIB` set, its cause found
(`superpowers:systematic-debugging`) before deciding whether a session fixture should clear them.

### Stage 2: the report's engine and its command

**A. The trained report** reads one set posterior (a single training, an average, or a narrowed round) at each named
design, with each subset of its variables that the posterior's training drew (a subset it never drew is listed as not
readable). At each design and subset, over 1,000 observations simulated from the posterior's prior (a narrowed
posterior's region, for a round), with the calibration's own simulation and draws (one run gives both):
- each parameter's expected narrowing, as the floor measures it: the standard deviation of the posterior's draws in the
  flow's coordinates (the parameters through their log box, z-scored so that the prior's spread, or a narrowed
  posterior's region's, is 1), averaged over the observations; a ratio of standard deviations, the scale a threshold is
  given on;
- each principal direction's: the mean posterior covariance in log-parameter coordinates against the prior's (a
  generalised eigenproblem), each direction's narrowing and its loadings, so that a direction reads as a product of
  powers of parameters;
- the expected log ratio of posterior to prior at the true parameters, in nats, with its standard error: a lower bound on
  the design's expected information gain, tight only when the posterior is exact, holding in expectation and not per
  observation;
- calibration: each parameter's coverage at 0.5, 0.8, 0.9 and 0.95 against its line, as the pass rule reads it;
- how often training drew such a design: the share of 100,000 designs drawn from the posterior's family (the family
  alone: the draws of designs do not read the prior or a region) with the same variables and the same number of
  recordings in all, marked "rarely drawn" under 1 %.

**"Needed" claims, only when a threshold t is given** (decision 3). The report reads pairs: each named design with each
subset of its variables. Variable Y is needed for parameter q when some pair whose subset holds Y brings q's expected
narrowing to t or below and no pair whose subset lacks Y does, over every named design. Each claim is "unconfirmed"
until the report reads a confirming posterior: one trained from the same prior on the family of the same experiment
with Y taken out (named to the report), read at each named design with Y taken out. The claim is "confirmed" when q
stays above t at every one of them, and "not confirmed" when it reaches t at any.

**The limits, written into the report itself:** a design drawn rarely in training is read less reliably; calibration is
checked per design; the caps are fixed at training; every claim holds for the representation learned, at the points
and lengths tested, against the designs tested; the log ratio bounds the information gain from below and holds in
expectation.

**B. The local map** at each chosen point (decision 4: the shipped cells `master_entrained`, `master_spont` and
`master_weak`, then eight draws from the prior, by a seed; the points an argument), at one design with one subset of
variables: the Jacobian of the representation (the set encoder's output for the observation, the vector the flow is
conditioned on) in the log parameters, whitened by its covariance over
replicate simulations at the point, gives a local Fisher matrix, its eigenvalues and its weak directions, loadings in
log parameters. Across the points, the angle between each point's weakest directions: a direction whose loadings stay
the same reads as a product of powers of parameters; one that turns does not. An average's map is taken on each member,
reported member by member and as their mean. **First, the measurement** (decision 7, the stage's first task): finite
differences under common random numbers (the keyed draws of `training_rows.set_keys` and `pass_keys`, the same normals
at the same keys) against a fitted line through a cloud of nearby parameter sets, at a few points and steps; the
differences are kept if their replicate spread is small against their mean and stable across steps, by a criterion the
stage's plan states before the measurement; else the cloud. The measurement and its verdict come to the owner before
the map is built on it.

**C. The rough report before training**: the same map, with the generic set's numbers and the between set's (of the
design's recordings, each kept variable) in place of the representation, no network; any experiment and subset of its
variables, from a prior. Its covariance over replicates is shrunk towards its diagonal where replicates are fewer than
numbers. It never gates a training, and says that it sees only what those statistics see.

**D. The command line**: `identifiability`, with `report` (a posterior; designs by experiment name, the three by
default; `--threshold`, none by default; a posterior trained without a variable to confirm with), `map` (a posterior, a
design and subset, the points) and `rough` (a model, a bounds file or a prior, an experiment and subset, the points).
Every flag maps one to one onto a stage argument. Each writes a record of kind `diagnostics`, naming the posterior it
read as its parent, as a calibration does; `artifacts list` and `show` read them.

**E. The development reading**: the report on stage 1's two-variable average at the three designs; with a threshold
the session states and reports, its "needed" claims confirmed by stage 1's position-only average (no new training); the
map at the decision's points; the rough report on `development-two`. Reported to the owner with the commands.

### Stage 3: the window, the guide and the walkthrough

- **The report's page**, opened from the Checks step for the posterior in use: the designs (the three by default, others
  by experiment), the threshold (blank), the map's points; run as a check runs, with its run page; its result a table
  of designs and subsets by parameters (each narrowing), the principal directions, the log ratio, the coverage, the
  "rarely drawn" marks, and, with a threshold, the "needed" claims and their confirmation. The rough version is offered
  at step 1, beside the experiment picker, for the chosen experiment, before any training.
- **Step 5's table of recordings** says which of the experiment's variables the observation records (all by default),
  and reads each file's columns.
- **Records** lists the report's records under its kind; the window's remembered selections follow `CLAUDE.md`'s rule
  (a selection remembered, a science knob and the threshold opening at their built-in value).
- **The guide**: `science.md`'s "Identifiability limits" rewritten from the report's development reading;
  `recordings.md`'s "The experiment file"; `command-line.md`; `window.md`; `architecture.md`; `testing.md`; the
  walkthrough gains the report's rows, and its sections A to E lose their dead instructions (stage 4's leftover).

## 6. The gates

On each stage's final head, the fast gate alone: one `pytest -m "not slow"` process, in the background, logged, through
a script like stage 4's `gates/fast_gate.ps1`, both environment settings cleared. While building, after touching the
fused simulator's modules or the set path, their card tests run alone as a quick check, not a gate. A new time of record
goes in `docs/guide/testing.md` and STATE's gate table together. After every task: the tree clean; the set path's
recorded digests and the kernel's sources unchanged for a one-variable experiment; the real `Artifacts/` empty.

## 7. Constraints carried

Every knob an argument; no public stage mutates its configuration; every pre-spend refusal a `Refusal` with a field
key, the front ends naming the control; nothing shippable cites the working record (a new label-shaped token gets its
allowlist entry in the commit that introduces it); development trainings an hour or less each, the card to themselves,
at least three seeds wherever two designs or two sets of variables are compared, nothing under `Artifacts/`; a new
dependency only on the owner's yes; `CLAUDE.md` changed only on the owner's yes, each change its own commit; one pytest
process at a time, no source edit while a suite runs; a failed comparison, a missed bar or a failed check to the owner
before anything more changes.

## 8. Calls made without the owner

- The test variable `p`, scale 1, noise 0.05; `keep` 1 for `x` and 0.5 for `p` in `development-two` (the
  open probability alone not drawn, to protect the position-alone bar).
- Variables hidden per observation; a hidden variable simulated, then zeroed.
- The statistics between variables a set of their own, chosen by default for several variables, refused for one.
- The encoder's presence flags only for an experiment of several variables, so that one variable computes as today.
- The bar of stage 1, I: three seeds a side, averaged, the seeds' spread as the largest less the least single score.
- Files of several columns in the experiment's order; the refusals of section 5, stage 1, F.
- A subset of variables named when a stage runs, never in the experiment file; the bench experiment's format unchanged,
  the subset in the observation record.
- The bar's held-out observations simulated once from the position-only designs and read by both averages; an hour of
  wall clock a training, passes and rows reported beside each score.
- The map taken on the representation the flow is conditioned on; a "needed" claim confirmed by a posterior trained
  from the same prior on the same experiment without the variable, read at each named design without it.
- The report's measures: narrowing as the floor measures it; principal directions in log-parameter coordinates against
  the prior's covariance; 1,000 observations a design; "rarely drawn" under 1 % of 100,000 drawn designs.
- An average's map taken on each member; the rough report on the generic and between sets, its covariance shrunk.
- The development reading's threshold, stated with its results; confirmations from stage 1's position-only average.

## 9. Left to the builder

The between set's bands and lags; the encoder's widths for several variables; the cloud's size and the finite
differences' steps; the criterion of the derivative measurement (stated in stage 2's plan before it runs); the report
record's layout; the window's layouts through the redesign's own process; the order of tasks within each stage.
