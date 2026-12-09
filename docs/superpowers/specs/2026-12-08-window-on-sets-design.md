# The window on the new design: design (phase 4, stage 3 of the observation design)

**Date:** 8 December 2026. **Status:** APPROVED by the owner on 9 December 2026 ("Yes"). Written in the session started from
`docs/superpowers/prompts/2026-12-08-observation-design-phase-4-stage-3.md`, read against HEAD `dcd7ebb5`. The
authority stays with phase 4's design (`2026-12-02-sets-and-deletions-design.md`, section 5, "Stage 3: the window on
the new design", and decisions 1, 12 and 13) and, for the look and the process of the window, with the window
redesign (`2026-10-05-window-redesign-design.md`). This document settles what those leave open and records the
owner's decisions of 8 December. The session's ledger and the readers' maps are in the untracked workspace
`.superpowers/sdd/2026-12-08-sets-stage-3/` (`progress.md`, `window-map.md`, `stage-2-digest.md`, `layouts/`).

## 1. Intent

Stage 2 closed with the new design passing its pass rule, by averaging three trainings. It is reached only from the
command line. This stage moves the window onto it alone (decision 12): a person picks the typed model and an
experiment, builds a prior, trains an average of several trainings, runs the pass rule and the informing checks,
infers from a table of recordings or a simulated cell, and narrows around one observation, from the window. Today's
design stays reachable from the command line until stage 4 deletes it. The owner's first full-size training of the
new design starts from this window, after phase 4.

**Goals.** Every step of Parameter inference on the new design, in the approved look, with its kept trainings and
their resume, the pass rule's readings, and what is remembered; the half-step calibration check the owner asked for
before the deletions, run first.

**Non-goals.** The family editor (the part of an experiment training draws designs from); user-written statistic
sets; the deletions of today's path (stage 4); channels beyond the first; a change to the simulator's step.

**Anti-goals: failures even if it runs.** A page that claims more than a check shows (the predictive check is not
sharp; thirty-two recordings narrow the posterior barely more than two; the drive track changes the answer far less
than the spectrogram); a remembered value that silently changes a run (an amplitude, a frame interval, a science
setting, a seed); a kept training the window lists but cannot resume, or one it cannot list; anything the command
line computes differently except the built-in sizes the owner chose (decision 6 below) and the inputs it refused
before and now takes (a round of an average).

## 2. The owner's decisions (8 December 2026)

Put in three dialogs, each question with a plain background and a recommendation; every answer was the
recommendation. The layouts were chosen from pictures (section 5).

| # | Question | Answer |
|---|---|---|
| 1 | Averaging in the Training step | "Trainings to average", 1 to 8, opens at 3. Start trains them one after another, each from its own seed and each kept after every pass, then saves their average as the posterior in use. The run's page says "Training 2 of 3"; a stop resumes the one in progress and goes on. The saved view also averages finished trainings picked by hand. |
| 2 | The narrowing round with averages | A round of an average: the region drawn from the average's draws; the round trains as many trainings as the average had, all in that region, and saves their average. Engine work, inside the kept-training code (no kept training exists to lose). |
| 3 | The experiment form | The bench part in step 5's table: each recording's file, its drive (none, one tone or two, each a frequency and an amplitude) and its frame interval; saved as an experiment file when the inference runs. Training's family picked from the shipped files; a family editor later. |
| 4 | The models | Step 1 lists only the models the new design trains (the typed 3D model). Step 2 builds the prior with the Nadrowski twin's stability screen and says so; a saved prior over the same box loads. The built-ins stay on the command line until stage 4. |
| 5 | The pass rule on Checks | A row per design (two spontaneous recordings; the bench design; the largest), each running both deciding checks there and reading Passed only when both pass; one button runs all three (about 50 minutes at the development size); headline "The pass rule: passed at n of 3 designs". |
| 6 | The size Training opens at | What passed, in the engine: 32,768 rows a pass, 4,096 validation rows, 6 hours a training; `sets train`, `sets round` and `sets timing` then open at these too. |
| 7 | The frame interval | Blank at every launch, never remembered; one box "Frame interval of every recording" fills every row, and a row can differ. |
| 8 | The half-step calibration check | The first task of this stage, beside the window's first task. |
| 9 | Inference on a simulated cell | Kept: a cell file's values simulated at a design the person picks, its recordings saved with the truth, then inferred as from files; a round around it reports whether the truth lies inside its region. |

## 3. Approaches considered

- **How the window moves.** (a) The steps rebuilt in place on the new design, today's controls removed once
  (chosen, decision 12; phase 4's spec 4, "the window before the deletions"). (b) Both designs in the window, chosen
  at step 1, until stage 4: a larger stage, today's controls removed a stage later. (c) A new part beside Parameter
  inference: two chains of steps meaning the same thing.
- **Averaging** (decision 1). (a) Several trainings in one run, then the average (chosen). (b) One training a run,
  averaged by hand. (c) As (a), one by default.
- **Narrowing an average** (decision 2). (a) A round of the average, averaged in its region (chosen). (b) One member
  narrowed, one network. (c) The round left on the command line.
- **The experiment form** (decision 3). (a) The bench part typed in step 5's table (chosen). (b) A full experiment
  page. (c) Files picked only.
- **The models** (decision 4). (a) Only the new design's models (chosen). (b) All, the rest greyed. (c) Priors loaded
  only.

## 4. The engine changes

Each is a public stage or composition with its arguments, reached by the command line where noted, every refusal a
`Refusal` with a field key named in the window's table.

- **A. The built-in sizes** (decision 6): a set training's pass 32,768 rows, its validation 4,096, its wall-clock
  budget 21,600 s (the tool's `--budget-minutes` 360), for `sets train`, `sets round` and `sets timing`;
  `sets smoke` keeps its own sizes. The guide's pages and the tool's help follow. The 3,300 s default lives in code
  `set_fit_state.SET_FIT_CODE` names (`SetRecipe`, `_knobs`), so A too makes every kept set training unresumable: the
  fits are listed (real store and scratch stores) before A as before C.
- **B. An averaged training** (decision 1): a composition that trains K set trainings in turn on one prior and one
  experiment, each from its own seed (drawn and recorded, or derived from one given seed), each kept after every
  pass as today, then writes their average (`sets average`'s stage). A stop or failure names the members finished and
  the kept training of the one in progress; a resume takes them and goes on. On the command line,
  `sets train --trainings K` (default 1, today's single training).
- **C. A round of an average** (decision 2): the region drawn from the average's draws given the observation, along
  its principal axes in the first member's coordinates; K narrowed trainings in that one region, each its own seed,
  each kept and resumed as a round is; their average written as a narrowed average (loaded only with the consent to
  read a narrowed posterior; read by every check in its region). The average stage accepts narrowed members of one
  region and refuses members of different regions. `sets round` takes an average as its parent. This edits code
  `set_fit_state.SET_FIT_CODE` names: every kept set training is made unresumable (none exists: `artifacts list fit`,
  8 December, "nothing here yet" in the real store; the scratch stores' fits are listed before the edit).
- **D. A simulated cell at a design** (decision 9): a stage that simulates a cell file's values at a design's
  recordings on the card, writes the recordings and an observation that records the truth, so that `sets infer`'s
  reading and a round's truth containment work as for files. On the command line, a mode of `sets infer`
  (`--cell`, `--design`).
- **E. The bench experiment written from the table** (decision 3): an experiment file in the model's `experiments/`
  folder, named after the observation, its conditions the table's drives, its recordings the files' lengths, its
  channel, frame interval and family the posterior's training's; written in the experiment reader's canonical form;
  a file of that name with other content is refused, one with the same content reused.
- **F. Use of each part of the input on an average**: run on each member in one run, reported per member.
- **G. The twin's prior from the window**: the prior stage run for the twin (Nadrowski) over the typed model's own
  bounds file, which lists the same parameters in another order, so that the prior, the configuration and every
  posterior share that file's order (a prior and a set posterior are refused by a configuration of another order,
  `set_records.py`). If the prior stage refuses the twin over that file, the typed model's configuration is built
  from the twin's file instead, and step 2's bounds picker lists the twin's tier-1 file for the typed model, saying
  why (the builder settles which, test-first). Either way, stage 2's development posteriors (trained over the twin's
  file) load only in a configuration of their order; they are scratch records and nothing depends on them.
- **H. The half-step calibration check** (decision 8, the owner's of 8 December): a calibration whose observations
  are simulated at half the step (`sets sbc --half-step`, its record saying so), run on the fresh trio's average
  (`dev_long_avg456`, in stage 2's scratch store, never moved) at the three designs, judged against the same lines.
  A pass: the step is fine enough for what the posterior is used for. A miss comes to the owner before anything is
  deleted. Built test-first; a run of minutes from the command line, the card to itself. Truths at half the step are
  drawn inside the simulator's fine-step guard at half the step, narrower than the training prior, so each design is
  also calibrated at the step on the same truths (the same seed and guard) as the control: a miss at half the step
  that the control does not share is the step's. A pass is coverage at every line at all three designs; the floor
  is reported.
- **I. The observation named**: `infer_sets` and D's stage take the observation's name (today the observation is
  written unnamed), refused when taken, as today's inference names its observation.
- **J. The pass rule as a stage**: a composition that runs, at full size (calibration 1,000 observations of 1,000
  draws; the predictive check 100 observations), the calibration and the predictive check at one design or all three,
  writes each check's record as today, then a `diagnostic` record of the variant "pass rule" naming them, each
  design's verdict and the whole rule's. The floor's bar, 0.69, becomes a named constant of the engine, judged at the
  two-recording design on a box of tier-1's twelve parameters (T reported apart) and reported, not judged, on any other
  box. The window reads the newest pass-rule record of the posterior in use; a check run at a smaller size never
  decides. On the command line, `sets pass-rule --posterior REF [--design NAME]`.

## 5. The window, page by page

The layouts are the owner's, chosen from pictures (the workspace's `layouts/layouts-v1.html`, fourteen screens in
the approved look; 8 and 9 December): every screen as drawn, and of the three drawn two ways, **4B** (a training's
run page: a strip per training, each with its own short time axis, its state word and its passes, then "Averaging"
as a last line; the recommendation was one axis), **5B** (Checks: a block per design holding its calibration and
predictive readings as sub-rows, the informing checks and the tools below; the recommendation was one table) and
**7B** (the table of recordings grouped by drive: a drive typed once, its kind, frequency and amplitude, with its
files listed under it, the spontaneous recordings a group of their own; recommended). The pictures' figures that are
not stage 2's are drawn for the picture only (the note under the window says which).

- **The chain and Home.** Six steps as today. Training's held text names an average ("tier1_avg, average of 3");
  an unfinished averaged training reads "Unfinished: training 2 of 3, pass 41". Home's next step offers the kept
  training's resume as it does today.
- **Step 1, Model and options.** The typed 3D model alone, with a line saying the built-in models are trained by
  today's design from the command line until they are removed; the experiment for training, a picker over the
  model's `experiments/` folder, opening on `development` when nothing is remembered, its family summarised under it;
  the plan row; "Rarely changed": the statistic sets (the generic numbers, whole or by group; the learned part;
  today's hand-made features), opening at the hybrid at every launch; Units. Gone: the kind of observation, the
  frequency-response rows, the rotation.
- **Step 2, Prior.** As today, the bounds files from the typed model's own folder; "Before you start" says the prior
  is screened by the Nadrowski model's stability screen, which shares this model's parameters, until PRISM screens
  with the model's own simulator.
- **Step 3, Training.** Main: "Trainings to average" (opens at 3), "Time for each training" (6 h). Rarely changed:
  rows a pass, validation rows, most passes, seed (blank: drawn and recorded; never remembered). "Before you start":
  the prior, the experiment, the total time ("3 trainings of up to 6 hours each: about 18 hours on the graphics
  card"), the memory limit. Kept trainings of the new design listed with Resume and Delete (an averaged training's
  member says which of how many). The saved view: saved set posteriors with their kind (one training, average of K,
  narrowed) and whether they passed the pass rule; "Average saved trainings" (2 to 8 finished single trainings of one
  design). Gone: batches, simulations per batch, width, depth, "Continue or start new", the Fisher rows, "Expected
  epochs" (the timing check gives the estimate).
- **The run's page for a training.** The sentence and the stage line say which training of how many is running and
  its pass; the time axis spans the run; the validation loss per pass; the engine's `[sets]` lines read into
  sentences (a pass, a stop at the cap, a resume, the average's write); "Stop training…" says what is kept (every
  finished member, and the one in progress up to its last pass).
- **Step 4, Checks.** Deciding: the pass rule, a row per design (decision 5), each its calibration (coverage of each
  parameter at 0.5, 0.8, 0.9 and 0.95 against its line; the floor, judged at the two-recording design and reported at
  the others) and its predictive check (flagged of 100, at most 4 pass); "Run the pass rule at all three designs".
  Informing (read "Done", never Passed or Failed, and "Look closer" where a reading crosses its line): the step check
  at the bench design (the classifier against chance, the paired difference in errors, beyond 3 named); use of each
  part of the input (each member of an average); timing of a short fit (before the run); the card test (a tool, in a
  scratch store). A check's result page shows its readings in full; the predictive check's references are reported,
  not judged, with the sentence that the check is not sharp. Today's twelve checks leave the page. For a narrowed
  posterior (a single round or a narrowed average), whose checks run only at its round's own design, the three
  design rows read "Does not apply" and one row, "At its round's design", runs the calibration and the predictive
  check there and decides for it ("passed at its round's design").
- **Step 5, Inference.** "Run on": your recordings, or a simulated cell. Your recordings: the table (decision 3) and
  the frame-interval box (decision 7); a refusal marks its row with the engine's sentence. A simulated cell: the cell
  file and the design. Rarely changed: posterior draws; the drive's phase at the first frame (0 rad). The observation
  is named (required). The result: each parameter's 5 %, median and 95 % (and the true value for a simulated cell);
  each recording read against what training saw, inside or outside, naming the number out of range; a warning, never a
  stop; and "Check this observation against the posterior's draws", the predictive check of the observation
  (`sets ppc --observation`), informing. The bench experiments the window writes go to a folder of their own,
  `experiments/bench/` in the model's folder, so that the training picker (the top of `experiments/`) and the pass
  rule's three designs never list them; step 5 can fill the table from a saved one. "Before you start" on Training
  and the Narrowing round names, as Attention and never blocking, any file under the model's folder that git does not
  hold as committed, since the run's records are then stamped as made from a changed tree.
- **Step 6, Narrowing round.** The observation (observations of the new design), the region level (0.999; below 0.99
  warns), the directions narrowed (5), the trainings (shown, the parent's count), time for each training, and
  Training's rarely changed settings. Kept rounds listed with Resume.
- **Records.** Mode reads "sets", "sets, average of K" or "sets, narrowed"; Width becomes Design (a posterior's
  experiment, an observation's recordings); calibrations and diagnostics show their check and design, read from their
  results. Records of today's design stay listed and readable.
- **What is remembered** (keys under new names; a key an older build left is ignored, never restored): the model;
  the experiment for training; the bounds file; the saved prior; the saved posterior; the training's size (trainings to
  average, time for each training); the table's files, drives' kinds and frequencies; the cell file and the design to
  simulate it at; the narrowing round's observation and size. Never: amplitudes, frame intervals, the statistic sets,
  seeds, names and notes, consents.
- **Plans** hold the new settings of steps 1, 3, 4 (the checks' sizes) and 6 under their headings, and lose today's.
- **The refusal table** (`core/gui/fields.py`) names a control for every key the new design raises.

## 6. Tests, the walkthrough and the gates

Test-first for every behaviour. The window's suites that pin today's controls are rewritten to the new pages, each
pin's fate stated (a pin on behaviour carried over, a pin on today's controls rewritten or retired). New card tests
for the engine changes are counted by file in `CLAUDE.md`'s sentence on the owner's yes. The display walkthrough gains
rows from G71 for what only a real screen shows. The gates on the stage's final head as the prompt gives them.

## 7. `CLAUDE.md`

Each line this stage makes false is shown to the owner word for word in the task that makes it false, for a yes, each
its own commit: the remembered selections ("the model and the kind of observation", the χ displays of "Model and
options"); "A set training (`python -m core sets train`, which no window reaches yet)"; "today's lists of kept
trainings skip it"; the window's route of a resume; the card tests' counts.

## 8. Calls made without the owner

The owner checks these while reading; each is struck by a word.

- Every window run is a stage the command line also reaches: `sets train --trainings K` (default 1, today's single
  training), `sets infer --cell --design`, `sets sbc --half-step`, `sets pass-rule`, and `sets round` taking an
  average as its parent (4B to 4D, 4H, 4J).
- The pass rule as an engine stage with a record of its own, the floor's bar a named engine constant, judged on a
  tier-1 box only; only full-size checks decide (4J).
- A narrowed posterior decides at its round's own design; the three design rows do not apply to it (section 5).
- The bench experiments in `experiments/bench/`, apart from the training families; uncommitted files under the
  model's folder named as Attention before a long run (section 5). This adds a line to `CLAUDE.md`'s description of
  the model's folder, on the owner's yes.
- The half-step check's control: the same truths calibrated at the step (4H).
- The predictive check of one's own observation offered on the inference's result (section 5).
- The experiment picker opens on `development` when nothing is remembered; the statistic sets open at the hybrid at
  every launch.
- Use of each part of the input on an average runs on each member, reported per member.
- Records' Width becomes Design; Mode names an average and a narrowed posterior.

## 9. Left to the builder

The composition's and the stages' exact signatures; how the window keeps an averaged training's members between a stop
and a resume; the bench experiment's file name rules; the tests' split by suite; the walkthrough rows' wording.
