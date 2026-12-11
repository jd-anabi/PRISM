# The retrain runbook

Checked against commit ff7f5cb7.

The next full-size training: a posterior of the typed 3D hair-bundle model, trained on sets of
recordings drawn from its development experiment, over the tier-1 box, as the average of three
trainings of six hours each; then the pass rule at its three designs, and one narrowing round that
certifies it. It runs in the window, and its owner starts it. Every step below names the control by
the words the window shows: the part of the rail (Home, Parameter inference, Records, Settings), the
step (1 to 6), the field and the button. The few things the window cannot do are gathered in
[What stays on the command line](#what-stays-on-the-command-line), each with its reason. The
reasoning behind each setting is in [The science behind the settings](science.md), and every field
of the window has its help beside it.

No training of this design has yet been made from the window at full size, and no narrowing round of
it at full size at all. Every time below is an estimate, and each says the run it was measured on:
the development runs of December 2026, made from the command line in a store of their own, at a
memory limit of 6 GiB, on this computer's card. They are named by their records' names:
`dev_long_seed1` to `dev_long_seed6`, six single trainings of six hours, and `dev_long_avg` and
`dev_long_avg456`, the averages of the first three and of the last three.

## Decisions

Each decision, with its reason.

**The typed 3D model, `HAIRBUNDLEGATINGSPRING3D`.** It is the model the window trains on sets of
recordings: a model of your own that runs at its entry points, shares its parameters with the
built-in Nadrowski model, and holds an experiment in its folder of experiments
([Supported models](window.md#supported-models)). The built-in models are trained by today's design,
from the command line alone.

**The tier-1 box, `master_tier1.txt`, from the Nadrowski model's folder of bounds files.** The master
box samples the gating-spring energy twice, and nothing holds the two samples to agree, so the bath
temperature they imply is spread over decades. The tier-1 box infers the temperature T, in (280,
310) K, in place of f_scale, and derives the force scale from it
([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)):
thirteen parameters in all. Temperature is an assumed input: every report marks it "(assumed
input)", and the pass rule judges it like every other parameter. The file is the twin's because the
prior is screened by the Nadrowski model's stability screen, which takes the parameters by their
place in its own order, which its files keep and the typed model's own do not; the Prior step lists
only the twin's files for this model, and says why.

**A fresh prior, built on that box.** A training's record names its prior by id and fingerprint, and
a kept training is held to it, so a prior built for this run belongs to this run. The prior is the
Nadrowski model's stability screen over the box, read as the typed model's training takes it
([The prior](science.md#the-prior)). The development prior, `dev_prior`, built on this file at the
Prior step's usual settings, took about two minutes on this card on 4 December 2026, and said that
no clusters were found, defaulting to one: on this box nearly all of it is stable, and that warning
is expected.

**The development experiment.** The posterior is trained on rows each a set of recordings, drawn
fresh every pass from the experiment's family: from one to 32 recordings of 1 to 10 s at a frame
interval of 1 ms, up to eight of them spontaneous and the rest under up to twelve conditions, each a
drive of one or two tones at the entry point F, from 2.26 to 226 Hz and from 0.1 to 6 pN
([The experiment file](recordings.md#the-experiment-file)). Step 1 opens on it, and the line under
the list says its family in one sentence. A bench recording made at another frame interval is
refused by a posterior trained for this one: a bench at another camera's rate needs an experiment of
its own, and a training for it.

**Each recording read whole.** The generic numbers, whole, and the learned part, which reads each
recording's trace and spectrogram: the statistic sets step 1 opens at, under "Rarely changed", and
the ones the development runs read ([The statistic sets](science.md#the-statistic-sets),
[The set encoder](science.md#the-set-encoder)).

**Three trainings of six hours, averaged.** A single network of this kind tends to come out
over-sure, and averaging several trainings from their own seeds is the remedy
([An averaged set posterior](science.md#an-averaged-set-posterior)). In December 2026 single six-hour
trainings of the development experiment missed the pass rule at two seeds of three, and both
averages of three passed it ([The pass rule](science.md#the-pass-rule)). The Training step opens at
three trainings of six hours, with 32,768 rows a pass, 4,096 validation rows and at most 1,000
passes, the set trainer's own sizes; a training also stops when 20 passes bring no improvement. The
flow is the set trainer's own, a neural spline flow 128 wide and 8 deep; the window sets no network.

**No plan needed.** Every setting this run takes is the one its box opens at, at every launch, and
the model, the experiment, the bounds file and the prior are selections the window remembers
([What the window remembers](window.md#what-the-window-remembers)). A plan may still be saved from
step 1 (**Save as a plan…**), committed with the inputs, and filled from; it is not needed.

**The verdict rule: the pass rule, at its full sizes.** The posterior passes when it passes at each
of the three designs, `spontaneous-pair`, `bench` and `largest`: at each, a calibration of 1,000
observations of 1,000 draws, every parameter's coverage at 0.5, 0.8, 0.9 and 0.95 at or above its
line four binomial errors under the level, and a predictive check of 100 observations flagging at
most 4; at the spontaneous pair, the floor, the posterior's narrowing at or under 0.69
([The pass rule](science.md#the-pass-rule)). It is fixed in the code before the run, so the gate
cannot be bent to the result, and no box of the window changes its sizes. The rule's seed is drawn
and recorded, and its three designs' checks all draw from it: the three verdicts are paired readings
of one set of truths, not three independent trials.

**The certification round.** Before this posterior meets a bench recording, one narrowing round
around a cell whose truth is known: `master_spont_tier1.txt`, simulated at the bench design. It
checks end to end that a round drawn from this posterior keeps the truth inside every direction it
narrows and passes the pass rule at its round's design
([Narrowing a set posterior](science.md#narrowing-a-set-posterior)). A round of this design has run
only at small size.

**The memory limit at 6 GiB.** The development runs ran at it, and the 1 October 2026 run of today's
design died at batch 237 with none. It caps what one batch, or one call of the set simulation, may
plan to hold on the card.

## How long it takes

Every figure here is an estimate from the development runs, not a measurement of this run.

- **The prior**: about two minutes (`dev_prior`). The Prior step's button says how long the last
  build on this computer took.
- **Each training**: up to six hours. A pass took 71.5 to 75.1 s on average in each of the six
  development trainings, which made 257 to 302 passes; four of them reached the six-hour limit, and
  two stopped on their patience, after 332 and 307 minutes. Three trainings: about 18 hours, which
  the Training step's "Before you start" says ("3 trainings of up to 6 hours each: about 18 hours on
  the graphics card.").
- **The averaging**: a few minutes.
- **The pass rule**, at its full sizes on the two averages: the calibrations under a minute a design,
  the predictive checks about 42 s at the spontaneous pair, 69 to 82 s at the bench design and 2,727
  to 2,823 s at the largest: about 50 minutes in all.
- **The narrowing round**: as many trainings as the posterior averages, three of up to six hours, each
  at the observation's design: about 18 hours more, its pass rule at its round's design alone after
  it. No full-size round has run, so nothing measures this.
- **A stop** loses at most the pass in progress: about 75 s at these sizes.

## Pre-flight

In this order. Nothing here trains, and any item can stop the run.

1. **The card tests of the path**, from the command line, after any change since they last passed to
   the code a training on sets of recordings runs
   ([What stays on the command line](#what-stays-on-the-command-line)). The Prior step's build runs
   the Nadrowski model's stability screen on today's simulator, so after a change to code that moves
   its tensors the card smoke gate passes as well.

2. **This computer, in Settings.** Under "This computer", **Memory limit**: choose "Limit each batch
   to" and type 6 (GiB). The limit is remembered for this computer, and the Training and Narrowing
   round steps' "Before you start" name it: "Memory limit: 6 GiB for each batch of simulations (set
   in Settings, This computer)." `PRISM_VRAM_CEILING_GIB`, when it holds a number in the environment
   the window starts in, takes precedence, and Settings then says so; the desktop shortcut starts
   PRISM with Explorer's environment, so the variable reaches the window only through `run.bat`
   started from a shell that set it ([Launching PRISM](getting-started.md#launching-prism)). Leave
   "Keep this computer awake while a run is live" ticked: PRISM then asks Windows not to sleep until
   the run ends, and a shutdown or a sign-out shows PRISM's reason and waits for an answer.

3. **Step 1, Model and options.** Model "Hair bundle, gating spring, 3D (typed)"; "Experiment for
   training" development, whose family the line under it says; leave "Rarely changed" as it opens.
   Press **Apply model and options**. A session that holds work asks "Start a new session?" first:
   **Apply and start a new session** releases it, and deletes nothing.

4. **Step 2, Prior.** **Build a new prior instead…**; Bounds file `master_tier1.txt`, whose line says
   the box's thirteen parameters; the sweep's settings as they open; a Name not taken; then **Build a
   new prior**. "Before you start" says
   "The prior is screened by the Nadrowski model's stability screen, which shares this model's
   parameters, until PRISM screens with the model's own simulator." Close what uses the card first
   (item 7). Its record's text says how much of the box was stable: nearly all of it, and a warning
   that no clusters were found, defaulting to one, is expected and does not stop the run.

5. **Step 4, Checks, its two tools.** "Timing of a short fit" and "The card test" need only the prior
   and the experiment in use, so they run before any training; each decides nothing.
   - **Timing of a short fit**, **Run**: one pass and its validation of the training the Training
     step would start, at its sizes, and the training's length estimated from them up to its cap. A
     pass far slower than the development's 71.5 to 75.1 s means the card is not as it was: look for
     another program on it, and tell the owner before the run.
   - **The card test**, **Run**: trains, checks and infers at a small size on the card, in a scratch
     store that goes with it, and keeps nothing but its result in the run's history. It must pass.

6. **The inputs committed, the revision noted.** See that `git status --short` prints nothing: an
   untracked file counts as a change too. The Training step's "Before you start" says, marked
   Attention, each file under the model's folder that git does not hold as committed; commit it
   before the run. A folder git does not track still counts, an editor's settings folder say. Two
   ways clear it without touching a tracked file: list it in `.git/info/exclude`, the repository's
   own list of files to pass over, or move it out of the repository. A line in `.gitignore` would do
   it too, but that is a tracked file, so it is the owner's choice, and it is committed before the
   run. Every record stamps the checkout's revision and whether the tree has changes when it is
   written, the posterior at the very end of each training. Then note `git rev-parse HEAD` with the
   time. Both are command lines.

7. **The card and the computer to the run**, just before the start, and kept so while it runs.
   - Close every program that uses the card, browsers first. In Settings, "Free graphics-card
     memory" with **Read now** reads what is free while no run is live.
   - While the run is live the card is its own: no pytest (the fast gate runs its card tests on the
     card), no card gate, no other PRISM command. PRISM keeps one window; a second start brings the
     open one to the front.
   - **No edit under `core/`, of the model's file, its units file, the bounds file or the
     experiment, and no commit while the run is live.** A posterior stamps the checkout's revision
     and whether the tree has changes when it is written, so a commit of any file during the run,
     documents included, moves that stamp. Whether an import late in a run reads an edited file is
     not established. The same holds for as long as a training is kept, live or stopped: a kept
     training is held to its prior, its experiment's family, its statistic sets, the model's file,
     the units file, its settings, the code that trains the network, the libraries, the card's
     kernel sources and NVRTC's version, and an edit inside that code, a comment included, makes
     every training kept before it unresumable ([Resuming](#resuming)).

## The run

Step 3, Training, with the new prior in use. Leave "Trainings to average" at 3 and "Time for each
training" at 6 h 0 min, and "Rarely changed" as it opens: Rows a training pass 32,768, Validation
rows 4,096, Most passes 1,000, Seed blank ("Blank: drawn and recorded."). Read "Before you start"
first. It should say:

- "The prior in use is <the new prior>, 13 parameters, chosen in step 2."
- "The experiment is development, chosen in step 1: …", with its family.
- "3 trainings of up to 6 hours each: about 18 hours on the graphics card."
- "Memory limit: 6 GiB for each batch of simulations (set in Settings, This computer)."
- No Attention line for a file not committed.

Type the Name (`tier1_avg`, say) and a one-line Note, then press **Start training**.

The run's page then stands in the step's place, and the foot of the rail says where it is; Ctrl+R
goes back to it from anywhere. The page shows a strip a training and the averaging last, each with
its own short time axis; a line above them, "Now: …; training 2 of 3, pass 41"; the validation loss
of the training in progress by pass, its best pass ringed, the best an earlier training reached as a
dotted line; "If you stop now", what a stop would keep and lose; and the messages, newest first.
**Show the full text** shows every line the run wrote, and **Open the file** opens its dated text
file, kept in the `runs` folder beside the settings file (`%APPDATA%\PRISM`). Closing the window
asks first, "Keep running" preselected.

## What to watch

Training by training, as the run's page says it. The engine's own lines are in the full text, and
each record's lines are also in its `log.txt`.

- **Each training's start.** "Training 1 of 3 began, from seed …." and "The training began: 32768
  rows a pass, 4096 validation rows, at most 1000 passes, seed …." The trainings take the seed drawn
  and those after it.
- **Each pass.** "Pass … ended; the best so far is pass …." The full text's line of the pass gives
  its training and validation losses, its learning rate, its calls of the set simulation, and the
  rows and recordings it left out because they were not finite, and the rows drawn again: a few now
  and then is survivable; a pass that leaves out a large share of its rows is not, and is for the
  owner. A pass takes about 75 s; a silence twice as long as the last pass took is a warning.
- **Each training's end.** "The training ended … after … passes and …; its best validation loss is …."
  "The training reached its time limit after … passes, before its patience ran out: it is cut
  short." is a warning, and expected at six hours: four of the six development trainings reached it,
  and their averages passed the pass rule.
- **The averaging.** "The 3 trainings are being averaged into '…'." then "The average is written:
  every recording a check reads is read by all 3 trainings' encoders." The page then says the
  posterior is saved, and it comes into use; the rail says of the Training step "Done".
- **A lack of the card's memory** fails the pass, and the window tries again on its own, up to three
  times in a row, after pauses of one, three and ten minutes; the page says when the next try
  begins, and **Stop trying** ends the tries. A try trains nothing again that was finished. A
  steady stream of such failures means the card is fuller than the limit allows for: look for
  another program on it. A failure of the card that is no lack of memory is not tried again; the
  page says that only closing PRISM and opening it again can help.

## Resuming

A run that stops keeps what it saved: every training finished, and the training in progress at its
last saved pass, kept as a record of the kind `fit`, which Records calls an unfinished training. The
fit is saved after every pass, so a stop, a failure, a power cut or a closed window loses at most the
pass in progress. While a training is kept, the rail says of the Training step "Unfinished:
training 2 of 3, pass 41".

**Stopping on purpose.** **Stop training…** asks "Stop training?" first: it says the training stops
when the pass in progress ends, up to about a pass from now, and under Kept. and Lost. what a stop
keeps and loses. "Keep training" is preselected, and until the stop is taken **Don't stop after
all** withdraws it.

**Resuming.** A training stopped or failed inside one of its trainings is resumed by **Resume the
training** on the run's page until PRISM is closed; one stopped between two of its trainings is
continued by **Continue** there. After a reopening, the Training step's "Kept trainings" lists each
kept training, "Training 2 of 3 of 'tier1_avg', stopped after pass 41", with **Resume** and
**Delete**, and each average begun and not finished, "Training 1 of 3 of 'tier1_avg' finished; 2 to
come", with **Continue**; Home offers the same. A Resume takes the settings the kept record holds,
the seed among them, whatever the boxes hold, reads nothing back first and makes its next pass at
once; the full text says "The kept training … resumes after pass …". A Continue trains the trainings
left, with the seeds and names a run that never stopped would have used, then averages them. Either
needs step 1 to hold the training's model and an experiment, and step 2 its own prior in use: Home's
**Continue with these** puts them back, and otherwise the row says what is missing. A kept training
with no name asks "Name this training" first, since a posterior needs one.

**What makes a kept training unresumable.** A kept training resumes only while what it was trained
with is unchanged: its prior, its experiment's family, its statistic sets, the model's file, the
units file, its settings, the code that trains the network (`core.SBI.set_fit_state.SET_FIT_CODE`),
an edit of a comment included, the libraries, the card's kernel sources and NVRTC's version. Another
display driver is warned about, not refused. Its row says why it cannot, in place of **Resume**, and
**Delete** removes it, asking "Delete this kept training?" with the passes it loses. Finish a kept
training you want before such an edit. A training's kept fit is removed once its posterior is
written; a finished training of an average begun stays as a posterior of its own, which Continue
reads.

## Gates

On step 4, Checks, with the average in use.

1. **The pass rule**, under "The pass rule": **Run the pass rule at all three designs**, which runs
   "Two spontaneous recordings", "The bench design" and "The largest design" one after another, in
   about 50 minutes; each row's **Run at this design** runs one alone. Its head line then says "The
   pass rule: passed at 3 of 3 designs", and the rail says of Checks "Done: 3 of 3 designs passed".
   Each design's result page gives the coverage at 0.5, 0.8, 0.9 and 0.95 with each line, the
   narrowing, the floor and the predictive check's flagged count. The rule decides; a design that
   fails stops the run for the owner. A rule stopped partway keeps the checks it finished and writes
   no record of its own.
2. **The checks that inform**, under "Informs, and a tool", each with **Run**: the "Step check" (do
   the recordings come out alike at half the step; Observations at each step 2,000) and the "Use of
   each part of the input" (how much the loss rises when each part of an observation is replaced by
   its mean, read member by member, each in its own coordinates; Held-out rows 8,192). They inform
   and decide nothing; their readings are written down with the verdict.
3. **The calibration at half the step**, optional, from the command line alone: whether the step is
   fine enough for what the posterior is read for
   ([The calibration at half the step](science.md#the-calibration-at-half-the-step)). On the
   development averages on 9 December 2026 it passed at all three designs.

Two readings are written down, not passed:

- **The loss curves**, on the run's page and in each training's record. A validation loss still
  falling when a training reached its time limit reads as under-fitting; one flat well before the
  limit, as a limit of what the rows hold.
- **The floor at the driven designs**, reported and not judged: no bar was measured there.

## The certification round

A narrowing round from the passed average, drawn around the simulated tier-1 cell at the bench
design.

1. **The observation.** Step 5, Inference: "Run on" "A simulated cell", Cell file
   `master_spont_tier1.txt`, "Design to simulate it at" the bench design, a "Name of the
   observation" and a "Name of the inference", then **Run inference**. The result gives each
   parameter's 5 %, median and 95 % in its unit, beside its true value; its observation is the one
   the round is drawn around. Its offers include **Narrow around this observation**.
2. **The round.** Step 6, Narrowing round: Observation the one just made, "Region level" 0.999 and
   "Directions narrowed" 5, as they open; "Trainings: 3, as the posterior in use"; "Time for each
   training" 6 h 0 min and "Rarely changed" as on the Training step; a Name. Read its "Before you
   start": what it uses, the total, the memory limit, "The posterior made here replaces the one in
   use in steps 3 to 5 and is valid only near this observation." Then press **Start the narrowing
   round**. Its region is drawn once, from the average's draws given the observation, along its five
   best-constrained axes; then three trainings are trained in it in turn, each at the observation's
   design, and averaged into a narrowed average. Watch it as the training, against the same limits.
3. **Its pass rule.** The narrowed average comes into use on steps 3 to 5 when its run ends; its
   result offers **Check this posterior**. Step 4, Checks: **Run the pass rule at its round's
   design**, the row "At its round's design". Its checks draw their truths inside the region, at the
   round's design; its floor is reported and not judged.
4. Optional, **a child inference**: step 5 again on the same cell and design with the narrowed
   posterior in use. Simulating the cell again draws new noise, so the observation is never the
   region's own, and the press asks "Run on another observation?": **Run inference anyway**. Its
   intervals are a record only: drawn on independent noise, they cannot be compared with the parent's
   interval by interval.

The round passes when both hold:

- the truth lies inside every narrowed direction: the round's page says for each direction narrowed
  whether the cell's truth lies inside or outside the region, a truth outside is a warning among its
  messages, and each narrowed training's record keeps the answers under `training.round`;
- its pass rule passes at its round's design.

A round that stops is resumed like the training: its run's page offers **Resume the training** or
**Continue** until PRISM is closed, and after a reopening the Narrowing round step lists it under
"Kept narrowing rounds", with **Resume** and **Delete**, or **Continue** for a round stopped between
two of its trainings, Home's **Open Narrowing round** leading there. "Resume trains on in the region
it was drawn in; the region is never drawn again." A narrowing round is not tried again on its own
after a lack of the card's memory: its failure is said at once.

That a round narrows the posterior no more than the data support is not a reading of this run. The
round's proposal guarantees it: the prior restricted to the region, never the posterior
([Narrowing rounds](science.md#narrowing-rounds)). The run checks it through the two criteria above.

A round on bench recordings follows the same steps, with "Run on" "Your recordings" in step 5. Its
drives are saved as a bench experiment, `experiments/bench/<observation>.json` in the model's folder,
when the inference starts: commit it before the round, which the Narrowing round step's "Before you
start" says, marked Attention, until it is.

## Afterwards

In Records, select the posterior: type its result in the Note box (the verdict and the gates in one
line) and press **Set**; then **Lineage report…** saves the posterior and every record it was made
from, back through the chain, to a file you choose.

Which record answers each gate. Records shows each record's manifest; the keys are under its `body`.

- The pass rule: the diagnostic of the variant `pass rule` (Records' Check, Design and Result
  columns say it), its `results.passes`, `results.full_size` and `results.seed`, and for each design
  in `results.designs` its `passes`, `least_coverage`, `floor`, `flagged` and `predictive_read`. Its
  parents name each check it read, as `calibration_<design>` and `predictive_<design>`.
- Each design's calibration and predictive check: the calibrations those parents name.
- The trainings: the average's parents `member_1` to `member_3`, and each training's
  `training.passes`, `training.stop` (`wall_clock` or `patience`), `training.minutes`,
  `training.best_validation_loss` and `training.seed`.
- The informing checks: the diagnostics of the variants `step` and `input use`.
- The round's truth: each narrowed training's `training.round`; its pass rule, as above, at the
  design `round`.
- The round's widths, a record: each inference's posterior summary and ground truth.

Every line a run wrote is in its dated text file in the `runs` folder, the sessions of a resumed run
each in its own.

## What stays on the command line

Only what the window cannot do, one line each, from the repository root in PowerShell.

- **The card tests of the path**: `docs/guide/testing.md`'s one command line in
  [The representation's card tests](testing.md#the-representations-card-tests), its exit checked
  with `$LASTEXITCODE`. The window's card test runs the command line's `sets smoke` at a small size;
  the suites' card tests also pin the trainer's resume, the average, the pass rule and the round on
  the card, which no check of the window does.
- **The card smoke gate**, after a change to code that moves today's simulator's tensors, which the
  Prior step's build runs: [The card smoke gate](testing.md#the-card-smoke-gate).
- **The calibration at half the step**, for each design:
  `python -m core sets sbc --model HAIRBUNDLEGATINGSPRING3D --bounds Resources/Models/nadrowski/bounds/master_tier1.txt --posterior tier1_avg --design spontaneous-pair --half-step`,
  then `--design bench` and `--design largest` ([sets sbc](command-line.md#sets-sbc)). The window's
  Checks step does not run it.
- **The revision**: `git rev-parse HEAD`, and `git status --short`, which must print nothing (item 6
  of the [Pre-flight](#pre-flight) says how to clear an untracked folder). The window reads no git; it
  only stamps the revision into each record.
- **The commit of the inputs**: `git add` of each file the Attention line names under
  `Resources/Models/hairbundlegatingspring3d/`, then `git commit`. The window saves a plan and a
  bench experiment but commits nothing.
- **The card's memory while a run is live**: `nvidia-smi --query-gpu=memory.used --format=csv`.
  Settings reads the free memory only while no run is live.

## Ready, and not ready

The code at this commit is ready for this run from the window: the six steps train the average,
check it by the pass rule, infer with it and narrow it, a training is saved after every pass, and a
kept training, an average begun or a round resumes from the window. The engine behind each step has
run at full size from the command line on the development experiment, the training and the pass
rule among it; the window's steps run that engine, and the suites pin each press with the engine
standing in. A long run is started by its owner, from the window.

It is not yet shown on a real screen at full size: no run of this design has been made from the
window at full size, and the window's steps of this design wait for their check on a real screen.
And no narrowing round of this design has run at full size: the certification round is its first.
