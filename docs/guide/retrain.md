# The retrain runbook

Checked against commit 752323ee.

The next full-size training, from a PRISM that holds no model to a posterior that has passed the pass
rule: the average of three trainings of six hours each, on sets of recordings drawn from an
experiment, checked at three sets of recordings, then narrowed once around a cell whose truth is
known. It is written for the typed 3D hair-bundle model, `HAIRBUNDLEGATINGSPRING3D`, with one variable
recorded or two, and says where a model of your own differs.

It runs in the window, and its owner starts it. Every step below names the control by the words the
window shows: the part of the rail (Home, Parameter inference, Records, Your own models, Settings),
the step (1 to 6), the field and the button. The few things the window cannot do are gathered in
[What stays on the command line](#what-stays-on-the-command-line), each with its reason. The reasoning
behind each setting is in [The science behind the settings](science.md), and every field of the window
has its help beside it.

The window says "set of recordings" where a record and the command line say "design": the three sets a
posterior is checked at are named so:

| in the window | in a record, and after `--design` |
|---|---|
| Two spontaneous recordings | `spontaneous-pair` |
| Your usual set | `bench` |
| The largest set | `largest` |
| At its round's set (a narrowed posterior's) | `round` |

No training of this kind has yet been made from the window at full size, and no narrowing round of it
at full size at all ([Ready, and not ready](#ready-and-not-ready)). Every time below was measured in
December 2026 on this computer's card, an RTX 5070 Ti, from the command line, at a memory limit of
6 GiB, and says on what.

## The model first

PRISM ships no model, and opens on **Start with a model** until it has one. If Your own models
(Ctrl+4) lists the model already, go on to [Decisions](#decisions).

**The hair bundle, from the folder you kept.**

1. On Home, **Import a model…**; or the button of the same name at the top of Your own models.
2. Choose the folder you kept, `hairbundlegatingspring3d`: the one that holds
   `HAIRBUNDLEGATINGSPRING3D.json`, not the folder above it.
3. Your own models opens and says what came in: "Imported. HAIRBUNDLEGATINGSPRING3D came in with its
   model file, its units file, 3 bounds files, 4 cell files and 9 experiments." Its row reads "3
   variables, 10 parameters, one drive." The folder it came from stays as it was.

What an import takes and refuses is in [Importing a model](recordings.md#importing-a-model), and how to
keep a copy of a model in [Keeping a copy of your models](getting-started.md#keeping-a-copy-of-your-models).

**A model of your own, typed.**

1. On Home, **Type a model**: its equations, its parameters and the range of each, then **Save model**
   ([The page a model is typed on](recordings.md#the-page-a-model-is-typed-on)). The ranges are saved as
   a bounds file, and the usual values as a cell of the same name, `default` unless you name them
   otherwise. Every parameter with a range is inferred: one you want held fixed is typed as a number in
   the equation.
2. Its experiment: Your own models, **Experiments** beside the model
   ([Typing an experiment](recordings.md#typing-an-experiment)). The first save of a model writes one,
   `default`, of spontaneous recordings of the first variable alone, with no measurement noise. Before a
   training of any length, type what you do record: the noise of your instrument, the drives, the
   frame interval, and how far your sets may differ.

Where the steps below name the hair bundle's files, take your own: `default.json` for the bounds file
and the cell, unless you named them, and your experiment for `development`.

**Do not change the model from here on.** A prior or a posterior is refused once its model's equations,
constants, drives or units are not the ones it was made with
([What a record keeps](getting-started.md#what-a-record-keeps)), and a training kept partway does not go on
after any save of the model at all, until its file is put back ([Resuming](#resuming)).

## Decisions

Each decision, with its reason.

**One variable or two.** The hair bundle's folder holds both experiments. `development` records the
bundle's position, x. `development-two` records the position and the open probability, p, in half the
sets a training draws, and the position alone in the others, so that its posterior reads either. Two
take longer to train as far:

| | one variable, `development` | two variables, `development-two` |
|---|---|---|
| step 1 says under the experiment | "It records x." | "It records x and p." |
| what reads each recording | the generic numbers and the learned part | the generic numbers, the numbers between variables and the learned part |
| three trainings of up to 6 hours | about 18 hours | about 18 hours |
| passes in a training of one hour | 48 or 49 | 26 |
| the pass rule at all three sets | about 50 minutes | about three and a half hours |
| the narrowing round | around an observation of x | around an observation of x and p, or of x alone, and its posterior reads recordings of the same variables only |

What a second variable is worth is read from two trainings, one with it and one without
([Was a variable worth recording?](window.md#was-a-variable-worth-recording)).

**The tier-1 box, `master_tier1.txt`, from the model's own folder of bounds files.** The master box
samples the gating-spring energy twice, and nothing holds the two samples to agree, so the bath
temperature they imply is spread over decades. The tier-1 box infers the temperature T, in (280,
310) K, in place of f_scale, and derives the force scale from it
([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)):
thirteen parameters in all. Temperature is an assumed input: every report marks it "(assumed
input)", and the pass rule judges it like every other parameter.

**A fresh prior, built on that box.** A training's record names its prior by id and fingerprint, and
a kept training is held to it, so a prior built for this run belongs to this run. The prior is the
model's own stability screen over the box, run on its own simulator with each parameter under its own
name ([The prior](science.md#the-prior)). On this box nearly all of it is stable, and a warning that no
clusters were found, defaulting to one, is expected.

**The development experiment.** The posterior is trained on rows each a set of recordings, drawn
fresh every pass from the experiment's family: from one to 32 recordings of 1 to 10 s at a frame
interval of 1 ms, up to eight of them spontaneous and the rest under up to twelve conditions, each a
drive of one or two tones at the entry point F, from 2.26 to 226 Hz and from 0.1 to 6 pN
([The experiment file](recordings.md#the-experiment-file)). Step 1 opens on it, and the line under
the list says its family in one sentence. A posterior reads recordings made at the frame interval it
was trained for and no other: a camera at another rate needs an experiment of its own, and a training
for it.

**Each recording read whole.** The generic numbers, whole, and the learned part, which reads each
recording's trace and spectrogram, with the numbers between variables beside them for two: the
statistic sets step 1 opens at, under "Rarely changed", and the ones the development runs read
([The statistic sets](science.md#the-statistic-sets), [The set encoder](science.md#the-set-encoder)).

**Three trainings of six hours, averaged.** A single network of this kind tends to come out
over-sure, and averaging several trainings from their own seeds is the remedy
([An averaged set posterior](science.md#an-averaged-set-posterior)). Single six-hour trainings of
`development` missed the pass rule at two seeds of three, and both averages of three passed it
([The pass rule](science.md#the-pass-rule)). The Training step opens at three trainings of six hours,
with 32,768 rows a pass, 4,096 validation rows and at most 1,000 passes, the set trainer's own sizes; a
training also stops when 20 passes bring no improvement. The flow is the set trainer's own, a neural
spline flow 128 wide and 8 deep; the window sets no network.

**No plan needed.** Every setting this run takes is the one its box opens at, at every launch, but for
the experiment of two variables, and the model, the experiment, the bounds file and the prior are
selections the window remembers ([What the window remembers](window.md#what-the-window-remembers)). A
plan may still be saved from step 1 once a setting differs (**Save as a plan…**), and filled from.

**The verdict rule: the pass rule, at its full sizes.** The posterior passes when it passes at each of
the three sets, "Two spontaneous recordings", "Your usual set" and "The largest set". At each, a
calibration of 1,000 observations of 1,000 draws, every parameter's coverage at 0.5, 0.8, 0.9 and 0.95
at or above its line, four binomial errors under the level; and a predictive check of 100 observations
that flags at most 4. A posterior of two variables is read so with both, and again with the position
alone. At one of the three, how far it narrowed is held to a bar too:

- **The hair bundle on the tier-1 box**, with one variable or two: at "Two spontaneous recordings", the
  average narrowing at most 0.69. That bar was measured for this model.
- **Any other model**: at "Your usual set", the parameter that narrowed most at most 0.9 of its range.
  No bar was measured for it, so it is held to having learned something, and step 4 says so under its
  headline.

The rule is fixed in the code before the run, so the gate cannot be bent to the result, and no box of
the window changes its sizes. Its seed is drawn and recorded, and the three sets' checks all draw from
it: the three verdicts are paired readings of one set of truths, not three independent trials.

**The certification round, for one variable.** Before this posterior meets a bench recording, one
narrowing round around a cell whose truth is known: `master_spont_tier1.txt`, simulated at "Your usual
set". It checks end to end that a round drawn from this posterior keeps the truth inside every
direction it narrows and passes the pass rule at its round's set
([Narrowing a set posterior](science.md#narrowing-a-set-posterior)). A round has run only at small
size. For two variables the run ends with the pass rule.

**The memory limit at 6 GiB.** The development runs ran at it, and a full-size simulation of the design
before sets of recordings ran out of the card's memory without one. It caps what one batch of
simulations may plan to hold on the card. It also keeps the calibrations quick: with no limit, or one of
12 GiB or more, the draws of one calibration of the hair bundle took about four minutes in one library
call for a posterior of one training, and an average of three takes about three times that, where they
take seconds at 6 GiB.

## How long it takes

Measured on the hair bundle, not on this run.

- **The prior**: 78 seconds on `master_tier1.txt` at the usual settings. The Prior step's button says how
  long the last build took once a prior of this model was built on this computer; until then
  "Before you start" says that the time is not known.
- **Each training**: up to six hours. With one variable a pass took 71.5 to 75.1 s on average in each of
  six development trainings of six hours, which made 257 to 302 passes; four of them reached the
  six-hour limit, and two stopped on their patience, after 332 and 307 minutes. With two, no training of
  six hours has been made; one of an hour made 26 passes, so a pass takes about twice as long. "Before
  you start" says the total: "3 trainings of up to 6 hours each: about 18 hours on the graphics card."
- **The averaging**: a few minutes.
- **The pass rule**, at its full sizes. With one variable, on the two averages: the calibrations under a
  minute a set, the predictive checks about 42 s at the spontaneous pair, 69 to 82 s at the usual set
  and 2,727 to 2,823 s at the largest: about 50 minutes in all. With two, on the average of three
  trainings of an hour: about 6 minutes at the spontaneous pair, 4 at the usual set and 201 at the
  largest: about three and a half hours.
- **The narrowing round**: as many trainings as the posterior averages, three of up to six hours, then
  its pass rule at its round's set alone. No full-size round has run, so nothing measures it.
- **A stop** loses at most the pass in progress.

For another model nothing was measured. **Timing of a short fit** ([Pre-flight](#pre-flight), item 5)
measures its pass, and step 4 says how many recordings its three sets hold, then "How long that takes is
not known."

## Pre-flight

In this order. Nothing here trains, and any item can stop the run.

1. **The card tests of the path**, from the command line, after any change since they last passed to
   the code a training on sets of recordings runs
   ([What stays on the command line](#what-stays-on-the-command-line)).

2. **This computer, in Settings** (Ctrl+5). Under "This computer", "Memory limit": choose **Limit each
   batch to** and type 6 (GiB). The page then says "In force: 6 GiB." The limit is remembered for this
   computer, and the steps' "Before you start" names it: "Memory limit: 6 GiB for each batch of
   simulations (set in Settings, This computer)." `PRISM_VRAM_CEILING_GIB`, when it holds a number in the
   environment the window starts in, takes precedence, and Settings then says so; the desktop shortcut
   starts PRISM with Explorer's environment, so the variable reaches the window only through `run.bat`
   started from a shell that set it ([Launching PRISM](getting-started.md#launching-prism)). Leave
   **Keep this computer awake while a run is live** ticked: PRISM then asks Windows not to sleep until
   the run ends, and a shutdown or a sign-out shows PRISM's reason and waits for an answer.

3. **Step 1, Model and options.** "Model" HAIRBUNDLEGATINGSPRING3D. "Experiment for training"
   `development`, on which it opens, or `development-two`; the line under it says its family and which
   variables it records. Leave "Rarely changed" as it opens: "Statistic sets" as in the table above, and
   "Units" "From the model's units file". Press **Apply model and options**. A session that holds work
   asks "Start a new session?" first: **Apply and start a new session** releases it, and deletes nothing.

4. **Step 2, Prior.** Where the page asks for a saved prior, press **Build a new prior instead…** at
   the top. "Bounds file" `master_tier1.txt`, whose line says the box's thirteen parameters; a "Name" not
   taken, `tier1_prior` say; "Rarely changed" as it opens; then **Build a new prior**. "Before you start"
   says "The prior is screened by the model's own simulator, each parameter under its own name." Close
   what uses the card first (item 7). When the build ends, the prior is in use. Its record's text says how
   much of the box was stable: nearly all of it, for the hair bundle.

5. **Step 4, Checks, its two tools.** "Timing of a short fit" and "The card test", under "Informs, and a
   tool", need only the prior and the experiment in use, so they run before any training; each decides
   nothing.
   - **Timing of a short fit**, **Run**: one pass and its validation of the training the Training
     step would start, at its sizes, and the training's length estimated from them up to its cap. For the
     hair bundle with one variable, a pass far slower than 71.5 to 75.1 s means the card is not as it was:
     look for another program on it, and tell the owner before the run.
   - **The card test**, **Run**: trains, checks and infers at a small size on the card, on this model, its
     ranges and its experiment, in a scratch store that goes with it, and keeps nothing but its result in
     the run's history. It must pass.

6. **The revision noted.** Every record is stamped, as it is written, with the revision of PRISM's own
   code and whether the checkout had changes, the posterior at the very end of each training; so a commit
   made while the run is live, of any file, documents included, gives its later records another stamp than
   its first. The model's files are no part of that: git holds none of them, and each record keeps its own
   copy. Note `git rev-parse HEAD` with the time, and look at `git status --short`: a line there is a
   file of the code changed or not committed, and every record of the run will say that its tree had
   changes, which leaves no revision that says what made it. It stops nothing.

7. **The card and the computer to the run**, just before the start, and kept so while it runs.
   - Close every program that uses the card, browsers first. In Settings, "Free graphics-card
     memory" with **Read now** reads what is free while no run is live.
   - While the run is live the card is its own: no pytest (the fast gate runs its card tests on the
     card), no card test run alone, no other PRISM command. PRISM keeps one window; a second start brings
     the open one to the front.
   - **No edit under `core/`, and no commit, while the run is live.** Whether an import late in a run
     reads an edited file is not established. The same holds for as long as a training is kept, live or
     stopped: an edit inside the code that trains the network, a comment included, makes every training
     kept before it unresumable ([Resuming](#resuming)). Your own models saves nothing while a run is
     live; leave the model's files alone in their folder too.

## The run

Step 3, Training, with the new prior in use. Where the page shows the saved posteriors, press **Set up a
training instead…** at the top. Leave "Trainings to average" at 3 and "Time for each training" at 6 h 0
min, and "Rarely changed" as it opens: Rows a training pass 32,768, Validation rows 4,096, Most passes
1,000, Seed blank ("Blank: drawn and recorded."). Read "Before you start" first. It should say:

- "The prior in use is tier1_prior, 13 parameters, chosen in step 2.", with your prior's name.
- "The experiment is development, chosen in step 1: …", with its family; `development-two` for two
  variables.
- "3 trainings of up to 6 hours each: about 18 hours on the graphics card."
- "Memory limit: 6 GiB for each batch of simulations (set in Settings, This computer)."
- No line marked Attention. One that says a step "has changes that are not applied" names the step to go
  back to.

Type the "Name" (`tier1_avg`, say) and a one-line "Note", then press **Start training**.

The run's page then stands in the step's place, and the foot of the rail says where it is; Ctrl+R
goes back to it from anywhere. A line at the top says where the run stands ("Now: …; training 2 of 3,
pass 42"). Under it stand a strip a training and the averaging last, each with when it should end; the
validation loss of the training in progress by pass, its best pass ringed, the best an earlier training
reached as a dotted line; "If you stop now", what a stop would keep and lose; and the messages, newest
first. **Show the full text** shows every line the run wrote, and **Open the file** opens its dated text
file, kept in the `runs` folder beside the settings file (`%APPDATA%\PRISM`). Closing the window
asks first, "Close PRISM?", with **Keep running** preselected.

## What to watch

Training by training, as the run's page says it. The engine's own lines are in the full text, and
each record's lines are also in its `log.txt`.

- **Each training's start.** "Training 1 of 3 began, from seed …." and "The training began: 32,768
  rows a pass, 4,096 validation rows, at most 1,000 passes, seed …." The trainings take the seed drawn
  and those after it.
- **Each pass.** "Pass … ended; the best so far is pass …." The full text's line of the pass gives
  its training and validation losses, its learning rate, its calls of the set simulation, and the
  rows and recordings it left out because they were not finite, and the rows drawn again: a few now
  and then is survivable; a pass that leaves out a large share of its rows is not, and is for the
  owner. A silence twice as long as the last pass took is a warning.
- **Each training's end.** "The training ended … after … passes and …; its best validation loss is …."
  "The training reached its time limit after … passes, before its patience ran out: it is cut
  short." is a warning, and expected at six hours: four of the six development trainings reached it,
  and their averages passed the pass rule.
- **The averaging.** "The 3 trainings are being averaged into 'tier1_avg'." then "The average is written:
  every recording a check reads is read by all 3 trainings' encoders." The average then comes into use:
  "In use: tier1_avg", an average of 3, and **Go to Checks** leads on.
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
pass in progress. While a training is kept, the rail says of the Training step "Unfinished: training 2
of 3 kept after pass 41".

**Stopping on purpose.** **Stop training…** asks "Stop training?" first: it says the training stops
when the pass in progress ends, up to about a pass from now, and under Kept. and Lost. what a stop
keeps and loses. **Keep training** is preselected, and until the stop is taken **Don't stop after
all** withdraws it. Once it has stopped, the page asks "Keep this training so you can resume it
later?": **Keep**.

**Resuming.** A training stopped or failed inside one of its trainings is resumed by **Resume the
training** on the run's page until PRISM is closed; one stopped between two of its trainings is
continued by **Continue** there. After a reopening, the Training step's "Kept trainings" lists each
kept training, "Training 2 of 3 of 'tier1_avg', stopped after pass 41", with **Resume** and
**Delete**, and each averaged training's average begun and not finished, "Training 1 of 3 of
'tier1_avg' finished; 2 to come", with **Continue**; Home offers the same. A narrowing round's is
listed and continued on the Narrowing round step alone. A Resume takes the settings the kept record holds,
the seed among them, whatever the boxes hold, and makes its next pass at once; the messages say "The
kept training … resumes after pass …". A Continue trains the trainings left, with the seeds and names a
run that never stopped would have used, then averages them. Either needs step 1 to hold the training's
model, an experiment and the units it was begun with, and step 2 its own prior in use. After a reopening:

1. apply step 1, whose boxes open on what was used last, but for a units file chosen there, which is chosen
   again;
2. load the training's own prior in step 2, **Load this prior**: the page opens on the saved prior used
   last, and "Use a saved prior instead…" leads to the list of them from its other view;
3. press **Resume** or **Continue**, on step 3 or on Home, whose next step it is.

Pressed before that, the row says what is missing. A kept training with no name asks "Name this training"
first, since a posterior needs one.

**What stops a Resume.** A kept training resumes only while what it was trained with is unchanged. Its
row says what has changed, in place of **Resume**, and **Delete** removes it, asking "Delete this kept
training?" with the passes it loses. It is held to:

- **the model's file, byte for byte.** Any save of the model is a change, a label or a usual value
  among them, though nothing the simulation reads has changed. So finish or delete a kept training
  before the model is saved again. Where it was saved again all the same, the training's record holds a
  copy of the file it was begun with, in its folder under `Artifacts/fits/`: keep the changed file aside,
  put the copy in its place in the model's folder, and start PRISM again. The Resume is then back;
- **the units file it was begun with.** Where step 1 holds another, choose that one there: under "Rarely
  changed", "Units", **Choose a units file…**, then apply the step. Where the file is gone, or was saved
  again since, choose the copy in the training's record there in its place, whether it was the model's own
  units file or one chosen from elsewhere. The row names the copy;
- **its prior, its experiment's family, its statistic sets and its settings**;
- **the code that trains the network** (what `core.SBI.set_fit_state.SET_FIT_CODE` names), an edit of a
  comment included, the libraries, the card's kernel sources and NVRTC's version. Another display driver
  is warned about, not refused.

A Continue asks less, since the trainings left begin anew: that the model and the units mean what they
meant, however the files are written. A training's kept fit is removed once its posterior is written; a
finished training of an average begun stays as a posterior of its own, which Continue reads.

## Gates

On step 4, Checks, with the average in use.

1. **The pass rule**: **Run the pass rule at all three sets**, at the foot of the page, runs "Two
   spontaneous recordings", "Your usual set" and "The largest set" one after another; "Before you start"
   says "in about 50 minutes" with one variable, "in about three and a half hours" with two. The button
   **Run at this set** under each runs one alone. The headline then says "The pass rule: passed at 3 of 3
   sets", and under it "This posterior has passed the pass rule at every set." Press a set's name for its
   result page: the coverage at 0.5, 0.8, 0.9 and 0.95 with each line, the narrowing, the floor and the
   predictive check's flagged count, and for two variables the same with the position alone. The rule
   decides; a set that fails stops the run for the owner. A rule stopped partway keeps the checks it
   finished and decides nothing: run it again.
2. **The bar that is held.** The row "Floor" of each set says where it is judged. For the hair bundle on
   the tier-1 box: "narrowing", "at most 0.69", at "Two spontaneous recordings"; at the others "judged at two
   recordings" before they run, then "narrowing, reported: judged at two recordings". For another model: the
   narrowing of the parameter that narrowed most, "at most 0.9", at "Your usual set"; under the headline stands "No bar on its narrowing was measured for
   this model, so it was held to having learned something." That is a low bar on purpose, and a pass at
   it says less ([The pass rule](science.md#the-pass-rule)).
3. **The checks that inform**, under "Informs, and a tool", each with **Run**: the "Step check" (do
   the recordings come out alike at half the step; "Observations at each step" 2,000) and the "Use of
   each part of the input" (how much the loss rises when each part of an observation is replaced by
   its mean, read training by training; "Held-out rows" 8,192). They inform and decide nothing; their
   readings are written down with the verdict.
4. **The calibration at half the step**, optional, from the command line alone: whether the step is
   fine enough for what the posterior is read for
   ([The calibration at half the step](science.md#the-calibration-at-half-the-step)). On the
   development averages of one variable it passed at all three sets.

Two readings are written down, not passed:

- **The loss curves**, on the run's page and in each training's record. A validation loss still
  falling when a training reached its time limit reads as under-fitting; one flat well before the
  limit, as a limit of what the rows hold.
- **The floor at the other two sets**, reported and not judged: no bar was measured there.

## The certification round

A narrowing round from the passed average, drawn around the simulated tier-1 cell at the usual set. No
round has run at full size, of one variable or of two: a round of two variables has run at small sizes
alone, on the card, in PRISM's own tests.

1. **The observation.** Step 5, Inference: "Run on" **A simulated cell**; "Cell file"
   `master_spont_tier1.txt`; "Set of recordings to simulate" "Your usual set", on which it opens; a
   "Name of the inference" and a "Name of the observation"; then **Run inference**. The result gives each
   parameter's 5 %, median and 95 % in its unit, beside its true value; its observation is the one
   the round is drawn around. Its offers include **Narrow around this observation**. With two
   variables, "Variables recorded" stands under "Run on": leave x and p both ticked, or untick p for a
   round of the position alone. The round keeps the variables of its observation in every recording it
   trains on, so choose those your bench recordings hold.
2. **The round.** Step 6, Narrowing round: "Observation" the one just made; "Region level" 0.999 and
   "Directions narrowed" 5, as they open; "Trainings: 3, as the posterior in use"; "Time for each
   training" 6 h 0 min and "Rarely changed" as on the Training step; a "Name", `tier1_round` say. Read
   its "Before you start": what it uses, the total, the memory limit, and, marked Attention, "The
   posterior made here replaces the one in use in steps 3 to 5 and is valid only near this observation."
   With two variables what it uses names the observation's: "of the variables x and p".
   Then press **Start the narrowing round**. Its region is drawn once, from the average's draws given the
   observation, along its five best-constrained axes; then three trainings are trained in it in turn,
   each at the observation's set, and averaged into a narrowed average. Watch it as the training, against
   the same limits.
3. **Its pass rule.** The narrowed average comes into use on steps 3 to 5 when its run ends; its
   result offers **Check this posterior**. Step 4, Checks: **Run the pass rule at its round's set**, or
   **Run at this set** under "At its round's set". Its checks draw their truths inside the region, at the
   round's set and with the round's variables; its floor is reported and not judged.
4. Optional, **a child inference**: step 5 again on the same cell and set with the narrowed
   posterior in use, with the same "Variables recorded" where there are two: any others are refused
   there. Simulating the cell again draws new noise, so the observation is never the
   region's own, and the press asks "Run on another observation?": **Run inference anyway**. Its
   intervals are a record only: drawn on independent noise, they cannot be compared with the parent's
   interval by interval.

The round passes when both hold:

- the truth lies inside every narrowed direction. A truth outside is a warning among the messages of
  the round's page as it begins. The answer for each direction is in the narrowed average's record, and in
  each of its trainings': in Records, under `training`, `round`, `truth`, an entry a direction with
  `inside`;
- its pass rule passes: "The pass rule: passed at its round's set".

A round that stops is resumed like the training: its run's page offers **Resume the training** or
**Continue** until PRISM is closed, and after a reopening the Narrowing round step lists it under
"Kept narrowing rounds", with **Resume** and **Delete**, or **Continue** for a round stopped between
two of its trainings, Home's **Open Narrowing round** leading there. "Resume trains on in the region
it was drawn in; the region is never drawn again." A narrowing round is not tried again on its own
after a lack of the card's memory: its failure is said at once.

That a round narrows the posterior no more than the data support is not a reading of this run. The
round's proposal guarantees it: the prior restricted to the region, never the posterior
([Narrowing rounds](science.md#narrowing-rounds)). The run checks it through the two criteria above.

A round on bench recordings follows the same steps, with "Run on" **Your recordings** in step 5. Its
drives are saved as a bench experiment, `experiments/bench/<observation>.json` in the model's folder,
when the inference starts, and the observation's record keeps a copy of it.

## Afterwards

In Records, select the posterior: type its result in the "Note" box (the verdict and the gates in one
line) and press **Set**; then **Lineage report…** saves the posterior and every record it was made
from, back through the chain, to a file you choose. Then copy the model's folder and the records of the
run to where you keep them: git holds neither.

Which record answers each gate. Records shows each record's manifest, and its columns "Check", "Set"
and "Result" say which check it is, at which set, and whether it passed; the keys are under its body.

- The pass rule: the diagnostic whose "Check" is "The pass rule", its `results.passes`,
  `results.full_size` and `results.seed`, and for each set, under `results.designs`, its `passes`,
  `least_coverage`, `floor`, `flagged` and `predictive_read`. Its parents name each check it read, as
  `calibration_<design>` and `predictive_<design>`, by the names in the table at the head of this page.
- Each set's calibration and predictive check: the calibrations those parents name.
- The trainings: the average's parents `member_1` to `member_3`, and each training's
  `training.passes`, `training.stop` (`wall_clock` or `patience`), `training.minutes`,
  `training.best_validation_loss` and `training.seed`.
- The informing checks: the diagnostics whose "Check" is "Step check" and "Use of each part of the
  input".
- The round's truth: each narrowed training's `training.round`; its pass rule, as above, at the
  design `round`.
- The round's widths, a record: each inference's posterior summary and ground truth.

Every line a run wrote is in its dated text file in the `runs` folder, the sessions of a resumed run
each in its own.

## What stays on the command line

Only what the window cannot do, from the repository's folder in PowerShell. The Python is the
environment's, `.\.venv\Scripts\python.exe`: another page's command line that begins with `python` is
typed here with that in its place.

- **The card tests of the path**: the one command line in
  [The representation's card tests](testing.md#the-representations-card-tests), its exit checked
  with `$LASTEXITCODE`. The window's card test runs the whole path at a small size; the suites' card
  tests also pin the trainer's resume, the average, the pass rule and the round on the card, which no
  check of the window does.
- **The calibration at half the step**, for each set. The command line does not read the limit set in
  Settings, so set it for the shell first: `$env:PRISM_VRAM_CEILING_GIB = "6"`. Then
  `.\.venv\Scripts\python.exe -m core sets sbc --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior tier1_avg --design spontaneous-pair --half-step`,
  then with `--design bench` and `--design largest` ([sets sbc](command-line.md#sets-sbc)). The window's
  Checks step does not run it.
- **The revision**: `git rev-parse HEAD`, and `git status --short` ([Pre-flight](#pre-flight), item 6).
- **The card's memory while a run is live**: `nvidia-smi --query-gpu=memory.used --format=csv`.
  Settings reads the free memory only while no run is live.

## Ready, and not ready

The code at this commit is ready for this run from the window, for one variable or two: the six steps
train the average, check it by the pass rule, infer with it and, for one variable, narrow it; a training
is saved after every pass, and a kept training, an average begun or a round resumes from the window. The
suites pin each press with the engine standing in, and run the engine itself on the card at small sizes.
A long run is started by its owner, from the window.

What has run at full size, on the hair bundle, from the command line:

- **One variable**: six trainings of six hours, their two averages of three, the pass rule on each at its
  full sizes, which both passed, and the calibration at half the step.
- **Two variables**: the pass rule alone, on an average of three trainings of one hour. That average passed
  at the usual set and at the largest; at the two spontaneous recordings it passed with both variables, and
  with the position alone missed the bar by a little, 0.699 against 0.69
  ([Identifiability limits](science.md#identifiability-limits)). Whether six hours a training clears it is
  what this run will say.

What has not run at full size:

- anything of this from the window, or seen on a real screen;
- a training of six hours of two variables;
- a narrowing round, by either way, of one variable or of two: the certification round is its first;
- any model but the hair bundle.
