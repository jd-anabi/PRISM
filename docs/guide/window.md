# The window

Checked against commit 752323ee.

This page describes the PySide6 window part by part: what each part is for, every setting of the six
steps of parameter inference and what it really changes, what a run's page shows, what the window
remembers between sessions, and which models each part accepts. [Launching PRISM](getting-started.md#launching-prism)
says how to start the window, and [A first run in the window](getting-started.md#a-first-run-in-the-window)
walks through the steps once, in order.

The window trains, checks, infers and narrows on sets of recordings
([An averaged set posterior](science.md#an-averaged-set-posterior)). The earlier design, the
built-in models' chain with its simulation sets, its Fisher rotation and its twelve checks, was taken
out of PRISM ([Commands that are gone](command-line.md#commands-that-are-gone)): no step lists a kept
training or round of that design, and Records lists its records, saying first of each that an
earlier PRISM made it, and deletes them as it does any.

The window says "set of recordings" for what a record and the command line call a design: "Two spontaneous
recordings", "Your usual set" and "The largest set" are the designs `spontaneous-pair`, `bench` and
`largest`, and "At its round's set" is `round`.

## Screens

The window opens on Home. A rail on the left lists the parts, in this order, each with its key
(`core.gui.keys.PARTS`):

| part | key | what it is for |
|---|---|---|
| Home | Ctrl+1 | what to do next, where your work stands, the latest records and the last runs |
| Parameter inference | Ctrl+2 | infer a cell's model parameters from recordings, in six steps, described below |
| Records | Ctrl+3 | everything PRISM has written, and what each record was made from, as [Browsing the store](getting-started.md#browsing-the-store) describes |
| Your own models | Ctrl+4 | the models you typed or imported, each with **Open**, **Experiments**, **Open the folder** and **Delete**; **Type a model**, **Import a model…**; the page a model is typed on, which [Defining a model of your own](recordings.md#defining-a-model-of-your-own) describes; and the page an experiment is typed on, which [Typing an experiment](recordings.md#typing-an-experiment) describes |
| Settings | Ctrl+5 | Appearance (Follow Windows, Light or Dark) and This computer: the memory limit and "Keep this computer awake while a run is live" |
| Help | Ctrl+6, F1 | what each part's settings mean, and the keys |

While Parameter inference is open the rail lists its six steps under it, each opened from anywhere
with Alt+1 to Alt+6, and each with a word for where it stands: Done, Now, To come, Attention, Error
or Unfinished. A kept training of an average reads "Unfinished: training 2 of 3 kept after pass 41"
there, and an average stopped between two of its trainings "Unfinished: 1 of 3 trainings
done"; Checks, once every set has passed, "Done: The pass rule: passed at 3 of 3 sets"; step
1, "Done" and the model, by the name it was saved under. F6 moves the
keyboard between the rail and the page, and Escape, in a question, is the safe answer.

**With no model**, Home's heading is "Start with a model". Under it stand **Type a model** and **Import a
model…**, a line for what stands among your models that PRISM cannot read, with **See why**, the way "From
here to a first result", and the latest records, since Records can be read without a model. Step 1 offers
the same two buttons, and says "Needs a model: type one, or import one."; each step after it says "Needs a
model: PRISM holds none. Type or import one in step 1, Model and options." Where a model is applied and was
the last one, Home and every step say that it is gone, and that importing it again brings back what is in use.
In the rail, a step that holds something reads "Attention", not "Done", while its model is gone or step 1 is to
be applied again.

**A model put among yours by hand** is seen the next time a part or a step is opened. A model PRISM holds
stays as PRISM read it, whatever becomes of its file, until PRISM is started again or any model is saved or
imported, which reads every model's file again. One whose file is gone or can be read no longer stays as it
was read even then, until the next start; its row under Your own models says when its file can be read no
longer, with why. A file that another program held as PRISM read the folder is tried again the next time a part
or a step is opened. No run that trains starts while the file is another one than PRISM read. An average already
going does not look again before its next training: leave the model's file alone while it runs.

Home's first opening with a model and nothing made yet asks "What do you want to do?" and offers **Begin
parameter inference** and **Read what each part is for**, with **Type an experiment** above them for a
model with none a training can be made for. After that it shows the next step ("Next: start a training", with the button
that opens it; "Next: continue the average 'tier1_avg'", with **Continue**, for an average stopped
between two of its trainings, and "Next: continue the narrowing round 'tier1_round'" for a narrowing
round's, continued on the Narrowing round step), the six steps with what each holds or waits for, the parts, the five
latest records and the three last runs; a run whose end has not been seen comes first. A training an earlier PRISM
ran on the design before sets of recordings is not among them, nor anywhere the window lists runs.
When something was in use last time, **Continue with these** loads it again: the model and the
experiment, the bounds file and the prior, the posterior and the observation, each as the press that
brought it into use left it; it asks first only where that would set something changed on a form and
not applied.

### The Parameter inference steps

The six steps share one session: the configuration, the prior, the posterior and the observation in
use (`core.gui.screens.inference_screen.InferenceScreen`). A step whose need is missing says so on
the rail and under its own "Before you start", by this rule (`core.gui.chain`):

| step | what it does | needs |
|---|---|---|
| 1, Model and options | chooses the model, the experiment its posterior is trained for, and what is read from each recording, applied with **Apply model and options**, which runs nothing; its page of the rough report says what the experiment's recordings would tell of each parameter before any training | nothing; the rough report needs a bounds file and the graphics card |
| 2, Prior | builds a prior over a bounds file, or loads a saved one | a model applied |
| 3, Training | trains an averaged set posterior, several trainings each from its own seed, or loads a saved one; averages saved trainings | a prior |
| 4, Checks | the pass rule at each set of recordings, which decides; the checks that inform; two tools, "Timing of a short fit" and "The card test"; and the page of the identifiability report and the local map, which inform too | a prior: the two tools need only the prior and the experiment in use, so they run before any training; the pass rule, the other checks, the report and the map also need a posterior trained on sets of recordings |
| 5, Inference | runs the posterior in use on your recordings, grouped by drive, or on a cell simulated at one of the three sets, and writes the observation; with a posterior of several variables, asks which of them the recordings record | a posterior |
| 6, Narrowing round | trains again inside the region the posterior gives one observation | a posterior, its prior and an observation |

Each step's "Before you start" lists, before anything is spent, what it uses, what it costs and what
blocks it, the blocking lines first; the main button says why it cannot start beside it ("Cannot
start yet: …"). A setting changed on an earlier step and not applied is said there too. So is a
prior that was not screened at the experiment's frame interval, on the Prior step and on the Training
step alike, since a value it kept may not stay finite in that training; and a time scale too long to
simulate at those frames, which stops both.

**A model changed under a step that holds it.** A model can be deleted, saved again or imported anew while
the steps hold it. What can no longer be gone on from is said on the rail, on Home and under "Before you
start" before any press, and no run starts with it:

| the rail says | what happened | what lifts it |
|---|---|---|
| "not in PRISM", on step 1 | the model applied is no longer there | import it again, under Your own models, and what is in use is gone on from; or apply another |
| "units changed", on step 1 | the model's units file says other units than when step 1 was applied | apply step 1 again; what was made in the other units is let go of |
| "Model changed", on step 2 or 3 | the prior or the posterior in use was made with other equations of that model | make or load another, or change the model back to what it was |
| "In other units", on step 2 or 3 | it was made in other units than those in use | make or load another, or apply step 1 with the units it was made in |

The steps after it say what they wait for ("Needs step 1 applied again", "Needs a prior"). What counts as
a change, and how a model is changed back, is in [What a record
keeps](getting-started.md#what-a-record-keeps). Step 1 moves to another model by itself while the one it
showed is gone, and back once it is there again, unless something was applied or chosen on it meanwhile.

**A picker does not load.** Choosing a saved prior, a saved posterior or an observation in a list
changes nothing until its step's main button is pressed ("Load this prior", "Load this posterior");
the line under a list describes the entry it shows, not what the session holds, and "In use" says
what the session holds.

### One run at a time

Only one run can be live in the whole window, because a run's output is captured process-wide
(`core.gui.run.controller`, the one run controller of the process).

- While a run is live, every step's controls are locked, and the run has its own page, which takes
  the place of its step's results: where it stands, its messages and the figures it made. Its stop
  button stays live, and you can still move between the window's parts.
- The foot of the rail says what is running; pressing it, or Ctrl+R, goes to the run's page. Once a
  run has ended, its page, the foot and Home say how and when it ended until it is seen.
- A stop asks first what it keeps, unless it loses nothing: on a training the button reads
  **Stop training…**, and its question, "Stop training?", says under Kept. and Lost. what a stop
  keeps and loses, **Keep training** being the default. A training takes a stop when the pass in
  progress ends, before that pass is saved, so a stop loses at most that pass; until then **Don't
  stop after all** withdraws it. A stop asked while a training saves its posterior is taken as any
  other, and the posterior is saved whole or not at all.
- A training that fails because the graphics card ran out of memory is tried again on its own, up to
  three times in a row, after pauses of one, three and ten minutes, and its page says when the next
  try begins (**Stop trying** ends the tries). A try trains nothing again that was finished: a
  failure inside a training resumes that training's kept pass, a failure between two trainings
  continues after the last finished one, and a failure before anything was kept repeats the call
  once. A narrowing round is not tried again: its failure is said at once, and its page offers
  **Resume the training** or **Continue**. A failure of the card that is no lack of memory is not
  tried again, and the page says that only closing PRISM and opening it again can help; any other
  failure is said at once.
- Closing the window during a run asks "Close PRISM?". **Keep running** is the default; **Stop the
  run and close** stops the run and closes the window once it has stopped, and until then the run's
  page offers to withdraw the stop and the close. A run that fails instead leaves the window open.
  Something typed under Your own models and not saved is asked about as well, after that question and before
  the run is stopped ([The dialogs](#the-dialogs)).
- While a run is live, Your own models saves, imports and deletes no model, and saves no experiment:
  each press is told "Wait for the running task to finish", and what is typed stays on its page. A model
  or an experiment can be opened and typed meanwhile. Records has its own rule, in
  [Browsing the store](getting-started.md#browsing-the-store).

### The dialogs

- **Applying a model to a session that holds work.** When the session holds a configuration, a
  prior, a posterior or an observation, **Apply model and options** first asks "Start a new
  session?", listing them. **Keep this session** is the default; **Apply and start a new session**
  releases them. Nothing is deleted either way: each stays on disk and can be loaded again.
- **Another prior releases the posterior.** A posterior belongs to the prior it was trained with,
  so loading or building another prior while one is in use asks "Load this prior?" or "Build a new
  prior?"; **Keep the posterior** is the default.
- **Loading a narrowed posterior.** A posterior a narrowing round trained is valid only near its
  observation, so loading it asks "Load a posterior from a narrowing round?", naming the
  observation it was narrowed around and saying what follows: Checks check it at its round's set
  alone, Inference asks before it runs on any other observation, and a further round is drawn only
  around its own observation. **Cancel** is the default.
- **Run on another observation?** Inference asks it at every run of a narrowed posterior on
  recordings other than its region's, "Cancel" preselected: **Run inference anyway** runs it, for
  that run alone (the command line's `--accept-other-observation`). A simulated cell asks it for any
  narrowed posterior: simulating the cell draws new noise, so the observation can never be the
  region's own. The predictive check of the observation the result stands on asks it too. How each
  consent is recorded is in [The artifact store](getting-started.md#the-artifact-store).
- **Remove this recording?** and **Remove this drive?** On Inference's table of recordings, a row
  that holds a file, or a frame interval you typed or changed, asks before it goes, and so does a drive
  that holds such a row. **Keep it** is the default. A blank row goes unasked, its interval only the one
  the page filled in.
- **Not saved yet.** Your own models asks before it opens another model or another experiment on a page
  where something was typed and not saved, and PRISM asks as it closes, with a run live or none, in one
  question that names all of it. **Go on with it** is the default, and goes to what was typed; **Close
  without saving** lets it go.

### What a run shows

Each step has its own lines under its figures; while a run of the step shows, the run's page stands
in their place, with the figures the run made under its messages. **Show the full text** shows every
line the run wrote, and the run's page opens its dated text file, kept in the folder `runs` beside
the settings file.

- **An averaged training** shows a strip per training and the averaging last, each with its own
  short time axis: each training done with its passes and how it stopped, the one in progress with
  its pass, how long it has run, its pace and when it should end (its strip's end window hatched),
  those to come with their time and when they begin. A line above them says where the whole run
  stands ("Now: …; training 2 of 3, pass 42"). Its plot is the validation loss of the training in
  progress by pass, its best pass ringed, with the best an earlier training reached as a dotted line
  ("training 1, its best"). Under "If you stop now" it says what a stop would keep and lose. A stop
  between two trainings ends the run with **Continue** beside its end sentence; a stop or a failure
  inside one, with **Resume the training**. The averaging takes a few minutes and writes the
  average. A stop taken during it lands at the averaging's next line of output, so the average may be
  saved before the stop is taken: the end then says so, and Records lists it; one not saved, and a
  failure in the averaging, leave **Continue** to write it.
- **Checks** shows the pass rule's run set by set, and a set's result page the recordings it
  holds, the coverage at 0.5, 0.8, 0.9 and 0.95 with each line, the narrowing, the floor with what the
  posterior was held to and whether it is judged here, and the predictive check's flagged
  count with its references, reported and not judged ([The pass rule](science.md#the-pass-rule)).
  A posterior of several variables is checked at each set of recordings once for each choice of them its
  training drew, and the page has a line for each: "x alone: Failed, decided here. The least coverage at
  0.95 is 0.810, against its line of 0.920. Its floor is 0.812, reported, not judged." The set passes
  when it does with every choice.
- **Inference** gives the 5 %, median and 95 % of each parameter in its unit, the true value beside
  them for a simulated cell, and says of each recording whether it lies inside or outside what the
  training saw ([What an inference warns of](recordings.md#what-an-inference-warns-of)); on a box
  that declares temperature in place of the force scale, temperature is marked an assumed input
  ([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)).
  With a posterior of several variables it says which the recordings record, beside the observation
  it saved ("Saved as the inference walk_1 and the observation walk_two, which records x alone."),
  and so does "In use"; and a number outside the training's range is named with its variable,
  "offset of p", or with both for a number read off a pair, "coherence_01 of x and p".
- **A narrowing round** shows its trainings as an averaged training does, and, for a round drawn
  around a simulated cell, warns among its messages of a truth that lies outside the region, naming the
  directions, and says in its result whether the truth lies inside along every one; its record says it of
  each direction narrowed (`training.round.truth`). A round of a posterior that was narrowed already asks
  before it is resumed or continued after a reopening, since that posterior is read again.

## The inference settings

Every setting on these steps reaches its stage as an argument, never as an assignment to a
`core.config` constant ([Stages and compositions](architecture.md#stages-and-compositions) says
why). The memory limit is the one exception, described after the table.

In the table, **flag** is the command-line tool's flag; **argument** is the parameter that receives
the value. **Default** is the value a box opens at and a flag falls back to.

| step | field | flag | argument | default | what it really changes |
|---|---|---|---|---|---|
| 1 | Model | `--model` | the configuration's model | the first model a training on sets of recordings trains, or the model applied last while it is still listed; none while PRISM holds no model | Which model's equations are simulated and inferred. Each press of **Apply model and options** starts a new session, even with the same model; when the session holds work it asks first ([the dialogs](#the-dialogs)). |
| 1 | Experiment for training | `sets train --experiment` | `train_sets(experiment)` | development, or the first of the list for a model without one | The experiment, at the top of the model's folder of experiments, whose family of recordings the posterior is trained on; the line under the list says that family in one sentence, then names the variables the experiment records, and says of the first one, which PRISM writes a model that has none, that its recordings are spontaneous alone, where the model has a drive. **Open** opens it on the page it is typed on, and **New…** (**New experiment** for a model that has none) begins another there ([Typing an experiment](recordings.md#typing-an-experiment)). A bench experiment, in the folder `bench/` inside it, is not listed. The experiment is required: a model with none that can be used cannot be applied. |
| 1 | Statistic sets, the learned part (under "Rarely changed") | `sets train --set`, `--no-learned` | `train_sets(sets=, learned=)` | the generic numbers whole and the learned part; for an experiment of several variables, the numbers between variables too | What each recording is read by: the generic numbers, whole or some of their groups; the numbers between variables, read off each pair of them, which only an experiment of several variables can tick; the learned part, which reads each recording's trace and spectrogram; the hand-made features. "A choice with nothing to read" is refused. It opens at its default at every launch. The default follows the experiment, and so does the row until a hand or a plan chooses otherwise; that choice stays when another experiment is chosen, but an experiment of one variable leaves the numbers between variables out of it, and a sentence under the row says so until an experiment of several brings them back or the row is edited. |
| 1 | Units (under "Rarely changed") | none: the tool reads the model's units file | the configuration's units | the model's units file | Declares what the numbers in the bounds and cell files mean, from the model's units file, typed here, or from a units file chosen with **Choose a units file…**. It never converts them, so a change reinterprets the files rather than rescaling them, and a prior or a posterior made in other units is refused. A training kept partway is resumed only in the units file it was begun with, or the copy its record keeps ([below](#kept-trainings-and-kept-rounds)). |
| 1 | Plan | none: the tool reads no plan | none | "No plan" at every launch | Fills the forms of every step from a run plan, when **Fill the forms from this plan** is pressed ([Run plans](recordings.md#run-plans)). |
| 1 | Bounds file (the rough report's page) | `identifiability rough --bounds` | `rough_sets(cfg)`, its bounds file | the bounds file used last | The limits the points stand inside, and the parameters read. It moves nothing in step 2. |
| 1 | Variables (the rough report's page) | `identifiability rough --variables` | `rough_sets(variables=)` | every variable the experiment records | The variables whose statistics are read. The row stands only for an experiment of several. |
| 1 | Points to read, Draws from the box (the rough report's page) | `identifiability rough --cell`, `--prior-draws` | `rough_sets(cells=, prior_draws=)` | every cell of the model that gives every parameter, and 8 draws | Where the recordings are read: each point is simulated many times. |
| 2 | Bounds file, with **Edit the limits by hand** | `--bounds` | the configuration's bounds file | none | Which parameters are inferred, in what order and over what box. The list holds the bounds files of the model's own folder, JSON and text alike: its prior is screened by its own simulator, each parameter under its own name, whatever order the file lists them in. Typed limits are not saved as a file. |
| 2 | Saved prior | `--prior` on `sets train` | `set_records.load_training_prior(store, cfg, ref)` | a saved one when one is saved, else a new build | On the step's view "Use a saved prior instead…", a saved prior to load with **Load this prior**; on its view "Build a new prior instead…", a new one. A build of a typed model's prior screens it on the model's own kernel over the file selected (`set_prior.build_set_prior(cfg, …)`), and the prior comes into use read as the model's set training takes it; a saved prior an earlier PRISM made is said so under the list and not loaded; **Before you start** says "The prior is screened by the model's own simulator, each parameter under its own name." |
| 2 | Sweep rounds | `prior --num-iterations` | `build_set_prior(num_iterations=)` | 50 | The rounds of the global census; each round integrates its candidates over the whole stability test, so rounds cost time. |
| 2 | Candidates per round | `prior --sweep-batch` | `build_set_prior(global_batch_size=)` | the hardware batch | Not a speed dial: see [below](#settings-that-are-not-speed-dials). |
| 2 | Stable sets to collect | `prior --max-sets` | `build_set_prior(n_max=)` | 175000 | The accepted sets that stop the random walk: the point cloud the prior is fitted to. Not a speed dial. |
| 2 | Random-walk step | `prior --walk-step` | `build_set_prior(step=)` | 0.01 | The random walk's step in the parameters' own units, the same absolute size for every non-dimensional parameter. Too small and the walk never leaves its seed points; too large and it steps across the stable region instead of tracing it. |
| 2 | Stability test length | `prior --stability-units` | `build_set_prior(stability_units=)` | 1000 | Not a speed dial. |
| 2 | Smallest cluster, Cluster density | `prior --min-cluster-size`, `--min-samples` | `build_set_prior(min_cluster_size=, min_samples=)` | 50, 10 | Not speed dials. |
| 3 | Trainings to average | `sets train --trainings` | `train_averaged_sets(trainings=)` | 3 (from 1 to 8) | The trainings trained in turn, each from its own seed, and averaged into the posterior in use ([An averaged set posterior](science.md#an-averaged-set-posterior)). "Each training draws from its own seed; the posterior in use is their average." |
| 3 | Time for each training | `sets train --budget-minutes` | `train_sets(wall_s=)` | 6 h 0 min | Each training's wall-clock budget; "A training also stops when 20 passes bring no improvement." **Before you start** says the total: "3 trainings of up to 6 hours each: about 18 hours on the graphics card." |
| 3 | Rows a training pass (under "Rarely changed") | `sets train --pass-rows` | `train_sets(pass_rows=)` | 32768 | The rows drawn fresh and simulated for each pass. |
| 3 | Validation rows (under "Rarely changed") | `sets train --validation-rows` | `train_sets(validation_rows=)` | 4096 | The rows of the validation, drawn once. |
| 3 | Most passes (under "Rarely changed") | `sets train --max-passes` | `train_sets(max_passes=)` | 1000 | A ceiling on passes; the time and the patience usually stop a training first. |
| 3 | Seed (under "Rarely changed") | `sets train --seed` | `train_averaged_sets(seed=)` | blank | "Blank: drawn and recorded." The trainings take this seed and those after it. Never remembered. |
| 3 | Saved posterior | `--posterior` on the `sets` commands | `set_records.load_set_posterior` | the posterior in use last | On the view "Use a saved posterior instead…", a saved posterior to load, its table's columns Name, Created, Kind (One training, Average of 3, Narrowed, Narrowed, average of 3), Experiment and Passed the pass rule. The last says "Passed at 3 of 3 sets", with ", no measured bar" after it where the posterior was held only to having learned something, or ", no bar measured on its recordings" for a hair bundle recorded otherwise than the bar was; "Passed at its round's set" or "Failed at its round's set" for a narrowed one; "Not checked"; or, for a pass rule read at others than its sets hold now, "Read at other recordings", and "Read at recordings not known" or "Its experiment could not be read" where that cannot be told. **Average saved trainings** averages 2 to 8 finished single trainings of one experiment into a new posterior, named in "Name of the average", with **Average these** (the command line's `sets average`). |
| 4 | Observations at each step | `sets step --observations` | `step_check_sets(observations=)` | 2000 (at least 4) | The observations the step check reads at each step. |
| 4 | Held-out rows | `sets input-use --rows` | `input_use_sets(rows=)` | 8192 (at least 2) | The held-out rows the use of each part of the input reads. |
| 4 | Sets of recordings (the report's page) | `identifiability report --design`, repeated | `report_sets(designs=)` | the pass rule's three | The sets the report reads the posterior at. The model's other experiments that the posterior can be read at are listed too, unticked, each by a name that a posterior trained without one of the variables reads as well: `development`, say, which a posterior of x and p reads from `development-two.json` and one of x alone from `development.json`. A narrowed posterior has no such row: it is read at its round's set. |
| 4 | Threshold (the report's page) | `identifiability report --threshold` | `report_sets(threshold=)` | blank: no claim is made | The narrowing at which a variable is claimed needed for a parameter, above 0 and below 1. |
| 4 | Confirming (the report's page) | `identifiability report --confirm`, repeated | `report_sets(confirming=)` | None for each variable | For each variable the training left out of some sets of recordings, a posterior trained without it, which confirms its claims or goes against them. The row stands once a threshold is typed. A variable the training kept in every set has no list, since no report can judge whether it is needed; the line under "Threshold" names it. |
| 4 | Points of the map, Draws from the prior (the report's page) | `identifiability map --cell`, `--prior-draws` | `map_sets(cells=, prior_draws=)` | every cell of the model that gives every parameter, and 8 draws | Where the map is read: each point is simulated many times. |
| 4 | Map at (the report's page) | `identifiability map --design` | `map_sets(design)` | Your usual set: the experiment's own recordings | The set of recordings the map reads, with every variable the posterior was trained on; for a narrowed posterior, its round's alone. |
| 5 | Run on | `sets infer --recording` or `--cell` | `set_inference.infer_sets` or `infer_cell_sets` | Your recordings | "Your recordings" runs the posterior on the table of recordings grouped by drive; "A simulated cell" simulates a cell file of the model in use at one of the three sets, on the card, and runs on what it simulated. |
| 5 | Variables recorded | `sets infer --variables` | `infer_sets(variables=)`, `infer_cell_sets(variables=)` | all of them | Which of the posterior's variables every recording holds, or which the inference reads of a simulated cell; the others are hidden, as the training hid them. A set the training never drew is refused, and with a narrowed posterior any but the variables its round's observation records. The row stands only for a posterior of several variables. |
| 5 | Frame interval of every recording, in ms | `sets infer --frame-interval` (in s) | `GivenRecording(frame_interval=)` | the interval the posterior in use was trained for; blank with none in use | "Opens at the interval the posterior in use was trained for, until a file is chosen; fills every file's box below." Once a file is chosen the box stays as it is, whatever posterior comes into use. A launch that puts files back leaves it blank for that reason, as it does the files' own boxes and that of a file added then, until you type it. A file's own box can differ. Each must be the frame interval of the experiment the posterior was trained for. |
| 5 | Recordings, grouped by drive | `sets infer --recording PATH=CONDITION@S`, repeated | `infer_sets(experiment, recordings)` | one blank spontaneous row | "Spontaneous recordings" first, then a group a drive, of one tone or two ("Tones at … and … Hz", with an amplitude for each), its frequency in Hz and its amplitude in the unit the model gives that drive in (blank at every launch); each file under its drive with its frame interval; **Add a file**, **Add a drive**. For a model of several drives, each group says which it is ("Driven by F"), and one whose amplitude was typed while another drive's unit stood beside it says so until the amplitude is typed again; for a posterior trained on no drive, none can be added. A recording longer than the training's are is said under its row, with the number of its first frames to keep. The files are "Numbered in the order they were made.", the place a refusal names a recording by. A `.csv` is read by its last columns, and the line under its row says which columns are read as which variable, marked Attention where the file may hold another variable there: read it before the press ([why](recordings.md#recording-files-and-drive-frequencies)). The drives are saved as a bench experiment named after the observation, `experiments/bench/<observation>.json` in the model's folder, when the inference starts ([The bench experiment](recordings.md#the-bench-experiment)). |
| 5 | Fill the drives from a saved experiment | `sets infer --experiment bench/NAME` | `experiments.read_experiment` | none | **Fill the table** fills the drives, their kinds, frequencies, amplitudes and phase, from a bench experiment saved before, a blank file row a recording. The table holds one phase for every tone, that of the first drive filled. A drive it cannot show is left out with its recordings, and named under the list by its frequency, with why: one at another phase, one on a drive the posterior was not trained on, one that is no tone. |
| 5 | Cell file, with **Edit the values by hand** | `sets infer --cell` | `infer_cell_sets(cell=)` | none | "The model's own cells, from its cells folder." The link opens the file in the computer's editor, and the page reads its values again. |
| 5 | Set of recordings to simulate | `sets infer --design` | `infer_cell_sets(design=)` | Your usual set | One of the pass rule's three sets, made from the experiment the posterior in use was trained for; the line under it says what recordings it holds. |
| 5 | Posterior draws (under "Rarely changed") | `sets infer --n-samples` | `infer_sets(n_samples=)` | 1000 | The samples drawn from the posterior. |
| 5 | Drive phase at the first frame (under "Rarely changed") | none | `experiments.Tone(phase=)` | 0 rad | The phase every tone of the table is at on a recording's first frame. |
| 5 | Name of the observation, Name of the inference | `sets infer --observation-name`, `--name` | the two records' names | blank | The observation's name is required: the bench experiment is written under it. |
| 6 | Observation | `sets round --observation` | `round_sets(observation)` | the observation the last round used | The observation on sets of recordings the region is drawn around, one an inference wrote. A narrowed posterior's list offers only its own observation. |
| 6 | Region level | `sets round --level` | `round_sets(hpd_level=)` | 0.999 | The share of the parent's draws at the observation the region holds, along each direction narrowed. Generous on purpose; under 0.99 it says "Tighter than 0.99. Narrowing removes part of the prior for good; no later round gets it back." |
| 6 | Directions narrowed | `sets round --directions` | `round_sets(n_directions=)` | 5, or the model's parameters when it has fewer (the flag's default stays 5) | The parent's best-constrained principal axes the region narrows; the rest keep the prior's full width. At most the model's parameters. |
| 6 | Trainings (shown, never typed) | none | the parent's members | the parent's count | "Trainings: 3, as the posterior in use": as many trainings as the posterior in use averages, each trained in the one region. |
| 6 | Time for each training; the rows, the most passes and the seed (under "Rarely changed") | `sets round --budget-minutes`, `--pass-rows`, `--validation-rows`, `--max-passes`, `--seed` | `round_sets(wall_s=, pass_rows=, validation_rows=, max_passes=, seed=)` | as on the Training step | As on the Training step, for each of the round's trainings. |

A narrowing round's result replaces the posterior in use in steps 3 to 5 and offers **Check this
posterior** and **Run inference on the same observation**; the posterior it came from stays in
Records, to be loaded in step 3 again. An inference's result offers **Check this observation against
the posterior's draws** (the predictive check of that observation, beneath the result), **Narrow
around this observation** and **Run another inference**.

**A narrowing round of several variables keeps those its observation records.** With a posterior of x
and p in use, "Before you start" names the observation and its variables ("observation cell_b, a
simulated cell, 20 s, of the variables x and p", or "of the variable x"), and every recording the
round trains on holds exactly those: around an observation of x alone, every one hides p. The
posterior it makes reads recordings of those variables and no others: step 5's "Variables recorded"
refuses any others as they are ticked, before the press, and step 4 checks it with its round's
variables alone. For recordings of the other variables, load the posterior it came from in step 3 and
narrow that around an observation of them. No round of two variables has yet run at full size.

**The Checks step's list.** "The pass rule" decides, a block a set of recordings: "Two spontaneous
recordings", "Your usual set" and "The largest set" for an amortized posterior, which a record names
`spontaneous-pair`, `bench` and `largest`; "At its round's set" for a narrowed one, `round`. Each has
**Run at this set**; **Run the pass rule at all three sets** runs them one after another, and the head
line says "The pass rule: passed at 3 of 3 sets".

The three are made from the experiment the posterior was trained for, and each says what its own
holds: "The largest set the experiment's ranges hold: 5 recordings of 0.5 s, 2 spontaneous and 3
driven, under 3 drives." One whose recordings are those of another says so: "The same recordings as
'Two spontaneous recordings', so the pass rule checks them once." A set's state is the newest
full-size reading of the recordings it holds now, so a reading made at other recordings leaves it "Not
run yet", and the page says which it was made at.

The line under the head says when a pass means less than it may seem to:

- "No bar on its narrowing was measured for this model, so it was held to having learned something."
  That is every model but the hair bundle. For a hair bundle recorded otherwise than the bar was, the
  line names the recordings the bar was measured on instead: "The bar of 0.69 on its narrowing was
  measured on two spontaneous recordings of 10 s, which this posterior's are not, so it was held to
  having learned something."
- "It was trained on spontaneous recordings alone, so it was never checked on driven ones."
- "It was never checked on recordings driven on G, which it was trained on." Each set holds as many
  drives as the experiment's ranges allow, so where they allow fewer than the model has, a drive may be
  in none of the three.

"Before you start" says how long the three take only where it was measured, on the hair bundle at the
sets of its development experiments: "in about 50 minutes" for a posterior of one variable, and "in about
three and a half hours" for one of two, since each set is checked with each choice of variables the
training drew. For
any other posterior it says what the sets hold instead: "The three sets run one after another: sets
of 2, 4 and 16 recordings, 1,020 s recorded in all. How long that takes is not known."

"Informs, and a tool" lists the "Step check", the "Use of each part of the input", the "Timing of a
short fit" and "The card test", each with **Run**: they inform, and decide nothing. The card test
trains, checks and infers at a small size on the graphics card, on the model, the bounds file and
the experiment in use, in a scratch store that goes with it, and keeps nothing but its result in the
run's history: it says whether your own model runs through every step before a long training does.
A timing is of the experiment it read: once that is saved with other numbers, the row reads "Not
run yet" and says that the one before was made before the experiment changed. "What the data can tell"
lists the two readings
[below](#the-identifiability-report-the-map-and-the-rough-report). A check's result page offers
**All checks** and **Run again**. The pass rule's sizes are its checks' full sizes, which only
decide at those sizes, and no box changes them; the calibration at half the step ([The calibration
at half the step](science.md#the-calibration-at-half-the-step)) is the command line's `sets sbc
--half-step` alone.

**The memory limit** is set in Settings, This computer: **No limit**, or **Limit each batch to** a
number of GiB, remembered for this computer and applied as PRISM starts. It is the one setting the
window assigns to a `core.config` attribute (`SIM_VRAM_CEILING_GIB`, in `core/gui/memory_limit.py`),
which works because the batch planner reads the limit afresh every time it plans a batch
(`core.SBI.memory.vram_ceiling_gib`), not through a binding made at import. It caps what one batch
of simulations may plan to hold on the card; a batch that would need more is split, which costs
wall-clock and changes nothing in what is simulated. It cannot free memory. What it buys is keeping a
run inside the card's own memory, where otherwise Windows pages the batch into shared system memory
and it runs up to nine times slower with nothing in the log to say why. **Read now** reads the
card's free memory, once, off the window's thread; set the limit to about that, less about 1 GiB.
`PRISM_VRAM_CEILING_GIB`, when it holds a number in the environment the window starts in, takes
precedence, and Settings says so. The Training and Narrowing round steps say the limit in force under
"Before you start" ("Memory limit: 6 GiB for each batch of simulations (set in Settings, This
computer)." or "No memory limit is set on this computer."). While a run is live the limit is locked,
"Locked while a run is live.", and the run keeps the limit it started with.

### The identifiability report, the map and the rough report

Three readings say what the recordings can tell of each parameter. They inform and decide nothing,
and all three run on the graphics card alone. What each measures is in
[Identifiability limits](science.md#identifiability-limits), and every setting in
[identifiability](command-line.md#identifiability).

**Where they stand.** On Checks, "What the data can tell" holds two rows, "The identifiability
report" and "The local map". Both have **Open its page**, and it is one page, in the list's place:
**Run the report** stands under the report's rows and **Map at this set** under the map's, with
the latest result of each below them, and **Back to the checks** returns. The foot's main button
stays the pass rule's while the page is open: **Run the pass rule at all three sets** starts that
run, which can take hours, and not the report. On step 1, **The
rough report…** opens a page in the form's place, with **Run the rough report**, and **Back to the
model and options** returns. The rough report reads the statistics of the experiment shown on the
form, applied or not, and needs no prior and no posterior, so it can be read before anything is
trained. It does need a bounds file, since its points stand inside the limits. Its draws are taken
between those limits at random, evenly, or evenly in the logarithm for a parameter the model reads
so; they are never taken from a prior, whatever prior is in use. It reads the usual statistic sets
of the variables ticked, whatever is ticked on step 1's form. Choosing a bounds file there changes
nothing in step 2.

Each page shows the latest record and the day it was made, of the posterior in use or, on step 1, of
the experiment and the bounds file chosen; Records lists them all. One read at other recordings than
its sets hold now is not shown, and the page says so, naming the set. One made while Checks was
out of sight, or of a posterior brought into use while a run is live, is said to be there, not compared
yet with what its sets hold, until the page next reads them. Nothing is read while a run is live:
the page then offers what its last reading found, and for a posterior that came into use since it
offers nothing and says "What this page offers is read once the run in hand is over." The report's
page follows the posterior in use: when another comes into use, the sets of recordings, the confirming
posteriors and the map's set chosen for the last one are put back as they open, and the page
names those it put back. The threshold, the draws and the points ticked stay; the points are put
back too where the model's cells are no longer those offered before. A press that finds such a
change says so and starts nothing, so that you can look first.

**Reading the report's table.** A row is a set of recordings and the variables read of it ("x alone",
"x and p"), and a column a parameter.

- The number is the parameter's narrowing: the posterior's spread as a share of the prior's. 1 tells
  nothing new; the smaller, the more was learned.
- "(rarely drawn)" marks a row whose set of recordings was under 1 % of those the training drew. It is
  read less reliably than the others.
- "Least coverage at 0.95" has its line in brackets after it. Where a coverage falls below its line
  the page says so: the posterior is too sure of itself there, and its narrowing is too small with
  it.
- "Log ratio" is how much was learned of all the parameters together, in nats, at the least.
- A set of variables the training never drew is not read, and a line names it.

**Reading a direction.** Under the table stand the combinations of parameters each row tells apart,
the weakest first, three of them until you press **Show every direction**. A direction is a product
of powers, such as "n^1 · temp^−0.6", and its narrowing is read as a parameter's is. A parameter
read on its own scale and not by its logarithm, as s and delta_E are in the typed model, stands as
an exponent: "exp(0.3 s)". The power is not how much of the direction is that parameter's: a
parameter whose prior is narrow takes a large power for the same share. The share is the power times
the parameter's prior spread. The page weighs by that: the parameter with the largest share is named
first, at power 1, at most four are named, and those with less than a tenth of the first one's share
are left out, "· …" standing for them. A report made before its record held the spreads cannot be
weighed so. It lists the largest powers, and a line under it says what a power does not tell. Run
the report again to have it weighed.

**Which variable is needed.** With a number in "Threshold", a second table says it for each variable
and parameter. A variable is needed for a parameter that the posterior narrows to the threshold with
it and never without it. "Confirming" then asks, for each variable the training left out of some
sets of recordings, for a posterior trained without it: from the same prior, on the posterior's experiment with
that variable taken out, the others recorded alike at the same frame interval (`development` for
`development-two`). Each list holds every other posterior of the model trained on sets of
recordings, whatever it was trained on. One that is
narrowed, or was trained on any variables but the remaining ones, is refused under the row. One of
another experiment or another prior is refused once the report is run, before anything is simulated.
The last column says what the posterior chosen answers:

| "Confirmed" | what it says |
|---|---|
| "confirmed" | The posterior trained without the variable stays above the threshold at every set of recordings read. |
| "not confirmed: a posterior trained without it narrows it to 0.665 at The largest set" | Evidence against the claim, not a test still to make: a training without the variable reached the threshold all the same. The claim holds for the report's own posterior alone, and the table says "needed, for this posterior alone". |
| "not confirmed: no posterior trained without it" | The test has not been made. |
| "not confirmed: a set of recordings could not be read" | The test was made and could not answer. |

"cannot be judged: every set of variables read holds it" is said of a variable the training kept in
every set of recordings: nothing was read without it. The line under "Threshold" says it before the press
("The training kept x in every set of recordings, so no report can judge whether it is needed."), and
"Confirming" has no list for it. The same is so of a posterior of one variable. A narrowed posterior is read with
every variable its recordings hold, so its report takes no threshold.

The report's row on Checks counts the claims by how they stand: "At a threshold of 0.7 it makes 3
claims that a parameter needs a variable: 1 confirmed, 1 not confirmed, 1 refuted, since a posterior
trained without the variable reaches the threshold too."

The threshold is a choice, not a finding: another one claims other parameters. Read the narrowings
with and without the variable first. The window takes a threshold above 0 and below 1.
[Was a variable worth recording?](#was-a-variable-worth-recording) takes the question step by step.

**Reading the map and the rough report.** Both are read at points, the model's cells that give every
parameter and then the draws, and each point has a table of its own.

- "Information" is what the recordings tell of a parameter near the point, the others known. On the
  map 1 tells as much as the prior does, and 100 would narrow the parameter to a tenth of its
  prior's spread. On the rough report the same is said against the limits. One below 0, or no larger
  than its "Error", cannot be told from none.
- "From the mean" and "From the scatter" are its two parts. Where the scatter was not read, the page
  says why, and the information is the mean's alone. A map made before 18 December 2026 holds the
  mean's part alone, and reads "not recorded" for both.
- "Weakest directions" are the combinations told least. Their "Noise angle" is how far apart the two
  halves of the simulations put them. A large one says the direction is not settled: do not read a
  formula from it.
- An average's map shows the average of its trainings' readings; **Show each training's reading**
  shows each, with its errors.

### Was a variable worth recording?

You recorded a second variable, the open probability `p` beside the position `x` say, and want to
know what it told you that `x` alone would not have. You have a posterior trained on both, here on
the hair bundle's experiment `development-two`. The answer takes a second training.

1. **Train a posterior without the variable.** It is trained on the same experiment with that
   variable taken out: `development` is `development-two` without `p`. For an experiment of your own,
   open it from step 1 with **Open**, press **Save a copy…**, take the variable's row out of "What is
   recorded", change nothing else and save
   ([Typing an experiment](recordings.md#typing-an-experiment)). On Model and options choose it in
   "Experiment for training" and press **Apply model and options**. On Prior, load the prior the
   first posterior was trained from: a posterior from any other prior is refused as a confirming one.
   On Training, give it as many trainings as the first had and the same time for each, and start it.
2. **Put the first posterior back in use.** On Training, **Use a saved posterior instead…**, and load
   it. Both should have passed the pass rule, since a posterior that is too sure of itself shows
   parameters narrower than the recordings make them: run it for the second, on Checks, before you
   load the first again.
3. **Read the narrowings first.** On Checks, open the page of "The identifiability report", leave
   "Threshold" blank and press **Run the report**. The pass rule's three sets are ticked;
   `development` can be ticked too. At each set compare the row "x and p" with the row "x alone",
   parameter by parameter: the gap between them is what `p` adds for this posterior.
4. **Then make the claims.** Type a number in "Threshold", choose the posterior without `p` in the
   list "p:" of "Confirming", and run the report again. "needed" with "confirmed" says that only with
   `p` is the parameter narrowed to the threshold, by this posterior and by the one that never read
   `p`. The table [above](#the-identifiability-report-the-map-and-the-rough-report) says what the
   other answers mean. Of `x` nothing can be said here: `development-two` keeps it in every set.
5. **Know how far to trust them.**
   - A narrowing within about 0.02 of the threshold may fall on either side of it in another run,
     with the variable or without. Such a claim is not settled: run the report again, and say how
     far from the threshold it stands.
   - Compare log ratios between the rows of one report, not between two posteriors: between two they
     tell how far each was trained as well as what each variable holds. That is why both are given
     the same time; even so, the one without the variable gets further in it (in an hour each, on
     the hair bundle's development experiments, 48 or 49 passes against 26).
   - The claims are of this threshold, these sets and these trainings. The narrowings are the
     finding, and a claim is a way of reading them at one level.

[Identifiability limits](science.md#identifiability-limits) gives the figures behind these cautions,
and what was read of the open probability with the hair bundle's experiments.

## Settings that are not speed dials

Five of the prior's settings look like a trade of time for precision, and are not: each changes the
prior. [The prior](science.md#the-prior) gives the science behind them.

- **Candidates per round** (`--sweep-batch`). The global census runs a fixed number of rounds (Sweep
  rounds), and each round integrates its candidates over the whole stability test whatever the
  round's width, so a narrower round screens fewer candidates in about the same time. Half this
  number is also the batch of the random walk, which runs until the stable sets to collect are
  accepted. Shrinking it makes the prior worse without making it faster: measured in August 2026,
  when the walk still ran on the CPU, a prior build took 527 s at 2,048 candidates per round, and at
  32 it was still unfinished after more than 70 minutes.
- **Stability test length** (`--stability-units`). How long, in non-dimensional time units, the
  census and the random walk integrate each candidate. It defines what "stable" means: a longer
  screen rejects slow instabilities that a shorter one accepts, so it moves the prior's support, not
  only the time the sweep takes.
- **Smallest cluster and Cluster density** (`--min-cluster-size`, `--min-samples`). HDBSCAN clusters
  the accepted point cloud, and the number of clusters it finds is passed straight to the Gaussian
  mixture as its component count (`core.SBI.Priors.prior.Prior.construct_prior`), so these two decide
  how many modes the prior has. Measured on a small prior build of the older construction (before 30
  September 2026, when the walk still left clumps; [The prior](science.md#the-prior)), changing
  nothing else: a minimum cluster size of 5 gave 15 components, and 60 gave 1. The density sets how
  conservative HDBSCAN's estimate is, and so how many points it calls noise and how many clusters it
  finds; the mixture itself is then fitted to every accepted point, noise included. A different
  component count is a different prior, not a faster one.
- **Stable sets to collect** (`--max-sets`). The accepted sets are the point cloud HDBSCAN clusters
  and the mixture is fitted to. Past the census, the random walk adds points within a few steps of
  those already accepted, so where nearly the whole box is stable, as on the master and tier-1
  boxes, more of them re-weight the stable region rather than extend it. They do not buy statistical
  precision: a mixture of a few components needs nothing like 175,000 points.

The pass rule's sizes are not speed dials either: a rule read at smaller sizes is a reading, not a
verdict, and the window offers none ([The pass rule](science.md#the-pass-rule)).

## Kept trainings and kept rounds

A training on sets of recordings saves its fit after every pass, whatever its settings, as a record
of the kind `fit` (Records' "Unfinished trainings"), removed once its posterior is written: any stop,
a crash or a power cut loses at most the pass in progress (about 75 s at the sizes the Training step
opens at, measured on the development family in December 2026). One training of an average is kept
by its place in it.

- **Until PRISM is closed**, the run's page of a training that stopped or failed in its fit offers
  **Resume the training**; of an average stopped between two of its trainings, **Continue**.
- **After a reopening**, the Training step's "Kept trainings" lists each kept training, "Training 2
  of 3 of 'tier1_avg', stopped after pass 41", with **Resume** and **Delete**, and each averaged
  training's average begun and not finished, "Training 1 of 3 of 'tier1_avg' finished; 2 to come",
  with **Continue**; Home offers the same, and the rail says "Unfinished: 1 of 3 trainings done" of
  Training. A kept training this window is training reads "Running: a run of this window is
  training it." A kept training of the earlier design, a narrowing round's among them, is not listed:
  Records lists it and deletes it.
- **A kept narrowing round** is listed on the Narrowing round step's "Kept narrowing rounds", with
  **Resume** and **Delete**, and a round of an average stopped between two trainings with
  **Continue**, which only that step lists and runs, the rail saying "Unfinished: 1 of 3 trainings
  done" of Narrowing round and Home's **Continue** opening that step; Home's "Open Narrowing round"
  leads there, and the round's past view offers **Resume
  the training**. "Resume trains on in the region it was drawn in; the region is never drawn again."
- A Resume takes the settings the kept record holds, the seed among them, never the boxes' current
  values, and works only while the code that trains the network, the libraries, the card's kernel
  sources and NVRTC's version are what it was trained with; a refusal is said on the row.
- **It goes on only with the very files it was begun with**: the model's file as it was, byte for byte,
  a label and a usual value included, and its units file. So finish or delete a kept training before the
  model is saved again. Where a file was saved again all the same, the copy in the training's record
  brings the Resume back: the model's put back in the model's folder, the changed one kept aside, and
  PRISM started again; the units file's chosen in step 1 with **Choose a units file…**, which is also what
  to do where the file is gone ([After a reopening](getting-started.md#a-first-run-in-the-window)). A
  Continue begins its trainings anew, so it asks only that the model and the units mean what they did. A kept
  training with no name asks "Name this training" first, since a posterior needs one. **Delete** asks
  "Delete this kept training?" and says the passes it loses.

## What the window remembers

The window keeps what it remembers in `PRISM.ini`, a Qt settings file in your user settings folder
(`%APPDATA%\PRISM\` on Windows, `~/.config/PRISM/` on macOS and Linux; `core.gui.settings.settings`).
The window writes its size and position, and Records its kind and its table's sort, when the window
closes; each step writes what it remembers as the press that brings it into use runs, and the
appearance and the memory limit are written as soon as you change them. A key an older build wrote
and this one does not read is ignored, never restored.

| step or part | kept from the last session | opens fresh on every launch |
|---|---|---|
| 1, Model and options | the model and the experiment for training, as the step is applied (`inference_sets/model`, `inference_sets/experiment`), put back only for a model a training on sets of recordings trains; the name of the plan last used with each model, and when, as a hint | the plan picker, on "No plan"; the statistic sets and the learned part; the units source and the typed units; the rough report's variables, points and draws, its bounds file opening on the one step 2 used last |
| 2, Prior | the bounds file and the prior, as they come into use with a model trained for an experiment (`inference_sets/bounds`, `inference_sets/prior`) | the seven sweep and clustering boxes; the limits typed by hand, which always open on the file |
| 3, Training | the posterior last in use, whatever brought it into use (a training's end, a load, a check's or an inference's press; `inference_sets/posterior`); Trainings to average and Time for each training, as a training starts (`inference_sets/trainings`, `inference_sets/wall_s`) | the rows under "Rarely changed" (the rows of a pass, the validation rows and the most passes) and the seed, which is never remembered |
| 4, Checks | the posterior, as above | both boxes; the report's sets of recordings, threshold and confirming posteriors; the map's points, draws and set; the seed is drawn for each run |
| 5, Inference | the mode; the table's drives, by their kinds and frequencies, with which drive of which model each is, and its files (`inference_sets/infer/recordings`); the cell file, for the model it was chosen for; the set of recordings to simulate; with a posterior of several variables, those the recordings record, put back only for a posterior of the same variables (`inference_sets/infer/variables`); all written as an inference starts (`inference_sets/infer/`); the observation it wrote (`inference_sets/observation`) | every amplitude, blank; every frame interval, at the one the posterior in use was trained for while the table holds no file, and blank, the one of every recording's too, where files were put back; the draws and the drive's phase; the names and the note; the consent of a narrowed posterior, asked at every run |
| 6, Narrowing round | the observation and Time for each training, as a round starts (`inference_sets/round/observation`, `inference_sets/round/wall_s`) | Region level and Directions narrowed; the rows under "Rarely changed" and the seed |
| Records | the kind and the table's sort | nothing |
| Settings | the appearance; the memory limit and the keep-awake switch, for this computer | nothing |
| the window | its size and position | the part: it always opens on Home |

So the steps remember selections (the model, the experiment, the bounds file, the saved records in
use, the recordings' files, their drives' kinds and frequencies and the variables they record, the
cell file, the mode and the set to simulate) and the training budget; the amplitudes of the recordings open
blank, their frame intervals are never remembered, and every other setting opens at its default on
every launch. The
reasons, one per rule:

- **A science setting is never remembered**, because a remembered one outlives a change to
  `core/config.py`: a chi band retired in `core/config.py` was once restored from saved settings on
  every launch and trained a run of about five days on the old band.
- **A consent is never remembered**: **Run inference anyway** is answered by the session that runs,
  so a yes given once cannot silence a later refusal.
- **A seed is never remembered**: a remembered seed would silently make every run a repeat of the
  last one.
- **A record name and a note are never remembered**: a remembered name would be refused as taken at
  the next launch's first run.
- **Amplitudes and frame intervals are never remembered**: they are the bench's measurements of one
  day's recordings, and a remembered one would be read against another day's files.
- **Hand-edited grids are re-derived**: the bounds and cell value grids start from the selected
  file, because a value saved against another cell or model would be a wrong bound or a mis-bound
  parameter.

## Supported models

No model is built in, and none ships with PRISM. Every model of your own that loads is added to
`core.config.VALID_MODELS` (`core.registry.load_user_models`): one typed in the window or imported, and
one whose folder was written by hand. Not every part accepts every model.

| part | models of your own | on the command line |
|---|---|---|
| Parameter inference | step 1 lists every one with at least one parameter. One with no experiment, or none that can be used, is listed after the others and cannot be applied: step 1 says why, and offers **New experiment**. An imported model brings its experiments, and a model saved from the page it is typed on gets a first one with its save | `prior` and the `sets` family take a model of your own with at least one parameter, and drive it at its entry points ([prior](command-line.md#prior), [sets](command-line.md#sets)); the commands of the earlier design, which took the built-in models, are gone ([Commands that are gone](command-line.md#commands-that-are-gone)) |
| Records | all | `artifacts` |
| Your own models | all. **Open** shows every part of a model; one that a record was made with opens closed, and gains ranges or is copied | none |

A model may be typed with drives or without. Only one whose equations name a drive can be recorded
under one: any other is recorded spontaneously
([Defining a model of your own](recordings.md#defining-a-model-of-your-own)).
