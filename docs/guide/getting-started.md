# Getting started

Checked against commit 752323ee.

This page takes you from a fresh installation, which holds no model, to a first run in each front end,
and shows where PRISM keeps what it reads and what it writes, and how to keep a copy of your models.

## Launching PRISM

PRISM runs in the environment that `uv sync --locked` builds in the repository's folder, `.venv`, as
the root README's [installation steps](../../README.md#installation) say. The launchers find it
themselves. Every other command below runs with its `python`: `.venv\Scripts\python.exe` on Windows,
`.venv/bin/python` on macOS and Linux, or `python` after activating `.venv`. Only its `python` has
PRISM's dependencies installed.

| to start | on Windows (PowerShell) | on macOS and Linux (bash) |
|---|---|---|
| the window | `.\run.bat`, or the desktop shortcut it makes | `bash run.sh` |
| the window, directly | `python -m core.gui` | `python -m core.gui` |
| the command-line tool | `python -m core <subcommand>` | `python -m core <subcommand>` |

- **The launchers start the window with no console.** `run.bat` starts it with `.venv`'s
  `pythonw.exe` and returns at once, and `run.sh` starts it with `.venv/bin/python` when it is there,
  else `python3`, detached from the terminal, which may then be closed. Only one PRISM runs at a
  time, so a second start brings the open window to the front.
  What the window prints outside a
  run, a record another thread logs during one, the toolkit's own messages, an error nothing else
  caught and a crash of the interpreter go to `window-log.txt` beside the settings file, after a dated
  line for each launch; a run's full text is on the run's page and in the dated file it opens, in the
  `runs` folder there. A block in that file that opens `Windows fatal exception:` and lists the
  threads' Python stacks, followed by more of the same launch's lines, is not a crash: Python's fault
  handler, which PRISM points at that file to keep a crash of the interpreter, writes such a block
  for an exception Windows reports to the process even when the code that raised it handles it, and
  PRISM went on. After a real crash nothing of that launch follows the block; the next line, if any,
  is the next launch's dated one. A start that fails before its window is shown writes why to that
  file and, on Windows only, says so in a plain Windows message that names it, and a second start from
  `run.bat` or its shortcut that the open PRISM does not answer says so in one too. On macOS and
  Linux no message is shown: `run.sh` prints where to look as it starts. A direct launch keeps its
  console and writes there instead.
- **Which Python `run.bat` uses.** `.venv\Scripts\pythonw.exe` in the repository's folder, the
  environment `uv sync --locked` builds there, and no other. When that file is not there, a Windows
  message says what to do. `run.bat --where` prints the Python it would use, and starts nothing.
- **The desktop shortcut.** The first time `run.bat` runs it puts `PRISM.lnk` on the desktop
  (`.venv`'s `pythonw.exe -m core.gui`, started in the repository, with PRISM's icon) and leaves a
  mark, `shortcut-made`, beside the settings file; it never makes the shortcut again, even when it was
  deleted. `run.bat --make-shortcut` makes it, without starting PRISM, when it was never made; to make
  it again, delete the mark first (`run.bat --where` names it). The shortcut starts PRISM with
  the environment Windows gives it, so a variable set in a shell (`PRISM_ARTIFACTS`,
  `PRISM_VRAM_CEILING_GIB`) reaches the window only through `run.bat` started from that shell.
  The memory limit needs no variable: Settings, under This computer, keeps it for the computer it was
  set on, and a variable that holds a number takes precedence over it
  ([Memory planning](architecture.md#memory-planning-and-out-of-memory-recovery)).
- **`KMP_DUPLICATE_LIB_OK=TRUE`.** torch brings an OpenMP runtime of its own; where a second copy is
  loaded beside it (MKL's, in a conda environment), the first simulation can abort with
  "OMP Error #15" and no traceback unless this variable is set. Both entry modules, the window's
  `core.gui.__main__` and the tool's `core.__main__`, set it themselves (unless it is already set) and
  switch matplotlib to its non-interactive Agg backend, both before anything imports torch; the
  launchers set it too. Neither front end needs anything set around it.
- **The working directory does not matter** to PRISM's own folders: `core.config` finds them from its
  own location in the repository. It does matter to a path you type. A flag such as
  `--bounds Resources/Models/hairbundlegatingspring3d/bounds/master.txt` is read relative to where you
  are, so the examples in this guide are run from the repository root. They name the typed 3D
  hair-bundle model, which PRISM does not ship: with another model, write its folder, its files and its
  experiment in their place.
- **Zig's C compiler comes with the environment.** The fused simulator, on which an experiment's
  recordings are simulated, compiles its kernel for the processor with Zig's C compiler, which the
  `ziglang` package installs into `.venv` with the rest, at the version `uv.lock` and
  `requirements.txt` pin: there is no compiler to install. A process's first build of that kernel
  takes about 15 s, since Zig first builds its C library for the processor, into a folder of the
  process's own under the system's temporary folder (`prism-kernels-` and eight random characters),
  which is removed when the process ends; a later build in the same process takes well under a
  second. A process stopped by force leaves its folder, and the next process's first build removes
  it. The command line's `sets` family simulates on the fused simulator, and so do the window's
  Training, Checks, Inference and Narrowing round steps ([The fused simulator](architecture.md#the-fused-simulator),
  [sets train](command-line.md#sets-train)).

## Inputs and records

PRISM keeps its inputs apart from the records its runs generate. It ships no input at all: a fresh
installation has no `Resources/Models/` folder, and the first model you type or import makes it.

- **Inputs** live under `Resources/Models/`, one folder for each model, named for the model in lower
  case (`core.config.model_folder`). A model's folder holds every input of that model: `bounds/`
  (which parameters are inferred, in what order and over what box), `cells/` (one cell's initial
  conditions and parameter values), `units.json` or `units.txt` (the units the model's files are in),
  `plans/` (run plans: the settings of the six steps), `experiments/` (one experiment per file,
  `<name>.json`, `core.config.experiments_folder`: what is recorded of a model of your own, and
  under which drives) and, for a user-defined model, its definition, `<NAME>.json`, named for the
  model in capitals. The bounds, cell and units files are JSON or text, and one name means one file:
  `wide.json` beside `wide.txt` is refused. A model's `plans/` does not exist until its first plan is
  saved from the window, and a model saved from the page it is typed on gets a first experiment,
  `default.json`, of spontaneous recordings with no measurement noise, to be made your own before a
  long training; the command line's [sets](command-line.md#sets) family reads an experiment by its name,
  and the window's step 1 lists them and trains for the one chosen. The window's step 5 writes a bench
  experiment, `experiments/bench/<observation>.json`, from its table of recordings as each inference
  on recordings starts ([The bench experiment](recordings.md#the-bench-experiment)).
  An experiment is typed on a page of its own, under Your own models or from step 1
  ([Typing an experiment](recordings.md#typing-an-experiment)); bounds, cell, units and plan files are
  written by the window too, or by hand. None of them is in git, which passes over
  `Resources/Models/`: [keep a copy](#keeping-a-copy-of-your-models). What a run was made from is kept
  with it all the same, since every record holds a copy of the files it read
  ([What a record keeps](#what-a-record-keeps)). Under Your own models, the page a model is
  typed on writes its definition, with a bounds file, a cell file, a units file and a first
  experiment, into the model's folder (`core.Helpers.model_store.save_user_model`), and never over a
  bounds, cell or units file a person wrote; the page an experiment is typed on writes that experiment's
  one file, never over one a person wrote or one a training was made for; **Import a model…** copies
  a whole folder in; and **Delete** moves a model's whole folder to the Recycle Bin
  ([Defining a model of your own](recordings.md#defining-a-model-of-your-own)).
  [Bringing recordings](recordings.md#input-files)
  describes each format. An input where the earlier layout kept it, a model file directly in
  `Resources/Models/` or a file in a `Bounds/`, `Cells/`, `Units/` or `Plans/` folder beside it (an
  older clone, a backup, or a `PRISM_RESOURCES` root in that layout), is no longer read: move each
  file into its model's folder, `Bounds/<model>/` into `Models/<model>/bounds/`, `Cells/<model>/`
  into `cells/`, `Plans/<model>/` into `plans/`, `Units/<model>/units.txt` beside them, and
  `Models/<NAME>.json` into `Models/<name>/`.
- **Records**, what every stage and diagnostic writes, live under the records root
  (`Artifacts/` unless overridden), one directory per record:
  `<records root>/<kind directory>/<name>__<id>/`. [The artifact store](#the-artifact-store) below
  describes them, and the few outputs that are not records.

`core.config` resolves both roots from its own location, never from the working directory, and an
environment variable overrides each:

| root | default | override | when the override is read |
|---|---|---|---|
| inputs: `core.config.RESOURCES_ROOT` | `<repo>/Resources` | `PRISM_RESOURCES` | once, when `core.config` is imported |
| records: `core.config.artifacts_root()` | `<repo>/Artifacts` | `PRISM_ARTIFACTS` | at every call |

Which records root a run writes to:

- **the window**: the `PRISM_ARTIFACTS` root, resolved once, when the window starts
  (`core.gui.app.build_app`);
- **`sets smoke`**: the root `--store-root` names; without it, a fresh temporary directory made for that
  run, whose path the first `[smoke]` line prints and which is left on disk unless the run failed before
  writing anything;
- **every other subcommand**, the `artifacts` family included: the `PRISM_ARTIFACTS` root, and no
  other (`core.tool.main`).

To keep a first try away from the real store, point `PRISM_ARTIFACTS` at a scratch folder before you
start anything, and delete the folder when you are done:

```powershell
$env:PRISM_ARTIFACTS = "$HOME\prism-scratch"
```

```bash
export PRISM_ARTIFACTS="$HOME/prism-scratch"
```

### Keeping a copy of your models

Your models are yours alone: they stand in `Resources/Models/` in PRISM's own folder, which git passes
over, so no commit and no push holds them, and a fresh clone of PRISM has none.

- **To keep one**, copy its whole folder, `Resources/Models/<name>/`, to wherever you keep what you
  would not lose: another drive, a backed-up folder. **Open the folder**, beside the model under Your
  own models, shows it. Copy it again after you change it, and with PRISM idle: a plan, an experiment or a
  bench experiment saved since is in the folder and not in the copy.
- **To have it back**, on this computer or another, press **Import a model…** and choose the copy
  ([Importing a model](recordings.md#importing-a-model)). It comes in byte for byte, and the copy stays
  as it was. A model of that name already there has to be deleted first.
- **What git can do to them.** `git clean -x` removes every file git passes over, your models among
  them. Checking out a commit from before PRISM stopped shipping a model, the hair bundle, writes that
  commit's files over yours of the same names, and going back to a newer one removes them. To look at such
  a commit, use a second clone.

The records are in git no more than the models are: `Artifacts/` is a folder of its own to copy.

## A first run in the window

**From nothing to a first result.** With no model, Home's heading is "Start with a model", and under it
stand the two ways to one and the way from there:

1. **A model.** **Type a model**: its equations, its parameters and the range of each; or **Import a
   model…**: a folder kept from another computer or an earlier PRISM, with its experiments
   ([Defining a model of your own](recordings.md#defining-a-model-of-your-own)).
2. **An experiment**: what you record of a cell, how it is driven, and how far your recordings may
   differ ([Typing an experiment](recordings.md#typing-an-experiment)). An imported model brings its own;
   a typed one has a first, `default`, of spontaneous recordings alone, whose noise is none until you type
   your instrument's. For a model with none that can be used, while nothing has been made yet, Home offers
   **Type an experiment**.
3. **The six steps** of Parameter inference, below: a model and its experiment applied, a prior built,
   a posterior trained, checked, and run on your recordings or on a simulated cell. For a first look
   set "Trainings to average" to 1 and "Time for each training" to a few minutes: that shows the way
   working, and its numbers mean nothing.

With no model, step 1 offers the same two ways and says "Needs a model: type one, or import one.", and
each later step that it needs one. Home also names, then, a folder among your models in which PRISM can
read no model, or that it cannot look in, with **See why**, which opens the list of Your own models,
where the reason stands, in Windows' words where Windows would not open it.

The window opens on Home, which says what to do next. The inference chain is the six steps of
Parameter inference, which the rail lists under that part while it is open; each step is a page of
its own, Alt+1 to Alt+6 open them from anywhere, and they are used in order. All six are built the
same way and are described here. [The window](window.md) describes every setting, and
[The Parameter inference steps](window.md#the-parameter-inference-steps) says what each step needs
before it can start.

**Home.** Home's heading says the next step and its button goes there. PRISM starts every launch
with nothing loaded. When a model was in use last time and nothing is loaded yet, Home's button reads
**Continue with these** and its sentence lists what that is: the model, the experiment for training, the
bounds file, the prior, the posterior, the observation and the plan last used, each only while it can
still be found as it was used. One press applies step 1, then loads the prior, the posterior and the
observation one after another, each once the one before has returned its record; nothing is loaded
until you press. If you changed the forms and did not apply them, the press first asks and lists what
it would set, with "Keep what is there" as its safe answer. A chain that stops says where, under
Home's heading, and the step it stopped at says why.

**A step's page.** Each step has a heading, a line that says what the step holds ("In use"), the
form, and a foot that never scrolls: **Before you start** lists what stops the start (marked Error or
Blocked), what needs attention and what is fine, with the words that go beside the main button, and
**Check again** reads the saved records again. A page reads the disk when it is shown, 300 ms after
your last edit, when a run ends, when the store changes, at **Check again** and at the press, and
never while a run is live (on Checks an edit reads nothing: a check's form is judged against the
page's last reading). Under each setting a small word says where its value came from: usual,
changed from the usual, kept from last time, "from plan NAME", or changed from the plan.

1. **Model and options.** Choose the model and the experiment its posterior is trained for, then
   press **Apply model and options**. The list holds every model with a parameter to infer; one with no
   experiment that can be used stands after the others, and cannot be applied until it has one. **Open**
   and **New…** beside the experiment open the page one is typed on. Under "Rarely changed" stand what
   each recording is read by (the statistic sets and the
   learned part, the two together at every launch, and the numbers between variables with them for
   an experiment of several) and the units. Applying while records are in use asks first, because it
   starts a new session. The **Plan** row fills every step's settings from a plan file ([Run
   plans](recordings.md#run-plans)). **The rough report…** opens a page that says, before any
   training, what the experiment's recordings would tell of each parameter ([The identifiability
   report, the map and the rough
   report](window.md#the-identifiability-report-the-map-and-the-rough-report)).
2. **Prior.** Choose a bounds file, give the prior a Name, and press **Build a new prior**, which
   runs the stability sweep and fits the prior. **Use a saved prior instead…** switches the page to
   its list of saved priors, and **Load this prior** loads the one you chose. The list holds the
   model's own bounds files, and the prior is screened by the model's own simulator, each parameter
   under its own name, as **Before you start** says; a saved prior an earlier PRISM made is said so
   and not loaded, and one made with other equations or in other units is refused, saying what differs
   ([What a record keeps](#what-a-record-keeps)).
3. **Training.** Set how many trainings to average (1 to 8) and the time for each, give the
   posterior a Name, and press **Start training**. Each training, from a seed of its own, trains on
   recordings simulated afresh at every pass, for the experiment and with the statistic sets step 1
   holds, and their average is written as the posterior. Under "Rarely changed" stand the rows of a
   pass and of the validation, the most passes and the seed (left blank, it is drawn and recorded).
   **Before you start** says the prior and the experiment, how long the trainings may take on the
   graphics card, and the memory limit.
   **Use a saved posterior instead…** switches the page to the saved posteriors of the model in use,
   each with its kind, its experiment and what the pass rule said of it, and **Load this posterior**
   loads one; **Average saved trainings** there averages two to eight finished trainings of the
   experiment step 1 holds into a posterior of their own. An experiment that records several
   variables, as `development-two` does, gives a posterior that reads recordings of any set of them
   its training drew ([The experiment file](recordings.md#the-experiment-file)).
4. **Checks.** The checks of a posterior trained on sets of recordings; one of the earlier design,
   or none, leaves the page saying why and runs nothing. The pass rule decides: a headline over it
   says at how many of its three sets of recordings it has passed ("The pass rule: passed at 2 of 3
   sets"), and a block for each says its state, what recordings it holds, what the newest full-size
   reading of those recordings found, and **Run at this set**. (What the window calls a set of
   recordings, a record and the command line call a design.) The three are made from the experiment the
   posterior was trained for: "Two spontaneous recordings"; "Your usual set", the experiment's own; and
   "The largest set", the most its ranges hold. A narrowed posterior is decided at its round's set alone,
   in a block of its own. The foot's main button runs the rule at all three sets, or at the round's
   set for a narrowed posterior. For the hair bundle's development experiments that takes about 50
   minutes for a posterior of one variable and about three and a half hours for one of two; for any
   other the time is not known beforehand, and "Before you start" says what the three hold instead.
   Each set writes its calibration's record, its predictive check's and the rule's own. A block
   opens its set's result page (**All checks** goes back): the coverage at four levels against its
   line, the narrowing of each parameter, the floor (judged, or reported: 0.69 for the hair bundle on
   the recordings that bar was measured on, and for any other posterior that it learned something at
   all), the predictive check's flagged count with its references, reported and not judged, and its
   figures, and the plain sentence that this check is not sharp. Under the sets, a table of the
   checks that inform, and a tool: the step check (its **Observations at each step**), the use of each
   part of the input (its **Held-out rows**), the timing of a short fit, at the Training step's
   settings, and the card test, each with **Run**. The two sizes are the form's only settings; the
   pass rule's sizes are its own and cannot be set, since it decides a set only at them. Last,
   "What the data can tell" opens the page of the identifiability report and the local map, which say
   how much each parameter is narrowed, and by which variable, and decide nothing ([how to read
   them](window.md#the-identifiability-report-the-map-and-the-rough-report)). A record counts only for
   the posterior it was made for, matched by id. The timing writes a diagnostic record; the card test
   keeps nothing but its result, in the run's history.
5. **Inference.** Choose what to run a posterior trained on sets of recordings on ("Run on"). "Your
   recordings" is a table of recordings grouped by drive: "Spontaneous recordings" first, then a
   group a drive (**Add a drive**), one tone or two, each its frequency in Hz and its amplitude in
   the drive's unit, and under each group its files (**Add a file**), each with its frame interval in
   ms. **Frame interval of every recording** fills every file's box, and a file's own box can differ. It
   opens at the interval the posterior was trained for while the table holds no file; at a launch that
   puts files back it is blank, as their own boxes are, until you type it. The files are
   numbered in the order they were made. The amplitudes open blank at every
   launch and must be typed; **Fill the table** fills the drives from a bench experiment saved
   before ([The bench experiment](recordings.md#the-bench-experiment)). With a posterior of several
   variables, tick under "Variables recorded" those the recordings hold; a `.csv` is read by its
   last columns, so read the line under its row, which says which column is read as which variable
   ([Recording files and drive frequencies](recordings.md#recording-files-and-drive-frequencies)).
   "A simulated cell" takes a cell file of the model (**Edit the values by hand** opens it in the
   computer's editor) and the **Set of recordings to simulate**, one of the pass rule's three. Give the
   observation a name, which is required (the drives are saved as a bench experiment under it when
   the inference starts), and the inference one if you wish, then press **Run inference**. A
   posterior narrowed around one observation asks before every inference, in both modes, whether to
   run on another observation. Once the run has ended the step says its result: a table of each
   parameter's 5 %, median and 95 % values with its unit (and, for a simulated cell, the value it
   was simulated with), each recording inside or outside what the training saw (outside is a
   warning, never a stop), and the two records saved, with the variables the observation records
   where the posterior has several; beneath it, **Check this observation against the posterior's
   draws** runs the predictive check of that observation, which informs and decides nothing. From
   there **Narrow around this observation**, where a round can be run around it from the posterior
   in use, opens step 6 with that observation chosen. When the run returns its records, the names
   and the note it was handed are emptied and the result stays; **Run another inference** clears the
   result, keeping the rest of the form.
6. **Narrowing round**, when you want it: it trains a second posterior for one observation only, the
   prior cut down to the region the posterior in use finds believable there, with as many trainings as
   that posterior averages (the step shows the count; it is never typed). With a posterior of several
   variables the round trains on recordings of the variables the observation records, and the
   posterior it makes reads those alone ([The inference settings](window.md#the-inference-settings)).
   Choose the observation (the list holds the observations on sets of recordings of the model in use,
   and the one an inference has just made is chosen once its run has ended), the **Region level**
   (0.999 usual; below 0.99 the step warns that narrowing removes part of the prior for good) and the
   **Directions narrowed** (at most the model's parameters), the **Time for each training** and,
   folded under Rarely changed, the rows of a pass, the validation rows, the most passes and the seed,
   as on the Training step; give the new posterior a Name, and press **Start the narrowing round**.
   "Before you start" says how long its trainings may take on the card, as the Training step's does.
   The posterior it makes comes into use at step 3 and is valid only near that observation; the
   posterior it came from stays in Records. The result offers **Check this posterior** and **Run
   inference on the same observation**.

The name is typed before the run and the record is written under it when the run completes; there is
no Save afterwards on any step. The names of a prior, a posterior and a narrowing round's posterior
are required; those of a check's record and of an inference are optional, and Inference's observation
needs one. A name is checked as you type against the store's rule (the letters a to z in either case,
digits, `_`, `.` and `-`, at most 64 characters, starting with a letter or a digit) and against the
names already taken. Under a choice on its form that differs from what the step holds, a step says
"Changed, not applied" and what is in use; "In use" counts such choices, and the rail marks the step.

While a step's run goes, the run's own page stands in place of the step's form: where the run stands,
its messages and the figures it made, and a stop button that asks before it stops anything that would
be lost. The foot of the rail says what is running from any part, and pressing it goes to the run.
Each stage writes its record when it completes.

**The memory limit.** In Settings, under This computer, **Memory limit** is either "No limit" or
"Limit each batch to" a number of GiB: the most graphics-card memory one batch of simulations may plan
to use. It changes how a batch is split, never what is simulated, it is remembered for the computer it
was set on, and the Training step's "Before you start" names the limit in force. A full-size
simulation on a card shared with the desktop needs it set ([The retrain runbook](retrain.md)). The
same page holds the switch that keeps the computer awake while a run is live. The limit is locked while a
run is live.

**A model changed under what is in use.** A model can be deleted, saved again or imported anew while the
steps hold it, or a prior or a posterior made with it. The step that holds what no longer fits is marked
Attention, and says why under "Before you start" before any press; the steps after it say what they wait
for ("Needs step 1 applied again"); and no run starts. What lifts it depends on what changed:

- **the model is gone** ("not in PRISM"): import it again, under Your own models, to go on from what is in
  use, or apply another in step 1;
- **the units its file gives changed** since step 1 was applied ("units changed"): apply step 1 again,
  which takes them as they are now, and lets go of what was made in the others;
- **the prior or the posterior in use was made with other equations** ("Model changed"), or in other
  units: make or load another, or change the model back to what it was ([What a record
  keeps](#what-a-record-keeps)).

**Closing PRISM.** With nothing running and nothing half typed, the window closes. While a run is live it
asks "Close PRISM?" and says what a stop keeps: **Keep running**, the safe answer, or **Stop the run and
close**, which closes PRISM once the run has stopped. With a model or an experiment typed under Your own
models and not saved, it asks "Not saved yet": **Go on with it** goes to what was typed, and **Close
without saving** lets it go. With both, the run is asked about first, and nothing is stopped before both
are answered.

**After a reopening.** A training on sets of recordings is kept after every pass: one stopped,
failed or cut off (PRISM or the computer closed during it) is listed on the Training step, by which
training of how many it is ("Training 2 of 3 of 'tier1_avg', stopped after pass 41"), with **Resume**
and **Delete**, and Home offers it with **Resume**. **Resume** asks for what it needs held first (its
model, its experiment and the units file it was begun with in step 1, its prior in step 2; press it too
early and the row says what is missing), then makes the next pass at once with the settings the training was
started with, and the trainings after it follow. It goes on only with the very files the training was
begun with: any save of the model since, a label or a usual value among the changes, stops it. So finish
or delete a kept training before you save its model again. Where a file was saved again all the same, the
copy in the training's own record, in its folder under `Artifacts/fits/`, brings the **Resume** back:

- **the model's file**: keep the changed one aside, put the copy in its place in the model's folder, and
  start PRISM again;
- **the units file**, gone or saved again, the model's own or one chosen from elsewhere: choose the copy in
  step 1, under "Rarely changed", with **Choose a units file…**, and apply the step.

An average whose first trainings finished and whose next had not begun is
listed too ("Training 1 of 3 of 'tier1_avg' finished; 2 to come"), with **Continue**, which trains
the rest and writes the average, and asks only that the model and the units mean what they did; an
average a narrowing round began is continued as that round. A
kept training of the earlier design is listed on no step: Records lists it and deletes it.
A narrowing round is kept after every pass the same way: one stopped, failed or cut off is listed on
the Narrowing round step under what is in use, by which training of how many of its round it is and
the pass it holds, with what it trains around (the posterior it was narrowed from and its
observation) and **Resume** and **Delete** beside it; Home's button then reads **Open Narrowing
round** and leads there, and the past view of the round's run offers **Resume the training** as
well. **Resume** asks for its model in step 1 first, then trains on in the region its rows were
drawn in, from the settings its record holds; the region is never drawn again. A round of an average
whose first trainings finished is listed there too, with **Continue**. A kept round whose posterior,
prior or observation is no longer in Records is listed with the reason and **Delete** only; it is not
Home's next step, and its past view offers no button and says why and where it can be deleted. A
kept narrowing round of the earlier design is listed on no step either. The Training step lists no
narrowing round on sets of recordings.

A short training (one training to average, a few minutes for it) gives a posterior that shows the
chain working and nothing more: at that size neither the posterior nor its checks mean anything. The
Training step opens at a full-size run, three trainings of up to 6 hours each, about 18 hours on the
graphics card, which [The retrain runbook](retrain.md) walks through. The Checks step's card test
runs the whole route at small sizes in a few minutes, on the model and the experiment in use, and keeps
nothing: run it on a model of your own before its first long training.
[The window](window.md) covers every setting, and
[The inference settings](window.md#the-inference-settings) says what each setting really changes.

## A first run on the command line

The commands here run on a model you typed or imported; the ones below name the typed 3D hair-bundle
model, so import its folder first, or write your own model's in its place. For a model typed in the
window that is its folder's name, `bounds/default.json`, `cells/default.json` and the experiment
`default`, unless you named them otherwise.

The tool's own end-to-end run is `sets smoke`, the card test of sets of recordings: it builds a prior,
trains a set posterior, calibrates it, checks it, infers from recordings it simulates and, for
recordings of one variable, narrows around them. Name the model, its bounds file and its experiment, all
three: without them it is refused, and writes nothing. Everything but the prior runs at small sizes, and
the prior is built at its full default size, so the run takes several minutes; it needs the card:

```bash
python -m core sets smoke --model HAIRBUNDLEGATINGSPRING3D --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --experiment development
```

Every other command but the `artifacts` family requires `--bounds` too: the bounds file declares which
parameters are inferred and over what box, and a posterior loads only under the bounds file it was
trained with.

The first `[smoke]` line prints the stages, the seed, the prior and the temporary store the run
writes; each stage ends with an `[ok]` line. At these sizes the run says that the route works, and
nothing about calibration. [sets smoke](command-line.md#sets-smoke) lists what to watch in its
output.

A real chain runs the stages one by one, each writing a record the next one names:

```bash
python -m core prior          --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --name first_prior
python -m core sets train     --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --prior first_prior --experiment development --name first_posterior
python -m core sets pass-rule --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior first_posterior
python -m core sets infer     --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior first_posterior --cell Resources/Models/hairbundlegatingspring3d/cells/master_spont_tier1.txt --design bench
```

Keep `--bounds` the same along the chain: a posterior loads only over the bounds file it was trained
with. At its defaults `sets train` is a full-size training run (up to six hours,
`--budget-minutes` 360); add a small `--max-passes` for a first look.
[Worked examples](command-line.md#worked-examples) has complete chains, and every subcommand's
`--help` lists its flags.

## The artifact store

Every record belongs to one of seven kinds, the keys of `core.artifacts.store.KIND_DIRS`. A kind is
named in the singular, and its directory in the plural.

| kind | directory under the root | written by the tool | written by the window |
|---|---|---|---|
| `prior` | `priors/` | `prior` | step 2, Prior |
| `posterior` | `posteriors/` | `sets train`, `sets average`, `sets round` | steps 3 and 6, Training and Narrowing round |
| `observation` | `observations/` | `sets infer` | step 5, Inference |
| `calibration` | `calibrations/` | `sets sbc`, `sets ppc`, `sets pass-rule` | steps 4 and 5, Checks and Inference (the predictive check of an observation) |
| `inference` | `inferences/` | `sets infer` | step 5, Inference |
| `diagnostic` | `diagnostics/` | `sets pass-rule`, `sets step`, `sets input-use`, `sets timing`, `identifiability report`, `identifiability map`, `identifiability rough` | steps 1 and 4, Model and options (the rough report) and Checks |
| `fit` | `fits/` | `sets train`, `sets round` | steps 3 and 6, Training and Narrowing round |

`sets smoke` writes every kind but `fit` into its own root, and leaves no kept training. A few things are saved outside the kinds, with no manifest:

- a figure window's **Save As…**, Records' **Save…** and **Lineage report…**, and `artifacts summary
  --out` each write where you choose;
- a model or an experiment saved under Your own models, an import or a delete there, a plan saved from
  the window and a bench experiment step 5 writes change the inputs root, as described under
  [Inputs and records](#inputs-and-records).

### What a record keeps

A record's directory holds:

- `manifest.json`: what the record is and how it was made, including the git revision and the
  environment, the input files and their hashes, its parents, its payloads' digests, its settings and
  its results;
- `log.txt`: the run's records, one per line, stamped `HH:MM:SS info`, `HH:MM:SS warning` or
  `HH:MM:SS error`, with every Python warning raised meanwhile (`core.runs`);
- its payload files, such as `prior.pt`, `posterior.pt` or `results.json`, and a
  `figures/` folder of its figures;
- a copy of each input file it was made from, as the run read it: the model's file, its bounds, its
  units, the cell file of a simulated cell, and the experiment. Each has its own file's name; where two
  share one, as `default.json` often does, they are `default-bounds.json` and `default-cell.json`. A copy
  that could not be written is said, and never costs the run. Records
  shows under each input "kept here as", and says of a copy that is no longer as it was written that it
  was changed, or is gone. So a record can be read, and what it was made from had again, when the file
  has been edited since or the model deleted.

**A result is for the model it was made with.** A prior and a posterior are refused, when they are
loaded and when a run is handed them, once the model of that name means something else to a simulation
than it did. What the two files say is compared, not their bytes.

| no change | a change |
|---|---|
| a label, a usual value, a default range, a comment in the units file | a variable more or fewer, an equation, a noise, a start or a named expression |
| the file's format, its spacing, the order of its parts | a constant, or how a scale is worked out |
| the spacing of an equation, the order of a sum's terms, how a number is written | a drive: one more or fewer, its unit, what it is divided by |
| | the unit of a length or a time, or of a force where the model has one |

An equation worked over by hand counts as another, `k*x + k*y` for `k*(x + y)` say, since nothing
proves the two equal. The refusal says what differs, and where the record's own copy lies ("Prior
'first_prior' was made with the model X as it was then, and that model is another one now: …"). Then:

- **to use the result again**, change the model back to what it was: its file and its units as the record's
  copies have them. The result loads as before, whatever was done in between;
- **to go on with the changed model**, make a prior and a training for it. The old results stay in
  Records, can be read there, and no longer stop the model being changed on its page;
- **to have both**, import the record's copy as a model of another name: write the new name in the file and
  in the file's own name, and put it in a folder with the record's units file, a folder `bounds` that holds
  its bounds file, and a folder `experiments` that holds its experiment with the new name written in it too,
  as the refusal says. That makes a separate model, for what is made with
  it from then on: it does not bring the old result back, which is held to its own model's name.

A record made before PRISM kept these copies has none, and is read by its model's name alone: nothing
tells whether the model has changed since. One whose copy of the model's file could not be written is read
while that file is the very one it was made with, and refused once it is another. A training kept partway
asks more: the very files it was begun with, byte for byte, so that even a label saved anew stops its **Resume** until the record's copy is put
back ([After a reopening](#a-first-run-in-the-window)).

A record is written when its run completes. A run that fails or is stopped leaves no record, with
one exception: **a kept training** (`fit`) is a training on sets of recordings saved after every pass;
one that stops or fails partway stays kept at its last saved pass, to be resumed, and it is removed
once its posterior is written.

A folder `fdt/` beside the kind directories is where an older PRISM kept its effective-temperature
records, and a folder `simulations/` its training cache. Neither is a kind: nothing lists, reads or
removes them, and what they hold stays as it is until you move or delete it yourself.

**Records of an earlier PRISM.** A record of the design before sets of recordings (a prior not
screened on its model's own kernel, a posterior or an observation of another mode, a check whose
results are of another mode, or a record one of whose parents is of an earlier PRISM) is listed and
deleted as any record is, and refused by every loader of a prior, a posterior or an observation, in one
sentence: "The posterior 'p' was made by an earlier PRISM, which this one cannot read." Records and
`artifacts show` say that sentence above its manifest, for a record of any kind.

**Names and ids.**

- A record's id is the UTC time it was created, `YYYYMMDDTHHMMSS`, with `-2`, `-3` and so on added when
  two land in the same second.
- A record directory is `<name>__<id>`, or `_unnamed__<id>` until it is named.
- A name starts with a letter or a digit, holds letters, digits, `_`, `.` and `-`, runs to at most 64
  characters, and may not be shaped like an id. Names are unique within a kind.
- A reference to a record, wherever a flag asks for one (`--prior`, `--posterior`, `--observation`,
  `--continue-after`, an `artifacts` mode's `<ref>`), is its name or its bare id; `--resume-fit` takes a kept
  training's bare id alone. The directory name
  `_unnamed__<id>` is not a reference.
- A taken name is refused when the stage starts, before anything is spent; the window checks it as it
  is typed, and every step that writes a record asks for its name before the run.
- Naming a record after the fact is a rename (`ArtifactStore.rename`): the manifest is rewritten, then
  the directory is renamed. The window names a record when its run starts and has no control that
  renames one.

**Loading refuses a mismatch.** Loading checks a record against the configuration in use before
anything is spent: the model and the parameter set and its order; for a prior or a posterior also
the box, and that the model's equations and units are those it was made with
([What a record keeps](#what-a-record-keeps)); for a posterior or an observation the mode and the
conditioning width.
[The artifact store](architecture.md#the-artifact-store) lists every check each loader makes, and
the recorded settings it leaves unchecked. The load path has exactly two escape hatches, the fields
of `core.artifacts.Accept`, and neither lets a mismatch through:

- `truncated`: load a posterior that a narrowing round trained, which is valid only near the
  observation its region was drawn around (`--accept-truncated`; in the window, the question "Load a
  posterior from a narrowing round?" at step 3, Training);
- `other_observation`: run such a posterior on an observation other than its region's
  (`--accept-other-observation`; in the window, **Run inference anyway** in the question "Run on
  another observation?" at step 5, Inference, asked at every such run).

Each use is recorded downstream: an inference, a calibration and every diagnostic that loads a
posterior record the acceptances they ran under, and a narrowing round records the ones its parent
was loaded under.

## Browsing the store

**In the window**, the part Records (Ctrl+3), whose page is headed Records, reads the store:

- choose a kind, and a table lists its records: name and created for every kind, then Mode, Experiment
  and Amortized for a posterior; Mode and Experiment
  for an observation; Check, Set and Result for a calibration and a diagnostic (a Result for the
  checks that decide, the calibration, the predictive check and the pass rule, and none for the others);
  For, Passes and State for an unfinished training; then the note. A record on sets of recordings says
  its Mode as "sets", "sets, average of 3", "sets, narrowed" or "sets, narrowed average of 3". Its
  Experiment is the one it was made for: a narrowed posterior's names the observation it was narrowed
  around too, an observation's its count of recordings. A check's Set is the set of recordings it was read
  at ("Two spontaneous recordings", "Your usual set", "The largest set", "At its round's set"). In the
  Check column "Identifiability
  report", "Local map" and "Rough report" are the readings of what the data can tell
  ([The identifiability report, the map and the rough report](window.md#the-identifiability-report-the-map-and-the-rough-report)),
  which decide nothing and so have no Result. `artifacts list` shows the same columns;
- select a record, and the detail pane shows its manifest and its run's log; **Save…** writes what is
  shown to a text file, and **Lineage report…** writes the record and its parents, back through the
  chain;
- the Actions box sets or clears the record's note (**Set**) and deletes it (**Delete…**, refused
  while any other record depends on it);
- **Sweep this kind…** removes the kind's directories that have no manifest at all and any loose file
  inside its folder; **Sweep all kinds…** does that for every kind and also removes the legacy
  `crossval/` directory an older build left beside the kind directories
  (`core.artifacts.store.LEGACY_DIRS`). Each asks before it removes anything.

Reading is never blocked. The actions that change the store are refused while a run in the window is
live (`core.gui.screens.artifact_screen.ArtifactScreen`). A run in another process, such as a
command-line run, is guarded only by the sweeps' recency check: a directory or file written in the
last five minutes is refused rather than removed (`core.artifacts.store.RECENT_WRITE_SECONDS`),
because an ordinary record's manifest is written last and a run in flight looks like a leftover
until then. A kept training is the exception: one that a running process holds, in this window or
any other process, cannot be deleted. Its removal takes the training's own lock and holds it while the
record goes, so a resume cannot begin on it meanwhile (`core.SBI.fit_state.FitLock`).

**On the command line**, the `artifacts` family does the same against the `PRISM_ARTIFACTS` root:

| command | what it does |
|---|---|
| `python -m core artifacts list [<kind>]` | one line per record of a kind, or of all seven kinds under headings |
| `python -m core artifacts show <kind> <ref>` | the record's manifest and its run's log |
| `python -m core artifacts note <kind> <ref> --note TEXT` | sets the note; `--note ''` clears it |
| `python -m core artifacts rm <kind> <ref>` | deletes one record; refused while anything depends on it |
| `python -m core artifacts sweep [<kind>] [--yes]` | removes directories with no manifest and loose files, and, with no kind, the legacy `crossval/` directory; anything written in the last five minutes is refused and named; a dry run until `--yes` |
| `python -m core artifacts summary <kind> <ref> [--out PATH]` | the lineage report: the record, then its parents |

The family loads nothing, so it cannot say whether a posterior matches your bounds file; loading it
does. [artifacts](command-line.md#artifacts) has every mode in full (`core.tool.browse`).
