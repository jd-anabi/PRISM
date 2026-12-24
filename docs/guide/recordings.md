# Bringing recordings

Checked against commit 752323ee.

This page is for a lab member who brings a preparation and its recordings to PRISM. It covers the
files that describe a cell, which bounds file a cell is checked against, what a bench recording must
be, how to define a model of your own, and the experiment file, which says what is recorded of a
model of your own and how. Read [Getting started](getting-started.md) first. Every
flag is described in [The command-line tool](command-line.md), and every control of the window in
[The window](window.md); the commands below are run from the repository root. PRISM ships no model. The
examples here are files of the typed 3D hair-bundle model, so they need its folder imported first
([The typed 3D hair-bundle model](#the-typed-3d-hair-bundle-model)); for a model of your own, read them as
the shape of its files.

## Input files

A model's inputs live under `Resources/Models/`, one folder for each model, named for it in
lower case, which holds every input of that model
([Inputs and records](getting-started.md#inputs-and-records)). The bounds, cell and units files are
each read in two formats, JSON and text, told by the file's ending, and a file says the same in
either. PRISM writes JSON, when a model is saved from
[the page a model is typed on](#the-page-a-model-is-typed-on); a person may type either.

- **JSON** (`.json`) is read strictly: what cannot be taken for certain is refused, naming the file and
  the place. That is a name given twice, a number that is `NaN`, `true` or in quotes, a
  part that is misspelt or missing, a comma after the last entry ("The bounds file 'wide.json' cannot
  be read at line 4, column 23: no comma may stand after the last entry."). A name is made of letters,
  digits and underscores. The part `drives` may be left out.
- **Text** (`.txt`; any other ending is read as text too): a line that starts with `#` opens a
  section, and each line under it holds one entry, except in the units file, whose one line lists its
  tokens separated by spaces.
- **One name means one file.** `wide.txt` beside `wide.json` leaves nobody knowing which is meant, so
  both are refused wherever either is read ("Two bounds files stand under one name, …: remove or
  rename one of them, so that the name means one file."). So are `units.txt` and `units.json` side by
  side.
- **PRISM writes over none of these files that a person wrote.** Each one PRISM writes ends with
  `written_by_prism`, a digest of the rest of the file, which every reader passes over and a save
  reads: a file without it, or that no longer fits it, was typed or changed by hand, and stays as it
  is ([What a save leaves alone](#what-a-save-leaves-alone)). The order of the entries counts as part
  of the file. Leave the line out of a file you type.

The text examples below are the typed 3D hair-bundle model's master files
(`Resources/Models/hairbundlegatingspring3d/`). The JSON ones are what PRISM wrote when a copy of that
model was saved with the ranges of `master.txt`.

**Bounds files**, `Resources/Models/<model>/bounds/<name>.json` or `<name>.txt`, say which parameters
are inferred, in what order, and over what box. As JSON:

```json
{
  "parameters": {
    "k": [0.01, 5.0],
    "n": [10.0, 300.0],
    "beta": [0.5, 100.0],
    "f_max": [0.05, 30.0],
    "s": [0.0, 3.0],
    "lam": [0.1, 50.0],
    "temp": [0.05, 10.0],
    "tau": [0.0001, 2.0],
    "tau_c": [0.005, 5.0],
    "delta_E": [0.0, 30.0]
  },
  "scales": {
    "x_scale": [10.0, 100.0],
    "t_scale": [1.0, 40.0],
    "f_scale": [1.0, 1000.0]
  },
  "drives": {
    "amp": [0.0, 6.0],
    "freq": [0.00226, 0.226],
    "phase": [0.0, 6.28319],
    "offset": [-50.0, 50.0]
  },
  "written_by_prism": "002ca7d190e793020ad16591d5e107ac7a85db387b3b2a020bdb67c696d474e8"
}
```

And the same ranges as text, `master.txt`:

```text
# Non-dimensional Parameters
k in (0.01, 5)
n in (10, 300)
beta in (0.5, 100)
f_max in (0.05, 30)
s in (0, 3)
lam in (0.1, 50)
temp in (0.05, 10)
tau in (0.0001, 2)
tau_c in (0.005, 5)
delta_E in (0, 30)

# Dimensional Parameters
x_scale in (10, 100)
t_scale in (1, 40)
f_scale in (1, 1000)

# Forcing Parameters
amp in (0, 6)
freq in (0.00226, 0.226)
phase in (0, 6.28319)
offset in (-50, 50)
```

- The parts `parameters`, `scales` and `drives` of the JSON are the text's sections
  `# Non-dimensional Parameters`, `# Dimensional Parameters` and `# Forcing Parameters`. An entry is a
  name with its lower and its upper limit: `"name": [lo, hi]`, or a line `name in (lo, hi)`.
- The first two parts are the inferred parameters, each read by its name: the kernel is handed
  the non-dimensional ones in the model's own order, whatever the file's. The
  order of both is recorded with a posterior, which loads only under a bounds file in the same
  order. Every command of the inference chain prints the order it read on its `[cfg]` lines
  ([Conventions](command-line.md#conventions)).
- The third part declares a drive. It is not inferred, and a training on sets of recordings draws
  no drive from it: its drives are its experiment's ([The experiment file](#the-experiment-file)). A
  cell's third part gives each of these a value, which no simulation reads: a recording's drive is its
  experiment's, or its design's.
- **What cannot be read is refused, never passed over.** In a text file that is a line of any other
  shape in one of the three sections, or one whose brackets hold other than two numbers, named by its
  number and its words (`core.Helpers.file_manager.parse_bounds_file`); in a JSON file, everything the
  list above gives (`core.Helpers.input_files.read_json_bounds`). The command line ends the refusal
  `(--bounds)`. The Prior step says it under its list of bounds files, except for a text line whose
  brackets hold other than two numbers, which it says in the words the limits typed by hand get ("The
  bounds file cannot be used. The limits of k must both be numbers."). Its **Edit the limits by hand**
  shows a name whose limits cannot be read as a blank row, so that it can be mended there, and nothing
  is built until both its limits are typed.
- **In a text file, a `#` line is always read as a header**, by the words it contains, and ends the
  section above it. So a comment inside a section would hide the names under it, a scale or a drive
  among them: a file with a line `name in (lo, hi)` under a `#` line that names no section, or under none
  at all, is refused, naming both lines and what to do. A comment may stand above a header or at the
  file's end. A misspelt header that still holds another section's words files the lines under it there,
  so compare the order the `[cfg]` lines print with the file. A JSON file has neither trap: a misspelt
  part is refused, and JSON has no comments.
- No units are written here. The model's units file declares them once for all its files; in a text
  file, a unit written after a name, as in `x_scale (nm) in (10, 100)`, is read and ignored.
- `master_tier1.txt` is `master.txt` with `T in (280, 310)`, a temperature in kelvin, in place of
  `f_scale`: the force scale is then derived from the temperature instead of inferred
  ([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)). A bounds
  file typed by hand for such a model may give either: `T` is the temperature the force scale is worked
  out from, with the parameters and `x_scale`, and `f_scale` is that force itself, one unit of the
  model's force in pN, inferred with no word on the temperature. It gives one of the two: beside
  `f_scale`, no run reads `T`; and with neither, as in `master_spont.txt`, no recording can be driven.

**Cell files**, `Resources/Models/<model>/cells/<name>.json` or `<name>.txt`, hold one preparation's
values: its initial conditions and one value per parameter. As JSON:

```json
{
  "initial": {
    "x_init": 0.0,
    "xa_init": 0.0,
    "c_init": 0.0
  },
  "parameters": {
    "k": 0.8,
    "n": 50.0,
    "beta": 14.1,
    "f_max": 1.32,
    "s": 0.95,
    "lam": 3.57,
    "temp": 1.5,
    "tau": 0.027,
    "tau_c": 0.268,
    "delta_E": 10.0
  },
  "scales": {
    "x_scale": 62.14,
    "t_scale": 3.73,
    "f_scale": 500.5
  },
  "drives": {
    "amp": 0.0,
    "freq": 0.0,
    "phase": 0.0,
    "offset": 0.0
  },
  "written_by_prism": "25ea4e3c8fc1ee6649a338d023b377aad06fea8be01349e11a3b15693b08b98b"
}
```

And another cell of the same model as text, `master_weak.txt`:

```text
# Non-dimensional Initial Conditions
x_init = -0.11
xa_init = -1.32
c_init = 0.5

# Non-dimensional Parameters
k = 0.8
n = 50
beta = 14.1
f_max = 1.32
s = 0.95
lam = 3.57
temp = 1.5
tau = 0.027
tau_c = 0.268
delta_E = 10

# Dimensional Parameters
x_scale = 62.14
t_scale = 3.73
f_scale = 10

# Forcing Parameters
amp = 0.2
freq = 0.03164
phase = 0
offset = 0
```

- The parts of a cell are those of a bounds file, with `initial` before them, the text's
  `# Non-dimensional Initial Conditions`: each variable's start, under the variable's name and
  `_init`. An entry gives one number, `"name": value` or `name = value`.
- A cell gives a value for every parameter the bounds file declares, and a missing one is refused,
  by name (`core.cli.load_and_validate_gt`, through `core.sim_config.SimConfig.inject_ground_truth`).
  The inferred values must also lie inside the box; the drive values need not.
- Values the bounds file does not declare are ignored, and named in a warning from
  `sets infer --cell` (`[sets] the bounds file does not declare …`). That is what lets one
  cell serve several bounds files. `master_spont.txt` carries `f_scale` and a Forcing section, and the
  bounds file of the same name, which declares neither, simply ignores them.
- A cell meant for the tier-1 box gives `T` instead of `f_scale`, as `master_spont_tier1.txt` does.
- The cell a save writes holds the usual values the page shows, each start that is drawn at random at
  its range's lower end, and 0 for each drive the bounds file gives limits for. In the one above
  `f_scale` is the middle of its range, since the model's file gives no usual value for it.

**Units files**, `Resources/Models/<model>/units.json` or `units.txt`, list the units of the model's
files. As JSON:

```json
{
  "units": ["nm", "ms", "pN", "kHz"],
  "written_by_prism": "ee10b8e293dc350a3870a4c03d2b0ad859deee8ec8f88eceb3836eaa8dfa469e"
}
```

And the typed 3D model's, `units.txt`, which holds a `# Units` header and the unit tokens:

```text
# Units
nm ms pN kHz
```

- The tokens declare what the numbers in the model's bounds and cell files, and in your recordings,
  are written in. Nothing is converted. For the typed 3D model, `x_scale = 62.14` is 62.14 nm per model unit
  of length, `t_scale = 3.73` is 3.73 ms per model unit of time, and a cell's `freq = 0.03164` is
  0.03164 cycles per millisecond, 31.64 Hz.
- Tokens are matched to quantities by their dimension, not their order. A time token is required.
- A drive frequency is read as the reciprocal of the time unit, whatever frequency token the file
  declares. A frequency token, if the file declares one, must be the reciprocal of the time token
  (kHz with ms, Hz with s); it is only a label and may be left out. The window's step 2, Prior, says
  so under "Before you start" (marked Attention) when the configuration in use declares tokens that
  disagree (`core.sim_config.SimConfig.check_unit_consistency`); the command-line tool does not check.
- A force token is needed wherever a force in newtons is converted: a tier-1 box, and a drive at a
  model's entry point, or a constant, whose dimension
  holds a mass, as a force's and an energy's do
  ([The model file's version 5](#the-model-files-version-5)).
- The window's step 1, Model and options, can take the tokens typed in place of the file ("Typed
  here"), or a units file from any folder ("Choose a units file…"), which it reads at once and
  refuses in words if it holds no units ([The inference settings](window.md#the-inference-settings)).

**Model files**, `Resources/Models/<name>/<NAME>.json`, define user models, one JSON file per model,
in the model's folder and named after it in capitals. A save from the page a model is typed on writes
one, together with a bounds file, a cell, a units file and a first experiment
([Defining a model of your own](#defining-a-model-of-your-own)); a model file may also be written by
hand. A file of version 5, the version PRISM writes, holds `schema_version`, the
model's `name`, its `variables` (each exactly a `name`, a `drift`, a noise strength `D` and an
initial condition `init`, a number or a range the start is drawn from at random), its
`params` (each a `value`, a box from `lo` to `hi`, and the `box`'s
coordinate, `linear` or `log`) and its scales (`rescale`, each a `value`, a range from `lo` to `hi`
and a `unit`), and it may declare three parts
more: named `intermediates`, `entry_points` through which a drive enters the drifts, and
`constants`. PRISM reads versions 1 to 5 and refuses any other
([The model file's version 5](#the-model-files-version-5)).

**Experiment files**, `Resources/Models/<model>/experiments/<name>.json`, one experiment per file
(`core.config.experiments_folder`), say what is recorded of a model of your own and under which
drives. One is typed on a page of the window
([Typing an experiment](#typing-an-experiment)), and an imported model brings its own. The
command line's [sets](command-line.md#sets) family reads one, and so does the window: step 1 lists them
and says the family of the one chosen, the Training step trains on it, and the Checks and Inference
steps read the posterior at sets of recordings made from it
([The experiment file](#the-experiment-file)). A bench experiment, written
from step 5's table of recordings, stands in the folder `experiments/bench/` inside it
([The bench experiment](#the-bench-experiment)).

**A file's model is its folder.** A cell or bounds file belongs to the model whose folder holds its
`cells/` or `bounds/`: `Models/hairbundlegatingspring3d/cells/` holds the typed 3D model's cells, and an
experiment that
stands in a model's `experiments/` must name that model. The inference chain takes the
model from the folder above the bounds file's `bounds/`, and `--model` overrides it
([Configuration flags](command-line.md#configuration-flags)). A record names each input by its path
under `Resources/`, and one made before each model's inputs moved into the model's own folder names
it where it stood then, in a folder of its kind (`Bounds/<model>/`, `Cells/<model>/`,
`Units/<model>/units.txt`, `Models/<NAME>.json`); PRISM reads such a path as the file's place now
(`core.config.resolve_recorded`), so an older record's hashes are still checked against its files.

## Run plans

A run plan is a text file of the science settings of the window's six steps, so that a
training can be set up again, or set up the same way for another cell, in one press. It is an input
like a bounds or cell file: it lives at `Resources/Models/<model>/plans/<name>.txt`, in the model's
own folder (`core.config.plans_folder`), and it may be edited by hand. A model's folder of plans is made
when its first plan is saved. A plan saved from the window is
named with the letters a to z in either case, digits, `_` and `-`, at most 40 characters; a file
named by hand is listed and read whatever its name. Only the window reads plans
(`core.plans` is the reader, with the standard library alone); the command-line tool reads none, and
no stage does. A plan only fills the forms: it never starts a run, applies a step or changes which
record is picked.

A plan reads like a cell file, `#` heading lines and `name = value` lines. What stands under the first
heading is free text and is shown as the plan's description; what follows white space and `#` on a
setting line is a remark and is never read:

```
# About this plan
The temperature box, five trainings averaged.

# Model and options
experiment = development       # Experiment for training
sets = generic=spectrum,peak   # Statistic sets

# Prior
bounds = master_tier1.txt      # Bounds file

# Training
trainings = 5                  # Trainings to average
wall_s = 21600                 # Time for each training
```

- **The headings** are About this plan, Model and options, Prior, Training, Checks, Inference
  and Narrowing round, and each setting stands under its own: a name under another heading is a
  problem. Each name is a setting's key in the refusal registry (`core.refusals.FIELDS`), the same key
  that names the setting in a refusal. The window fills each heading into its own step: Checks into
  the step check's observations at each step and the input use's held-out rows (`observations`,
  `rows`), Inference into its posterior draws, Narrowing round into the round's form. **Save as a plan…** writes the settings of every step, with no description, so saving
  over a plan that holds one drops it, after asking.
- **Values.** A setting the file does not hold means the built-in value. A switch, such as `learned`
  (whether the learned part is read), takes `on` or `off`; `experiment` is the name of an experiment
  file at the top of the model's folder of experiments, without `.json`; `sets` is written as the
  command line's `--set` is, one after another with a space between (`generic` for the generic
  numbers whole, `generic=spectrum,peak` for some of their groups, `generic features` for both sets,
  `none` for the learned part alone); `bounds` is the name of a file in the model's own folder of
  bounds files (a sub-folder is written with a forward slash); `units` is the units' words; a whole-number setting is
  digits alone (10000, never 10000.0 or 1e4), and a number takes a point as its decimal mark,
  whatever Windows' number format is (0.0005, or 5e-4). A value
  that breaks the setting's own rule is refused with that rule's sentence.
- **Strict.** The cell file's reader skips what it does not know, and the bounds file's skips the lines
  under a header it does not know; the plan's reader does
  not, because a plan decides days of work on the card. Every line is understood or named as a
  problem with its line number, all of them at once, with the nearest known name when one is close, and
  a plan with any problem is refused whole. A setting no plan can hold is refused with the reason: it
  belongs to this computer (the device), to one run (the name, the note, the seed, the observation's
  name), is a consent, is a pick of a record or a recording and not a setting, is the folder the plan
  stands in (the model), is measured on the card for each training on sets
  of recordings (the frames of a call), is a size of the pass rule's checks, which decide a design
  only at their full sizes, or is no setting of the inference steps. A plan that holds `sets = none` with
  `learned = off` reads nothing and is refused.
- **Checked beyond the file.** The window also checks what the reader cannot: that the bounds file is
  in the folder of bounds files the model is configured from, with the same capitals, that the experiment is at the top of the
  model's folder of experiments, that the statistic sets name what a set holds and can be read for
  that experiment (the numbers between variables need one of several), and that the units resolve.

In the window, step 1's **Plan** row lists the model's plans, opens on "No plan" at every launch
(the plan last used with the model, and when, is remembered only as a hint beside the list), shows a plan's description and what it
holds, and **Fill the forms from this plan** fills every step's form, asking first what it would replace;
**Save as a plan…** writes every setting of every step that differs from its usual value, the
bounds file chosen in the list (never limits typed by hand), each with a remark naming its label.
Under each setting a small word says where its value came from (usual, changed from the usual, kept
from last time, "from plan NAME", or changed from the plan), and each step's "Before you start" says the plan in use and each
setting that has since departed from it. A run's history records the plan, with the file's hash. A plan
that names no experiment is checked, and fills step 1, with the experiment the step opens on for the
model: `development`, or the first of the list where none has that name.

## Which bounds file a cell is checked against

A cell is checked against the bounds file it is given, and against no other: no run looks one up from
a cell alone. Every command takes `--bounds`
([Configuration flags](command-line.md#configuration-flags)), and in the window step 2, Prior,
chooses it with its Bounds file list ([The Parameter inference steps](window.md#the-parameter-inference-steps)). A
cell given to `sets infer --cell` or to step 5, Inference, is checked against that bounds file
by `SimConfig.inject_ground_truth` (`core.sim_config`): a cell that lacks a parameter the bounds file
infers, or puts one outside its box, is refused (field `cell`); values the bounds file does not
declare are ignored and reported, so one cell serves several bounds files, and several cells can
share one box. Step 5 reads the cell it is handed against the same rule and says what it finds before
its run starts.

The tier-1 cell `master_spont_tier1.txt` goes with
`--bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt`, whose dimensional section infers `T`
in `f_scale`'s place. Given `master.txt` instead, it is refused: `master.txt` infers `f_scale`, and a
tier-1 cell has none ("Cell file is missing rescale parameters the bounds file requires: f_scale.").

## Recording files and drive frequencies

A training on sets of recordings reads the recordings its experiment describes, and an inference reads
the bench recordings given to it as a table ([The bench experiment](#the-bench-experiment)). The earlier
design read one observation in one of three modes (spontaneous, forced and chi, whose probes were
single-tone driven recordings locked in at their drive frequencies); its modes, its chi settings and
the checks of them went with it ([Commands that are gone](command-line.md#commands-that-are-gone)).
What a bench recording must be:

- **File types.** A recording is a `.npy` file holding one 1-D array, or a `.csv` file of
  comma-separated numbers whose last column is the trace. Earlier columns, such as a time column, are
  ignored, and a header row of column names is read past only when it begins with `#`: one that does
  not is refused, and the refusal says so. A `.csv` with no line of numbers in it is refused as empty
  (an inference reads each file with
  `core.SBI.set_inference.checked`; the window's table of recordings counts each file's frames, and a
  `.csv`'s columns, by the same reading, with `core.SBI.set_inference.recording_read`, and says under
  the file which of several columns are read as which variable).
- **Several variables, a column each.** A posterior trained on an experiment of several channels
  ([The experiment file](#the-experiment-file)) reads a recording of several variables as a file of
  a column a variable, in the experiment's order whatever order they were named in: a `.npy` of two
  dimensions, frames by variables, or a `.csv` whose last columns are the variables, as many as they
  (a time column before them ignored). Every recording of an inference records the same variables:
  every channel of the experiment unless some are named (`sets infer --variables x`, say), each a
  variable the posterior was trained on, and the set of them one its training drew, so one that
  leaves out a variable the family keeps in every design is refused, naming it (`variables` and
  `variables_drawn`). A variable not recorded is hidden as the training hid it. A file of another
  count of columns than the variables, a 1-D `.npy` given for two say, is refused under the
  recording's columns, naming the recording, its count of columns and the variables
  (`recording_columns`). A recording of one variable is read as it always was. The observation's
  record holds the experiment's `channels`, as records, and the `variables` its recordings record,
  and for each `.csv` the number of `columns` it held, of which the last were read; one written
  before an observation held several variables, its one channel under `channel`, is read as
  recording that channel, and one written before the columns were recorded reads the same without
  them.
- **Choosing the variables in the window.** With a posterior of several variables in use, step 5,
  Inference, has a row "Variables recorded" under "Run on", each ticked until you untick it, and one
  choice stands for every file of the table. Under it stands what a file must hold: "Each file holds a
  column for each, in this order: x, p. In a .csv they are the last columns." A set of variables the
  training never drew is refused there, before the press, and so is, for a narrowed posterior, any but
  the variables its round's observation records.
- **Read the line under a `.csv`'s row before the press.** A `.csv` is read by its last columns,
  whatever its other columns are, since a time column may stand first. So a file of the wrong
  columns is read without a refusal as long as it has enough of them, and only a person can see
  that. Once nothing in the table is blank, and the file has been read without a refusal for as many
  variables as are ticked, the window says under the file's row which columns it takes for what:
  "Holds 3 columns: the last 2 are read as x and p, in that order." Two files it saves you from:
  - times and `x`, with both variables ticked: "Holds 2 columns: they are read as x and p, in that
    order." The times would be read as `x`, and `x` as `p`.
  - `x` and `p`, with `p` unticked: "Holds 2 columns: the last is read as x. The file may hold p
    there: to read x alone, give one whose last column is x." The open probability would be read as
    the position.

  The second is marked Attention, as it is of any `.csv` that holds a column for each of the
  posterior's variables while fewer are ticked; a file of times and `x` is warned of alike, since
  nothing in a file says which two columns it holds. It stops nothing. A `.csv` of a single column
  has no such line, and neither has a `.npy`, whose columns must be the variables and no others. The
  run's own text says it again of each `.csv`, from the window and from the command line ("the last
  of its 3 columns read as x"), and so it is said of a file rewritten since the line was read.
- **A narrowing round keeps the variables its observation records.** Around an observation of `x` alone,
  every recording the round trains on holds `x` and hides `p`; around one of both, every one holds both.
  The posterior it makes reads recordings of those variables and no others: "The posterior 'x_round' was
  narrowed around an observation that records x alone, and the recordings given record x and p: a
  narrowed posterior reads recordings of the variables its round was trained on alone." (with your
  posterior's name). Another round, around an observation of the other variables, is drawn from the
  posterior that was not narrowed.
- **Frame interval.** Nothing reads a rate from the file: each recording is read at the frame interval
  given beside it, which must be the one the posterior's experiment was trained at (the training read
  its recordings at that interval alone), and a row at another is refused
  ([The bench experiment](#the-bench-experiment)). Know your camera's real frame interval: a
  recording read at an interval that is not its own misreads every frequency and every time in it.
- **Displacement unit.** The trace is read in the length unit the units file declares, nanometres
  for the typed 3D model: a simulated trace is the model's observable times `x_scale`, in that unit, and a
  recording is compared with it as it stands.
- **Drive frequencies are given in hertz**, and amplitudes in the entry point's unit (newtons for the
  typed 3D model's force); PRISM converts them into the cell's own units
  ([The parts and their units](#the-parts-and-their-units)).
- **Give the frequency you actually drove at**, not the one you aimed for: nothing in PRISM detects a
  wrong one, and every number still looks plausible.
- **Every driven recording starts at a known point of its drive's cycle.** A tone's phase is counted
  at the recording's first frame, 0 rad unless given otherwise, so a recording that starts elsewhere
  in the cycle reads as driven at another phase, and nothing warns of it. Starting the camera on the
  drive's own trigger is the simplest way to meet it.

## Defining a model of your own

A stochastic model is typed into PRISM, or its folder is imported; neither needs code. Open the part
Your own models (Ctrl+4). It lists the models you typed or imported, each with what it holds and what
was made with it ("3 variables, 10 parameters, one drive. Used by 3 trainings and one prior."), and
with four buttons: **Open**, which shows it on the page a model is typed on; **Experiments**, which
opens the page its experiments are typed on ([Typing an experiment](#typing-an-experiment)); **Open the
folder**; and **Delete** ([The model's folder, and deleting a
model](#the-models-folder-and-deleting-a-model)). A model file that did not load is listed with the
reason and with **Open the folder** alone, so that it can be mended or taken away there; so is a folder
with no model file in it, or one Windows would not let PRISM look in, with what Windows said. At the top,
**Type a model** opens a blank page and **Import a model…** asks for a folder ([Importing a
model](#importing-a-model)).

The part opens on its list at each launch and, within a launch, on the page you left it on. **Back to
your models** asks nothing, and the page keeps what is typed. Where something was typed there and not
saved, **Type a model** and **Open** ask before they show another model: **Go on with it** leads back to
the page as it was, and "Leave it and type a new one", or "Leave it and open NAME", lets it go. Closing
PRISM asks too, of a model and of an experiment in one question: **Go on with it**, or **Close without
saving**.

### The page a model is typed on

The equations are typed at the left, and what PRISM finds in them stands at the right: the parameters,
the scales and the constants, each asking for its numbers. PRISM reads the page a moment after the
last key, and typing never waits for it. While an equation cannot be read, only that is said, and the
tables stay as they were.

1. **Name.** A letter first, then letters, digits and `_`, at most 24 characters. It is
   stored in capitals, may not be a name Windows keeps for a device, such as NUL, nor UNITS, whose
   model file would be the units file, and may not be the name of a model that is there.
2. **Units.** A length, a time and a force: nm, ms and pN at first, each chosen from a list or typed,
   and the force may be "none". The scales are in these, and a temperature is in K; a drive has a unit
   of its own. A change leaves the numbers as you typed them, and converts none: 62.14 under nm is
   62.14 under um. Only a scale still at PRISM's own proposal is proposed again in the new unit.
3. **Name of the ranges**, under Units, `default` at first. The ranges are saved as a bounds file of this
   name and the usual values as a cell of the same name, so that a model can have several; the Prior
   step lists them under it. When it has, **Ranges shown** lists its bounds files and shows another's
   limits in place of these; where you typed a limit it asks first.
4. **Equations**, one row a variable (**Add a variable**). The first variable is the observable: the
   quantity a recording measures, unless the experiment says otherwise.
   - **Rate** is the right-hand side of its equation dx/dt. The equations are non-dimensional, and
     nothing converts them. A second-order equation is written as two first-order ones. An expression
     may use names, numbers, `+ - * / ^ ( )`, the functions
     `sin cos tan asin acos atan sinh cosh tanh exp log sqrt abs sign` and `pi`.
   - **Noise** is its strength D, whose noise amplitude is √(2D): numbers and parameters give additive
     noise, a state variable makes it state-dependent, and 0 is none.
   - **Starts at** is "a number", "a whole number from" one end "to" another, or "any number from" one
     end "to" another; the last two are drawn at random for each simulation.
5. **Named expressions** (**Add an expression**) are shorthands the equations use, each read from the
   variables, the parameters and the expressions above it.
6. **Drives** (**Add a drive**) are what acts on the model from outside, such as a force.
   A drive has the name the equations call it by, the unit it is given in, and what it is divided by to
   enter an equation, which has no units:
   - "the model's own scale", x_scale / t_scale; the drive is then a length per time, and the page says
     in which unit;
   - "a scale of its own", which you name (`f_scale` at first) and which then stands under Scales, in
     the drive's unit;
   - "an expression", such as `n*k_B*T/x_scale`, which works the scale out. The page asks of each new
     name in it whether it is "a scale with a range", as a temperature `T` is, or "a constant", and in
     which unit. Boltzmann's constant, `k_B`, is known and is never typed.
7. **Parameters found.** Each name in the equations that is nothing else here is a parameter, with its
   usual value, the range a training searches, and how the training reads it: "plain", or "on a log
   scale", which needs a lower limit above 0. A parameter whose name leaves the equations and comes
   back has the numbers it had. One you want held fixed is no parameter: write its number in the
   equation.
8. **Scales.** `x_scale` is one unit of length and `t_scale` one unit of time, in the model's units,
   and each drive's own scale, or what its expression reads, follows. How high the upper limit of
   `t_scale` may go depends on how often you record: it must be below 3,000 times the time between two
   frames, 3 s at a frame every millisecond and 30 s at one every 10 ms. The frame interval is the
   longest among the model's experiments, or 1 ms for a model that has none yet. The page says when the
   limit is past that, and no run starts there.

**What PRISM proposes.** A number nobody gave is proposed: a parameter's value 1, with a range as wide
as the value on either side of it and 1 at the least; `x_scale` 10 nm, `t_scale` 10 ms, a temperature
300 K and any other scale 1 of its unit, each with a range from half to twice the value. A proposed range
follows the value until you type a limit. What you typed is remembered as yours, whatever number it is,
and no proposal ever takes its place. A range that is still PRISM's is named before you save ("mu and d0
still have the ranges PRISM proposed. A training searches the whole of a range: make each the one you
mean."), and so is a usual value the model's file does not give, for which the page shows the middle
of the range.

**Before you save** lists, under the page, what stops the save, what is worth knowing, and which files
a save would write, by name. What stops it also stands under its own row. Once the equations and the
numbers are sound, PRISM runs a trial of 100 steps on the processor, undriven, at the usual values and the
longest step a run takes, and a model that does not stay finite is not saved. That step is one frame of
the model's experiments (the longest frame interval among them, 1 ms with none) over the upper limit of
`t_scale`. A higher upper limit makes that step finer: try it before you look for a fault in the
equations. The typed 3D model with `t_scale` to 7.46 ms, PRISM's proposal about 3.73, is refused so, and
runs with the limit at 40.

**Save model** writes, in the model's folder `Resources/Models/<name>/`:

- `<NAME>.json`, the model file, at [version 5](#the-model-files-version-5);
- `bounds/<ranges>.json`, the ranges, its parameters in the model's own order, with the limits of a
  drive kept as they were when the ranges were opened with some: the page has no field for those;
- `cells/<ranges>.json`, the usual values;
- `units.json`;
- `experiments/default.json`, for a model that has no experiment: spontaneous recordings of the first
  variable, with no measurement noise
  ([The writer and the default experiment](#the-writer-and-the-default-experiment)). A
  training needs one, so step 1 can use the model at once; type what you record yourself next, under
  **Experiments** ([Typing an experiment](#typing-an-experiment)). A model with no parameter is saved
  too, and step 1 does not list it: there is nothing in it to infer.

A file that already holds the same values is not written again, whether JSON or text. A folder of the
model's name that holds no model file, as one left behind does, becomes the new model's with what is in
it, which the page names before the save. After a save the
page goes on with the saved model. **Save model** is refused while a run is live. To train the model,
choose it and its experiment in step 1 and press **Apply model and options**, then choose the bounds file
in step 2, and the cell is checked against it
([Which bounds file a cell is checked against](#which-bounds-file-a-cell-is-checked-against)).

### What a save leaves alone

A save never changes a number that a person or a run relies on. Where it would, it is refused, and the
sentence says what to do instead.

- **A bounds file or a cell that a person wrote is never written over**, nor one that was changed by
  hand since PRISM wrote it, and a text file always stands in the way of the JSON file of its name.
  Give the changed ranges another name under **Name of the ranges**. The typed 3D model shows it: with
  the ranges `master_spont` shown and one usual value changed, the save is refused with "The cell
  master_spont.txt holds other usual values than this page, and PRISM does not write over a text file.
  Give the ranges another name." While nothing is typed there is nothing to save, and no
  refusal: "Nothing has changed, so a save writes no file." New ranges need
  a name no bounds file and no cell has, in either format and in any capitals.
- **The model's units stay while other files hold numbers in them**: the other bounds files, the other
  cells, an experiment whose noise or offset is in a scale's unit, and a run plan that names units. The
  unit boxes are then closed,
  and the page counts the files ("6 files hold numbers in these units, so they stay. Save the model
  under another name to give it others."). They stay too where the ranges give limits to a drive,
  which carry no unit.
- **A drive's unit stays while an experiment gives its amplitudes in it**, and so does the unit of a
  drive's scale while another file gives a number in it. The page says which files, and what to do:
  "Give it in N again, or save the model under another name."
- **A model that a record was made with stays as it is.** It opens closed, and says so ("Used by the
  training 'night run' and 2 other records, so it stays as it is."): a prior, a posterior or a kept
  training in Records whose model it is counts, one made in units chosen in step 1 for its run too. One an
  earlier PRISM made does not, nor one made with other equations than the model has now, or in units its own
  units file gave and gives no longer: that one cannot be used with it whatever is saved
  ([What a record keeps](getting-started.md#what-a-record-keeps)). Two buttons
  lead on. **Save a copy…** opens every field under another name. **Add ranges…** opens the ranges
  alone, under a new name of their own, and its save writes that one bounds file: no cell, and nothing
  else changes.
- **A model file, or the bounds file of the ranges shown, that changed on disk or went since the page
  opened it** is not saved over: open the model again. One that another program holds is told as that. Where
  the model's file is gone, and its folder with it, what is typed is saved under another name, as a new
  model: its experiments, cells and plans do not come with it, and the page says so.
- **A model file that holds something the page has no field for** opens closed, with neither button,
  since a save would drop it. It is only shown: change it in the file, or leave the model as it is.

**A copy.** To save an opened model under another name, change **Name**: the save makes a copy, and no
byte of the original changes. The copy takes the ranges shown, the units, and each experiment at the top
of the original's `experiments/` that it can record and whose numbers mean there what they did; one it
cannot take is named, with why. It takes the cell of the ranges' name as it is, byte for byte, where a
person wrote that cell and it fits the copy's variables, ranges and units, and the page names each usual
value that cell has otherwise; otherwise its cell is
made from the usual values; where a person's cell does not fit, the page says why. Everything else stays with the original: the other
bounds files, the other cells, the plans and the bench experiments, which the page counts. The rule
above holds for the copy too: once a usual value of it changes, a cell it took from a person stays,
and the ranges need another name.

**Whole or not at all.** The model file is written last, and a save that fails part-way puts every file
back as it was, and names the file it could not write, which another program may hold open. What a save would leave out of a file, such as the numbers of a scale that nothing uses
any more, is named before it, and so is each other bounds file and experiment that no longer fits the
changed equations; both stay as they are, and a run with one is refused until it is changed or deleted in
the model's folder.

### Importing a model

**Import a model…** asks for a model's folder: the one its model file, `NAME.json`, stands in, beside
its units file and its folder `bounds`. The folder may have any name, since the model file says which
model it is. PRISM copies in, byte for byte, the model file, the units file, the bounds files and cells
in either format, the plans, the experiments and the bench experiments, and keeps the folder it copied
from as it was. An older model file comes in as it is written.

- **What does not come in is named, each with why**: a file that cannot be read or does not fit the
  model, a file or a folder PRISM keeps no place for, a link to a folder elsewhere. The page says what
  came in ("NAME came in with its model file, its units file, 3 bounds files and one plan.") and lists
  the rest under it.
- **Nothing comes in at all** from a folder with no model file or with two, with no units file or one
  that cannot be read, or with no bounds file the model can be used with; nor when a model of that
  name is there already, or a folder of that name that holds a file. The page says which, and which
  folder to pick where another one is meant.
- **The name is the model file's.** To bring a model in under another, change the name in that file and in
  each of its experiments, and the file's own name with it. That makes a separate model: a prior or a
  posterior made with the first is held to the first's name, and is not one of the second's.
- **A folder kept from before is imported the same way**: the copy of a model you made
  ([Keeping a copy of your models](getting-started.md#keeping-a-copy-of-your-models)), or the model's
  folder of an earlier PRISM. A folder put among PRISM's models by hand is read as PRISM starts; put there
  while PRISM is open, it is listed the next time a part or a step is opened.
- An import that fails part-way leaves nothing behind. It is refused while a run is live.

### The model's folder, and deleting a model

**Open the folder** shows the model's folder in Windows' file window. That is where a bounds file or a
cell is typed by hand, in either format ([Input files](#input-files)), or an experiment, as JSON
([The experiment file](#the-experiment-file)), and where one that is no longer wanted is taken away.

**Delete** asks first, counting what goes and what stays: "Its whole folder goes to the Recycle Bin, with
its model file, its units file, 3 bounds files, 4 cell files and 9 experiments. Records holds 3
trainings and one prior of it, which stay but need a model of this name to be used." The whole folder
goes, whatever else you put in it, and can be put back from the Recycle Bin. When Windows will not move
it, because a program has one of its files open or the drive has no Recycle Bin, nothing is deleted and
the page says so; when only part of it went, the page says to look in the Recycle Bin, and the model
stays on the list; and when all of it is gone though Windows did not say that it moved it, the model
leaves the list and the page says that the folder may not be in the Recycle Bin. A folder that is a link to one elsewhere is not deleted. A delete is refused while a
run is live.

### How a model is simulated

Every simulation starts a model from the starts its definition declares, each a number or a range the
start is drawn from at random. Each recording that PRISM simulates, for a training, for a check, for the
identifiability report or from a cell in step 5, draws a start of its own, from the run's seed; the
prior's sweep draws once for all its rounds, and its walk anew
([The model file's version 5](#the-model-files-version-5)). A cell file's initial conditions reach none of
them: only its parameters do. So an edit to them changes no simulation.

A model of your own is simulated with the corrected step unless the noise strength D of a variable
names that variable itself, directly or through the named intermediates it reads (D of `x` written
with `x` in it, or with an intermediate that depends on `x`); such a model keeps the plain
Euler–Maruyama step, and nothing in the window says so
([Nondimensionalisation](science.md#nondimensionalisation) gives the reason).

The rules a model's texts and files keep (`core.Models.user_model.parse_user_model`,
`core.Helpers.model_store.save_user_model`):

- **Numbers are removed before parameter names are looked for.** `1e-3` is a number, not a
  parameter named `e`, and so is `0x1F`. A digit joined to a name belongs to the name: `k2` is a
  parameter.
- **`E` is an ordinary parameter**, not Euler's number, because physics uses the name for a modulus,
  a field or an energy. The only constant is `pi`; write `exp(1)` for Euler's number. The function
  names, `pi`, `t`, `force` and `I` are reserved, and so are `Symbol`, `Integer`, `Float`, `Rational`
  and `Function`, the parser's own names: none can name a parameter. On the page nothing can be named
  with a word Python keeps for itself, such as `lambda` or `in`, nor `x_scale` or `t_scale`.
- **The parameter order is part of the model.** Parameters are ordered by first appearance: the
  first variable's equation, then its noise, then the next variable's, and then the named
  expressions', in their order. A save writes the
  bounds file's parameters in that order. A typed model's prior, its training and its
  checks read a bounds file's parameters by name, whatever their order, and hand the kernel each in
  the model's order (`UserPrior.columns`, `core.SBI.set_training.to_typed`); the prior is recorded
  in the file's own order.
- **A model is known by its model file alone**: `<NAME>.json`, in the folder of its name. So a save
  writes that file last.
- **Not every part accepts every model.** Which parts take yours is what
  [Supported models](window.md#supported-models) sets out.

### The model file's version 5

A model file holds the model itself: its texts, its usual values and one set of ranges. The page writes
version 5, and a model file may also be written by hand, with its bounds, cell and units files beside it
in its folder, and then imported, or typed in place and read when PRISM next starts. In a file of this
version a name given twice in one part is refused, as in the other JSON files. This is the file of the typed
3D hair-bundle model ([below](#the-typed-3d-hair-bundle-model)) as a save from the page writes it with the
ranges of `master_tier1.txt` shown, printed here with each short part on one line. The file earlier
versions of PRISM shipped is of version 4, and differs in `schema_version` and `rescale` alone:

```json
{
  "schema_version": 5,
  "name": "HAIRBUNDLEGATINGSPRING3D",
  "variables": [
    {"name": "x",  "drift": "-(x_gs + k*x) + F",            "D": "1/(n*beta)",                "init": {"draw": "whole", "lo": 0, "hi": 9}},
    {"name": "xa", "drift": "(x_gs - f_max*(1 - s*c))/lam", "D": "temp/(n*beta*lam)",         "init": {"draw": "whole", "lo": 0, "hi": 9}},
    {"name": "c",  "drift": "(p - c)/tau",                  "D": "tau_c*p*(1 - p)/(n*tau^2)", "init": 0}
  ],
  "intermediates": [
    {"name": "a",    "expr": "exp(delta_E + beta/2)"},
    {"name": "p",    "expr": "1/(1 + a*exp(-beta*(x - xa)))"},
    {"name": "x_gs", "expr": "x - xa - p"}
  ],
  "entry_points": [
    {"name": "F", "unit": "N", "scale": "f_scale",
     "derived": {"expr": "n*beta*k_B*T/x_scale", "inputs": {"T": "K"}}}
  ],
  "constants": {"k_B": {"value": 1.380649e-23, "unit": "J/K"}},
  "params": {
    "k":       {"value": 0.8,   "lo": 0.01,   "hi": 5.0,   "box": "linear"},
    "n":       {"value": 50.0,  "lo": 10.0,   "hi": 300.0, "box": "linear"},
    "beta":    {"value": 14.1,  "lo": 0.5,    "hi": 100.0, "box": "linear"},
    "f_max":   {"value": 1.32,  "lo": 0.05,   "hi": 30.0,  "box": "linear"},
    "s":       {"value": 0.95,  "lo": 0.0,    "hi": 3.0,   "box": "linear"},
    "lam":     {"value": 3.57,  "lo": 0.1,    "hi": 50.0,  "box": "linear"},
    "temp":    {"value": 1.5,   "lo": 0.05,   "hi": 10.0,  "box": "linear"},
    "tau":     {"value": 0.027, "lo": 0.0001, "hi": 2.0,   "box": "linear"},
    "tau_c":   {"value": 0.268, "lo": 0.005,  "hi": 5.0,   "box": "linear"},
    "delta_E": {"value": 10.0,  "lo": 0.0,    "hi": 30.0,  "box": "linear"}
  },
  "rescale": {
    "x_scale": {"value": 62.14, "lo": 10.0,  "hi": 100.0, "unit": "nm"},
    "t_scale": {"value": 3.73,  "lo": 1.0,   "hi": 40.0,  "unit": "ms"},
    "T":       {"value": 295.0, "lo": 280.0, "hi": 310.0, "unit": "K"}
  }
}
```

- **What a file holds.** The keys `schema_version`, `name`, `variables`, `params` and `rescale`,
  which every version holds, and, when the model uses them, `intermediates`, `entry_points` and
  `constants`. The file is read strictly: a key that its version does not define, at the top or
  inside a part, is refused, named, so that a misspelt part (`entry_point` for `entry_points`) is
  never read as a part left out, since a model read without its entry points would take the drive of
  a model without any. A variable holds exactly `name`, `drift`, `D` and `init`, its drift and its
  noise strength as text, and a variable's `forcing` is refused: the model declares its
  drives as entry points. A start and a parameter's numbers are numbers, never text that spells one.
  The name and the parameters' boxes are checked as an
  older file's are, in the same words, and no parameter may share its name with an intermediate, an
  entry point, a scale, a scale's input or a constant
  (`core.Helpers.model_store._check_version_5`). The expressions, the names they use
  and the units are checked when the model is compiled (`core.Models.user_model.parse_user_model`),
  each refusal naming the names at fault. A model that fails either check is not registered, and
  Your own models lists its file with the reason.
- **A variable's start** (`init`) is a number, or a range the start is drawn from at random:
  `{"draw": "whole", "lo": a, "hi": b}`, a whole number from `a` to `b` inclusive, or
  `{"draw": "uniform", "lo": a, "hi": b}`, a number between `a` and `b`, for a model on a continuous
  scale. A whole range takes whole numbers from −2147483648 to 2147483647, the whole numbers numpy
  draws a start from on every computer (its draw is 32 bits wide on Windows), `lo` at most `hi`, and
  a uniform one finite numbers, `lo` below `hi`; any other start is refused when the file is read,
  the variable and the key named. Each place a start is made draws it through
  `core.SBI.Priors.user_prior.drawn_inits`: the prior's stability sweep and its
  walk, each once, one start for each member of its batch, from numpy's global random
  stream, which a seeded build seeds with torch's; and the simulation of sets of recordings, one start
  for each recording, from a numpy stream of its own that the run's seed gives.
  Variables that share one form and one range are drawn together, in variable order, in one
  call. A model whose
  starts are all numbers draws nothing: it starts where it always did, and every draw after its starts
  is as it was. An older file's starts are numbers. The cell a save makes from the usual values starts a
  drawn variable at its range's `lo`, since a cell is one preparation, with one start.
- **Named intermediates** (`intermediates`, a list of `{"name", "expr"}`) are expressions that the
  drifts and the noise strengths read by name. They are evaluated in their order whenever the drift
  or the noise is, each from the state, the parameters and the intermediates listed before it: one
  that names itself, an intermediate listed after it, an entry point or a constant is refused, so no
  cycle can be written. Each must be read: one that no drift, no noise strength and no intermediate
  listed after it reads, directly or through another, is refused when the model is compiled, named,
  for it would change nothing, and a parameter it alone names would be a column of the bounds file
  that a training infers to no purpose. In the typed model, `p`, the channels' open probability,
  reads `a`, and `x_gs`, the gating spring's extension, reads `p`.
- **Entry points** (`entry_points`) are the names through which a drive enters the model. Each takes
  one channel of the drive, in declared order, and its drive is read wherever a drift names it, so
  the drift says how it enters (`+ F`, `F/m`, `-F`); nothing is added after a drift. An entry point
  appears only in drifts: one named in a noise strength or an intermediate is refused, and so is one
  that no drift names. It declares the unit its drive is given in (`unit`) and the scale its drive
  is divided by (`scale`, the name of a column of the bounds file's dimensional section), both or
  neither: one with neither is on the default scale, `x_scale / t_scale`, and its drive is a length
  per time.
- **Derived scales.** An entry point that declares a scale may add a `derived` one,
  `{"expr", "inputs"}`: an expression that stands in for the scale on a bounds file that does not
  declare it but declares every one of its inputs, `inputs` giving each input's unit. The typed
  model's `n*beta*k_B*T/x_scale` is the force the bath temperature implies, on a box that declares
  `T`, in kelvin, in place of `f_scale`
  ([The tier-1 constraint and temperature](science.md#the-tier-1-constraint-and-temperature)). A
  derived scale may name only the model's parameters, `x_scale`, `t_scale`, its own inputs and the
  constants, and its dimension must be its entry point's unit's, with the parameters dimensionless,
  `x_scale` a length and `t_scale` a time: `n*beta*k_B*T`, an energy, is refused for a force when the
  model is compiled, both dimensions named, rather than left to put every drive off by the length
  scale's magnitude. Every unit must be one pint reads. A model with a parameter named `x_scale` or
  `t_scale` cannot name it in a derived scale, where it would mean two things. Several entry points
  may share a scale, or an input, when they declare it alike: a scale with the same unit and the same
  derived form, an input with the same unit.
- **Constants** (`constants`, each a `value` in its `unit`, any unit pint reads) are physical
  constants, such as Boltzmann's `k_B`, which the typed model gives in SI, J/K. A constant appears
  only in derived scales, and one that no derived scale names is refused. For a drive, each is
  converted from its unit into the cell's units
  (`core.drives.constants_in_cell_units`): `k_B` is 0.01380649 pN·nm/K in a cell of nanometres and
  piconewtons.
- **A name means one thing.** Every name a model declares or its texts use, a variable's, an
  intermediate's, an entry point's, a scale's, an input's, a constant's or a parameter's, must be an
  identifier and not a reserved name, and names one thing: a name used for two kinds of thing is
  refused, with both its uses named. `x_scale` and `t_scale` may not name an intermediate, an entry
  point, a scale, an input or a constant.
- **The parameter order** is first appearance in the variables' texts (each drift, then its noise,
  in declared order), then in the intermediates' expressions, in their order. The typed model's order is
  `k, n, beta, f_max, s, lam, temp, tau, tau_c, delta_E`: `delta_E` comes last, since only the first
  intermediate names it.
- **Noise read through intermediates.** Whether a noise strength depends on the state, and whether
  it depends on its own variable, which keeps the plain step, is read through the intermediates it
  names, each written out in its place, and a noise that depends on no state, whose amplitude is
  computed once for every step, is computed in that written-out form too, so that an intermediate
  cancelled out of it (`q - r`, both `1/x`) is never read at a state where it has no value, and the
  CPU's loop and the card's generated step compute the same noise wherever the noise as typed has a
  value: the card's step evaluates it as typed, so where it has none, as `q - r` at `x = 0`, the
  card's noise is no number and the CPU's is the written-out one's. The typed model's channel noise
  reads `p`, which depends on the bundle and the motor: its noise depends on the state, but no
  variable's on its own, so it takes the corrected step.
- **The scales** (`rescale`) are each exactly a `value`, a range from `lo` to `hi` and a `unit`: the
  limits above 0, `lo` below `hi` and the value inside them. `x_scale`, a length, and `t_scale`, a time,
  are always there; how high the upper limit of `t_scale` may go follows the frame interval of the
  model's experiments ([Defining a model of your own](#defining-a-model-of-your-own)). Beside them may
  stand each scale an entry point
  declares and, where that scale is derived, either the scale itself or the inputs it is derived
  from, never both, since with the scale given nothing reads the inputs. A unit is of the
  same kind as the one the model declares, and an input's is that very unit. Every load checks them,
  and only the page and a save use them, to fill the fields and to write a bounds file and a cell; a run
  reads the bounds and cell files, in the units file's units.
- **A drive at an entry point** (`core.drives.entry_drive`) is a sum of components, each one of the
  four drive shapes (sinusoidal, triangular, step or exponential) with its settings: a tone,
  sinusoidal or triangular, runs through the settling before the first frame, and a step or an
  exponential starts at its onset and is 0 before it (each shape's settings and formula are in
  [The kinds of component](#the-kinds-of-component)). An entry
  point's drive is the sum of its components, in the cell's units, divided by its scale; one that no
  component drives reads exactly 0. The bounds file chooses the scale: its column of the scale's name
  when it declares one; failing that, the derived expression, when it declares every input of it;
  and `x_scale / t_scale` on the default scale. A drive on an entry point whose named scale the
  bounds file gives neither way is refused (field `bounds`) before anything is built, and an entry
  point that no component drives needs no scale: on `master_spont.txt`, which declares neither
  `f_scale` nor `T`, the typed model's undriven drive is built and a drive on `F` is refused. A
  scale must be a finite number above 0 in every row of the parameters a drive is built for: one
  that is not, an `f_scale` of 0 or a derived scale that a constant of 0 makes 0, would make the
  drive infinite, undefined or turned the other way, so it is refused (field `bounds`) before the
  drive is built, the sentence naming the entry point, the scale and the first row at fault.
  The command line's [sets](command-line.md#sets) family drives a model through its entry points,
  and so does the window's parameter inference, which trains on sets of recordings, and the command
  line's [prior](command-line.md#prior) builds such a model's prior on its own kernel
  ([Supported models](window.md#supported-models)).
- **A drive's units.** A component's settings are given in physical units: the amplitude and any
  offset in the entry point's unit (a length per time on the default scale), the frequency in hertz,
  an onset and a time constant in seconds, the phase in radians. Each is converted into the cell's
  units by its dimension, from the units file's tokens (`core.Helpers.units`): a length, a time and a
  force by the file's own tokens, a mass as force × time² / length, a temperature in kelvin, and a
  frequency per cell time, from the time token, as `SimConfig.freq_si_to_cell` takes it; the file's
  frequency token is never used. An input of a derived scale is read from the bounds file as it
  stands, in the cell's units, and nothing converts it, so it is declared in the cell's unit for its
  dimension, or every drive on its entry point would be off by the ratio, or the offset, between the
  two units: a temperature in kelvin, `K` (a model that declares one in `mK`, `degC` or `degF` is
  refused when it is compiled), and a length, a time or a force in the units file's token for it
  (an input declared in `um` on a cell of `nm` is refused, field `units`, when a drive is built, from
  the units file's tokens, which `entry_drive` is handed). Units that cannot express a setting or a
  constant, such as a drive in newtons on units with no force token, are refused (field `units`)
  before anything is built.
- **Older files.** A file of version 4 is read as strictly as one of version 5 and holds the same parts,
  but for its scales: `rescale` holds two bare numbers there, `x_scale` in nanometres and `t_scale` in
  seconds, whatever the model's units file says. So the version 4 file of the typed 3D hair-bundle model
  says `t_scale` is 0.00373, where its cells say 3.73, in milliseconds. A start or a parameter's number it gives as text
  is taken as the number it spells. A file of version 1, 2 or 3 is checked by the
  rules it has always met, so it is
  refused wherever it was, in the same words. Each is then migrated to version 5 in memory, its two
  scales keeping their values, each with a range from half to twice it. Reading a
  file never rewrites it: an older file becomes version 5 only when it is saved. A version-3
  variable that declares a drive gains an entry point on itself, `F_<variable>` (`F_x` for `x`; when
  the model already uses that name, the first of `F_x_2`, `F_x_3`, … that it does not), on the
  default scale, and its drift is read as `(<drift>) + F_<variable>`, so the drive is still added
  after it. The drive's kind and settings are dropped: what drives a recording is the experiment's to
  say.
- **A model without entry points keeps its drive**: one channel per variable, added after that
  variable's drift. A model with entry points takes one channel per entry point instead
  (`core.Models.user_model.CompiledUserModel.n_drive_channels`). Parameter inference takes either, when
  it has a parameter and an experiment ([Supported models](window.md#supported-models)); one
  without entry points is recorded spontaneously.
- **On the page**, every part of the file has its field: a random start under "Starts at", the
  intermediates under "Named expressions", the entry points under "Drives", an input of a derived
  scale under "Scales", and a constant under "Constants", which stands there only while a drive's
  expression reads one that is typed by hand. An older file opens as any other, and is written as
  version 5 when it is saved.

### The typed 3D hair-bundle model

`HAIRBUNDLEGATINGSPRING3D`, whose model is printed above, is the example of this guide, and the model the
trainings and checks of [The science](science.md) were measured on. Earlier versions of PRISM shipped it
and this one does not: where you kept its folder, `hairbundlegatingspring3d`, bring it in with **Import a
model…** ([Importing a model](#importing-a-model)). It is the Nadrowski
model of the hair bundle, once built into PRISM, written as a model of your own, with that model's
parameter names. Its variables are the bundle `x`, the motor `xa` and the channels' variable `c`; its
intermediates the channels' energy factor `a`, their open probability `p` and the gating spring's
extension `x_gs`; its one entry point the force `F`, in newtons, on the force scale `f_scale`; and
its one constant Boltzmann's, for the force scale the bath temperature implies.

- **Its input files** were copied from the built-in's eight, and stand in
  `Models/hairbundlegatingspring3d/` once it is imported:
  `master.txt`, `master_spont.txt` and `master_tier1.txt` in `bounds/`; `master_entrained.txt`,
  `master_spont.txt`, `master_spont_tier1.txt` and `master_weak.txt` in `cells/`; and `units.txt`,
  `nm ms pN kHz`.
  Each bounds and cell file holds the built-in's boxes and values, its non-dimensional section in the
  typed model's parameter order and every other section as the built-in's; the units file is the
  built-in's. The window's step 2, Prior, lists these bounds files, and the prior a training of it
  draws from is screened on the model's own kernel, each parameter under its own name, whatever order
  the file lists them in. Its folder holds nine inputs more, of its own, its experiments in `experiments/`: the
  acceptance experiment, the development experiment and three sets of recordings of the development
  family, and the development experiment of two variables with its twins of those three
  ([The hair bundle's experiments](#the-hair-bundles-experiments)).
- **It computes what the built-in Nadrowski model computed.** Until that model was deleted, a suite
  compared the two by name at points drawn across the master box: the drift, the noise, the
  generated steps, the drive at `F` and a short run on the record clock agreed to rounding. Its
  arithmetic is now checked against the plain stepping (`core/Models/stepping.py`) by the simulation
  kernel's suites, and `tests/test_typed_hair_bundle.py` checks that its file loads with every part
  it declares, its parameters named as its master box names them.
- **It starts as the built-in did.** Its file draws the start of `x` and of `xa` at random, each a
  whole number from 0 to 9, and starts `c` at 0. It matters: where the bundle sits still and adapts
  slowly, the start still shows after the settling PRISM discards, and there a model started
  elsewhere gives other training recordings. A cell simulated in step 5 starts so too, and not from its
  cell file's initial conditions ([How a model is simulated](#how-a-model-is-simulated)).
- **The command line's [sets](command-line.md#sets) family and the window's parameter inference**
  train and infer on it, from its own prior, screened on its own kernel over a bounds file of its own folder
  (`core.SBI.set_prior.build_set_prior`, which the window's Prior step and the command line's
  [prior](command-line.md#prior) run). Nothing in PRISM treats it apart from any other model of your own,
  but for the bar on its narrowing, which was measured on it ([The pass rule](science.md#the-pass-rule)).
- **PRISM's own test suites run on a copy of it**, in `tests/inputs/`, which is theirs: they never read a
  model of yours, and a change to yours moves none of them.

## Typing an experiment

An experiment says what you record of a cell. The training simulates recordings like yours, so the
posterior it makes can read them. It is typed on a page of its own, reached in two ways:

- from Your own models, with **Experiments** beside a model. The page opens on the experiment named
  `development`, else on the first that can be opened, else on a new one;
- from step 1, with **Open** for the experiment chosen there and **New…** for another. What you save is
  then chosen in step 1, and **Apply model and options** puts it in use.

"Experiment shown" lists the model's other experiments, **New experiment** begins one, and the button at
the top returns to where you came from.

**What you type**, at the left:

1. **Name** and **Frame interval**, the time between two frames in ms. A name begins with a letter or a
   digit, holds no space, is 64 characters at most, and is none Windows keeps for a device (`CON`,
   say). The page says beside it how many frames a second that is.
2. **What is recorded**: a row a variable (**Add a variable**). "What it is" is one of the model's
   variables or an expression of them; "Shown in" is the scale that gives it a unit, or no unit; and the
   noise of the instrument is a standard deviation in that unit, best measured on something that does not
   move. The first experiment a model gets says no noise: type yours before a training of any length,
   since a posterior trained on recordings cleaner than yours reads yours too surely.
3. **Your usual set of recordings**: what you would record of a typical cell. The first row is how many
   recordings nothing drives, and how long each is. **Add a drive** adds a row: which drive of the model,
   its frequency, its amplitude, how many recordings and how long each. The drive is a tone, a sine: the
   page offers no other kind. A model with no drive has no such button.
4. **How far your sets may differ**: the ranges a training draws its sets from. For every example it
   draws a new set, anywhere inside them. **A posterior reads any set inside these ranges, and no other.**
   Wider ranges make a training more general and a little less sharp.
5. **Rarely changed**: how many tones one drive may have at once, the phase, a constant force beside a
   drive's tone, how often a set records each variable, and the description.

**PRISM fills the ranges from your usual set**, and they follow it as you type. A range you type stays as
you typed it. What is proposed:

| range | proposed |
|---|---|
| Spontaneous recordings, Different drives, Recordings of each drive, Recordings in all | up to 8, 12, 6 and 32, or more where your usual set has more |
| Length of a recording | from a tenth of your longest to your longest, and no higher at the lower end than your shortest |
| Drive frequency | from a tenth of your lowest to ten times your highest, under what the frames can show |
| Drive amplitude | from a twentieth of your smallest to three times your largest |
| Tones at once, Phase, Constant force | 1 or 2, any phase, none |

A model with several drives also has "Drives a set may have", a tick for each. They must be given in one
unit, since every amplitude is drawn from one range: an experiment that ticks a force and a voltage, say,
is one no training can be made for.

**What it makes**, at the right. "Three sets it might draw" shows three sets drawn from the ranges as the
training draws its own, a bar a recording, and **Draw again** draws three others. "Your training will be
checked on" shows the three sets the finished posterior is judged at
([The pass rule](science.md#the-pass-rule)): two spontaneous recordings, your usual set, and the largest
set the ranges hold. Look there first when a number seems harmless: a wide range of counts makes the
largest set, and its check, long.

**How long a recording may be.** A training reads recordings of 513 frames or more and simulates ones of
8,388,608 frames at the most: at 1 ms a frame, 0.513 s to about 2 h 20 min. A length is taken to the
nearest whole frame. A long recording also rules out the shortest time scales of the model's ranges,
which would take too many steps: those are drawn again, and the checks say how many
([The pass rule](science.md#the-pass-rule)). A drive's frequency must lie under half the frame rate,
since frames show none above it.

**Before you save** lists what stops the save, what is worth knowing, and the file a save would write.
What stops it also stands under its own row. Worth knowing, though it stops nothing: that no noise was
typed, so that the training's recordings are cleaner than yours; that an amplitude, or a range of them,
was typed under a drive given in one unit and is read under one given in another, or a noise under a
variable shown in one unit that is shown in another now, the number standing as you typed it; and that
one frame is a large part of the model's longest time scale, so that what is
simulated may differ from the model. Where the model has been deleted meanwhile, nothing can be saved until it
is imported again, which the list says; what is typed stays. **Save experiment**
writes one file, `experiments/<name>.json` in the model's folder, and is refused while a run is live.

**When an experiment stays as it is.** Some open closed, with the reason at the top. **Save a
copy…** opens all but the last kind with every field open, under another name, and the first stays
as it was:

- one a training was made for. A posterior is read against the experiment it was trained for, so that one
  is never changed under it;
- one whose ranges are those of a kept training, or of an average whose trainings cannot be read any
  more. Such a record holds the ranges and not which experiment they came from, and the page says so;
- one named `spontaneous-pair`, `bench` or `largest`, the names PRISM gives the sets it checks a
  training on;
- one that holds what this page has no field for, such as a drive that is a step or a triangular wave. It
  is shown and can be trained on, and is changed only in its file.

An experiment file a person wrote, or changed by hand since PRISM wrote it, is not written over either:
save yours under another name.

PRISM cannot measure your instrument's noise, nor know how your cells will differ. The ranges it proposes
are a start: widen them to hold every set you mean to read, since step 5 refuses one outside them.

**One saved this way.** A model with one variable `x` and one drive `F`, a force; two spontaneous
recordings of 10 s and two driven at 20 Hz and 1 pN, at a frame every millisecond; a noise of 2 nm; every
range as PRISM proposed it. This is the file **Save experiment** wrote, printed with each short part on
one line:

```json
{
  "schema_version": 1,
  "model": "PUSHEDWELL",
  "about": "The first day at the bench.",
  "frame_interval": 0.001,
  "channels": [
    {"name": "x", "expr": "x", "scale": "x_scale", "offset": 0.0, "noise": 2.0}
  ],
  "conditions": [
    {"name": "tone", "components": [
      {"kind": "sin", "entry_point": "F", "amp": 1e-12, "freq": 20.0, "phase": 0.0, "offset": 0.0}
    ]}
  ],
  "recordings": [
    {"condition": null, "length": 10.0},
    {"condition": null, "length": 10.0},
    {"condition": "tone", "length": 10.0},
    {"condition": "tone", "length": 10.0}
  ],
  "family": {
    "spontaneous": [0, 8],
    "conditions": [0, 12],
    "repeats": [1, 6],
    "components": [1, 2],
    "recordings": [1, 32],
    "kinds": {"sin": 1.0},
    "entry_points": ["F"],
    "boxes": {
      "sin": {
        "amp":    {"lo": 5e-14, "hi": 3e-12, "scale": "log"},
        "freq":   {"lo": 2.0, "hi": 200.0, "scale": "log"},
        "phase":  {"lo": 0.0, "hi": 6.283185307179586, "scale": "linear"},
        "offset": {"value": 0.0}
      }
    },
    "length": {"lo": 1.0, "hi": 10.0, "scale": "log"},
    "keep": {"x": 1.0}
  }
}
```

The usual set is its `recordings`, under its `conditions`; the ranges are its `family`. The next section
says what each part means.

## The experiment file

An experiment says what is recorded of a model of your own and how: the channels a recording holds,
the drives a recording is made under, the recordings that make one observation, and the family of
designs a training draws its recordings from. Each experiment is one JSON file,
`Resources/Models/<model>/experiments/<name>.json`, in its model's folder
(`core.config.experiments_folder`), and is named by its file's stem. The page that types one writes this
file ([Typing an experiment](#typing-an-experiment)), and it may be written by hand, which is the only
way to a drive that is no tone.
`core.experiments.read_experiment` reads one and `experiment_text` makes one's text, with the
standard library alone. The command line's [sets](command-line.md#sets) family reads an
experiment, named by its name with `--experiment`, to train a set posterior on its family or to
infer from bench recordings made under its conditions. The window's step 1 lists the experiments at
the top of the model's folder (a bench experiment, in the folder `bench/` inside it, is not listed),
says the family of the one chosen in one line, then the variables it records ("It records x and p."),
and requires one; the Training step trains on its family, the Checks step reads the posterior at three
sets of recordings made from it ([The pass rule](science.md#the-pass-rule)), Inference simulates a cell
at one of them and writes a bench experiment from its table, and a
run plan names one under its first heading
(`experiment = development`). A record and the command line call a set of recordings a *design*, and so
does this section.

The typed 3D model's acceptance experiment stands in its folder,
`Resources/Models/hairbundlegatingspring3d/experiments/acceptance.json`. It is printed here with
each short part on one line; the file itself is its writer's text, in which every list and object
takes lines of its own:

```json
{
  "schema_version": 1,
  "model": "HAIRBUNDLEGATINGSPRING3D",
  "about": "The typed 3D model's acceptance experiment: two spontaneous recordings and two driven at the entrained cell's tone.",
  "frame_interval": 0.001,
  "channels": [
    {"name": "x", "expr": "x", "scale": "x_scale", "offset": 0.0, "noise": 0.0}
  ],
  "conditions": [
    {"name": "tone", "components": [
      {"kind": "sin", "entry_point": "F", "amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}
    ]}
  ],
  "recordings": [
    {"condition": null, "length": 10.0},
    {"condition": null, "length": 10.0},
    {"condition": "tone", "length": 10.0},
    {"condition": "tone", "length": 10.0}
  ],
  "family": {
    "spontaneous": [0, 8],
    "conditions": [0, 12],
    "repeats": [1, 6],
    "components": [1, 2],
    "recordings": [1, 32],
    "kinds": {"sin": 1.0},
    "entry_points": ["F"],
    "boxes": {
      "sin": {
        "amp":    {"lo": 1e-13, "hi": 6e-12, "scale": "log"},
        "freq":   {"lo": 2.26, "hi": 226.0, "scale": "log"},
        "phase":  {"lo": 0.0, "hi": 6.283185307179586, "scale": "linear"},
        "offset": {"value": 0.0}
      }
    },
    "length": {"lo": 1.0, "hi": 60.0, "scale": "log"},
    "keep": {"x": 1.0}
  }
}
```

Its one channel is the bundle's position `x` times the box's `x_scale`, in nanometres. Its one
condition, `tone`, is a sine of 2 pN at 31.64 Hz on the force `F`: the entrained cell's drive
(`master_entrained.txt`'s `amp = 2` and `freq = 0.03164`, in piconewtons and per millisecond). One
observation is four recordings of 10 s, two spontaneous and two driven at the tone. Its family draws
sines alone (`sin`, the one kind its `kinds` holds), on `F`: an amplitude from 0.1 to 6 pN and a
frequency from 2.26 to 226 Hz (the master box's frequencies), both on a log scale, a phase from 0
to 2π and an offset fixed at 0. Its designs
hold up to 8 spontaneous recordings and up to 12 conditions, each condition recorded 1 to 6 times
and made of 1 or 2 components, and 1 to 32 recordings in all, each 1 to 60 s long, on a log scale;
and they always keep the one channel.

**Several variables.** Each channel is one variable, recorded in the same frames as the others. A
second channel beside `x` makes an experiment of two, as `development-two.json` is ([The hair bundle's
experiments](#the-hair-bundles-experiments)): `p`, the open probability. The family's `keep` gives each
variable its chance of being recorded, and each design a training draws keeps or hides each variable
for all its recordings together. At least one variable is at 1, so that no design records nothing.
With `"keep": {"x": 1.0, "p": 0.5}` half the designs record both and half record `x` alone, and `p`
alone is never drawn; so the posterior reads recordings of both variables or of `x` alone, and
refuses recordings of `p` alone. A variable that some of your recordings will lack needs a chance
below 1, and one that all of them hold is best kept at 1, since each set of variables takes its
share of the training ([Several variables](science.md#several-variables)). But a variable kept at 1
can never be judged needed or not: nothing is read without it. To ask [whether it was worth
recording](window.md#was-a-variable-worth-recording), keep it below 1 though every recording holds
it.

The files then hold a column a variable, in the order of the experiment's channels, and step 5 of the
window asks which variables they record
([Recording files and drive frequencies](#recording-files-and-drive-frequencies)).

### The parts and their units

A file holds exactly these keys, and may leave out `about`:

- `schema_version`, 1, the version PRISM reads; `model`, the model's name; and `about`, a
  description, as text.
- `frame_interval`, the time from one frame to the next, in seconds.
- `channels`, what a recording holds, at least one. A channel holds its `name` and `expr`, an
  expression of the model's variables, intermediates and parameters, and may hold `scale`, a
  parameter's name, left out for a scale of 1; `offset`, a number or a parameter's name, 0 when left
  out; and `noise`, the standard deviation of white Gaussian measurement noise, 0 when left out. A
  channel is its expression times its scale, plus its offset, plus its noise.
- `conditions`, the drives, `[]` for none. A condition holds its `name` and its `components`, at
  least one, whose drives add. A component holds its `kind`, the `entry_point` it drives and exactly
  its kind's settings ([The kinds of component](#the-kinds-of-component)).
- `recordings`, the recordings of one observation, in order, at least one. A recording holds its
  `condition`, `null` for a spontaneous recording or a condition's name, and its `length`, in
  seconds.
- `family`, the designs a training draws from: the range `[lo, hi]` of each count, `spontaneous`
  (the spontaneous recordings), `conditions`, `repeats` (the recordings of each condition),
  `components` (the components of each condition) and `recordings` (the recordings in all);
  `kinds`, each kind drawn and its weight; `entry_points`, the entry points drawn; `boxes`, a box
  for each setting of each kind drawn; `length`, the box of recording lengths, in seconds; and
  `keep`, each channel's chance of being kept.

**The units** are physical, and the reader converts none of them: an amplitude and a tone's offset
in the entry point's unit, newtons for a force entry point and a length per time, m/s, on the
default scale; a frequency in hertz; a phase in radians; an onset, a time constant, a length and the
frame interval in seconds. A channel's offset and noise are in the channel's own unit, its scale's
as the bounds file holds it (nanometres for a channel at `x_scale` on a cell of nanometres), and in
the model's own units for a channel without a scale. When the recordings are simulated, a
component's settings and the frame interval are put into the cell's units by their dimension, from
the units file's tokens, as every drive at an entry point is
([The model file's version 5](#the-model-files-version-5)); a channel's offset and noise are taken
as they stand.

### The kinds of component

Each kind's keys besides `kind` and `entry_point`, every one a finite number, and its drive at a
time t, counted in seconds from the recording's first frame and negative through the settling
before it:

| kind | its keys | its drive |
|---|---|---|
| `sin` | `amp`, `freq` (above 0), `phase`, `offset` | amp · sin(2π · freq · t + phase) + offset |
| `triangular` | `amp`, `freq` (above 0), `phase`, `offset` | amp · (2/π) · asin(sin(2π · freq · t + phase)) + offset |
| `step` | `amp`, `onset` (at least 0) | amp from the onset on, 0 before it |
| `exponential` | `amp`, `onset` (at least 0), `tau` (above 0), `sign` (1 or −1) | amp · exp(sign · (t − onset) / tau) from the onset on, 0 before it |

A tone, a `sin` or a `triangular`, runs from the start of the
settling, its phase counted at the first frame. An exponential grows for a sign of 1 and decays for
−1. A step and an exponential take no offset, which would be a second step at the onset. No drive
reads a bounds file's `t_offset` or `f_offset`, which the force builder would apply to a drive, so a
bounds file that declares either is refused for a design that drives a recording
([The reader's rules](#the-readers-rules)).

### The reader's rules

`read_experiment` reads the whole file and refuses it whole, with every problem in one refusal
(field `experiment`), each on a line of its own and opening with its place in the file. A file whose
channel's noise is −1.0 is refused so:

```text
This experiment cannot be used: 1 problem in acceptance.json.
channels[0].noise: the measurement noise must be a finite number at least 0, in the channel's unit; got -1.0.
```

- The file is UTF-8 text holding one JSON object, and a byte-order mark, which Notepad can write, is
  read past. A key the format does not hold is refused, named, with the nearest known key when one
  is close, and so is a key given twice, which JSON's own reader would settle by keeping the last
  without a word. A value refused is not judged again by the rules that read it, so that one slip is
  one problem.
- `model` is the model whose folder holds the file's `experiments/`, case aside; a file that stands
  in no folder of experiments is not judged by its folder.
- Every number is finite: the frame interval, a length, a frequency and a time constant above 0, an
  onset and a noise at least 0. A channel's or a condition's name is a letter or `_` and then
  letters, digits and `_`, given once in its list.
- **A recording holds whole frames.** Its length is a whole number of frame intervals, to within a
  billionth of its count of frames, and at least two of them: a length between two frames would be
  cut to the shorter one without a word. At frames of 1 ms, 10.0005 s and 0.001 s are refused, and
  10 s and 0.002 s are read.
- A recording names a condition the file holds, and every condition is named by a recording: one
  that none names would mean nothing.
- **An onset lies inside every recording of its condition.** A step's or an exponential's onset is
  below the length of the shortest recording that names its condition, or it drives nothing that
  recording holds.
- **A growing exponential is bounded.** One that would grow by more than e^50, about 5·10^21, from
  its onset to the end of its condition's longest recording is refused, and so is a family whose
  boxes could draw one that would, from the earliest onset to the end of the longest length at the
  shortest time constant, so that the drive stays a finite number.
- **The family.** Each range is two whole numbers, lo at most hi, from 0 for `spontaneous` and
  `conditions` and from 1 for the other three; each weight is a number above 0; and a family that
  can draw a condition names at least one kind and one entry point. Each kind drawn has a box for
  each of its settings, and an exponential one for its sign too. A box is `{"lo", "hi", "scale"}`,
  lo below hi and the scale `linear` or `log`, which needs lo above 0, or a fixed `{"value"}`, and
  it holds only what its setting may be; a sign's box is `{"value": 1}`, `{"value": -1}` or a
  choice of the signs drawn, each once, `{"choice": [1, -1]}`. `keep` gives every channel, and no
  other name, a chance above 0 and at most 1, and at least one channel 1.
- **The experiment's own recordings are one of its family's designs**: their counts inside its
  ranges, and every component's kind among `kinds`, its entry point among `entry_points`, each of
  its settings, an exponential's sign among them, inside its box, and every length inside
  `length`. Each such problem is named at the experiment's own place, and names the part of the
  family it leaves.
- **What the reader leaves to the simulation**: whether the model can take the file, which takes
  the model, its bounds file and its units too. When the recordings are simulated, a condition with
  a component on an entry point the model does not declare is refused under the experiment, naming
  the condition, the entry point and the model, and so is any condition for a model that declares no
  entry point. So is a channel's expression that names anything but the model's variables,
  intermediates and parameters, the functions a model's texts may use and `pi` (an entry point, a
  constant, `x_scale` and `t_scale` among them), naming the channel and the name. A channel whose
  `scale`, or whose `offset` given as a name, is no parameter the bounds file declares among its
  dimensional parameters is refused under the bounds, naming the channel and the parameter; units
  that cannot express a setting are refused under the units; and a frame interval so short, against
  the bounds file's longest time scale, that each recording would settle for `N_ND_MAX` fine steps
  (300,000, `core/config.py`) or more before its first frame is refused under the experiment, naming
  the frame interval and the time scale. A bounds file that declares `t_offset` or `f_offset`, which
  an experiment's drive never reads, is refused under the
  bounds for a design that drives a recording, naming the column: an experiment shifts a drive in
  time by a tone's phase, or a step's or an exponential's onset, and gives a constant force as a
  tone's offset. A design of spontaneous recordings alone is not refused for either.

### The writer and the default experiment

**The writer.** `experiment_text` gives an experiment's text: canonical JSON, with a two-space
indent, the keys in the order above and one line end at the end. It reads its own text back before
it returns it, so that what the reader would refuse, or read back as something else, is refused and
never written.

**The default experiment.** `core.experiments.default_experiment` gives any model a first
experiment, named `default`: its first variable recorded at `x_scale`, with no offset and no noise;
one spontaneous recording of 10 s, at frames of 1 ms; and a family of 1 to 8 recordings, all
spontaneous, each from 1 to 60 s long on a log scale, with no condition. Its frame interval and its
family's lengths are numbers written in `core/experiments.py`, which reads no configuration, equal
to `core/config.py`'s `DT_EXP_S`, `T_MIN_EXP_S` and `T_MAX_EXP_S`, the camera's frame and the range
of lengths a training draws its recordings from: a test holds them equal
(`tests/test_experiments.py::test_the_default_experiment_is_spontaneous_and_round_trips`), so a
change to `config.py` fails that test rather than moving the default. A model saved from
[the page a model is typed on](#the-page-a-model-is-typed-on) with no experiment gets this one, as
`experiments/default.json`, so that a training can be set up for it at once. While that file is as
PRISM wrote it, a save that gives the first variable another name writes it again under the new one.

### The hair bundle's experiments

The typed 3D model's folder holds nine experiments, in
`Resources/Models/hairbundlegatingspring3d/experiments/`, each its writer's text:

- `acceptance.json`, printed above.
- `development.json`, the development experiment: the acceptance experiment's channel, condition
  and four recordings, and its family but for the lengths, which run from 1 to 10 s on a log scale
  (`"length": {"lo": 1.0, "hi": 10.0, "scale": "log"}`).
- `spontaneous-pair.json`: two spontaneous recordings of 10 s, and no condition.
- `bench.json`: the typical bench set, the acceptance experiment's four recordings of 10 s, two
  spontaneous and two driven at the entrained cell's tone.
- `largest.json`: a design of as many recordings as the development family draws, 32 of 10 s: 8
  spontaneous, then two at each of 12 tones, `tone_01` to `tone_12`, each a sine of 2 pN on `F`
  with no phase and no offset, at frequencies log-spaced from 2.26 to 226 Hz and written to four
  significant figures: 2.26, 3.435, 5.221, 7.935, 12.06, 18.33, 27.86, 42.35, 64.37, 97.83, 148.7
  and 226 Hz.

The last three are designs of the development family, and each carries that family as its own: an
experiment's own recordings are one of its family's designs
([The reader's rules](#the-readers-rules)), so the reader refuses any of the three that the
development family could not draw. They are the sets a posterior trained for `development` is checked on.
No other model needs such files: PRISM makes the three from the experiment a posterior was trained for,
and those it makes from `development` hold these very recordings, so these files are read in their place
([The pass rule](science.md#the-pass-rule)). A posterior trained for any other experiment, `acceptance`
among them, is checked on sets of its own.

The other four record two variables:

- `development-two.json`, the development experiment of two variables: the development
  experiment, with a second channel `p`, the open probability, which stands for a current over its
  largest (`"expr": "p"`, a scale of 1, an offset of 0 and a measurement noise of 0.05), and its
  family keeping `x` in every design and `p` in half of them (`"keep": {"x": 1.0, "p": 0.5}`): half
  the designs a training draws record the position alone and half record both, and the open
  probability alone is never drawn.
- `spontaneous-pair-two.json`, `bench-two.json` and `largest-two.json`: the three designs above,
  the same conditions and recordings, each recording the two variables under the family of
  `development-two`: the sets a posterior trained for it is checked on.

### The bench experiment

Bench recordings given as a table, each row a file, its frames, the tones it was driven by (none
for a spontaneous recording) and its frame interval, are an experiment of their own:
`core.experiments.bench_experiment` makes it, for the experiment a set posterior was trained for,
and `write_bench_experiment` writes it as `<name>.json` in the model's
`Resources/Models/<model>/experiments/bench/` folder (`core.config.bench_experiments_folder`), so
that a listing of the model's own experiments holds none of them. It holds the training's model,
channels, frame interval and family, so that its recordings are read against the family the
posterior was trained on, and its recordings are the rows, in their order, each of the length its
frames take at the training's frame interval. Each distinct drive is one condition, every tone a
sine on the drive it names, or on the family's only one, at its amplitude, frequency and phase, with no
offset, named
`tone_<hz>` for one tone and `tones_<hz>_<hz>` for several, the frequencies from the lowest, each
written in its shortest form with its point written `p` (31.64 Hz is `tone_31p64`); a second drive
of the same frequencies is named with `_v2`, a third with `_v3`.

A row at another frame interval than the training's is refused, naming the row by its place, from
1, and its file: the training read its recordings at that frame interval alone. So is a row of fewer
than 2 frames or of a number of frames that is not whole; a driven row when the family drives nothing;
and a tone on a drive the family does not draw, or one that names none where it draws several. The
writer takes its name from the observation the recordings are
written under: the same text already in its file, with LF line ends or with CRLF, is reused and
nothing is written; another text there is refused under the observation's name, and the file left
as it was. A length the family does not draw is refused by the writer, as the reader would refuse
it, and so is a name no file can take, or one Windows keeps for a device (`CON`, `NUL`, `COM1` and
the like), and a place that holds what cannot be read as a file. The [sets](command-line.md#sets)
family reads one as `bench/NAME`. The inference's record keeps a copy of it, as every record keeps one of
what it was made from ([What a record keeps](getting-started.md#what-a-record-keeps)).

In the window, step 5's table of recordings is this table: "Spontaneous recordings" first, then a
group a drive, one tone or two, each its frequency in Hz and its amplitude in the unit the model gives
that drive in, its files under it, each with its frame interval in ms ("Frame interval of every
recording" fills every file's box). For a model of several drives, each group says which it is
("Driven by F"). A group typed for another posterior keeps what it held, and where its
drive is none of this one's it asks which it is; nothing starts until that is said. The
files are numbered in the order they were made, which is each row's place. Before it promises an
inference the step builds the table as the run would (each file's frames read, the bench experiment
made for the experiment the posterior in use was trained for), and says a refusal under the row of
the recording it names, or under the drive when it is of a drive: a frequency, an amplitude or a phase
the training never had, say. A recording longer than any the training drew is said with the number of
its first frames to keep, since the first frames of a recording are a recording; for one too short only
a longer recording will do. **Run inference** writes the bench experiment under the observation's name,
then infers with it; a bench experiment of another table already there under that name is refused
under the observation's name. **Fill the table** fills the drives, their kinds, frequencies and
amplitudes, from one saved before, a blank file row a recording. The table has one phase for every tone,
and takes that of the first drive it fills. A drive it cannot show, one at another phase or on a drive
the posterior was not trained on among them, is left out with its recordings and named under the list,
with why; so is a saved file it cannot read. The bench experiment holds every channel
of the training's experiment, whichever variables the step has ticked; the observation's record says
which ones the files recorded. The drive's phase at the first frame
is 0 rad unless changed under "Rarely changed" or filled so. A refusal said under a file's row names
the row by its number, which follows the row when a row above it is taken away. At a launch the files are
put back, and the drives with their kinds, their frequencies and which drive of which model each is. The
amplitudes open blank, and so does every frame interval, that of every recording's and that of a file you
add then among them, until you type it. Only while the table holds no file do the box of every
recording's, and a file you add, open at the interval the posterior in use was trained for.

| the table's row | what it holds | as the command line gives it |
|---|---|---|
| Spontaneous recordings | each file, with its frame interval in ms | `--recording FILE=spontaneous@S` |
| a drive of one tone | its frequency in Hz and its amplitude in the drive's unit, then each file with its frame interval | `--recording FILE=tone_<hz>@S`, the condition the bench experiment names |
| a drive of two tones ("Tones at … and … Hz") | each tone's frequency and amplitude, then each file | `--recording FILE=tones_<hz>_<hz>@S` |
| Frame interval of every recording | one value in ms that fills every file's box | `--frame-interval S`, in seconds |

### Drawing designs from a family

The designs a training draws from an experiment's family are drawn by `core.SBI.design_draws`, which
writes nothing and runs nothing on the card; the command line's [sets](command-line.md#sets)
family reaches it, and so do the window's Training and Narrowing round steps, through the set
trainer.

- **A design** is one row of recordings (`Designs`), each recording with its length in frames and
  its condition's components, each a kind, an entry point, its settings in physical units and its
  sign; and the variables its observation records, the same for each of its recordings, a mask
  over the experiment's channels in their order (`kept`, the channels named by `variables`). A
  drawn design holds its spontaneous recordings first, then each condition's recordings together,
  the conditions in their order. `designs_of` gives an experiment's own recordings, or recordings
  named by their condition and length, as a design of one row, its recordings in the order they
  are given, a slot each, whatever their conditions; it records every variable unless a subset is
  named (`experiments.subset_of`: the names given, in the channels' order; a name that is no
  channel's, one named twice, or none named, is refused).
- **The draw** (`draw_designs`). Each count is drawn uniformly over its range in the family: the
  spontaneous recordings, the conditions, and each condition's recordings and components; and all of
  a design's counts are drawn again, together, until its recordings in all lie within `recordings`
  and number at least one. Each component's kind is drawn by the weights of `kinds`, its entry point
  uniformly among `entry_points`, and each of its settings from its box: uniformly on a linear box,
  log-uniformly on a log box, a fixed box's value, and an exponential's sign uniformly among a
  choice's. Each recording's length is drawn uniformly from the grid of lengths, each recording its
  own. Last, each variable is kept with its chance in `keep`, independently, a design at a time: a
  variable kept at 1 is recorded in every design and draws nothing, and each one kept below 1 is
  drawn after the lengths, in the channels' order, one uniform number a design, and kept where the
  number is under its chance. So a family whose every variable is kept at 1 draws, bit for bit, the
  designs a family of one variable draws; and the subsets a family can draw
  (`experiments.drawn_subsets`) each hold every variable kept at 1: a family that keeps the position
  at 1 and the open probability at 0.5 draws the two together and the position alone, never the open
  probability alone. The draw reads the generator it is handed and no other, in a fixed order, so
  the same generator in the same state gives the same designs, bit for bit, and torch's own
  generators are left as they were.
- **The grid of lengths** (`length_grid`). The statistics are computed in batches of one length, so
  a drawn recording takes one of 16 lengths (`LENGTH_GRID_SIZE`) spread over the family's `length`,
  its two ends among them, log-spaced on a log box and evenly on a linear one, each rounded to a
  whole number of frames inside the box, the duplicates rounding makes taken out; a fixed length is
  a grid of one. The development family's, 1 to 10 s at frames of 1 ms, is 1,000 frames times
  10^(i/15), i from 0 to 15: 1,000, 1,166, 1,359 and so on to 8,577 and 10,000 frames. An
  observation's recording is read at its own length, wherever it lies in the box.
- **The tones** (`Designs.tones`) are what the generic set's driven numbers read of a recording's
  drive: its `sin` components, the two lowest in frequency, two at one frequency in order of entry
  point. A component of another kind is no tone, and a sine past the two lowest is told by its tag
  alone. They are given in hertz, as the experiment gives them; the statistics read them in cycles
  per unit of the cell's time (31.64 Hz is 0.03164 a millisecond).
- **The tags** (`tag_features`) are what the network reads of a recording's condition, a tag a
  component: its kind, one-hot over the family's kinds; its entry point, one-hot over the family's;
  each of its settings placed in [0, 1] by its box in the family, from the box's low end to its high
  one, in the log on a log box, 0.5 for a fixed setting and 0 past its kind's settings; and its
  sign. An absent component's tag is all 0. A tag is its component's own, whatever the component's
  place among its condition's, so that a sum over a condition's components does not depend on their
  order. A component the family could not draw, of a kind it does not draw, on an entry point it
  does not name or with a setting outside its box, is refused.

`tests/test_design_draws.py` tests each law at a fixed seed: the counts against their exact law,
the kinds against their weights, the settings, in the log on a log box, and the lengths on their
grid.

### What an inference warns of

An inference from bench recordings ([sets infer](command-line.md#sets-infer)) reads each recording
against the recordings the set posterior was trained on, and warns of one that lies outside them,
on stderr, by its number among those given and its file, naming what flags it. The warning is never
a stop: the inference runs and writes its records all the same, and its samples given that recording
are an extrapolation. Three things flag a recording
([The set encoder](science.md#the-set-encoder) gives the reasons and the shares measured):

- **Its element lies far from the training's**: its squared distance, with its threshold, the
  99.9th percentile of the validation set's.
- **Its numbers lie past the scaling's range**: how far, in widths of that range, with its threshold.
- **A number lies past the full range the training read, by any amount**: each such number by its
  name and its statistic set (the offset and the log scale by theirs), for a posterior of several
  variables the variable it is of (`the offset of p`) or the pair (`x-p`), the recording's value and the
  least and largest the training read, to nine digits, the first five named in the warning and every
  one in the record. A number whose flag is down for the recording, such as a spontaneous
  recording's gain at a tone, is not read; one whose flag is up and that the training never read
  with its flag up is flagged, the warning saying the training never read it.

Each recording's reading is kept in the inference's `results.recordings`: its distance and its
excursion with their thresholds, `past_range`, the list of its numbers past the range (each with
`name`, `set`, `value`, `lo` and `hi`, and for a posterior of several variables `variable`), and
`outside`, whether any of the three flags it.
`results.in_distribution_checked` says whether the first two were read: a posterior whose training
could fit no element spread reads the range alone, says so once in a warning, and keeps `None` for
the distance and the excursion. A set posterior written before it kept the range its training read
is refused, naming its record's older format: retrain it.
