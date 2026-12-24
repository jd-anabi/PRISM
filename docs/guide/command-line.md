# The command-line tool

Checked against commit 752323ee.

`python -m core <subcommand> [<mode>] <flags>` is PRISM's command-line tool (`core.tool`). It takes
flags only and never prompts, so a run can be written down and repeated. This page lists every
subcommand, mode and flag: the conventions and the shared flag groups first, then one section per
command, in the order `python -m core --help` lists them, then worked examples. Where a command's
`--help` states a flag's default, it ends the flag's help with a `(default ...)` clause, and the
flag's entry here ends with the same clause. The examples are run from the repository root, as
[Launching PRISM](getting-started.md#launching-prism) explains. They name the typed 3D hair-bundle model,
which PRISM does not ship: import its folder in the window first ([Importing a
model](recordings.md#importing-a-model)), or name a model of your own, its files and its experiment. The
tool itself imports no model and types none.

## Conventions

- **References.** Wherever a flag or an `artifacts` mode asks for a record (`--prior`,
  `--posterior`, `--observation`, `<ref>`), it takes the record's name or its bare id,
  as [The artifact store](getting-started.md#the-artifact-store) describes. That section also says
  what a record holds and what the kinds, names and ids are, and
  [Inputs and records](getting-started.md#inputs-and-records) says where each run saves.
- **A prior and a posterior are held to their model.** Wherever a command loads one, it is refused, under
  the flag that named it, once the model of that name has other equations, constants or drives than it was
  made with, an average's trainings with it; the refusal says what differs and where the record keeps the
  file it was made with. In other units it is refused too, and the line ends at the message, as the tool
  has no units flag. What counts as a change is in [What a record
  keeps](getting-started.md#what-a-record-keeps).
- **Run plans.** The window fills the settings of every step from a plan file
  ([Run plans](recordings.md#run-plans)); the tool reads none, and takes the same settings as flags of
  `prior` and the `sets` modes, all but typed units, which have none (the tool reads the model's units
  file).
  The key a plan adds to the refusal registry, `plan`, maps to no flag in the tool's table, so a
  refusal that names it is the window's and never the tool's.
- **Experiment files.** The [sets](#sets) family reads one, named by its name with `--experiment`,
  or with `--design` for the design `sets sbc` calibrates at and `sets ppc` and `sets step` check at: the file of that name, with `.json`, in
  the model's `experiments/` folder ([The experiment file](recordings.md#the-experiment-file)). The three
  designs of the pass rule need no file: they are made from the posterior's own experiment
  ([sets pass-rule](#sets-pass-rule)). So
  `experiment`, the key of an experiment file's refusals and of what a model cannot take of one,
  maps to `--experiment` in the tool's table, and `design`, the key of a design's, to `--design`.
  The [identifiability](#identifiability) family reads one the same way: `identifiability rough` its
  experiment with `--experiment`, and `identifiability map` and `identifiability report` each design
  with `--design`. No other subcommand takes an experiment.
- **What goes where.** The tool's own framing lines (`[cfg]`, `[prism]`, `[smoke]`, and the `artifacts`
  family's listings and reports) are prints on stdout. They
  are not records, so no `log.txt` holds them. A stage's messages are records: information goes to
  stdout as the bare message, and warnings and errors go to stderr with the prefix `warning: ` or
  `error: ` (`core.tool.logging_console`); the record the run writes keeps them all in its
  `log.txt`. A library's logging records go to stderr whatever their level
  (`core.tool._library_record_sink`), but a library's own prints still reach stdout, and no log
  keeps them. A Python warning prints in
  Python's own form on stderr, and the run's `log.txt` keeps it too. Refusals and usage errors go to stderr
  ([Exit codes](#exit-codes)).
- **The parameter order is printed on every run.** Every command that builds a configuration opens
  with its `[cfg]` lines: the model and the device, the [sets](#sets) and
  [identifiability](#identifiability) modes with `mode=SETS`, the
  kind of observation they read, between them; the bounds file; then the ND order and the rescale
  order. The simulators bind parameter columns by
  position, so a bounds file whose order differs from the one a command assumes mis-binds values
  with no error and no crash. The printed order, beside the bounds path, is the only place that
  difference shows.
- **Defaults stay with their stage.** A value flag is forwarded only when it is given
  (`core.tool.config_args.knobs`), so the stage's own default applies: the one `core/config.py` or
  the stage's signature holds, which is the one each entry below states. The exceptions are
  `sets train --seed`, `sets timing --seed` and `sets round --seed`: when none is given the tool draws
  a seed and passes it, so the record names the seed it ran with (a resumed training or round takes
  its own instead). Such a run is therefore not reproduced from its command line alone: the seed it drew
  is recorded in its manifest, to be given back with `--seed`.
  `--budget-minutes` of `sets train` and `sets timing` is the one value the tool converts: it is
  given in minutes and handed to the trainer in seconds; the tool refuses a budget that is not a
  finite number of minutes above 0 itself, in the minutes typed. `sets smoke` is the other way
  round: its defaults are its own small sizes, which it always passes.
- **Flags in full.** argparse accepts an unambiguous prefix of a long flag on `prior` and the
  `artifacts` modes; the `sets` and `identifiability` modes refuse abbreviations so that a flag typed
  from habit cannot silently set a longer one. This page always writes flags in full.
- **`--help` costs nothing.** It builds the parser only, which imports no torch, so it answers at
  once and needs no graphics card. A command imports its heavy modules after its flags parse.

## Shared flags

Three groups of flags mean the same on every command that takes them. Each command's section lists them again,
briefly, with the default its own `--help` states; a fourth section says how a training is kept.

### Configuration flags

Taken by `prior`, the `sets` modes and the `identifiability` modes
(`core.tool.config_args.add_config_flags`). `sets smoke` takes all three too, and needs
`--model` as well as `--bounds`, with its `--experiment` ([sets smoke](#sets-smoke)). `artifacts` takes
none of them.

- `--bounds PATH` — required. The bounds file declares which parameters are inferred, in what order
  and over what box. What a command loads
  is checked against it before anything is spent
  ([The artifact store](architecture.md#the-artifact-store) lists every check each loader makes).
- `--model NAME` — the model. Without it, the model folder the bounds file is in, upper-cased: a
  file in `Models/hairbundlegatingspring3d/bounds/` gives HAIRBUNDLEGATINGSPRING3D, the folder above
  `bounds/`, and a file in a folder of any other name, such as `elsewhere/duffing/`, gives that
  folder's, DUFFING. A name that is no registered model of one's own with at least one ND parameter is
  refused (`core.tool.config_args.make_cfg`); a model of one's own whose drives enter at its entry
  points is taken.
- `--device auto|cpu|cuda` — where the run computes. `auto`, the default, takes a CUDA card of
  compute capability 8.0 or above, else Apple's MPS, else the CPU; `cpu` forces the CPU; `cuda`
  requires the card and is refused `(--device)` when it is absent or below 8.0
  (`core.config.detect_device`). The device sets the hardware batch, 2,048 rows on a CUDA card and 64
  elsewhere.

### Naming flags

Taken by every command that writes a record except `sets smoke`, which names nothing: `prior`, the
other `sets` modes and the `identifiability` modes.

- `--name NAME` — names the record the command writes; `''`, the default, leaves it unnamed. A taken
  name is refused when the stage starts, before anything is spent. `sets infer` names only its
  inference.
  What a name may hold is in
  [The artifact store](getting-started.md#the-artifact-store).
- `--note TEXT` — free text recorded in the record's manifest; `''`, the default, means no note. It
  must be one line of at most 200 characters (`core.refusals.NOTE_MAX_CHARS`), checked once, before
  the command does anything else (`core.tool.main`): a longer or multi-line note is refused
  `(--note)`, never trimmed.

### Kept trainings

No command keeps a simulation cache: the earlier design's training kept one, committed batch by batch,
and the flags of its resume policy went with the commands that trained it
([Commands that are gone](#commands-that-are-gone)).

`sets train` keeps its trainings after every pass, with no simulation cache,
since it draws its rows fresh every pass: a record of the kind `fit`, which `artifacts list fit`
lists with the posterior it is for, the passes saved and its state; [sets train](#sets-train) says
how it resumes one. Once the posterior is written, the kept training is removed. No command resumes
a kept training an earlier PRISM made; `artifacts rm fit <id>` removes one by hand, and refuses one
a process is training.

### Acceptance flags

A posterior that a narrowing round (`sets round`) trained is valid only near the observation its
region was drawn around, so the tool refuses to load one unless told to, and `sets infer` and
`sets ppc` refuse to run one on any other observation unless
told to. These two flags are the only ways past those two refusals: `--accept-truncated` answers the load
refusal (`core.SBI.set_records.load_set_posterior`), and `--accept-other-observation` the other. They map one
to one onto `core.artifacts.Accept`, and each use is recorded in what the run writes
([The artifact store](getting-started.md#the-artifact-store)). A narrowing round drawn from a
narrowed parent around another observation is refused outright ([sets round](#sets-round)), and so
are recordings of another design than a narrowed set posterior's round, whatever is given.

- `--accept-truncated` — load a non-amortized (narrowed) posterior. Taken by `sets infer`,
  `sets sbc`, `sets ppc`, `sets pass-rule`, `sets step`, `sets input-use`, `sets round`,
  `identifiability report` and `identifiability map`, the modes that load a set posterior, and by
  `sets average`, to average the narrowed trainings of one narrowing round.
- `--accept-other-observation` — `sets infer` and `sets ppc`: run a narrowed posterior on
  an observation other than its region's. A simulated inference always needs it for a narrowed
  posterior: re-simulating a cell draws new noise, so the observation can never be the region's own.

## Environment variables

The tool reads no environment variable itself; every setting is a flag. PRISM reads three, and
`python -m core --help` names them:

| variable | what it sets | when it is read |
|---|---|---|
| `PRISM_RESOURCES` | the inputs root | see [Inputs and records](getting-started.md#inputs-and-records) |
| `PRISM_ARTIFACTS` | the records root | see [Inputs and records](getting-started.md#inputs-and-records); the tool resolves it once, when a command starts, except for `sets smoke`, which uses another root |
| `PRISM_VRAM_CEILING_GIB` | the GiB one simulation batch may plan to hold on the card; 0 or unset is automatic; in the window, a number here takes precedence over the memory limit kept in Settings; a value that is no number (a word, an infinity, NaN, or more GiB than can be counted in bytes) is ignored, with a warning | afresh for every batch plan |

The last is read by the memory planner (`core.SBI.memory`), never by the tool, and is
deliberately not a flag: it changes how a batch is planned in memory, never the rows it produces.
The window keeps it in Settings (This computer); in a run of the tool only the variable sets it.
[The inference settings](window.md#the-inference-settings) says what the ceiling buys and how to
size it.

Two more are set rather than read as settings:

- `KMP_DUPLICATE_LIB_OK` is set to `TRUE` by the tool's entry module, `core.__main__`, before torch
  is imported, unless it is already set; [Launching PRISM](getting-started.md#launching-prism) says
  why.
- `PYTORCH_CUDA_ALLOC_CONF` is given an allocator policy by `core.config` when it is imported
  (`roundup_power2_divisions:8,garbage_collection_threshold:0.6`), which lets the card's memory be
  reused and reclaimed from batch to batch. A value you export wins.

## Exit codes

`core.tool.main` returns one of four codes, and `core.__main__` exits with it:

| code | meaning |
|---|---|
| `0` | success, or `--help` |
| `1` | a refusal, or a bug |
| `2` | a usage error |
| `130` | Ctrl-C |

- **0.** A command that finished. A result the command judged is not a failure: a calibration whose
  verdict is FAIL and an empty `artifacts list` both exit 0.
- **2, a usage error.** Most are argparse's own: an unknown subcommand, mode or flag, a missing
  required flag, a value that is not one of the choices or does not parse. argparse prints a
  usage line, then
  `python -m core [<command>]: error: <message>`. A flag combination that only the built
  configuration can judge is a usage error too (`core.tool.config_args.UsageError`), printed as
  `prism <subcommand>: usage: <message>`: the forms of `--experiment`, `--design`, `--set` and
  `--recording` in [sets](#sets).
- **1, a refusal.** A refusal prints one line, `prism <subcommand>: refused: <message> (<flag>)`,
  ending with the flag that answers it, for example `(--n-samples)` (`core.tool.fields.FLAG`). A missing
  or blank `--bounds` or `--cell` file is such a refusal, and names its flag
  (`core.refusals.require_file`), once the model is known, and so is a line of a text bounds file's three
  sections that is not a parameter with its two limits, named by its number, ending `(--bounds)`
  (`core.Helpers.file_manager.parse_bounds_file`), whatever is wrong in a JSON one, named by its
  place (`core.Helpers.input_files`), and a bounds or cell file whose name stands in both formats
  ([Input files](recordings.md#input-files)). Without `--model`, the model is read from
  the file's folder: the one above `bounds/` for a file in a model's `Models/<model>/bounds/`, else
  its parent. So a `--bounds` that is blank or outside a folder named for a model is refused first
  as an unsupported model, ending `(--model)`; one in a folder named for a model, such as
  `elsewhere/duffing/`, is read as that model's, as `--model` says above. A refusal that carries no
  flag ends at the message: a record
  reference that resolves to nothing (`--prior`, `--posterior`, `--observation`, or an `artifacts`
  mode's `<ref>`), a units file that is missing, that cannot be read, or that stands as both
  `units.json` and `units.txt` (the tool has no
  units flag), and a rule two settings answer together. The posterior refusals of
  [sets infer](#sets-infer) and [sets average](#sets-average) end `(--posterior)`, a reference that
  resolves to nothing among them. A kept training that cannot be resumed for a reason no setting of the command
  answers (its code, a constant or a library changed; [sets train](#sets-train)) is refused ending
  `(--resume-fit)`, the flag that named it. An error raised as a plain `ValueError` prints
  `prism <subcommand>: refused: <error class>: <message> [raised at <file>:<line>]`, and so does a
  missing file that no check covers. Anything else is a bug: the traceback, then
  `prism <subcommand>: *** FAILED ***`. An `artifacts sweep` that could not read or remove something
  exits 1 too.
- **130, Ctrl-C.** `prism <subcommand>: interrupted: ` and advice for what was cut short: the
  `interrupt_note` each command's parser sets (`core.tool.prior`, `core.tool.browse`,
  `core.tool.sets`, `core.tool.identifiability`). A command that set none would get the plain
  advice (`core.tool.INTERRUPT_NOTE`): that the record being written is written only once it is
  whole, so nothing was kept; nothing resumes it, and the same command starts it again.
  - `prior`: a prior's record is written only once the prior is whole, so nothing was kept; nothing
    resumes a build, and the same command starts it again;
  - the `artifacts` modes: they keep no batches and nothing resumes them, and `artifacts list` shows
    the store as the interrupted command left it ([artifacts](#artifacts));
  - `sets train`: the posterior is written only when the training finishes; if a `[fit]` line said
    the training is kept as fit `<id>`, the same command with `--resume-fit <id>` continues it from
    its last saved pass, and otherwise nothing was kept and the same command starts it again;
  - `sets average`: an average of set posteriors writes its record only once it is whole, so nothing
    was kept, and the same command starts it again;
  - `sets round`: a narrowing round writes its posterior only when it finishes; if a `[fit]` line
    said the round is kept as fit `<id>`, the same command with `--resume-fit <id>` continues it from
    its last saved pass, in the region its rows were drawn in, a round of an average going on to the
    trainings after it and the average, and otherwise nothing was kept and the same command starts it
    again, drawing the same region; a round of an average stopped between two of its trainings keeps
    those finished, and the same command with `--continue-after <id>`, the last finished, and without
    `--seed`, trains the rest in the region they were drawn in and writes the average;
  - `sets infer`: the observation's record is written and then the inference's, each only once it
    is whole, so a stop between the two leaves the observation alone: `artifacts list observation`
    shows it, newest first, and `artifacts rm observation <id>` removes it; the same command starts
    the inference again;
  - `sets sbc`: the calibration writes its record only once it is whole, so nothing was kept, and
    the same command starts it again;
  - `sets ppc`: the predictive check writes its record only once it is whole, so nothing was kept,
    and the same command starts it again;
  - `sets pass-rule`: each check's record is written as the check finishes, and the rule's own only
    once every design is checked, so the checks it finished are kept and its own record is not:
    the `[sets]` lines above name each as it was written, and `artifacts list calibration` shows
    them, newest first; the same command runs the rule again, every check with it;
  - `sets step` and `sets input-use`: each check writes its record only once it is whole, so nothing
    was kept, and the same command starts it again;
  - `sets timing`: it keeps no training and writes its record only once it is whole, so nothing was
    kept, and the same command starts it again;
  - `sets smoke`: each stage's records are written as the stage ends, in the store its `[smoke]` line
    names; the stage stopped kept nothing of its own, but a training or a round stopped after a saved
    pass is kept, as a `[fit]` line says; nothing resumes the card test, and the same command runs it
    again, in a fresh store unless `--store-root` names one;
  - `identifiability report`, `identifiability map` and `identifiability rough`: each writes its
    record only once it is whole, so nothing was kept, and the same command starts it again.

## prior

Builds the stability-screened prior of a typed model of one's own, one whose drives enter at its
entry points, over a bounds file of its own folder: a global census of the box, a random walk inside
the box that densifies the stable set the census found, then a Gaussian mixture fitted to the
accepted sets, with as many components as HDBSCAN finds clusters among them (one when it finds
none). Each candidate is screened on the model's own kernel, the fused simulator a training on sets
of recordings simulates with, on the card or its processor copy, each parameter under its own name,
whatever order the file lists them in. The record marks that screen, and a set training takes a
prior only with that mark. No built-in model's prior is built here.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--experiment NAME` — the experiment the prior is for, by its name, as [sets](#sets) reads one: its frame interval gives the screen the step a training on it takes. The record says the interval, and a training at another warns of it, as a training does of frames too coarse for the model's longest time scale; and without it a refusal of a time scale too long for the frames says that it was not given (default none: frames of 1 ms).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--num-iterations N` — rounds of the global census; each round screens its candidates over the whole stability duration, so rounds cost time (default 50).
- `--sweep-batch N` — candidate parameter sets per round; 0 = automatic, the hardware batch (default 0).
- `--max-sets N` — accepted sets at which the random walk stops: the point cloud the prior is fitted to (default 175000).
- `--walk-step X` — the random walk's step, in the parameters' own units: one absolute size for every parameter, not a fraction of its range (default 0.01).
- `--stability-units X` — ND time units a candidate must stay bounded for (default 1000).
- `--min-cluster-size N` — HDBSCAN's minimum cluster size (default 50).
- `--min-samples N` — HDBSCAN's min_samples: the neighbours a point needs to count as a cluster core; larger declares more points noise (default 10).

Several of these change the prior rather than the time it takes:
[Settings that are not speed dials](window.md#settings-that-are-not-speed-dials).

**Writes** one prior record and prints `[prism] prior <name>__<id>  <path>`. `sets train --prior`,
`sets timing --prior`, `sets round --prior` and `sets smoke --prior` load it by name or id. On the
way it logs the two stages' counts, `[prior] stability sweep: kept <n> of <m> candidates over <steps> steps` and
`[prior] fill: kept <n> new sets from <m> steps (<a> outside the box, <b> unstable); <total> sets in all`,
both also in the record's `log.txt`
([The prior](science.md#the-prior) says what they mean).

**Refuses**, before the sweep starts, a taken name, a model that is not a typed model of one's own
`(--model)`, a bounds file of another model's folder, one that does not name the model's parameters
or one whose time scale is too long to simulate at the experiment's frames `(--bounds)`, and any
setting out of range, naming its flag: a count below 1, a `--min-cluster-size` below 2, a negative
`--sweep-batch`, a `--walk-step` or `--stability-units` that is not positive, and a
`--stability-units` that holds no fine step or more fine steps than the kernel counts exactly. On a
box that declares a temperature in place of the force scale it refuses, there too, units that name
no force unit or no length unit, which the force scale is derived with; the line ends at the
message, as the tool has no units flag.

**Exit codes** as in [Exit codes](#exit-codes).

## sets

Training, inferring on and checking sets of recordings, each made under one of an experiment's
conditions or under none ([The experiment file](recordings.md#the-experiment-file)). `train` trains
a set posterior on a prior, over the recordings the experiment's family draws, or several in turn,
each from its own seed, and averages them; `average` averages
several such trainings of one design into one posterior that draws from each in turn; `infer` draws
from one given bench recordings, or given a cell simulated at a design; `sbc` calibrates one at a design, the recordings an experiment
gives, on observations simulated there; `ppc` checks one's draws against observations by statistics a person
can read, at a design or on one observation `infer` wrote; `pass-rule` judges one by the pass rule, a
calibration and a predictive check at each of its designs, and how far it narrowed its parameters at
the one that is judged at;
`step` checks whether one reads
observations simulated at half the step as it reads them at the step, at a design; `input-use`
reads how far one's loss rises when each part of the input its encoder reads is replaced by its
mean; `round` narrows one at an observation `infer` wrote, training a posterior as `train`
does, on rows drawn from its prior inside a region along its own principal axes, at that
observation's design; `timing` times a short training, its preparation, one pass and that pass's
validation, and estimates the training's length up to its cap, keeping no training; and `smoke`
runs the whole route end to end at small sizes on the card.
`train`, `timing` and `infer` name the experiment by its name (`--experiment NAME`), and `sbc`, `ppc`,
`step` and `infer` beside `--cell` their design (`--design NAME`): the file `NAME.json` in the model's
`experiments/` folder, read when the command runs; or `bench/NAME` (`bench\NAME` alike), the file
`NAME.json` in its `experiments/bench/` folder, where a bench experiment written from a table of bench
recordings stands ([The bench experiment](recordings.md#the-bench-experiment)). A name with any other
folder in it is a usage error. Three names of a design need no file: `spontaneous-pair`, `bench` and
`largest` are the sets the pass rule checks a posterior on, made from the experiment it was trained
for ([sets pass-rule](#sets-pass-rule)). A design of any other name is the file of that name when it
records the posterior's channels, and else the one twin named after it, `NAME-*.json`, that does. The
eleven say `mode=SETS` on their `[cfg]` line. Each
mode is a parser of its own, and none takes an abbreviated flag. The window's steps run the same
stages: the Training step `train` and `average`; the Checks step `pass-rule`, which runs `sbc` and
`ppc` at each design, `step`, `input-use`, `timing` and, as its card test, `smoke`; the Inference
step `infer`, and `ppc` of the observation it wrote; the Narrowing round step `round`
([The inference settings](window.md#the-inference-settings) maps each control to its flag). Only the
command line runs `sbc` or `ppc` at a design alone, and `sbc --half-step`.

The family is made for a model of one's own whose drives enter at its entry points, as the typed 3D
model's do ([The typed 3D hair-bundle model](recordings.md#the-typed-3d-hair-bundle-model)), which every other command
but [prior](#prior) refuses `(--model)`. Its prior is the one [prior](#prior) builds for the model on
its own kernel, over a bounds file of its own folder, each parameter under its own name; a prior an
earlier PRISM made, without the mark of that screen, is refused `(--prior)`. The prior's model is
named in the training's kept fit and in the set posterior's record. The route, run from the
repository root (the first line builds the prior and prints its id; the second takes it by name or
by that id):

```bash
python -m core prior --model HAIRBUNDLEGATINGSPRING3D --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --name tier1_prior
python -m core sets train --model HAIRBUNDLEGATINGSPRING3D --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --prior tier1_prior --experiment development
```

### sets train

Trains a set posterior (`core.SBI.set_average.train_averaged_sets`, which hands one training to
`core.SBI.set_training.train_sets`): its rows drawn fresh every pass from the experiment's family,
simulated on the card, each a set of recordings read by the set encoder, from the chosen statistic
sets and, unless `--no-learned`, the learned part. With `--trainings K`, K such trainings are trained
in turn, each from its own seed, and then averaged into one posterior, as
[sets average](#sets-average) averages them. It runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the training needs the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--prior REF` — required: the prior to train on, by name or id.
- `--experiment NAME` — required: the experiment whose family the rows are drawn from, by its name.
- `--set NAME[=PART,...]` — a statistic set to read: its name alone for the whole set, or followed by `=` and the numbers or groups chosen from it, separated by commas, such as `generic=spectrum,peak`; repeatable, once a set. The generic set's numbers of a recording are its own; today's features' are not: they depend on the recordings reduced beside them, so a training that reads `features` reads at inference numbers that depend on the recordings given with each. The between set reads pairs of variables, so an experiment of one variable refuses it, under the sets (default the generic set, whole, and for an experiment of several variables the between set beside it).
- `--no-learned` — read the statistic sets alone, not the learned part, which reads each recording's frames and spectrogram.
- `--seed N` — the seed the rows and the networks are drawn from; without it the tool draws one and passes it, so that the record names it, and the run is not reproduced from its command line alone (default none: one is drawn and recorded, or a resumed training's own).
- `--budget-minutes X` — the training's wall-clock budget, in minutes; the tool refuses one that is not a finite number of minutes above 0, in the minutes typed, and hands the trainer seconds (default 360).
- `--pass-rows N` — the rows of a training pass (default 32768).
- `--validation-rows N` — the rows of the validation, drawn once (default 4096).
- `--batch-frames N` — the most frames a training batch holds (default measured on the card, or a resumed training's own).
- `--call-frames N` — the most frames a simulation call holds, the rows of many training batches simulated at once (default measured on the card, or a resumed training's own).
- `--max-passes N` — the most training passes (default 1000).
- `--trainings N` — the trainings trained in turn and averaged, one to eight; with more than one, each is trained from its own seed, the `--seed` given, or without it one seed drawn, and the seeds after it, one a training, and is named `NAME_1`, `NAME_2` and so on after `--name`, unnamed when the average is (default 1).
- `--resume-fit REF` — resume the kept set training REF, by the id `artifacts list fit` prints, given the settings it was trained with; a training of an average is resumed with the average's `--trainings`, or with none, which takes the average's count from the kept training's record, and goes on to the trainings after it and the average (default a new training).
- `--continue-after REF` — continue an average stopped between two of its trainings after the last one finished, by its name or id, given the settings it was trained with: the trainings left are trained from the average's seeds and under its names, then the average is written; never beside `--resume-fit` (default a new training).

The sizes it falls back to are the set trainer's own (`core.SBI.set_training`: `PASS_ROWS`,
`VALIDATION_ROWS`, `MAX_PASSES`), and the window's Training step opens at the same, with a time of
6 hours for each training, at three trainings to average where the tool's `--trainings` falls back
to one. In December 2026 single trainings of the development experiment at these sizes missed the
pass rule at two seeds of three, and averages of three passed it
([The pass rule](science.md#the-pass-rule)).

**Writes** a set posterior, a record of the kind `posterior` whose mode is `sets`, its parent the
prior, and prints `[prism] posterior <name>__<id>  <path>`. `sets infer` and the other `sets` modes
load it with the loader of set posteriors. Its
fit is kept after every pass as a record of the kind `fit` (`artifacts list fit`), removed once the
posterior is written. After a Ctrl-C, a crash or a power cut, the same command with
`--resume-fit <id>` continues it from its last saved pass; without `--seed`, the tool takes the
kept training's own, since a resume on another seed is refused. The model's file and its units file have
to be, byte for byte, those it was begun with: put the copies its record keeps back in the model's folder
where they are not. The tool reads the units file of the model's folder alone, so a training begun in the
window with a units file chosen elsewhere is resumed in the window.

With `--trainings K` above one it writes each training's posterior as it finishes, each holding
its place in the average (`averaging` in its record's configuration: the average's name, the count,
its number, every training's seed, the ids of those finished before it, every training's name and
the name asked for), and then the average,
as [sets average](#sets-average) writes one; it prints a `[sets]` line before each training, naming
its number, the count, the average and its seed, and one before the average, then a
`[prism] posterior` line for each training and the average's last. Every name is checked before the
first training, the average's first. A stop during a training that saved a pass keeps it, and the
same command with `--resume-fit <id>` (without `--seed`, or with that training's own) resumes it and
goes on to the trainings after it and the average, with the same seeds and names as a run that
never stopped. A stop between two trainings, or while they are averaged, keeps those finished and
no training: the same command with `--continue-after <ref>`, the last finished, and without
`--seed`, trains the rest and writes the average.

**Refuses**, before anything is loaded, a `--budget-minutes` that is not a finite number of
minutes above 0, in the minutes typed `(--budget-minutes)`. Then, before anything is spent: a prior
that is not there or does not match `--bounds`: one made for another model, for this one with other
equations, or over other parameters, another order of them, other ends or another log box, naming what
differs `(--prior)`; an experiment file that is not there or that the experiment's reader
refuses `(--experiment)`; a device that is not the card `(--device)`; a `--seed` out of range
`(--seed)`; a knob that is not a number of its kind, naming its flag (`--pass-rows`,
`--validation-rows`, `--batch-frames`, `--call-frames` and `--max-passes`); a statistic set
or a number of one this version does not know, or the between set for an experiment of one
variable `(--set)`; a choice with nothing to read, no
statistic set's numbers and no learned part `(--no-learned)`; a model that is not one of one's own
`(--model)`; an experiment the training cannot take `(--experiment)`: of another model, one whose
drives are given in several units, since every amplitude is drawn from one range, or whose
family's shortest recording is too short for the readers chosen, or whose
longest the simulator's fine-step guard does not let run, or lets run at too few of the box's time
scales; a box whose parameters are not the model's `(--bounds)`; a taken name; and a kept training
that is not there, cannot be resumed or was trained otherwise `(--resume-fit)`. Then, once the card
is measured and before any row is drawn to train on, a memory limit that leaves no room for a
training batch of the family's longest row `(--device)`.

For an average, before anything is loaded, a `--trainings` that is not a whole number from 1 to 8
`(--trainings)`. Before the first training: a taken name of the average's or of any of its
trainings `(--name)`; a `--seed` whose later seeds run past the range `(--seed)`; and a resume or
a continuation that cannot be made. A kept training of an average resumed with a `--trainings`
other than the average's (none takes the average's) `(--trainings)`, with a `--seed` other than its own `(--seed)` or a `--name` other
than the one its average was asked for `(--name)`; and, ending `(--resume-fit)`, a kept training of its own resumed
with more than one training, a kept training of a narrowing round of an average (resumed with
[sets round](#sets-round)), or one whose earlier training is no longer in the store or no longer
reads. Ending `(--continue-after)`: a `--continue-after` beside `--resume-fit`; a posterior that is
not there, that is a training of its own or of a narrowing round of an average (continued with
[sets round](#sets-round)), whose average is written already, that no longer reads (each read as
[sets infer](#sets-infer) reads its `--posterior`, before anything is trained), whose earlier
training is gone or no longer reads, a later training of whose average is finished (continue after
that one), or whose next training is kept (resume that one); and settings other than those it was
trained with: the prior, the experiment (its name, and its file as the record's digest of it
holds it), the statistic sets, the learned part, `--pass-rows`, `--validation-rows`, `--max-passes`
and `--budget-minutes`. And a `--trainings` other than the average's `(--trainings)`, a `--seed`
other than the next training's `(--seed)` and a `--name` other than the one the average was asked
for `(--name)`.

**Usage errors**: an `--experiment` with a folder in it, and a `--set` with no name, or with an `=`
and an empty part.

**Exit codes** as in [Exit codes](#exit-codes).

### sets average

Averages several set trainings of one design into one posterior (`core.SBI.set_average.average_sets`):
each draw comes from one member, chosen at random with equal chance, and the average's density is the
members' densities averaged ([An averaged set posterior](science.md#an-averaged-set-posterior)). The
members are two to eight set posteriors `sets train` wrote on one prior and one experiment, reading
the same statistic sets and the same encoder and flow shapes, each trained from its own seed, or
the trainings of one narrowing round of an average, each narrowed in its one region; the first one
named sets the coordinates the average draws in. Nothing is simulated or trained, and the
card is not needed: the members are read on the device given.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the members are read onto it (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: a set posterior to average, by name or id, one `sets train` wrote over this bounds file; given once a member, two to eight times, in the order the record keeps.
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags); needed to average the trainings of a narrowing round, each narrowed, and named in the average's record.

**Writes** a set posterior of its own: a record of the kind `posterior` whose mode is `sets`, amortized
and not narrowed, its conditioning the members' and its box and z-scoring the first member's; of
narrowed members, given `--accept-truncated`, a narrowed average, its `truncation` the members'
region, its parents the parent posterior and the observation beside the prior and the members, its
training the first member's `round` and `accepted`, and `accepted: ["truncated"]` among its
`averaged`, the consent its members were averaged under; it loads only with `--accept-truncated`. Its
training holds `averaged`: the members in the order given, each its id, its name, the digest of its
file of states and the mean and spread it z-scores by; and `batch_frames` and `call_frames`, each the
least of the members' divided by their count, since every recording a check reads is read by every
member's encoder. Its parents are the prior and the members, `member_1` to `member_K` in their order,
so `artifacts rm` refuses to remove a member while an average names it. It holds no file of its own:
the members' networks are read from their own records. It prints a `[sets]` line naming the members,
one giving the sizes, then `[prism] posterior <name>__<id>  <path>`. The average is read by name or
id wherever a set posterior is: `sets infer`, `sets sbc`, `sets ppc`, `sets pass-rule` and
`sets step` take it as `--posterior`. `sets input-use` reads it member by member, since the use of each
part of the input measures what one network reads: each member on the same rows, its loss and its
rises recorded by its place and its id. `sets round` narrows it into as many narrowed
trainings as it has members, averaged. An average whose member was removed by hand, or whose
member's file of states changed, is refused when it is read, naming the member.

**Refuses**, before anything is written, each ending `(--posterior)` but one: fewer than two
posteriors or more than eight; then, from each member's record before any of its files is read, one
that is not there, one named twice (by its name and its id, say), one that is not a set posterior and
an average; then, from the records, a narrowed member beside amortized ones, or an amortized one beside
narrowed ones, and narrowed members of different regions or observations, naming the first that
differs (members narrowed in one region around two records of the same recordings among them, since
the average's record names one observation, every member's own); then narrowed members without
`--accept-truncated`, naming the observation their region was drawn around `(--accept-truncated)`;
then
each member as [sets infer](#sets-infer) refuses its `--posterior` (another model or box, or files
changed since it was written); then members that are not trainings of one design, naming the first that
differs from the first member and in what: the prior it was trained from, the experiment, the
statistic sets, the learned part, the encoder's or the flow's shape, the simulator's version, the
record clock, the step divisor, the grid of lengths, the representation's width or the box. A model
that is not one of one's own is refused `(--model)`, and a taken name with no flag.

**Usage errors**: no `--posterior`.

**Exit codes** as in [Exit codes](#exit-codes).

### sets infer

Draws a set posterior's samples given bench recordings (`core.SBI.set_inference.infer_sets`), each
made under one of the experiment's conditions or under none. The recordings are read together, as
one set: a group of each length, each recording reduced at its own frame interval, with its
condition's drive at its own frame times, as a training reduces the recordings it simulates.

Or, given a cell file and a design (`--cell` and `--design`, in place of `--experiment` and
`--recording`), draws them given the cell's values simulated once at the recordings the design
gives, on the card (`core.SBI.set_inference.infer_cell_sets`): the recordings are put back in their
channels' units, written as files of the observation's record, and read and drawn from as recordings
given are, so an inference given those files reads what this one read.

A posterior trained on an experiment of several channels reads recordings of several variables, a
column a variable in each file, in the experiment's order: every channel unless `--variables` names
some, each recording recording the same ones, the variables not recorded hidden as the training hid
them ([Recording files and drive frequencies](recordings.md#recording-files-and-drive-frequencies)).

The window's Inference step is the same two forms: on "Your recordings" it writes its table's drives
as the bench experiment `bench/<observation>` ([The bench experiment](recordings.md#the-bench-experiment))
as the run starts and infers with it, as `--experiment bench/<observation>` with a `--recording` a
file would, `--observation-name` its "Name of the observation", which it requires; on "A simulated
cell" it is `--cell` and `--design`, the design one of the pass rule's three. Its "Variables recorded",
which stands only for a posterior of several variables, is `--variables`.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — names the inference only; see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to draw from, by name or id, one `sets train` wrote over this bounds file.
- `--experiment NAME` — with `--recording`: the experiment the recordings were made under, by its name; it must record the channels, in their order, and the frame interval the posterior was trained on.
- `--recording PATH=CONDITION[@S]` — with `--experiment`, once a recording: its file (a column a variable recorded, in the experiment's order, each in its channel's own unit: for one variable a `.npy` of one dimension or a `.csv` whose last column is read, for several a `.npy` of frames by variables or a `.csv` whose last columns are read), then `=` and the experiment's condition it was made under (`spontaneous` for none, so an experiment holding a condition of that name is refused: rename it in the experiment's file), then `@` and the seconds between its frames. The condition is read after the last `=`, and the frame interval after the `@` that follows it, so a file's name may hold either.
- `--frame-interval S` — the seconds between the frames of every recording that gives none after `@`, handed to the inference as its own and checked as a recording's is, its refusal ending `(--frame-interval)` (default none: each recording gives its own after @).
- `--variables NAME[,NAME...]` — the variables each recording records, comma-separated, in any order (a file holds them in the experiment's order), among those the posterior was trained on and a subset its training drew; with `--cell`, the variables its recordings keep (default every variable the experiment records; with --cell, a narrowed posterior's round's alone).
- `--cell PATH` — with `--design`: the cell file whose values are simulated; every parameter of the bounds file must be among them, inside its box, and a value the bounds file does not declare is warned about and left out.
- `--design NAME` — with `--cell`: the experiment whose recordings the cell is simulated at, by its name, as `sets sbc` reads one.
- `--seed N` — with `--cell`: the seed the cell's simulation draws its keys and its starts from; without it the stage draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--n-samples N` — the samples drawn from the posterior (default 1000).
- `--observation-name TEXT` — the name the observation of the recordings is written under; without it, it is unnamed.
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).
- `--accept-other-observation` — see [Acceptance flags](#acceptance-flags).

**Writes** two records and prints a line for each: the observation, under `--observation-name` or
unnamed, `[prism] observation <name>__<id>  <path>`, then `[prism] inference <name>__<id>  <path>`. The
observation's mode is `sets`, which `artifacts list observation` shows; it holds each recording's
file and its hash, its condition with its components and their settings, its variables, its frame
interval, its frames and its length, for a `.csv` the number of columns it held, and the recordings
themselves, beside the experiment's channels. The run says of each recording its frames and its
length and, for a `.csv`, which of its columns were read as which variable.
`sets ppc --observation` takes it. The inference holds the samples
and `results`: each parameter's summary, logged as `[sets] posterior summary (5 % / median / 95 %):`
and kept as `results.posterior_summary`, and each recording's reading against the recordings the
posterior was trained on, kept as `results.recordings`. A recording that lies outside them is
warned about on stderr, by its number and its file, naming what flags it, each number past the
full range the training read among them, and the inference still runs
([What an inference warns of](recordings.md#what-an-inference-warns-of)). With a narrowed posterior,
`results.accepted` lists the consents it was read under: `truncated`, and `other_observation` when
the recordings are not the observation its region was drawn around, which is warned about. Given a
cell, the observation's source is of kind `simulated` and holds the truth (`params`, `rescale`), the
cell's file and its hash (`cell`), the design's name and the hash of its text (`design`) and the
seed (`seed`); its recordings are files of its record, `recording-1.npy` and on, each a `.npy` of one
dimension for one variable and of frames by variables for several, each in its channel's unit, named
with its hash in the source; and the inference's summary
holds each parameter's `truth` beside its quantiles, printed beside them.

**Refuses**, before any recording is reduced: a posterior that is not there, is not a set
posterior, does not match `--bounds`, or was written in an older record format, without the range
its training read `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; an experiment file that is not there or
that the experiment's reader refuses, and an experiment of another model, of another count of
channels, or that records a channel, in its order, or its frame interval otherwise than the
posterior's training did, and an experiment holding a condition named `spontaneous`, which stands
for none `(--experiment)`; a variable the posterior was not trained on, named, one named twice, and
none, and variables that leave out one the family keeps in every design, naming it, a subset the
training never drew `(--variables)`; an
`--n-samples` below 1 `(--n-samples)`; a taken name; an `--observation-name` another observation
holds, or that is no name, before any recording is read `(--observation-name)`; a model that is not one of one's own
`(--model)`; and a `--frame-interval` that is not a number above 0, or more than 1 % from the
one the posterior was trained at `(--frame-interval)`. Then the recordings, each refusal naming the
recording at fault by its number among the `--recording` flags, from 1, and its file, and ending
`(--recording)`: a frame interval missing, not a number above 0, or more than 1 % from the one the
posterior was trained at; a condition the experiment does not hold, or one the family the posterior
was trained on could not draw; a recording past the most recordings, spontaneous recordings,
conditions or recordings a condition the family draws in a set, and fewer than its fewest, which names
no recording; a file that is not there, a `.csv` that holds no line of numbers, a file that cannot be
read as a trace, which says of a `.csv` whose first line is not numbers that a header line begins with
`#`, or one that holds a frame that is not a finite number; a file of another count of columns than
the variables recorded, naming both counts; and a recording of fewer than 4 frames, of fewer than 513
when the posterior reads the learned part, or longer or shorter than the family's recordings, each end
widened by 1 %. Once the recordings are reduced, before anything is drawn or written, a recording that
reduces to numbers that are not all finite, such as one holding a single value throughout, is refused
`(--recording)`. With a narrowed posterior, once the recordings are checked and before any is reduced:
recordings of another design than its round's, another count of them, or one of another condition or
another length in its place, whatever is given, naming the recording `(--recording)`; and recordings
that are not the observation its region was drawn around, by their digest, without
`--accept-other-observation` `(--accept-other-observation)`.

Given a cell, it **refuses** before anything is simulated: the posterior and `--n-samples` as above;
a device that is not the card, or no card `(--device)`; the variables as above `(--variables)`; a
`--seed` out of range `(--seed)`; a
taken name, and an `--observation-name` as above; a cell file that is not there or cannot be read,
whose values miss a parameter of the bounds file or lie off its box `(--cell)`; a design file that is
not there or that the reader refuses, and a design the posterior cannot read, as `sets sbc` refuses
one, a narrowed posterior's reading any design but its round's `(--design)`; and a cell whose time scale would take the design's longest recording past the
simulator's fine-step guard, which the set trainer holds every row to `(--cell)`. Once simulated,
before anything is read or written: a recording that is not finite `(--cell)`; and with a narrowed
posterior, a cell's recordings that are not the observation its region was drawn around, by their
digest, without `--accept-other-observation` `(--accept-other-observation)`. Once reduced, before anything is drawn or written, a recording that
reduces to numbers that are not all finite `(--cell)`.

**Usage errors**: an `--experiment` or a `--design` with a folder in it other than `bench`, and a
`--recording` with no `=`, no file or no condition, or with an `@` and no number after it; both
forms (`--cell` or `--design` beside `--experiment` or `--recording`), neither, a flag of one form
without its other, `--seed` beside recordings and `--frame-interval` beside a cell; and a
`--variables` with an empty name among its names.

**Exit codes** as in [Exit codes](#exit-codes).

### sets sbc

Calibrates a set posterior at a design (`core.SBI.set_calibration.calibrate_sets`): the recordings an
experiment gives, each its condition or none and its length, at its frame interval, the experiment's
own family block not read. Observations are simulated there on the card from truths drawn as the
training drew its rows, from the prior the posterior was trained from, each recording keeping the
variables `--variables` names and hiding the others; the posterior draws
`--n-samples` samples for each, and each parameter's coverage at 0.5, 0.8, 0.9 and 0.95 is read
against a line four binomial errors under the level, beside the floor of its spread
([Calibration at a design, and the floor](science.md#calibration-at-a-design-and-the-floor)). It
runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the observations are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to calibrate, by name or id, one `sets train` wrote over this bounds file.
- `--design NAME` — required: the experiment whose recordings are the design, by its name; `spontaneous-pair`, `bench` and `largest` are the sets [sets pass-rule](#sets-pass-rule) checks at, made from the posterior's experiment, and a file of one of those names is read only when it holds that very set. It must record the channels, in their order, and the frame interval the posterior was trained on, and each of its recordings must be one the posterior's family could draw.
- `--variables NAME[,NAME...]` — the variables each recording at the design keeps, comma-separated, in any order, among those the posterior was trained on and a subset its training drew; the others are hidden, simulated and then put to 0 as a training hides a variable its design does not keep, so the check reads the posterior as an inference given recordings of those variables alone would (default every variable the posterior was trained on, a narrowed one's round's alone).
- `--observations N` — the observations simulated at the design (default 1000).
- `--n-samples N` — the samples drawn from the posterior for each observation (default 1000); at some smaller counts, 50 or 100 among them, a calibrated posterior's own coverage lies under some levels (47/51 at 0.95 for 50), and each line there is taken under that expected coverage instead of the level.
- `--seed N` — the seed the truths, their simulation and the draws are drawn from; without it the calibration draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--half-step` — calibrate at half the step, whether the step is fine enough for what the posterior is read for: the truths are drawn once, each time scale inside the simulator's fine-step guard at half the step, simulated at half the step and then at the step, the control, and both are read and judged against the same lines in the one record; the design passes when the reading at half the step does. An observation unreadable at either step is left out of both. The guard at half the step draws again more of the shortest time scales than the training did, so a miss at half the step that the control does not share is the step's.
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `calibration`, its parents the posterior and the prior it was trained
from, and prints `[prism] calibration <name>__<id>  <path>`. Its results, in the manifest and in
`results.json`, hold `mode` `sets` and `check` `calibration`, the design's name, its whole text as the
software writes it and that text's hash, the seed and the number of samples; the observations
simulated, read and left out (one none of whose recordings is finite is left out of every coverage
and counted), with the time scales drawn again past the simulator's fine-step guard
(`time_scales_redrawn`; for a narrowed posterior, whose truths are drawn again whole inside its
region, the rows, `rows_redrawn`); for each parameter, in the box's order, its
coverage at each level with the level's line and whether it holds, its rank histogram of 20 bins,
its mean coverage error and its narrowing (its draws' spread against the rows the posterior was
trained on: the prior's, or a narrowed posterior's region's); whether the design passes, every
parameter holding at every level; the floor, the narrowing averaged over the box's parameters but
`T`, with `T`'s apart;
the flow's draws that were not finite (`non_finite_draws`: the draws, the observations they were
drawn for, and those with none finite, which are left out of every reading; each such draw is left
out of its observation's ranks and spread, warned of); and the share of the finite recordings the
in-distribution check flags, by part. The coverage table,
the floor and the verdict are logged as `[sets]` lines. A narrowed posterior is calibrated on its
region: its truths are drawn from its prior restricted to the region, at its round's design, and
`results.accepted` lists `truncated`. With `--half-step` the results are the reading at half the
step's, with `step_divisor` 2 and, beside the time scales drawn again past the guard at half the
step, those of them the guard at the step would have drawn again too
(`time_scales_redrawn_at_the_step`; `rows_redrawn_at_the_step` for a narrowed posterior); `control`
holds the control's step divisor, 1, its parameters, its verdict, its floor, its draws that were not
finite and its in-distribution shares; the record's configuration holds `half_step` true; and the
control's coverage table, floor and verdict are logged after the reading's. The record's
configuration holds the variables read, in the channels' order.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; a design of any name but the pass rule's three with no file named for it or
after it, whose file the experiment's reader refuses, or with no such file whose channels are the
posterior's or two such twins, naming the files read `(--design)`; an `--observations` or an
`--n-samples` below 1, each naming its flag;
a device that is not the card `(--device)`; a `--seed` out of range `(--seed)`; a taken name; a
model that is not one of one's own `(--model)`; a design the posterior cannot be calibrated at,
naming the recording at fault by its number in the design, from 1 `(--design)`: of another model or
of another count of channels, recording a channel, in its order, or its frame interval otherwise than
the posterior's training did, a condition the posterior's family could not draw, more or fewer recordings of a kind
than the family draws in a set, or a recording of fewer frames than the posterior reads or longer or
shorter than the family's recordings, each end widened by 1 %, and, for a narrowed posterior, a
design other than its round's, or variables named other than its round's, naming both `(--design)`; a variable the posterior was not trained on, named, one named twice, and none, and variables that leave out one the family keeps in every design, naming it, a subset the training never drew `(--variables)`; a prior the posterior was
trained from that cannot be read `(--posterior)`; and no card available to the process `(--device)`.
As its truths are drawn, before anything is simulated, a narrowed posterior's region that keeps none
of the prior, or so
little of it inside the simulator's fine-step guard that its truths cannot be drawn there
`(--posterior)`: the region is the posterior's own, and a round at a higher level or along fewer
directions draws one that keeps more.

**Usage errors**: a `--design` with a folder in it, and a `--variables` with an empty name among its
names.

**Exit codes** as in [Exit codes](#exit-codes).

### sets ppc

Checks a set posterior's draws against observations by statistics a person can read
(`core.SBI.set_predictive.predictive_check_sets`): each recording's log power spectrum, the
histogram of its frames and the histograms of its increments at lags of 1, 10 and 100 frames. For
each observation the posterior draws `--draws` parameter sets given it, each simulated on the card at
the observation's own design and read by the same statistics, and each statistic of each recording is
one test (of each variable a recording keeps, for a posterior of several variables, each read as a
recording of its own), judged by a p-value against the draws; an observation is flagged when its smallest p-value
times its tests lies under 0.01 ([The readable predictive check](science.md#the-readable-predictive-check)).
At a design (`--design`), observations are simulated there as `sets sbc` simulates its own, and the
design passes when at most 4 % of those read are flagged; with them, three references are judged
the same way and reported, not judged: white noise and a pure tone at each recording's mean and
spread, and each parameter in turn a quarter of its box's width past its high end. On a recorded
observation (`--observation`), the one observation is judged alone, and there is no verdict of a
design. It runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the draws are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to check, by name or id, one `sets train` wrote over this bounds file.
- `--design NAME` — the experiment whose recordings are the design, by its name, as `sets sbc` reads one; this or `--observation`, one of the two.
- `--observation REF` — one observation `sets infer` wrote, by name or id (`artifacts list observation` shows them, their mode `sets`); its recordings must be ones the posterior could read, recorded on the channel and at the frame interval it was trained on; this or `--design`, one of the two.
- `--variables NAME[,NAME...]` — with `--design` only: the variables each recording at the design keeps, comma-separated, in any order, among those the posterior was trained on and a subset its training drew, the others hidden as `sets sbc` hides them; an observation's variables are its own, those it records (default every variable the posterior was trained on, a narrowed one's round's alone).
- `--observations N` — with `--design` only: the observations simulated at the design (default 100).
- `--no-references` — with `--design` only: judge no reference.
- `--draws N` — the posterior's draws given each observation, each simulated at its design; at least a hundred a test, so that a corrected p-value under 0.01 can be reached: 600 for two recordings of one variable, 1,200 for four, or for two recordings of two variables (default a hundred times the tests, three a recording and variable read).
- `--seed N` — the seed the observations, their draws and the references are drawn from; without it the check draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).
- `--accept-other-observation` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `calibration`, its parents the posterior, the prior it was trained
from and, on a recorded observation, the observation, and prints
`[prism] calibration <name>__<id>  <path>`. Its results, in the manifest and in `results.json`,
hold `mode` `sets` and `check` `predictive`, the design's name, its whole text as the software
writes it and that text's hash, or the observation's id, the seed, the draws and the tests, for a
posterior of several variables the variables read (`variables`), and the statistics' settings; the
observations simulated, read and left out (one none of whose recordings is finite is left out and
counted), at a design with what their truths drew again past the guard (`time_scales_redrawn`, or
`rows_redrawn` for a narrowed posterior); for
each observation read, its p-values by recording and statistic (by recording and then, within each,
by variable in the channels' order, for several variables), the draws each test read and left
out (a draw any of whose numbers is not finite is left out of its test and counted, among the draws
the test went through to read its full count) and whether it
can still flag (`reachable`; None for a test not judged), its draws simulated, drawn again and left
out past the simulator's fine-step guard, the draws drawn again in place of those its tests lost
(`drawn_again`), its smallest p-value, that times its tests and whether it is flagged; the flagged
count, the count of observations holding a test that cannot flag (`unreachable`), and whether the
design passes; each reference's observations, those read, those flagged, those holding a test that
cannot flag, and their share; and which observations the figures show. A draw a test loses is made
up: after the observation's `--draws` draws, in up to five rounds, as many draws as the test lacking
most lacks are drawn and simulated again, until every test reads its full count; a check that loses
no draw draws nothing more. A test still short after the rounds is warned of, by observation,
recording and statistic, since one over its draws read and one, times the tests, may no longer fall
under 0.01.
The figures, PNG files of the record, show the draws' 5 to 95 % band and their median against the
observed, one a statistic, a panel a recording (a recording and variable, for several), for the first
observation read and the most flagged, each recording's band read over the draws its tests read. The
record's configuration holds the variables read, in the channels' order.
Each observation's verdict, the time spent drawing, simulating and reading, the flagged count and the
references are logged as `[sets]` lines. With a narrowed posterior, the observations at a design are
simulated from truths drawn inside its region at its round's design, and `results.accepted` lists the
consents it was read under, as [sets infer](#sets-infer) lists them. Its draws given each
observation are the flow's own, not cut to the region: a draw the flow makes outside it is simulated
and judged as drawn.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; a design file that is not there or that the experiment's
reader refuses `(--design)`; an observation that is not there, is not one of sets, is of another
model, or whose file of recordings was changed since it was written, by its digest
`(--observation)`; an `--observations` below 1 `(--observations)`; a device that is not the card
`(--device)`; a `--seed` out of range `(--seed)`; a taken name; a model that is not one of one's own
`(--model)`; a design the posterior cannot be checked at, as `sets sbc` refuses one `(--design)`; the
variables at a design, as `sets sbc` refuses them `(--variables)`; an
observation the posterior cannot read, recorded on another channel or at another frame interval, of
recordings the posterior's family could not draw, or of a length it does not read `(--observation)`;
fewer `--draws` than a hundred a test `(--draws)`; a prior the posterior was trained from that cannot
be read `(--posterior)`; and no card available to the process `(--device)`. On a recorded
observation, once it is reduced and before anything is drawn, a recording that reduces to numbers
that are not all finite `(--observation)`. With a narrowed posterior: a design other than its
round's `(--design)`, and an observation of another design `(--observation)`, whatever is given;
and an observation other than the one its region was drawn around, by its digest, without
`--accept-other-observation` `(--accept-other-observation)`. At a design, as the observations'
truths are drawn, a narrowed posterior's region they cannot be drawn inside, as `sets sbc` refuses
one `(--posterior)`.

**Usage errors**: neither `--design` nor `--observation`, or both; a `--design` with a folder in it;
`--observations`, `--no-references` or `--variables` beside `--observation`; and a `--variables` with
an empty name among its names.

**Exit codes** as in [Exit codes](#exit-codes).

### sets pass-rule

Judges a set posterior by the pass rule (`core.SBI.set_pass_rule.pass_rule_sets`): at each of its
designs a calibration, as `sets sbc` makes one, and a predictive check at the design, as `sets ppc`
makes one, each written as its own record; and, at the one design it is judged at, how far the
posterior narrowed its parameters, the floor. An amortized posterior's designs are three sets of
recordings made from the experiment it was trained for (`core.SBI.check_sets`), in this order:
`spontaneous-pair`, two spontaneous recordings; `bench`, the experiment's own recordings; and
`largest`, the most its family draws. None needs a file. A file named for one (`bench.json`), or the
one twin named after it (`bench-*.json`), is read in its place only when it holds that very set; any
other of those names is passed over, and a `[sets]` line says why. A design whose recordings are those
of an earlier one is not checked again: it passes or fails with it, and a line says so. A narrowed
posterior's design is its round's alone, read from its region. A posterior of several variables is
checked at each design with each subset of them its training drew, the whole set first, a calibration
and a predictive check each; a narrowed one with its round's variables alone.

A design passes when its calibration's coverage holds, its predictive check passes and, where the
floor is judged, it holds, with every subset. The floor is one of two bars. A posterior of the hair
bundle's twelve parameters whose pair is two recordings of 10 s is held to 0.69 there, averaged over
the twelve. Any other posterior must have learned something: its parameter that narrowed most, of those
the average counts, is to be at or under 0.9, at `bench`, or at the pair where the two are the same
recordings. The rule passes when every design does, and is stated only when every
design of the posterior was checked ([The pass rule](science.md#the-pass-rule)). Its last line says so
where the posterior was trained on drives and none, or not every one, is in a recording of the three. It
runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the checks simulate on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags); the rule's record's name, the checks' records written unnamed.
- `--note TEXT` — see [Naming flags](#naming-flags); every record the rule writes carries it.
- `--posterior REF` — required: the set posterior to judge, by name or id, one `sets train` or `sets average` wrote over this bounds file.
- `--design NAME` — one of the rule's designs, `spontaneous-pair`, `bench` or `largest`, judged alone, the rule's verdict left unstated; refused for a narrowed posterior (default every design of the posterior, a narrowed one's round's alone).
- `--observations N` — the observations each calibration simulates, their truths drawn from the posterior's prior (default 1000).
- `--n-samples N` — the samples each calibration draws from the posterior for each observation (default 1000).
- `--predictive-observations N` — the observations each predictive check simulates (default 100).
- `--seed N` — the seed every check draws from, each from its own streams; without it the rule draws one, records it and hands it to every check (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

The three sizes default to the checks' own full sizes; a rule read at a smaller one is recorded as
not full size (`results.full_size` false), a reading and not a verdict to act on.

**Writes**, design by design and, within each, subset by subset, a calibration's record and a
predictive check's, each of the kind `calibration`, unnamed, as `sets sbc` and `sets ppc` write
theirs; then the rule's, of the kind `diagnostic`, its parents the posterior, the prior it was
trained from and every check's record, each under its check and its design joined by an underscore
(`calibration_bench`, `predictive_bench`), and for a subset of several variables its variables after
an at sign, joined by plus signs (`calibration_bench@x+p`), so that `artifacts rm` refuses to remove a
check the rule names. As each check's record is written a `[sets]` line names it ("the calibration
at the design 'bench' is written as calibration `<id>`.", "the design 'bench' with x, p" for a
subset), so that a rule that fails at a later design, out of the card's memory say, leaves the
records written before it named. When the rule ends it prints a
`[prism] calibration <name>__<id>  <path>` line for each check, in their order, then
`[prism] diagnostic <name>__<id>  <path>`. Its `diagnostic` is `sets` and its `variant`
`pass rule`; its settings hold the designs checked, the three sizes and the seed; its results, in
the manifest and in `results.json`, hold `mode` `sets` and `what` `set pass rule`, `full_size`, the
seed and, for each design in its order, its name, its whole text as the software writes it (`text`)
and that text's sha256, the earlier design whose recordings it holds (`same_as`, None for none), its
two records' ids,
whether its coverage holds, its parameter of least coverage at 0.95 with its line, its floor, its
predictive check's flagged and read observations and whether it passes, and
whether the design passes; then `passes`, None when a design was named alone; and `never_driven`, the
drives the posterior was trained on that no recording of the three sets is driven on. For a posterior of
several variables each design's entry also names its experiment (`experiment`) and
holds, under `subsets`, one such entry for each subset, its `variables` among it; the design's own
fields are those of the subset that decides it, the first that fails or else the whole set's, its
`variables` naming that subset, and it passes only when every subset passes. Each design's verdict,
with each subset for several variables, and the rule's are logged as `[sets]` lines. With a narrowed posterior, `results.accepted` lists
`truncated`. Every check draws from the one seed, so the designs' verdicts are paired readings of
largely the same truths, not independent trials. The window's Checks step runs the rule at all three
designs, or at one with **Run at this set**, at the full sizes alone.

A design's `floor` holds:

- `spread`, the narrowing averaged over the box's parameters but T, with T's apart (`temperature`, None
  for a box without it);
- `best`, the parameter that narrowed most, of those the average counts, and its narrowing;
- `left_out`, the parameters the average does not count, T, which a sentence about `best` names;
- `judged`, whether the bar is judged at this design, with the `bar`, whether it `holds`, and the
  `rule`: `measured` for 0.69, `learned` for 0.9. Where nothing is judged the `rule` and `holds` are None
  and the `bar` reads 0.69, whichever bar the posterior is held to;
- `judged_at`, the design the posterior's bar is judged at; None for a narrowed posterior, judged
  nowhere;
- `time_scale`, where the recordings are too long for some time scales of the box, so that those were
  drawn again: the `parameter`, the share `drawn_again` and its `narrowing` divided by the share that
  was kept, as `best` and the bar of 0.9 read it; the calibration's own record keeps it undivided. None
  where none was drawn again;
- `measured_elsewhere`, for a posterior of the hair bundle's twelve parameters whose pair is not two
  recordings of 10 s: the `bar` of 0.69 and the `seconds` it was measured at. None for any other.

A record an earlier build wrote holds none of `text`, `same_as`, `rule`, `best`, `left_out`,
`judged_at`, `time_scale`, `measured_elsewhere` and `never_driven`, and is read without them.

**Refuses**, before either check runs: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; an `--observations`, `--n-samples` or `--predictive-observations` below 1,
each under its own flag; a device that is not the card `(--device)`; a `--seed` out of range
`(--seed)`; a taken name; a `--design` that is none of the rule's, any `--design` for a narrowed
posterior, and a design the posterior cannot be checked at, as `sets sbc` refuses one
`(--design)`; a model that is not one
of one's own `(--model)`; a prior the posterior was trained from that cannot be read
`(--posterior)`; and no card available to the process `(--device)`. As each check's truths are
drawn, a narrowed posterior's region they cannot be drawn inside, as `sets sbc` refuses one
`(--posterior)`.

**Exit codes** as in [Exit codes](#exit-codes).

### sets step

Checks whether a set posterior reads observations simulated at half the step as it reads them at the
step (`core.SBI.set_checks.step_check_sets`), at a design, the recordings an experiment gives.
Observations are drawn there as `sets sbc` draws its own, their truths from the prior the posterior
was trained from, each time scale inside the simulator's fine-step guard at half the step; the same
truths, keys and starts are simulated on the card at half the step and then at the step, and each
is read by the posterior's encoder. A classifier of its own, trained on half the observations and
scored on the other half, both ways, reads whether the two steps' representations can be told
apart, past three binomial errors of chance; and each observation's log density of its truth at
half the step less at the step gives a mean and its standard error
([The step check of a set posterior](science.md#the-step-check-of-a-set-posterior)). Neither is
judged. It runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the observations are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to check, by name or id, one `sets train` wrote over this bounds file.
- `--design NAME` — required: the experiment whose recordings are the design, by its name, as `sets sbc` reads one.
- `--variables NAME[,NAME...]` — the variables each recording at the design keeps, comma-separated, in any order, among those the posterior was trained on and a subset its training drew; the others are hidden, simulated and then put to 0 as a training hides a variable its design does not keep, so the check reads the posterior as an inference given recordings of those variables alone would (default every variable the posterior was trained on, a narrowed one's round's alone).
- `--observations N` — the observations simulated at the design, at both steps; at least 4, two for each half the classifier is trained on (default 2000).
- `--seed N` — the seed the observations, their simulation and the classifier are drawn from; without it the check draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `diagnostic`, its parents the posterior and the prior it was trained
from, and prints `[prism] diagnostic <name>__<id>  <path>`. Its `diagnostic` is `sets` and its
`variant` `step`; its settings hold the design's name, the observations, the seed and the variables
read, in the channels' order; its results,
in the manifest and in `results.json`, hold `mode` `sets` and `what` `set step`, the design's name,
its whole text as the software writes it and that text's hash, the seed and the step divisor, 2; the
observations simulated, read at both steps and left out (one none of whose recordings is finite at
one step or both is left out and counted), with the time scales drawn again past the guard at half
the step (`time_scales_redrawn`, or the rows, `rows_redrawn`, for a narrowed posterior) and, beside
them, how many of those the guard at the step would have drawn again too
(`time_scales_redrawn_at_the_step`, or `rows_redrawn_at_the_step`), the rest drawn again for half
the step alone; the recordings not finite at each step;
the classifier's pairs and those left out, the representations scored and told right, its accuracy,
the line past chance and whether it is past it, and each way's pairs fitted and held out, its epochs,
its best epoch and held-out loss and how it stopped (None when fewer than 4 pairs are finite, and no
classifier is trained); and the paired difference's observations and those left out, its mean, its
standard error, the mean in those errors and whether it lies beyond three. The classifier's accuracy
and the paired difference are logged as `[sets]` lines. With a narrowed posterior, the truths are
drawn inside its region at its round's design, and `results.accepted` lists `truncated`.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; a design file that is not there or that the experiment's
reader refuses `(--design)`; an `--observations` below 4 `(--observations)`; a device that is not the
card `(--device)`; a `--seed` out of range `(--seed)`; a taken name; a model that is not one of one's
own `(--model)`; a design the posterior cannot be checked at, as `sets sbc` refuses one, a narrowed
posterior's other than its round's among them `(--design)`; the variables, as `sets sbc` refuses them
`(--variables)`; a prior the posterior was trained from that cannot be read `(--posterior)`; and no
card available to the process `(--device)`. As the truths are drawn, a narrowed posterior's region
they cannot be drawn inside, as `sets sbc` refuses one `(--posterior)`.

**Usage errors**: a `--design` with a folder in it, and a `--variables` with an empty name among its
names.

**Exit codes** as in [Exit codes](#exit-codes).

### sets input-use

Reads how far a set posterior's loss rises when each part of the input its encoder reads is replaced
by its mean (`core.SBI.set_checks.input_use_sets`): the learned part's response, drive and
spectrogram, each chosen statistic set's numbers (a set chosen twice is two parts, the second named
by its turn, `numbers:generic#2`), the offset and the log scale, the tag and the length; for a
posterior of several variables, each variable's whole (`variable:x`, `variable:p`) beside its own
parts and the between set's. `--rows`
held-out rows of the posterior's family are drawn and simulated on the card as the
training draws and simulates its validation, each row keeping the variables its draw keeps, so no
subset is named, and as many more standing in for the training's, over
whose recordings each part's mean is taken; each held-out row is read as it is and with each part in
turn replaced by its mean where it is read ([The use of each part of the
input](science.md#the-use-of-each-part-of-the-input)). The rises are reported, not judged. An
averaged posterior ([sets average](#sets-average)) is read member by member on the same rows, each
member with its own means and its truths in its own coordinates. It runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the rows are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to check, by name or id, one `sets train` wrote over this bounds file.
- `--rows N` — the held-out rows read, and the rows more each part's mean is taken over; at least 2 (default 8192).
- `--seed N` — the seed the rows and their simulation are drawn from; without it the check draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `diagnostic`, its parents the posterior and the prior it was trained
from, and prints `[prism] diagnostic <name>__<id>  <path>`. Its `diagnostic` is `sets` and its
`variant` `input use`; its settings hold the rows and the seed; its results, in the manifest and in
`results.json`, hold `mode` `sets` and `what` `set input use`, the seed; the rows drawn, read and left
out (one none of whose recordings is finite is left out and counted), with the time scales drawn
again past the guard in each draw (`time_scales_redrawn`, or the rows, `rows_redrawn`, for a
narrowed posterior); the recordings not finite in each draw; the held-out loss as read;
and, for each part in the encoder's order, its rise, its standard error, the rows it is read over and
those left out (a row either of whose losses is not finite). For an average, the loss and the parts
stand instead under `members`, one entry a member in the average's order, its place (from 1), its
id, its loss as read and its parts' rises, the rows read those the first member's encoder reads. A
member's loss is in its own z-scored coordinates, so two members' losses differ by that change of
coordinates as well as by fit; the rises, each within one member, do not.
Each part's rise is logged as a `[sets]` line. With a narrowed posterior, the rows are drawn inside its region at its round's design, and
`results.accepted` lists `truncated`; the parts of a variable its round's observation did not record
are left out, since every row hides them.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; a `--rows` below 2 `(--rows)`; a device that is not the
card `(--device)`; a `--seed` out of range `(--seed)`; a taken name; a model that is not one of one's
own `(--model)`; a prior the posterior was trained from that cannot be read `(--posterior)`; and no
card available to the process `(--device)`. As the rows are drawn, a narrowed posterior's region
they cannot be drawn inside, as `sets sbc` refuses one `(--posterior)`.

**Exit codes** as in [Exit codes](#exit-codes).

### sets round

Narrows a set posterior at one observation `sets infer` wrote (`core.SBI.set_rounds.round_sets`): a
region is drawn from the parent's draws given the observation, along the parent's own principal axes,
and a new posterior is trained, as `sets train` trains one, on rows drawn from the parent's prior
restricted to that region, every row at the observation's own design
([Narrowing a set posterior](science.md#narrowing-a-set-posterior)). For a parent of several variables
every row also keeps exactly the variables the observation records, all of them or, say, `x` alone,
and the narrowed posterior reads recordings of those variables and no others. The result is valid only
near that observation. It runs on the card alone. The window's Narrowing round step runs it with the
posterior in use as `--posterior`, its prior as `--prior`, and as many trainings as that posterior
averages.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the rows are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to narrow, the parent, by name or id, one `sets train` or `sets round` wrote over this bounds file.
- `--prior REF` — required: the prior the parent was trained from, by name or id.
- `--observation REF` — required: the observation the region is drawn around, one `sets infer` wrote, by name or id (`artifacts list observation` shows them, their mode `sets`); every row the round trains on is at its design.
- `--hpd-level X`, `--level X` — the share of the parent's draws at the observation the region holds, a central interval, along each direction narrowed: above 0 and below 1; below 0.99 warns, because a region deletes the prior's support for good (default 0.999).
- `--n-directions K`, `--directions K` — the directions narrowed: the parent's principal axes in its own coordinates, the best constrained first, from 1 to the box's parameters; the rest keep the prior's full width (default 5).
- `--seed N` — the seed the round draws its rows and its networks from; without it the tool draws one and passes it, as for [sets train](#sets-train) (default none: one is drawn and recorded, or a resumed round's own).
- `--budget-minutes X` — the wall-clock budget of the round's training, in minutes, refused as [sets train](#sets-train) refuses one (default 360).
- `--pass-rows N` — the rows of a training pass, drawn fresh for each inside the region (default 32768).
- `--validation-rows N` — the rows of the validation, drawn once inside the region (default 4096).
- `--batch-frames N` — the most frames a training batch holds (default measured on the card, or a resumed round's own).
- `--max-passes N` — the most training passes (default 1000).
- `--resume-fit REF` — resume the kept narrowing round REF, by the id `artifacts list fit` prints, in the region its rows were drawn in, given the settings it was trained with (default a new round).
- `--continue-after REF` — continue a round of an average stopped between two of its trainings after the last one finished, by its name or id, given the settings it was trained with: the trainings left are trained in the region that training's record holds, never drawn again, from the round's seeds and under its names, then the average is written; never beside `--resume-fit` (default a new round).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags); needed when the parent is itself narrowed.

**Writes** a set posterior that is not amortized: a record of the kind `posterior` whose mode is
`sets` and whose body says `amortized: false` and holds, as `truncation`, the region: the parent's
principal axes, in columns, the box along the first K, the parent's z-scoring, the level, K, the
parent's id, the observation's digest, the design (each recording's condition and frames, in their
order), the prior's fingerprint and the parent's draws read and left out (a draw that is not finite).
Its parents are the prior, the parent posterior and the observation, and the observation's digest is
among its fingerprints. Its training holds `round`: the share of the prior the region keeps, the share
of those draws the simulator's fine-step guard lets run at the design's longest recording and, when
the observation's record holds the truth it was simulated from, the truth's place along each
direction narrowed; and `rows_redrawn`, the rows drawn again whole past the guard. It prints the
region's line, the round's line and the share of the prior the region keeps as `[sets]` lines, the
set trainer's lines, then `[prism] posterior <name>__<id>  <path>`. Its fit is kept after every pass,
as `sets train` keeps one, the region's digest in its identity and the region in its record; after a
Ctrl-C, a crash or a power cut, the same command with `--resume-fit <id>` continues it from its last
saved pass. A round of an average stopped between two of its trainings, or while they are averaged,
keeps those finished and no training: the same command with `--continue-after <ref>`, the last
finished, and without `--seed`, trains the rest in their region and writes the average. A round's
average reads its trainings under the round's own consent to read the narrowed trainings it trained,
`accepted: ["truncated"]` among its `averaged`. The posterior loads only with `--accept-truncated`.

**Rules:**

- The region is drawn along the parent's own principal axes: the eigenvectors of the covariance of
  20,000 unweighted draws of the parent given the observation, in the coordinates its flow was trained
  in, the best constrained first; each of the first K is cut to the draws' central interval at the
  level, and the rest keep the prior's full width. No rotation is computed or read, and no direction
  is skipped. The draws are seeded from the observation's digest, the level, K and their number, so
  the same round draws the same region.
- The rows are drawn from the parent's prior restricted to the region, nothing reweighted; a row
  whose recordings the simulator's fine-step guard would not let run is drawn again whole inside the
  region, never its time scale alone.
- A round trains a new network, reading the parent's statistic sets and, when the parent reads it,
  the learned part; it does not inherit the parent's row counts, passes or budget, so pass them to
  match a parent trained at another size.
- A `--level` below 0.99 raises a warning.
- A narrowed parent drawn around another observation is refused, and no flag overrides it: a further
  round is drawn around the parent's own observation, at its round's design.
- Truth containment: when the observation's record holds the truth it was simulated from, the round
  records the truth's place along each direction narrowed and warns of each it lies outside; an
  observation `sets infer` wrote has no truth, and nothing is said.
- A parent that is an average ([sets average](#sets-average)) is narrowed as one posterior: its region
  is drawn once from the average's draws, in its first member's coordinates, then as many trainings
  as it has members are trained in that region, in turn, each from its own seed (`--seed` and those
  after it), named after `--name` with `_1`, `_2` and so on, and averaged under `--name` into a
  narrowed average; each training is printed before the average.
- A kept round resumes with `--resume-fit` in the region read from its record, never drawn again;
  `--level`, `--directions` and `--observation` must be those it was drawn with, and `--posterior`
  the parent it was drawn from, its z-scoring unchanged.
- A round of an average continues with `--continue-after` in the region read from the last finished
  training's record, never drawn again, as a kept round resumes: the same `--level`, `--directions`,
  `--observation` and `--posterior`, and the settings its trainings were trained with
  (`--pass-rows`, `--validation-rows`, `--max-passes` and `--budget-minutes`). Its finished
  trainings are listed among the averages begun and not written until the average is.

**Refuses**, before anything is loaded, a `--budget-minutes` that is not a finite number of minutes
above 0, in the minutes typed `(--budget-minutes)`. Then, before the region is drawn: a parent that is
not there, is not a set posterior or does not match `--bounds` `(--posterior)`; a narrowed parent
without `--accept-truncated` `(--accept-truncated)`; a prior that is not there or does not match
`--bounds` `(--prior)`; an observation that is not there, is not one of sets, is of another model, or
whose file of recordings was changed since it was written `(--observation)`; a `--level` not strictly
between 0 and 1 `(--level)`; a `--directions` below 1 or above the box's parameters `(--directions)`;
a device that is not the card `(--device)`; a parent of another model `(--posterior)`, and a parent
trained from another prior than `--prior` `(--prior)`; a narrowed parent drawn around another
observation, or an observation of another design than its round's or of other variables
`(--observation)`; a `--seed` out of range `(--seed)`; a taken name; and a kept round that is not
there or holds no region that can be read `(--resume-fit)`, or that was drawn from a parent of another
z-scoring `(--posterior)`, at another level `(--level)`, along another count of directions
`(--directions)` or around another observation `(--observation)`, or a training finished before it
narrowed around another record of the observation than `--observation`, even one of the same
recordings `(--observation)`. Ending `(--continue-after)`: a `--continue-after` beside `--resume-fit`;
one given with a parent of one training, whose round is one training; a posterior that is not there,
that is a training of its own or of an average that is no round's (continued with [sets
train](#sets-train)), whose record holds no region that can be read, or a training finished before
which was narrowed in another region; and the refusals of `sets train`'s `--continue-after` (its
average written, the training to continue after or an earlier one gone or unreadable, a later one
finished, the next one kept, and settings other than those it was trained with), a `--seed` other than
the next training's `(--seed)` and a `--name` other than the round's `(--name)`. And a finished
training whose region was drawn from a parent of another z-scoring `(--posterior)`, at another level
`(--level)`, along another count of directions `(--directions)` or around another observation, or
which was narrowed around another record of the observation than `--observation`, even one of the same
recordings, since the round's average names one `(--observation)`. Each of these before anything is
trained. As the region is drawn: an observation the parent cannot read, as `sets ppc` refuses one, and
one at which fewer than two of the parent's draws are finite `(--observation)`. Then, before any row
is drawn to train on, the refusals of [sets train](#sets-train), each under its flag, and a region
that keeps none of the prior, that keeps so little of it that the most rounds of the most draws its
rejection makes are expected to hold fewer than the 65,536 rows it draws first to z-score its
coordinates, or inside which so few draws let the design's longest recording run inside the
simulator's fine-step guard that a pass's rows might not be drawn `(--level)`.

**Exit codes** as in [Exit codes](#exit-codes).

### sets timing

Times a short set training (`core.SBI.set_training.time_sets`), to say how long one would run before
it is started: the training `sets train` would run on the same flags is prepared, the scaling's
simulation timed within that, then one pass and that pass's validation are run, each read off the
clock once the card has finished, and the training's length is estimated from them up to its cap. It
keeps no training and writes no posterior. It runs on the card alone.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the timing needs the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags); the name is a diagnostic's.
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--prior REF` — required: the prior the training timed would train on, by name or id.
- `--experiment NAME` — required: the experiment whose family the rows are drawn from, by its name.
- `--set NAME[=PART,...]` — a statistic set to read, as for [sets train](#sets-train) (default the generic set, whole, and for an experiment of several variables the between set beside it).
- `--no-learned` — read the statistic sets alone, not the learned part.
- `--seed N` — the seed the training timed draws its rows and its networks from; without it the tool draws one and passes it, so that the record names it (default none: one is drawn and recorded).
- `--budget-minutes X` — the wall-clock budget of the training timed, in minutes, the cap the estimate runs up to, refused as [sets train](#sets-train) refuses one (default 360).
- `--pass-rows N` — the rows of a training pass, the one pass timed among them (default 32768).
- `--validation-rows N` — the rows of the validation (default 4096).
- `--batch-frames N` — the most frames a training batch holds (default measured on the card).
- `--call-frames N` — the most frames a simulation call holds (default measured on the card).
- `--max-passes N` — the most training passes, the other end the estimate runs up to (default 1000).

It takes no `--resume-fit`, since it resumes nothing.

**Writes** a record of the kind `diagnostic`, its variant `timing`, its parent the prior, and prints
`[prism] diagnostic <name>__<id>  <path>`. Its body's `settings` are the training's, the frames it
measured among them, and its `results` (also in `results.json`) hold the experiment's name and the
digest of its file, the seed, the seconds of the preparation (without the scaling's simulation), the
scaling's simulation, the pass and the validation, the frames of a batch and of a call, what the
pass and the validation read and left out, their losses (none when not finite, with a warning), and
the `estimate`: the cap and the most passes, the passes the cap allows, the passes the training would
run, which of the two stops it (`wall_clock` or `max_passes`), its minutes and the rows a training
reads an hour. The training reads its clock after each pass and stops once it is past the cap, so the
passes the cap allows are the fewest whose time is past it, and at least one; on a tie with the most
passes it stops at the cap, which it reads first. The minutes hold the preparation, the scaling's
simulation and each pass with its validation; they leave out the save after each pass, the
validation set simulated once more at the end for the element spread, and the posterior's write,
and a training whose patience runs out stops sooner. The pass timed is the training's first, so its
time holds what a first pass pays once and later passes do not (work the card runs for the first
time, memory it first takes), and the estimate runs long by that much. Its `[sets]` lines give the
times and the estimate.

**Refuses** what [sets train](#sets-train) refuses, each under its flag, but a kept training, and a
taken name among the diagnostics.

**Exit codes** as in [Exit codes](#exit-codes).

### sets smoke

The card test of sets of recordings: the whole route of this family end to end at small sizes on the
card. Run it on a model of your own before its first long training, and after changing code the route
reaches. `--model`, `--bounds` and `--experiment` say what it runs on, and all three are needed: PRISM
comes with no model to run it on, and without them the command names them and runs nothing. Its
stages, each a public stage of its own, run in this order:

1. `prior` — the model's own prior, built on its kernel over the same file at the build's own sizes,
   as [prior](#prior) builds one, or the prior `--prior` names, loaded;
2. `train` — a training of three passes of 256 rows, its validation of 128, on the experiment's
   family;
3. `sbc` — a calibration of 8 observations, 50 draws each, at the `spontaneous-pair` design, made from
   the experiment as [sets pass-rule](#sets-pass-rule) makes it;
4. `step` — a step check of 8 observations at the `bench` design, the experiment's own recordings;
5. `input-use` — the use of each part of the input, on 64 rows;
6. `infer` — one observation simulated at the `bench` design from a truth drawn from the prior, its
   recordings put back in the channel's units and written as the `.npy` files `sets infer` reads, in a
   folder `smoke-recordings-*` inside the store, then inferred from as `sets infer` infers, 200 draws;
   the observation that inference wrote is read back and its digest held to the recordings written;
7. `ppc` — a predictive check of that observation;
8. `round` — a narrowing round of two passes of 256 rows around it;
9. `infer narrowed` — an inference from the narrowed posterior on the same files, the posterior read
   with the consent to read a narrowed one, which that inference records.

For an experiment that records several variables the observation holds every one of them, and so does
every recording the round trains on.

- `--model NAME` — the model of your own to run on; needed, with `--bounds` and `--experiment`.
- `--bounds PATH` — the model's bounds file, which its prior is built over; needed, with `--model` and `--experiment`.
- `--experiment NAME` — the experiment to train for; needed, with `--model` and `--bounds`; the checks and the inferences are at spontaneous-pair and bench, both made from it.
- `--device auto|cpu|cuda` — `auto` picks the card as [Configuration flags](#configuration-flags) says; the card test runs on the card alone, so any other device is refused (default auto).
- `--seed N` — the seed of the first stage; each stage after it draws from the next, so that no stage draws what another drew (default 0).
- `--store-root PATH` — the store the card test writes, the recordings it simulates in a folder of their own inside it (default a fresh temporary directory, left on disk).
- `--prior REF` — a prior in that store to load instead of building one, by name or id: one made for the model itself on its kernel (default the model's own, built on its kernel over the same box).

It takes no naming flag, since it names nothing it writes, and its sizes are its own.

**Writes** into a store of its own: a fresh temporary folder, or the one
`--store-root` names, and a failed run removes the temporary folder it made only when nothing was
written into it. In it: the prior, unless `--prior` named one; two set posteriors, the trained one
and the narrowed one; two calibrations, the calibration and the predictive check; two diagnostics,
the step check and the use of the input; and two observations and two inferences. Each record is
reported on its `[prism]` line. No kept training is left, since both trainings finish.

**What to watch.** The `[smoke]` line first names the stages, the seed, the prior and the store,
then the sizes. Each stage opens with `=== <stage> ===` and ends with `[ok] <stage> in <s>s`; on a
failure, `[smoke] *** FAILED in stage <stage> ***` comes before the traceback. Each inference prints
`[smoke] the <n> recordings written and read back give the observation's digest <digest>.` The run ends
with `[smoke] ALL STAGES COMPLETED in <s>s (<stage> <s>s, ...)` and a line saying that at these sizes
no check has power: the run shows that the route runs on the card, not that anything is calibrated.

**Refuses**, before anything is spent, a device that is not the card, or no card `(--device)`; a
`--seed` out of range for any stage `(--seed)`; and an experiment that is missing or refused, whose
drives are given in several units, or whose family holds no such set to check on `(--experiment)`.
Then each stage refuses as its own mode does, a `--prior` that is not in the store, does not match the
box or was made by an earlier PRISM among them `(--prior)`. A simulated recording that is not finite,
or an observation whose digest is not the recordings', fails the run.

**Usage errors**: any of `--model`, `--bounds` and `--experiment` left out, all three among them. The line
names those not given, and no store is made.

**Exit codes** as in [Exit codes](#exit-codes).

## identifiability

How well a model's parameters can be told apart: by what a set posterior learned, at a few designs
(`core.SBI.set_report`, the trained report), or at a few points of its box (`core.SBI.local_map`),
the local map and the rough report. `report` reads a set posterior as its calibration reads it, at
each design and with each subset of its variables its training drew, and says which variable it
needs for which parameter; see [identifiability report](#identifiability-report). For the map and
the rough report: at each point, a cell or a draw of a prior,
replicates are simulated from the same random numbers at a small step of each parameter on either
side, and what reads them gives each parameter's Fisher information and the directions read least.
What reads them is whitened by the replicates' spread in a call of its own at the point, from random
numbers drawn apart from the steps': whitened by the steps' own replicates, a parameter that moves
only the replicates' noise would read as information what is noise. `map` reads the representation
a set posterior learned, at a design; `rough` reads the generic set's statistics, and for several
variables the between set's, with each variable's offset and scale, at an experiment's own
recordings and before any training. Each writes one record of the kind `diagnostic`, and the stage
says, for every point read, each parameter's information with its standard error (by differences;
a cloud gives none), the noise taken off it, the weakest direction beside its noise angle, and the
parameters whose step changed the stride a recording was simulated at. All three run on the card
alone. By differences, the information read is a normal reader's: what moves the mean of the
reader's numbers and what moves their covariance (`F = J'S⁻¹J + ½ tr(S⁻¹ dS S⁻¹ dS)`), read with the
covariance measured, so that a parameter that moves only the spread of the numbers is read too;
what the numbers carry beyond their mean and covariance is not counted, so that it is a lower
bound where their higher moments move. The scatter's part is read over pairs of distinct
replicates, so that no replicate's own noise is counted as information, and under two whitenings
made from the two halves of the whitening's call, which serve where each half outnumbers the
numbers kept by five or more (about `--replicates` above twice the numbers kept, and ten more).
Where they do not (fewer replicates, or a covariance shrunk), the scatter is not read: one
whitening serving both would square its own noise into the reading with no honest error, so the
reading is what moves the mean alone, with the mean's error (a lower bound where the covariance
was taken as it is; a shrunk one biases it by a factor no reading knows), reading 0 for a
parameter that moves only the spread; the reading says why and the record's limits carry a line
for it. A cloud likewise reads what moves the mean alone, and its record says so. A number whose
variance the numbers before it
explain within rounding (one that repeats another, or sums others) is left out of the whitening and
counted. A point whose replicates are all left out, or whose reader's numbers keep none, is
recorded as not read, saying why, and the run goes on.
The three say `mode=SETS` on their `[cfg]` line, each mode is a parser of its own, and none takes an
abbreviated flag. The window runs all three
([The identifiability report, the map and the rough report](window.md#the-identifiability-report-the-map-and-the-rough-report)):
the Checks step's page of the identifiability report runs `report` and `map`, and step 1's page of the
rough report runs `rough`, with no prior, so that its draws are of the box. The window offers no
number of observations or of samples, no seed, no number of replicates and no route, which stay at the
defaults below, and no `--variables` for the map, which then reads every variable the posterior was
trained on, or a narrowed posterior's round's.

The points are the cells of the model's folder named with `--cell`, each once, or without it every
cell there that holds every parameter of the box (one that cannot be read is left out and warned of),
then `--prior-draws` draws: of the map's posterior's own prior (inside its region for a narrowed
posterior), or of the prior `rough --prior` names, or of the box drawn uniformly, at random and not
on a grid, each parameter on
the scale its bijection places it on: evenly between its limits, or evenly in the logarithm for a
parameter the model reads so. Cells with the same values are read once. A draw that stands
too near its box's edge, in the coordinates the derivatives are taken in (nearer than the route's
farthest step: a difference's step, or a cloud's three spreads of its offsets), or whose time scale takes
the design's longest recording past the simulator's fine-step guard is drawn again, and counted in
its point's record. The derivatives are taken in each parameter's coordinate, its logarithm where its
box's low end is above 0 and the parameter itself elsewhere, over the prior's spread of that
coordinate, read from 65,536 draws (`core.SBI.local_map.SPREAD_DRAWS`). A difference steps 0.03 of
that spread (`core.SBI.local_map.STEP`); a cloud's 32 calls stand at normal offsets of 0.05 of it,
cut at three (`CLOUD_CALLS`, `CLOUD_SPREAD`, `CLOUD_TRUNCATION`).

### identifiability report

The trained identifiability report of a set posterior (`core.SBI.set_report.report_sets`). At each
design named, an experiment's own recordings, and with each subset of the posterior's variables,
the whole set first and then fewer, each in the channels' order, the posterior is read as
[sets sbc](#sets-sbc) reads it there: the same observations, truths and draws at the same seed and
sizes, so that each parameter's narrowing and coverage are the calibration's own, and the flow's
draws that were not finite are warned of as the calibration warns of them. A subset its training
never drew is listed as not readable and nothing is simulated for it; a narrowed posterior's round
drew its observation's variables alone, at its round's design. Beside the calibration's numbers each subset read
gives its principal directions, the combinations of the parameters (products of their powers, a
parameter read in its logarithm where its box's low end is above 0) whose spread the posterior
narrows most against the prior's, from the covariance of each observation's draws against that of
65,536 truths drawn as the observations are (`PRIOR_COVARIANCE_DRAWS`); its log ratio, the mean over
the observations of the posterior's log density at the truth less the prior's, with its standard
error, which bounds from below the information the design gives, in nats, tightly only when the
posterior is exact (a difference that is not finite is left out and counted, and the line the
subset says then warns that the mean, over the finite ones alone, overstates the bound); and how
often the training drew such a design, the share of 100,000 designs of its family, drawn once a
report, holding as many recordings and keeping the same variables, flagged rarely drawn below 1 %
(`DESIGN_SHARE_DRAWS`, `RARELY`). A narrowed posterior's round drew its one design every time: its
share is 1, recorded as the round's (`drawn_share_of` `round`), not measured. The narrowing is read
against the spread the flow's coordinates were scaled by at training, the prior's with no time scale
drawn again, while the principal directions and the log ratio are read against the truths as a
check draws them, a time scale that takes the design's longest recording past the fine-step guard
drawn again: at a design whose guard cuts the time scales, the time scale's narrowing reads below 1
with nothing learned, and its directions do not.

With `--threshold`, a variable is claimed needed for a parameter when some design and subset
holding it narrow the parameter to the threshold or below and none lacking it does, over every
design read; the claim names those pairs, each saying whether its design was drawn rarely. A subset
whose narrowing of a parameter is no number, every draw of its observations not finite, or none of
whose observations was read, decides nothing of that parameter: a claim names the subsets lacking
its variable that read nothing of its parameter, a parameter no subset lacking the variable reads is
listed as not judged for it, and a variable no subset that reads a parameter leaves out cannot be
judged, and is listed so. A narrowed posterior is read with its round's variables alone, so that no
subset read leaves one of them out: it makes no claim, and each of them is listed as not judged. Each claim
is unconfirmed until a `--confirm` posterior, trained without that variable, is read at every
design: confirmed when it stays above the threshold at each, not confirmed when it reaches it at any,
each said in a `[identifiability]` line, "the claim that p is needed for k (only pairs holding it
reach X): ...", naming for one not confirmed the designs where the confirming posterior reaches it.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the observations are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to report on, by name or id, one `sets train` or `sets average` wrote over this bounds file.
- `--design NAME` — a design to read the posterior at, by its name, read as [sets sbc](#sets-sbc) reads its design; give it once a design. A bench experiment is refused (default the pass rule's three designs, a narrowed posterior's round's alone).
- `--threshold X` — the narrowing, the posterior's spread over the prior's, at which a variable is claimed needed for a parameter, above 0 and at most 1; a narrowed posterior, read with its round's variables alone, makes no claim (default none: no claim is made).
- `--confirm REF` — a set posterior trained without one variable, by name or id: from the same prior, on the posterior's experiment with that variable taken out, the others recorded alike at the same frame interval, its family the same but for that variable's keep; give it once a variable, with `--threshold` (default none: every claim stays unconfirmed).
- `--observations N` — the observations simulated at each design and subset (default 1000).
- `--n-samples N` — the samples drawn from the posterior for each observation (default 1000).
- `--seed N` — the seed the observations, their draws, the prior's truths and the designs drawn are drawn from, a calibration's at the same seed; without it the stage draws one and records it (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags); a narrowed posterior is read at its round's design alone, with its round's variables alone, so that it makes no claim (each of them is listed as not judged) and takes no `--confirm`; its share of designs drawn is 1, since its round drew that design every time.

**Writes** a record of the kind `diagnostic`, its variant `identifiability report`, its parents the
posterior, the prior it was trained from and each confirming posterior under `confirming_` and the
variable it was trained without (so none of them can be deleted under it), and prints
`[prism] diagnostic <name>__<id>  <path>`. Its results, in the manifest and in `results.json`, hold
`mode` `sets` and `what` `identifiability report`; the seed, the observations, the samples and the
threshold; the coordinates, the parameters read in logarithms and those read as they are, with each
one's spread, the standard deviation of its coordinate over the 65,536 truths, so that a direction's
power can be weighed by it; for each design its name, its text with that text's hash, its own
spreads where its truths are spread otherwise than the first design's, and each subset, read or not,
with its share of designs drawn and what it is of (`drawn_share_of`: `family` or `round`), each
parameter's narrowing, coverage and verdict, its principal directions, its log ratio, its
observations and its draws that were not finite; the claims, each with the designs and subsets that
reach the threshold (each with `rarely_drawn`), the subsets lacking its variable that read nothing
of its parameter (`unread`) and its status, and what is not judged, a variable whole or a parameter
for a variable; each confirming posterior's narrowing at each design; and the report's limits, word
for word. The record's settings hold every setting it ran with.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds`, and a prior it was trained from that cannot be read `(--posterior)`; a
narrowed posterior without `--accept-truncated` `(--accept-truncated)`; a `--design` that names a
bench experiment, is given twice or is given for a narrowed posterior, a design file that is not
there or that the experiment's reader refuses, and a design the posterior cannot be read at, as
[sets sbc](#sets-sbc) refuses one `(--design)`; a `--threshold` that is not above 0 and at most 1,
and a `--confirm` without one `(--threshold)`; a confirming posterior from another prior, of an
experiment that is not the posterior's with one variable taken out, a second for one variable, a
narrowed one, one given for a narrowed posterior (which makes no claim to confirm), and one that
cannot read one of the report's designs `(--confirm)`; an `--observations` or `--n-samples` below 1, each
under its own flag; a device that is not the card, or no card available to the process
`(--device)`; a `--seed` out of range `(--seed)`; and a taken name.

**Usage errors**: a `--design` with any folder in it but `bench/`, and a `--threshold` that is no
number.

**Exit codes** as in [Exit codes](#exit-codes).

### identifiability map

The local map of a set posterior at a design (`core.SBI.local_map.map_sets`): the recordings an
experiment gives, each keeping the variables `--variables` names, read at each point by the
representation of each member of an average, each with its own frames, and by the mean of their
Fisher matrices, else by the posterior's own.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the replicates are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to map, by name or id, one `sets train` or `sets average` wrote over this bounds file.
- `--design NAME` — required: the experiment whose recordings are the design, by its name, read as [sets sbc](#sets-sbc) reads its design.
- `--variables NAME[,NAME...]` — the variables each recording at the design keeps, comma-separated, in any order, among those the posterior was trained on and a subset its training drew; the others are hidden, as a training hides a variable its design does not keep (default every variable the posterior was trained on, a narrowed one's round's alone).
- `--cell NAME` — a cell to read at, by its name, its file in the model's `cells/` folder without its ending, `NAME.json` or `NAME.txt`; give it once a cell (default every cell of the model's folder that holds every parameter of the box).
- `--prior-draws N` — the points drawn from the posterior's prior beside the cells (default 8).
- `--seed N` — the seed the prior's draws, the replicates' common random numbers and a cloud's offsets are drawn from; without it the stage draws one and records it (default none: one is drawn and recorded).
- `--replicates N` — the replicates simulated at each point and at each of its steps, 8 at least (default 1024).
- `--route differences|cloud` — the route the derivatives are read by: `differences`, a central difference at a step of each parameter on either side, or `cloud`, a straight line fitted to calls at small random offsets of every parameter at once. A cloud overstates the information of a parameter the representation reads weakly: the curvature of its response, common to a call's replicates, is counted as information, about the spread of the offsets squared (default differences).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags); a narrowed posterior is mapped at points drawn inside its region.

**Writes** a record of the kind `diagnostic`, its variant `local map`, its parents the posterior and
the prior it was trained from, and prints `[prism] diagnostic <name>__<id>  <path>`. Its results, in
the manifest and in `results.json`, hold `mode` `sets` and `what` `local map`; the design's name,
its whole text as the software writes it and that text's hash; the variables read; the box's
parameters in its order (`parameters`), since
the record's keys are written sorted; the route, with its step or its cloud's calls and spread; the
replicates and the seed; the coordinates, the parameters read in logarithms and those read as they
are, and each coordinate's spread; and, for each point, where it came from (a cell, named, or a
draw, numbered from 1), its values, the draws taken again on its way (`redrawn`), the replicates
left out (one any of whose recordings is not finite, or whose reading is not, is left out of every
call), the stride its call ran at, in fine steps a frame, and the parameters whose step ran at
another (`stride_changed`; for a cloud, the calls that did, `calls_at_another_stride`), the call its
whitening was made from (`whitening_call`, the point's own), and for each member, by its id, its
whitening's width, the numbers it dropped for not varying (`columns_dropped`) and those it left out
for repeating others (`columns_repeated`), its shrinkage, its factor and its relative error
(`whitening_error`, sqrt(2/(R − W − 4)) for R replicates and W numbers kept; none where the
covariance was shrunk, whose reading is biased by a factor no reading knows), each parameter's
information (`information`, the Fisher matrix's diagonal), its parts from the mean
(`information_mean`) and from the scatter (`information_scatter`; none for a cloud and where the
whitening had no halves), and its standard error (`error`, over the replicates and the whitenings'
own sampling; none for a cloud), the freedoms of the halves' two whitenings the scatter was read
under (`halves_freedom`; none where it was not read) or why it was not read (`scatter_unread`;
none where it was), the noise taken off it (`noise_taken_off`, the mean's and the scatter's), the
Fisher matrix (`fisher`) and its two parts (`fisher_mean`, `fisher_scatter`; the second none where
the scatter was not read), its eigenvalues, its weakest directions and its noise angles
(`noise_angles`, the largest angles between the weakest one, two and three directions of the
point's two halves of replicates, read under the same whitening); for an average, their mean's
parts, matrix, eigenvalues, weakest directions and noise angles (the members' mean's parts alone,
and why, where any member's scatter was not read). A point no
reading can be taken at records why (`unread`): every replicate left out, or a reader's numbers that
keep none, naming the member for an average. The angles between the points' weakest one, two and
three directions are kept for each pair of points read, for each member and for the mean of an
average; an angle no wider than the two points' noise angles is noise, not a turning. The record's
limits say that the map holds at its points alone, for the representation learned at the design and
variables read, that the information is a normal reader's, of the mean and the covariance of the
reader's numbers, a lower bound where their higher moments move, and that a direction among
eigenvalues within noise of one another is not determined; read by a cloud, a second line says that
the information is the mean's alone, and by differences, where a reading's whitening had no halves,
a second line says that such a reading is the mean's alone, with the mean's error. A record written
before the scatter was read holds no parts
and reads the mean's alone. The record's settings hold every setting it ran with.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; a design file that is not there or that the experiment's reader refuses, and
a design the posterior cannot be read at, as [sets sbc](#sets-sbc) refuses one `(--design)`; a
`--replicates` below 8 `(--replicates)`; a `--prior-draws` below 0 `(--prior-draws)`; a device that is
not the card `(--device)`; a `--seed` out of range `(--seed)`; a taken name; variables as
[sets sbc](#sets-sbc) refuses them `(--variables)`; a prior the posterior was trained from that
cannot be read `(--posterior)`; no card available to the process `(--device)`; a cell that is not one
of the model's, cannot be read under the box or stands too near its box's edge or the guard, naming
the parameter, and no point at all `(--cell)`; and draws of the prior that stay too near them after
a hundred draws again `(--prior-draws)`.

**Usage errors**: a `--route` of neither kind, a `--design` with a folder in it, and a
`--variables` with an empty name among its names.

**Exit codes** as in [Exit codes](#exit-codes).

### identifiability rough

The rough report of an experiment (`core.SBI.local_map.rough_sets`): the box of a model of one's own
at the experiment's own recordings, each keeping the variables `--variables` names, read at each
point by the generic set's numbers and, for an experiment of several variables, the between set's,
with each variable's offset and scale, before any training. It sees only what those numbers see of
the recordings, and nothing here gates a training.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags); the replicates are simulated on the card, so `cpu` is refused (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--experiment NAME` — required: the experiment whose own recordings are simulated at each point, by its name, read as [sets train](#sets-train) reads its experiment.
- `--prior REF` — the prior the points beside the cells are drawn from, by name or id, one [prior](#prior) built for the model on its own kernel over this bounds file (default none: the box drawn uniformly).
- `--variables NAME[,NAME...]` — the variables each recording keeps, comma-separated, in any order, among those the experiment records (default every variable the experiment records).
- `--cell NAME` — a cell to read at, by its name, its file in the model's `cells/` folder without its ending, `NAME.json` or `NAME.txt`; give it once a cell (default every cell of the model's folder that holds every parameter of the box).
- `--prior-draws N` — the points drawn from the prior, or from the box, beside the cells (default 8).
- `--seed N` — the seed the draws, the replicates' common random numbers and a cloud's offsets are drawn from; without it the stage draws one and records it (default none: one is drawn and recorded).
- `--replicates N` — the replicates simulated at each point and at each of its steps, 8 at least (default 1024).
- `--route differences|cloud` — the route the derivatives are read by, as for [identifiability map](#identifiability-map); a cloud overstates the information of a parameter the statistics read weakly (default differences).

**Writes** a record of the kind `diagnostic`, its variant `rough report`, its parent the prior when
one is named and none otherwise, and prints `[prism] diagnostic <name>__<id>  <path>`. Its results
are the map's, `what` `rough report`, the experiment in the design's place, and one reading at each
point, flat in the point's record, with its whitening and its relative error, each parameter's
information and its two parts, standard error and noise taken off, its Fisher matrix and its two
parts, eigenvalues, weakest directions and noise angles; the angles are kept for each pair of points
read, and its limits say what the map's say of a reading. Its settings name the experiment, with
the hash of its text, and the bounds file, with the hash of its file, since neither is a record, and
the prior's id or none.

**Refuses**, before anything is simulated: an experiment file that is not there or that the
experiment's reader refuses, one of another model, one whose drives are given in several units, and one
that gives no design to read `(--experiment)`; a `--replicates` below 8 `(--replicates)`; a
`--prior-draws` below 0 `(--prior-draws)`; a device that is not the card `(--device)`; a `--seed` out
of range `(--seed)`; a taken name; a model that is not one of one's own `(--model)`; a variable the
experiment does not record, one named twice, and none `(--variables)`; a prior that cannot be read as
a training's prior (`core.SBI.set_records.load_training_prior`), or one over other parameters than the
box's `(--prior)`; no card available to the process `(--device)`; a cell that is not one of the
model's, cannot be read under the box or stands too near its box's edge or the guard, naming the
parameter, and no point at all `(--cell)`; and draws that stay too near them after a hundred draws
again `(--prior-draws)`.

**Usage errors**: a `--route` of neither kind, an `--experiment` with any folder in it but `bench/`,
and a `--variables` with an empty name among its names.

**Exit codes** as in [Exit codes](#exit-codes).

## artifacts

Reads, annotates and tidies the store of records: the command-line twin of the window's Records
screen. [Browsing the store](getting-started.md#browsing-the-store) sets the two side by side.

- The family takes no configuration flags and no `--store-root`: it reads the root
  `PRISM_ARTIFACTS` names. A listing must not be able to fail on a bounds file it does not need, so
  the family loads nothing and cannot tell you whether a posterior matches your bounds file; loading
  it does.
- `<kind>` is one of the seven kinds of [The artifact store](getting-started.md#the-artifact-store),
  named in the singular. It is a plain positional, so an unknown kind is a refusal (exit 1), not a
  usage error. `<ref>` is a record's name or its id.
- Its output is plain aligned text on stdout, meant for a person or a script. It is not a record and
  reaches no `log.txt`.
- After Ctrl-C the family prints its own sentence ([Exit codes](#exit-codes)): these modes keep no
  batches and nothing resumes them, and `artifacts list` shows the store as the interrupted command
  left it.

### artifacts list

`python -m core artifacts list [<kind>]`: one line per record of a kind, or, with no kind, of all
seven under `== <kind> ==` headings. The mode takes no flags.

The columns are the window's, lower-cased: name and created for every kind; then mode, experiment and
amortized for a posterior, mode and experiment for an
observation, check, set and result for a calibration and a diagnostic, and, for a kept training
(`fit`), "for", passes and state; then the note. A record on sets of recordings says its mode as
"sets", "sets, average of 3", "sets, narrowed" or "sets, narrowed average of 3" and, as its experiment,
the one it was made for (a
narrowed posterior's with the observation it was narrowed around, by its name, or by its id once that
observation is gone; an observation's with its count of recordings); a check's set is the design it was
read at; a record of
the earlier design, which an earlier PRISM made, shows its width there and a diagnostic of
that design its variant as its check. A directory with no usable manifest
comes last, as `incomplete  <dir>  -- <reason>`. With no kind, the kinds that hold nothing are
named on a trailing `nothing in:` line.

**Exit codes** as in [Exit codes](#exit-codes): an empty listing exits 0, so a script can tell
"nothing on disk" from a mistake.

### artifacts show

`python -m core artifacts show <kind> <ref>`: one record's manifest, rendered as the window's detail
pane renders it, then `== records ==` and the tail of its `log.txt`, at most the last 1 MiB. The
mode takes no flags. A record an earlier PRISM made is said so first, in the one sentence every
refusal of it gives ("The posterior 'p' was made by an earlier PRISM, which this one cannot read."),
above its manifest. Under each input file stands the copy the record keeps of it, "kept here as" and its
name, or that none is kept, and whether the copy was changed or taken away since. A note follows the manifest when the directory's name disagrees with it, which a
refused rename leaves. A record written outside a run has no log, and says so.

**Exit codes** as in [Exit codes](#exit-codes); a reference that names no complete record is refused.

### artifacts note

`python -m core artifacts note <kind> <ref> --note TEXT`: sets or clears one record's note, and
prints `[prism] <kind> <label>: note = '<text>'` or `note cleared`.

- `--note TEXT` — required: one line of at most 200 characters; `''` clears the note. A note with a newline, or a longer one, is refused `(--note)` rather than trimmed. It is required rather than defaulted, so leaving it off can never clear a note.

A reference that names a leftover directory with no manifest at all, rather than a record, is refused
with a pointer to [artifacts sweep](#artifacts-sweep); one whose manifest does not parse, or declares
another kind, which `sweep` keeps, is refused with none. `artifacts rm` does the same.

**Exit codes** as in [Exit codes](#exit-codes).

### artifacts rm

`python -m core artifacts rm <kind> <ref>`: deletes one record and prints
`[prism] removed <kind> <ref>: <path>`. The mode takes no flags.

It is refused while any other record depends on it. The refusal names every dependent and why: it
names this record as a parent. Delete those first; no flag overrides the refusal. A kept training (`fit`)
that a running process is training is refused too, until that process stops; no flag overrides that
either.

**Exit codes** as in [Exit codes](#exit-codes).

### artifacts sweep

`python -m core artifacts sweep [<kind>] [--yes]`: removes every directory with no `manifest.json`
at all, every loose file sitting directly inside a kind directory, and, with no kind, the legacy
directory an older build left beside the kind directories.

- `--yes` — actually remove them. Without it this is a dry run: it prints exactly what it would remove and removes nothing.

The dry run prints `[prism] would remove ...` lines and then
`[prism] dry run: nothing was removed. Re-run with --yes to remove <n> items.`; with `--yes` each
removal prints `[prism] removed ...`. A directory that holds a `manifest.json` is never swept, even
one this build cannot read or one that declares another kind: it is reported as
`[prism] kept <kind> <dir> -- <reason>` and left where it is (`core.tool.browse._sweep`, and
`core.artifacts.store.ArtifactStore.remove_incomplete` refuses it too). Nothing inside a record's
own folder is offered: the loose-file read never descends into a record, so a record's own files
cannot be reached from here (`core.artifacts.store.ArtifactStore.loose_files`).
Anything written recently is refused at removal, as
[Browsing the store](getting-started.md#browsing-the-store) describes.

**Exit codes** as in [Exit codes](#exit-codes): 0 when everything could be read and every removal
asked for succeeded, or there was nothing to sweep; 1 when something could not be read or removed,
each named on stderr.

### artifacts summary

`python -m core artifacts summary <kind> <ref> [--out PATH]`: the lineage report, this record and
then its parents back through the chain, oldest last; a parent that is gone prints as `MISSING`.

- `--out PATH` — write the report to this file instead of stdout.

With `--out` the report is written with LF line endings, byte for byte what the window's Lineage
report writes, and the mode prints `[prism] lineage report: <path>`. A write that fails is refused
rather than raised.

**Exit codes** as in [Exit codes](#exit-codes).

## Worked examples

The example writes into whatever records root is current when it runs, so the first line points
`PRISM_ARTIFACTS` at a scratch folder, and the real store gains nothing. When you are done, delete
the scratch folder. The hair bundle's folder has to be imported first ([Importing a
model](recordings.md#importing-a-model)).

**A chain of sets of recordings at small sizes.** The prior builds at its full default size, which
took 78 seconds on an RTX 5070 Ti and takes longer on the CPU. The training, its calibration and the
inference run at sizes that show the chain working and mean nothing more.

```bash
export PRISM_ARTIFACTS="$HOME/prism-scratch"    # PowerShell: $env:PRISM_ARTIFACTS = "$HOME\prism-scratch"
python -m core prior     --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --name demo_prior
python -m core sets train --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --prior demo_prior --experiment development --pass-rows 256 --validation-rows 128 --max-passes 3 --name demo_posterior
python -m core sets sbc   --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior demo_posterior --design spontaneous-pair --observations 8 --seed 7
python -m core sets infer --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior demo_posterior --cell Resources/Models/hairbundlegatingspring3d/cells/master_spont_tier1.txt --design bench --name demo_inference
python -m core artifacts summary inference demo_inference
```

The last line prints the inference's lineage, back through its observation and its posterior to the
prior. Running `sets sbc` again with `--seed 7` repeats its calibration set on the same device.

## Commands that are gone

The command line once ran the stages and the checks of the design PRISM trained before sets of
recordings, the earlier design, too. These commands are gone with it; the records they wrote stay in
the store, where [artifacts](#artifacts) lists, shows and deletes them and no loader reads them,
and the links other pages make to them land here.

### train

Trained an amortized posterior of the earlier design on a stored prior, over a simulation cache it kept.
[sets train](#sets-train) trains a set posterior in its place.

### validate

Calibrated a posterior of the earlier design without an observation: SBC, TARP and one verdict.
[sets sbc](#sets-sbc) calibrates a set posterior at a design, and [sets pass-rule](#sets-pass-rule)
judges one by the pass rule.

### infer

Ran a posterior of the earlier design on one observation, simulated from a cell or built from recordings.
[sets infer](#sets-infer) runs a set posterior on bench recordings or on a cell simulated at a design.

### tsnpe

One narrowing round of the earlier design: a region around an observation, then a training on the prior
restricted to it. [sets round](#sets-round) narrows a set posterior.

### smoke

Ran the earlier design's stages end to end at tiny sizes, the prior, a training, its calibration and an
inference on a simulated cell, as the card's check after a change to code that moves tensors.
[sets smoke](#sets-smoke) runs the route of sets of recordings end to end on the card.

### sbc

Repeated the rank-uniformity test (SBC) on one posterior of the earlier design, each repeat on a fresh
calibration set, to measure its run-to-run spread. [sets sbc](#sets-sbc) calibrates a set posterior.

### The earlier design's identifiability checks

Three checks of what a posterior of the earlier design measured, or whether the information was there at
all, the modes of an `identifiability` family of that design: `rotation` decomposed a trained
posterior's Fisher eigenbasis; `laplace` read the Laplace marginal spread of every parameter at a
cell's ground truth and at draws from the training prior; and `jacobian` drew the degeneracy map at a
cell's ground truth, with no posterior. [sets input-use](#sets-input-use) reads how much a set
posterior uses each part of its input, and the [identifiability](#identifiability) family of today
reads how well a set posterior's representation, or statistics alone, tell each parameter at a few
points of the box.

### ablation

Which conditioning channels a posterior of the earlier design could see.
[sets input-use](#sets-input-use) answers the same question of a set posterior.

### probes

Checks of the earlier design's chi probe settings on a lab's own cell or prior.

### probes band

Whether the configured chi band and drive held for a cell.

### probes mask

Why training threw chi probes out, over a prior.

### probes drive

How hard a lab could drive a cell.


## Where the old scripts went

The tool replaced a folder of scripts, each of which read its settings from the environment, and an
interactive prompt interface. `smoke_train.py` became `smoke`, `sbc_characterize.py` `sbc`,
`posterior_identifiability.py`, `identifiability_offgt.py` and `degeneracy_map.py` the three modes
of the earlier design's `identifiability` family, and `channel_ablation.py` `ablation`;
`chi_f0_sweep.py`, `chi_mask_audit.py` and `build_master_cells.py`, which measured the chi band and
drive, audited masked probes and chose
the master cells, were archived and rebuilt as the three `probes` modes. Those commands checked
the earlier design, and they are gone with it ([Commands that are gone](#commands-that-are-gone)): of
what they did, the `sets` family keeps the card test ([sets smoke](#sets-smoke)), a calibration
([sets sbc](#sets-sbc)) and the use of each part of a posterior's input
([sets input-use](#sets-input-use)), for a set posterior; nothing keeps the probe checks. The
remaining scripts were archived with no replacement, and the interactive prompt interface was
retired: every setting is now a flag, and the tool never prompts.
