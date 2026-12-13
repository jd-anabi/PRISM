# The command-line tool

Checked against commit ff7f5cb7.

`python -m core <subcommand> [<mode>] <flags>` is PRISM's command-line tool (`core.tool`). It takes
flags only and never prompts, so a run can be written down and repeated. This page lists every
subcommand, mode and flag: the conventions and the shared flag groups first, then one section per
command, in the order `python -m core --help` lists them, then worked examples. Where a command's
`--help` states a flag's default, it ends the flag's help with a `(default ...)` clause, and the
flag's entry here ends with the same clause. The examples are run from the repository root, as
[Launching PRISM](getting-started.md#launching-prism) explains.

## Conventions

- **References.** Wherever a flag or an `artifacts` mode asks for a record (`--prior`,
  `--posterior`, `--observation`, `<ref>`), it takes the record's name or its bare id,
  as [The artifact store](getting-started.md#the-artifact-store) describes. That section also says
  what a record holds and what the kinds, names and ids are, and
  [Inputs and records](getting-started.md#inputs-and-records) says where each run saves.
- **Run plans.** The window fills the settings of every step from a plan file
  ([Run plans](recordings.md#run-plans)); the tool reads none, and takes most of the same settings as
  flags. The slots, the lock-in limit, the rotation and typed units have none (the tool takes
  `core/config.py`'s values and the model's units file), and the expected epochs are the window's
  alone.
  The four keys a plan adds to the refusal registry (`plan`, `chi_mode`, `reparam_rotate` and
  `expected_epochs`) map to no flag in the tool's table (`--chi` sets chi mode, but no refusal of the
  tool's carries the key), so a refusal that names one is the window's and never the tool's.
- **Experiment files.** The [sets](#sets) family reads one, named by its name with `--experiment`,
  or with `--design` for the design `sets sbc` calibrates at and `sets ppc` and `sets step` check at: the file of that name, with `.json`, in
  the model's `experiments/` folder ([The experiment file](recordings.md#the-experiment-file)). So
  `experiment`, the key of an experiment file's refusals and of what a model cannot take of one,
  maps to `--experiment` in the tool's table, and `design`, the key of a design's, to `--design`.
  No other subcommand takes an experiment.
- **What goes where.** The tool's own framing lines (`[cfg]`, `[prism]`, `[smoke]`, and the `artifacts`
  family's listings and reports) are prints on stdout. They
  are not records, so no `log.txt` holds them. A stage's messages are records: information goes to
  stdout as the bare message, and warnings and errors go to stderr with the prefix `warning: ` or
  `error: ` (`core.tool.logging_console`); the record the run writes keeps them all in its
  `log.txt`. A library's logging records go to stderr whatever their level
  (`core.tool._library_record_sink`), but a library's own prints still reach stdout: during `train`,
  `tsnpe` and `smoke`'s posterior stage, sbi prints its epoch counter and its training summary
  there. It prints its convergence line when the early-stop patience ends training, which a run the
  `--max-epochs` ceiling stops rarely does. No log keeps them. A Python warning, such as a
  masked-probe notice or a pre-flight warning about a recording length, prints in Python's own form
  on stderr, and the run's `log.txt` keeps it too. Refusals and usage errors go to stderr
  ([Exit codes](#exit-codes)).
- **The parameter order is printed on every run.** Every command that builds a configuration opens
  with its `[cfg]` lines: the model, the observation mode and the device; the cell and bounds files;
  in chi mode the probe settings; then the ND order, the rescale order and the forcing order
  (`core.tool.config_args.describe`); the [sets](#sets) modes print `mode=SETS`, the kind of
  observation they read, and no cell, chi or forcing line. The simulators bind parameter columns by
  position, so a bounds file whose order differs from the one a command assumes mis-binds values
  with no error and no crash. The printed order, beside the bounds path, is the only place that
  difference shows.
- **Defaults stay with their stage.** A value flag is forwarded only when it is given
  (`core.tool.config_args.knobs`), so the stage's own default applies: the one `core/config.py` or
  the stage's signature holds, which is the one each entry below states. The exceptions are
  `validate --seed`, `sets train --seed` and `sets timing --seed`: when none is given the tool draws
  a seed and passes it, so the record names the seed it ran with (a resumed set training takes its
  own instead). Such a run is therefore not reproduced from its command line alone: the seed it drew
  is recorded in its manifest, to be given back with `--seed`.
  `--budget-minutes` of `sets train` and `sets timing` is the one value the tool converts: it is
  given in minutes and handed to the trainer in seconds; the tool refuses a budget that is not a
  finite number of minutes above 0 itself, in the minutes typed. `smoke` and `sets smoke` are the
  other way round: their defaults are their own small sizes, which they always pass.
- **Flags in full.** argparse accepts an unambiguous prefix of a long flag on every command except
  the `probes` and `sets` modes, which refuse abbreviations so that a flag typed from habit cannot
  silently set a longer one. This page always writes flags in full.
- **`--help` costs nothing.** It builds the parser only, which imports no torch, so it answers at
  once and needs no graphics card. A command imports its heavy modules after its flags parse.

## Shared flags

Four groups of flags are added by helpers in `core.tool.config_args` and mean the same on every
command that takes them. Each command's section lists them again, briefly, with the default its own
`--help` states.

### Configuration flags

Taken by `train`, `validate`, `infer`, `tsnpe`, `sbc`, the three `identifiability` modes, `ablation`
and `smoke`. The `probes` modes take `--bounds`, `--model` and `--device` only, because each sets its
own observation mode, and so do `prior`, whose prior is no observation, and the `sets` modes, whose
recordings are no chi observation, all but `sets smoke`, which takes `--device` alone: its model and
bounds file are its own. `artifacts` takes none of them.

- `--bounds PATH` — required. The bounds file declares which parameters are inferred, in what order
  and over what box, and whether a drive is declared (a Forcing section). With `--no-chi`, a bounds
  file with a Forcing section gives forced mode and one without gives spontaneous mode; `--chi` gives
  chi mode either way ([Observation modes](recordings.md#observation-modes)). What a command loads
  is checked against it before anything is spent
  ([The artifact store](architecture.md#the-artifact-store) lists every check each loader makes). A
  prior's mode is not checked, so one prior serves every mode over the same box.
- `--model NAME` — the model. Without it, the model folder the bounds file is in, upper-cased: a
  file in `Models/nadrowski/bounds/` gives NADROWSKI, the folder above `bounds/`, and a file in a
  folder of any other name, such as `elsewhere/shm/`, gives that folder's, SHM. A name that is
  neither a built-in model nor a user model eligible for inference is refused
  (`core.tool.config_args.make_cfg`); [prior](#prior) and the [sets](#sets) family also take a
  model of one's own whose drives enter at its entry points, which every other command refuses.
- `--chi` / `--no-chi` — chi mode on or off. The default is `core.config.CHI_MODE`, which is off, so
  every chi command passes `--chi`. A posterior loads only in the mode it was trained in, so keep the
  flag the same along a chain.
- `--chi-k K` — the probes per observation, 6 by default: the count a simulated observation is
  measured at, and the count the Fisher rotation and `identifiability jacobian` use. Training draws
  its own count for every batch, from 2 up to the network's 12 probe slots, so `--chi-k` does not
  reach it.
- `--device auto|cpu|cuda` — where the run computes. `auto`, the default, takes a CUDA card of
  compute capability 8.0 or above, else Apple's MPS, else the CPU; `cpu` forces the CPU; `cuda`
  requires the card and is refused `(--device)` when it is absent or below 8.0
  (`core.config.detect_device`). The device sets the hardware batch, 2,048 rows on a CUDA card and 64
  elsewhere. The device type and its number type are part of a simulation cache's identity: a run
  on another device starts a cache of its own, while `cuda` and `auto` on a qualifying card share
  one.

### Naming flags

Taken by every command that writes a record except `smoke`, whose `--save` names what it builds,
and `sets smoke`, which names nothing: the five stages, the other `sets` modes, `sbc`, the
`identifiability` modes, `ablation` and the `probes` modes.

- `--name NAME` — names the record the command writes; `''`, the default, leaves it unnamed. A taken
  name is refused when the stage starts, before anything is spent. `infer` and `sets infer` name
  only their inference.
  What a name may hold is in
  [The artifact store](getting-started.md#the-artifact-store).
- `--note TEXT` — free text recorded in the record's manifest; `''`, the default, means no note. It
  must be one line of at most 200 characters (`core.refusals.NOTE_MAX_CHARS`), checked once, before
  the command does anything else (`core.tool.main`): a longer or multi-line note is refused
  `(--note)`, never trimmed.

### Training-cache flags

Taken by `train`, `tsnpe` and `smoke`, the commands that simulate training rows. A training run
commits its rows to a simulation cache batch by batch (`train` and `tsnpe` every
`--checkpoint-every` batches, `smoke` only with `--checkpoint`). The cache's directory is named by
the run's identity: the prior's fit, the box, the observation mode, the batch count, the rows per
batch, the device and more (`core.artifacts.identity.SimulationIdentity`). A later run with the same
identity finds that cache; the flow's settings are not part of it.

- `--resume auto|require|never` — what to do with this run's own cache. `auto`, the default,
  resumes it when it holds committed batches and starts it otherwise. `require` resumes it, and
  refuses `(--resume)` when there is none to resume, so a run you meant to continue cannot silently
  start again from zero; the refusal names the directory it looked in, then lists each committed
  cache one setting away, at most three, a line each, and `(--resume)` ends the last of them. `never`
  starts a new cache, and refuses `(--resume)` when this run's own cache already holds batches,
  rather than overwrite them. With checkpointing off there is no cache, so `require` and `never` are
  refused `(--resume)`.
- `--new-run` — consent to start a new cache when a committed cache exactly one setting away
  exists. Without it that case is refused before the Fisher step and before any simulation, naming
  the setting and both values `(--new-run)`: a cache one setting away is almost always the same
  experiment with something nudged by accident. It silences that refusal and nothing else; it never
  forces a fresh start over this run's own cache. A cache two or more settings away is taken as a
  different experiment: the run starts its own cache with a warning that lists the other caches and
  the first setting each differs in.

A resume never simulates again a batch that the state file it read commits, and prints
`[checkpoint] resuming at batch <k>/<N> from <dir> (...)`. When `state.pt` cannot be read, it
resumes from `state.prev.pt`, a generation back, with a warning, naming the shard files it leaves
in place: stop the run while it is still on its first batch, where a stop commits nothing, and resume
again; if `state.pt` reads then, nothing is lost. Only if it is really damaged, copy `state.prev.pt`
over it in the cache's folder before resuming; that run then sets those files aside. Left to run, it
simulates those batches again, and a later load may refuse the leftovers as overlapping. A cache
that a resume refuses as holding two shards that overlap names both: move the one that does not fit
the committed run, with its `th_` twin, into the cache's `uncommitted` folder, as the message says,
and resume again. On `train` and `smoke`, a rotated
run's resume reuses the Fisher rotation stored with the cache instead of computing a new one
([Randomness and reproducibility](rules-and-traps.md#randomness-and-reproducibility) says why); it
prints `Reusing the Fisher rotation stored with the training checkpoint (...)` before the resume
line. A `tsnpe` round never computes a rotation, resumed or not: it prints
`[tsnpe] basis: reusing the PARENT posterior's rotation ...` instead. So the three Fisher settings
(`--fisher-m`, `--fisher-dz`, `--fisher-points`) do nothing on a resume, and the posterior's record
writes them as null: they are written only when the Fisher ran in that process. The rotation's
eigenvalues carry over, from the cache's header (`"fisher_eigenvalues"`); a cache written before the
header kept them still resumes, its log saying so, and the posterior records them as unknown.

**Kept trainings.** On `train` and `tsnpe`, with the cache kept (`--checkpoint-every` above 0), the
flow's fit is saved too, after every pass, as a kept training: a record of the kind `fit`, which
`artifacts list fit` lists with the posterior it is for, the passes saved and its state. A Ctrl-C, a
crash or a power cut while the flow trains keeps it at its last saved pass; Ctrl-C prints
`[fit] the training stopped after pass <n> and is kept as fit <id> (stopped on purpose).` A new
training whose rows and settings match a kept one names it before its fit, and starts a new one all
the same. The same command with `--resume-fit <id>` continues the kept training: it takes every
setting not given from the kept training's own record, the name and the note included, reads the
cache back without simulating again, and goes on from the last saved pass. Before anything is read,
a setting given that differs from the kept training's is refused, naming its flag; so is a difference
in its rows that a flag answers (`--prior`, `--num-runs`, `--run-size`, `--model`, `--device` or
`--bounds`; a units file that differs is named with no flag, as the tool has none), and so is a
training kept in the other kind of observation, a frequency response or not, which is named as the
kind of observation and ends `(--chi)`: give `--chi` or `--no-chi` as it was kept. Any other
difference in its rows and a change since it was kept in the code that builds or trains the network,
in a configuration constant that code reads or in the libraries, is refused too, naming what differs
and ending `(--resume-fit)`: the first is answered by giving the command what the training was kept
with, the others by nothing while the change stands. A kept narrowing round resumes only through
`tsnpe`, in its own region: `train --resume-fit` refuses it at once, ending `(--resume-fit)`. Once
the rows are read back, a kept
training whose split, network shape or fitted standardisers no longer come out as they were kept is
refused and marked as one that cannot be resumed, saying why. Once the posterior is written, the kept
training is removed; `artifacts rm fit <id>` removes one by hand, and refuses one a process is
training. `sets train` keeps its trainings the same way, after every pass, with no simulation cache
and none of these flags, since it draws its rows fresh every pass; [sets train](#sets-train) says how
it resumes one.

### Acceptance flags

A posterior that a narrowing round (`tsnpe`, or `sets round` for a set posterior) trained is valid
only near the observation its region was drawn around, so the tool refuses to load one unless told
to, and `infer`, `sets infer` and `sets ppc` refuse to run one on any other observation unless told
to. These two flags are the only ways past those two refusals: `--accept-truncated` answers the load
refusal (`core.artifacts.store.ArtifactStore.load_posterior`, and for a set posterior
`core.SBI.set_records.load_set_posterior`), and `--accept-other-observation` the other. They map one
to one onto `core.artifacts.Accept`, and each use is recorded in what the run writes
([The artifact store](getting-started.md#the-artifact-store)). A narrowing round drawn from a
narrowed parent around another observation is refused outright ([tsnpe](#tsnpe),
[sets round](#sets-round)), and so are recordings of another design than a narrowed set posterior's
round, whatever is given.

- `--accept-truncated` — load a non-amortized (narrowed) posterior. Taken by `validate`, `infer`,
  `tsnpe`, `sbc`, `identifiability rotation`, `identifiability laplace` and `ablation`, the commands
  that load one of today's posteriors, by `sets infer`, `sets sbc`, `sets ppc`, `sets pass-rule`,
  `sets step`, `sets input-use` and `sets round`, the modes that load a set posterior, and by
  `sets average`, to average the narrowed trainings of one narrowing round.
- `--accept-other-observation` — `infer`, `sets infer` and `sets ppc`: run a narrowed posterior on
  an observation other than its region's. A simulated inference always needs it for a narrowed
  posterior: re-simulating a cell draws new noise, so the observation can never be the region's own.

## Environment variables

The tool reads no environment variable itself; every setting is a flag. PRISM reads four, and
`python -m core --help` names them:

| variable | what it sets | when it is read |
|---|---|---|
| `PRISM_RESOURCES` | the inputs root | see [Inputs and records](getting-started.md#inputs-and-records) |
| `PRISM_ARTIFACTS` | the records root | see [Inputs and records](getting-started.md#inputs-and-records); the tool resolves it once, when a command starts, except for `smoke` and `sets smoke`, which use another root |
| `PRISM_VRAM_CEILING_GIB` | the GiB one simulation batch may plan to hold on the card; 0 or unset is automatic; in the window, a number here takes precedence over the memory limit kept in Settings; a value that is no number (a word, an infinity, NaN, or more GiB than can be counted in bytes) is ignored, with a warning | afresh for every batch plan |
| `PRISM_MEM_LOG_EVERY` | the batches between `[mem]` memory lines, 250 when unset; a value that is not a whole number of at least 1 is taken as unset, with a warning | once, when the memory planner is first imported |

The last two are read by the memory planner (`core.SBI.memory`), never by the tool, and are
deliberately not flags: they change how a batch is planned in memory, or how often memory is
reported, never the rows it produces. The window keeps the first in Settings (This computer); in a run
of the tool only the variable sets it. [The inference settings](window.md#the-inference-settings)
says what the ceiling buys and how to size it.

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
  verdict is FAIL, an empty `artifacts list` and a probe check that recorded "no clear oscillation"
  all exit 0.
- **2, a usage error.** Most are argparse's own: an unknown subcommand, mode or flag, a missing
  required flag, a value that is not one of the choices or does not parse, an unknown
  `smoke --stages` entry. argparse prints a usage line, then
  `python -m core [<command>]: error: <message>`. A flag combination that only the built
  configuration can judge is a usage error too (`core.tool.config_args.UsageError`), printed as
  `prism <subcommand>: usage: <message>`: the recording rules of [infer](#infer), the resume rules
  of [smoke](#smoke), and the forms of `--experiment`, `--design`, `--set` and `--recording` in
  [sets](#sets).
- **1, a refusal.** A refusal prints one line, `prism <subcommand>: refused: <message> (<flag>)`,
  ending with the flag that answers it, for example `(--n-cal)` (`core.tool.fields.FLAG`). A missing
  or blank `--bounds`, `--cell`, `--spont` or `--forced` file is such a refusal, and names its flag
  (`core.refusals.require_file`), once the model is known, and so is a line of a bounds file's three
  sections that is not a parameter with its two limits, named by its number, ending `(--bounds)`
  (`core.Helpers.file_manager.parse_bounds_file`). Without `--model`, the model is read from
  the file's folder: the one above `bounds/` for a file in a model's `Models/<model>/bounds/`, else
  its parent. So a `--bounds` that is blank or outside a folder named for a model is refused first
  as an unsupported model, ending `(--model)`; one in a folder named for a model, such as
  `elsewhere/shm/`, is read as that model's, as `--model` says above. A refusal that carries no
  flag ends at the message: a record
  reference that resolves to nothing (`--prior`, `--posterior`, `--observation`, or an `artifacts`
  mode's `<ref>`), `--resume require` with no cache to resume, a missing units file (the tool has no
  units flag), and a rule two settings answer together. The narrowed-parent rule of
  [tsnpe](#tsnpe) ends `(--observation)`, and the posterior refusals of [ablation](#ablation) and of
  [identifiability laplace](#identifiability-laplace) end `(--posterior)`, as do those of
  [sets infer](#sets-infer) and [sets average](#sets-average), a reference that resolves to nothing
  among them. A kept training that cannot be resumed for a reason no setting of the command
  answers (its code, a constant, a library or its cache changed, or its rows read back do not give its
  fit; [Training-cache flags](#training-cache-flags)) is refused ending `(--resume-fit)`, the flag that
  named it. An error raised as a plain `ValueError`, such as a failed probe measurement that
  [identifiability](#identifiability) finds after simulating, prints
  `prism <subcommand>: refused: <error class>: <message> [raised at <file>:<line>]`, and so does a
  missing file that no check covers. Anything else is a bug: the traceback, then
  `prism <subcommand>: *** FAILED ***`. An `artifacts sweep` that could not read or remove something
  exits 1 too.
- **130, Ctrl-C.** `prism <subcommand>: interrupted: ` and advice for what was cut short: the
  `interrupt_note` a family's parser sets, where it sets one (`core.tool.probes`, `core.tool.browse`,
  `core.tool.sets`), else the generic advice.
  - `smoke`: for the case where a `[checkpoint]` line said batches were saved, the flags to re-run
    with to continue them ([smoke](#smoke), `core.tool._smoke_interrupt_advice`);
  - the `probes` modes: a check writes its record only when it finishes, so nothing is left, and the
    same command starts it again;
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
    `artifacts list calibration` shows them, newest first; the same command runs the rule again,
    every check with it;
  - `sets step` and `sets input-use`: each check writes its record only once it is whole, so nothing
    was kept, and the same command starts it again;
  - `sets timing`: it keeps no training and writes its record only once it is whole, so nothing was
    kept, and the same command starts it again;
  - `sets smoke`: each stage's records are written as the stage ends, in the store its `[smoke]` line
    names; the stage stopped kept nothing of its own, but a training or a round stopped after a saved
    pass is kept, as a `[fit]` line says; nothing resumes the card test, and the same command runs it
    again, in a fresh store unless `--store-root` names one;
  - every other command: the generic advice, that the record being written was removed and, if a
    `[checkpoint]` line said batches were saved, the same command with `--resume require` continues
    them, and, if a `[fit]` line said the training is kept as fit `<id>`, the same command with
    `--resume-fit <id>` continues it.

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
`(--model)`, a bounds file of another model's folder or one that does not name the model's
parameters `(--bounds)`, and any setting out of range, naming its flag: a count below 1, a
`--min-cluster-size` below 2, a negative `--sweep-batch`, a `--walk-step` or `--stability-units`
that is not positive, and a `--stability-units` that holds no fine step or more fine steps than the
kernel counts exactly. On a box that declares the temperature `T` in place of the force scale it
refuses, there too, units that name no force unit or no length unit, which the force scale is
derived with; the line ends at the message, as the tool has no units flag.

**Exit codes** as in [Exit codes](#exit-codes).

## train

Trains an amortized posterior (neural posterior estimation) on a stored prior: it computes the
Fisher rotation when the configuration rotates (`core.config.REPARAM_ROTATE`, on), simulates the
training rows batch by batch, and fits the flow.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags); in chi mode it sets the Fisher rotation's probe count, and the posterior's record keeps it (`identifiability rotation` reports it as the probes supplied), while the training rows draw their own (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--prior REF` — required: the prior to train on, by name or id.
- `--num-runs N` — training batches to simulate; every row of a batch shares one (t_scale, T_obs) operating point, so this is also the training set's operating-point diversity (default 5000).
- `--run-size N` — ceiling on simulations per training batch; 0 = the hardware batch (default 0).
- `--hidden-features N` — flow width per transform (default 128).
- `--num-transforms N` — flow depth (default 8).
- `--learning-rate X` — Adam learning rate (default 0.001).
- `--stop-after-epochs N` — early-stopping patience, in epochs (default 20).
- `--max-epochs N` — a ceiling on training epochs, handed to sbi. sbi counts epochs from 0, so at most N + 1 run. A run the ceiling stops keeps its last epoch's network, not its best, unless the early-stop patience ran out on that epoch too: sbi restores the best network only when the patience ends training (default no ceiling).
- `--fisher-m N` — ensemble per latent perturbation for the Fisher rotation (default 48).
- `--fisher-dz X` — latent central-difference step of the Fisher rotation (default 0.1).
- `--fisher-points N` — operating points the Fisher rotation is averaged over (default 8).
- `--checkpoint-every N` — batches between commits of the simulation cache; 0 keeps no cache, so nothing can resume (default 50).
- `--resume-fit REF` — resume the kept training REF, by the id `artifacts list fit` prints, on its own settings: a setting given must be the one it was trained with; see [Training-cache flags](#training-cache-flags) (default a new training).
- `--resume auto|require|never` — see [Training-cache flags](#training-cache-flags) (default auto).
- `--new-run` — see [Training-cache flags](#training-cache-flags).

Which training settings are part of the cache's identity is in
[Training-cache flags](#training-cache-flags); the window trains no posterior of today's design.

**Writes** a posterior record whose parents are the prior and, with checkpointing on, the simulation
cache, then prints `[prism] posterior <name>__<id>  <path>`. The cache itself is committed as the
run goes and keeps no `log.txt`. On the way it prints:

- `[budget] <N> batches x <R> rows = <T> training rows`, always, before anything is simulated;
- when it starts a new cache, `[checkpoint] writing to <dir> every <n> batches (...)`, with the
  cache's expected size and the free disk;
- on a run that resumes nothing, the Fisher rotation's lines
  (`Computing decorrelating Fisher rotation ...` and the `[fisher]` lines); on a resume, the resume
  lines of [Training-cache flags](#training-cache-flags) instead;
- in chi mode, `[chi] masked probes: ...`, the run total of masked probes over the batches its scope
  names;
- on a box that declares temperature in place of the force scale, `[tier1]` lines: the force scale
  it derives over the prior and, in chi mode, the chi drive amplitude that follows from it;
- with `--checkpoint-every 0`, among its first lines,
  `[fit] the simulation set is not kept (checkpointing off), so this training is not saved as it goes and cannot be resumed.`;
- while the flow fits, one record per epoch,
  `[fit] epoch <n>: training loss <a>, validation loss <b>, took <s> s, epochs since the best <k>`
  (`core.SBI.fit_state.fit_epoch_line`), which the record's `log.txt` keeps; with the cache kept, each
  follows its pass's `[fit] saved after pass <n>.`;
- when the training's loss figure cannot be drawn or saved, a warning that says so and why; the
  posterior is saved all the same, without that figure, and its `loss.npz` holds the curves;
- when the cache holds shards an earlier save left uncommitted, the line that sets them aside, which
  asks nothing of you and deletes nothing, or, on a resume that could not read `state.pt`, a warning
  instead, answered as [Training-cache flags](#training-cache-flags) says.

**Rules**, each checked before the Fisher step and before any simulation:

- the prior is loaded against `--bounds` and refused on a mismatch in model, ND parameter set or
  order, ND box or log-box mask;
- every setting above is refused out of range, naming its flag;
- a committed cache one setting away is refused unless `--new-run` is given, and one two or more
  settings away gives a warning only ([Training-cache flags](#training-cache-flags));
- with `--resume require`, a run with no cache to resume is refused, and with
  `--checkpoint-every 0` both `--resume require` and `--resume never` are refused, because no cache
  is read or written;
- a resume reuses the cache's stored rotation, so `--fisher-m`, `--fisher-dz` and `--fisher-points`
  have no effect on it, and the record writes them as null;
- with `--resume-fit`: an id no kept training has, a kept training that cannot be resumed (a running
  process holds it, its cache is gone, or its code, a constant or a library changed since it was kept,
  naming which), `--checkpoint-every 0` and `--resume never` are refused, and so is a setting given
  that differs from the kept training's, naming its flag, or a change in its rows (the prior, the box,
  the batch count, the kind of observation `(--chi)`). A kept narrowing round is refused at once
  `(--resume-fit)`: `tsnpe --resume-fit` resumes it. A kept training whose saved header or passes
  cannot be read at that moment (a
  file another program holds reads so too) is refused before the cache is read and left as it was, to
  be tried again; one saved in another format is refused and marked as one that cannot be resumed.
  After the cache is read back, a kept training whose rows do not give the kept fit is refused, and
  marked as one that cannot be resumed.

**Exit codes** as in [Exit codes](#exit-codes). After Ctrl-C, if a `[checkpoint]` line said
batches were saved (`[checkpoint] stopping: saving ...` is the one an interrupt prints), the same
command with `--resume require` continues from the last saved batch; with checkpointing off, nothing
simulated is kept. If a `[fit]` line said the training is kept as fit `<id>`, the same command with
`--resume-fit <id>` continues the fit from its last saved pass.

## validate

Calibrates a posterior without an observation: a calibration set drawn from the posterior's own
prior and simulated, then the rank-uniformity test (SBC) for every parameter and the joint coverage
test (TARP), ending on one verdict.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags) (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the posterior to calibrate, by name or id; its own training prior is loaded with it.
- `--n-cal N` — calibration datasets to simulate (default 2000).
- `--cal-n-scales N` — (t_scale, T_obs) operating points the calibration set is spread over: t_scale's effective sample size, not a speed dial (default 200).
- `--posterior-samples N` — posterior draws per calibration dataset (default 1000).
- `--seed N` — the calibration set's random seed, a whole number from 0 up to 2^64 − 1 (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a calibration record whose parents are the posterior and its prior. After the `[cfg]`
lines it prints `[prism] prior: <ref> (the posterior's training prior)`, then the rank tests
(`SBC uniformity checks:`), the coverage test (`TARP: ...`) and the informativeness estimate, then
the `[verdict]` record, and last `[prism] calibration <name>__<id>  <path>`. For a narrowed
posterior the calibration set is drawn from the prior restricted to its region, and the fraction of
prior draws the region kept is printed.

- The verdict is PASS when every parameter's rank test reaches KS p ≥ 0.05 divided by the number of
  parameters and the joint coverage test reaches KS p ≥ 0.05. The `[verdict]` record gives the rule,
  the seed, one row per parameter and the coverage row; the record keeps the same in
  `results.verdict`. A FAIL is a result: the record is written the same way and the command exits 0.
  [Reading calibration honestly](science.md#reading-calibration-honestly) says what a verdict can
  and cannot show.
- The record keeps the seed in `results.seed` and the acceptances the posterior was loaded under in
  `results.accepted`.
- With `--seed`, a calibration set repeats: on one device the same seed draws the same set and
  reaches the same verdict, bit for bit on the CPU and not bitwise on a CUDA card, where a verdict at
  its threshold can differ. The stream never replays the one a training run with that seed used.
- The prior is always the posterior's own, read from its manifest, so `validate` takes no `--prior`.

**Repeating a calibration from its record.** `python -m core artifacts show calibration <ref>`
prints:

- the posterior under Parents (`parents.posterior`, an id);
- the calibration's settings under Knobs (`config.n_cal`, `config.cal_n_scales`,
  `config.num_posterior_samples`, and again in `results`);
- the seed, under Body, as `results.seed`.

A repeat also needs four things:

- the bounds file the calibration ran with, `inputs.bounds`, printed relative to the inputs root, so
  put `Resources/` in front of it; a record made before each model's inputs moved into the model's
  own folder prints `Bounds/<model>/<file>`, which is now `Models/<model>/bounds/<file>`;
- chi mode, given as `--chi`, when `config.chi_mode` is true;
- the device the record names, `config.device`, given as `--device`: a seed repeats only on one
  device, and nothing checks the device;
- the acceptance `--accept-truncated`, when `results.accepted` lists `truncated`.

```bash
python -m core validate --bounds Resources/<inputs.bounds> [--chi] --device <config.device> --posterior <parents.posterior> --n-cal <n_cal> --cal-n-scales <cal_n_scales> --posterior-samples <num_posterior_samples> --seed <results.seed> [--accept-truncated]
```

**Refuses** a taken name; a count below 1; a seed outside its range `(--seed)`; a posterior that
does not match `--bounds`; and a narrowed posterior without `--accept-truncated`.

**Exit codes** as in [Exit codes](#exit-codes); a FAIL verdict exits 0.

## infer

Runs a posterior on one observation: simulated from a cell's ground truth (`--cell`), or built from
measured recordings (`--spont` and its companions).

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags); in chi mode, the probes a simulated cell is measured at, while recordings bring their own count, one per `--forced` (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — names the inference only; see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the posterior to run, by name or id; its own training prior is loaded with it.
- `--cell PATH` — simulated: the cell file whose ground truth is re-simulated at `--t-obs`. Exactly one of `--cell` and `--spont` is required.
- `--spont PATH` — experimental: the passive (unforced) recording.
- `--t-obs S` — required: the observation length in seconds, the recordings' length or the length the cell is re-simulated at.
- `--forced PATH[@HZ]` — experimental: a driven recording, and in chi mode the frequency in Hz it was driven at; repeatable.
- `--drive NAME=VALUE` — forced mode: the drive the recording was made at, in SI units; once per forcing parameter the bounds file declares.
- `--f0-si X` — chi mode: the physical drive amplitude every probe was driven at, in newtons.
- `--n-samples N` — posterior draws for the corner plot, the posterior predictive check and the summary (default 1000).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).
- `--accept-other-observation` — see [Acceptance flags](#acceptance-flags).

**Writes** two records, an observation and an inference, and prints one line for each:
`[prism] observation _unnamed__<id>  <path>`, then `[prism] inference <name>__<id>  <path>`. The
observation is never named on this path, so refer to it by the `<id>` part of its line, as
`tsnpe --observation` does; `python -m core artifacts list observation` lists it too. The
per-parameter summary is logged as `[infer] posterior summary (5 % / median / 95 %):` and kept as
`results.posterior_summary` (`q05`, `median`, `q95`), with `results.ground_truth` for a simulated
cell. Pre-flight
warnings go to stderr: a recording length outside the training range, a cell value the bounds file
does not declare (ignored), a simulated truth outside the training distribution, and a truth outside
a narrowed posterior's region.

**Rules** for the recordings, set by the observation mode the bounds file and `--chi` give
([Observation modes](recordings.md#observation-modes)). They are checked before the posterior loads,
and each is a usage error. The three mode rules are `core.tool.config_args.recording_set`'s:

- chi mode: at least one `--forced PATH@HZ`, every one with the frequency it was driven at, plus
  `--f0-si`; `--drive` is not taken. The path is split at its last `@`.
- spontaneous mode: `--spont` alone; `--forced`, `--drive` and `--f0-si` are not taken.
- forced mode: exactly one `--forced PATH` without `@HZ`, plus `--drive NAME=VALUE` naming exactly
  the forcing parameters the bounds file declares; `--f0-si` is not taken.

The fourth is `core.tool.stages._infer`'s: `--cell` excludes `--forced`, `--drive` and `--f0-si`,
which describe measured recordings. A simulated cell brings its own drive: in forced mode it is
re-simulated with the drive its cell file states, and in chi mode it is probed at the configured
multiples of its own peak frequency, and the drive in its cell file is ignored.

[Recording files and drive frequencies](recordings.md#recording-files-and-drive-frequencies) and
[Recording length](recordings.md#recording-length) say what the recordings must be.

**Refuses** a taken name, a `--t-obs` of 0 or less, an `--n-samples` below 1, a posterior that does
not match `--bounds`, a narrowed posterior without `--accept-truncated`, and a narrowed posterior run
on any observation but its region's own without `--accept-other-observation`, which a simulated cell
always is. Every recording file is checked before any is read, and recordings that build another
observation than a narrowed posterior's own are refused once they are built, before their
observation is written.

**Exit codes** as in [Exit codes](#exit-codes).

## tsnpe

One narrowing round (TSNPE): it draws a region around an observation along a parent posterior's
Fisher directions, then trains a new posterior on the parent's prior restricted to that region. The
result is valid only near that observation.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags); in chi mode the observation's own probe count replaces it (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the parent posterior the region is measured in, by name or id.
- `--observation REF` — required: the observation the region is drawn around, by name or id; [infer](#infer) prints its id.
- `--directions N` — directions to truncate: the leading Fisher directions of a rotated posterior, or the leading parameters, in box order, of an unrotated one; the rest keep the full prior width, and a direction whose t_scale loading is above 1/√d, d being the latent width (the number of inferred parameters), is skipped and the next one taken (default 5).
- `--level X` — HPD level of the region along each truncated direction; below 0.99 warns, because truncation permanently deletes prior support (default 0.999).
- `--num-runs N` — training batches to simulate for this round (default 5000).
- `--run-size N` — ceiling on simulations per training batch; 0 = the hardware batch (default 0).
- `--hidden-features N` — flow width per transform (default 128).
- `--num-transforms N` — flow depth (default 8).
- `--learning-rate X` — Adam learning rate (default 0.001).
- `--stop-after-epochs N` — early-stopping patience, in epochs (default 20).
- `--max-epochs N` — as for [train](#train) (default no ceiling).
- `--checkpoint-every N` — batches between commits of the round's simulation cache; 0 keeps no cache (default 50).
- `--resume-fit REF` — resume the kept narrowing round REF, by the id `artifacts list fit` prints, in the region it was trained in, on its own settings; see [Training-cache flags](#training-cache-flags) (default a new training).
- `--resume auto|require|never` — see [Training-cache flags](#training-cache-flags) (default auto).
- `--new-run` — see [Training-cache flags](#training-cache-flags).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags); needed when the parent is itself narrowed.

**Writes** a non-amortized posterior (its manifest says `amortized: false`) whose parents are the
prior, the parent posterior, the observation and, with checkpointing on, the round's own simulation
cache. The region is part of the cache's identity, so a round never resumes an amortized run's rows.
It prints `[tsnpe] region from observation <ref>: TruncationRegion(...)`, the basis line, the truth
lines below, the fraction of prior draws the region accepted and how many training targets lie
inside it, then `[prism] posterior <name>__<id>  <path>`.

**Rules:**

- A round takes no Fisher flag. It reuses the parent's rotation, carried with the region, and never
  computes one: the region is measured in the parent's basis and means nothing in another. Its
  record carries the parent's eigenvalues.
- A round does not inherit its parent's network size or batch count: `--hidden-features`,
  `--num-transforms` and `--num-runs` fall back to the defaults above, so pass them to match a parent
  trained at another size.
- A `--level` below 0.99 raises a pre-flight warning.
- A narrowed parent drawn around another observation is refused, and no flag overrides it: a region
  drawn from it around another observation would sit where its flow extrapolates. Start from an
  amortized posterior, or draw the round around the parent's own observation. The refusal ends
  `(--observation)`.
- Truth containment: when the observation was simulated from a cell, the round logs, for every
  truncated direction, whether the cell's truth lies inside or outside the region, with the
  direction's interval, and records the answers in the new posterior's `training.truth_containment`.
  A truth outside also raises a pre-flight warning. A recording has no truth, and nothing is said.
- The observation is checked against the configuration's mode and conditioning width when it loads,
  and the cache rules are those of [train](#train).
- A kept round resumes with `--resume-fit` in the region read from its record, never drawn again:
  `--directions` and `--level` are refused beside it, ending with the one given, `(--directions)` or
  `(--level)`, and `--posterior` and `--observation` must name
  the parent and the observation it was drawn with. Its other rules are those of [train](#train).

**Refuses**, before any simulation: a taken name; a `--directions` below 1 or above the posterior's
latent width `(--directions)`; a `--level` not strictly between 0 and 1 `(--level)`; a training
setting out of range, naming its flag, as [train](#train) does; a parent posterior or an observation
that does not match `--bounds`; and a narrowed parent without `--accept-truncated`.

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
calibration and a predictive check at each of its designs and the floor at the spontaneous pair;
`step` checks whether one reads
observations simulated at half the step as it reads them at the step, at a design; `input-use`
reads how far one's loss rises when each part of the input its encoder reads is replaced by its
mean; `round` narrows one at an observation `infer` wrote, training a posterior as `train`
does, on rows drawn from its prior inside a region along its own principal axes, at that
observation's design; `timing` times a short training, its preparation, one pass and that pass's
validation, and estimates the training's length up to its cap, keeping no training; and `smoke`
runs the whole route end to end at small sizes on the card, as [smoke](#smoke) runs today's.
`train`, `timing` and `infer` name the experiment by its name (`--experiment NAME`), and `sbc`, `ppc`,
`step` and `infer` beside `--cell` their design (`--design NAME`): the file `NAME.json` in the model's
`experiments/` folder, read when the command runs; or `bench/NAME` (`bench\NAME` alike), the file
`NAME.json` in its `experiments/bench/` folder, where a bench experiment written from a table of bench
recordings stands ([The bench experiment](recordings.md#the-bench-experiment)). A name with any other
folder in it is a usage error. The eleven build their
configuration with chi mode off and take no chi flag, and their `[cfg]` line says `mode=SETS`. Each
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
- `--set NAME[=PART,...]` — a statistic set to read: its name alone for the whole set, or followed by `=` and the numbers or groups chosen from it, separated by commas, such as `generic=spectrum,peak`; repeatable, once a set. The generic set's numbers of a recording are its own; today's features' are not: they depend on the recordings reduced beside them, so a training that reads `features` reads at inference numbers that depend on the recordings given with each (default the generic set, whole).
- `--no-learned` — read the statistic sets alone, not the learned part, which reads each recording's frames and spectrogram.
- `--seed N` — the seed the rows and the networks are drawn from; without it the tool draws one and passes it, so that the record names it, and the run is not reproduced from its command line alone (default none: one is drawn and recorded, or a resumed training's own).
- `--budget-minutes X` — the training's wall-clock budget, in minutes; the tool refuses one that is not a finite number of minutes above 0, in the minutes typed, and hands the trainer seconds (default 360).
- `--pass-rows N` — the rows of a training pass (default 32768).
- `--validation-rows N` — the rows of the validation, drawn once (default 4096).
- `--batch-frames N` — the most frames a training batch holds (default measured on the card, or a resumed training's own).
- `--call-frames N` — the most frames a simulation call holds, the rows of many training batches simulated at once (default measured on the card, or a resumed training's own).
- `--max-passes N` — the most training passes (default 1000).
- `--trainings N` — the trainings trained in turn and averaged, one to eight; with more than one, each is trained from its own seed, the `--seed` given, or without it one seed drawn, and the seeds after it, one a training, and is named `NAME_1`, `NAME_2` and so on after `--name`, unnamed when the average is (default 1).
- `--resume-fit REF` — resume the kept set training REF, by the id `artifacts list fit` prints, given the settings it was trained with; a training of an average is resumed with the average's `--trainings` and goes on to the trainings after it and the average (default a new training).
- `--continue-after REF` — continue an average stopped between two of its trainings after the last one finished, by its name or id, given the settings it was trained with: the trainings left are trained from the average's seeds and under its names, then the average is written; never beside `--resume-fit` (default a new training).

The sizes it falls back to are the set trainer's own (`core.SBI.set_training`: `PASS_ROWS`,
`VALIDATION_ROWS`, `MAX_PASSES`), and the window's Training step opens at the same, with a time of
6 hours for each training, at three trainings to average where the tool's `--trainings` falls back
to one. In December 2026 single trainings of the development experiment at these sizes missed the
pass rule at two seeds of three, and averages of three passed it
([The pass rule](science.md#the-pass-rule)).

**Writes** a set posterior, a record of the kind `posterior` whose mode is `sets`, its parent the
prior, and prints `[prism] posterior <name>__<id>  <path>`. Today's posterior loader refuses it by
its mode, so `validate`, `infer`, `tsnpe` and the diagnostics do not load it; `sets infer` does. Its
fit is kept after every pass as a record of the kind `fit` (`artifacts list fit`), removed once the
posterior is written. After a Ctrl-C, a crash or a power cut, the same command with
`--resume-fit <id>` continues it from its last saved pass; without `--seed`, the tool takes the
kept training's own, since a resume on another seed is refused.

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
that is not there or does not match `--bounds`, one made for another model being taken when its
parameters, their order and their ends and its log box are the box's, and refused naming what
differs otherwise `(--prior)`; an experiment file that is not there or that the experiment's reader
refuses `(--experiment)`; a device that is not the card `(--device)`; a `--seed` out of range
`(--seed)`; a knob that is not a number of its kind, naming its flag (`--pass-rows`,
`--validation-rows`, `--batch-frames`, `--call-frames` and `--max-passes`); a statistic set
or a number of one this version does not know `(--set)`; a choice with nothing to read, no
statistic set's numbers and no learned part `(--no-learned)`; a model that is not one of one's own
`(--model)`; an experiment the training cannot take `(--experiment)`: of another model or of more
than one channel, or whose family's shortest recording is too short for the readers chosen, or whose
longest the simulator's fine-step guard does not let run, or lets run at too few of the box's time
scales; a box whose parameters are not the model's `(--bounds)`; a taken name; and a kept training
that is not there, cannot be resumed or was trained otherwise `(--resume-fit)`. Then, once the card
is measured and before any row is drawn to train on, a memory limit that leaves no room for a
training batch of the family's longest row `(--device)`.

For an average, before anything is loaded, a `--trainings` that is not a whole number from 1 to 8
`(--trainings)`. Before the first training: a taken name of the average's or of any of its
trainings `(--name)`; a `--seed` whose later seeds run past the range `(--seed)`; and a resume or
a continuation that cannot be made. A kept training of an average resumed with another
`--trainings` `(--trainings)`, with a `--seed` other than its own `(--seed)` or a `--name` other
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
gives, on the card (`core.SBI.set_inference.infer_cell_sets`): the recordings are put back in the
channel's units, written as files of the observation's record, and read and drawn from as recordings
given are, so an inference given those files reads what this one read.

The window's Inference step is the same two forms: on "Your recordings" it writes its table's drives
as the bench experiment `bench/<observation>` ([The bench experiment](recordings.md#the-bench-experiment))
as the run starts and infers with it, as `--experiment bench/<observation>` with a `--recording` a
file would, `--observation-name` its "Name of the observation", which it requires; on "A simulated
cell" it is `--cell` and `--design`, the design one of the pass rule's three.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — names the inference only; see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the set posterior to draw from, by name or id, one `sets train` wrote over this bounds file.
- `--experiment NAME` — with `--recording`: the experiment the recordings were made under, by its name; it must record the channel and the frame interval the posterior was trained on.
- `--recording PATH=CONDITION[@S]` — with `--experiment`, once a recording: its file (a `.npy` of one dimension, or a `.csv` whose last column is read, in the channel's own unit), then `=` and the experiment's condition it was made under (`spontaneous` for none, so an experiment holding a condition of that name is refused: rename it in the experiment's file), then `@` and the seconds between its frames. The condition is read after the last `=`, and the frame interval after the `@` that follows it, so a file's name may hold either.
- `--frame-interval S` — the seconds between the frames of every recording that gives none after `@`, handed to the inference as its own and checked as a recording's is, its refusal ending `(--frame-interval)` (default none: each recording gives its own after @).
- `--cell PATH` — with `--design`: the cell file whose values are simulated, as [infer](#infer)'s `--cell` reads one; every parameter of the bounds file must be among them, inside its box, and a value the bounds file does not declare is warned about and left out.
- `--design NAME` — with `--cell`: the experiment whose recordings the cell is simulated at, by its name, as `sets sbc` reads one.
- `--seed N` — with `--cell`: the seed the cell's simulation draws its keys and its starts from; without it the stage draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--n-samples N` — the samples drawn from the posterior (default 1000).
- `--observation-name TEXT` — the name the observation of the recordings is written under; without it, it is unnamed.
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).
- `--accept-other-observation` — see [Acceptance flags](#acceptance-flags).

**Writes** two records and prints a line for each: the observation, under `--observation-name` or
unnamed, `[prism] observation <name>__<id>  <path>`, then `[prism] inference <name>__<id>  <path>`. The
observation's mode is `sets`, which `artifacts list observation` shows; it holds each recording's
file and its hash, its condition with its components and their settings, its channel, its frame
interval, its frames and its length, and the recordings themselves. Today's observation loader
refuses it by its mode, so `tsnpe --observation` does not take it; `sets ppc --observation` does. The inference holds the samples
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
dimension in the channel's unit, named with its hash in the source; and the inference's summary
holds each parameter's `truth` beside its quantiles, printed beside them.

**Refuses**, before any recording is reduced: a posterior that is not there, is not a set
posterior, does not match `--bounds`, or was written in an older record format, without the range
its training read `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; an experiment file that is not there or
that the experiment's reader refuses, and an experiment of another model, of more than one channel,
or that records its channel or its frame interval otherwise than the posterior's training did, and
an experiment holding a condition named `spontaneous`, which stands for none `(--experiment)`; an
`--n-samples` below 1 `(--n-samples)`; a taken name; an `--observation-name` another observation
holds, or that is no name, before any recording is read `(--observation-name)`; a model that is not one of one's own
`(--model)`; and a `--frame-interval` that is not a number above 0, or more than 1 % from the
experiment's `(--frame-interval)`. Then the recordings, each refusal naming the recording at fault by its
number among the `--recording` flags, from 1, and its file, and ending `(--recording)`: a frame
interval missing, not a number above 0, or more than 1 % from the experiment's; a condition the
experiment does not hold, or one the family the posterior was trained on could not draw; a recording
past the most recordings, spontaneous recordings, conditions or recordings a condition the family
draws in a set, and fewer than its fewest, which names no recording; a file that is not there, that
cannot be read as one trace, or that holds a frame that is not a finite number; and a recording of
fewer than 4 frames, of fewer than 513 when the posterior reads the learned part, or longer or
shorter than the family's recordings, each end widened by 1 %. Once the recordings are reduced,
before anything is drawn or written, a recording that reduces to numbers that are not all finite,
such as one holding a single value throughout, is refused `(--recording)`. With a narrowed
posterior, once the recordings are checked and before any is reduced: recordings of another design
than its round's, another count of them, or one of another condition or another length in its place,
whatever is given, naming the recording `(--recording)`; and recordings that are not the observation
its region was drawn around, by their digest, without `--accept-other-observation`
`(--accept-other-observation)`.

Given a cell, it **refuses** before anything is simulated: the posterior and `--n-samples` as above;
a device that is not the card, or no card `(--device)`; a `--seed` out of range `(--seed)`; a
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
without its other, `--seed` beside recordings and `--frame-interval` beside a cell.

**Exit codes** as in [Exit codes](#exit-codes).

### sets sbc

Calibrates a set posterior at a design (`core.SBI.set_calibration.calibrate_sets`): the recordings an
experiment gives, each its condition or none and its length, at its frame interval, the experiment's
own family block not read. Observations are simulated there on the card from truths drawn as the
training drew its rows, from the prior the posterior was trained from; the posterior draws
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
- `--design NAME` — required: the experiment whose recordings are the design, by its name; it must record the channel and the frame interval the posterior was trained on, and each of its recordings must be one the posterior's family could draw.
- `--observations N` — the observations simulated at the design (default 1000).
- `--n-samples N` — the samples drawn from the posterior for each observation (default 1000); at some smaller counts, 50 or 100 among them, a calibrated posterior's own coverage lies under some levels (47/51 at 0.95 for 50), and each line there is taken under that expected coverage instead of the level.
- `--seed N` — the seed the truths, their simulation and the draws are drawn from; without it the calibration draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--half-step` — calibrate at half the step, whether the step is fine enough for what the posterior is read for: the truths are drawn once, each time scale inside the simulator's fine-step guard at half the step, simulated at half the step and then at the step, the control, and both are read and judged against the same lines in the one record; the design passes when the reading at half the step does. An observation unreadable at either step is left out of both. The guard at half the step draws again more of the shortest time scales than the training did, so a miss at half the step that the control does not share is the step's.
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `calibration`, its parents the posterior and the prior it was trained
from, and prints `[prism] calibration <name>__<id>  <path>`. Its results, in the manifest and in
`results.json`, hold `mode` `sets` and `check` `calibration`, the design's name and the hash of its
file, the seed and the number of samples; the observations simulated, read and left out (one none
of whose recordings is finite is left out of every coverage and counted), with the time scales
drawn again past the simulator's fine-step guard (`time_scales_redrawn`; for a narrowed posterior,
whose truths are drawn again whole inside its region, the rows, `rows_redrawn`); for each
parameter, in the box's order, its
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
control's coverage table, floor and verdict are logged after the reading's.

**Refuses**, before anything is simulated: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; a design file that is not there or that the experiment's
reader refuses `(--design)`; an `--observations` or an `--n-samples` below 1, each naming its flag;
a device that is not the card `(--device)`; a `--seed` out of range `(--seed)`; a taken name; a
model that is not one of one's own `(--model)`; a design the posterior cannot be calibrated at,
naming the recording at fault by its number in the design, from 1 `(--design)`: of another model or
of more than one channel, recording its channel or its frame interval otherwise than the posterior's
training did, a condition the posterior's family could not draw, more or fewer recordings of a kind
than the family draws in a set, or a recording of fewer frames than the posterior reads or longer or
shorter than the family's recordings, each end widened by 1 %, and, for a narrowed posterior, a
design other than its round's `(--design)`; a prior the posterior was trained from that cannot be
read `(--posterior)`; and no card available to the process `(--device)`. As its truths are drawn,
before anything is simulated, a narrowed posterior's region that keeps none of the prior, or so
little of it inside the simulator's fine-step guard that its truths cannot be drawn there
`(--posterior)`: the region is the posterior's own, and a round at a higher level or along fewer
directions draws one that keeps more.

**Usage errors**: a `--design` with a folder in it.

**Exit codes** as in [Exit codes](#exit-codes).

### sets ppc

Checks a set posterior's draws against observations by statistics a person can read
(`core.SBI.set_predictive.predictive_check_sets`): each recording's log power spectrum, the
histogram of its frames and the histograms of its increments at lags of 1, 10 and 100 frames. For
each observation the posterior draws `--draws` parameter sets given it, each simulated on the card at
the observation's own design and read by the same statistics, and each statistic of each recording is
one test, judged by a p-value against the draws; an observation is flagged when its smallest p-value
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
- `--observations N` — with `--design` only: the observations simulated at the design (default 100).
- `--no-references` — with `--design` only: judge no reference.
- `--draws N` — the posterior's draws given each observation, each simulated at its design; at least a hundred a test, so that a corrected p-value under 0.01 can be reached: 600 for two recordings, 1,200 for four (default a hundred times the tests, three a recording).
- `--seed N` — the seed the observations, their draws and the references are drawn from; without it the check draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).
- `--accept-other-observation` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `calibration`, its parents the posterior, the prior it was trained
from and, on a recorded observation, the observation, and prints
`[prism] calibration <name>__<id>  <path>`. Its results, in the manifest and in `results.json`,
hold `mode` `sets` and `check` `predictive`, the design's name and the hash of its file or the
observation's id, the seed, the draws and the tests, and the statistics' settings; the observations
simulated, read and left out (one none of whose recordings is finite is left out and counted), at a
design with what their truths drew again past the guard (`time_scales_redrawn`, or `rows_redrawn`
for a narrowed posterior); for
each observation read, its p-values by recording and statistic, the draws each test read and left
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
observed, one a statistic, a panel a recording, for the first observation read and the most flagged,
each recording's band read over the draws its tests read.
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
`(--model)`; a design the posterior cannot be checked at, as `sets sbc` refuses one `(--design)`; an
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
and `--observations` or `--no-references` beside `--observation`.

**Exit codes** as in [Exit codes](#exit-codes).

### sets pass-rule

Judges a set posterior by the pass rule (`core.SBI.set_pass_rule.pass_rule_sets`): at each of its
designs a calibration, as `sets sbc` makes one, and a predictive check at the design, as `sets ppc`
makes one, each written as its own record; and, at the spontaneous pair, the floor. An amortized
posterior's designs are the experiments `spontaneous-pair`, `bench` and `largest` of the model's
`experiments/` folder, in that order; a narrowed posterior's is its round's alone, read from its
region. A design passes when its calibration's coverage holds, its predictive check passes and,
where the floor is judged, the floor's reading is at or under 0.69; the rule passes when every
design does, and is stated only when every design of the posterior was checked
([The pass rule](science.md#the-pass-rule)). It runs on the card alone.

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

**Writes**, design by design, a calibration's record and a predictive check's, each of the kind
`calibration`, unnamed, as `sets sbc` and `sets ppc` write theirs; then the rule's, of the kind
`diagnostic`, its parents the posterior, the prior it was trained from and every check's record,
each under its check and its design joined by an underscore (`calibration_bench`,
`predictive_bench`), so that `artifacts rm` refuses to remove a check the rule names. It prints a
`[prism] calibration <name>__<id>  <path>` line for each check, in their order, then
`[prism] diagnostic <name>__<id>  <path>`. Its `diagnostic` is `sets` and its `variant`
`pass rule`; its settings hold the designs checked, the three sizes and the seed; its results, in
the manifest and in `results.json`, hold `mode` `sets` and `what` `set pass rule`, `full_size`, the
seed and, for each design in its order, its name and the sha256 of its text as the software writes
it (for a narrowed posterior's `round`, which no file holds, of the experiment its region gives,
written so), its two records' ids,
whether its coverage holds, its parameter of least coverage at 0.95 with its line, its floor (the
reading, the temperature's apart, whether it is judged, the bar and whether it holds; not judged
but at the spontaneous pair on a box whose parameters but T are tier-1's twelve, and never for a
narrowed posterior), its predictive check's flagged and read observations and whether it passes, and
whether the design passes; then `passes`, None when a design was named alone. Each design's verdict
and the rule's are logged as `[sets]` lines. With a narrowed posterior, `results.accepted` lists
`truncated`. Every check draws from the one seed, so the designs' verdicts are paired readings of
largely the same truths, not independent trials; and the floor's design is trusted by its name, its
file's sha256 recorded beside it. The window's Checks step runs the rule at all three designs, or at
one with **Run at this design**, at the full sizes alone.

**Refuses**, before either check runs: a posterior that is not there, is not a set posterior or
does not match `--bounds` `(--posterior)`; a narrowed posterior without `--accept-truncated`
`(--accept-truncated)`; an `--observations`, `--n-samples` or `--predictive-observations` below 1,
each under its own flag; a device that is not the card `(--device)`; a `--seed` out of range
`(--seed)`; a taken name; a `--design` that is none of the rule's, any `--design` for a narrowed
posterior, a design file that is not there or that the experiment's reader refuses, and a design
the posterior cannot be checked at, as `sets sbc` refuses one `(--design)`; a model that is not one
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
- `--observations N` — the observations simulated at the design, at both steps; at least 4, two for each half the classifier is trained on (default 2000).
- `--seed N` — the seed the observations, their simulation and the classifier are drawn from; without it the check draws one and records it, so the run is not reproduced from its command line alone (default none: one is drawn and recorded).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record of the kind `diagnostic`, its parents the posterior and the prior it was trained
from, and prints `[prism] diagnostic <name>__<id>  <path>`. Its `diagnostic` is `sets` and its
`variant` `step`; its settings hold the design's name, the observations and the seed; its results,
in the manifest and in `results.json`, hold `mode` `sets` and `what` `set step`, the design's name
and the hash of its file, the seed and the step divisor, 2; the observations simulated, read at both
steps and left out (one none of whose recordings is finite at one step or both is left out and
counted), with the time scales drawn again past the guard at half the step (`time_scales_redrawn`,
or the rows, `rows_redrawn`, for a narrowed posterior) and, beside them, how many of those the
guard at the step would have drawn again too (`time_scales_redrawn_at_the_step`, or
`rows_redrawn_at_the_step`), the rest drawn again for half the step alone; the recordings not
finite at each step;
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
posterior's other than its round's among them `(--design)`; a prior the posterior was trained from
that cannot be read `(--posterior)`; and no card available to the process `(--device)`. As the
truths are drawn, a narrowed posterior's region they cannot be drawn inside, as `sets sbc` refuses
one `(--posterior)`.

**Usage errors**: a `--design` with a folder in it.

**Exit codes** as in [Exit codes](#exit-codes).

### sets input-use

Reads how far a set posterior's loss rises when each part of the input its encoder reads is replaced
by its mean (`core.SBI.set_checks.input_use_sets`): the learned part's response, drive and
spectrogram, each chosen statistic set's numbers (a set chosen twice is two parts, the second named
by its turn, `numbers:generic#2`), the offset and the log scale, the tag and the length. `--rows`
held-out rows of the posterior's family are drawn and simulated on the card as the
training draws and simulates its validation, and as many more standing in for the training's, over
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
`results.accepted` lists `truncated`.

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
([Narrowing a set posterior](science.md#narrowing-a-set-posterior)). The result is valid only near
that observation. It runs on the card alone. The window's Narrowing round step runs it with the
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
observation, or an observation of another design than its round's `(--observation)`; a `--seed` out
of range `(--seed)`; a taken name; and a kept round that is not there or holds no region that can be
read `(--resume-fit)`, or that was drawn from a parent of another z-scoring `(--posterior)`, at
another level `(--level)`, along another count of directions `(--directions)` or around another
observation `(--observation)`, or a training finished before it narrowed around another record of
the observation than `--observation`, even one of the same recordings `(--observation)`. Ending
`(--continue-after)`: a `--continue-after` beside
`--resume-fit`; one given with a parent of one training, whose round is one training; a posterior
that is not there, that is a training of its own or of an average that is no round's (continued with
[sets train](#sets-train)), whose record holds no region that can be read, or a training finished
before which was narrowed in another region; and the refusals of `sets train`'s `--continue-after`
(its average written, the training to continue after or an earlier one gone or unreadable, a later
one finished, the next one kept, and settings other than those it was trained with), a `--seed` other
than the next training's `(--seed)` and a `--name` other than the round's `(--name)`. And a finished
training whose region was drawn from a parent of another z-scoring `(--posterior)`, at another level
`(--level)`, along another count of directions `(--directions)` or around another observation, or
which was narrowed around another record of the observation than `--observation`, even one of the
same recordings, since the round's average names one `(--observation)`. Each of these before
anything is trained. As the region
is drawn: an observation the parent cannot read, as `sets ppc` refuses one, and one at which fewer
than two of the parent's draws are finite `(--observation)`. Then, before any row is drawn to train on, the refusals of
[sets train](#sets-train), each under its flag, and a region that keeps none of the prior, that
keeps so little of it that the most rounds of the most draws its rejection makes are expected to hold
fewer than the 65,536 rows it draws first to z-score its coordinates, or inside which so few draws
let the design's longest recording run inside the simulator's fine-step guard that a pass's rows
might not be drawn `(--level)`.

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
- `--set NAME[=PART,...]` — a statistic set to read, as for [sets train](#sets-train) (default the generic set, whole).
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
card, as [smoke](#smoke) runs today's stages. Run it after changing code the route reaches. It
configures the typed 3D model, `HAIRBUNDLEGATINGSPRING3D`, over its own `master_tier1.txt`, and its
stages, each a public stage of its own, run in this order:

1. `prior` — the model's own prior, built on its kernel over the same file at the build's own sizes,
   as [prior](#prior) builds one, or the prior `--prior` names, loaded;
2. `train` — a training of three passes of 256 rows, its validation of 128, on the `development`
   family;
3. `sbc` — a calibration of 8 observations, 50 draws each, at the `spontaneous-pair` design;
4. `step` — a step check of 8 observations at the `bench` design;
5. `input-use` — the use of each part of the input, on 64 rows;
6. `infer` — one observation simulated at the `bench` design from a truth drawn from the prior, its
   recordings put back in the channel's units and written as the `.npy` files `sets infer` reads, in a
   folder `smoke-recordings-*` inside the store, then inferred from as `sets infer` infers, 200 draws;
   the observation that inference wrote is read back and its digest held to the recordings written;
7. `ppc` — a predictive check of that observation;
8. `round` — a narrowing round of two passes of 256 rows around it;
9. `infer narrowed` — an inference from the narrowed posterior on the same files, the posterior read
   with the consent to read a narrowed one, which that inference records.

- `--device auto|cpu|cuda` — `auto` picks the card as [Configuration flags](#configuration-flags) says; the card test runs on the card alone, so any other device is refused (default auto).
- `--seed N` — the seed of the first stage; each stage after it draws from the next, so that no stage draws what another drew (default 0).
- `--store-root PATH` — the store the card test writes, the recordings it simulates in a folder of their own inside it (default a fresh temporary directory, left on disk).
- `--prior REF` — a prior in that store to load instead of building one, by name or id: one made for the model itself on its kernel (default the model's own, built on its kernel over the same box).

It takes no configuration flag but `--device` and no naming flag: its model, its file, its
experiments and its sizes are its own, and it names nothing it writes.

**Writes** into a store of its own, as [smoke](#smoke) does: a fresh temporary folder, or the one
`--store-root` names, and a failed run removes the temporary folder it made only when nothing was
written into it. In it: the prior, unless `--prior` named one; two set posteriors, the trained one
and the narrowed one; two calibrations, the calibration and the predictive check; two diagnostics,
the step check and the use of the input; and two observations and two inferences. Each record is
reported on its `[prism]` line. No kept training is left, since both trainings finish.

**What to watch.** The `[smoke]` line first names the stages, the seed, the prior and the store,
then the sizes. Each stage opens with `=== <stage> ===` and ends with `[ok] <stage> in <s>s`; on a
failure, `[smoke] *** FAILED in stage <stage> ***` comes before the traceback. Each inference prints
`[smoke] the 4 recordings written and read back give the observation's digest <digest>.` The run ends
with `[smoke] ALL STAGES COMPLETED in <s>s (<stage> <s>s, ...)` and a line saying that at these sizes
no check has power: the run shows that the route runs on the card, not that anything is calibrated.

**Refuses**, before anything is spent, a device that is not the card, or no card `(--device)`; a
`--seed` out of range for any stage `(--seed)`; and an experiment it reads that is missing or refused,
under the flag of the modes that name one, `(--experiment)` or `(--design)`. Then each stage refuses
as its own mode does, a `--prior` that is not in the store, does not match the box or was made by
an earlier PRISM among them `(--prior)`. A simulated recording that is not finite, or an observation whose digest is not the
recordings', fails the run.

**Exit codes** as in [Exit codes](#exit-codes).

## sbc

The rank-uniformity test (SBC) repeated on one posterior, each repeat on a fresh calibration set, to
measure how far its KS p-values vary from run to run. A single flat SBC can be a lucky draw;
repeats tell sampling noise from a real miscalibration.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags) (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the posterior to calibrate repeatedly, by name or id.
- `--repeats N` — independent SBC runs (default 10).
- `--n-cal N` — calibration datasets to simulate per repeat (default 2000).
- `--posterior-samples N` — posterior draws per calibration dataset (default 1000).
- `--cal-n-scales N` — (t_scale, T_obs) operating points each calibration set is spread over (default 200).
- `--chi-k-fixed K` — hold the chi probe count at K, from 1 to the probe slots, instead of pooling over the training mixture; chi mode only (default pooled over the training mixture).
- `--seed N` — the random seed for the whole run; repeat r runs at seed + r (default 0).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a diagnostic record whose parents are the posterior and its prior, its variant `pooled`,
or `k<K>` for a fixed probe count, with the pooled rank histogram and every repeat's p-values. Each
repeat says which it is as it begins (`[sbc] repeat <r>/<R>: drawing <N> calibration datasets`),
again before its ranks and before its check, and ends with
`[sbc] repeat <r>/<R>: n_valid=...  worst KS p=...`; then it prints each parameter's p-value
distribution over the repeats (median, minimum, fraction below 0.05), then the rank-uniformity half
of the calibration verdict: a repeat passes when every parameter's KS p reaches 0.05 divided by the
number of parameters. The record keeps each repeat's answer and the fraction that passed in
`results.rank_verdict`. No joint coverage test runs here: that half of the verdict is
[validate](#validate)'s.

- The stratified protocol: run once with `--chi-k-fixed` at each probe count of interest and once
  pooled, then compare. A pooled SBC over a mixture of counts can be flat while each count is
  miscalibrated in compensating directions.
- For a narrowed posterior the repeats share one restricted prior, so `--repeats 1 --seed r` does
  not reproduce repeat r of a longer run.

**Refuses** a taken name, a count below 1, a `--chi-k-fixed` outside chi mode or outside its range
`(--chi-k-fixed)`, a `--seed` whose last repeat's seed, the seed plus `--repeats` − 1, is above
2^64 − 1 `(--seed)`, a posterior that does not match `--bounds`, and a narrowed posterior without
`--accept-truncated`.

**Exit codes** as in [Exit codes](#exit-codes).

## identifiability

What a posterior measured (`rotation`), or whether the information is there at all (`laplace`,
`jacobian`). Each mode is a parser of its own, so a flag that belongs to another mode, such as
`--posterior` on `jacobian` or `--zero-tol` on `laplace`, is a usage error rather than a setting
silently ignored. The configuration flags are shared by all three, though, so `--chi-k` is accepted
and ignored where a mode has no use for it: by `rotation`, and by `laplace`, which runs only without
chi. Each mode writes a diagnostic record whose variant is the mode's name, and prints
`[prism] diagnostic <name>__<id>  <path>`.

`laplace` and `jacobian` simulate at the cell's ground truth, so both need `--cell` and `--t-obs`,
and their configuration loads the cell's values: the `[cfg]` lines name any cell value the bounds
file does not declare, which is ignored. On a box that declares temperature in place of the force
scale, both derive the force scale from the temperature as training does
(`core.SBI.derived.for_simulation`).

### identifiability rotation

Decomposes a trained posterior's Fisher eigenbasis. It reads the record and simulates nothing.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags) (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the posterior whose Fisher eigenbasis is decomposed, by name or id.
- `--n-worst N` — worst directions totalled per parameter (default 3).
- `--top-n N` — loadings shown per direction (default 4).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record whose parent is the posterior. It prints the eigenvalue spread and the
participation ratio, the directions best-constrained first with their largest loadings, each
parameter's share of its identifiability in the worst directions with a verdict (good, moderate,
poor, very poor or UNMEASURED), and the parameters that are their own near-null direction.

When the posterior's record holds no eigenvalues, the mode warns
`[eigenvalues] NOT STORED for this artifact.`, and what follows is an ordering and a set of
loadings without the scale. The eigenvalues go unrecorded when training resumed a cache written
before caches kept them, and on a narrowing round trained before rounds inherited them, built with
no parent posterior, or whose parent held none. The warning names no record, but says which records
may hold the same rotation with its eigenvalues: the amortized posterior a narrowing round descends
from, and, for a resumed run, the posterior of the run that started its cache, if that run computed
the rotation and finished.

**Refuses** a posterior that records no rotation `(--posterior)`, and an `--n-worst` above the
posterior's latent width `(--n-worst)`.

**Exit codes** as in [Exit codes](#exit-codes).

### identifiability laplace

The Laplace marginal standard deviation of every parameter at the cell's ground truth and at draws
from the posterior's own training prior: whether the data could pin each parameter down there,
whatever the posterior learned.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags). It must declare a Forcing section.
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags); this mode refuses chi mode (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags) (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the posterior whose training prior supplies the evaluation points beyond the ground truth, by name or id.
- `--cell PATH` — required: the cell file whose ground truth is the first evaluation point.
- `--t-obs S` — required: the observation length, in seconds, the metric is measured at.
- `--n-points N` — evaluation points including the ground truth (default 6).
- `--m N` — ensemble per perturbation arm (default 32).
- `--m-noise N` — ensemble for the single-trajectory feature-noise floor, at least 10 (default 128).
- `--rel X` — perturbation as a fraction of the prior range (default 0.02).
- `--min-valid X` — valid-member fraction an arm needs before it is used (default 0.5).
- `--seed N` — the random seed for the whole run (default 0).
- `--sd-identified X` — an SD below this counts as identified (default 0.3).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a record whose parent is the posterior. For each evaluation point it prints how many
parameters were measurable there, then a table with one row per parameter: its SD at every point,
the median, and the fraction of points where it falls below `--sd-identified`. A rescale parameter
whose name contains `scale` is log-uniform in the prior, so its SD is in log-range units; every
other SD is in range units, and the record names which is which.

**Rules:** the mode measures the single-frequency feature set and reads the cell's own drive, so it
runs in forced mode only: chi mode is refused, and so is a bounds file with no Forcing section. It
also refuses a setting out of range, naming its flag, and a `--t-obs` too short to give a single
sample `(--t-obs)`. With `--n-points` above 1, a posterior that carries no training prior to draw
the other points from is refused `(--posterior)`.

**Exit codes** as in [Exit codes](#exit-codes).

### identifiability jacobian

The degeneracy map at the cell's ground truth, over the mode's own feature set: how strongly each
parameter moves the features the posterior conditions on, and which parameters move them alike. It
needs no posterior.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags); this mode takes the Nadrowski model only (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags); in chi mode, the probes the map is measured at (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--cell PATH` — required: the cell file whose ground truth the map is measured at.
- `--t-obs S` — required: the observation length, in seconds, the map is measured at; compare only maps made at the same length.
- `--m N` — ensemble per perturbation arm (default 32).
- `--m-noise N` — ensemble for the single-trajectory feature-noise floor, at least 10 (default 128).
- `--rel X` — perturbation as a fraction of the prior range (default 0.02).
- `--min-valid X` — valid-member fraction an arm needs before it is used (default 0.5).
- `--seed N` — the random seed for the whole run (default 0).
- `--zero-tol X` — a parameter whose sensitivity, in units of the feature noise, has a norm below this carries no local information (default 0.05).
- `--noise-eps X` — a feature channel whose spread across the ensemble is below this fraction of its size is treated as dead and zeroed in the map (default 1e-06).

**Writes** a record with no parent. In chi mode it first prints the probe budget: a line
`=== probe budget: T_obs=... = <s> s, Omega_0=... Hz ... ===`, one row per probe with its drive
cycles, marked `DRIFT` under the 2-cycle floor and `PINNED` above the lock-in ceiling, then the
recording-length line, which gives the shortest recording at which the band's low edge clears the
floor and the longest at which its high edge stays under the ceiling:
`low edge <m>x clears 2 cycles at T_obs >= <s> s; high edge <m>x stays under the <n>-cycle ceiling below T_obs = <s> s.`
A dead feature channel is warned and zeroed.

**Rules:**

- It is refused for every model but Nadrowski, because the parameter names it prints are
  Nadrowski's (`core.diagnostics.feature_sets.assert_nadrowski`).
- Without `--chi` the mode reads the cell's own drive, so it needs a bounds file with a Forcing
  section; spontaneous mode is refused.
- It refuses a setting out of range, naming its flag, and a `--t-obs` too short to give a single
  sample `(--t-obs)`.
- Two failures can come after the simulation has begun, and leave no record: fewer than 10 finite
  baseline runs at the truth is a refusal, and in chi mode a probe measurement that is not finite,
  not positive, or at or above 0.9 times Nyquist is an error, where [probes band](#probes-band)
  would mask that probe instead.

**Exit codes** as in [Exit codes](#exit-codes).

## ablation

Which conditioning channels the trained flow can see. It sweeps each summary channel across its
real range, from the 1st to the 99th percentile of the rows the posterior was trained on, and
measures how far the flow's embedding moves; it reads the records and simulates nothing.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags) (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--posterior REF` — required: the posterior whose flow is probed, by name or id.
- `--rows N` — leading rows read from the posterior's own simulation cache to set each channel's range (default 200000).
- `--n-sweep N` — points per channel sweep, at least 2 (default 33).
- `--accept-truncated` — see [Acceptance flags](#acceptance-flags).

**Writes** a diagnostic record whose parents are the posterior and its simulation cache: one row per
summary channel with its displacement and a verdict (healthy, compressed, severely compressed,
invisible, constant in training, or non-finite), and a count of the usable channels.

**Rules:** the ranges must be the ones this network was trained on, so the mode reads the
posterior's own simulation cache: the posterior must have trained with checkpointing on. One that
names no cache is refused, as is a posterior whose network holds no embedding block or whose
summary block has another width than this build's, and a cache whose rows are not as wide as the
posterior's conditioning or that holds no committed rows; each of these refusals ends
`(--posterior)`. A cache whose shards overlap, or whose shards do not hold what it commits, is
refused as a plain `ValueError`, in the form [Exit codes](#exit-codes) gives.

**Exit codes** as in [Exit codes](#exit-codes).

## probes

Checks of the chi probe settings on a lab's own cell or prior: whether the configured band and drive
hold for a cell ([probes band](#probes-band)), why training throws probes out over a prior
([probes mask](#probes-mask)), and how hard a lab can drive a cell ([probes drive](#probes-drive)).

- The checks measure and never change a setting. The lengths, frequencies, drive strengths and
  lock-in ceilings a check takes are grids of its own, never settings: none reaches a training run's
  configuration. Every record states the configured band, drive, probe slots, cycle floor, cycle
  ceiling and probe count it judged, and a deliberate change to any of them is made in
  `core/config.py`.
- `band` and `mask` build their configuration in chi mode themselves, and `drive` builds it with chi
  mode off, so no mode takes `--chi`, `--no-chi` or `--chi-k`. Each takes `--bounds`, `--model` and
  `--device` from the [Configuration flags](#configuration-flags).
- Each mode writes one diagnostic record, its variant the mode's name, and prints
  `[prism] diagnostic <name>__<id>  <path>`.
- A finding is a result, not a refusal: a probe at or above 0.9 times the sampling limit (Nyquist)
  is masked and reported, "no clear oscillation" and "nothing captured" are recorded, and the command
  exits 0.
- A check writes its record only when it finishes, so Ctrl-C leaves nothing, and the same command
  starts it again.
- Flags must be written in full on these modes.

### probes band

Do the configured chi band and drive hold for this cell? At every recording length, probe frequency
and drive strength, an ensemble of the cell's own noisy runs is driven and locked in on, at full
length and under the configured lock-in ceiling. Four criteria are judged: the spread of |chi| over
the runs, the phase scatter, the signal over the same lock-in on the undriven runs, and capture, the
share of the cell's own peak power that survives the drive. Only capture is physical evidence; the
other thresholds are conventions.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--cell PATH` — required: the cell file whose ground truth the probes are measured on.
- `--lengths S [S ...]` — recording lengths, in seconds, each measured on an ensemble of its own; one beyond the cell's training ceiling is measured and marked (default five log-spaced from the shortest expected recording to this cell's training ceiling).
- `--multipliers X [X ...]` — probe frequencies, as multiples of each run's own peak frequency (default four across the configured band plus one control at twice its top).
- `--drives X [X ...]` — non-dimensional drive amplitudes; a probe frequency inside the band that is captured at any of them fails the band verdict, while the drive verdict judges the configured drive alone (default the configured chi drive).
- `--repeats N` — noise repeats per point, the ensemble every measure is taken over (default 24).
- `--cycle-caps N [N ...]` — lock-in ceilings, in drive cycles, re-measured to bracket where a longer lock-in stops helping; the configured ceiling is always among them (default the configured cycle ceiling only).
- `--cv-max X` — largest spread of |chi| over the runs, as a fraction of its mean, that passes (default 0.2).
- `--phase-max X` — largest circular spread of the phase of chi, in radians, that passes; without it the phase is reported and not judged (default not judged).
- `--snr-min X` — smallest mean |chi| driven, over the same lock-in on the undriven runs, that passes (default 3.0).
- `--sup-min X` — smallest share of the cell's own peak power that must survive the drive, in (0, 1]; below it the probe captured the cell (default 0.5).
- `--peak-window X` — half-width of the own-peak window, as a fraction of the peak frequency, in (0, 1); never narrower than two frequency bins either side (default 0.1).
- `--seed N` — the random seed for the whole run (default 0).

**Writes** a record with no parent: every point's four measures and verdict, the band verdict, the
drive verdict and the configured settings it judged. A probe at or above 0.9 times Nyquist is
masked, never moved to a frequency the cell can be sampled at, and the check warns which points it
masked. A length longer than the pre-simulated time grid holds is measured over the part that fits,
with a warning that gives the length measured; [probes drive](#probes-drive) refuses such a length
instead.

**Refuses** a setting out of range, naming its flag, before anything is simulated.

**Exit codes** as in [Exit codes](#exit-codes).

### probes mask

Why are training probes thrown out, over a prior? It runs a few batches of the training generator
itself over the prior, at the configured band and drive, and splits every masked probe by cause:
too slow for the cycle floor even at the band's top over the full recording, shortened below the
floor by the duration draw, or a lock-in that came back non-finite or zero. Each row range's count
is checked against the generator's own masked-probe warning, and every batch and row asked for must
reach the audit.

- `--bounds PATH` — required: the bounds file the prior was built with; the store refuses a prior whose model, parameter order, box or log-box mask differs. See [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--prior REF` — required: the prior to audit, by name or id; it is loaded, never built.
- `--num-runs N` — training batches to simulate and audit; their count is the effective sample size of the per-batch masked fraction (default 12).
- `--run-size N` — rows per audited batch (default 32).
- `--chi-k-fixed K` — audit one chi probe count, from 2 to the number of probe slots, instead of training's own mixture of counts (default pooled over the training mixture).
- `--seed N` — the random seed for the whole run; the probe layout keeps training's own fixed seed (default 0).

**Writes** a record whose parent is the prior. No simulation cache is written.

**Refuses** a prior that does not match `--bounds`, and a setting out of range, naming its flag.

**Exit codes** as in [Exit codes](#exit-codes).

### probes drive

How hard can a lab drive this cell? The cell's own noisy runs are simulated undriven, which gives
the peak frequency, the peak's clarity (the peak bin's power over the median power) and the cycles
in the recording. Then, one ensemble per strength, they are driven at the detune times the peak
frequency, and each strength is judged by the share of the undriven own-peak power the driven runs
keep inside the own-peak window: free-running at the free-running threshold or more, captured at the
captured threshold or less, in between otherwise.

- `--bounds PATH` — required: it must declare a Forcing section, the section this check suggests values for. See [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--name NAME` — see [Naming flags](#naming-flags).
- `--note TEXT` — see [Naming flags](#naming-flags).
- `--cell PATH` — required: the cell file whose ground truth is driven.
- `--t-obs S` — recording length, in seconds, of the undriven runs and of every driven ensemble; one longer than the pre-simulated time grid holds is refused (default 5.0).
- `--repeats N` — noise repeats per ensemble, undriven and at each strength; the fewer the runs, the higher the clarity pure noise reaches, and the record states that level (default 16).
- `--detune X` — the drive frequency, as a multiple of the cell's own peak frequency; it must differ from 1 by more than the own-peak window (default 1.4).
- `--strengths X [X ...]` — non-dimensional drive strengths, increasing; each drives at that multiple of the cell's force scale (default sixteen from 0.01 to 20, plus the configured chi drive).
- `--free-min X` — smallest share of the undriven own-peak power the driven runs keep that counts as free-running, in (0, 1] (default 0.7).
- `--captured-max X` — largest share of the undriven own-peak power the driven runs keep that counts as captured, in (0, 1) and below the free-running threshold (default 0.1).
- `--peak-window X` — half-width of the own-peak window, as a fraction of the peak frequency, in (0, 1); never narrower than two frequency bins either side (default 0.02).
- `--clarity-min X` — smallest peak clarity that counts as an oscillation; below it no strength is judged, and a threshold that does not clear the clarity pure noise reaches is warned (default 3.0).
- `--seed N` — the random seed for the whole run (default 0).

**Writes** a record with no parent. It names the strongest free-running strength, the top of the
unbroken run of free-running strengths from the weakest up, and the weakest captured one, in model
units and in the cell's force unit. It logs suggested Forcing lines for a cell file, and records
them; it never writes them to any file. The phase locking is reported, never judged, and there is
no linearity test. The default strengths include the configured chi drive, but that row cannot
certify it, because its verdict depends on the detune: [probes band](#probes-band) judges the chi
drive.

Recorded with nothing judged, and exit 0: no clear oscillation (a clarity below the threshold), a
drive at or above 0.9 times Nyquist, or a drive within a frequency bin of the own-peak window.
Warned while the strengths are still judged: a clarity threshold that does not clear the clarity
pure noise reaches with this many runs and samples, fewer than 30 cycles of the peak in the
recording, and a drive whose second to fifth harmonic lands within a bin of the window. When no
strength in the grid captures the cell, the check says so, and that too is a result.

**Refuses**, before anything is simulated, a bounds file with no Forcing section (the check states
each strength as a force in the cell's unit, so it needs one); a `--t-obs` longer than the
pre-simulated time grid holds `(--t-obs)`; a `--detune` within the own-peak window of 1
`(--detune)`; strengths that do not increase; a captured threshold not below the free-running one;
and any other setting out of range, naming its flag.

**Exit codes** as in [Exit codes](#exit-codes).

## smoke

Every stage end to end at tiny sizes, on the real bounds and cell files: it builds a prior, trains a
posterior, calibrates it and runs an inference on a simulated cell. Run it on the graphics card
after changing code that moves tensors; [The card smoke gate](testing.md#the-card-smoke-gate) gives
the command lines and what each must print.

- `--bounds PATH` — required; see [Configuration flags](#configuration-flags).
- `--model NAME` — see [Configuration flags](#configuration-flags) (default the model folder the bounds file is in, upper-cased).
- `--chi` / `--no-chi` — see [Configuration flags](#configuration-flags) (default --no-chi).
- `--chi-k K` — see [Configuration flags](#configuration-flags) (default 6).
- `--device auto|cpu|cuda` — see [Configuration flags](#configuration-flags) (default auto).
- `--cell PATH` — required: the cell file whose ground truth the infer stage simulates; when that stage runs, the cell is checked against `--bounds` before the prior is built.
- `--t-obs S` — observation length, in seconds, of the observation the infer stage simulates; in chi mode give it a few seconds, as [A first run on the command line](getting-started.md#a-first-run-on-the-command-line) explains (default 1.0).
- `--seed N` — the random seed for the whole run: one seeded stream through every stage (default 0).
- `--stages STAGE[,STAGE...]` — the stages to run, a comma-separated subset of prior,posterior,validate,infer. A stage left out prints `[skip] <stage>`; the prior stage is also where `--prior` is loaded, so a run without `prior` stops there and a run without `posterior` stops after the prior, both with exit 0 (default prior,posterior,validate,infer).
- `--num-runs N` — training batches to simulate (default 4).
- `--run-size N` — ceiling on simulations per training batch; the prior sweep keeps the hardware batch (default 32).
- `--n-cal N` — calibration datasets to simulate (default 40).
- `--max-epochs N` — as for [train](#train); the default trains six epochs, under the default patience of 20 (default 5).
- `--hidden-features N` — flow width per transform (default 128).
- `--num-transforms N` — flow depth (default 8).
- `--checkpoint` — keep a simulation cache, committed every max(1, num_runs // 2) batches. Off unless given, so a second run of one configuration simulates again, which is the path this command exists to exercise.
- `--save` — name what this run builds `smoke_prior` and `smoke_posterior`; a second `--save` run against the same store is refused by name.
- `--store-root PATH` — the store this run writes; reuse one, with `--prior` and `--checkpoint`, to resume (default a fresh temporary directory, left on disk).
- `--prior REF` — a prior in the store to load instead of building, by name or id, loaded by the prior stage; a resume needs it, because the cache is keyed on the prior's fit and two fits of one box differ.
- `--resume auto|require|never` — see [Training-cache flags](#training-cache-flags) (default auto).
- `--new-run` — see [Training-cache flags](#training-cache-flags).

**Writes** into a store of its own: a fresh temporary folder, or the one `--store-root` names.
[Inputs and records](getting-started.md#inputs-and-records) says which, and
[The artifact store](getting-started.md#the-artifact-store) what it writes there. A failed run
removes the temporary directory it made only when nothing was written into it.

**What to watch.** The run shows that the chain runs, not that it is calibrated:

- `[smoke] conditioning width = <features>+<flags> + 1 + <block> = <total>` adds up the vector the
  network conditions on: the summary features and their validity flags, one channel for the
  logarithm of the recording length, and the mode's block. In chi mode that is the chi block, whose
  width is fixed by the probe slots rather than the probe count; in forced mode, one column per
  forcing parameter; in spontaneous mode, none. Read it with the mode the `[cfg]` line names. The
  infer stage checks the observation it builds against this width and fails the run on a mismatch,
  which is the error this run exists to catch before a long one.
- `[cfg] bounds=<path>` and `[cfg] rescale order: [...]`, read together. The width cannot tell two
  boxes apart in chi mode: boxes that differ only in a rescale parameter, such as the force scale,
  report the same mode and the same width. Only the bounds path beside the rescale order shows which
  box the run used.
- `[chi] masked probes: ...`, a run total of masked probes. Read the training stage's line: with
  `--checkpoint` it is scoped to every committed batch of the simulation cache, resumed batches
  included; without it, both lines are scoped to this process only, and the training line is the
  first. The calibration stage logs a line of its own, which is not the training figure. The
  reference is about 37 % of training probes, and one run within about 12 percentage points of it
  says nothing either way. [Chi probe design](science.md#chi-probe-design) says why the band is
  that wide and why the mean of a few runs is the comparison.
- The pre-flight warnings on stderr: a recording length outside the training range, and a truth
  outside the training distribution.
- The calibration at these sizes has no power, so its verdict means nothing; the last `[smoke]`
  line says so. Only a crash means something here.
- `[ok] <stage> in <s>s` after each stage and `[smoke] ALL STAGES COMPLETED in ...` at the end; on
  a failure, `[smoke] *** FAILED in stage <stage> ***` before the traceback.

A seeded run is not bitwise-reproducible on a CUDA card or across devices. `smoke`'s calibration
records no seed (`results.seed` is null); only re-running `smoke` with its `--seed` repeats it.

**Rules:**

- With the posterior stage among the stages, `--resume require` or `--resume never` without
  `--checkpoint` is a usage error, since no cache is read or written; so is `--resume require`
  without `--prior`, since a new prior's fit is part of the cache's identity and no cache can match.
  Both are refused before the prior is built.
- A resume uses the same store, the same `--num-runs` and `--run-size`, and `--prior` naming the
  prior the first run built (`smoke_prior` under `--save`), with `prior` in `--stages`, because the
  prior stage is what loads it. The usage checks above do not ask for `prior`: without it the run
  prints `[skip] prior`, trains nothing and exits 0. A run one setting away is refused unless
  `--new-run` is given ([Training-cache flags](#training-cache-flags)).
- Given `--store-root` without `--checkpoint`, the run prints that nothing will be resumable.
- After Ctrl-C it prints advice for the case where a `[checkpoint]` line said batches were saved:
  the flags to re-run with to continue them, `--store-root` and `--prior` naming this run's store
  and prior, `--checkpoint`, `--stages prior,posterior`, `--resume require`, and the same
  `--num-runs` and `--run-size` (`core.tool._smoke_interrupt_advice`). It names no configuration
  flag and no `--cell`: those stay as they were.

**Exit codes** as in [Exit codes](#exit-codes).

## artifacts

Reads, annotates and tidies the store of records: the command-line twin of the window's Records
screen. [Browsing the store](getting-started.md#browsing-the-store) sets the two side by side.

- The family takes no configuration flags and no `--store-root`: it reads the root
  `PRISM_ARTIFACTS` names. A listing must not be able to fail on a bounds file it does not need, so
  the family loads nothing and cannot tell you whether a posterior matches your bounds file; loading
  it does.
- `<kind>` is one of the eight kinds of [The artifact store](getting-started.md#the-artifact-store),
  named in the singular. It is a plain positional, so an unknown kind is a refusal (exit 1), not a
  usage error. `<ref>` is a record's name or its id.
- Its output is plain aligned text on stdout, meant for a person or a script. It is not a record and
  reaches no `log.txt`.
- After Ctrl-C the family prints its own sentence ([Exit codes](#exit-codes)): these modes keep no
  batches and nothing resumes them, and `artifacts list` shows the store as the interrupted command
  left it.

### artifacts list

`python -m core artifacts list [<kind>]`: one line per record of a kind, or, with no kind, of all
eight under `== <kind> ==` headings. The mode takes no flags.

The columns are the window's, lower-cased: name and created for every kind; then progress and
finished for a simulation cache, mode, design and amortized for a posterior, mode and design for an
observation, check, design and result for a calibration and a diagnostic, and, for a kept training
(`fit`), "for", passes and state; then the note. A record on sets of recordings says its mode as
"sets", "sets, average of 3" or "sets, narrowed" and its design as the experiment it was made for (a
narrowed posterior's with the observation it was narrowed around, by its name, or by its id once that
observation is gone; an observation's with its count of recordings; a check's as the design it was read
at); a record of
today's design shows its width as its design and a diagnostic of today's design its variant as its
check. A directory with no usable manifest
comes last, as `incomplete  <dir>  -- <reason>`. With no kind, the kinds that hold nothing are
named on a trailing `nothing in:` line.

**Exit codes** as in [Exit codes](#exit-codes): an empty listing exits 0, so a script can tell
"nothing on disk" from a mistake.

### artifacts show

`python -m core artifacts show <kind> <ref>`: one record's manifest, rendered as the window's detail
pane renders it, then `== records ==` and the tail of its `log.txt`, at most the last 1 MiB. The
mode takes no flags. A note follows the manifest when the directory's name disagrees with it, which
a refused rename leaves. A training cache keeps no log, and a record written outside a run has none;
each says so.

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
names this record as a parent, or, for a prior, it is a training cache generated against it, found
by the prior's fit alone. Delete those first; no flag overrides the refusal. A kept training (`fit`)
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

The two examples write into whatever records root is current when they run, so the first line
points `PRISM_ARTIFACTS` at a scratch folder. Run both in that same shell, so it stays set and
the real store gains nothing.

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

**A probe check on one cell.** Before recording from a preparation described by a cell file, ask
whether the configured chi band and drive hold for it, then how hard it can be driven:

```bash
python -m core probes band  --bounds Resources/Models/nadrowski/bounds/master.txt --cell Resources/Models/nadrowski/cells/master_spont.txt --name spont_band
python -m core probes drive --bounds Resources/Models/nadrowski/bounds/master.txt --cell Resources/Models/nadrowski/cells/master_spont.txt --name spont_drive
```

Each writes one diagnostic record; `python -m core artifacts show diagnostic spont_band` prints its
verdicts and the settings it judged. The bounds file must declare a Forcing section for
`probes drive`, and this one does. When you are done, delete the scratch folder.


## Where the old scripts went

The tool replaced a folder of scripts, each of which read its settings from the environment, and an
interactive prompt interface. `smoke_train.py` became `smoke`. `sbc_characterize.py` became `sbc`.
`posterior_identifiability.py`, `identifiability_offgt.py` and `degeneracy_map.py` became the three
`identifiability` modes, `rotation`, `laplace` and `jacobian`. `channel_ablation.py` became
`ablation`, which reads the posterior's own simulation cache. `chi_f0_sweep.py`, `chi_mask_audit.py`
and `build_master_cells.py`, which measured the chi band and drive, audited masked probes and chose
the master cells, were archived and rebuilt as `probes band`, `probes mask` and `probes drive`. The
remaining scripts were archived with no replacement, and the interactive prompt interface was
retired: every setting is now a flag, and the tool never prompts.
