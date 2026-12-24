# The PRISM guide

Checked against commit 752323ee.

This guide explains how to use PRISM, how to run it at full size, and how it is built. Each fact is
written once, on the page it belongs to; the reading paths below take each kind of reader through the
pages in the order that reader needs them.

## What PRISM is

PRISM is a research tool built around a simulated inner-ear hair bundle: a stochastic model of the
bundle's motion. It does simulation-based inference: it trains a neural posterior on simulated
bundles, calibrates it, and runs it on a recording, either simulated from a cell whose parameters are
known or measured at the bench, to infer the model parameters that produced it.

PRISM once also measured a bundle's effective temperature (how far its fluctuations and its response
to a small drive depart from the equilibrium fluctuation-dissipation relation), reduced the Nadrowski
model to a Hopf normal form, and showed a live simulation. Those three were taken out on 12 November
2026, so that PRISM does parameter inference and nothing else; git history keeps them.

No model is built in, and none ships with PRISM: it opens empty, and every model is a model of your own,
typed into the window or imported from a folder you kept. The hair bundle this guide's examples and
measurements are of is such a model ([The typed 3D hair-bundle
model](recordings.md#the-typed-3d-hair-bundle-model)).

## Two front ends

PRISM has two front ends over one core.

- **The window**, a PySide6 desktop application: `run.bat` on Windows, `bash run.sh` on macOS and
  Linux, or a direct launch ([Launching PRISM](getting-started.md#launching-prism)). Only one PRISM
  runs at a time: a second start brings the open window to the front. Its Records screen browses the
  store of everything PRISM has generated.
- **The command-line tool**, `python -m core <subcommand>`, which takes flags only and never
  prompts. `python -m core --help` lists the subcommands; its `artifacts` family is the command-line
  twin of the Records screen.

The window's six Parameter inference steps run the design of sets of recordings, a posterior
trained for a model of your own on sets of recordings drawn from an experiment, through the same
stages as the tool's `sets` family: the Prior step builds the prior as `prior` does, on the model's
own kernel, or loads one, the Training step
trains and averages as `sets train` and `sets average` do, the Checks step runs the pass rule at each
of its designs, the step check, the use of each part of the input, the timing of a short fit and the
card test, as `sets pass-rule`, `sets step`, `sets input-use`, `sets timing` and `sets smoke` do, and
the identifiability report and the local map, as `identifiability report` and `identifiability map`
do, the Inference step infers as `sets infer` does, and the Narrowing round step narrows as
`sets round` does. Step 1, Model and options, runs the rough report, as `identifiability rough` does.
The earlier design (its training, calibration, inference and narrowing round, on the built-in
models, which went with it) and its checks were taken out of PRISM: the commands that ran them are
gone ([Commands that are gone](command-line.md#commands-that-are-gone)), and the records they wrote
stay in the store, which the Records screen and `artifacts` list and delete, though no loader reads
them. Every setting either front end offers reaches its stage
as an argument, never as an edit to
`core.config`, except the window's memory limit. That one is kept in the window's Settings, under This
computer, is remembered for the computer it was set on, and changes only how a batch is planned in
memory, never what is simulated
([Memory planning](architecture.md#memory-planning-and-out-of-memory-recovery); the variable
`PRISM_VRAM_CEILING_GIB`, when it holds a number, takes precedence over it). So a run started from the
window and the same run started from the tool do the same thing; only the window reads a memory limit
that was set in Settings; in a run of the tool only the variable sets it, since the tool never assigns
the constant, which keeps `core/config.py`'s value (0).

## Reading paths

### For the owner-scientist

You decide the science and run the full-size training.

1. [The science behind the settings](science.md), read in order: why each setting has the value it
   has, what the August 2026 retrain measured, and the questions still open.
2. [The retrain runbook](retrain.md): the decisions, the pre-flight checks, the run in the window,
   what to watch while it runs, and the gates a new model must pass.
3. [The inference settings](window.md#the-inference-settings): every setting of the Parameter
   inference steps, with its flag, the argument that receives it, its default and what it really
   changes.
4. [Settings that are not speed dials](window.md#settings-that-are-not-speed-dials): the settings
   that look like a trade of time for precision but change the prior or the measurement instead.
5. [sets pass-rule](command-line.md#sets-pass-rule), [sets round](command-line.md#sets-round) and
   [sets sbc](command-line.md#sets-sbc): the pass rule, a narrowing round and a calibration at one
   design, flag by flag.
6. [sets smoke](command-line.md#sets-smoke): the short end-to-end run of sets of recordings on the
   graphics card.
7. [Was a variable worth recording?](window.md#was-a-variable-worth-recording): the two trainings and
   the report that say it, and how far to trust the answer.

### For a lab member bringing recordings

You have recordings of a hair bundle and want to know what they say about its parameters.

1. [Getting started](getting-started.md): launching PRISM, from an empty PRISM to a first result, where
   its inputs and records live, and how to keep a copy of your models.
2. [Bringing recordings](recordings.md), read in order: the input files, among them the run plans
   that fill every step's settings in one press, what a bench recording must be, and the
   experiment, which says what is recorded of a model of your own and how, typed on a page of the
   window ([Typing an experiment](recordings.md#typing-an-experiment)).
3. [The Inference step](window.md#the-inference-settings) or
   [sets infer](command-line.md#sets-infer): run a trained posterior on your recordings, grouped by
   the drive each was made under.
4. [What the window remembers](window.md#what-the-window-remembers) and
   [Supported models](window.md#supported-models): which boxes keep their values from one session to
   the next, and which models each screen accepts.
5. [Calibration at a design, and the floor](science.md#calibration-at-a-design-and-the-floor) and
   [The pass rule](science.md#the-pass-rule): how a set posterior is calibrated at a design, and
   what a calibration result can tell you.
6. [Was a variable worth recording?](window.md#was-a-variable-worth-recording): what a second
   variable, such as the open probability, told you of each parameter that the first did not, step by
   step, and how far to trust the answer.

### For a successor

You will maintain and extend the code.

1. [Getting started](getting-started.md): launching, the two roots, and the store's records, names
   and ids.
2. [Architecture](architecture.md): the module map, the stages and the compositions that chain them,
   the store, both front ends, the solver and memory planning.
3. [Rules and traps](rules-and-traps.md): the rules the code keeps, among them that a bad input is
   refused before anything is spent, as a `core.refusals.Refusal` that names the setting at fault by
   a key each front end maps to its own control or flag, and that every setting travels as an
   argument; and the traps that have already cost a run.
4. [Testing](testing.md): the interpreter, the test gates and their markers, the card tests the
   fast gate runs, and what a green suite does not certify.
5. [Conventions](command-line.md#conventions) and [Exit codes](command-line.md#exit-codes): how the
   tool reports a refusal, with the flag that answers it, and what each exit code means.

### For a reviewer

You want to judge what a trained model can claim, and check it for yourself.

1. [Reading calibration honestly](science.md#reading-calibration-honestly),
   [Identifiability limits](science.md#identifiability-limits) and
   [The August 2026 retrain](science.md#the-august-2026-retrain): what a calibration result does and
   does not show, which parameters the data cannot pin down, and what the last full retrain measured.
   [Was a variable worth recording?](window.md#was-a-variable-worth-recording) is how a claim that a
   parameter needs a variable is made and confirmed.
2. [The artifact store](architecture.md#the-artifact-store): how each record carries its settings,
   its parents and its log, and what loading a record refuses.
3. [Narrowing-round safety rules](rules-and-traps.md#narrowing-round-safety-rules-for-a-set-posterior): each rule a
   narrowing round keeps, where the code enforces it, which test pins it, and which rules are still
   only written down.
4. [Gates](retrain.md#gates) and [Afterwards](retrain.md#afterwards): the gates a retrained model must
   pass, and which record answers each one.
5. [artifacts](command-line.md#artifacts) and [sets sbc](command-line.md#sets-sbc): to reproduce a
   calibration, print its record with `python -m core artifacts show calibration <ref>` and run it
   again with `sets sbc` and the posterior, the design, the settings, the seed and the device it
   records. A calibration of the earlier design cannot be run again: its command is gone.

## The pages

- [Getting started](getting-started.md): launching PRISM, inputs and records, a first run in each
  front end (in the window, the six steps and what Home offers on a reopening), and the artifact
  store.
- [The window](window.md): each screen, the inference settings, what the window remembers, and which
  models each screen supports.
- [The command-line tool](command-line.md): every subcommand, mode and flag, with worked examples.
- [Bringing recordings](recordings.md): the input files including run plans, what a bench recording
  must be, defining a model of your own, typing an experiment, and the experiment file.
- [The science behind the settings](science.md): the reasoning behind each setting, what the last
  retrain measured, and the open questions.
- [Architecture](architecture.md): how the code is put together, from the module map to memory
  planning.
- [Rules and traps](rules-and-traps.md): the rules the code keeps, the narrowing-round safety rules,
  and the traps that still bite.
- [Testing](testing.md): the environment, the test gates and markers, and the checks on the graphics
  card.
- [The retrain runbook](retrain.md): the next full-size training run, from its decisions to its
  gates.
