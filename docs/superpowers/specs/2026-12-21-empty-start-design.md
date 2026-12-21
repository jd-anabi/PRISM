# The empty start: design

**Date:** 21 December 2026. **Status:** APPROVED by the owner on 21 December 2026 ("Approve the design"). Written in the session started from
`docs/superpowers/prompts/2026-12-21-empty-start.md`, read against HEAD `4c79c25d`. The workspace is
`.superpowers/sdd/2026-12-21-empty-start/` (untracked): the ledger `progress.md`, the pictures the owner chose from
(`layouts/layouts-v1.html`) and two audits (`audit-any-model.md`, its findings cited here by its own labels, B, M and L;
`audit-tests.md`). This session builds all three stages, stopping at a clean state if a limit nears.

## 1. Intent

A fresh PRISM holds no model. The owner brings a model in, typed or imported, types the experiment into a form, trains
on it, and every step of the window works for it. This is the last piece before the first full-size run.

**Goals.** No shipped model, and a first launch that says what to do; a builder that types any typed model, the 3D hair
bundle among them; the experiment form; any typed model through the window's steps; a learning bar for a model 0.69 was
not measured on; `retrain.md` true for the owner's run.

**Non-goals.** User-written statistics; the full-size run or any long run; the narrowing round on several variables;
a new look.

**Anti-goals: failures even if it runs.** A save that drops a part of a model; the owner's files lost, changed or read
by a test; a number the hair bundle computes changed without being named; a model that trains on something other than
what its page says; a pass that means less for one model than for another without saying so.

## 2. The owner's decisions (21 December 2026)

| # | Question | Answer |
|---|---|---|
| 1 | Where models live | PRISM's models folder, `Resources/Models/`, ignored by git. Each training's record keeps its own copy of every input file. |
| 2 | How the hair bundle enters | "Import a model"; typing also works. |
| 3 | The checks' three sets, for any model | PRISM makes them from the experiment. The hair bundle keeps its three. |
| 4 | The learning bar for another model | It must have learned something; the narrowing is shown plainly. The hair bundle keeps 0.69. |
| 5 | The builder | Picture 2B: the parameters beside the equations, appearing as they are typed; one column when narrow. |
| 6 | The experiment form | Picture 3A: the usual set first, then how far sets may differ. |
| 7 | Changing what a training used | It opens as saved, names the training, and is changed only by saving a copy under a new name. |
| 8 | Bounds, cells and units files | PRISM writes them as JSON from now on, and still reads the text ones. |

## 3. Approaches considered

- **Where models live.** The same folder, out of git (chosen); a folder of the owner's own (safer from git, more to
  change); an example kept in git (PRISM still ships it).
- **The checks' sets.** Made from the experiment when a check reads them (chosen); picked by the person; written as
  three files beside the experiment (they can drift from it).
- **The learning bar.** Learned something (chosen; no card time); a reference training per model (up to an hour each);
  no bar.
- **The tests' model.** Their own copy of today's 18 files under `tests/`, handed to the test process as its inputs
  folder (chosen: the digests and numbers that guard the science stay the same ones); a small new model (every pinned
  number would have to be made again).
- **The input files' format.** JSON written, text still read (chosen); text kept; JSON only, old files converted.

## 4. The design

### Stage 1: models

- **The builder page**, in the window's look, drawn as 2B. It holds the name, the equations (rate, noise strength,
  start: a number, or a range drawn whole or evenly), the named expressions, the drives and the constants. The
  parameters are read from the equations as they are typed, each with its usual value, its range, and whether the
  training reads it plain or on a log scale (what that setting does today: draws stay even across the range). "Detect
  parameters" and "Validate" go: the page checks as it is typed and says so under "Before you save".
- **Drives.** Each has the name the equations use, its unit, and what it is divided by: the model's own scale
  (`x_scale / t_scale`), a scale of its own with a range, or an expression such as the force the temperature implies.
  Boltzmann's constant is offered; other constants are typed with their unit.
- **Scales and units.** Length, time and force units are chosen; every scale, derived scales' inputs such as `T`
  among them, has a usual value and a range of its own, shown in the units chosen (today: half to twice, no force: B4).
  A scale is one because the model declares it, not by its name. The model file's format gains what this needs.
- **Whose ranges.** The page shows and saves the ranges of one named bounds file, and says which: `default` for a new
  model, a picker when there are several. Step 2 trains on the file picked there, as today.
- **JSON, and text still read.** One reader takes both formats for bounds, cells and units and gives the same values;
  every list and flag that takes a file takes either. One name means one file: a save never leaves `NAME.txt` and
  `NAME.json` side by side, but asks for a new name, and a folder holding both is refused, naming them. A cell may
  still be typed by hand in either format.
- **A save drops nothing and overwrites nothing it did not write.** Every part a model file can hold is typed or shown,
  so read-only opening goes. A bounds or cell file edited by hand since PRISM wrote it is kept, and the page says so,
  asking for a new name for the one it writes. A first experiment is written with a new model: spontaneous recordings
  only (`experiments.default_experiment`), so that the model is listed at step 1 at once.
- **Import a model.** Pick a model's folder. PRISM checks the model file, the units, and every bounds, cell, plan and
  experiment file as it would at use, then copies them in unchanged, text or JSON. It is refused whole when the model
  file, the units or every bounds file cannot be read, or when a model of that name is there; any other file it cannot
  read is named and left out. **Open the folder** stands beside each model, for a copy of one's own.
- **Delete** sends the model's whole folder to the Recycle Bin, after a question that names what goes. Today it erases
  the bounds and cells for good, which git could undo; out of git, nothing could.
- **Decision 7 for models.** "Used" means a prior, a posterior or a kept training in Records names the model; from stage
  3, that its copy holds the same equations. A used model may gain another bounds file without being copied.

### Stage 2: experiments, and any model through the steps

- **The form**, drawn as 3A, a page opened from step 1 (**Open**, **New…** beside the experiment's list) and from Your
  own models. It shows the name and frame interval, what is recorded, the usual set (a row a drive), how far sets may
  differ, and beside them three sets the training might draw, really drawn from the ranges typed, and the three sets
  the training will be checked on.
- **Decision 7 for experiments:** used means a posterior or a kept training holds the same experiment.
- **The ranges are proposed from the usual set** and stay the person's to change: spontaneous 0 to 8, drives 0 to 12, 1
  to 6 recordings each, 1 to 32 in all, each upper end raised to hold the usual set; lengths from a tenth of the longest
  usual one up to it, never under the 513 frames a training can read (L2); frequency a tenth to ten times the usual,
  kept under half the frame rate; amplitude a twentieth to three times. With no drive in the usual set, everything is
  spontaneous.
- **Hidden until asked for** ("Rarely changed"): tones at once, phase, constant force, how often each variable is
  recorded. The form offers sine drives only; an experiment file holding another kind opens as saved, not editable.
- **Refusals** are the reader's own (`core/experiments.py`) and the trainer's (L2), and one new one for drives of mixed
  units, each shown under the row it is about.
- **The three check sets** keep their names and places in the records (`spontaneous-pair`, `bench`, `largest`). A file
  of that name is read only when it records the same variables, over the same ranges, at the same frame interval as the
  posterior's experiment; otherwise the set is made from that experiment: two spontaneous recordings at the usual
  length; the usual set; and the most the ranges allow, its tones spread evenly on a log scale over the frequency range.
  Each is held inside the ranges. The form refuses those three names. Made from `development`, they must hold the
  conditions and recordings of today's three files, the tones to four figures; a test pins it. A record keeps a made
  set's full text. (B1, B2)
- **A set equal to an earlier one** is not checked twice, and the page says so; it stays there for the step check, the
  map and the simulated cell. A model with spontaneous recordings only passes on its spontaneous sets, and the page says
  it was never checked on driven ones.
- **The learning bar.** 0.69 is judged where it was measured: on tier-1's twelve parameters, at a pair of two
  spontaneous recordings of 10 s. Everywhere else the bar is judged on the usual set: it fails when no parameter's
  answer is narrower than 0.9 of its starting range's spread. The page shows each parameter's narrowing and says that
  no bar was measured for this model.
- **Any model through the steps.** The audit's findings are fixed as it says, except as section 6 states:
  - the experiment's frame interval reaches the configuration, the prior's screen and every record (B7, M1), and an
    interval such as 1/2400 s can be typed back (B6);
  - the prior's screen tests every variable, and its grid reaches its whole length (M4, M8);
  - a step too coarse for the model's fastest time scale is said under Attention (M3);
  - drives show their own unit, and step 5 offers none to a model without one; two drives work when they share a unit,
    and an experiment mixing units is refused by the form (B3, M2, M6);
  - the temperature is what the model declares, not a parameter named `T` (M7); the wrong `f_scale` warning goes (M5);
  - the predictive check's reference tone comes from the frame rate (M10); words naming hair bundles or times measured
    on them become general (M11); a check of a drive's use
    leaves out a model never driven (M14);
  - a prior screened at another frame interval than the experiment's is said under Attention, and the command line's
    `prior` takes `--experiment`;
  - step 1 lists a model with no readable experiment and offers to make one (M13).
- **The card test** runs on the model, bounds and experiment in use, in the window and on the command line; for several
  variables it leaves out its narrowing round and says so.

### Stage 3: the empty start

- **Records.** A prior, a posterior, an observation and a kept training keep a copy of the model, bounds, units, cell
  and experiment files as read at the run's start. Loading a prior or a posterior whose equations or units differ from
  the model's file is refused, as its other mismatches are (M9). This replaces the advice to commit, and its lines on
  the window's pages go (M12).
- **The owner's files.** Before anything is untracked, `hairbundlegatingspring3d/` is copied whole to
  `Documents\PRISM models\` and compared byte for byte; then `git rm --cached` and an ignore line, never `git mv`. The
  files on disk stay until the owner says, separately, that the folder may be emptied for the fresh start. The commit
  message and the guide warn that a checkout across it can remove ignored files.
- **The first launch**, drawn as picture 1: Home offers **Type a model** and **Import a model…**, and the way to a first
  result. Step 1 with no model leads to both. Records and Help say what they hold with none.
- **The tests** run on their copy, from a temporary folder the root `conftest.py` makes; the real `Resources/` is only
  watched, by listing, size and time, and a run that would use it fails. They pass with an empty models folder and with
  the owner's in it.
- **The guide**, `retrain.md` first: the run on one variable or two, from Import to the narrowing round (one variable
  only), true of an imported model.
- **`CLAUDE.md`**: the sentences this makes untrue are shown word for word at the end and changed only on the owner's
  yes.

## 5. How it is checked

- Each stage: its plan approved by the owner; one Opus builder a task, two readers; the three-reader review; one fix
  wave; the pages drawn offscreen at the opening and least sizes, light and dark, and read; the fast gate alone on the
  final head. After every task the kernels' digests and the 465 numbers are the same.
- **The hair bundle typed into the builder equals its file** in what it means: the same compiled model, kernel text,
  ranges and unit values. Its text files and the same values as JSON read the same.
- A fault found on a page of phase 4 or 5 is fixed when it stands in the way, and told to the owner otherwise.
- **Four other models** go through every step they are offered at a tiny size, on the card where the step needs it: one
  variable with no drive; two variables on the default drive scale; a force with its own scale; two drives. Also a frame
  interval that is not 1 ms.
- Before stage 3 closes, the owner is asked once whether PRISM may be opened on the real screen, on a scratch store,
  from the empty start to a tiny training. On a no, what stays unseen is said.

## 6. Limits that stay, each said where a person meets it

- The narrowing round takes a posterior of one variable (B5).
- Every parameter with a range is inferred; none can be held fixed.
- Two drives must share one unit; the form offers sine drives only.
- Units are a length, a time and a force.
- A first experiment has no measurement noise until it is typed (L6).

## 7. Calls made without the owner

- No edit inside the code a kept training is held to (`SET_FIT_CODE`): each fix that would need one is a limit above or
  a warning. If a stage finds it cannot avoid one, it asks first.
- The bar of 0.9, on the parameter that narrowed most, on the usual set. Cost if wrong: it passes a training that
  learned one parameter alone; the page shows the rest.
- The ranges proposed from the usual set. Cost: a starting point the person changes.
- An import leaves out and names a file it cannot read, rather than refusing the model. Cost: an experiment missing
  until it is mended.
- The copy's place, `Documents\PRISM models\`. Cost: a folder to move.

## 8. Left to the builder

Module names and splits; how the page waits between keystrokes before it reads the equations; how a hand-edited bounds
file is recognised; the made sets' code, held to today's three files; the copies' file names inside a record; the four
models' exact equations.
