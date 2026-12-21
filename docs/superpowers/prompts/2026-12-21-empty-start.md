# Prompt for a Claude Code session: the empty start (PRISM ships no model; models and experiments are typed into the window), designed and then built

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 21 December 2026, at the owner's ask, by the chat that built
phase 5, at HEAD `56bf8737`. Treat every path, line number and count below as a lead to re-find, not as
a fact.

These parts are the owner's own words or decisions:

- On 24 November: files the software writes are JSON; one folder per model; the experiment is typed
  into the software and saved, not made by hand; the finished software is "clean": a model is typed
  into the builder, and the builder writes its files.
- On 11 December, the empty start is "Its own piece, before the big run". The deletions' spec records
  it (decision 9): PRISM ships no model, and gains the experiment form, "designed with the owner from
  pictures", any typed model in the window, and a general floor, "so that the owner launches fresh for
  the run, types the models in, and the builder writes their files".
- On 14 December, "Yes, drop them": the fast gate, in one process, is the one gate of record. Do not
  propose the card smoke gate, the repeat card runs or the full-size slow test back.
- On 21 December: "I'm not doing the walkthroughs, marked them as complete". The walkthrough's 61 open
  rows are closed as not walked. Write no new rows and list none as owed.
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- On spending: finish at a clean state when the limits are near; but "please stop insisting to wait for
  the reset when we have like 18% left".
- The leaner way: one Opus builder per task, two readers (Sonnet and Opus; a text-only task one Sonnet
  reader), bigger tasks, the three-reader review once, at the end of a stage.
- "Let's try to get this done quickly". The owner is impatient with long updates: short and concrete.
- Long runs are started from the window, by the owner.

---

PRISM: the empty start. A fresh PRISM holds no model. I type my model into the window, type the
experiment into a form, and train on it. This is the last piece before my first full-size run.

## What I want

Designed with me, then built:

1. **No shipped model.** PRISM opens with an empty model list and says what to do first.
2. **The builder types any typed model**, the 3D hair bundle among them.
3. **The experiment form.** What is recorded, the drives, the recordings and the family a training
   draws from, typed in and saved as the experiment's JSON file.
4. **Any typed model through every step of the window**, not only the 3D hair bundle.
5. **A general floor**: the pass rule's narrowing bar for a model it was not measured on.

**Non-goals:** user-written statistics; my full-size run; any long run; the narrowing round on several
variables, unless I ask for it.

## What stands today (found on 21 December; check each)

- **The builder cannot type my model.** It opens a model with named intermediates, entry points,
  constants or a random start read-only (`model_store.builder_view`, `_PART_WORDS`), and
  `HAIRBUNDLEGATINGSPRING3D` uses all four. The observation design left these to this work: the builder
  "gains intermediates, entry points and derived scales, and writes the default experiment"
  (`docs/superpowers/specs/2026-11-23-observations-as-data-design.md`, "Overlap with the last stage").
- **The builder writes no experiment.** `experiments.default_experiment` exists and nothing in `core/`
  calls it. A model with no experiment file is not listed at step 1 (`set_models.trainable_models`).
- **Experiment names are fixed in the code.** The checks look for `spontaneous-pair`, `bench` and
  `largest` (`set_pass_rule.DESIGNS`, repeated in `core/gui/check_catalogue.py`,
  `core/gui/set_readings.py`, `core/gui/widgets/artifact_table.py` and `core/artifacts/store.py`), and
  step 1 opens on `development` (`session.USUAL_EXPERIMENT`). A new model has none of them.
- **The floor is judged for one box alone.** `set_pass_rule.FLOOR_BAR` (0.69) was measured on
  `TIER_1`, the hair bundle's twelve parameters. For any other model it is reported and never judged.
  The parameter it leaves out is the temperature, by the name `T` (`set_calibration.TEMPERATURE`).
- **The shipped model is what the tests stand on**: 43 files under `tests/` name it or its files. So do
  the command line's card test (`core/tool/sets.py`, `SMOKE_MODEL`), the window's label
  (`core/gui/chain.py`) and six pages of the guide, `retrain.md` among them.
- **Its files are my work**: the model file, the bounds, the cells, the units and nine experiments
  under `Resources/Models/hairbundlegatingspring3d/`. Nothing of them is deleted, moved or changed until
  I have said where they go.
- **`docs/guide/retrain.md`**, the full-size run's route, is written for one variable and for the
  shipped model. It has to be true of what this piece leaves.
- **Nobody has seen the window's pages of phases 4 and 5 on a real screen.** The walkthrough was closed
  without being run. Expect faults there, and count finding them as part of this work (see "Seeing the
  window").

## What the design must settle

These are leads. Put each to me as a question with a short plain background and a recommendation.

- **Where my model goes** when PRISM stops shipping it. For instance: it stays in my own folder, out of
  the repository's shipped files; or a file PRISM can import, so that I do not retype it. Must I really
  type it by hand for the run, or is importing enough? Say what git tracks afterwards: `CLAUDE.md` wants
  a run's input files committed before a long run.
- **What the tests use instead**: the same model as a test file, or a small one. The numbers' and the
  kernels' digests that guard the science must stay the same ones.
- **The builder's new parts**: named intermediates, constants, entry points with their units and derived
  scales, and random starts. How each is typed, checked and explained. A save must never drop a part.
- **The experiment form**: where it lives (its own page, step 1, or beside the builder), what it shows
  first, and what it hides until asked for. Pictures before code. Settle too:
  - whether it edits an existing experiment, and what happens to a posterior trained on one that is then
    changed;
  - how the family is explained in plain words;
  - which refusals the reader already makes (`core/experiments.py`) and where the form shows each.
- **The checks' designs for any model**: who makes them. For instance, the form or the builder writes a
  set of usual experiments from the model, or the checks let me choose which experiments to read. What
  "passing the rule" means when a model has only spontaneous recordings.
- **The general floor**: what replaces 0.69 on another model. For instance: a bar measured for each model
  by a short reference training; a comparison that needs no measurement; or no bar, with the reading
  reported plainly. Name what each costs on the card and what it would miss. The hair bundle keeps its
  bar unless I say otherwise.
- **The first launch**: what Home, step 1, Records and Help say with no model, and how a person gets from
  nothing to a first training.

Propose how to cut the piece into stages, each with its own plan, reviews and gate, and say which this
session builds. One possible cut: the builder's new parts; the experiment form and the checks' designs;
no shipped model, the floor and the guide.

## What this session is for

1. **The design**, with `superpowers:brainstorming`: my answers first, then pictures of the builder and
   the form, then a short spec for my approval.
2. **The build**, once I approve a stage's plan, in this same session.
3. **The records**: STATE, the memory, `retrain.md` ready for my run, and my report.

If the weekly bar or the context nears its end, stop at a clean state and write the prompt for the chat
that continues.

## Before any work

- **Read** `CLAUDE.md`; `docs/STATE.md`'s head (phase 5's entry, and "Known, left small" below it);
  `docs/superpowers/specs/2026-12-11-deletions-design.md` (decision 9);
  the observation design's part on the experiment file and its "Overlap with the last stage";
  `docs/superpowers/specs/2026-12-08-window-on-sets-design.md`;
  `docs/superpowers/specs/2026-12-15-observed-variables-and-report-design.md`.
- **Read the guide's** `recordings.md` ("Defining a model of your own" to the end), `window.md`,
  `getting-started.md`, `science.md`'s "Calibration at a design, and the floor", `testing.md`,
  `rules-and-traps.md` and `retrain.md`.
- **The workspaces** (untracked; never delete or move any): phase 5's
  `.superpowers/sdd/2026-12-15-phase-5/` (its ledger; `controller-checks.ps1`, which compares the kernels
  and 465 numbers; `gates/fast_gate.ps1`) and stage 3's `.superpowers/sdd/2026-12-18-phase-5-stage-3/`
  (`owner-report-stage-3.md`, the small things left).
- **Check** that the tree is clean, no long run is live, no PRISM window is open, and
  `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (4099 at phase 5's close).
- **List the kept trainings** (`python -m core artifacts list fit`; none on 21 December).
- **Usage:** read the usage card when you start and before every agent dispatch, and tell me where the
  weekly bar stands (0 % on 21 December, resetting on 27 December at 04:00 UTC). Keep going while it has room. Extra usage is on and nothing may run past 100 %: stop
  starting agents near about 95 %, at a clean state.
- Read the clock before you write a time.

## Seeing the window

I am not running a walkthrough. So the chat looks for itself:

- every page this piece adds or changes is drawn offscreen to a picture, at the opening size and the
  least, light and dark, and read by the controller before the stage's gate;
- before the last stage closes, ask me once whether you may open PRISM on my real screen, on a scratch
  store, and go from an empty start to a tiny training yourself. If I say no, tell me plainly what stays
  unseen;
- a fault found on a page of phase 4 or 5 is fixed here when it stands in this piece's way, and told to
  me otherwise.

## Skills and plug-ins

Load each before the work it covers, read it fresh, and tell me which one you are loading. Where a skill
and a rule of mine differ, my rule wins.

- `superpowers:using-superpowers` at the start.
- `superpowers:brainstorming` for the design: questions in plain language, batched, no code names. Use
  its visual companion, or drawings in the chat, for the builder and the form.
- `frontend-design:frontend-design` or `impeccable:impeccable` for the two forms' layout and words,
  inside the look the window already has: no new look.
- `superpowers:writing-plans` for each stage's plan.
- `superpowers:subagent-driven-development` to build it, the leaner way, with `model` set on every agent,
  one fix wave and its re-read, and the workspace kept.
- Alongside: `superpowers:test-driven-development`, `superpowers:requesting-code-review`,
  `superpowers:receiving-code-review`, `superpowers:systematic-debugging`, and
  `superpowers:verification-before-completion` before any "done" or figure reaches me.
- Not used: `using-git-worktrees`, `finishing-a-development-branch`, `executing-plans` (local `main`, I
  push). No workflow unless I ask for one in my own words.

## Rules that bind

- **My files** under `Resources/` are read freely and changed only as I have agreed.
- **Protected code:** an edit inside the code `set_fit_state.SET_FIT_CODE` names, even a comment, makes
  every kept set training unresumable: list them first, and ask me.
- **Trainings:** an hour or less on the card each, from the command line, alone on the card, into a
  scratch store. At least three seeds wherever a bar or two designs are compared. No long run.
- **Dependencies:** a new one only on my yes, by `uv add`, with no suite and no window running.
- **`CLAUDE.md`** changes only on my yes, with the exact lines shown, each in its own commit. This piece
  makes several of its sentences untrue (the shipped model's among them): collect them for the end.
- **A failed comparison, a missed bar or a failed check** comes to me before anything more changes.
- **Code rules:** every knob an argument; no public stage mutates its configuration; every pre-spend
  refusal a `Refusal` with a field key; nothing shippable cites this prompt, STATE, a spec or a plan.
- **Suites:** one pytest process at a time; no source edit while one runs; long ones in the background,
  logged.

## The gate

On each stage's final head, the fast gate alone: one `pytest -m "not slow"` process, in the background,
through a script like phase 5's (34 min 55 s at 4099 tests on `ec0360f2`, 19 December). A new time of
record goes in `docs/guide/testing.md` and STATE's gate table together.

## When you stop

Commit on local `main`, one commit per logical step, short messages. Update STATE and the memory. Then
tell me, briefly and in plain words: what landed; the checks, with their commands; the gate and its time;
what you decided without me, each with its cost if wrong; what stays unseen on a real screen; and the
steps of my full-size run as they now stand.
