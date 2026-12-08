# Prompt for a Claude Code session: phase 4, stage 3 of the observation design (the window on the new design)

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 8 December 2026, at HEAD `182da4d0`, by the side session that
built phase 4's stages 1 and 2. It was committed right after STATE's entry and was not pushed (the
owner pushes). It starts from phase 4's approved spec, STATE's head entry of 8 December, and stage 2's
workspace. Treat every path, line number and count below as a lead to re-find, not as a fact.

These parts are the owner's own words or decisions:

- **2 December, phase 4's design** (`docs/superpowers/specs/2026-12-02-sets-and-deletions-design.md`,
  section 2):
  - decision 1: four stages, "the window third";
  - decision 12: "Switch after a pass: stage 3 starts only once the development training passes; the
    window then trains and reads the new design alone, and today's path stays on the command line
    until stage 4 deletes it";
  - decision 13: today's twelve checks: "Retire eight, rebuild four".
- **7 December**, after the single development training missed the pass rule at two seeds of three:
  "Average several (Recommended)": combine the long trainings into one posterior that draws from each
  in turn, checked by the pass rule; a pass confirmed with three fresh seeds before stage 3. It
  passed twice.
- **8 December**, when the step check fired on the fresh trio's average: "Go on, settle it later
  (Recommended)". The pass is final. Before the deletions, a calibration check is built and run on
  recordings simulated at a finer step, to see whether the shift matters.
- **24 November**, at phase 0's approval:
  - the files the software writes are JSON;
  - each model has one folder;
  - the experiment is typed into the software, in a form, and saved as a file, never edited by hand.
    The form "comes with the window work (phase 4) or the builder".
- **5 and 6 October, the window redesign:** "I require extreme clarity for this science application".
  Layouts were chosen from pictures; rows were added to the display walkthrough for what only a real
  screen shows.
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- **On spending:**
  - 16 October: "Try to also finish things up at a clean state when usage limits are near their max, I
    won't buy anymore credits";
  - 12 November: "please stop insisting to wait for the reset when we have like 18% left, it wastes my
    time because you could have been doing this overnight".
- **The leaner way** (11 November):
  - one Opus builder per task;
  - two readers per task (Sonnet and Opus);
  - bigger tasks;
  - the three-reader review once, at the end of a stage.

  The speed-ups of 30 November apply where they fit:
  - a text-only task runs beside a measuring task when the two touch different files;
  - a task that writes no repository file is read by the final review alone;
  - a text-only task is read by one Sonnet reader;
  - the gate of record runs while the fix wave's re-read reads, and runs again if the re-read finds
    something.
- **Since 5 October:** long runs are started from the window, by the owner. The first full-size
  training of the new design is the owner's, from the window, after phase 4.

---

PRISM: phase 4, stage 3, the window on the new design. After stage 2, PRISM trains, judges, averages,
narrows and infers from a set of recordings of one cell, but only from the command line
(`python -m core sets ...`). The window still trains and reads today's design: one recording, the chi
mode, the Fisher rotation. This stage moves the window onto the new design alone. Today's path stays on
the command line until stage 4 deletes it.

## What I want

Stage 3 designed with me, then built, from phase 4's spec, section 5, "Stage 3: the window on the new
design". The spec's text, in short:

- **Step 1, Model and options:**
  - loses "Kind of observation" and the chi rows;
  - gains the experiment picker, remembered like the bounds file;
  - gains the choice of statistic sets.
- **Step 5, Inference:** the recordings form becomes a table of recordings, each a file with its
  condition and its measured frame interval. Files, kinds and frequencies are remembered; every drive
  amplitude opens blank, as `CLAUDE.md` requires.
- **The Training step** trains the new design, with its kept trainings and their resume.
- **Step 3** loses the Fisher rows; **step 6** loses the rotation row.
- **Step 4, Checks,** lists the new design's checks (decision 13):
  - calibration at a design, with the floor;
  - the predictive check;
  - the step check;
  - use of each part of the input;
  - timing of a short fit;
  - the card test.

  The pass rule's two (calibration with the floor, and the predictive check) decide; the rest inform.
- **The run's page and the Checks page** read the new engine sentences.
- **Records** shows the new records; its Mode and Width columns change.
- The layouts go through the window redesign's own process.
- `CLAUDE.md`'s lines on the remembered selections change on my yes.

## What this session is for

1. **The design.** Use `superpowers:brainstorming` with me on what the spec leaves open and on the
   questions below. The layouts are mine to choose from pictures: use the visual companion, or a
   sample built in PySide6, as the redesign did. Then write a short spec for stage 3 and its plan,
   each for my approval.
2. **The build,** once I approve the plan, in this same session, the leaner way:
   - one Opus builder per task, and two readers per task;
   - the three-reader review at the end;
   - one fix wave and its re-read;
   - the gates on the final head.
3. **The display walkthrough's new rows,** for me to run on a real screen.
4. **The records:**
   - STATE, the memory and my report;
   - the prompt for stage 4 (the deletions), carrying the step question below as its first task, unless
     this session settles it first.

If the weekly bar or the context nears its end, stop at a clean state (an approved plan, or a stage
closed) and write the prompt for the chat that continues.

## What the design must settle

Put each to me as a question with a recommendation, in plain words.

- **Averaging in the window.** No single development training passed the rule at two seeds of three;
  the average of three passed twice (stage 2's `task-9-verdict.md`). Should the window's Training
  step train several seeds and average them by default (`sets average`)? How should a person see a
  training's members, and resume one? A full-size training is then several full-size trainings:
  hours to days each on the card. Say what that costs before I choose.
- **The experiment form** (my wish of 24 November). Step 1 gains an experiment picker. Is the
  experiment typed and saved in the window in this stage, or only picked from the files the command
  line uses? The shipped experiments are `acceptance`, `development`, `spontaneous-pair`, `bench` and
  `largest`, under `Resources/Models/hairbundlegatingspring3d/experiments/`.
- **The models the window offers.** The set path admits the typed model `HAIRBUNDLEGATINGSPRING3D`.
  Its prior is today's prior made for the built-in twin `NADROWSKI` over the same box (stage 1's
  Ruling 36). What does step 1 offer, and what does step 2's prior become, while the built-ins live
  until stage 4?
- **The table of recordings** in step 5:
  - what a person types for each recording;
  - what is refused, naming the recording (a measured interval more than 1 % from the experiment's,
    a recording too short for its readers);
  - how the in-distribution warning's three parts are shown.
- **The checks' readings.** How each check's result reads on the Checks page and in Records:
  - calibration's coverage per parameter at four levels, against its line, with the floor;
  - the predictive check's flagged share, and its figures for reading;
  - the step check's classifiers and paired difference.

  Say what decides and what informs.
- **The narrowing round** (`sets round`) in step 6: kept and resumed like a training. Say which of
  today's round controls stay.
- **What is remembered.** The selections and their keys in `PRISM.ini`. A stale key an older build
  left there is ignored, not restored. Plans fill the forms of every step only when a press asks.
- **The `CLAUDE.md` lines this stage makes false:**
  - "the model and the kind of observation" among the remembered selections;
  - the "Model and options" step's χ displays;
  - "A set training (`python -m core sets train`, which no window reaches yet)";
  - "today's lists of kept trainings skip it";
  - the window route of a resume.

  Show me the exact lines, each for my yes and its own commit, in the task that makes them false.

## Owed before stage 4 (the deletions)

- **The step question** (my answer of 8 December). On the fresh trio's average
  (`dev_long_avg456`), the step check's paired difference was −0.12 in log density at 3.4 errors.
  Simulated at half the step, the same truths get about 10 % less density. Five more step checks
  found the same direction (about −0.10 at about 4.4 errors together). Every classifier was at
  chance, and the first trio's average showed no such shift.
- **The check to build:** a calibration whose observations are simulated at half the step, run on the
  fresh trio's average, at the three designs, judged against the same lines. If it passes, the step is
  fine enough for what the posterior is used for. If it misses, the result comes to me before
  anything is deleted.
- Built test-first. A development run of minutes, from the command line, in a scratch store.
- It belongs at the start of stage 4's plan, unless it fits beside this stage's window tasks (it
  touches `core/SBI/set_calibration.py` and `core/tool/sets.py`, not the window). Say which when you
  plan.
- The posteriors are in stage 2's scratch store, `.superpowers/sdd/2026-12-03-sets-stage-2/dev-store/`.
  Never delete or move it.

## Parked for this stage

Stage 2's ledger, `.superpowers/sdd/2026-12-03-sets-stage-2/progress.md`:

- Ruling 57's three cosmetic points, for the first task that edits their files. They are in
  `final-fix-rereview.md`.
- Task 9's deferred minors:
  - a garbled refusal message in `core/SBI/set_average.py`, about line 376, and an odd phrase about
    lines 242 to 243;
  - the first log line written before the members are checked;
  - several refusals of the average untested one by one;
  - a 152-character test line in `tests/test_recordings.py`.
- What stage 2 found, for the readings and for phase 5:
  - the predictive check is not sharp: it never flagged white noise or cells outside the box, and
    flagged a pure tone only sometimes;
  - thirty-two recordings narrow the posterior barely more than two;
  - taking the drive track away changes the answer far less than taking the spectrogram away.

  The window's readings should not claim more than this.

## Before any work

- **Read:**
  - `CLAUDE.md`;
  - `docs/STATE.md`'s head, the entry of 8 December, then 3 December's;
  - phase 4's spec, whole;
  - the window redesign's spec, `docs/superpowers/specs/2026-10-05-window-redesign-design.md`: its
    sections 1 to 3 and 6, and the parts of its appendix for the steps this stage changes. Its
    pictures and records are in `docs/superpowers/specs/2026-10-05-window-redesign-assets/`.
- **Read the guide:**
  - `docs/guide/window.md`;
  - `command-line.md`'s `sets` family;
  - `science.md`'s pass rule and checks;
  - `testing.md`'s window suites and the set path's card tests;
  - `rules-and-traps.md`.
- **Stage 2's workspace,** `.superpowers/sdd/2026-12-03-sets-stage-2/` (untracked; never delete or
  move it):
  - the ledger, with Rulings 40 to 63;
  - the verdicts `task-8-verdict.md`, `task-8b-verdict.md` and `task-9-verdict.md`;
  - `owner-report-stage-2.md`;
  - `claude-md-proposals.md`: the four `CLAUDE.md` changes stage 2 left, made on my yes of
    8 December (`e3634ba1` to `5fe01ee0`);
  - the gate logs in `gates/`;
  - `dev-store/`.
- **Check** that:
  - the tree is clean;
  - no long run is live;
  - the card is free;
  - no PRISM window is open;
  - `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (5150 at stage 2's close).
- **How much to spend:**
  - Read the usage card when you start and before every agent dispatch, and tell me where the weekly
    bar stands. It was 14 % on 8 December, resetting on 13 December at 04:00 UTC.
  - Keep going while it has room, and never hold a task on an estimate.
  - Stop only when it nears its end, at a clean state: nothing half-built, the record written, and a
    prompt for the chat that continues.
  - Extra usage is switched on: nothing may run the bar past 100 %, so stop starting agents near about
    95 %.
- Read the clock before you write a time.

## Skills and plug-ins

I want every relevant skill used. Load each before the work it covers, read it fresh, and tell me which
one you are loading. Where a skill and a rule of mine differ, my rule wins. If a skill would help and
is not installed, tell me.

- `superpowers:using-superpowers` at the start.
- `superpowers:brainstorming` for the design: my questions in plain language, batched, each with a
  short background and a recommendation. Use its visual companion for the layouts.
- `superpowers:writing-plans` for the plan.
- `superpowers:subagent-driven-development` to build it, the leaner way, the workspace kept afterwards.
- Alongside the build:
  - `superpowers:test-driven-development` for every behaviour, each test red first;
  - `superpowers:requesting-code-review` and `superpowers:receiving-code-review` for what the readers
    find;
  - `superpowers:systematic-debugging` for any failure: a mismatch is a finding, not noise;
  - `superpowers:verification-before-completion` before any "done", check result or time of record
    reaches me. Every figure must come from a command run in the session, named.
- The design skills where they fit the window (`frontend-design`, `ui-ux-pro-max`, `impeccable`),
  used by their methods, by hand, as the redesign used them (its U20):
  - none of their programs run;
  - nothing of theirs in the repository;
  - no label of theirs in code, tests or the guide.

  They serve the approved look; they do not replace it.
- Not used: `using-git-worktrees`, `finishing-a-development-branch` and `executing-plans` (local
  `main`; I push). No workflow unless I ask for one in my own words.

## Rules that bind

- **Code that stays as it is:**
  - Until stage 4, nothing a user can run today from the command line computes anything different.
    The window moves onto the new design in this stage (decision 12).
  - `core/Solvers/sdeint.py` and `core/Simulator/` are not edited before stage 4.
  - Nothing in `fit_state.FIT_CODE` or `FIT_CONSTANTS` changes without my yes.
  - An edit inside `set_fit_state.SET_FIT_CODE`, even a comment, makes every kept set training
    unresumable. List the kept trainings first (`python -m core artifacts list fit`, read-only, in
    the scratch store), and ask me.
- **Trainings:**
  - Development trainings stay at an hour or less on the card each, from the command line, with the
    card to themselves.
  - At least three seeds wherever two designs are compared.
  - No long run.
  - Nothing written under `Artifacts/`: use a scratch store.
- **The window:**
  - No window is opened while a suite or a run is on the card.
  - The window's tests create hidden windows only.
  - What only a real screen shows becomes a walkthrough row for me
    (`docs/checklists/display-walkthrough.md`; its last row is G70).
- **Dependencies:** a new one only on my yes, added with `uv add` only while no suite and no window
  runs, and pinned in `pyproject.toml`, `uv.lock` and `requirements.txt`.
- **`CLAUDE.md`** changes only on my yes, with the exact lines shown, each change in its own commit.
- **The deletions** come in stage 4, after the step question above. A failed check comes to me before
  anything changes.
- **Code rules:**
  - Every knob is an argument; no public stage mutates its configuration.
  - Every pre-spend refusal is a `Refusal` with a field key, and the window names the control from its
    own table (`core/gui/fields.py`).
  - Nothing shippable cites this prompt, STATE, a spec or a plan (`tests/test_source_hygiene.py`).
- **Suites:** one pytest process at a time; no source edit while a suite runs; long suites run in the
  background, logged to a file.
- **Questions to me** in plain language, each with a short plain background and a recommendation.

## The gates

- **On the stage's final head:**
  - the fast gate, in one process, in the background, logged. It took 1 h 4 min 8 s at 5150 collected
    on 8 December, in the morning.
  - the card smoke gate with run 5's drill, exactly as `docs/guide/testing.md` gives them, with
    `$LASTEXITCODE` read after each;
  - the set path's card tests and the representation's alone, after a change to their modules;
  - the kernel's card tests alone, after a change to the fused simulator's modules;
  - the diagnostic card, if code under `core/diagnostics` that moves tensors changes;
  - the slow set, only if `git diff --stat 182da4d0..HEAD -- core/` reaches what its tests run: the
    tier-1 smoke, the chi pipeline, the probes' twin-cell check.

  Stage 2's chain script, `.superpowers/sdd/2026-12-03-sets-stage-2/gates/gates_chain.ps1`, runs them
  in order. Keep the computer awake while it runs: a first attempt died when the computer slept.
- **Times of record** go in `docs/guide/testing.md` and STATE's gate table together.

## When you stop

Commit on local `main`, one commit per logical step, with short messages. Update STATE and the memory.

Then give me, in plain words:

- what landed;
- the checks, with the commands that produced them;
- the gates and their times;
- what you decided without me;
- what is left for me, the walkthrough rows among it.

Then write the prompt for the chat that continues.
