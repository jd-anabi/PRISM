# Prompt for a Claude Code session: the observation design's phase 5 (channels beyond the first, and the identifiability report), designed and then built

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 15 December 2026, at the owner's ask, by the chat that built
phase 4's stage 4, at HEAD `03499b27`, and committed with STATE's entry right after it (not pushed: the
owner pushes). It starts from the observation design's approved spec, phase 4's specs, STATE's head
(the entry of 15 December) and stage 4's workspace. Treat every path, line number and count below as a
lead to re-find, not as a fact.

These parts are the owner's own words or decisions:

- The observation design approved, its phases in order. At its approval: "make sure that any
  computations for these statistics are fast, efficient, and correctly implemented".
- On 1 December, phase 3's decisions: user-written statistics come later, as a piece of their own after
  the observation design's phases.
- On 11 December: the first full-size training of the new design waits until phase 4 and phase 5 are
  both done. The deletions' spec records the owner's choice for the empty start (any typed model in the
  window, the experiment form, a general floor): "Its own piece, before the big run", after phase 5.
- On 14 December, asked whether every end-of-stage gate was needed: "Yes, drop them". The card tests
  run alone, the card smoke gate and the full-size slow test were dropped; the fast gate, in one
  process, is the one gate of record. Do not propose them back. Before adding any gate, show what it
  runs that the fast gate does not.
- On 15 December, "Yes, all fifteen": `CLAUDE.md` now says what stage 4 left (`90e95a48` to
  `8ee89cee`).
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- On spending:
  - 16 October: "Try to also finish things up at a clean state when usage limits are near their max,
    I won't buy anymore credits";
  - 12 November: "please stop insisting to wait for the reset when we have like 18% left, it wastes my
    time because you could have been doing this overnight".
- The leaner way (11 November): one Opus builder per task, two readers (Sonnet and Opus), bigger
  tasks, the three-reader review once, at the end of a stage. On 30 November four speed-ups, precedent
  here where they fit:
  - a text-only task runs beside a measuring task when they touch different files;
  - a task that writes no repository file is read by the final review alone;
  - a text-only task is read by one Sonnet reader;
  - the gate of record runs while the fix wave's re-read reads, and again if the re-read finds
    something.
- On speed: "Let's try to get this done quickly" (1 December); "Make sure we don't spend too long on
  implementing this ... I want this all done pretty soon" (23 November). The owner is impatient with
  long updates: keep what you tell me short and concrete.
- Since 5 October: long runs (a full-size training, a narrowing round) are started from the window, by
  the owner (`CLAUDE.md`).

---

PRISM: phase 5 of the observation design, its last. An experiment may record more than one channel
(the bundle's displacement and, say, a current or a concentration), and the identifiability report
says what an experiment can pin down before anyone records it. After this phase come the empty start
(its own piece) and then my first full-size run of the new design, from the window.

## What I want

Phase 5 designed with me, then built, from the observation design's spec,
`docs/superpowers/specs/2026-11-23-observations-as-data-design.md`: its parts E (observed variables)
and F (the identifiability report), part I's lines on the report, and section 6's phase 5:

- channel masks in training;
- the trained report, the local map and the rough report;
- the report's page and its subcommand.

Phase 4's specs amend it, and say what phase 5 inherits:

- `docs/superpowers/specs/2026-12-02-sets-and-deletions-design.md` (its non-goals and decision 13: the
  earlier design's three identifiability checks retired until this report);
- `docs/superpowers/specs/2026-12-07-averaged-set-posterior-design.md` (a set posterior is an average
  of trainings);
- `docs/superpowers/specs/2026-12-08-window-on-sets-design.md`;
- `docs/superpowers/specs/2026-12-11-deletions-design.md` (decision 9, the empty start after this
  phase, and its non-goals).

**Why it matters, in the model's own terms.** `docs/guide/science.md`, "Identifiability limits": in the
typed 3D model, n, temp and tau_c appear in no drift term. The displacement sees them only through
the noise of the model's other two equations. A second channel is the one route the model offers to
them. The
report is how to tell, before a bench session, whether a given channel and design would reach them.

**Non-goals:** the empty start; user-written statistics; my full-size run; any long run.

## What this session is for

1. **The design.** Use `superpowers:brainstorming` with me on what the specs leave open and the leads
   below. Spike only where a question needs a measurement. Then write a short spec and its plan, each
   for my approval. Propose how to cut the phase into stages, each with its own plan, reviews and
   gate, and which this session builds. One possible cut:
   - channels through the set path, judged by development trainings;
   - the report's engine and its subcommand;
   - the window's page and the guide.
2. **The build**, once I approve a stage's plan, in this same session, the leaner way:
   - one Opus builder per task, and two readers per task;
   - the three-reader review at the end of each stage;
   - one fix wave and its re-read;
   - the fast gate on the stage's final head.
3. **The records.** STATE, the memory and my report. The empty start's prompt only if I ask for it.

If the weekly bar or the context nears its end, stop at a clean state (an approved plan, or a stage
closed) and write the prompt for the chat that continues.

## What the design must settle

These are leads. Put each to me as a question with a short plain background and a recommendation.

**Which channels, and why.** What does my bench record besides the bundle's displacement? The typed
3D model's other variables (the motor `xa` and the channels' variable `c`) and its intermediates (the
open probability `p` among them; a transduction current goes as it) are the candidates
(`docs/guide/recordings.md`, "The typed 3D hair-bundle model"). Ask me before
choosing the second channel the tests and the development trainings use.

**Channels through the set path.** Today:

- the fused simulator (`core/Solvers/fused.py`) already records several channels, each with its own
  scale, offset and measurement noise;
- the experiment file (`core/experiments.py`) already reads several channels and the family's `keep`,
  each channel's chance of being kept;
- but the set simulation, the set trainer and the set inference each refuse an experiment of more than
  one channel (find each refusal: `set_simulation.py`, `set_training.py`, `set_inference.py`).

Settle:

- how channels enter the encoder: as more input channels of its convolutions, each with its own offset
  and log scale handed over beside it (part D);
- how a dropped channel is shown to the network (part E: dropped at random, at least one kept), and how
  inference on fewer channels than were trained is read and refused;
- the generic statistics per channel, and the cross-channel ones part D names and no phase has built
  (the coherence in bands, the cross-correlation at a few lags): each formula red first against its
  reference, a reader told to check each one. A new version of the generic set (now at version 2), or a
  set of its own?
- the readable predictive check, per channel;
- memory: the planner counts channels times frames;
- the observation record, the bench experiment and the Inference step's table of recordings, for a
  recording of several channels;
- the bar a two-channel development training must meet (for one: read at the one-channel design, no
  worse than a one-channel training within the seeds' spread, and the pass rule met at the stated
  designs). At least three seeds; each training an hour or less on the card.

**The trained report** (part F1). One amortised training over the family, with the designs and the
channels drawn under masks; any design inside the caps read from that posterior with no further
training. Settle:

- which designs it reports (a list I name, a grid over the family, or a comparison of named designs);
- how many simulated observations per design, from the prior or a region;
- each parameter's and each principal direction's expected narrowing against the prior, and the
  expected log ratio of posterior to prior (a lower bound on the design's expected information gain,
  holding in expectation, not per observation);
- calibration per design (`core/SBI/set_calibration.py`), and how a rarely drawn design is marked;
- "channel Y is needed for p": the threshold, and its confirming training on the design without Y
  (an hour or less here; anything longer is mine, from the window);
- the limits written into the report itself, as part F words them.

**The local map** (part F2). The Jacobian of the representation's outputs in the log parameters at
chosen points, whitened by the outputs' covariance over noise from replicate simulations: a local
Fisher matrix and its weak directions; a direction whose loadings stay the same from point to point is
a product of powers of parameters. The fused simulator is a compiled card kernel, so the derivatives
are likely finite differences under common random numbers (the keyed draws of
`core/SBI/training_rows.py`, `set_keys` and `pass_keys`); measure that the noise cancels before
building on it. Which points: prior draws, posterior draws, or mine?

**The rough report before training** (part F3). The same map over the readable statistics
(`core/SBI/set_predictive.py`, `readable`), with no network: rough, and it never gates a training.

**Where the report lives.**

- The command line: the spec says `identifiability` becomes the report's subcommands; the earlier
  design's `identifiability` is listed among the commands that are gone (`docs/guide/command-line.md`).
  Reuse the name or choose another?
- The window: a check on the Checks step, a page of its own, or both? The store keeps a `diagnostics`
  kind: is a report a record of it?

**Saving and resuming.** Channels in the encoder and the trainer edit code that
`set_fit_state.SET_FIT_CODE` names: every kept set training becomes unresumable. List the kept trainings
first (`python -m core artifacts list fit`, read-only) and ask me. Stage 2's `dev-store/` posteriors
need not load afterwards, but are never deleted or moved.

**The guide.** `science.md`'s "Identifiability limits" still names code stage 4 deleted
(`core.SBI.decorrelate.build_latent_fisher_rotation`, `identifiability rotation`) as if it were there;
the report rewrites that section. `recordings.md`'s "The experiment file", `command-line.md`,
`window.md`, `architecture.md` and `testing.md` follow what lands; the walkthrough gains the report's
rows.

**Stage 4's small leftovers**, to ride along where phase 5 touches the same code (STATE's "Known, left
small"; stage 4's ledger's deferred minors):

- names nothing reads (`FrameClock.chunk_len`, `prior_parts.build_forcing_prior` and its class, the
  drive module's step and exponential kinds, `simulate_recordings`, `RowSimulator`);
- identifiers and test names that still say "todays";
- `provenance.git_info` asks git without `--no-optional-locks`;
- the set trainer's halving, patience, wall-clock and best-state rules have no test (this phase edits
  the trainer: pin them first);
- one stage-4 suite run failed at 28 % with `PRISM_ARTIFACTS` and `PRISM_VRAM_CEILING_GIB` set and
  passed without; its cause was not found, and no session fixture clears them. Find the cause
  (`superpowers:systematic-debugging`) before deciding whether one should;
- the walkthrough's sections A to E keep dead instructions.

## Before any work

- **Read** `CLAUDE.md`; `docs/STATE.md`'s head (the entry of 15 December); the observation design's
  parts D, E, F and I and its sections 6 to 9; phase 4's four specs as above.
- **Read the guide's sections:** `architecture.md` on the set path; `recordings.md`'s "The experiment
  file" and "Drawing designs from a family"; `science.md`'s "Identifiability limits"; `testing.md`;
  `rules-and-traps.md`.
- **The workspaces** (untracked; never delete or move any of them):
  - stage 4's, `.superpowers/sdd/2026-12-11-sets-stage-4/`: its ledger `progress.md` (Rulings S4-1 to
    S4-68), `owner-report-stage-4.md`, and `gates/fast_gate.ps1`, the gate's script (one process, both
    environment settings cleared, logged);
  - stage 2's, `.superpowers/sdd/2026-12-03-sets-stage-2/`, whose `dev-store/` holds the development
    posteriors (`dev_long_avg456` among them);
  - phase 3's measurements and M2's (`.superpowers/sdd/2026-12-01-observation-design-phase-3/` and
    `.superpowers/sdd/2026-11-20-observation-design/measurements/`, the only copies).
- **Check** that:
  - the tree is clean;
  - no long run is live, the card is free and no PRISM window is open;
  - `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (3813 at stage 4's close).
- **How much to spend:**
  - Read the usage card when you start and before every agent dispatch, and tell me where the weekly
    bar stands (43 % on the morning of 15 December, resetting on 20 December at 04:00 UTC).
  - Keep going while it has room, and never hold a task on an estimate.
  - Stop only when it actually nears its end, at a clean state: nothing half-built, the record written,
    and a prompt for the chat that continues.
  - Extra usage is switched on: nothing may run the bar past 100 %, so stop starting agents near about
    95 %.
- Read the clock before you write a time.

## Skills and plug-ins

I want every relevant skill used. Load each before the work it covers, read it fresh, and tell me
which one you are loading. Where a skill and a rule of mine differ, my rule wins. If a skill would help
and is not installed, tell me.

- `superpowers:using-superpowers` at the start.
- `superpowers:brainstorming` for the design: my questions in plain language, batched, each with a
  short background and a recommendation; no code names in them.
- `superpowers:writing-plans` for each stage's plan.
- `superpowers:subagent-driven-development` to build it, the leaner way:
  - one Opus builder per task, and two readers per task (Sonnet and Opus; a text-only task one Sonnet
    reader);
  - the three-reader review once, at the end of a stage;
  - one fix wave and its re-read;
  - the workspace kept afterwards, as every phase's is.
- Alongside the build:
  - `superpowers:test-driven-development` for every check and every statistic, each test red first;
  - `superpowers:requesting-code-review` and `superpowers:receiving-code-review` for what the readers
    find;
  - `superpowers:systematic-debugging` for any check or comparison that fails: a mismatch is a
    finding, not noise;
  - `superpowers:verification-before-completion` before any "done", score, check result or time of
    record reaches me. Every figure must come from a command run in the session, named.
- Not used: `using-git-worktrees`, `finishing-a-development-branch` and `executing-plans` (local
  `main`, I push). No workflow unless I ask for one in my own words.

## Rules that bind

- **Protected code:** an edit inside the code `set_fit_state.SET_FIT_CODE` names, even a comment, makes
  every kept set training unresumable: list the kept trainings first, and ask me.
- **Trainings:**
  - Development trainings stay at an hour or less on the card each, from the command line, with the
    card to themselves.
  - At least three seeds wherever two representations, two designs or two channel sets are compared.
  - No long run.
  - Nothing written under `Artifacts/`: use a scratch store (`PRISM_ARTIFACTS` or
    `core.artifacts.use_store`).
- **Dependencies:** a new one only on my yes, added with `uv add` only while no suite and no window
  runs, and pinned in `pyproject.toml`, `uv.lock` and `requirements.txt`.
- **`CLAUDE.md`** changes only on my yes, with the exact lines shown, each change in its own commit.
- **A failed comparison, a missed bar or a failed check** comes to me before anything more changes.
- **Code rules:**
  - Every knob is an argument; no public stage mutates its configuration; every pre-spend refusal is
    a `Refusal` with a field key.
  - Nothing shippable cites this prompt, STATE, a spec or a plan (`tests/test_source_hygiene.py`).
    A new token shaped like a label gets its allowlist entry in the commit that introduces it.
- **Suites:** one pytest process at a time; no source edit while a suite runs; long suites run in the
  background, logged to a file.
- **Questions to me** in plain language, each with a short plain background and a recommendation.

## The gate

- **On each stage's final head:** the fast gate alone, one `pytest -m "not slow"` process, in the
  background, logged, through a script like stage 4's `gates/fast_gate.ps1` (28 min 25 s at 3813
  tests on `34d23b80`, 15 December, at night).
- After touching the fused simulator's modules or the set path, their card tests run alone are a quick
  check while building, not a gate (`docs/guide/testing.md` gives each command line).
- **Times of record:** a new one goes in `docs/guide/testing.md` and STATE's gate table together.

## When you stop

Commit on local `main`, one commit per logical step, with short messages. Update STATE and the memory.

Then give me, in plain words and briefly:

- what landed;
- the scores and checks, with the commands that produced them;
- the gate and its time;
- what you decided without me, each with its cost if wrong;
- what is left for me.
