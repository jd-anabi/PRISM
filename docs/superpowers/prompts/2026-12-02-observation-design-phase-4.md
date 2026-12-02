# Prompt for a Claude Code session: the observation design's phase 4 (sets, and the deletions), designed and then built in stages

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 2 December 2026 by the chat that built phase 3, at HEAD
`2d08da82`, and committed with STATE's entry right after it (not pushed: the owner pushes). It starts
from the observation design's approved spec, the fused simulator's approved spec (which amends it),
phase 3's approved spec (which amends both), phase 3's entry in STATE's head and phase 3's workspace.
Treat every path, line number and count below as a lead to re-find, not as a fact.

These parts are the owner's own words or decisions:

- The observation design approved, its phases in order. At its approval: "make sure that any
  computations for these statistics are fast, efficient, and correctly implemented".
- On 27 November, the fused simulator's design:
  - a training of the new design reads fresh rows on every pass, with a small fixed set for checking
    and calibration;
  - today's simulator is removed with phase 4's deletions, and the checks then run against a small
    test reference.
- On 1 December, phase 3's decisions (its spec's section 2):
  - what the posterior reads is a choice of named, versioned statistic sets (the learned part, the
    generic statistics, today's features in groups A to F, later a user's own), with the hybrid as
    the default;
  - phase 4 carries today's features into the new design instead of deleting them; group G is decided
    with the drives;
  - user-written statistics come later, as a piece of their own after the observation design's
    phases;
  - all 47 generic statistics are kept, their speed accepted as measured.
- On 2 December, asked what should happen to phase 3's in-distribution check, which flagged neither
  white noise nor a pure tone: "Settle it in phase 4". Nothing changed in phase 3; this phase chooses
  the warning's rule, with phase 3's measured evidence.
- On 2 December, `CLAUDE.md`'s count of the card tests by file, changed on the owner's yes
  (`93e6c82e`).
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- On spending:
  - 16 October: "Try to also finish things up at a clean state when usage limits are near their max,
    I won't buy anymore credits";
  - 12 November: "please stop insisting to wait for the reset when we have like 18% left, it wastes my
    time because you could have been doing this overnight".
- The leaner way (11 November): one Opus builder per task, two readers (Sonnet and Opus), bigger
  tasks, and the three-reader review once, at the end of a stage. On 30 November the owner added four
  speed-ups, precedent for this phase where they fit:
  - a text-only task runs beside a measuring task when they touch different files;
  - a task that writes no repository file is read by the final review alone;
  - a text-only task is read by one Sonnet reader;
  - the gate of record runs while the fix wave's re-read reads, and runs again if the re-read finds
    something.
- On 30 November, of phase 3: "Design, then build" in one session. On 1 December, at phase 3's
  start: "Let's try to get this done quickly". On 23 November: "Make sure we don't spend too long on
  implementing this ... I want this all done pretty soon".
- Since 5 October: long runs (a full-size training, a narrowing round) are started from the window,
  by the owner (`CLAUDE.md`). The first full-size training of the new design is the owner's, from the
  window, after this phase.

---

PRISM: phase 4 of the observation design, sets and the deletions. The observation becomes what PRISM
infers from: a set of recordings of one cell, spontaneous and driven, read by the hybrid
representation phase 3 built and judged, and trained on fresh rows of the fused simulator. Once a
development-size training of the new design passes the pass rule, chi, the forced mode, the built-in
models and today's simulator go. Today's features stay, as a statistic set.

## What I want

Phase 4 designed with me, then built, from the observation design's spec,
`docs/superpowers/specs/2026-11-23-observations-as-data-design.md` (its part D and section 6's
phase 4). Two later specs amend it:

- the fused simulator's spec, `docs/superpowers/specs/2026-11-27-fused-simulator-design.md`: fresh
  rows every pass, and today's simulator removed with the deletions;
- phase 3's spec, `docs/superpowers/specs/2026-12-01-hybrid-representation-design.md`, its sections
  2 and 4F: the statistic sets as a choice reaching the window and the command line; the names and
  versions of the sets a posterior read, in its records; today's features carried, not deleted.

The phase, as the observation design states it:

- the set encoder;
- the design family and the bench checks;
- the new observation record, manifests and identity;
- the rounds without the rotation;
- the readable predictive check;
- the pass rule: calibration at each stated design (spontaneous only, a typical bench design, and the
  largest) and the readable predictive check;
- the deletions, once a development-size training of the new design passes: chi, the forced mode,
  group G as decided with the drives, the built-ins, and today's simulator;
- the card gates and the slow set rewritten;
- the window's steps 1 and 5, and the readings.

## What this session is for

1. **The design.** Use `superpowers:brainstorming` with me on what the specs leave open and the
   questions below. Spike only where a question needs a measurement. Then write a short spec for
   phase 4 and its plan, each for my approval.

   Phase 4 is the largest phase. Propose how to cut it into stages, each with its own plan, reviews
   and gates, and which of them this session builds. One possible cut: the trainer and the records
   of the new design; the predictive check and the pass rule; the deletions and the gates
   rewritten; the window.
2. **The build**, once I approve a stage's plan, in this same session:
   - one Opus builder per task, and two readers per task;
   - the three-reader review at the end of each stage;
   - one fix wave and its re-read;
   - the gates on the stage's final head.
3. **The records.** STATE, the memory and my report; then the next stage's prompt, or the next
   phase's.

If the weekly bar or the context nears its end, stop at a clean state (an approved plan, or a stage
closed) and write the prompt for the chat that continues.

## What the design must settle

These are leads from phase 3's record. Put each to me as a question with a recommendation.

**The set encoder.** Phase 3's representation reads one spontaneous recording: two learned branches
and the generic statistics, joined at width 32. Part D's observation is a set: n spontaneous
recordings and m_i at each condition.

- How do the per-recording representations pool?
- How do the drive's channel, the log length and the frame interval come in as inputs? Phase 3 left
  all three to this phase.

**The trainer at the new design's size.** Phase 3's trainer (`core/SBI/hybrid_training.py`,
`core/SBI/training_rows.py`) trains on a fixed set, or on fresh rows each pass. It keeps nothing and
resumes nothing.

- **The cost of the statistics.** A fresh pass of 87,914 rows of 10,000 frames took 17.3 s, and 13.5 s
  of it was the generic set. At the pass's sub-batch of 256 that set costs about 150 µs a recording,
  against 36 at a batch of 1,024.
- **Memory.** A batch of 2,048 recordings of 60,000 frames does not fit the card.
- **Convergence.** The fresh-rows hybrid scored −8.33 nats against the fixed set's −9.77. Its 55-minute
  cap stopped it after 138 passes while it was still improving. Settle a development training's budget,
  and how to tell that it has converged.
- **Saving and resuming a training of the new design.** Two of `CLAUDE.md`'s lines become false: a fit
  "saved when its rows are in a kept simulation set", and a resume that "reads the simulation set back
  first". Propose the exact lines, on my yes, in the task that makes them false.

**The in-distribution check.** Phase 3's measurement, its workspace's
`measurements/idcheck_explore/report.md`:

- today's rule flags no white noise and no pure tone;
- white noise at 1 ms frames lies inside the training range in every one of the 49 inputs, and its
  joint distance is below the held-out median, so no check on these inputs can flag it;
- the pure tone lies just past the training maximum in one band's share. "Beyond the full training
  range by any amount" flags every tone, with 0.078 % of held-out rows flagged, but catches ten
  times x_scale in 12 rows where today's rule catches 242, by the offset;
- parameters beyond the box (twice t_scale, k or f_max) make recordings like the box's, and every
  candidate flags under 1 % of them.

My answer on 2 December was to settle it in this phase. So:

- choose the warning's rule with this evidence (today's rule and "anything past the full training
  range" together are the first candidate);
- say plainly what such a check can catch and what it cannot. A recording the box can nearly make is
  not an unlike one; the readable predictive check is the guard there;
- measure the chosen rule on phase 3's saved sets, a noisy tone among them, before it is built.

**The step check.** It passed on all nine fixed-set networks: a classifier at chance. But the paired
log density at half the step was lower in all nine: −0.014 to −0.098 nats a recording, mean −0.058,
none beyond 2.3 of its errors.

- Should phase 4's check be sharper (per-row densities returned, the classifier stopping early)?

**Coverage.** lam was the least covered at 0.9 in every hybrid: 0.870 to 0.879, about two to three
binomial errors under. The mean coverage was at nominal.

**The pass rule and the deletions.**

- The development training that gates the deletions: an hour or less on the card, from the command
  line.
- Calibration at the three stated designs, and the readable predictive check.
- The deletions edit the named training code (`fit_state.FIT_CODE`), so every kept training becomes
  unresumable. First list them (`python -m core artifacts list fit`, read-only), and ask me.

**The records.** The new observation record, manifests and identity. A posterior's records name the
statistic sets and the versions it read; phase 3's generic set is at version 2.

**Phase 3's parked items** (its ledger's "Phase 4 notes" and Rulings 24 and 26):

- **Module structure:**
  - `Reduced` to a leaf module; a standing test forbids `core/` importing `training_rows`;
  - private helpers used across modules;
  - `_card_kernel` duplicating `_ready`;
  - `statistic_sets.py` split, with the registry apart from the generic set, ready for user-written
    statistics.
- **Sizes and refusals:**
  - a batch sized by recording length;
  - recordings of 512 frames or fewer (the short-time FFT), and of fewer than 4 frames, refused under
    the experiment.
- **Seeds and the step:**
  - the keys salted: `set_keys(s)` equals the first `pass_keys` of a generator seeded at `s`;
  - the per-row step divided once.
- **The trainer's details:**
  - the strides' Python loop;
  - the learned cap's batch tag;
  - the scaling held as a property over its buffers;
  - `lr_halvings`' count.
- **The checks:**
  - the excursion's columns each against its own tail;
  - the step check's per-row densities, and its early stop.
- **The peak statistics:**
  - a low peak at 1,000 frames hardly reads clear;
  - the peak width's time and memory grow with a batch's highest peak bin;
  - `peak_width` of a recording with no clear peak varies widely, and `peak_clear` does not mark it.
- **The tests:**
  - `simulate`'s ValueErrors untested;
  - the 60,000-frame card test's size.

**The window and the command line.**

- The choice of statistic sets (phase 3's decision 5) reaching both.
- The window's steps 1 and 5, and the readings.
- The command line's flags, as the observation design's section 5 lists them.

## Before any work

- **Read** `CLAUDE.md`; `docs/STATE.md`'s head (the entry of 2 December); the observation design's part
  D and sections 5 and 6; the fused design's 6F; and phase 3's spec, whole.
- **Read phase 3's guide sections:**
  - `docs/guide/architecture.md`'s "The hybrid representation";
  - `science.md`'s "The comparison with the hand-made features" and the statistic sets' references;
  - `testing.md`'s "The representation's card tests";
  - `rules-and-traps.md`'s traps for the new modules.
- **Phase 3's workspace,** `.superpowers/sdd/2026-12-01-observation-design-phase-3/` (untracked; never
  delete or move it). It holds:
  - its ledger, `progress.md` (Rulings 1 to 28 and the phase-4 notes);
  - the final review's findings, the fix wave's report and its re-read;
  - `task-4-report.md` (the comparison);
  - `measurements/`: the scripts, the caches (5.4 GB), the logs, `report.txt`, `results.json` and
    `idcheck_explore/`.
- **M2's material** is in the observation design's workspace,
  `.superpowers/sdd/2026-11-20-observation-design/measurements/`. It is 4 GB and the only copy; never
  delete or move it.
- **Check** that:
  - the tree is clean;
  - no long run is live;
  - the card is free;
  - no PRISM window is open;
  - `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (4712 at phase 3's close).
- **How much to spend:**
  - Read the usage card when you start and before every agent dispatch, and tell me where the weekly
    bar stands (38 % on the morning of 2 December, resetting on 6 December at 04:00 UTC).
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
  short background and a recommendation.
- `superpowers:writing-plans` for each stage's plan.
- `superpowers:subagent-driven-development` to build it, the leaner way:
  - one Opus builder per task, and two readers per task (Sonnet and Opus);
  - the three-reader review once, at the end of a stage;
  - one fix wave and its re-read;
  - the workspace kept afterwards, as every phase's is.
- Alongside the build:
  - `superpowers:test-driven-development` for every check, each test red first;
  - `superpowers:requesting-code-review` and `superpowers:receiving-code-review` for what the readers
    find;
  - `superpowers:systematic-debugging` for any check or comparison that fails: a mismatch is a
    finding, not noise;
  - `superpowers:verification-before-completion` before any "done", score, check result or time of
    record reaches me. Every figure must come from a command run in the session, named.
- Not used: `using-git-worktrees`, `finishing-a-development-branch` and `executing-plans` (local
  `main`, I push). No workflow unless I ask for one in my own words.

## Rules that bind

- **Code that stays as it is:**
  - Until the deletions, nothing a user can run today computes anything different.
  - `core/Solvers/sdeint.py` and `core/Simulator/` are not edited before the deletions.
  - Nothing in `fit_state.FIT_CODE` or `FIT_CONSTANTS` changes without my yes. Ask as above, after
    listing the kept trainings.
- **Trainings:**
  - Development trainings stay at an hour or less on the card each, from the command line, with the
    card to themselves.
  - At least three seeds wherever two representations or two designs are compared.
  - No long run.
  - Nothing written under `Artifacts/`: use a scratch store (`PRISM_ARTIFACTS` or
    `core.artifacts.use_store`).
- **Dependencies:** a new one only on my yes, added with `uv add` only while no suite and no window
  runs, and pinned in `pyproject.toml`, `uv.lock` and `requirements.txt`.
- **`CLAUDE.md`** changes only on my yes, with the exact lines shown, each change in its own commit.
- **The deletions** come only after a development training passes the pass rule. A failed
  comparison, a missed bar or a failed check comes to me before anything changes.
- **Code rules:**
  - Every knob is an argument; no public stage mutates its configuration; every pre-spend refusal is
    a `Refusal` with a field key.
  - Nothing shippable cites this prompt, STATE, a spec or a plan (`tests/test_source_hygiene.py`).
    A new token shaped like a label gets its allowlist entry in the commit that introduces it.
- **Suites:** one pytest process at a time; no source edit while a suite runs; long suites run in the
  background, logged to a file.
- **Questions to me** in plain language, each with a short plain background and a recommendation.

## The gates

- **On each stage's final head:**
  - the quiet fast gate, in one process, in the background, logged (1 h 5 min 46 s at 4695 tests at phase 3's close, at night;
    1 h 25 min 43 s at 4599 at phase 2's, in the evening);
  - the card smoke gate with run 5's drill, exactly as `docs/guide/testing.md` gives them, with
    `$LASTEXITCODE` read after each;
  - the kernel's card tests alone after touching the fused simulator's modules;
  - the representation's card tests alone after touching its modules;
  - the diagnostic card, if code under `core/diagnostics` that moves tensors changes;
  - the slow set only if `git diff --stat <the HEAD this session starts on>..HEAD -- core/` touches what
    its tests run.
- **Rewriting the gates.** Phase 4 rewrites the card gates and the slow set:
  - the new gates are proposed in the stage's plan;
  - `CLAUDE.md`'s lines change on my yes;
  - `docs/guide/testing.md` and STATE's gate table change together.
- **Times of record:** new ones go in `docs/guide/testing.md` and STATE's gate table together.

## When you stop

Commit on local `main`, one commit per logical step, with short messages. Update STATE and the memory.

Then give me, in plain words:

- what landed;
- the scores and checks, with the commands that produced them;
- the gates and their times;
- what you decided without me;
- what is left for me.

Then write the prompt for the chat that continues.
