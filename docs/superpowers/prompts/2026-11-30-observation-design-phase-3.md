# Prompt for a Claude Code session: the observation design's phase 3 (the hybrid representation on one spontaneous recording), designed and then built

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 30 November 2026 by the chat that built phase 2, at HEAD
`8f6b45ec`, and committed with STATE's entry right after it (not pushed: the owner pushes). It starts
from the observation design's approved spec, the fused simulator's approved spec (which amends it),
phase 2's entry in STATE's head and phase 2's workspace. Treat every path, line number and count below
as a lead to re-find, not as a fact.

These parts are the owner's own words or decisions:

- The observation design approved, its phases in order; after the representation spike (M2), the
  hybrid: the learned encoder, made stronger, plus generic statistics computed the same way for any
  model. At its approval: "make sure that any computations for these statistics are fast, efficient,
  and correctly implemented".
- On 27 November, the fused simulator's design: a training of the new design reads fresh rows on every
  pass, with a small fixed set for checking and calibration.
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- On spending, 16 October: "Try to also finish things up at a clean state when usage limits are near
  their max, I won't buy anymore credits"; 12 November: "please stop insisting to wait for the reset
  when we have like 18% left, it wastes my time because you could have been doing this overnight".
- The leaner way (11 November): one Opus builder per task, two readers (Sonnet and Opus), bigger tasks,
  and the three-reader review once, at the end of a stage. On 30 November, asked how phase 2's build
  could go faster, the owner chose all four of: a text-only task beside a measuring task when they touch
  different files; a task that writes no repository file read by the final review alone; a text-only
  task read by one Sonnet reader; the gate of record run while the fix wave's re-read reads, and run
  again if the re-read finds something. They are precedent for this phase, to be put again where they
  fit.
- On 30 November, asked whether phase 3's session should build as well as design: "Design, then build"
  (one session designs with the owner, then builds from the approved plan; it stops at the approved plan
  and writes the build's prompt only if usage or context runs short).
- On 23 November, of the design session (it holds here too): "Make sure we don't spend too long on
  implementing this ... I want this all done pretty soon".

---

PRISM: phase 3 of the observation design. A learned representation of one spontaneous recording, the
hybrid of the observation design's part D (a two-branch encoder joined with a block of generic
statistics), trained on the typed 3D model on rows the fused simulator makes fresh on every pass, and
judged against the 41 features as the representation spike M2 judged them.

**What I want.** Phase 3 designed with me, then built, all of it, from the observation design's spec,
`docs/superpowers/specs/2026-11-23-observations-as-data-design.md` (its part D and section 6's phase 3),
as the fused simulator's spec, `docs/superpowers/specs/2026-11-27-fused-simulator-design.md`, amends it
in its 6F: fresh rows every pass, the statistics computed with each pass's rows, no kept set of traces.
The bar, as the spec states it: at M2's size, a held-out score at least the 41 features' (within the
seeds' spread), with the learned-only score reported beside it, on M2's own prior draws and held-out
parameters simulated by the typed model, against M2's recorded numbers, so that the 41 features are not
trained again. Two checks are new: the representation's distribution unchanged when the fine step is
halved (a two-sample test, or a classifier at chance), and part D's in-distribution check. Nothing a
user can run today computes anything different: no front end trains the new design before phase 4.

**What this session is for.**
1. The design: `superpowers:brainstorming` with me on what the two specs leave to "the session's calls"
   and on the questions below; a spike only where a question needs a measurement; then a short spec for
   phase 3 (the two specs stay the authority; it settles their open calls) and its plan, each for my
   approval.
2. The build, once I approve the plan, in this same session: one Opus builder per task, two readers per
   task, the three-reader review once at the end, one fix wave and its re-read, the gates on the final
   head.
3. STATE, the memory and my report; then phase 4's prompt (sets, and the deletions).
If the weekly bar or the context nears its end between the approved plan and the build, stop at the
approved plan, at a clean state, and write the build's prompt instead.

**What the design must settle** (leads from phase 2's record, each a question for me with a
recommendation):
- *Fresh rows against "M2's size".* The bar was written for a kept set: 87,914 training rows, each
  simulated once. A training on fresh rows sees new simulations every pass, which the 41 features never
  had. Say how the comparison stays like for like (for instance, M2's own training draws with one
  simulation each, fixed by a seed and made again each pass, for the bar, and fresh rows reported beside
  it) and what "at M2's size" means for a fresh-row training.
- *The trainer's call.* Phase 2 left it to this phase (its ledger's Ruling 20: `simulate_recordings`,
  as built, is not that call). Open in it: final states (the fused spec's 6F lists them; the call returns
  none); `row0` (a seeded set split over calls repeats its normals, so today a seeded set is one call);
  how the trainer reads the frame-major output within the memory limit (the call holds about twice the
  kernel's output, about 6,970 against 3,405 MiB at full size, and is now counted whole before anything
  is spent, refused as an out-of-memory error naming the rows that fit); `fallback=False` for a training (a
  training is refused up front, the fused design's decision 9); a fresh `noise_seed` each pass (its
  default, 0, repeats the measurement noise); the source scan of `.simulate(` calls in
  `tests/test_user_sbi.py` (a call with one argument and no plan, outside the prior's screens, fails
  it); and an out-of-memory error met in the card's two-row test-launch, still taken as a failure of the
  card's kernel (Ruling 23).
- *Left by phase 2's last read* (Ruling 24; fix them in the task that touches the call): the module's
  and the function's docstrings of `simulate_recordings` say every launch failure but a ValueError
  becomes `SimulationError`, where `_launched` passes an out-of-memory error through as it is (as the
  guide says); the double-precision scan's error in `core/Solvers/fused.py` reads "at 1 lines" for one
  line; and on a card whose free-memory reading fails the budget falls back to 1 GiB, and since the call
  is now counted before the card's kernel is built, a call above it raises an out-of-memory error
  instead of falling back to the processor's copy (halving still reaches the fallback).
- *What a pass costs.* Through `simulate_recordings` a launch costs up to 2.79 times the kernel alone
  (phase 2's full-size check, its workspace's `measurements/results.md`), so a fresh pass of a million
  rows of 16 recordings would simulate in about 40 to 75 s, an eighth to a quarter of the network's
  327 s pass, not the tenth the fused design estimated.
- *The named training code.* Whether the hybrid's training reuses anything in `fit_state.FIT_CODE`
  (`core.SBI.train`, `embedded_network`, `chi_encoder` and the rest it names). Prefer new modules: an
  edit inside it, even a comment, makes every kept training unresumable. If one is needed, say so
  first, list the kept trainings (`python -m core artifacts list fit`, read-only), and ask.
- *`CLAUDE.md`'s fit-saving lines.* A fit saved "when its rows are in a kept simulation set" and a resume
  that "reads the simulation set back first" become false for the new design's trainings (the fused
  spec's 6F): proposed with the exact lines, on my yes, in the task that makes them false.
- *The generic statistics* (part D's starting list, about 40 to 50 numbers a recording; one channel and
  no drive in this phase): each checked against an independent float64 reference on signals whose
  answer is known, red first, and a reader told to check each formula against its reference; their
  budget, no more per recording than the encoder's forward pass at the same length, measured at 1,000,
  10,000 and 60,000 frames and recorded with the phase's gates.

**Before any work.**
- Read `CLAUDE.md`, `docs/STATE.md`'s head (the entry of 30 November), the observation design's
  sections 3 (M1 and M2), 5D and 6 and the fused design's sections 6D to 6H, and phase 2's guide
  sections: `docs/guide/architecture.md`'s "The fused simulator", `science.md`'s "The fused simulator
  against today's", `testing.md`'s "The kernel's card tests" and the fused simulator's traps in
  `rules-and-traps.md`.
- M2's material is in the observation design's untracked workspace,
  `.superpowers/sdd/2026-11-20-observation-design/measurements/` (4 GB, the only copy; never delete or
  move it): `m2_data.py`, `m2_train.py` and `m2_report.py`; the data, `m2_data.pt` (102,400 rows of the
  3D model, one spontaneous recording of 10 s: traces, the 41-feature rows, the parameters and the
  batches); `m2_results.json`, `m2_results_logp.pt` (the held-out log densities, row by row) and
  `m2_report.txt`. The observation design's section 3 has its table and the settings that differ from
  production.
- The typed 3D model is `Resources/Models/hairbundlegatingspring3d/` (its model file, bounds, cells and
  experiments).
- Phase 2's workspace, `.superpowers/sdd/2026-11-27-observation-design-phase-2/`: its ledger
  `progress.md` (Rulings 1 to 24), `final-review-carried.md`, the three phase reviews, the fix wave's
  list, report and re-read, and `measurements/` (the full-size law and speed checks, with their
  scripts).
- Check that the tree is clean, no long run is live, the card is free, no PRISM window is open, and
  `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (4616 at phase 2's close).
- How much to spend: read the usage card when you start and before every agent dispatch, and tell me where
  the weekly bar stands (23 % on the evening of 30 November, resetting on 6 December at 04:00 UTC);
  keep going while it has room, never hold a task on an estimate, and stop only when it actually nears its
  end, at a clean state (nothing half-built, the record written, and a prompt for the chat that
  continues). Extra usage is switched on: nothing may run the bar past 100 %, so stop starting agents
  near about 95 %.
- Read the clock before you write a time.

**Skills and plug-ins.** I want every relevant skill used. Load each before the work it covers, read it
fresh, and tell me which one you are loading. Where a skill and a rule of mine differ, my rule wins. If a
skill would help and is not installed, tell me.
- `superpowers:using-superpowers` at the start.
- `superpowers:brainstorming` for the design (my questions in plain language, batched, each with a short
  background and a recommendation), and `superpowers:writing-plans` for the plan.
- `superpowers:subagent-driven-development` to build it, the leaner way (one Opus builder per task, two
  readers per task, Sonnet and Opus; the three-reader review once, at the end; one fix wave and its
  re-read; the workspace kept afterwards, as every phase's is), with
  `superpowers:test-driven-development` for every check (each test red first),
  `superpowers:requesting-code-review` and `superpowers:receiving-code-review` for what the readers
  find, `superpowers:systematic-debugging` for any check or comparison that fails (a mismatch is a
  finding, not noise), and `superpowers:verification-before-completion` before any "done", score, check
  result or time of record reaches me (every figure from a command run in the session, named).
- Not used: `using-git-worktrees`, `finishing-a-development-branch` and `executing-plans` (local `main`,
  I push). No workflow unless I ask for one in my own words.

**Rules that bind.**
- Nothing a user can run today computes anything different: `core/Solvers/sdeint.py` and
  `core/Simulator/` are not edited, and nothing in `fit_state.FIT_CODE` or `FIT_CONSTANTS` changes
  without my yes, asked as above, so every kept training stays resumable.
- Development trainings stay at an hour or less on the card each, from the command line, with the card
  to themselves; at least three seeds wherever two representations are compared; no long run; nothing
  written under `Artifacts/` (a scratch store: `PRISM_ARTIFACTS` or `core.artifacts.use_store`).
- A new dependency only on my yes, added with `uv add` only while no suite and no window runs, pinned
  in `pyproject.toml`, `uv.lock` and `requirements.txt`.
- `CLAUDE.md` changes only on my yes, with the exact lines shown, each in its own commit.
- A failed comparison, or a missed bar, comes to me before anything changes.
- Every knob an argument; no public stage mutates its configuration; every pre-spend refusal a `Refusal`
  with a field key. Nothing shippable cites this prompt, STATE, a spec or a plan
  (`tests/test_source_hygiene.py`); a new token shaped like a label gets its allowlist entry in the
  commit that introduces it.
- One pytest process at a time; no source edit while a suite runs; long suites in the background, logged
  to a file.
- Questions to me in plain language, each with a short plain background and a recommendation.

**The gates.** The quiet fast gate in one process, in the background, logged (1 h 25 min 43 s at 4599
tests at phase 2's close); the card smoke gate with run 5's drill exactly as `docs/guide/testing.md`
gives them, `$LASTEXITCODE` after each; the kernel's card tests alone after touching the fused
simulator's modules (`docs/guide/testing.md`, "The kernel's card tests", gives the command); the
diagnostic card if code under `core/diagnostics` that moves tensors changes; the slow set only if
`git diff --stat <the HEAD this session starts on>..HEAD -- core/` touches what its tests run. New
times of record go in `docs/guide/testing.md` and STATE's gate table together.

**When you stop.** Commit on local `main`, one commit per logical step, short messages. Update STATE and
the memory. Give me, in plain words, what landed, the scores and checks with the commands that produced
them, the gates and their times, what you decided without me, and what is left for me; then phase 4's
prompt, or the build's if you stopped at the approved plan.
