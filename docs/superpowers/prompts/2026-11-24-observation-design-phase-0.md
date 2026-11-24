# Prompt for a Claude Code session: the observation design's phase 0 (grammar version 4 and the typed 3D model)

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 24 November 2026 by the uv switch's session, at HEAD `5d5550d4`,
from the approved design `docs/superpowers/specs/2026-11-23-observations-as-data-design.md` and from what
that session read in the tree. A Sonnet reader checked it against the tree and the design the same day,
and its findings (chiefly where the derived force scale's temperature lives in a typed model) are folded
in. Treat every path, line number and count below as a lead to re-find, not as a fact.

These parts are the owner's own words or decisions:

- On 23 November: the design approved ("Yes, it's approved"); after it the uv switch, then the design's
  phases in order ("uv, then phase 0"); the last stage's Your own models, Help and the engine's sentences
  held until the design lands, its other small tasks riding along with the phase that touches the same
  screen.
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- On spending, 16 October: "Try to also finish things up at a clean state when usage limits are near
  their max, I won't buy anymore credits"; 12 November: "please stop insisting to wait for the reset
  when we have like 18% left, it wastes my time because you could have been doing this overnight".
- The leaner way (11 November): one Opus builder per task, two readers (Sonnet and Opus), bigger tasks,
  and the three-reader review once, at the end of a stage.
- On 23 November, of the design session (it holds here too): "Make sure we don't spend too long on
  implementing this ... I want this all done pretty soon".

---

PRISM: phase 0 of the observation design. Models of one's own gain the grammar's four additions
(version 4), and the 3D hair-bundle model becomes a typed model, `HairBundleGatingSpring3D`, checked
against the built-in it will replace.

**What I want.** Phase 0 as the design states it (its section 6, item 0, and part G): "Intermediates,
entry points, derived scales and the migration; typed models with drives through today's simulation path
(not yet inference); the typed 3D model and its pointwise, law and prior checks." Nothing a user can
run today computes anything different: the built-in models, chi and forced mode stay until phase 4, and
a version-3 model file reads as it does now.

**What this session is for.** The plan for phase 0, approved by me; then its build through the
repository's process, ending with phase 0's gates. Phase 1 (the experiment file in today's simulation
path) is the next session's.

**Before any work.**
- Read `CLAUDE.md`, `docs/STATE.md`'s head, and the design whole: section 6 for the phases, part G for
  phase 0, part H for the named training code, section 7 for the constraints, and section 9 for the
  calls its session made without me (several are phase 0's: the version-3 migration, the builder opening
  version-4 files read-only, the derived expression kept in the model file).
- The repository may have been moved out of `PycharmProjects` since the uv switch. If it was: check that
  this chat loaded its memory (the memory index names the uv switch); if not, copy
  `%USERPROFILE%\.claude\projects\C--Users-J-PycharmProjects-PRISM\memory` into this folder's memory
  folder, read it, and say so. Check that `.\run.bat --where` names this folder's `.venv`, and that
  `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (4337 at the uv switch).
- Check that the tree is clean, no long run is live, the card is free and no PRISM window is open.
- How much to spend: as this prompt and STATE record it. Read the usage card when you start and before
  every dispatch, tell me where the weekly bar stands, keep going while it has room, never hold a task
  on an estimate, and stop only when it actually nears its end, at a clean state (nothing half-built,
  the record written, and a prompt for the chat that continues). Extra usage is switched on: nothing may
  run the bar past 100 %, so stop starting agents near about 95 %.
- Read the clock before you write a time.

**Skills and plug-ins.** I want every relevant skill used. Load each before the work it covers, read it
fresh, and tell me which one you are loading. Where a skill and a rule of mine differ, my rule wins. If a
skill would help and is not installed, tell me.
- `superpowers:using-superpowers` at the start.
- `superpowers:writing-plans` for the plan, committed under `docs/superpowers/plans/`, approved by me
  before the build. The design is approved, so no brainstorming: a question it does not answer comes to
  me with a recommendation.
- `superpowers:subagent-driven-development` to build it, the leaner way (one Opus builder per task, two
  readers, Sonnet and Opus; the three-reader review once, at the phase's end), with
  `superpowers:test-driven-development` for every rule of the grammar, the migration and the builder's
  read-only opening (each test red first), `superpowers:requesting-code-review` and
  `superpowers:receiving-code-review` for what the readers find, `superpowers:systematic-debugging` for
  any check the typed model fails against the built-in (a mismatch is a finding, not noise), and
  `superpowers:verification-before-completion` before any "done", check result or time of record
  reaches me (every figure from a command run in the session, named).
- Not used: `using-git-worktrees`, `finishing-a-development-branch` (local `main`, I push),
  `executing-plans`. No workflow unless I ask for one in my own words.

**Where things stand (read on 24 November at `5d5550d4`; re-find each).**
- The model file: `core/Helpers/model_store.py` (`SCHEMA_VERSION = 3`, about line 61; its reader
  migrates older versions in memory, about 219-231, and refuses an unknown version, about 250). On disk
  only `Resources/Models/SHM.json` and `SHM2.json`, neither with a drive.
- Models of one's own today: `core/Models/user_model.py`, `core/SBI/Priors/user_prior.py` and
  `core/Simulator/user_simulator.py`, registered through `core/registry.py`. A variable may declare
  `forcing`; such a model is in every model list, but `registry.is_sbi_user_model` (about line 66)
  refuses it for inference. Its callers: `core/SBI/prior_screen.py`, the inference step's
  `core/gui/panels/inference/config_tab.py`, `core/gui/remembered.py` and `core/tool/config_args.py`.
- The builder, `core/gui/screens/model_builder_screen.py`, writes `schema_version` (about line 380), and
  its save rewrites the model, bounds, cell and units files. Until the held Your own models part lands,
  it opens a version-4 file that uses an intermediate, an entry point or a derived scale read-only,
  saying why, so that a save cannot drop them (the design's call).
- The built-in 3D model: `core/Models/nadrowski_model.py`, `core/SBI/Priors/nadrowski_prior.py`,
  `core/Simulator/nadrowski_simulator.py`; its inputs `Resources/Bounds/nadrowski/` (`master.txt`,
  `master_spont.txt`, `master_tier1.txt`), `Resources/Cells/nadrowski/` and
  `Resources/Units/nadrowski/units.txt`. The tier-1 box derives `f_scale` from `n`, `beta`, `k_B`, `T`
  and `x_scale` (`core/SBI/derived.py`); in version 4 that expression becomes data in the model file,
  and the bounds file still chooses which box runs. The typed model's equations, re-derived from the
  built-in, are in the design session's untracked workspace:
  `.superpowers/sdd/2026-11-20-observation-design/facts-verified.md`.
- The corrected step is the code audit's (stochastic Heun with the settling; `RECORD_CLOCK`
  "frame-exact/2" in `core/SBI/clock.py`); `docs/guide/architecture.md` names the solvers and each
  model's declaration (about 125-146) and gives the rule (about 978-990: a model admits it unless some
  variable's noise depends on that variable itself). The typed 3D model must take it.
- The name `HairBundleGatingSpring3D` is 24 characters, the store's limit, stored upper-case like every
  model, and free of the reserved "nadrowski"; re-find where the store sets the limit and the reserved
  names.
- The named training code: `core/SBI/fit_state.py`, `FIT_CODE` (about line 89) and `FIT_CONSTANTS`
  (about 110). No kept training exists on disk, so an edit loses nothing, but the design says a phase
  that edits it, or a model file's format, says so first: phase 0 changes the model file's format.
- The last stage's small tasks that are not held are in STATE ("Carried to the last stage", and the
  code audit's twenty it names). Say whether any touches what phase 0 touches.

**The work** (the design's part G; the plan's tasks are its own).
1. Grammar version 4:
   - named intermediate expressions, an ordered list usable in drifts, noise strengths and derived
     scales (and in channel expressions, which come with the experiment file in phase 1); no cycles; no
     name may shadow a variable or a parameter;
   - the force as a symbol: the model declares its entry points and writes them into its drifts, scaled
     by any parameter it likes; a drive's value is the sum of its components in physical units divided
     by the force scale;
   - derived scales as expressions: each entry point declares its physical unit and its scale (the
     design's part A, "Units": a force entry point in newtons, and a typed model's units file gains a
     force unit); the scale is a declared parameter, an expression with named constants, or
     `x_scale / t_scale` by default; declaring `f_scale` in the bounds file infers it directly, declaring
     `T` instead uses the derived expression, so both boxes run on one model;
   - `schema_version` 4, a version-3 file migrating in memory (a variable's `forcing` becomes an entry
     point on that variable, its kind dropped); nothing on disk is rewritten by reading it.
2. Typed models with drives through today's simulation path, not yet inference.
3. The builder's read-only opening of a version-4 file that uses the new parts.
4. `HairBundleGatingSpring3D`, a model file under `Resources/Models/` with its inputs, and its checks
   (the design's words): pointwise against the built-in (the drift, and g² = 2D, not g, at random states
   and parameters in the box); in law (the power spectrum and the amplitude distribution of x, on the
   corrected step, at an ensemble large enough to resolve them); its prior against the built-in's (each
   prior's draws scored by the other's screen, and the marginals), since the typed prior starts from
   declared initial conditions where the built-in draws them at random; and that it takes the corrected
   step.
5. The guide pages that describe the model file, updated in the same phase; `CLAUDE.md` only on my yes,
   with the exact lines shown.
6. Phase 0's gates: the quiet fast gate in one process; the card smoke gate (and the diagnostic card,
   if code under `core/diagnostics` that moves tensors changes) if code that moves tensors changes; the
   slow set if anything it runs changes. New times of record go in `docs/guide/testing.md` and STATE's
   gate table together.

**Questions the plan must settle** (put those the design does not answer to me, together, each with a
recommendation, before the build):
- how a drive reaches today's simulation path before the experiment file exists (today a model of one's
  own only declares one: its step adds a force tensor to the drift, but nothing in `core/` builds that
  tensor for it, `core/forcing.py`'s `build_user_force_tensor` having no caller there; the forced mode's
  drive is built for the built-ins);
- how the typed model's derived expression reaches the tier-1 machinery, which today is the built-in's
  alone (`core/SBI/derived.py` requires the dimensionless parameters `n` and `beta`, and
  `core/orchestrator.py`, about 914-931, refuses a box declaring `T` whose units name no force unit):
  where `T` and `k_B` sit in the model and bounds files, and whether the typed model's units file gains
  its force unit now;
- whether `is_sbi_user_model`'s drive refusal changes now or with the phase that brings drives to
  inference;
- where the typed model's bounds, cell and units files live while the built-in's still exist;
- which checks become tests (fast, `gpu` or `slow`) and which are measurements on the card whose
  scripts and numbers are kept, and the ensemble sizes that resolve the law check within an hour.

**What must not change.**
- What PRISM computes for today's models and files; the built-ins, chi and forced mode until phase 4.
- No long run: the checks' runs on the card stay at an hour or less each, from the command line, the
  card to themselves. Nothing under `Artifacts/` is written (a check uses a scratch store:
  `PRISM_ARTIFACTS` or `core.artifacts.use_store`).
- New `Resources/` files are committed before a check that stamps a record from them.
- Every knob an argument; no public stage mutates its configuration; every pre-spend refusal a
  `Refusal` with a field key (the design's section 7).
- Nothing shippable cites this prompt, STATE, the design or a plan (`tests/test_source_hygiene.py`); a
  new token shaped like a label gets its allowlist entry in the commit that introduces it.
- One pytest process at a time; no source edit while a suite runs; long suites in the background,
  logged to a file. No `uv sync`, `uv lock`, `uv add` or `uv run` while a suite or the window runs from
  `.venv`; to rebuild it, `uv sync --locked`.

**When you stop.** Commit on local `main`, one commit per logical step, short messages. Update STATE.
Give me what landed, the checks' numbers with the commands that produced them, the gates and their
times, what you decided without me, and what is left for me. Phase 1 comes next, through
`writing-plans` from the same design.
