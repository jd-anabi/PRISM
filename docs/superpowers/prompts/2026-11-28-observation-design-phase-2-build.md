# Prompt for a Claude Code session: the observation design's phase 2, the build (the fused simulator for typed models)

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 28 November 2026 by the chat that closed phase 1, at HEAD
`c7f9e435` (pushed to `origin` that morning at the owner's ask, 06:43 by the clock). It starts from the
brief the phase 2 design session left on its new-session card, the approved plan and STATE's head.
Treat every path, line number and count below as a lead to re-find, not as a fact.

The same work also waits as a card in the design session, "Phase 2's build: the fused simulator, from the
plan". Start it from this prompt or from that card, never both: two builders would write the same files.

These parts are the owner's own words or decisions:

- On 27 November: the plan approved ("Approve it"), with `CLAUDE.md`'s two passages ("Yes, as proposed").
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

PRISM: phase 2 of the observation design, the build. Typed models gain a simulator generated from their
grammar and run as one fused kernel: on the card through the NVRTC library torch ships, and from the same
printed C on the processor through Zig's C compiler.

**What I want.** Phase 2 built from its approved plan,
`docs/superpowers/plans/2026-11-27-observation-design-phase-2.md` (approved on 27 November with
`CLAUDE.md`'s two passages as proposed), against its approved spec,
`docs/superpowers/specs/2026-11-27-fused-simulator-design.md` (`89ac9745`), all of it. Nothing a user can
run today computes anything different: only `simulate_recordings` takes the new engine, and no front end
calls it yet.

**What this session is for.** Tasks 1 to 6 as the plan sets them out; after Task 6, the three-reader
review of the whole phase, its one fix wave and the re-read; the gates on the final head; STATE, the
memory and my report. Phase 3 (the hybrid representation on one spontaneous recording) is the next
session's: end with its prompt.

**Before any work.**
- Read `CLAUDE.md`, `docs/STATE.md`'s head (the entry of 27 November, 23:35, with the push of
  28 November noted in it), the plan whole and the spec whole.
- The design session's untracked workspace, `.superpowers/sdd/2026-11-27-fused-simulator-design/`, holds
  the spike (`spike/fused.py`, `spike/test_fused.py`: a reference for the arithmetic, never cited by
  shipped code, not code to copy unread), every measurement's script, and its ledger `progress.md` with
  every command and every call.
- Check that the tree is clean, no long run is live, the card is free, no PRISM window is open, and
  `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (4499 at phase 1's close; the design
  session changed no test).
- How much to spend: read the usage card when you start and before every agent dispatch, and tell me where
  the weekly bar stands (67 % on the morning of 28 November, resetting on 29 November at 04:00 UTC);
  keep going while it has room, never hold a task on an estimate, and stop only when it actually nears its
  end, at a clean state (nothing half-built, the record written, and a prompt for the chat that
  continues). Extra usage is switched on: nothing may run the bar past 100 %, so stop starting agents
  near about 95 %.
- Read the clock before you write a time.

**Skills and plug-ins.** I want every relevant skill used. Load each before the work it covers, read it
fresh, and tell me which one you are loading. Where a skill and a rule of mine differ, my rule wins. If a
skill would help and is not installed, tell me.
- `superpowers:using-superpowers` at the start.
- `superpowers:subagent-driven-development` to build it, the leaner way (one Opus builder per task, two
  readers per task, Sonnet and Opus; the three-reader review once, after Task 6; one fix wave and its
  re-read), with `superpowers:test-driven-development` for every check the plan names (each test red
  first), `superpowers:requesting-code-review` and `superpowers:receiving-code-review` for what the
  readers find, `superpowers:systematic-debugging` for any comparison the kernel fails against today's
  simulator or the spike (a mismatch is a finding, not noise), and
  `superpowers:verification-before-completion` before any "done", check result or time of record reaches
  me (every figure from a command run in the session, named).
- Not used: `brainstorming` and `writing-plans` (the spec and the plan are approved; a question they do
  not answer comes to me with a recommendation), `using-git-worktrees`, `finishing-a-development-branch`
  and `executing-plans` (local `main`, I push). No workflow unless I ask for one in my own words.

**Rules that bind.**
- Nothing a user can run today computes anything different: `core/Solvers/sdeint.py` and
  `core/Simulator/` are not edited, and nothing in `fit_state.FIT_CODE` or `FIT_CONSTANTS` changes, so
  every kept training stays resumable.
- Checks on the card are command lines of at most an hour each, with the card to themselves; no long run;
  nothing written under `Artifacts/` (a check uses a scratch store: `PRISM_ARTIFACTS` or
  `core.artifacts.use_store`).
- Task 3 adds `ziglang` with `uv add` only while no suite and no window runs, pinned in `pyproject.toml`,
  `uv.lock` and `requirements.txt` (a test holds `requirements.txt` equal to the lock), at the newest
  release at least two weeks old on that day, read from PyPI.
- `CLAUDE.md`'s two approved passages (the plan's "The questions for the owner") go in the tasks that make
  them true, each in its own commit; no other `CLAUDE.md` change without my yes, with the exact lines
  shown.
- A failed comparison comes to me before anything changes.
- The three comments phase 1 parked go to Task 4 (the plan names them).
- Every knob an argument; no public stage mutates its configuration; every pre-spend refusal a `Refusal`
  with a field key. Nothing shippable cites this prompt, STATE, the spec or a plan
  (`tests/test_source_hygiene.py`); a new token shaped like a label gets its allowlist entry in the
  commit that introduces it.
- One pytest process at a time; no source edit while a suite runs; long suites in the background, logged
  to a file.
- Questions to me in plain language, each with a short plain background and a recommendation.

**The gates** (the plan's "The phase's end"). The quiet fast gate in one process, in the background,
logged (1 h 25 min 30 s at 4482 tests at phase 1's close); the card smoke gate with run 5's drill exactly
as `docs/guide/testing.md` gives them, `$LASTEXITCODE` after each; the diagnostic card if code under
`core/diagnostics` that moves tensors changes; the slow set only if
`git diff --stat 89ac9745..HEAD -- core/` touches what its tests run. New times of record go in
`docs/guide/testing.md` and STATE's gate table together.

**When you stop.** Commit on local `main`, one commit per logical step, short messages. Update STATE and
the memory. Give me, in plain words, what landed, the checks' numbers with the commands that produced
them, the gates and their times, what you decided without me, and what is left for me; then phase 3's
prompt.
