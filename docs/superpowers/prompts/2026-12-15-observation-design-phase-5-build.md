# Prompt for resuming phase 5's build (observed variables beyond the first, and the identifiability report)

Written on 15 December 2026 at 15:11 by the clock, by the phase 5 session, right after the owner approved stage 1's
plan, so that the build survives a compaction of that session or a new chat. Read it whole, then the ledger.

## Where it stands

- **Design approved** ("Approve", 15 December): `docs/superpowers/specs/2026-12-15-observed-variables-and-report-design.md`
  (`817901ad`). Its section 2 holds the owner's seven decisions; section 8 the calls made without them.
- **Stage 1's plan approved** ("Approve", 15 December, 15:11): `docs/superpowers/plans/2026-12-15-phase-5-stage-1.md`
  (`c78277e9`). Step 0 (the controller's baselines), Tasks 1 to 9 (builders), the stage's review and fast gate, then
  Task 10 (the controller's development trainings and the bar, from the command line, about 6 hours of card time).
- **The ledger**: `.superpowers/sdd/2026-12-15-phase-5/progress.md` (untracked; never move or delete). It holds the
  start checks, the decisions, the planner's calls and every step since. Read it before acting; append to it after
  every step, each time read from `date`.
- **After stage 1**: stage 2 (the report's engine and `identifiability`; its first task measures whether finite
  differences under common random numbers cancel the noise, and the verdict goes to the owner before the map is built
  on it), then stage 3 (the window, the guide, the walkthrough). Each stage: its plan through `superpowers:writing-plans`
  for the owner's approval, then the build, the three-reader review, one fix wave and its re-read, the fast gate.

## How the build runs (the owner's rules; they win over any skill)

- `superpowers:subagent-driven-development`, the leaner way: one Opus builder a task, two readers a task (Sonnet and
  Opus; a text-only task one Sonnet reader); the three-reader review once, at the stage's end; one fix wave and its
  re-read. Set `model` on every agent. `superpowers:test-driven-development` (red first), `requesting-code-review` and
  `receiving-code-review` for the readers, `systematic-debugging` for any failure or mismatch,
  `verification-before-completion` before any "done", score or time reaches the owner (each figure from a command run
  in the session, named).
- After each task: the plan's controller checks (`controller-checks.ps1` in the workspace once Step 0 makes it: the
  tree clean, the kernel digests and the one-variable numbers SAME, the real `Artifacts/` empty).
- Read the usage card (`get_usage`) before every agent dispatch; tell the owner where the weekly bar stands at each
  report. Keep going while it has room; stop starting agents near 95 %, at a clean state (nothing half-built, the
  ledger written, a prompt for the chat that continues). Extra usage is on; nothing may run the bar past 100 %.
- One pytest process at a time; no source edit while a suite or a card run is live; long runs in the background,
  logged. Development trainings an hour or less each, the card to themselves, from the command line, in the scratch
  store `.superpowers/sdd/2026-12-15-phase-5/dev-store/`; nothing under `Artifacts/`; no long run.
- `CLAUDE.md` only on the owner's yes, the exact lines shown, each change its own commit; builders gather proposals in
  the workspace's `claude-md-proposals.md`. A failed comparison, a missed bar or a failed check goes to the owner before
  anything more changes. Commits on local `main`, short messages, never amended; the owner pushes.
- The owner wants short, plain updates; questions with a short plain background and a recommendation, no code names in
  them. They were confused once this session by "a second channel": say "observed variable", and say why.

## The next step

If the ledger shows Step 0 not done: do it (the plan's "The controller's checks, each task"), then Task 1. Otherwise
the first task the ledger does not show as reviewed and checked.

## At the phase's end

The records: `docs/STATE.md`'s head and gate table, the memory (`prism-refactor-state.md` and its index line), the
owner's report (what landed; scores and checks with their commands; the gate and its time; calls made without them,
each with its cost if wrong; what is left for them), and the `CLAUDE.md` proposals for their yes. The empty start's
prompt only if they ask.
