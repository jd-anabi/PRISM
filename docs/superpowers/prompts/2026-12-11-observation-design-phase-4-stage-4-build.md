# Prompt for a Claude Code session: phase 4, stage 4, the build resumed (Task 2 onward)

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line is that chat's
brief. It was written on 11 December 2026 by the session that designed and planned stage 4 and built its Task 1. That
session stopped near 95 % of the weekly bar, at a clean point. Treat every path, line number and count below as a lead
to re-find, not as a fact.

The owner's words and decisions, the rules that bind, the gates and the end of the stage are those of the stage's
first prompt, `docs/superpowers/prompts/2026-12-11-observation-design-phase-4-stage-4.md`. Read its sections "Rules
that bind", "The gates" and "When you stop" whole: they bind this chat word for word. Its sections up to "Before any
work" are done (the design and the plan are approved). Two facts are newer than that prompt:

- The owner pushed `main` through `06b40457` on 11 December. STATE's head entry still says `main` is pushed only
  through `a8948588`. Correct that line in the stage's first records commit, not in a commit of its own.
- The owner's global git email is now the GitHub no-reply address. Do not change git config.

---

PRISM: phase 4, stage 4, the deletions and the gates. Its design and its plan are approved (11 December), and
Tasks 1 to 5 of 14 are built and reviewed, and Task 3's comparison passed. Task 6 (the window) was built in six
parts, 6a to 6f (Rulings S4-36 to S4-48); 6a to 6d are reviewed clean, 6e's fix round is in, and 6f's review and 6e's
re-review were owed when this prompt was last committed (14 December, 01:20). Continue the build the leaner way from
there, then run the final review, the gates and the records.

## Where it stands

- Head `82fa216f` (6f's last commit) on local `main`, then this prompt's own commit; nothing pushed past `06b40457`.
  The tree is clean apart from the gitignored workspace.
- The spec is `docs/superpowers/specs/2026-12-11-deletions-design.md` (committed `e191d1ab`). The plan is
  `docs/superpowers/plans/2026-12-11-sets-stage-4.md` (committed `1e32b85a`). The owner approved both on 11 December;
  the owner's answers to the two dialogs are in the spec's section 2.
- The workspace: `.superpowers/sdd/2026-12-11-sets-stage-4/` (gitignored). The ledger is `progress.md`: read it
  whole first, and trust it and `git log` over anything else.
  - `plan-amendments.md` holds the rulings S4-1 to S4-26 on the pre-flight scan. They change the plan's text, and
    they win where the two differ. Above all, the order is now 1-6, **7a, 9, 7b**, 8, 10-14: Task 7 is split around
    Task 9.
  - `builder-common.md` is every builder's rules and report contract; `reader-common.md` is every reader's.
  - `inventory.md` and `leftovers.md` are the builders' leads. `imports.py` is the import-graph helper.
  - The check scripts: `set_numbers_check.py` with `set-numbers-baseline.json` (the set path's numbers, from Task 1),
    and `task-5-source-digests.py` with its `.json` (the kernel's sources).
  - `fit_code_check.py` is moot (`FIT_CODE` changes on the owner's yes and goes in 7a). It now raises a TypeError:
    do not run it.
- Task 1 (the new design's own homes): commits `42e138ee..e90dbede`, six commits. The builder reported
  DONE_WITH_CONCERNS.
  - The fast gate, run as its broad set: 4732 passed, 14 skipped in 1 h 8 min 43 s.
  - The set path's card tests: 114 passed. The kernel's card tests: 78 passed.
  - The controller's checks: the kernel digests SAME; the numbers SAME (50 digests); 4749 tests collected (4737 at
    BASE).
  - Readers: Sonnet approved, with 0 Critical, 0 Important and 9 Minor. Opus approved, with 0 Critical, 0 Important and 7 Minor. The Minors are carried to 7a, 7b and Task 8 (Ruling S4-27 in the ledger, and the amendments' last section).
- Task 2 (the plain stepping, `core/Models/stepping.py`, the kernel's reference): commits `c49b19cb..d2e57fa7`, complete.
  - Its one Important finding was fixed in round 1, Ruling S4-29: the model builder's check integrates in float64 and
    refuses a path that float32 cannot hold.
  - The production kernel's plain step is now held within 1e-4 of the eager stepping, and bit for bit by the kernel
    compiled without fused multiply-adds (declared). Its leftovers are carried to Task 8 in the amendments.
- Task 3 (the prior on the model's own kernel, `core/SBI/set_prior.py`, `build_set_prior`): commits
  `c67efb00..8143c0ba`, complete (one Important fixed in round 1: the name-order test's copy is turned, not reversed).
  - The screen is injected into `UserPrior`, so today's prior path still screens with today's simulator until 7a.
    Ruling S4-17 was corrected to say so.
  - The kernel-screened prior's mark sits at `body["stability"]["screen"] == "kernel"`. Task 4 must read it there:
    carry that exact path into its dispatch.
  - The full-size comparison (`prior-comparison.md`, 3 min 51 s on the card) PASSED: 0 of 102,400 candidates screened
    differently, and the two priors' 5, 50 and 95 % points agree closely. The Opus reader's caveat goes into the
    owner's report: the 0.6 % both screens drop may be the plain step's deterministic limit (tau under dt/2),
    inferred, not measured. If so, the PASS says little about noise-driven escapes.
- What Task 1 left for later tasks:
  - `core/Simulator/simulator.py` keeps its own `SimulationError` class. Task 8 deletes it with its last test
    importers.
  - `test_user_sbi`'s out-of-memory tests leave the memory planner's learned cap set, and so does BASE.
    `test_set_training` fails if it runs after them in one process. That suite goes with today's training in 7a;
    check the gate's order until then.
  - A `CLAUDE.md` line is now false: line 48, `PRISM_MEM_LOG_EVERY` "when `core.SBI.pipeline` is imported". The
    proposed text is: "`PRISM_MEM_LOG_EVERY` is read ONCE, when `core.SBI.memory` (the memory planner) is imported, so
    setting it inside a running GUI changes nothing." Collect it, with the others, for the owner's yes at the stage's
    end.

## What is owed, in order

1. Read the usage card, and tell the owner where the weekly bar stands. Check that the tree is clean, that no window
   is open (no `PRISM.lock` in `%APPDATA%\PRISM`), that no Python process runs, and that no store holds a kept
   training (`fits/` of `Artifacts/` and of every scratch store under `.superpowers/sdd/`: all empty on 11 December).
2. The ledger's last lines say what was in flight. When this prompt was committed these were owed:
   - 6f's review: diff `task-6f-review.diff` (`0a5d78fc..82fa216f`), two readers;
   - the scoped re-review of 6e's fix round 1: commits `7b217b69` and `0f968435`, section "Fix round 1 (6e review)" of
     `task-6e-report.md`;
   - Task 7a's builder, beside those readers.

   If a builder of the ledger committed but has no completion line, its review is owed first. If the tree holds
   uncommitted edits of a builder, read `git status` and its report before touching anything. The ledger's rulings
   (S4-1 to S4-48) and `plan-amendments.md`'s "Carried from ... to Task N" lines bind each later task. Then Tasks 7a,
   9, 7b, 8, 10, 11, 12, 13 and 14, in that order. For each task:
   - The brief. `task-2-brief.md` to `task-6-brief.md` are extracted already: the Global Constraints, the
     controller's checks, the Review Focus, then the task's text. Extract the others the same way (the plan's lines
     32 to 104, then the task's text). For 7a and 7b, use Task 7's text, and point the builder at
     `plan-amendments.md`'s order section, which splits it.
   - The builder: one Opus builder, dispatched in the background. It reads `builder-common.md`, its brief, and its
     section of the amendments.
   - The review: write `task-N-review.diff` (`git log --oneline`, `--stat`, then `git diff -U10` from the task's BASE
     to HEAD). Two readers in parallel, Sonnet and Opus, each pointed at `reader-common.md`. Task 14 is text only and
     gets one Sonnet reader.
   - The fix loop on Critical or Important findings.
   - The controller's checks: the kernel digests; the numbers SAME; the count collected; the import graph.
   - The completion line in the ledger.
3. The three-reader final review, its one fix wave and the wave's re-read.
4. The gate on the final head: the fast gate alone, in one process, in the background, logged, the computer kept
   awake. On 14 December the owner dropped the rest of the first prompt's "The gates" ("Yes, drop them"): the
   kernel's and the set path's card tests alone repeat the card tests the fast gate runs; the new card smoke gate
   repeats card tests already in the fast gate, its one new part (a training cut off like a power cut) being Task 13's
   drill test; the full-size slow test is not written (`W/plan-amendments.md`, "Task 13" and "At the stage's end";
   Ruling S4-56). Then the records:
   STATE (correct the "Pushed" line), memory, the owner's report, the `CLAUDE.md` proposals (the owner's yes, each
   change in its own commit), and phase 5's prompt if the owner asks for it.

## What this session learned about cost

- Task 1's builder ran about 4 h 13 min and used about 8 points of the weekly bar (81 % to 89 %). Most of the time
  went into the whole fast gate, which it ran as its broad set because nearly every suite imports the moved
  modules. Builders of the deletion tasks will do the same. Budget one task per 8 to 10 points, and read the card
  before every dispatch.
- Two readers on a 500 KB diff cost about 1 to 2 points.
- Tasks 2 and 3 cost about 2 points each with their reviews (89 % to 93 %): builders told to run their touched suites
  and direct importers, not the whole fast gate, cost far less. Say so in every dispatch.
- The learned-cap leak bit Task 3's builder: a broad set that put `test_user_sbi.py` before the simulating suites gave
  48 out-of-memory failures. Run a broad set in the fast gate's name order, or carry the leak's fix forward from 7a.
- The bar resets on 20 December at 04:00 UTC (19 December, 20:00 here); it read 13 % at 6f's return. Extra usage is switched on, so nothing may run
  the bar past 100 %. Stop near 95 % at a clean point: nothing half-built, the ledger written, and a prompt like this
  one committed.

## Skills

Load `superpowers:subagent-driven-development` before the first dispatch, and read its `references/fix-loop.md`
before every fix round and `references/final-review.md` at the end. Load `superpowers:verification-before-completion`
before claiming the gates. Name each skill to the owner as it loads. Not used: `using-git-worktrees`,
`finishing-a-development-branch`, `executing-plans`. No workflow unless the owner asks.
