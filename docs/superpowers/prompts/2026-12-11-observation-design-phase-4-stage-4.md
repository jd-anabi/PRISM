# Prompt for a Claude Code session: phase 4, stage 4 of the observation design (the deletions and the gates)

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line
is that chat's brief. It was written on 11 December 2026, at HEAD `008342f6`, by the side session that
built phase 4's stage 3. It was committed right after STATE's entry and was not pushed (the owner
pushes). It starts from phase 4's approved spec (section 5, "Stage 4"), STATE's head entry of 11
December, and stage 3's workspace. Treat every path, line number and count below as a lead to re-find,
not as a fact.

These parts are the owner's own words or decisions:

- **2 December, phase 4's design** (`docs/superpowers/specs/2026-12-02-sets-and-deletions-design.md`,
  section 2):
  - decision 1: four stages, the window third, the deletions last;
  - decision 12: "Switch after a pass: stage 3 starts only once the development training passes; the
    window then trains and reads the new design alone, and today's path stays on the command line
    until stage 4 deletes it";
  - decision 13: today's twelve checks: "Retire eight, rebuild four".
- **7 December**: "Average several (Recommended)": the average of three trainings passed the pass rule
  twice, and the pass is final.
- **8 December**, when the step check fired on the fresh trio's average: "Go on, settle it later
  (Recommended)", with a calibration check on recordings simulated at a finer step owed before the
  deletions. It is DONE and PASSED (see "The half-step check" below).
- **8 and 9 December, stage 3's design** (nine decisions, every answer the recommendation; its spec
  `docs/superpowers/specs/2026-12-08-window-on-sets-design.md`, section 2): the window averages three
  trainings by default; a round of an average; the bench part typed in step 5's table; only the typed
  3D model in the window until the built-ins go; a row a design on Checks; the sizes that passed built
  in; the frame interval blank at every launch; the half-step check first; a simulated cell in
  Inference. The layouts were chosen from pictures (the run page 4B, Checks 5B, recordings 7B).
- **24 November**, at phase 0's approval: the files the software writes are JSON; each model has one
  folder; the experiment is typed into the software and saved as a file, never edited by hand.
- **11 November**: the owner wants PRISM to be SBI parameter inference only (FDT and the Reduction map are
  out); keep stage 4's deletions in that spirit and ask before widening them.
- **5 and 6 October, the window redesign:** "I require extreme clarity for this science application".
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- **On spending:**
  - 16 October: "Try to also finish things up at a clean state when usage limits are near their max, I
    won't buy anymore credits";
  - 12 November: "please stop insisting to wait for the reset when we have like 18% left, it wastes my
    time because you could have been doing this overnight".
- **The leaner way** (11 November): one Opus builder per task; two readers per task (Sonnet and Opus);
  bigger tasks; the three-reader review once, at the end of a stage. On 10 December, asked about speed,
  the owner kept each task's broad set as it is: do not offer to shorten it again. The speed-ups of 30
  November apply where they fit (a text-only task beside a measuring task when they touch different
  files; a text-only task read by one Sonnet reader; the gate of record runs while the fix wave's
  re-read reads, and again if the re-read finds something).
- **Since 5 October:** long runs are started from the window, by the owner. The first full-size
  training of the new design is the owner's, from the window, after EVERY phase is done (the owner, 11 December: finish phase 4 and phase 5 first, then run it; no phase waits on it).

---

PRISM: phase 4, stage 4, the deletions and the gates. After stage 3 the window trains, judges, infers
and narrows on the new design alone (the typed 3D model, an experiment, sets of recordings of one cell),
and today's design is reachable only from the command line. This stage deletes today's path and
rewrites the gates that rested on it.

## What stage 4 is

From phase 4's spec, section 5, "Stage 4: the deletions and the gates", in short. On a pass only (met:
the average of three trainings passed twice; the half-step check passed), and after listing the kept
trainings and asking the owner, because an edit of the named training code makes each unresumable:

- the chi switch and its modes: `core/SBI/chi.py`, `chi_encoder.py`, `chi_probes.py`, the `CHI_*`
  settings, the forced mode and group G, the probe diagnostics and `--chi-k-fixed`;
- the checks decision 13 retires: the five of the frequency-response mode (Frequency band, the audit,
  its comparison with the simulation set, Calibration at fixed numbers of driven recordings, Drive
  study) and the three of identifiability (of the posterior, what the observations can pin down, across
  the prior), until phase 5's identifiability report, and the command-line forms that serve only them;
  today's forms of the four rebuilt checks;
- the rotation, today's embedding, rank-Gaussianisation and winsorisation;
- the built-in models (bp, hopf, nadrowski: their branches, classes, labels and folders), and today's
  simulator (`core/Solvers/sdeint.py`, `core/Simulator/`, the TorchScript steps) AFTER the prior's
  stability screen, the simulated observation, calibration and the diagnostics move to the kernel; the
  checks then compare the kernel against a small test reference, the model's closures stepped one step at
  a time in plain Python;
- today's `FIT_CODE` names go and the new design's list takes its place; the refusal fields that rest on
  the mode or the features go or change;
- the card smoke gate, the diagnostic card's commands and the slow set are rewritten (proposed in
  stage 4's plan, `CLAUDE.md`'s lines on the owner's yes, `docs/guide/testing.md` and STATE's gate table
  together); the guide's pages that become false are rewritten (the observation design's part H lists
  them).

Two things bind the order: the prior of the typed model is screened today by the Nadrowski twin (the
twin's stability screen takes the parameters by position, which is why the window configures the typed
model on the twin's bounds folder), so the screen must move onto the model's own simulator BEFORE the
twin goes, and the refusal owed by Ruling 104 (below) disappears with the twin or is made first.

## What I want

Stage 4 designed with me, then built, from the spec's text above:

1. **The design.** `superpowers:brainstorming` with me on what the spec leaves open. Put each question
   in plain words, batched, with a short background and a recommendation. Things to settle:
   - the order of the deletions and what each leaves green at every commit (the suites move with
     them, as the window's did: each pin's fate stated);
   - the rewritten card smoke gate: today's block (five command lines and run 5's drill) rests on the
     chi path and `smoke`; what replaces it on the new design (`sets smoke` is the set path's card
     test), and the diagnostic card and the slow set (the chi pipeline test goes);
   - what becomes of today's records (the store lists them and reads them today; the spec says "old
     records stay unread"): do they stay listed, and are they refused with a sentence, or removed;
   - the stability screen on the model's own simulator: what it is checked against, and what happens to
     the stage 2 development posteriors (scratch records trained over the twin's file; nothing depends
     on them);
   - what `CLAUDE.md` lines the deletions make false (show me each word for word, one commit each).
2. **The plan**, for my approval, then the build the leaner way in this same session if the weekly bar
   allows, otherwise stop at a clean state with the next chat's prompt written.
3. **The records:** STATE, the memory and my report; the prompt for phase 5 if I ask.

## What stage 3 left

Read stage 3's workspace, `.superpowers/sdd/2026-12-08-sets-stage-3/` (untracked; never delete or move
it): the ledger `progress.md` (Rulings 64 to 116), `for-stage-4.md`, `final-review-1-opus.md`,
`final-review-2-sonnet.md`, `final-review-3-opus.md`, `final-fix-report.md`, `claude-md-proposals.md`,
`task-1-verdict.md`, `plan-amendments.md` and `owner-report.md`'s successor in the workspace
(`owner-report-stage-3.md`). Re-find each; the list:

**Owed by stage 3's rulings**
- **Ruling 104.** The engine has no guard on the order of a built-in model's box. `python -m core prior
  --model NADROWSKI` over the typed model's own bounds file writes a prior screened with the parameters
  in the wrong places, and `set_records.load_training_prior` takes it for a configuration of that order.
  Owed: a pre-spend refusal (a `Refusal` with the field key `bounds`) in the prior stage or in
  `twin_config`, unless the twin's removal makes it moot; check the set-path tests and the guide's
  command-line route first. The window is guarded already.
- **Ruling 110.** A reopened averaged training's run page (`view.show_past`) is drawn with no strips and
  no loss by pass, because a spec rebuilt from the run's history has no members. Draw it from the
  history's `sets` entry.

**Dead code left behind (for the deletions)**
- In `core/gui`, reached by no page: `core/gui/widgets/list_detail.py` (no module of `core/` imports it;
  tests still do), `check_scratch.short_fit` and today's `card_check`; the Checks screen's reads of
  today's simulation-set counts and its question about the prior pair at every reading; today's audit
  comparison (`check_lineage.counted_audit`, the run controller's and model's masked comparison, `base.py`'s
  spec of today's design with its audit); the run page's "Continue from batch N" (`controller.py` near
  738, `view.py` near 1385, `retry.CONTINUE_TEXT`); `config_tab.fill_with(headings=)`;
  `continuing.LOADS_TEXT`/`Offer.loads`, `controller.continue_run` and its press; the screen's readers of
  today's checks; the Prior step's path for a draft of today's design and the Training step's fork for one
  (`PosteriorPanel._new_design`, `_listed`'s branch; eight load tests pin it through `_third_step`);
  `remembered.OBSERVATION_KEY` still written for an observation of today's design;
  `step_facts.training_facts`, called only by tests; `reads_the_checks = True` still set on Training;
  `check_readings.first_masked` and `history.runs_for_set_id`.
- Outside `core/gui`: `orchestrator.training_preview` and `training_reading`; `matching_fits`,
  `fresh_run_near_misses`; `orchestrator.tsnpe_round` (reached only by the command line's `tsnpe`).
- `base.py` reading `cfg.reparam_rotate` in today's `training_spec` (gone with F2 of Task 12 if the
  fix wave left it; re-find); the exemption of `inference_screen.py` for `chi_mode` in
  `test_no_page_reads_the_kind_of_observation_or_the_rotation`.

**Inside `SET_FIT_CODE`'s reach** (an edit there makes every kept set training unresumable; list the kept
trainings first and ask me): `RegionRefusal.__init__(reason, advice)` neither copies nor unpickles;
`_experiment_differs`'s awkward message; `set_average` calling two private helpers of the trainer (making
them public edits `set_training.py`); `_GuardAtTheClock` relying on `past_the_guard` reading only
`dt_exp`/`dt_nd_min` (a test through the guard would pin it); a malformed device string raising a bare
`RuntimeError`; the check records named on the console only after the pass rule returns (a late
out-of-memory leaves them unnamed); `sets train --resume-fit <member of an average>` without
`--trainings K` is refused though the record holds K (`set_average.py:647-648`, `core/tool/sets.py`);
compare the experiment by digest rather than name plus three keys in the continuation's guard. The fix
wave corrected the four module docstrings that said the window does not reach the set path (module
docstrings are not digested; its report holds the digest before and after): re-find that nothing else
says so.

**Command-line computations stage 3 changed, to be read as sanctioned, not as faults:** `sets ppc`
records different `left_out` counts and figure bands than stage 2's (`set_predictive.py:346-375`, `:535`,
`:550`; p-values and verdicts unchanged; stage 2's Ruling 57, third point); the built-in set sizes (32,768
rows a pass, 4,096 validation rows, 21,600 s) for `sets train`, `sets round` and `sets timing`.

**The window's deferred minors the final readers sent here** (each a lead; the readers' reports hold the
detail):
- the recording readings re-read every file whole 300 ms after an edit on the window's thread (cache by
  path, modification time and size), first on the window list; Resume and Continue of a round and Task 7's
  `_on_prior` read the parent, the observation and the prior on the window's thread; `uncommitted_under`'s
  two `git` runs on the window's thread;
- Records' Result reads Passed or Failed wherever `passes` is a boolean (key it off the check's kind); a
  narrowed average's Mode loses its K ("sets, narrowed"); Records' heading reads "Artifacts" while the rail
  says "Records";
- Home and the rail are silent after a stop between two trainings (the Training step's list and the run
  page offer Continue): lead there only if I want it;
- `APPLYING_TEXT` is true for Start only (a Resume or Continue uses the record's own statistic sets);
  `REDUCED_RULE_TEXT` says figures are reported while the block shows none; "wait for step 3" with today's
  posterior held; the eight-trainings limit copied in four window places with no test tying it to the
  engine's maximum; the new-design predicate and the twin-folder rule spelled in seven places; the
  weak order check in the typed-model draft test (the order trap is real);
- a round of an average's member resumed with its identity's seed from step 6's list and with none from its
  run page (unify); the round's observation list compares the model's name exactly and its problems
  case-blind; no test resumes a round of one training from its run page; a middle row removed from the
  table of recordings (its numbers, its marks); an unreadable saved bench experiment said under the
  table's row and Fill not setting the phase of the saved tones; the two-tone drive, the cell at one
  design of three, and the written-keys test (cell mode only) uncovered; Ruling 112's pin builds a new panel,
  not a second window from the settings file; words in narrow windows around the averaging and after a
  resume; `_read_abouts`' broad catch; rules re-read per block;
- the half-step code's frozen digest, its seven `if at_half:` branches, and nothing pinning the batch's
  release; a drawn base seed near 2**31 refused once K is added (odds about 4e-9).

**Style left standing:** about 57 added lines in `core/` and 87 in `tests/` run past 120 columns (no test
enforces width); `docs/guide/testing.md` and STATE count the gpu-marked tests: 207 in 23 suites at
`965f47b6` (recount at the gates).

## The half-step check (the owner's condition of 8 December)

PASSED at all three designs (`task-1-verdict.md`; Task 1 on `d083b41b`, repeated on `1f6b9acb`). Command,
per design, on `dev_long_avg456` in stage 2's `dev-store`:
`python -m core sets sbc --half-step --model HAIRBUNDLEGATINGSPRING3D --bounds
Resources/Models/nadrowski/bounds/master_tier1.txt --posterior dev_long_avg456 --design <design> --seed 1
--name half_step_<design>`. 1,000 truths drawn once inside the guard at half the step, simulated at half the
step and again at the step (the control), 997 read at both steps; every coverage at or over its line; the
floor 0.649 / 0.640 / 0.622 (bar 0.69) at spontaneous-pair / bench / largest; the control within about 0.02
of the half-step reading everywhere; 17, 18 and 34 s. The step does not bias the posterior. The deletions'
condition holds; a later failure of a gate is a separate question.

## Before any work

- **Ask me first,** in one message: have I run the walkthrough rows G71 on (`docs/checklists/display-walkthrough.md`;
  its last row is G90, the fix wave's) and did any fail; have I made the seven `CLAUDE.md` changes of
  stage 3's `claude-md-proposals.md` (they are mine to say yes to; none was made when this was written);
  have I started a long run (see below).
- **Read:**
  - `CLAUDE.md`;
  - `docs/STATE.md`'s head, the entry of 11 December, then 8 December's;
  - phase 4's spec, whole (`docs/superpowers/specs/2026-12-02-sets-and-deletions-design.md`), its
    sections 4 and 5 above all, and the observation design's part H (the guide pages that become false);
  - stage 3's spec and plan (`docs/superpowers/specs/2026-12-08-window-on-sets-design.md`,
    `docs/superpowers/plans/2026-12-09-sets-stage-3.md`).
- **Read the guide:** `docs/guide/window.md`; `command-line.md`; `architecture.md`; `science.md`;
  `testing.md` (the gates and the card smoke gate's block); `rules-and-traps.md`; `retrain.md`.
- **Check** that:
  - the tree is clean;
  - no long run is live (a live long run forbids any edit under `core/`, see below);
  - the card is free;
  - no PRISM window is open;
  - `.\.venv\Scripts\python.exe -m pytest --collect-only -q` collects (4737 at `008342f6`, the final head);
  - **the kept trainings are listed:** `python -m core artifacts list fit` and `list posterior` against
    the real store (`Artifacts/`) and every scratch store in the workspaces (stage 2's `dev-store`,
    stage 3's `review-scratch` and `t*-scratch-artifacts` folders): on 8 December the real store held
    none of either, and no scratch store a kept training. An edit inside `set_fit_state.SET_FIT_CODE`
    makes any that exist unresumable; I decide.
- **How much to spend:**
  - Read the usage card when you start and before every agent dispatch, and tell me where the weekly bar
    stands. It was 75 % on 11 December at 08:31, resetting on 13 December at 04:00 UTC (12 December at
    20:00 here).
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
- `superpowers:brainstorming` for the design: my questions in plain language, batched, each with a short
  background and a recommendation.
- `superpowers:writing-plans` for the plan.
- `superpowers:subagent-driven-development` to build it, the leaner way, the workspace kept afterwards
  (the owner's convention: a folder `.superpowers/sdd/<date>-<slug>/`, not the skill's default).
- Alongside the build:
  - `superpowers:test-driven-development` for every behaviour change, each test red first (a deletion's
    tests are retired with their pin's fate written down);
  - `superpowers:requesting-code-review` and `superpowers:receiving-code-review` for what the readers
    find;
  - `superpowers:systematic-debugging` for any failure: a mismatch is a finding, not noise;
  - `superpowers:verification-before-completion` before any "done", check result or time of record
    reaches me. Every figure must come from a command run in the session, named.
- The design skills only if a window page changes (`frontend-design`, `ui-ux-pro-max`, `impeccable`), used
  by their methods, by hand, as the redesign used them: none of their programs run, nothing of theirs in
  the repository, no label of theirs in code, tests or the guide.
- Not used: `using-git-worktrees`, `finishing-a-development-branch` and `executing-plans` (local `main`; I
  push). No workflow unless I ask for one in my own words.

## Rules that bind

- **Code that stays as it is, until I say:**
  - Nothing in `fit_state.FIT_CODE` or `FIT_CONSTANTS` changes without my yes; the deletions of today's
    `FIT_CODE` names are the one change this stage owns, after the kept trainings are listed and I have
    said yes.
  - `core/Solvers/sdeint.py` and `core/Simulator/` go only after the stability screen, the simulated
    observation, calibration and the diagnostics have moved to the kernel and their checks compare the
    kernel against the small test reference.
  - An edit inside `set_fit_state.SET_FIT_CODE`, even a comment, makes every kept set training
    unresumable. List the kept trainings first, and ask me.
  - A failed check comes to me before anything more is deleted.
- **Long runs:**
  - Long runs (a training, a narrowing round, a full-size calibration) are started from the window, by
    me. A long run has the card to itself: while one is live, no pytest, no card gate, no second window.
  - While a long run is live, edit no file under `core/`, and note `git rev-parse HEAD` when it starts:
    a posterior stamps the checkout's git revision and dirty flag when it is written, so a commit of any
    file during the run moves that stamp. If I have a long run live, stage 4 does not start its edits.
  - A full-size generation needs the memory limit set (Settings, "This computer", remembered; or
    `PRISM_VRAM_CEILING_GIB`).
- **Trainings:** development trainings stay at an hour or less on the card each, from the command line,
  with the card to themselves; at least three seeds wherever two designs are compared; no long run;
  nothing written under `Artifacts/`: use a scratch store (`PRISM_ARTIFACTS`). Stage 2's `dev-store/` is
  never deleted or moved.
- **The window:**
  - No window is opened while a suite or a run is on the card.
  - The window's tests create hidden windows only.
  - What only a real screen shows becomes a walkthrough row for me (`docs/checklists/display-walkthrough.md`).
- **Dependencies:** a new one only on my yes, added with `uv add` only while no suite and no window runs,
  and pinned in `pyproject.toml`, `uv.lock` and `requirements.txt`. No `uv sync`, `uv lock`, `uv add` or
  `uv run` while a suite or the window runs from `.venv`.
- **`CLAUDE.md`** changes only on my yes, with the exact lines shown, each change in its own commit.
- **Code rules:**
  - Every knob is an argument; no public stage mutates its configuration.
  - Every pre-spend refusal is a `Refusal` with a field key, and the window and the tool name the control
    or flag from their own tables (`core/gui/fields.py`, `core/tool/fields.py`).
  - Nothing shippable cites this prompt, STATE, a spec, a plan, a ruling, a task or a label of the
    working record (`tests/test_source_hygiene.py`).
  - Archiving a file means moving it into the gitignored `archive/` and `git rm --cached`; a script folded
    into a subcommand is `git rm`'d.
- **Git:** local `main`, no branches or worktrees; one commit per logical step, short one-line messages,
  never amended, ending with the Co-Authored-By line the harness provides; I push. Undo an edit with
  `git stash`, never `git checkout -- <file>`. Commit every plan and prompt before a gate (an untracked file
  stamps the gate's posteriors `git_dirty`).
- **Suites:** one pytest process at a time; no source edit while a suite runs; long suites run in the
  background, logged to a file; never `--collect-only` beside another pytest; a foreground check that
  imports torch and touches the prior or checkpoint machinery is a script run with a timeout.
- **Questions to me** in plain language, each with a short plain background and a recommendation; a design
  question never uses a code identifier or a session-coined name where a plain word will do.

## The gates

The gates of record are today's until this stage rewrites them. On the stage's final head:

- the fast gate, in one process, in the background, logged. Times of record: stage 3, 1 h 8 min 18 s (4720 passed, 14 skipped, 3 deselected) (at
  `008342f6`); stage 2, 1 h 4 min 8 s at 5150 collected; the target of 16 minutes has not been met
  since stage 2 of the window redesign;
- the card smoke gate with run 5's drill: `31 min, every criterion held (the drill and its resume included)` at stage 3; rewritten by this stage's plan, on my
  yes, in `docs/guide/testing.md` and STATE's gate table together (word for word);
- the set path's and the representation's card tests alone (`-m gpu`, testing.md's one command line, the
  sets smoke among them): `114 passed in 9 min 49 s` at stage 3, after a change to their modules;
- the kernel's card tests alone, after a change to the fused simulator's modules (this stage moves the
  stability screen and the simulated observation onto the kernel: owed);
- the diagnostic card, if code under `core/diagnostics` that moves tensors changes (owed if the
  diagnostics move to the kernel); rewritten with the deletions;
- the slow set (`2 h 20 min 23 s (3 passed)` at stage 3): rewritten, since its chi pipeline test goes with the deletions.

Stage 3's chain script, `.superpowers/sdd/2026-12-08-sets-stage-3/gates/gates_chain.ps1` (with
`card_gate.ps1`, `card_gate_criteria.py`, `card_gate_manifests.py` and `decode_card_logs.py` beside
it), runs them in order, each pytest a child waited on by its handle. Keep the computer awake while it runs
(`mcp__ccd_host__request_keep_awake`): an earlier attempt died when the computer slept. No tracked file may
change while the card gate runs. Times of record go in `docs/guide/testing.md` and STATE's gate table
together.

## When you stop

Commit on local `main`, one commit per logical step, with short messages. Update STATE and the memory.

Then give me, in plain words:

- what landed;
- the checks, with the commands that produced them;
- the gates and their times;
- what you decided without me (the Rulings, each with its cost if wrong);
- what is left for me, the walkthrough rows and the `CLAUDE.md` proposals among it.

Then write the prompt for the chat that continues (phase 5, the identifiability report, if I ask for
it).
