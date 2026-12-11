# The deletions and the gates: design (phase 4, stage 4 of the observation design)

**Date:** 11 December 2026. **Status:** draft for the owner's approval. Written in the session started from
`docs/superpowers/prompts/2026-12-11-observation-design-phase-4-stage-4.md`, read against HEAD `06b40457`. The authority
stays with phase 4's design (`2026-12-02-sets-and-deletions-design.md`, section 5, "Stage 4") and the observation design
(`2026-11-23-observations-as-data-design.md`, part H, the guide pages that become false); this document settles what
they leave open and records the owner's decisions of 11 December (section 2). The workspace is
`.superpowers/sdd/2026-12-11-sets-stage-4/` (untracked).

## 1. Intent

After stage 3 the window trains, judges, infers and narrows on the new design alone (the typed 3D model, an experiment,
sets of recordings of one cell), and today's design is reachable only from the command line. Stage 4 deletes today's
design and rewrites the gates that rested on it, so that PRISM is the new design alone: one model kind (a typed model),
one simulator (the fused kernel and its processor copy), one representation (the statistic sets and the learned part),
one training (the set trainer), one family of checks (the set checks and the pass rule).

**Goals.** Delete today's path (the list in phase 4's design, section 5, "Stage 4", and section 4B below); first give
the new design its own copy of each thing it still borrows from today's code; leave every commit green; rewrite the
card smoke gate, the slow set and the guide pages that become false; retire the diagnostic card; fold in every item
stage 3 left (section 4E).

**Non-goals.** The empty start (PRISM shipping no model, the experiment form, any typed model in the window, a general
floor): its own piece after phase 5 (decision 9). The identifiability report (phase 5). User-written statistics.
Lines past 120 columns (no test enforces width).

**Anti-goals: failures even if it runs.** The new design computing something different without the change being named
(every change in a number is either a fix named in section 4E or a fault); a prior screened differently from today's
twin without the comparison of decision 4; a test deleted whose pin the new design still needed (each retired pin's fate
written down); a commit that leaves the suite red; a record of today's design read as if it were the new design's.

## 2. The owner's decisions (11 December 2026)

Put in four dialogs, each question with a plain background and a recommendation.

| # | Question | Answer |
|---|---|---|
| 1 | The walkthrough rows G71 to G90 | Not run yet; run them after stage 4, which rewrites the rows the deletions make stale (G71, G73, G74 and any other naming the twin or today's design). |
| 2 | The two lists of code a kept training is held to | "Yes, change both": today's list goes, the new design's changes (its modules lose their imports of today's code). No kept training exists in the real store or in any of the eleven scratch stores (read on 11 December, before 15:09 by the clock). |
| 3 | Records of today's design | "Remove them now": the real store's four (the prior `retrain_prior__20261001T222935`, the diagnostics `retrain_band__20261001T222941` and `retrain_mask__20261001T223011`, the simulation set `eda5c2a1e468`, 11 GB) were deleted on 11 December, before 15:09 by the clock, on that answer. Records of today's design elsewhere (the workspaces' scratch stores, never deleted) are refused with a sentence when opened (section 4C). |
| 4 | The prior's stability screen on the model's own simulator | "Tests and one comparison": tests check the new screen on a few chosen cells against a small plain stepping of the model; then, once, before the twin is deleted, the same candidates screened both ways on the trainings' box (`master_tier1`), the disagreement reported (a pass under 1 %, the disagreements near the unstable edge) and the two priors compared. A miss comes to the owner. |
| 5 | The card smoke gate | "Those four": on the card, from the repository root: (1) the new design's card test (`sets smoke`); (2) a set training stopped like a power cut right after its second pass is saved, then resumed from the command line, which carries on at pass 3 and finishes; (3) the same resume with one setting changed, refused naming it; (4) a narrowing round stopped and resumed the same way. About 15 minutes, to be measured. The diagnostic card is retired: every command it runs is deleted. |
| 6 | The slow set | "One full-size test", replacing the three: on the card, a set training of 3 passes at the full pass size on the trainings' box, then the pass rule at full size at the three designs (reported, not judged: 3 passes cannot pass), then an inference at the largest design. About 20 to 30 minutes. |
| 7 | Stage 3's leftovers | "All of them": the about 25 window items the final readers deferred, the averaged training's past view, the 8 small fixes inside the new trainer's code, the dead code (section 4E). |
| 8 | The models | SHM and SHM2 deleted ("dummy models, never to be used"); the window trains the typed 3D model only, for now. |
| 9 | The empty start | "Its own piece, before the big run": stage 4 keeps the typed 3D model shipped. A piece after phase 5, before the owner's first full-size run, ships no model and adds what an empty start needs (the experiment form, designed with the owner from pictures; any typed model in the window; a general floor), so that the owner launches fresh for the run, types the models in, and the builder writes their files. |

## 3. Approaches considered

- **How to delete** (the session's call). (a) Move, then cut in slices (chosen): first give the new design its own copy
  of each thing it borrows from today's code (section 4A), each tested; then cut today's path from the outside in, each
  commit green: the command-line commands and the retired checks; the window's dead code; today's training path (the
  orchestrator, the pipeline, chi, the rotation, today's network and its scaling); the built-in models and today's
  simulator; the store's old kinds and the refusal keys; then the gates and the guide. (b) One cut: delete everything at
  once and repair what breaks; fewer commits, but one very large change to review, and a dependency missed surfaces
  late, in the middle of a red suite.
- **What becomes of today's records** (decision 3). (a) Listed and refused with a sentence. (b) Removed (chosen for the
  real store). (c) Hidden.
- **The prior's screen** (decision 4). (a) Tests and one comparison with the twin's screen (chosen). (b) Tests only.
  (c) Also a training on each prior, their calibration compared.
- **The empty start** (decision 9). (a) Its own piece after phase 5 (chosen). (b) Inside stage 4, about doubling it.
  (c) Generated designs the window cannot change.

## 4. The design

### 4A. What the new design takes from today's code, given its own place first

Each move is a commit of its own, before anything it leaves behind is deleted, the moved code's behaviour pinned by the
tests that pinned it where it was (moved with it) or by new ones. The plan names each name's new home.

- **The memory planner.** The set call, the fused simulator, the recordings call and the trainer read today's planner
  inside today's pipeline (the budget in elements, the memory limit, out-of-memory recognised, the learned cap noted,
  the card's memory released). It moves to a module of its own, unchanged in what it computes.
- **Today's hand-made features** (groups A to F, the statistic set "features"), computed today by calling today's
  pipeline and summary code. They stay, as the statistic set they are; their code moves out of the pipeline; group G
  and the forced mode's parts go.
- **The coordinates.** The box's bijections, the parameters put in log space and the kept inverse stay; the module that
  holds them loses the rotation, rank-Gaussianisation and winsorisation.
- **The machinery that keeps a training.** The kept session, the code's digests and their loading stay; today's
  `FIT_CODE` and `FIT_CONSTANTS` go, and the new design's list (`SET_FIT_CODE`) is the one list (decision 2).
- **The configuration the set path builds** (today's simulation configuration and the command-line helpers the set
  path calls) keeps what the set path reads and loses the rest.
- **The prior.** A prior stage of the new design builds the prior of a typed model over its own bounds file, in the
  model's own order, with today's screen's method (a global sweep of the box, a random walk that densifies the stable
  set, the clusters, a mixture fitted), each candidate simulated with no drive by the model's own kernel (the card's,
  or the processor's copy), kept when its trace stays finite; the same knobs as arguments, the same record kind. The
  screen simulates what today's does: the same horizon, the same fine step, the starts drawn as today's twin draws
  them, the trace finite over its whole length; only the simulator and its noise differ. The typed model's own bounds
  files are already shipped in its own folder, in its own order (`Resources/Models/hairbundlegatingspring3d/bounds/`:
  `master.txt`, `master_spont.txt`, `master_tier1.txt`, the same boxes as the twin's files, read 11 December);
  the twin's folder goes with the twin. The command line's `prior` keeps its name and its sweep's flags, takes a typed
  model only, and loses any flag of today's design. The window's Prior step lists the model's own bounds files and
  says the model's own simulator screens it; the twin's folder rule, the twin's sentences and the order trap go
  (stage 3's Ruling 104 becomes moot: no twin is left to take a box by position).
- **The comparison** (decision 4), before the twin is deleted, its report in the workspace: the global sweep's
  candidates on `master_tier1` (at the sizes the Prior step opens at) screened both ways, each candidate in each
  model's own order; reported: the share kept by each, the share screened differently (the pass line: under 1 %), where
  the disagreeing candidates lie (near the unstable edge, as a random screen would put them, or not); then a prior built
  both ways and compared (each parameter's 5, 50 and 95 % points; each prior's draws' share the other screen keeps).
  On a miss the build stops after the moves (section 5, step 1) and the comparison: nothing of the twin is deleted
  until the owner has decided.
- **A small plain stepping of a typed model.** The model's closures stepped one fine step at a time in double precision,
  with the normals handed in, as a module of its own: the reference the kernel's tests compare against (where they
  compare against today's compiled step now) and the integration the model builder runs when a model is saved (today's
  Euler solver now).
- **The simulated observation, calibration and the checks** already run on the kernel in the set path; the recordings
  call loses its engine "today".
- **Nothing the new design computes changes under the moves.** The statistic sets keep their versions (the generic set
  at 3, the features set as it is); every set's numbers on a fixed batch are equal bit for bit before and after the
  moves (a script in the workspace, run before and after, and the sets' tests). Only the code lists' digests move
  (decision 2).
- **The registry** stays, holding typed models alone (the built-ins and today's simulator of typed models go).

### 4B. What goes

As phase 4's design lists it, re-found in the code by the plan's inventory, each module's fate written down:
the command-line commands of today's design (`train`, `validate`, `infer`, `tsnpe`, `sbc`, `identifiability`,
`ablation`, `probes`, `smoke`; today's `prior` replaced by the new prior stage); `core/SBI/chi.py`, `chi_encoder.py`,
`chi_probes.py` and the `CHI_*` settings; the forced mode and group G; the probe diagnostics and `--chi-k-fixed`; the
eight checks decision 13 retired and today's forms of the four rebuilt (`core/diagnostics/` whole, unless the
inventory finds a survivor); the rotation, today's embedding, rank-Gaussianisation and winsorisation; today's
orchestrator, pipeline, trainer and training cache; the built-in models (bp, hopf, nadrowski: their branches, classes,
priors, labels and `Resources/Models/` folders); today's simulator (`core/Solvers/sdeint.py`, `core/Simulator/`, the
TorchScript steps), only after the moves of section 4A; SHM and SHM2 (`Resources/Models/shm/`, `shm2/`; the tests that
used them get small test-only models of their own, written under a temporary root); the window's dead code (stage 3's
list, section 4E); the refusal keys that rest on the mode, the features, the rotation or the retired checks (the
fields tables of both front ends with them). A deleted script-like module is `git rm`'d (git history is its archive).

**The tests follow one rule**, applied file by file (each file's fate written down, not each test's): a test of today's
design goes with its code; a test of the new design that used a built-in model, the twin or SHM as a stand-in moves to
the shipped typed 3D model, or to a small test-only typed model where the 3D model would be slow; the shared builders
in `tests/_fixtures.py` move with them; a test that pinned the fused kernel against today's compiled step pins it
against the plain stepping instead.

### 4C. Records

The store's kinds become those the new design writes (priors, posteriors, observations, calibrations, inferences,
diagnostics, fits); the simulation set's kind goes with today's trainer, and a `simulations/` folder, like `fdt/`
today, is no kind: never listed or touched. A record is of today's design when its manifest names a built-in model
(BP, HOPF, NADROWSKI) or one of today's kinds of observation (spontaneous, forced, chi), or when a parent it must read
to be used is (a set posterior trained over the twin's prior among them: only the scratch stores hold such, and nothing
depends on them). Such a record is refused with one sentence when opened ("made by an earlier PRISM, which this one
cannot read"), by the command line and by Records; listing and deleting it still work, so that a store can be emptied by
hand. A run page of today's design
in the settings folder's `runs/` (one exists, of 24 November) is passed over by the window's history, never drawn.

### 4D. The gates

- **The card smoke gate** (decision 5), four runs on the card from the repository root, each checked by its exit code
  and its criteria in `docs/guide/testing.md`, in a scratch store: (1) `sets smoke`; (2) the set training's resume
  drill (a drill script in `tests/`, as today's `tests/_fit_drill.py` is, ends a set training like a power cut right
  after its second pass is saved; `sets train --resume-fit <id>` carries it on at pass 3 to its end); (3) the same
  resume one setting away, exit 1 naming the setting; (4) the round's drill, stopped after its first pass and resumed by
  `sets round --resume-fit <id>`. The block replaces today's in `docs/guide/testing.md` and STATE's gate table together,
  word for word; its time measured at the gates.
- **The slow set** (decision 6): one test, marked slow and gpu.
- **The diagnostic card**: retired, its section in `docs/guide/testing.md` removed.
- **The kernel's card tests** and **the set path's and representation's card tests** run alone after their modules
  change (they will: the plain stepping replaces today's compiled step as the kernel's reference).
- **`CLAUDE.md`**: the lines the deletions make false (the card gate's description and its counts by file, the slow
  set, today's commands in the tool's list, `train --resume-fit` and today's `FIT_CODE`, the twin's bounds files, the
  simulation cache's kind, the built-in model folders, the diagnostic card) are shown to the owner word for word at the
  stage's end, once the code is final, each change its own commit on the owner's yes.
- The fast gate, as today: one process, in the background, logged.

### 4E. Stage 3's leftovers, all of them (decision 7)

From `for-stage-4.md`, the final readers' reports and the stage 3 prompt's list (re-found; each a task's item):

- **Owed by rulings:** the averaged training's past view drawn from the run history's `sets` entry (its trainings,
  their passes, their end words) (Ruling 110); the order refusal of Ruling 104, moot once the twin goes, verified so.
- **The eight inside the new trainer's code** (its digest changes anyway, decision 2): the region refusal copied and
  unpickled whole; the experiment's mismatch sentence; the averaged training's use of two private helpers of the trainer
  (made public); the guard at the clock pinned by a test through it; a malformed device string refused as a `Refusal`;
  the check records named before the pass rule returns; `sets train --resume-fit` on a member of an average taking K from
  the record; the continuation's guard comparing the experiment by digest. And the module docstrings that still say the
  window does not reach the set path.
- **The window's deferred minors (about 25):** the recording readings cached by path, modification time and size, and
  moved off the window's thread with the round's and the prior's reads and the uncommitted-files check; Records' Result
  keyed off the check's kind, a narrowed average's Mode keeping its K, the heading "Records"; Home and the rail leading to
  Continue after a stop between two trainings; the sentences that are true for Start only, the reduced rule's figures,
  "wait for step 3"; the eight-trainings limit and the twin-folder rule each spelled once and tied to the engine; the
  order check in the typed-model draft test; one resume path for a round of an average's member; the round's observation
  list's name comparison; the untested corners (a round of one training resumed from its run page, a middle row removed
  from the table of recordings, an unreadable saved bench experiment, Fill and the saved tones' phase, the two-tone drive,
  a cell at one design of three, the written-keys test beyond cell mode, Ruling 112's pin from the settings file);
  narrow-window words; the broad catch in reading the abouts; the rules re-read per block; the half-step code's frozen
  digest, its branches and the batch's release; a drawn seed near 2^31. Each read again in the code before it is fixed;
  any found to be gone with the deletions is written down as such.
- **Command-line changes stage 3 made, read as sanctioned:** `sets ppc`'s `left_out` counts and figure bands; the
  built-in set sizes.

Window pages change in words and in what their lists hold, not in layout; the redesign's design skills are used only if
a page's layout must change, and the walkthrough gains or rewrites a row for anything only a real screen shows.

### 4F. The guide

The pages part H lists, rewritten where they become false: `science.md`, `recordings.md`, `rules-and-traps.md`,
`architecture.md`, `command-line.md`, `window.md`, `retrain.md`, `testing.md`, `getting-started.md` and `README.md`;
each page's checked-against stamp moved. The walkthrough's rows that name the twin or today's design rewritten.

## 5. The order of the build

Each commit leaves the suites it touches and their importers green, and each task's last commit the builder's broad set
(once per task, as the owner kept it); a module is deleted in the commit after its last user goes, so that steps can be
cut apart; where two steps cannot (a module and its users entwined), the plan makes them one task. Each retired test's
pin is written down with its fate (gone with its code, moved, or rewritten). The gates of record run on the final head
only.

1. The moves (4A): the memory planner, today's features, the coordinates, the fit machinery, the plain stepping, the
   kernel's tests onto it, the model builder's check.
2. The prior on the model's own kernel, the comparison with the twin (a miss stops here and comes to the owner), the
   window's Prior step and the command line's `prior` onto it, and the set path's twin removed.
3. Today's command-line commands, the retired checks and `core/diagnostics`.
4. The window's dead code and its paths of today's design.
5. Today's training path: the orchestrator, the pipeline, the trainer and its cache, chi, the forced mode, group G, the
   rotation, today's embedding and scaling; `FIT_CODE`.
6. The built-in models, today's simulator, SHM and SHM2, their folders and labels.
7. The store's kinds and today's records refused; the refusal keys and the fields tables.
8. Stage 3's leftovers (4E), in the code the deletions have left.
9. The gates rewritten (the drills, the slow test, the testing page), and the guide (4F) with the walkthrough rows.

Then the three-reader review of the whole stage, its fix wave and re-read, the gates on the final head, and the records.

## 6. The gates of record on the final head

The fast gate (one process, background, logged); the new card smoke gate; the kernel's card tests and the set path's
and representation's card tests alone; the new slow set. Times of record in `docs/guide/testing.md` and STATE's gate
table together.

## 7. Constraints carried

Every knob is an argument; no public stage mutates its configuration; every pre-spend refusal is a `Refusal` with a
field key, named by each front end from its own table; nothing shippable cites this document or the working record
(`tests/test_source_hygiene.py`); `core/Solvers/sdeint.py` and `core/Simulator/` go only after the moves of 4A and the
comparison of decision 4; a failed check comes to the owner before anything more is deleted. No long run; development
runs an hour or less on the card, from the command line, the card to themselves, nothing under `Artifacts/`. A new
dependency only on the owner's yes. `CLAUDE.md` only on the owner's yes, each change its own commit. One pytest process
at a time; no source edit while a suite runs; the gates' chain kept awake.

## 8. Calls made without the owner

- Move, then cut in slices (section 3).
- The command names stay (`prior`, the `sets` family): the window's calls, the guide and the owner's notes stay valid.
- The plain stepping lives in `core/` (the model builder's check needs it), and is the kernel's test reference.
- Records of today's design outside the real store are refused with a sentence, listed and deletable; the old run page
  passed over by the window's history, the file left where it is (the owner's settings folder).
- The comparison's pass line (under 1 % of candidates screened differently) and what it compares (the kept share, the
  disagreeing candidates' place relative to the unstable edge, the two mixtures' draws).
- The slow test's sizes and its "reported, not judged".
- `CLAUDE.md`'s lines shown at the stage's end, not in the plan, since their words follow the final code.
- The window's pages change words, not layouts; no design skill runs unless one must.
- The answers to the builder check (11 December): the typed model's own bounds files serve; what marks a record as
  today's; the screen simulating exactly what today's does, the comparison's measures and the stop on a miss; the
  statistic sets' versions unchanged, their numbers checked bit for bit across the moves; the tests' one rule; the
  registry kept for typed models; `prior`'s flags; a module deleted after its last user.

## 9. Left to the builder

Each moved name's new home and module names; the plain stepping's exact form (float64, the normals handed in, the same
fine step as the kernel's record clock); the drills' scripts; the comparison's candidate count; the slow test's exact
stages; the order of the leftovers inside their task.
