# Sets of recordings, and the deletions: design (phase 4 of the observation design)

**Date:** 2 December 2026. **Status:** draft for the owner's approval. Written in the session started from
`docs/superpowers/prompts/2026-12-02-observation-design-phase-4.md`, read against HEAD `927236fa`. The authority stays
with the observation design (`2026-11-23-observations-as-data-design.md`: parts A to I, section 6's phase 4) as the fused
simulator's design (`2026-11-27-fused-simulator-design.md`, 6F to 6H) and phase 3's design
(`2026-12-01-hybrid-representation-design.md`, sections 2 and 4F) amend it. This document settles what those leave to
phase 4 and records the owner's decisions of 2 December (section 2). The measurements it rests on are in the untracked
workspace `.superpowers/sdd/2026-12-02-observation-design-phase-4/` (`progress.md`, `measurements/stats_speed/`).

## 1. Intent

An observation becomes what PRISM infers from: a set of recordings of one cell, spontaneous and driven, all sharing one
set of parameters, read by the hybrid representation phase 3 built and judged, one recording at a time, and pooled by a
set encoder; trained on fresh rows of the fused simulator. Once a development training of the new design passes the pass
rule, today's path goes: chi, the forced mode, group G, the built-in models and today's simulator. Today's features
(groups A to F) stay, as a statistic set.

**Goals.** Train and infer the new design from the command line, with its records (stage 1); check it with calibration
at fixed designs, a readable predictive check, an in-distribution warning, a sharper step check and a floor on what it
learned, and narrow it in rounds without the rotation (stage 2); once it has passed, move the window onto it (stage 3);
then delete today's path and rewrite the gates (stage 4).

**Non-goals.** Channels beyond the first and the identifiability report (phase 5); user-written statistics (a piece of
its own after the observation design's phases); driven statistics for steps and exponentials (read by the learned part
alone until later); a frame interval that varies within a training; per-recording changes to the model and nuisance
parameters; reading old records.

**Anti-goals: failures even if it runs.** Deleting today's path before the new one has passed; a gate a posterior that
learned nothing would pass; a statistic computed wrong and never noticed; a pass whose numbers depend on how memory cut
it; anything a user can run today computing something different before the pass, or, on the command line, before
stage 4.

## 2. The owner's decisions (2 December 2026)

Put in four dialogs, the fourth after the builder check (decisions 12 and 13), each question with a plain background
and a recommendation; each answer was the recommendation except where the owner asked back (decision 3, answered and
put again; decision 4, answered by a measurement and played back).

| # | Question | Answer |
|---|---|---|
| 1 | The stages | Four, the window third: (1) training and inference of the new design, with its records and the command line; (2) the checks, the pass rule and the narrowing rounds, then the development training; (3) the window on the new design; (4) the deletions and the gates rewritten. Each stage has its own plan, reviews and gates. The window comes before the deletions because the deletions remove its only training and inference path. |
| 2 | Driven statistics and group G | Driven generic numbers for tone kinds (sine, triangle) now, as a new version of the generic set, switched off for spontaneous recordings; group G retired with the forced mode (the new numbers read any tone condition; G read one tone only); steps and exponentials read by the learned part alone until later. |
| 3 | The development training that gates the deletions | Asked why it must take an hour or less (the owner's own rule of 5 October for trainings started from the command line; not a technical need), then: keep the hour. From the command line, the card to itself, on the acceptance experiment's design range with recordings of 1 to 10 s, sized from stage 1's measured costs so that it can stop on its patience; judged by the pass rule whether or not it converges, a training cut short reported as such. The owner's first full-size training, from the window, follows the phase. |
| 4 | The statistics' cost inside a pass | Bigger batches, then make the costliest steps cheaper; asked whether the computation could be optimised on the card or moved to the processor, answered by measurement (section 3): the card, with batches sized by frames and one replayable graph a batch shape; not the processor. |
| 5 | Calibration in the pass rule | At each of three designs (spontaneous only: two recordings of 10 s; a typical bench design: the acceptance experiment's two spontaneous and two driven at one tone, 10 s each; the largest: 32 recordings), about 1,000 simulated observations; a pass when no parameter's coverage at 0.5, 0.8, 0.9 or 0.95 lies more than 4 binomial errors under its level (about 0.86 at 0.9); coverage above nominal allowed and reported; the mean coverage error reported. |
| 6 | The readable predictive check in the pass rule | Each recording a predictive p-value per readable statistic; an observation flagged when its smallest p-value, corrected for the number of tests, is below 1 %; a pass when at each design at most 4 of 100 simulated observations of known truth are flagged. Also run on white noise, a pure tone and parameters outside the box, reported and not judged; its figures shown for reading. |
| 7 | The in-distribution warning | Today's two parts and "past the full training range by any amount", a recording flagged by either; the warning names the recording and the number that lies out; a warning, never a stop. Measured before it is built on phase 3's saved recordings with a noisy tone at several noise levels, its false alarms reported. What the box can nearly make is left to the predictive check. |
| 8 | The step check | Sharper, reported: run on the set at the typical bench design; the classifier stopping on a held-out part; each observation's paired log density at the two steps returned with its error; a classifier past chance, or a paired difference beyond 3 errors, comes to the owner before the deletions. |
| 9 | The frame interval | Not a network input (it would never vary in a training). A recording's measured interval drives its drive channel; a recording whose interval differs from the experiment's by more than 1 % is refused, naming the recording; a different camera is a different experiment. |
| 10 | A floor on what was learned | At the spontaneous-only design, the posterior's spread averaged over the 12 parameters no wider than phase 3's hybrid gave from one 10-s recording (0.69 of the prior's); a miss comes to the owner before the deletions; each design's narrowing reported. |
| 11 | The playback (the set encoder, training, records, command line, rounds, the session's calls) | "Looks right, write the spec." |
| 12 | The window before the deletions | Switch after a pass: stage 3 starts only once the development training passes; the window then trains and reads the new design alone, and today's path stays on the command line until stage 4 deletes it. |
| 13 | Today's twelve checks | Retire eight, rebuild four: Calibration, Use of each part of the input, Timing of a short fit and the Card test rebuilt on the new design, beside the new predictive check and step check; the five frequency-response checks go with that mode, and the three identifiability checks until phase 5's identifiability report, both in stage 4. |

## 3. The measurements

- **No kept training exists** (`python -m core artifacts list fit`, read-only, 2 December 09:47: "nothing here yet"), so
  an edit of the named training code orphans nothing today.
- **A row of the new design** holds about 16 recordings (the caps' average) of about 11,000 to 14,400 frames at 1 ms,
  about 20 times a phase-3 row (one recording of 10,000 frames). From phase 3's measured costs inside a pass (the
  generic set 15 ns a frame at its sub-batch of 256, the network's forward and backward 1.55, the kernel about 0.15,
  the reduction 0.26), an hour on the card makes about 1.1 million rows of the full family as the code stands and about
  10 million at recordings of 1 to 10 s with larger batches. Phase 3's fresh-rows hybrid read 12.1 million rows in
  55 minutes and was still improving.
- **The generic set's speed** (`measurements/stats_speed/report.md`, scripts and logs beside it; the card to itself):
  at the trainer's sub-batch of 256 it is bound by the processor that issues its 2,035 launches a batch (24.6 ms wall
  against 6.1 ms of card); 109, 35 and 23 µs a recording at batches of 256, 1,024 and 4,096 at 10,000 frames; the peak
  width's ladder of smoothings 43 to 57 % of the time; one read back to the processor (the ladder's length) and four
  small constant copies stand in the way of a CUDA graph; with those removed and the ladder's length handed in, the
  whole set captured as a graph runs at 24.6 µs a recording at 256 and 21.1 µs at 1,024 (the card's floor for these
  kernels, 1.4 times the network's forward and backward pass), equal bit for bit to the computation as it runs today;
  the width narrowed to the band near its peak runs 2.6 times faster but needs a proof that nothing changes; the
  processor manages at best 537 µs a recording on 12 threads, and slows the card when run beside it.

## 4. Approaches considered

- **The order of the stages.** (a) The window before the deletions (chosen, decision 1): build the new path, move the
  window onto it, then cut today's. (b) The deletions before the window (the prompt's sketch): between the two stages
  the window could neither train nor infer. (c) The window and the deletions as one stage: one review of a very large
  change.
- **Where the new design's code sits** (the session's call, for the owner to check). (a) Beside today's (chosen): new
  modules and new routes in the command-line tool, today's orchestrator, pipeline and stages untouched until stage 4
  removes them; some duplication until then (two kinds of posterior manifest, two training routes), and the deletions
  are clean cuts. (b) Through today's stages, the experiment as a fourth mode beside spontaneous, forced and chi: one
  route, but the 3,250-line orchestrator carries both designs until stage 4, today's path risks computing something
  different, and the deletions cut through shared code.
- **The statistics' cost** (decision 4, section 3). (a) Batches sized by frames and one replayable graph a batch shape
  (chosen). (b) Fused kernels for the whole set: about 12 to 15 µs a recording, the most work and the most risk to the
  bit-for-bit promise. (c) The processor beside the card: at best a twentieth of the card's rate, and it slows the card.
- **The gate** (decision 3). (a) An hour from the command line at recordings of 1 to 10 s (chosen). (b) Longer, the hour
  lifted for it. (c) A training the owner starts from the window after stage 3.
- **The window before the deletions** (decision 12). (a) The window moves onto the new design in stage 3, which starts
  only on a pass, and today's path stays on the command line until stage 4 (chosen): today's window controls are
  removed once. (b) Both paths in the window until stage 4, chosen at step 1: the rule held to the letter, a larger
  stage 3, today's controls removed a stage later.

## 5. The design, by stage

### Stage 1: training and inference of the new design

**A. The design draws.** Each training row draws its own design from the experiment's family (`core/experiments.py`):
the number of spontaneous recordings, of conditions, of recordings at each condition, of components in each (a sum of
components, their kinds by the family's weights, each on an entry point the family lists, each setting from its box,
linear or log), every recording's length from the box of lengths (log-uniform), within the caps, at least one recording;
channels by the family's keep (one channel, always kept, in phase 4). A fixed set, for validation and for the checks, is
fixed by its seed and never stored (the fused design's 6F). Shipped beside the acceptance experiment in
`Resources/Models/hairbundlegatingspring3d/experiments/`, committed: the development experiment (the acceptance family
with lengths of 1 to 10 s) and the three designs of the pass rule as experiments whose recordings are the design
(spontaneous only: two of 10 s; the typical bench design: the acceptance experiment's four; the largest: 32 recordings,
eight spontaneous and 24 driven, at 10 s), each inside the development family.

**B. The set simulation call** (phase 3's trainer's call, extended): a pass's rows, each with up to 32 recordings, each
recording on its row's own clock (the row's stride and step, as phase 3 groups them) and its own length and drive, the
drive evaluated at its frames and returned for the drive channel; prepared once a training (refusals as the recordings
call makes them, the kernel built and test-launched, no fallback); simulated in parts within the memory limit, each part
at its recordings' global places, so that a pass is the same, bit for bit, however memory cuts it; each part reduced on
the card at once (trace, offset, log scale, the chosen sets' numbers, finite or not). How recordings of different
lengths and strides share launches is the builder's (the observation design's one length a recording slot within a
batch, a grid of lengths, or the kernel taking each recording's own length and stride), under three constraints: the
statistics run in batches of one length; launches large enough that the kernel stays a small share of a pass (a launch
of 2,048 recordings leaves the card mostly idle, one of 16,000 fills it); and an observation's recording of any length
inside the box is read at its own length. A kernel change keeps the simulated law, so `fused/1` stays.

**C. The statistic sets.** *The generic set, version 3:* version 2's 47 numbers, unchanged, then 26 driven numbers of a
recording driven by tones: for each tone component (at most two, in order of frequency f), at f, 2f and 3f, the
response's log amplitude there less the drive's log amplitude at f, the response's phase there less k times the
drive's phase at f (k = 1, 2, 3) as its cosine and sine, and a flag, 1 when that multiple lies below the Nyquist limit;
then the drive-response coherence at f (13 numbers a component); every number 0, its flag 0, for a component absent or
of another kind, for a multiple at or past the Nyquist limit, and for a spontaneous recording; the coherence estimated
so that it is defined at every length and frequency the family allows. Checked first and red as phase 3's were:
against an independent float64 reference, and on known answers (a driven linear filter of known
transfer function, a known quadratic nonlinearity's harmonics); batch invariance; float32 against float64; edges (a
drive at or past the Nyquist limit, a component of no amplitude). *Its speed:* sub-batches sized by frames (about 1,000
to 4,000 recordings at 10 s), and one CUDA graph a batch shape, the width ladder's length bucketed to powers of two and
read once, each graph checked bit for bit against the computation run directly; narrowing the width's band only with a
written proof and a test that nothing changes; the processor not used for it. *Today's features* (groups A to F)
computed on every recording as on a spontaneous one; group G not carried. *The module* is split: the registry of sets
apart from the generic set, ready for user-written sets later.

**D. The set encoder.** Each recording's element: phase 3's two learned branches (the trace branch reading two tracks,
the response and the drive, one drive track for each entry point, the drive scaled by the box's largest amplitude and
zero for a spontaneous recording; the spectrogram branch the response), the chosen sets' numbers, the offset and the log
scale (each clipped and standardised by its own scaling, never per slot), the condition's tag (a small network of each
component's kind and settings, summed over the components, so that their order does not matter; empty for a spontaneous
recording) and the recording's log length; an element network maps the join to a vector. The vectors are pooled by
their masked mean and maximum with the log of their count, and a final network gives the representation (the
observation design's part C), at least twice the inferred parameters wide. An empty slot is exactly zero and masked; a
recording that is not finite is masked and counted, its row kept while one recording remains. The frame interval is not
read (decision 9).

**E. The trainer.** Phase 3's flow and recipe (sbi's spline flow of 128 hidden features, 8 transforms, 10 bins; Adam at
1e-3, halved after 5 passes without improvement, stopped after 20, a wall-clock cap), on fresh rows every pass and a
fixed validation set; the training batch sized by its recordings' frames, its count measured at preparation as the
statistics' working memory is; the scaling fitted on the first pass's finite rows. It draws from a prior made by the
prior stage as it stands, the rotation off, over the bounds file's inferred parameters alone (with the force scale the
drives need, declared or derived from the temperature T); a bounds file's Forcing section is not read by the new design.
**Saved after every pass** into a kept record of kind `fit`: the network, the flow, the optimiser, the best state, the
histories and the states of the generators that make the next pass's rows, so that a resume makes the next pass at once and needs no simulation set; a
stopped training stays a record, as today's do; a resume refuses a changed identity or code, by field key. The new
trainer's code is named in a list of its own (today's `fit_state.FIT_CODE` and `FIT_CONSTANTS` are untouched until stage
4). The `CLAUDE.md` lines this makes false (a fit saved "when its rows are in a kept simulation set"; a resume that
"reads the simulation set back first") are proposed with their exact words, for the owner's yes, in the task that makes
them false.

**F. The records.** A posterior of the new design records the experiment's channels, frame interval and design family
(its content, so that editing the file orphans nothing), the statistic sets and their versions, the simulator's version,
the record clock and step, the recipe and seed, and the prior it drew from; the checks of stage 2 write records of their
own that name it, as today's calibrations do, since a record is written once. An observation records each recording:
its file and the file's hash, its condition (spontaneous, or its components and settings), its channel, its measured
frame interval (given by the user with the recording: no file holds one) and its length. Identity: no simulation set
exists (fresh rows); a training's identity is the prior's fingerprint, the family's content, the sets and versions, the
simulator's version, the clock, the step, the recipe and the seed. Loaders refuse a mismatch by field key; today's
records keep their own manifests and loaders until stage 4; old records stay unread.

**G. Inference and the bench checks.** An observation's recordings are checked against the posterior's recorded family
before anything runs: each setting inside its box, each count within its cap, each kind among those drawn, each channel
declared, each length inside the box of lengths and at least what the chosen readers take (more than 512 frames for the
learned part's spectrogram, at least 4 for the generic set), each measured interval (given by the user with each
recording, never filled in from the experiment's) within 1 % of the experiment's; each failure a `Refusal` with its own
field key, naming the recording. Then the posterior is sampled, and the in-distribution warning is read for each
recording.

**H. The command line.** `train` takes the experiment, the statistic sets (by name, whole or in part, the hybrid by
default), the seed and the budget; `infer` takes the posterior and a repeatable recording: a file, its condition and
its measured frame interval (one interval may stand for all); `artifacts` lists and shows the new records. Every flag
maps one to one onto a stage argument; no environment read but the two roots and the two named settings.

**I. Phase 3's parked items, folded in.** `Reduced` in a leaf module, so that no standing test is amended to read it by
its fields; private helpers used across modules made public or moved; `_card_kernel` sharing the recordings call's card
preparation; the strides computed as one tensor operation; the per-row step divided once; the keys salted, so that a
fixed set never shares a training's streams (`set_keys(s)` no longer equals the first `pass_keys` at `s`); the learned
cap's batch tag; the scaling read from its buffers alone; the learning-rate halvings counted only when used; `simulate`'s
`ValueError`s tested; the 60,000-frame card test sized to the card's free memory.

### Stage 2: the checks, the pass rule and the rounds

**A. Calibration at a fixed design.** `sbc` takes a design (an experiment's own recordings) and a posterior of the new
design: about 1,000 observations drawn from the prior and simulated at that design; each parameter's coverage at 0.5,
0.8, 0.9 and 0.95 and its rank histogram; judged by decision 5.

**B. The readable predictive check.** For an observation, the posterior's draws (at least 100 times the observation's
number of tests: 600, 1,200 and 9,600 at the three designs) are simulated at the observation's own design, each
recording with its own condition and length; statistics the posterior never reads are computed for each recording: the
power spectrum at full resolution (averaged periodogram bins), the amplitude histogram, and the increments'
distributions at a few lags. For each recording and each of the three, a discrepancy of the observed against the draws'
mean and spread, and its predictive p-value, one more than the draws whose own discrepancy is at least the observed's,
over one more than the draws; the smallest p-value of an observation, times its number of tests, flags it below 1 %, so
that an observation of a correct posterior is flagged at most 1 % of the time. At the largest design that is about 31
million simulated recordings of 10 s for 100 observations, about a minute of kernel at the fused simulator's measured
rate; the statistics' cost is measured in the stage. Judged by decision 6; its figures (the draws' band against the
observed) drawn for reading.

**C. The in-distribution warning.** Decision 7, for each recording; its thresholds fitted on the validation set; first
measured on phase 3's saved sets with a noisy tone at several noise levels.

**D. The step check.** Decision 8: on the set encoder at the typical bench design; the classifier stopping early on a
held-out part; each observation's paired log density at the step and at half of it, with its error over the test's
batches.

**E. The floor.** Decision 10, computed on the spontaneous-only design's calibration rows, averaged over the twelve
parameters phase 3 inferred, within the same limits; any other parameter (the temperature T of the development box,
which no spontaneous recording informs) reported apart.

**F. Narrowing rounds without the rotation.** A round's region is the parent posterior's highest-density region at the
level chosen, measured along the parent posterior's own principal axes in the latent box coordinates (from its draws),
stored with the round and checked as today's parent's rotation is; the round trains on the prior truncated to it (the
observation design's part D), at the observation's own design: its rows are simulated at that observation's recordings,
its record holds the design, and its posterior reads only observations of that design. The guide's narrowing-round
safety rules kept, reworded where they name the rotation.

**G. The other checks rebuilt** (decision 13). *Use of each part of the input:* the rise in the held-out loss when each
part of an element is replaced by its training mean (the trace branch's response and drive tracks, the spectrogram
branch, each chosen set's numbers, the offset and log scale, the tag, the log length), reported, not judged. *Timing of
a short fit:* one pass of the new trainer timed at the chosen settings, and the training's length estimated from it up
to its cap. *The Card test:* the new design end to end at a small size on the card (a training of a few passes, a
calibration, an inference), a route of its own beside today's `smoke`, which stays until stage 4.

**H. The development training and the verdict.** From the command line, an hour or less, the card to itself, a scratch
store, `PRISM_VRAM_CEILING_GIB` at 6, on the development experiment, from a prior of `master_tier1.txt` (the box the
retrain uses: phase 3's twelve parameters within the same limits, and the temperature T, from which the force scale is
derived) built anew in the scratch store; then calibration at the three designs, the predictive check, the floor, the
step check, the use of each part of the input and the in-distribution check's held-out shares; the verdict, with every
figure and the command that produced it, to the owner. One training at one seed: the pass rule holds one posterior
against fixed lines and compares no two designs; a miss goes to the owner as it is, with the offer of two more seeds. A
failure of any part comes to the owner before anything changes. Stages 3 and 4 start only on a pass.

### Stage 3: the window on the new design

Only on a pass (decision 12): the window then trains and reads the new design alone, and today's path stays on the
command line until stage 4. Step 1 loses "Kind of observation" and the chi rows and gains the experiment picker
(remembered like the bounds file) and the choice of statistic sets; step 5's recordings form becomes a table of
recordings, each a file, its condition and its measured interval (files, kinds and frequencies remembered; every drive
amplitude opens blank, as `CLAUDE.md` requires); the Training step trains the new design, with its kept trainings and
their resume; step 3 loses the Fisher rows and step 6 the rotation row; step 4, Checks, lists the new design's checks
(decision 13: Calibration at a design, with the floor; the predictive check; the step check; Use of each part of the
input; Timing of a short fit; the Card test), the pass rule's two deciding (calibration with the floor, and the
predictive check) and the rest informing; the run's page and the Checks page read the new engine sentences; Records
shows the new records (its Mode and Width columns change). The layouts go through the window redesign's own process.
`CLAUDE.md`'s lines on the remembered selections change on the owner's yes.

### Stage 4: the deletions and the gates

On a pass only, and after listing the kept trainings and asking the owner (an edit of the named training code makes each
unresumable): the chi switch and its modes, `core/SBI/chi.py`, `chi_encoder.py` and `chi_probes.py`, the `CHI_*`
settings, the forced mode and group G, the probe diagnostics and `--chi-k-fixed`, the checks decision 13 retires (the
five of the frequency-response mode: Frequency band, the audit, its comparison with the simulation set, Calibration at
fixed numbers of driven recordings, Drive study; the three of identifiability: of the posterior, what the observations
can pin down, across the prior, until phase 5's identifiability report) and the command-line forms that serve only
them, today's forms of the four rebuilt checks, the rotation, today's embedding, rank-
Gaussianisation and winsorisation, the built-in models (bp, hopf, nadrowski: their branches, classes, labels and
folders), and today's simulator (`core/Solvers/sdeint.py`, `core/Simulator/`, the TorchScript steps), after the prior's
stability screen, the simulated observation, calibration and the diagnostics move to the kernel; the checks then compare
the kernel against a small test reference, the model's closures stepped one step at a time in plain Python. Today's
`FIT_CODE` names go and the new design's list takes its place. The refusal fields that rest on the mode or the features
go or change. The card smoke gate, the diagnostic card's commands and the slow set are rewritten (proposed in stage 4's
plan; `CLAUDE.md`'s lines on the owner's yes; `docs/guide/testing.md` and STATE's gate table together). The guide's pages
that become false are rewritten (the observation design's part H lists them).

## 6. The gates

On each stage's final head: the fast gate in one process, in the background, logged (its time of record); the card
smoke gate with run 5's drill, exactly as `docs/guide/testing.md` gives it until stage 4 rewrites it; the kernel's card
tests alone after a change to the fused simulator's modules; the representation's card tests alone after a change to
its modules; the diagnostic card after a change under `core/diagnostics` that moves tensors; the slow set only if
`git diff --stat 927236fa..HEAD -- core/` reaches what its tests run. New card tests for the new modules are counted by
file in `CLAUDE.md`'s sentence, on the owner's yes, in their stage.

## 7. Constraints carried

Until stage 4 nothing a user can run today computes anything different, but for the window, which moves onto the new
design in stage 3, after a pass (decision 12); `core/Solvers/sdeint.py` and `core/Simulator/` are not edited before
stage 4; nothing in `FIT_CODE` or `FIT_CONSTANTS` changes without the owner's yes. Every knob is an
argument; no public stage mutates its configuration; every pre-spend refusal is a `Refusal` with a field key; nothing
shippable cites this document or the working record. Development trainings an hour or less on the card, from the command
line, the card to themselves, at least three seeds wherever two representations or two designs are compared, nothing
written under `Artifacts/`. A new dependency only on the owner's yes. `CLAUDE.md` changes only on the owner's yes, with
the exact lines, each in its own commit. One pytest process at a time; no source edit while a suite runs.

## 8. Calls made without the owner

- The new design's code beside today's, reached by new routes, today's untouched until stage 4 (section 4).
- The driven generic numbers' list (per tone component, at most two, in order of frequency: log gain, and the phase as
  its cosine and sine, at the frequency and two harmonics, each with a flag; the coherence at the frequency; 26 in all)
  and the set's version 3.
- The development training at one seed, a miss offered two more (stage 2, H).
- The window's deciding checks: the pass rule's two (calibration at a design with the floor, and the predictive
  check); the step check, input use and timing inform. Input use measured by replacing each part with its training mean.
- The Card test's new form a route of its own beside today's `smoke` until stage 4.
- The statistics' speed route from the measurement: sub-batches sized by frames, a graph a batch shape, the width's
  narrowing only with a proof, no processor.
- The drive as a track of the trace branch only, one track an entry point, scaled by the box's largest amplitude; the
  spectrogram branch reads the response.
- The scaling fitted on the first pass, as phase 3 did; the training batch sized by frames.
- The new trainer's code named in a list of its own until stage 4.
- The development experiment and the three designs shipped as experiments; the largest design as 8 spontaneous and 24
  driven recordings of 10 s.
- The predictive check's statistics, its discrepancy and its p-value; its draws at least 100 times an observation's
  number of tests (the 200 first written could not reach the corrected line: an observation of a correct posterior
  at the largest design would have been flagged about 38 % of the time).
- The pass rule's results written as records of their own naming the posterior, as today's calibrations are.
- A narrowing round trained at its observation's own design.
- The development training's box `master_tier1.txt`, the one the retrain uses; the floor over phase 3's twelve
  parameters, the temperature reported apart.
- Each recording's measured frame interval given by the user with the recording (no file holds one), never filled in
  from the experiment's.
- The refusals of recordings too short for their readers; the 1 % interval tolerance named per recording.
- Phase 3's parked items (section 5, stage 1, I), the keys' salt among them.

## 9. Left to the builder

How recordings of different lengths and strides share launches (section 5, stage 1, B); the element, tag and final
networks' sizes and the representation's width; the pass size and the validation set's size; the frames budget of a
training batch and of a statistics sub-batch; the bucketing of the graphs; the driven numbers' exact reference signals;
the predictive check's bins and lags; the round region's exact construction from the parent's draws; the window's
layouts, through the redesign's own process.
