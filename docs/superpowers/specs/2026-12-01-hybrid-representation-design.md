# The hybrid representation on one spontaneous recording: design

**Date:** 1 December 2026. **Status:** approved by the owner on 1 December 2026 ("Yes, approve"), after one builder
check whose two corrections are folded in (section 5). Written in the session started from
`docs/superpowers/prompts/2026-11-30-observation-design-phase-3.md`, read against HEAD `c243edf9`. The authority
stays with the observation design (`2026-11-23-observations-as-data-design.md`, part D and section 6's phase 3) as
the fused simulator's design (`2026-11-27-fused-simulator-design.md`, 6F) amends it; this document settles what
those leave to phase 3's session and to the owner, and records the owner's two amendments of 1 December (section 2,
decisions 5 and 6).

## 1. Intent

Phase 3 builds and judges the representation of one recording: the learned encoder made stronger (two branches),
joined with a block of generic statistics computed the same way for any model, both read by the posterior and trained
end to end with it, on the typed 3D model, on rows the fused simulator makes. It is judged as M2 judged the 41
features, against M2's recorded numbers. Two checks are new: halving the fine step leaves the representation's
distribution unchanged, and an observation unlike the training rows is flagged.

What the posterior reads becomes a **choice** (the owner, 1 December): named statistic sets that plug in the same
way — the learned part, the generic statistics, today's hand-made features, and later a user's own — so that whoever
finds a model better served by other statistics can choose them, while the learned representation stays available.
The hybrid (the learned part and the generic statistics) is the default.

**Non-goals here:** sets of recordings, drives, several channels, records and manifests, checkpoints and resume, any
front end, user-written statistics (phase 4, phase 5, or later). **Anti-goals:** a comparison that flatters the new
design (fresh simulations the features never had, a score read on rows the features did not face); a representation
that reads the simulator's step instead of the cell; a statistic computed wrong and never noticed; a statistic
written for one model reaching the posterior by default (it may only by a user's choice: the owner's amendment of the
observation design's anti-goal).

Nothing a user can run today computes anything different: no front end reaches the new modules;
`core/Solvers/sdeint.py`, `core/Simulator/` and every name in `fit_state.FIT_CODE` and `FIT_CONSTANTS` are left as they
are (no edit is needed: the new modules are new, today's features are computed by calling today's code, and the flow
is built from sbi's own builder, as M2 built it).

## 2. The owner's decisions (1 December 2026)

Put in two dialogs, each with a recommendation; each answer was the recommendation. Decision 5 is the owner's own
idea, raised before the spec was checked.

| # | Question | Answer |
|---|---|---|
| 1 | Like for like at M2's size | The bar is judged on a **fixed set**: M2's 87,914 training parameter rows, each simulated once by the typed model under a fixed seed (the same recordings every pass, as the features had). Beside it, a **fresh-rows** training, reported and not judged: 87,914 new draws from the prior M2 drew from, simulated anew every pass, as phase 4's trainings will run. "At M2's size" is 87,914 training rows a pass in both. |
| 2 | The pass rule, fixed before any training | The hybrid passes if its held-out log density, averaged over three seeds, is at least **−12.54** nats: the 41 features' two-seed average (−12.24) less their seed-to-seed difference (0.30). Beside it, the paired gap on M2's own kept test recordings, row by row against the features' recorded scores. |
| 3 | Seeds | Three each for the hybrid and for the learned-only network on the fixed set; one for the fresh-rows hybrid. |
| 4 | The trainer's simulation call | A new call for training beside phase 2's `simulate_recordings`, which keeps its job (an observation's recordings, a check) and takes its carried fixes. |
| 5 | What the posterior reads | A choice of named, versioned statistic sets plugging in the same way: the learned part (it can be switched off), the generic statistics, today's features (groups A to F, or any of them one by one, the groups as shortcuts); the hybrid the default. Phase 4 carries today's features into the new design instead of deleting them. **User-written statistics** come later, as a piece of their own after the observation design's phases; whether as Python files beside the model or as a small statistics language compiled like typed models is decided then. |
| 6 | Today's features through the new trainer | Yes, as a control: groups A to F on the fixed set, three seeds, reported beside the bar (decision 5 of the observation design said they are trained once; the owner chose this check of their carry-over). |
| 7 | The generic set's speed, over its budget at every length once built (12.2, 18.5 and 95.8 µs a recording at 1,000, 10,000 and 60,000 frames, against the encoder's forward pass of about 1, 10 and 60) | Asked during the build, with a recommendation; the answer was the recommendation: **keep all 47**, the speed accepted as measured and reported in the comparison; the budget below is no longer a requirement. Version 2 of the set (the final review's fix of the peak's width) runs at 25.0, 32.8 and 142.0 µs a recording, reported likewise. |

## 3. Approaches considered

- **The comparison.** (a) The bar on a fixed set, fresh rows beside it (chosen): like for like with the features,
  which saw each recording once and every pass. (b) The bar on fresh rows: the new design's own regime, but new
  simulations every pass are information the features never had. (c) Fresh rows as M2's same parameters re-simulated:
  isolates new noise, further from phase 4's training.
- **The trainer's call.** (a) A new call (chosen): checked, built and test-launched once a training; each pass
  simulated in parts within the memory limit, the same however cut; no second copy kept. (b) Extending
  `simulate_recordings`: one call for two jobs, but every pass would re-run its checks and test launch, and its
  per-recording copies hold about twice the kernel's output.
- **What the posterior reads.** (a) The hybrid alone, fixed (the observation design). (b) A choice of statistic sets
  with the hybrid as default (chosen, the owner's idea): the same network and trainer, any set plugging in. For a
  user's own statistics, later: (i) Python files beside the model, quick and flexible, which PRISM can check only
  automatically (finite, fixed width, a batch equal to its rows one at a time, unchanged by an offset or a scale,
  within the time budget) and not guarantee; (ii) a small statistics language of checked building blocks compiled for
  the card, as typed models are, safe and fast but a phase of its own. Not decided here.

## 4. The design

### A. Statistic sets (a new module)

A **statistic set** has a name, a version (raised by hand when what it computes changes, as `SIMULATOR_VERSION` is), the
names of its numbers, and a function of a batch of one channel's recordings (the recordings in the channel's units, the
frame interval) giving `(recordings, width)` float32, its validity flags among its numbers; a recording that is not
finite gives a row of NaN, which the trainer drops and counts. A choice is a list of sets, each whole or a subset of its
numbers by name (a flag comes with the numbers it marks); the names and versions chosen are what a posterior will record
(phase 4). Two sets ship in phase 3:

**The generic statistics** (`generic`, version 2 since the build's final review: version 1 read the main peak's width
at a fixed few-bin smoothing, which measured the smoothing rather than the line): for one channel and no drive, 47
numbers a recording, from the
recording standardised by its own mean and standard deviation (handed over separately, so every number is unchanged by
an offset or a scale), with `N` frames. Frequencies are in cycles a frame, so every edge is fixed for any model; lags are
in frames.

| Group | Statistics | Count |
|---|---|---|
| Spectrum | the log fraction of the power (DC excluded) in 12 bands log-spaced from 1e-3 to 0.5 cycles a frame | 12 |
| Main peak | its log frequency from the spectrum smoothed over a few bins (DC and the lowest two bins excluded), and its log relative half-power width read at the smoothing that resolves the line (version 2); a flag, 1 when the peak is clear (its smoothed power a set factor above the spectrum's median around it), else 0 | 3 |
| Roll-off | the slope of log power against log frequency from 0.05 to 0.5 cycles a frame | 1 |
| Autocorrelation | at lags 1, 2, 4, …, 128 frames, normalised by lag 0 (not circular: zero-padded to 2N) | 8 |
| Amplitude | Hermite (Gram-Charlier) coefficients 3 to 6, `E[He_k(z)] / k!`; the quantiles at 0.05, 0.25, 0.5, 0.75, 0.95 | 9 |
| Around the peak | after a band-pass around the main peak, from the analytic signal: the envelope's coefficient of variation; the instantaneous frequency's spread over the peak frequency; the phase-diffusion rate over the peak frequency; the envelope-frequency correlation. Set to 0 when the peak flag is 0 | 4 |
| Shape | time irreversibility, the skew of increments at lags 1, 4, 16; the excess kurtosis of increments at the same lags; the squared bicoherence of the main peak with itself (0 when the peak flag is 0), and its mean over a fixed set of frequency pairs across the spectrum; the coefficient of variation of the intervals between upward crossings of the mean, with a flag, 1 when there are three or more | 10 |

*Computation* (the owner's requirement at the observation design's approval): batched on the card in float32 over
recordings, no Python loop over rows or frames; one real FFT of each recording zero-padded to 2N feeds the spectrum,
the autocorrelation (Wiener-Khinchin), the band-pass and the analytic signal (one inverse FFT of the band-passed
one-sided transform) and the bicoherence (averaged over a small band of neighbouring bins at a fixed set of pairs). A
constant recording gives finite numbers with both flags 0. Computed with each pass's rows, never stored (the fused
design's 6F).

*Budget:* no more per recording than the hybrid's own encoder's forward pass at the same length and batch (1,024
recordings, as M1 measured), measured at 1,000, 10,000 and 60,000 frames and recorded with the phase's gates; a
statistic over it is made cheaper or cut before it ships, and the owner told. (Missed at every length once built; the
owner's decision 7 keeps all 47 and reports the speed instead.)

*Checks, written first and red* (the observation design's list, for one channel and no drive): each statistic against
an independent float64 computation in numpy or scipy (a direct sum where the module uses an FFT, `scipy.signal.hilbert`
for the analytic signal, `numpy.quantile`, `numpy.polynomial.hermite_e`), and against known answers: white noise and an
Ornstein-Uhlenbeck process (spectrum and autocorrelation); a noisy sinusoid with phase diffusion (peak frequency and
width, envelope, phase diffusion); Gaussian samples (Hermite coefficients within their sampling error) and a
distribution of known skew; a time-reversible signal against an irreversible one; filtered noise against a
quadratically phase-coupled signal (bicoherence). Properties: offset and scale invariance; a stationary recording's
start; one batch equal to its rows one at a time; float32 within a stated tolerance of float64. Edges: a constant
recording, a non-finite one, the shortest (1,000 frames), no spectral peak (the flags 0). The reader is told to check
each formula against its reference.

**Today's features** (`features`, version 1, today's `statistics.FEATURE_SET_VERSION`): groups A to F, 30 features, and
their 8 validity flags, computed by calling today's code (`summaries.gen_stats` on a spontaneous recording, which
appends the flags as today's training has them) on the recording in the channel's units at the frame interval in the
cell's time unit, as today's training computes them; nothing of it edited. Group G, the response to one tone, waits for phase 4's drives,
where it fits a one-tone condition only. Checked: on the same recording, the set gives today's numbers bit for bit; a
subset by name brings its flags. Its speed is measured and reported beside the generic set's, not held to that budget
(today's code, carried as it is: about 80 µs a recording at 10,000 frames on M2's data).

### B. The trainer's simulation call (a new module)

Prepared once a training: the experiment's refusals as `simulate_recordings` makes them, the kernel built and
test-launched, **no fallback** (a card that cannot build or test-launch its kernel refuses the training before it starts,
the fused design's decision 9). Then each pass's rows are simulated in **parts**, each part's **whole** peak (the
kernel's output, the copy of each recording out of the frame-major output, and the statistics' working memory) counted
against the budget the kernel's own check reads (the memory limit within it), and each part launched at its rows'
global place, so that a set is the same, bit for bit, however it is cut. Each part is reduced at once on the card to
what the trainer reads: each recording's standardised trace, its offset and log scale, the chosen sets' numbers, and
whether it is finite; then its kernel output is let go. A pass's inputs are held in pinned processor memory (3.5 GB at
M2's size; the machine has 63 GB) and moved to the card a minibatch at a time, so the card holds the network, one
minibatch and one part. A key and a measurement-noise seed are drawn for each pass from a generator of the training's
own, seeded by its seed, so passes differ and a training is reproducible; a fixed set takes its key and noise seed from
its own seed. Final states are returned (the kernel writes them; nothing in phase 3 reads them). An out-of-memory error
at any point, the test launch included, reaches the caller as an out-of-memory error, never as a failure of the card.

**Each row runs exactly its own clock.** A pass's rows are ordered, stably, by the stride their own time scale needs
(the record clock's whole number of fine steps a frame), and each row's global index is its place in that order. Rows
of one stride share a launch's clock (`clock.rows_clock`: one stride, a step a row), so every row runs the clock it
would run alone (`clock.frame_clock` at its own time scale), with no wasted steps; parts for memory are cut within a
stride, each at its global place, so that no cut (another free-memory reading, a halving) changes a number. The fixed
set so keeps M2's own clocks (each of M2's batches of 256 rows at one time scale needs one stride), and fresh rows,
drawn one by one, take theirs.

*Carried from phase 2, fixed in this task:* `simulate_recordings`' module and function docstrings say an out-of-memory
error from a launch reaches the caller as it is; the double-precision scan's message says "1 line"; a card whose
free-memory reading fails is taken as a card that cannot run its kernel (so a small job falls back to the processor's
copy rather than meeting a 1 GiB budget first); an out-of-memory error in the card's two-row test launch is raised as an
out-of-memory error, not taken as the card's failure; and the source scan of `.simulate(` calls in
`tests/test_user_sbi.py` is narrowed to today's simulator, since the kernels' calls count their own memory and take no
plan.

### C. The network (a new module)

Per recording: its standardised trace; its offset and log scale; the chosen sets' numbers. The learned part, when
chosen: two branches over the trace, each pooled by its mean and maximum over time: strided one-dimensional
convolutions (M2's raw-trace encoder: widths 16, 32, 64, 64, 64, 64, kernel 9, stride 4) and convolutions over the
log-magnitude spectrogram (M2's: windows of 1,024 frames, about 1 Hz apart at 1 kHz, hop 256; widths 128, 64, 64). The
learned codes, the chosen sets' numbers and the offset and log scale are joined and mapped by a small network to the
representation, 32 wide (at least twice the 12 inferred parameters). Every chosen set's numbers and the offset and log
scale are clipped at the 0.1 and 99.9 percentiles of the training rows (the fixed set's own, or the first pass's for
fresh rows) and standardised by them, those numbers frozen in the network; today's rank-Gaussianisation and
winsorisation, which read the old way, are not used. A choice holds at least one part. The drive channel, the log length
and the frame interval come with phase 4's set encoder (every recording here is 10 s at 1 ms).

### D. The trainer and its evaluation (a new module)

The flow and coordinates are M2's: sbi's NSF (128 hidden, 8 transforms, 10 bins) through `posterior_nn` with the
network as its embedding, on the latent box coordinates z-scored by constants the caller gives (M2's, from its training
rows, so every score is in M2's coordinates). The recipe is part D's: Adam at 1e-3, the learning rate halved after 5
epochs without improvement, early stopping after 20 epochs without improvement (the best state kept), batch 2,048,
gradients clipped at 5, a wall-clock cap (an argument; 55 minutes for the comparison) whose stop is reported as such.
Validation reads a fixed set. Every knob is an argument; nothing is written anywhere.

The evaluation is M2's: the held-out log density per row (less the z-scoring's log spread), its mean and its error over
test batches; coverage at 0.5, 0.8, 0.9 and 0.95 per parameter from 500 posterior draws on every fifth test row; each
parameter's narrowing.

**The step check.** The same parameter rows simulated at the clock's step and at half of it (every fine step halved,
the settling's too), each under its own seed; the trained representation of both; a classifier two-sample test (a small
network told to tell them apart, trained on half and scored on the other half, both ways). It passes at chance: an
accuracy within three binomial errors of 0.5. Beside it, the held-out log density at the halved step against the
clock's step, on the same parameters.

**The in-distribution check** (part D's), in two parts, each threshold the 99.9th percentile of its score over the
validation rows. *The representation:* its mean and covariance over the training rows, and the squared Mahalanobis
distance of any recording's representation. *Its inputs:* how far a recording's inputs (the chosen sets' numbers, its
offset and log scale) lie beyond the training rows' 0.1 to 99.9 percentile range, each in units of that range's width,
the largest of them; the clipping hides such a recording from the representation, so this part catches it (an
amplitude outside the box, which only the offset and log scale carry). Reported: the share of held-out simulated rows
past each threshold, against 0.1 % and three binomial errors above it; and the shares past them among recordings built
to be unlike the training rows: white noise; a pure tone; the typed model at twice the box's longest time scale; the
typed model with k, and with f_max, beyond its box; the typed model with x_scale beyond its box (for the inputs' part).
A frame interval unlike the training's is phase 4's: no input here reads it. These are reported with the comparison's
results, a share far above its expectation or an unlike kind unflagged among them; neither stops the comparison.

### E. The comparison (the workspace, writing no repository file)

On the card, each training an hour or less with the card to itself, from the command line, a scratch store, the memory
limit at 6 GiB (`PRISM_VRAM_CEILING_GIB`), nothing under `Artifacts/`. M2's material is read where it is and never moved.

- **Rows.** M2's training (87,914), validation (9,199) and test (5,108) parameter rows, in M2's latent coordinates and
  M2's split, mapped by name into the typed model's parameters and simulated by the typed model, each set under its
  own fixed seed; a recording that is not finite drops its row, counted (M2 dropped 179 of 102,400). Fresh rows: each
  pass draws 87,914 rows from M2's prior as M2's generator drew them (its time-scale draw and filter at 10 s), one by
  one.
- **Trainings** (ten): on the fixed set, the hybrid, the learned-only network and today's features (groups A to F),
  each at seeds 0, 1 and 2; the fresh-rows hybrid at seed 0.
- **Judged:** the bar on the typed model's test rows (section 2). **Reported beside it:** the learned-only score; the
  features' score through the new trainer, against M2's recorded −12.09 and −12.39; the fresh-rows score; the paired gap
  of each fixed-set network on M2's own kept test recordings against the features' recorded scores, row by row;
  coverage and narrowing beside M2's table; the step check on every fixed-set network, the in-distribution check on each
  fixed-set hybrid; the sets' speeds against the budget; what a pass costs (simulation and statistics against the
  network's pass). A missed bar, or a failed check, comes to the owner before anything changes.

### F. What phase 4 inherits

Today's features (groups A to F) are carried into the new design, not deleted with chi; group G is decided with the
drives. The choice of sets reaches the window and the command line, and the names and versions of the sets a posterior
read go in its records. User-written statistics are not phase 4's (decision 5).

### G. The guide and `CLAUDE.md`

The guide's pages describe what lands: `architecture.md` (the new modules), `science.md` (the comparison, the
statistic sets and their references), `testing.md` (the new suites, their card tests, the sets' speed figures),
`rules-and-traps.md` (a guard line for each new rule, with its test). `CLAUDE.md`: no line becomes false in phase 3 (its
trainer keeps no partial training, resumes nothing and is reached by no front end; the lines on saving and resuming a
fit change in phase 4). Its sentence that counts the gpu-marked tests by file gains the new files: proposed with the
exact lines for the owner's yes, in its own commit, once the counts are known.

### H. The gates

On the final head: the fast gate in one process (its time of record); the card smoke gate with run 5's drill (the new
modules move tensors); the kernel's card tests alone (the task that touches the fused simulator's modules); no
diagnostic card (nothing under `core/diagnostics` changes); the slow set only if `git diff --stat c243edf9..HEAD --
core/` reaches what its tests run.

## 5. Calls made without the owner

- The generic set's list for one channel and no drive, its 47 numbers and their definitions (frequencies in cycles a
  frame, lags in frames, the peak's flag gating the band-passed group and the peak's bicoherence, the crossings' flag).
- A set's form: a name, a hand-raised version, its numbers' names, a function of a batch of recordings; a subset by
  name, a flag with what it marks; today's features computed by calling today's code, group G left to phase 4.
- The budget measured against phase 3's own encoder's forward pass at a batch of 1,024; today's features measured and
  reported, not held to it.
- Every row on its own clock: a pass's rows ordered by the stride their time scale needs, rows of one stride sharing a
  launch, memory parts cut within a stride at their global places (the builder check's correction of the first
  draft's sorting by time scale, which a cut for memory would have changed); the fixed set so keeps M2's clocks.
- A pass's inputs in pinned processor memory, moved to the card a minibatch at a time.
- M2's encoders kept as the two branches (the strength is the second branch and the statistics, not wider layers); the
  representation 32 wide for every choice; every set clipped at the 0.1 and 99.9 percentiles and standardised, today's
  rank-Gaussianisation not used; the drive channel, log length and frame interval left to phase 4.
- The recipe's exact numbers (halving after 5 epochs, stopping after 20, a 55-minute cap).
- The step check as a classifier two-sample test, passing within three binomial errors of chance, run on every
  fixed-set network.
- The in-distribution check in two parts (the representation's Mahalanobis distance, and its inputs' excursion beyond
  the training rows' range, which the clipping would otherwise hide), each threshold at the validation rows' 99.9th
  percentile; held-out rows judged against 0.1 % and three binomial errors; six unlike kinds, each built to be unlike
  (the builder check found that a relabelled frame interval and an amplitude outside the box alone would pass by
  construction); the frame interval left to phase 4. Reported, never a stop.
- The paired gap on M2's kept test recordings, scored as a report, not as the bar.
- No `CLAUDE.md` edit but the gpu-count sentence.

## 6. Left to the builder

The modules' names and boundaries; the band edges' exact placement, the peak's smoothing and clarity factor, the
band-pass's shape, the bicoherence's pairs and averaging band, within the definitions above; how a choice is written
(the sets' names, a subset's names, the groups as shortcuts); the classifier's size; how a part's peak is counted; the
small network's sizes after the join.
