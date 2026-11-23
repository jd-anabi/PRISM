# Observations as data: design

**Date:** 23 November 2026. **Status:** approved by the owner on 23 November 2026 ("Yes, it's
approved"), with one requirement added at approval: part D, "Their computation". Written in the observation design
session from `docs/superpowers/prompts/2026-11-20-observation-design.md`, read against HEAD `526cbd11`
(code equal to `f810224e`). The facts it rests on are in the untracked workspace
`.superpowers/sdd/2026-11-20-observation-design/` (`facts-verified.md`, `inventory.md`); the
measurements and their scripts in its `measurements/`.

## 1. Intent

The owner's words:

- "PRISM is just going to be a software for parameter fitting."
- "PRISM will eventually be rewritten such that it works for user-typed models, and some of those
  models might not have forcing (or noise)."
- "you choose which variables are observables, and which are latent, to then see which parameters (or
  parameter combinations) are constrained by which sets of data, to then make a quantitative claim
  about which variables in whichever model you are working with, are needed to identify every (or
  some subset) [of] parameters"
- "I don't want 41 handcrafted features, I want a neural network to learn the lower-dimensional
  representation."

Three things are fixed in code today: the recorded quantity is the model's first variable; one
observation is spontaneous, forced or chi; the posterior reads 41 features written for an oscillating
bundle. This design replaces all three, and typed models become the only kind of model.

**Goals.**
1. The recorded quantities are chosen. Each is a channel: a variable or an expression, with its own
   scale and measurement noise. Every variable no channel reads is latent.
2. One observation is n spontaneous recordings and, for each drive condition i, m_i driven recordings.
   Chi and forced mode are deleted, not kept as presets.
3. No statistic written for one model in what the posterior reads: a network learns the representation,
   beside generic statistics computed the same way for any model (the hybrid, decision 4).
4. PRISM says, with numbers, which parameters and combinations each design constrains, and so which
   channels and recordings are needed for which parameters.
5. All of it for typed models, including a model with no drive and a model with no noise.

**Non-goals, now.** Per-recording changes to the model (a fibre's load, a drifting cell) and nuisance
parameters: later, with room left in the formats. Factorised methods. Reading old records. Hopf and BP.
Per-channel sampling rates (one frame interval per experiment, room left).

**Anti-goals: failures even if it runs.**
- A representation that keys on what the simulator gets wrong about a real recording, and a posterior
  that answers it with confidence.
- Anything that takes the cell's own frequency for granted (chi's frame was that frequency).
- A statistic written for one model reaching the posterior: the generic statistics the posterior reads
  are computed the same way for any model and any channel, and the predictive check uses separate ones.
- Building the last stage's held parts twice.

## 2. The owner's decisions

Answered on 23 November 2026, each put with a recommendation.

| # | Question | Answer |
|---|---|---|
| 2 | Run today's full-size chi training before the design lands? | No. |
| 3 | Old records (one prior, two chi checks)? | Left on disk, unread. |
| 5 | Train the 41 features once as a yardstick? | Yes, once, at the spike's size, as scratch. |
| 7 | What names a drive condition, and how does training draw drives? | The whole drive (kind, frequency or onset, amplitude, driven variable). Kinds are chosen per condition and may be combined (a condition may sum components); the model says only where a drive enters. Training draws every drive setting from a fixed box in physical units. |
| 8 | Where does the experiment's description live? | In a separate experiment file (not the recommendation, which was the model file). |
| 9 | The rotation and the narrowing rounds, with no fixed features? | The rotation is dropped; a round's region comes from the parent posterior. |
| 10 | Readable generic statistics? | Allowed for checks and diagnostics only, never fed to the posterior; they also allow a rough report before training. |
| 11 | Measurement noise? | In the description now, default zero. |
| 12 | Per-recording changes and nuisance parameters? | Later, with room left. |
| 13 | NPE with a set encoder, or a factorised method? | One posterior over the set. |
| 14 | The grammar? | All four: named intermediate expressions, the force as a symbol, derived scales as expressions, the version bump. |
| 15 | The built-in models? | Retired when chi goes. Only the 3D model is typed; Hopf and BP go. |
| — | The redesign's last stage? | Hold Your own models, Help and the engine's sentences until this lands; the rest goes ahead. |
| — | The 16 November simulator prompt? | The owner pasted it; it is rewritten from the original. |
| 1 | The order of building | The simulator rewrite after phase 1, as the prompt proposed, so it comes before any training of the new design (the recommendation was to put it last). |
| 6 | What a training reads | In the owner's words: "wait for the simulator rewrite and then still have a kept set that can be extended later". A kept set of traces, simulated by the new simulator, read on every pass, extended later, as today's simulation sets are. Fresh simulations on every pass stay out unless the simulator's spike makes them cheap and the owner asks. |
| 7 (rest) | The caps | Larger: up to 32 recordings an observation (read as 0 to 8 spontaneous, 0 to 12 conditions, 1 to 6 recordings at each, 1 or 2 components a condition; this reading is the session's). |
| — | What gates the deletions of phase 4? | Delete once a development-size training of the new design passes calibration at the stated designs (the recommendation was a full-size training from the window first). |
| — | The 3D model's drive boxes | The user types the bounds (in the experiment file). The experiment shipped for the tests and gates uses today's forced box from `Resources/Bounds/nadrowski/master.txt` (2.26-226 Hz, 0.1-6 pN, both log; the session's call). |
| — | What decides a pass | As proposed: calibration at each stated design, and the readable predictive check on the observation; the report, the timing and the in-distribution check are shown but do not decide. |
| — | What comes after this session | The uv switch, then phase 0 and the phases in order; the last stage's unheld small tasks ride along with the phase that touches the same screen. |
| 4 | The representation's training objective | The posterior's own loss, end to end (M2: reconstruction trails it by 4.3 nats). After M2 the owner chose the hybrid: the learned encoder, made stronger, plus generic statistics computed the same way for any model, both read by the posterior. |
| 10 (revised) | Readable statistics | First "for checks only"; revised by the hybrid: generic statistics are also read by the posterior. The predictive check uses separate, higher-resolution statistics (the session's call). |
| — | The typed 3D model's name | `HairBundleGatingSpring3D` (24 characters, the store's limit; stored upper-case, as every model is). |

## 3. The measurements

All scratch, in the workspace's `measurements/`, on the RTX 5070 Ti, from commands run in the session.

**M1, the arithmetic of traces** (`python m1_arithmetic.py`). Training draws the time scale and the
recording length log-uniformly per batch and keeps a batch only if its fine steps are at most 300,000.
For the 3D model's box, 85 % of candidates pass. Kept recordings have 11,038 frames on average (median
5,685; 5th-95th percentile 1,189-41,131) and 71,457 fine steps. One recording is 43.1 KiB in float32,
21.6 KiB in float16.

| Recordings a row | Full set (20.5 M rows), float16 | Rows the free disk (1.48 TB) holds, float16 |
|---|---|---|
| 1 | 0.45 TB | 66.9 M |
| 8 (chi's average) | 3.62 TB | 8.4 M |
| 13 | 5.88 TB | 5.1 M |

Chi simulates 8 full-length recordings a row (its lock-in reads only a prefix of a shorter probe,
6.83 lengths on average). A full-size set of traces cannot be kept; a set of a few million rows can.

**M1, the network's speed** (`python m1_encoders.py`, 30 s of the card). One forward and one backward
pass, per recording, two input channels, batch 1,024, float32:

| Frames | Strided convolutions | Spectrogram + convolutions | Patch transformer |
|---|---|---|---|
| 1,000 | 2.5 µs | 1.9 µs | 4.3 µs |
| 10,000 | 10.5 µs | 7.4 µs | 23.3 µs |
| 60,000 | 60.5 µs | 44.9 µs | 297 µs |

The convolutional encoders are linear in length, about 1 µs per 1,000 frames; bfloat16 saves up to a
third at long lengths. At the mean recording (11,000 frames) a row of 8 recordings costs about 90 µs a
pass, against about 180 µs a row for today's whole fit (62 minutes an epoch over 20.5 M rows,
measured in October). The network over raw traces is not the bottleneck.

**Today's simulator, for comparison** (`python m2_data.py 400`, the training's own generator). A
10-second spontaneous recording of the 3D model costs 5.3 ms at batch 256 on the corrected step, about
50 ns per fine step per row; the batch was chosen small to draw 400 time scales, and a batch of 2,048
is several times cheaper per row. The guide's estimate for the full-size chi set is about 46 card hours.

**M2, the representation spike** (`python m2_data.py 400`, then `python m2_train.py`): the 3D model,
one spontaneous recording of 10 s, 102,400 rows simulated by the training's own generator with the
traces kept (the kept traces reproduce the generator's feature rows exactly, checked on every 50th
batch). Three representations feed the same flow (the repository's NSF settings) in the same
coordinates, trained on the same rows, judged on the same 20 held-out batches (time scales training
never drew): an encoder trained by the posterior's own loss; the same encoder trained to reconstruct
the trace, then frozen; today's 41 features through today's embedding network. Two seeds each, and a
quarter-size run of two of them. The code was reviewed before its numbers were used (two findings
fixed: the calibration rows spread over every test batch, and an equal stopping rule for every arm).

Results (`python m2_report.py`; 87,914 training rows, 5,108 test rows in 20 batches; 179 rows, 0.17 %,
dropped from every arm alike because their trace diverged while their feature rows stayed finite).
Held-out log posterior density in the latent box coordinates, higher is better, with its error over
test batches; all arms stopped on their own patience rule, none on a time cap:

| Representation | Seed | Training rows | Held-out log density | Mean coverage error | Minutes |
|---|---|---|---|---|---|
| 41 features (yardstick) | 0 | 87,914 | −12.09 ± 0.22 | 0.015 | 5.0 |
| 41 features (yardstick) | 1 | 87,914 | −12.39 ± 0.20 | 0.012 | 5.0 |
| Learned, posterior's loss, raw trace | 0 | 87,914 | −13.84 ± 0.19 | 0.011 | 13.2 |
| Learned, posterior's loss, raw trace | 1 | 87,914 | −15.45 ± 0.19 | 0.009 | 8.0 |
| Learned, posterior's loss, spectrogram | 0 | 87,914 | −15.07 ± 0.17 | 0.011 | 5.8 |
| Learned, reconstruction (autoencoder) | 0 | 87,914 | −18.13 ± 0.14 | 0.009 | 10.9 |
| 41 features | 0 | 21,977 | −15.02 ± 0.22 | 0.011 | 2.0 |
| Learned, posterior's loss, raw trace | 0 | 21,977 | −18.65 ± 0.21 | 0.009 | 2.3 |

Paired on the same test rows: the raw-trace encoder trails the features by 1.75 ± 0.05 and 3.06 ± 0.05
nats (seeds pooled 2.40 ± 0.04), the spectrogram encoder by 2.98 ± 0.10, the autoencoder by 6.04 ± 0.10,
and at a quarter of the rows the raw-trace encoder by 3.62 ± 0.11. Four times the rows gains the
features 2.93 ± 0.06 nats and the raw-trace encoder 4.81 ± 0.08. Seed to seed, the features move by
0.30 ± 0.04 and the raw-trace encoder by 1.61 ± 0.05. Every arm is calibrated (mean coverage error 0.009
to 0.015; no parameter below 0.884 at 90 %). The posterior's spread over the prior's, seeds averaged:

| | k | lam | f_max | tau | tau_c | s | delta_E | beta | n | temp | x_scale | t_scale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 41 features | 0.54 | 0.70 | 0.76 | 0.79 | 0.94 | 0.46 | 0.99 | 0.74 | 0.80 | 0.93 | 0.62 | 0.44 |
| Raw trace | 0.67 | 0.80 | 0.89 | 0.95 | 1.00 | 0.49 | 1.00 | 0.82 | 0.92 | 0.92 | 0.72 | 0.49 |
| Spectrogram | 0.60 | 0.76 | 0.91 | 0.92 | 0.97 | 0.67 | 1.00 | 0.79 | 0.85 | 0.91 | 0.66 | 0.46 |
| Autoencoder | 0.78 | 0.86 | 0.93 | 0.96 | 0.99 | 0.63 | 0.99 | 0.87 | 0.95 | 0.95 | 0.75 | 0.63 |

What it says:
- **The posterior's own loss beats reconstruction** by 4.3 nats on the same encoder: decision 4 is the
  posterior's loss, and the autoencoder is dropped.
- **At this size the hand features still lead**, by 1.75 to 3.06 nats, most on the parameters that act
  through the spectrum's shape (n, tau, f_max, lam, k, beta). Neither the features nor a network
  constrains delta_E, and tau_c and temp barely move.
- **The learned encoder gains more from data** (4.8 against 2.9 nats per fourfold), so its gap shrinks
  with the training set; from two sizes and one seed this is a lead, not a measurement.
- **The two inputs see different things:** the spectrogram recovers k, lam, beta and n and loses s and
  f_max, which depend on the waveform's shape and its phase. A two-branch encoder takes both.
- **Its training is unsteady:** 1.6 nats between seeds, where the features move 0.3. A steadier recipe
  (a decaying learning rate, longer patience) comes before any comparison is trusted.
- **What limits telling representations apart is the training, not the test set.** The paired test
  error is about 0.05 nats at full size and 0.11 at a quarter, but the learned encoder moves 1.6 nats
  between seeds. The features lead in both seeds, so that conclusion holds at 88,000 rows; a gap
  smaller than about two nats needs more seeds or the steadier recipe before it can be called, at any
  size M2 tried.

Spike settings that differ from production, and why: the recording length pinned at 10 s (training
draws 1-60 s); simulation in batches of 256 to draw 400 time scales; training at batch 2,048 for every
arm (at 512 the flow's step was launch-bound) with early stopping after 10 epochs without improvement
(the repository uses 20); the learned arms' representation 32 wide against today's embedding's 75; the
learned arms handed each recording's offset and log scale beside the trace.

## 4. Approaches considered

- **The representation.** (a) A network trained end to end by the posterior's loss: the loss is a
  lower bound on the mutual information between parameters and representation (Makinen and others,
  arXiv:2410.07548, appendix A, eq. 7, citing Barber and Agakov; checked). (b) An autoencoder trained to
  reconstruct the trace: at fixed parameters a trace differs run to run in its noise and phase, so a
  code that reconstructs well spends itself on those (this session's argument, not a paper's). (c) The
  41 features: excluded by the owner; run once as the yardstick. (d) The hybrid: (a) made stronger,
  plus generic statistics computed the same way for any model. M2 ruled out (b); (a) trailed (c) at
  88,000 rows while gaining faster with data. The owner chose (d).
- **The set.** One posterior over the whole observation with a permutation-invariant encoder (chosen,
  decision 13), against likelihood or ratio estimation on single recordings combined at inference,
  which needs MCMC or variational inference there and lets errors add up over the set; likelihood
  estimation cannot readily learn an embedding end to end, and fixed embeddings "typically underperform
  end-to-end learning" (Deistler, Boelts and others, arXiv:2508.12939, appendix A1.1, table 1; checked).
  Recorded honestly: the factorised score method of Geffner, Papamakarios and Mnih
  (arXiv:2209.14249) did best with ten or fewer observations in their tests, which is this regime; it
  is the first alternative if the set encoder disappoints.
- **Where the description lives.** In the model file (one file per model; a new experiment family is a
  copy of the model), or a separate experiment file (one model, many experiments). The owner chose the
  separate file.
- **The rotation.** Dropped, with rounds built from the parent posterior (chosen, decision 9), against
  rebuilding it from a trained network's outputs and training again (two trainings per posterior).
- **The order.** The simulator ahead of every training of the new design (the prompt's proposal,
  chosen by the owner), against putting it last: M1 and M2 say the network is not the bottleneck and
  that today's simulator could make a kept set of a few million rows in hours, so the recommendation
  was last. The owner chose the rewrite first.
- **What a training reads.** A kept set of traces read on every pass (chosen: simulated by the new
  simulator, extended later), against fresh simulations on every pass (nothing stored, nothing to
  match, but a full simulation per pass).

## 5. The design, part by part

### A. The experiment file

An experiment is a hand-edited text file `Resources/Experiments/<model>/<name>.txt`, tracked and
committed before a long run like the bounds, cell and plan files, read by a new reader beside
`core/plans.py`. The model builder writes a default one when it saves a model: one channel (the first
variable at the model's `x_scale`), spontaneous recordings only. Its syntax is the plan's, in the style
of the bounds and plan files; its content:

1. **Channels.** Each: a name; an expression of the model's variables, named intermediates and
   parameters (part E); its scale (a parameter the bounds file declares, or 1) and an optional offset;
   its measurement-noise strength in the channel's physical units, default 0 (white, Gaussian, one
   draw per frame, added to the dimensional channel after the frame clock). One frame interval for the
   experiment (room left for per-channel sampling).
2. **Recordings.** The spontaneous recordings: their count n. The drive conditions: each a drive that
   is a sum of components; a component has a kind (sin, step, triangular, exponential, as
   `forcing.FORCE_KINDS`), its settings in physical units (amplitude in the model's force unit,
   frequency in Hz or an onset in seconds, phase, offset), and the entry point it drives (one of the
   model's force symbols, part G). A condition's count m_i. Each recording may have its own length.
3. **The design family training draws from.** The range of n; of K, the number of conditions; of each
   m_i (repeats allowed by construction); of components per condition; the kinds and how often each is
   drawn; a box for each setting of each kind, linear or log, in physical units (decision 7: fixed boxes,
   never relative to a cell's own frequency); the range of recording lengths (log-uniform, as today);
   how often each channel is kept (part E).
4. **What it does not hold.** Which parameters are inferred, and their boxes: the bounds file still
   says that, including every channel's scale parameter. The bounds file's Forcing section retires; the
   drive's boxes live here.

*The session's calls on the drive and the clock:*
- **Units.** Each entry point declares its physical unit and its scale (part G). A force entry point
  takes amplitudes in newtons, as the window's "Drive amplitude, in N" does today; frequencies are in
  hertz and onsets and lengths in seconds. A typed model's units file gains a force unit.
- **Before the recording starts.** A tone (sin, triangular) runs through the settling stretch, so the
  cell is entrained at the first kept frame, as chi's probes are. A step or an exponential is zero
  before its onset, and its onset lies inside the recording. An exponential's settings include its
  time constant and its sign (`forcing.FORCING_PARAM_NAMES`); a box whose growing exponential could
  leave the drive non-finite within the longest recording is refused.
- **The frame interval** travels with each recording: the experiment's is the nominal one, an
  observation's file records its own (measured where the bench can), and the drive channel the network
  sees is evaluated on that recording's own frame times. The phase between drive and response then holds
  by construction, where today an interval error e costs |sinc(πne)| over n cycles (the guide's "Chi
  probe design"). Reading a recording at its measured interval is new (the guide's "Recording files and
  drive frequencies" says PRISM cannot yet).

A real observation lists, at inference (step 5 in the window, flags on the command line), its
recordings: for each a file, its condition (spontaneous, or the drive's components and settings), and
the channels the file holds. Before anything runs it is checked against the experiment: every setting
inside its box, every count within its cap, every kind among those drawn, every channel declared; a
failure is a `Refusal` with its own field key.

Within a training batch every row shares one time scale (one clock), and each recording slot shares
one length, so tensors stay rectangular; each row draws its own design (counts, conditions, channels)
under masks. The builder may refine this if the simulator allows per-recording lengths in one launch.

### B. Deleting chi and forced mode

**What goes** (the inventory at `d3fa38fe`, still exact apart from line shifts): the chi switch and the
three modes (`SimConfig.observation_mode`, `has_forcing`, `forcing_idx`, the chi fields and checks);
`core/SBI/chi.py`, `chi_encoder.py`, `chi_probes.py`; the 19 `CHI_*` settings; the chi block and its
packer; Group G and forced mode's drive draw and appended drive parameters; the probe diagnostics
(`probes band`, `mask`, `drive`) and `--chi-k-fixed`, which becomes a calibration at one fixed design;
the 13 mode refusal keys and the 21 probe-check keys; the window's "Kind of observation", the chi rows
and the chi table; `core/plans.py`'s chi options.

**What chi measured, kept as constraints and tests** (the guide's "Chi probe design"):
- Entrainment from about half the cell's own frequency upward: on the 3D model's acceptance
  experiment (the one its tests and gates use, with drives; its boxes in section 9), a diagnostic
  reports over the prior the share of driven recordings that fall in the band where chi found a
  response. A diagnostic, not a rule. The builder's default experiment has no drive.
- A response not linear in the drive: a bench amplitude outside the training box is refused.
- The drive's clock starts at the first kept frame (the record clock): kept, with its test.
- An empty slot is exactly zero and a failed recording is masked, never a phantom: the set encoder's
  masks, with tests.
- No per-column scaling across the members of a set: every recording is scaled by its own offset and
  scale, never per slot, with a test.

**Old records** (decision 3): the prior and the two chi checks on disk stay unread, listed as made by
an older version, as the old-clock simulation set is today.

### C. Sets of recordings, and NPE

One posterior over the whole observation (decision 13). Each training row simulates its n + Σ m_i
recordings at one parameter set.

- **The encoder.** Each recording passes through the trace encoder (part D). Its output is joined to
  its condition's tag and its log length, and an element network maps the join to a vector. The tag is
  a sum over the condition's components of a small network of each component's kind and settings, so it
  does not depend on the components' order; the spontaneous recordings carry the empty tag. The
  elements are pooled by their masked mean and maximum, with the log of their count, and a final network
  gives the representation. This flat pooling over (recording, condition) pairs has exactly the
  posterior's symmetry, the multiset of pairs. Pooling replicates first and conditions second is the
  same symmetry with more structure and more code; not taken.
- **Caps** are fixed at training and are settings of the experiment file. The defaults (decision 7,
  "larger"): 0 to 8 spontaneous recordings, 0 to 12 conditions, 1 to 6 recordings at each, at most 32
  recordings in all (at least one), 1 or 2 components a condition. Training draws each row's design
  uniformly within them, so a row averages about 16 recordings, twice chi's simulation. Empty slots are
  exactly zero and masked. Each row draws its own design under masks; this is new code, since chi's
  training draws its probe count and drive set once per batch and only a prefix subset per row.
- **Calibration** is read per design: `sbc` at one fixed design generalises today's fixed probe count.
- **The assumption, stated in the guide:** every recording of one observation shares one parameter
  set. A fibre attached for the driven recordings loads the bundle, and a cell drifts between
  recordings. Per-recording known changes and nuisance parameters are later (decision 12); each
  recording in the experiment and the observation is a record with named fields, so a field can be
  added later without breaking the format.
- n recordings of length T carry about what one recording of length nT carries, for a stationary cell,
  when T is long against the cell's slowest time scale. The reasons to model a set are the bench
  (separate files, gaps between them) and the replicate question of the guide's open questions.

### D. The learned representation

- **Input, per recording:** the channels by frames, each channel with its own offset and log scale
  taken off and handed over beside it (two scalars per channel, a generic preparation, not a hand
  feature); the drive's own waveform as one more input channel, evaluated from the condition at the
  frame clock and scaled by a fixed reference (the box's largest amplitude) so its amplitude is kept,
  zero for a spontaneous recording; the log length and the frame interval.
- **The hybrid** (decisions 4 and 10, the owner's after M2). Each recording's element vector, before the
  set is pooled (part C), joins two parts: the learned encoder's code and a fixed block of generic
  statistics. The posterior reads both; nothing in either is written for one model.
- **The learned encoder, made stronger:** two branches on the same recording, strided one-dimensional
  convolutions over the trace (with the drive channel) and convolutions over its log-magnitude
  spectrogram (windows about 1 Hz apart at 1 kHz), each pooled by its mean and maximum over time and
  joined. M2 found each branch recovers what the other loses. Both take 1,000 to 60,000 frames at about
  1 µs per 1,000 frames a pass (M1), make a spontaneous recording's code nearly independent of where it
  starts, and keep a driven recording's phase against the drive through the drive channel. The
  transformer is 2 to 7 times slower beyond 10,000 frames and is not used.
- **Objective** (decision 4): the posterior's own loss, end to end, encoder and flow together; no
  decoder.
- **Training recipe:** a decaying learning rate, early stopping after at least 20 epochs without
  improvement, and at least three seeds wherever two representations are compared, since M2's learned
  encoder moved 1.6 nats between seeds. The kept set's default size is a million rows.
- **The generic statistics** (a starting set; phase 3 may prune it on evidence), per recording and
  channel, from the standardised trace with its offset and scale handed over separately:
  - second order: the power spectrum in log-spaced bands; the main peak's frequency and width; the
    high-frequency roll-off; the autocorrelation at log-spaced lags;
  - the amplitude distribution: its Hermite (Gram-Charlier) coefficients 3 to 6 and a few quantiles;
  - the analytic signal, after a band-pass around the main peak: the envelope's variability, the spread
    of the instantaneous frequency, the phase-diffusion rate, the amplitude-frequency coupling, and for a
    driven recording the phase-locking to the drive; each with a validity flag that masks it when the
    spectrum has no clear peak, so a model that does not oscillate is served;
  - nonlinearity and shape: time irreversibility at a few lags, a bicoherence summary, the increments'
    distribution at a few lags, the variability of level-crossing intervals;
  - a driven recording: the response's gain and phase at each drive component's frequency and its first
    harmonics, and the drive-response coherence; a step condition adds its response's projections on a
    few Hermite functions;
  - between channels, when there are several: the coherence in bands and the cross-correlation at a few
    lags.

  About 40 to 50 numbers a recording. Their guards are generic: finite checks, validity flags, clipping
  at the training rows' percentiles.
- **Their computation** (the owner's requirement at approval: "make sure that any computations for these
  statistics are fast, efficient, and correctly implemented"):
  - *Fast and efficient.* On the card, batched over recordings and channels, in float32, with no Python
    loop over rows or frames. One real FFT per recording and channel feeds the spectrum, the
    autocorrelation (by Wiener-Khinchin, zero-padded so that it is not circular), the analytic signal
    (the FFT's Hilbert transform) and the band-passes; the bicoherence summary uses the same transform
    on a small fixed set of frequency pairs. They are computed once, when a recording is simulated, and
    stored beside its trace in the kept set (about 50 numbers, under 1 % of the trace), so a training
    pass reads them and never recomputes; an observation's are computed by the same code at inference.
    Their budget: no more per recording than the encoder's forward pass at the same length (M1: about
    1 µs per 1,000 frames at a batch of 1,024), measured at 1,000, 10,000 and 60,000 frames and recorded
    with the phase's gates. A statistic over budget is made cheaper or cut before it ships.
  - *Correctly implemented.* Each statistic is checked against an independent float64 reference (numpy
    or scipy) on signals whose answer is known: white noise and an Ornstein-Uhlenbeck process (analytic
    spectrum and autocorrelation); a noisy sinusoid (peak frequency and width, envelope, phase
    diffusion); Gaussian samples (Hermite coefficients zero within their sampling error) and a
    distribution of known skew; a time-reversible signal against an irreversible one; filtered noise
    against a quadratically coupled signal (bicoherence); a driven linear filter of known transfer
    function (gain and phase). Properties checked too: offset and scale invariance (both are handed
    over separately); invariance to a stationary recording's start; one batch giving what its rows give
    one at a time; float32 within a stated tolerance of float64. Edge cases: a constant trace, a
    non-finite one, the shortest recording (1,000 frames), no spectral peak (the analytic-signal flags
    false), a drive frequency at or past the Nyquist limit (refused). The checks are written first, red
    before green, in the phase that builds the statistics (phase 3 for one recording, phase 4 for the
    driven and multi-channel ones), and a reviewer is told to check each formula against its reference.
- **Dimension:** a setting, default at least twice the number of inferred parameters (M2 used 32 for 12).
- **What a training reads** (decision 6): a kept set of traces, as today's simulation sets keep rows.
  It is simulated by the new simulator (phase 2), stored in float16 (21.6 KiB a recording at the mean
  length; about 0.7 TB for 2 million rows averaging 16 recordings), read on every pass, committed batch
  by batch so a stopped simulation resumes, extended later with more batches, and keyed by its identity
  (part H) so that only a training with the same model, prior, experiment and settings reads it. Its
  size is a setting, checked against the free disk before anything runs (a `Refusal` with its field).
  Fresh simulation on every pass is not built unless the simulator's spike makes a pass cheap and the
  owner asks.
- **What goes with the features, and what replaces it:**
  - the Fisher rotation: dropped (decision 9). The flow trains in the latent box coordinates,
    z-scored by the training rows. A narrowing round's region is the parent posterior's
    highest-density region, measured along the parent posterior's own principal axes in those
    coordinates (from its samples), stored with the round and checked as the parent's V is today. TSNPE
    truncates the prior to the current posterior's highest-probability region (Deistler, Goncalves and
    Macke, arXiv:2210.04815, section 3.1; checked); a pooled round is valid only near its observation,
    as PRISM's rounds already say. The guide's "Narrowing-round safety rules" are kept, reworded where
    they name the rotation;
  - rank-Gaussianisation, winsorisation and the eight valid flags: deleted. In their place, at the
    network's input: a recording that is non-finite or overflows (the training's overflow cut, 1e15,
    `summaries.py:22`) is masked as a failed recording and counted, and its row kept while one
    recording remains; each channel
    is scaled by its own offset and scale; the offset and log scale are clipped at the training rows'
    percentiles. M2's trial found 4 of 2,048 simulated traces non-finite while their feature rows were
    finite: the features hid them;
  - the posterior predictive check: statistics the posterior does not read, so it is not blind where the
    posterior is: the full-resolution power spectrum, the amplitude histogram and the increments'
    distributions, of the posterior's simulated recordings against the observed, per recording and
    condition. *The session's call.*
- **The risk, named:** a learned representation can key on what the simulator gets wrong about a real
  recording, and NPE answers confidently off its training distribution. The mitigations are measurement
  noise (part A), the readable checks, and an in-distribution check of the observed representation
  against the training rows' (generic: its distance in the representation's own spread).
- **How a representation is judged:** the held-out log posterior density, on the same simulated pairs
  and in the same coordinates (calibration alone cannot show lost information: a posterior equal to the
  prior is perfectly calibrated), calibration per design, and each parameter's narrowing.

### E. Observed variables

- A channel is a variable or an expression of variables, named intermediates and parameters (a
  transduction current goes as the open probability, which is not a state). Each has its own scale
  parameter and measurement noise. A latent variable is one no channel reads.
- The network takes channels as input channels, so what two channels say together (their coherence,
  their relative phase) is its to learn. Training drops channels at random (at least one kept), so one
  trained network can be asked what any subset gives (part F).
- **Memory:** the kept copy grows with channels times frames, and the planner counts it. The planner's
  settling segment for long typed models (`pipeline.peak_sim_elements` budgets at most `CHUNK_LEN`
  steps while the settling is one segment of `steady_idx` steps, up to 300,000) is fixed in phase 1,
  since typed models become the only models.

### F. The identifiability report

Named in words, never "Tier 1" and "Tier 2": PRISM already has a tier-1 box (the 3D model's force
scale derived from the temperature).

1. **The trained report (the main instrument).** One amortised training over a family of designs: n,
   the conditions, the m_i and the channels drawn at random under masks. Any design inside the caps is
   then read from that one posterior with no further training. Over simulated observations from the
   prior (or a region), it gives each parameter's and each principal direction's expected narrowing
   against the prior, and the expected log ratio of posterior to prior. That ratio is a lower bound on
   the design's expected information gain, tight only when the posterior is exact (the gap is the
   expected KL from the true posterior; Makinen and others, eq. 7; Kleinegesse and Gutmann,
   arXiv:1810.09912, section 2.1; checked), and it holds in expectation, not per observation.
2. **The local map.** The Jacobian of the trained representation's outputs with respect to the log
   parameters at chosen points, whitened by the outputs' covariance over noise (from replicate
   simulations at the point), gives a local Fisher matrix and its weak directions. A weak direction
   whose loadings in log coordinates stay the same from point to point corresponds to a product of
   powers of parameters; one that turns from point to point does not. Maclaren and others
   (arXiv:2502.04867, section 2.5) derive the constant direction from the monomial form; the converse
   follows from their argument but is not stated there.
3. **The rough report before training** (allowed by decision 10). The same map over the readable
   statistics, with no network: rough, since it sees only what those statistics see. It never gates the
   training path.

**Limits, written into the report itself:** a design drawn rarely in training is read less reliably;
calibration is checked per design; the caps are fixed at training; every claim holds for the
representation learned, at the points and lengths tested, against the designs tested. "Channel Y is
needed for parameter p" means that no tested design without Y reaches a stated threshold for p; such a
claim is confirmed by a training of its own on the design without Y.

### G. Typed models, first-class

- **Inference accepts typed models with drives**; `registry.is_sbi_user_model`'s drive refusal goes.
- **The grammar, version 4** (decision 14):
  - named intermediate expressions, an ordered list usable in drifts, noise strengths, channel
    expressions and derived scales; no cycles; no name may shadow a variable or a parameter;
  - the force as a symbol: the model declares its entry points (named force symbols) and writes them
    into its drifts, scaled by any parameter it likes (`... + F / tau_hb`); a condition's components
    target an entry point; the drive's value is the sum of its components in physical units divided by
    the force scale;
  - derived scales as expressions: an entry point's scale is a declared parameter, an expression with
    named constants (the tier-1 box's `f_scale = n * beta * k_B * T / x_scale` becomes data in the
    model file, with k_B in the model's units), or `x_scale / t_scale` by default (then the drive is in
    the first channel's units per time unit, not a force). As today, the bounds file chooses: declaring
    `f_scale` infers it directly, declaring `T` instead uses the derived expression, so both boxes still
    run on one model;
  - `schema_version` 4. Version 3 files migrate in memory: a variable's `forcing` becomes an entry point
    on that variable and its kind is dropped, since kinds live in experiments now. On disk only `SHM.json`
    and `SHM2.json` exist, both without a drive.
  - Until the held "Your own models" part lands, today's model builder opens a version-4 file that uses
    an intermediate, an entry point or a derived scale read-only, saying why, so that a save cannot drop
    them (its save rewrites the model, bounds, cell and units files). *The session's call.*
- **The 3D model, typed** (phase 0), is this work's acceptance model and the simulator's test model. Its
  equations are in `facts-verified.md`, re-derived from `nadrowski_model.py`. Its name is
  `HairBundleGatingSpring3D` (the owner's; 24 characters, the store's limit, and free of the reserved
  "nadrowski"). Its checks: pointwise against
  the built-in (the drift, and g² = 2D, not g, at random states and parameters in the box); in law (the
  power spectrum and the amplitude distribution of x, on the corrected step, at an ensemble large enough
  to resolve them); its prior against the built-in's (each prior's draws scored by the other's screen,
  and the marginals), since the typed prior starts from declared initial conditions where the built-in
  draws them at random; and that it takes the corrected step.
- **A model with no noise:** D = 0 is accepted today. A model whose every D is zero and whose every
  channel's measurement noise is zero is refused for inference (its likelihood is degenerate), with a
  field key naming the noise settings.
- **A model that does not oscillate:** nothing takes a cell's own frequency for granted (drives come
  from fixed boxes).
- **The built-ins retire when chi goes** (decision 15). The seventeen name branches, `INIT_SHAPES`,
  `VALID_SIMS`, `VALID_PRIORS`, the three prior and simulator classes, the labels in `config.py`,
  `feature_sets.assert_nadrowski`, `derived.py`'s tie to `n` and `beta`, and the Bounds, Cells and
  Units folders for bp, hopf and nadrowski go or move to the typed 3D model's folder.

### H. Records, identity and the named training code

- **Manifests.** The experiment (its digest and content) goes where the mode and the chi layout are
  today, in the prior, simulation set, posterior, observation, calibration, inference and fit records;
  loaders refuse a mismatch, by field key.
- **The observation record** holds its n + Σ m_i recordings, each with its channels, its condition and
  its file's hash, in place of one trace and a conditioning row.
- **The simulation identity's format moves.** A kept set of traces is identified, as today's sets are
  (`identity.py` 101-137), by the prior's fingerprint, the boxes, the units and the frame interval, and
  newly by the experiment's design family, the record clock, the step, and a named simulator version
  (like `RECORD_CLOCK`, bumped by hand when the simulated law changes, not a digest of the source, so
  an edit that changes nothing does not orphan a set that took days). *The session's call.*
- **What refuses what** (*the session's calls*). A prior does not depend on the experiment (its screen
  simulates the model alone), so it does not refuse another experiment; `load_prior` keeps its checks.
  A posterior records its design family's content; an observation is checked against that content
  (inside the boxes and caps, its channels declared), not against the experiment file's current digest,
  so editing the file does not orphan a posterior.
- **The named training code changes.** `EmbeddedNet`, `_probit`, `_column_quantiles`, `ChiSetEncoder`,
  `chi.band_norm`, `chi.n_chi_features`, `winsorize_summary_block`, `build_embedding_net` and
  `expected_forcing_dim` leave `FIT_CODE`, and the trace and set encoders and their builders come in; `RANK_GAUSS_KNOTS`,
  `WINSOR_PCT` and the nine `CHI_*` constants leave `FIT_CONSTANTS`. No kept training exists on disk,
  so nothing is lost; each phase that edits it says so first.
- **Refusal fields.** About 48 of the 98 rest on the mode or the features (13 mode, 21 probe checks,
  14 rotation, region and diagnostics); they go or change, and the experiment's checks gain their own.
- **The gates of record** are rewritten in phase 4: the card smoke gate (runs 1, 2, 2b, 4 and 5 take
  `--chi`, run 3 `--no-chi`), five of the diagnostic card's eight commands, and all three slow tests
  (the chi pipeline, the tier-1 `smoke --chi` run, and the probes' twin-cell check, which goes with
  `probes`). `docs/guide/testing.md` and STATE's gate table carry the block word for word and change
  together. `CLAUDE.md`'s lines that become false are edited only on the owner's yes, in phase 4: the
  card gate's description, the inference steps' remembered selections (the kind of observation, the
  driven recordings), the bounds file setting the observation mode, and `--chi` on a resume.
- **Guide pages that become false:** `science.md` (Conditioning features, Chi probe design, What chi
  buys, Narrowing rounds, Identifiability limits, The August 2026 retrain); `recordings.md` (Observation
  modes, Recording files and drive frequencies, Recording length, The chi assumptions); `rules-and-traps.md`
  (the layout line, The chi probe set and its Fisher, Rotations and narrowing rounds, User-defined models);
  `architecture.md` (core/SBI, core/diagnostics, the artifact store, the window); `command-line.md`
  (configuration flags, train, tsnpe, identifiability, ablation, probes); `window.md`; `retrain.md`
  (the whole page); `testing.md` (the card gates, the slow set); `getting-started.md`; `README.md`.

### I. The window and the command line

- **Step 1** loses "Kind of observation" and the chi rows and gains the experiment picker, remembered
  like the bounds file. **Step 5's recordings form** becomes a table of recordings, each a file, its
  condition and its channels; chi's table of driven recordings (a file and a frequency) is most of it
  once a row may repeat a condition. As today, the files and the conditions' kinds and frequencies are
  remembered, and every drive amplitude opens blank at every launch (*the session's call, keeping
  CLAUDE.md's rule*). **Step 3** loses the Fisher rows; **Step 6** keeps the
  level and the directions and loses the rotation row.
- **The run's page and the Checks page** read nine engine sentences that name the mode or the features
  (`rotation_begins`, `rotation_done`, `rotation_reused`, `rotation_parent`, `simulation_resuming`,
  `winsor`, `chi_batch`, `chi_total`, `chi_none`); each that goes or changes takes its reading with it
  (`check_readings.py`, `run/history.py`, `run/ends.py`). Eight of the twelve checks exist for the mode
  or the features and are rebuilt or retired.
- **Overlap with the last stage:** Your own models (the builder gains intermediates, entry points and
  derived scales, and writes the default experiment), Help and the engine's sentences are held until
  this lands (the owner's answer); Records goes ahead, and its Mode and Width columns change in phase 4.
- **The command line:** `--chi/--no-chi`, `--chi-k`, `--forced`, `--drive`, `--f0-si`, the Fisher
  flags and `probes` go; `--experiment` and a repeatable recording flag (a file and its condition) come;
  `sbc` takes a fixed design; `identifiability` becomes the report's subcommands.

## 6. Phases

After this session comes the uv switch, then the phases in order (the owner's answer); the last
stage's unheld small tasks ride along with the phase that touches the same screen. Each phase lands on
local `main` through the plan and subagent process, with its own gates; a phase that edits the named
training code or a model file's format says so first. Development trainings inside a phase stay at an
hour or less on the card and run from the command line, like the card gates; anything longer is the
owner's, from the window.

0. **The typed 3D model and grammar version 4.** Intermediates, entry points, derived scales and the
   migration; typed models with drives through today's simulation path (not yet inference); the typed
   3D model and its pointwise, law and prior checks.
1. **The experiment file in today's simulation path.** The reader and the description; the path that
   produces an observation's n + Σ m_i recordings for a description and a design (channels at the frame
   clock, drives from conditions, measurement noise, lengths per recording); the planner's fixes. No
   training change. This path is the reference the simulator kernel is checked against.
2. **The simulator** (decision 1): its spike and go or no-go, then the kernel, from
   `docs/superpowers/prompts/2026-11-23-fused-simulator-design.md`, writing the kept set of traces. If
   the spike says no-go, phases 3 to 5 run on today's simulator, which M1 and M2 put at hours for a kept
   set of a few million rows.
3. **The hybrid representation on one spontaneous recording**, trained on the typed 3D model from a
   kept set of traces and judged as M2 was. Its bar: at M2's size, a held-out score at least the 41
   features' (within the seeds' spread), with the learned-only score reported beside it. The comparison uses M2's own prior draws and held-out
   parameters, simulated by the typed model (the same model in law once phase 0's checks pass), against
   M2's recorded numbers, so the 41 features are not trained a second time (decision 5 said once). Two
   checks are new here: the representation's distribution must not change when the fine step is halved
   (a two-sample test, or a classifier at chance), because the record clock's stride changes with the
   time scale and an encoder on raw traces could read the step instead of the cell (the guide's step
   measurement covered the 41 features only); and the in-distribution check of part D. *The session's
   calls.*
4. **Sets, and the deletions.** The set encoder; the design family and the bench checks; the new
   observation record, manifests and identity; the rounds without the rotation; the readable predictive
   check; the pass rule (calibration at each stated design, and the readable predictive check). Chi,
   forced mode, the features, Group G and the built-ins are deleted once a development-size training of
   the new design (an hour or less on the card, from the command line in the build session) passes
   calibration at the stated designs: spontaneous only, a typical bench design, and the largest (the
   owner's answer). The card gates and the slow set are rewritten; the window's steps 1 and 5 and the
   readings. The first full-size training of the new design is the owner's, from the window, after
   this phase.
5. **Channels beyond the first, and the report.** Channel masks in training; the trained report, the
   local map and the rough report; the report's page and subcommand.

The window goes with phases 4 and 5.

## 7. Constraints carried from the repository

Every knob an argument, never a config write; no public stage mutates its configuration; every
pre-spend refusal a `Refusal` with a field key, the front ends naming the control; nothing shippable
cites the working record; long runs started from the window by the owner, with the card to themselves;
the named training code edited only between kept trainings; `Resources/` inputs committed before a
long run; the full fast gate in one process, after any change, with the card gates after tensor-moving
changes.

## 8. Left to the builder

The experiment file's exact syntax; the element, tag and final networks' sizes; the channel-keeping
probability; the readable statistics' exact bands and lags; the round region's exact construction from
the parent's samples; the window's form layouts, through the redesign's own process.

## 9. Open decisions, and the calls made without the owner

**Open:** none but the owner's approval of this document. The generic statistics' list (part D) is a
starting set the owner may change in approving it.

**Calls this session made without the owner** (each marked in the text as the session's):
- the experiment file's content and split: channels, recordings and the design family in it; the
  inferred parameters and every channel's scale in the bounds file; the builder writes a default,
  spontaneous-only experiment;
- measurement noise as white Gaussian noise per frame on the dimensional channel, after the frame clock;
- one frame interval per experiment, each observation's file carrying its own, the drive channel
  evaluated on the recording's own frames;
- the drive's units (newtons for a force entry point, hertz, seconds), tones running through the
  settling, steps and exponentials zero before their onset, a growing exponential's box refused when it
  could overflow;
- within a training batch one time scale and one length per recording slot, each row's design drawn
  under masks; the caps' reading of "larger" (0-8, 0-12, 1-6 at each, 32 in all, 1-2 components);
- flat pooling over (recording, condition) pairs; the condition's tag summed over its components;
- the encoder's two branches, its training recipe, the representation's width (at least twice the
  inferred parameters), the kept set's default size (a million rows) and float16 storage;
- the generic statistics' starting list, their validity flags and guards; the predictive check on
  separate, higher-resolution statistics;
- a failed recording masked and counted, its row kept while one recording remains;
- the round's region along the parent posterior's own principal axes;
- the report named in words; a "needed" claim confirmed by a training of its own;
- the refusal of a model with no noise and no measurement noise;
- the version-3 migration (a drive becomes an entry point, its kind dropped), and today's builder
  opening version-4 files read-only until its held part lands;
- the tier-1 choice kept in the bounds file, the derived expression in the model file;
- the kept set's identity (with the prior and a named simulator version), a prior not refusing another
  experiment, an observation checked against its posterior's recorded design family;
- phase 3's comparison on M2's own prior draws and test parameters, so the features are not trained
  again; the step-size invariance check;
- the experiment shipped for the tests and gates, with today's forced box;
- remembered selections: amplitudes open blank, as CLAUDE.md requires; files, kinds and frequencies
  remembered as today;
- in M2: the settings listed under its results.
