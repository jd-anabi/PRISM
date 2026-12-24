# The science behind the settings

Checked against commit 752323ee.

## Nondimensionalisation

Every model's drift and noise are written in non-dimensional form. The parameters in a bounds
file's non-dimensional section (`k`, `lam`, `f_max`, `tau` and the rest for the typed 3D model) carry no
units, and neither does the simulated trajectory. Physics enters only through the rescale
parameters of the dimensional section:

- `x_scale` turns the model's displacement into the cell's length unit (nanometres for the typed 3D model);
- `t_scale` turns the model's time into the cell's time unit (milliseconds);
- `f_scale` turns a force in the cell's unit into the model's.

They are inferred with the other parameters, not derived from them, with two exceptions:

- on the tier-1 box `f_scale` is derived from the temperature
  ([The tier-1 constraint and temperature](#the-tier-1-constraint-and-temperature));
- a bounds file that declares a drive but neither `f_scale` nor the temperature gets
  `f_scale` = `x_scale` / `t_scale` (`core.forcing.build_nondim_force_tensor`),
  so its force unit is in effect a length over a time.

**Nothing nondimensionalises automatically.** A value in a bounds or cell file is used as written:
a non-dimensional one as non-dimensional, a dimensional one in the unit the model's units file
declares. The units file declares what the numbers mean and is never used to convert them
([Input files](recordings.md#input-files)). A new model or cell has to be given in this form, whether
it is typed in the window or written in a file.

**Frequency is inverse cell time, by construction.** The forcing evaluates sin(2π·freq·t) with t
in cell time units, and the summary statistics index their spectra with a time step in cell time
units. So a frequency is cycles per cell time unit everywhere in the simulator and the statistics. A drive given in hertz is converted through the time unit alone
(`core.sim_config.SimConfig.freq_si_to_cell`, 0.001 for a millisecond cell), which gives the right
factor whatever frequency token the units file declares, or none. It is never converted by matching
the frequency token: a millisecond cell whose units file declared Hz would resolve that match to 1,
and every drive would be a thousand times too fast. How the tokens must agree, and where a
disagreement is reported, is in [Input files](recordings.md#input-files); how to give a recording's
frequencies is in
[Recording files and drive frequencies](recordings.md#recording-files-and-drive-frequencies).

**The integration step comes from a prior bound.** The simulator's largest non-dimensional step is
`SimConfig.dt_nd_min`, the camera frame interval divided by the upper bound of `t_scale`'s box:
1 ms / 40 = 0.025 on the master boxes. It is the step the prior's stability screen integrates every
parameter set at, so no simulation of a screened set takes a coarser one: an explicit
Euler–Maruyama step coarser than the screen's can blow up on a set the prior admitted (the corrected
step, below, which a simulation takes where its model admits it, is stable for the linear test
equation wherever the screen's step is). This is a
sampling constraint wearing an integration constraint's clothes. Widening `t_scale`'s box from 40
to 80 would silently halve every step, double every simulation's cost and change its accuracy, with
no change to any physics.

**The record clock** (`core.SBI.clock`) puts a simulated cell on the camera's frames, as a camera
records a cell at the bench:

- **The settling.** The cell first runs `steady_idx` steps at exactly `dt_nd_min` (4,000 on the
  master boxes, 100 model time units), with the drive already on. That stretch is discarded, and the
  recording starts at its end.
- **The recorded part.** A frame covers Δ = frame interval / t_scale of the model's time, which is
  r = Δ / dt_nd_min steps of `dt_nd_min`. The simulator takes s steps per frame, the smallest whole
  number at least r (computed as ceil((1 − 1e-6) r), so that a float32 time scale on a whole r does
  not step up), each of h = Δ / s. Every kept point is then exactly one frame after the last in the
  cell's own time, the cell runs at exactly the time scale its row is labelled with, and h lies
  between half of `dt_nd_min` and all of it: 40 steps per frame at t_scale 1 ms, 11 at the master
  cells' 3.73 ms (h = 0.0244), 2 at 30 ms (h = 0.0167), one at the top of the box.
- **The drive's clock** starts at the first kept frame, as a bench drive and its camera do: a tone
  stands at its given phase there. Through the
  settling it runs at negative times, so the cell is in its driven steady state when the recording
  starts.
- **Before this clock** each frame took the nearest whole number of steps of exactly `dt_nd_min`, so
  a cell ran at frame interval / (that number × `dt_nd_min`) rather than at its own time scale: at
  3.64 ms for a row labelled 3.73, at 40 ms for one labelled 30. The time-unit features
  (`A3_log_fpeak`, `A4_log_acf_decay`, `E1_log_tau_fast`, `E1_log_tau_slow`) were read off the wrong
  clock; the drive's clock had started at the beginning of the settling, 100 model time units before
  the first frame, which scrambled the phase every lock-in reads, the probes' and the forced
  response's; and every stretch of a long simulation after the first ran at a step a little off
  `dt_nd_min` (up to 0.4 %) and repeated one sample where two stretches met. A simulation set made
  then was never continued or trained on as one of the earlier design's, and the store keeps no
  simulation sets now ([The artifact store](architecture.md#the-artifact-store)).

**The corrected step.** Every simulation that makes a recording, of a model that admits it, takes the
stochastic Heun step
(the fused simulator's;
[The fused simulator](architecture.md#the-fused-simulator)),
through the settling as through the recorded part: the plain Euler–Maruyama step as a prediction,
then the drift and the noise evaluated again where it lands, under the drive at the step's end, and
the two averaged on the same random increment. Its prediction is the plain step bit for bit, and it
draws the same random numbers. It corrects the drift to second order: with the noise off its error
falls fourfold each time the step halves, against twofold for the plain step. Averaging the noise
integrates the same equation as the plain step only where no variable's noise depends on that
variable itself (the Itô–Stratonovich correction, half of g ∂g/∂x in each component, is then zero),
which the typed hair-bundle model meets (its channel's noise depends on the bundle and the motor,
never on the channel's own variable). A model of your own takes
the corrected step unless the noise strength D of a variable names that variable itself, directly
or through the named intermediates it reads
([The model file's version 5](recordings.md#the-model-files-version-5)); such a model keeps the
plain Euler–Maruyama step, because averaging over the step a noise that depends on its own variable
would integrate another equation than the one typed.
The prior's stability screen keeps the plain step, so the prior stays as it was. For the linear test
equation the corrected step's stable region contains the plain step's (its growth factor is
(1 + w²) / 2 where the plain step's is w, so |w| ≤ 1 keeps it within 1); the drifts are nonlinear, so
that is the reason to expect every parameter set the screen admits to stay stable, not a proof, and
no row of the measurement below went non-finite. On the card a corrected step costs about 1.67 times
a plain one (13.9 against 8.3 µs at a batch of 2,048), and a 10,000-batch training set of the earlier
design about 46 card hours instead of 29: an estimate, not measured on a full set, from the solver's
steps counted over a fresh draw of 10,000 batches, a count that gives the last full-size set's
measured 26.85 hours at the earlier fixed step, with the solver's share of a batch's card time made
1.67 times longer.

**The step's error, measured.** The recorded step changes with t_scale, which this page once warned
against: an integration error that is a function of t_scale, an inferred parameter, is a signal the
network can learn, present in training and absent from real data. It was measured by a paired test:
nine cells (eight parameter sets from a training set's rows and the master tier-1 cell), 64 rows each,
3-s recordings at twelve time scales from 3.73 to 40 ms, each against a reference 16 times finer on
one Brownian path, its settling 16 times finer too, each feature's difference in units of its spread
over a training set. A difference larger than 0.05 of a spread counts as a bias.

- **The corrected step leaves about what the yardstick itself can see.** 16 of the 360 (feature,
  time scale) pairs of the passive features and 12 of the 132 forced-response pairs cross the bound.
  Six of the sixteen are `C5_env_skew`, whose per-row differences are heavy-tailed (median about 0.01
  to 0.05 of a spread, 99th percentile 7 to 11); five are rows whose valid flag differs between the
  two runs (`C6_log_slowenv_corrtime` three times, `B1_log_Q` and `E2_log_h3` once each), and over the
  rows whose flag agrees each of those reads within 0.006 of a spread of zero; the other five
  (`C4_mode_ratio` four times, `F2_corr_omega_A2` once) lie between 0.056 and 0.071, each interval
  reaching zero. The forced twelve lie between 0.050 and 0.084, of either sign. The stiff cell
  (beta 90) reads 0.08 ± 0.31 of a spread in `F2_corr_omega_A2` at 30 ms, the forced response's
  phase lag is at worst −0.09 ± 0.11 rad, and the jump across a whole r is under 0.13 of a spread
  but for `C5_env_skew`'s noise.
- **The plain step at the same h** leaves 81 of the 360 passive pairs and 27 of the 132 forced pairs
  biased against the same reference: `F2_corr_omega_A2` up to 0.59 of a spread at 30 ms,
  `B6_low_freq_frac` −0.27, `C3_env_onset` 0.27, `B7_log_sec_freq_ratio` 0.22, `C4_mode_ratio` 0.20,
  up to 3.1 spreads in the stiff cell, and the forced response's phase lagging by up to a third of a
  radian at the fastest drives on the slowest cells.
- **The settling matters too.** Settled on the plain step at `dt_nd_min`, even the reference differs
  from one settled 16 times finer in 14 of the 360 passive and 17 of the 132 forced pairs: a
  recording that starts from the plain step's settled state relaxes from it in its first frames. A
  settling on the plain step and a recording on the corrected step leave 19 and 20 pairs biased
  against the converged reference, against the corrected settling's 16 and 12.

**The plain step's error, as first measured** (each against a reference whose settling took the plain
step, at h and at a quarter of h on one Brownian path):

- **The earlier design's chi block did not see the step.** log |χ| moved by at most 0.002 of its spread at every
  probe and time scale; the phase's sine carried a small, consistent lag, at most 0.016 of its spread
  pooled over a time scale's probes. One probe, above the box's top, crossed the bound.
- **The passive features do, on stiff cells.** 71 of the 360 (feature, time scale) pairs carried a
  bias, of either sign: `F2_corr_omega_A2` up to 0.57 of a spread at 30 ms, `B6_low_freq_frac` −0.28,
  `C3_env_onset` 0.27, `B7_log_sec_freq_ratio` 0.19, `C4_mode_ratio` 0.17. It is the cells with a
  stiff gating nonlinearity (high beta) that carry it: up to 3 spreads in one stiff cell (beta 90),
  at most a third of one on the master cell. The four anchors `A1_mean` to `A4_log_acf_decay` stayed
  inside the bound (`A3_log_fpeak` within 0.04). The bias repeated on independent noise, and it lives
  at h: between a quarter and a sixteenth of h the features moved mostly within 0.05 to 0.13 of a
  spread, `F2_corr_omega_A2` (0.13 at 30 ms) and `B6_low_freq_frac` (0.07 at 20 ms) the largest.
- **The forced response's phase** (`G2_sin`) lagged by 0.06 to 0.18 of its spread at ten of the
  twelve time scales, by up to a quarter of a radian at the fastest drives on the slowest cells.
- **A change of stride does not stand out.** Just below and just above a whole r, where s changes by
  one, the passive features jump by up to about 0.3 of a spread (`C3_env_onset`, `C4_mode_ratio`,
  `B6_low_freq_frac` and `F2_corr_omega_A2`, at r = 2 and 3). But a 0.6 % change of t_scale at an
  unchanged stride moves the bias by up to 0.41 of a spread: the error varies unevenly with t_scale,
  and the jump at a stride change is inside that unevenness, not a step the network could find above
  it.
- **The old clock's fixed step carried the same kind of error.** Against a reference at least sixteen
  times finer than h: 96 of 360 pairs biased at the old fixed step of 0.025, against 78 at the clock's
  h. The old step's error varied unevenly with t_scale too (by up to 0.28 of a spread across a 0.6 %
  change of t_scale), and it came with the mislabelled time scale and the scrambled forced phase,
  which the clock removes (95 of the 132 forced-response pairs biased at the old clock, 22 at the
  clock's h).
- **Finer steps buy little, dearly.** At a half and a quarter of h, 57 and 47 of the 360 pairs stay
  biased, and the largest pooled bias (`F2_corr_omega_A2`) falls from 0.53 of a spread to 0.47 and
  0.23. A 10,000-batch training set costs 28.7 card hours at h, 38.9 at half of it and 51.5 at a
  quarter, against 26.8 on the old clock; and since the per-batch cap of 300,000 steps stands, a finer
  step buys its steps out of the recording length: at half of h the longest recordings training draws
  below 10 ms about halve, at a quarter they fall to about a quarter, and the area of (t_scale,
  T_obs) training covers shrinks to 0.86 and 0.69 of the old clock's.
- **One band converges at none of these steps.** `E2_log_h3` at 3.73 ms reads about a third of a
  spread off the reference at every step tried, the old one included: one 156-Hz cell, whose third
  harmonic sits at 0.93 of the frames' Nyquist frequency, carries it. It is the rows whose third
  harmonic counts as measurable that differ: over the rows whose valid flag agrees with the
  reference's, the difference is about 0.01 of a spread or less, under either step.

The recorded step is h = Δ / s, with no finer step and no setting for it, and every step is the
corrected one wherever the model admits it.

## Conditioning features

The hand-made features, the features set of the [statistic sets](#the-statistic-sets), are
`core.SBI.statistics.FEATURE_LABELS`: 30 features in groups A to F,
computed by `core.SBI.statistics.SummaryStatistics` on one spontaneous trace, and their eight valid flags,
`core.SBI.statistics.VALID_FLAG_LABELS` (`core.SBI.summaries.gen_stats` returns the two together).
Positive quantities are logged, phases are (cos, sin) pairs, and only `A1_mean` keeps the trace's mean;
every other feature is computed on the demeaned trace. The width never changes: a feature that is
undefined for a trace is given a sentinel value, which is what the valid flags are for.

| group | describes | features |
|---|---|---|
| A | dimensional anchors | `A1_mean`, `A2_log_var`, `A3_log_fpeak`, `A4_log_acf_decay` |
| B | spectral shape | `B1_log_Q`, `B2_log_peak_floor`, `B3_log_centroid_ratio`, `B4_spec_entropy`, `B5_pow_frac_peakband`, `B6_low_freq_frac`, `B6_log_rolloff_ratio`, `B7_log_sec_freq_ratio`, `B7_sec_height_ratio` |
| C | amplitude envelope | `C1_log_norm_env`, `C2_log_env_cv`, `C3_env_onset`, `C4_mode_ratio`, `C5_env_skew`, `C6_log_slowenv_corrtime`, `C7_log_slowenv_relvar` |
| D | marginal distribution | `D1_excess_kurt`, `D2_skew`, `D3_bimodality` |
| E | several timescales, waveform | `E1_log_tau_fast`, `E1_log_tau_slow`, `E1_w_fast`, `E2_log_h2`, `E2_log_h3` |
| F | phase-amplitude coupling | `F1_noniso_slope`, `F2_corr_omega_A2` |


**Why eight valid flags.** For several features the sentinel is far from small: log(1e-12) ≈ −27.6,
five decades below any real value. Without a flag the flow cannot tell "the peak has no measurable
width" from "the peak is extremely sharp", and the sentinel mass drags the channel's scale with it.
The flags (`core.SBI.statistics.VALID_FLAG_LABELS`, derived by
`core.SBI.statistics.derive_valid_flags`) are 1 where the feature is a measurement and 0 where it
was substituted, There are eight because a census over the
10.24 million rows of an earlier training cache found substitution in six single channels and in
two pairs of columns, not in `B1_log_Q` alone, the one case first suspected:

| flag | covers | substituted in the census |
|---|---|---|
| `V_B1_Q` | `B1_log_Q` | 69.7 % |
| `V_C7_slowenv` | `C7_log_slowenv_relvar` | 30.0 % |
| `V_B7_secondary` | `B7_log_sec_freq_ratio` and `B7_sec_height_ratio` | 14.5 % |
| `V_E1_tau_slow` | `E1_log_tau_slow` | 8.0 % |
| `V_E1_tau_fast` | `E1_log_tau_fast` and `E1_w_fast` | 7.5 % |
| `V_E2_h3` | `E2_log_h3` | 5.5 % |
| `V_C6_slowenv_tau` | `C6_log_slowenv_corrtime` | 5.1 % |
| `V_E2_h2` | `E2_log_h2` | 2.8 % |

- **One flag for each pair**, because the pairing was checked rather than argued: on all
  10.24 million rows the two members of each pair were never one substituted and one real.
- **The fast pair's flag keys on `E1_w_fast`** equal to 1, meaning no fast component is left to fit.
  `E1_log_tau_fast`'s value also carries a lag index and is only incidentally constant; the two
  agreed on every row, and `E1_w_fast` stays the right test if the lag clamp ever moves.
  `E1_log_tau_slow`, whose sentinel is log(1e6 × dt), has its own flag, `V_E1_tau_slow`.
- **Not flagged, each by measurement:** `C2_log_env_cv` (predicted at 5.6 %, measured at 0 rows);
  `A4_log_acf_decay`, whose point masses are the discreteness of an integer lag, not a
  substitution; `B6_log_rolloff_ratio`, at 0.2 %, under the 1 % threshold.
- **A comparison bug that reads as good news.** The first census cast the stored float32 rows to
  float64 before comparing them with log(1e-12). The two values are not equal, so every count came
  back 0: a clean table saying the problem did not exist. `derive_valid_flags` compares in the
  data's own type.

**The earlier design's conditioning row.** The earlier design conditioned its flow on one row per
observation: these 30 features, eleven more of a forced response (group G, a lock-in to the known drive
on a driven trace), the eight flags, log T_obs, and a last block that held the drive in forced mode or a
chi probe set in chi mode ([The chi mode of the earlier design](#the-chi-mode-of-the-earlier-design)).
Its training clipped each summary column at its own 0.1 % and 99.9 % percentiles (winsorisation), and in
chi mode rank-Gaussianised them in place of sbi's standardisation; the row, its standardisations and
its counts of pathological trajectories went with that design.

## The chi mode of the earlier design

The earlier design had a third kind of observation besides the spontaneous and the forced: chi, one
passive recording plus K single-tone driven recordings, the probes, each locked in at its drive
frequency to read the bundle's linear response χ. Its probes were placed in a band of 0.03 to 0.3 times
Ω₀, the peak frequency of the passive trace's own oscillation, driven at 0.15 times the force scale,
locked in over at most 64 cycles and masked below two, and packed into twelve slots that a
permutation-invariant encoder read. The last full chi retrain supplied six probes into those twelve
slots, and after masking about four were live ([The August 2026 retrain](#the-august-2026-retrain)).
Chi mode, its settings, its measurements and the commands that checked them (`probes`, and the
earlier design's `identifiability` modes) went with the earlier design
([Commands that are gone](command-line.md#commands-that-are-gone)); git history keeps the measurements
this page once gave. A set posterior reads driven recordings as its experiment describes them
([The experiment file](recordings.md#the-experiment-file)).

## The prior

The inferred prior is the product of two independent blocks, the non-dimensional parameters and the
rescale parameters (`core.SBI.prior_parts.ProductPrior`).

**The non-dimensional block is screened for stability**, in three stages, through
`core.SBI.Priors.prior.Prior.construct_prior`: a typed model's, the prior the window's Prior step and
the command line's `prior` build, on the model's own kernel, each parameter under its own name
(`core.SBI.set_prior.build_set_prior`):

1. **A census of the box.** Each round draws candidates from a scrambled Sobol sequence, uniformly
   over the linear box, and simulates them; a candidate is accepted when its trajectory stays
   finite. At the defaults on a CUDA card that is 50 rounds of 2,048 candidates.
2. **A random walk that densifies the accepted set** (`core.SBI.Priors.prior.Prior._walk`, shared by
   every model). Each round draws a batch of parents at random, with replacement, from every point
   accepted so far, and moves each by one normal step with one fixed standard deviation (0.01 by
   default) in the parameters' own units. A step is accepted when it lies inside the box and its
   trajectory stays finite. Rounds repeat until the accepted set passes its limit (175,000 by
   default) or a round accepts nothing.
3. **A mixture fitted to the accepted set.** The points are mapped into the box's unbounded latent
   coordinate, HDBSCAN clusters them there, and a Gaussian mixture with one component per cluster is
   fitted (one component when HDBSCAN finds none). Pushed back through the box, it is a prior whose
   support is exactly the box.

What the screen does, read from the code:

- **Stable means finite.** The only test is that the simulated trajectory stays finite over the
  screen. A draw that diverges inside the screen is rejected; one that runs away more slowly is
  accepted. That is why the screen's duration defines what "stable" means.
- **Every accepted point passed one test.** The census and the walk both integrate the whole
  stability duration, and the walk keeps only steps inside the box, so the clamp before the fit, to
  10⁻⁶ of the range inside a bound (`core.SBI.reparam.clamp_to_box`), moves only a point within
  that distance of a bound, by at most that distance. The prior's `log.txt` records both stages'
  counts:
  `[prior] stability sweep: kept <n> of <m> candidates over <steps> steps` and
  `[prior] fill: kept <n> new sets from <m> steps (<a> outside the box, <b> unstable); <total> sets in all`.
  The record itself stores its accepted count as unknown.
- **The walk spreads evenly.** Its parents are drawn from everything accepted, so no point takes more
  than a few steps, and the walk can go on from the points it added. Before 30 September 2026 it
  took the accepted points one at a time and gave each a whole batch of steps; at the defaults its
  budget ran out after the first ~72 census points, and about a quarter of the prior's weight sat in
  tight clumps around them. The census then screened only the first half of the duration, and the
  walk had no box check. A prior built before that date is that older construction.
- **The clusters set only the component count.** HDBSCAN's labels are used for their number alone;
  the mixture is fitted to every accepted point, the ones HDBSCAN calls noise included. On the
  master and tier-1 boxes nearly the whole box is stable, so the accepted set is close to even over
  it, and HDBSCAN finds one or two broad clusters or none, logging
  `No clusters found. Defaulting to 1 cluster` as a warning: expected there, and the prior comes out
  near-uniform over the box either way.
- **For every model, one accepted set gives one prior.** The mixture's fit starts from a fixed
  random state (`core.SBI.Priors.prior.GMM_RANDOM_STATE`), and the walk returns the accepted set
  sorted, so the fit is reproducible from its points. Nothing before the fit is seeded: the census's
  Sobol scramble, the walk's parent picks and steps and the screen's drawn starting points
  draw from the global random streams, and `prior` seeds none of them, so two builds over one box
  differ. That is why a set posterior names its prior by the mixture's fingerprint, not by its box.

The walk's step is an open question ([Open questions](#open-questions)).

**The rescale block is log-uniform for every name containing "scale"**
(`core.SBI.prior_parts.build_rescale_prior`). x_scale, t_scale and, on the master box, f_scale are
positive and span one to three decades, and a uniform prior would over-weight the high end.
Temperature, T, on the tier-1 box, is uniform.

**The box coordinate is linear.** `core.config.REPARAM_LOG_PARAMS` is empty, so for the built-in
models every parameter's box bijection, the coordinate the mixture is fitted in and the flow trains
in, is linear (a user model may declare its own log box). That coordinate is not how prior mass is
spread: the rescale block is sampled log-uniformly all the same.

- A geometric (log) box for f_scale was tried, to cure a mild tilt in its rank test, and the
  posterior trained under it was worse, in its coverage and in f_scale's own rank test.
- A geometric box on k, lam, x_scale and t_scale over-mixed those parameters in an earlier posterior.

So all stay linear. [Settings that are not speed dials](window.md#settings-that-are-not-speed-dials)
says which of the prior's settings change the prior rather than the time it takes, with the component
counts measured for two cluster sizes.

## The tier-1 constraint and temperature

**The master box samples one energy twice.** The gating-spring energy appears in the non-dimensional
block as n · beta (beta in units of k_B·T), and in the rescale block as f_scale · x_scale, a force
times a length. Nothing required the two to agree, and their ratio is an implied bath temperature.
Over the training rows of [the August 2026 retrain](#the-august-2026-retrain) it ran 14, 80, 286, 939
and 6,292 K at the 5th, 25th, 50th, 75th and 95th percentiles. The median is room temperature, so the
problem was spread, not bias: only about 2.27 % of the rows sat at a physical 280 to 310 K.

**Tier 1 derives the force scale from a temperature** (`core.SBI.derived`):

f_scale = n · beta · k_B · T / x_scale

- The bounds file declares `T in (280, 310)`, in kelvin, where the master box declares f_scale, and T
  is inferred. The prior stays a proper density over independent parameters; making f_scale a
  function of the other twelve would make it singular. The force scale is derived where a drive is
  built: the typed model's entry point declares its scale as n · beta · k_B · T / x_scale
  (`core.drives.entry_scale`), T staying a temperature in its own column, and the tone builder handed
  that index, which names T and no f_scale, raises a plain `RuntimeError`
  (`core.forcing.require_simulator_index`), not a refusal, before it builds a drive.
- k_B is in the cell's own units, derived from the units file (`core.sim_config.SimConfig.k_b_cell`):
  k_B = 1.380649e-2 pN·nm/K for the nanometre and piconewton master cell, so k_B·T = 4.1419 pN·nm
  at 300 K, the figure to check a derived force scale against.
- **Derive f_scale, never beta.** beta is a drift parameter, and the stability screen runs on the
  non-dimensional block alone ([The prior](#the-prior)). Deriving beta would make that block depend
  on the rescale block and invalidate the screen. Deriving f_scale confines the change to the rescale
  block, and the model never sees T.

**The derived force scale is a new distribution, not a relabelling.** Over the box's corners it runs
from about 0.19 to about 12,840 pN (0.21 to 12,426 pN at 300 K), where `master.txt` declares f_scale
in (1, 1000). The earlier design's chi probes were driven at 0.15 times the force scale, so the
physical drive a probe needed moved with it. On the card run of 29 September 2026, over a prior built at the smoke run's
size, the derived scale's median was about 714 pN, against about 32 pN for the master box's
log-uniform f_scale.

- The earlier design's training printed a `[tier1]` line before its first simulation: the derived
  force scale over the prior's draws at the 1st, 50th and 99th percentiles.
- The lines reported and never refused. Whether a drive of that size is reasonable is a judgement about
  the preparation, not a threshold for the code.

**Temperature enters only through the force scale.**

- On a spontaneous recording it has no effect: nothing is driven, and the force scale only ever divides a
  force.
- On a driven recording it sets the non-dimensional amplitude of the cell's drive, the physical amplitude
  over the force scale, so the driven trace depends on it.
- In the earlier design's chi mode every probe was driven at a fixed non-dimensional amplitude, and χ was the
  redimensionalised response over the physical drive: x_scale / f_scale times the non-dimensional
  response. So T divided every probe's |χ| by one common factor
  and did nothing else. Over its prior that factor moved log|χ| by at most log(310/280) ≈ 0.10.
- n and T enter the force scale only as their product n · T.

So in chi mode temperature was only weakly informed, and it is nearly degenerate with n.

**Measured on the tier-1 box at smoke size, on the earlier design**, on the card run of 29 September 2026 (four training
batches, a network of 256 hidden features × 10 transforms). These are indications at a tiny training
size, not the retrain's result:

- The degeneracy map at the tier-1 cell (chi, 4.5 s, six probes) gave
  temperature a gradient norm of 0.214 per kelvin, in units of the feature noise, and a unique handle
  of 0.134. Its |cos| with n was 0.92, a near-degenerate pair, as the product n · T predicts; with
  t_scale it was 0.49, and with x_scale 0.44. Its strongest features were the chi log-magnitudes.
- The calibration verdict was FAIL, which is expected at that size. Temperature's own rank test
  passed there (KS p 0.479) and failed in the calibration of the narrowing round on the same card, a
  round capped at five epochs, which trained six;
  neither reading decides anything at this size.

The Jacobian column and the product n · T together say that temperature is weakly informed in chi
mode and nearly degenerate with n, so its estimate is not a measurement of the bath temperature.

**Reported as an assumed input.** On a box that declares T,
`core.sim_config.SimConfig.assumed_params` is `("T",)`, and every report marks temperature as an
assumed input ([What a run shows](window.md#what-a-run-shows) says where). It is still inferred, and
a set posterior's calibration holds it to its coverage like every other parameter, whether or not the
data inform it; only the floor's average leaves it out and reports it apart
([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)). In the earlier
design it stayed in the calibration verdict and in the joint coverage test
([Reading calibration honestly](#reading-calibration-honestly) says why).

**Records carry the constraint.** Every record written from a tier-1 configuration has, in its
manifest's `config` block, a `"tier1"` entry (the relation, k_B in the cell's units and T's range)
and `"assumed_params"` (`core.artifacts.manifest.config_from_cfg`). A record therefore says what its
simulations were driven at without its bounds file.

**Tier 1 is opt-in by the box.** A run gets it only when its bounds file declares T in place of
f_scale (`core.SBI.derived.uses_derived_f_scale`); `master.txt`, the default master box, declares
f_scale.

- The tier-1 box has its own files, `Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt` and
  the cell
  `master_spont_tier1.txt` (T = 300), instead of an edited `master.txt`, so both boxes stay runnable
  side by side ([Input files](recordings.md#input-files)).
- A prior built on `master.txt` loads under `master_tier1.txt`. A prior is checked against the
  non-dimensional box alone: model, parameter set and order, box and log mask
  (`core.artifacts.store.ArtifactStore.load_prior`). The rescale block, T's uniform prior included,
  is rebuilt from the bounds file in use.
- The retrain uses the tier-1 box ([Decisions](retrain.md#decisions)).

**Beyond tier 1.** Tier 2 would constrain by the instrument: x_scale from bead or photodiode
calibration, and the sampling interval and recording length from the protocol. Tier 3 would
constrain by the population: the Ω₀ band a preparation actually produces, recorded as derived from
data. Both are open, and so is the alternative of fixing T at 300 K for a 12-dimensional box
([Open questions](#open-questions)).

## Reading calibration honestly

This section is the earlier design's calibration (`validate`: SBC, TARP and one verdict), which went
with that design; it stands as the record of how those calibrations were read, and the commands
and modules it names are gone. A set posterior is calibrated at a design
([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)) and judged by
[The pass rule](#the-pass-rule).

**The verdict** was PASS when both of these held:

- every inferred parameter's rank-uniformity test (SBC) reached KS p ≥ 0.05 ÷ the number of inferred
  parameters, temperature included, which keeps one 5 % false-alarm rate across all of them;
- the joint coverage test (TARP) reached KS p ≥ 0.05, over a coverage curve of a fixed 30 bins.

The bin count is fixed because the test's KS p-value compares the binned coverage curve with the
diagonal point by point: more bins make the same miscalibration fail harder, and sbi's own default
grows with the number of calibration datasets, which would tie the pass mark to that number. Since
sbi 0.26 the test scales its reference points to the range the calibration set's parameters span, as
it does the samples and the truths, so no parameter dominates by the size of its raw values. Under
sbi 0.25 the references were left unscaled and each parameter weighed in proportion to its raw
values, so the test was dominated by f_scale (1 to 1,000) on the master box and by temperature (280
to 310 K) on the tier-1 box, parameters whose own rank tests already cover them. Its ATC is now the
signed area between the coverage curve and the diagonal over the upper half of the grid: the old sum
times the grid spacing, at most a thirtieth of it at 30 bins. The references changed as well, so an
old ATC cannot be converted: TARP figures recorded before 1 October 2026, under sbi 0.25 (a record's
`env` block names its sbi), are not comparable with later ones.

Three things follow:

- **A FAIL is a result, not an error.** The calibration was written and returned all the same.
- **Temperature is judged like every other parameter.** Its rank test is valid whether or not the
  data inform it, and a temperature the flow mis-models is a real flaw. It was marked, not excused.
- **Every verdict carried one caveat.** t_scale's rank test rested on the calibration's
  (t_scale, T_obs) operating points, 200 by default, not on its 2,000 datasets, because every
  dataset in a batch shared its batch's t_scale. It had less power than the others.

**Reading the tests.**

- **Read the KS p-values, not `c2st_ranks`.** The rank-test table printed both, and about 0.58 is
  c2st's finite-sample floor, so a c2st rank score near it says nothing.
- **Read the pooled rank histograms beside KS.** At 2,000 datasets KS flags a mild miscalibration
  reliably, where 1,000 did not; the histogram shows how severe it is, and a near-flat histogram
  under a low KS p means a mild one.
- **A flat SBC means "not overconfident", never "informative".** A posterior that returns the prior
  is flat by construction, because calibration is a property of the joint distribution, not of any
  one conditional. An earlier chi posterior was flat on 12 of its 13 parameters, with a TARP KS p of
  1.000, and had every non-dimensional marginal at the prior.
- **A TARP KS p of 1.000 is not "perfectly calibrated".** A calibrated posterior and a wide,
  conservative one both sit at the ceiling, and the test has little power against a flaw in one
  parameter: it compares the coverage curve's 31 points with the diagonal's as two samples, and the
  flaw is spread over every parameter's distance. A simulated posterior over three times too narrow
  in one of 13 parameters still read 1.000, under either sbi. Under sbi 0.25, as for the reading
  above, the unscaled references also tilted the test toward the parameters with the largest raw
  values. The honest claim is "no detectable overconfidence shared by many parameters"; a flaw in one
  parameter is its rank test's to find.

**The best-fit table was not a recovery measurement.** The earlier design's inference drew a
figure, "Best fit — summary stats": the posterior draw whose simulated summary statistics lay closest
to the observation's, with its parameter values and an RMS z.

- Its ranking standardised each feature by its spread across the posterior's own draws, not by
  measurement noise. The score said the draw sat inside the predictive cloud, not that it was
  indistinguishable from the truth.
- It weighted every live feature equally, so along a degenerate direction the best draw was close to
  a free draw. In one run n came back within 4.5 % of its truth while its marginal ramped to the top
  of its box.
- Trust the table only where a marginal is sharp; elsewhere, read where the truth falls in the
  marginal.

**Informativeness.** Every test above measures calibration, and a posterior that returns the prior
passes them all. The earlier design's number for whether a run learned anything was the expected
prior-to-posterior KL, estimated as the mean of log q(θ* | x) − log p(θ*) over the calibration set
just simulated, so it cost no simulation; the calibration printed and recorded it.

- **Read its sign first.** It is not bounded below by zero: a flow that gives the truth less density
  than the prior does scores negative. A smoke-sized training (capped at five epochs, which trained
  six) measured −23.1 nats, the right answer for it: worse than the prior.
- **Never compare it with a figure measured on training rows.** The flow has fitted those rows, so a
  figure there is optimistic by an unknown amount. Compare posteriors on fresh calibration sets only.
- **It was joint:** one log-density ratio over every parameter together, temperature included.
  Temperature's own line in the per-parameter breakdown was marked "(assumed input)", and the total
  was not adjusted.
- **The breakdown was not a set of KLs.** The per-parameter figures were entropy reductions estimated
  from draws, how much narrower each marginal got: a marginal that moved without narrowing scored 0,
  and a widened one scored below 0. The per-direction figures were in the Fisher eigenbasis, in the
  order of its directions.
- For a narrowed posterior the total was still measured against the full prior, and was inflated by
  −log P(A) nats ([Narrowing rounds](#narrowing-rounds)).

**Pooled SBC over mixed probe counts.** In chi mode a calibration drew its probe count per batch,
over the mixture training saw, so its rank test pooled across counts. A pooled test can be flat while
each count is miscalibrated in compensating directions.

- A repeated calibration could hold the count, one stratum at a time.
- A repeat's own verdict was the rank-uniformity half only; the joint coverage half ran in the full
  calibration.
- Every repeat drew the same probe layout ([Open questions](#open-questions)).

**Repeating a calibration.** A calibration was repeated by its seed. Every draw but the chi probe
layout ran on a stream derived from the seed and a fixed calibration tag, so the stream never replayed
the one a training run seeded with the same number started on.

## Narrowing rounds

This section is the earlier design's narrowing round, which went with that design; the commands and
modules it names are gone. A set posterior is narrowed as
[Narrowing a set posterior](#narrowing-a-set-posterior) says, for every reason given here but one.

The earlier design's narrowing round (TSNPE) drew a region around one observation along a
posterior's Fisher directions, trained a new posterior on the prior restricted to that region, and was
valid only near that observation ([tsnpe](command-line.md#tsnpe)).

**Draw from the truncated prior, never the posterior.** The posterior only says where to look.

- Proposing from a density fitted to the posterior multiplies the likelihood in again every round,
  which tempers. Credible intervals contract as (L+1)^−1/2 after L rounds with no new information: at
  L = 4 they are 2.2 times narrower than the data support.
- SBC comes out flat all the same, because it validates the flow against the proposal it trained on,
  so no diagnostic here would notice.
- A test pinned the proposal instead: a wide prior, a narrow posterior and a region, and the
  proposal's width had to be the prior's over the region, neither the posterior's nor the posterior's
  over √2.
- Restricted to a region, the proposal is the prior up to a constant, so the round needs no proposal
  correction.

**The rules, and why each holds.** [Narrowing-round safety
rules](rules-and-traps.md#narrowing-round-safety-rules-for-a-set-posterior) gives each rule, where the code enforces it
and the test that pins it. The reasoning:

- **The truncated-prior rule** (a round drew from the prior restricted to the region, never from the
  posterior): proposing from the posterior tempers, and only a direct test would catch it.
- **The observation-digest rule** (a round refused unless the stored observation matched): a region
  deletes prior support for good, so it must be drawn around data that were recorded and are
  verifiably the same.
- **The narrowed-model rule** (a narrowed posterior was marked as such and never loaded or inferred
  as a broad one): its flow saw rows only inside its region, so anywhere else it extrapolates.
- **The eigenbasis rule** (the region was cut in the rotation's leading directions, flat ones left
  full width): a box in the physical parameters would cut the barely constrained ones on noise, and
  deleted support never comes back. In the Fisher eigenbasis the posterior was close to
  axis-aligned.
- **The unweighted-draws rule** (the region came from unweighted posterior draws, not best fits):
  choosing the best fits applies a second, undeclared likelihood, with the discrepancy measure as a
  hidden setting.
- **The generous-region rule** (a 99.9 % region, with the truth-outside rate watched): a region too
  wide costs only simulations, one too tight deletes support for good, and how often the truth falls
  outside is the honest failure rate.
- **The cost-on-screen rule:** a round is a full simulation campaign, so its budget was on screen
  before it started.
- **The region-carries-its-basis rule** (the child reused the parent's rotation, never recomputed it,
  skipped directions loaded on t_scale, and named its base prior): the rotation was not reproducible
  from one process to the next, so a box meant nothing outside the rotation it was measured in.
- **The calibrate-on-the-region rule:** the flow converges to the posterior under the restricted
  prior, so calibration draws from that prior, and a flat result certifies calibration on the region
  only.

**The t_scale override turned a box into a reweighting.** Every training batch of the earlier design
shared one (t_scale, T_obs) pair from a stratified Sobol schedule, and overwrote each row's t_scale
with it after the draw.

- Along a direction that loads on t_scale, that carries rows out of the box. The proposal becomes the
  smooth reweighting p(θ) · P(A | θ₋ₜ) / P(A), θ₋ₜ being every parameter but t_scale, and NPE does
  not correct a reweighting.
- The box stays an exact restriction only when no truncated direction loads on t_scale, and its
  interval along a direction that is the t_scale axis itself is a no-op.
- So a direction whose |V[t_scale, j]| exceeded 1/√d, the root-mean-square entry of a random rotation
  (0.277 at d = 13), was left full width, and the next eligible direction was truncated instead. On
  the card run's tier-1 round the first direction loaded 0.960 on t_scale and was skipped.

**The region's mass has a bound, not an equality.** The region is a box of per-direction intervals at
level q over k directions, and its mass is not the joint HPD region's. By the union bound it misses
at most k(1 − q) of the posterior's mass, so it holds at least 1 − k(1 − q): 99.5 % for five
directions at 99.9 %.

**The region was generous.** The default level was 99.9 %, and a level below 0.99 raised a
pre-flight warning, never a refusal.

**Every round reported its truth, inside and outside.** A round drawn around an observation simulated
from a cell reported, for every truncated direction, where the truth lay against the interval, and
recorded the answers in the new posterior's record. Each round's answer was kept, and a rate across
rounds was not. The round also printed how many of its recorded training targets lay inside the
region after the t_scale override, beside the fraction the rejection sampler accepted before it.

**The −log P(A) inflation was printed, not corrected.** A narrowed posterior's informativeness was
still measured against the full prior, so its joint KL was inflated by −log P(A) nats. The
calibration printed the amount beside the kept fraction, and nothing subtracted it.

**Left open when the design went:** pooling rows across rounds, the batch-by-scale t_scale override,
and changes to how the Fisher eigenbasis was built. [Open questions](#open-questions) says what is
unknown about each.

## Identifiability limits

How far recordings narrow a parameter depends on the model, on what is recorded, and on what the
training made of it. The reasons below come from the model itself and hold for any design. The
figures come from development-sized trainings of the typed 3D model, read in December 2026: one
posterior trained on the position `x` and the open probability `p` together (the experiment
`development-two`) and one trained on the position alone (`development`), each the average of three
trainings of an hour on the card, over the tier-1 box. They show what the readings say and how large
the effects are at that size. The readings of the full-size training are to replace every one of
them.

**Three readings PRISM makes.** The window's step 4, Checks, makes the first two and its step 1 the
third ([The identifiability report, the map and the rough
report](window.md#the-identifiability-report-the-map-and-the-rough-report)), and so does the command
line ([identifiability](command-line.md#identifiability)).

- **The trained report** reads a set posterior as its calibration does, at each design and with each
  set of variables its training drew. It gives each parameter's narrowing, the posterior's spread as
  a share of the prior's, and the combinations of parameters it narrows, the least narrowed first.
  At a threshold it says which variable is needed for which parameter.
- **The local map** reads what the representation a posterior learned can tell of each parameter
  near a few points of the box, as a Fisher information.
- **The rough report** reads the same from the statistics alone, before any training.

The information of the last two is a normal reader's: what moves the mean of the numbers read, and
what moves their covariance over replicates, read with that covariance measured. A parameter seen
only through noise moves the numbers' spread, and is read through it even where it moves no mean.
What moves only their higher moments is not counted, so that the figure is a lower bound there. The
spread's part is read only where the replicates outnumber the numbers read by enough (each half of
them by five or more) to whiten it twice, independently. With fewer, or read by a cloud, the
information is the mean's alone, again a lower bound (but where so few replicates shrink the
covariance, which biases it by a factor no reading knows), and a parameter that moves only the
numbers' spread reads 0 there, which the record says.

**Three parameters are seen only through noise.** In the typed 3D hair-bundle model
(`HAIRBUNDLEGATINGSPRING3D`), n, temp (the adaptation motors' temperature relative to the bath, 1
being thermal) and tau_c appear in no drift term.

- n enters all three noise amplitudes: the bundle `x`'s √(2/(n·beta)), the motor `xa`'s
  √(2·temp/(n·beta·lam)) and the channels' variable `c`'s √(2·tau_c·p·(1 − p)/n)/tau (`c` follows
  the open probability `p` and is the calcium feedback on the motor's force).
- temp enters only the motor's, and tau_c only the channels' variable's.

So recordings of the position see these three only as latent noise propagating into the
displacement, and no retraining, feature repair or reparameterisation gives them a handle the
displacement lacks. In the August 2026 retrain they dominated the three least-constrained directions
([The August 2026 retrain](#the-august-2026-retrain)).

**The position alone barely constrains them.** Each figure is the posterior's spread as a share of
the prior's at the bench design, so that 1 tells nothing new. The first two columns are one
posterior, the average trained on both variables, read with both and with the position alone.

| Parameter | x and p | x alone | Trained on x alone |
|---|---|---|---|
| n | 0.748 | 0.812 | 0.770 |
| temp | 0.904 | 0.901 | 0.890 |
| tau_c | 0.914 | 0.947 | 0.930 |

More recordings of the development experiment's family changed this little: from its two spontaneous
recordings to its largest design, with the position alone, n went from 0.819 to 0.803, temp from
0.919 to 0.903, and tau_c stayed at 0.944 (the first posterior's figures). They are not the only
weak ones. The channels' gating energy delta_E (about 0.97) and the bath temperature T (about 1.02)
narrow least of all the parameters, with either set of variables.

**What the open probability adds.** Read with `p` beside `x`, the same posterior narrows n by about
0.07 more and tau_c by about 0.035 more, at each of the three designs, and temp no more at all. Ten
of the thirteen parameters narrow further (beta the most, by 0.10, then n and lam by 0.07, tau by
0.06 and s by 0.055); temp, delta_E and T do not. The posterior's log ratio, which bounds from below
what a design tells, rises by 1.1 to 1.3 nats, from 12.9 to 14.1 at the spontaneous pair, from 13.2
to 14.3 at the bench design and from 13.5 to 14.6 at the largest.

That comparison is within one posterior, between its two ways of reading. **Against a posterior that
gave its whole training time to the position, the log ratio shows no gain.** Trained on `x` alone
for the same hour, that posterior reads `x` alone at about 15.8, 16.2 and 16.5 nats at the three
designs: 1.65, 1.83 and 1.92 nats above the two-variable posterior read with both variables. That
lead is between two averages of three trainings; the three on the position alone differ among
themselves by 1.2, 1.5 and 1.6 nats at the same designs, not far under it. What differs between the
two posteriors is the training. The two-variable one shares its hour between the sets of variables,
half its rows holding the position alone, and made 26 passes in it against 48 or 49, so that its own
reading of the position alone is about 3 nats behind. With the passes made equal at 26, which takes
the position alone about 33 minutes a training, the two-variable posterior read with both is the one
ahead, by about 0.7 to 0.8 nats. The log ratio is only a lower bound, and a difference between two
posteriors tells how far each was trained as well as what each variable holds. So these trainings
show that within an hour, by the log ratio, which is over all the parameters together, the open
probability did not repay the passes it took. They do not show what it adds when both trainings are
long enough to settle: that is for the full-size run to say, where the hours are shared between the
sets of variables again.

Parameter by parameter, most come out ahead all the same. Against that same posterior (the table's
last column), at all three designs and in every reading made of them, the two-variable one read with
both narrows seven of the thirteen further: beta by 0.047 to 0.077, s by 0.036 to 0.061, f_max by
0.021 to 0.046, tau by 0.017 to 0.039, tau_c by 0.016 to 0.025, x_scale by 0.015 to 0.027 and n by
0.012 to 0.035. Three come out less narrow: temp by 0.013 to 0.039, k by 0.012 to 0.032, and T,
which neither posterior narrows, by 0.006 to 0.013. lam, delta_E and t_scale go one way in some
readings and the other in others. The log ratio also counts how the parameters vary together, which
no one parameter's narrowing shows, so the two need not agree.

Read with the position alone, the two-variable average also missed the pass rule's floor at the
spontaneous pair by a little, 0.699 against 0.69, and so did not pass the rule, though it held
everything else the rule asks ([The pass rule](#the-pass-rule)).

**What the open probability is needed for.** A claim is made at a threshold: a variable is needed
for a parameter when the posterior narrows it to the threshold or below with the variable, at some
design, and never without it. A posterior trained without the variable then confirms the claim, when
it stays above the threshold at every design, or goes against it. The development reading took a
threshold of 0.70, because three parameters lie about it; another threshold claims other parameters.

| Parameter | On the average of three | On its three trainings, one by one |
|---|---|---|
| tau | Claimed and confirmed | Claimed and confirmed on two; on the third the position alone reaches 0.70 |
| f_max | Claimed, and too close to call: the training on the position alone stands at 0.705 in one reading and at 0.692 in another | Claimed on one and not confirmed; on two the position alone reaches 0.70 |
| beta | Claimed and not confirmed: the training on the position alone reaches 0.70 at all three designs | Claimed on one and not confirmed; on two the position alone reaches 0.70 |

So tau's is the only claim that holds on the average and on two of its three trainings, and with
little room: the posteriors trained on the position alone narrowed tau to 0.714 on the average and
to 0.701 on one of the two trainings. The position itself cannot be judged, since that training
never drew the open probability alone.

**A claim near its threshold is not settled.** Reading the same posterior again, on another 1,000
observations of the same design, moves a parameter's narrowing. Over the pairs of readings made here
half moved by less than 0.005, about a fifth by more than 0.01, and the most, beta's, by 0.025.
f_max's claim was confirmed by 0.005 in the report; a second reading of the same posterior put f_max
at 0.692, below the threshold, where the claim is not confirmed. Neither reading is the right one: a
narrowing within about 0.02 of the threshold may fall on either side of it, and that is so of the
reading with the variable as much as of the one without. Run the report again before leaning on such
a claim, since each run draws recordings of its own, and say how far from the threshold it stands.
tau's claim on the average held when read again, at 0.726 without the open probability and 0.695
with it, so it too stands close. The gaps between the columns of a report are the finding, and a
claim is a way of reading them at one level.

**The weakest directions are not one combination.** The maps of the two-variable posterior were read
at the bench design at nine points: a cell file and eight draws of the prior. At each, with either
set of variables, two to eight of the thirteen directions carry no more information than noise
makes, as the average reads them; its single trainings give two to nine. (An eigenvalue below 0 can
only be noise; counted here are those no larger in size than the lowest.) The parameters that are
weak change with the point as well. Each parameter's information, read with the others known, is
under 1, less than the prior tells, for T at all nine points, for tau, tau_c and delta_E at five or
six, and for temp at two or three. At two of the draws temp and T are the weak ones; at four others
T, tau, tau_c and delta_E are, and temp is read well.

The weakest direction turns from one point to the next, for two reasons that must be told apart:

- Noise. The two halves of one point's simulations put it 55 to 60 degrees apart at the median of
  the single trainings' readings (46 and 54 in the average's), so at many points it is only loosely
  read, and a turn between two such points shows nothing.
- The points themselves. Between two points it turns by 80 to 85 degrees at the median, where 90 is
  the most two directions can be apart, and in about half the pairs (137 of 288, over both sets of
  variables, the three trainings and their average) by over 10 degrees more than the noise angle of
  either point. At the points the average reads best the halves put it 12 to 34 degrees apart, and
  between those points it still turns by 55 to 89. Noise alone does not explain that.

So the maps show a weak space, of a size and a make that change over the box, with T in it at every
point read. They show no one product of powers that the data cannot see anywhere in the box. More
simulations would read the directions better, but would not make the points read well already agree.
Read no formula from a weakest direction whose noise angle is large, and take one whose noise angle
is small as that point's alone.

**The statistics hold more than the representation learned.** At the same points, for two
spontaneous recordings and two driven ones, the rough report read far more information than the
trained representation's 32 numbers hold. At the cell, k reads 1.6 million from the statistics and
18 thousand from the representation; for k, beta, f_max and s the statistics read more at each of
the eight points both readings could be taken at, from about twice as much to more than five
thousand times. That is room for a representation to learn more. It is not a forecast of how far a
posterior would narrow: the information is local to a point, a normal reader's, and each parameter's
is read with all the others known, which no posterior has.

These maps and rough reports were read while both counted what moves the mean alone. Both now count
what the numbers' scatter tells as well, so the figures above leave that out, and a parameter seen
through noise may be read less weakly than they show.

**What could reach them.** More recordings of the kinds the development family draws did little.
What is left is a different observation:

- replicate recordings read for their own sake, for all three, and the thermal tail's level for n
  ([Open questions](#open-questions));
- another variable. An experiment file can describe any expression of the model's variables,
  intermediates and parameters, and a posterior is trained on one variable or several ([Several
  variables](#several-variables)); five of the hair bundle's nine experiments record `x` and the other
  four record `p` beside it ([The hair bundle's
  experiments](recordings.md#the-hair-bundles-experiments)). The open
  probability gave n and tau_c a little and temp nothing. temp enters only the motor's noise, and none of
  the nine records the motor.

On a tier-1 box, as here, a driven recording already gives n a second route, through the derived
force scale that divides the drive, which it shares with the bath temperature T as the product n · T
([The tier-1 constraint and temperature](#the-tier-1-constraint-and-temperature)).

**The earlier design's Fisher analysis was measured on clean features.** Its rotation, its
eigenvalues and its least-constrained directions came from a Jacobian of the features standardised
by their noise measured locally, at each operating point: each feature's spread over an ensemble of
single trajectories there, 192 runs at the default settings, floored at 1e-9. It did not use the
training-set standardisation that the conditioning repair replaced
([Conditioning features](#conditioning-features)).

- So its findings were not artifacts of that contamination: a gradient small against trajectory noise
  is small whatever the flow can see.
- The repair let the flow see what the features carried. It could not add information the observable
  never held.

**A clean loss plateau reads as a limit in the data.** Train and validation losses that track each
other and plateau well before the best pass, the validation loss no longer descending as it nears
its best, say the wide marginals are an identifiability limit, not under-fitting, as in the August
2026 retrain. The passes between the best one and the stop show no improvement by construction, so
they are not the plateau to read. In the earlier design a plateau did not read as a limit for every
axis: for t_scale, T_obs and the probe design, whose effective sample size was probably the batch
count, it might have said nothing about convergence.

## The August 2026 retrain

The last full chi retrain before the conditioning repair and the tier-1 box: 5,000 batches × 2,048
rows, 10.24 million simulations, finished on 23 August 2026. It ran on the master box with f_scale
inferred, at the chi band, drive and lock-in ceiling that [The chi mode of the earlier design](#the-chi-mode-of-the-earlier-design)
describes, with six probes supplied into twelve slots. Its artifacts no longer exist, so none of this
can be re-run; the numbers stand as a record. A second run, 10,000 × 2,048 on the master box with the
repaired conditioning, completed on 29 August 2026 and was never characterised: no full-size
calibration or informativeness exists for it, and its artifacts are gone too.

- **Calibration was excellent.** The SBC rank histograms were flat on all 13 parameters, t_scale's
  on fewer independent values than the rest
  ([Reading calibration honestly](#reading-calibration-honestly)), and the rank CDFs and TARP sat on
  the diagonal.
- **Prediction was over-dispersed.** The posterior predictive check covered 99.1 % at a nominal 90 %
  (mean |z| 0.490), and its 95 % band was 2 to 3 times the observation's envelope. The intervals were
  honest and far too wide.
- **The loss ruled out under-fitting.** Train and validation loss tracked each other and plateaued
  from about epoch 90; the best validation loss came at epoch 110, and training stopped at 130 on its
  20-epoch patience. A clean plateau well before the best epoch points to an identifiability limit,
  not to too few epochs.
- **t_scale alone is the best-constrained direction**, with nothing else loading above 0.02.
  - k loads on the second and fifth directions (with s and f_max on the second, beta and s on the
    fifth), both at the well-constrained end of the ordering.
  - The three least-constrained directions are dominated by n, temp and tau_c
    ([Identifiability limits](#identifiability-limits)).
  - The eigenvalues were not stored, so this is an ordering and a set of loadings without a scale:
    whether the best direction is ten or a million times better constrained than the worst cannot be
    recovered. The earlier design's later rotated posteriors recorded them in their own records; the
    rotation went with that design.
- **Eigenvectors were columns.** V held one direction per column (w = z @ V). This run's rotation was
  first read from a copy saved transposed, which has the same shape and is just as orthogonal, so
  nothing flagged it, and each parameter's row was read as a direction. Only the correct orientation
  is given here. The earlier design's loading later refused a posterior whose recorded rotation was
  not the one inside its own training prior.
- **Only 6 of the 12 chi slots were filled**, and after masking, the predictive check's zero-variance
  count came to about four live probes ([The chi mode of the earlier design](#the-chi-mode-of-the-earlier-design)).
- **Its "more capacity will not help" was measured on the broken conditioning.** The plateau was read
  to mean that more epochs, a larger flow or more simulations would not help. But that flow could not
  see two of its own channels ([Conditioning features](#conditioning-features)), and a larger network
  may use what the repair restored. A retrain of the earlier design was therefore to train a larger
  network, 256 hidden features × 10 transforms. None was made: the next retrain is of the design of
  sets of recordings, whose flow is the set trainer's own, 128 wide and 8 deep
  ([Decisions](retrain.md#decisions)).

## The fused simulator against today's

The earlier simulator, in this section's heading, is the earlier simulator: the comparison was made
while it still ran, and it went with the earlier design.

An experiment's recordings are simulated, by default, on the fused simulator: every recording by one
thread of one kernel, generated from a model of one's own and compiled at run time, on the card or,
as a copy of the same text, on the processor
([The fused simulator](architecture.md#the-fused-simulator)). Of what a user runs, the command line's
[sets train](command-line.md#sets-train) simulates on it, through the set simulation call, and a
typed model's prior is screened on it, with no drive (`core.SBI.set_prior.build_set_prior`, sharing
`core.SBI.Priors.prior.Prior.construct_prior`), as the window's Prior step and the command line's
[prior](command-line.md#prior) build it. The earlier simulator, which it replaced,
went with the models PRISM once built in. What the fused simulator computes, set against what
today's computed while it was there:

- **The printed arithmetic is the plain stepping's, as today's compiled step's was.**
  `core.Models.cuda_model` prints the model's drifts, noise amplitudes, intermediates and channels in
  the arithmetic of the plain stepping (`core.Models.stepping`), the forms today's compiled step
  computed on the card: each intermediate whose value is a number written into its readers, and a
  noise strength that is a number doubled in double, and rounded once. That equals
  the model's own functions, which read an intermediate as its own value and double a strength's
  float32, wherever writing the number in changes no rounding, as in the typed 3D model and the other
  models PRISM then shipped. The two
  part by float32's rounding where a number intermediate joins a run of numbers once written in, the
  run then folded in double, and in the noise amplitude of a strength that is a number below
  float32's smallest normal number. Compiled without contraction into fused multiply-adds, every
  printed intermediate, drift, noise strength, noise amplitude and channel of the typed 3D model, of the
  suites' small models, and of a synthetic model that uses every function and every power of the grammar, is that
  arithmetic to the bit at random points of its box; with the contraction a kernel is compiled
  with, it is within 1e-5 of the value and 1e-6 of its column's largest
  (`tests/test_kernel_printer.py`). The reference it is held to is the plain stepping's evaluation
  (`core.Models.stepping`: the same forms as closures, in eager torch).
- **The step, on shared normals.** The kernel's reference is the plain stepping, which steps those
  forms one fine step at a time in eager torch, in the kernel's order of operations, on unit normals
  handed in. Handed the same unit normals and the same drive as the stepping, the kernel of each of those
  typed models steps as it does, over a settling and then frames, spontaneous and, for the typed
  3D model, driven: compiled without the contraction into fused multiply-adds, on either step, to
  the bit at every frame and in the final state; compiled with it, as every call's kernel is, within
  1e-4 (`tests/test_fused_kernel.py::test_the_plain_step_is_the_steppings`,
  `::test_the_corrected_step_is_the_steppings`). Measured on 512 rows over 300 fine steps with the
  contraction, the largest difference was 8.4e-6 for the typed 3D model's plain step and 4.6e-6 for
  its corrected step, and below 1.2e-6 for SHM and SHM2. On the processor, in single precision, the
  stepping was today's compiled step to the bit, both steps, on the typed 3D model and on the
  synthetic model, as `tests/test_stepping.py` held it until today's step was deleted; on the card
  torch's fuser contracted today's step into
  fused multiply-adds as well, and the two part by float32's rounding: measured from the same states,
  by at most 4.2e-7 in one step of the typed 3D model. Set against today's card path directly,
  before the stepping took its place, the kernel's plain step was today's to the bit, and its
  corrected step within 1e-4: bit for bit for SHM and SHM2, and for the typed 3D model at about 78 %
  of its frames, the rest within 2.3e-6.
  A power of exactly 4 was the one known exception to the plain step's equality there: torch's
  fuser computes it as the square of a square, where the printer writes `powf`, as torch's own
  kernels compute it, and the two round apart in the last place. Measured on the drift −x + 0.1 x⁴,
  99.92 % of the frames were equal to the bit, the largest difference 1.5e-8, while the powers 2, 3,
  5, −2, 0.5, −0.5, 2.5 and 2.0000000001 were all equal to the bit. The typed 3D model has no power
  of 4.
- **The drive's phase, formed exactly.** Today's tone is built in single precision on the clock's
  single-precision times (`drives.carrier`, through `forcing.build_nondim_force_tensor`), and its
  phase drifts as the time grows: over a recording of 60 s at 226 Hz, at a time scale of 3.55 ms
  (12 fine steps a 1 ms frame), it is off its exact form by up to 0.82 % of its amplitude. The kernel
  forms a tone's phase in cycles: its cycles a fine step, computed in double on the host and split
  into a float and the float of the rest, times the step's count, the product rounded explicitly
  and taken with its exact error, then reduced to a fraction of a cycle, right to about 1e-7 of a
  cycle while the count stays below 2^24, the bound on the fine steps a recording may take on
  either side of its first frame. A step switches on at the first fine point at or after its onset,
  found in double on the host, and an exponential counts from its exact onset. Every fine point of
  a tone, a triangle, a step and an exponential then lies off its exact form by at most 2e-6 of its
  amplitude, on that clock over 60 s, and on a clock of a time scale for each row with onsets inside
  the settling (`tests/test_fused_kernel.py::test_each_drive_kind_follows_its_exact_form`, which
  also holds today's tone off its exact form by more than that and by less than 2 % of its
  amplitude, and `::test_the_drive_is_exact_at_a_time_scale_for_each_row_and_onsets_in_the_settling`).
  In the full-size comparison below, over 10 s at 31.64 Hz, the drive the card's kernel recorded at
  the frames differed from the earlier simulator's, whose record evaluates the tone at the frames' times
  in single precision, by at most 1.81e-4 of its amplitude, and the processor's copy's from the
  card's by at most 1.08e-7 of it.
- **The law, against today's.** The comparison below was run against the earlier simulator while it was
  there, and its second half, the processor's copy against the card's kernel, was kept by a card test
  of the simulation of an experiment's recordings until that simulation was taken out; the copy is
  now held to the card on shared normals ("The card and the processor's copy", below). That test
  simulated the typed 3D model at three parameter
  sets (the master cell's, and two drawn from the master box that the stability screen keeps):
  1,024 recordings of 4 s a side, spontaneous and at the acceptance experiment's tone, 2 pN at
  31.64 Hz, at the master cell's scales on the master box, each side's starts and noise drawn under
  a seed of its own, so that the sides are independent samples. For each recording it takes the log
  of its spectrum (Welch's, Hann windows of 1 s overlapping by half) in 12 bands spaced evenly in log
  frequency from 1 to 450 Hz, five quantiles, its mean and its spread, and at the tone the amplitude
  and the phase of its lock-in. For each statistic the difference of the two sides' means over its
  standard error had to be below 4.5 in size, for the processor's copy against the card's kernel: 120
  statistics (240 with the card's kernel against the earlier simulator). When it was written the largest in
  size was 2.67 for the card against today (the log power from 270 to 450 Hz, the first of the two
  drawn sets, spontaneous) and 3.27 for the copy against the card (the log power from 12.7 to
  21.2 Hz, the same set, at the tone). The copy is set against the card on samples of its own
  because under the card's key it draws the card's Philox words, and would agree with it trivially.
  The same comparison was made at full size, through the simulation of an experiment's recordings
  PRISM then had, on 30 November 2026 on
  an RTX 5070 Ti: the typed 3D model at eight parameter sets (the master cell's, and seven drawn from
  the master box that the built-in Nadrowski model's stability screen kept), on the master box at
  the master cell's scales, the acceptance experiment's channel x with no measurement noise, in two
  recordings of 10 s, spontaneous and at the tone, 2,048 recordings a side for each set and
  condition, each side's starts and noise drawn under seeds of its own. Its statistics were finer:
  the log of the spectrum in 24 bands from 1 to 450 Hz; the quantiles 0.01, 0.05, 0.25, 0.5, 0.75,
  0.95 and 0.99; the mean; the standard deviation; and at the tone the lock-in's amplitude and phase.
  The card's kernel against the earlier simulator gave 544 statistics, the largest 3.818 in size (the log
  power from 58.7 to 75.7 Hz of a spontaneous recording), and every one of the 65,536 recordings
  finite; the processor's copy against the card's kernel, at the master cell's set with 256
  recordings a side, 68 statistics, the largest 1.963 in size. Both are below the bar of 4.5.
- **The card and the processor's copy.** For one key the copy draws the card's Philox words, word
  for word (`tests/test_cpu_kernel.py::test_the_copy_draws_the_cards_philox_words`), and turns them
  into normals with its own maths library: sin and cos of π times a number by their series in
  double, rounded once, and the other functions from the C library Zig links, neither NVIDIA's nor
  those torch's kernels call. Its printed arithmetic, each operation rounded once and no product
  contracted into a sum, follows the same reference as the card's, within 1e-5 of the value and
  1e-6 of its column's largest
  (`::test_printed_expressions_match_the_closures_on_the_processor`); and over the card's short
  integration of the typed 3D model its frames, the drive at them and its final states follow the
  card kernel's within 1e-4, on both steps, spontaneous and driven
  (`::test_the_copy_follows_the_card_on_shared_normals`). Measured over 256 rows, 47 to 55 % of its
  frames were the card's to the bit, the rest within 5.4e-6.
- **The speed.** Measured on 30 November 2026 on an RTX 5070 Ti, at the training geometry: 2,048
  rows of one spontaneous recording on the master box at the master cell's values, at the kept
  draws nearest the median and the 99th percentile of a recording's fine steps (6,809 frames at a
  time scale of 6.96 ms, and 23,333 at 3.55 ms). The kernel's own launch took 17.0 ms and 105.7 ms,
  against the earlier simulator's 0.727 s and 17.05 s on the card (its captured graphs replayed, under
  a memory limit of 6 GiB, the longer in four batches of 512): 42.7 and 161 times as fast. A whole
  call through the simulation of an experiment's recordings PRISM then had took 25.0 ms and
  118.4 ms: 29 and 144 times. A call costs more
  than its kernel, the most at many recordings a row
  ([The fused simulator](architecture.md#the-fused-simulator), its "Memory"). On the processor, 64
  rows of one recording at the median geometry took the processor's copy 33.3 ms through the call,
  against the earlier simulator's 25.0 s on the processor: about 750 times as fast.
- **A power near 2, 3 or −2 on the processor.** torch's own processor `pow` takes a power whose
  exponent is within float32's rounding of 2, 3 or −2, but not exactly it, by its base's layout:
  as the product for a contiguous base, which is what the card computes whatever the layout and
  what the printer writes, but as the power of the double exponent for a strided one, which is not
  a number at a negative base. So the earlier simulator on the processor gave NaN there, where the
  fused simulator, on the card and on the processor, gives the product. The typed 3D model has no such
  exponent.

## The statistic sets

The hybrid representation ([The hybrid representation](#the-hybrid-representation), below) reads,
beside its learned part or in its place, numbers that named, versioned statistic sets compute from
each recording (`core.SBI.statistic_sets`, the generic set's code in `core.SBI.generic_set`; how
they are computed is under
[The hybrid representation](architecture.md#the-hybrid-representation) in Architecture). A set is
chosen whole, or some of its numbers by name or by group, and a flag comes with the numbers it marks,
so that no number is read without the flag that says whether it is a measurement. PRISM has three sets,
two read on each variable's recording and one on each pair of a recording's variables; the command
line's [sets train](command-line.md#sets-train) chooses them with `--set`, and the window's step 1,
Model and options, under "Rarely changed".

- **The generic set** (`generic`, version 3) is computed the same way for any model, from a
  recording of one channel: 73 numbers, the 47 of its version 2 first, then 26 driven numbers read
  at the tones of a driven recording's drive, which a spontaneous recording reads as 0. Each of the
  47 is read off the recording standardised by its own mean and standard deviation, which travel
  beside the numbers as the recording's offset and log scale, so that an offset or a scale of the
  recording changes none of them; and frequencies are in cycles a frame and lags in frames, so that
  every band edge and every lag is fixed whatever the model's time scale. Its groups are `spectrum`,
  `peak`, `rolloff`, `autocorrelation`, `amplitude`, `around_peak` and `shape`, and `driven` for the
  26; the set chosen without `driven` reads version 2's 47 numbers, bit for bit.
- **Today's features** (`features`, version `core.SBI.statistics.FEATURE_SET_VERSION`, 1) are groups
  A to F of [Conditioning features](#conditioning-features), 30 features, and their eight flags,
  computed by calling today's code as the earlier design's training computes them, on the recording in the
  channel's units at the frame interval in the cell's time unit; its groups are the letters `A` to
  `F`. Group G, the response to a tone, has nothing to read in a spontaneous recording and is left
  out. They keep today's definitions, sentinels and flags, and are not held to what the generic set
  guarantees: today's code computes in sub-batches of 256 rows, so a row's features depend on the
  rows reduced beside it, and in their ill-conditioned numbers can move far past their last bits
  when those change. A training that reads them therefore reads, at an inference, numbers that
  depend on the recordings given with each.
- **The between set** (`between`, version 1, `core.SBI.between_set`) is a set of pairs: it reads two
  of a recording's variables, how they move together, and so is read only on a recording of several,
  on each pair of them ([Several variables](#several-variables) and
  [The between set](#the-between-set), below): 19 numbers, the coherence in 9 bands (group
  `coherence`), the cross-correlation at 9 lags (group `cross_correlation`), and the flag
  `both_kept`, which marks all of them.

**The generic set's 47 numbers.** A recording of N frames, at least 4, gives z, the recording less
its mean over its population standard deviation; X, the real FFT of z zero-padded to 2N, so that
bin k, from 0 to N, lies at k / 2N cycles a frame; and P = |X|², its power. Logs are natural, and a
ratio whose denominator is 0, as a constant recording's are, reads 0.

| group | numbers | each |
|---|---|---|
| `spectrum` | `band_01` to `band_12` | the log of the fraction of the power above DC that falls in each of 12 bands, their 13 edges log-spaced from 0.001 to 0.5 cycles a frame, floored at 1e-12 |
| `peak` | `peak_freq`, `peak_width`, `peak_clear` | the log frequency of the largest value of P smoothed over 5 bins, DC and the bins below 2 / N cycles a frame left out; the log of the peak's half-power full width above its floor over its frequency, read at the widest smoothing that resolves it: P smoothed over 2h + 1 bins for h of 0 and each power of two (each kept bin, every max(1, h // 2), the mean of the bins within h of it), the top the largest smoothed value within max(2, 2h) bins of the peak, the floor the lower decile of the smoothed values from half to twice the peak's frequency (at most half the top), each side found at the nearest smoothed bin at or below the mean of the top and the floor and placed by linear interpolation, and, for h above 0, the smoothing's own 2h + 1 bins taken out of the width w found as sqrt(w² − (2h + 1)²), nothing taken out at h = 0; the widest smoothing at most 0.8 of the w it finds, with both sides within half to twice the peak's frequency, is read, and the unsmoothed P's width, as found, when none is; and a flag, 1 when P smoothed over 21 bins is, at the peak, at least 4 times its lower median over the bins from half to twice the peak's frequency, and the recording is not constant |
| `rolloff` | `rolloff` | the least-squares slope of the log of the mean power in 8 sub-bands, their edges log-spaced from 0.05 to 0.5 cycles a frame, against the log of their centres |
| `autocorrelation` | `acf_1`, `acf_2`, `acf_4`, ..., `acf_128` | the inverse FFT of P at the lag over its value at lag 0 (Wiener-Khinchin): the autocorrelation at lags of 1 to 128 frames, without wrapping round, z being zero-padded |
| `amplitude` | `hermite_3` to `hermite_6`; `quantile_05`, `quantile_25`, `quantile_50`, `quantile_75`, `quantile_95` | the Gram-Charlier coefficients mean(He_k(z)) / k!, He_k the probabilists' Hermite polynomials; numpy's linear quantiles of z at 0.05, 0.25, 0.5, 0.75 and 0.95 |
| `around_peak` | `envelope_cv`, `inst_freq_spread`, `phase_diffusion`, `envelope_freq_corr` | from the analytic signal of z band-passed about the peak (flat within a quarter of the peak's frequency of it, tapered as a squared cosine to nothing at half of it; a twentieth of the frames dropped at each end): the envelope's standard deviation over its mean; the instantaneous frequency's standard deviation over the peak's frequency; the variance of the unwrapped phase's change over τ frames, τ four periods of the peak rounded to whole frames, over 2τ and over 2π times the peak's frequency; and the correlation of the envelope with the instantaneous frequency. All four read 0 when `peak_clear` is 0 |
| `shape` | `irreversibility_1`, `irreversibility_4`, `irreversibility_16`; `increment_kurtosis_1`, `increment_kurtosis_4`, `increment_kurtosis_16`; `bicoherence_peak`, `bicoherence_mean`; `crossing_cv`, `crossings_enough` | mean(d³) / mean(d²)^1.5 and mean(d⁴) / mean(d²)² − 3 of the increments d = z[t + l] − z[t] at lags l of 1, 4 and 16 frames; the squared bicoherence of the peak with itself (0 when `peak_clear` is 0), and its mean over the 15 pairs of 0.01, 0.02, 0.04, 0.08 and 0.16 cycles a frame, each with itself and each other; the standard deviation of the intervals between upward crossings of 0, each placed by linear interpolation, over their mean; and a flag, 1 at three crossings or more, without which `crossing_cv` reads 0 |

`peak_clear` marks the four numbers around the peak and `bicoherence_peak`, and `crossings_enough`
marks `crossing_cv`; each of the flags is chosen with any number it marks.

**The generic set's 26 driven numbers.** A driven recording's tones are at most two of its drive's
sinusoidal components, each a frequency f and the entry point it drives, read in order of frequency,
tone 1 the lower (two at one frequency in order of entry point, so that the order they are given in
does not matter); f is in cycles per unit of the frame interval's time (Hz for a frame interval in
seconds), and a component of another kind (a step, a ramp, a square wave) is no tone. The drive at
each tone comes from a least-squares fit of the drive at the tone's entry point on a constant and the
cosine and the sine of the fundamental of each tone there, the response's from one least-squares fit
of the response on a constant and the cosine and the sine at every multiple read; a cos + b sin is
read as M sin(2π f t + φ), M = √(a² + b²) and φ = atan2(a, b), here M_d and φ_d for the drive and M_r
and φ_r for the response. For each tone, at its fundamental and its second and third multiples
(k = 1, 2, 3), with T the recording's length:

| numbers | each |
|---|---|
| `tone1_gain_1f`, `tone1_gain_2f`, `tone1_gain_3f`, and tone 2's | log(max(M_r, 1e-6 std(r))) − log(M_d), std(r) the response's population standard deviation (over N, numpy's `ddof=0`): the response's amplitude at k f over the drive's at f |
| `tone1_phase_cos_1f`, `tone1_phase_sin_1f`, ..., and tone 2's | the cosine and the sine of φ_r − k φ_d, the response's phase at k f less k times the drive's at f |
| `tone1_present_1f`, `tone1_present_2f`, `tone1_present_3f`, and tone 2's | 1 when the multiple is read, else 0 with its gain and phase |
| `tone1_coherence`, `tone2_coherence` | P / (P + B): P = M_r² / 2 at the fundamental and B the power of the fit's residual in the bins within 2/T of the tone; 1 for a response locked to the tone, 1 / (1 + a²) beside an unlocked neighbour of a times its amplitude on a bin of the band; 0 when the fundamental is not read |

A tone is present when its drive's amplitude is more than 1e-6 of the root mean square of the drive
at its entry point, so that a component of no amplitude reads as absent whatever the fit's rounding
leaves of it. A multiple is read when its tone is present, the response is not constant, and it lies
at least a bin, 1/T, from 0, from its own mirror at the Nyquist limit and from every multiple read
before it, in the order tone 1's fundamental, tone 2's, tone 1's second multiple, and so on: T frames
cannot tell apart two sinusoids closer than a bin, so the later is left out of the fit, its flag 0,
and every number stays finite. A multiple at or within half a bin of the Nyquist limit, and a tone of
less than one cycle in T, are not read. A recording whose response or drive has a frame that is not
finite reads its 26 as NaN, whether or not the drive holds a tone. `tone1_present_kf` marks that
multiple's gain and phase, and at k = 1 the coherence too. The fits are solved in float64 by their
normal equations, without forming their design matrices or the residual (closed forms in the
Dirichlet kernel and sums over the frames).

**Choices made by measurement.**

- The peak's clarity is judged on the spectrum smoothed over 21 bins, where the peak's place uses
  5: over 5 bins of the zero-padded spectrum the largest bin of white noise stands about 6 times
  above its neighbours' median at 60,000 frames (5 at 10,000), so a flag set at 4 times the median
  would read 1 for any noise.
- The peak's width is read at the widest smoothing that resolves it, the smoothing's own share taken
  out: a Lorentzian line of full width W smoothed over K bins reads sqrt(W² + K²) at half power,
  exactly. Version 1 of the set read it at one smoothing, over 5 bins, and so read the smoothing's
  own width for a narrow line and a spike of noise inside a wide one: resonances 6, 32 and 127 bins
  wide at 10,000 frames read 6.3, 6.7 and 6.9 at the median. The floor is the lower decile of the
  smoothed values from half to twice the peak's frequency: without one, a line holding a tenth of
  the power above white noise read two to nine times too wide, and with their median, which lies in
  a broad line's own wings, resonances of a quality of 3 or less read a quarter to a half too narrow.
- The bicoherence is summed over a band of neighbouring bins along the diagonal, the bins
  (k1 + j, k2 + j, k1 + k2 + 2j), and not over a square of bins: over a square, the sum of
  |X(k1 + k2)|² counts the third frequency's power many times over while the coupled terms lie on the
  axes alone, so a pure harmonic pair would read about 0.14. The band reaches a quarter of the lower
  of the two bins to each side, and at most 50 bins, so that the band about a frequency's double
  never reaches down to the frequency itself, whose power would swamp the sum.

**Float32.** The recordings are rounded to float32 and every per-frame and per-bin quantity is
float32; each number is formed in double from its sums. Measured on 1 December 2026 against the
same recordings in float64 (40 of each of three kinds at 1,000, 10,000 and 60,000 frames, on the
processor and on the card), the largest deviations were about 1e-6 in the log of a band's fraction
(each bin's power carries the float32 FFT's rounding, about 1e-7 of it); 5e-7 in the log of the
peak's width, whose smoothings and crossings are taken in double; 2e-7 in an autocorrelation; 4e-7
in a quantile; 8e-8 in a Hermite coefficient; 1e-7 in an irreversibility; 3e-6 in an increments'
excess kurtosis, a ratio near 3 that loses its 3; 4e-7 in the bicoherence at the peak and 4e-8 in
its mean over the pairs; 4e-7 in the crossings' coefficient of variation; and 5e-7, 4e-8, 2e-8 and
7e-9 in the envelope-frequency correlation, the envelope's coefficient of variation, the frequency's
spread and the phase diffusion. The peak's bin, the smoothing its width was read at, the flags and
the crossings came out the same in both precisions: they move only for a value within float32's
rounding of a threshold. Each number's tolerance in the suite is about ten times its largest
deviation, rounded up (`tests/test_statistic_sets.py::test_float32_stays_within_its_tolerance_of_float64`).
The driven numbers compute in float64 from the recordings and the drive as they are handed over:
measured on 2 December 2026, float32 recordings and drives read as the same in float64 within 1.7e-6
in a gain, 1.6e-6 in a phase's cosine or sine and 4e-7 in a coherence, every flag the same
(`tests/test_driven_numbers.py::test_float32_traces_read_as_float64_ones_within_tolerance`).
An amplitude of 1e-20 or 1e20, whose squares leave float32's range, costs nothing, the deviations
being scaled by a power of two before they are squared; an offset far above the spread costs the
recording's own resolution, a float32 near 1e3 spreads holding it to 6e-5 of the spread
(`tests/test_statistic_sets.py::test_the_generic_set_is_unchanged_by_an_offset_or_a_scale`).

**The references.** `tests/test_statistic_sets.py` holds each of the 47 numbers to an independent
float64 computation of its definition, written in the test in numpy and scipy and sharing nothing
with the module but the definitions: numpy's own FFT of the zero-padded recording for the spectrum, a
direct sum for the autocorrelation, numpy's convolution for the smoothed spectra,
`scipy.signal.hilbert` for the analytic signal and `numpy.unwrap` for its phase, `numpy.quantile`,
`numpy.polynomial.hermite_e`, and `numpy.polyfit` for the roll-off; on Ornstein-Uhlenbeck,
noisy-sinusoid and skewed recordings of 1,000, 10,000 and 60,000 frames, the module run in float64,
the flags equal and reached on both sides
(`::test_every_generic_statistic_equals_its_float64_reference`). It holds them to known answers too:
white noise and an Ornstein-Uhlenbeck process give their spectrum's band fractions within four
sampling errors and their autocorrelation within four of Bartlett's standard errors, and no clear
peak; a noisy sinusoid gives its frequency, a clear peak, its phase walk's diffusion within 20 % and a
steady envelope; resonances at 0.05 cycles a frame whose lines are from 6 to 130 bins wide at 10,000
frames, from 6 to 34 at 1,000 and from 38 to 780 at 60,000 give their width within 30 % at the
median, the median over a few hundred recordings where the line is narrow, since a single recording
of a line a few bins wide reads its width anywhere from a fifth to twice it
(`::test_the_peak_width_follows_the_width_of_a_resonance`,
`::test_the_peak_width_follows_a_resonance_at_the_shortest_and_the_longest_recordings`), the
definition holding for a line narrower than about its own frequency: two lines broader than theirs
read 0.43 and 0.09 of their width at the median; Gaussian samples give Hermite coefficients within
four sampling errors, and a gamma
distribution of shape 4 its third; a reversible signal reads no irreversibility and a sawtooth reads
some; filtered noise reads a low bicoherence and a quadratically coupled signal a high one, at the
pairs the coupling makes; and the peak's flag switches where the reference's ratio crosses 4. The
same file holds the set's properties (an offset or a scale, a stationary recording's start, a batch
against its rows one at a time, float32 against float64) and its edges (a constant recording finite
with both flags 0, a non-finite one a row of NaN, no peak the flagged numbers 0), and today's
features to today's code, bit for bit. `tests/test_driven_numbers.py` holds each driven number to an
independent float64 computation of its definition (`numpy.linalg.lstsq` on the design matrices and
numpy's FFT of the residual), on one or two random tones, on one entry point or two, beside a
component of another kind and in noise, at 1,000 and 10,000 frames, on the processor and on the card
(`::test_driven_numbers_match_a_float64_reference`); and to known answers: a linear filter's gain and
phase at its tone, a quadratic nonlinearity's second harmonic, a coherence of 1 for a locked tone and
1 / (1 + a²) beside an unlocked neighbour, and each flag's edges.

### Several variables

An experiment of several channels records each as a variable of its own, at its own scale and offset
and with its own measurement noise, and the set simulation call records every one of them in every
recording. The numbers of such a recording are laid out variable by variable, in the experiment's
order of its channels: each variable's chosen numbers, read off that variable's own recording alone,
the generic set's graphs replayed for each; then the chosen sets of pairs' numbers (the between set's)
on each pair of variables, the pairs in the experiment's order, (x, p), (x, q), (p, q) for x, p and
q, each pair's first variable the earlier; then one presence flag a variable, 1 where the recording
keeps the variable and 0 where its design hides it (`core.SBI.statistic_sets.columns_of`). A
variable's numbers are named with the variable first (`p:band_01`), a pair's with the pair
(`x-p:coherence_01`), and each keeps the flag its set gives it; a variable's number its set's flags
do not mark is marked by its variable's presence flag, and every number of a pair is marked by the
pair's own flag, `both_kept`. For one variable the numbers are the chosen sets' own, bit for bit,
with no presence flag, and a set of pairs is refused: one variable holds no pair.

A variable a design hides is simulated as a kept one is, then put to 0: its trace, its offset, its
log scale and its numbers, its flags and its presence flag among them, and the numbers of every pair
it is in, the pair's flag among them, so that the recording reads as one of which that variable was
never measured; the recording is otherwise what it is with the variable kept, bit for bit. The first channel of a call of several is, bit for bit, the call of it
alone, its measurement noise included: the card draws a recording's dynamics from normals no channel
counts, and each channel's measurement noise at a frame from its own normal of the frame's.

A training of several variables given no choice of sets reads the generic set on each variable and
the between set on each pair; one of one variable reads the generic set alone, and refuses the
between set, under the sets. The set encoder reads every variable of its experiment
([The set encoder](#the-set-encoder)).

### The between set

The between set reads a pair of a recording's variables, the first and the second in the
experiment's order, each standardised as the generic set's z is (less its mean over its population
standard deviation), so that an offset or a scale of either changes none of its numbers; frequencies
are in cycles a frame and lags in frames, as the generic set's are. The spectra are Welch's: each
recording of N frames is cut into segments of 256 frames, 128 apart, so that each overlaps the next
by half, K = (N − 256) // 128 + 1 of them; each segment less its own mean and multiplied by a
periodic Hann window w; X and Y the real FFTs of the first's and the second's segments, bin k at
k / 256 cycles a frame. At each bin, with c = 2 / (K Σ w²), the one-sided densities are
Sxx = c Σ |X|², Syy = c Σ |Y|² and Sxy = c Σ conj(X) Y, summed over the segments: what
`scipy.signal.welch` and `scipy.signal.csd` give at a sampling frequency of 1 with these segments,
window and detrending.

| group | numbers | each |
|---|---|---|
| `coherence` | `coherence_01` to `coherence_09` | the magnitude-squared coherence \|Sxy\|² / (Sxx Syy) in each of 9 bands, each band's three spectra summed over its bins before the ratio, so that a band's coherence is the band's, not the mean of its bins'; the bands are the generic set's own from its fourth, edges at 0.00473, 0.00794, 0.0133, 0.0224, 0.0376, 0.0631, 0.106, 0.178, 0.299 and 0.5 cycles a frame, a band holding the bins in [lo, hi): bins 2; 3; 4 to 5; 6 to 9; 10 to 16; 17 to 27; 28 to 45; 46 to 76; and 77 to 127; from 0 to 1, and 0 for a recording shorter than a segment |
| `cross_correlation` | `xcorr_m64`, `xcorr_m16`, `xcorr_m4`, `xcorr_m1`, `xcorr_0`, `xcorr_1`, `xcorr_4`, `xcorr_16`, `xcorr_64` | r(l) = Σ z1(t) z2(t + l) / sqrt(Σ z1² Σ z2²), the sums over the frames at which both exist, at lags of 0, 1, 4, 16 and 64 frames each way (`m` for minus); a positive lag reads the second variable l frames after the first, so that a second that follows the first by d frames peaks at d; 0 at a lag of the recording's length or more |
| | `both_kept` | 1; it marks every number of the pair, which is all 0, the flag among it, in a recording whose design hides either variable |

A pair whose first or second recording is constant, or holds a frame that is not finite, reads a row
of NaN, the flag among it, and the trainer leaves the recording out: a coherence and a correlation
of a recording that does not move are 0/0, and reading them as 0 would claim the two independent.
The generic set's first three bands are left out: below 2 / 256 cycles a frame lie only the DC bin
and bin 1, which the Hann window's main lobe about DC reaches, where each segment's slow trend
leaks; the Nyquist bin, whose one-sided density is not doubled, lies in no band either. The lags are
0 and every other one of the generic set's autocorrelation lags up to 64, each way: spread by
factors of four over the time scales the autocorrelation reads, each way because a coupling between
two variables has a direction that a variable's own autocorrelation does not. A delay between the
two variables lowers their band coherence: the cross-spectrum's phase turns across a band's bins by
2π times the delay times the band's width, so that summed before the ratio it cancels in part (a
delay of 5 frames turns it once across the widest band, 0.2 cycles a frame wide); a delayed coupling
shows in the cross-correlation, at the lags about its delay, more than in the coherences.

**The bias at the segments used.** Two independent noises do not read a coherence of 0: a coherence
averaged over n independent complex samples of two independent noises is Beta(1, n − 1), of mean
1/n. A band holds K segments times its B bins of samples, not all independent: segments overlapping by
half under a Hann window correlate by 1/6 (their power by 1/36), and every other one is independent;
the window's neighbouring bins correlate by −2/3 (4/9 in power), bins two apart by 1/6. So two
independent noises read a band's mean coherence between 1/(K B) and 1/(⌈K/2⌉ ⌈B/2⌉). The segments
are 256 frames long because that is the longest power of two at which the shortest recording of the
development family's grid, 1,000 frames, holds the five segments that bring a band of one bin's mean
to a third at most: it holds 6 (at 512 frames it would hold 2, and a band of one bin would read
between 1/2 and 1 for any pair). A recording holds 6 segments at 1,000 frames, 77 at 10,000 and 467
at 60,000. Measured on 15 December 2026 over 400 pairs of independent white noises of 1,000 frames
and 200 of 10,000, the mean coherence was 0.16 and 0.17 in the two bands of one bin at 1,000 frames
(bounds 1/6 and 1/3), 0.014 and 0.016 at 10,000 (bounds 1/77 and 1/39), and 4.3e-4 in the widest
band, of 51 bins, at 10,000 (bounds 2.5e-4 and 9.9e-4), every band within its bounds; a noise and
the noise through a short smooth filter read above 0.99 in every band at 1,000 frames already.

**Float32.** The recordings are rounded to float32, every per-frame and per-bin quantity is float32,
each sum is taken in float32 in windows of 64 and only its total widened to double, and every number
is formed from its sums in double. Measured on 15 December 2026 against the same pairs in float64
(four kinds of pair at 1,000, 10,000 and 60,000 frames, on the processor and on the card), the
largest deviations were 5e-7 in a coherence and 1e-7 in a cross-correlation; each tolerance in the
suite is about ten times its largest, 5e-6 and 1e-6
(`tests/test_between_set.py::test_float32_on_the_card_is_the_float64_reference_within_its_tolerance`).
These hold where each variable carries a fair share of its power in each band: in a band holding
less than about 1e-6 of a variable's power a coherence's deviation grows past them (to about 1e-4 at
7e-10 of it, measured at 1,000 frames on the processor, a noiseless low-passed variable), a band
that carries no information either way, and through which the training's rows and the observations
pass alike, in float32. On the card the set holds about 45 bytes a frame of a recording at its peak
(41 at 1,000 frames), both of the pair's recordings among them: within the 48 the set simulation
call counts a sub-batch's reduction at for two variables, the one count it is computed inside, since
nothing else counts it (the generic set's own figure lives in its graphs' pool, which this set never
touches). It shares no transform with the generic set, whose transform of the whole recording stays
inside its captured graphs; each recording's segments are transformed once for each pair it is in.

**The references.** Check each formula against its reference in `tests/test_between_set.py`, which
writes the references out in float64 and shares nothing with the module but the definitions: each
band's three spectra are `scipy.signal.welch`'s and `scipy.signal.csd`'s summed over its bins, and the
coherence of a band of one bin is `scipy.signal.coherence`'s at that bin
(`::test_each_bands_coherence_is_the_float64_references_band_averaged_spectra`); each lag's
cross-correlation is `numpy.correlate` of the pair less its means, normalised
(`::test_each_lags_cross_correlation_is_numpys_correlate_normalised`). The known answers: two
independent noises within their bias's bounds, as above; a noise and its linear filter read each
band's coherence a filter's response gives over the band's bins, |Σ H Sxx|² / (Σ |H|² Sxx Σ Sxx),
near 1, and the filter's phase in the cross-spectrum; a delayed copy's cross-correlation peaks at its
delay. The same file holds the set's properties (an offset or a scale of either recording, a batch
against its rows one at a time, its halves and its frame-major copy, bit for bit, float32 against
float64), its edges (a constant recording, a frame that is not finite, the shortest recording of the
development family's grid, a pair with a variable hidden), the columns of several variables, and its
peak on the card.

## The hybrid representation

The network (`core.SBI.hybrid`; its code is under
[The hybrid representation](architecture.md#the-hybrid-representation) in Architecture) reads a
recording in three parts: its trace, the recording less its mean over its standard deviation; its
offset and its log scale, the mean and the log of that deviation; and the chosen sets' numbers. The
trace and the numbers are unchanged by the recording's level and amplitude, which the offset and the
log scale alone carry.

- **Its learned part** is two branches over the trace, each pooled by its mean and its maximum over
  time: one-dimensional convolutions over the trace itself, and convolutions over its log-magnitude
  spectrogram, windows of 1,024 frames 256 apart, whose bins lie about 1 Hz apart at a frame of 1 ms.
  They are the earlier measurement's two learned encoders
  ([The comparison with the hand-made features](#the-comparison-with-the-hand-made-features), below),
  read together and beside the chosen sets' numbers. The learned part can be switched off, leaving
  the numbers alone; a choice holds at least one of the two.
- **The scaling.** Every chosen number, the offset and the log scale is clipped at its 0.1 and 99.9
  percentiles over a training's rows, the percentiles the earlier design's winsorisation clipped at
  ([Conditioning features](#conditioning-features)), and standardised by the clipped values' mean and
  standard deviation, with no rank-Gaussianisation. The network holds these as constants no training
  step moves, fitted on the training rows (a set training's on its first pass's finite recordings),
  so that a recording is read at inference as the training rows were read.
- **The step check**, which the comparison below ran. Halving the clock's fine step changes the
  simulated law only by the step's own error ([Nondimensionalisation](#nondimensionalisation) has
  its size), so a representation of the cell should not tell the two apart, and one that does reads
  the integration rather than the cell. The same parameter rows were simulated at the clock's step
  and at half of it, each read by the trained network; a small classifier was trained on half of
  them to tell the two steps apart and scored on the other half, both ways, and an accuracy within
  three binomial errors of 0.5 passed. Beside it stood the mean log density of the same rows at both
  steps. A set posterior has a check of its own that asks the same
  ([The step check of a set posterior](#the-step-check-of-a-set-posterior)).
- **The in-distribution check.** A posterior read on a recording unlike any it was trained on
  answers anyway, so each training fits a check of whether a recording is like its rows, in two
  parts. The first is the representation's: its mean and covariance over the training rows, and a
  recording's squared Mahalanobis distance from them. The second stands behind the clipping, which
  maps any input beyond the training rows' range to the range's edge and so hides it from the
  representation: how far each of a recording's numbers, its offset and its log scale lies beyond
  that range, in units of the range's width, the largest of them. An amplitude outside the box, which
  only the log scale carries, or a flag's value the training rows never held, shows in the second part
  and not in the first. A number that never moved over the training rows, such as a flag whose other
  value is rarer there than the clipping's percentile, has a range of no width, taken as one unit
  wide, as the scaling takes a standard deviation of 0 as 1, so that the flag's other value lies a
  finite way out and cannot make the threshold infinite. Each part's threshold is the 99.9th
  percentile of its score over a validation's rows, so that about 0.1 % of recordings like the
  training's lie past it.
- **The trainer** the comparison below ran, since removed (a set posterior is trained by the set
  trainer, [The set trainer](architecture.md#the-set-trainer)), kept the earlier measurement's flow,
  its coordinates and its evaluation, so that the scores of the two read in the same units: sbi's
  neural spline flow of 128 hidden features, 8 transforms and 10 bins (the flow a set posterior is
  trained with, `hybrid_training.FLOW`), built from 512 rows with the network as its embedding and
  no standardisation of its own, on the latent box coordinates z-scored by the training rows; Adam
  at 1e-3 in batches of 2,048 rows, gradients clipped at a norm of 5, an improvement worth more than
  1e-4, the best state kept; and the held-out log density, coverage and narrowing. Its patience was
  longer: the learning rate halved after 5 passes without an improvement and a stop after 20, where
  the earlier measurement stopped after 10 and kept its learning rate throughout.

## The comparison with the hand-made features

How well the hybrid representation reads one spontaneous recording was measured on the card on 1
and 2 December 2026, against the hand-made features, by ten trainings, each with the card to itself,
from the command line, under a memory limit of 6 GiB and a scratch records root.

**The earlier measurement it is set against.** In November 2026 a measurement outside PRISM's code
trained the same flow ([The hybrid representation](#the-hybrid-representation), above, says what
the trainer kept of it) on spontaneous recordings of the built-in Nadrowski model:
102,400 recordings of 10 s at 1 ms on the spontaneous master box (`master_spont.txt`, 12 inferred
parameters), simulated by the earlier design's training's own row generator in 400 batches of 256 rows, each
batch at one time scale. The last 20 batches were the test (5,108 rows), the 36 before them the
validation (9,199) and the rest the training (87,914), a row kept when its recording, its features,
its coordinates, its offset and its log scale were finite (179 were not); so every test row had a
time scale the training never drew. Read through today's 41 features, their flags and log T_obs,
winsorised and through today's embedding network, the hand-made features scored a held-out log
density of −12.09 and −12.39 nats at two seeds. A learned encoder of the raw trace, trained end to
end on the posterior's loss, scored −13.84 and −15.45, 2.40 ± 0.04 nats below the features over the
same test rows, seeds pooled; an encoder of the spectrogram, −15.07 at one seed. The hybrid joins
those two encoders and the generic statistics.

- **Like for like.** The bar is judged on a fixed set: the earlier measurement's parameter rows, in
  its split and in its latent coordinates, z-scored by its training rows' constants so that every
  score is in its units, mapped by name into the typed 3D model's parameters, and each of the three
  sets simulated once by the typed model through the trainer's simulation call of that measurement,
  since taken out (the default
  experiment's recording, 10 s at 1 ms) under a seed of its own; a recording that is not finite
  drops its row, counted. Each pass reads the same recordings, as the features did. Recordings made
  anew every pass would be information the features never had, so a training on fresh rows is
  reported beside the bar and not judged: 87,914 rows a pass, drawn one by one from the earlier
  measurement's prior (each time scale log-uniform in the box and kept when a recording of 10 s at
  its stride fits the ceiling of fine steps the earlier design's training's schedule kept its draws
  under), its scaling fitted on its first pass.
- **The bar**, fixed before any training: the hybrid's held-out log density on the test rows,
  averaged over three seeds, at least −12.54 nats, the features' two-seed mean, −12.24, less their
  seed-to-seed difference, 0.30.
- **The ten trainings.** On the fixed set, the hybrid (the learned part and the generic set), the
  learned part alone, and today's features alone (groups A to F and their flags, the learned part
  off), each at seeds 0, 1 and 2; and the fresh-rows hybrid at seed 0. Each network is built under its
  seed, and each training is capped at 55 minutes, the recipe's 3,300 s.
- **Reported beside the bar:** the learned part alone; today's features through the new trainer and
  the new simulator, against their earlier −12.09 and −12.39, a check that they carry over; the
  fresh-rows hybrid; each fixed-set network's paired gap on the earlier measurement's own kept test
  recordings, reduced as a pass then reduced its own, row by row
  against the features' recorded scores, its seeds pooled and its error taken over the 20 test
  batches, once a check that those recordings and the typed model's share their units (their offsets
  and log scales agreeing in distribution) has passed; coverage and narrowing beside the earlier
  measurement's; the step check on every fixed-set network, on the test rows simulated at the clock's
  step and at half of it; the in-distribution check on each fixed-set hybrid, the share of held-out
  rows past each threshold against 0.1 % and three binomial errors above it, and the shares past them
  of six kinds of recording built to be unlike the training rows: white noise; a pure tone at the test
  rows' median peak frequency; the typed model at twice the box's longest time scale; with k, and
  with f_max, at twice its box's upper edge; and, for the inputs' part, with x_scale at ten times its
  box's upper edge, which only the log scale carries; and what the sets and a pass cost on the card
  ([The representation's card tests](testing.md#the-representations-card-tests) has the sets'
  speed).
- **Coverage on an interval's edge.** The evaluation counts a share of draws that lies exactly on a
  central interval's edge as inside it; the earlier measurement's single-precision path left 375 and
  450 of 500 draws just outside the 0.5 and 0.8 intervals, so a calibrated posterior's coverage there
  reads about 0.002 higher now than it did then, far below its sampling error.

**The results.** Each training's held-out log density is its mean over the 5,108 test rows, with its
error over the 20 test batches:

| training | seed | held-out log density (nats) | epochs, and its stop | minutes |
|---|---|---|---|---|
| the hybrid | 0 | −9.64 ± 0.28 | 215, patience | 20.6 |
| the hybrid | 1 | −9.82 ± 0.29 | 194, patience | 18.7 |
| the hybrid | 2 | −9.86 ± 0.30 | 167, patience | 16.1 |
| the learned part alone | 0 | −10.06 ± 0.27 | 356, patience | 34.3 |
| the learned part alone | 1 | −10.18 ± 0.26 | 286, patience | 27.3 |
| the learned part alone | 2 | −9.92 ± 0.27 | 258, patience | 24.5 |
| today's features (A to F) | 0 | −11.57 ± 0.23 | 373, patience | 28.2 |
| today's features (A to F) | 1 | −11.37 ± 0.22 | 338, patience | 25.5 |
| today's features (A to F) | 2 | −11.47 ± 0.24 | 396, patience | 30.2 |
| the hybrid on fresh rows | 0 | −8.33 ± 0.27 | 138, the wall-clock cap | 55.3 |

- **The rows.** No row of the training, validation or test set dropped: all 87,914, 9,199 and 5,108
  recordings were finite, and so were the earlier measurement's 5,108 kept test recordings, reduced
  the same way. Of the unlike kinds below, one recording at twice the box's longest time scale was
  not finite.
- **The units check: they agree.** Set against the typed model's recordings of the same parameters,
  the earlier measurement's kept test recordings have offsets whose means are −119.79 and −119.77 nm,
  a paired difference of +0.021 ± 0.036 nm, and log scales whose means are 0.662 and 0.666, a paired
  difference of +0.0039 ± 0.0016 (0.4 % in amplitude). By the criterion fixed before looking, no test
  of the two laws (Kolmogorov-Smirnov, Mann-Whitney, Wilcoxon) gave a p-value below 0.001, and each
  paired difference lies within 3.3 of its errors. Each trained network scores the earlier
  recordings within −0.056 to +0.028 nats of the typed model's of the same rows, each within 1.9 of
  its errors of 0.
- **The bar: met.** The hybrid's three-seed mean is −9.77 nats (−9.64, −9.82, −9.86), against
  −12.54: 2.77 nats above it.
- **The control, and like for like.** Today's features through the new trainer average −11.47 nats
  (−11.57, −11.37, −11.47), against their earlier −12.09 and −12.39 (a mean of −12.24): the new
  recipe alone, its halvings and its longer patience, gives today's features about 0.77 nats, a part
  of the bar's margin that the trainer, not the representation, accounts for. The learned part alone
  averages −10.05 (−10.06, −10.18, −9.92). Like for like, each arm set row by row against the control
  on the same test rows, its seeds pooled, the error over the 20 test batches: the hybrid +1.696 ±
  0.074 nats a recording, the learned part alone +1.414 ± 0.150, and so the generic statistics' own
  share, the hybrid less the learned part alone, +0.281 ± 0.141.
- **The fresh-rows hybrid**, reported and not judged: −8.33 ± 0.27, like for like +3.143 ± 0.099
  above the control and +1.447 ± 0.080 above the fixed-set hybrid. Its 55-minute cap stopped it after
  138 passes, its learning rate halved four times, while it was still improving: it did not
  converge. Its passes took 16.5 to 20.5 s each (18.0 s on average) and dropped 18,592 rows that were
  not finite, about 135 a pass (0.15 %).
- **The paired gaps** on the earlier measurement's own kept test recordings, against its features'
  recorded scores, its two seeds pooled, in nats a recording, with the error over the 20 test
  batches: the hybrid +2.477 ± 0.079 with its seeds pooled (+2.578 ± 0.073, +2.450 ± 0.085 and
  +2.402 ± 0.098 one by one); the learned part alone +2.165 ± 0.142; today's features through the
  new trainer +0.739 ± 0.033; the fresh-rows hybrid +3.897 ± 0.091. For scale, the earlier features'
  seed 0 less their seed 1 read +0.298 ± 0.037.
- **Coverage and narrowing.** Mean coverage over the 12 parameters, calibrated on every fifth test
  row from 500 draws, is at nominal: the hybrids read 0.497 to 0.500 at 0.5, 0.802 to 0.804 at 0.8,
  0.899 to 0.901 at 0.9 and 0.949 to 0.952 at 0.95, nearer than the earlier features (0.522, 0.812,
  0.909 and 0.957 at seed 0), which over-covered at 0.5. But the least covered parameter at 0.9 is
  lam in every hybrid, at 0.874, 0.879 and 0.870, about 2.2 to 3.2 binomial errors below 0.9 (the
  learned part alone's least is 0.881 to 0.886, today's features' 0.885 to 0.889, the earlier
  features' 0.892 and 0.896). The hybrid narrows 10 of the 12 parameters more than the earlier
  features did, the mean posterior standard deviation over the training rows', seeds averaged,
  falling from 0.538 to 0.480 for k, from 0.700 to 0.625 for lam and from 0.439 to 0.371 for t_scale
  among them; delta_E and x_scale it narrows about as much (0.993 and 0.625, against 0.986 and
  0.620).
- **The step check passed on all nine fixed-set networks:** the classifier told the clock's step
  from half of it no better than chance, at an accuracy of 0.496 to 0.503 over 10,216
  representations against a bound of 0.515. Beside it, each row's log density at half the step less
  at the step is slightly negative on average in all nine networks, −0.014 to −0.098 nats a
  recording (−0.058 over the nine, which read the same rows and are not independent), none more
  than 2.3 of its errors over the 20 test batches from 0 (|z| at most 2.26).
- **The in-distribution check**, on the three fixed-set hybrids. The held-out shares are within
  bound: 8, 7 and 7 of the 5,108 test rows lie past the distance's threshold (0.16 %, 0.14 % and
  0.14 %), and 9 (0.18 %) past the excursion's, against a bound of 0.23 %, 0.1 % and three binomial
  errors above it. The unlike kinds go mostly unflagged: white noise and a pure tone at the test rows'
  median peak frequency, which carry the test rows' median offset and scale, so that only their shape
  is unlike, never; the typed model at twice the box's longest time scale only in its one recording
  that is not finite (0.02 %); with k at twice its box's upper edge in 0.08 %; with f_max there in
  0.45 to 0.61 %; and with x_scale at ten times its box's upper edge in 4.9 to 8.0 %, past the
  excursion's threshold in 4.7 %, nearly all of them by the offset, and past the distance's in 0.25
  to 4.8 %. As built, the check does not flag those kinds. The reasons, as measured: both thresholds sit
  at the 99.9th percentile of heavy-tailed scores, the squared distance's at 537 to 587, some 25 times
  its median of about 23 (the representation 32 wide), and the excursion's at 0.75, set by a handful
  of the validation's rows whose higher-moment statistics (`phase_diffusion`, `increment_kurtosis_4`,
  `hermite_6`) lie up to 8.7 range-widths out; and a recording ten times larger stays inside the
  box's own range of log scales (its median 4.09, the training rows' range −3.0 to 7.1, ten nats
  wide), so that its amplitude is seen only through its offset. A second look, at the 49 numbers the
  excursion reads (the generic set, the offset and the log scale), found white noise inside the
  training rows' range in every one of them, and nearer the centre of their joint spread than the
  held-out rows' median: at frames 1 ms apart, no rule on those numbers tells it from the box's own
  recordings. The pure tone lies just past the training rows' largest share of power in one band,
  by 0.002 widths, so that a rule flagging any number past the training rows' full range flags every
  tone, with 4 of the 5,108 held-out rows (0.08 %), but only 12 of the recordings ten times larger.
- **What a pass costs**, and the statistic sets' speed: under
  [The representation's card tests](testing.md#the-representations-card-tests).

## The set encoder

The set encoder (`core.SBI.set_encoder`) reads a row of recordings as one set, so that a posterior
can be conditioned on several recordings of one cell, of different lengths and each under its own
drive or none, where the hybrid representation reads one spontaneous recording. Each recording
becomes one vector, its element; a row's elements are pooled; and the pool is mapped to the row's
representation. The command line's [sets](command-line.md#sets) family reaches it, and so do the
window's Training, Checks, Inference and Narrowing round steps.

- **The element.** Its trace branch and its spectrogram branch are the hybrid representation's
  ([The hybrid representation](#the-hybrid-representation), above), of the same widths, each pooled
  by its mean and its maximum over time. The trace branch reads the recording's trace and, a channel
  each, its drive at each of the family's entry points, over the entry point's reference amplitude
  and 0 throughout for a spontaneous recording, so that it reads the response beside what drove it;
  the spectrogram branch reads the trace alone. Beside the branches stand the chosen sets' numbers,
  the offset and the log scale, scaled as below; the recording's condition, read from each of its
  components' tags (the component's kind, its entry point, its settings placed in their boxes and
  its sign) by two layers 32 wide and summed over the components, so that their order does not
  matter, and 0 for a spontaneous recording; and the log of its length placed in the box of
  lengths, from −0.5 at the box's shortest to 0.5 at its longest. Two layers, 128 wide, map these
  to the element, 64 wide by default. Without the learned part the element is read from the
  numbers, the offset, the log scale, the tag and the length alone; a choice that holds neither the
  learned part nor a set's numbers is refused.
- **Several variables.** For an experiment of several, the trace branch reads each variable's trace,
  a channel each in the experiment's order, then the drive, and the spectrogram branch each
  variable's spectrogram, their bins stacked a variable after another; beside them stand the
  numbers in the columns of the variables ([Several variables](#several-variables)), their presence
  flags among them, then each variable's offset, then each one's log scale. A variable the recording
  hides enters as exactly 0 throughout, whatever was simulated of it: its trace and its spectrogram,
  its numbers and those of every pair it is in, its offset and its log scale; its presence flag, 0,
  says so. An encoder of one variable is built and reads as it always did, bit for bit, with no
  presence flag.
- **The pool.** A row's elements are pooled over its recordings that are present and finite: their
  mean, their maximum and the log of their count, so that the representation does not depend on the
  order of the recordings, and a row of one recording and a row of thirty-two are read by one
  network, the count telling them apart. Two layers, 128 wide, map the pool to the representation,
  by default the multiple of 8 at or above twice the inferred parameters, and never narrower than
  twice them. A recording that is not finite is out of the pool and out of its count, and a row with
  none finite is reported unreadable, its representation the last two layers' reading of a pool of
  zeros, finite. Each group's elements can be read out too, NaN for a recording that is not finite,
  for a check of whether each recording is like the training's.
- **The same bits.** Each element is written at its row and slot, which no other recording of the
  batch shares, as the set simulation call lays a batch out, never added into another, and the
  slots are summed one at a time, in order: a batch reads as the same bits run after run, on the
  processor and on the card, and an empty slot changes nothing, bit for bit. Another order of a
  row's recordings changes its representation by the sum's rounding alone, 3e-8 as measured, within
  the suite's 1e-6. Measured on 2 December 2026, the card reads a batch within about 1e-6 of the
  processor, its convolutions rounding more coarsely by default (5e-8 with that rounding turned
  off); the suite allows 1e-4.
- **The scaling** is the hybrid representation's, one for every slot: each number, the offset and
  the log scale clipped at its 0.1 and 99.9 percentiles over the training's finite recordings and
  standardised by the clipped values' mean and standard deviation, held as constants no training
  step moves. A number a flag marks is fitted over the recordings where its flag is 1 alone, and
  enters as exactly 0 where its flag is 0: what its set holds there, 0 in the generic set and a
  sentinel in today's features, is no measurement, and standardised it would read as one. In the
  generic set the peak's clarity marks the four numbers around the peak and the bicoherence at it,
  the crossings' count marks their spread, and each multiple of a tone marks its gain and its phase,
  the fundamental its coherence too; in today's features each of the eight validity flags marks the
  feature or two it vouches for. A number reads one flag, and a number two flags mark is refused. A
  flag enters as it is, 0 or 1. For several variables each variable's offset and log scale are
  columns of their own, marked by the variable's presence flag, so that each is fitted over the
  recordings that keep its variable alone; a hidden variable's inputs never enter the fit.
- **The shortest recording.** The spectrogram's windows of 1,024 frames are padded at each end by
  half a window reflected from the recording itself, which a recording of 512 frames or fewer cannot
  give, so the learned part reads recordings of 513 frames or more: an encoder with it refuses a box
  of lengths whose shortest recording, as the grid of lengths counts it, is shorter, and a batch
  that holds one.
- **The in-distribution warning.** A posterior read on a recording unlike any it was trained on
  answers anyway, so an inference reads each recording against what the posterior was trained on,
  in three parts, and warns of one that any part flags, naming the parts, and runs all the same
  ([What an inference warns of](recordings.md#what-an-inference-warns-of) says what the warning
  names). The first two are the hybrid representation's check
  ([The hybrid representation](#the-hybrid-representation)), on each recording's element: its
  squared Mahalanobis distance from the validation set's elements, and how far its numbers, its
  offset and its log scale lie past the scaling's range, each against the 99.9th percentile of the
  validation set's, fitted when the training ends. The third is the full range the training read:
  each number's, the offset's and the log scale's least and largest value over every recording of
  every training batch, raw, as the scaling's clip reads them, a number left out where its flag is
  0, since what its set holds there is no measurement, and every input of a variable the recording
  hides with it. A recording with any number past that range,
  by any amount, is flagged. The two percentile parts stand on heavy-tailed scores and let a pure
  tone through (above); the full range flags what no training recording ever showed, and on the
  recordings like the training's it flags fewer than either of them (below). The range is widened by
  each training batch and by nothing else: the scaling's pass, the validation, the element spread's
  fit and every inference leave it as it is. It is part of the encoder's state, kept with a kept
  training, so that a resumed training's range is the one that never stopped, and with the
  posterior; the best state is put back at the end with the range of every pass, since every
  recording the training read is one the posterior was trained on. A set posterior written before
  the range was kept is refused by its record's format, and is retrained. A posterior whose training
  could fit no element spread reads the range alone, and says so.
- **The third part, measured** on 3 December 2026 on the hybrid representation's saved rows (the
  generic set's 47 numbers of a spontaneous recording, the offset and the log scale; the range over
  the 87,914 training rows): it flags 4 of the 5,108 held-out rows (0.078 %), 6 of the 9,199
  validation rows (0.065 %), 2 of the held-out rows simulated at half the clock's step (0.039 %) and
  1 of 5,108 recordings of white noise (0.020 %), beside the 9 held-out rows (0.18 %) past the
  excursion's threshold and the 7 or 8 past the distance's. It flags every pure tone, at the earlier
  tone's frequency and at 31.64 Hz, and every one under white noise of a tenth of the tone's
  amplitude, which neither other part flags: by bands, autocorrelations and the numbers that read
  the peak's envelope, its phase and its crossings. From noise of 0.3 of the tone's amplitude up, no
  part flags the tone. On the recordings off the box it adds a little to the other two: 0.078 % of
  those at twice f_max's upper edge, 0.098 % at twice the longest time scale, 0.235 % at ten times
  x_scale's upper edge and 0.392 % at twice k's, the last mostly by the log scale. Leaving the flag
  rule out changes one validation row and no held-out one.

`tests/test_set_encoder.py` pins each of these, the range's widening among them, and
`tests/test_set_training.py` and `tests/test_set_inference.py` the range through a training, its
resume and its record, and the warning;
[Test gates and markers](testing.md#test-gates-and-markers) lists what they test.

## Calibration at a design, and the floor

A set posterior is read on whatever recordings a cell gives, so it is checked at fixed designs, each
the recordings an experiment gives: each its condition or none and its length, at the experiment's
frame interval (`core.SBI.set_calibration`; the command line's [sets sbc](command-line.md#sets-sbc)).
A design is checked against the posterior's family as an inference checks the recordings it is
given, and is one row of that family's designs; the experiment's own family block is not read.

- **The observations.** Their truths are drawn from the prior the posterior was trained from, as the
  training drew its rows: through its log box, at its clock, a time scale that would take the
  design's longest recording past the simulator's fine-step guard drawn again and counted, so that
  the prior checked is the one trained on, cut the same way. Each is simulated at the design on the
  card, as the training simulated its rows, and read by the posterior's encoder once. An
  observation none of whose recordings is finite cannot be read: it is left out of every reading
  below and counted.
- **Coverage.** For each parameter and each observation read, the truth's rank is the number of the
  posterior's draws below it. Its coverage at a level is the share of the observations whose rank
  lies in the central interval of that mass, from the least whole number at or above n(1 − level)/2
  to the largest at or below n(1 + level)/2 of n draws, both ends included; it is read at 0.5, 0.8,
  0.9 and 0.95. Ranks are read in the coordinates the flow was trained in, the log box's z-scored by
  the training prior's draws: each parameter's map from them to the physical parameter is monotone,
  so a truth's rank there is its rank among the physical draws. A draw of the flow any of whose
  numbers is not finite is left out of its observation's ranks and spread, which are read over its
  finite draws alone, its central interval its own; an observation with none is left out of every
  reading; both are counted (`non_finite_draws`). While every draw is finite nothing changes.
- **The line.** A parameter holds at a level when its coverage is at or above
  level − 4 · √(level · (1 − level) / n), n the observations read: four binomial errors under the
  level, about 0.862 at 0.9 for 1,000. Four errors, because a box of 13 parameters is read at four
  levels, 52 readings, and a posterior that is calibrated misses a line at four errors, by the exact
  binomial counts at 1,000 observations summed over the readings, about once in 300 designs, a little
  less since the levels' readings move together (the counts' lower tails are heavier at 0.9 and 0.95
  than the normal approximation's, which says about once in 600); at two errors it would expect
  about one miss a design. With few draws a calibrated posterior's coverage is itself under the level: its truth's
  rank is uniform over 0 to n, so it covers (hi − lo + 1)/(n + 1) of the time, 47/51 at 0.95 for 50
  draws, which the line of 1,000 observations, 0.922, would fail more often than not. The line is
  therefore taken under the lesser of the level and that expected coverage; at 1,000 draws, the
  default, as at 40, the expected coverage is at or above every level and the line is the level's.
  Coverage above the level is allowed and reported: a posterior wider than it needs to be states its
  doubt truly, and the narrowing says how wide it is. A design passes when every parameter holds at
  every level. Beside the coverages stand each parameter's rank histogram, 20 bins, flat for a
  calibrated posterior, its mean coverage error over the four levels, and the share of the finite
  recordings the in-distribution warning's parts flag ([The set encoder](#the-set-encoder)).
- **The floor.** A posterior can be calibrated and have learned nothing, its draws as wide as the
  prior's, so what it learned is read too: each parameter's narrowing is its draws' standard
  deviation in the flow's coordinates, the prior's being 1 there, averaged over the observations
  read. For a narrowed posterior the 1 is its region's spread, the rows its round trained on, not
  the prior's ([Narrowing a set posterior](#narrowing-a-set-posterior)). The floor's reading averages the narrowing over the box's parameters but the temperature T,
  the twelve of the spontaneous box, on which the hybrid representation was measured
  ([The hybrid representation](#the-hybrid-representation)); T, which the tier-1 box adds
  ([The tier-1 constraint and temperature](#the-tier-1-constraint-and-temperature)), is reported
  apart. The check reports the reading and holds it to no bar itself; the pass rule does. For the
  hair bundle's twelve parameters the bar is the hybrid representation's from one spontaneous
  recording of 10 s, 0.69 of the prior's spread: a set posterior given two such recordings is to
  narrow at least as far. For any other model no such bar was measured, and the posterior must have
  learned something, by its parameter that narrowed most ([The pass rule](#the-pass-rule)).
- **A subset of the variables.** A posterior of several variables (x and the open probability p, say)
  was trained on designs that keep some of its variables and hide the others, each subset its family's
  keep draws ([Several variables](#several-variables)). It is calibrated at a design with a subset
  named, every variable when none is: each recording keeps those and hides the others, a hidden
  variable simulated and then put to 0, its trace, its numbers, its offset and its log scale, exactly
  as a training hides it, so the check reads the posterior as an inference given recordings of those
  variables alone would. A subset the training never drew, one leaving out a variable its family keeps
  in every design, is refused before anything is simulated, as an inference refuses it. The record
  says which variables were read. A posterior of one variable is calibrated as it always was, to the
  bit.
- **Its own streams.** Each check draws from a seed of its own: 16 hexadecimal digits of the sha256
  of the check's name and the seed given, modulo 2^63, never the seed itself, from which a training
  of that seed draws its rows, nor the seed its validation's generator is salted to, so that a check
  replays no training's rows. The calibration's posterior draws come from a stream of their own too,
  apart from its truths'. The same seed gives the same observations bit for bit, and the same draws
  where the batches of draws, sized by the card's memory, are the same.

`tests/test_set_calibration.py` pins each of these, and a calibration of a tiny training's posterior
on the card.

## The readable predictive check

Calibration asks whether the posterior's spread is honest; it cannot say whether the recordings its
draws simulate look like the observation they were drawn for. The predictive check asks that, by
statistics a person can read off a recording (`core.SBI.set_predictive`; the command line's
[sets ppc](command-line.md#sets-ppc)), at a design, on observations simulated there as the
calibration simulates its own, or on one recorded observation an inference wrote.

- **The readable statistics.** Each recording is read as recorded, in its channel's units, its frames
  less their mean over their standard deviation, the level put back where a level is read. Three
  statistics, each a vector. The spectrum is the log of the one-sided power spectral density, from
  the periodogram of the whole recording (2 dt |X_j|² / n at the bins above 0 and below the Nyquist
  frequency), averaged over runs of 10 adjacent bins, a short last run left out: 499 numbers for a
  recording of 10,000 frames of 1 ms, each run a hertz wide from 0.1 Hz. The amplitude is the share
  of the frames in 20 equal bins over 4 standard deviations each side of the mean, the two end bins
  open beyond. The increments are, for lags of 1, 10 and 100 frames, the shares of the increments
  over the lag, standardised by their own mean and spread, in 16 equal bins over 4 standard
  deviations each side, the ends open; a lag a recording is too short for reads as numbers that are
  not finite. A recording that is constant, or holds a frame that is not finite, reads as numbers
  that are not finite throughout. On the processor a recording's statistics are its own, bit for
  bit, whatever recordings are read beside it: every sum over a row is taken in an order its length
  alone fixes, the logs in double precision, and numpy transforms each row on its own. On the card
  the transform is cuFFT's, which promises no such sameness across the counts of rows it transforms
  together, so there a recording's statistics are its own to rounding; the tests hold the
  processor's to the bit.
- **The draws.** For each observation, the flow is drawn from given its representation, each draw
  put back into the simulator's parameters as an inference puts its draws back, and each simulated at
  the observation's own design on the card, as the training simulates its rows, and read by the same
  statistics. A draw whose time scale would take the design's longest recording past the
  simulator's fine-step guard is drawn again whole, up to the training's rounds, and the rest left
  out; both are counted. A draw a test loses, left out past the guard or its statistic not finite,
  is made up: after the observation's main draws, in up to five rounds, each of as many draws as the
  test lacking most lacks, drawn and simulated as the main draws are, from the same streams, at the
  same design, until every test reads its full count; each test then reads its first full count of
  finite draws. A check that loses no draw draws nothing more and judges exactly what it would
  have judged without the rounds. The references are made up alike. A narrowed posterior's draws are
  the flow's own too, not cut to its region.
- **The p-value.** One statistic of one recording is one test. Its reference is the mean and the
  population spread of each of its numbers over the observed and its N draws together, each sum
  taken over the values in order of size, so that the reference is the same, bit for bit, whichever
  of the N + 1 is the observed; a number whose spread is 0 is left out. Each one's discrepancy is the
  mean of its squared standardised differences, and the p-value is (1 + the draws at or above the
  observed) / (1 + N), a tie counted against the observed. An observation exchangeable with its
  draws (drawn as they are, and apart from them) is one of N + 1 exchangeable recordings judged
  alike, so its p-value is at or above uniform: it falls under any level at most that share of the
  time, exactly. A correct posterior's own observation is not exchangeable with its draws, since
  they are drawn given it: its p-value is a posterior predictive p-value (Meng, 1994). That is
  conservative in typical cases, lying nearer the middle or 1 the more the statistics inform the
  parameters, and at worst falls under a level about twice as often as the level. Meng proved that
  bound for a discrepancy fixed before the draws; here each discrepancy's reference is pooled over the
  observation's own draws, so the bound is an approximation, not a guarantee. A draw any of
  whose numbers is not finite is left out of the test, its reference and its p-value, and counted
  among the draws the test went through to read its full count, not after them; an observed
  statistic that is not finite is judged by no p-value.
- **The correction.** An observation is judged by three tests a recording, 6 for a pair of
  recordings, 12 for a bench of four and 96 for 32; of a posterior of several variables, three a
  recording and variable it keeps, each variable of a recording read as a recording of its own in its
  channel's units and a hidden one read by no test, so 12 for a pair of recordings keeping x and p.
  At a design the variables kept are those named, as the calibration keeps them; at a recorded
  observation, those it records. It is flagged when its smallest p-value times its
  tests lies under 0.01: Bonferroni's correction, so that an observation exchangeable with its
  draws is flagged at most once in a hundred, whatever its tests, and a correct posterior's own
  observation at worst about twice in a hundred, on that approximation, and in typical cases less,
  its flagged share falling toward 0 as the statistics inform the parameters. The smallest p-value
  is one over the draws and one, so the draws are at least a hundred times the tests, 600, 1,200 and 9,600, for a corrected
  1 % to be reachable at all; fewer are refused. A test that reads fewer, its lost draws not all made
  up, may not reach it (at 600 draws and 6 tests, one lost leaves 6/600, which is 1 % and not under
  it): the record says, test by test, whether each can still flag its observation, counts the
  observations holding one that cannot, and warns of each. A design passes when at most 4 of 100
  observations read are flagged, which a correct posterior passes in typical cases at least as
  easily as a share of 1 % an observation would: of 100 read, a posterior flagging 1 % of its
  observations fails a design 0.34 % of the time (five flagged or more, by the binomial count), and
  at the worst case of 2 %, 5.1 %. How often the check flags a moderately wrong posterior is what
  the references below measure.
- **The references.** At a design, three references are judged as observations are and reported,
  not judged: white noise, Gaussian at each recording's mean and spread, and a pure tone at the
  design's first tone frequency (31.64 Hz at a design with none), at each recording's mean and
  spread, each for the first five observations read; and each parameter in turn a quarter of its
  box's width past its high end (in the log on a log box), the others at the box's middle, simulated
  at the design. Each says how often the check flags what the posterior should not explain, so that
  a design's own flagged share is read beside them.
- **Its own streams.** The observations, their draws and the references each draw from a seed of
  their own, as the calibration's checks do ([Calibration at a design, and the
  floor](#calibration-at-a-design-and-the-floor)).

`tests/test_set_predictive.py` pins each of these, among them an observation exchangeable with its
draws flagged at most 1 % of the time over 2,000 trials, an exact posterior's own observation (a
normal prior and normal noise) flagged no more often, within three binomial errors, over 300 trials
at each of two prior spreads,
and a predictive check of a tiny training's posterior on the card.

## The step check of a set posterior

The hybrid representation's step check ([The hybrid representation](#the-hybrid-representation))
asked whether a representation reads the integration rather than the cell; the set posterior has a
check of its own that asks the same (`core.SBI.set_checks.step_check_sets`; the command line's
[sets step](command-line.md#sets-step)), at a design, on observations simulated there.

- **The same observations at both steps.** Observations are drawn at the design as the calibration
  draws its own ([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)),
  each recording keeping the variables named and hiding the others as the calibration does, under the
  check's own name: their truths, their keys and their starts are drawn once, and simulated
  at half the step and then at the step. At half the step every stride is doubled and every step
  halved, and the settling's steps with them, so the frames fall at the same times and the settling
  lasts as long. A recording at half the step takes twice the fine steps, so each time scale is drawn
  inside the simulator's fine-step guard at half the step, and every truth drawn runs at both. That
  narrows the truths a little against the ones the posterior was trained on, which were drawn inside
  the guard at the step: the record counts the time scales drawn again at half the step and, beside
  them, how many of those the guard at the step would have drawn again too, so that the rest, drawn
  again for half the step alone, can be read. The two traces of one truth are not one trace read
  twice: the noise is drawn at each fine step, so
  halving the step draws another path. What the check can see is whether the posterior's reading of
  a truth changes in distribution.
- **The classifier.** Each observation read at both steps gives a pair of representations, the
  encoder's at the step and at half of it. A classifier of its own (two hidden layers of 64 on the
  representations standardised, Adam at a learning rate of 10⁻³, batches of 256, on the processor) is
  trained on half the pairs to say at which step a representation was simulated, a tenth of that
  half held out: it stops when the held-out loss has not improved for five epochs, or after 200, and
  keeps the weights of its best epoch. It is scored on the other half; then the halves swap, so that
  every pair is scored once. Its accuracy is past chance when it exceeds 0.5 + 3 √(0.25 / n), n the
  representations scored: three binomial errors. A representation that does not depend on the step
  leaves the classifier at chance.
- **The paired difference.** Each observation's log density of its truth given its representation,
  under the posterior's flow, at half the step less at the step: their mean, its standard error over
  the observations, and whether the mean lies beyond three of them.
- **What is left out.** An observation none of whose recordings is finite at one step or both is
  left out of both readings and counted; a pair whose representations are not all finite is left out
  of the classifier, and a difference whose log densities are not both finite out of the mean, each
  counted. Nothing that is not finite is compared.

Neither reading is a verdict of the posterior: the record says what each found.
`tests/test_set_checks.py` pins the classifier's stopping and its chance rate (within three errors
of 0.5 on one set of representations split in two, at least 19 times in 20 seeds), the paired
difference, a step check whose observations are made up, leaving out and counting what it cannot
read, and a tiny step check on the card; `tests/test_set_simulation.py` pins the simulation at half
the step, the kernel's printed source the same at both steps.

## The calibration at half the step

The step check says whether the posterior's reading changes when the step is halved; the calibration
at half the step says whether the change matters for what the posterior is read for, its intervals
(the command line's [sets sbc](command-line.md#sets-sbc) with `--half-step`; the window's Checks step
does not run it).

- **One set of truths, two readings.** The truths are drawn once, as the calibration draws its own
  ([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)), each time scale
  inside the simulator's fine-step guard at half the step. They are simulated at half the step and
  then at the step, the same keys and starts at both, and each reading is ranked and judged against
  the same lines, in the one record. The reading at the step is the control: the same truths at the
  step the posterior was trained at.
- **What is left out.** An observation unreadable at either step, none of its recordings finite, is
  left out of both readings and counted, so the two readings are of the same observations; the
  in-distribution shares beside them count the same recordings in both.
- **The verdict.** The design passes when the reading at half the step does. The guard at half the
  step draws again more of the shortest time scales than the training did, so the truths are a
  little narrower than the ones the posterior was trained on; a miss at half the step that the
  control does not share is the step's, and one the control shares is the narrower truths'.
- **What was measured.** On 9 December 2026 an average of three trainings of the development
  experiment, six hours each, passed at half the step at all three of the pass rule's designs, 997
  of 1,000 observations read at both steps at each, its floor 0.649, 0.640 and 0.622 at the
  spontaneous pair, the bench design and the largest; the control differed from the reading at half
  the step by at most about 0.02 at any level. Halving the step moved neither the coverage nor the
  narrowing.

`tests/test_set_calibration.py` pins the calibration at half the step on a tiny training's posterior
on the card, its truths drawn once with the guard read at half the step.

## The use of each part of the input

A set posterior's encoder reads several parts of each recording: the learned part's response, drive
and spectrogram, each chosen statistic set's numbers (a set chosen twice is two parts, the second
named by its turn, `numbers:generic#2`), the offset and the log scale, the tag of the
recording's condition and its length ([The set encoder](#the-set-encoder)); for a posterior of several
variables, each variable's whole (`variable:x`), everything the encoder reads of it at once, is a part
too, beside its own parts and the between set's. How much the posterior
leans on each is read by replacing it, alone, by its mean, and measuring how far the loss rises
(`core.SBI.set_checks.input_use_sets`; the command line's
[sets input-use](command-line.md#sets-input-use)).

- **The rows.** Two draws of rows of the posterior's family, each drawn and simulated as the training
  draws and simulates its validation, from the check's own seed: the held-out rows, then as many
  more standing in for the training's. Each row keeps the variables its draw keeps, as a training's
  rows do, so the input use names no subset of the variables.
- **The means.** Each part's mean is taken over every recording of the stand-in rows that reads it,
  spontaneous recordings among them, a column at a time: the response and each drive's track over
  each recording's own frames, the spectrogram over its windows, a number only where the encoder
  reads it (a number whose flag is down is not read), the tag only where a condition is present.
  A column no recording reads is held at 0.
- **The replacement.** Each held-out row is read as it is, and then with each part in turn replaced
  by its mean where the encoder reads it, inside its reading of recordings of several lengths at
  once: a replaced part reads nothing a recording does not hold, and a number whose flag is down
  stays unread. With none replaced the reading is the same, bit for bit.
- **The rise.** For each part, the mean over the held-out rows of the loss (the negative log density
  of the row's truth given its representation) with the part replaced, less the loss as it is, and
  its standard error over the rows. A row none of whose recordings is finite is left out of every
  reading, and a row either of whose losses is not finite out of that part's rise, each counted.

- **An average.** An averaged set posterior ([An averaged set posterior](#an-averaged-set-posterior))
  is read member by member, since the rise measures what one network reads: the rows are drawn and
  simulated once, and each batch is read by each member in turn, its means its own over the stand-in
  rows and the held-out truths put in its own coordinates, z-scored by its own mean and spread as its
  flow was trained (the first member's are the average's own). Each member's loss and rises are
  recorded by its place and its id; a posterior of one training's record is as it always was. A
  member's loss is a log density in its own z-scored coordinates, so two members' losses differ by
  that change of coordinates, the sum of the logs of their spreads' ratios, as well as by how well
  each fits; each rise is a difference of two losses in one member's coordinates, which the change
  does not touch.

The rises are reported, not judged: a part whose rise is near 0 is one the posterior reads little of,
not one it should not read. `tests/test_set_encoder.py` pins the replacement, each part changing only
what reads it and entering where it is read; `tests/test_set_checks.py` pins a tiny input use on the
card.

## Narrowing a set posterior

A set posterior is narrowed at one observation by a round of its own
(`core.SBI.set_rounds.round_sets`; the command line's [sets round](command-line.md#sets-round)). It
keeps every reason of the earlier design's rounds ([Narrowing rounds](#narrowing-rounds)) but one: a set posterior
has no rotation to cut its region in, so the region is cut along the posterior's own axes.
[Narrowing-round safety rules for a set posterior](rules-and-traps.md#narrowing-round-safety-rules-for-a-set-posterior)
says where each rule is enforced on this path and the test that pins it.

- **The region along the posterior's own axes.** 20,000 unweighted draws of the parent given the
  observation, in the coordinates its flow was trained in (each parameter's latent value less its
  mean over the training's rows, over their spread), give a covariance. Its eigenvectors, in
  ascending variance, are the axes, the best constrained first, each made to point where its largest
  entry is positive, so that the same draws give the same axes. Along each of the first K axes the
  region is the draws' central interval at the level; the rest keep the prior's full width. A draw
  that is not finite is left out of both and counted.
- **Why the posterior's axes.** The earlier design's rounds cut along the Fisher rotation's leading directions,
  where the posterior is close to axis-aligned. A set posterior has no rotation, and its own draws'
  principal axes are where it lies: along the axes of smallest variance it is best constrained, and
  those are the ones worth cutting, while a box in the physical parameters would cut the barely
  constrained ones on noise. Unweighted draws, as today's, apply no second likelihood.
- **The same region every time.** The draws are seeded from the observation's digest, the level, K
  and their number, so a round drawn again at the same observation draws the same region; the axes
  are kept with the record, never recomputed.
- **The z-scoring is the basis.** The axes mean something only in the parent's coordinates, so the
  region records the parent's mean and spread, bit for bit, and its id, and is refused against a
  parent whose differ.
- **Rows drawn again whole.** A set training draws a row's time scale again when its longest
  recording would run past the simulator's fine-step guard. Inside a region that would carry the row
  out of it along any axis the time scale loads on, turning the restriction into a reweighting, which
  NPE does not correct. A round draws such a row again whole, inside the region, so no direction is
  skipped, as the earlier design's rounds skip one loaded on t_scale. The share of the prior the region keeps, and
  the share of that inside the guard at the design's longest recording, are measured before anything
  is simulated and recorded, and a region whose rows could not be drawn is refused: one that keeps
  none of the prior; one that keeps so little that the rejection's most rounds of its most draws, a
  thousand of 2^20, are expected to hold fewer than the 65,536 rows drawn first to z-score the
  round's coordinates, which would otherwise be refused only once those draws were spent; and one
  with so little inside the guard that a row might be drawn the most rounds over without a draw
  inside it. A check's record counts such rows drawn again as `rows_redrawn`, where an amortized
  posterior's counts its time scales drawn again as `time_scales_redrawn`.
- **At the observation's design.** Every row a round trains on is at the observation's own design, its
  recordings' conditions and lengths in their order: the round's posterior is valid only near that
  observation, so nothing is spent on others. For a posterior of several variables every row also
  keeps exactly the variables the observation records, though the family the parent was trained on
  keeps some in part of its designs alone: around an observation of the position alone the open
  probability is hidden in every row, its numbers and those between the two put to 0 as a training
  hides them. The region's record names those variables; a parent of one variable has none to name. A
  round of two variables has run at small sizes alone, never at full size. A narrowed posterior reads
  only recordings of that design and of those variables, whatever is accepted, and reads recordings
  other than the observation's only with the consent to; its calibration, predictive check, step check
  and input use draw their truths from the region at that design, so a flat calibration certifies it
  on the region only, and a region they cannot draw from is refused under the posterior, whose region
  it is. Its narrowing is measured against the region's own draws, the rows it was trained on, not
  against the prior's: its coordinates are z-scored by the region's draws, so a narrowing of 1 is as
  wide as the region, not as the prior. Its predictive check's draws are the flow's own, not cut to
  the region: a draw the flow makes outside the region is simulated and judged as drawn.
- **The region's mass has a bound,** as today's: the box misses at most K(1 − q) of the posterior's
  mass, so at 99.9 % along five directions it holds at least 99.5 %.
- **A round of an average.** An averaged posterior ([An averaged set
  posterior](#an-averaged-set-posterior)) is narrowed as one posterior: its region is drawn once,
  from the average's draws given the observation, in its first member's coordinates, and then as
  many trainings as it has members are trained in that one region, in turn, each from its own seed,
  and averaged into a narrowed average. Each of them is a narrowed training of its own, read only
  with the consent to read a narrowed posterior; the narrowed average names that consent among its
  members'. A round of an average stopped between two of its trainings is continued in the region
  the last finished one's record holds, never drawn again, so the trainings of one round are
  narrowed in one region whatever stops it.

## An averaged set posterior

A single trained network of this kind tends to come out over-sure: its intervals a little too narrow,
mostly in the tails, so that a calibration at a design finds a parameter's 95 % interval holding a few
truths in a thousand fewer than it should. Averaging several trainings of the same design, each from a
seed of its own, is the usual remedy: where the trainings disagree the average is wider than each,
and where they agree it is as sharp. An averaged set posterior (`core.SBI.set_average`; the command
line's [sets average](command-line.md#sets-average)) is such an average, written as a posterior of its
own and read by its name wherever a set posterior is. The trainings can be trained for it in turn,
each from its own seed, and averaged as they finish (`train_averaged_sets`, the command line's
[sets train](command-line.md#sets-train) with `--trainings`): each holds its place in the average, so
that a stop during one of them is resumed from its kept pass and goes on to the average, and a stop
between two of them is continued after the last finished, with the same seeds and names as a run that
never stopped.

- **The mixture.** Each draw comes from one member, chosen at random with equal chance, and the
  density at a point is the members' densities there averaged. Each member's coordinates are its own,
  z-scored by the mean μ_k and spread σ_k of its own training's rows, so a member's draws are put in
  the first member's coordinates, (z_k σ_k + μ_k − μ_1) / σ_1, in double precision, and its density is
  read at the point put in its own, times the change of coordinates' factor, the product of σ_1 / σ_k
  over the parameters: p = (1/K) Σ_k p_k(z_k) Π σ_1 / σ_k, summed in logs. The first member's draws
  are its own, bit for bit. A calibration reads the average's ranks in the first member's
  coordinates; each parameter's map from one member's coordinates to another's is increasing, so a
  truth's rank among the draws is the same in any of them.
- **Why at random, with equal chance.** When every member is a correct posterior, a draw from a
  member chosen at random, whatever the observation and the truth, is a draw from that posterior, so
  the average is correct too and its ranks are spread evenly; when the members are each over-sure in
  their own places, the average is wider there. Picking the member that fits best would be one
  training again, over-sure as any; equal weights fit nothing more. The choice is one whole number a
  draw, drawn after the members' draws from the generator a check seeds, so the same seed gives the
  same draws.
- **Every member reads every recording.** Each recording is read by each member's own encoder, their
  representations joined in the members' order and each member's flow given its own, so the
  representation an inference writes is as wide as the members' together. A recording lies outside
  what the average was trained on when any member's reading says so. Because every recording a check
  reads is read by every member, the sizes its batches and its simulation calls are cut by are the
  members' least divided by their count, and at most eight members are averaged.
- **One design.** The members are trainings of one design: one prior, one experiment, the same
  statistic sets, learned part, encoder and flow shapes, simulator, clock, step divisor and grid of
  lengths, and one box; only their seeds differ, and so their networks and their z-scorings. A
  narrowed posterior is no training of the design, its rows drawn inside a region around one
  observation, and is averaged only with the other trainings of its narrowing round, each narrowed in
  the same region, into a narrowed average, and only with the consent to read a narrowed posterior,
  which the average's record names; an average is refused as a member.
- **What it is read by member.** The use of each part of the input
  ([The use of each part of the input](#the-use-of-each-part-of-the-input)) measures what one network
  reads, so it reads an average member by member, on the same rows. A narrowing round
  ([Narrowing a set posterior](#narrowing-a-set-posterior)) of an average draws its region from the
  average's draws and trains a narrowed training for each member in it, averaged.
- **The floor still binds.** An average's spread along each parameter is at least its members' spread
  averaged, and more where their draws' means disagree, so it could pass a calibration by being vague;
  the calibration reads its narrowing as it reads any set
  posterior's ([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)), and
  the floor holds it alike.

`tests/test_set_average.py` pins the record, the draws put in the first member's coordinates, each
member's share of 30,000 draws within four binomial errors of an equal one, the density worked by
hand, the reading of each recording by every member, every refusal, the averaged training's seeds,
names, lines, stops, resumes and continuations with the trainer standing in, and, on the card, an
average of two tiny trainings calibrated and checked by the predictive check and the step check, and
an average of two tiny trainings stopped after the second's first saved pass and resumed to the
average.

## The pass rule

A set posterior is judged by one rule (`core.SBI.set_pass_rule.pass_rule_sets`; the command line's
[sets pass-rule](command-line.md#sets-pass-rule)), read from the checks above at fixed designs.

- **The designs.** An amortized posterior is checked at three sets of recordings, made from the
  experiment it was trained for (`core.SBI.check_sets`), in this order:
  - `spontaneous-pair`: two spontaneous recordings, each as long as the longest of the experiment's
    own;
  - `bench`: the experiment's own recordings, its usual set;
  - `largest`: the most its family draws. It takes the most spontaneous recordings the family allows,
    fewer where a drive would otherwise find no room, then as many drives as fit beside them, then each
    drive recorded as often as still fits. Every recording is of the longest length, and the drives are
    single tones spread evenly on a log scale over the family's frequencies, on the model's drives in
    turn, each at the amplitude the usual set gives that drive.

  Every one lies inside the family, so that no check refuses it. Where the family holds no such set,
  the nearest it holds is taken: a family that is always driven gives two recordings under one drive in
  place of the spontaneous pair. For the development experiment they are two recordings of 10 s, two
  spontaneous and two driven at 31.64 Hz, and 32 recordings under 12 drives, which the hair bundle's three
  files of those names hold. Where the family draws fewer drives a set than the model has, some drive may be in
  none of the three: the rule's last line, its record and the Checks step then say that the posterior
  was never checked on recordings driven on it. A set of the same recordings as an earlier one is
  checked once: with a usual set of two spontaneous recordings, `bench` is the pair again, and passes
  or fails with it.
- **A file of a design's name.** The sets need no file. One is read in a set's place, its description
  with it, only when it holds that very set: the same recordings, of the posterior's variables with
  the same measurement noise, over the same family, at its frame interval. The file may be named for
  the design (`bench.json`) or, where that one does not stand, be the one named after it
  (`bench-*.json`, as `bench-two.json` is for a posterior of x and p). Any other file of those names
  is passed over, and the log says why. `sets sbc`, `sets ppc`, `sets step` and a cell's inference
  read a design of these three names the same way; any other name is a file's, which must be there. A
  narrowed posterior is checked at its round's design alone, read from its region ([Narrowing a set
  posterior](#narrowing-a-set-posterior)). Each design is recorded whole, its text as the software
  writes it with that text's sha256, so that a record says what was checked whether a file held it or
  not.
- **What a verdict is of.** A verdict belongs to recordings, not to a name. The Checks step counts for
  a design the newest full-size reading of the recordings that design holds now, under whichever name
  it was read, and says of a reading made at other recordings that it was.
- **A design's verdict.** At each design, a calibration
  ([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)) and a
  predictive check ([The readable predictive check](#the-readable-predictive-check)), each written as
  its own record from the rule's seed. The design passes when the calibration's coverage holds, every
  parameter at every level, the predictive check passes, and, where the floor is judged, it holds.
- **Every subset.** A posterior of several variables is read in the field on recordings of whichever
  of them a bench records, so it is checked at each design with each subset of its variables its
  training drew: the whole set first, then fewer (x and p, then x alone, for the hair bundle's twins,
  whose family keeps x in every design and p in half). A design passes only when it passes with every
  subset, and where its narrowing is judged, with each; the entry of the design reads as the
  subset that decides it, the first that fails, else the whole set, and lists every subset's own. A
  posterior of one variable has one subset, its own, and is judged as it always was; a narrowed
  posterior has one too, the variables its round's observation records.
- **Paired, not independent.** Every design's checks draw from the rule's one seed, each check's
  streams salted by its name, so the three designs' calibrations draw largely the same truths, and
  their predictive checks the same: the three verdicts are paired readings of one set of truths, not
  three independent trials. A posterior that passes at all three has passed one draw of truths read
  three ways; a second rule from another seed is the independent repeat.
- **The floor.** Coverage alone would pass a posterior that learned nothing, so an amortized posterior
  is held to one of two bars, at one design.
  - **0.69, where it was measured.** For the hair bundle, on a box whose parameters but T are tier-1's
    twelve, the average narrowing at two spontaneous recordings of 10 s is to be at or under 0.69, the
    hybrid representation's over those twelve from one such recording: two are to narrow at least as
    far. It is held against any posterior of those twelve whose two are of 10 s, whatever variable they
    record, with whatever noise and at whatever frame interval, though it was measured at the
    development experiment's alone; it is the harder of the two bars, so no pass means less for it, but
    a posterior recorded otherwise that misses it has missed a bar nobody measured there.
  - **It must have learned something, for any other posterior.** The parameter that narrowed most is
    to be at or under 0.9 of its starting range's spread, at the experiment's own recordings (`bench`,
    or the pair where they are the same). It is looked for among those the average counts: a
    temperature the model takes as given is not one of them, so it never meets the bar alone. That
    holds a model of your own, and the hair bundle on another box or trained on recordings of another
    length: there 0.69 was measured on other recordings, and the page says so. It is a low bar on
    purpose. It catches a posterior as wide as its prior, and says nothing of how much more could have
    been learned.

  At the other designs the reading is reported and not judged, with the design it is judged at. A
  narrowed posterior's narrowing is read against its region's spread, not the prior's, so its floor is
  reported and judged nowhere.
- **A time scale that long recordings cut.** A time scale too short for a long recording is drawn again
  ([Calibration at a design, and the floor](#calibration-at-a-design-and-the-floor)), so the truths lie
  on a part of its range alone, and answers spread over that part are narrower than the range with
  nothing learned. Where the second bar is judged, the time scale's narrowing is therefore divided by
  the share of the draws that were kept, and the page says both numbers. Every other parameter's
  narrowing, the average and the bar of 0.69 are read as they stand.
- **The rule.** It passes when every design passes, with every subset, and is stated only when every
  design of the posterior was checked in its record: a design checked alone is judged, and the rule
  left unstated.
- **The sizes.** The checks' own full sizes: 1,000 observations of 1,000 draws for each calibration
  and 100 observations for each predictive check. A rule read smaller is recorded as not full size:
  its lines are wider and its predictive share is read over fewer observations, so it is a reading,
  not a verdict to act on. The predictive check is not a sharp test: a design that passes it is one
  whose readable statistics the posterior's draws reproduce, no more.
- **How long it takes.** It follows what the sets hold and how much there is to simulate, so it was
  measured for the hair bundle's three sets alone, and for no other model does the window name a time:
  it says how many recordings of how many seconds the sets hold. On averages of three trainings of
  the development experiment the calibrations took under a minute a design, and the predictive
  checks about 42 s at the spontaneous pair, 69 to 82 s at the bench design and 2,727 to 2,823 s at
  the largest: about 50 minutes in all, nearly all of it the predictive check at the largest design.
  A posterior of two variables runs each design with both and again with the position alone, its
  predictive checks reading both variables' tests and draws with both: on the average of three
  one-hour trainings of `development-two`, about 6 minutes at the spontaneous pair, 4 at the bench
  design and 201 at the largest, about three and a half hours in all. **With no memory limit set, or a
  large one, a calibration's draws can take minutes where they take seconds under a limit of 6 GiB**: at 8
  GiB or more for a model of four to six parameters, and at 12 GiB or more for the hair bundle, its 1,000
  observations of 1,000 draws are drawn in one piece, past the size at which one step of the library that
  draws them goes from under a millisecond to many seconds. The draws of a posterior of one training took
  about four minutes so, at one design, and those of an average of three take about three times that.
  The window's Checks step runs the three designs one after another, or one design alone.
- **What was measured.** In December 2026 single six-hour trainings of the development experiment
  missed the rule at two seeds of three; two averages of three such trainings, from six seeds,
  passed it, their least coverage at 0.95 at or above 0.948 against its line of 0.922 and their floors
  0.649 and 0.655, no predictive check flagging any of its 100 observations. That is why the
  window's Training step opens at three trainings to average.

`tests/test_set_pass_rule.py` pins each design's verdict with the two checks standing in, the floor's
bar and where it is judged, the rule stated only when every design ran, the sizes, a narrowed
posterior's round's design, the records and their parents, every refusal before any check runs, each
design's twin and its refusals, a posterior of two variables read with every subset and passing only
when every design passes with each, and tiny pass rules on the card, of one variable and of two.

## Open questions

Each is unknown today; each paragraph says what would settle it.

**M-replicate conditioning, first.** A posterior's width mixes a real degeneracy in the parameters
with the sampling noise of summary statistics computed from one realisation, and nothing here
separates the two. Simulating M independent passive traces for each parameter set, and conditioning
on the set with a permutation-invariant encoder, as the set encoder reads a set of recordings
([The set encoder](#the-set-encoder)), would. Widths falling as M^−1/2 mean estimator noise, which longer or repeated recordings fix; widths
that saturate mean a real degeneracy, which only a new observable reaches. It comes before any
experiment design, or an experiment could be designed for a parameter whose width was never
degeneracy.

**The thermal tail.** Above the bundle's corner frequency its displacement spectrum tends to
2k_BT / (λω²), with λ the bundle's friction. In the model's parameters that is
2 · x_scale² / (n · beta · t_scale · ω²), and on the tier-1 box λ = f_scale · t_scale / x_scale. It is
an absolute reading of those scales, and no feature takes it: every Group B feature is a ratio or a
fraction, normalised by the spectrum's own frequencies or power, so the spectral block is blind to
the tail's level. The proposal is one new feature, the mean of log(ω² S_X(ω)) over about a decade
above the corner, with a valid flag for rows whose tail is unresolved. It pairs with tier 1, whose
constraint is what makes the prefactor absolute. What would settle it: add the feature and read its
handles in the degeneracy map; a change to the feature set forces a full re-simulation.

**New observables: a step for k, intermodulation for the nonlinearity.** Only after the
M-replicate study.

- For k, a step or force-clamp transient, which is read without a lock-in and so without its
  ceiling or its frequency selectivity ([The chi mode of the earlier design](#the-chi-mode-of-the-earlier-design)).
- For the parameters that shape the model's nonlinearity (delta_E and beta in the channels' open
  probability, and f_max and s in the motor force and its calcium feedback, which set where on it the
  bundle sits), two-tone intermodulation at 2ω₁ − ω₂, with both drives inside the sub-resonance
  band. The measured frequency is not driven, which avoids entrainment, and the product's amplitude
  reads the nonlinearity directly.

Nothing in the tool measures either. Settling each means simulating the protocol and reading its
handles in the degeneracy map.

**Tiers 2 and 3, and fixing T.** Tier 2 would take x_scale from the instrument's calibration and the
sampling interval and recording length from the protocol; tier 3 would restrict the prior to the Ω₀
band a preparation actually produces, recorded as derived from data. Neither is built. Tier 2 needs
the lab's calibration of its displacement measurement (a bead or photodiode calibration) and its
recording protocol; tier 3 needs Ω₀ measured across a population of the preparation's cells. The
alternative to tier 1's inferred temperature is to fix T at 300 K and infer 12 parameters: a cleaner
reading, since T is weakly informed and nearly degenerate with n
([The tier-1 constraint and temperature](#the-tier-1-constraint-and-temperature)), and a larger
change. The retrain's own measurement would settle it: how much temperature's marginal narrows
against its prior (its line in the informativeness breakdown), and where the truth falls in it.

**The walk's step.** The prior's random walk steps 0.01 in every parameter's own units, whatever
its range (from 2 for tau to 290 for n), so on the master and tier-1 boxes it adds near-copies of the
census's points rather than exploring: the accepted set is the census, re-weighted slightly
([The prior](#the-prior)). That is harmless where nearly the whole box is stable. For a model whose
stable region is thin, a step sized to each parameter's range would follow the region further.
Whether to size it so is a decision about the prior's shape; the `[prior] fill` line in a prior's
`log.txt` gives the walk's counts.

**Log-sampling the non-dimensional census.** The census draws uniformly in the linear box (the
`_global_map` of every prior, `core.SBI.Priors.user_prior.UserPrior._global_map` included). A user
model's per-parameter log box changes only the coordinate the mixture is fitted in, not where the
census puts its candidates, so it moves no prior mass. Making the census geometric would move mass
toward the low end of the wide parameters. It is a decision about what the prior should mean, not a
measurement.

**Pooling rows across rounds.** A narrowing round trains only on the rows it simulates: the region is
part of its cache's identity, so a round never resumes an amortized run's rows. Pooling rows across
rounds would cut a round's cost. It is left open because the rounds' rows come from different
proposals, and their mixture is proportional to the prior, with one constant, only inside every
round's region at once. Settling it takes that argument made for this code's regions and its t_scale
override, and a test with a known answer like the one that pins the truncated-prior rule.

**The step the dynamics need.** The solver's largest non-dimensional step comes from a prior bound,
not from the dynamics. On cells with a stiff gating nonlinearity the plain step left a bias of up to
about half a spread in several passive features and a lag in the forced response's phase; the
corrected step removes nearly all of it at the same step
([Nondimensionalisation](#nondimensionalisation) has the measurement). Two things stay open. Which
rows have a measurable third harmonic (`E2_log_h3`'s valid flag, near the frames' Nyquist frequency
at the shortest time scales) is not settled at the clock's step under either rule. And a model of
your own whose noise depends on its own variable keeps the plain step: the corrected step would serve
it once its drift carries the correction −½ ∂D/∂x for that variable, which nobody has measured.

**Truncating every direction.** A round may ask for as many directions as the posterior's latent
width, and is refused only above that. It then truncates every direction the t_scale rule allows,
the flat ones included, which is what the eigenbasis rule exists to prevent. Whether the largest
count should be lower is still to decide.

**Correcting the −log P(A) inflation.** A narrowed posterior's informativeness is inflated by
−log P(A), which is printed and never subtracted ([Narrowing rounds](#narrowing-rounds)); whether to
subtract it has not been decided.
