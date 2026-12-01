# The hybrid representation (phase 3 of the observation design) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the representation of one spontaneous recording (a learned two-branch encoder joined with chosen statistic
sets), its trainer on rows the fused simulator makes, and judge it against M2's 41 features on the typed 3D model.

**Architecture:** Four new modules under `core/SBI/`, reached by no front end: the statistic sets (the 47 generic
statistics and today's features groups A to F, chosen by name), the trainer's simulation call (prepared once, a pass
simulated in parts within the memory limit, each row on its own clock, reduced on the card into pinned processor
memory), the network (two branches, the chosen numbers, frozen clipping), and the trainer with its evaluation and two
checks. The comparison runs in the workspace on the card and writes no repository file.

**Tech Stack:** Python 3.12, torch 2.9 (CUDA, cuFFT), sbi 0.26 (`posterior_nn`, NSF), numpy 2.3 and scipy 1.16 (the
float64 references in the tests), the fused simulator of phase 2 (`core/Solvers/fused.py`).

**Spec:** `docs/superpowers/specs/2026-12-01-hybrid-representation-design.md` (approved `ec9c75fb`), which settles the
observation design's part D and phase 3 (`docs/superpowers/specs/2026-11-23-observations-as-data-design.md`) as the
fused simulator's 6F amends it (`docs/superpowers/specs/2026-11-27-fused-simulator-design.md`).

## Global Constraints

- Nothing a user can run computes anything different: no front end imports the new modules; `core/Solvers/sdeint.py`,
  `core/Simulator/` and every name in `core.SBI.fit_state.FIT_CODE` and `FIT_CONSTANTS` are not edited (today's
  `core/SBI/statistics.py` and `summaries.py` are called, never edited).
- Every knob is an argument, never a config write; every pre-spend refusal is a `core.refusals.Refusal` with a field
  key; nothing is written under `Artifacts/`; no new dependency.
- Nothing shippable (`core/`, `tests/`, `docs/guide/`, the top-level files) cites the working record: no "M1", "M2",
  "phase N", "Task N", "spec", "plan", "ledger", "ruling", "superpowers", "sdd", no section sign. A bare token shaped
  like `[A-Z]\d{1,3}` (`B1`, `G2`) is refused outside `core/SBI/statistics.py` and `summaries.py`: name a feature by its
  full label (`B1_log_Q`) or its group letter (`A` to `F`). Test names hold no `_<letter><digits>_` token
  (`tests/test_source_hygiene.py`).
- Every check is written first and seen to fail (red), then made to pass; card tests are `@pytest.mark.gpu`.
- The interpreter is `.\.venv\Scripts\python.exe`; one pytest process at a time; no source edit while a suite runs.
  Per commit, run the suites edited and their direct importers; the broad set once per task, before its last code
  commit: `.\.venv\Scripts\python.exe -m pytest tests/test_statistic_sets.py tests/test_training_rows.py
  tests/test_hybrid.py tests/test_recordings.py tests/test_fused_kernel.py tests/test_cpu_kernel.py
  tests/test_kernel_printer.py tests/test_user_sbi.py tests/test_source_hygiene.py tests/test_docs.py -q -p
  no:cacheprovider` (the files that exist by then).
- Float32 on the card; batched over recordings, no Python loop over rows or frames in the statistics, the reduction or
  the network.
- Commits on local `main`, one per logical step, short subjects, never amended, ending with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `CLAUDE.md` is not edited by any task.

## Review Focus

- A recording at the shortest length (1,000 frames) and at the longest (60,000) through every set and through the
  network: finite numbers and the expected shapes (Task 1, Task 3), and no out-of-memory at a batch of 1,024 on the
  card (Task 1's gpu test for the sets; Task 4's budget step runs the network's forward pass there).
- A tiny amplitude (1e-20) or a huge one (1e20) in the channel's units, whose squares leave float32's range: the
  standardisation must not overflow or underflow (Task 1's offset-and-scale test).
- A part whose allocation fails partway through a pass (the desktop takes memory): the part is halved and the pass is
  the same, bit for bit; one row that cannot fit raises an out-of-memory error, never a refusal (Task 2).
- A pass whose rows are all non-finite in one stride, or whose every row is non-finite: the scaling and the spread are
  fitted on finite rows only and refuse (ValueError) when none are left (Task 3).
- A choice naming an unknown set or number, or leaving nothing to read (no learned part and no numbers): a ValueError
  naming the known names, the nearest first (Task 1, Task 3).

## Files

- Create `core/SBI/statistic_sets.py` — statistic sets, the generic set, today's features as a set, a choice. Tests:
  `tests/test_statistic_sets.py`.
- Create `core/SBI/training_rows.py` — the trainer's simulation call and its reduction. Tests:
  `tests/test_training_rows.py`.
- Create `core/SBI/hybrid.py` — the network, its frozen scaling, the in-distribution check. Create
  `core/SBI/hybrid_training.py` — the trainer, the evaluation, the step check. Tests: `tests/test_hybrid.py`.
- Modify `core/SBI/recordings.py` (two docstrings; a failed memory reading; an out-of-memory error in the test launch),
  `core/Solvers/fused.py:436` (the scan's plural), `tests/test_user_sbi.py:2278-2291` (the `.simulate(` scan),
  `tests/test_recordings.py`, `tests/test_fused_kernel.py`.
- Modify `docs/guide/architecture.md`, `science.md`, `testing.md`, `rules-and-traps.md`.
- Workspace (untracked): `.superpowers/sdd/2026-12-01-observation-design-phase-3/measurements/` — the comparison's
  scripts, logs and results.

---

### Task 1: The statistic sets

**Files:** Create `core/SBI/statistic_sets.py`; Test `tests/test_statistic_sets.py`.

**Interfaces — Produces:**
- `StatisticSet` (frozen dataclass): `name: str`, `version: int` (raised by hand when what it computes changes),
  `names: tuple[str, ...]` (its numbers in order, flags among them), `flags: dict[str, tuple[str, ...]]` (a flag's name
  to the names it marks), `groups: dict[str, tuple[str, ...]]` (a shortcut to the names it stands for),
  `compute: Callable[[torch.Tensor, float], torch.Tensor]` — `(recordings (rows, frames) in the channel's units, frame
  interval in the cell's time unit)` to `(rows, len(names))` float32 on the recordings' device; a recording with a
  non-finite frame gives a row of NaN.
- `Chosen` (frozen dataclass): `set: StatisticSet`, `columns: tuple[int, ...]` (places in `set.names`, in set order,
  each flag of a chosen number included); property `names`.
- `SETS: dict[str, StatisticSet]` — `{"generic": GENERIC, "features": FEATURES}`.
- `choose(name: str, only: Sequence[str] | None = None) -> Chosen` — `only` holds numbers' names and group shortcuts;
  ValueError for an unknown set, an unknown name (the known names listed, the nearest first by `difflib`), or an empty
  choice.
- `compute(chosen: Sequence[Chosen], recordings: torch.Tensor, frame_interval: float) -> torch.Tensor` —
  `(rows, sum of the chosen widths)`, the sets in the order chosen.
- `GENERIC_NAMES: tuple[str, ...]` — the 47 names, exactly: `band_01` … `band_12`; `peak_freq`, `peak_width`,
  `peak_clear`; `rolloff`; `acf_1`, `acf_2`, `acf_4`, `acf_8`, `acf_16`, `acf_32`, `acf_64`, `acf_128`; `hermite_3` …
  `hermite_6`; `quantile_05`, `quantile_25`, `quantile_50`, `quantile_75`, `quantile_95`; `envelope_cv`,
  `inst_freq_spread`, `phase_diffusion`, `envelope_freq_corr`; `irreversibility_1`, `irreversibility_4`,
  `irreversibility_16`; `increment_kurtosis_1`, `increment_kurtosis_4`, `increment_kurtosis_16`; `bicoherence_peak`,
  `bicoherence_mean`; `crossing_cv`, `crossings_enough`. Flags: `peak_clear` marks `envelope_cv`, `inst_freq_spread`,
  `phase_diffusion`, `envelope_freq_corr`, `bicoherence_peak`; `crossings_enough` marks `crossing_cv`. Groups:
  `spectrum`, `peak`, `rolloff`, `autocorrelation`, `amplitude`, `around_peak`, `shape`.
- `GENERIC` — name `"generic"`, version 1. `FEATURES` — name `"features"`, version
  `statistics.FEATURE_SET_VERSION` (1): the 30 labels of groups A to F in `statistics.FEATURE_LABELS` order, then the
  8 `statistics.VALID_FLAG_LABELS`; groups `"A"` to `"F"`; each flag marks the labels its comment in `statistics.py`
  names (`V_B7_secondary` both `B7` labels); computed as `summaries.gen_stats(recordings, None, frame_interval, None,
  None, None, device=recordings.device, spontaneous_only=True)` with group G's 11 columns dropped, returned on the
  recordings' device.

**The generic set's definitions** (spec 4A; `z` the recording less its mean over its population standard deviation;
`N` frames; `X` the real FFT of `z` zero-padded to `n_fft = 2N`, bin `k` at `k / n_fft` cycles a frame; `P = |X|^2`;
logs natural): `band_i` = `log(max(fraction, 1e-12))` of the power (bins above DC) in the i-th of 12 bands with edges
log-spaced from 1e-3 to 0.5 cycles a frame; `peak_freq` = `log` of the frequency of the largest value of `P` smoothed
over 5 bins, DC and the bins below `2 / N` cycles a frame excluded; `peak_width` = `log` of its half-power full width
(linearly interpolated) over its frequency; `peak_clear` = 1 when that smoothed peak is at least 4 times the median of
the smoothed spectrum from half to twice its frequency; `rolloff` = the least-squares slope of the log of the mean power
in 8 log-spaced sub-bands from 0.05 to 0.5 cycles a frame against the log of their centres; `acf_k` = the inverse
FFT of `P` at lag `k` over lag 0; `hermite_k` = `mean(He_k(z)) / k!` (probabilists'); `quantile_q` = numpy's linear
quantile of `z`; the around-the-peak four from the analytic signal of `z` band-passed by a window around the peak
(one inverse FFT of the band-passed one-sided transform, the first `N` samples, 5 % dropped at each end):
`envelope_cv` = std over mean of the envelope, `inst_freq_spread` = std of the instantaneous frequency (cycles a
frame) over the peak frequency, `phase_diffusion` = `var(phi(t + tau) - phi(t)) / (2 tau)` at `tau` = four periods,
over `2 pi` times the peak frequency, `envelope_freq_corr` = their Pearson correlation; `irreversibility_l` =
`mean(d^3) / mean(d^2)^1.5` and `increment_kurtosis_l` = `mean(d^4) / mean(d^2)^2 - 3`, `d` the increments at lag `l`;
`bicoherence_*` = `|sum X1 X2 conj(X3)|^2 / (sum |X1 X2|^2 sum |X3|^2)` over a small band of neighbouring bins at
(`f_peak`, `f_peak`) and averaged over a fixed set of pairs across the spectrum; `crossing_cv` = std over mean of the
intervals between upward crossings of 0, with `crossings_enough` = 1 at three crossings or more. A zero (0/0) where a
recording is constant gives 0, the flags 0. The band-pass's shape, the bicoherence's band and pairs: the builder's,
within these.

- [ ] **Step 1: Write the failing tests** in `tests/test_statistic_sets.py`, the float64 references written in the test
  file independently of the module (direct sums for the autocorrelation, `scipy.signal.hilbert`, `numpy.quantile`,
  `numpy.polynomial.hermite_e.hermeval`, `scipy.signal.periodogram` for the bands):
  - `test_every_generic_statistic_equals_its_float64_reference` — on Ornstein-Uhlenbeck, noisy-sinusoid and skewed
    recordings of 1,000, 10,000 and 60,000 frames: each of the 47 within `rtol=1e-3, atol=1e-4` of the reference, the
    flags equal.
  - `test_white_noise_and_an_ornstein_uhlenbeck_process_give_their_known_spectrum_and_autocorrelation` — band fractions
    within 4 sampling errors of the flat spectrum's and of the AR(1) spectrum's integral; `acf_k` within `4 / sqrt(N)`
    of `a^k`; `peak_clear` 0.
  - `test_a_noisy_sinusoid_gives_its_peak_envelope_and_phase_diffusion` — `exp(peak_freq)` within one bin of `f0`;
    `peak_clear` 1; `phase_diffusion` within 20 % of the simulated phase walk's; `envelope_cv` below 0.05 with no
    amplitude noise.
  - `test_gaussian_samples_have_hermite_coefficients_within_their_sampling_error` (4 standard errors,
    `1 / sqrt(k! N)`), and `test_a_skewed_distribution_has_its_known_third_coefficient` (`skew / 6`).
  - `test_a_reversible_signal_reads_zero_irreversibility_and_an_irreversible_one_does_not`;
    `test_filtered_noise_has_low_bicoherence_and_a_quadratically_coupled_signal_high` (below 0.1, above 0.5, at the
    pairs the coupling makes).
  - `test_the_generic_set_is_unchanged_by_an_offset_or_a_scale` (offsets 0 and 1e3, scales 1e-20, 1, 1e20);
    `test_the_generic_set_is_unchanged_by_a_stationary_recordings_start` (two windows of one long recording, within
    sampling error); `test_a_batch_gives_what_its_rows_give_one_at_a_time` (bit for bit on the card and on the
    processor); `test_float32_stays_within_its_tolerance_of_float64`.
  - `test_a_constant_recording_gives_finite_numbers_with_both_flags_0`; `test_a_non_finite_recording_gives_a_row_of_nan`
    (its neighbours untouched); `test_no_spectral_peak_sets_the_flagged_numbers_to_0`.
  - `test_the_features_set_is_todays_groups_a_to_f_bit_for_bit` (against `summaries.gen_stats` on the same recordings);
    `test_a_subset_brings_the_flags_of_what_it_names` (`choose("features", ["B1_log_Q"])` holds `V_B1_Q`;
    `choose("generic", ["envelope_cv"])` holds `peak_clear`); `test_a_group_shortcut_stands_for_its_names`;
    `test_an_unknown_set_or_name_is_refused_naming_the_nearest` (`choose("generic", ["peak_frq"])` names `peak_freq`
    first); `test_an_empty_choice_is_refused`.
  - `@pytest.mark.gpu` `test_the_generic_set_runs_on_the_card_at_1000_and_60000_frames` (a batch of 1,024; finite;
    on the card).
- [ ] **Step 2: Run them; see each fail** — `.\.venv\Scripts\python.exe -m pytest tests/test_statistic_sets.py -q`:
  every test fails (no module).
- [ ] **Step 3: Implement `core/SBI/statistic_sets.py`** to the interfaces and definitions above, one FFT of each
  recording feeding the spectrum, the autocorrelation, the band-pass and analytic signal, and the bicoherence;
  quantiles by sorting (not `torch.quantile`, whose input is capped at 2^24 elements).
- [ ] **Step 4: Run them; see them pass**, then the hygiene and docs suites.
- [ ] **Step 5: Measure the generic set's speed** on the card (a workspace script,
  `measurements/budget_task1.py`): time per recording at a batch of 1,024 at 1,000, 10,000 and 60,000 frames, against
  M1's encoder (about 1 µs per 1,000 frames a pass). Over it: make it cheaper in this task (CUDA graphs, fused
  arithmetic); a statistic still over it is reported to the controller, never cut silently.
- [ ] **Step 6: Commit** — `git commit -m "The statistic sets: the generic set and today's features"`.

### Task 2: The trainer's simulation call, and phase 2's leftovers

**Files:** Create `core/SBI/training_rows.py`; Test `tests/test_training_rows.py`; Modify `core/SBI/recordings.py`,
`core/Solvers/fused.py:436`, `tests/test_user_sbi.py:2278-2291`, `tests/test_recordings.py`,
`tests/test_fused_kernel.py`.

**Interfaces — Consumes:** `statistic_sets.Chosen`, `statistic_sets.compute` (Task 1); `fused.build`,
`fused.simulate`, `fused.key_from_seed`, `fused.peak_elements`, `fused.Key`, `clock.rows_clock`, `clock.stride_for`,
`pipeline.sim_memory_budget_elements`, `user_prior.drawn_inits`, and `recordings`' preparation helpers
(`_refuse_conditions`, `_refuse_channel_parameters`, `_settling`, `_channel_columns`, `_test_launch`), imported, not
copied.

**Interfaces — Produces:**
- `Reduced` (frozen dataclass): `traces` `(rows, frames)` float32 in pinned processor memory, each recording less its
  mean over its population standard deviation; `offset` `(rows,)` (its mean, in the channel's units); `log_scale`
  `(rows,)` (the log of its standard deviation); `statistics` `(rows, width)` (the chosen sets' numbers); `finite`
  `(rows,)` bool; `final` `(rows, n_vars)`; all in the caller's row order.
- `RowSimulator(spec, experiment, *, nd_idx, rescale_idx, tokens, t_scale_hi, chosen, device="cuda")` — prepared
  once: an experiment of exactly one spontaneous recording of one channel (else ValueError), its refusals as
  `simulate_recordings` makes them, the card's kernel built and test-launched with no fallback (a failure refused under
  `field="model"`); attribute `frames`.
- `RowSimulator.simulate(nd, rescale, *, key, noise_key, rng, step_divisor=1) -> Reduced` — starts drawn from `rng`
  (a `numpy.random.RandomState`) by `drawn_inits` in the caller's order; rows ordered stably by the stride their own time
  scale needs (`clock.stride_for` of the frame interval over the time scale, over the fine step), each row's global
  index its place in that order; one launch clock per stride (`rows_clock`; asserted equal to that stride); parts cut
  within a stride, at their global places, each part's whole peak counted (`fused.peak_elements` plus the copy out of
  the frame-major output and the sets' working memory) against `pipeline.sim_memory_budget_elements`; an allocation
  that fails halves the part and retries, and one row that does not fit raises `torch.OutOfMemoryError`; each part
  reduced on the card and copied into a pinned buffer kept across calls; `step_divisor` multiplies every stride and the
  settling's steps and divides their steps (the step check's halving at 2); a recording past the fine-step guard
  refused under `field="experiment"` before anything is spent.
- `pass_keys(generator: torch.Generator) -> tuple[fused.Key, fused.Key]` (a pass's dynamics and noise keys, drawn from
  the training's own generator); `set_keys(seed: int) -> tuple[fused.Key, fused.Key]` (a fixed set's, from its seed).

- [ ] **Step 1: Write the failing tests** in `tests/test_training_rows.py` (gpu-marked where on the card; the typed
  model and `default_experiment` with a 1 s recording for speed):
  - `test_a_set_is_the_same_bit_for_bit_however_it_is_cut` — whole against parts of 3 rows (the budget patched).
  - `test_rows_of_another_stride_leave_a_strides_rows_unchanged` — a pass of rows at one stride, then the same with
    rows of a longer stride added: the first rows bit for bit.
  - `test_each_row_runs_the_clock_it_would_run_alone` — each launch's stride and each row's step equal
    `clock.frame_clock` at the row's time scale.
  - `test_the_step_divisor_halves_every_fine_step` — at 2: stride doubled, step halved, settling steps doubled at half
    the step.
  - `test_passes_differ_and_a_seeded_training_repeats_itself`; `test_a_fixed_set_is_the_same_each_time_it_is_made`.
  - `test_the_reduction_equals_the_kernels_own_output` — traces, offset, log scale and numbers against
    `fused.simulate`'s output for the same rows, keys and global indices, reduced in float64 by hand.
  - `test_the_pass_comes_back_in_the_callers_order`; `test_a_recording_that_blows_up_is_marked_not_finite` (its
    neighbours bit for bit).
  - `test_a_card_that_cannot_build_its_kernel_refuses_the_training` (`fused.build` patched to raise; a `Refusal` with
    `field="model"`, nothing simulated).
  - `test_an_out_of_memory_error_in_the_test_launch_is_an_out_of_memory_error` (here and, in
    `tests/test_recordings.py`, for `simulate_recordings` with and without `fallback`).
  - `test_a_part_whose_allocation_fails_is_halved_and_changes_no_number`;
    `test_one_row_that_does_not_fit_raises_out_of_memory`.
  - `test_a_recording_past_the_fine_step_guard_is_refused_before_anything_is_spent`.
  - In `tests/test_recordings.py`: `test_a_card_whose_memory_cannot_be_read_falls_back_to_the_processor`
    (`torch.cuda.mem_get_info` patched to raise: with `fallback`, the processor's copy and its warning; without, a
    `Refusal` under `model`).
  - In `tests/test_fused_kernel.py`: `test_the_double_precision_scan_says_one_line_for_one` (the scan patched to find
    one line: the message reads "at 1 line:").
  - In `tests/test_user_sbi.py:2278-2291`: the scan counts only calls whose receiver is not the `fused` or `cpu_kernel`
    module, and asserts that `core/SBI/training_rows.py` holds a `fused.simulate(` call it spares.
- [ ] **Step 2: Run them; see each fail.**
- [ ] **Step 3: Implement `core/SBI/training_rows.py`** to the interfaces above.
- [ ] **Step 4: Fix the carried items in `core/SBI/recordings.py` and `core/Solvers/fused.py`:** the module docstring
  (lines 61-64) and `simulate_recordings`' (lines 190-192) say that an out-of-memory error from a launch reaches the
  caller as it is; `_ready` reads the card's free memory (`torch.cuda.mem_get_info`) inside its card `try`, so a
  failed reading is the card's failure (fallback, or a refusal); `_ready` raises an out-of-memory error from the card's
  test launch as it is instead of taking it as the card's failure; `fused.py:436` says "1 line" for one.
- [ ] **Step 5: Run them; see them pass**, then the broad set (Global Constraints).
- [ ] **Step 6: Commit** in two commits: `"The trainer's simulation call"` and `"The recordings call: a failed memory
  reading, an out-of-memory test launch, its words"`.

### Task 3: The network, the trainer and the two checks

**Files:** Create `core/SBI/hybrid.py`, `core/SBI/hybrid_training.py`; Test `tests/test_hybrid.py`.

**Interfaces — Consumes:** `training_rows.Reduced` (Task 2); `statistic_sets.Chosen` (Task 1);
`sbi.neural_nets.posterior_nn`.

**Interfaces — Produces (`core/SBI/hybrid.py`):**
- `Scaling` (frozen dataclass): `lo`, `hi`, `mean`, `std`, each `(width + 2,)` — the chosen numbers, then the offset and
  the log scale.
- `fit_scaling(reduced: Reduced) -> Scaling` — over finite rows only, each column clipped at its 0.1 and 99.9
  percentiles, then the clipped values' mean and standard deviation (a standard deviation of 0 taken as 1); ValueError
  when no row is finite.
- `pack(reduced: Reduced, index: torch.Tensor, device) -> torch.Tensor` — `(B, frames + 2 + width)` on `device`:
  trace, offset, log scale, numbers (the flat input sbi hands the embedding).
- `HybridEmbedding(frames: int, n_numbers: int, scaling: Scaling, *, learned: bool = True, width: int = 32)`
  (`nn.Module`): the trace branch (Conv1d widths 16, 32, 64, 64, 64, 64, kernel 9, stride 4, padding 4, GELU; mean
  and max over time); the spectrogram branch (`torch.stft` n_fft 1,024, hop 256, a Hann window, `log1p` of the
  magnitude; Conv1d over time with the 513 bins as channels, widths 128, 64, 64, kernel 3, GELU; mean and max over time);
  the numbers and the offset and log scale clipped and standardised by `scaling` (buffers, not parameters); the join
  through `Linear(-, 128), GELU, Linear(128, width)`. `learned=False` drops both branches; ValueError when
  `learned=False` and `n_numbers == 0`.
- `Spread` (frozen dataclass): `mean`, `precision`, `distance_threshold`, `scaling`, `excursion_threshold`.
- `fit_spread(embedding, training: Reduced, validation: Reduced) -> Spread` — the representation's mean and
  covariance (inverted) over the finite training rows; each threshold the 99.9th percentile of its score over the
  finite validation rows.
- `distances(embedding, reduced, spread) -> torch.Tensor` (squared Mahalanobis, `(rows,)`); `excursions(reduced,
  scaling) -> torch.Tensor` (each input's distance beyond `[lo, hi]` in units of `hi - lo`, the largest, `(rows,)`).

**Interfaces — Produces (`core/SBI/hybrid_training.py`):**
- `Recipe` (frozen dataclass): `lr=1e-3`, `batch=2048`, `clip=5.0`, `halve_after=5`, `stop_after=20`,
  `min_delta=1e-4`, `wall_s=3300.0`, `max_epochs=1000`.
- `FLOW = dict(model="nsf", hidden_features=128, num_transforms=8, num_bins=10)`.
- `Rows` (frozen dataclass): `theta` `(rows, D)` float32 (the latent coordinates, z-scored by the caller), `reduced`.
- `Trained`: `estimator`, `embedding`, `info` (`epochs`, `best_val`, `minutes`, `stop` one of `"patience"`,
  `"wall_clock"`, `"max_epochs"`, `trainable_params`, `lr_halvings`, `dropped` (non-finite rows), `passes`).
- `train(embedding, training: Rows | Callable[[int], Rows], validation: Rows, *, recipe: Recipe = Recipe(),
  seed: int, flow: dict = FLOW, device="cuda") -> Trained` — sbi's `posterior_nn(z_score_x="none",
  z_score_theta="none", embedding_net=embedding, **flow)` built on 512 training rows; Adam; the learning rate halved
  after `halve_after` epochs without an improvement of `min_delta`; stopped after `stop_after`; the best state kept
  and restored; gradients clipped at `clip`; a callable called once a pass for that pass's rows (fresh rows); torch's
  and numpy's generators seeded from `seed`; non-finite rows dropped and counted.
- `log_densities(trained, rows: Rows, log_sd_sum: float) -> torch.Tensor`; `evaluate(trained, test: Rows, *,
  batch_ids, log_sd_sum, names, cal_stride=5, n_samples=500, seed) -> dict` — as `m2_train.evaluate` computes them:
  `logp_mean`, `logp_se_batches`, `logp_median`, `n_test`, `coverage` (0.5, 0.8, 0.9, 0.95 per parameter),
  `coverage_abs_error_mean`, `coverage90_min`, `narrowing`, and the per-row log densities.
- `step_check(trained, at_step: Rows, at_half: Rows, *, seed: int) -> dict` — the representation of both; a
  classifier (`Linear(width, 64), ReLU, Linear(64, 64), ReLU, Linear(64, 1)`) trained on one half and scored on the
  other, both ways; `accuracy`, `n`, `se` (`sqrt(0.25 / n)`), `passed` (`accuracy <= 0.5 + 3 se`); and the mean log
  density at each step.

- [ ] **Step 1: Write the failing tests** in `tests/test_hybrid.py` (synthetic rows: an AR(1) recording whose
  coefficient is the parameter, 1,000 frames, a few hundred rows; the processor unless marked):
  - `test_the_network_reads_trace_offset_scale_and_numbers` (shapes at 1,000 and 60,000 frames, width 32);
    `test_the_learned_part_can_be_switched_off`; `test_a_choice_with_nothing_to_read_is_refused`.
  - `test_the_scaling_clips_at_the_percentiles_and_is_frozen` (values against `numpy.percentile`; buffers, not
    parameters; unchanged by a training step); `test_the_scaling_ignores_non_finite_rows_and_refuses_when_none_are_left`.
  - `test_a_tiny_training_learns_the_parameter` (the held-out log density above the prior's);
    `test_a_training_repeats_itself_from_its_seed`.
  - `test_the_learning_rate_halves_and_the_training_stops_on_its_patience` and
    `test_the_best_state_is_restored` (a validation loss scripted through a patched evaluation);
    `test_the_wall_clock_cap_stops_and_says_so`; `test_fresh_rows_are_asked_for_once_a_pass`.
  - `test_the_log_density_is_shifted_by_the_log_spread` and `test_coverage_and_narrowing_as_defined` (on draws whose
    coverage is known).
  - `test_the_step_check_passes_at_chance_and_fails_on_a_shift` (identical sets pass; a set shifted by one standard
    deviation fails).
  - `test_held_out_gaussian_representations_pass_and_an_outlier_is_flagged` (squared distances' mean near the width;
    an outlier past the threshold); `test_an_input_beyond_the_training_range_is_flagged_by_its_excursion`.
  - `@pytest.mark.gpu` `test_a_tiny_training_runs_on_the_card`.
- [ ] **Step 2: Run them; see each fail.**
- [ ] **Step 3: Implement `core/SBI/hybrid.py`** to the interfaces above.
- [ ] **Step 4: Implement `core/SBI/hybrid_training.py`** to the interfaces above, `m2_train.py`'s `train_loop`,
  `build_flow` and `evaluate` (in `.superpowers/sdd/2026-11-20-observation-design/measurements/`) its model, with the
  recipe's halving and patience.
- [ ] **Step 5: Run them; see them pass**, then the broad set.
- [ ] **Step 6: Commit** — `"The hybrid network, its trainer and its checks"`.

### Task 4: The comparison on the card (writes no repository file)

**Files (workspace):** `.superpowers/sdd/2026-12-01-observation-design-phase-3/measurements/` — `sets.py` (the fixed
sets), `compare.py` (one training a process), `checks.py`, `budget.py`, `report.py`, their logs, `results.json`,
`report.txt`. M2's material is read where it is and never written, moved or deleted.

**Interfaces — Consumes:** Tasks 1 to 3; M2's `m2_data.pt` (`theta`, `batch`, `traces`, `rows`), `m2_results_logp.pt`
(`test_rows`, `test_batches`, `logp["features/full/0"]`, `["features/full/1"]`), `m2_data.make_cfg` and
`latent_prior_and_transform` (the latent box and its transform `T`); M2's prior folder
(`m2_store/priors/m2-prior__20261123T193221`) copied into a scratch store and loaded there.

- [ ] **Step 1: The rows.** In `sets.py`: M2's split exactly as `m2_train.load` makes it (the last 20 batches test,
  the 36 before them validation, the rest training; a row kept when its trace, its feature row, its theta and its
  offset and log scale are finite), M2's z-scoring constants and `log_sd_sum` from its training rows; `T(theta)` mapped
  by name into the typed model's parameters (`k, n, beta, f_max, s, lam, temp, tau, tau_c, delta_E`; `x_scale`,
  `t_scale`); the three sets simulated by the typed model (`RowSimulator`, `default_experiment`, 10 s), each under its
  own seed, every chosen set computed (generic and features), cached in the workspace; rows whose recording is not
  finite counted and dropped. M2's own kept test traces reduced the same way (for the paired gap).
- [ ] **Step 2: Smoke** — one training of each arm capped at 3 minutes; then the ten, one process each, in the
  background, logged, each capped at 55 minutes, `PRISM_VRAM_CEILING_GIB=6`, `PRISM_ARTIFACTS` a scratch store, the
  card to itself: the hybrid, the learned-only network and the features (`learned=False`, groups A to F) at seeds 0, 1
  and 2 on the fixed set; the fresh-rows hybrid at seed 0, each pass 87,914 rows drawn one by one from M2's prior (its
  time scale log-uniform in the box, kept when 10 s fits the fine-step ceiling at its stride, as `_batch_schedule`
  filters; the rest from the latent prior), its scaling fitted on the first pass.
- [ ] **Step 3: The checks** (`checks.py`): the step check on each fixed-set network on the test rows simulated at the
  clock's step and at half of it; the in-distribution check on each fixed-set hybrid, the held-out shares against 0.1 %
  and three binomial errors, and the six unlike kinds (white noise; a pure tone at the test rows' median peak
  frequency; the typed model at twice the box's longest time scale; with k, and with f_max, at twice its box's upper
  edge; with x_scale at ten times its box's upper edge).
- [ ] **Step 4: The budget and the pass's cost** (`budget.py`): the generic set and the features per recording at a
  batch of 1,024 at 1,000, 10,000 and 60,000 frames, against the hybrid's encoder's forward pass at the same; a fresh
  pass's simulation and statistics against its network pass.
- [ ] **Step 5: The report** (`report.py`): the bar (the hybrid's three-seed mean against −12.54); beside it the
  learned-only, the features through the new trainer (against −12.09 and −12.39), the fresh-rows hybrid; each
  network's paired gap on M2's kept test recordings against the features' recorded rows (seeds pooled, error over the
  20 test batches); coverage and narrowing beside M2's table; the checks; the budget. Every figure from a command run,
  named with its log. A missed bar or a failed check goes to the controller, who brings it to the owner before
  anything changes.

### Task 5: The guide (text only, beside Task 4)

**Files:** Modify `docs/guide/architecture.md` (the four modules: what each does, the trainer's call and why each row
runs its own clock), `docs/guide/science.md` (the statistic sets and their references; the comparison's design, its
numbers left as a marked gap filled from Task 4's report), `docs/guide/testing.md` (the three suites, their card tests,
the budget's figures from Task 1, then Task 4), `docs/guide/rules-and-traps.md` (a guard line, with its test, for: a set
the same however it is cut; every row on its own clock; the clipping frozen at the training rows' percentiles; a
non-finite recording dropped and counted; the inputs' excursion check behind the clipping).

- [ ] **Step 1: Write the pages** from the code as committed (read it), each claim checked against it.
- [ ] **Step 2: Run** `CUDA_VISIBLE_DEVICES=-1` `.\.venv\Scripts\python.exe -m pytest tests/test_docs.py
  tests/test_source_hygiene.py -q -p no:cacheprovider` (the card hidden while Task 4 runs).
- [ ] **Step 3: Commit** — `"The guide: the statistic sets, the trainer's call, the hybrid"`; the numbers in a later
  commit once Task 4 reports.

## After the tasks

- **Readers.** Tasks 1 to 3: one Opus builder each, read by Sonnet and Opus (the second reader told to check each
  statistic's formula against its reference in Task 1). Task 5: one Sonnet reader. Task 4: read by the final review
  alone (it writes no repository file).
- **The final review**, once Task 3 is committed and while Task 4 runs: three readers (Opus, Sonnet, Opus) of the whole
  phase, running nothing; then one fix wave and its re-read. A fix that changes a number Task 4 measured re-runs what
  it changes.
- **The gates on the final head:** the fast gate in one process, in the background, logged (its time of record), run
  while the re-read reads and again if the re-read changes code; the card smoke gate with run 5's drill as
  `docs/guide/testing.md` gives it, `$LASTEXITCODE` after each; the kernel's card tests alone (`fused.py` changed); no
  diagnostic card; the slow set only if `git diff --stat c243edf9..HEAD -- core/` reaches what its three tests run.
- **`CLAUDE.md`:** the sentence counting the gpu-marked tests by file gains the new files; its exact lines are shown
  to the owner once the counts are collected, and committed alone on the owner's yes.
- **The records:** STATE's head and gate table, the memory, the owner's report, phase 4's prompt.
