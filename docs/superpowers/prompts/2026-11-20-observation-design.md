# Prompt for a Claude Code session: observations as data (n spontaneous recordings, m_i driven recordings per drive condition, chi and the hand features deleted, a learned representation, chosen observables, user-typed models). Design first.

A new Claude Code chat opened on the PRISM repository reads this file whole. Everything below the line is that chat's brief. The code audit is closed: on 21 November 2026 every gate of record was green on `f810224e`.

The file was written on 20 November 2026 in a claude.ai session that read `main` at `d3fa38f` (20 November 2026, 14:06 PST) while the audit was still running. This is its fourth version:
- The audit session reviewed a sketch of it on 20 November, made an inventory, and corrected one count; both are folded in below.
- On 21 November the audit session read the third version against the inventory and the code at the audit's final head. It wrote twelve corrections (`.superpowers/sdd/2026-11-20-observation-design/prompt-corrections.md`), and these are folded in below too.

These parts are the owner's own words or decisions:

- "PRISM is just going to be a software for parameter fitting."
- "PRISM will eventually be rewritten such that it works for user-typed models, and some of those models might not have forcing (or noise)."
- "you choose which variables are observables, and which are latent, to then see which parameters (or parameter combinations) are constrained by which sets of data, to then make a quantitative claim about which variables in whichever model you are working with, are needed to identify every (or some subset) [of] parameters"
- Chi is deleted outright ("I think just delete chi outright") and replaced by the option of driven recordings, with the option of several spontaneous recordings beside it.
- The labels: n counts spontaneous recordings and m counts driven ones.
- "maybe instead of m forced trajectories ... it should be m_i number of forced trajectories at frequency omega_i"
- "I don't want 41 handcrafted features, I want a neural network to learn the lower-dimensional representation." Before that: "I don't want to do it by hand since this should work for any generic model", and a first request for "an autoencoder".
- "Tier 2 can run on the evidence provided by Tier 1, or on whatever it wants because that could help validate Tier 1". Tier 1 is an identifiability report made without training. Tier 2 is the training path.
- On the order. First: "the simulator is last, because it is not blocking right now". Then, once the hand features were dropped, a question: "should the simulator rewrite go first?" That session's answer is under "Order of building". It waits on the owner's yes (open decision 1).
- Of the simulator: "It's only going to be user-typed models and the speed up will be substantial".
- The fused-simulator prompt of 16 November is rewritten by this session, from the instructions near the end of this prompt.
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed appropriate (e.g. superpowers, etc.)" (said of the simulator prompt; carried over here).

Everything else is that session's analysis. Every path, function name, count and line it cites is as of `d3fa38f`, read before the audit finished; the folded-in corrections were read at the audit's final head. Treat each one as a lead to re-find, not as a fact. Figures marked "measured" come from the repository's own guide. Figures marked "estimate" are that session's arithmetic and were never measured. Papers marked "read" were read in that session; "from a reference list" and "from memory" mean what they say.

---

PRISM: observations as data. What is recorded, and which recordings make one observation, become settings of the model. Chi mode and the hand-written features are deleted. A network learns the representation the posterior reads. PRISM then says which data identify which parameters, for any model I type.

**What I want.**

Today three things are fixed in code. The recorded quantity is the model's first variable. One observation is one of three modes: spontaneous, forced or chi. The posterior reads 41 features written by hand for an oscillating bundle. I want all three replaced.

1. The recorded quantities are chosen: which variables of the model are observed and which are latent.
2. One observation is $n$ spontaneous recordings and, for each drive condition $i$, $m_i$ driven recordings at that condition. Chi mode is deleted outright, not kept as a preset. Forced mode goes with it.
3. No hand-written features. A neural network learns the lower-dimensional representation of the recordings, so that it works for a model I type.
4. PRISM says, with numbers, which parameters or parameter combinations each set of data constrains, and so which observables and which recordings are needed to identify which parameters.
5. All of it works for user-typed models, including a model with no drive and a model with no noise.

**The words used below.**

- A drive condition is one drive: its kind, its frequency $\omega_i$ (or its onset, for a step), its amplitude, and the variable it drives. I indexed conditions by frequency. That session's refinement, mine to accept (open decision 7): index them by the whole drive, because the bundle's response is not linear in the amplitude and a step has no frequency.
- $m_i$ is the number of recordings at condition $i$, $K$ the number of conditions, $m = \sum_i m_i$ the driven recordings in all, $n$ the spontaneous ones. One training row costs $n + m$ simulations.
- Spontaneous recordings are the condition with no drive. In the data structure $n$ may be stored as that condition's count; the labels stay as they are.

**What this session is for.** Design, not build, through the skills listed below and the repository's spec and plan process. This session's deliverables:

1. the facts below and the inventory's, re-verified against the tree as the audit left it, with what the audit moved or changed;
2. the measurements under "Measurements for this session";
3. a spec in `docs/superpowers/specs/` that covers parts A to I, in phases, with the open decisions put to me;
4. the fused-simulator prompt, rewritten, as a new dated file under `docs/superpowers/prompts/`.

Then stop for my approval. No production code lands before I approve the spec.

**Before any work.**

- Read `CLAUDE.md` and `docs/STATE.md`. If STATE says the audit is still open, stop and tell me.
- Read the audit session's inventory: `.superpowers/sdd/2026-11-20-observation-design/inventory.md`. The folder is untracked, so no git command finds it; open it by this path. If it is not there, tell me before going on. It was made at the audit's head, after `d3fa38f`, by the session that knew the tree best, and it is the starting point for deliverable 1. The session that wrote this prompt never saw it. Where the inventory and this prompt disagree on a fact about the code, the inventory is the later reading: check the tree, and tell me which was right. That folder is this work's workspace.
- Check that the tree is clean, no long run is live, the card is free and no PRISM window is open.
- How much to spend: as the latest prompt under `docs/superpowers/prompts/` and STATE record it. If they disagree, ask me.
- Read the clock before you write a time.

**Skills and plug-ins.** I want every relevant skill and plug-in used. Load each skill before the work it covers, read it fresh, and tell me which one you are loading. Where a skill and a rule of mine differ, my rule wins. If a skill would help and is not installed, tell me.

- `superpowers:using-superpowers` at the start.
- `superpowers:brainstorming` for the design. Put questions to me one at a time, in plain words, with your recommendation. Write the spec where the skill puts it. When it reaches its hand-off to `writing-plans`, stop.
- `superpowers:dispatching-parallel-agents` for reading that can be shared out: re-verifying the facts, the inventory of everything that reads the mode or a feature by name, the inventory of what exists only for the built-in models. Read-only Explore agents, each given its model by name.
- `superpowers:test-driven-development` for any check from the measurements that is meant to outlive them.
- `superpowers:systematic-debugging` whenever a measurement disagrees with what you expected, before you explain the gap away.
- `superpowers:requesting-code-review` on the spike's code before its numbers are trusted, and on the spec before it comes to me. `superpowers:receiving-code-review` for what those find: verify each finding, do not just accept it.
- `superpowers:verification-before-completion` before any number or "done" reaches me. Every figure comes from a command run in this session, and you name the command.
- `dataviz`, if installed, for any chart.
- In the build sessions that follow (the spec carries this): `writing-plans`, then `subagent-driven-development` with the same review and verification skills.
- Not used: `using-git-worktrees`, `finishing-a-development-branch` (the work is on local `main`, and I push), `executing-plans`. No workflow unless I ask for one in my own words.

**Where the code stands (as of `d3fa38f`, with the audit's corrections read at its final head `f810224e`).**

- Three modes. `SimConfig.observation_mode` returns spontaneous, forced or chi, from the bounds file's Forcing section and the chi switch. `chi_mode` is read in 33 files under `core/`; `observation_mode` is referenced about 30 times.
- The conditioning row is `[41 features | 8 valid flags | log T_obs | forcing or chi block]`, built only by `core.SBI.statistics.conditioning_rows`. Its widths:
  - 50 when spontaneous;
  - 54 when forced on the Nadrowski cell, with its four drive parameters (the Hopf model's five make 55);
  - 122 under chi.
- The observable is state column 0. All twelve call sites of `pipeline.gen_obs` pick it. Ten pass `var_idx=0`: two in `orchestrator.py`, four in `SBI/pipeline.py`, and one each in `SBI/decorrelate.py`, `SBI/chi_probes.py`, `SBI/ppc.py` and `diagnostics/probes.py`. Two in `diagnostics/identifiability.py` take every variable and index the first. `gen_obs` returns every variable when `var_idx` is None. (Twelve is the audit session's count, confirmed at `d3fa38f`. Earlier versions of this prompt said six, from a search listing that had been cut short.)
- Chi already is "one spontaneous recording plus K driven recordings". Each probe is a single tone at a multiple of the row's own measured frequency, driven at a fixed non-dimensional amplitude (`CHI_F0`), reduced by a lock-in to one complex number, and passed through a permutation-invariant set encoder (`chi_encoder.ChiSetEncoder`) over 12 slots with a mask. Training draws its probe count per batch from 2 to 12 and keeps a random subset of the probes in half of each batch's rows.
- Forced mode is one driven recording at a drive drawn from the bounds file's Forcing box, in physical units, summarised by Group G (11 lock-in features) with the drive's parameters appended to the row.
- The cache holds rows, not traces: its shards are `x` (conditioning rows) and `th` (parameters). Its state also holds the chi masks (`chi_masked`, `core/SBI/training_checkpoint.py` 217, 433-434), and its header holds the rotation V and its eigenvalues. A simulation set is kept on disk, keyed by its identity (`core/artifacts/identity.py`, `FORMAT = "training-rows/5"`), and a kept fit resumes from it. The guide puts a full-size set at about 10.3 GiB.
- Every row of a training batch shares one `t_scale` and one recording length. Recordings are 1 to 60 s at 1,000 frames a second (`T_MIN_EXP_S`, `T_MAX_EXP_S`, `DT_EXP_S`).
- The features reach further than the conditioning row.
  - The Fisher rotation (`SBI/decorrelate.py`) is built before training from feature Jacobians at eight operating points, and it sets the flow's coordinates. It is fitted on the features but applied to the parameters.
  - V is kept in the simulation set's header and in every posterior's manifest. A narrowing round carries its parent's V, measures its region in that basis and refuses any other V (`SBI/truncate.py` 98-307, `orchestrator.py` about 1513-1660).
  - The degeneracy map is a feature Jacobian.
  - The posterior predictive check scores its draws in the feature space: `SBI/analysis.py`'s `posterior_predictive_check` z-scores the observed statistics against the draws' (confirmed by the audit session).
  - The eight valid flags and winsorisation exist because of a hand feature's pathology; winsorisation runs in every mode (`SBI/train.py` about 487).
  - Rank-Gaussianisation is chi's alone. `EmbeddedNet` scales its own input only when `chi_k_pad` is set (`SBI/embedded_network.py` 56, 118-131, 191-228). Forced and spontaneous runs use sbi's own `z_score_x="independent"` (`orchestrator.py` about 611), and `_capped_zscore_check` is skipped for chi only.
- The named training code (`fit_state.FIT_CODE`) includes `EmbeddedNet`, `ChiSetEncoder`, `chi.band_norm`, `chi.n_chi_features`, `summaries.winsorize_summary_block`, `orchestrator.build_embedding_net` and `orchestrator.expected_forcing_dim`. Any edit to one makes every kept training unresumable.
- Beside it, `fit_state.FIT_CONSTANTS` (`SBI/fit_state.py` about 106-107) names `RANK_GAUSS_KNOTS`, `WINSOR_PCT` and nine `CHI_*` constants. A changed value makes every kept training unresumable just as a code edit does, and these values live in `core/config.py`, which is mine to change.
- Manifests record the mode and the conditioning layout (`chi_layout`, `chi_k_pad`, `chi_elem_w`, the widths), and a loader refuses a mismatch. An observation's record holds one trace (`obs_data`, the passive one in chi and spontaneous mode) beside its conditioning row (`x_obs`), so an observation of $n + m$ recordings does not fit it today.
- A user-typed model is a list of variables, each with a drift, a noise strength D, an initial condition and optionally a drive (sin, step, triangular, exponential) that is added to that variable's drift. Its first variable is the observable. Inference refuses any user model that declares a drive (`registry.is_sbi_user_model`). Its force scale is `x_scale / t_scale` unless the bounds file declares `f_scale`. The tier-1 derived force scale is written for the 3D model alone (`SBI/derived.py` names `n` and `beta`).
- The simulator takes the corrected (stochastic Heun) step where a model admits it, on the record clock (`core/SBI/clock.py`).
  - Its cost (measured): 1.66 to 1.68 times the plain step on the card at the training's geometry (8.3 µs against 13.9 µs a step), and 1.96 to 2.03 times on the processor.
  - A typed model whose noise names its own variable keeps the plain step, and nothing on screen says so.
  - The BP model stays on the plain step: its steady variant's noise is a (B, 4, 4) matrix that neither step can use.
  - A captured card graph holds its compiled step, so a re-saved typed model cannot replay an old model's graph.
- The memory planner (`SBI/pipeline.py`'s `peak_sim_elements`, about line 602) budgets the settling stretch as at most `CHUNK_LEN` steps. Since the record clock, the settling is one segment of `steady_idx` steps: up to 300,000 for a typed model whose time scale is near 1.5 s. The audit's last review found it and carried it.
- Identifiability tools exist: `identifiability rotation`, `laplace` and `jacobian` (`core/diagnostics/identifiability.py`). The jacobian refuses every model but the 3D one (`feature_sets.assert_nadrowski`), refuses spontaneous mode, and runs at one cell's ground truth.
- The calibration can be run at a fixed number of driven recordings (`sbc --chi-k-fixed`), because a pooled rank test can be flat while each number is miscalibrated in compensating directions.
- No measurement noise is added anywhere in the simulated path: no random draw exists in `core/` outside `core/Solvers` and the priors' screens (found by search; verify).
- The window reads the engine's log lines as data. `core/gui/run/readings.py` holds 46 exact engine sentences, and a test holds each to its module.
  - About ten carry the mode or the features (`readings.py` 101-135): the rotation's four, the resumed simulation, the winsorising, and the chi batch, total and none.
  - `check_readings.py`, `run/model.py` and `run/history.py` read them too.
  - Deleting or rewording such a sentence breaks the window's reading of it.
- The gates of record are built on chi:
  - in the card smoke gate, runs 1, 2, 2b, 4 and 5 take `--chi` and run 3 `--no-chi`;
  - five of the diagnostic card's eight commands take `--chi` or `--no-chi`;
  - one of the slow set's three tests is chi's whole pipeline (`test_chi_mode_full_sbi_pipeline`, 3,948 s at the audit's exit).

  `CLAUDE.md`, `docs/guide/testing.md` and STATE carry the card block word for word.
- What is on disk at the audit's end:
  - one prior, the two chi checks of 1 October, and the August simulation set, which today's code already cannot read (format `training-rows/3`);
  - no posterior, observation, calibration, inference or kept training;
  - no run plan (`Resources/Plans` holds none).
- The cost of a test that simulates. The fast gate of record is 1 h 1 min 46 s (4,315 tests) and the slow set 1 h 39 min 49 s, every simulation on the corrected step. The tiny test model's trainings average 42,149 fine steps a batch. Capping their recordings at about 5 s might win back 8 to 12 minutes (an estimate, carried to the last stage). The design's own tests add to the gate.

**What my own measurements already say** (`docs/guide/science.md`, "What chi buys", "Identifiability limits", "Open questions"). The design must not contradict these without a new measurement.

- `k` and `x_scale` are nearly degenerate, and chi does not separate them: $|\cos| = 0.98$ in forced mode, $0.97$ under chi. Both are led by the trace's mean.
- `lam` and `t_scale` were not degenerate at the master cell: $|\cos| = 0.59$ in forced mode.
- Chi's real gains were for `t_scale`, `lam` and `f_scale`.
- `n`, `temp` and `tau_c` (the model's parameters, not the count above) reach the displacement only through noise.
- Those maps are from August, at one cell, on the old clock.
- The guide's first open question is replicate recordings: a posterior's width mixes real degeneracy with the sampling noise of one recording, and widths against the replicate count separate the two. It also proposes a step drive for `k` and two-tone intermodulation for the nonlinearity.
- An older note of mine said the products `k * x_scale` and `lam * t_scale` are structurally unidentifiable and that chi breaks them. The guide's measurement supersedes it. Do not build on the older note.

**The design, part by part.** The spec addresses each.

*A. The experiment description.* One record that says what an observation is.

- Channels: what is recorded. Today a variable; in part E an expression. Each with its scale, and a measurement-noise strength that defaults to zero.
- Recordings: $n$ spontaneous, and for each condition $i$ its drive and its count $m_i$. A recording may have its own length.
- A design distribution: how training draws $n$, $K$, the $m_i$ and each condition's drive (parts B and C).
- Where it lives. Recommended: in the model's own file, with a `schema_version` bump, so that a typed model carries its experiment; the bounds file keeps declaring which parameters are inferred (open decision 8).

*B. Deleting chi and forced mode.*

- What goes: the chi switch and the three modes, the `CHI_*` settings, the chi-specific flags and diagnostics, the chi block and its packer, Group G. Make the inventory from the 33 files.
- What was measured for chi and must not be lost ("Chi probe design" in the guide). With a learned representation these stop being rules in code and become constraints on the design distribution and things to test: entrainment from about half the cell's own frequency upward; a response that is not linear in the drive, so amplitudes at the bench must lie where training drew them; a drive's clock that starts at the first kept frame; an empty slot that is exactly zero and a failed recording that is masked, never a phantom; no per-column scaling across the members of a set.
- The design distribution is the thing most easily lost. Chi placed each probe relative to the row's own measured frequency and drove at a fixed fraction of the row's force scale. Forced mode draws its drive from an absolute box in physical units, and nothing checks a bench drive against that box. The spec says how each condition's drive is drawn (an absolute box, or relative to the row's measured frequency and force scale), whether a drawn design may repeat a condition, and what refuses a bench observation whose design lies outside what training drew.
- Old records: chi and forced posteriors, simulation sets, observations, calibrations, priors (a prior's record names its kind of observation), run plans and the remembered selections. Either they stay readable, or they stay on disk unread, as the old-clock simulation set does (open decision 3). Today that touches only the one prior and the two chi checks; nothing else that this code reads is on disk.

*C. Sets of recordings, and NPE.*

- The symmetry. The posterior depends on the multiset of (recording, condition) pairs. A permutation-invariant encoder over recordings, each tagged with its condition, has exactly that invariance. Pooling the replicates of a condition first and the conditions second is the same symmetry with more structure. The spec chooses.
- What $m_i > 1$ buys. Replicates at one drive average that condition's sampling noise, which is the guide's replicate question asked per condition. They also change what training must draw: a design with repeated conditions is outside the training distribution unless training drew repeats.
- The known cost. NPE over a set needs one simulation per set member for every training case, caps fixed at training time, and a permutation-invariant network. NLE and NRE train on single observations and multiply likelihoods at inference, at the price of MCMC or variational inference there and of errors that add up over the set; NLE also cannot train an embedding network end to end, which rules it out for a learned representation. (Geffner, Papamakarios and Mnih, ICML 2023, arXiv:2209.14249, read; Deistler, Boelts and others, "Simulation-Based Inference: A Practical Guide", arXiv:2508.12939, read.)
- What that means here. It is a cost, not an error. Chi already pays K + 1 simulations per row with K from 2 to 12, and already has a set encoder, slots and a mask. The replicates within a condition are where the cost grows.
- $n$ recordings of length T carry about what one recording of length $nT$ carries, for a stationary cell. The reasons to model a set are the bench (separate files, gaps between them) and the replicate question.
- The assumption to state in the spec and the guide: every recording of one observation shares one parameter set. A fibre attached for the driven recordings loads the bundle with its own stiffness and drag, and a cell drifts between recordings. Per-recording known changes, or nuisance parameters, are a later decision (open decision 12), but the description must leave room for them.
- Calibration is read per design, as the fixed-count calibrations are today.
- Recommended: stay with NPE and a set encoder (open decision 13). Record the factorised alternatives (NRE on single recordings with ratios multiplied; partially factorised scores, where small subsets did best in Geffner and others' tests) with why they are not taken now.

*D. The learned representation.*

- What I decided: no hand feature in what the posterior reads. A network maps the recordings to a representation of low dimension.
- What the network is given: the recordings as they are (channels by frames), and what a trace cannot tell it: its length, the frame interval, and its condition's drive. A candidate worth testing: the drive's own waveform as one more input channel beside the recording. It serves every kind of drive, and it lets a convolutional network learn what a lock-in does without one being written.
- Its shape must take recordings of 1,000 to 60,000 frames (convolutions and pooling over time do). For a spontaneous recording of a stationary cell the answer should not depend on when the recording starts; for a driven one the phase against the drive matters, which the drive as an input channel keeps.
- A generic preparation of the input is not a hand feature: for example a recording's offset and scale taken off and handed over beside it, so the amplitude is not lost. The spec says what is done.
- The training objective. Recommended: the posterior's own loss, end to end, which is a lower bound on the mutual information between parameters and representation (the practical guide above; Makinen, Sui and others, "Hybrid Summary Statistics", arXiv:2410.07548, appendix A, read). `EmbeddedNet` is trained this way today, on the hand features. The alternative I first named, an autoencoder, is trained to reconstruct the trace. That session's argument against it, which is its own reasoning and not a paper's: at fixed parameters a trace differs from run to run in its noise and its phase, so a code that reconstructs well spends itself on those, which say nothing about the parameters, and has no reason to keep a linewidth or an envelope statistic, which do. The repository's own rule says the same: the target is the law of the process, not the trajectory. Decided on M2's evidence (open decision 4).
- The representation's dimension is a setting. That session's rule of thumb, unsourced: no fewer than the inferred parameters.
- Two costs change, and both are to be measured (M1). First, raw traces are large: of the order of a terabyte per recording per row at 10,000 batches of 2,048 (estimate, taking $10^4$ float32 frames a trace), so a full-size set of traces cannot be kept as today's rows are. Training then reads fresh simulations on every pass, or a smaller kept set of traces (open decision 6). Second, the network's own pass over raw traces becomes a main cost of a fit, where today a fit reads rows of 50 to 122 numbers.
- What the features' deletion takes with it, each needing an answer in the spec:
  - the Fisher rotation, which has nothing to be built over before a network exists. Drop it; or build it over the representation after a first training and train the flow again; or something else. A narrowing round's region lives in that rotation's basis, so the rounds are redesigned with it (open decision 9);
  - rank-Gaussianisation, winsorisation and the valid flags, and what replaces their protection against a pathological trace at the network's input;
  - the posterior predictive check. A check made in the representation it is checking is blind where the representation is blind. So the check needs statistics a person can read (a spectrum, an amplitude distribution, an autocorrelation), used to check and never to infer. Whether those are allowed is mine to say (open decision 10).
- A risk to name in the spec: a learned representation can key on what the simulator gets wrong about a real recording, and NPE answers confidently off its training distribution. No measurement noise is simulated today.
- How a representation is judged. Calibration alone cannot show lost information: a posterior equal to the prior is perfectly calibrated. The held-out posterior log-probability, on the same simulated pairs and in the same parameter coordinates, is one number that compares any two representations. That session recommends running today's 41-feature posterior once, on the 3D model, as the yardstick for that number, while its code is still in the tree. No 41-feature posterior exists on disk, so the yardstick needs a training of its own, at a small size. It would be a measurement, not a part of PRISM. I said no hand features, so this is mine to allow or refuse (open decision 5).

*E. Observed variables.*

- A channel is a variable, or an expression of variables and parameters (a transduction current goes as the open probability, which is not a state). Expressions want named intermediate expressions in the grammar.
- Each channel has its own scale parameter (`x_scale` is the first variable's), and may have its own sampling.
- A latent variable is one that no channel reads.
- The network takes channels as input channels, so what two channels say together (their coherence, their relative phase) is its to learn. Training drops channels at random, so one trained network can be asked what a subset of channels gives (part F).
- Memory: the solution buffer is already as deep as the model; what grows is the copy kept, and the planner must know. It also does not yet count a long settling stretch for a typed model (see "Where the code stands").

*F. The identifiability report.*

- With no fixed features there is no report before a network exists, unless I allow generic statistics for diagnostics (open decision 10). I do not want Tier 2 gated on Tier 1 in any case.
- The main instrument, recommended: one amortised training over a family of designs. Training draws $n$, the conditions, the $m_i$ and the channels at random under masks, as chi's training draws its probe count and subsets today. Any design inside the caps is then read from that one posterior with no further training: over simulated observations, each parameter's and each direction's expected narrowing against the prior, and the expected log ratio of posterior to prior, which is the expected information gain of the Bayesian design papers (Kleinegesse and Gutmann, arXiv:1810.09912; Zaballa and Hui, arXiv:2502.08004; both read).
- Its limits, to be written into the report itself: a design drawn rarely in training is read less reliably; calibration is checked per design; the caps are fixed at training.
- A second instrument: the Jacobian map of today, with the features replaced by the trained representation's outputs, each divided by its spread over noise. It reads local sensitivity at chosen parameter points, and it reads combinations: a weak direction whose loadings in log-parameter coordinates stay the same from point to point is a product of powers of parameters (Maclaren and others, arXiv:2502.04867, read); one that turns from point to point is not.
- What a claim may say: it holds for the representation the network learned, at the points and recording lengths tested, against the designs tested. "Observable Y is needed for parameter p" means no tested design without Y reaches a stated threshold for p.

*G. User-typed models as first-class.*

- Inference accepts a typed model with drives.
- The force scale: a drive a parameter can scale, or `force` as a symbol the drift may use; and a derived rescale written as an expression, so that tier 1's relation is not code for one model.
- The 3D model typed in the grammar is this work's acceptance model, and the simulator's test model. Check it against the built-in pointwise (the drift, and $g^2$, not $g$) and in law. Re-derive its noise terms from `nadrowski_model.py`.
- A model with no noise: every run at one parameter set gives the same trace, so the posterior is set by measurement noise alone. This is the reason for the measurement-noise strength in part A. Check also whether the grammar accepts D = 0.
- A model that does not oscillate: nothing in the new design may take a cell's own frequency for granted. Chi's frame was that frequency.
- The inventory of what exists only for the built-ins (initial conditions, the priors per model, labels, guards such as `assert_nadrowski`, the per-model resource folders).
- Until the built-ins are retired they are served through the same description (recommended, open decision 15).

*H. Records, identity and the named training code.* The description goes into the manifests where the mode and the chi layout are today, and loaders refuse a mismatch. The simulation identity's format moves, and a set that is not kept needs a decision on what identifies a training. `FIT_CODE` and `FIT_CONSTANTS` change, so say beforehand and let me finish any kept training first.
- About 48 of the 98 refusal fields rest on the mode or the features: 13 for the mode, 21 for the three probe checks, and 14 for the rotation, the region and the diagnostics. The refusals' fields lose all of those and gain the description's.
- The card gates are rewritten with the phase that deletes chi. The `CLAUDE.md` edit that follows is mine to approve.
- The guide's pages that become false are listed in the spec.

*I. The window and the command line.* Step 1's "Kind of observation" and step 5's recordings form are built on three modes. The chi form is already a table of driven recordings, each a file and a frequency, which is most of the new form once a row may repeat a condition. The model builder gains the observed variables and the recordings. The run's page and the Checks page read about ten engine sentences that name the mode or the features (`core/gui/run/readings.py`): each such sentence that goes or changes takes its reading with it. Say what of the redesign's last stage this overlaps, so nothing is built twice. That stage is Records, Your own models, Help, and the engine's sentences, about a third of which name chi, a drive, the mode or the features.

**Order of building (that session's recommendation; open decision 1).**

0. The 3D model typed in the grammar, with its checks; typed models with drives through the simulation path.
1. The experiment description in today's simulation path: the channels, the conditions with their counts, measurement noise. No training changes. This path is the reference the kernel is checked against.
2. The simulator: its spike and its go or no-go, then the kernel, with the description as its inputs and outputs.
3. The learned representation on one spontaneous recording, judged as part D says.
4. Sets: $n$ spontaneous recordings and $m_i$ per condition. Chi, forced mode and the hand features are deleted here, once the new path is calibrated.
5. Observed variables beyond the first, and the identifiability report.

The window goes with phases 4 and 5.

Why the simulator moves ahead of every training. Once the network reads raw traces, a full-size set of them cannot be kept, so a fit either simulates on every pass or reads a smaller kept set; either way the simulator's speed bounds it. And a learned representation needs many trainings to develop, where the hand features needed one. At today's speed the guide's retrain page gives about 46 card hours of simulation for 10,000 batches of 2,048 (its own estimate, not yet measured on this code).

Why not first of all. The kernel's inputs and outputs are the description's, so the description is designed before the kernel's spec is approved; and the kernel needs a reference path to be checked against.

What stays unknown until measured. The simulator's speed-up was never measured. The network's own cost over raw traces is a second unknown, and a faster simulator does nothing for it. If the simulator's spike says no-go, say in the spec what is then affordable.

Phase 3 before phase 4 keeps one change at a time: a representation learned on one recording is compared with what exists before sets are added.

**Measurements for this session.** Scratch work, in the gitignored workspace, not merged. Tell me what each costs on the card before it runs.

- M1. The arithmetic of traces: the frames per recording as training draws them; bytes per row for raw traces, for $n + m$ from 1 to 13; what set size the disk holds; simulations per row against today's chi. And the network's speed: one forward and backward pass per row, for two or three candidate encoders, on made-up traces of 1,000 to 60,000 frames. This half needs no simulation.
- M2. A representation spike on the 3D model, one spontaneous recording, on one small set of simulations with its traces kept: (a) an encoder trained by the posterior's loss; (b) an encoder trained by reconstruction; and, only if I allow it, (c) today's 41 features as the yardstick. Compared on held-out posterior log-probability, on calibration and on each parameter's narrowing. Propose the smallest size at which they can be told apart, and say so plainly if no affordable size can.

**Open decisions.** Put each to me with a recommendation; do not decide them yourself.

1. The order above, with the simulator ahead of every training.
2. Whether the tier-1 chi retrain of record still runs. It would be the only trained posterior until phase 4, and a baseline; it is also of the order of a week of card (about 46 hours of simulation by the guide's estimate, and a fit of about 62 minutes an epoch, measured in October) on a layout about to be deleted.
3. Old records: kept readable, or left on disk unread (today one prior and two chi checks).
4. The representation's training objective: the posterior's loss, or reconstruction. On M2's evidence.
5. Whether the 41 features are run once as a yardstick before they are deleted.
6. What a fit reads: fresh simulations on every pass, or a smaller kept set of traces.
7. Conditions indexed by frequency alone or by the whole drive; the caps on $n$, $K$ and the $m_i$; how training draws a design.
8. Where the description lives.
9. The Fisher rotation and the narrowing rounds, with no fixed features.
10. Whether generic, readable statistics are allowed for the posterior predictive check and for diagnostics.
11. Measurement noise: in the description now with a default of zero (recommended), or later.
12. Per-recording changes to the model (a fibre's load), and nuisance parameters.
13. NPE with a set encoder (recommended), or a factorised method.
14. The grammar: named intermediate expressions, `force` as a symbol, derived rescales as expressions, and the `schema_version` bump.
15. How the built-ins are served until they are retired.

**What must not change in this session.**

- No file under `core/` or `tests/` is edited. No model file format changes.
- No long run; those are mine, started from the window. Nothing under `Artifacts/` is written, renamed or deleted; the measurements use a scratch store.
- The named training code is not touched.
- Nothing shippable cites this prompt, STATE or the spec (`tests/test_source_hygiene.py`).

**The fused-simulator prompt: how to rewrite it.** The prompt of 16 November (`2026-11-16-fused-simulator-design.md`; ask me for it if it is not under `docs/superpowers/prompts/`) was written against `cdc80d2`. At the end of this session, once the description's interface is in the spec, write it again as a new dated file, in the same form, with these changes. Re-verify each against the tree first.

1. Order and scope. If I say yes to open decision 1, it runs after phases 0 and 1 of this work and before any training of the new design. It targets typed models only. Its phases B and C (typing the built-ins and retiring them) are whatever this work has left undone; say what that is.
2. Its purpose widens. It was written to shorten the making of a kept set of rows. It now has to make a fit that simulates on every pass affordable, or say that it cannot. Ask the spike for that figure: the card time of one pass of fresh simulations at the training geometry, beside the network's time for the same pass from M1.
3. The step. It says Euler-Maruyama must not change. The tree takes the corrected (stochastic Heun) step where a model admits it, the plain step otherwise, and the plain step in the prior's stability screens. The kernel implements both. The corrected step evaluates the drift and the noise twice, reads the drive at the step's start and its end, and reuses one random increment.
4. The clock. It says the dt grid must not change. The tree runs the record clock: a settling stretch at `dt_nd_min`, then the recorded part at a step of the frame interval over a whole number of steps, per row, with the kept points exactly the frames and the drive's clock starting at the first kept frame.
5. What the kernel writes: the description's channels, which may be expressions of the state, at the frame stride. Not "variable 0". The traces go to the network, on the card, without a copy through the processor's memory where that can be had.
6. The drives: evaluated inline for each recording from its condition. One launch covers a row's $n + m$ recordings. This replaces its optional point about a chi batch.
7. Measurement noise, if the description has it: where it is added.
8. Facts to drop or correct: the repeated sample at a segment seam (already fixed); the identity's format (`training-rows/5` at `d3fa38f`, and this work moves it again); every reference to FDT, the reduction and the live simulation, among them its CPU baselines, `fdt_support` and its phase C file list.
9. Its speed figures all predate the corrected step. The guide gives 13.9 µs for a corrected step against 8.3 µs for a plain one at a batch of 2,048 (measured, 1.66 to 1.68 times). Its graph cache must keep the property that a captured graph holds its compiled step. Its estimate of 20 to 60 times was never measured and assumed one drift evaluation per step. The spike and the go or no-go stay its first deliverable.
10. CPU parity: say what still runs on the CPU now, and ask me whether parity there still matters.
11. Its open decisions on named intermediate expressions and on the drive as a symbol are settled by this work; point to where.

**Papers.** Verify a claim against the paper before the spec leans on it.

- Read in that session: Deistler, Boelts and others, "Simulation-Based Inference: A Practical Guide", arXiv:2508.12939. Geffner, Papamakarios and Mnih, "Compositional Score Modeling for Simulation-Based Inference", ICML 2023, arXiv:2209.14249. Makinen, Sui, Wandelt, Porqueres and Heavens, "Hybrid Summary Statistics", arXiv:2410.07548. Maclaren, Nicholson, Trent, Rottenberry and Simpson, "Invariant Image Reparameterisation", arXiv:2502.04867. Borgqvist, Browning, Ohlsson and Baker, "Framing structural identifiability in terms of parameter symmetries", arXiv:2410.03757. Browning, Warne, Burrage, Baker and Simpson, "Identifiability analysis for stochastic differential equation models in systems biology", bioRxiv 2020.08.10.245233. Kleinegesse and Gutmann, arXiv:1810.09912. Zaballa and Hui, arXiv:2502.08004.
- From a reference list, not read: Chen and others, "Neural Approximate Sufficient Statistics for Implicit Models", arXiv:2010.10079. Radev and others on amortised inference over sets of variable size. Zaheer and others, "Deep Sets". Deistler, Goncalves and Macke (2022) on truncated sequential NPE, which `SBI/truncate.py` follows.
- From memory, not read: Albert and others (2022), on autoencoders for summary statistics in which the decoder is given the noise so that the code need not carry it. If reconstruction stays a candidate after M2, find and read it first.

**When you stop.**

- Commit the spec and the rewritten simulator prompt on local `main`, each with a short message.
- Update STATE.
- Give me the measurements, the open decisions waiting on me, and what you decided without me.
