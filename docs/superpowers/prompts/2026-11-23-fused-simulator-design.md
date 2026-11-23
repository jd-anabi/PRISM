# Prompt for a Claude Code session: a generated, fused GPU simulator for typed models (design first)

Paste everything below the line into a new Claude Code chat opened on the PRISM repository once the
observation design's phases 0 and 1 have landed: the owner's order puts this work after them and before
any training of the new design (`docs/superpowers/specs/2026-11-23-observations-as-data-design.md`,
decision 1 and section 6). This is a rewrite, written on 23 November 2026 by the observation design
session against HEAD `526cbd11`, of the prompt of 16 November 2026 (written against `cdc80d2`, never
committed; the owner pasted it, and the original is kept untracked as
`.superpowers/sdd/2026-11-20-observation-design/2026-11-16-fused-simulator-design.original.md`).

These parts are the owner's own words or decisions:

- "I do eventually want to phase out the built-in models and have all models be built using the
  user-model grammar, while maintaining, or exceeding, the speed of the pre-built model simulators."
- Of this simulator: "It's only going to be user-typed models and the speed up will be substantial".
- On the order, first "the simulator is last, because it is not blocking right now", then "should the
  simulator rewrite go first?". Answered on 23 November: after the observation design's phase 1,
  before any training of the new design (its decision 1).
- On what a training reads: "wait for the simulator rewrite and then still have a kept set that can be
  extended later" (its decision 6).
- "I want the prompt to be explicit in using all the available Claude Code skills that are deemed
  appropriate (e.g. superpowers, etc.)".
- The built-in models retire when chi goes; only the 3D model is typed, and Hopf and BP go (the
  observation design's decision 15). The grammar gains named intermediate expressions, the force as a
  symbol, derived scales as expressions and a version bump (its decision 14).

Everything else is analysis. Every path, function name and line it cites was read at `526cbd11`, before
the observation design's phases landed, so treat each one as a lead to re-find, not as a fact. Numbers
marked "measured" come from the repository's guide or from the observation design session's scratch
measurements (`.superpowers/sdd/2026-11-20-observation-design/measurements/`). Numbers marked
"estimate" were never measured.

---

PRISM: a generated, fused GPU simulator for every model written in the grammar, fast enough for a fit
that simulates on every pass.

**What I want.** Every model is a typed model. Its simulation runs as one fused CUDA kernel generated from
the model's grammar and the experiment it is observed in, at least as fast as the built-in simulators
were. It writes the kept sets of traces that the new design's trainings read, and extends them later;
and the spike says, with numbers, whether a training that simulates fresh recordings on every pass
would be affordable on it.

**What this session is for.** Design, not build, through the skills listed below and the repository's
spec and plan process. Its deliverables:

1. the facts below, re-verified against the tree as the observation design's phases left it;
2. baselines measured on the card;
3. a throwaway spike that answers whether the fused kernel is worth building (go or no-go), and the one
   figure the training's design needs from it: the card time of one pass of fresh simulations at the
   training geometry, beside the network's time for the same pass;
4. a spec in `docs/superpowers/specs/` for the kernel and its integration, with the open decisions put to
   me.

Then stop for my approval. No production code lands before I approve the spec.

**Before any work.**

- Read `CLAUDE.md` and `docs/STATE.md`. If STATE says the observation design's phases that come before
  this one in its order are not done, stop and tell me.
- Check that the tree is clean, no long run is live, the card is free and no PRISM window is open. A long
  run has the card to itself, so no benchmark runs while one is live.
- How much to spend: as the latest prompt under `docs/superpowers/prompts/` and STATE record it. If they
  disagree, ask me.
- Read the clock before you write a time.

**Skills and plug-ins.** I want every relevant skill and plug-in used. Load each skill before the work it
covers, read it fresh, and tell me which one you are loading. Where a skill and a rule of mine differ, my
rule wins; my rules are `CLAUDE.md`, this prompt and the spending rule. If a skill would help and is not
installed, tell me rather than working around it.

- `superpowers:using-superpowers` at the start.
- `superpowers:brainstorming` for the design. Questions to me in plain words, with your recommendation;
  batch the ones that are independent so I can answer them together. Write the spec where the skill puts
  it. When it reaches its hand-off to `writing-plans`, stop.
- `superpowers:dispatching-parallel-agents` for reading that can be shared out (re-verifying the facts
  below). Read-only Explore agents, each given its model by name.
- `superpowers:test-driven-development` for the spike's checks meant to outlive it: the pointwise printer
  check, the no-f64 PTX check and the RNG contract. Write them red first, so the spec can carry them.
- `superpowers:systematic-debugging` whenever a baseline, the spike or a check disagrees with what you
  expected. A kernel that disagrees with the reference is a finding, not noise.
- `superpowers:requesting-code-review` on the spike's printer and kernel before their numbers are
  trusted (the reviewer told to check the printer against the grammar's semantics and the float32 rule),
  and on the spec before it comes to me; `superpowers:receiving-code-review` for what they find.
- `superpowers:verification-before-completion` before any number, go or no-go, or "done" reaches me.
  Every figure comes from a command run in the session, and you name the command.
- `dataviz`, if installed, for any chart: the timings, and the spectrum and amplitude comparisons.
- In the build sessions that follow (the spec carries this): `writing-plans`, then
  `subagent-driven-development` with the same review, verification and debugging skills.
- Not used: `using-git-worktrees` and `finishing-a-development-branch` (local `main`, I push), and
  `executing-plans`. No workflow unless I ask for one in my own words.

**Where the simulator stands (at `526cbd11`; re-find each).**

- The arithmetic runs on the card and Python only enqueues work; the cost is the loop's structure. One
  step per TorchScript call, so each step is several kernels (the noise draw, the step, the copy), each
  moving the (B, d) state through global memory. CUDA graphs (`sdeint._acquire_graph`) remove the CPU's
  launch cost, not the boundaries between kernels. A captured graph holds its compiled step, so a
  re-saved typed model cannot replay an old model's graph; the kernel's cache must keep that property.
- **The step.** The tree takes the corrected (stochastic Heun) step where a model admits it
  (`admits_corrected_step`: no variable's noise depends on that variable), the plain step otherwise, and
  the plain step in the prior's stability screens. The corrected step evaluates the drift and the noise
  twice, reads the drive at the step's start and at its end, and reuses one random increment. The kernel
  implements both, exactly as the TorchScript path computes them.
- **The clock** (`core/SBI/clock.py`, the record clock). A settling stretch at `dt_nd_min`, then the
  recorded part at a step of the frame interval over a whole number of steps, per row; the kept points
  are exactly the frames; the drive's clock starts at the first kept frame. The repeated sample at a
  segment seam that the old prompt described is already gone.
- **Measured.** At a batch of 2,048 on the card, at the training's geometry, a corrected step takes
  13.9 µs and a plain one 8.3 µs (1.66 to 1.68 times; `docs/guide/retrain.md`). A 10-second spontaneous
  recording of the 3D model costs 5.3 ms at a batch of 256 on the corrected step, about 50 ns per fine
  step per row (the observation design's M2, through the training's own generator). Recordings average
  11,038 frames and 71,457 fine steps as training draws them for the 3D model's box (its M1). The guide
  estimates about 46 card hours of simulation for today's full-size chi set. The old prompt's 6.65 µs
  graphed step and its 20 to 60 times estimate predate the corrected step and the record clock; the
  estimate was never measured and assumed one drift evaluation per step.
- **The network's side** (M1, measured). One forward and backward pass of a strided convolutional
  encoder costs about 1 µs per 1,000 frames per recording on the card (10.5 µs at 10,000 frames, batch
  1,024, float32): about 90 µs a row of 8 recordings at the mean length. The simulator, not the network,
  bounds a fit that simulates on every pass.
- **The memory planner** (`pipeline.peak_sim_elements`, `_max_sim_batch`) budgets the settling stretch as
  at most `CHUNK_LEN` steps while it is one segment of `steady_idx` steps (up to 300,000 for a typed
  model whose time scale is near 1.5 s). The observation design fixes it in its phase 1; the kernel
  inherits the corrected planner.
- **The identity** (`core/artifacts/identity.py`): `FORMAT = "training-rows/5"` at `526cbd11`; the
  observation design moves it again. The kernel path changes the noise stream, so it moves once more.
- **Gone since the old prompt:** FDT (its CPU ensembles and `fdt_support`), the reduction map and the
  live simulation were cut on 11 November; drop every reference to them, their CPU baselines and their
  files from the inventory.

**The kernel (the spec addresses each point).**

1. **Typed models only.** The built-ins are retired by the observation design; the 3D model typed in
   the grammar is the test model. Nothing here types or retires a model.
2. **A CUDA printer**, a sibling of `user_model._print_torch` over exactly the same sympy node set and
   constant folding, mapping symbols to slots and never emitting a user's name. It prints the drift, the
   noise strength, the named intermediates once each (shared by every expression that uses them), and
   the experiment's channel expressions.
3. **Float32 throughout:** every literal with an `f` suffix, float functions only, no fast-math by
   default; a test compiles each shipped model and finds no f64 arithmetic in the PTX. `Pow` mapped
   explicitly (small integer exponents as products, ±1/2 as `sqrtf` and `rsqrtf`, −1 as a reciprocal,
   else `powf`); `Abs` as `fabsf`; `sign(0) = 0`; a non-finite constant refuses generation.
4. **Noise semantics identical to the TorchScript path:** g = sqrt(2D) unclamped for additive noise
   (a negative constant D still gives NaN, which the stability screen removes), sqrt(max(2D, 0)) for
   multiplicative noise; diagonal Itô noise; the plain and corrected steps as above.
5. **Its shape.** One thread per recording; the state in registers; the whole time loop inside the
   kernel with counter-based Philox normals drawn in registers; the record clock inside the loop.
6. **What it writes:** the experiment's channels (expressions of the state, not "variable 0") at the
   frame stride from the first kept frame, plus the final state, into the kept set of traces (float16,
   committed batch by batch, extended later; the observation design's part D). Where a training reads
   traces on the card, they get there without a copy through the processor's memory where that can be had.
7. **The drives,** evaluated inline for each recording from its condition: the sum of its components
   (sin, step, triangular, exponential), each at its own entry point, divided by the force scale. One
   launch covers a row's n + Σ m_i recordings, so occupancy rises with the set. No force tensor.
8. **Measurement noise,** where the experiment declares it: added per frame to the dimensional channel,
   after the frame is taken; say where (in the kernel or right after it, on the card) and keep its draws
   separate from the dynamics' noise.
9. **The RNG contract.** Draw the kernel's seed and offset from torch's CUDA generator at each call, so
   consecutive calls differ and restoring the state reproduces a call bit for bit. If cheap, key the
   noise on (seed, global row, step), so a split batch reproduces the unsplit one. A kept set commits
   batch by batch and a stopped simulation resumes from it, so the resume contract stays.
10. **Integration.** Chosen where the compiled step is chosen now; launched on torch's current stream;
    tensors passed without a copy; generated and compiled where `build_compiled_step` runs now (at model
    load, off the window's thread); a disk cache keyed by the generated source, the GPU architecture and
    the compiler version, its root resolved in `core/config.py`. Any failure in generation, compilation
    or launch falls back to the TorchScript graph path with one warning. The TorchScript path stays as
    fallback and reference.
11. **The planner** gets a kernel-aware estimate per row (the kept channels and frames); time segments
    become unnecessary on the kernel path.

**Speed, defined.** Per typed model: wall clock per simulation call and per training batch, and peak
memory, at the training geometry the observation design sets (rows per batch, n + Σ m_i recordings a
row, the length draw), at the median and near the 99th percentile of fine steps. Against: the typed 3D
model on today's graphed TorchScript path, and the built-in 3D model's graphed path while it exists.
The figure that decides the training's design: one pass of fresh simulations at full size, in card hours,
beside the network's time for the same pass.

**The processor.** The cut removed FDT and the live simulation, the old reasons for CPU parity. Say what
still runs on the CPU (the test suite's tiny models through `config.cpu_device`; any machine without
CUDA through `config.detect_device`'s fallback), measure it, and ask me whether parity there still
matters.

**The spike.** Scratch work in the gitignored workspace, not merged.
- Measure the typed 3D model on today's TorchScript path against the built-in, both steps.
- Prototype the printer and the kernel through one NVRTC binding; measure against the graphed path at a
  batch of 2,048, at the median and near the 99th percentile of fine steps, for a spontaneous row and a
  row of several driven recordings.
- Check the law with noise on against the reference path: the power spectrum and the amplitude
  distribution of the first channel, at an ensemble large enough to resolve them.
- Report the numbers, the fresh-simulation figure and the go or no-go. The threshold is mine to set when
  I review the spec; about ten times per call at the training geometry is on the table.

**How to compile it.** Windows, Python 3.12, torch 2.9.0+cu130, the RTX 5070 Ti (sm_120). Options: NVRTC
at runtime through CuPy's `RawKernel` or cuda-python (each a new dependency); torch's private NVRTC
helper; Triton (the triton-windows fork, needs MSVC); a torch C++/CUDA extension (MSVC and a matched
nvcc). NVRTC needs no host compiler, which is why it leads. Check each claim against current
documentation. A new dependency needs my approval and a pinned line in `requirements.txt`, in that file's
style (and in the uv switch's lock file if that has landed).

**Verification for every typed model.** Automatic, since nobody hand-checks each model: (a) pointwise,
the printed drift, noise strength, intermediates and channels in an evaluation kernel against the
TorchScript closures at random states and parameters in the box, at a float32 tolerance; (b) a short
noise-off integration against the TorchScript step, both steps, at a tolerance; (c) the RNG contract;
(d) the fallback, a forced failure landing on the TorchScript path; (e) the no-f64 PTX check; (f) law
checks with noise on, in the slow set, on a few reference models. Run the card gates on the head that
switches the default.

**Settled by the observation design** (its spec, section 5G): named intermediate expressions, the force as
a symbol a drift can scale, derived scales as expressions, and the model file's version bump. The old
prompt's phases B and C (typing the built-ins and retiring them) are the observation design's phases 0
and 4: nothing of them is left here.

**Open decisions.** Put each to me with a recommendation; do not decide them yourself.
1. The go or no-go threshold.
2. The NVRTC binding, and any new dependency.
3. Whether CPU parity still matters, and for which machines.
4. The identity bump, and when (tell me first, so any kept set is finished).
5. Whether the TorchScript path stays permanently as the fallback (recommended).

**What must not change.**
- The plain and corrected steps as the TorchScript path computes them, the record clock and float32.
- The training's geometry and the network: they are the observation design's.
- The named training code (`fit_state.FIT_CODE`); check that the simulator is still not in it.
- No long run; those are mine, started from the window. No edit under `core/` while one is live.
- Nothing shippable cites this prompt, STATE or a spec (`tests/test_source_hygiene.py`).
- A model file's format changes only with my approval.

**When you stop.** Commit the spec on local `main` with a short message, update STATE, and give me the
baselines, the spike's numbers, the go or no-go, and the decisions waiting on me.
