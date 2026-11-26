# The observation design's phase 1: the experiment file in today's simulation path — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** First, every model's inputs move into one folder per model, `Resources/Models/<model>/` (the owner's choice). Then an experiment file describes what is recorded and how: channels (expressions of a typed model's state, each with its scale, offset and measurement noise), drive conditions built from components, the recordings of one observation, and the family of designs a training will draw from. A new path simulates an observation's recordings for a typed model through today's simulator: each recording at its own length, its channels at the frame clock, its drive from its condition, with measurement noise. The memory planner counts a long settling stretch whole. No training changes. This path is the reference the new simulator (phase 2) is checked against.

**Architecture:** `core/config.py` gives each kind of input a folder function of the model, `model_folder` and its kinds' folders, in place of today's kind-wide constants. `config.resolve_recorded` maps a path that a record wrote under the old layout to its file's new place. `core/experiments.py` (standard library only, like `core/plans.py`) reads, checks and writes the experiment file, JSON, strict, collecting every problem into one refusal. `core/drives.py` gains the experiment's meaning of a step and an exponential (zero before their onset) and turns an experiment's condition into its components. The compiler, `core/Models/user_model.py`, gains an evaluator for a channel's expression over a whole trajectory, its intermediates included. A new `core/SBI/recordings.py` runs one recording slot after another through `pipeline.gen_obs`, keeping every variable, and returns each recording's channels and drive at the frames. `pipeline.py`'s planner counts the settling as the one segment it is.

**Tech Stack:** Python 3.12.12 (`.venv`), torch 2.9.0+cu130, sympy 1.14.0, pint 0.25, pytest 9.1.1. JSON through the standard library.

**Spec:** `docs/superpowers/specs/2026-11-23-observations-as-data-design.md` (approved 23 November): section 6, item 1; part A; part E; part B's kept constraints that touch a recording; section 7; the calls of section 9 that touch phase 1. The owner's three wishes of 24 November (STATE, "For phase 1"): JSON files, one folder per model, and the experiment typed into the software.

Written 25 November 2026 from 17:02 by the clock, at `f84224e9` (phase 0's final code), in the chat that ran phase 0, at the owner's ask. The execution workspace is `.superpowers/sdd/2026-11-25-observation-design-phase-1/` (gitignored).

**Approved by the owner on 25 November 2026** ("Approve it"), with `CLAUDE.md`'s two passages as proposed ("Yes, as proposed").

**This phase adds an input file format** (the experiment, version 1). It does not edit the named training code: no function in `fit_state.FIT_CODE` and no constant in `FIT_CONSTANTS` changes. No training reads an experiment yet.

## The questions for the owner (put together, each with a recommendation, before the build)

**Answered 25 November 2026:**
1. JSON, as recommended.
2. One folder per model **now, in phase 1**: the alternative to the recommendation, carried by Task 0.
3. The form with the window, in phase 4, as recommended.
4. The planner fixed now, as recommended. The owner: "SHM and SHM2 are not models I will use, those were just for testing."

The questions as they were put:

1. **The experiment file's format.** Recommended: JSON, as you wished. PRISM writes it from what is typed, reads it strictly, and refuses a misspelt key. The contract below shows the shipped one. The alternative is the design's `name = value` text, the run plan's style. *(Task 1.)*
2. **One folder per model.** Recommended: experiments live at `Resources/Experiments/<model>/<name>.json` now, beside the other kinds, and the move to one folder per model is made once, in phase 4. Phase 4 deletes the built-ins' folders, and the bounds, cell and units files become JSON then, so each file moves once. The alternative is one folder per model now, which moves every input file now and changes the readers, the builder's save, the tests' installs, the guards and the guide with it. *(Task 1 grows by about a task.)*
3. **Where the experiment's form comes.** Recommended: phase 1 builds what a form needs: the writer, a default experiment for any model, and every problem named by its field. The form itself comes with the window's work in phase 4, beside step 1's experiment picker. The alternative is the model builder, in the last stage. *(No task changes now.)*
4. **The memory planner's fix**, which the design puts in this phase. When PRISM plans how many recordings fit in the card's memory, it counts the settling stretch as at most 100,000 steps, even when it is longer. Of the shipped models, only SHM and SHM2, whose time scales are in seconds, have a longer one (200,000 steps). Recommended: fix it now. On the card, their batches may then be split where today they are not. That changes their simulated noise draw for draw, not in law. Nothing changes on the CPU, or for any 3D-model or built-in box, whose settling is at most 4,000 steps. The alternative is to leave it for phase 4. *(Task 4.)*

## Calls made without the owner

1. **The name and the model.** An experiment's name is its file's stem. The file holds `model`, which must match its folder.
2. **Units in the file.**
   - Amplitudes and offsets are in the entry point's unit: N for a force entry point; m/s on the default scale, as phase 0's drives take.
   - Frequencies are in Hz; onsets, time constants, lengths and the frame interval in s; phases in radians.
   - A channel's offset and noise are in the channel's own unit, its scale's (dimensionless without a scale).
3. **The meaning of each kind.**
   - A tone (`sin`, `triangular`) runs from the start of the settling stretch, its phase counted at the first kept frame, exactly as today's forced drive.
   - A `step` is `amp` from its onset and zero before.
   - An `exponential` is `amp * exp(sign * (t - onset) / tau)` from its onset and zero before.
   - Neither of the last two has an offset, which would be a second step at the onset.
4. **Recordings are records** with named fields (`condition`, `length`), so that a field can be added later without breaking the format, as the design requires.
5. **A recording's length** is a whole number of frame intervals (to within 1e-9 relative) and at least 2 frames. A step's or an exponential's onset lies inside every recording of its condition.
6. **A growing exponential is refused** when (the longest length − the earliest onset) / the shortest time constant exceeds 50, both in the experiment's own conditions and in its family's boxes. That bounds the drive's growth at e^50, about 5·10^21.
7. **The experiment's own recordings lie inside its family:** their counts within the family's ranges, and their kinds, entry points and settings inside its boxes. The stated design is one of the designs a training draws.
8. **Drawing designs from the family is phase 4's,** and so is checking a real observation's recordings against the experiment. Both come with training and inference. Phase 1 reads, checks and writes the family; nothing draws from it.
9. **The default experiment for any model.**
   - One channel: the first variable, at `x_scale`.
   - One spontaneous recording of 10 s.
   - A family of 1 to 8 spontaneous recordings of 1 to 60 s (today's `T_MIN_EXP_S` and `T_MAX_EXP_S`, log), and no condition.
10. **What the path keeps.** It keeps every variable and evaluates the channels on the frames. The planner counts that kept copy as one row per variable.
11. **The order of random draws.** Recording by recording in the design's order; in each, its start (numpy's generator, as phase 0's random starts), then the simulation (torch's global generator, as today), then the measurement noise, channel by channel. The noise has its own `torch.Generator`, seeded by the caller, so a noise of 0 draws nothing and a noise elsewhere leaves the simulation's draws as they are.
12. **One call, B observations.** One call simulates B observations of one design (B parameter rows), one recording slot at a time. A single row runs on today's one-step clock (`clock.frame_clock`), so it reproduces today's simulated observation; more rows run on the per-row clock (`clock.rows_clock`), as the predictive check does.
13. **One new refusal key, `experiment`,** for the file's problems and a condition or channel the model cannot take. It has no control and no flag until phase 4. A plan cannot set it.
14. **The writer.** PRISM writes the file through `experiment_text`: canonical JSON, two-space indent, the keys in the contract's order, one trailing newline. The shipped file is its writer's output, byte for byte.
15. **Who calls the path.** The new path is reached from the tests and from the card check only. The window and the command line take an experiment in phase 4.

## What the code says today (read at `f84224e9`)

- **No experiment exists.** `Resources/` holds `Bounds`, `Cells`, `Models` and `Units`. `config.py:179-185` defines one path constant per kind, and callers append `model.lower()`. `test_no_literal_resource_paths_outside_config` (`tests/test_artifact_store.py:2342`) pins that no code outside `config.py` builds a literal one. `tests/test_plans.py:713-717` asserts exactly one line of `config.py` mentions `PLANS_PATH`.
- **The run plan's reader** (`core/plans.py`) is the model to follow.
  - It is standard library and `core.refusals` only; a test, `tests/test_plans.py:~705`, pins that importing it pulls in no torch, PySide6 or `core.config`.
  - It collects every problem as a `PlanProblem(line, heading, key, message)` and raises one `PlanRefusal(Refusal)`, field `plan`.
  - Its writer, `plan_text`, is pure text and reads its own text back.
- **The model file's reader** (`core/Helpers/model_store.py`) raises a plain `ValueError` in the style "'name': the rule (got X)". It has the helpers `_listed`, `_is_text`, `_finite_number` and `_finite`.
- **The refusal keys.**
  - `core/refusals.py:78-194`: `FIELDS`, 97 keys. `tests/test_refusals.py:112-113` counts them as `BASE_KEYS` plus `TOOL_ONLY_KEYS`.
  - Every key has an entry in `core/gui/fields.py` `CONTROL` (a place, a sentence, or None) and in `core/tool/fields.py` `FLAG` (a flag, or None). `tests/test_refusals.py:1160` and `tests/test_nav_and_gating.py:1196` close both against `FIELDS`.
  - `core/plans.py`'s `_REASONS` and `ALLOWED` classify every key.
- **The session guard on inputs.** `tests/conftest.py:141`: `_INPUT_FOLDERS = ("Bounds", "Cells", "Units", "Models")`. A folder that is absent is allowed.
- **Today's simulated observation.** `orchestrator.generate_observations` (`orchestrator.py:130`) does the following:
  - It builds the clock: `obs_clock = clock.frame_clock(cfg.dt_exp, t_scale, N_obs, cfg.dt_nd_min, cfg.steady_idx, CHUNK_LEN)` (177), with `N_obs = int(T_nd_obs / dt_nd_gt)` (176).
  - It simulates: `pipeline.gen_obs(model=…, params=cfg.params_tensor, t=…, inits=cfg.inits_tensor, force=…, var_idx=0, clock=obs_clock)` (225).
  - It keeps the frames, `obs_clock.frames(x)` (228), and rescales them by `helpers.rescale(x, x_scale, x_offset)` (236).
  - `gen_obs(…, var_idx=None)` (`pipeline.py:759`) keeps every variable. No caller passes it.
- **Time.**
  - The frame interval is `cfg.dt_exp`, `DT_EXP_S` (1 ms) in cell units (`cli.py:198`).
  - The fine step is `dt_nd_min = dt_exp / t_scale_hi` (`sim_config.py:145`), and the settling `steady_idx = int(TRANSIENT_ND_UNITS / dt_nd_min)` (175), under `N_ND_MAX`.
  - `clock.drive_times` counts a drive's time from the first kept frame, negative through the settling (`clock.py:114-129`).
  - Training draws one length and one time scale per batch (`pipeline._batch_schedule`, 1339).
- **The recorded quantity** is the first variable (`var_idx=0` at every call). **No measurement noise exists anywhere.**
- **Drives.**
  - `drives.entry_drive(compiled, components, nd, nd_idx, rescale, rescale_idx, constants, t_dim, *, tokens=None)` (`drives.py:238`) returns the non-dimensional drive, `(B, n_drive_channels, T)`. `component_in_cell_units` (287) and `constants_in_cell_units` (311) convert from SI.
  - `drives.carrier` (219) delegates to `forcing.build_nondim_force_tensor`, whose step is `offset + amp*(t >= t0)` and whose exponential is `amp*exp(sign*t/tau) + offset` (`forcing.py:130-133`).
  - Nothing in `core/` calls `drives`.
- **The planner.** `pipeline.peak_sim_elements` (588-604) counts the largest solver segment as `min(n_fine, CHUNK_LEN)` rows (602), the same at 909 and 1880. The settling is one segment of `steady_idx + 1` rows (`clock.py:84-85`, `sdeint.py:243`).
  - Every shipped 3D-model, built-in and Hopf box has `t_scale` in (1, 40) ms, so a settling of 4,000 steps.
  - SHM's and SHM2's boxes have `t_scale` in (0.5, 2.0) s, so 200,000 steps.
- **No function evaluates an expression over a trajectory.** `user_model._compile_tree` (119) builds elementwise closures over `(*states, *params, *entry_drives, *intermediates)`. Intermediates are computed only inside a step.

## The last stage's small tasks

None of the unheld ones touches what phase 1 touches. Phase 1 changes no screen.

## Global Constraints

- **Nothing a user can run today computes anything different.** This holds for the built-ins, chi and forced mode, every model file, and every run through the window or the command line. The one exception is the planner's fix, which changes a plan only where the settling exceeds 100,000 steps (question 4). A test pins every other shipped box's plan unchanged.
- No training changes, and no record is written by the new path.
- **Knobs and refusals.**
  - Every knob is an argument, never a config write, and no public stage mutates its configuration.
  - Every pre-spend refusal is a `core.refusals.Refusal` with a field key: the new `experiment`, or the existing `bounds` and `units`.
  - The file's problems, collected, are one `ExperimentRefusal(Refusal)` keyed to `experiment`, each problem naming the part of the file it is in.
- **Nothing shippable cites the working record.**
  - No file under `core/`, `tests/` or `docs/guide/`, nor any of the prose files, names the design, this plan, STATE, "phase 1" or any phase number, the design's parts and decisions, or this plan's rule letters.
  - Test names spell out `version_1`, never `v1`. `tests/test_source_hygiene.py` enforces it.
- **Paths go through `core.config`'s folder functions** (`model_folder` and the kinds' folders, Task 0), never a literal `Resources/` path.
- **Inputs and the card.**
  - Nothing under `Artifacts/` is written; a check uses no store, or a scratch one.
  - New `Resources/` files are committed before any check runs on them.
  - One pytest process at a time, no source edit while a suite runs, and long suites in the background, logged to a file. No `uv sync`, `uv lock`, `uv add` or `uv run` while a suite or the window runs.
  - Each run on the card takes an hour or less, from the command line, with the card to itself. Anything that imports torch runs as a script with a timeout, with `KMP_DUPLICATE_LIB_OK=TRUE`.
- **Builders and commits.**
  - A builder runs, per commit, the suites it edits and their direct importers, and the broad set once, before its task's last code commit.
  - Commits go on local `main`, one per logical step, with short messages and the Co-Authored-By line, never amended. The owner pushes.
  - Files are written with the Write and Edit tools (UTF-8, no byte-order mark). The clock is read before a time is written.

## Review Focus

1. A recording whose length is not a whole number of frames, or under two frames, or a frame interval that is zero, negative or not finite, must be refused when the file is read, naming the recording or the key. It must never be truncated silently into a shorter recording. *Task 1.*
2. A condition on an entry point the model does not declare, or any condition for a model with no entry point, must be refused before any tensor is built, naming the condition, the entry point and the model. It must never drive the per-variable channels that chi fills. *Task 4.*
3. A channel whose scale or offset names a parameter the bounds file does not declare must be a `Refusal` keyed to `bounds`, naming the channel and the parameter, before anything is simulated. *Task 4.*
4. Measurement noise of 0, the default, must leave every channel equal, bit for bit, to the noiseless path, and must draw no random number. A negative or non-finite noise must be refused when the file is read. *Tasks 1 and 4.*
5. A step's or an exponential's onset outside a recording (negative, or at or past its length), and a growing exponential beyond call 6's bound, must be refused when the file is read, naming the condition. *Tasks 1 and 2.*

## The experiment file (the contract every task uses)

`Resources/Models/hairbundlegatingspring3d/experiments/acceptance.json`, the typed 3D model's acceptance experiment (the design's shipped experiment: today's forced box, 2.26 to 226 Hz and 0.1 to 6 pN, both log; its condition the entrained cell's drive):

```json
{
  "schema_version": 1,
  "model": "HAIRBUNDLEGATINGSPRING3D",
  "about": "The typed 3D model's acceptance experiment: two spontaneous recordings and two driven at the entrained cell's tone.",
  "frame_interval": 0.001,
  "channels": [
    {"name": "x", "expr": "x", "scale": "x_scale", "offset": 0.0, "noise": 0.0}
  ],
  "conditions": [
    {"name": "tone", "components": [
      {"kind": "sin", "entry_point": "F", "amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}
    ]}
  ],
  "recordings": [
    {"condition": null, "length": 10.0},
    {"condition": null, "length": 10.0},
    {"condition": "tone", "length": 10.0},
    {"condition": "tone", "length": 10.0}
  ],
  "family": {
    "spontaneous": [0, 8],
    "conditions": [0, 12],
    "repeats": [1, 6],
    "components": [1, 2],
    "recordings": [1, 32],
    "kinds": {"sin": 1.0},
    "entry_points": ["F"],
    "boxes": {
      "sin": {
        "amp":    {"lo": 1e-13, "hi": 6e-12, "scale": "log"},
        "freq":   {"lo": 2.26, "hi": 226.0, "scale": "log"},
        "phase":  {"lo": 0.0, "hi": 6.283185307179586, "scale": "linear"},
        "offset": {"value": 0.0}
      }
    },
    "length": {"lo": 1.0, "hi": 60.0, "scale": "log"},
    "keep": {"x": 1.0}
  }
}
```

**The reader's rules** (each problem named by its place, e.g. `channels[0].noise`; all collected into one `ExperimentRefusal`):
- **X1, the top level.** Exactly `schema_version` (1), `model`, `frame_interval`, `channels`, `conditions`, `recordings` and `family`, with `about` (text) optional. An unknown key is refused, named. The file is UTF-8 JSON; a byte-order mark is read past, as the plan's reader does.
- **X2, the frame interval.** `frame_interval` is a finite number above 0 (s). `model` matches the folder above the file's `experiments/`, case aside.
- **X3, channels.**
  - At least one. Each is `{name, expr}`, with `scale` (text), `offset` (a finite number, or text naming a parameter) and `noise` (a finite number ≥ 0) optional; nothing else.
  - Names are identifiers, unique among the channels.
- **X4, conditions.**
  - Each is `{name, components}`, with at least one component. Names are identifiers, unique.
  - A component is `{kind, entry_point}` plus exactly its kind's settings:
    - `sin` and `triangular`: `amp`, `freq` (> 0), `phase`, `offset`;
    - `step`: `amp`, `onset` (≥ 0);
    - `exponential`: `amp`, `onset` (≥ 0), `tau` (> 0), `sign` (1 or −1).
  - Every setting is finite. A condition no recording names is refused.
- **X5, recordings.**
  - At least one. Each is `{condition, length}`: `condition` is `null` or a condition's name.
  - `length` is a finite number above 0, a whole number of frame intervals (call 5), at least 2 frames.
  - A step's or an exponential's onset is below the length of every recording of its condition.
- **X6, the family.**
  - `spontaneous`, `conditions`, `repeats`, `components` and `recordings` are each `[lo, hi]`, whole numbers with 0 ≤ lo ≤ hi; `repeats`, `components` and `recordings` start at 1 at least.
  - `kinds` maps a kind to a finite weight above 0.
  - `entry_points` lists names, at least one when `conditions` can be above 0.
  - `boxes` gives each drawn kind a box for each of its settings: `{lo, hi, scale}` with lo < hi, `scale` `linear` or `log` (log needs lo > 0), or `{value}`. `sign`'s box is `{value}`, 1 or −1, or `{"choice": [1, -1]}`.
  - `length` is a box in s, lo > 0.
  - `keep` maps every channel to a probability in (0, 1], and at least one is 1.
- **X7, the stated design inside the family.** The recordings' counts lie within the family's ranges. Every component's kind is among `kinds`, its entry point among `entry_points`, its settings inside their boxes, and every length inside `length`.
- **X8, a growing exponential.** It is refused beyond call 6's bound, in the conditions and in the boxes.

**Against the model** (when the path is asked to simulate; each a `Refusal`):
- **M1, conditions.** Every component's entry point is one of the model's (field `experiment`, naming the condition, the entry point and the model). A model with no entry point takes no condition.
- **M2, channel expressions.** Each names only the model's variables, intermediates and parameters, never an entry point, a constant, `x_scale` or `t_scale` (field `experiment`, naming the channel and the name).
- **M3, scales and offsets.** A channel's `scale`, and an `offset` given as text, is a parameter the bounds file declares among its rescale columns (field `bounds`, naming the channel and the parameter).
- **M4, units.** The units file can express every setting (phase 0's refusal, field `units`).

**The path:**
- **P1, one recording slot.** A slot is one simulation of B rows on its own clock: `frame_clock` for one row, `rows_clock` otherwise.
  - Its fine step and settling are computed from the experiment's frame interval exactly as `SimConfig.dt_nd_min` and `SimConfig.steady_idx` are. A settling of `N_ND_MAX` steps or more is refused (field `experiment`, naming the frame interval and the box's longest time scale).
  - Its drive is its condition's (`forcing.zero_force` for a spontaneous one, as today).
  - Every variable is kept (`var_idx=None`) and the frames are taken. Then each channel is evaluated, multiplied by its scale and shifted by its offset, then its noise is added.
- **P2, starts.** Given `(B, n_vars)`, every recording starts there. Otherwise each recording draws its own with `user_prior.drawn_inits(spec, B, rng)`.
- **P3, the order of draws** is call 11's.
- **P4, what each recording returns:** its condition's name (or None), its length, its frame interval, its channels `(B, n_channels, n_frames)` in their units, and its drive at the frames `(B, n_entry_points, n_frames)` in each entry point's unit.

The rule letters are this plan's. No code or test cites them.

## One folder per model (the owner's answer 2; Task 0)

**The layout.** `Resources/Models/<model>/`, the folder named for the model in lower case, holds every input of that model:
- `<NAME>.json`, its model file (a model of one's own only; the built-ins have none);
- `units.txt`;
- the folders `bounds/`, `cells/`, `plans/` and `experiments/`.

`Resources/Bounds/`, `Cells/` and `Units/` go, and `Models/` is no longer flat. The files' bytes do not change: each is moved with `git mv`.

**Calls for the move:**
16. **The paths are functions, not constants.** `core/config.py` keeps `RESOURCES_ROOT` and `MODELS_PATH` (the root of the model folders) and gains `model_folder`, `bounds_folder`, `cells_folder`, `units_file`, `plans_folder`, `experiments_folder` (each of a model's name) and `model_file` (of a name). Each reads `MODELS_PATH` when called, so a test rebinds one constant. `CELL_PATH`, `BOUNDS_PATH`, `UNITS_PATH` and `PLANS_PATH` go, and every caller moves to the functions.
17. **A path a record wrote before the move still resolves.** `config.resolve_recorded(path: str) -> Path` maps the old layout to the new: `Bounds/<m>/<f>` to `Models/<m>/bounds/<f>`, `Cells/…` to `…/cells/…`, `Units/<m>/units.txt` to `Models/<m>/units.txt`, `Plans/<m>/<f>` to `…/plans/<f>`, and `Models/<NAME>.json` to `Models/<name>/<NAME>.json`. A path of the new layout, or any other, joins `RESOURCES_ROOT` as today. The store's observation install (`store.py:220`), Resume (`resume.py:95`) and `prior_tab.recorded_file` (144-151) go through it, so old records' hashes still match their moved files.
18. **A bounds file's model is the folder above its `bounds/`.** `tool.config_args.model_from_path` reads `Models/<model>/bounds/<f>` as `<MODEL>`. A file in a folder not named `bounds` keeps today's rule (its folder's name), so a bounds file kept elsewhere still works. A cell's model is likewise the folder above its `cells/`. The refusal and the help name the new layout.
19. **Deleting a model of one's own removes what it removes today:** its model file, `units.txt`, `bounds/` and `cells/`. Its `plans/` and `experiments/` stay, with the folder, when either holds a file, so that nothing the person typed is lost; today's delete leaves plans too. `list_user_models` reads `Models/*/<NAME>.json`, where the file's stem must match its folder's name.
20. **One guard over every input.** The session guard checks `Resources/Models` whole, the old plans guard folding into it. The window's plans root stays rebound to a temporary folder for the session, as today.
21. **What the window remembers survives.** The remembered bounds and cell picks are relative to their kind's folder, so they still resolve once the pickers point at `bounds/` and `cells/` (`remembered.py:204-205`).

**The lines of `CLAUDE.md` this makes false** are edited only on the owner's yes, in Task 0's last commit. The text as proposed:
- "Four of the other guards bite from outside a test: … `Resources/Plans` must hold the same files with the same bytes, so a plan saved by hand while a suite runs fails it; `Resources/Bounds`, `Cells`, `Units` and `Models` must too, so a model or an input file saved by hand while a suite runs fails it, and a test model a killed run left there makes the next install of it refuse; …"
  becomes
  "Three of the other guards bite from outside a test: … `Resources/Models` must hold the same files with the same bytes, every model's folder whole, so a model, an input file, a plan or an experiment saved by hand while a suite runs fails it, and a test model a killed run left there makes the next install of it refuse; …"
- "`Resources/` holds the hand-edited inputs (`Bounds/`, `Cells/`, `Units/`, `Models/`, `Plans/`). The bounds file declares WHICH parameters are inferred and in what order, and therefore the observation mode; a cell's model comes from its parent folder; a run plan is `Plans/<model>/<name>.txt`, read by `core/plans.py`, and like the bounds and cell files it is tracked in git …"
  becomes
  "`Resources/Models/<model>/` holds one model's inputs: its model file (a model of one's own), `units.txt`, and the folders `bounds/`, `cells/`, `plans/` and `experiments/`. The bounds file declares WHICH parameters are inferred and in what order, and therefore the observation mode; a cell's model comes from the folder above its `cells/`; a run plan is `Models/<model>/plans/<name>.txt`, read by `core/plans.py`, and an experiment `Models/<model>/experiments/<name>.json`; like the bounds and cell files they are tracked in git …"

### Task 0: One folder per model

**Files:**
- Move (`git mv`, bytes unchanged): every file under `Resources/Bounds/`, `Cells/`, `Units/` and `Models/`: 12 bounds files, 13 cells, 6 units files and 3 model files.
- Modify, `core/`:
  - `core/config.py` (call 16, `resolve_recorded`);
  - `core/Helpers/model_store.py` (`list_user_models`, `save_user_model`, `delete_user_model`);
  - `core/cli.py` (`resolve_units_file`);
  - `core/artifacts/store.py:220`;
  - `core/tool/config_args.py` (`model_from_path`, its help and refusal) and `core/tool/__init__.py:28` (the epilog);
  - `core/gui/plans.py:51, 151-153`, `core/gui/remembered.py`, `core/gui/help_text.py`;
  - `core/gui/screens/inference_screen.py`, `model_builder_screen.py`, `models_screen.py:126`;
  - `core/gui/panels/inference/` `config_tab.py`, `prior_tab.py`, `infer_tab.py`, `validate_tab.py`, `check_forms.py` and `resume.py`. Each is a site the inventory names; none of them otherwise changes.
- Modify, `tests/`: the 24 files that use the constants (`test_artifact_store`, `test_user_sbi`, `test_user_models`, `test_plans` and the rest), `tests/_fixtures.py` (`install_sbitest`), and `tests/conftest.py` (call 20) with the tests that pin the guards (`test_run_states.py:3239-3276, 3348, 3366, 3457-3565`).
- Modify, the documents: every guide page that names the layout (`recordings.md`, `getting-started.md`, `testing.md` with its card smoke gate block, `command-line.md`, `architecture.md`, `science.md`, `retrain.md`), `README.md`, `docs/checklists/display-walkthrough.md`, STATE's card block (word for word with `testing.md`'s), and `CLAUDE.md` on the owner's yes.

**Interfaces:**
- Produces: `config.model_folder(model) -> Path`, `bounds_folder(model)`, `cells_folder(model)`, `units_file(model)`, `plans_folder(model)`, `experiments_folder(model)`, `model_file(name)`, and `resolve_recorded(path: str) -> Path`. Task 1 uses `experiments_folder`.

- [ ] **Step 1: Write the failing tests:**
  - `test_every_input_of_a_model_lives_in_its_folder`, replacing `test_the_plans_folder_stands_beside_the_other_inputs`: the seven functions give call 16's paths for `NADROWSKI` and `HairBundleGatingSpring3D`; `MODELS_PATH` is assigned on one line of `config.py`; and the old constants are gone.
  - `test_a_path_recorded_before_the_move_resolves`: each of call 17's five old forms maps to its new place, and a new-layout path to itself. For every manifest form the suites write (`Bounds/nadrowski/master.txt`, `Cells/nadrowski/master_weak.txt`, `Units/nadrowski/units.txt`), the resolved file exists and hashes as recorded.
  - `test_a_bounds_file_names_its_model_from_the_folder_above` (call 18): `Models/nadrowski/bounds/master.txt` gives `NADROWSKI`, and a file in `C:/elsewhere/shm/x.txt` gives `SHM`, as today.
  - `test_deleting_a_model_keeps_its_plans_and_experiments` (call 19), with a test model installed in a temporary `MODELS_PATH`.
  - `test_the_shipped_inputs_moved_unchanged`: each of the 34 files the old layout held at `f84224e9` is at its new place and hashes equal to `git show f84224e9:<old path>`; `Resources/Bounds`, `Cells` and `Units` no longer exist. Files added under `Resources/Models/` later, such as Task 1's experiment, are outside it.
- [ ] **Step 2: Run them.** Expected: they fail.
- [ ] **Step 3: Move the files and implement.** Every caller moves to the functions, and each test that names the old layout moves to the new. No test is deleted for being hard to move: each says what it said, at its new path.
- [ ] **Step 4: Run** the broad set (every suite that names a path constant or the layout, from the inventory's list) once, then `tests/test_source_hygiene.py tests/test_docs.py`. Expected: all pass, and the session guards pass at teardown.
- [ ] **Step 5: Commit** the moves, the code and the tests together ("Every model's inputs in one folder"). Then commit the documents ("The guide: one folder per model"), and `CLAUDE.md`'s lines last, on the owner's yes.

### Task 1: The experiment file

**Files:**
- Create: `core/experiments.py`, `tests/test_experiments.py`, `Resources/Models/hairbundlegatingspring3d/experiments/acceptance.json`.
- Modify:
  - `core/refusals.py` (`FIELDS["experiment"]`: `Field("experiment", "the experiment file", None)`);
  - `core/gui/fields.py` (`CONTROL["experiment"] = None`) and `core/tool/fields.py` (`FLAG["experiment"] = None`);
  - `core/plans.py` (`_REASONS`: "an experiment is chosen with the model, which a plan does not set yet");
  - `tests/test_refusals.py:33, 112-113` (`BASE_KEYS`, 98).

**Interfaces:**
- Produces:
  - Frozen dataclasses, with tuples, never lists, inside them:
    - `Experiment(name, model, about, frame_interval, channels, conditions, recordings, family)`;
    - `Channel(name, expr, scale, offset, noise)`, where `scale` is None for 1;
    - `Condition(name, components)` and `ComponentSpec(kind, entry_point, settings: dict, sign: int)`;
    - `Recording(condition: str | None, length: float)`;
    - `Family(spontaneous, conditions, repeats, components, recordings, kinds, entry_points, boxes, length, keep)`, the ranges `(lo, hi)` and each box a `Box(lo, hi, scale)`, a `Fixed(value)` or a `Choice(values)`.
  - `read_experiment(path) -> Experiment` raises `ExperimentRefusal(Refusal)`, field `experiment`, with `.problems: tuple[ExperimentProblem(where, message)]`.
  - `experiment_text(experiment) -> str` (call 14) reads its own text back and refuses a difference.
  - `default_experiment(model: str, first_variable: str) -> Experiment` (call 9).
  - `SETTINGS: dict[str, tuple[str, ...]]`: each kind's setting names, in X4's order, without `sign`. An exponential's `sign` is a key of its component in the file and `ComponentSpec.sign` in code (1 for the other kinds).
  - Standard library and `core.refusals` only, like `core/plans.py`. A test pins that importing it pulls in no torch, no PySide6 and no `core.config` (which imports torch). A caller finds a file through Task 0's `config.experiments_folder(model)`; X2's folder check reads the path it is handed.

- [ ] **Step 1: Write the failing tests** in `tests/test_experiments.py`:
  - `test_the_acceptance_experiment_reads_and_writes_itself_back`: `read_experiment` on the shipped file gives the contract's values. `experiment_text` of it equals the file's bytes, decoded.
  - `test_every_problem_is_named_by_its_place`, one case each: an unknown top-level key; an unknown key in a channel, a condition, a component, a recording and the family; a frame interval of 0, −1 and `NaN` (as text `"NaN"` and as a JSON number where the parser allows it); a negative noise; a duplicate channel name; an unknown kind; a `step` with a `freq`; a missing `amp`; an exponential with sign 2. Each case asserts the refusal's field is `experiment` and that one problem's `where` names the place. A file with three problems yields three problems.
  - `test_a_recording_is_a_whole_number_of_frames` (Review Focus 1): lengths 10.0005, 0.001 (1 frame) and 0 are refused, naming `recordings[i].length`; 10.0 and 0.002 are read.
  - `test_an_onset_lies_inside_every_recording_of_its_condition` (Review Focus 5): a step at onset 10.0 with a recording of 10.0 s is refused, and at 9.999 it is read.
  - `test_a_growing_exponential_is_bounded`: (length 60, onset 0, tau 1, sign 1) is refused, in a condition and in a family box. (60, 0, 2, 1) is read, and so is (60, 0, 1, −1).
  - `test_the_stated_design_lies_inside_its_family`: three spontaneous recordings against `spontaneous: [0, 2]`, an amplitude of 1e-11 against the box, and a `triangular` component when `kinds` holds only `sin` are each refused, named.
  - `test_the_default_experiment_is_spontaneous_and_round_trips`: `default_experiment("SHM", "x")`'s text reads back equal, and has one channel `x` at `x_scale`, one spontaneous recording of 10 s, and a family of 1 to 8.
  - `test_the_shipped_experiment_lives_in_its_model_s_folder`: `config.experiments_folder("HairBundleGatingSpring3D") / "acceptance.json"` exists and reads. A copy under another model's `experiments/` is refused (X2).
  - `test_reading_an_experiment_imports_no_torch`: a subprocess imports `core.experiments` and finds neither `torch`, `PySide6` nor `core.config` in `sys.modules`, as `tests/test_plans.py` does.
- [ ] **Step 2: Run them** (`.\.venv\Scripts\python.exe -m pytest tests/test_experiments.py -q`). Expected: they fail, the module missing.
- [ ] **Step 3: Implement `core/experiments.py`**, then write the shipped file with `experiment_text`. Add the key to the five tables, and the folder to the guard.
- [ ] **Step 4: Run** `tests/test_experiments.py tests/test_refusals.py tests/test_plans.py tests/test_nav_and_gating.py tests/test_source_hygiene.py -m "not slow" -q`. Expected: all pass.
- [ ] **Step 5: Commit** the code, the tests and the shipped file together: "The experiment file, read, checked and written".

### Task 2: Drives from an experiment's conditions

**Files:**
- Modify: `core/drives.py` (`carrier`'s `step` and `exponential`; a new `condition_components`).
- Test: `tests/test_drives.py`.

**Interfaces:**
- Consumes: Task 1's `Condition`, `ComponentSpec` and `SETTINGS`.
- Produces:
  - `carrier(kind, settings, t_dim, sign=1.0) -> Tensor` (call 3).
    - `sin` and `triangular` delegate to `forcing.build_nondim_force_tensor` as now, bit for bit.
    - `step` gives `amp * (t_dim >= onset)`.
    - `exponential` gives `where(t_dim >= onset, amp * exp(sign * (t_dim - onset) / tau), 0)`.
    - The old keys `t0` and `offset` of a step or an exponential are refused with a ValueError naming them.
  - `condition_components(condition: Condition) -> list[Component]`: one `drives.Component` per component, its settings still in SI, its sign carried.
  - `_setting_names` reads `experiments.SETTINGS`, not `forcing.FORCING_PARAM_NAMES`, which stays the built-ins' forced mode's. `_SETTING_UNITS` gains `onset` (s) and loses `t0`.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_step_and_an_exponential_are_zero_before_their_onset`: on `t_dim = linspace(-1, 1, 201)` with onset 0.5, the step is 0 before and `amp` from the onset. The exponential (tau 0.25, sign ±1) is 0 before and `amp * exp(±(t - 0.5)/0.25)` after, to 1e-12 in float64.
  - `test_a_tone_is_today_s_forced_drive`: for `sin` and `triangular` at the entrained cell's settings on a clock's `drive_times`, `carrier` equals `build_nondim_force_tensor` (unit force scale), `torch.equal`.
  - `test_a_condition_becomes_its_components`: the acceptance experiment's `tone` gives one `Component("F", "sin", {...}, 1.0)` with its SI settings.
  - Phase 0's tests that pinned today's step and exponential in `carrier`, or handed a step its `t0` or an offset, are rewritten to the new meaning and names, each test name kept where it still says what it tests.
- [ ] **Step 2: Run** `tests/test_drives.py tests/test_typed_hair_bundle.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** the two kinds and `condition_components`, and the docstrings that say what each kind is.
- [ ] **Step 4: Run** the two suites. Expected: all pass. **Commit**: "A step and an exponential start at their onset".

### Task 3: A channel's expression over a trajectory

**Files:**
- Modify: `core/Models/user_model.py`.
- Test: `tests/test_user_models.py`.

**Interfaces:**
- Consumes: phase 0's `CompiledUserModel`, `_compile_tree`, `intermediate_fns`.
- Produces:
  - `compile_channel(compiled: CompiledUserModel, name: str, expr: str) -> ChannelFn`.
    - It parses with the model's own whitelist.
    - It refuses (a `ModelParseError`, naming the channel and the name) an entry point, a constant, `x_scale`, `t_scale` or an unknown name (M2).
  - `ChannelFn(states, params) -> Tensor`: `states` is `(B, n_vars, T)`, `params` the non-dimensional `(B, n_params)` in the model's order. It returns `(B, T)`, the intermediates computed over the trajectory in their declared order, elementwise.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_channel_of_a_variable_is_that_variable`: for the typed model, `x` over a random `(4, 3, 50)` trajectory equals `states[:, 0, :]`, `torch.equal`.
  - `test_a_channel_may_read_an_intermediate`: `p`, the open probability, equals `1/(1 + exp(delta_E + beta/2)*exp(-beta*(x - xa)))` computed by hand, to 1e-12 in float64.
  - `test_a_channel_names_only_state_intermediates_and_parameters` (Review Focus 2's neighbour, M2): `F`, `k_B`, `x_scale` and `y` are each refused, naming the channel and the name.
- [ ] **Step 2: Run** `tests/test_user_models.py -q -k channel`. Expected: they fail.
- [ ] **Step 3: Implement**, reusing `_compile_tree` and the intermediates' functions. A parameter broadcasts as `(B, 1)`.
- [ ] **Step 4: Run** `tests/test_user_models.py tests/test_typed_hair_bundle.py -q`. Expected: all pass. **Commit**: "A channel's expression over a trajectory".

### Task 4: The recordings of an observation, and the planner's fix

**Files:**
- Create: `core/SBI/recordings.py`, `tests/test_recordings.py`.
- Modify: `core/SBI/pipeline.py:588-604, 909, 1880` (the largest segment).

**Interfaces:**
- Consumes: Tasks 1-3; phase 0's `entry_drive`, `component_in_cell_units`, `constants_in_cell_units`, `drawn_inits`; `pipeline.gen_obs`; `clock.frame_clock`, `clock.rows_clock`.
- Produces:
  - `simulate_recordings(spec, experiment, nd, nd_idx, rescale, rescale_idx, *, recordings=None, inits=None, rng=None, noise_seed=0, tokens, t_scale_hi, device="cpu", dtype=torch.float32) -> list[SimulatedRecording]`.
    - `recordings=None` takes the experiment's own.
    - `tokens` are the units file's, and `t_scale_hi` is the box's upper time scale, in cell units.
    - It runs M1 to M4 before anything is built, then P1 to P4.
  - `SimulatedRecording(condition, length, frame_interval, channels, drive)`, frozen.
  - `pipeline.largest_segment(n_fine: int, steady_idx: int) -> int` gives `max(min(n_fine, CHUNK_LEN), min(n_fine, steady_idx + 1))`. It is used where `min(n_fine, CHUNK_LEN)` stands today.

- [ ] **Step 1: Write the failing tests** in `tests/test_recordings.py`:
  - `test_one_spontaneous_recording_is_today_s_observation`: for the typed model at `master_spont.txt`'s values, a design of one spontaneous recording of 4.5 s and one row, under one torch seed, gives `channels[:, 0]` equal, `torch.equal`, to today's path. Today's path is the same `frame_clock`, `gen_obs(var_idx=0)`, frames and `helpers.rescale` that `generate_observations` runs, called directly.
  - `test_a_driven_recording_takes_today_s_forced_drive`: for the `tone` condition at `master_entrained.txt`'s values, the drive handed to the simulator equals today's forced drive for those settings, `torch.equal`. So does the simulated `x`, under one seed.
  - `test_each_recording_has_its_own_length`: lengths 2.0, 3.5 and 1.0 s give 2000, 3500 and 1000 frames, in the design's order.
  - `test_noise_of_zero_draws_nothing` (Review Focus 4): with noise 0 the channels equal the noiseless run, `torch.equal`, and the noise generator's state is unchanged. With noise 2.0 nm the difference has a standard deviation within 3% of 2.0 over 3500 frames, and the simulation's own trajectory is unchanged.
  - `test_a_condition_the_model_cannot_take_is_refused` (Review Focus 2, M1): `F_y` on the typed model, and any condition on SHM, are refused before `gen_obs` is called (monkeypatched to fail), field `experiment`, naming the condition, the entry point and the model.
  - `test_a_channel_scale_the_box_lacks_is_refused` (Review Focus 3, M3): a channel at `i_scale` on `master.txt`, field `bounds`, naming the channel and `i_scale`.
  - `test_starts_are_drawn_per_recording`: without `inits`, under one `RandomState`, recording 2's starts are the second `drawn_inits` draw. With `inits`, every recording starts there.
  - `test_many_rows_run_on_the_per_row_clock`: three rows at time scales 2, 3.73 and 20 ms give channels of one frame count, each row's first recording equal to its own one-row run's frames to 1e-5.
  - `test_the_settling_counts_as_one_segment` (question 4):
    - `peak_sim_elements` at `steady_idx = 200_000` counts `n_vars * 200_001` rows for that segment.
    - For every shipped bounds file but SHM's and SHM2's, its old and new values are equal at the box's shortest and longest recordings, the old computed from today's formula written in the test.
- [ ] **Step 2: Run** `tests/test_recordings.py -q`. Expected: they fail.
- [ ] **Step 3: Implement** `core/SBI/recordings.py` and `largest_segment`. The path passes `n_out = n_vars` to the planner.
- [ ] **Step 4: Run** `tests/test_recordings.py tests/test_user_sbi.py tests/test_gpu_paths.py tests/test_typed_hair_bundle.py tests/test_drives.py -m "not slow" -q`. Expected: all pass. **Commit** the planner's fix in its own commit first ("The planner counts a long settling whole"), then the path ("An observation's recordings from an experiment").

### Task 5: The guide pages

**Files:**
- Modify:
  - `docs/guide/recordings.md` (a new section, "The experiment file": its parts, units, kinds and the reader's rules, and the default experiment);
  - `docs/guide/architecture.md` (`core/experiments.py`, `core/SBI/recordings.py`, the planner's largest segment);
  - `docs/guide/rules-and-traps.md` (a guard line for each Review Focus item, with its test).

- [ ] **Step 1:** Write the pages from the code as built, each sentence checked against it.
- [ ] **Step 2:** Run `tests/test_docs.py tests/test_source_hygiene.py -q`. Expected: all pass. **Commit**: "The guide: the experiment file".

### Task 6: The check on the card

**Files:** the workspace's `measurements/` only (`recordings_check.py`, its logs and `results.md`). No repository file.

- [ ] **Step 1: Write the script.** At full size, on the card, at the master cells:
  - (a) the acceptance experiment's first spontaneous recording, 10 s, one row, against today's observation path, `torch.equal`;
  - (b) the whole acceptance design for 1 row and for 1,024 rows: each recording's time, the card's peak memory (nvidia-smi before and after, `torch.cuda.max_memory_allocated`), all frames finite;
  - (c) a driven recording's drive at the frames against today's forced drive, `torch.equal`.
  Under an hour, the card to itself, `PRISM_VRAM_CEILING_GIB=6`, no store.
- [ ] **Step 2: Run it** in the background with a timeout, logged. Write the numbers into `results.md`, with the commands and the clock's times. A failed comparison goes to the owner before anything changes.

### The phase's end

- [ ] **The three-reader review** of the whole phase (`git diff f84224e9..HEAD`, the workspace's `results.md` beside it), then one fix wave and its re-read, through superpowers:requesting-code-review and superpowers:receiving-code-review.
- [ ] **The gates**, each command's result read and named (superpowers:verification-before-completion):
  - the quiet fast gate in one process, in the background, logged;
  - the card smoke gate with run 5's drill, exactly as `docs/guide/testing.md` gives them, `$LASTEXITCODE` after each, because the planner's code moves tensors;
  - the slow set, because its tests run the planner;
  - no diagnostic card, unless `core/diagnostics` changes.
- [ ] **New times of record** go in `docs/guide/testing.md` and STATE's gate table together.
- [ ] **STATE and the memory updated;** the owner's report covers what landed, the checks' numbers with their commands, the gates and their times, the calls made without the owner, and what is left for the owner.
