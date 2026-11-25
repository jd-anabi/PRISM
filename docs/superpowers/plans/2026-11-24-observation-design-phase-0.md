# The observation design's phase 0: the model file's version 4 and the typed 3D model — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Models of one's own gain the model file's version 4 (named intermediates, entry points as force symbols, derived scales, a version-3 file migrating in memory); a typed model takes drives through today's simulation path, not yet inference; the model builder opens a version-4 file that uses the new parts read-only; and the 3D hair-bundle model becomes the typed model `HairBundleGatingSpring3D`, checked pointwise, in law and in its prior against the built-in it will replace. Nothing a user can run today computes anything different.

**Architecture:** The compiler (`core/Models/user_model.py`) learns the new parts: intermediates evaluated once per evaluation in their order, entry points as drive channels read where the drifts name them, each entry point's scale (named, derived from an expression, or `x_scale / t_scale`), and both generated TorchScript steps. A model that declares no entry point keeps today's drive, one channel per variable added after its drift, which chi mode fills today. The reader (`core/Helpers/model_store.py`) checks a version-1-to-3 file by today's rules, then migrates it to version 4 in memory; it checks a version-4 file strictly. The builder writes version 4 and loses its drive boxes (the owner's choice). It opens a file that uses an intermediate, an entry point or a constant read-only. A new light module, `core/drives.py`, builds a typed model's non-dimensional drive from its components, and the box chooses each entry point's scale. A new `core/Helpers/units.py` converts physical units into the cell's by dimension. The typed 3D model is data: a model file, plus copies of the built-in's input files in its own folders.

**Tech Stack:** Python 3.12.12 (`.venv`), torch 2.9.0+cu130 (TorchScript, CUDA graphs), sympy 1.14.0, pint 0.25, PySide6 6.9.3, pytest 9.1.1.

**Spec:** `docs/superpowers/specs/2026-11-23-observations-as-data-design.md` (approved 23 November): section 6, item 0; part G; part A's "Units"; section 7; the calls of section 9 that touch phase 0. The brief: `docs/superpowers/prompts/2026-11-24-observation-design-phase-0.md`.

Written 24 November 2026 at 10:51 by the clock, at `a8f9071c`. The execution workspace is `.superpowers/sdd/2026-11-24-observation-design-phase-0/` (gitignored): the ledger `progress.md`, the briefs and reports, the gate logs, and `measurements/` (the card checks' scripts, logs and numbers).

**This phase changes the model file's format** (version 4). It does not edit the named training code: no function in `fit_state.FIT_CODE` and no constant in `FIT_CONSTANTS` changes. No kept training exists on disk either.

## The questions for the owner (put together, each with a recommendation, before the build)

The plan below is written on each recommendation. A different answer changes the task named.

1. **How a drive reaches today's simulation path before the experiment file exists.** Recommended: through one function, `core.drives.entry_drive`, which the phase-1 experiment reader will call. In this phase only the tests and the card checks call it. The window and the command line drive no typed model, and forced and chi modes keep driving today's models as now. The alternative is to wire today's forced mode to a typed model's bounds and cell files (more in Task 3; phase 4 deletes it).
2. **How the derived force scale reaches the tier-1 machinery.** Recommended: the bounds file chooses the box, as today: it declares `f_scale`, or `T` in its place. The model file holds the expression `n*beta*k_B*T/x_scale`, declares `T` as its input in kelvin, and gives `k_B` by its SI value and unit (1.380649e-23 J/K). PRISM converts `k_B` into the units file's units by dimension, as `SimConfig.k_b_cell` does today. The typed model's units file gains its force unit now (`nm ms pN kHz`). Today's tier-1 code (`core/SBI/derived.py`) stays the built-in's until phase 4. Only the new drive function evaluates the typed model's expression, and a test pins the two equal on both boxes. The alternative is to write `k_B` in the model's own units (0.01380649 pN·nm/K). That is simpler, but wrong if the units file changes (Tasks 1, 3 and 4 shrink).
3. **Whether inference's refusal of a model with a drive changes now.** Recommended: not now; it goes with phase 4, when training reads the experiment file. A model that declares an entry point (the typed 3D model, or a version-3 model with a drive, migrated) stays listed and refused by inference, in today's words. Its prior is built directly by the card check. The alternative is to admit typed models to spontaneous inference now, which needs new refusals for forced and chi runs, rewritten in phase 4 (Task 2 grows).
4. **Where the typed model's input files live while the built-in's still exist.** Recommended: copies of all eight of the built-in's input files (three bounds files, four cells, the units file) in folders named after the typed model. Their non-dimensional sections are listed in the typed model's parameter order. The built-in's folders are untouched, and phase 4 deletes them. The alternative is to copy only what the checks use: the three boxes and the two spontaneous cells.
5. **Which checks become tests and which are measurements on the card.** Recommended: everything point by point becomes a fast test, taking seconds: the drift, the noise, both generated steps, the corrected step, the drive on both boxes, and a short simulated run. The comparison in law and the prior comparison run once on the card, each under an hour, with their scripts and numbers kept in the workspace. Neither can run after phase 4 deletes the built-in. The law check runs 8 parameter sets, spontaneous and driven, 2,048 recordings of 10 s per model and condition, about 10 minutes of the card. The prior check builds three priors at full size, about 2 minutes each, and draws 20,000 from each. The alternative is to add a smaller law check to the slow set as a fourth slow test, deleted in phase 4. `CLAUDE.md`'s "three tests" would then change, on the owner's yes.
6. **What the model builder writes until its held part lands** (the design does not say). Recommended: leave the builder as it is. It keeps writing version 3, its drive boxes included (no part of PRISM reads their kind or settings), and opens every version-1-to-3 file as today. Only a version-4 file that uses an intermediate, an entry point or a constant opens read-only, saying why. The alternative is for the builder to write version 4 and lose its drive boxes now, which changes a screen held for the last stage (Task 2 grows, with its tests and the guide's builder steps).

**The owner's answers** (24 November, by 11:07 by the clock):
1. Only the tests and the checks. This came after a clarification: forcing stays and grows. What phase 4 removes is today's one-drive forced mode and its hand-made features, which the experiment file's drive conditions replace, read by the network as driven trajectories.
2. `k_B` in SI, converted.
3. In phase 4.
4. Copies of all eight.
5. The quick ones as tests.
6. **The alternative.** The builder writes version 4 and loses its drive boxes now; Tasks 2 and 6 below carry it.

The plan was approved ("Approved, but…"), with a question about the builder and the model's files, answered in the session before the build.

## Calls made without the owner

1. A model that declares no entry point keeps today's drive: one channel per variable, added after that variable's drift. Chi mode drives a model of one's own that way today (`core/SBI/chi_probes.py:250-258` pads the probe onto channel 0, the first variable), and nothing may compute differently. Phase 4 removes this together with chi and forced mode.
2. The parameter order extends today's rule: first appearance in the variables' texts (each drift, then its noise, in declared order), then in the intermediates' expressions, in their order. Every model without intermediates keeps its order. The typed model's order is `k, n, beta, f_max, s, lam, temp, tau, tau_c, delta_E`, which differs from the built-in's, so its files and checks compare by name.
3. Entry points appear only in drifts. Constants appear only in derived scales. An intermediate uses only those listed before it, so no cycle can be written. An unused entry point or constant is refused, and so is any name used twice.
4. A derived scale's dimension is checked against its entry point's unit, with parameters dimensionless, `x_scale` a length and `t_scale` a time.
5. A version-4 file refuses an unknown key, so a misspelt key is never read as a missing part. It also refuses a variable's `forcing`.
6. A version-1-to-3 file is checked by today's rules before it migrates, so every refusal it meets today it still meets. A variable's drive becomes an entry point named `F_<variable>` (the first name of `F_<variable>`, `F_<variable>_2`, … that nothing else uses), with the default scale, written at the end of its drift as `(<drift>) + F_<variable>`. The drive's kind and settings are dropped.
7. The model file's display scales (`rescale`) stay in nanometres and seconds, the builder's units, whatever the model's units file says. The typed model writes `t_scale` 0.00373 s, where its cells say 3.73 ms.
8. `forcing.build_user_force_tensor` builds version 3's per-variable drive and has no caller in `core/`. It is deleted with its test; `core/drives.py` replaces it.
9. The slow set's three tests run only the built-in. It is run again only if the phase's final diff touches code they run, which `git diff --stat` decides at the end. The card smoke gate is run, because code that moves a model's tensors changes.
10. The typed model's initial conditions are the master cell's (`x` −0.11, `xa` −1.32, `c` 0.5), declared in its model file. Its training and its prior start there, while the built-in draws them at random. The prior check measures what that changes. *(Superseded on 25 November by Task 7. The law check showed the fixed start mattered, and the owner chose random starts. The typed model now declares the built-in's rule, `x` and `xa` `{"draw": "whole", "lo": 0, "hi": 9}` and `c` `0`. The contract's example below keeps the starts it was written with.)*
11. Names: the file `Resources/Models/HAIRBUNDLEGATINGSPRING3D.json`, the folders `hairbundlegatingspring3d`, the modules `core/drives.py` and `core/Helpers/units.py`, and the test files `tests/test_drives.py` and `tests/test_typed_hair_bundle.py`.
12. *(Recorded at the phase's end, from a reader's note.)* A derived scale may not read an intermediate (rule E5), although the spec lets intermediates appear in derived scales. The reason: an intermediate may read the state, and a scale is one number for each row of parameters, fixed before the simulation. The narrowing can be lifted for an intermediate that reads no state if a later model needs one.

## What the code says today (read at `a8f9071c`)

- `core/Helpers/model_store.py`: `SCHEMA_VERSION = 3` (61). `_normalize` migrates versions 1 and 2 (209-231), and `_check_schema` refuses any other version (250-252). `load_user_model` (316-326) reads no expression. `save_user_model` (329-403) parses, then writes the bounds, cell and units files first and the JSON last; its units are always `nm s` (385). The name may be at most 24 characters (66), and "nadrowski" and the built-in names are reserved (67, 95).
- On disk, `Resources/Models/SHM.json` and `SHM2.json` are both version 1, without a drive.
- `core/Models/user_model.py`: discovery in text order (333-346); `state_dep_noise` (383) and `self_dependent_noise` (385) read off the noise texts; `UserModel` refuses a drive that is not `n_vars` wide (417-421) and adds `force[:, j, t]` after every variable's drift (464-468). The two generated steps (188-233, 236-281) add `force_step[:, j]` after each drift. The names `t`, `force` and `I` are reserved (65).
- `core/registry.py`: `user_model_has_forcing` reads the variables' `forcing` (59-63). `is_sbi_user_model` refuses such a model (66-77). `load_user_models` compiles each model (121-149).
- `core/forcing.py`: `n_force_channels` gives `n_vars` for a model of one's own (79-82). `build_user_force_tensor` (209-238) has no caller in `core/`. `build_nondim_force_tensor` (110-206) is golden-pinned for `sin`.
- `core/SBI/chi_probes.py:178, 250-258`: chi drives a model of one's own on channel 0, padding the rest with zeros. `core/SBI/Priors/user_prior.py:59-60, 93` builds zero drives `n_vars` wide. The builder's check run does the same (`model_builder_screen.py:485`).
- `core/SBI/derived.py:97-110`: the tier-1 formula, by the names `n` and `beta`. `SimConfig.k_b_cell` (`sim_config.py:441-450`). `orchestrator.py:915-928` refuses a `T` box whose units name no force unit.
- `core/gui/screens/model_builder_screen.py`: `_assemble_doc` writes `SCHEMA_VERSION` (380); `load_existing` loads, then detects the parameters (539-556).
- `core/SBI/fit_state.py:89-107`: `FIT_CODE` names no model-file or model-of-one's-own code.
- `core/config.py:411`: `REPARAM_LOG_PARAMS = []`, so the built-in boxes every parameter linearly.
- The built-in's prior takes 117 to 139 s on the card at full size (`docs/guide/testing.md`, the card table).
- Building both generated steps for a three-variable model the typed model's size takes about 10 ms on the CPU: `torch.jit.script` compiles lazily (measured in this session with a scratch script). A third shipped model therefore costs the tests' 153 in-process runs of the tool, each of which reloads the models, about 2 s.
- `tests/test_source_hygiene.py:58-60`: a test name may not carry a token like `v4`. `test_v1_params_…` and `test_v2_params_…` are allowlisted.

## The last stage's small tasks

None of the unheld ones touches what phase 0 touches. Two come near it and are held: the words a model whose noise names its own variable lacks (Your own models), and `run_guards.py:189`'s "Re-save the model from the Settings model builder" (the engine's sentences). The second is wrong advice for a hand-written version-4 file. It fires only on a bounds file out of order, and the typed model's files are written in order.

## Global Constraints

- What PRISM computes for today's models and files does not change. The built-ins, chi and forced mode stay. A version-1-to-3 file reads, registers, simulates, and is refused or admitted exactly as now. The one exception is the builder, as the owner chose: it loses its drive boxes, writes version 4, and opens a model that uses version 4's parts read-only. That includes a version-3 model with a drive, whose drive is now an entry point.
- The model file changes format. The named training code does not change.
- Every knob is an argument, never a config write. No public stage mutates the configuration it is handed. Every pre-spend refusal is a `core.refusals.Refusal` with an existing field key (`bounds`, `units`, …); a new key would need both front ends' tables.
- Nothing shippable cites the working record. No file under `core/`, `tests/` or `docs/guide/`, nor any of the prose files, names the design, this plan, the prompt, STATE, "phase 0" or any phase number, the design's parts and decisions, the design session's measurement names, or this plan's rule numbers. A reason is written out in words. Test names spell out `version_3` and `version_4`, never `v3` or `v4`. `tests/test_source_hygiene.py` enforces this.
- Paths go through `core.config` (`MODELS_PATH`, `BOUNDS_PATH`, `CELL_PATH`, `UNITS_PATH`), never a literal `Resources/` path.
- Nothing under `Artifacts/` is written; a check uses no store, or a scratch one.
- New `Resources/` files are committed before any check runs on them.
- One pytest process at a time, no source edit while a suite runs, and long suites in the background, logged to a file. No `uv sync`, `uv lock`, `uv add` or `uv run` while a suite or the window runs from `.venv`.
- Each run on the card takes an hour or less, from the command line, with the card to itself. No long run. Anything that imports torch runs as a script with a timeout, with `KMP_DUPLICATE_LIB_OK=TRUE`.
- A builder runs, per commit, the suites it edits and their direct importers, and the broad set once, before its task's last code commit.
- Commits go on local `main`, one per logical step, with short messages and the Co-Authored-By line, never amended. The owner pushes.
- Files are written with the Write and Edit tools (UTF-8, no byte-order mark). The clock is read before a time is written.
- The typed model uses the built-in's parameter names exactly (`k, lam, f_max, tau, tau_c, s, delta_E, beta, n, temp`; `x_scale, t_scale, f_scale, T`).

## Review Focus

1. A hand-written version-4 file with a misspelt key (`entry_point`, `intermediate`) must be refused, naming the key. If it were read as a model without that part, the model would fall back to the per-variable drive that chi fills. Task 2.
2. A derived scale of the wrong dimension (`n*beta*k_B*T`, missing `/x_scale`) must be refused when the model is compiled, naming both dimensions, never left to mis-scale every drive by nine orders of magnitude. Task 1.
3. A drive asked for on a box that declares neither the scale's name nor its inputs (the spontaneous box), or on units without a force unit for an entry point in newtons, must be a `Refusal` keyed to `bounds` or `units`, given before any tensor is built. Task 3.
4. A version-3 file with a drive, saved by today's builder, must still load (its drive now an entry point), stay refused by inference, open read-only in the builder, and stay byte-identical on disk after every read. A version-1 file opened in the builder must become version 4 only when it is saved there. Task 2.
5. An intermediate that names itself or one listed after it, an entry point in a noise strength or an intermediate, a constant in a drift, and a `params` entry named like an intermediate or an entry point must each be refused, naming both names. Tasks 1 and 2.

## The version-4 model file (the contract every task uses)

```json
{
  "schema_version": 4,
  "name": "HAIRBUNDLEGATINGSPRING3D",
  "variables": [
    {"name": "x",  "drift": "-(x_gs + k*x) + F",            "D": "1/(n*beta)",                "init": -0.11},
    {"name": "xa", "drift": "(x_gs - f_max*(1 - s*c))/lam", "D": "temp/(n*beta*lam)",         "init": -1.32},
    {"name": "c",  "drift": "(p - c)/tau",                  "D": "tau_c*p*(1 - p)/(n*tau^2)", "init": 0.5}
  ],
  "intermediates": [
    {"name": "a",    "expr": "exp(delta_E + beta/2)"},
    {"name": "p",    "expr": "1/(1 + a*exp(-beta*(x - xa)))"},
    {"name": "x_gs", "expr": "x - xa - p"}
  ],
  "entry_points": [
    {"name": "F", "unit": "N", "scale": "f_scale",
     "derived": {"expr": "n*beta*k_B*T/x_scale", "inputs": {"T": "K"}}}
  ],
  "constants": {"k_B": {"value": 1.380649e-23, "unit": "J/K"}},
  "params": {"k": {"value": 0.8, "lo": 0.01, "hi": 5.0, "box": "linear"}, "...": "one per parameter, in the model's order"},
  "rescale": {"x_scale": 62.14, "t_scale": 0.00373}
}
```

**Structure (the reader, `model_store`; each refusal a `ValueError` naming the thing):**
- S1. Top-level keys: `schema_version`, `name`, `variables`, `params`, `rescale`, and optionally `intermediates`, `entry_points` and `constants`. Any other key is refused, named.
- S2. A variable is exactly `{name, drift, D, init}`. A `forcing` key is refused, with a sentence saying that a version-4 model declares its drives as entry points.
- S3. `name`, `params` and `rescale` are checked as in version 3, with the same sentences. A `params` entry may not share a name with an intermediate, an entry point, a scale, a scale's input or a constant.
- S4. `intermediates` is a list of `{name, expr}`, both strings.
- S5. `entry_points` is a list of objects holding `name` and optionally `unit`, `scale` and `derived`, nothing else. `derived` is `{expr, inputs}`, where `inputs` maps a name to a unit, and it needs a `scale`. A `scale` needs a `unit`. A `unit` without a `scale` is refused: the default scale is `x_scale / t_scale`, and its drive is in length per time.
- S6. `constants` maps a name to `{value, unit}`: a finite number and a string.

**Expressions (the compiler, `parse_user_model`; each refusal a `ModelParseError` naming the names):**
- E1. Every name (variable, intermediate, entry point, scale, input, constant, and every parameter discovered) is a valid identifier, not a reserved name, and used once across all of them. `x_scale` and `t_scale` may not name an intermediate, an entry point, a scale, an input or a constant.
- E2. An intermediate may use variables, parameters and the intermediates listed before it. Naming itself, a later intermediate, an entry point or a constant is refused.
- E3. Entry points appear only in drifts. One named in a noise strength is refused, and so is one that no drift names.
- E4. Constants appear only in derived scales; one that no derived scale names is refused.
- E5. A derived scale may name only the model's parameters, `x_scale`, `t_scale`, its own inputs and the constants. A model with a parameter named `x_scale` or `t_scale` cannot use that name in a derived scale (refused as ambiguous).
- E6. A derived scale's dimension equals its entry point's unit's. Parameters are dimensionless, `x_scale` is a length, `t_scale` a time, and inputs and constants are as declared. Pint must read every unit.
- E7. The parameter order is first appearance in the variables' texts (each drift, then its noise, in declared order), then in the intermediates' expressions, in their order.
- E8. A noise strength's dependence on the state, and on its own variable, is read through the intermediates it uses.

**The drive:**
- D1. A model with no entry point keeps today's drive: one channel per variable, added after that variable's drift.
- D2. A model with entry points takes one channel per entry point, in declared order, read where the drifts name it. Nothing is added after a drift.
- D3. An entry point's drive is the sum of its components (in cell units), divided by its scale. The scale is the box's column of that name. Failing that, it is the derived expression, when the box declares every input of it. A default entry point's scale is `x_scale / t_scale`. A named scale that the box gives neither way is refused (field `bounds`) when a drive is built.

**The migration (in memory; nothing on disk is rewritten):**
A version-1, 2 or 3 file is normalised to version 3 and checked by today's rules, every refusal unchanged. Then each variable that declares a drive gains an entry point on itself, as in call 6, and every variable loses its `forcing` key.

The rule letters are this plan's. No code or test cites them.

---

### Task 1: The grammar in the compiler

**Files:**
- Modify: `core/Models/user_model.py` (`parse_user_model`, `CompiledUserModel`, `UserModel`, `build_compiled_step`, `build_corrected_step`; a new `EntryPoint`)
- Create: `core/Helpers/units.py`
- Test: `tests/test_user_models.py`

**Interfaces:**
- Produces:
  - `EntryPoint`, a frozen dataclass: `name: str`, `unit: str | None`, `scale: str | None`, `derived: sympy.Expr | None`, `inputs: dict[str, str]`, `derived_fn: Callable[[dict], Tensor] | None` (`compare=False`). `derived_fn` takes `{symbol name: tensor or float}`.
  - `CompiledUserModel` gains, with defaults so that every construction today stays valid: `intermediate_names`, `intermediate_exprs` and `intermediate_fns` (lists), `entry_points: list[EntryPoint]`, `constants: dict[str, tuple[float, str]]`, and three properties: `entry_names -> list[str]`, `implicit_drive -> bool` (no entry point) and `n_drive_channels -> int` (`len(var_names)` when the drive is implicit, else `len(entry_points)`).
  - `parse_user_model(variables, intermediates=(), entry_points=(), constants=None) -> CompiledUserModel`, the three new arguments in the model file's shapes. The existing callers, which pass `variables` alone, are unchanged.
  - `units.dimension(unit: str)`: pint's dimensionality, or a `ValueError` naming a unit pint cannot read.
  - `units.expression_dimension(expr: sympy.Expr, symbol_units: dict[str, str | None])`: the dimensionality, with None meaning dimensionless. It raises `ValueError` on a sum of unlike dimensions, a function of a dimensional argument, or a non-numeric power of a dimensional base.

- [ ] **Step 1: Pin today's generated steps first, green on today's code.** `test_the_generated_steps_of_a_model_without_the_new_parts_are_unchanged`: for two models, assert that `build_compiled_step(c).code` and `build_corrected_step(c).code` equal literals recorded from today's generator before any edit. The models are `[{"name": "x", "drift": "-k*x + y", "D": "d0"}, {"name": "y", "drift": "x - y", "D": "0.5*x^2"}]`, whose noise depends on the state but on no variable's own, and `[{"name": "x", "drift": "-k*x", "D": "d0"}]`, with additive noise. Run it and commit it alone.
- [ ] **Step 2: Write the failing tests for the rules.** Each must fail first. Their names and what they assert:
  - `test_intermediates_are_evaluated_in_order_and_feed_drifts_and_noise`: `UserModel.f` and `.g` equal the same model with the intermediates substituted by hand, at random states (float64, `atol=1e-12`).
  - `test_an_intermediate_may_use_only_those_listed_before_it`: `p` using `x_gs` listed after it, and `a` using `a`, are refused; the message names both names.
  - `test_a_name_may_be_used_only_once`: an intermediate named like a variable, an entry point like an intermediate, a constant like an input, and an entry point named `x_scale` are each refused.
  - `test_entry_points_appear_only_in_drifts`: one in a noise strength or in an intermediate is refused, and so is one that no drift names.
  - `test_constants_appear_only_in_derived_scales`: a constant in a drift is refused, and so is a declared constant that nothing uses.
  - `test_a_derived_scale_names_only_parameters_scales_inputs_and_constants`: an unknown name is refused, and so is a parameter named `x_scale` that a derived scale names.
  - `test_a_derived_scale_must_have_its_entry_points_dimension`: `n*beta*k_B*T` for a unit of `N` is refused, the message naming both dimensions. `n*beta*k_B*T/x_scale` passes. A unit pint cannot read is refused, naming it.
  - `test_parameter_order_is_the_variables_then_the_intermediates`: the typed 3D model's texts give `["k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E"]`, and a model without intermediates gives today's order.
  - `test_noise_read_through_intermediates_sets_the_noise_flags`: a noise that names an intermediate depending on `x` is state-dependent. One depending on its own variable through an intermediate keeps the plain step (`self_dependent_noise`). The typed 3D model's noise is state-dependent and not self-dependent.
  - `test_a_model_with_entry_points_reads_its_drive_where_the_drifts_name_it`: with entry points `F` and `G`, where `F` appears in two drifts as `F/m` and `-F`, `f(x, t)` equals the hand-written drift with `force[:, 0, t]` for `F` and `force[:, 1, t]` for `G`, and `n_drive_channels == 2`. A drive 3 wide is refused (`ValueError`).
  - `test_a_model_without_entry_points_keeps_one_drive_channel_per_variable`: `implicit_drive`, `n_drive_channels == n_vars`, and `f` adds `force[:, j, t]` after drift `j`. `test_user_model_parse_matches_hopf` keeps passing unchanged.
  - `test_the_unit_helpers_read_dimensions`: `dimension("J/K")` equals `dimension("N*m/K")`. `expression_dimension` of `n*beta*k_B*T/x_scale` with `{"k_B": "J/K", "T": "K", "x_scale": "m"}` equals `dimension("N")`. `exp(x_scale)` raises.
- [ ] **Step 3: Implement the rules in `parse_user_model`, `CompiledUserModel`, `EntryPoint`, `UserModel` and `core/Helpers/units.py`.** Intermediates compile with `_compile_tree` against the argument layout `(*states, *params, *entries, *intermediates)`, each appended after it is evaluated. Derived scales compile to `derived_fn` over their own symbols. For the noise flags, substitute the intermediates in their order (`xreplace`). `units.py` reads pint through `config.unit_registry()`.
- [ ] **Step 4: Run** `.\.venv\Scripts\python.exe -m pytest tests/test_user_models.py -q`. Expected: every test passes, the step-1 pin included. **Commit:** "The compiler reads intermediates, entry points and derived scales".
- [ ] **Step 5: Write the failing tests for the generated steps.** `test_the_generated_steps_match_the_eager_model_with_intermediates_and_entry_points`: for the typed 3D model's texts and for the two-entry model of step 2, on the CPU, in float32 and float64, at random `x`, `dW`, `force_now`, `force_next` and `dt`, assert that the plain step equals `x + f·dt + g·dW·√dt` from the eager model. The corrected step must equal the stochastic Heun formula built from the eager `f` and `g` at its two ends on the same increment (`rtol` 1e-12 in float64, 1e-5 in float32).
- [ ] **Step 6: Implement the two generators.** Name sources: states `x{j}`, parameters `p{k}`, entry points `f{k} = force_step[:, k]` (in the corrected step, from `force_now` or `force_next`, the end being evaluated), intermediates `i{m} = …` assigned in order before the drifts. For a model with neither part, the generators produce today's source exactly (the step-1 pin). For a model with entry points, nothing is added after a drift.
- [ ] **Step 7: Run** the suite of step 4, plus `tests/test_user_sbi.py -m "not slow"` and `tests/test_gpu_paths.py` (the importers). Expected: all pass. **Commit:** "Generated steps for intermediates and entry points".

### Task 2: The model file's version 4, the registry and the builder

**Files:**
- Modify: `core/Helpers/model_store.py`, `core/registry.py`, `core/forcing.py` (`n_force_channels`; delete `build_user_force_tensor` and its paragraph in the module docstring), `core/SBI/Priors/user_prior.py`, `core/gui/screens/model_builder_screen.py` (no drive boxes; version 4; the read-only opening). The key `forcing_value`, raised only by the drive boxes, leaves `core/refusals.py`, `core/gui/fields.py`, `core/tool/fields.py` and `core/plans.py:94`'s list.
- Test: `tests/test_user_models.py`, with these updates:
  - `test_v1_params_migrate_to_placeholder_boxes` and `test_v2_params_migrate_to_a_linear_box` now assert the normaliser's version 3.
  - The test at line 512 drops its variable's `forcing: None`, which version 4 refuses.
  - `test_model_store_round_trip_emits_a_parseable_triple` saves a model with a drive: its JSON is version 4 with the entry point `F_x`, and its bounds file holds no drive parameter.
  - The builder halves of `test_the_builder_refuses_at_validate_what_save_would_refuse` and `test_a_negative_drive_amplitude_is_refused_at_validate_at_save_and_at_load` are deleted; the second's load half stays.
  - `test_a_model_round_trips_through_the_builder_and_back` assembles a version-4 document without `forcing`.
  - `test_user_force_tensor_maps_rows_and_zero_fills` is deleted with its function.
  - In `tests/test_refusals.py` (46, 1212) and `tests/test_nav_and_gating.py` (1367), the key's entries are deleted.

**Interfaces:**
- Consumes: Task 1's `parse_user_model` and `CompiledUserModel`.
- Produces:
  - `model_store.SCHEMA_VERSION = 4`.
  - `model_store.load_user_model(path) -> dict`, the version-4 form. A version-1-to-3 file is normalised and checked by today's rules first, then migrated.
  - `model_store.to_version_4(doc3: dict) -> dict`, the migration, which never mutates its input.
  - `model_store.version_4_parts(doc4: dict) -> list[str]`, the parts a document uses, in words: "named intermediates", "entry points", "constants".
  - `model_store.builder_view(path) -> tuple[dict, str | None]`: the version-4 form, with None when the builder may edit it, or with the sentence saying why it opens read-only, when it uses a version-4 part. A version-3 file with a drive uses one, its entry point.
  - `model_store.compile_model(doc4: dict) -> CompiledUserModel`.
  - `model_store.save_user_model(doc) -> Path`: a document of any version, migrated, checked and written as version 4. The bounds, cell and units files are emitted as today, except that no drive parameter is: the Forcing section's heading stays, empty.
  - `registry.user_model_has_forcing(name)`: True when the model declares an entry point.
  - `forcing.n_force_channels(...)`: for a model of one's own, `compiled.n_drive_channels`.

- [ ] **Step 1: Write the failing tests.** Each must fail first:
  - `test_a_version_3_drive_becomes_an_entry_point_on_its_variable`: `to_version_4` of a model whose `x` has a `sin` drive gives an entry point `F_x` with no unit and no scale, `x`'s drift becomes `"(-k1*x) + F_x"`, no variable keeps `forcing`, the version is 4 and the input is unchanged.
  - `test_a_migrated_entry_point_never_takes_a_taken_name`: when `F_x` is already a parameter, the entry point is `F_x_2`.
  - `test_a_version_3_file_is_checked_by_todays_rules_before_it_migrates`: the negative-amplitude file of `test_a_negative_drive_amplitude_…` is refused at load with today's sentence.
  - `test_reading_a_model_file_rewrites_nothing_on_disk`: copy `SHM.json` to `tmp_path`, then load it, compile it and take its builder view. Its bytes and its modification time are unchanged.
  - `test_a_version_4_file_is_checked_strictly`: one case per structure rule. `entry_point` as a top-level key, a variable with `forcing`, a unit without a scale, `derived` without a scale, a constant without a unit, an intermediate named like a `params` entry: each is refused, the message naming the key or the name.
  - `test_unknown_versions_are_refused`: 0, 5 and `"4"` are refused, the message saying that versions 1 to 4 are read.
  - `test_a_save_writes_version_4`: a version-1 document saved writes `"schema_version": 4`, with variables without `forcing` and a bounds file without drive parameters. A version-3 document with a drive is saved with its entry point.
  - `test_a_model_with_a_drive_is_still_refused_by_inference`: a saved version-3 model with a drive registers, `user_model_has_forcing` is True and `is_sbi_user_model` is False. A version-4 model with an entry point gives the same.
  - `test_the_drive_width_follows_the_entry_points`: `n_force_channels` gives `n_vars` for a model without entry points and the entry-point count otherwise, and `UserPrior`'s screen runs with a zero drive that wide.
  - `test_the_builder_has_no_drive_boxes`: a variable's row holds its drift, noise and initial condition only, and the document it assembles is version 4, its variables carrying no `forcing`.
  - `test_the_builder_opens_a_model_that_uses_version_4_parts_read_only`: open a hand-written version-4 model with an intermediate (written under `MODELS_PATH` and removed in a `finally`). Validate and Save are disabled, the inputs are read-only, and the status line reads `"This model uses named intermediates, which the model builder cannot show yet. It is open read-only, so that a save cannot drop them."`. Pressing Save writes nothing, and `reset()` makes the form editable again. A version-3 file with a drive opens read-only too, naming entry points, and its bytes are unchanged.
  - `test_the_builder_opens_a_version_4_file_without_those_parts_for_editing`: it is editable, and its Save writes version 4.
  - `test_a_model_round_trips_through_the_builder_and_back`, updated: the document assembled is version 4, without `forcing`.
- [ ] **Step 2: Implement.** In `model_store`: `_normalize` becomes the normaliser to version 3, and `_check_schema`'s body becomes the version-3 check, with every sentence kept except the version's, which now names 1 to 4. Add `_check_version_4`, `to_version_4`, `version_4_parts`, `builder_view` and `compile_model`. Rewrite the module docstring for the version-4 schema and its history. In `registry`: `load_user_models` compiles through `compile_model`, and `user_model_has_forcing` reads `compiled.entry_points`. `UserPrior` takes `spec.compiled.n_drive_channels` for its two zero drives. In the builder: the per-variable drive boxes go (`_FORCE_KINDS`, `_FORCE_DEFAULTS`, the drive stack and its fields, `forcing_fields`, Validate's drive checks, the `forcing` help), along with the words saying a model eligible for inference has no forcing. `_assemble_doc` writes `SCHEMA_VERSION`, with variables `{name, drift, D, init}`. `load_existing` takes `builder_view`; when given a reason, it fills the fields from the document without detecting parameters, disables the inputs, Validate and Save, and shows the reason. `_save` and `_validate_clicked` do nothing while read-only, and `reset` restores the form. `forcing_value_problem` stays, for the version-3 check at load. The docstrings that describe a model's drive (`registry`'s module, `user_prior`'s, `forcing`'s) say "entry point" where they say "forcing".
- [ ] **Step 3: Run** `tests/test_user_models.py`, `tests/test_user_sbi.py -m "not slow"`, `tests/test_shell.py -k "model"`, `tests/test_applied_and_pending.py`, `tests/test_refusals.py`, `tests/test_nav_and_gating.py` and `tests/test_plans.py` (the importers, the monkeypatchers of `user_model_has_forcing`, and the key's tables). Expected: all pass. **Commit:** "The model file's version 4, read and migrated".
- [ ] **Step 4: The broad set** before the task's last code commit: `tests/test_user_models.py tests/test_user_sbi.py tests/test_tool.py tests/test_step_chain.py tests/test_settings_persistence.py tests/test_shell.py -m "not slow"`. Expected: all pass. **Commit** any fix as its own step.

### Task 3: Drives through today's simulation path

**Files:**
- Create: `core/drives.py`
- Modify: `core/Helpers/units.py` (the conversion into cell units)
- Test: `tests/test_drives.py`

**Interfaces:**
- Consumes: Task 1's `EntryPoint` and `CompiledUserModel`.
- Produces:
  - `Component`, a frozen dataclass: `entry: str`, `kind: str` (one of `forcing.FORCE_KINDS`), `settings: dict` (the names in `forcing.FORCING_PARAM_NAMES[kind]`, each a float or a `(batch,)` tensor in cell units), `sign: float = 1.0` (an exponential's).
  - `scale_source(entry: EntryPoint, rescale_idx: dict) -> str`: `"named"`, `"derived"` or `"default"`. It raises `Refusal(field="bounds")` for a named scale that the box declares neither by its name nor by every input of its derived expression; the sentence names the scale and the inputs.
  - `entry_scales(compiled, nd, nd_idx, rescale, rescale_idx, constants) -> Tensor`: `(batch, n_entries)`, in cell units.
  - `carrier(kind, settings, t_dim, sign=1.0) -> Tensor`: `(batch, T)`, in cell units, using today's four formulas in today's operation order (`core/forcing.py:181-205`).
  - `entry_drive(compiled, components, nd, nd_idx, rescale, rescale_idx, constants, t_dim) -> Tensor`: `(batch, n_drive_channels, T)`, non-dimensional. A component naming no entry point of the model raises `ValueError`, and a model without entry points takes no component.
  - `units.cell_unit(unit: str, tokens: tuple) -> str`, the units file's expression of `unit`'s dimension. Length, time and force come from the file's tokens, mass is force × time² / length, and temperature is kelvin. It raises `Refusal(field="units")` when the file cannot express the unit.
  - `units.to_cell(value: float, unit: str, tokens: tuple) -> float`.
  - `drives.component_in_cell_units(component, entry, tokens) -> Component`: the amplitude and offset in the entry point's unit (length per time for a default one), the frequency in Hz, onsets and time constants in s, and the phase in radians, all converted.
  - `drives.constants_in_cell_units(compiled, tokens) -> dict[str, float]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_each_carrier_is_todays_drive_formula`: for every kind, `carrier(...) / scale` equals `forcing.build_nondim_force_tensor` with the same settings and `f_scale` = scale, compared with `torch.equal`.
  - `test_the_box_chooses_each_entry_points_scale`: a box naming `f_scale` gives `"named"`; one naming `T` without `f_scale`, `"derived"`; a default entry point, `"default"`. A box naming neither gives a `Refusal` with `field == "bounds"`, raised before any tensor is built.
  - `test_a_drive_sums_its_components_and_divides_by_its_scale`: two components on `F` sum, an undriven entry point reads exactly 0, the derived scale equals `n*beta*k_B*T/x_scale` computed by hand, and the default scale equals `x_scale / t_scale`.
  - `test_physical_units_convert_into_the_cells_by_dimension`: with `("nm", "ms", "pN", "kHz")`, N to pN is 1e12, Hz to the cell's frequency 1e-3, s to ms 1e3, and m/s to nm/ms 1e6. `constants_in_cell_units` gives `k_B` equal to `SimConfig.k_b_cell` (`rtol` 1e-12). An `N` entry point with the tokens `("nm", "s")` gives `Refusal(field="units")`.
  - `test_a_drive_on_an_entry_point_reaches_the_simulator_through_the_record_clock`: a small typed model (`dx = -k*x + F`, noise `d0`) is driven by a `sin` through `pipeline.gen_obs` on a `clock.frame_clock`. Its trace equals that of the same model with no entry point, handed the same drive on its implicit channel, with the same seed, on the CPU, in float64 (`rtol` 1e-12).
- [ ] **Step 2: Implement** `core/drives.py` (torch and the helpers only, light like `core/forcing.py`) and the conversion in `core/Helpers/units.py`.
- [ ] **Step 3: Run** `tests/test_drives.py tests/test_user_models.py`. Expected: all pass. **Commit:** "Drives for a typed model's entry points".

### Task 4: `HairBundleGatingSpring3D`

**Files:**
- Create: `Resources/Models/HAIRBUNDLEGATINGSPRING3D.json` (the contract's example above, in full). Its `params` follow the model's order, each value taken from `Cells/nadrowski/master_spont.txt` and each `lo`/`hi` from `Bounds/nadrowski/master.txt`, every box linear. Its `rescale` is `{x_scale: 62.14, t_scale: 0.00373}`.
- Create: `Resources/Bounds/hairbundlegatingspring3d/master.txt`, `master_spont.txt` and `master_tier1.txt`, and `Resources/Cells/hairbundlegatingspring3d/master_spont.txt`, `master_spont_tier1.txt`, `master_entrained.txt` and `master_weak.txt`. These are the built-in's files of the same names, with their non-dimensional sections in the typed model's order and every other section unchanged.
- Create: `Resources/Units/hairbundlegatingspring3d/units.txt` (`# Units` / `nm ms pN kHz`).
- Test: `tests/test_typed_hair_bundle.py`

**Interfaces:**
- Consumes: Tasks 1 to 3.

- [ ] **Step 1: Write the failing tests.** Points are drawn uniformly in `master.txt`'s non-dimensional box, with `x` and `xa` in [−5, 5] and `c` in [0, 1], 4,096 of them, in float64, seeded:
  - `test_the_typed_model_loads_with_its_parts`: it registers under its name, with variables `x, xa, c`, the parameters in the order of call 2 and one entry point `F` (unit N, scale `f_scale`, the derived expression with input `T` in K). It has the constant `k_B`, state-dependent noise, no self-dependent noise, `admits_corrected_step`, and both generated steps built.
  - `test_its_input_files_are_the_built_ins_by_name`: each bounds file declares the built-in's boxes by name, its non-dimensional section in the model's order, and passes `run_guards._assert_user_model_in_sync`. Each cell gives the built-in's values by name. The units are `nm ms pN kHz`.
  - `test_its_drift_matches_the_built_in`: `UserModel.f` equals `NadrowskiModel.f` with the same parameters and a random drive value (`rtol` 1e-12, `atol` 1e-12).
  - `test_its_noise_squared_is_the_built_ins`: `g(x)**2`, which is 2D, equals the built-in's `g(x)**2` (`rtol` 1e-12).
  - `test_its_generated_steps_match_the_built_ins`: the plain and corrected TorchScript steps equal `_nadrowski_compiled_step` and `_nadrowski_compiled_corrected_step` (with `NadrowskiModel.compiled_params()`) on one fixed increment (`rtol` 1e-12 in float64, 1e-5 in float32).
  - `test_it_takes_the_corrected_step`: `Simulator.simulate` with a plan calls `Solver.heun` for it, on the CPU.
  - `test_its_drive_on_the_force_scale_box_is_the_built_ins`: at rows drawn in `master.txt`'s box, the `master_entrained` drive (amplitude 2, frequency 0.03164, phase 0, offset 0, in cell units), through `entry_drive` on a record clock's `drive_times`, equals `build_nondim_sin_force_tensor` with the built-in's forcing index and `sim_rescale_idx` (`torch.equal`).
  - `test_its_drive_on_the_temperature_box_is_the_built_ins`: the same on `master_tier1.txt`'s box, against `derived.to_sim_rescale` with `SimConfig.k_b_cell` (`rtol` 1e-12).
  - `test_a_short_run_matches_the_built_in`: through `pipeline.gen_obs` on the record clock at the `master_spont` cell, 8 rows of 0.2 s with the same initial conditions and seed, on the CPU in float64, spontaneous and with the `master_entrained` drive. The traces of `x` equal the built-in's (`rtol` 1e-8).
- [ ] **Step 2: Write the model file and the eight input files**, and run the tests. Expected: all pass. A failure is a finding: run superpowers:systematic-debugging before any edit, and never loosen a tolerance to pass.
- [ ] **Step 3: Run** `tests/test_typed_hair_bundle.py`, `tests/test_user_models.py`, `tests/test_user_sbi.py -m "not slow"` and `tests/test_tool.py`, which see a third shipped model now. Expected: all pass. **Commit** the files and the tests together: "The typed 3D hair-bundle model".

### Task 5: The checks on the card

**Files:**
- Create (workspace, untracked): `measurements/law_check.py`, `measurements/prior_check.py`, their logs, and `measurements/results.md`

- [ ] **Step 1: Write `law_check.py`.**
  - Sets: the `master_spont` cell, plus 7 seeded draws in `master.txt`'s non-dimensional box that the built-in's stability screen keeps. `x_scale` is 62.14 and `t_scale` 3.73.
  - Conditions: spontaneous; and the `master_entrained` drive on the `f_scale` box, at `f_scale` = 10.
  - Each model, condition and set gets 2,048 recordings of 10 s (10,000 frames), with independent seeds, through `pipeline.gen_obs` on the record clock on CUDA (the corrected step). Each model starts from its own initial-condition rule (`pipeline._training_inits`).
  - Per recording, of `x` in nm: the Welch power spectrum (1 s Hann segments, half overlapping), its log averaged in 24 log-spaced bands from 1 to 450 Hz; the quantiles 0.01, 0.05, 0.25, 0.5, 0.75, 0.95 and 0.99, the mean and the standard deviation; and, when driven, the response's amplitude and phase at the drive frequency.
  - Per statistic, `z = (mean_typed − mean_built-in) / sqrt(var_typed/R + var_built-in/R)`. **Pass:** every |z| < 4.5, about 650 statistics (a false alarm about 0.4 % of the time). Each band's relative difference in power is reported with its standard error.
  - A `--quick` mode runs one set, 32 recordings of 1 s, on the CPU.
- [ ] **Step 2: Write `prior_check.py`.**
  - Builds the built-in's prior twice (seeds 0 and 1) and the typed model's once (seed 0), at full size, with the arguments `orchestrator.build_prior` hands `pipeline.gen_prior` for the master box on the card. The typed prior is built as `UserPrior(spec).construct_prior(...)`, exactly as `gen_prior` would be, since `gen_prior` refuses a model with an entry point.
  - Draws 20,000 from each, and screens each set of draws by both models' stability screens: the built-in with its random initial conditions, the typed model with its declared ones, the plain step on the screen's grid, and a zero drive. It reports the share kept, with its binomial error.
  - Per parameter, it reports the Kolmogorov-Smirnov distance between the typed and the built-in's draws, against the distance between the built-in's two seeds.
  - **Pass:** each prior's draws kept by the other's screen within 1 point of its own screen's share, and every typed distance no larger than the larger of 1.5 × the built-in's seed-to-seed distance and 0.016 (the two-sample critical value at 1 %, 20,000 each).
  - A `--quick` mode builds small priors on the CPU.
- [ ] **Step 3: Run both in `--quick` mode** (CPU, a timeout of 10 minutes). Expected: exit 0, every statistic written.
- [ ] **Step 4: Run both at full size on the card**, one after the other, in the background with a timeout of an hour each and logged, with the card to themselves (no pytest).
- [ ] **Step 5: Record the numbers, pass or not**, in `results.md` and the ledger, with the commands that produced them. A failed check is a finding: run superpowers:systematic-debugging, then bring it to the owner before anything changes.

### Task 6: The guide pages

**Files:**
- Modify: `docs/guide/recordings.md`. "Model files" says what a version-4 file holds. In "Defining a model of your own", the builder's steps lose the drive, and a part on the model file's version 4 is added: the four additions, the units and scales, the migration, the drive a model without entry points keeps, that the builder writes version 4 and opens a model using its parts read-only, and the shipped typed model.
- Modify: `docs/guide/rules-and-traps.md` ("User-defined models": the guards of the new rules, each with its test).
- Modify: `docs/guide/architecture.md` (`core/Models/user_model.py`'s line; `core/drives.py` and `core/Helpers/units.py`; `core/forcing.py` without `build_user_force_tensor`; "Which rule" for a model whose noise is read through intermediates).
- Modify: `docs/guide/window.md` ("Supported models": the builder makes no model with a drive, and a model that declares an entry point, the typed 3D model among them, is listed and refused by inference).
- Modify: `docs/guide/testing.md` (the two new test files).

- [ ] **Step 1: Write the pages from the code as built.** No page cites the working record. Each page's commit stamp stays, since it marks a whole-page check.
- [ ] **Step 2: Run** `tests/test_docs.py tests/test_source_hygiene.py`. Expected: all pass. **Commit:** "The guide: the model file's version 4 and the typed 3D model".
- [ ] **Step 3: Read `CLAUDE.md` against the phase.** Any line it makes false goes to the owner with the exact lines. It is edited only on the owner's yes.

### Task 7: Random starts (added 25 November, on the owner's answer)

Task 5's law check failed at the three drawn sets where the bundle sits still and adapts slowly. There, the start of a recording still shows after the transient. The typed copy starts every training recording from its one declared point, and the built-in starts each at random. Started alike, the two agree (all 272 statistics). The owner chose: a model file may say that a variable's start is drawn at random for each recording, from a range. The typed copy takes the built-in's rule and the check runs again. A file that gives one start keeps it.

**Calls made without the owner, for this task:**
1. The form is `"init": {"draw": "whole", "lo": a, "hi": b}`: each a whole number from a to b inclusive, the built-in's rule.
2. A second form, `{"draw": "uniform", "lo": a, "hi": b}`, is for a model on a continuous scale.
3. Variables that share one form and range are drawn together, in variable order, in one call. That is how the built-in draws its positions, so under one numpy seed the typed copy's starts are the built-in's.
4. The one-row uses draw from `np.random.RandomState(0)`, as the built-in's do. These are the Fisher rotation and an observation with no cell.
5. The check's rerun builds the typed prior at seed 2, so that its sweep is independent of both built-in builds (a review note on Task 5: at seed 0 it shared the built-in's Sobol points).

**Files:**
- Modify:
  - `core/Helpers/model_store.py`: the version-4 check of a variable's `init`; `version_4_parts` names "random starts".
  - `core/SBI/Priors/user_prior.py`: the drawing.
  - `core/SBI/pipeline.py`: `_training_inits`.
  - `core/SBI/decorrelate.py`: `_default_inits`.
  - `core/orchestrator.py`: `_observation_inits`.
  - `Resources/Models/HAIRBUNDLEGATINGSPRING3D.json`: `x` and `xa` start `{"draw": "whole", "lo": 0, "hi": 9}`, and `c` starts at `0`.
  - `docs/guide/recordings.md`: a variable's start; the typed model now starts as the built-in does.
  - `docs/guide/rules-and-traps.md`: the guard, with its test.
- Test: `tests/test_user_models.py`, `tests/test_typed_hair_bundle.py`.

**Interfaces:**
- Consumes: Tasks 2 and 4.
- Produces:
  - **The form.** A version-4 variable's `init` is a finite number, as now, or one of the two forms above. A whole draw needs `lo` ≤ `hi`, both whole numbers. A uniform draw needs `lo` < `hi`, both finite. Anything else is refused when the file is read, and the sentence names the variable and the key. A version-1-to-3 file's `init` stays a number, checked as today.
  - **The builder.** `version_4_parts(doc4)` gives "random starts" when any variable draws one, so the builder opens the model read-only.
  - **`user_prior.drawn_inits(spec, n, rng) -> Tensor`** `(n, n_vars)`. A fixed start is broadcast. Random starts come from `rng`, numpy's global RNG or a `RandomState`, grouped as call 3 says.
  - **Where each start is drawn.** For a model with a random start, each place draws as the built-in's code does there:
    - training (`pipeline._training_inits`): per recording, from numpy's global RNG;
    - the prior's global sweep and local walk (`UserPrior._global_map`, `_local_map`): per batch, from numpy's global RNG, as `nadrowski_prior` does;
    - the Fisher rotation (`decorrelate._default_inits`) and an observation with no cell (`orchestrator._observation_inits`): one row from `RandomState(0)`.

    A model whose starts are all fixed computes exactly what it computes today in every place.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_variable_may_start_at_random_from_a_range`: the three forms load. Each of these is refused, and each sentence names the variable: `lo` > `hi`; a whole draw with a bound that is not whole; a uniform draw with `lo` = `hi`; an unknown `draw`; a missing `hi`; a bound that is not finite; an unknown key.
  - `test_a_random_start_opens_the_builder_read_only`: `version_4_parts` names "random starts", and `builder_view`'s sentence carries it.
  - `test_the_typed_copy_starts_as_the_built_in_does`:
    - Under one numpy seed, `_training_inits` for the typed copy and for the built-in at run size 4,096 are equal (`torch.equal`).
    - So are `decorrelate._default_inits` and `orchestrator._observation_inits` with no cell.
    - The prior's sweep and walk hand the simulator starts drawn anew for each batch: `x` and `xa` whole numbers from 0 to 9, and `c` 0.
  - `test_a_fixed_start_is_unchanged`: for SHM and a version-3 file, each of the four places gives the declared start, bit for bit as before.
  - `test_the_typed_model_loads_with_its_parts` is updated for the new start.
- [ ] **Step 2: Implement**, and run `tests/test_user_models.py tests/test_typed_hair_bundle.py tests/test_user_sbi.py tests/test_source_hygiene.py tests/test_docs.py -m "not slow"`. Expected: all pass. **Commit** the code, the tests and the model file together: "A model's variable may start at random". Then commit the two guide pages: "The guide: random starts".
- [ ] **Step 3: The checks again, on the card.**
  - Task 5's `law_check.py` at full size, unchanged.
  - `prior_check.py` with the typed prior built at seed 2.
  - Each runs in the background, logged, with the card to itself and under an hour, on the committed model file.
  - The numbers are appended to `results.md`. The pass rules are Task 5's.
  - A failed check is brought to the owner before anything changes.

### The phase's end

- [ ] **The three-reader review** of the whole phase (`git diff a8f9071c..HEAD`, the workspace's `results.md` beside it), then one fix wave and its re-read, through superpowers:requesting-code-review and superpowers:receiving-code-review.
- [ ] **The gates**, each command's result read and named (superpowers:verification-before-completion):
  - The quiet fast gate in one process: `.\.venv\Scripts\python.exe -m pytest -m "not slow"`, in the background, logged.
  - The card smoke gate, its five command lines and run 5's drill, exactly as `docs/guide/testing.md` gives them, with `$LASTEXITCODE` read after each.
  - The slow set, `pytest -m slow`, only if `git diff --stat a8f9071c..HEAD` touches code its three tests run; the decision is recorded with the diff.
  - The diagnostic card is not run: nothing under `core/diagnostics` changes.
  - New times of record go in `docs/guide/testing.md` and STATE's gate table together.
- [ ] **STATE** updated; the memory updated. The owner's report covers what landed, the checks' numbers with their commands, the gates and their times, the calls made without the owner, and what is left for the owner. Offer the phase-1 prompt.
