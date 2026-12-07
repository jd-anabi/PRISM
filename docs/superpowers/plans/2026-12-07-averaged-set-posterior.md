# An averaged set posterior — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python -m core sets average` combines two or more set trainings of one design into one saved posterior that
draws from each member in turn, read by name by `sets sbc`, `sets ppc`, `sets step` and `sets infer`; then the verdict's
runs judge it by the unchanged pass rule.

**Architecture:** A new module `core/SBI/set_average.py` writes the averaged record (kind `posterior`, mode `sets`, its
members named in its body and as its parents) and reads it back as a `LoadedSetPosterior` whose `encoder` concatenates
its members' representations and whose `estimator` is an equal mixture of its members' flows, in the first member's
z-scored coordinates. `set_records.load_set_posterior` hands an averaged record to it; every check then reads the
averaged posterior as it reads one. Nothing a member's training is held to is edited.

**Tech Stack:** Python 3.12, torch 2.9 (the repository's `.venv`), the set path's flows (`hybrid_training.build_flow`),
pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-averaged-set-posterior-design.md` (approved by the owner 2026-12-07).

## Global Constraints

- Until the deletions, nothing a user can run today computes anything different; an existing set posterior loads and
  computes bit for bit as before.
- Not edited: `core/Solvers/sdeint.py`, `core/Simulator/`, `fit_state.FIT_CODE`/`FIT_CONSTANTS`, anything
  `set_fit_state.SET_FIT_CODE` names (among them `core/SBI/set_encoder.py` whole, `set_records.build_networks`,
  `set_rounds.designs_at`, `set_inference.condition_of`, the trainer's listed functions), `CLAUDE.md`, the dependency
  files. The controller's two checks print SAME before every commit.
- Every knob is an argument; no stage mutates the configuration it is handed; every pre-spend refusal is a
  `core.refusals.Refusal` with a field key. Every refusal here is under `posterior` (no new key: the registry's count
  stays 115).
- Nothing shippable (`core/`, `tests/`, `docs/guide/`) cites the spec, the plan, STATE, a task, a ruling or "stage 2";
  reasons in words (`tests/test_source_hygiene.py`).
- At most 8 members (`MAX_MEMBERS = 8`); at least 2.
- Each draw comes from one member chosen at random with equal chance (iid), so a correct averaged posterior gives
  evenly spread ranks; the density is the members' densities averaged.
- Interpreter `.venv\Scripts\python.exe` in PowerShell, `KMP_DUPLICATE_LIB_OK=TRUE`; one pytest process at a time; no
  source edit while a suite runs; a foreground torch check as a script under a timeout; nothing under the real
  `Artifacts/` or `Resources/`; free card memory read with `nvidia-smi`.
- Commits on local `main`, short, ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Members z-scored differently (they are: the z-scoring is drawn per seed): draws and densities must land in the first
   member's coordinates exactly; the first member's draws untouched, bit for bit.
2. A member deleted, replaced or retrained under the same name after averaging: the average refuses to load, naming the
   member; the store refuses to delete a member while an average names it.
3. A narrowed member, an averaged member, a member named twice, one member, more than 8, members of different designs:
   each refused before anything is written, under the posterior.
4. Memory: every batch is read by every member's encoder: the record's batch sizes are the members' least divided by
   the count of members, so an average of three fits where one did.
5. The same seed gives the same draws (the member choice comes from the generator the check seeds), and an inference
   with an average writes an observation whose width is the sum of the members' widths, which `ppc --observation` reads.

---

### Task 1: The averaged set posterior

**Files:**
- Create: `core/SBI/set_average.py`, `tests/test_set_average.py`
- Modify: `core/SBI/set_records.py` (`LoadedSetPosterior` gains `members`; `load_set_posterior` hands an averaged record
  to `set_average`), `core/SBI/set_inference.py` (`in_distribution` reads an average member by member),
  `core/SBI/set_checks.py` (`input_use_sets` refuses an average), `core/SBI/set_rounds.py` (`round_sets` refuses an
  averaged parent), `core/artifacts/store.py` (`_PARENT_KEYS["posterior"]` gains `member_1` to `member_8`),
  `core/tool/sets.py` (the `average` mode), `docs/guide/command-line.md`, `docs/guide/science.md`,
  `docs/guide/testing.md`, `docs/guide/architecture.md`

**Interfaces:**
- Produces: `set_average.MAX_MEMBERS = 8`; `set_average.average_sets(cfg, posteriors: Sequence[str], *, name: str = "",
  note: str = "", if_name_taken: str = "refuse", store=None) -> LoadedSetPosterior` (a public stage, wrapped as
  `calibrate_sets` is); `set_average.read_averaged(store, cfg, manifest, refuse) -> LoadedSetPosterior`;
  `set_average.AveragedEncoder(members: Sequence[SetEncoder])` and `set_average.AveragedFlow(estimators, widths,
  theta_means, theta_stds)` (torch modules); `LoadedSetPosterior.members: tuple = ()` (the members, each a
  `LoadedSetPosterior`; empty for a posterior of one training). The tool: `python -m core sets average --model M
  --bounds B --posterior A --posterior B [--posterior C ...] [--name N] [--note T]`.

**The record** (kind `posterior`, the store's body keys): `mode` `"sets"`; `conditioning` the members' (all equal, or
refused); `transform` the first member's (its `theta_mean`/`theta_std` are the average's coordinates); `amortized`
True; `truncation` None; `training` = `{"averaged": {"members": [{"id", "name", "set_posterior.pt": its sha256,
"theta_mean", "theta_std"}, ...]}}` plus every key of the members' `training` a check reads for sizing
(`batch_frames`, `call_frames` and any other the checks read), each the least of the members' divided by the count of
members, floored. Parents: `prior` (the members' one prior, or refused) and `member_1` ... `member_K` in the order
given; fingerprints the first member's. No file of states of its own (if the store needs one payload, `averaged.json`
holding the members' list).

- [ ] **Step 1: Write the failing tests** in `tests/test_set_average.py`, on two or three tiny set posteriors written
  as `tests/test_set_rounds.py::_written` writes them, with different `theta_mean`/`theta_std` and different network
  seeds, in a store of their own (processor unless marked):
  - `test_an_average_is_written_with_its_members_as_parents_and_read_back_by_name`: parents `member_1`, `member_2` in
    order, `prior`; body `training.averaged.members` ids and digests; `training["batch_frames"]` the members' least
    divided by their count, floored (members written with `2 ** 17` and `2 ** 18`: `2 ** 16` for two);
    `load_set_posterior(store, cfg, "avg").members` are the members by id.
  - `test_an_inference_with_an_average_writes_an_observation_the_predictive_check_reads`: `infer_sets` with an average
    of two (recordings as `tests/test_set_inference.py` gives them) writes an observation of width the sum of the
    members' widths, its parent the average; `load_set_observation` reads it back.
  - `test_the_first_members_draws_are_untouched`: with the member index forced to 0 everywhere (a patched
    `torch.randint`), `AveragedFlow.sample` equals the first member's `sample` bit for bit under the same seed.
  - `test_another_members_draws_land_in_the_first_members_coordinates`: forced index 1: each draw times the first
    member's `theta_std` plus its `theta_mean` equals the second member's draw times its own plus its own (float32
    tolerance `1e-5` relative).
  - `test_each_draw_picks_its_member_with_equal_chance`: 3 members, 30,000 draws at one condition: each member's share
    within 4 binomial errors of 1/3; the same seed gives the same draws twice.
  - `test_the_density_is_the_members_densities_averaged`: `AveragedFlow.loss(theta, condition)` equals
    `-(logsumexp_k(-loss_k(z_k, c_k) + sum(log(std_1 / std_k))) - log K)`, `z_k = (theta * std_1 + mean_1 -
    mean_k) / std_k`, computed by hand in float64 (tolerance `1e-4`).
  - `test_the_encoder_reads_each_member_and_joins_them`: `AveragedEncoder(batch, tags)` returns the members'
    representations concatenated in order (width the sum) and the first member's finite mask.
  - `test_a_recording_is_outside_when_any_member_says_so`: `set_inference.in_distribution` of an average where only the
    second member's range excludes a number flags that recording; none flagged when no member does.
  - One test a refusal, each `Refusal` with `field == "posterior"`, nothing written (the store's posterior list
    unchanged): one member; more than `MAX_MEMBERS`; a member named twice (by name and by id); a narrowed member (refused
    from its record, before its files are read); an averaged member; members of another experiment, statistic set or
    encoder shape; members of different priors; `input_use_sets` given an average; `round_sets` given an averaged
    parent; loading an average whose member was deleted from the store's folder by hand, and one whose member's
    `set_posterior.pt` changed (the digest), each naming the member.
  - `test_a_member_cannot_be_deleted_while_an_average_names_it`: the store's removal of a member refuses, naming the
    average (`core/artifacts/store.py`'s children check through `_PARENT_KEYS`).
  - `test_sets_average_from_the_command_line`: `python -m core sets average` through the tool's entry (as
    `tests/test_tool.py` drives the `sets` family) writes the record; each refusal above names `--posterior` (the
    tool's field table).
  - `test_an_existing_posterior_loads_as_before`: a one-training posterior's `LoadedSetPosterior.members == ()`, its
    draws and density unchanged bit for bit under a seed.
  - `@pytest.mark.gpu` `test_an_average_is_calibrated_and_checked_on_the_card`: two tiny trained posteriors (the smallest
    training the set card tests already use), averaged, then `calibrate_sets` and `predictive_check_sets` at a tiny
    design with small counts write records whose parent is the average.

- [ ] **Step 2: Run them to see them fail**

  Run: `& .\.venv\Scripts\python.exe -m pytest tests/test_set_average.py -q -p no:cacheprovider`
  Expected: errors on importing `core.SBI.set_average`.

- [ ] **Step 3: Implement `core/SBI/set_average.py`** with a module account (what an average is, its record, its
  reading, its draws and density, what it refuses), and:
  - `AveragedFlow.sample(sample_shape, condition)`: each member draws `sample_shape` given its slice of `condition`
    (the slices by the members' widths, in order); a member other than the first converted to the first member's
    coordinates in float64 and back to the draws' dtype; then one index a draw and a row from `torch.randint(K, ...,
    device=condition.device)` on the default generator (after the members' draws), picking each draw's member. Its
    `loss` and `log_prob` as the density test gives them.
  - `AveragedEncoder.forward(batch, tags, *, replaced=None)`: `replaced` not None is a `ValueError` (input use is
    refused before it); attributes the checks and the inference read (`learned`, `width` the sum, `element_width`,
    `parts` absent) from the members, all equal or summed.
  - `average_sets` loads each member's manifest first (refusing a narrowed or averaged one, or one past
    `MAX_MEMBERS`, before any file), then each member through `load_set_posterior`, checks they agree, and writes.
  - `read_averaged` loads each member by id through `load_set_posterior`, refuses a missing or changed one, and
    returns the averaged `LoadedSetPosterior` (`spread` the first member's when every member holds one, else None;
    `family`, `sets`, `experiment`, `theta_mean`, `theta_std` the first member's).

- [ ] **Step 4: Wire it in**: `load_set_posterior` hands a record whose `training` holds `averaged` to
  `set_average.read_averaged` (imported at its use, as `set_rounds` is), after the mode and model checks;
  `in_distribution` given an average reads each member and keeps, per recording, the first member's reading that lies
  outside, else the first member's; the two refusals in `input_use_sets` and `round_sets`, before any spend; the
  store's parent keys; the tool's `average` mode (`--posterior` given once a member, `action="append"`, required) and
  its handler.

- [ ] **Step 5: Run the tests to see them pass**, then the suites edited and their importers: `tests/test_set_average.py
  tests/test_set_records.py tests/test_set_inference.py tests/test_set_checks.py tests/test_set_rounds.py
  tests/test_set_calibration.py tests/test_set_predictive.py tests/test_artifact_store.py tests/test_tool.py
  tests/test_refusals.py tests/test_source_hygiene.py` (those that exist), one process, logged in the workspace.
  Expected: all pass; the registry's count 115.

- [ ] **Step 6: The guide**: `command-line.md` (the `sets average` section, its refusals, the `sets` family's list, the
  Ctrl-C list if it applies), `science.md` (why averaging: single trainings come out over-sure in their tails; the
  mixture; why each draw's member is chosen at random), `architecture.md` (the parent keys `member_1` to `member_8`),
  `testing.md` (the new suite, its card test, the card-test counts). "Checked against commit" lines unchanged.

- [ ] **Step 7: The broad set once**, before the last code commit: `-m "not slow"` over the suites the change reaches,
  one process, logged. Then commit (one commit for the code and tests, one for the guide, or one in all):

```bash
git add core/SBI/set_average.py core/SBI/set_records.py core/SBI/set_inference.py core/SBI/set_checks.py core/SBI/set_rounds.py core/artifacts/store.py core/tool/sets.py tests/test_set_average.py docs/guide/
git commit -m "An averaged set posterior: several trainings drawn from in turn, read by name"
```

---

## The verdict's runs (the controller's, after the task's review; not a builder's task)

From the command line, the scratch store `.superpowers/sdd/2026-12-03-sets-stage-2/dev-store`,
`PRISM_VRAM_CEILING_GIB=6`, each run alone on the card, logged as Task 8b's were (`t9-*.txt`), the controller's two
checks before and after, the head clean throughout. `…` is `--model HAIRBUNDLEGATINGSPRING3D --bounds
Resources/Models/nadrowski/bounds/master_tier1.txt`.

1. `sets average … --posterior dev_long_seed1 --posterior dev_long_seed2 --posterior dev_long_seed3 --name
   dev_long_avg`; then `sets sbc --posterior dev_long_avg … --seed 1 --design D` and `sets ppc` likewise for D in
   `spontaneous-pair`, `bench`, `largest` (largest last), and `sets step … --seed 1 --design bench`. JUDGED by the pass
   rule. Seed 1 draws the same truths as `dev_long_seed1`'s own checks (the first member's coordinates), so each
   figure sits beside that member's.
2. The same for `dev_seed1`, `dev_seed2`, `dev_seed3` as `dev_hour_avg`: REPORTED (does averaging rescue an hour's
   training?).
3. On a pass of 1: three trainings `sets train … --prior dev_prior --experiment development --seed N --pass-rows 32768
   --validation-rows 4096 --budget-minutes 360 --name dev_long_seedN`, N = 4, 5, 6 (about 18 hours), each member's
   `sets sbc` at the three designs (reported), then `dev_long_avg456` and run 1's checks with `--seed 4`, JUDGED. A miss
   at 1 or 3 goes to the owner before anything else.
4. The verdict, `task-9-verdict.md`, in `task-8b-verdict.md`'s form; then the gates on the final head.
