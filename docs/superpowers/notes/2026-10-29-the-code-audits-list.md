# The code audit's list, as gathered at stage 3's exit (2026-10-29)

**BUILT.** The code audit of 17 to 21 November 2026 built this list, in the 75 commits `b245f20b..e74cb692`, with every
gate of record green on the final code `f810224e`. Each item's fate is in the audit's sorted table and its last review's
sorting, `.superpowers/sdd/2026-11-17-code-audit/reviews/sorted-table.md` and `reviews/final-review-sorting.md`
(gitignored):
- 139 closed, 11 of them with a named remainder;
- 102 left with their reasons: 81 told to the owner, 20 carried to the last stage, 1 dropped;
- 9 taken off.

What the owner was told at the exit is `.superpowers/sdd/2026-11-17-code-audit/exit/for-the-owner.md`. The list stays
below as it was gathered.

Two parts. First, the list gathered on 28 October 2026 from every place it was recorded: 134 items, each as
recorded and not checked against the code (its own head says how it was gathered). Second, what the exit's small
tasks (A, B and C, and A's two fix rounds) and the exit's documents added on 29 October, each with where it was
ruled. `docs/STATE.md` points here; the audit reads both parts.

---

The code audit's list, gathered into one from every place it was recorded, each item as recorded (nothing here was checked against the code; lines move).
Gathered Wed 28 Oct 2026, 14:26 PDT (clock read with `date`), by one reader (sonnet, read only), from STATE, the ledger, the three stages' last-review sortings, the fit-saving records and the design's part 5.
Count: 134 items (engine 66, window 38, tests 28, launchers and documents 2), 9 taken off, 8 pointers I could not follow.

## Key to the sources

- `STATE:N` is `docs/STATE.md` line N as read on 28 Oct 2026 (the paragraph's date follows). The stage sortings cite older line numbers of STATE; I give today's.
- `Ledger:N` is `.superpowers/sdd/2026-10-06-window-redesign/progress.md` line N ("Engine changes landed" is its section at about lines 1612-1628).
- `Sort3 A#` is `stage-3/reviews/stage-3-final-review-sorting.md` section 5 (head `bb560ba`, 28 Oct); `Sort2 <row>` is `stage-2/reviews/stage-2-final-review-sorting.md` (head `d8b68a1`, 20 Oct); `Sort1 <row>` is `stage-1/reviews/stage-1-final-review-sorting.md` section 5 (13 Oct).
- `Design §5` and `Design 12.7 #N` are `docs/superpowers/specs/2026-10-05-window-redesign-design.md` lines 340-381 and `.../2026-10-05-window-redesign-design/12-findings.md` section 12.7 (5-6 Oct; "part 5 of the design").
- `FS-one`, `FS-two`, `FS-three` are `.superpowers/sdd/2026-10-06-window-redesign/fit-saving/reviews/last-review-one.md`, `-two.md`, `-three.md` (22 Oct).
- A line given as `file:N` is as recorded in the source on the date named; I did not look at the code.
- An edit inside `fit_state.FIT_CODE` (`core/SBI/fit_state.py:85-103`: `train_nn`, `restore_trainer`, `EmbeddedNet`, `ChiSetEncoder`, `build_embedding_net` and the rest, even a comment) makes every kept training unresumable (FS-one M-5, the guide's trap line). Items in `core/SBI/train.py` and `core/SBI/fit_state.py` may fall inside it; the sources do not say which, so check before editing. One item is recorded as inside it and marked [FIT_CODE].
- Items whose sources disagree about their fate say so in the item. Nothing is decided here.

# The engine (`core/` outside `core/gui/`, and the command-line tool)

## A register of engine changes the audit should read (not a fault)

1. **Engine changes made during the redesign, registered "for the code audit".** Fit-saving stage (21-22 Oct): the new `core/SBI/fit_state.py` (`FitSession`, `KeptFit`, `kept_fits`, `matching_kept_fits`, the operating-system lock, the identity's digests), `core/SBI/train.py` split into `build_trainer`, `prepare_fit` and `run_fit` with a wrapper on sbi 0.26.1's per-pass summary, `previous=` on `core/Helpers/file_manager.py`'s atomic writer, the `fit` record kind (`Artifacts/fits/`, `write_fit_manifest`), `build_posterior(save_fit=, resume_fit=)` and `tsnpe_round(...)`, `ArtifactStore._entries` listing an undecodable manifest as unreadable, the tool's `--resume-fit`, `fit_state.remember_loaded_code()` as the last statement of `core/orchestrator.py`, `core.SBI.reparam.KeptInverse` (`05c0123`). Stage 1: E12 (`core/Helpers/plot_colours.py` and 50 colour arguments in `core/Helpers/visualizers.py`, `core/FDT/plots.py`, `core/FDT/compare.py`, `core/FDT/cross_validation_plots.py`, `core/Reduction/plots.py`, `core/diagnostics/identifiability.py`, `core/diagnostics/probes.py`; `d23aa84`, 8 Oct; the three files of `core/FDT` and the one of `core/Reduction` named here were removed with the effective temperature and the Reduction map on 2026-11-12). Stage 3 (23-28 Oct): E1, the kept training's note, E7, E10, E6's two refusals, E9, E3's engine half (`core/diagnostics/card.py`), the named code held by a standing test, the kept epoch's record, one comment in `core/SBI/pipeline.py`, the owner's provenance edit (`bc4f43e`), a docstring in `core/diagnostics/rng.py` (`36ee51a`). Each item's own audit note is listed separately below; this entry only says the changes exist. Source: STATE:582-607, :626-649 (21 Oct), :539-549 (22 Oct), :395-396 (23 Oct); Ledger "Engine changes landed" (about lines 1612-1628); Ledger:1615-1625.

## core/artifacts/

2. **A Windows console can still flash for one record.** The owner's "no window" flag (departure 121, `bc4f43e`) is on the two `subprocess.run` calls of `core/artifacts/provenance.py`; Python's own `platform.release()` may fall back to running `ver` through a shell when WMI fails. Windows only, a flag, nothing computed; "not seen". Where: `core/artifacts/provenance.py` (calls at `:16`, `:122` as recorded by Task 14 seat two on 27 Oct); the fallback is inside Python. Source: STATE:187-190 (28 Oct); Ledger "Engine changes landed" (provenance entry, written 28 Oct); Sort3 A16; `stage-3/exit/rulings-for-the-owner.md:86-88`.
3. **No lock or in-use check between programs in the store.** Delete, set a note and clear leftovers can run under a live run; since the one-PRISM rule the other program is the command line. Where: `core/artifacts/store.py:52-58`, `:918-947`, `:1024-1034` (as recorded 5-6 Oct). Source: Design §5 item 7; Design 12.7 #7 (W182, remainders of W007, W137, W031).
4. **A kept training's delete checks `running`, then removes.** Two processes in the same instant can race. Cure sketched: take a `FitLock` for the removal and refuse when it is not taken (about 8 lines). Where: `core/artifacts/store.py:962-986` (check `:967`, removal `:986`; 22 Oct). Source: STATE:567 (22 Oct); FS-two (Task 3 seat three M-4); FS-one D38.
5. **A failed final write leaves a trained network in a folder with no record.** Clearing leftovers would remove it. Where: `core/artifacts/store.py:482` (5 Oct). Source: Design §5 item 6; Design 12.7 #6 (W011).
6. **An unreadable simulation-set record is rewritten as if new.** `write_simulation_manifest` writes a fresh manifest when the old one cannot be read, so the set loses its name and note; it also keeps a "write-over" fallback (cure sketched by FS-three: the same read-or-refuse shape as `write_fit_manifest`, about 10 lines). Where: `core/artifacts/store.py:1570-1588` (5 Oct), `:1616` (22 Oct), `:1697-1734` (23 Oct). Source: Design 12.7 #9 (W160); `stage-3/briefs/task-04-brief.md:392` ("for the code audit"); FS-three (Task 3 fix re-read 2: CARRY to the audit); FS-one D41. FS-two called the same note (Task 3 fix re-read note 2) DROP, "on purpose, not this stage's".
7. **Reusing a complete simulation set replaces its recorded generation time.** Where: `core/artifacts/store.py:1576-1577` (5 Oct). Source: Design 12.7 #10 (W186).
8. **A posterior's id and date are those of its end; its durations cover the last process only.** Where: `core/artifacts/store.py:846-850` (5 Oct). Source: Design 12.7 #11 (W136).
9. **A simulation set's key knows nothing of the code or of a user model's equations.** Where: `core/artifacts/identity.py:87-122` (`:89` holds the name only), `core/artifacts/provenance.py:22-30`, `core/artifacts/store.py:1584` (5 Oct). Source: Design §5 item 5; Design 12.7 #5 and part 11 §11.10 (W191, W037).
10. **The prior is not checked against the whole bounds file inside the engine.** Beside it: the engine's posterior load takes no prior (W091), and the command line's comment claims a pairing check that is not made (W159). Where: `core/artifacts/store.py:1275-1291`, `:1297-1300`, `:1302`; `core/orchestrator.py:1006-1024`; `core/tool/config_args.py:351-353` (5 Oct). Source: Design §5 item 4; Design 12.7 #4 (W138, W091, W159).
11. **The load-check audit.** Recorded but never compared when a record loads: a posterior's and an observation's `feature_set_version` and `summary_flags` (only a width change is caught); an observation's box, chi drive, band and lock-in ceiling; a posterior's and an observation's time grid and units-file hash. Two constants, `CHI_MIN_CYCLES` and `CHI_K_MIN_TRAIN`, are in no record a load compares and not in `SimulationIdentity`, so a retrain after changing either reuses a cache simulated under the old value. STATE: "Settle this before any post-retrain change to `core/config.py` or to the features". Where: `core/artifacts/store.py`, `core/artifacts/identity.py`; the keys are also listed in `docs/guide/architecture.md`'s "The artifact store" (per CLAUDE.md). Source: STATE:2655-2666 and :2713-2717 ("Owed" item 7's open list, piece 6); STATE:2110-2112; the stage-3 last review's re-read pairs it with the audit's list (`stage-3/reviews/stage-3-final-fix-reread.md:50-53`). This is the open list's item, named here because three records tie it to the audit. Stage 5, Task 13 (13 Nov 2026): the window's chain of loads now loads an observation too (`TSNPEPanel.load_observation`, `ArtifactStore.load_observation` as a loads-only run, after the posterior's link) for Home's "Continue with these", a round's Resume and its "Continue from batch N"; that load meets exactly the checks `load_observation` makes today, the unchecked keys above included, so the item stands as written.

## core/config.py

12. **The four engine additions the owner listed for the audit (U21).** E8 (one path line in `core/config.py` naming the plans folder), E9, E10, and the setting names E4 and E5 add to the engine's list. E9 and E10 landed on 23 Oct (their own audit notes are the "renamed kept training" and "figure that fails while drawn" items below); the Ledger's "Engine changes landed" says none of the others landed in stage 3. Where: `core/config.py:181-184`, `core/artifacts/store.py:1582`, `core/orchestrator.py:1429-1431` (as recorded 5 Oct). Source: Design §5 item 19; Design 12.7 #19 (W130 for E9, W192 for E10).

## core/diagnostics/ and the smoke command

13. **Each record the `smoke` command writes carries every line since the card test began in its `log.txt`.** A consequence of making the card test one public step (`card_test`). Also: a failing stage's traceback frames and the place the judgement warnings name changed (`core/diagnostics/card.py` in place of `core/tool/smoke.py`). Where: `core/diagnostics/card.py`, `core/tool/smoke.py`. Source: STATE:397-398 (23 Oct); Ledger "Engine changes landed" (E3's engine half); Ledger:1237 (11); Sort3 A4.
14. **The repeated calibration reports nothing and cannot be stopped during its rank step.** Where: `core/diagnostics/sbc.py:172` (5 Oct). Source: Design §5 item 12; Design 12.7 #12 (W095).

## core/FDT/

15. ~~**An Effective temperature run stopped after its first checks is marked complete.**~~ Removed with the effective temperature on 2026-11-12: the code it concerns is gone. Where: `core/FDT/fdt_pipeline.py:316`, `:348-349` (5 Oct). Source: Design §5 item 15; Design 12.7 #15 (W070).
16. ~~**On the command line the repeats' first colour stays matplotlib's own blue.**~~ Removed with the effective temperature on 2026-11-12: the code it concerns is gone. In the figure that compares an FDT ratio across repeats, the window's cycle skips the mean's blue; from the command line matplotlib's own cycle stands, its first colour (#1f77b4) near the mean's blue. Where: `core/FDT/compare.py` (the one colour change of Task 19q; no line recorded). Source: STATE:1109-1111 (14 Oct); STATE:780-781 (21 Oct); Ledger:737; Ledger:1043.
17. ~~**"Latent cycle keys" of the repeats' colours.**~~ Removed with the effective temperature on 2026-11-12: the code it concerns is gone. `ax.set_prop_cycle(color=others)` would drop the other keys of a settings cycle that held more than colours and the blue; the window's and matplotlib's cycles are colour-only, so nothing shows today. Where: `core/FDT/compare.py:613-614` (14 Oct). Source: `stage-1/reviews/task-19q-review-one.md:134` (item 5); STATE:779-780; Ledger:1043.

## core/Helpers/

18. **`retries <= 0` writes nothing.** The atomic writer loops `for attempt in range(retries)`; cure sketched: `range(max(1, retries))` or refuse `retries < 1`; no caller passes it. Where: `core/Helpers/file_manager.py:22` (22 Oct). Source: FS-two (Task 1 seat two M2, and its "carried Minors" list). FS-one (D6) fated the same row DR ("no caller passes `retries`; pre-existing").
19. **Every engine figure with math text shares matplotlib's one math-text parser with any other thread that draws.** Corner's titles, `core/Helpers/labels.py`'s `$sym$ (unit)` labels, the check figures' `$|z|$`, `$t$ (s)`, `$\pi/2$`, the power spectrum's log axes; the parser has no lock, and a probe made both threads raise in most draws (13,563 plain-text draws on linear axes ran clean). The pop-out window's draws on the window's thread were only run in a biased probe: "not established either way". Where: the figure code named; no line recorded. Source: STATE:449-450 (23 Oct); Ledger:1211 (a); Ledger:1186; Sort3 A1; `stage-3/plan-drafts/probes-report.md:56-62`.
20. **A figure that fails while drawn may stay open until the process ends (E10).** `ArtifactWriter.fig_sink(forward=None, *, optional=False)` and `ArtifactWriter.figure_lost`: a figure saved whole whose forward to the window fails stays with the posterior (departure 115), and the failed figure's window may stay open. Where: `ArtifactWriter` (file not named in the entry), `build_posterior`. Source: Ledger "Engine changes landed" (E10 entry, `c7384ff`, 23 Oct).

## core/orchestrator.py

21. **`build_posterior` rebinds its own parameter `note`.** `note = session.kept_note()` inside the two `except` handlers, where `note` is the record's note text; harmless today (each handler re-raises at once), a trap for a line added there. Cure: a rename, `kept = session.kept_note()`. Where: `core/orchestrator.py:1754`, `:1772` (28 Oct). Source: STATE:180 (28 Oct); `stage-3/reviews/stage-3-final-review-product.md` M4; Ledger:1590; `stage-3/briefs/stage-3-final-fix-rulings.md:105`.
22. **The training stage reads the prior before its load branch.** A load with no prior is a crash, not a refusal. Where: `core/orchestrator.py:902` (5 Oct). Source: Design §5 item 14; Design 12.7 #14 (remainders of W090, W147).
23. **A training with the rotation off logs no line saying so.** Where: `core/orchestrator.py:1255-1256` (5 Oct). Source: Design §5 item 16; Design 12.7 #16 (W142's remainder).
24. **A calibration on a round just trained records an empty list of consents.** Where: `core/orchestrator.py:1488` (5 Oct). Source: Design §5 item 17; Design 12.7 #17 (no finding; the first note's 2D and lead 15).
25. **`fisher_spread` is null on a posterior trained from a resumed simulation cache.** As before the fit-saving stage (also at `bd0b30a^`): the resume branch sets the eigenvalues and logs the stored spread but leaves `_spread` None, so every resumed fit records null where an uninterrupted one would record e.g. 4.67e+17. FS-two's cure sketch: set `_spread` from the stored eigenvalues under the same finiteness rule; "this changes the existing resume, so the owner decides". Where: `core/orchestrator.py:982`, `:1400`, `:1692`, resume branch `:1357-1386` (21 Oct). Source: STATE:564, :611 (22 and 21 Oct); FS-one (D83); `fit-saving/reviews/task-06-review-two.md:240-250`; Ledger:1139; `fit-saving/exit/rulings-for-the-owner.md` (the Part C line about `fisher_spread`, "for the code audit", about line 163).
26. **The resume refusal for the observation mode names no flag.** It says "the simulation set's 'mode'" and ends `(--resume-fit)`, though the flag that answers it is `--chi` or `--no-chi`; the mode has no registered field key; it costs one refused attempt, nothing spent. Where: `core/orchestrator.py` (`_FIT_FIELD`, `_SETTING_WORDS`; no line recorded). Source: STATE:566 (22 Oct); FS-two N3 ("CARRY to the code audit"); Ledger:1148.
27. **A narrowing round's kept training resumed through `train` dumps the region.** Cure sketched: refuse first when `kept.region is not None and truncation is None` (3 lines and a test leg). Where: `core/orchestrator.py:1201-1204` with `_fit_refusal` (22 Oct). Source: FS-two (Task 5 seat two M6, "code audit (stage 4 routes by `kept.region` itself)"). FS-one (D63) fated the same row "stage 4 (the window picks by kind) or a three-line refusal if the tool needs it sooner". Stage 5, Task 13 (13 Nov 2026): the window never meets it: a kept round is listed on the Narrowing round page alone, its Resume calls `tsnpe_round(..., resume_fit=)` and never `build_posterior`, and a kept round handed to the Training step's Resume is sent the round's way (`InferenceScreen.resume_kept` hands it to `resume_round`), held by `tests/test_retry.py::test_a_rounds_resume_goes_through_the_narrowing_round_alone`. The engine's own gap, for the command line's `train --resume-fit`, stays on this list.
28. **Why the Laplace diagnostic passed on 29 September is not traced.** `identifiability laplace` failed on a stored posterior (older than the fit-saving stage; fixed at `05c0123` by `core.SBI.reparam.KeptInverse`), but nobody traced why it passed on the card on 29 September (the sbi 0.26.1 pin of 1 October the first suspect). Where: `core/orchestrator.py:1121` (April, per STATE), `core/SBI/reparam.py`. Source: STATE:568-569 (22 Oct); `stage-3/plan-drafts/reader-2-engine.md:490` ("keep with the audit").
29. **`build_posterior` builds the fit's settings in three places.** It grew by about 190 lines in the fit-saving stage and "now builds the fit's settings in three places"; `core/SBI/fit_state.py` is 899 lines holding five concerns (see the `fit_state.py` size item under core/SBI/). Where: `core/orchestrator.py` (`build_posterior`). Source: FS-one "The code audit" (bullet 1); STATE:565 (22 Oct, "the identity built inline in three places").

## core/runs.py, core/logging_root.py, core/progress.py, core/registry.py, other words

30. **Dates in a record's own log lines.** Log lines carry a time of day and no date. Where: `core/runs.py:59-60`, `:85`, `:129`; `core/artifacts/store.py:570` (5 Oct). Source: Design §5 item 3; Design 12.7 #3 (W096, W032's remainder).
31. **"Run cancelled." in engine comments and a test's docstring.** Where: `core/runs.py:29`, `:186`, `tests/test_user_sbi.py:5409` (26 Oct). Source: STATE:302-303 (26 Oct); Ledger:1337 (12); Ledger:1345 seat one (3); Sort3 A10.
32. **Two engine comments miscount the stop points.** `core/runs.py:172-175` (`:173` says "the window's two cancel checkpoints", three since `_SignalStream.record`) and `core/logging_root.py:131-133` (says a library record is "written through `_SignalStream.write`"; it is `record`). Source: STATE:400-402 (23 Oct); Ledger:1252 seat two (6); Sort3 A6.
33. **Three engine comments still name `BasePanel._running`.** The class attribute no longer exists; the run controller is the guard. Where: `core/runs.py:102`, `core/artifacts/store.py:59`, `:1163` (25 Oct). Source: STATE:349-350 (25 Oct); Ledger "Engine changes landed" (the `pipeline.py` comment entry); Ledger:1284 (20); Sort3 A8.
34. **A comment says load errors are "shown on the Settings screen".** Outside `core/gui` (stage 2's fence). Where: `core/registry.py:49` (20 Oct). Source: Sort2 889b (T6 seat one 2, left).
*Note (not an item): the stale words in engine files that name the deleted progress pane, its sparkline or the Cancel button (`core/SBI/pipeline.py:463`, `core/config.py:395`, `core/progress.py:5`, `:25`, `core/Solvers/sdeint.py:56`) are counted once, in the stale-words item of The window.*

## core/SBI/

35. **The memory planner's arithmetic behind today's "fits" line.** One drive counted, four built; the fourfold build peak is charged only after a failure. Where: `core/SBI/pipeline.py:562-578`, `:643-683`, `:67-75`, `:1775-1787`; `core/SBI/chi_probes.py:263`, `:273-276`; `core/orchestrator.py:520-532` (5 Oct). Source: Design §5 item 1; Design 12.7 #1 and §11.10 (W025's remainder).
36. **Failing fast after a memory failure that cannot be recovered.** Today an out-of-memory failure that leaves `empty_cache` and `mem_get_info` failing is not failed fast. Where: `core/SBI/pipeline.py:313` (`_is_oom`), `:360`, the ladders at `:767`, `:848`, `:1817-1877`, the learned limit `:100`; `core/config.py:320`, `:326` (5 Oct). Source: Design §5 item 2; Design 12.7 #2 (the first note's lead 3A.2); STATE:2898-2900 (5 Oct, "Owed" item 10: "never done because no source could be edited while the run was live").
37. **A per-process memory fraction as an argument, after a card measurement.** Source: STATE:2899-2900 (5 Oct, "Owed" item 10). Where: not recorded.
38. **`empty_cache` and the graph drop swapped in `_release_device_memory`.** Source: STATE:2900 (5 Oct, "Owed" item 10). Where: `_release_device_memory` (file and line not recorded in the sentence).
39. **The memory-line setting at zero divides by zero; a non-number stops the program while it loads.** Where: `core/SBI/pipeline.py:269` (5 Oct). Source: Design §5 item 13; Design 12.7 #13 (W097).
40. **A simulation set deleted under its run is rebuilt as a broken partial set, and the failure is swallowed.** Since the one-PRISM rule it takes the command line to cause it. Where: `core/SBI/training_checkpoint.py:372`, `:465-474` (5 Oct). Source: Design §5 item 8; Design 12.7 #8 (W140).
41. **Editing `training_checkpoint._canonical`, `identity_digest` or `resolve_dir` renames every simulation set's folder.** None of the three is in the fit's code digest, so every kept training would then be refused at the click ("they name the simulation set X, and it was trained on Y") instead of simulating again. Where: `core/SBI/training_checkpoint.py` (no line recorded). Source: FS-two "The code audit's list" (22 Oct); `fit-saving/reviews/task-05-review-two.md:266`.
42. **The identity digest's reading of numpy floats.** If the audit makes `_canonical` read a numpy float as a float, the numpy leg of the resume-refusal test (a bound given as a numpy float; the test is in `tests/test_fit_saving.py`) stops provoking and goes loudly red, and must be re-provoked (for example by patching `training_checkpoint.identity_digest` for that call); the near-miss sentence ("set nd_lows back to [0.0, -0.95]") reads oddly when two values differ only in type, and goes away with the trigger. Where: `training_checkpoint._canonical` (no line); the test is in `tests/test_fit_saving.py`. Source: Ledger:1130, :1132; `fit-saving/reviews/task-05-fix1-skeptic.md:156`, `:177`, `:186`; `task-05-fix1-reread.md:167`; FS-two (Task 5 fix re-read note).
43. **`config.CHI_UHAT_MAX` and `CHI_MIN_CYCLES` shape the packed chi block yet sit in neither `SimulationIdentity` nor `FIT_CONSTANTS`.** Predates the fit-saving stage; the reader "did not trace whether it moves rows in training". Where: `core/SBI/chi.py:554`, `:165-198` (22 Oct). Source: FS-one Check 3 ("One question for the code audit").
44. **The fit-saving hook relies on sbi 0.26.1's private trainer attributes.** Read or written in `core/SBI/train.py` only: `_summarize_epoch`, `_build_neural_net`, `get_simulations`, `get_dataloaders`, `_converged`, `_summary`, `_neural_net`, `_val_loss`, `val_loss`, `_best_val_loss`, `_epochs_since_last_improvement`, `_best_model_state_dict`, `train_indices`, `val_indices`, `optimizer`, `epoch`, `_round`, `_device`. An sbi upgrade must keep `tests/test_fit_saving.py` green. The epoch record's policy for a trainer without the per-pass summary is a warning, the saving's is a refusal (`train.py:277-287`), so there are two reliances. Where: `core/SBI/train.py:274`. Source: STATE:562-563 (22 Oct); FS-one; FS-two; `stage-3/plan-drafts/reader-2-engine.md:483`.
45. **Every fit whose trainer has a per-pass summary now runs through the epoch-record wrapper, saver or not.** The standing test compares it with sbi's own unwrapped loop since `0372085`. Where: `run_fit`'s per-pass wrapper, with `fit_epoch_line`, `epochs_since_best`, `_announce`, `_wrap_summary` (`c08acbf`, the stage's one edit inside the named training code; 23 Oct) [FIT_CODE]. Source: Ledger "Engine changes landed" (E1 entry).
46. **`core/SBI/fit_state.py` is about 900 lines (899) holding five concerns, and the identity is built inline in three places.** Source: STATE:565 (22 Oct); FS-one "The code audit" (bullet 1). Where: `core/SBI/fit_state.py`.
47. **`libraries()` is read when called, not as the process loaded it.** An sbi reinstalled under an open window goes unseen: the fit records the new version and trainer-file digest for a fit that runs the old code. The plan promised Tasks 4 and 5 would carry it; neither built it. Cure (optional): have `remember_loaded_code` also keep `libraries()` (about 10 lines). Where: `core/SBI/fit_state.py:197-202`, read at `core/orchestrator.py:1542-1544` and `fit_state.py:852` (22 Oct). Source: STATE:563 (22 Oct); FS-one M-3; Ledger:1153; `fit-saving/exit/rulings-for-the-owner.md:28-31` (A-3) and A-19.
48. **The CUDA generator is not kept.** The assumption holds today: no `rand`/dropout in `embedded_network.py`, `chi_encoder.py`; flow dropout 0.0. Where: `core/SBI/fit_state.py` (kept state), `embedded_network.py`, `chi_encoder.py` (22 Oct). Source: STATE:564; FS-one (D82).
49. **The kept split state is a second guard on the training stage's path.** The simulation cache's resume already restores the processor's generator. Where: not recorded. Source: STATE:611-612 ("Seen for the code audit", 21 Oct).
50. **`_discard`'s bare removal.** `shutil.rmtree` is used instead of the store's retrying removal; met only after a failed first save with a probe in the same instant (2 lines). Where: `core/SBI/fit_state.py:680` (22 Oct). Source: STATE:567; FS-two (Task 4 seat two M4); FS-one D48.
51. **`reopen` does not re-check `unresumable` or a vanished folder under the lock.** A marked body is not refused and a missing folder raises a raw `FileNotFoundError` from `acquire`; a race of two resumes within seconds (about 5 lines). Where: `core/SBI/fit_state.py:543-556` (22 Oct). Source: STATE:567 ("reopen's race"); FS-two (Task 5 seat two M3); FS-one D61.
52. **`kept_fits` hands progress as written in the manifest.** Cure sketched: `passes=row.fit_passes`; hand edits only. Where: `core/SBI/fit_state.py:870-872` (22 Oct). Source: FS-two (Task 4 seat two M5, "code audit").
53. **A `log.txt` that cannot be written fails the whole pass's save, after `state.pt` was written.** The record then stands a pass behind (`passes` does not advance, the warning says N-1, a resume says N); nothing is lost; cure sketched: write the log in its own `try`. Where: `core/SBI/fit_state.py:699-707` (22 Oct). Source: STATE:566; FS-two N4; Ledger:1148; `fit-saving/reviews/task-06-review-two.md:293-298`.
54. **`log.txt` is the one kept file written in place without `fsync`.** A real cut during or just after the write can leave it empty or torn, so the resumed posterior's log loses the earlier processes' records or carries NULs; cosmetic, the snapshot is unaffected. Where: `core/SBI/fit_state.py:648` (21 Oct). Source: `fit-saving/reviews/task-06-review-two.md:290-293` ("for the owner and the code audit").
55. **The "unreadable" digest is kept for the process.** Only a program shipped without its source would meet it (every such process would compare equal). Where: `core/SBI/fit_state.py:137-138`, `:157-159` (22 Oct). Source: FS-two (Task 1 fix re-read note 3, CARRY, and its audit list). FS-three called the same note DROP ("only for a build shipped without source; none is").
56. **`save_pass`'s blanket `except Exception`** turns a bug in the session into one failed-save warning per pass, by design (a save never stops the fit); the audit should know a programming error there shows as warnings, not as a failure. Where: `core/SBI/fit_state.py` (`save_pass`); no line. Source: FS-two "The code audit's list" (22 Oct).
57. **`wall_seconds` adds `time.time()` differences, so a clock change moves it.** Where: `core/SBI/fit_state.py` (no line). Source: FS-two "The code audit's list".
58. **The resume line after an unrecorded end.** `FitSession.reopen` could say that the earlier process ended without recording a stop (a crash, restart or power cut), so the resumed posterior's log says where it broke. "For stage 4's words, or the audit." Where: `core/SBI/fit_state.py:595-598` (21 Oct). Source: `fit-saving/reviews/task-06-review-two.md:283-286`.
59. **The kept epoch's record is decided by reading the run's log text; a power cut or `os._exit` still leaves it unsaid.** `FitSession.stopped` calls `_say_kept_epoch`, which says the kept pass's record once only when this run's log does not hold it. Where: `core/SBI/fit_state.py` (`FitSession.save_pass`, `stopped`, `_say_kept_epoch`; `d49db24`, 23 Oct). Source: Ledger "Engine changes landed" (kept epoch's record entry); STATE:399-400 (23 Oct).
60. **A renamed kept training's name is kept but untested.** `write_fit_manifest` already kept a kept training's name; E9 made a simulation set keep its. Where: `write_fit_manifest` (`core/artifacts/store.py`; no line). Source: STATE:399 (23 Oct); Ledger "Engine changes landed" (E9 entry).
61. **A process ended between the posterior's write and the kept training's removal leaves both.** A resume then writes a second posterior. Reached by Windows ending PRISM during the save (departure 120). Where: `FitSession`'s `done()` delete (`core/SBI/fit_state.py`; no line). Source: STATE:187-188 (28 Oct); Ledger:1396; Ledger:1694; `stage-3/briefs/task-12-brief.md:133`; Sort3 A14.
62. **One string says "Re-save the model from the Settings model builder".** A refusal with no field, raised when a user model's parameters stand in another order than its bounds file; the owner's Q10 gave it to "stage 9's engine sentences or the audit". Where: `core/SBI/run_guards.py:189` (20 Oct). Source: Sort2 947a and the note under its rows; Ledger:989.

## core/tool/ (the command line)

63. **The command line appends ` (--resume)` after the last listed set's line.** E6's two refusals carry the field `resume`; when a set one setting away is listed, the tool appends the flag to the whole message, so it lands after that set's line, beside its `n_runs` values. Where: the tool's refusal ending (`core/tool/fields.py:153-162` is where FS-two found `fix_sentence` appending an ending); the refusals are in `core/orchestrator.py` (`b9bd783`, 23 Oct). Source: STATE:398-399 (23 Oct); Ledger "Engine changes landed" (E6 entry).
64. **Nothing under `core/tool` passes `if_name_taken`.** E7's argument is carried by the seven stages and the window, but no tool command passes it (pinned by a test), so from the command line a name taken during a run still costs the trained network. Where: `core/tool/`. Source: Ledger "Engine changes landed" (E7 entry, `be6dd28`).
65. **The Ctrl-C advice is wrong for a `tsnpe` given `--directions` or `--level`.** Cure sketched: give that refusal the field of the flag that was given so the line names what to drop (1-2 lines). Where: `core/tool/__init__.py:180-181`; the refusal at `core/orchestrator.py:2857-2858` (22 Oct). Source: FS-two (Task 5 seat two M4, "code audit"). Stage 5, Task 13 (13 Nov 2026): the window prints no narrowing command any more (Home, the Training step's list and a reopening's run page showed one until then; `retry.reopen_command`, `resume_command`, `untold`, `_flags` and `continuing.round_command` are gone), so the advice is never met from the window; the item stays for the command line.
66. **`_leftover_hint` says `sweep` removes a non-UTF-8 row it keeps.** Same class as the older `{not json` manifests (2 lines). Where: `core/tool/browse.py:279-281` (22 Oct). Source: FS-two (Task 5 seat two M7).

# The window (`core/gui/`)

## Stale and dead words

67. **Stale words naming the deleted progress pane, its sparkline or the Cancel button.** Window files: `core/gui/design.py:9`, `:349`, `:351`, `:370`; `core/gui/theming.py:10`; `core/gui/vt.py:65`, `:213-216` (Sort3 gives `:214`); `core/gui/panels/inference_tabs.py:9`; `core/gui/screens/model_builder_screen.py:396`. Engine files (not editable in the stage-3 fix wave by the owner's line): `core/SBI/pipeline.py:463`, `core/config.py:395`, `core/progress.py:5`, `:25`, `core/Solvers/sdeint.py:56`. Test file: `tests/test_user_models.py:1040-1041`. The guide's lines (`architecture.md:226`, `:648`, `:673`, `rules-and-traps.md:319`, `window.md:74`, `:78`, `:119`) went to the exit's documents step, not here. Source: STATE:349-354 (25 Oct); Sort3 A9; Ledger:1300 (17), :1306, :1318 (8); `stage-3/reviews/task-08-seat1.md:18-36`.
68. **Two names the redesign left with no caller.** `_GLYPH_PX["px_i_nav"]` (its one reader, the old header's rule, left with the header; the comment above still counts it) and the icon names "back" and "settings" (only `tests/test_user_models.py:1069-1100` loops over every name). "The audit's list, or drop with the next touch of either file." Where: `core/gui/design.py:596`, `core/gui/icons.py:20-21` (20 Oct). Source: STATE:778, :838 (21 and 20 Oct); `stage-2/reviews/stage-2-final-review-product.md:84-89`; Ledger:1020 ("minor 5"), :1043.
69. **Old place words in window code and tests.** About 130 lines still name a tab or the Artifacts screen (31 docstrings of the navigation file, 20 "Artifacts screen"/"browser" mentions). Words only. Where: `core/gui` and `tests/` (`git grep -c`, 20 Oct). Source: Sort2 951b (T8). Related: Ledger:989 (the owner's Q10 left each word to the stage that rebuilds its page).

## Older faults found on the way (before the redesign's stages)

70. ~~**An error raised by the callable of a zero-delay single shot with a context object is silent in this binding.**~~ Removed with the effective temperature on 2026-11-12: the one place named, its records' reader, is gone; the binding's behaviour itself stands. Where: `core/gui/panels/record_view.py:200` (8 Oct). Source: STATE:1710-1712; Ledger:349; `stage-1/carry-to-tasks-13-19.md:394`.
71. **A tree item's less-than that raises during a sort ended a probe's process with an access violation.** Not followed further. Where: `core/gui/widgets/artifact_table.py:196` (`_Row.__lt__`; 8 Oct). Source: STATE:1712-1713; Ledger:349; Sort1 (product review table) `stage-1/reviews/stage-1-final-review-product.md:228`.
72. **A failure in the main window's close handler before "Don't quit" is read closes the window as "Quit anyway" would, a run still going.** A guard whose fallback refuses the close would change that: "the owner's to decide". Closing under a live run was reworked by stage 3's Task 10 after this was recorded; no record says whether this item was thereby settled. Where: `MainWindow.closeEvent`, `core/gui/main_window.py:418` (13 Oct). Source: STATE:1713-1714 (8 Oct); Ledger:349; `stage-1/reviews/stage-1-final-review-product.md:221`.
73. **The guard shows only the first error of a method; a different error of the same method is only counted, and nothing reads the counts.** For a window that runs for days; "a line in the run's text file at close would end the silence". Where: `core/gui/reported.py:41-56` (13 Oct). Source: Sort1 348.2; Ledger:707; `stage-1/reviews/stage-1-final-review-product.md` item 19.
74. **A key rule that raises under event processing called from Python does not return.** Measured on a stand-in; in the program an error in a key rule refuses every key and is reported at every key. The fields' key rules carry no guard by ruling. Where: `core/gui/widgets/labeled_inputs.py:46-64` (13 Oct). Source: Sort1 618.2; Ledger:618, :707.
75. **The Config tab's line of the model's units lists them in an order that changes from one launch to the next** (the order of a set), and so does the box it seeds; whether it matters beyond that line was not looked into. Where: `core/gui/panels/inference/config_tab.py:184-190` (13 Oct). Source: STATE:1292-1293 (13 Oct); Sort1 667.4 and 680.1; Ledger:667, :680, :707, :1783 (the exit's pictures differ only there).
76. **The Config tab's main button is written with a single ampersand ("Apply model & options").** The toolkit takes it for a shortcut mark, so the sign is not shown as written; "a word of today's forms: not changed in this stage". Where: the Config tab's button (file not recorded). Source: Ledger:643 ("for the audit's list and the stage's final review"); the stage-1 sorting does not mention it.
77. **`ring.setWidget(None)` before the second `setWidget` may no longer be needed.** All 23 ring tests pass without it and no picture differs; whether the line is still needed is open. Where: `core/gui/style.py:213-214` (13 Oct). Source: Sort1 670.6; Ledger:707 ("a line of the follower that may be dead").
78. **The main window's stutter while a figure is drawn: the structural change was not built.** Task 10f's reduction (the style and the follower off the application) was probed and not built; `task-10f-design.md` and `-challenge.md` are kept "for a later stage or the audit", and the probes' reports (`task-10f-probe-style.md`, `-probe-follower.md`, `-reduced-check.md`, `-hold-measured.md` in `stage-1/reviews/`) are kept for the final review and the audit. Not measured: what the main window's event method costs a Simulate run while the live plot repaints; the window beside a stage of real size on the card; every measurement was off-screen. Accepted and written down: a change of page or tab, a resize, the pointer and the keyboard are only about halved while a figure is drawn. Where: `core/gui/` (event method and follower); no line. Source: Ledger:334, :337; `stage-1/carry-to-tasks-13-19.md:392-410`; STATE:1699-1702.
79. **Helpers written more than once.** The ring's room (`page.py:14-17`, `style.py:45`, its corner `style.py:96`); commas between thousands three ways (`design.py:296`, `labeled_inputs.py:39-43`, `:185`); a marker dropped beside a first line three times with three keys (`ask.py:86-90`, `:237-241`, `message_row.py:37-41`); the check of a kind five times (`marker.py:24`, `:38`, `:64`, `message_row.py:28`, `rule_table.py:170`); half-up rounding three times (`design.py:185`, `paint.py:184`, `time_axis.py:44-45`). "None is wrong today. CARRY the last to stage 4; the others to the audit's list." Source: `stage-1/reviews/stage-1-final-review-product.md` item 14 (13 Oct); not in the stage-1 sorting's audit section.
80. **Old pages and figures show faults a picture agent saw.** The progress bar's percentage over the fill unreadable in dark; the heat map's white numbers on yellow and an invisible "--"; the FDT figure area cutting a tall figure with no scroll bar (removed with the effective temperature on 2026-11-12); the Artifacts table showing only the name and a cut UTC date; the open drop-down's row in full accent. Recorded "for the stages that rebuild them and for the audit's list (the figures' colours)". Where: old layout and figures; not recorded. Source: Ledger:731 (13-14 Oct).
*Note (not an item): "which colour each plotting call takes" is counted once, in The tests.*

## Stage 2 (shell) rows

81. **`rule_table.py` imports two private names of `page.py`.** Ruled at the time (point 2). Where: `rule_table.py:24` `from .page import _BREAK, _BREAK_AFTER` (path as recorded; 20 Oct). Source: Sort2 846c.
82. **`app.py` imports the private `_as_sentence` and `NO_MESSAGE` from `screens/shell.py`.** "A name two modules use is private in one." Where: `app.py:13`, used at `:83` (20 Oct). Source: Sort2 new-1; Ledger:1018.
83. **The final look's unused rules are kept and listed.** `QPushButton[cls="nav"]`, `QLabel[type="subtitle"]` have no setter (only the look suite's probe). Where: `design.py:442-445`, `:516`, `:585` (20 Oct). Source: Sort2 853a (T5 ruling 5).
84. **A rail row pressed by an assistive technology is taken for a click.** `opened_by_key()` is false for any press that is not Enter or Space. Where: `rail.py:558-560` (20 Oct). Source: Sort2 870b (T5 re-read obs 2).
85. **Under a `processEvents()` called from Python a slot's error is raised in the caller and never reaches the hook.** Latent. Where: `app.py:60-90` (20 Oct). Source: Sort2 997c (T10 seat two noticed).
86. **`_PANEL_PARTS` has no completeness check.** A panel class missing from the table makes `panel(cls)` return None silently. Where: `main_window.py:95-97`, `panel(cls)` at `:723-731` (20 Oct). Source: Sort2 913c (T7 P10).
87. **The Infer step's remembered cell is written back as the folder's first cell** when the step is built and the window closed with no configuration; rarer since lazy building. Where: `infer_tab.py:530` writes `cell_picker.key()` at close; the restore defers the saved key to `on_config_built` (`:545`) (20 Oct). Source: Sort2 921b (carried to stage 5 as well); Ledger:921, :937 ("FOR THE STAGE THAT REBUILDS THE STEP PAGES AND THE AUDIT'S LIST").

## Stage 3 (the run)

88. **The window's opt-in for a taken name is inert at all five sites today.** The window names a record after it is written, so E7's `if_name_taken` opt-in never fires. Also carried to stage 4 by the last review. Where: the four files the window opts in at (not listed in the sources). Source: STATE:452-453 (23 Oct); Ledger "Engine changes landed" (E7 entry); Sort3 A2.
89. **`build_interactive_window` detaches whatever enters pyplot's registry around its unpickling.** The engine's `plt.gcf()` and `plt.tight_layout()` read that registry, so it is a second channel between the window's thread and a run's. Where: `core/gui/widgets/figure_window.py:48-52`; the engine reads at `core/orchestrator.py:2290` and `core/Helpers/visualizers.py:277`, `:463` (22 Oct). Source: STATE:450-451 (23 Oct); Ledger:1211 (b); Sort3 A1; `stage-3/plan-drafts/probes-report.md:204-207`.
90. **A window sentence for `FigureNotShown`.** A figure a run handed over that could not be shown is said only as a warning line of the run, not on the page itself. Where: `core/gui/panels/base_panel.py:33`, `:36`, `:102` (28 Oct). Source: STATE:303-304 (26 Oct); Ledger:1337 (15); `stage-3/briefs/task-10-brief.md:72`; Sort3 A11.
91. **A garbage-collection finalizer can re-enter the stream pump's lock.** From an allocation under it; "not new in kind", now also on the run's and the window's threads. Where: the stream pump (`core/gui/streams.py`; no line recorded). Source: STATE:400 (23 Oct); Ledger:1252 seat two (4), :1254; Sort3 A5.
92. **A `SystemExit` leaving a run on the window's thread pool ends the whole process.** A scratch `QRunnable` raising `SystemExit(3)` ended it with code 3; with the run's file saying "The run ended without saying how.", the history still reads "running" until the next launch. Where: the window's worker/thread pool (no file or line recorded). Source: STATE:401-402 (23 Oct); Ledger:1256 (6); `stage-3/reports/task-05-fix1-prep-report.md:38`; Sort3 A7.
93. **Two constants of one name with different words.** `FINISHED_TEXT` ("The run finished." in `core/gui/worker.py:24`; "Too late: the run had already finished." in `core/gui/run/questions.py:33`) and `NO_MESSAGE` (`core/gui/run/retry.py:67`, `core/gui/screens/shell.py:25`). Each module imports its own today; an import by name from the wrong one says the wrong sentence with no error. Where: as named (28 Oct). Source: STATE:181-182 (28 Oct); `stage-3/reviews/stage-3-final-review-product.md` M5.
94. **`request_stop` says it is safe from any thread; it is safe from the window's.** It sets `run.closing`, `run.stop_requested`, `run.stop_reason` and reads the model's stage with no lock while `_end` reads them on the window's thread; every caller at the head is on the window's thread. Cure: narrow the docstring, or set the flags only in the slot. Where: `core/gui/run/controller.py:506-507` and the plan's registry (28 Oct). Source: STATE:182-183 (28 Oct); `stage-3-final-review-product.md` M6; Ledger:1275 ("`request_stop` safe from any thread").
95. **A history file that cannot be written leaves another run's page with its old words.** After Discard, `_rewrite` returns the record as read; the page's sentence keeps "the training is kept up to epoch N, so you can resume it" under "The training was discarded.", with the Resume button gone. Needs the disk to refuse the history file at that moment. The re-read's cure: make the words from `_discarded(record)`, "or accept and put it on the audit's list with the history writes". Where: `core/gui/run/controller.py:837-840` feeding `:683-695`; `core/gui/run/view.py:892` (28 Oct). Source: STATE:183-185; Ledger:1595 (2); `stage-3/reviews/stage-3-final-fix-reread.md:34-47`.
96. **The history writes wait for the disk on the window's thread.** Up to 0.8 s when a scanner holds the file (the rename is retried five times, 0.2 s apart on Windows' refusal); it can freeze the window for under a second. Added to the list at the exit (Sort3 finding 3). Where: `core/gui/run/history.py:72-73` (`REPLACE_TRIES = 5`, `REPLACE_PAUSE_S = 0.2`); writes on the caller's thread at `core/gui/run/controller.py:808`, `:826`, `:1351` (28 Oct). Source: STATE:183-185 (28 Oct); Sort3 A12 and "Findings of my own" 3; Ledger:1252 seat two (5), (9); `stage-3/briefs/stage-3-final-fix-rulings.md:105-108`.
97. **The history's readings are unbounded.** Every reading (Home's "Last runs", the launch's end, `close_unseen`) parses every file in `runs`: about 6 ms per 100 runs, 60 ms per 1,000 warm, 3 s per 1,000 cold (0.28 s per 5,000 warm). Proposed cure: read the newest files by name first (a run's stem begins with its start) and stop at the n found; a clock moved back reorders within the hour it moves. Where: `core/gui/run/history.py` (`latest`, `newest_unseen`, `close_unseen`; no line). Source: STATE:188-190 (28 Oct); Ledger:1252 seat two (10), :1254, :1401, :1478; `stage-3/briefs/task-13-brief.md:168-176`; Sort3 A13.
98. **The past view's replay is slow on a very long run.** About 12 µs a line; half a second near 40,000 lines (0.36 s for the 29,571 finished lines of the console capture). Where: the past view's replay (`core/gui/run/`; no line recorded). Source: STATE:189-190 (28 Oct); Ledger:1448, :1478; `stage-3/briefs/task-13-fix1-brief.md:41`, `:170`; Sort3 A13.
99. **A modal box opened during Windows' end-message wait.** A box the run's end opens during the wait (a load's red box, a refusal box, the last-resort error) would wait inside Windows' message for a person, and Windows then ends PRISM. Not reachable by a test. Where: the window's wait inside Windows' end-of-session message (`core/gui/this_computer.py`, `core/gui/main_window.py`; no line recorded). Source: STATE:186-187 (28 Oct); Ledger:1396; `stage-3/briefs/task-12-brief.md:59`, `:209`; `stage-3/reviews/task-12-seat2.md:160-161`; Sort3 A14.
100. **`_end` lets go of keep-awake and the reason partway through.** An error raised earlier in `_end` (already a broken end at the base) would leave both standing; a `finally` would harden it. Ruled NO CHANGE in Task 12's fix round. Where: `_end` in `core/gui/run/controller.py` (no line recorded). Source: STATE:187-188 (28 Oct); Ledger:1383, :1396; `stage-3/briefs/task-12-fix1-rulings.md:100-101`; `stage-3/reviews/task-12-seat2.md:186-188`; Sort3 A14.
101. **A fit not saved as it goes keeps nothing when Windows ends PRISM during the posterior's save.** "Shut down anyway" during the save sets no stop and the window waits (departure 120); one of the "two edges" Task 12's brief sent to the audit; the sorting's A14 and STATE's sentences do not name it. Where: not recorded as a line (the words are Task 12's, `stage-3/briefs/task-12-brief.md:133`). Source: `stage-3/briefs/task-12-brief.md:43`, `:133`; Ledger:1376 ("two edges to the code audit's list").
102. **A start taken back after the past view was in sight gives the column to the figures with "How the run went" as it stood.** As any start taken back does (`_take_back` calls `_run_over(IDLE)`); such a start is one that raises before its worker is queued. Where: `_take_back` in `core/gui/run/controller.py` (no line recorded). Source: `stage-3/briefs/task-13-fix2-brief.md:465-467` (27 Oct); not in STATE, the ledger or the sorting.
103. **The claim's two warnings print bare.** `log.warning` with no stamp when the window's log is the stream. Not cured by Task 14's J4. Where: `core/gui/one_instance.py:120`, `:166` (28 Oct). Source: STATE:190 (28 Oct); Ledger:1510 (M5), :1521; Sort3 A15.
104. **The numbers the deciding checks are judged by are science numbers kept in the window's Checks code, not in the engine.** B10 lists them; the design's part 9 names the constants. Not built yet (stage 5). Where: the window's Checks code (`09-checks.md:83`; none in the engine). Source: Design §5 item 18; Design 12.7 #18; `2026-10-05-window-redesign-assets/rulings-after-the-drafts.md:89`.

# The tests

105. **Tests write real input files into the real `Resources/` and take them out.** `install_sbitest` writes `Resources/{Bounds,Cells,Units}/sbitest/` and `Resources/Models/SBITEST.json`; the session guard watches `Artifacts/` only, and a crash between leaves a model registered in the owner's real list. Noticed at ledger lines 796, 811, 815, 870, 920, 931, 937, 970, 978, 995. Where: `tests/_fixtures.py:361-390` (20 Oct). Source: Sort2 796e; Ledger:920, :937.
106. **Which colour each plotting call takes is held by no test.** 49 calls in the seven plotting files take one of four names of `core/Helpers/plot_colours.py`; a validation loss drawn in the training loss's colour passes everything. Sketched cure: a second record of the explicit colours (about 30 lines, 22 new digests). "For the first stage that edits a plotting file, and for the audit's list." Where: `tests/test_figures.py:511-583`, `:664-782` (13 Oct). Source: STATE:779-780 (21 Oct), :1330 (13 Oct); Ledger:712, :714, :722; `stage-1/reviews/stage-1-final-review-tests.md` I-4.
107. **The alias scan of the figure settings collects names per module, not per function.** Where: `tests/test_figures.py:1028` (docstring; 28 Oct). Source: STATE:453 (23 Oct); Sort3 A3; Ledger:1220.
108. **The named training code's digests depend on the files' line endings.** The typed standing test `test_the_named_training_code_is_as_recorded` (`tests/test_fit_saving.py`) types the seventeen digests of `stage-3/gates/digests-after-task03.json`; the digests change with CRLF/LF. Where: `tests/test_fit_saving.py`. Source: Ledger:1184 ("for the code audit's list"); Ledger "Engine changes landed" (the named code held, `7b923d7`).
109. **The native message's guard reads one module.** The test reads `MessageBoxW` in `core/gui/__main__.py` alone; a plain Windows message shown from any other module under `core/` would show on the real screen and hold the gate. None exists. Cure: walk every file under `core/` for `MessageBoxW` (about 4 lines). Where: `tests/test_shell.py:4689-4693` (28 Oct). Source: STATE:182 (28 Oct); `stage-3-final-review-tests.md` N5; Ledger:1583.
110. **A test's unpack names no reason when it fails.** `(x, y, w, h), = [box for words, box in boxes if words == loss.LOSS_NAME]` raises a bare `ValueError`; every other check of `apart` says which state (`why`). Cure: `assert len(names) == 1, (why, names)` then unpack. Where: `tests/test_look.py:7998` (28 Oct). Source: STATE:183-185 (28 Oct); Ledger:1595 (3); `stage-3/reviews/stage-3-final-fix-reread.md:49-53`.
111. **The hygiene scan has no family for "stage N", "the plan", "the design" or "departure".** It catches "Task N" and ids but not "stage 4"; "the plan" has legitimate uses and `core/Reduction` writes "Stage 2", so a family needs a per-file allowance (`core/Reduction` was removed with the Reduction map on 2026-11-12, so that allowance is no longer needed). Cure sketched: `\bstages? [1-9]\b` (lower case) with `core/Reduction/*` allowed. Where: `tests/test_source_hygiene.py:33-54` (22 Oct). Source: STATE:567-568 (22 Oct); FS-three N4; Ledger:1149; `stage-3/plan-drafts/reader-2-engine.md:489`.
112. **The stop helper is written three times (the batch guard twice).** `tests/test_fit_saving.py:715` `_stop_after`, `tests/test_gpu_paths.py:50` (identical), inline in `tests/test_tool.py`'s resume test, and the drill's wrapper `tests/_fit_drill.py:34`. Cure: `stop_after_pass(patch, at, exc)` and `guard_batches(patch, most)` in `tests/_fixtures.py`. Source: FS-three N5 and "The code audit" list; Ledger:1149.
113. **The resume refusal's table of fields is pinned only for the cases the identity test drives.** A key added to `_FIT_FIELD` that the registry lacks gives a raw `KeyError` at the click instead of a refusal. Cure: `assert set(orchestrator._FIT_FIELD.values()) <= set(refusals.FIELDS)` and that `fit_settings`' keys equal the settings part of `_FIT_FIELD` plus `_SETTING_WORDS`' keys (3 lines). Where: `core/orchestrator.py:790-797` (`_FIT_FIELD`; `describe(field)` at `:816`; 22 Oct). Source: STATE:568; FS-three N6; Ledger:1149.
114. **The named code's completeness is not pinned.** `test_the_named_code_is_the_code_that_builds_or_trains_the_network` (`tests/test_fit_saving.py:288`) pins `FIT_CODE` against itself; a helper extracted from `restore_trainer` or `prepare_fit` would not be in the identity. Exact cure sketched by FS-three (the walk at `:137`, three names excluded). Where: `tests/test_fit_saving.py:288`, `:137` (22 Oct). Source: STATE:568; FS-three N7; Ledger:1149.
115. **The cache's commit scan is a hand list.** `_shard`, `peek` unread; cure: make it a walk (`_run_by` moved to `tests/_fixtures.py`, about 10 lines). Where: `tests/test_user_sbi.py:5069` (22 Oct). Source: FS-three (Task 1 fix re-read 2, CARRY); FS-one D16.
116. **A failed save's `save_error` is recorded before its warning, and no test pins that order.** Cure sketched: one leg arming the window's `CancelToken`, failing pass 2's save, asserting the stopped record's `save_error` (about 12 lines, about 3 s). Where: `core/SBI/fit_state.py:714-719` (the order holds); the existing save-failure test is at `tests/test_fit_saving.py:901` (22 Oct). Source: FS-two (Task 4 seat one M1 = seat two M3, "CARRY: code audit (or seat three's call)"). FS-one (D43) fated the same row CN (cure now); the records I read do not say whether the fix wave built it.
117. **The unseeded test `test_train_and_validate_without_a_loaded_cell` takes 87-248 s.** Parked "there" (the audit's triage of the open list) on 30 September. Where: not recorded as a line. Source: STATE:2901-2902 (5 Oct, "Owed" item 10).
118. **No test that a look helper puts back what it changed.** Predates the stage. Where: `tests/_look_helpers.py`, `tests/test_look.py` helpers (20 Oct). Source: Sort2 770u (T1 seat three 12).
119. **The folder test's source read does not pin that the check comes after `yield`.** Where: `tests/test_settings_persistence.py:974-975` reads three strings only (20 Oct). Source: Sort2 778c (T1 re-read obs 3).
120. **The arrows and `take_keyboard` bringing a row into view in a low window, back to the current row, and at once, are not held.** The code is right. Where: `rail.py:551-556`, `:593-599`; `tests/test_shell.py:1256-1326` hold a growing foot, a lower window and a growing step only (20 Oct). Source: Sort2 811a (T3 seat three m2-m4).
121. **The page names' "stopping at either end" is read where it cannot fail** (fault R29 missed). By the scale a test that passes with its fault is Important; the earlier seat graded it minor. Where: `tests/test_look.py:7010-7013` (20 Oct). Source: Sort2 811c (T3 seat three m5).
122. **The lettering's inks are read in the light theme only.** Where: `tests/test_look.py` (`_painted_words` assertions; 20 Oct). Source: Sort2 811d (T3 seat three m6).
123. **A press on the foot let go outside it is not held.** `rail.py:308-316` checks the release lies inside the foot; no test. Where: `rail.py:308-316` (20 Oct). Source: Sort2 811e (T3 seat three m7).
124. **A few pixel assertions at one scaling and one theme** (the Tab test's ring among them). Where: `tests/test_look.py` (20 Oct). Source: Sort2 811f (T3 seat three m8).
125. **I2's click leg cannot see a guard placed only in the `opened_by_key()` branch of `_rail_opened`.** Where: `main_window.py:623-640` (20 Oct). Source: Sort2 899b (T6 re-read obs 2).
126. **I3's form is the one Edit loaded, not a typed one.** Where: `tests/test_shell.py` (the Your own models legs; 20 Oct). Source: Sort2 899c (T6 re-read obs 3).
127. **The margins test reads the real `registry.user_model_names()`.** A long list of the owner's own models adds a scroll bar and moves the group's right margin. Where: `tests/test_shell.py:1678-1679` (20 Oct). Source: Sort2 899d (T6 re-read obs 4).
128. **The key tests use the deprecated `QApplication.setActiveWindow`** (the warning silenced; the only way a window-context shortcut fires off-screen on a hidden window). Where: `tests/test_shell.py:2429` (20 Oct). Source: Sort2 964c (T9 ruling 2).
129. **The shortcut-reason condition is pinned by the measure only.** Where: `main_window.py:610` (20 Oct). Source: Sort2 978a (T9 low 1).
130. **No test presses a key whose target is a rail row after a mouse press, nor F1 from another page after one.** Where: `main_window.py:597-611` (20 Oct). Source: Sort2 978b (T9 low 2).
131. **Assertions no listed fault turns red** (the closed-window test's `again.case == "start"`, the give-up test's widget count and `current()`, the semicolon case, others). Where: `tests/test_shell.py` start-up group (20 Oct). Source: Sort2 995a (T10 seat one 1, re-read L3).
132. **The quoted-controls check finds a control in the panel's tree, not necessarily shown.** Where: `tests/test_nav_and_gating.py` (the sixteen quoted pairs; 20 Oct). Source: Sort2 956b (T8 re-read low 2).

# The launchers and documents

133. **A pinned shortcut and the window are two taskbar buttons.** Task 14's rulings sent it "to the exit's taskbar row on the real screen and to the code audit"; the last review's sorting placed it in the owner's list instead (O11), not in A1 to A16. Where: the launcher (`run.bat` and the shortcut it makes); no line recorded. Source: Ledger:1510 (M6), :1521; `stage-3/briefs/task-14-fix1-rulings.md:50-55`; Sort3 O11.
134. **`docs/guide/retrain.md` is still the console runbook and is to be rewritten as the window route, with a statement of readiness.** The audit chat ends with it. Source: STATE:2068-2069 (5 Oct, "Next, in order"), :2903-2904 ("Owed" item 11), :1811-1812 (5 Oct). Where: `docs/guide/retrain.md`.

# Taken off

T1. **`core/gui/streams.py:58`** (stale word "set from the GUI thread (the Cancel button)"). Settled by Task 10. Record: STATE:191 (28 Oct); `stage-3/briefs/stage-3-final-fix-rulings.md:107-108`; Sort3 A9 and "Findings of my own" 3. It was in STATE:352 (25 Oct) and the Ledger:1300 (17) list.
T2. **`core/gui/worker.py:197-199`** (stale words naming the Cancel button). Settled by Task 10. Record: STATE:191 (28 Oct); the same rulings; Sort3 A9 (it gives `:197-203`).
T3. **`core/gui/panels/base_panel.py:23-26`** (the Cancel button's comments). Settled by Task 10. Record: STATE:304 (26 Oct, "settled by Task 10"); Ledger:1337 (12) ("they leave the code audit's list"); Sort3 A9 (it gives `base_panel.py:23-30`). It was in STATE:349 (25 Oct).
T4. **`_PumpLogHandler`'s docstring** (`core/gui/streams.py:294` as recorded by the Task 5 re-read). Made true by Task 10 (Ledger:1337 (12)); Sort3 A9 lists it as CURED. Product review: "CURED (checked at the head)".
T5. **The engine comment in `core/SBI/pipeline.py` at about `:1954` that named `request_cancel_all`.** Reworded by Task 7 (`980dfe8`); true from Task 10's commit 2. Record: STATE:304 (26 Oct); Ledger:1337 (21) ("leaves the code audit's list"); Ledger:1318 (9). (`pipeline.py:463` stays on the list, in the stale-words item of The window.)
T6. **A held figure window's draw on a change of the device pixel ratio (Task 10 seat two F5).** Ruling 6 of Task 10's fix round said: build the cure "ONLY IF provable offscreen, ELSE ... to the code audit's list"; the re-read lists "F5 (G6)" among the Minors with a test red on the fault. The outcome is not stated as such in the ledger. Record: `stage-3/briefs/task-10-fix1-rulings.md:46-49`; `stage-3/reviews/task-10-fix1-reread.md:151`.
T7. **The Tab key coming round into a scrolled form lands on a control out of sight and the form does not move; a control within four pixels of its view's edge has that side of its ring cut.** Recorded on 8-9 Oct "for the audit's list and the stage's final review" (Ledger:643); the stage-1 sorting (row 667.8) fates it CARRY to stage 4 (CA4), not the audit. Record: Sort1 667.8.
T8. **The fit-saving "save's walk follows plain-name calls only" (Task 1 re-read 1).** FS-one carried it to the audit (D15); FS-three's cure B (a handler that keeps records emitted while a deferred section is open) covers it, and the fix wave's "nothing said inside a save" test was built. Record: FS-three (T1 fix re-read 1: CURE NOW, superseded by B); Ledger:1149, STATE:526-528 (22 Oct). Sources differ on whether D15 is fully covered.
T9. **"Already gone" or a records root not found says "discarded" with no deletion (the fix wave's re-read Minor 4).** The re-read wrote: "No cure asked now; for the audit's list with the load-check audit." The controller's ruling the same day (Ledger:1595 (4)) was "SETTLED (Discard's four cases, Task 10's fix), DROP". Record: Ledger:1595 (4); against `stage-3/reviews/stage-3-final-fix-reread.md:48-55`. Where: `core/gui/run/controller.py:645-648`.

# Pointers I could not follow

P1. **The open list ("Owed" item 7) is not gathered.** STATE:2901-2902 says the audit "owns the note's part 3 and the triage of the open list above"; the open list is STATE's "Owed, in order" item 7, roughly lines 2640-2870 (sub-items from pieces 5 and 6, the sbi 0.26.1 review and the retrain), and is a separate list. I took from it only the items that records tie to the audit by name: the load-check audit, the three memory charges of "Owed" item 10 (with Design 12.7 #2) and the unseeded test. Lines 2799, 2824 and 2848 use "audit" for an sbi review and the mask audit, not the code audit.
P2. **The audit's own starting documents were not opened or gathered**: `docs/superpowers/notes/2026-10-05-the-stopped-retrain-and-the-window-route.md` (its part 3, 3A.2 and the page errors of part 3C), `docs/superpowers/notes/2026-10-05-where-the-models-math-lives.md`, the time-stride lead ("the audit has not ruled on the time-stride finding", STATE:1215), the math audit against the owner's PDF, and `docs/superpowers/prompts/2026-10-05-code-audit.md`. They are the audit's charges, not items found in passing.
P3. **Design part 12's other columns.** I took the nineteen items from the design's §5 and 12.7 with their W-numbers; I did not open each W-row of part 12 (12.2 to 12.6) or `decisions-as-approved.md` (U18's own words).
P4. **The ledger was read only where the word "audit" occurs** (75 lines of its 1,835). Lines that carry an item without the word (for example "carried to the exit") were not followed. Hits that named no item: Ledger:532 ("Waiting for the audit" is a state word), :724, :725, :1015, :1191, :1195, :1604, :1783 beyond the units line.
P5. **Task 14 J4 ("M3, M5, M6 and M7 not cured: to the exit and the code audit").** M3 (handled exceptions logged as "Windows fatal exception") and M7 (the guide's entry lines) went to the exit's documents step (Sort3 D4); M5 is the claim's-warnings item of The window; M6 is the pinned-shortcut item of The launchers and documents. Ledger:1521.
P6. **Task 12 seat one: a silent coupling in `_give_reason` (`core/gui/run/controller.py`).** It reads `_training_question(spec, model).sentence`, which returns None for exactly one stage kind ("saving"), so today it cannot raise; "Cure: none needed now; a one-line `or ""` guard, or a comment at the call, if the code audit touches it." It sits only in `stage-3/reviews/task-12-seat1.md:26-33`, in no list, so I did not count it.
P7. **The earlier pieces' workspaces (`.superpowers/sdd/2026-09-*`)** hold no "audit's list". The only hit is a false match at `2026-09-22-secondary-analyses/plan-review/check-gates.md:25` (a plan-review remark about a "Review Focus" class, not the code audit).
P8. **Line numbers.** The stage sortings cite STATE lines that have since moved; I replaced them with today's. File:line cites inside items are the sources' own, from five different dates (5 Oct to 28 Oct); the audit should expect drift, above all in the files stage 3 edited (`core/gui/run/controller.py`, `history.py`, `view.py`).

---

# Stage 3's exit: what the three small tasks (A, B, C) sent to the code audit's list or to a later stage

Gathered by the controller on 2026-10-29 from the briefs' "## Rulings", the fix rounds' rulings and the re-reads, for
the exit's documents step (the audit's list in `docs/superpowers/notes/`, and STATE's carried items). Each names where
it was ruled. `...` is `.superpowers/sdd/2026-10-06-window-redesign/stage-3`.

## To the code audit's list

From task A (the run page at any width):
1. **A selection can no longer be dragged out of the command's or the error's lines** (the window's own selectable
   label replaced the toolkit's). `.../briefs/exit-a-brief.md`, "## Rulings", item 5.
2. **Task A's item 13: its three points** (read them there). `.../briefs/exit-a-brief.md`, "## Rulings", item 13.
3. **With the full text shown at the window's least size (900 x 600), the middle that scrolls is about 55 px high**, as
   it was before task A. `.../briefs/exit-a-fix1-rulings.md`, "Not in this round".
4. **With the full text shown at 900 x 600 the page asks more height than it has** (the status block 224 of the 229 px
   it asks; the 16-line text box runs past the page's foot), the same before task A. `.../briefs/exit-a-fix1-brief.md`,
   item 6.
5. **Whether the window's input handlers carry the drawing guard window-wide** (`_Lines`'s six do; `rail.py`'s,
   `page_names.py`'s, `labeled_inputs.py`'s and the `wheelEvent`s of `param_grid.py` and `figure_window.py` do not).
   `.../briefs/exit-a-fix1-brief.md`, item 3.

From task B (the run page's words and its figures):
6. **While a run waits to try again, no message records the failure.** `.../briefs/exit-b-rulings.md`, "Not in B";
   `.../briefs/exit-b-brief.md`, item 15.
7. **`RunView.release_figures`'s disconnect of the figure stack's `tabs_changed` has no check.** Left connected, the page
   would lay itself out once more at a tab's change while it does not hold the stack, which nobody sees.
   `.../briefs/exit-b-fix1-brief.md`, item 13.

From task C (the figure window's toolbar follows the theme):
8. **A matplotlib whose private `NavigationToolbar2QT._icon` kept its name but changed what it takes would raise inside
   the change of theme** (`InteractiveFigureWindow.retheme`; matplotlib is pinned at 3.10.7, so only a pin's change can
   bring it). A renamed `_icon` is caught by the figures' tests. `.../briefs/exit-c-brief.md`, "## Rulings".
9. **The held-figure check in `tests/test_figures.py` sees only layouts that pass through the figure's own draw**, while
   its words say "drew or laid out": a `tight_layout()` or a text extent read while a window is held would pass. Cure
   sketched: watch the canvas's `get_renderer` too, with a `tight_layout()` in `retheme` as the fault.
   `.../reviews/exit-c-fix1-reread.md`, Minor 1.
10. **`_appearance_over`'s `finally` (`tests/test_figures.py`) closes the test's windows first and unguarded**, so a raise
    while closing one would leave the sheet, class fonts, palette, theme flag and active Appearance not put back. Cure:
    the window loop in its own `try`, the five lines that put things back in its `finally`.
    `.../reviews/exit-c-fix1-reread.md`, Minor 2.
11. **No test of its own pins that the new figure tests let go of their windows however they end** (shown only by the
    trial's probe); the class fonts' giving back is rightly left to the helper. A test with no sheet is sketched there.
    `.../reviews/exit-c-fix1-reread.md`, Minor 3; `.../briefs/exit-c-fix1-brief.md`, item 11.

From the second round of pictures (the owner's answer 3 of 29 October, "Add the arrows (Recommended)", whose option
said the other three "are written on the code audit's list"; `.../briefs/exit-a-fix2-rulings.md`, "Not in this round"):
15. ~~**A failed video export's page leaves its failure a 50-px strip** above the live view, with its own scroll bar~~ (removed with Live simulation on 2026-11-12: the page is gone)
    (`.../pictures/exit2-plain/t06f`).
16. **"--bounds" is broken after its two hyphens** in the card failure's sentence ("given the same --" at a line's end,
    `r16a`, `r16c`). A cure must keep the flag copyable as typed.
17. **In the fit at the opening size, the four stages stand one to a row**: two to a row needs 636 px and the page has
    632 (`r05a`, `r08a`, `r19a`, `r20-22`, `r21a`). Decided without the owner (task A's item 3); the top block is two rows
    taller while the fit runs.

From A's second fix round (`.../briefs/exit-a-fix2-brief.md`, item 8, ruled at 10:34):
18. **A figure stack kept in sight while its figures are given back keeps the run's scroll position,** so its front
    tab can stand out of sight (measured on a stack standing on its own: the front tab at 633 px in a 640-px bar). No
    flow of the window does it today: every way back hands the stack back from the run's page, out of sight. Cure if
    ever needed: after the loop, bring the front tab into sight for a stack in sight.
19. **The caption's new test in `tests/test_look.py` (`…however_little_one_line_is_short`) shows its holder with no
    `finally`, and without `WA_ShowWithoutActivating`.** A raise inside its loop would leave a top-level holder alive for
    the rest of the session, after a test that already failed. No screen is reached either way (`WA_DontShowOnScreen`).
    Cure: the suite's own `_standing(line, width, 300)` around the loop. `.../reviews/exit-a-fix2-seat3.md`, M1, ruled at
    11:20 (carried as task C's fix-round re-read Minors were: the last task, nothing to fold it into, no product
    change).

From the exit's documents (`.../briefs/exit-docs-brief.md`, PROPOSED and not built):
20. **Code docstrings and comments still name the progress pane** (`core/gui/design.py`, `core/gui/theming.py`,
    `core/config.py`, `core/gui/screens/model_builder_screen.py`).
21. **No test pins that the window's entry switches matplotlib to Agg before it imports `core.gui.app`** (the tool's
    entry is pinned by `tests/test_tool.py::test_the_tool_reads_no_environment_and_writes_no_knob`).

## To a later stage (not the audit)

12. **STAGE 4, A FIRM REQUIREMENT OF ITS PLAN (the owner's answer 2 of 29 October, "Leave it to stage 4
    (Recommended)"): "at the window's least size, and at every width above it, nothing of the run page is hidden under
    the form; the form and the run page share the width with neither drawn over the other."** At `7f560af`, at 900 x 600
    (100 % text and 150 % scaling), the form's scroll area keeps its least width `CONTROLS_MIN_W` (360) while the run page
    asks `LEAST_W` (326). The form reaches 29 px into the page's column and is drawn over it ("ning retrain_4"; pictures
    `exit2-plain/s01`–`s08`, `r06`, `r16b`). It shows within about 29 px of the least width only. This replaces the
    carried half of `.../briefs/exit-a-fix1-rulings.md` P6 ("the form at 326 during a run"), which assumed the form
    narrows; it does not. `.../briefs/exit-a-fix2-rulings.md`, "Not in this round".

## For the exit's documents (not the audit)

13. `docs/guide/architecture.md` line 219 says `mpl_theme.py` holds "matplotlib's settings, following the theme"; it
    does not follow the theme. `.../briefs/exit-c-brief.md`, "## Rulings".
14. The Subplots dialog of the figure toolbar is built once, at its first opening, and kept (task C's brief, item 12,
    said "built anew at each opening"); it holds no colour of its own, so it is drawn in the theme in force. Only if the
    exit's documents say anything about it. `.../reviews/exit-c-seat2.md`, Minor 2.

Items 13 and 14 were for the exit's documents, not the audit: 13 is done in `5af4c23` (the guide's architecture page now says what `mpl_theme.py` does); 14 needed nothing, since no guide page speaks of the Subplots dialog.

---

# Stage 4: what its engine tasks send to the code audit's list

From Task 2 (the plan reader), `.superpowers/sdd/2026-10-06-window-redesign/stage-4/briefs/task-02-brief.md`:
1. **The engine changes of the plan reader, registered for the audit (not a fault).** New `core/plans.py`
   (`HEADINGS`, `ALLOWED`, `CLASSES`, `read_plan`, `plan_text`, `Plan`, `PlanProblem`, `PlanRefusal`), which imports the
   standard library and `core.refusals` and which no stage reads; `core.config.PLANS_PATH`, one line, read by nothing in
   the engine (E8); the registry's four keys `plan`, `chi_mode`, `reparam_rotate`, `expected_epochs` (E5), 110 to 114, each
   mapped in both front ends' tables.
2. **The reader keeps its own copy of the file manager's number form.** `core.plans.NUMBER_FORM` is
   `core/Helpers/file_manager.py`'s `FLOAT_REGEX` as a literal, because the file manager imports torch and the reader may not.
   `tests/test_plans.py::test_the_limits_no_rule_holds_are_the_configurations_own` holds the two equal. Cure if wanted: move
   the form to a module with no torch that both import.
3. **`require_at_least` truncates a float without a word.** `int(value)` reads 10000.5 as 10000 and passes it, and a rule
   handed a text that is no number raises a bare `ValueError` (`require_at_least`, `require_positive`, `require_between`,
   `require_finite`, `core/refusals.py`). Every caller hands a number today, from a field that holds its kind; the plan reader
   is the first with free text, so it checks the kind first. Cure if wanted: the rule refuses a value that is not whole.
4. **A stability length past the grid is cut by a slice.** `n_stab_fine = int(stab_units / cfg.dt_nd_min)`, then
   `cfg.t[:n_stab_fine]` (`core/orchestrator.py:723-724`; the number asked for goes into the record at `:750`): a
   `stability_units` longer than the grid (`t_nd_max`) stops at the grid's end without a word, and below one step the
   slice is empty. Today's box does the same, and a plan is a second way in. From Task 2's review, seat two, Minor 6.

From Task 3 (the differing settings and the kept training's facts), `.superpowers/sdd/2026-10-06-window-redesign/stage-4/briefs/task-03-brief.md`:
5. **The engine changes of this task, registered for the audit (not a fault).** `core/SBI/training_checkpoint.py`: `_sibling_diffs`
   yields a fifth element, `complete`; `SiblingDifference`, `sibling_differences` (E2, departure 128); the private `_siblings_line`
   and `_differing`, which `core/orchestrator.py` calls across the module so that the sets are walked once. `core/orchestrator.py`:
   `TrainingReading`, `training_reading`, the disk's half of `training_preview`, which now calls it, its text unchanged but on the
   one path departure 168 names (and a hand-built configuration with no `dt_exp` or `t_max_exp`, which no builder makes);
   `training_preview`'s docstring says it copies nothing, which its lost-grid path now does, a shallow copy;
   `TrainingPreview.sibling_diffs`; `matching_fits`; `session.posterior_name = name` after the reopen in `build_posterior`
   (departures 129, 138). `core/SBI/fit_state.py`: `KeptNote.wall_seconds` and `save_error` (`compare=False`), `KeptFit`'s six new
   fields, `_held`, `OverflowError` in `_finite`; `SiblingDifference.fields` is `hash=False`. `core/plans.py`: `_read` gathers a setting line above the first heading into `unread`. Nothing inside `FIT_CODE`;
   `_canonical`, `identity_digest`, `resolve_dir` and `fresh_run_near_misses` as they were.
6. **`matching_fits` is a fourth place that names the fit's settings** (items 29, 46). It calls `pipeline.fit_settings` and
   `fit_state.matching_kept_fits` rather than copying them, but it repeats the stage's resolution of each knob (None to the
   configuration's constant), and `z_score_x`, which the stage reads off the network it has built, is a rule there: "none" exactly in
   chi mode (`EmbeddedNet.owns_standardization`, `build_embedding_net`). `tests/test_artifact_store.py::test_the_matching_fits_ask_what_the_stage_asks`
   holds the two equal for four kinds of observation and box. Cure if wanted: one function that resolves the knobs, called by both.
7. **`kept_fits` could be cheaper; not built** (probe 5's two cures, `core/SBI/fit_state.py`): `store.get` re-lists the kind for every
   record, so the listing is quadratic, and `_why_not` peeks the simulation set once per record even when all share one. Measured at
   this task, on the window's thread: 13 ms at 3 records, 44 at 10, 190 at 30, the same as before it; `matching_fits` is that and 4 ms.
8. **The reading of the other simulation sets could be cheaper; not built** (probe 6): `_sibling_diffs` unpickles each set's state and
   header, about 3 ms a set, where each set's `manifest.json` holds the same identity, batches and completeness in 0.045 ms. A manifest can
   be one save behind the state, which is enough for a fact on a page and not for the stage's binding refusal.
9. **Item 108 says more than holds.** The named code's digests do not change between CRLF and LF: `inspect.getsource` reads through
   `tokenize.open`, which turns either line end into a newline. `fit_state.code_digests()` on an LF copy of the tree equals the digests
   recorded from this CRLF working tree. An edit that changes a named function's line ends alone moves no digest; each file keeps its
   line ends all the same, so that a diff stays a diff.
10. **A page's guard knows only this window's runs.** A run of the command line beside an open window can meet `training_reading` or
    `matching_fits` in a simulation set's `state.pt`, the hazard of probe 6, at one reading per edit. Left so by the controller's ruling of 30 October.
11. **`SimConfig.t` is made on the card by whatever reads it first** (`core/sim_config.py:156`): a cached property made on `hw.device`, about 10 MB, and
    `SimulationIdentity.from_cfg` asks it for its length alone (`core/artifacts/identity.py:107`), so `training_preview`, `fresh_run_near_misses` and any other caller
    of `training_identity` put it there. The pages' two readings do not: `orchestrator._cfg_for_a_reading` hands the identity a shallow copy holding the grid
    `SimConfig.t`'s own lines make on the `meta` device (Task 3's fix round). Cure if wanted: a plain property for the length, which the identity reads, and
    the view goes; that opens the identity's code, which the owner's lines name.
12. **A training that ends with none of the three outcomes never ends** (`core/gui/run/controller.py`, `_on_finished`, `_tried_again`). `Worker.run` can end with no result, no error
    and no cancel (a library's `SystemExit`, or the capture's exit raising). `_on_finished` then sets `run.outcome = "failed"` with `run.failure` None, and for a run with a simulation
    set calls `_tried_again`, whose first line is `exc = run.failure[0]`: a `TypeError` in the slot. `_end` is not reached, the run stays live, the panels locked, and a stop has nothing
    left to stop. Older than stage 4. Cure: `run.failure is not None and self._tried_again(run)`; then the history's `out_of_memory` also wants `run.failure is not None`, or `_begin_try`
    wants to clear `failure_kind`, which nothing clears today (Task 4's seat two).
13. **In a run tried again, `health`'s two counts are the last try's alone** (`core/gui/run/model.py`, `core/SBI/pipeline.py`). The engine's count starts at nought in each generation
    call and each `[patho]` reading replaces the model's, so after a try `failed` and `simulated` cover that try, while `memory_peak` and `batches_split` beside them cover the whole run.
    A later Continue adds the shorter count to its "over N runs" (`_name_the_set`). Older than stage 4. Cure: sum across a run's tries, or say the scope in `history.py`'s docstring
    (Task 4's seat two).
14. **`PRISM_VRAM_CEILING_GIB` set to `inf` or `1e999` passes the planner's own test** (`core/SBI/pipeline.py`, `vram_ceiling_gib`, `sim_memory_budget_elements`). The window then says it is in
    force and the run's line says "Memory limit: inf GiB", and the planner raises `OverflowError` at the first batch of a run that simulates. Reachable by the environment alone: the
    window's own field refuses the same values since Task 5. Cure: the planner's test refuses what is not finite (Task 5's skeptic).
15. **The engine's warning after a lack of memory sends a person to a constant** (`core/SBI/pipeline.py:1872-1875`): "consider setting a per-batch VRAM ceiling
    (config.SIM_VRAM_CEILING_GIB, or PRISM_VRAM_CEILING_GIB for one run)". Since Task 5 the limit is set in Settings, This computer, and no person edits the constant. Cure: a message that
    says the limit in plain words and leaves the place to the front end (Task 5's skeptic).
16. **A very low limit does not split at all** (`core/SBI/pipeline.py`, `_max_sim_batch`, lines 671-674). When the budget cannot hold a chunk of 256 rows beside the results it returns the batch unchanged, to run as asked and fail loudly. Below that point the limit does the opposite of what Settings says of it ("A lower limit makes PRISM split a batch into smaller pieces"), and the whole batch goes on the card. Older than stage 4; what is new is that the value is remembered. Cure: refuse, or say so, at a limit the planner cannot honour (Task 5's seat two).
17. **The units file's reader returns a set's order** (`core/Helpers/file_manager.py:275-292`, `parse_units_file`). It gathers the units into a `set` and returns `tuple(collected_units)`, so a model's units ("pN ms nm kHz") come back in an order that changes from launch to launch with the string hash's seed. Older than stage 4. Since Task 8 the window sorts them before it shows or compares them (departure 206). Cure in the reader: keep the file's order (Task 7's reading, Task 8's skeptic).
18. **The bounds file's reader takes a line it cannot read as a parameter with no limits** (`core/Helpers/file_manager.py:240-270`, `parse_bounds_file`; `draft.make_config`). Measured by Task 9's skeptic: `k in (a, b)` gives `k: (None, ())`, and `k in (0.01, )` drops `k`; `make_config` builds a configuration from what is left, and nothing refuses the file. Older than stage 4. Since Task 9 the window holds a file's limits to the rule of the limits typed by hand (`param_grid.limit_problems`, departure 220) and refuses such a file under its list; the command line reads it through the same reader, and what it does with such a file later was not tried. Cure in the reader: refuse a line it cannot read, naming the line.
19. **Python's collector of cycles can delete the window's own objects on a run's worker thread.** Python-owned toolkit objects left in reference cycles are freed by whichever thread is running Python when the collector's turn comes; during a run that can be the worker or the progress pump, and the toolkit's deletion off the window's thread can end the process. Measured in the tests during Task 10: a test window dropped into a cycle was collected on a pool thread and the next test died with an access violation (exit 139, two runs of two); the builders' record now holds what it made until the test ends (departure 241), after which one collection in 3,041 ran off the window's thread and took no object of the toolkit. In the window itself it is not established: `core/gui/run/view.py`'s `_Wrapped._kept` holds a Python-owned `QTextLayout` and `QFont`, the only Python-owned live toolkit garbage the skeptic's scan found in the suites probed, and any parentless dialog or widget that ends in a cycle would be deleted off the window's thread too. One offscreen probe of the skeptic's also died once with a segmentation fault and no output (two reruns did not), unexplained. Method: `gc.set_debug(gc.DEBUG_SAVEALL)` over collections off the main thread, then `shiboken6.ownedByPython` on what is saved. Cure if found: keep such objects out of cycles, or collect only on the window's thread (Task 10's skeptic, proposal 1; seat three's measurement).
20. **With "Never", the engine's reading names only the set it would continue** (`core/orchestrator.py`, `training_reading`). It names the other saved sets of the model (`sibling_diffs`) only when the run would start a set of its own, so with "Never" and a set of these very settings saved, the Training page's question before simulating from zero lists that set alone (departure 250). Returning `sibling_diffs` in every state, one line of the engine, would let the page name them all. Not built: the engine is closed (Task 11's skeptic, proposal 3; the fix round's ruling R18).
21. **The plan's facts are worked out from widgets, in a module with the toolkit** (`core/gui/plans.py`: `plan_facts`, `plan_line`, `_departures`, `value_words`). The plan's Global Constraint "Facts" asks that every page's facts come from a function that takes values and no widget, in a module with no toolkit; these take the screen, read its pages' rows and the rows' widgets, and the module imports PySide6, so the plan's sentences are tested through stand-ins of the steps (`tests/test_before_you_start.py`). Cure: a toolkit-free function over the source, each setting's label, value, usual value and words, and the state of the plan's file, with `plans.py` reading the rows into it (departure 271; Task 12's seat one, Minor 4, and seat two, Minor 9; the fix round's ruling R19).
22. **Two runs started in one second are ordered by their files' names** (`core/gui/run/history.py`, `_records`, used by `latest` and `newest_unseen`). `run_id` gives the second run started in one second the stem `…-2`, and `_records` sorts by the start, ties left in the order of the files' names, where `…-training-2.json` comes before `…-training.json` (`-` before `.`): the first run is then taken for the newer, so Home's "Last runs" lists the two in the wrong order and the end nobody has seen can be the first run's. Met by Task 14's trial on a test whose clock does not move; on a computer, two runs of one second are rare (a run refused before it began keeps no file). `continuing.offers` breaks the tie by the run's own count since Task 14 (departure 317). Cure: the same key in `_records` (`(started, count)`), one line and a test.
23. **Home's next step has its rule twice** (`core/gui/continuing.py:313-316`, `for_home`). `for_home` has no caller in the product; Home's next step takes the offer by `chain.next_step`'s own rule (`core/gui/chain.py:248-249`, `_takes`, or a round with no reason). The two agree today, and the tests use `for_home` as the oracle (`tests/test_retry.py:1590-1747`, `tests/test_shell.py`'s whole-sentences test): a change to one rule leaves the oracle on the other. Cure: one rule, read by both, or `for_home` deleted and the tests reading `chain.next_step` (the last review's seat one, M3).
24. **Two names only the tests read** (`core/gui/screens/inference_screen.py:212`, `InferenceScreen.install_config`, whose own docstring says the Prior step no longer calls it, and `core/gui/widgets/artifact_picker.py`, `ArtifactPicker(allow_new=)` and its `NEW_LABEL` "(from scratch)", lines 2, 58-65, 94-95, 113, 123, 309, whose two product users the stage removed; only `tests/test_nav_and_gating.py` builds one). Kept while today's Inference page and 18 tests stand on `install_config`. Cure: once stage 5 rebuilds the Inference page on `take_prior`, delete both and their tests' uses (the last review's seat one, M4). Re-read at stage 5's exit (`e9c6b5c`): Inference is rebuilt on `take_prior`, so the cure's condition holds; `install_config` (`core/gui/screens/inference_screen.py:514`) has no caller in `core/` and 23 uses in 10 test files, and `ArtifactPicker(allow_new=)` with `NEW_LABEL` (`core/gui/widgets/artifact_picker.py:58-65`, `:94`) no product user, only `tests/test_nav_and_gating.py:3466` and `:3560`.
25. **Docstrings of the window as it was, in files stage 4 changed** (`core/gui/fields.py:3-8`: `BasePanel._refusal`, and "the inference tabs build their static rows from `label(key)` -- `add_help_row`", where a step page uses `StepPage._refusal` and `Form.add`; `core/gui/widgets/artifact_picker.py:178`, "the three tabs"). `core/gui/panels/inference/base.py:1` and `:48` ("the six inference tabs") are stage 5's, which rebuilds Checks, Inference and the narrowing round on the step page. Cure: the words as built (the last review's seat one, M5).
26. **One helper written three times in the tests** (`_out_of_memory` in `tests/test_pages.py`, `tests/test_shell.py` and `tests/test_retry.py`, the same error chain). Cure: one, in `tests/_runs.py`, about 20 lines saved (the last review's seat two, M6).
27. **Branches of `RunController._gone` no Discard may reach** (`core/gui/run/controller.py`, `_gone`, about lines 682-725). Since `discard` returns None while any run is live (about line 661), the `held.waiting` branch and the branches for a status not yet acknowledged may be unreachable. Not established by reading. Cure: drive each branch, or show it cannot be reached and remove it (Task 14's fix reader; the last review's seat one, carried item 10).
28. **Lines over 120 characters in stage 4's window code**: under `core/gui/`, 99 at `a2ac89c` against 9 at `d02073b`, counted in characters (`LC_ALL=C.UTF-8 awk 'length($0) > 120'`; the seat's count, 35 in four files, matches a count in bytes, by which a line holding a dash or an ellipsis is longer, over those four files alone). The 90 more: `panels/inference/step_page.py` 16, `panels/inference/config_tab.py` 12, `panels/inference/posterior_tab.py` 9, `step_facts.py` 9, `widgets/form.py` 9, `main_window.py` 7, `screens/inference_screen.py` 6, `run/view.py` 3, `widgets/labeled_inputs.py` 2, `continuing.py` 2, `run/ends.py` 2, `widgets/facts.py` 2, `panels/inference/prior_tab.py` 2, `panels/run_host.py` 2, `widgets/page.py` 1, `panels/inference/base.py` 1, `remembered.py` 1, `screens/settings_screen.py` 1, `widgets/choice.py` 1, `widgets/figure_stack.py` 1, `widgets/in_use.py` 1. The readers' own rule since Task 10 is 120; the last fix wave adds none. Cure: wrap them, words unchanged (the last review's seat three, N1, recounted by the fix wave's skeptic). Recounted at stage 5's exit (`e9c6b5c`), the same way: 139 (`step_facts.py` and `panels/inference/config_tab.py` 13 each, `panels/inference/step_page.py` and `panels/inference/posterior_tab.py` 12 each, `widgets/form.py` and `panels/inference/validate_tab.py` 9 each, the rest 7 or fewer); the exit's cures added none.
29. **A display scaling that gives fractional letter widths is not measured** (`core/gui/widgets/choice.py:96-97`: a list's width takes the larger of the whole and the exact advance of its widest item, rounded up). On this computer every item's advance in the bundled lettering is a whole number of pixels at 1.0, 1.25, 1.5 and 2.0, so the half pixel the cure takes out changes nothing seen, and no test or picture meets a fractional advance. Cure: measure on a scaling that gives one, or pin the rounding by a stand-in metric (Task 15c's fix round, rulings item 5).
30. **A row's line and the units line hand a screen reader the break marks** (`core/gui/widgets/form.py:172-178`, `_Line.say`, and `core/gui/panels/inference/config_tab.py`'s units line, both through `page._may_wrap`). The label shows the sentence with places to break of no width inside a word of 17 letters or more; it sets no accessible name of its plain words, as `page.Sentence` does (`core/gui/widgets/page.py:103`), so a screen reader reads the label with the marks. No row's label is selectable today, so none is copied. Cure: the accessible name set from the plain words where the line is said (Task 15d's fix round, rulings-2 item 2; its re-read's M1).
31. **"Before you start" breaks a long word only after a slash, an underscore or a full stop** (`core/gui/widgets/page.py:21`, `_breakable`, used by `Sentence`; the facts' view `core/gui/widgets/facts.py` keeps its horizontal scroll bar off, so a fact too wide is cut, never widening the window). A one-word file name of 64 letters stands whole at the foot at 900 x 600 and text 1.5 (measured at `531aae3`), but a much longer word with none of those marks would be cut at the foot's right edge. Cure: break such a word every so many letters, as `_may_wrap` does (Task 15d's fix round re-read, M2).
32. **One file is spelled two ways on step 2** (`core/gui/panels/inference/prior_tab.py:143-150`, `recorded_file`, which keeps the record's backslashes, against `:138-140`, `_named`, which writes forward slashes, used by `_bounds_words` and `_attention`). After the Resume of a bounds file of another folder, "In use" and the line under the saved prior's list name the record's path with backslashes, while the bounds row's "Changed, not applied. In use: …" and the force scale's attention line name the configuration's path with forward slashes, once a person selects another file there. Cure: one spelling of a path for a person, used by both (Task 15e's trial, 6 (b)). Stage 5, Task 13 (13 Nov 2026): a kept round's Resume reaches step 2 the same way as a training's (the bounds file through `resume.bounds_key`, the configuration from `resume_config`), so it shows the same two spellings; nothing new, the cure stands.
33. **A Resume of a bounds file kept in a subfolder of the model's folder would select nothing on step 2's list** (`core/gui/panels/inference/resume.py:205-215`, `bounds_key`, which returns `PurePath(...).as_posix()`, against the list's keys, which `list_dir` gives by `os.path.relpath`, with backslashes on Windows). `restore_key("sub/x.txt")` finds no `"sub\x.txt"`, the list selects none, and after the load step 2 says "Error. Choose a bounds file." (departure 358 spares only limits typed by hand and a file of another folder). No model's folder under `Resources/Bounds/` has a subfolder today. Cure: match through `_entry_named`, as a plan's waiting file already does, or one spelling of the key in `load_chain` (Task 15e's seat two, note 3). Stage 5, Task 13 (13 Nov 2026): a kept round's Resume (`InferenceScreen.resume_round`) reuses `resume.bounds_key` as a training's Resume does, so a round kept on a file in a subfolder would meet the same empty selection; the cure stands for both.

---

# Stage 5: what its tasks send to the code audit's list

From Task 2 (an observation's name and the six refusals), `.superpowers/sdd/2026-10-06-window-redesign/stage-5/briefs/task-02-brief.md`:
1. **E4 and the registry's new key, registered for the audit (not a fault).** `core/orchestrator.py`:
   `simulated_inference(..., observation_name: str = "")` and `experimental_inference(..., observation_name: str = "")`,
   the keyword after `note`; `_refuse_a_taken_observation_name`, which both call right after the inference's own name,
   before anything is read, simulated or written, and which raises the store's refusal of a bad or taken name again with
   the field `observation_name`; the observation stage handed `name=observation_name` always (blank leaves it unnamed),
   its note left empty. `core.refusals.FIELDS` gains `observation_name` (114 to 115), `None` in both front ends' tables,
   and `core/plans.py` gives it the reason "it belongs to one run". Nothing under `core/tool` passes it, so a
   command-line observation is unnamed as before, and no window page passes it yet. With stage 4's item 1 (E5) this
   completes item 12 of the first part (the setting names E4 and E5 add). Comments only: `core/refusals.py`'s two
   "tool-only" comments over the diagnostics' and the probe checks' keys and the two in `core/tool/fields.py`'s table
   now say each key has its flag and leave to the window's table which have a control. Nothing inside `FIT_CODE`.
2. **An observation given twice is saved twice.** No observation is recognised by its digest: the same recordings
   given twice to `experimental_inference` write two records with one `x_obs_digest` (measured at this task, as the
   plan's probe 6 measured it). A cell simulated twice is two observations (new noise each time, two digests), so this
   is the recordings' case. Since E4 a second save under a name already saved is refused at the entry; an unnamed one
   is saved again. Cure if wanted: find an observation of the same digest and source and use it, or say it is one.
3. **An inference on recordings refused for another observation has already saved that observation.**
   `experimental_inference` leaves the narrowed posterior's rule to `infer_and_visualize`, which can tell the
   posterior's own recordings from others only by the digest of what was built, so its refusal
   (`accept_other_observation`) comes after the observation is written; the docstring's "nothing is lost by waiting"
   holds for the computing, not for the record (measured: one record added, then the refusal). The simulated path
   refuses before anything. Since E4 the record keeps the name it was given, so the same call with the same name is
   then refused as taken. The window asks its question before a run starts, so its runs do not meet the refusal; a
   caller of the engine does. Cure if wanted: compare the digest once the recordings are built, before the write.
4. **An observation's name taken during the run, with the default choice, is refused under the inference's field.**
   With `if_name_taken="refuse"` (the default), an observation's name another record takes while the observation is
   made is refused by the store at the write, after the simulation, with the field `name` (measured), so a front end
   would point at the inference's name. No front end meets it: the window asks for "unnamed", and the command line
   gives no observation's name. Cure if wanted: the compositions raise a name refusal of the observation stage again
   with the field `observation_name` (about 4 lines).
5. **E6's last six refusals, registered for the audit (not a fault).** The input-use check's five plain `ValueError`s
   (`core/diagnostics/ablation.py`: `_find_net`, and in `channel_ablation` a posterior naming no simulation set, a
   summary width not this build's, a set with no rows, rows not the posterior's width) and the across-the-prior
   check's one (`core/diagnostics/identifiability.py`, `_training_latent_prior`, reached only with more than one
   point) are `Refusal(field="posterior")`, their sentences unchanged; `ablation.py` imports `Refusal`. All six are
   raised before the diagnostic's record opens; the input-use check's last two come after the set's rows are read (up
   to the `rows` asked for) and after two information records. On the command line each now ends ` (--posterior)` in
   place of `ValueError:` and its place in the code. `identifiability.py`'s two later `ValueError`s, after simulating,
   stay. Nothing moves a tensor.
6. **The narrowing round's refusal of a narrowed parent given another observation names the observation (not a
   fault).** `tsnpe_round`'s refusal (`core/orchestrator.py`) gains `field="observation"`, its sentence unchanged. On
   the command line it now ends ` (--observation)`; on today's round page its "Check your inputs" box gains "Set it in
   the 'Observation' box in step 6, Narrowing round." (measured).
7. **An inference that ends after its observation is written leaves that observation under its name.** Each
   composition (`core/orchestrator.py`, `simulated_inference` and `experimental_inference`, about lines 2951 and 2988)
   writes the observation, now under `observation_name`, and then calls `infer_and_visualize`. A run that ends between
   that write and the inference's record (a failure in the sampling or the predictive check, the card out of memory, a
   stop asked for during the inference, the inference's own name taken meanwhile, or item 3's narrowed rule on
   recordings) keeps the observation, saved under the name given. Before E4 that record was unnamed and cost nothing
   at the next try; since E4 the same call again is refused at the entry for the observation's name, field
   `observation_name`. No front end meets it today (none passes the name); once the Inference page requires the
   observation's name, a person who presses "Run inference" again after a stop or a failure is refused for the name
   they typed, for a record they did not know was kept. Item 3 is one case of this. The window's side (the page of a
   stopped or failed inference saying the observation was kept under its name, and the check of the name at the press
   reading that record) is carried to the task that builds the Inference page. Cure if wanted, in the engine: write
   the observation after the inference succeeds, or remove or unname it when the inference does not finish.

From Task 3 (the checks' rules, the chain's words and Training's pre-run line), `.superpowers/sdd/2026-10-06-window-redesign/stage-5/briefs/task-03-brief.md`:
8. **The numbers the deciding checks are judged by live in the window (item 104 of the first part, built).**
   `core/gui/check_readings.py` holds them as named constants, each with its reason in words: the frequency band's
   least simulations per point (24) and the four thresholds that define "holds" (0.2, 3.0, 0.5, 0.1, and the phase not
   judged); the audit's expected share (37 %), how far from it it may read and pass or must fail (8 and 12 points) and
   its least batches and simulations in each batch (100 and 32; the second by the owner's answer of 10 November); the
   comparison after simulating's limits (3 and 5 points); the calibration's least test datasets, operating points and
   samples for each dataset (2,000, 200, 1,000); and the two parts of the input whose reading decides the input-use
   check with its least simulations read and points per sweep (200,000, 33). `tests/test_checks.py` holds the least
   sizes, the audit's simulations in each batch among them, and the band's thresholds equal to the engine's usual
   values; the audit's expected share, its two limits and its least batches are the retraining runbook's, the
   comparison's two limits the owner's, and none of these exists in the engine. A check record is dated by its
   writer's opening, so the window says when a check began, not when it ended (a calibration's date is up to its
   whole length early): the engine writes no end time on a diagnostic or a calibration. Cure if wanted: give the
   engine's checks their own verdicts and least sizes, and an end time on their records.
9. **The window calls two private engine functions without copying them.** `core.diagnostics.probes._configured` (the
   settings of the frequency response a probe check's record states, compared with the configuration in use) and
   `core.SBI.run_guards._assert_prior_used_matches_posterior` (whether the engine refuses the prior in use with the
   posterior in use, called in a `try` and its sentence kept), both from `InferenceScreen` in
   `core/gui/screens/inference_screen.py`, with the engine's public `config_from_cfg` and `training_checkpoint.peek`.
   A rename in the engine leaves the window comparing nothing: no frequency-band record or audit counts, and the pair
   is never refused; `tests/test_checks.py` and `tests/test_applied_and_pending.py` call through both. The second
   reads the two priors' mixtures, a copy off the graphics card when they live there, which is why the window asks it
   only at its reading, never while a run is live. Its answer greys the button of two checks, the calibration (4)
   and the calibration repeated at fixed numbers of driven recordings (9), by the prior's fingerprint as the engine
   judges the pair (departure 408); from Task 6-7 each greys its own page's button, beside the check's form
   (`ValidatePanel.facts_from_form`, through `check_lineage.button_facts`). Cure if wanted: make both public in the
   engine.
10. **The input-use check's least size is judged on the simulations asked for, beside item 8.** `check_readings`
    judges `body.settings.rows`, the rows the check was asked to read, not `body.results.n_rows`, the rows it read
    (the engine stops at the end of the set). A posterior whose simulation set holds fewer than 200,000 rows, checked
    at the default, counts at the usual size while reading fewer, and its words "the usual is 200,000" say more than
    it read. As the design's rule gives it; whether reading the whole of a small set is the usual size is the owner's,
    heard at the stage's exit (Task 3's fix round). Cure if wanted: judge the smaller of the two, or say "simulations
    asked for".

From Task 4 (the pieces the later pages share), `.superpowers/sdd/2026-10-06-window-redesign/stage-5/briefs/task-04-brief.md` and its fix round's `task-04-fix1-brief.md`:
11. **The window's units of the parameters come from a private name of the engine.** `core/gui/step_facts.py`'s
    `parameter_units` says each parameter's unit from its kind of unit as it is handed; the engine's only table of
    those kinds is `core.Helpers.labels._RESCALE_KIND`, a private name, which `tests/test_pages.py` reads today and the
    Inference page will read when it is rebuilt, since the engine was closed for the stage. A rename in the engine
    leaves the window's units wrong, which the tests of `parameter_units` catch. The plots say "nm/ND" where the
    window's tables say "nm". Cure if wanted: give the table a public name.
12. **A widget with no parent, never shown, corrupts the process's heap at its end in one case (the cause is open;
    the toolkit's, not found in the window).** Found when one walk test was run alone: a widget with no parent and
    never shown, holding a form of three rows or more, standing while the application's style sheet is changed and
    put back, and let go after its window, ends the process with 0xC0000374 (a corrupted heap) on PySide6 6.9.3, only
    while the graphics card is in view (with it hidden the same run ends cleanly). The form's folded row, its kinds of
    row, its event filter and its deletion with its page were each ruled out; what is left lies in the toolkit's
    handling of the style sheet. Only a test's stand-in page was seen to do it; it is now made inside its list's page
    and hidden, as the Checks list will make a check's page, and `tests/test_pages.py`'s
    `test_the_walk_of_the_whole_list_run_alone_ends_its_process_cleanly` runs that walk alone in a process of its own.
    Cure if wanted: trace it inside the toolkit, or try a later PySide6.
13. **A page that holds a form, dropped and left to the collector, ends the process with an access violation (Task
    5).** With a page that holds a form dropped and left to the collector, the process ends with an access violation
    (exit 139; reproduced on `6416ee5` with the Model and options page). Check whether the window ever drops such a
    page, and whether it is the same cause as item 12's corrupted heap of a parentless page. The window builds its pages
    once and never drops one, so the product does not meet it today; the suites keep every replaced page until their test
    ends (`tests/_fixtures.py`'s `build_step_page`) and hide their windows before deleting them (`tests/_built.py`).
    Cure if wanted: as item 12's.

From Task 6-7's fix round (the forms and runs of every check):
14. **The repeated calibration's seed can pass its rule and fail inside the run.** `core/diagnostics/sbc.py:165` seeds
    repeat r at `seed + r`, and `core/rng.py` refuses a seed past `SEED_MAX` only as a bare `ValueError` inside
    `seeded`; the stage applies no `require_seed` of its own to the seed, nor to its last repeat's, and opens its record
    (`sbc.py:163`) before the first repeat, so a seed within `SEED_MAX - (repeats - 1)` of the top passes the entry and
    fails after the first repeat, its record already opened. The window holds the seed so that its last repeat's
    passes `require_seed` (`core/gui/panels/inference/check_forms.py`, `seed_problem` with `added`); the command line's
    `sbc` does not. Cure if wanted: `require_seed(seed + repeats - 1, key="seed")` at the stage's entry, before
    `store.create`.
15. **Two default clauses of the refusals' table read wrong in the window.** `core/refusals.py:144` gives `seed` the
    clause "none: one is drawn and recorded", the calibration's; the checks that hold a seed of their own with a
    default of 0 (what the observations can pin down, the calibration repeated at fixed numbers, identifiability across
    the prior) refuse a blank seed at a press with it. `core/refusals.py:183` gives `mask_num_runs` "12", the engine's
    `probe_mask` default, while the window's audit form opens at 100, the least size that counts. Both are said only
    past a greyed button (the field's own line blocks first). Cure if wanted: a default clause per stage, or none in
    the window's sentence.

16. **The card test's reading of its training's share lives in the window, beside item 8 (Task 8-9's fix round,
    H7).** `core/gui/check_readings.py`'s `CARD_SAYS_NOTHING_POINTS` (12) and the audit's expected share (37 %,
    `AUDIT_EXPECTED_SHARE`) make the card test's "At this size a share within about 12 points of 37 % says nothing
    either way.", the command line's own reading of the card test (`docs/guide/command-line.md`); nothing compares
    against it, so it decides no state, but it is a science number living outside the engine. Cure if wanted: the
    engine's card test says the band its size can read.

17. **What the old frame of the inference pages left behind (Task 10-11's fix round, J9).** With the narrowing round
    rebuilt on the step page, `core/gui/panels/base_panel.py`'s `BasePanel` has no subclass under `core/gui/` (only the
    tests' bare run host builds one); `core/gui/main_window.py`'s `_OWN_INSET["inference"]` and its loop that gives
    each old panel of Parameter inference the place's margin find no panel; `core/gui/panels/inference/base.py`'s
    `_hw_batch` is re-exported by `inference_tabs.py` and read by nothing; `tests/_fixtures.py`'s `budget_cfg` has no
    caller. `core/gui/panels/inference/validate_tab.py:163` greys a row through `model.item(at, column)`: reader two's
    script showed it is not the hazard the round's list had (those rows are made in Python, so the binding is told when
    the list deletes them; the round's list's rows are made by the toolkit itself, and a handle on one outlived it), but
    it is the one such handle left. Cure if wanted: remove the four leftovers with `BasePanel`'s last reader; set the
    Checks list's flags through the model's data, as the round now does.

From the stage's last review and its one fix wave (15 November; the three seats' reports,
`.superpowers/sdd/2026-10-06-window-redesign/stage-5/reviews/stage-5-final-review-product.md`, `-sorting.md` and
`-tests.md`), what the review sorted to this list; lines as at the wave's last commit:
18. **`core/SBI/pipeline.py:43`'s `sim_class` and the rest of what only removed code reads (departure 473, as the cut's
    builder report names them).** Why: the cut removed and left the pruning to the audit, with the science fenced, and
    the departure promised the list here. In the engine folders `pipeline.sim_class`, whose only caller was the live
    simulation's runner; `core/cli.py`'s `parse_cell`, `cell_sources`, `resolve_bounds_for_cell` and
    `_merge_vals_bounds` (no kept caller in `core/`; tests still call them); `core/registry.py`'s `freqs_per_batch`
    parameter of `make_user_simulator` and `UserSimulator`'s frequency packing; `core/refusals.py`'s `require_below`;
    `core/gui/widgets/figure_stack.py`'s `FigureStack.png_path`; `core/gui/plot_watcher.py`'s `watch_dir`;
    `core/gui/panels/base_panel.py`'s `insert_result_widget`, `_fit_the_form` and `_run_page_beside`;
    `core/gui/run/model.py`'s `LEAVES_OUT` (now empty), the stage counted by a reading's i/n, the unfiled end of a run
    that keeps no file, `provide_stream`/`on_chunk`, `own_view` and `set_count`; `core/gui/theming.py`'s
    `active_appearance` and `theme_changed` (no listener); `core/gui/widgets/page_names.py`'s `PageNames`;
    `GAP["rail_rest"]`, `StorePicker.row_filter`, `config_args`'s `name_help`, `keys.PAGES` (now empty) and
    `main_window._PAGES`; `core/Helpers/labels.py`'s `GUI_HTML` entries for the removed pages' labels (n_freqs,
    M_ensemble, the two grids); and the five packages only removed code used, still pinned in `requirements.txt`
    (pyqtgraph, imageio, imageio-ffmpeg, h5py, pandas). Kept on purpose: `LEGACY_DIRS = ("crossval",)` and
    `ends._RECORDS`'s word for "fdt" (old histories name it). Unread already before the cut: `config.CUDA_MEM_FRACTION`,
    `PYTORCH_ALLOC_CONF_DEFAULT`/`_ENV` and `UNIQUE_FREQS`.
19. **`core/gui/run/view.py:17-18`, `core/gui/screens/inference_screen.py:172` and `:220-221`,
    `core/gui/widgets/adaptive_stack.py:7-8`, `core/gui/widgets/field_row.py:3-4`: comments and docstrings that
    describe the window as it was (seat one's Minor 4).** Why: each names a page rebuilt or removed in this stage, so
    a reader is sent to what is not there; comments only. The run page's module docstring says a failure's page shows
    "the command line it names on a line of its own" (item 20 is the slot); the screen's class docstring says "each
    other panel saves its own settings group" (since the stage every step remembers at its own moments and nothing is
    written at closing), and its stack's comment that "Validate is one label and one button, Infer in chi mode is
    10-25 rows"; the stack's module docstring names the Infer tab's two-row and K+3-row pages; `field_row.py`'s
    names `_ChiRangeRow` ("inference: lo/hi multipliers"), which went with `rows.py`.
20. **`core/gui/run/view.py:714-719` and `:587-589`: the run page's unused command slot, and `SelectableLines` (carried
    item 9; seat three's M-10).** Why: since the last command a page set off went, no caller hands a command
    (`show_failure`'s `command=""` at `:982`, which `core/gui/run/controller.py:1275` never passes), so the slot
    (`command_line`, built and set at `:717-719`, `:742`, `:910`, `:993`, arranged at `:1214`, a Tab stop at `:973`) is
    dead and hidden, two tests holding it empty; `SelectableLines = _Lines` is read by `tests/test_run_states.py` alone
    and its comment says it is "for a command a page sets off". `_Lines` itself stays: the failure's message is
    selectable through it, which `tests/test_retry.py`'s long-message test now holds.
21. **`core/gui/main_window.py:660`: `offer_pressed`'s branch that resumes a round of a run this launch still holds
    (carried item 11).** Why: no press reaches it with a round: a past view is drawn only for a run the controller
    neither holds nor offers on that page (`core/gui/run/controller.py`, `show_past`), and Home's round action opens
    the round's page; the "round" admitted at `:652-653` is pinned by the past view's test
    (`tests/test_shell.py`, `test_the_past_view_of_a_reopened_kept_round_offers_its_resume`).
22. **`core/gui/panels/inference/tsnpe_tab.py:857`: a resumed round's history holds no directions (seat one's Minor
    7).** Why: `_kept_settings` writes `"directions": None`, so a "Fit again on the saved simulations" offered later
    from that history (the resumed round failed and its kept fit was deleted or became unresumable) leaves the form's
    "Directions narrowed" as it stands and never compares it; with another number the region, and so the set, differ
    and the round is refused under `resume` though its set is saved (three conditions together). Cure if wanted: read
    the number asked from the kept record (`kept.config`) where it holds it, not from the region's `dims`, which can be
    fewer (`core/SBI/truncate.py`).
23. **`tests/test_pages.py:1140` and `tests/test_run_states.py:5622`: one helper's name, two set-ups (seat three's
    M-5).** Why: both define `_the_most_rows_in_error` for the same "most rows" page, the first emptying the card
    test's recording length with its fold as it stands, the second opening the fold first; a page added to one list is
    set up otherwise in the other.
24. **`tests/test_settings_persistence.py:918-951` and `tests/test_checks.py:3779-3821`: the guards against a widget
    shown as a window of its own do not watch Inference's or the round's run end (seat three's M-6).** Why: the first
    watches construction, the second the Checks page's reading and one check's run end; the two pages' results go
    through the same `ResultRegion`, but what each makes itself at its run's end is watched by neither, and the stage
    met this fault three times. Cure if wanted: one leg of each page's run end in the Checks guard's test (about 20
    lines, about 2 s).
25. **`core/gui/panels/inference/validate_tab.py:262`: the twelve check pages, with their forms, are built in Parameter
    inference's constructor (seat three's real-time note 2).** Why: 38 ms of a 154 ms build of the screen, which about
    a thousand tests build, so about 40 s a gate; building a check's page at its first opening would give most of it
    back, against departure 445's rule that a check's page is made inside its list before it is opened (item 12's
    guard): for the audit to weigh.
26. **`tests/test_shell.py:9230-9234`: a docstring breaks mid-phrase** (`test_a_kept_training_whose_prior_is_gone_is_offered_nowhere_and_says_why`,
    after an edit: a short line, then a long one). Why: cosmetic, found by the exit's last reader. Cure: reflow the
    paragraph.
27. **`core/gui/check_lineage.py:458-463`: the sentence of another prior says that prior is gone also where the record
    names none** (`_other_prior`; the reading gives no words both for a prior no longer in Records and for a posterior
    whose record names no prior). Why: the store always writes a posterior's prior, so the second case is not reached;
    left as is at the exit. Cure if wanted: say "...the one this posterior was trained on." alone when the record names
    no prior.
