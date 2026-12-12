"""The memory planner, core/SBI/memory.py: how much of a device one simulation may plan to occupy, the cap it learns
from out-of-memory errors, and the helpers a simulation call recovers with.

THE MODULE. It imports nothing of the code that trains, nor today's simulator or solver: a process that imports it
holds none of them.

THE LEARNED CAP. An out-of-memory error of N elements caps the budget at 0.8 N, a running minimum, and resets the count
of clean units; after 32 clean units the cap climbs by a tenth. Inside a tagged training batch only the batch's own
unit counts, so that the steps inside one batch never count as several; outside one, every unit counts.

WHAT A ROW HOLDS. The peak of a simulation batch is the formula the planner reads: the solution and the drive live
throughout, and the larger of the solver's largest segment and the kept copy beside them, linear in the batch. The
largest segment is the settling's own when the settling is longer than a recorded segment, and it is the largest one the
record clock hands the solver.

THE MEMORY LIMIT. The configuration's limit bounds the budget in elements, 0 meaning none; the environment's variable
takes precedence when it holds a number the plan can count in bytes, and anything else is passed over with one warning,
never raised.

THE HELPERS. The test of an out-of-memory error covers the allocator's form, the raw driver's and either wrapped in
another error, and no ordinary failure; the one-line form of a failure never raises, an empty message and a broken
``__str__`` among them; the release of a device's memory clears the plans before it empties the allocator's cache, clears
no plans when asked not to, does nothing on the processor, never raises, and drops no captured graph of today's solver.

THE CADENCE. The batches between memory lines are read once, as the module is imported: a whole number of at least 1,
or the default of 250 with one warning for anything else, which never stops the import.
"""
import math
import os
import re
import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core import config
from core.SBI import clock, memory
from tests._fixtures import code_only

REPO = Path(__file__).resolve().parents[1]


def _child(code: str, tmp_path, **variables) -> subprocess.CompletedProcess:
    """``code`` run by a Python process of its own, from the repository's folder, with no card and a scratch store."""
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "KMP_DUPLICATE_LIB_OK": "TRUE",
                   "PRISM_ARTIFACTS": str(tmp_path / "Artifacts"), **variables}
    environment.pop("PRISM_VRAM_CEILING_GIB", None)
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, env=environment, capture_output=True, text=True,
                          encoding="utf-8", timeout=300)


def test_the_planner_imports_nothing_of_todays_design(tmp_path):
    """A process that imports the planner holds none of today's training, its simulator or its solver: every
    simulation call, the window and the command line reach the planner alone."""
    today = ("core.orchestrator", "core.SBI.pipeline", "core.SBI.train", "core.SBI.summaries", "core.SBI.chi",
             "core.Simulator.simulator", "core.Solvers.sdeint")
    child = _child(f"import sys, core.SBI.memory; print(sorted(set({today!r}) & set(sys.modules)))", tmp_path)
    assert child.returncode == 0, child.stderr[-2000:]
    assert child.stdout.splitlines()[-1] == "[]", child.stdout[-2000:]


class _Wrapped(RuntimeError):
    """A simulation's own error, raised from the device's: how a failure inside a simulator reaches its caller."""


def test_an_out_of_memory_error_is_recognised_in_each_of_its_forms():
    """torch.OutOfMemoryError and torch.AcceleratorError both derive directly from RuntimeError and neither subclasses
    the other, so no single isinstance covers both: the allocator's form, the raw driver's, and either wrapped in
    another error are each recognised, and an ordinary failure is not, or a real bug would become a silent retry."""
    assert memory.is_oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert memory.is_oom(torch.AcceleratorError("CUDA error: out of memory"))
    try:
        try:
            raise torch.AcceleratorError("CUDA error: out of memory")
        except RuntimeError as e:
            raise _Wrapped("the simulation failed after 81616 steps") from e
    except _Wrapped as e:
        assert memory.is_oom(e), "an out-of-memory error wrapped in another must still be recognised"
    assert not memory.is_oom(RuntimeError("shape '[2, 3]' is invalid for input of size 5"))
    assert not memory.is_oom(ValueError("bounds are out of order"))
    looped = RuntimeError("a")
    looped.__cause__ = RuntimeError("b")
    looped.__cause__.__cause__ = looped                   # a cycle of causes ends the walk, never hangs it
    assert not memory.is_oom(looped)


def test_the_memory_budget_learns_from_an_oom_and_recovers(monkeypatch):
    """The learned cap is the fix for a free-memory reading that Windows overstates by the size of the desktop. It
    tightens below what just failed, as a running minimum, and climbs back after a run of clean units: a card that was
    busy when the first failure landed may be idle an hour later."""
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(memory, "_budget_clean_runs", 0)
    monkeypatch.setattr(memory, "_BATCH_TAG", "")
    assert memory._budget_cap() == math.inf and memory.learned_cap() is None, "no cap until something has failed"

    memory.budget_note_oom(1_000_000)
    assert memory._budget_cap() == 800_000 == memory.learned_cap(), memory._budget_cap()
    memory.budget_note_oom(2_000_000)                     # a larger failure must not loosen the cap
    assert memory._budget_cap() == 800_000, "the cap must be a running minimum"
    memory.budget_note_oom(500_000)
    assert memory._budget_cap() == 400_000, "a smaller failure must tighten it further"
    memory.budget_note_oom(0)                             # nothing held: the count resets, the cap stays
    assert memory._budget_cap() == 400_000

    for _ in range(memory._BUDGET_RECOVER_AFTER - 1):
        memory.budget_note_ok()
    assert memory._budget_cap() == 400_000, "must not probe upward before the run of successes"
    memory.budget_note_ok()
    assert memory._budget_cap() == int(400_000 * memory._BUDGET_RECOVER_STEP), "the cap must recover"
    assert memory._budget_clean_runs == 0

    memory.budget_note_ok()
    memory.budget_note_oom(100_000)                       # a fresh failure resets the success counter
    assert memory._budget_clean_runs == 0
    assert (memory._BUDGET_OOM_BACKOFF, memory._BUDGET_RECOVER_AFTER, memory._BUDGET_RECOVER_STEP) == (0.8, 32, 1.1)


def test_the_budget_credits_once_per_training_batch_not_once_per_call(monkeypatch):
    """Thirty-two clean units are thirty-two clean batches: a batch that makes several simulation calls counts once,
    at its own unit (``batch_level``), or the cap probed upward every few batches and the throttle never held. Outside
    a training batch there is no batch to key on, and every call counts."""
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", 1_000_000)
    monkeypatch.setattr(memory, "_budget_clean_runs", 0)
    monkeypatch.setattr(memory, "_BATCH_TAG", "")
    memory.set_batch_tag("training batch 1/5000 [t_scale=1, T=1, n_fine=1, N_points=1, rows=1]")
    assert memory.batch_tag().startswith("training batch 1/5000")
    for _ in range(12):
        memory.budget_note_ok()
    assert memory._budget_clean_runs == 0, "the calls inside a batch must not count"
    memory.budget_note_ok(batch_level=True)
    assert memory._budget_clean_runs == 1, "the batch's own unit must count exactly once"

    memory.set_batch_tag("")
    assert memory.batch_tag() == "simulation"
    memory.budget_note_ok()
    assert memory._budget_clean_runs == 2, "outside a training batch every call must still count"


def test_peak_sim_elements_is_the_formula_the_memory_planner_actually_uses():
    """A front end showing what a batch costs reads the planner's own formula: the solution buffer and the drive are
    live throughout, and the larger of the solver's segment and the kept copy beside them, linear in the batch."""
    n_fine, steady, n_vars, n_ch, n_out = 283_000, 500, 3, 1, 1
    seg = min(n_fine, config.CHUNK_LEN)
    n_keep = n_out * max(0, n_fine - steady)
    by_hand = n_vars * n_fine + n_ch * n_fine + max(n_vars * seg, n_keep)

    assert memory.peak_sim_elements(1, n_fine, steady, n_vars, n_ch, n_out) == by_hand
    assert memory.sim_keep_elements(n_fine, steady, n_out) == n_keep
    assert memory.peak_sim_elements(2048, n_fine, steady, n_vars, n_ch, n_out) == by_hand * 2048
    assert memory.sim_keep_elements(n_fine, 0, n_out) > memory.sim_keep_elements(n_fine, steady, n_out)


def test_the_settling_counts_as_one_segment():
    """The solver integrates a run's settling in one segment of steady_idx + 1 rows, however long it is, and its
    recorded part in segments of at most CHUNK_LEN steps, so the largest segment is whichever is the larger, never more
    than the run's points. At a settling of 200,000 steps the planner counts that segment as 200,001 rows of every
    variable, for one variable kept or every one. The planner counts the recorded segment in one place."""
    n_fine, steady, n_vars, n_ch = 260_000, 200_000, 2, 2
    assert memory.largest_segment(n_fine, steady) == steady + 1
    for n_out in (1, n_vars):
        want = n_vars * n_fine + n_ch * n_fine + max(n_vars * (steady + 1), n_out * (n_fine - steady))
        assert memory.peak_sim_elements(1, n_fine, steady, n_vars, n_ch, n_out) == want
        assert memory.peak_sim_elements(64, n_fine, steady, n_vars, n_ch, n_out) == 64 * want
    assert memory.largest_segment(5_000, 4_000) == 5_000                     # a run shorter than a segment
    assert memory.largest_segment(2_404_000, 4_000) == config.CHUNK_LEN       # a recorded segment, the larger
    held = re.findall(r"min\([^()]*,\s*CHUNK_LEN\)", inspect.getsource(memory))
    assert held == ["min(n_fine, CHUNK_LEN)"], held


def test_the_planner_counts_the_largest_segment_of_the_clock():
    """The planner's largest segment is the largest one the record clock hands the solver (FrameClock.segments), so
    that a change to the clock's plan cannot leave the planner counting another. After a settling of 200,000 steps the
    largest is the settling's own segment, its steady_idx + 1 points; after one of 4,000, in a recording too long for
    one segment, it is a recorded segment of CHUNK_LEN steps, which the planner counts at its CHUNK_LEN steps, one point
    fewer than it holds."""
    settling = clock.frame_clock(0.001, 2.0, 60_000, 0.0005, 200_000, config.CHUNK_LEN)
    points = [b - a + 1 for a, b, _step in settling.segments()]
    assert settling.segments()[0][:2] == (0, 200_000) and max(points) == points[0] == 200_001, points
    assert memory.largest_segment(settling.n_fine, settling.n_transient) == max(points)

    long = clock.frame_clock(0.001, 2.0, 2_400_000, 0.0005, 4_000, config.CHUNK_LEN)
    steps = [b - a for a, b, _step in long.segments()]
    assert steps[0] == 4_000 and max(steps[1:]) == max(steps) == config.CHUNK_LEN, steps
    assert memory.largest_segment(long.n_fine, long.n_transient) == max(steps)


def test_the_vram_ceiling_bounds_the_plan(monkeypatch):
    """The memory limit is the proactive half of the budget: the learned cap can only tighten after something has
    failed. In force, it bounds the budget in elements of the dtype; 0 means none."""
    dev, dt = torch.device("cpu"), torch.float32
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)      # the other term of the same min()
    monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 0.0)
    base = memory.sim_memory_budget_elements(dev, dt)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 2.0)
    capped = memory.sim_memory_budget_elements(dev, dt)
    assert capped == (2.0 * 2 ** 30) // 4, f"ceiling not applied in elements: {capped}"
    assert capped < base, "a 2 GiB ceiling must bind below the processor's default budget"
    assert memory.sim_memory_budget_elements(dev, torch.float64) == (2 * 2 ** 30) // 8
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 0.0)
    assert memory.sim_memory_budget_elements(dev, dt) == base, "0 must mean off"
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", 1_000)
    assert memory.sim_memory_budget_elements(dev, dt) == 1_000, "the learned cap bounds the budget too"


def test_the_vram_ceiling_env_override_wins_and_tolerates_junk(monkeypatch):
    """A per-run throttle has to be settable without editing a tracked file, so it is read live from the environment
    on every plan; a typo in it must not end a long run."""
    monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 3.0)
    assert memory.VRAM_CEILING_ENV == "PRISM_VRAM_CEILING_GIB"
    assert memory.vram_ceiling_gib() == 3.0, "the config constant is the fallback"
    monkeypatch.setenv(memory.VRAM_CEILING_ENV, "6.5")
    assert memory.vram_ceiling_gib() == 6.5, "the env override must win"
    monkeypatch.setenv(memory.VRAM_CEILING_ENV, "not-a-number")
    assert memory.vram_ceiling_gib() == 3.0, "junk must fall back, not raise"
    monkeypatch.setenv(memory.VRAM_CEILING_ENV, "")
    assert memory.vram_ceiling_gib() == 3.0, "empty means unset"


@pytest.mark.parametrize("raw, read", (("inf", None), ("-inf", None), ("+Infinity", None), ("nan", None),
                                       ("NaN", None), ("-nan", None), ("1e999", None), ("1e300", None),
                                       ("1e299", 1e299), ("-1e300", 0.0), ("0", 0.0), ("6.5", 6.5)))
def test_a_ceiling_that_is_no_finite_number_is_passed_over_as_a_word_is(raw, read, monkeypatch, caplog):
    """The variable holds a number when the planner can plan with it: a finite number whose GiB, counted in bytes,
    are finite too. An infinity, a NaN and a number too large to count in bytes are passed over as a word is, with the
    same warning, and the constant is the ceiling. A number, the largest that can be counted and one that means no
    limit among them, is read with nothing said; the budget never raises."""
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 2.0)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setenv(memory.VRAM_CEILING_ENV, raw)
    caplog.clear()
    assert memory.vram_ceiling_gib() == (2.0 if read is None else read), raw
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == memory.__name__]
    assert said == ([] if read is not None else [("WARNING", f"PRISM_VRAM_CEILING_GIB={raw!r} is not a number; "
                                                             f"ignoring it and using config.SIM_VRAM_CEILING_GIB "
                                                             f"instead")]), said
    budget = memory.sim_memory_budget_elements(torch.device("cpu"), torch.float32)
    if read is None:
        assert budget == (2 * 2 ** 30) // 4, (raw, budget)
    assert memory.vram_ceiling_from_text(raw) == read


def test_a_constant_that_is_no_number_reads_as_no_limit_and_says_so(monkeypatch, caplog):
    """A configuration edited by hand to a value that is no number is no limit, said in one warning, and the plan
    goes on."""
    monkeypatch.delenv(memory.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", "not-a-number")
    caplog.clear()
    assert memory.vram_ceiling_gib() == 0.0
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == memory.__name__]
    assert said == [("WARNING", "config.SIM_VRAM_CEILING_GIB is not a number; treating the ceiling as off")], said


def test_short_err_survives_an_empty_message():
    """``str(err).splitlines()[0]`` raises on an empty message, and the test of an out-of-memory error answers True on
    the type alone, so a zero-message error reaches every note. The one-line form is total: it is the primitive every
    best-effort guard calls from inside its ``except``."""
    assert memory.short_err(torch.OutOfMemoryError("")) == "OutOfMemoryError"
    assert memory.short_err(RuntimeError("boom")) == "RuntimeError: boom"
    assert memory.short_err(RuntimeError("first\nsecond")) == "RuntimeError: first"
    assert memory.short_err(RuntimeError("x" * 500), 10) == "RuntimeError: xxxxxxxxxx"

    class _Nasty(RuntimeError):
        def __str__(self):
            raise ValueError("this exception's __str__ is broken")

    assert memory.short_err(_Nasty()) == "_Nasty", "short_err must never raise"


class _Card:
    """A stand-in device of the card's type, so that the release's guarded body runs on a box with no card."""
    type = "cuda"


def test_the_release_clears_the_plans_then_empties_the_cache_and_nothing_on_the_processor(monkeypatch):
    """The cuFFT plan cache lives outside the allocator, so it is cleared first and the allocator's cache emptied
    last; a hot loop that keeps its plans asks for the cache alone; on the processor nothing is released. The release
    drops no captured graph of today's solver: those are that solver's own to drop."""
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.backends.cuda, "cufft_plan_cache", SimpleNamespace(clear=lambda: calls.append("plans")))
    for kept, want in (({}, ["plans", "empty_cache"]), ({"plans": False}, ["empty_cache"])):
        calls.clear()
        memory.release_device_memory(_Card(), **kept)
        assert calls == want, (kept, calls)
    calls.clear()
    memory.release_device_memory(torch.device("cpu"))
    assert calls == [], calls
    assert "drop_graph_cache" not in code_only(memory) and "sdeint" not in code_only(memory)


def test_the_release_never_raises_and_says_what_failed(monkeypatch, caplog):
    """A retrain once died of its own recovery: ``torch.cuda.empty_cache()`` raised a raw driver error from outside
    any handler. Each release runs inside its guard, the lookup of the plan cache included, so a release that cannot
    free anything costs one warning naming the batch, never the run; a failure with no message is said by its type."""
    class _Unreachable:
        def __getattr__(self, name):
            raise RuntimeError("No CUDA GPUs are available")

    def _blank():
        raise torch.AcceleratorError("")

    monkeypatch.setattr(torch.cuda, "empty_cache", _blank)
    monkeypatch.setattr(torch.backends.cuda, "cufft_plan_cache", _Unreachable())
    monkeypatch.setattr(memory, "_BATCH_TAG", "")
    caplog.clear()
    memory.release_device_memory(_Card())
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == memory.__name__]
    assert said == [("WARNING", "simulation: cuFFT plan-cache clear failed during recovery and was ignored "
                                "(RuntimeError: No CUDA GPUs are available)"),
                    ("WARNING", "simulation: empty_cache() failed during recovery and was ignored "
                                "(AcceleratorError)")], said


@pytest.mark.parametrize("raw, every, warned", (
        (None, 250, False), ("", 250, False), ("  ", 250, False), ("1", 1, False), ("7", 7, False),
        (" 40 ", 40, False), ("x", 250, True), ("0", 250, True), ("-3", 250, True), ("2.5", 250, True),
        ("7.0", 250, True)))
def test_the_memory_line_cadence_is_a_whole_number_of_at_least_one_or_else_the_default(raw, every, warned, caplog):
    """The batches between memory lines, as the variable's text gives them: a whole number of at least 1 counts; unset
    or blank is the default, 250; anything else, a word, 0, a negative or a fraction, is taken as unset and said in one
    warning, never raised. It is read as the planner is imported, where a word stopped the program loading, and a 0
    divided by zero at the second batch."""
    caplog.clear()
    assert memory._mem_log_every(raw) == every, raw
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == memory.__name__]
    assert said == ([("WARNING", f"PRISM_MEM_LOG_EVERY={raw!r} is not a whole number of at least 1; ignoring it and "
                                 f"writing a memory line every 250 batches")] if warned else []), said
    assert isinstance(memory.MEM_LOG_EVERY, int) and memory.MEM_LOG_EVERY >= 1
    assert "PRISM_MEM_LOG_EVERY" in code_only(memory)


def test_a_memory_line_cadence_is_read_once_at_import_and_a_word_never_stops_it(tmp_path):
    """The cadence is read once, as the planner is imported. In a process of its own, so that the module this process
    holds is not imported again: a whole number is taken, and a word lets the import go through with the default
    cadence, the warning said on the error stream."""
    child = _child("import core.SBI.memory as m; print(m.MEM_LOG_EVERY)", tmp_path, PRISM_MEM_LOG_EVERY="7")
    assert child.returncode == 0, child.stderr[-2000:]
    assert child.stdout.splitlines()[-1] == "7", child.stdout[-2000:]
    child = _child("import core.SBI.memory as m; print(m.MEM_LOG_EVERY)", tmp_path, PRISM_MEM_LOG_EVERY="x")
    assert child.returncode == 0, child.stderr[-2000:]
    assert child.stdout.splitlines()[-1] == "250", child.stdout[-2000:]
    assert "PRISM_MEM_LOG_EVERY='x' is not a whole number of at least 1" in child.stderr, child.stderr[-2000:]
