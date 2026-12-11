"""The run's model and the table of the engine's lines it reads, with no window and no thread: a run's lines and
progress rows are fed to it, and the window's clock is handed in, so a run of days is read in a moment.

A progress row is the window's own parse of a frame of the engine's progress bar; an epoch's record is the window's
literal copy of the line the training call writes, which the first test holds to the engine's own function.

The run's controller, which feeds the model on the window's thread and writes the run's files, is tested after
them, through the stand-in run of tests/_runs.py: a page's own dispatch, the real worker, and the window's clock
moved by hand; each test's folder of runs is its own.

The run's page, which takes the place of a page's results while its run shows, is tested last, the same way: what
it shows is held to what the model reads, and it is drawn as the look's suite draws, into a picture at each display
scaling (it is a part of the window, which the builders alone make, so the look's own suite cannot draw it).
"""
import ast
import importlib
import importlib.util
import re
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.gui import texts
from core.gui.run import model, readings
from core.gui.run.model import FIT_ENDED, SIMULATION_ROW, RunModel, RunSpec, Stage
from tests import _runs
from tests._runs import (at as _at, controller_on as _controller_on, epoch_line as _epoch,
                         stops_off_the_windows_thread, training_spec)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _every_stop_is_asked_on_the_windows_thread(monkeypatch):
    """No test of this suite asks the run's controller to stop from a thread other than the window's: a stop asked
    from inside a run goes through ``tests/_runs.py``'s ``WindowsStop``, as the window's own controls ask one on its
    thread."""
    off = stops_off_the_windows_thread(monkeypatch)
    yield
    assert off == [], f"a stop was asked of the run's controller off the window's thread, from {off}"

# a simulation set's folder as the engine names it
_FOLDER = r"C:\Users\J\PRISM\Artifacts\simulations\_unnamed__20261008T190211"
# the settings a training batch was simulated at, as the engine names the batch inside a line
_SETTINGS = "[t_scale=0.8123, T=1.042, n_fine=4096, N_points=2048, rows=2048]"
# a training's stages, as the training's page hands them to its run
_TRAINING = (Stage("Rotation", ("rotation_begins",)),
             Stage("Simulation", ("simulation_writing", "simulation_resuming"), SIMULATION_ROW),
             Stage("Fitting", ("simulation_complete", "patho_total", "chi_total", "chi_none"), "fit_epoch"),
             Stage("Saving", (FIT_ENDED, "sbi_converged")))
# The stages of a run of another kind than a training, begun by lines of its own (``_other_rows``)
_PARTS = (Stage("Checks"), Stage("Part one", ("part_one",)), Stage("Part two", ("part_two",)))
# what the window is told of a training's expected epochs, and where the number comes from
_EXPECTED = (130, "about 130 epochs: the last training of this kind, retrain_aug, ran 130")

# One line of each row, as the engine writes it.
_LINES = {
    "budget": "[budget] 10,000 batches x 2,048 rows = 20,480,000 training rows",
    "rotation_begins": "Computing decorrelating Fisher rotation (REPARAM_ROTATE=True)...",
    "rotation_done": "[fisher] eigenvalue spread (best/worst direction): 412",
    "rotation_reused": "Reusing the Fisher rotation stored with the training checkpoint (236/10000 batches) — NOT "
                       "recomputing it: the rotation's operating points are not reproducible across processes, so a "
                       "fresh V would put the reused rows in a different coordinate than the targets stored beside "
                       "them.",
    "rotation_parent": "[tsnpe] basis: reusing the PARENT posterior's rotation carried with the region (V 3f9a2c1d); "
                       "the Fisher is NOT recomputed for a truncated round -- a fresh V would put the box on axes it "
                       "was never measured on.",
    "simulation_writing": f"[checkpoint] writing to {_FOLDER} every 50 batches (~10.3 GiB total, 120.5 GiB free)",
    "simulation_resuming": f"[checkpoint] resuming at batch 236/10000 from {_FOLDER} (reusing the stored rotation V)",
    "simulation_complete": f"[checkpoint] complete: 10000 batches in {_FOLDER}. Safe to delete once the posterior is "
                           f"saved; keeping it lets you retrain the flow without re-simulating.",
    "winsor": "[winsor] clipped 1,234 of 1,003,520,000 summary elements (0.000%) to their per-column 0.5%/99.5% "
              "percentiles",
    "fit_epoch": "[fit] epoch 12: training loss -3.41274, validation loss -3.39812, took 3541.2 s, epochs since the "
                 "best 0",
    "sbi_converged": "Neural network successfully converged after 131 epochs.",
    "patho_batch": "[patho] batch 6149: 3 new pathological trajectorie(s) -- 12,000 non-finite, 6,450 exactly "
                   "constant, 0 over 1e+06 in magnitude, of 12,595,200 simulated",
    "patho_total": "[patho] run total: 30,720 pathological of 20,480,000 simulated trajectories (0.1500%) -- 20,000 "
                   "non-finite, 10,720 exactly constant, 0 over 1e+06",
    "chi_batch": f"UserWarning: training batch 6150/10000 {_SETTINGS}: chi: 9120/22528 probes masked (below 3 drive "
                 f"cycles, at/above Nyquist, out of band, or a non-finite lock-in).",
    "chi_total": "[chi] masked probes: 8,212,345 of 20,480,000 (40.1%) over 10000 batches, every committed batch of "
                 "the simulation cache; per batch 31.2-48.9%, median 40.0%",
    "chi_none": "[chi] masked probes: none counted, this process only (no simulation cache)",
    "mem": f"[mem] training batch 1/10000 {_SETTINGS}: peak allocated 10.42 GiB, peak reserved 11.10 GiB, "
           f"14.68/15.92 GiB reported free (optimistic on Windows), learned cap none",
    "mem_unavailable": "[mem] after OOM in the simulator: memory statistics unavailable (CUDA error: out of memory)",
    "oom_split_simulation": f"training batch 6151/10000 {_SETTINGS}: OOM at simulation batch 2048; retrying in chunks "
                            f"of 1024, 3.71 GiB reported free (optimistic on Windows). Original: CUDA out of memory",
    "oom_split_rows": f"training batch 6151/10000 {_SETTINGS}: OOM with 2048 rows OUTSIDE the simulator retry; "
                      f"re-running this batch in halves of 1024. Original: CUDA out of memory",
    "batch_failed": f"training batch 237/10000 {_SETTINGS}: batch FAILED after both halving retries (1/3), 0.41 GiB "
                    f"reported free (optimistic on Windows). Waiting 60s and re-running the whole batch. Original: "
                    f"CUDA out of memory",
    "stopping": "[checkpoint] stopping: saving 37 completed batches (6100 -> 6137) before unwinding…",
    "save_put_off": "[checkpoint] deferring the write at batch 6150: no RNG snapshot. The rows are still held and go "
                    "out at the next boundary.",
    "fit_saving_off": "[fit] saving is switched off: this training is not saved as it goes and cannot be resumed.",
    "fit_not_kept": "[fit] the simulation set is not kept (checkpointing off), so this training is not saved as it "
                    "goes and cannot be resumed.",
    "fit_listing_failed": "[fit] the kept trainings could not be listed to name the ones that match these settings "
                          "(JSONDecodeError: Expecting value: line 1 column 1 (char 0)); this run starts a new one.",
    "fit_matches": "[fit] 2 kept training(s) match these settings and can be resumed: 20261011T121000 (stopped, "
                   "after pass 62), 20261002T090000 (stopped unexpectedly, after pass 3); this run starts a new one.",
    "fit_resume_fallback": "[fit] the newest saved pass of the kept training 20261011T121000 could not be read; it "
                           "resumes from the pass before it, pass 39.",
    "fit_resuming": "[fit] resuming the kept training 20261011T121000 after pass 40 (best validation loss -3.412, 2 "
                    "passes since the best); its simulation set is read back first.",
    "fit_mark_failed": "[fit] could not mark the kept training 20261011T121000 as one that cannot be resumed "
                       "(PermissionError: [WinError 32] The process cannot access the file).",
    "fit_folder_left": r"[fit] could not remove the folder C:\Users\J\PRISM\Artifacts\fits\_unnamed__20261011T121000, "
                       r"which holds no kept training (PermissionError: [WinError 32] The process cannot access the "
                       r"file); the store lists it as a leftover to clear.",
    "fit_saved": "[fit] saved after pass 41.",
    "fit_save_failed": "[fit] the last save failed: OSError: [Errno 28] No space left on device; the kept training "
                       "stands at pass 40.",
    "fit_save_failed_nothing_kept": "[fit] the last save failed: OSError: [Errno 28] No space left on device; "
                                    "nothing is kept yet.",
    "fit_stopped_nothing_kept": "[fit] the training stopped before its fit saved a pass, so no kept training was "
                                "made; the simulation set keeps the batches it committed.",
    "fit_stopped_not_saved_here": "[fit] the training stopped before it saved a pass in this process; it is kept as "
                                  "fit 20261011T121000, as it was after pass 40.",
    "fit_stopped_kept": "[fit] the training stopped after pass 62 and is kept as fit 20261011T121000 (stopped on "
                        "purpose).",
    "fit_stop_write_failed": "[fit] could not write the kept training's record as it stopped (OSError: [Errno 28] No "
                             "space left on device).",
    "fit_finish_mark_failed": "[fit] could not mark the kept training 20261011T121000 finished (OSError: [Errno 28] "
                              "No space left on device).",
    "fit_remove_failed": "[fit] the kept training 20261011T121000 could not be removed after its posterior was "
                         "written ([WinError 32] The process cannot access the file); it can be deleted.",
    "fit_no_summary": "[fit] this sbi's trainer has no per-pass summary to read, so no line is written per epoch.",
    "fit_record_skipped": "[fit] an epoch's record could not be written (KeyError: 'epoch_durations_sec'), so the "
                          "epochs of this training are not all said.",
    "text_file_broken": "The run's text file could not be written (OSError: [Errno 28] No space left on device); the "
                        "full text is still on the page.",
    "sbc_uniformity": "SBC uniformity checks:",
    "tarp_atc": "TARP: ATC=0.0123  KS p=0.512",
    "sbc_repeat": "[sbc] repeat 3/10: n_valid=1995  worst KS p=0.0123",
    "sets_training": "[sets] training a posterior of HAIRBUNDLEGATINGSPRING3D on sets of recordings drawn from the "
                     "family of the experiment 'development': 32,768 rows a pass, 4,096 validation rows, at most 1,000 "
                     "passes, seed 1.",
    "sets_training_resumed": "[sets] training a posterior of HAIRBUNDLEGATINGSPRING3D on sets of recordings drawn from "
                             "the family of the experiment 'development': 32,768 rows a pass, 4,096 validation rows, "
                             "at most 1,000 passes, seed 2; resuming the kept training 20261209T101500.",
    "sets_pass": "[sets] pass 41: training loss -3.3501, validation loss -3.4012, the best -3.4127; learning rate "
                 "0.0005; 4 calls of 8 batches, 12 rows and 0 recordings left out, 3 time scales drawn again; 50.6 "
                 "minutes in.",
    "sets_cap": "[sets] the training stopped at its wall-clock cap of 21600 s, after 292 passes and 360.4 minutes, "
                "before its patience ran out: it is cut short.",
    "sets_stopped": "[sets] the training stopped (wall_clock) after 292 passes and 360.4 minutes, its best validation "
                    "loss -3.4127.",
    "sets_resuming": "[sets] resuming the kept training 20261209T101500 after pass 40 (best validation loss -3.412, 2 "
                     "passes since the best); nothing is read back first.",
    "sets_nothing_kept": "[sets] the training stopped before its fit saved a pass, so no kept training was made.",
    "sets_member": "[sets] training 2 of 3 for the average 'dev_avg', seed 2.",
    "sets_averaging": "[sets] the 3 trainings are averaged into 'dev_avg'.",
    "sets_averaging_unnamed": "[sets] the 3 trainings are averaged, the average unnamed.",
    "sets_average_written": "[sets] every recording a check reads is read by all 3 members' encoders: its sizes are "
                            "the members' least over 3, frames 4,096, recordings 12.",
}
# One line of each of the rows ``_other_rows`` adds: a run of another kind than a training, whose stages begin with
# lines of its own.
_OTHER = {"part_one": "Part one begins.", "part_two": "Part two begins."}


def _other_rows(monkeypatch):
    """The rows of a run of another kind than a training, added to the table of the engine's lines for one test: no
    page of the window starts such a run now, and the model still reads one -- stages begun by a line."""
    added = (readings._row("part_one", "Part one begins.", __name__),
             readings._row("part_two", "Part two begins.", __name__))
    monkeypatch.setattr(readings, "ROWS", readings.ROWS + added)
    monkeypatch.setattr(readings, "_BY_NAME", {**readings._BY_NAME, **{row.name: row for row in added}})

# The engine's lines that begin as the run's lines do and that the window reads as text, each with why: no row of
# the table reads them, and a warning or an error among them is said from the engine as it stands.
_TEXT_ONLY = {
    ("core.orchestrator", "[checkpoint] the stored rotation's eigenvalues come with it"):
        "what a continued simulation set says of the rotation it carries",
    ("core.orchestrator", "[checkpoint] this checkpoint stores no rotation eigenvalues"):
        "the same, for a set written before the eigenvalues were kept",
    ("core.SBI.pipeline", "[checkpoint] state.pt could not be read"): "a warning said from the engine",
    ("core.SBI.pipeline", "[checkpoint] moved "): "what a continued set did with files it does not read",
    ("core.SBI.pipeline", "[checkpoint] no valid RNG snapshot for batch"): "a warning said from the engine",
    ("core.SBI.pipeline", "[checkpoint] could not save on the way out"): "an error said from the engine",
    ("core.SBI.training_checkpoint", "[checkpoint] {} other checkpoint(s) exist"): "a warning said from the engine",
    ("core.SBI.fit_state", "[fit] could not write the kept training's log after pass"):
        "a warning said from the engine",
}
# How the engine's lines the window reads begin.
_PREFIXES = ("[fit]", "[checkpoint]", "[patho]", "[chi]", "[mem]")


class _Clock:
    """The window's clock in a test: a local time with its zone, moved by hand."""

    def __init__(self, start: datetime):
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)

    def set(self, moment: datetime) -> None:
        self.now = moment


def _training(word="Training", **changed) -> RunSpec:
    """A training as the model reads it: the page's own spec (tests/_runs.py), with the four fields these tests have
    always read set back to what they were -- no stop button, no kinds of record, no tries again, and the facts of a
    training with the graphics card's limit and without the page's own two (whether it rotates, the batches between two
    saves) -- so that it is the very spec they had. A test that wants another passes it, whole, in ``changed``."""
    return training_spec(word, **{"stop_button": "", "kinds": (), "retries": False,
                                  "facts": {"model": "NADROWSKI", "observation": "chi", "narrowed": False,
                                            "network": (256, 10), "memory_limit": 6.0}, **changed})


def _load() -> RunSpec:
    """A run that only loads a record, as the prior's page describes one."""
    return RunSpec("Prior load", ("inference", "prior"), stop_button="Stop loading", loads_only=True,
                   keeps_files=False, stop_asks=False)


def _feed(run, *texts_, level="info"):
    run.feed([(text, level) for text in texts_])


def _frame(done, total=10_000, desc=SIMULATION_ROW, row=0):
    """A progress row as the window parses a frame of the engine's bar."""
    from core.gui import vt
    pct = int(100 * done / total) if total else 0
    raw = f"{desc}: {pct:3d}%|{'#' * (pct // 10):<10}| {done}/{total} [00:10<00:20,  9.70s/it]"
    return vt.parse_bar(("err", row), row, raw)


def _status(text, row=1):
    """A status row as the window parses one the training library prints over itself, its counter of epochs."""
    from core.gui import vt
    return vt.parse_bar(("out", row), row, f" {text}")


def _status_line(run) -> list:
    return [(word.name, word.marker, word.word) for word in run.stage_line()]


def _simulating(run, clock, *, writing=True):
    """A training brought to its simulation: the budget, the rotation, the set's first line and its first frame."""
    _feed(run, _LINES["budget"], _LINES["rotation_begins"])
    clock.advance(90)
    _feed(run, _LINES["rotation_done"])
    clock.advance(9)
    if writing:
        _feed(run, _LINES["simulation_writing"])
    run.rows([_frame(0)])


def _fitting(run, clock):
    """A training brought to its fit: simulated, the set complete."""
    _simulating(run, clock)
    clock.advance(60)
    run.rows([_frame(10_000)])
    _feed(run, _LINES["simulation_complete"])


def _resumed(run, clock, progress="best validation loss -3.412, 2 passes since the best", passes=40):
    """A kept training resumed and brought to its fit: its resume line, its complete simulation set read back (four
    minutes) with the rotation it carries."""
    _feed(run, f"[fit] resuming the kept training 20261011T121000 after pass {passes} ({progress}); its simulation "
               f"set is read back first.", _LINES["budget"],
          _LINES["rotation_reused"].replace("batches)", "batches — COMPLETE, so generation will be skipped)"),
          f"[checkpoint] resuming at batch 10000/10000 from {_FOLDER} (reusing the stored rotation V)")
    clock.advance(240)
    run.rows([_frame(10_000)])
    _feed(run, _LINES["simulation_complete"])


# ── the table ──
def _templates(node) -> list:
    """Every text a string expression can give, "{}" where a value is put in: a literal, a formatted string, a sum
    of them, either branch of a conditional; anything else in a sum is a value put in."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return ["".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [a + b for a in _templates(node.left) for b in _templates(node.right)]
    if isinstance(node, ast.IfExp):
        return _templates(node.body) + _templates(node.orelse)
    return ["{}"]


def _stringy(node) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _stringy(node.left) or _stringy(node.right)
    if isinstance(node, ast.IfExp):
        return _stringy(node.body) or _stringy(node.orelse)
    return False


def _strings(tree) -> list:
    """``(line, text)`` for every string a module writes, wherever it stands (an argument, an assignment, a value
    returned), read whole: a sum and a conditional of strings once, each of its texts; the docstrings left out."""
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)}
    inside = {id(part) for node in ast.walk(tree) if _stringy(node) and not isinstance(node, ast.Constant)
              for part in ast.walk(node) if part is not node}
    return [(node.lineno, text) for node in ast.walk(tree)
            if _stringy(node) and id(node) not in inside and id(node) not in docstrings
            for text in _templates(node)]


def _source(module: str) -> Path:
    """Where a module's source is: an engine module's by its path, never imported; the training library's by its
    spec, which imports the packages above it."""
    path = REPO / (module.replace(".", "/") + ".py")
    return path if path.is_file() else Path(importlib.util.find_spec(module).origin)


def _holds(text: str, form: str) -> bool:
    """Whether ``text``, a string the engine's source writes, is a row's line whole: the form's fixed words exactly,
    each whole or real number one value put in (``{}``, or a ``%`` code), any other placeholder any text, from the
    first character to the last."""
    one = r"(?:\{\}|%[-+ #0-9.]*[a-zA-Z])"
    parts = []
    for part in re.split(r"(<\w+>)", form):
        named = re.fullmatch(r"<(\w+)>", part)
        if named is None:
            parts.append(re.escape(part))
        elif named.group(1) in readings._WHOLES | readings._REALS:
            parts.append(one)
        else:
            parts.append(r".*?")
    return re.fullmatch("".join(parts), text.lstrip(), re.DOTALL) is not None


def _calls(tree) -> list:
    """``(name, text)`` for every string a call is handed: the called function's own name ("info", "warning",
    "warn", "print") and each text the string can give."""
    return [(node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", ""), text)
            for node in ast.walk(tree) if isinstance(node, ast.Call)
            for arg in node.args if _stringy(arg) for text in _templates(arg)]


# What a row's message may be, by the call that writes its line: a logger's warning or a Python warning, an error,
# a line of information (none, or one of the two that say a training is not saved as it goes), a print (none).
_MESSAGES = {"warning": {"warning"}, "warn": {"warning"}, "error": {"error"}, "info": {None, "information"},
             "print": {None}}
# The rows whose line is built before the call that writes it (assigned, or returned by a function), so no call is
# read for them, each with the message it has: the window's own line of its text file is handed on as a warning.
_BUILT_FIRST = {"fit_epoch": None, "chi_total": None, "chi_none": None, "mem": None, "mem_unavailable": None,
                "text_file_broken": "warning"}


def _formatted(name):
    """For a row whose line the engine builds with a function of its own: that function's line, the values it was
    handed, and the window's literal copy where it keeps one."""
    if name == "fit_epoch":
        from core.SBI import train
        values = {"epoch": 12, "training_loss": -3.41274, "validation_loss": -3.39812, "seconds": 3541.2, "since": 0}
        return train.fit_epoch_line(12, -3.41274, -3.39812, 3541.2, 0), values, _LINES["fit_epoch"]
    from core.SBI.pipeline import _BatchProbeLedger
    if name == "chi_total":
        scope = ("only the batches this process generated; the cache's first 237 batches were committed without "
                 "per-batch counts")
        line = _BatchProbeLedger([(12, 640), (30, 640), (0, 512)], 237).summary_line(scope)
        return line, {"masked": 42, "total": 1792, "share": 2.3, "batches": 3, "scope": scope, "low": 0.0,
                      "high": 4.7, "median": 1.9}, None
    scope = "this process only (no simulation cache)"
    return _BatchProbeLedger().summary_line(scope), {"scope": scope}, None


def _resolve(dotted: str):
    """The object a dotted path names: the longest module of it imported, the rest read as attributes."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            found = getattr(found, name)
        return found
    raise AssertionError(f"nothing is named {dotted}")


@pytest.mark.parametrize("name", (*readings.NAMES, None), ids=lambda name: name or "every-engine-line")
def test_every_reading_matches_the_line_the_engine_writes(name):
    """Each row of the window's table is held to the engine: its line's whole shape (its fixed words exactly, a
    number's place one value, from the first character to the last) is a string the module it names writes, read
    off that module's syntax tree, so a line reworded in the engine, or given more words, fails here; its message is
    what the call that writes the line makes it (a warning, an error, information or none); a line of its form, as
    the engine writes it, is read by that row and by no other; and a row whose line the engine builds with a
    function of its own reads that function's line, with the values the function was handed (an epoch's record
    beside the window's literal copy of it).

    And the other way round (the last case): every string under core/ but the window's own folder that begins as
    the run's lines do ([fit], [checkpoint], [patho], [chi], [mem]), as a call's argument, an assignment or a value
    returned, is the line of a row of the module that writes it, or is named on this test's short list of lines the
    window reads as text, each with its reason. So a line added to the engine with neither fails here. The scanner
    and the matcher are tried on a snippet first, and every entry of the list must still name a line."""
    if name is not None:
        row = next(r for r in readings.ROWS if r.name == name)
        tree = ast.parse(_source(row.module).read_text(encoding="utf-8"))
        assert any(_holds(text, row.form) for _, text in _strings(tree)), (
            f"{row.module} no longer writes the line of {name}: {row.form!r}")
        called = {call for call, text in _calls(tree) if _holds(text, row.form)}
        if name in _BUILT_FIRST:
            assert not called and row.message == _BUILT_FIRST[name], (name, sorted(called), row.message)
        else:
            assert called and all(row.message in _MESSAGES.get(call, ()) for call in called), (
                f"{name} is said by {sorted(called)}; its message is {row.message!r}")
        line = _LINES[name]
        reading = readings.read(line, "info")
        assert reading is not None and reading.name == name, (name, reading)
        assert [r.name for r in readings.ROWS if r.pattern.fullmatch(line.strip())] == [name]
        if row.formatter is not None:
            assert callable(_resolve(row.formatter)), row.formatter
            built, given, literal = _formatted(name)
            if literal is not None:
                assert built == literal, "the window's copy of the line is no longer the engine's"
            reading = readings.read(built, "info")
            assert reading is not None and reading.name == name, built
            assert reading.values == {**reading.values, **given}, (reading.values, given)
        return

    snippet = ast.parse("\n".join([
        'def f(x):',
        '    """[fit] a docstring is no line."""',                             # left out
        '    log.info(f"[fit] saved after pass {x}.")',                          # 3
        '    line = f"[mem] {x}: peak " + ("a" if x else "b")',                 # 4: two texts
        '    return ("[chi] masked: " + ", ".join(x) + "; done")',              # 5: a call put in
        'print("plain", f"{x}")',                                               # 6, 6
    ]))
    assert sorted(_strings(snippet)) == sorted([
        (3, "[fit] saved after pass {}."), (4, "[mem] {}: peak a"), (4, "[mem] {}: peak b"),
        (5, "[chi] masked: {}; done"), (6, "plain"), (6, "{}")]), _strings(snippet)
    form = "[fit] saved after pass <passes>."
    assert _holds("[fit] saved after pass {}.", form), "a string that holds the form"
    assert not _holds("[fit] saved after pass {}. Kept.", form), "words appended"
    assert not _holds("[fit] saved after epoch {}.", form), "a word changed"
    seen, unread = [], []
    for path in sorted((REPO / "core").rglob("*.py")):
        relative = path.relative_to(REPO).as_posix()
        if relative.startswith("core/gui/"):
            continue                     # the window writes none of these lines; its table holds their forms
        module = relative.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        for line, text in _strings(ast.parse(path.read_text(encoding="utf-8"))):
            if not text.lstrip().startswith(_PREFIXES):
                continue
            seen.append(text)
            if any(row.module == module and _holds(text, row.form) for row in readings.ROWS):
                continue
            if any(module == owner and text.lstrip().startswith(start) for owner, start in _TEXT_ONLY):
                continue
            unread.append(f"{relative}:{line}: {text}")
    assert len(seen) >= len([row for row in readings.ROWS if row.form.startswith(_PREFIXES)]), seen
    assert not unread, ("lines the engine writes that no row of the window's table reads and the list of lines read "
                        "as text does not name:\n" + "\n".join(unread))
    for owner, start in _TEXT_ONLY:
        written = [text for _, text in _strings(ast.parse(_source(owner).read_text(encoding="utf-8")))]
        assert any(text.lstrip().startswith(start) for text in written), f"{owner} no longer writes {start!r}"


def test_the_engine_words_the_model_reads_beside_its_table_are_still_the_engines():
    """Four more copies of the engine's words, read by the model outside its table, are held to the engine as its
    rows are, off the syntax tree of the module that writes them: the name of a training batch inside a line, from
    which four rows read their batch; the description of the progress row that counts a training's simulation; the
    training library's counter of the epochs it has trained, the fit's only sign when the library writes no record
    per epoch (read from the library's installed source); and the epochs since the best that a resumed training's
    line gives, from which its end is counted before its first record."""
    pipeline = ast.parse(_source("core.SBI.pipeline").read_text(encoding="utf-8"))
    tags = [text for _, text in _strings(pipeline) if text.startswith("training batch {}/{} [")]
    assert tags, "core.SBI.pipeline no longer names a training batch as the window reads it"
    for tag in tags:
        assert re.fullmatch(readings._BATCH_TAG, tag.replace("{}", "7")), tag
    descriptions = [keyword.value.value for node in ast.walk(pipeline) if isinstance(node, ast.Call)
                    for keyword in node.keywords if keyword.arg == "desc" and isinstance(keyword.value, ast.Constant)]
    assert SIMULATION_ROW in descriptions, descriptions
    library = ast.parse(_source("sbi.inference.trainers.base").read_text(encoding="utf-8"))
    assert any(model._COUNTER.fullmatch(text.replace("{}", "7")) for _, text in _strings(library)), (
        "the training library no longer writes its counter of epochs as the window reads it")
    resuming = next(row.form for row in readings.ROWS if row.name == "fit_resuming")
    fit_state = ast.parse(_source("core.SBI.fit_state").read_text(encoding="utf-8"))
    assert any(_holds(text, resuming) and model._SINCE.search(text.replace("{}", "7"))
               for _, text in _strings(fit_state)), "a resumed training no longer says its epochs since the best so"


def test_a_line_no_row_matches_is_text_and_never_an_error():
    """A line no row matches whole is read as nothing: the start of a row's line, a row's line with more after it,
    and words the engine never writes. Fed to the model, any line at all, at any level but a warning or an error,
    changes no stage, adds no epoch and raises no message; a print on the error stream is no message either."""
    for text in ("[fit] epoch 12", _LINES["fit_saved"] + " Again.", "[budget]", "", "   ", "\x1b[2K",
                 "Training batch COUNT overridden: 40 batches (config default 10000)",
                 "[fit] epoch twelve: training loss -3, validation loss -3, took 1 s, epochs since the best 0",
                 "x" * 10_000):
        assert readings.read(text, "info") is None, text
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock)
    before = _status_line(run)
    _feed(run, "[fit] epoch 12", "Writing record 20261008T190211 at C:\\x", "\x1b[2K", "", level="info")
    _feed(run, _LINES["patho_batch"], "library: rejection: a print on the error stream", level="err")
    assert (_status_line(run), run.epochs(), run.messages(), run.state) == (before, (), (), "running")


def test_the_kept_trainings_lines_are_never_read_as_an_epoch():
    """The lines of the training kept as it goes say "pass" and hold numbers, and share the record's opening; none
    is read as an epoch. A window stop taken at a pass's save is said before that pass's record, which the training
    then says once while it handles the stop: the epochs read and the kept training's passes agree."""
    kept = [name for name in readings.NAMES
            if name.startswith("fit_") and name not in ("fit_epoch", "fit_saving_off", "fit_not_kept")]
    assert len(kept) == 17
    for name in kept:
        assert readings.read(_LINES[name], "info").name == name
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock)
    _fitting(run, clock)
    _feed(run, *(_LINES[name] for name in kept))
    assert run.epochs() == () and run.stage == "Fitting"
    for epoch in (1, 2):
        clock.advance(3780)
        _feed(run, f"[fit] saved after pass {epoch}.", _epoch(epoch, since=0))
    clock.advance(3780)                             # the stop is taken at the third save's line, before it is said
    _feed(run, _epoch(3, since=1), "[fit] the training stopped after pass 3 and is kept as fit 20261011T121000 "
                                   "(stopped on purpose).")
    note = SimpleNamespace(id="20261011T121000", passes=3, resumed=False, saved_here=True, processes=1)
    run.ended("stopped", kept_fit=note)
    assert [record.epoch for record in run.epochs()] == [1, 2, 3] and run.epochs()[-1].epoch == note.passes
    assert run.kept_fit is note
    assert ("Training saved", "after epoch 3", "Fine") in [tuple(vars(row).values()) for row in run.health()]


def test_a_training_reads_through_its_stages_with_their_words(monkeypatch):
    """A training's stage line: each stage "To come" until the line that begins it, "Now" while it runs, then its
    words when done: the rotation "Done", or "Reused from the saved simulation set" when a continued set carries it,
    "The parent posterior's" for a narrowing round, "Off" when the page says the training is not rotated or the
    rotation is passed over; the simulation "Done, 20,480,000 simulations", or "Not needed: the saved simulations
    are used" when the set was complete; the fit "Now, about 63 minutes per epoch" once it has a pace, from its
    records or, when the training library writes none, from the gaps between its counter's values. Saving begins at
    the record whose count since the best reaches the patience, at the record past the epoch limit, or at the
    training library's own word that it converged."""
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock)
    assert (run.state, run.stage) == ("starting", None)
    assert _status_line(run) == [("Rotation", "later", "To come"), ("Simulation", "later", "To come"),
                                 ("Fitting", "later", "To come"), ("Saving", "later", "To come")]
    _feed(run, _LINES["budget"])
    assert (run.state, run.stage, run.began_after_first()) == ("running", None, False)
    _feed(run, _LINES["rotation_begins"])
    assert run.stage == "Rotation" and _status_line(run)[0] == ("Rotation", "now", "Now")
    _feed(run, _LINES["rotation_done"])
    assert _status_line(run)[0] == ("Rotation", "done", "Done")
    _feed(run, _LINES["simulation_writing"])
    run.rows([_frame(0)])
    assert run.stage == "Simulation" and run.began_after_first() and run.simulation_folder() == _FOLDER
    assert _status_line(run)[:2] == [("Rotation", "done", "Done"), ("Simulation", "now", "Now")]
    run.rows([_frame(10_000)])
    _feed(run, _LINES["simulation_complete"])
    assert run.stage == "Fitting" and run.batches_done() == 10_000
    assert _status_line(run)[1:3] == [("Simulation", "done", "Done, 20,480,000 simulations"),
                                      ("Fitting", "now", "Now")]
    _feed(run, _epoch(1, took=3780.0))
    assert _status_line(run)[2] == ("Fitting", "now", "Now, about 63 minutes per epoch")
    _feed(run, *(_epoch(n, since=max(0, n - 3)) for n in range(2, 24)))
    assert run.stage == "Saving" and run.best_epoch() == 3, "the count since the best reached the patience"
    assert _status_line(run)[2:] == [("Fitting", "done", "Done"), ("Saving", "now", "Now")]
    run.ended("finished")
    assert _status_line(run)[3] == ("Saving", "done", "Done") and run.axis() is None

    unrotated = RunModel(_training(facts={"rotated": False}), clock=clock)
    assert _status_line(unrotated)[0] == ("Rotation", "none", "Off")
    passed = RunModel(_training(), clock=clock)
    _feed(passed, _LINES["budget"], _LINES["simulation_writing"])
    assert _status_line(passed)[:2] == [("Rotation", "none", "Off"), ("Simulation", "now", "Now")]

    continued = RunModel(_training(), clock=clock)
    _feed(continued, _LINES["budget"], _LINES["rotation_reused"], _LINES["simulation_resuming"])
    assert _status_line(continued)[:2] == [("Rotation", "done", "Reused from the saved simulation set"),
                                           ("Simulation", "now", "Now")]
    assert continued.batches_done() == 236
    narrowing = RunModel(_training(), clock=clock)
    _feed(narrowing, _LINES["budget"], _LINES["rotation_parent"])
    assert _status_line(narrowing)[0] == ("Rotation", "done", "The parent posterior's")
    complete = RunModel(_training(), clock=clock)
    _feed(complete, _LINES["budget"], _LINES["rotation_reused"].replace("batches)", "batches — COMPLETE, so "
                                                                                    "generation will be skipped)"),
          f"[checkpoint] resuming at batch 10000/10000 from {_FOLDER} (reusing the stored rotation V)",
          _LINES["simulation_complete"])
    assert _status_line(complete)[1] == ("Simulation", "done", "Not needed: the saved simulations are used")

    limited = RunModel(_training(epoch_limit=5), clock=clock)
    _fitting(limited, clock)
    _feed(limited, *(_epoch(n, since=0) for n in range(1, 6)))
    assert limited.stage == "Fitting"
    _feed(limited, _epoch(6, since=0))
    assert limited.stage == "Saving", "the record past the epoch limit"
    converged = RunModel(_training(patience=None), clock=clock)
    _fitting(converged, clock)
    converged.rows([_status("Training neural network. Epochs trained: 1")])
    assert converged.stage == "Fitting" and _status_line(converged)[2] == ("Fitting", "now", "Now")
    clock.advance(3780)                              # the library's counter, with no record: its pace from the gaps
    converged.rows([_status("Training neural network. Epochs trained: 2")])
    assert _status_line(converged)[2] == ("Fitting", "now", "Now, about 63 minutes per epoch")
    converged.rows([_status("Neural network successfully converged after 131 epochs.")])
    assert converged.stage == "Saving"


def test_a_run_with_no_stages_says_and_times_the_count_of_its_driving_row():
    """A run with no stages whose progress row counts says its count, "<done> of <total>", and has a time axis from
    its start by the simulation's rule on that row: no end until enough steps are timed, then a firm one at its own
    pace. A count other than the simulation's is timed over a quarter of it, two steps at the least and twenty, the
    simulation's, at the most."""
    clock = _Clock(_at(8, 19, 2, 11))
    check = RunModel(RunSpec("Check", ("inference", "checks"), name="sbc_1"), clock=clock)
    assert (check.sentence(), check.axis()) == ("Check sbc_1 is starting.", None)
    clock.advance(5)
    check.rows([_frame(0, 40, desc="Calibrating")])
    assert check.sentence() == "Check sbc_1 is running: 0 of 40."
    axis = check.axis()
    assert (axis.start, axis.end_by, axis.unknown, axis.follows) == (
        _at(8, 19, 2, 11), None, "No end time yet: the first steps are being timed.", "")
    for done in range(1, 11):
        clock.advance(30)
        check.rows([_frame(done, 40, desc="Calibrating")])
    assert check.sentence() == "Check sbc_1 is running: 10 of 40."
    axis = check.axis()
    assert axis.end_from == axis.end_by == clock() + timedelta(seconds=30 * 30)
    for total, timed in ((5, 2), (40, 10), (100, 20)):
        counted = RunModel(RunSpec("Check", ("inference", "checks"), name="sbc_2"), clock=clock)
        for done in range(timed + 1):
            counted.rows([_frame(done, total, desc="Calibrating")])
            assert (counted.axis().end_by is None) == (done < timed), (total, done)
            clock.advance(30)


def test_once_a_run_has_ended_nothing_begins_or_moves_a_stage(monkeypatch):
    """An end is the last word on the stage line. A finished run's stages all read done but those passed over,
    among them the saving after a fit the training library counted without a record and ended at its limit
    without a word; and a line, a row or a record that would begin or end a stage, read after any end, moves nothing
    and raises nothing."""
    clock = _Clock(_at(8, 19, 2, 11))
    finished = RunModel(_training(patience=None), clock=clock)
    _fitting(finished, clock)
    finished.rows([_status("Training neural network. Epochs trained: 300")])
    finished.ended("finished")
    before = (finished.stage, _status_line(finished))
    _feed(finished, "Neural network successfully converged after 131 epochs.", _LINES["simulation_complete"])
    finished.rows([_status("Neural network successfully converged after 131 epochs.")])
    assert (finished.stage, _status_line(finished)) == before, "nothing moves after the end"
    assert before == ("Fitting", [("Rotation", "done", "Done"), ("Simulation", "done", "Done, 20,480,000 simulations"),
                                  ("Fitting", "done", "Done"), ("Saving", "done", "Done")])
    for outcome, word in (("stopped", "Stopped"), ("failed", "Failed")):
        cut = RunModel(_training(), clock=clock)
        _simulating(cut, clock)
        cut.ended(outcome)
        _feed(cut, _LINES["simulation_complete"], _epoch(1, since=20))
        assert (cut.stage, _status_line(cut)) == ("Simulation", [
            ("Rotation", "done", "Done"), ("Simulation", "half", word), ("Fitting", "later", "To come"),
            ("Saving", "later", "To come")]), outcome
    _other_rows(monkeypatch)
    cell = RunModel(RunSpec("Study", ("inference", "checks"), name="cell_a", stages=_PARTS), clock=clock)
    _feed(cell, "Writing record 20261008T190211 at C:\\x")
    cell.ended("stopped")
    _feed(cell, _OTHER["part_one"])
    assert _status_line(cell) == [("Checks", "half", "Stopped"), ("Part one", "later", "To come"),
                                  ("Part two", "later", "To come")]


def test_a_stop_asked_while_starting_still_lets_the_first_stage_begin(monkeypatch):
    """A stop asked for before the run's first line (the window closed while the run starts) does not keep its first
    stage from beginning with that line, so the stage the stop cuts short is the one drawn stopped."""
    _other_rows(monkeypatch)
    clock = _Clock(_at(8, 19, 2, 11))
    cell = RunModel(RunSpec("Study", ("inference", "checks"), name="cell_a", stages=_PARTS), clock=clock)
    cell.stopping(True)
    assert (cell.state, cell.stage) == ("stopping", None)
    _feed(cell, "Writing record 20261008T190211 at C:\\x")
    assert (cell.state, cell.stage, cell.sentence()) == (
        "stopping", "Checks", "Stopping: takes effect at the run's next line of output.")
    cell.ended("stopped")
    assert _status_line(cell) == [("Checks", "half", "Stopped"), ("Part one", "later", "To come"),
                                  ("Part two", "later", "To come")]


def test_each_state_says_its_sentence(monkeypatch):
    """One sentence says where the run stands, in the words the page uses: starting, the rotation, the simulation
    with its pace and its end, the fit before its first epoch (with the pace of an earlier training of this size
    when there is one), the fit with its epoch of the expected ones, past the estimate, and the saving. A time
    within seven days carries its weekday and no year, any other its year. A run of another kind says its stage;
    a stop asked for and an end each say theirs, and the stage an end
    cuts short is drawn half done, with the end's word."""
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock)
    assert run.sentence() == "Training retrain_3 is starting."
    _feed(run, _LINES["budget"], _LINES["rotation_begins"])
    assert run.sentence() == "The rotation is being computed before any simulation."
    clock.set(_at(8, 19, 3, 41))
    _feed(run, _LINES["rotation_done"])
    assert run.sentence() == "Training retrain_3 is starting."
    clock.set(_at(8, 19, 3, 50))
    _feed(run, _LINES["simulation_writing"])
    run.rows([_frame(0)])
    assert run.sentence() == "Simulating: batch 0 of 10,000."
    clock.advance(57_715)                            # 9.7 s a batch from here
    run.rows([_frame(5_950)])
    clock.advance(1_940)
    run.rows([_frame(6_150)])
    assert clock() == _at(9, 11, 38, 5)
    assert run.sentence() == ("Simulating: batch 6,150 of 10,000, 9.7 s per batch; the simulations should be done by "
                              "Fri 9 Oct, 22:00.")
    run.stopping(True)
    assert (run.state, run.sentence()) == ("stopping", "Stopping: the finished batches are being saved.")
    run.stopping(False)
    assert run.state == "running" and run.sentence().startswith("Simulating: batch 6,150 of 10,000")

    clock = _Clock(_at(8, 19, 3, 50))
    slow = RunModel(_training(), clock=clock)
    _feed(slow, _LINES["budget"], _LINES["simulation_writing"])
    slow.rows([_frame(0)])
    clock.advance(40_000)                            # 200 s a batch: the end is more than a week away
    slow.rows([_frame(200)])
    assert slow.sentence() == ("Simulating: batch 200 of 10,000, 200.0 s per batch; the simulations should be done "
                               "by 31 Oct 2026, 22:37.")

    def estimate(per, size):
        return (3780.0, "the last training of this size, retrain_aug, took about 63 minutes per epoch") \
            if per == "epoch" else None

    for given, said, bound in ((None, "", "."), (estimate, " At this size an epoch last took about 63 minutes.",
                                                 ", up to about 63 minutes.")):
        clock = _Clock(_at(8, 19, 2, 11))
        fitting = RunModel(_training(), clock=clock, estimate=given)
        _fitting(fitting, clock)
        assert fitting.sentence() == ("The simulations are done. The fit has started; its first epoch has not "
                                      "finished." + said)
        fitting.stopping(True)                       # no epoch measured: the bound is the history's, or none
        assert fitting.sentence() == "Stopping: takes effect when this epoch ends" + bound

    for expected, of in ((_EXPECTED, " of about 130"), (None, "")):
        clock = _Clock(_at(8, 19, 2, 11))
        fitting = RunModel(_training(), clock=clock, expected=expected)
        _fitting(fitting, clock)
        _feed(fitting, *(_epoch(n, since=n % 5) for n in range(1, 63)))
        clock.set(_at(11, 12, 10, 30))
        assert fitting.sentence() == f"Now: Sun 11 Oct, 12:10, running 65 hours, epoch 62{of}."
        fitting.stopping(True)
        assert fitting.sentence() == "Stopping: takes effect when this epoch ends, up to about 63 minutes."
    clock = _Clock(_at(8, 19, 2, 11))
    young = RunModel(_training(), clock=clock)
    _fitting(young, clock)
    _feed(young, _epoch(1, took=600.0))
    clock.set(_at(8, 19, 47, 50))
    assert young.sentence() == "Now: Thu 8 Oct, 19:47, running 45 minutes, epoch 1."

    clock = _Clock(_at(13, 9, 3, 51))                # the fit begins at 09:06:30, after the simulation's lines
    past = RunModel(_training(), clock=clock, expected=_EXPECTED)
    _fitting(past, clock)
    assert clock() == _at(13, 9, 6, 30)
    for n in range(1, 153):
        took = 600.0 if n <= 142 else 3780.0
        clock.advance(took)
        _feed(past, _epoch(n, since=n % 3, took=took))
        if n == 130:
            assert past.sentence().endswith("epoch 130 of about 130.")
        if n == 140:                                 # past the estimate, still inside its range
            assert clock() == _at(14, 8, 26, 30)
            assert past.sentence() == ("Epoch 140. The estimate was about 130. The fit ends by itself 20 epochs after "
                                       "its last improvement: not before Wed 14 Oct, 11:26.")
            axis = past.axis()                       # the range would end at epoch 150; it cannot end before 158
            assert axis.end_from == axis.end_by == clock() + timedelta(seconds=18 * 600) > axis.now, "not late yet"
    assert clock() == _at(14, 19, 16, 30)
    assert past.sentence() == ("Epoch 152. The estimate was about 130. The fit ends by itself 20 epochs after its last "
                               "improvement: not before Thu 15 Oct, 14:10.")
    _feed(past, _epoch(153, since=20))
    assert past.sentence() == "The fit ended after 153 epochs. The posterior is being saved."
    converged = RunModel(_training(), clock=clock)
    _fitting(converged, clock)
    converged.feed([("Neural network successfully converged after 131 epochs.", "info")])
    assert converged.sentence() == "The fit ended after 131 epochs. The posterior is being saved."

    _other_rows(monkeypatch)
    cell = RunModel(RunSpec("Study", ("inference", "checks"), name="cell_a", stages=_PARTS), clock=clock)
    assert cell.sentence() == "Study cell_a is starting."
    _feed(cell, "Writing record 20261008T190211 at C:\\x")
    assert cell.sentence() == "Study cell_a is running: Checks."
    _feed(cell, _OTHER["part_one"])
    assert cell.sentence() == "Study cell_a is running: Part one."
    assert _status_line(cell) == [("Checks", "done", "Done"), ("Part one", "now", "Now"),
                                  ("Part two", "later", "To come")]
    card = RunModel(RunSpec("Card test", ("inference", "checks")), clock=clock)
    card.set_stage("Simulation")
    assert (card.stage, card.sentence()) == ("Simulation", "Card test is running: Simulation.")

    for outcome, said, simulation in (
            ("finished", "Training retrain_3 finished.", ("done", "Done, 20,480,000 simulations")),
            ("stopped", "Training retrain_3 was stopped.", ("half", "Stopped")),
            ("failed", "Training retrain_3 failed.", ("half", "Failed")),
            ("not seen to end", "Training retrain_3 was not seen to end.", ("half", "Not seen to end"))):
        ending = RunModel(_training(), clock=clock)
        _feed(ending, _LINES["budget"], _LINES["simulation_writing"])
        ending.ended(outcome)
        assert (ending.state, ending.outcome, ending.sentence()) == ("ended", outcome, said)
        assert _status_line(ending)[:2] == [("Rotation", "none", "Off"), ("Simulation", *simulation)], outcome
    with pytest.raises(ValueError):
        RunModel(_training(), clock=clock).ended("vanished")
    assert model.IDLE.state == "idle" and not model.IDLE.live and not model.IDLE.unacknowledged_end
    assert [model.RunStatus(state=state).live for state in model.STATES] == [
        False, True, True, True, True, False, False, False]
    assert model.RunStatus(state="ended", outcome="failed").unacknowledged_end
    assert not model.RunStatus(state="ended", acknowledged=True).unacknowledged_end
    assert model.RunStatus(state="not_seen").unacknowledged_end
    spec = _training()
    called = spec.with_call(len, ["a"], {"b": 1})
    assert (called.fn, called.args, called.kwargs, called.name, spec.fn) == (len, ("a",), {"b": 1}, "retrain_3", None)


def test_the_simulations_end_is_firm_and_paced_on_the_last_two_hundred_batches():
    """The simulation's end is firm: earliest and latest both now plus the batches left at the pace of the newest
    200 batches of this try, recomputed at every look, so it is never late. Until 20 batches are timed the pace is
    the history's for this size, and with none no end is known. A continued set times from where it resumed, and
    counts the saves it passes from there. Every moment carries its zone, so the time axis can draw them."""
    from core.gui.widgets.time_axis import axis_layout
    clock = _Clock(_at(8, 19, 3, 50))
    run = RunModel(_training(), clock=clock)
    _feed(run, _LINES["budget"], _LINES["simulation_writing"])
    run.rows([_frame(0)])
    axis = run.axis()
    assert (axis.start, axis.now, axis.end_from, axis.end_by, axis.unknown) == (
        _at(8, 19, 3, 50), _at(8, 19, 3, 50), None, None, "No end time yet: the first batches are being timed.")
    clock.advance(19 * 30)
    run.rows([_frame(19)])
    assert run.axis().end_by is None, "19 batches are not yet timed"
    clock.advance(30)
    run.rows([_frame(20)])
    assert run.axis().end_by == clock() + timedelta(seconds=9_980 * 30.0)
    clock.advance(279 * 20)                          # to 299 at 20 s a batch, one of 100 s, then 200 at 9.7 s
    run.rows([_frame(299)])
    clock.advance(100)
    run.rows([_frame(300)])
    clock.advance(1_940)
    run.rows([_frame(500)])
    axis = run.axis()                                # batches 300 to 500 exactly: one more would take in the slow one
    assert axis.end_from == axis.end_by == clock() + timedelta(seconds=9_500 * 9.7) and axis.unknown == ""
    clock.advance(600)                               # no batch for ten minutes: the end moves on with the clock
    later = run.axis()
    assert later.end_by == clock() + timedelta(seconds=9_500 * 9.7) and later.end_by > later.now
    assert all(moment.tzinfo is not None for moment in (later.start, later.now, later.end_from, later.end_by))
    assert axis_layout(later.start, later.now, later.end_from, later.end_by, 600, len)["late"] is False

    asked = []

    def estimate(per, size):
        asked.append((per, size))
        return (9.7, "the last training of this size, retrain_aug, took 9.7 s per batch") if per == "batch" else None

    continued = RunModel(_training(facts={**_training().facts, "cadence": 50}), clock=clock, estimate=estimate)
    _feed(continued, _LINES["budget"], _LINES["simulation_resuming"])
    continued.rows([_frame(236)])
    assert continued.axis().end_by == clock() + timedelta(seconds=(10_000 - 236) * 9.7), "the history's pace"
    assert ("batch", {"per_batch": 2_048, "simulations": 20_480_000, "network": (256, 10)}) in asked
    clock.advance(19 * 5)
    continued.rows([_frame(255)])
    assert continued.axis().end_by == clock() + timedelta(seconds=(10_000 - 255) * 9.7)
    clock.advance(5)
    continued.rows([_frame(256)])
    assert continued.axis().end_by == clock() + timedelta(seconds=(10_000 - 256) * 5.0), "its own pace from 236"
    assert (continued.batches_done(), continued.saves_passed()) == (256, 1), "resumed at 236: the save at 250"
    assert len([a for a in asked if a[0] == "batch"]) == 1, "the history is read once for a size"
    _feed(run, _LINES["stopping"])
    assert run.axis() is not None and run.saves_passed() == 10, "a save passed at each 50 batches"


def test_the_fits_end_is_a_range_one_patience_either_side_of_the_expected_epochs():
    """The fit's end, from the median time of its newest ten epochs: it cannot end before its count since the best
    reaches the patience; with the expected epochs, the range runs from the later of that and the expected epochs
    less one patience to the expected epochs plus one patience; never past the epoch limit plus one. Before the
    first epoch the pace is the history's for this size (none: no end is known); with no expected epochs only when
    it cannot end before is said; past the range the axis is late, due at the record that closed it, or, with that
    record missing, when it should have come."""
    clock = _Clock(_at(8, 19, 2, 11))
    bare = RunModel(_training(), clock=clock)
    _fitting(bare, clock)
    began = clock()
    axis = bare.axis()
    assert (axis.start, axis.end_from, axis.end_by, axis.unknown) == (
        began, None, None, "No end time yet: the first epoch has not finished.")

    def estimate(per, size):
        return (3780.0, "the last training of this size took about 63 minutes per epoch") if per == "epoch" else None

    hour = timedelta(seconds=3780)
    first = RunModel(_training(), clock=clock, estimate=estimate, expected=_EXPECTED)
    _fitting(first, clock)
    began = clock()
    axis = first.axis()
    assert (axis.start, axis.end_from, axis.end_by, axis.unknown) == (began, began + 110 * hour, began + 150 * hour, "")
    assert axis.follows == "About 130 epochs: the last training of this kind, retrain_aug, ran 130."

    clock = _Clock(_at(12, 5, 6, 51))                # the fit begins at 05:09:30, after the simulation's lines
    alone = RunModel(_training(), clock=clock)
    _fitting(alone, clock)
    for n in range(1, 11):
        clock.advance(3780)
        _feed(alone, _epoch(n, since=min(n - 1, 3)))
    assert clock() == _at(12, 15, 39, 30)
    axis = alone.axis()
    assert (axis.start, axis.end_from, axis.end_by) == (_at(12, 5, 9, 30), _at(13, 9, 30, 30), None)
    assert axis.unknown == ("Cannot end before Tue 13 Oct, 09:30. No expected number of epochs was given, and there "
                            "is no earlier training of this kind.")
    assert axis.follows == ""

    clock = _Clock(_at(8, 19, 2, 11))
    ranged = RunModel(_training(), clock=clock, expected=_EXPECTED)
    _fitting(ranged, clock)
    for n in range(1, 63):                           # 52 short epochs, then ten of 63 minutes
        took = 1000.0 if n <= 52 else 3780.0
        clock.advance(took)
        _feed(ranged, _epoch(n, since=4 if n == 62 else 0, took=took))
    axis = ranged.axis()
    assert (axis.end_from, axis.end_by) == (clock() + 48 * hour, clock() + 88 * hour), "epochs 110 and 150"
    for n in range(63, 101):
        clock.advance(3780)
        _feed(ranged, _epoch(n))
    axis = ranged.axis()
    assert (axis.end_from, axis.end_by) == (clock() + 20 * hour, clock() + 50 * hour), "cannot end before epoch 120"
    clock.advance(5000)
    _feed(ranged, _epoch(101, took=5000.0))          # one long epoch among the newest ten moves no median
    axis = ranged.axis()
    assert (axis.end_from, axis.end_by) == (clock() + 20 * hour, clock() + 49 * hour)

    clock = _Clock(_at(8, 19, 2, 11))
    limited = RunModel(_training(epoch_limit=60), clock=clock, expected=_EXPECTED)
    _fitting(limited, clock)
    for n in range(1, 51):
        clock.advance(3780)
        _feed(limited, _epoch(n, since=3 if n == 50 else 0))
    axis = limited.axis()
    assert axis.end_from == axis.end_by == clock() + 11 * hour, "never past epoch 61"

    clock = _Clock(_at(8, 19, 2, 11))
    paced = RunModel(_training(), clock=clock)
    _fitting(paced, clock)
    for n, took in enumerate((100.0, *[3000.0] * 5, *[4000.0] * 5), start=1):
        clock.advance(took)
        _feed(paced, _epoch(n, took=took))
    assert paced.axis().end_from == clock() + timedelta(seconds=20 * 3500), (
        "the median of the newest ten, 3,000 s and 4,000 s five times each: one epoch fewer or more moves it")

    clock = _Clock(_at(8, 19, 2, 11))
    late = RunModel(_training(), clock=clock, expected=_EXPECTED)
    _fitting(late, clock)
    for n in range(1, 153):
        clock.advance(3780)
        _feed(late, _epoch(n, since=n % 3))
        if n == 150:
            closed = clock()
    axis = late.axis()
    assert axis.end_from == axis.end_by == closed and axis.now > axis.end_by
    from core.gui.widgets.time_axis import axis_layout
    assert axis_layout(axis.start, axis.now, axis.end_from, axis.end_by, 600, len)["late"] is True

    clock = _Clock(_at(8, 19, 2, 11))
    skipped = RunModel(_training(), clock=clock, expected=_EXPECTED)
    _fitting(skipped, clock)
    for n in (*range(1, 150), 151, 152):             # the record of epoch 150, which closes the range, is missing
        clock.advance(3780 * (2 if n == 151 else 1))
        _feed(skipped, _epoch(n, since=n % 3))
    axis = skipped.axis()
    assert axis.end_from == axis.end_by == clock() - 2 * hour < axis.now, "due when epoch 150 should have ended"


def test_the_expected_epochs_typed_on_the_training_page_come_before_the_last_training_of_its_kind():
    """The expected epochs a person types on the Training page, which its run's spec hands on, are the ones the fit's
    end is drawn from, in the page's own words, even where a finished training of the same kind gives a number; with
    none typed, that training's number is the one."""
    def estimate(per, size):
        return (3780.0, "the last training of this size took about 63 minutes per epoch") if per == "epoch" else None

    for spec, said in ((_training(expected_epochs=90), "About 90 epochs: the number given on the Training page."),
                       (_training(), "About 130 epochs: the last training of this kind, retrain_aug, ran 130.")):
        clock = _Clock(_at(8, 19, 2, 11))
        run = RunModel(spec, clock=clock, estimate=estimate, expected=_EXPECTED)
        _fitting(run, clock)
        assert (run.expected_epochs(), run.axis().follows) == (int(said.split()[1]), said), run.axis()


def test_a_resumed_fit_counts_from_the_pass_it_resumed_after():
    """A kept training resumed says the pass it resumes after and its epochs since the best. Before the first record
    of this process its sentence and its end count from there, as its records then do: resumed after pass 40, two
    passes since the best, the range runs from epoch 110 to 150; with no expected epochs it cannot end before 18
    more, or 21 when no loss so far was a finite number, as before a fit's first epoch."""
    def estimate(per, size):
        return (3780.0, "the last training of this size took about 63 minutes per epoch") if per == "epoch" else None

    hour = timedelta(seconds=3780)
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock, estimate=estimate, expected=_EXPECTED)
    _resumed(run, clock)
    began = clock()
    assert run.stage == "Fitting" and run.epochs() == ()
    assert run.sentence() == "Now: Thu 8 Oct, 19:06, running 4 minutes, epoch 40 of about 130."
    axis = run.axis()
    assert (axis.start, axis.end_from, axis.end_by) == (began, began + 70 * hour, began + 110 * hour)
    for n in (41, 42):
        clock.advance(3780)
        _feed(run, _epoch(n, since=n - 38))
    assert run.sentence() == "Now: Thu 8 Oct, 21:12, running 2 hours, epoch 42 of about 130."
    axis = run.axis()
    assert (axis.start, axis.end_from, axis.end_by) == (began, clock() + 68 * hour, clock() + 108 * hour)
    for progress, least in (("best validation loss -3.412, 2 passes since the best", 18),
                            ("no finite validation loss yet", 21)):
        clock = _Clock(_at(8, 19, 2, 11))
        alone = RunModel(_training(), clock=clock, estimate=estimate)
        _resumed(alone, clock, progress)
        assert alone.sentence() == "Now: Thu 8 Oct, 19:06, running 4 minutes, epoch 40.", progress
        assert alone.axis().end_from == clock() + least * hour, progress


def test_a_resumed_fit_past_its_range_is_due_no_earlier_than_its_start_here():
    """A fit resumed past its expected range has no record, in this process, of the epoch that closed the range: its
    axis is late, due no earlier than the fit began here, never before the axis starts."""
    from core.gui.widgets.time_axis import axis_layout
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock, expected=_EXPECTED)
    _resumed(run, clock, "best validation loss -3.412, 3 passes since the best", passes=155)
    for n in (156, 157):
        clock.advance(3780)
        _feed(run, _epoch(n, since=n - 152))
    axis = run.axis()
    assert axis.end_from == axis.end_by == axis.start == clock() - timedelta(seconds=2 * 3780) < axis.now
    assert axis_layout(axis.start, axis.now, axis.end_from, axis.end_by, 600, len)["late"] is True


def test_the_axis_names_what_follows_the_stage_running():
    """Under the simulation's axis, the fit that follows it, from the history's pace of an epoch at this size and
    the expected epochs, one patience either side, in the unit of the shorter: "Then the fit: about 5 to 7 days.";
    nothing without the pace or without the expected epochs. Under the fit's, where its expected epochs come from.
    The rotation and the saving have no axis."""
    def paced(seconds):
        return lambda per, size: (seconds, "the last training of this size took that long") if per == "epoch" else None

    for seconds, expected, patience, said in (
            (3780.0, _EXPECTED, 20, "Then the fit: about 5 to 7 days."),
            (600.0, (30, "about 30 epochs: the last training of this kind, a, ran 30"), 5,
             "Then the fit: about 4 to 6 hours."),
            (120.0, (30, "about 30 epochs: the last training of this kind, a, ran 30"), 5,
             "Then the fit: about 50 to 70 minutes.")):
        clock = _Clock(_at(8, 19, 2, 11))
        run = RunModel(_training(patience=patience), clock=clock, estimate=paced(seconds), expected=expected)
        _feed(run, _LINES["budget"], _LINES["rotation_begins"])
        assert run.axis() is None
        _feed(run, _LINES["rotation_done"], _LINES["simulation_writing"])
        run.rows([_frame(0)])
        assert run.axis().follows == said
    for estimate, expected in ((None, _EXPECTED), (paced(3780.0), None)):
        clock = _Clock(_at(8, 19, 2, 11))
        run = RunModel(_training(), clock=clock, estimate=estimate, expected=expected)
        _simulating(run, clock)
        assert run.axis().follows == ""
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock, expected=_EXPECTED)
    _fitting(run, clock)
    _feed(run, _epoch(1))
    assert run.axis().follows == "About 130 epochs: the last training of this kind, retrain_aug, ran 130."
    _feed(run, _epoch(2, since=20))
    assert run.stage == "Saving" and run.axis() is None


def _health(run) -> list:
    return [(row.measure, row.now, row.state) for row in run.health()]


def test_the_health_table_reads_its_four_measures():
    """A training's health: failed simulations as a share of those simulated ("Fine" up to 1 %), since the batch a
    continued run resumed at, or over every run of the set once the earlier ones are handed in; unusable driven
    recordings once simulation ends, as the comparison with the audit reads them; the graphics card's largest peak of its memory with the
    limit, during simulation once the fit has begun, "Look closer" once a batch had to be split or failed whole;
    and the training saved as it goes, "Look closer" after a failed save until the next save. A run that simulates
    no training rows has none."""
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(), clock=clock)
    assert _health(run) == [("Failed simulations", "None so far", "Fine"),
                            ("Unusable driven recordings", "Counted when simulation ends", ""),
                            ("Graphics-card memory", "Not measured yet", "")]
    _simulating(run, clock)
    _feed(run, _LINES["patho_batch"], _LINES["mem"])
    assert _health(run) == [("Failed simulations", "0.15 %", "Fine"),
                            ("Unusable driven recordings", "Counted when simulation ends", ""),
                            ("Graphics-card memory", "10.4 of 15.9 GiB, limit 6 GiB", "Fine")]
    _feed(run, _LINES["mem"].replace("10.42", "9.10"), _LINES["mem_unavailable"])
    assert _health(run)[2] == ("Graphics-card memory", "10.4 of 15.9 GiB, limit 6 GiB", "Fine"), "the largest peak"
    _feed(run, _LINES["oom_split_simulation"], level="warning")
    assert _health(run)[2][2] == "Look closer"
    _feed(run, "[patho] batch 6200: 9 new pathological trajectorie(s) -- 200,000 non-finite, 6,450 exactly constant, "
               "0 over 1e+06 in magnitude, of 12,697,600 simulated", level="warning")
    assert _health(run)[0] == ("Failed simulations", "1.63 %", "Look closer")
    _feed(run, _LINES["patho_total"], _LINES["chi_total"], _LINES["simulation_complete"])
    assert _health(run)[:2] == [("Failed simulations", "0.15 %", "Fine"),
                                ("Unusable driven recordings", "There is no audit of the prior in use to compare with. "
                                 "The simulation set holds 40.1 % unusable driven recordings. Run the audit in "
                                 "step 4, Checks, when this run has ended.", "Waiting for the audit")]
    assert _health(run)[2] == ("Graphics-card memory", "10.4 of 15.9 GiB, limit 6 GiB, during simulation",
                               "Look closer")
    assert len(_health(run)) == 3, "the training saved shows once it is saved"
    _feed(run, "[fit] saved after pass 40.")
    assert _health(run)[3] == ("Training saved", "after epoch 40", "Fine")
    _feed(run, "[fit] the last save failed: OSError: [Errno 28] No space left on device; the kept training stands at "
               "pass 40.", level="warning")
    assert _health(run)[3] == ("Training saved", "epoch 40; the last save failed", "Look closer")
    _feed(run, "[fit] saved after pass 42.")
    assert _health(run)[3] == ("Training saved", "after epoch 42", "Fine")

    unkept = RunModel(_training(), clock=clock)
    _fitting(unkept, clock)
    _feed(unkept, _LINES["fit_save_failed_nothing_kept"], level="warning")
    assert _health(unkept)[-1] == ("Training saved", "nothing kept yet; the last save failed", "Look closer")
    unsaved = RunModel(_training(), clock=clock)
    _feed(unsaved, _LINES["fit_not_kept"])
    _fitting(unsaved, clock)
    _feed(unsaved, _LINES["chi_none"])
    assert _health(unsaved)[1] == ("Unusable driven recordings", "Not compared: no driven recordings were counted.",
                                   "Not compared")
    assert [measure for measure, _, _ in _health(unsaved)] == [
        "Failed simulations", "Unusable driven recordings", "Graphics-card memory"]
    assert unsaved.fit_not_saved() and not run.fit_not_saved()

    continued = RunModel(_training(facts={"observation": "forced"}), clock=clock)
    _feed(continued, _LINES["budget"], _LINES["simulation_resuming"], _LINES["patho_batch"])
    assert _health(continued)[0] == ("Failed simulations", "0.15 % since batch 236", "Fine")
    assert [measure for measure, _, _ in _health(continued)] == ["Failed simulations", "Graphics-card memory"]
    continued.set_earlier(((30_000, 485_376), (1_000, 100_000)))
    assert _health(continued)[0] == ("Failed simulations", "0.38 % over 3 runs", "Fine"), "49,450 of 13,180,576"
    assert RunModel(RunSpec("Check", ("inference", "checks")), clock=clock).health() == ()


def test_a_runs_failed_simulations_are_counted_over_every_try_it_made():
    """The engine counts a run's failed simulations from nought in each of its calls, and each try of a run the window
    tries again after the graphics card ran out of memory is a call of its own. The run counts them over every try it
    made, each try's last count added to those of the tries before it, since the batch its first try resumed its
    simulation set at, wherever a later try resumed it: its health says so, and the count its history keeps
    (``failed``) is the same. A batch a later try simulates again is counted again, as it was simulated again. A run
    tried again that has counted nothing has no count."""
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_training(facts={"observation": "forced"}), clock=clock)
    _feed(run, _LINES["budget"], _LINES["simulation_resuming"], _LINES["patho_batch"])
    assert (run.failed(), _health(run)[0]) == ((18_450, 12_595_200), ("Failed simulations", "0.15 % since batch 236",
                                                                       "Fine"))
    run.trying(True)
    run.trying(False)                                  # the next try, a new call of the engine's, counting from nought
    _feed(run, _LINES["simulation_resuming"].replace("236/10000", "300/10000"),
          "[patho] batch 320: 2 new pathological trajectorie(s) -- 1,000 non-finite, 50 exactly constant, 0 over 1e+06 "
          "in magnitude, of 409,600 simulated")
    assert (run.failed(), _health(run)[0]) == ((19_500, 13_004_800), ("Failed simulations", "0.15 % since batch 236",
                                                                       "Fine")), "the last try's count alone"
    untried = RunModel(_training(facts={"observation": "forced"}), clock=clock)
    _feed(untried, _LINES["budget"])
    untried.trying(True)
    untried.trying(False)
    assert (untried.failed(), _health(untried)[0]) == (None, ("Failed simulations", "None so far", "Fine"))


def _openings(run, now) -> list:
    from core.gui.widgets.message_row import opening
    return [opening(model.LEADS[message.kind], message.when, now) for message in run.messages()]


def test_messages_are_the_windows_own_sentences_newest_first_and_the_rest_from_the_engine():
    """A warning or an error is a message, in the window's own words where its row has them, else "From the
    engine:" and the line as it stands, whatever its logger; two lines of information that say a training is not
    saved as it goes are messages too. A print never is. Messages that differ only in their numbers are one, with
    a count, said again as the newest; unusable driven recordings are one message whose sentence counts them, never
    summed; the newest 50 are kept, newest first, each opening with its kind and when it was said."""
    clock = _Clock(_at(11, 12, 10, 30))
    run = RunModel(_training(), clock=clock)
    for name, said in (
            ("patho_batch", "Failed simulations: 3 more in batch 6,150."),
            ("oom_split_simulation", "Batch 6,151 did not fit in the graphics card's memory and was run in smaller "
                                     "pieces."),
            ("oom_split_rows", "Batch 6,151 did not fit in the graphics card's memory and was run in smaller pieces."),
            ("save_put_off", "The save of the simulations at batch 6,150 was put off to the next save."),
            ("fit_save_failed", "The last save of the training failed (OSError: [Errno 28] No space left on device); "
                                "the kept training stands at epoch 40."),
            ("fit_save_failed_nothing_kept", "The last save of the training failed (OSError: [Errno 28] No space left "
                                             "on device); nothing of it is kept yet."),
            ("fit_folder_left", "A folder of a training that was not kept could not be removed; Records lists it as "
                                "a leftover to clear."),
            ("fit_resume_fallback", "The newest saved epoch of the kept training could not be read; it resumes from "
                                    "the epoch before it, epoch 39."),
            ("fit_no_summary", "This version of the training library gives no line per epoch, so the fit's epochs, "
                               "pace and loss are not shown."),
            ("fit_record_skipped", "An epoch's record could not be read from the training library (KeyError: "
                                   "'epoch_durations_sec'), so not every epoch is shown."),
            ("text_file_broken", "The run's text file could not be written (OSError: [Errno 28] No space left on "
                                 "device); the full text is still on the page."),
            ("chi_batch", "Unusable driven recordings were reported in 1 batch (latest: batch 6,150, 9,120 of "
                          "22,528).")):
        fresh = RunModel(_training(), clock=clock)
        _feed(fresh, _LINES[name], level="warning")
        assert [(m.kind, m.sentence, m.count) for m in fresh.messages()] == [("warn", said, 1)], name
    fresh = RunModel(_training(), clock=clock)
    _feed(fresh, _LINES["batch_failed"], level="error")
    assert [(m.kind, m.sentence) for m in fresh.messages()] == [
        ("err", "Batch 237 failed for lack of graphics-card memory and is being run again after a pause.")]
    for name, said in (
            ("fit_saving_off", "This training is not saved as it goes: a stop or a failure during its fit loses the "
                               "fit."),
            ("fit_not_kept", "Its simulation set is not kept (checkpointing is off), so this training is not saved as "
                             "it goes: a stop or a failure during its fit loses the fit.")):
        fresh = RunModel(_training(), clock=clock)
        _feed(fresh, _LINES[name])
        assert [(m.kind, m.sentence) for m in fresh.messages()] == [("info", said)], name
    for name in ("fit_listing_failed", "fit_mark_failed", "fit_stop_write_failed", "fit_finish_mark_failed",
                 "fit_remove_failed"):
        assert "pass" not in _LINES[name] and readings.sentence(readings.read(_LINES[name], "warning")) is None
        fresh = RunModel(_training(), clock=clock)
        _feed(fresh, _LINES[name], level="warning")
        assert [m.sentence for m in fresh.messages()] == [f"From the engine: {_LINES[name]}"], name

    rejection = ("library: rejection: Only 0.5% proposal samples were accepted. It may take a long time to collect "
                 "the remaining 1000 samples.")
    _feed(run, rejection, level="warning")
    _feed(run, "UserWarning: Only 3.2 GiB free where the training checkpoint needs about 10.3 GiB", level="warning")
    for level in ("info", "err"):
        _feed(run, _LINES["patho_batch"], rejection, "a line no row reads", level=level)
    assert [(m.kind, m.sentence) for m in run.messages()] == [
        ("warn", "From the engine: UserWarning: Only 3.2 GiB free where the training checkpoint needs about 10.3 GiB."),
        ("warn", f"From the engine: {rejection}")]
    clock.advance(60)
    _feed(run, rejection.replace("0.5%", "0.4%").replace("1000", "980"), level="warning")
    assert [(m.sentence, m.count, m.when) for m in run.messages()][0] == (
        f"From the engine: {rejection.replace('0.5%', '0.4%').replace('1000', '980')}", 2, clock())
    assert len(run.messages()) == 2, "the newest said again, at the top, counted"
    _feed(run, _LINES["chi_batch"], _LINES["chi_batch"].replace("6150/", "6152/").replace("9120/", "9000/"),
          level="warning")
    assert run.messages()[0].sentence == ("Unusable driven recordings were reported in 2 batches (latest: batch 6,152, "
                                          "9,000 of 22,528).")
    _feed(run, _LINES["batch_failed"], level="error")
    assert _openings(run, clock())[:2] == ["Error, Sun 11 Oct, 12:11.", "Attention, Sun 11 Oct, 12:11."]
    assert _openings(run, clock())[-1] == "Attention, Sun 11 Oct, 12:10."

    many = RunModel(_training(), clock=clock)
    words = [f"{'abcdefghijklmnopqrstuvwxyz'[n // 26]}{'abcdefghijklmnopqrstuvwxyz'[n % 26]}" for n in range(60)]
    _feed(many, *(f"warning {word}" for word in words), level="warning")
    assert [m.sentence for m in many.messages()] == [f"From the engine: warning {word}." for word in words[::-1][:50]]
    assert model.MESSAGES_KEPT == 50


def test_a_message_that_came_again_says_how_many_times_and_each_message_is_one_paragraph(tmp_path):
    """On the run's page a message of a kind that came more than once says how many times after its date, in its
    bold opening, the date the newest's ("Attention, Sun 11 Oct, 12:13 (4 times)."); one that came once says no
    count; the unusable driven recordings, whose sentence counts the batches that reported them, never say their
    count twice. A library's warning written for a console, with its own line breaks and indentation, is one
    paragraph on the page, each run of white space in it one space, while the run's full text and its text file keep
    its words exactly as they came. Drawn again from the run's two files alone, past, the page says the same counts
    and the same paragraphs."""
    from core.gui.run import history
    from core.gui.run.view import _entries
    from core.gui.widgets.message_row import opening
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(11, 12, 10, 30))
    held, host = _controller_on(tmp_path, clock), build_run_host()
    view, text, stand_in = host.run_view, RunText(held), StandIn()
    rejection = ("library: rejection: Only 0.500% proposal samples were accepted. It\n"
                 "                        may take a long time to collect the remaining 9950\n"
                 "                        samples. You can prevent long runtimes by\n"
                 "                        setting `max_sampling_time` to limit runtime.")
    once = "UserWarning: Only 3.2 GiB free where the training checkpoint needs about 10.3 GiB"
    start_run(host, stand_in, spec=_training())

    def said(line):
        before = text.texts().count(line)
        stand_in.say(line, "warning")
        turn_until(app, lambda: text.texts().count(line) > before)

    for batch in range(4):                              # each kind four times, a minute apart, each with its numbers
        said(_LINES["patho_batch"].replace("6149", str(6149 + batch)).replace("3 new", f"{3 + batch} new"))
        said(_LINES["chi_batch"].replace("6150/", f"{6150 + batch}/").replace("9120/", f"{9120 - batch}/"))
        clock.advance(60)
    said(once)
    said(rejection)
    turn_until(app, lambda: len(view.message_rows()) == 4)
    shown = [row.sentence.plain_text() for row in view.message_rows()]
    paragraph = ("From the engine: library: rejection: Only 0.500% proposal samples were accepted. It may take a long "
                 "time to collect the remaining 9950 samples. You can prevent long runtimes by setting "
                 "`max_sampling_time` to limit runtime.")
    assert shown == [
        f"Attention, Sun 11 Oct, 12:14. {paragraph}",
        "Attention, Sun 11 Oct, 12:14. From the engine: UserWarning: Only 3.2 GiB free where the training checkpoint "
        "needs about 10.3 GiB.",
        "Attention, Sun 11 Oct, 12:13. Unusable driven recordings were reported in 4 batches (latest: batch 6,153, "
        "9,117 of 22,528).",
        "Attention, Sun 11 Oct, 12:13 (4 times). Failed simulations: 6 more in batch 6,153."], shown
    assert (opening("Attention", None, times=2), opening("Error", None, times=1_200)) == (
        "Attention (2 times).", "Error (1,200 times)."), "a count with no date"
    written = [said for _moment, level, said in _entries(tmp_path / "runs" / f"{held.status.run}.txt")
               if level == "warning"]
    assert (rejection in "\n".join(view.full_text.lines()), written[-1]) == (True, rejection), (
        "the run's full text or its text file does not keep the warning's words as they came", written[-1:])
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    record = history.read(tmp_path / "runs" / f"{held.status.run}.json")
    view.show_past(record, tmp_path / "runs" / f"{held.status.run}.txt", clock=clock)
    assert (view.mode, [row.sentence.plain_text() for row in view.message_rows()]) == ("past", shown), (
        "drawn from the run's files, the page does not say the same counts and paragraphs")


def test_silence_is_said_in_minutes_and_needs_you_after_its_limit():
    """A run that says nothing, and whose solver does not move, is told: outside the fit "Attention" after 45 s and
    "needs you" after 10 minutes; in the fit it is information while the silence is shorter than twice the last
    epoch's time, and needs you from there, never while no epoch's time is known. Always in minutes or longer, never
    in seconds. The next line, row or step of the solver clears it, and an ended run is never silent."""
    clock = _Clock(_at(11, 12, 0, 0))
    run = RunModel(_training(), clock=clock)
    _simulating(run, clock)
    clock.advance(44)
    run.tick()
    assert run.messages() == () and run.needs_you() is None
    clock.advance(1)
    run.tick()
    assert [(m.kind, m.sentence, m.when) for m in run.messages()] == [("warn", "No output for 1 minute.", clock())]
    raised = clock()
    clock.advance(12 * 60 - 45 - 1)
    run.tick()
    assert [(m.sentence, m.when) for m in run.messages()] == [("No output for 12 minutes.", raised)]
    assert run.needs_you() == "No output for 12 minutes.", "past ten minutes"
    run.solver(1_000)
    run.solver(1_000)
    run.tick()
    assert run.messages()[0].sentence == "No output for 12 minutes.", "a solver count that did not move"
    run.solver(1_001)
    run.tick()
    assert run.messages() == () and run.needs_you() is None, "a step of the solver clears it"
    clock.advance(599)
    run.tick()
    assert run.needs_you() is None and run.messages()[0].sentence == "No output for 10 minutes."
    clock.advance(1)
    run.tick()
    assert run.needs_you() == "No output for 10 minutes."
    _feed(run, "a print")
    run.tick()
    assert run.messages() == () and run.needs_you() is None
    clock.advance(3 * 3600 + 25 * 60)
    run.tick()
    assert run.messages()[0].sentence == "No output for 3 hours 25 minutes."
    run.rows([_frame(10)])
    run.tick()
    assert run.messages() == ()

    fit = RunModel(_training(), clock=clock)
    _fitting(fit, clock)
    _feed(fit, _epoch(1, took=3780.0))
    clock.advance(12 * 60)
    fit.tick()
    assert [(m.kind, m.sentence) for m in fit.messages()] == [
        ("info", "No output for 12 minutes. This is normal during an epoch.")]
    assert fit.needs_you() is None
    clock.advance(2 * 3780 - 12 * 60 - 1)
    fit.tick()
    assert fit.needs_you() is None and fit.messages()[0].kind == "info"
    clock.advance(1)
    fit.tick()
    assert [(m.kind, m.sentence) for m in fit.messages()] == [
        ("warn", "No output for 2 hours 6 minutes, twice as long as the last epoch took.")]
    assert fit.needs_you() == "No output for 2 hours 6 minutes, twice as long as the last epoch took."
    waiting = RunModel(_training(), clock=clock)     # in the fit, before any epoch's time is known
    _fitting(waiting, clock)
    clock.advance(11 * 60)
    waiting.tick()
    assert [(m.kind, m.sentence) for m in waiting.messages()] == [
        ("info", "No output for 11 minutes. This is normal during an epoch.")]
    assert waiting.needs_you() is None, "never, while no epoch's time is known"
    for quiet in range(45, 4 * 3600, 37):
        assert "second" not in model._quiet_words(quiet), quiet
    fit.ended("stopped")
    fit.tick()
    assert fit.messages() == () and fit.needs_you() is None


def test_a_silence_under_an_hour_never_reads_sixty_minutes():
    """Under an hour a silence is said in whole minutes, 59 at the most, as a pace guards its own edge; from the
    hour on, as a length is written."""
    clock = _Clock(_at(11, 12, 0, 0))
    run = RunModel(_training(), clock=clock)
    _simulating(run, clock)
    heard = clock()
    for quiet, said in ((3569, "59 minutes"), (3570, "59 minutes"), (3599.9, "59 minutes"), (3600, "1 hour")):
        clock.set(heard + timedelta(seconds=quiet))
        run.tick()
        assert [m.sentence for m in run.messages()] == [f"No output for {said}."], quiet


def test_the_progress_panes_three_rules_live_on_as_functions():
    """The three rules of the old progress pane, as functions of rows read by their attributes: the row that drives
    is the one with the largest total among those that can measure, the solver's own left out, a tie going to the
    deeper row; the fit is found by the training library's counter row; a solver count that moved is a sign of
    life."""
    from core.gui import vt
    outer = vt.parse_bar(("err", 0), 0, "Training neural posterior:   0%|          | 0/1 [00:00<?, ?it/s]")
    rows = (outer, _frame(6_150, row=1), _frame(25_000, 50_000, desc="step (batch=2048)", row=2))
    assert rows[2].is_solver and not outer.informative
    assert model.driving_row(rows) is rows[1]
    assert model.driving_row((outer, rows[2])) is None
    tie = (_frame(3, 8, desc="a", row=0), _frame(5, 8, desc="b", row=1))
    assert model.driving_row(tie) is tie[1]
    counter = vt.parse_bar(("out", 0), 0, " Training neural network. Epochs trained: 62")
    assert model.fit_counter((outer, counter)) == 62 and model.fit_counter(rows) is None
    assert (model.moved(5, 6), model.moved(6, 6), model.moved(6, 5)) == (True, False, False)


def test_dates_numbers_and_durations_are_written_with_no_toolkit():
    """The date and the number are written as the look writes them, by the same functions, which live where no
    toolkit is loaded; a length of time is written in its two largest whole units, counted down."""
    from core.gui import design
    assert (design.date_text, design.number_text, design.MONTHS, design.WEEKDAYS) == (
        texts.date_text, texts.number_text, texts.MONTHS, texts.WEEKDAYS)
    at = datetime
    assert texts.date_text(at(2026, 10, 4, 12, 10, 59), at(2026, 10, 6, 9, 0)) == "Sun 4 Oct, 12:10"
    assert texts.date_text(at(2026, 10, 3, 14, 2)) == "3 Oct 2026, 14:02"
    assert texts.number_text(20_480_000) == "20,480,000" and texts.number_text(2048.0) == "2,048.0"
    for seconds, said in ((0, "less than a minute"), (59.9, "less than a minute"), (60, "1 minute"),
                          (12 * 60 + 59, "12 minutes"), (3600, "1 hour"), (72 * 60, "1 hour 12 minutes"),
                          (2 * 3600 + 30, "2 hours"), (86_400, "1 day"), (2 * 86_400 + 17 * 3600, "2 days 17 hours"),
                          (5 * 86_400 + 19 * 3600 + 59 * 60, "5 days 19 hours"), (-5, "less than a minute"),
                          (float("nan"), "less than a minute")):
        assert texts.duration_text(seconds) == said, seconds


# ── the run's controller: a run of the window, its files and its readers ──
# The names a page's run flag went by, which nothing under the window or the suites may name now: the run's state
# is the run controller's, and a test that wants a live run starts the stand-in run.
_FLAG_NAMES = ("_running", "_set_busy", "_active_cancel", "request_cancel_all", "RUN_STATE")
# The places that start a run under the window: the file, the class and the function each hands its dispatch.
_DISPATCHES = {("core/gui/panels/inference/infer_tab.py", "InferPanel", "orchestrator.simulated_inference"),
               ("core/gui/panels/inference/infer_tab.py", "InferPanel", "orchestrator.experimental_inference"),
               # the load of a saved posterior of today's design, which a chain of loads of today's design reads
               ("core/gui/panels/inference/posterior_tab.py", "PosteriorPanel", "orchestrator.build_posterior"),
               # an averaged training on sets of recordings, started, resumed or continued; the average of saved
               # trainings; the load of a saved set posterior; and a narrowing round of an average continued
               ("core/gui/panels/inference/posterior_tab.py", "PosteriorPanel", "set_average.train_averaged_sets"),
               ("core/gui/panels/inference/posterior_tab.py", "PosteriorPanel", "set_average.average_sets"),
               ("core/gui/panels/inference/posterior_tab.py", "PosteriorPanel", "set_records.load_set_posterior"),
               ("core/gui/panels/inference/posterior_tab.py", "PosteriorPanel", "set_rounds.round_sets"),
               ("core/gui/panels/inference/prior_tab.py", "PriorPanel", "orchestrator.build_prior"),
               # the load of the prior a training on sets of recordings draws from
               ("core/gui/panels/inference/prior_tab.py", "PriorPanel", "set_records.load_training_prior"),
               ("core/gui/panels/inference/tsnpe_tab.py", "TSNPEPanel", "orchestrator.tsnpe_round"),
               ("core/gui/panels/inference/tsnpe_tab.py", "TSNPEPanel", "ArtifactStore.load_observation"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "orchestrator.validate_calibration"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "probes.probe_band"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "probes.probe_mask"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "ablation.channel_ablation"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel",
                "identifiability.identifiability_rotation"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel",
                "identifiability.identifiability_jacobian"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "sbc.sbc_repeats"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "probes.probe_drive"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel",
                "identifiability.identifiability_laplace"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "check_scratch.short_fit"),
               ("core/gui/panels/inference/validate_tab.py", "ValidatePanel", "check_scratch.card_check")}


def _entries(path) -> list:
    """A run's text file as ``(level, text)`` for each line written, a text's further lines joined back under it."""
    from core.gui.run.textfile import STAMP_WIDTH
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(" " * STAMP_WIDTH):
            level, text = out[-1]
            out[-1] = (level, f"{text}\n{line[STAMP_WIDTH:]}")
        else:
            _day, _time, level, text = line.split(" ", 3)
            out.append((level, text))
    return out


def test_a_run_goes_from_starting_to_running_to_ended_and_its_files_say_so(tmp_path, monkeypatch):
    """A training of the window, through a page's own dispatch and the stand-in run, from the start to its end.
    Its status goes from starting, at the start, to running at its first line, through its stages, and is
    published again at a save of the simulation set passed, to ended. Its history file is written at the start
    (running), at each change of state or stage, at the save passed and at an epoch, with what each says, and at
    the end; its text file holds the window's head (the run, and the memory limit in force with where it was
    set), every line of the run and how it ended, and the run's full text holds every line the file holds, in the
    file's order. The fit's pace, network and simulations in the history are what the next training of that size
    finds its pace by."""
    import socket
    from core.artifacts import default_store
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", "6")
    clock = Clock(_at(8, 19, 2, 11))
    held = _controller_on(tmp_path, clock)
    folder, run = tmp_path / "runs", "20261008T190211-training"
    text, stand_in = RunText(held), StandIn()

    def record():
        return history.read(folder / f"{run}.json")

    start_run(build_run_host(), stand_in, spec=_training())
    assert (held.status.state, held.status.run, held.status.place) == ("starting", run, ("inference", "training"))
    first = record()
    assert (first["outcome"], first["stage"], first["word"], first["name"], first["place"], first["memory_limit"],
            first["records_root"], first["started"], first["text"]) == (
        "running", None, "Training", "retrain_3", ["inference", "training"],
        {"gib": 6.0, "source": "environment", "computer": socket.gethostname()}, str(default_store().root),
        "2026-10-08T19:02:11-07:00", f"{run}.txt")
    head = [("window", f"Training retrain_3, run {run}."),
            ("window", "Memory limit: 6 GiB for each batch of simulations (set by PRISM_VRAM_CEILING_GIB).")]
    assert _entries(folder / f"{run}.txt") == head == text.lines

    def said(line):
        stand_in.say(line)
        turn_until(app, lambda: line in text.texts())

    clock.advance(5)
    said(_LINES["budget"])
    assert (held.status.state, held.status.stage, record()["stage"]) == ("running", None, None)
    said(_LINES["rotation_begins"])
    assert (held.status.stage, record()["stage"]) == ("Rotation", "Rotation")
    clock.advance(90)
    said(_LINES["simulation_writing"])
    assert (held.status.stage, record()["stage"], record()["simulation_set"]["folder"]) == (
        "Simulation", "Simulation", _FOLDER)
    published = len(text.statuses)
    clock.advance(500)
    stand_in.row(SIMULATION_ROW, 50, 10_000)
    turn_until(app, lambda: held.model.batches_done() == 50)
    assert len(text.statuses) == published + 1 and text.statuses[-1].stage == "Simulation", "no status at the save"
    assert record()["simulation_set"]["at_end"] == 50, record()["simulation_set"]
    clock.advance(60)
    said(_epoch(1, took=60.0))
    fit = record()["fit"]
    assert (held.status.stage, record()["stage"], fit["epochs"], fit["best_epoch"], fit["seconds_per_epoch"],
            fit["network"], fit["simulations"]) == ("Fitting", "Fitting", 1, 1, 60.0, [256, 10], 20_480_000)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert [(status.state, status.stage) for status in text.statuses] == [
        ("starting", None), ("running", None), ("running", "Rotation"), ("running", "Simulation"),
        ("running", "Simulation"), ("running", "Fitting"), ("ended", "Fitting")]
    assert [(status.state, status.outcome, status.run) for status in text.ended] == [("ended", "finished", run)]
    last = record()
    assert (last["outcome"], last["ended"], last["stage"]) == ("finished", "2026-10-08T19:13:06-07:00", "Fitting")
    written = _entries(folder / f"{run}.txt")
    assert written == text.lines, (written, text.lines)
    assert written[-1] == ("window", "The run finished.") and _LINES["budget"] in [t for _l, t in written]
    assert history.estimate(folder, word="Training", per="epoch", size={"network": (256, 10),
                                                                        "simulations": 20_480_000}) == (
        60.0, "the last training of this size, retrain_3, took about 1 minute per epoch")


def test_one_run_at_a_time_in_the_whole_program():
    """While a run is live no other starts anywhere in the process: a second page's dispatch starts nothing,
    returns False and says why among that page's own lines; the controller itself refuses one handed to it; and
    the live run goes on, its status the first run's."""
    from tests._fixtures import PaneCapture, build_run_host, qt_app
    from tests._runs import StandIn, start_run, turn_until
    from core.gui.run.controller import LIVE_TEXT, controller
    app = qt_app()
    first, other, stand_in = build_run_host(), build_run_host(), StandIn()
    pane, called = PaneCapture(other), []
    start_run(first, stand_in)
    try:
        assert other.dispatch(lambda: called.append("other")) is False
        assert controller().dispatch(lambda: called.append("handed"), spec=RunSpec("Run", None)) is False
        assert pane.lines == [("warning", LIVE_TEXT)], pane.lines
        assert controller().host() is first and first.is_running() and not other.is_running()
    finally:
        stand_in.release()
    turn_until(app, lambda: not controller().is_live())
    assert called == [], "a second run was started beside the first"


def test_a_refusal_before_anything_is_spent_is_no_run(tmp_path):
    """A refusal the stage makes before anything is spent -- the solver has taken no step, no stage after the
    run's first has begun, the store holds no record of a kind the run writes made since the start -- is no
    run, though it came after the run's first line: the controller is idle again with nothing to acknowledge,
    the run's two files are removed, so nothing of the refusal stays in a file, and the page shows the refusal
    in its yellow box, as it shows one made at the click. A record of a kind the run writes that was made
    before its start is not the run's: the store here holds one."""
    from core.artifacts import ArtifactStore, use_store
    from core.refusals import Refusal
    from core.gui.run.model import IDLE
    from tests._fixtures import asked, build_run_host, qt_app, write_observation
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, stand_in = RunText(held), StandIn()
    with use_store(ArtifactStore(tmp_path / "Artifacts")) as store:
        write_observation(store, None)                   # made before the run starts: nothing of the run's
        start_run(build_run_host(), stand_in, spec=_training(kinds=("posterior", "simulation", "fit", "observation")))
        assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == [
            "20261008T190211-training.json", "20261008T190211-training.txt"]
        stand_in.say(_LINES["budget"])
        turn_until(app, lambda: held.status.state == "running")
        stand_in.fail(Refusal("The posterior name 'retrain_3' is taken.", field="name"))
        turn_until(app, lambda: not held.is_live())
    assert held.status == IDLE and not held.status.unacknowledged_end
    assert list((tmp_path / "runs").iterdir()) == [], "a refusal before anything was spent left a file"
    assert [(status.state, status.outcome) for status in text.ended] == [("idle", None)]
    box = asked()
    assert (box.kind, box.sentence) == ("refusal", "The posterior name 'retrain_3' is taken."), box


@pytest.mark.parametrize("spent", ["the solver stepped", "a later stage began", "a record was written"])
def test_a_refusal_after_something_was_spent_ends_the_run_as_failed(spent, tmp_path):
    """A refusal that comes once something is spent -- the solver's count moved, a stage after the run's first
    began, or a record of a kind the run writes was made since the start -- ends the run as failed: its files are
    kept, saying so, and the run's page says the refusal as the failure it now is, with no box, and with where to
    fix it, as the window says a refusal."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.fields import fix_sentence
    from core.gui.run import history
    from core.refusals import Refusal
    from tests._fixtures import all_asked, build_run_host, qt_app, write_observation
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    stand_in, run, host = StandIn(), "20261008T190211-training", build_run_host()
    with use_store(ArtifactStore(tmp_path / "Artifacts")) as store:
        start_run(host, stand_in, spec=_training(kinds=("posterior", "simulation", "fit", "observation")))
        if spent == "the solver stepped":
            stand_in.solver(5)
        elif spent == "a later stage began":
            stand_in.say(_LINES["rotation_begins"])
            stand_in.say(_LINES["simulation_writing"])
        else:
            write_observation(store, None)
        stand_in.fail(Refusal("The read-back of the posterior was refused.", field="name"))
        turn_until(app, lambda: not held.is_live())
    assert (held.status.state, held.status.outcome, held.status.run) == ("ended", "failed", run), held.status
    kept = history.read(tmp_path / "runs" / f"{run}.json")
    assert (kept["outcome"], kept["failure"]["type"]) == ("failed", "Refusal"), kept
    assert (tmp_path / "runs" / f"{run}.txt").is_file()
    view = host.run_view
    assert all_asked() == [], "the refusal was told in a box"
    assert (view.failure.isVisibleTo(view), view.failure_message.text()) == (
        True, f"The read-back of the posterior was refused. {fix_sentence('name')}"), (
        "the refusal is not said on the run's page, or not with where to fix it")


def test_a_run_that_only_loads_shows_loading_and_leaves_nothing_to_acknowledge(tmp_path):
    """A run that only loads a record is published as loading from its start to its end, and ends straight into
    idle, with nothing to acknowledge."""
    from core.gui.run.model import IDLE
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, stand_in = RunText(held), StandIn(word="Prior load")
    start_run(build_run_host(), stand_in, spec=RunSpec("Prior load", ("inference", "prior"), stop_button="Stop loading",
                                                       loads_only=True, keeps_files=False, stop_asks=False))
    assert (held.status.state, held.status.loading, held.status.state_word) == ("starting", True, "loading")
    stand_in.say("the prior is read")
    turn_until(app, lambda: held.status.state == "running")
    assert (held.status.loading, held.status.state_word) == (True, "loading")
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert held.status == IDLE and not held.status.unacknowledged_end
    assert [status.loading for status in text.statuses] == [True, True, False], text.statuses
    assert [(status.state, status.outcome) for status in text.ended] == [("idle", "finished")]


def test_a_load_and_a_run_that_keeps_no_file_leave_no_file(tmp_path):
    """A prior's and a posterior's load, each with its own page's spec, and a run that keeps no file and does more
    than load (no page of the window starts one now; the spec is the test's own): after each, the folder of runs
    holds no history file and no text file, and the controller is idle with nothing to acknowledge."""
    from core import orchestrator
    from core.gui.run.model import IDLE
    from tests._fixtures import build_inference, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    folder, inference = tmp_path / "runs", build_inference()
    cfg = SimpleNamespace(model="NADROWSKI", observation_mode="chi", reparam_rotate=True)
    export = RunSpec("Export", ("inference", "infer"), stop_button="Stop the export…", keeps_files=False)
    for host, fn, args in ((inference.prior_panel, orchestrator.build_prior, (cfg, "p1", False)),
                           (inference.posterior_panel, orchestrator.build_posterior, (cfg, None, "q1", False)),
                           (inference.infer_panel, None, ())):
        spec = export if fn is None else host.run_spec(fn, *args)
        stand_in = StandIn(word=spec.word)
        start_run(host, stand_in, spec=spec)
        stand_in.say("a line of the run")
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        assert (sorted(folder.glob("*.json")), sorted(folder.glob("*.txt"))) == ([], []), spec.word
        assert held.status == IDLE and not held.status.unacknowledged_end, spec.word


def test_the_model_is_handed_the_pace_of_the_last_run_of_the_same_size(tmp_path, monkeypatch):
    """Before its first batches are timed, a training's sentence takes its pace, and its end, from the history:
    the newest ended run of the same word and the same simulations per batch in the folder of runs in use, with
    its source in words. A training that has timed its batches writes its own pace into its history, where the
    next run of that size finds it."""
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    folder = tmp_path / "runs"
    history.write(folder, {"id": "20261001T090000-training", "word": "Training", "name": "retrain_aug",
                           "started": _at(1, 9, 0), "outcome": "finished",
                           "simulation_set": {"folder": "other", "per_batch": 2048, "seconds_per_batch": 9.7}})
    answers, real = [], history.estimate

    def estimate(where, **asked):
        said = real(where, **asked)
        answers.append((where, asked["word"], asked["per"], said))
        return said

    monkeypatch.setattr(history, "estimate", estimate)
    clock = Clock(_at(8, 19, 2, 11))
    held, stand_in = _controller_on(tmp_path, clock), StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    stand_in.say(_LINES["budget"])
    stand_in.say(_LINES["simulation_writing"])
    stand_in.row(SIMULATION_ROW, 5, 10_000)
    turn_until(app, lambda: held.model.batches_done() == 5)
    now = clock()
    assert held.model.sentence() == (
        f"Simulating: batch 5 of 10,000, 9.7 s per batch; the simulations should be done by "
        f"{texts.date_text(now + timedelta(seconds=9_995 * 9.7), now)}.")
    assert (folder, "Training", "batch",
            (9.7, "the last training of this size, retrain_aug, took 9.7 s per batch")) in answers, answers
    clock.advance(80)
    stand_in.row(SIMULATION_ROW, 25, 10_000)
    turn_until(app, lambda: held.model.batches_done() == 25)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    kept = history.read(folder / "20261008T190211-training.json")["simulation_set"]
    assert (kept["per_batch"], kept["seconds_per_batch"]) == (2048, 4.0), kept
    assert real(folder, word="Training", per="batch", size={"per_batch": 2048}) == (
        4.0, "the last training of this size, retrain_3, took 4.0 s per batch")


def test_the_fits_expected_epochs_are_read_once_from_the_newest_finished_training_of_its_kind(tmp_path):
    """A training's expected epochs are read once, at its start, from the store's posteriors: the newest
    finished one of the same model, kind of observation and narrowing, whose record holds its epochs, with its
    label in the words; one that is not finished, one of a narrowing round, one of another kind of observation,
    of another model, or with no epochs is passed over, and so is an older one of the kind. The store's
    posteriors are listed once for each run; the count reads those lists alone, since another part of the
    window may read the store in use while a run ends."""
    import json
    from core.artifacts import use_store
    from core.artifacts.store import MANIFEST, Summary
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    root = tmp_path / "Artifacts"

    def posterior(name, mode, day, epochs, model="NADROWSKI", complete=True, amortized=True):
        path = root / "posteriors" / f"{name}__x"
        path.mkdir(parents=True)
        (path / MANIFEST).write_text(json.dumps({"config": {"model": model}, "body": {
            "mode": mode, "training": {"epochs_trained": epochs}}}), encoding="utf-8")
        return Summary("posterior", name, name, _at(day, 10, 0).isoformat(), "", path, complete, None, mode=mode,
                       amortized=amortized)

    listed = [posterior("unfinished", "chi", 7, 70, complete=False),
              posterior("narrowed", "chi", 7, 60, amortized=False), posterior("no_epochs", "chi", 7, None),
              posterior("other_model", "chi", 6, 50, model="HOPF"), posterior("forced_one", "forced", 6, 90),
              posterior("retrain_aug", "chi", 5, 130), posterior("older", "chi", 1, 77)]
    calls = []
    store = SimpleNamespace(root=root, list=lambda kind: (calls.append(kind), listed if kind == "posterior" else [])[1])
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    with use_store(store):
        for turn in (1, 2):
            stand_in = StandIn()
            start_run(build_run_host(), stand_in, spec=_training())
            stand_in.say(_LINES["budget"])
            stand_in.say(_epoch(1, took=60.0))
            turn_until(app, lambda: held.model.stage == "Fitting")
            assert held.model.axis().follows == (
                "About 130 epochs: the last training of this kind, retrain_aug, ran 130."), held.model.axis()
            stand_in.release()
            turn_until(app, lambda: not held.is_live())
            assert [kind for kind in calls if kind == "posterior"] == ["posterior"] * turn, calls


def test_a_continued_runs_failed_simulations_count_its_earlier_runs(tmp_path):
    """A training that continues a simulation set counts its failed simulations over every run of that set: the
    earlier runs' counts are read from their history files once the set's folder is named, and the health table
    says "over 3 runs". The run writes its own counts into its history for the next."""
    from core.gui.run import history
    from core.gui.run.model import HealthRow
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    folder = tmp_path / "runs"
    for name, day, failed in (("a", 1, 100), ("b", 3, 50)):
        history.write(folder, {"id": f"2026100{day}T090000-training", "word": "Training", "started": _at(day, 9, 0),
                               "outcome": "failed", "simulation_set": {"folder": _FOLDER},
                               "health": {"failed": failed, "simulated": 10_000}})
    history.write(folder, {"id": "20261004T090000-training", "word": "Training", "started": _at(4, 9, 0),
                           "outcome": "failed", "simulation_set": {"folder": _FOLDER},
                           "health": {"failed": None, "simulated": None, "memory_peak": 5.4, "batches_split": 0,
                                      "out_of_memory": True}})
    held, stand_in = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    stand_in.say(_LINES["simulation_resuming"])
    stand_in.say(_LINES["patho_total"])
    turn_until(app, lambda: held.model.failed() is not None)
    assert held.model.health()[0] == HealthRow("Failed simulations", "0.15 % over 3 runs", "Fine")
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    kept = history.read(folder / "20261008T190211-training.json")
    assert (kept["health"]["failed"], kept["health"]["simulated"], kept["simulation_set"]["at_start"]) == (
        30_720, 20_480_000, 236), kept


def test_every_place_that_starts_a_run_hands_the_controller_a_spec():
    """Every call that starts a run under the window is a page's own ``self.dispatch`` (the base panel's one
    forward to the controller, and the controller's own start of a run's call again from its page's offer, with the
    spec that page made, aside), each in a class whose ``run_spec`` answers its function (a call outside every
    class answers to none), read off the files' syntax trees; and the spec of each kind of run, read off
    its own page's ``run_spec`` with arguments of the call's shape, holds the run's word, its place, its stop
    button, the kinds of record it writes, whether it only loads, whether it keeps files, whether it is tried
    again and whether its stop asks, with a training's stages, patience, epoch limit and facts, and an averaged
    training's trainings and the time for each; an averaged training is tried again, a narrowing round of an
    average is not. Today's
    training has no spec on the Training step, which trains on sets of recordings. The stand-in run's places are the
    window's own."""
    import ast
    from core import config, orchestrator
    from core.artifacts import ArtifactStore
    from core.diagnostics import ablation, identifiability, probes, sbc
    from core.gui import check_scratch
    from core.gui.panels.inference import check_forms
    from core.gui.run.model import Stage
    from core.gui import set_readings
    from core.SBI import set_average, set_records, set_rounds
    from tests import _runs
    from tests._fixtures import build_window, qt_app
    qt_app()
    entry_of = {"calibration": "calibration", "frequency band": "band", "audit": "audit", "input use": "input_use",
                "identifiability": "identifiability", "pin down": "pin_down", "fixed number": "fixed_number",
                "drive study": "drive_study", "across the prior": "across_prior", "timing": "timing",
                "card test": "card_test"}
    found, forwards = set(), []
    for path in sorted((REPO / "core" / "gui").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = {id(node): node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "dispatch"}
        in_a_class = set()
        for cls in [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]:
            answers = any(isinstance(item, ast.FunctionDef) and item.name == "run_spec" for item in cls.body)
            for call in [node for node in ast.walk(cls) if id(node) in calls]:
                in_a_class.add(id(call))
                where = (path.relative_to(REPO).as_posix(), cls.name, ast.unparse(call.args[0]))
                if ast.unparse(call.func) == "self.dispatch" and answers:
                    found.add(where)
                else:
                    forwards.append(where)
        forwards += [(path.relative_to(REPO).as_posix(), None, ast.unparse(call.args[0]))
                     for key, call in calls.items() if key not in in_a_class]     # outside every class: no run_spec
    assert found == _DISPATCHES, sorted(found ^ _DISPATCHES)
    assert forwards == [("core/gui/panels/run_host.py", "RunHost", "fn"),
                        ("core/gui/run/controller.py", "RunController", "spec.fn")], forwards

    window = build_window()
    inference = window.part("inference")
    cfg = SimpleNamespace(model="NADROWSKI", observation_mode="chi", reparam_rotate=True)
    yes, no = True, False
    kinds_of = {
        "prior built": (inference.prior_panel, orchestrator.build_prior, (cfg, None, True), {},
                        ("Prior build", ("inference", "prior"), "Stop the prior build…", ("prior",), no, yes, no,
                         yes)),
        "prior loaded": (inference.prior_panel, orchestrator.build_prior, (cfg, "p1", False), {},
                         ("Prior load", ("inference", "prior"), "Stop loading", (), yes, no, no, no)),
        "prior loaded for a set training": (inference.prior_panel, set_records.load_training_prior,
                                            (None, cfg, "p1"), {},
                                            ("Prior load", ("inference", "prior"), "Stop loading", (), yes, no, no,
                                             no)),
        "averaged training": (inference.posterior_panel, set_average.train_averaged_sets, (cfg, None, None),
                              {"trainings": 3, "wall_s": 7200.0, "max_passes": 400, "name": "tier1_avg"},
                              ("Training", ("inference", "training"), "Stop training…", ("posterior", "fit"), no, yes,
                               yes, yes)),
        "a round of an average continued": (inference.posterior_panel, set_rounds.round_sets, (cfg, None, None, None),
                                            {"continue_after": "20261003T130500"},
                                            ("Narrowing round", ("inference", "training"), "Stop training…",
                                             ("posterior", "fit"), no, yes, no, yes)),
        "average of saved trainings": (inference.posterior_panel, set_average.average_sets, (cfg, ["a", "b"]),
                                       {"name": "tier1_avg"},
                                       ("Average", ("inference", "training"), "Stop averaging", ("posterior",), no,
                                        yes, no, yes)),
        "posterior loaded": (inference.posterior_panel, orchestrator.build_posterior, (cfg, None, "q1", False), {},
                             ("Posterior load", ("inference", "training"), "Stop loading", (), yes, no, no, no)),
        "set posterior loaded": (inference.posterior_panel, set_records.load_set_posterior, (None, cfg, "q1"), {},
                                 ("Posterior load", ("inference", "training"), "Stop loading", (), yes, no, no, no)),
        "calibration": (inference.validate_panel, orchestrator.validate_calibration, (cfg, None, None), {},
                        ("Check", ("inference", "checks"), "Stop the calibration…", ("calibration",), no, yes, no,
                         yes)),
        "frequency band": (inference.validate_panel, probes.probe_band, (cfg,), {},
                           ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes, no,
                            yes)),
        "audit": (inference.validate_panel, probes.probe_mask, (cfg, None), {},
                  ("Check", ("inference", "checks"), "Stop the audit…", ("diagnostic",), no, yes, no, yes)),
        "input use": (inference.validate_panel, ablation.channel_ablation, (cfg, None), {},
                      ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes, no, yes)),
        "identifiability": (inference.validate_panel, identifiability.identifiability_rotation, (cfg, None), {},
                            ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes, no,
                             yes)),
        "pin down": (inference.validate_panel, identifiability.identifiability_jacobian, (cfg,), {},
                     ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes, no, yes)),
        "fixed number": (inference.validate_panel, sbc.sbc_repeats, (cfg, None, None), {"repeats": 10},
                         ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes, no,
                          yes)),
        "drive study": (inference.validate_panel, probes.probe_drive, (cfg,), {},
                        ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes, no,
                         yes)),
        "across the prior": (inference.validate_panel, identifiability.identifiability_laplace, (cfg, None), {},
                             ("Check", ("inference", "checks"), "Stop this check…", ("diagnostic",), no, yes,
                              no, yes)),
        "timing": (inference.validate_panel, check_scratch.short_fit, (cfg, None),
                   {"num_runs": 20, "run_size_cap": 0, "epochs": 10, "hidden_features": 256, "num_transforms": 10},
                   ("Check", ("inference", "checks"), "Stop this check…", (), no, yes, no, yes)),
        "card test": (inference.validate_panel, check_scratch.card_check, (cfg,),
                      {"cell": "a.txt", "t_obs_s": 1.0, "seed": 0, "num_runs": 4, "run_size_cap": 32, "n_cal": 40,
                       "epochs": 6, "hidden_features": 128, "num_transforms": 8, "on_stage": print},
                      ("Check", ("inference", "checks"), "Stop this check…", (), no, yes, no, yes)),
        "inference, simulated": (inference.infer_panel, orchestrator.simulated_inference, (cfg, None, 1.5), {},
                                 ("Inference", ("inference", "infer"), "Stop the inference…",
                                  ("observation", "inference"), no, yes, no, yes)),
        "inference, on recordings": (inference.infer_panel, orchestrator.experimental_inference, (cfg, None, None),
                                     {}, ("Inference", ("inference", "infer"), "Stop the inference…",
                                          ("observation", "inference"), no, yes, no, yes)),
        "narrowing round": (inference.tsnpe_panel, orchestrator.tsnpe_round, (cfg, None, None, None), {},
                            ("Narrowing round", ("inference", "narrowing"), "Stop the narrowing round…",
                             ("posterior", "simulation", "fit"), no, yes, yes, yes)),
        "observation loaded": (inference.tsnpe_panel, ArtifactStore.load_observation, (None, cfg, "o1"), {},
                               ("Observation load", ("inference", "narrowing"), "Stop loading", (), yes, no, no,
                                no)),
        "narrowing round resumed": (inference.tsnpe_panel, orchestrator.tsnpe_round, (cfg, None, None, None),
                                    {"resume_fit": "20261003T130500"},
                                    ("Narrowing round", ("inference", "narrowing"), "Stop the narrowing round…",
                                     ("posterior", "simulation", "fit"), no, yes, yes, yes)),
    }
    specs = {}
    for kind, (panel, fn, args, kwargs, row) in kinds_of.items():
        spec = specs[kind] = panel.run_spec(fn, *args, **kwargs)
        assert (spec.word, spec.place, spec.stop_button, spec.kinds, spec.loads_only, spec.keeps_files, spec.retries,
                spec.stop_asks) == row, kind
        assert spec.expected_epochs is None and spec.fn is None, kind
        trains = kind in ("narrowing round", "narrowing round resumed")
        averaged = kind in ("averaged training", "a round of an average continued")
        assert (spec.simulation_set, spec.stages == _TRAINING) == (trains, trains), kind
        if spec.word == "Check":
            stages = (check_forms.CALIBRATION_STAGES if kind == "calibration" else check_forms.REPEATED_STAGES
                      if kind == "fixed number" else check_forms.TIMING_STAGES if kind == "timing"
                      else check_forms.CARD_STAGES if kind == "card test" else (Stage(check_forms.MEASURING),))
            facts = ({"network": (256, 10), "rotated": True, "keeps_nothing": True} if kind == "timing"
                     else {"keeps_nothing": True} if kind == "card test" else {})
            assert (spec.stages, spec.facts, spec.check["key"]) == (stages, facts, entry_of[kind]), kind
            if kind == "timing":
                assert spec.check["sizes"] == {"num_runs": 20, "epochs": 10, "run_size_cap": 0,
                                               "network": [[256, 10]]}, spec.check
                assert (spec.patience, spec.epoch_limit) == (config.TRAINING_STOP_AFTER_EPOCHS, 9)
                assert [stage.begins for stage in spec.stages] == [stage.begins for stage in _TRAINING[:3]]
            if kind == "card test":
                assert spec.check["sizes"] == {"t_obs": 1.0, "num_runs": 4, "run_size_cap": 32, "n_cal": 40,
                                               "epochs": 6, "network": [128, 8]}, spec.check
                assert [stage.name for stage in spec.stages] == ["Prior", "Training", "Calibration", "Inference"]
        elif averaged:
            assert spec.stages == () and spec.patience == set_readings.STOP_AFTER, kind
        elif not trains:
            assert (spec.stages, spec.facts) == ((), {}), kind
        assert spec.records == (), kind
    assert specs["calibration"].name == "Calibration"
    # an averaged training: the trainings it trains in turn, each for up to its time and its passes; a round of an
    # average continued, as its record holds it, here none: one training, the usual time and passes
    for kind, (members, wall_s, passes) in (("averaged training", (3, 7200.0, 400)), (
            "a round of an average continued", (1, set_readings.WALL_S, set_readings.MAX_PASSES))):
        spec = specs[kind]
        assert (spec.members, spec.facts["trainings"], spec.facts["wall_s"], spec.epoch_limit) == (
            members, members, wall_s, passes), kind
    spec = specs["narrowing round"]
    assert (spec.patience, spec.epoch_limit) == (config.TRAINING_STOP_AFTER_EPOCHS, config.TRAINING_MAX_NUM_EPOCHS)
    assert spec.facts == {"model": "NADROWSKI", "observation": "chi", "narrowed": True,
                          "network": (config.NSF_HIDDEN_FEATURES, config.NSF_NUM_TRANSFORMS), "rotated": True,
                          "cadence": orchestrator.TRAINING_CHECKPOINT_EVERY, "prior": None, "audit": None,
                          "prior_words": ""}
    given = inference.tsnpe_panel.run_spec(orchestrator.tsnpe_round, cfg, None, None, None, stop_after_epochs=7,
                                           max_num_epochs=40, hidden_features=64, num_transforms=3,
                                           checkpoint_every=25)
    assert (given.patience, given.epoch_limit, given.facts["network"], given.facts["cadence"]) == (7, 40, (64, 3), 25)
    with pytest.raises(NotImplementedError, match="has no run spec for"):
        inference.infer_panel.run_spec(orchestrator.tsnpe_round, cfg)
    with pytest.raises(NotImplementedError, match="has no run spec for"):
        inference.posterior_panel.run_spec(orchestrator.build_posterior, cfg, None, None, True)
    held = {type(panel).__name__: window._places[panel] for panel in window._places}
    assert held == _runs.PLACES, (held, _runs.PLACES)


def test_the_stand_in_refuses_a_page_whose_place_it_does_not_know():
    """A run the stand-in starts on a page without a spec of its own is told the place the window gives that page,
    read from the table of tests/_runs.py by the page's class name; a bare run host has none. A page whose class the
    table does not hold would be told no place at all, and every test that leaned on the default would stay green
    with none: it is refused, naming the class, before anything starts. A spec handed in is the test's own, and
    starts on any page."""
    from core.gui.run.controller import controller
    from tests import _runs
    from tests._fixtures import build_run_host, qt_app, run_host_class
    qt_app()
    unknown = build_run_host(type("Unknown", (run_host_class(),), {}))
    with pytest.raises(KeyError, match="Unknown"):
        _runs.start_run(unknown, _runs.StandIn())
    assert not controller().is_live(), "a refused start left a run live"
    with _runs.running(unknown, spec=RunSpec("Run", None, keeps_files=False)):
        assert controller().is_live()
    with _runs.running():                        # a bare run host: no place, and no refusal
        assert controller().is_live()
    assert not controller().is_live()


def test_the_stand_in_run_calls_on_stage_on_the_worker_in_order(tmp_path):
    """A stand-in told its stages at once (``stages``, the shorthand), and handed an ``on_stage`` as the engine's staged
    calls are (the card test's), calls it for each stage in order as its run is released, on the thread the run is on
    and not the window's: here the events the engine tells when only the prior and the training are asked for. At an
    event "failed" it then raises, as the engine passes a failure on, and the stages after it are not called, so the run
    ends as failed. A call handed no ``on_stage`` ignores its stages; an event that is none of the four the engine
    reports, and a stage the card test does not have, are refused when the stand-in is made."""
    import threading
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, say, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text = RunText(held)
    stages = (("prior", "started", None), ("prior", "finished", 1.5), ("posterior", "started", None),
              ("posterior", "finished", 2.5), ("validate", "skipped", None), ("infer", "skipped", None))
    here, seen = threading.get_ident(), []

    def on_stage(stage, event, seconds):
        seen.append((stage, event, seconds, threading.get_ident()))

    with pytest.raises(ValueError, match="begun"):
        StandIn(stages=(("prior", "begun", None),))
    with pytest.raises(ValueError, match="training"):
        StandIn(stages=(("training", "started", None),))
    ordered = StandIn(stages=stages)
    start_run(build_run_host(), ordered, on_stage=on_stage)
    say(app, ordered, text, "a line before the release")   # the run has passed its start: nothing is left to race
    assert seen == [], "the stages are passed as the run is released, not as the call begins"
    ordered.release()
    turn_until(app, lambda: not held.is_live(), 10)
    assert [call[:3] for call in seen] == list(stages)
    assert len({call[3] for call in seen}) == 1 and seen[0][3] != here, "the stages were not called on the worker"
    assert text.ended[-1].outcome == "finished" and ordered.calls[0][1]["on_stage"] is on_stage

    seen.clear()
    quiet = StandIn(stages=stages)
    start_run(build_run_host(), quiet)
    quiet.release()
    turn_until(app, lambda: not held.is_live(), 10)
    assert seen == [] and text.ended[-1].outcome == "finished"

    failing = StandIn(stages=(("prior", "started", None), ("prior", "failed", 0.5), ("posterior", "started", None)))
    start_run(build_run_host(), failing, on_stage=on_stage)
    failing.release()
    turn_until(app, lambda: not held.is_live(), 10)
    assert [call[:3] for call in seen] == [("prior", "started", None), ("prior", "failed", 0.5)]
    assert text.ended[-1].outcome == "failed"


def test_the_stand_ins_queued_stages_come_in_their_turn_among_its_lines(tmp_path):
    """A stand-in's stage events queued with ``stage`` are told in their turn among its lines, on the run's thread and
    not the window's, as the engine tells its stages between the stages' own lines: a look at the live run after any
    event finds it told, and a line said between two events is said between them. A stage ended with no seconds handed
    is told the seconds since it was told it started. A stage the card test does not have, an event it never reports,
    seconds for a stage skipped or begun, and an error to raise at an event other than "failed" are refused when the
    item is queued."""
    import logging
    import threading
    from core.diagnostics import card
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, say, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text = RunText(held)
    lines = {"prior": "the prior's line", "posterior": "the training's line", "validate": "the calibration's line",
             "infer": "the inference's line"}
    here, said, told = threading.get_ident(), [], []

    class Heard(logging.Handler):
        def emit(self, record):
            if threading.get_ident() != here and record.getMessage() in lines.values():
                said.append(record.getMessage())

    def on_stage(stage, event, seconds):
        told.append((stage, event, seconds, threading.get_ident(), tuple(said)))

    stand_in = StandIn()
    for wrong in (("training", "started"), ("prior", "begun"), ("prior", "started", 1.0), ("prior", "skipped", 0.0)):
        with pytest.raises(ValueError):
            stand_in.stage(*wrong)
    with pytest.raises(ValueError, match="failed"):
        stand_in.stage("prior", "finished", 1.0, raises=RuntimeError("never raised"))
    heard = Heard()
    logging.getLogger("core").addHandler(heard)
    try:
        start_run(build_run_host(), stand_in, on_stage=on_stage)
        for number, stage in enumerate(card.STAGES):
            stand_in.stage(stage, "started")
            turn_until(app, lambda: len(told) == 2 * number + 1)
            assert held.is_live() and told[-1][:3] == (stage, "started", None), told
            say(app, stand_in, text, lines[stage])
            assert held.is_live() and len(told) == 2 * number + 1, told
            if stage == "validate":
                stand_in.stage(stage, "finished")
            else:
                stand_in.stage(stage, "finished", 1.5 + number)
            turn_until(app, lambda: len(told) == 2 * number + 2)
            assert held.is_live() and told[-1][:2] == (stage, "finished"), told
        stand_in.release()
        turn_until(app, lambda: not held.is_live(), 10)
    finally:
        logging.getLogger("core").removeHandler(heard)
    assert [call[:2] for call in told] == [(stage, event) for stage in card.STAGES for event in ("started", "finished")]
    before = [tuple(lines[stage] for stage in card.STAGES[:number + ended])
              for number in range(len(card.STAGES)) for ended in (0, 1)]
    assert [call[4] for call in told] == before, "a line and an event were not told in the order they were queued"
    finished = {call[0]: call[2] for call in told if call[1] == "finished"}
    assert (finished["prior"], finished["posterior"], finished["infer"]) == (1.5, 2.5, 4.5), finished
    assert isinstance(finished["validate"], float) and finished["validate"] > 0, finished
    assert len({call[3] for call in told}) == 1 and told[0][3] != here, "the stages were not told on the run's thread"
    assert text.ended[-1].outcome == "finished"


def test_a_stage_left_by_a_stop_or_a_failure_is_told_failed_before_the_end_passes_on(tmp_path):
    """As the engine tells "failed" for a stage left by any way out of it, a stand-in whose stage was told "started"
    and not yet "finished" or "failed" tells it "failed", with the seconds since it started, before the end passes on:
    a stop taken during the training is told as the training failed, then the run stops; a failure handed with ``fail``
    during the prior is told as the prior failed, then the run fails with that failure. A stop taken between two
    stages tells nothing more."""
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import STOP_LINE, Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, told, running = RunText(held), [], []

    def on_stage(stage, event, seconds):
        told.append((stage, event, seconds, running[-1].stopped.is_set()))

    def run_to(*events):
        told.clear()
        stand_in = StandIn()
        running.append(stand_in)
        for event in events:                     # queued before the call: told in their turn as it begins
            stand_in.stage(*event)
        start_run(build_run_host(), stand_in, on_stage=on_stage)
        turn_until(app, lambda: len(told) == len(events))
        return stand_in

    stopped = run_to(("prior", "started"), ("prior", "finished", 1.5), ("posterior", "started"))
    held.request_stop()
    turn_until(app, lambda: not held.is_live(), 10)
    assert [call[:2] for call in told] == [("prior", "started"), ("prior", "finished"), ("posterior", "started"),
                                          ("posterior", "failed")], told
    seconds, stopping = told[-1][2:]
    assert isinstance(seconds, float) and seconds > 0 and not stopping, told[-1]
    assert stopped.stopped_at == STOP_LINE and text.ended[-1].outcome == "stopped"

    run_to(("prior", "started"), ("prior", "finished", 1.5))
    held.request_stop()
    turn_until(app, lambda: not held.is_live(), 10)
    assert [call[:2] for call in told] == [("prior", "started"), ("prior", "finished")], told
    assert text.ended[-1].outcome == "stopped"

    failing = run_to(("prior", "started"))
    failing.fail(RuntimeError("the cell file could not be read"))
    turn_until(app, lambda: not held.is_live(), 10)
    assert [call[:2] for call in told] == [("prior", "started"), ("prior", "failed")] and told[-1][2] > 0, told
    failure = history.read(tmp_path / "runs" / f"{held.status.run}.json")["failure"]
    assert (text.ended[-1].outcome, failure["message"]) == ("failed", "the cell file could not be read"), failure


def test_a_failed_stage_raises_its_own_error_and_a_call_with_no_on_stage_passes_its_stages_over(tmp_path):
    """A stage told "failed" raises the error handed with it, the stage's own, so the run ends as that error ends a
    run: a refusal made inside the calibration once the prior and the training have spent something is the run's
    failure, kept by its kind and its words, as is a lack of the card's memory in the prior; with no error handed it
    raises ``RuntimeError(STAGE_FAILED_TEXT)``. The stage is told "failed" once. A call handed no ``on_stage`` passes
    over its stage items, a "failed" one among them, and goes on to the end its test gives it."""
    from core.gui.run import history
    from core.refusals import Refusal
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import STAGE_FAILED_TEXT, Clock, RunText, StandIn, say, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, told = RunText(held), []
    refusal = Refusal("The number of test datasets must be at least 1.", field="n_cal")
    calibration = (("prior", "started"), ("prior", "finished", 1.5), ("posterior", "started"),
                   ("posterior", "finished", 2.5), ("validate", "started"))

    def on_stage(stage, event, seconds):
        told.append((stage, event, seconds))

    def failed_at(events, raises=None):
        told.clear()
        stand_in = StandIn()
        stand_in.solver(5)                       # something was spent, as the card test's prior and training spend
        for event in events:
            stand_in.stage(*event)
        stand_in.stage(events[-1][0], "failed", 0.5, raises=raises)
        start_run(build_run_host(), stand_in, on_stage=on_stage)
        turn_until(app, lambda: not held.is_live(), 10)
        return history.read(tmp_path / "runs" / f"{held.status.run}.json")["failure"]

    failure = failed_at(calibration, refusal)
    assert told == [(*event, None)[:3] for event in calibration] + [("validate", "failed", 0.5)], told
    assert (text.ended[-1].outcome, failure["type"], failure["message"]) == ("failed", "Refusal", refusal.message)
    failure = failed_at((("prior", "started"),), RuntimeError("CUDA error: out of memory"))
    assert told == [("prior", "started", None), ("prior", "failed", 0.5)], told
    assert (failure["type"], failure["kind"]) == ("RuntimeError", "out of memory"), failure
    failure = failed_at((("prior", "started"),))
    assert (failure["type"], failure["message"]) == ("RuntimeError", STAGE_FAILED_TEXT), failure

    told.clear()
    quiet = StandIn()
    quiet.stage("prior", "started")
    quiet.stage("prior", "failed", 0.5, raises=refusal)
    start_run(build_run_host(), quiet)
    say(app, quiet, text, "the run goes on")
    quiet.release()
    turn_until(app, lambda: not held.is_live(), 10)
    assert told == [] and text.ended[-1].outcome == "finished"


def test_a_step_page_stands_at_the_step_it_is_built_for(tmp_path):
    """A step of the look built for a step stands in that step's slot of the inference screen, in that step's place of
    the window and in the screen's stack, and is built with that step: the window's move to the step shows it. The slot
    of step 3 is the default, as it was; every step of the window takes its place; a key that is no step's is refused
    before anything is built."""
    from core.gui import keys
    from tests._fixtures import build_step_page, build_window, qt_app
    from tests._look_helpers import _settle
    from tests._runs import Clock
    from tests._window_helpers import shown_off_screen
    qt_app()
    _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    window = build_window()
    screen = window.part("inference")
    old = screen.validate_panel
    page = build_step_page(step="checks", window=window)
    assert page.step == "checks" and type(page).__name__ == "_Page"
    assert screen.validate_panel is page and screen.panels()[3] is page and screen.panels().count(page) == 1
    assert screen.pages.indexOf(page) == 3 and screen.pages.indexOf(old) == -1
    assert screen.posterior_panel is not page and screen.panels()[2] is screen.posterior_panel
    assert window._places[page] == ("inference", "checks") and old not in window._places
    shown_off_screen(window, 1300, 820)
    window.go_to("inference", "checks")
    _settle()
    assert screen.current_step() == "checks" and screen.pages.currentWidget() is page
    assert build_step_page().step == "training"
    for number, place in enumerate(keys.STEPS):
        another = build_step_page(step=place.key)
        assert another.step == place.key and another._screen.panels()[number] is another, place.key
    with pytest.raises(KeyError, match="nowhere"):
        build_step_page(step="nowhere")


def test_the_lines_the_helpers_say_are_the_ones_the_engine_writes():
    """The engine's lines that the helpers of tests/_runs.py write are held to the engine itself: the training's total of
    unusable driven recordings, in each of its forms, is the string the engine's own function builds and the run's
    table reads as the row it names; each scope is the engine's own, its whole line found in the engine's source, so
    that a scope cut short or an engine that words it otherwise is seen; a calibration's lines and a narrowing
    round's are the engine's, found in its source or built by its own class, the run total of failed simulations with
    the engine's own limit on a trajectory's size, and a kept round resumed with the region line it says instead of a
    new round's, and the run's table reads those it has a row for."""
    from core import orchestrator
    from core.SBI import pipeline, summaries
    from core.SBI.truncate import TruncationRegion
    from core.gui.run.model import SIMULATION_ROW
    from tests import _runs
    pipeline_text = Path(pipeline.__file__).read_text(encoding="utf-8")
    orchestrator_text = Path(orchestrator.__file__).read_text(encoding="utf-8")
    counted = pipeline._BatchProbeLedger([(312, 1000), (489, 1000), (400, 1000)])
    third = _runs.scope_part(7)
    assert third == ("only the batches this process generated; the cache's first 7 batches were committed without "
                     "per-batch counts")
    for scope in (_runs.SCOPE_WHOLE, _runs.SCOPE_PROCESS, third):
        assert _runs.masked_line(1201, 3000, 3, scope) == counted.summary_line(scope)
        assert _runs.masked_none(scope) == pipeline._BatchProbeLedger().summary_line(scope)
    for scope in (_runs.SCOPE_WHOLE, _runs.SCOPE_PROCESS):        # each the engine's whole line, quotes and all
        assert f'\n            _scope = "{scope}"\n' in pipeline_text, scope
    assert ('\n            _scope = (f"only the batches this process generated; the cache\'s first '
            '{_ledger.first_batch} "\n                      f"batches were committed without per-batch counts")\n'
            ) in pipeline_text
    total = readings.read(_runs.masked_line(1201, 3000, 3, third), "info")
    assert total.name == "chi_total"
    assert (total.values["masked"], total.values["total"], total.values["batches"], total.values["scope"]) == (
        1201, 3000, 3, third)
    assert readings.read(_runs.masked_none(_runs.SCOPE_PROCESS), "info").name == "chi_none"
    with pytest.raises(ValueError):
        _runs.masked_line(5, 0, 3, _runs.SCOPE_WHOLE)

    frame, patho, sbc, tarp = _runs.CALIBRATION_LINES
    assert frame.startswith(f"{SIMULATION_ROW}:") and f'desc="{SIMULATION_ROW}"' in pipeline_text
    assert readings.read(patho, "info").name == "patho_total"
    assert patho.endswith(f" over {summaries._PATHO_MAG:g}") and " over {_PATHO_MAG:g}" in pipeline_text, patho
    assert sbc == "SBC uniformity checks:" and f'log.info("{sbc}")' in orchestrator_text
    assert re.fullmatch(r"TARP: ATC=\S+  KS p=\d\.\d{3}", tarp)
    assert 'log.info(f"TARP: ATC={atc:.3g}  KS p={tarp_kspval:.3f}")' in orchestrator_text

    region, writing, masked, epoch = _runs.ROUND_LINES
    shown = TruncationRegion([0, 2], [-1.2, -0.5], [1.1, 0.8], level=0.9)
    assert region == _runs.region_line() == f"[tsnpe] region from observation obs_1: {shown!r}"
    assert "[tsnpe] region from observation {observation.name or observation.id}: {region!r}" in orchestrator_text
    assert _runs.region_line("20261010T120000") == f"[tsnpe] region of the kept training 20261010T120000: {shown!r}"
    assert "[tsnpe] region of the kept training {kept.id}: {region!r}" in orchestrator_text
    assert [readings.read(line, "info").name for line in (writing, masked, epoch)] == [
        "simulation_writing", "chi_total", "fit_epoch"]
    assert epoch == _runs.epoch_line(1)
    from core.SBI import train
    for n, since, took, training, validation in ((1, 0, 3780.0, -3.0, -3.1), (12, 3, 3541.25, -3.41274, -3.398126)):
        assert _runs.epoch_line(n, since, took, training, validation) == train.fit_epoch_line(
            n, training, validation, took, since), "the helper's epoch line is not the engine's"

    # an averaged training on sets of recordings: each line the helpers say is read by its row, which is held to the
    # engine's source, and the words the rows leave to the engine's own reading are the engine's
    from core.SBI import set_average, set_training
    sets_text = Path(set_training.__file__).read_text(encoding="utf-8")
    average_text = Path(set_average.__file__).read_text(encoding="utf-8")
    said = {_runs.SETS_START: "sets_training", _runs.SETS_NOTHING_KEPT: "sets_nothing_kept",
            _runs.set_pass(41, validation=-3.4012, best=-3.4127): "sets_pass",
            _runs.set_member(2, 3): "sets_member", _runs.set_member(1, 2, average=""): "sets_member",
            _runs.set_stopped(300): "sets_stopped", _runs.set_stopped(41, how="patience"): "sets_stopped",
            _runs.set_averaged(3): "sets_averaging", _runs.set_averaged(2, ""): "sets_averaging_unnamed",
            _runs.set_resuming("20261209T101500", 40, 2): "sets_resuming",
            "[fit] saved after pass 41.": "fit_saved"}
    assert {line: getattr(readings.read(line, "info"), "name", None) for line in said} == said
    assert 'self.redrawn_what = "time scales" if narrowing is None else "rows"' in sets_text
    assert 'return f"the average \'{name}\'" if name else "an unnamed average"' in average_text
    assert all(f'self.stop = "{how}"' in sets_text for how in ("patience", "wall_clock", "max_passes"))
    assert sorted(readings.SET_STOPS) == sorted(model.SET_STOPPED_ON) == ["max_passes", "patience", "wall_clock"]


def test_no_test_and_no_part_of_the_window_reaches_a_run_through_a_panels_flag():
    """Nothing under the program or the suites names a page's old run flag -- a name, an attribute, a name
    defined or imported, a keyword, or a string that is one of them -- read off each file's syntax tree, its
    docstrings and comments aside, this test's own names excepted: whether a run is live, and its stop, are the
    run controller's, and a test that wants a live run starts the stand-in run."""
    import ast
    snippet = ast.parse("\n".join([
        "BasePanel._running = True",                                     # 1: an attribute
        "from core.gui.panels.base_panel import RUN_STATE as state",     # 2: a name imported
        "monkeypatch.setattr(BasePanel, '_set_busy', None)",             # 3: a string that is one
        "def request_cancel_all(_active_cancel=None): pass",             # 4: a name defined, a parameter
        "f(_active_cancel=1)",                                           # 5: a keyword
        "\"\"\"Says _running in its words, which is not code.\"\"\"",   #    a sentence: not read
        "is_running = controller().is_live()"]))                         #    another name
    assert [(line, name) for line, name in _flag_names(snippet)] == [
        (1, "_running"), (2, "RUN_STATE"), (3, "_set_busy"), (4, "request_cancel_all"), (4, "_active_cancel"),
        (5, "_active_cancel")], _flag_names(snippet)
    found = []
    for root in ("core", "tests"):
        for path in sorted((REPO / root).rglob("*.py")):
            for line, name in _flag_names(ast.parse(path.read_text(encoding="utf-8"))):
                found.append(f"{path.relative_to(REPO).as_posix()}:{line} {name}")
    assert found == [], found


def _flag_names(tree) -> list:
    """Each place in ``tree`` that names a page's old run flag, as ``(line, name)`` in the order of the lines: a
    name, an attribute, a name defined or imported, a parameter, a keyword, or a string that is exactly one of
    them. The scan of the program and the suites leaves out this module's list of the names and the test that
    holds the scanner's own example."""
    import ast
    own = set()
    for node in ast.walk(tree):
        if ((isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "_FLAG_NAMES"
                                                  for target in node.targets))
                or (isinstance(node, ast.FunctionDef)
                    and node.name == "test_no_test_and_no_part_of_the_window_reaches_a_run_through_a_panels_flag")):
            own |= {id(inner) for inner in ast.walk(node)}
    found = []
    for node in ast.walk(tree):
        if id(node) in own:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            own.add(id(node.value))                   # a docstring or a lone string: words, not code
            continue
        said = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute)
                else node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                else node.arg if isinstance(node, (ast.arg, ast.keyword))
                else node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None)
        names = ({said} if said else set()) | ({node.name.rsplit(".", 1)[-1], node.asname}
                                                if isinstance(node, ast.alias) else set())
        found += [(node.lineno, name) for name in sorted(names & set(_FLAG_NAMES)) if id(node) not in own]
    return sorted(found, key=lambda place: place[0])


def test_the_run_state_reaches_a_window_through_a_method_of_its_own_and_goes_with_it():
    """The process's one run controller outlives every window; each window, and each page that hears a run's
    end, connects to it through a method of its own object, so a window deleted leaves the controller exactly
    the connections it had before the window was built."""
    from PySide6.QtCore import QCoreApplication, QEvent, SIGNAL
    from core.gui.run.controller import controller
    from tests._fixtures import build_window, qt_app
    qt_app()
    held = controller()

    def counts():
        return (held.receivers(SIGNAL("status_changed(PyObject)")), held.receivers(SIGNAL("run_ended(PyObject)")))

    before = counts()
    window = build_window()
    assert counts() == (before[0] + 1, before[1]), (before, counts())
    window.part("inference")
    assert counts()[0] > before[0] + 1 and counts()[1] > before[1] + 2, (before, counts())
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
    assert counts() == before, (before, counts())


def test_a_part_built_during_a_run_asks_the_controller_and_comes_up_locked():
    """A part, and a whole window, built while a run is live -- here the run of a host no window holds --
    ask the process's run controller: the part comes up locked, and the window built then says at its foot
    that a run is live. The run's end frees them, and the foot then says how it ended."""
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import build_run_host, build_window, qt_app
    from tests._runs import running
    qt_app()
    with running(build_run_host()):
        window = build_window()
        panel = window.panel(InferPanel)
        assert not panel.controls.isEnabled(), "a part built during a run is not locked"
        assert window.shell.rail.foot._title == "Training is running", window.shell.rail.foot._title
    assert panel.controls.isEnabled() and window.shell.rail.foot._title == "Training finished"


def test_the_runs_text_file_reaches_the_disk_on_a_thread_of_its_own(tmp_path, monkeypatch):
    """At most every thirty seconds of the run's clock, the controller's look at the run asks the disk to hold
    the run's text file, on a thread of its own: the window's thread does not wait for the disk, which the
    engine may be writing gigabytes to."""
    import os
    import threading
    from core.gui.run import textfile
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    asked, entered, go = [], threading.Event(), threading.Event()

    def fsync(handle):
        asked.append(threading.current_thread() is threading.main_thread())
        entered.set()
        go.wait(2)

    monkeypatch.setattr(textfile, "os", SimpleNamespace(fsync=fsync, dup=os.dup, close=os.close))
    clock = Clock(_at(8, 19, 2, 11))
    held, stand_in = _controller_on(tmp_path, clock), StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    held.tick()
    assert entered.wait(2) and asked == [False] and not go.is_set(), "the window's thread waited for the disk"
    go.set()
    clock.advance(29)
    held.tick()
    clock.advance(1)
    held.tick()
    turn_until(app, lambda: len(asked) == 2)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert asked == [False, False, True], "the end's request is the window's, once: " + repr(asked)


def test_a_text_file_that_breaks_at_its_head_is_said_and_the_run_goes_on(tmp_path, monkeypatch):
    """A run whose text file cannot be written from its first line says so, as a line that breaks the file is
    said: among the run's full text at warning, and as a message of its page, in the window's own words. The
    run goes on, and ends as it ends."""
    from core.gui.run import textfile
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()

    def refused(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(textfile, "open", refused, raising=False)
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, stand_in = RunText(held), StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    sentence = _LINES["text_file_broken"]
    assert ("warning", sentence) in text.lines, text.lines
    assert held.model.messages()[0].sentence == sentence
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert (held.status.state, held.status.outcome) == ("ended", "finished")


def test_the_head_says_the_memory_limit_in_force_and_where_it_was_set(tmp_path, monkeypatch):
    """The run's head names the memory limit in force for each batch of simulations, read once at its start, and
    where it was set: by the variable of the environment, which wins, or in Settings, which a variable that is not a
    number leaves in force; or says that none is set. The limit is the page's fact the health table
    reads, and where it was set the fact the run's history reads."""
    from core import config
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    for variable, setting, said, limit, source in (
            ("6", 2.5, "Memory limit: 6 GiB for each batch of simulations (set by PRISM_VRAM_CEILING_GIB).", 6.0,
             "environment"),
            (None, 2.5, "Memory limit: 2.5 GiB for each batch of simulations (set in Settings, This computer).",
             2.5, "setting"),
            ("abc", 2.5, "Memory limit: 2.5 GiB for each batch of simulations (set in Settings, This computer).",
             2.5, "setting"),
            (None, 0.0, "No memory limit is set on this computer.", None, "none")):
        if variable is None:
            monkeypatch.delenv("PRISM_VRAM_CEILING_GIB", raising=False)
        else:
            monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", variable)
        monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", setting)
        text, stand_in = RunText(held), StandIn()
        start_run(build_run_host(), stand_in, spec=_training())
        assert text.lines[1] == ("window", said), text.lines
        assert (held.model.spec.facts["memory_limit"], held.model.spec.facts["memory_source"]) == (limit, source)
        stand_in.release()
        turn_until(app, lambda: not held.is_live())


def _memory_line(peak) -> str:
    """The engine's line on a batch's memory, its peak ``peak`` GiB, every other figure of it another number."""
    return _LINES["mem"].replace("peak allocated 10.42", f"peak allocated {peak}")


def test_a_run_writes_what_it_was_handed(tmp_path):
    """The plan a training followed and every setting it was started with, as its page hands them through its own
    ``training_spec``, stand in its history as they were handed, each in its own field, from the first write to the
    last, and the page's number of expected epochs goes with them. A page that hands none leaves both None. The check's
    field stays None. The training's page offering to resume it starts a run of its own, with a history of its own that
    holds the same."""
    from core.gui.panels.inference.base import training_spec as the_pages
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, note, start_run, turn_until
    app = qt_app()
    plan = {"name": "retrain", "path": "NADROWSKI/retrain.txt", "sha256": "ab" * 32, "changed": False}
    settings = {"rows": [{"step": "Training", "name": "num_runs", "label": "Batches", "value": 10_000}],
                "model": "NADROWSKI", "name": "retrain_3", "note": ""}
    cfg = SimpleNamespace(model="NADROWSKI", observation_mode="chi", reparam_rotate=True)

    def pages(**handed):
        return the_pages("Training", ("inference", "training"), "Stop training…", cfg, {"checkpoint_every": 0},
                         narrowed=False, **handed)

    spec = pages(expected_epochs=130, plan=plan, settings=settings)
    assert (spec.expected_epochs, spec.plan, spec.settings) == (130, plan, settings)
    assert (pages().expected_epochs, pages().plan, pages().settings) == (None, None, None)
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    for handed, kept_plan, kept_settings in ((spec, plan, settings), (pages(), None, None)):
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=handed)
        path = tmp_path / "runs" / f"{held.status.run}.json"
        first = history.read(path)
        assert (first["outcome"], first["plan"], first["settings"]) == ("running", kept_plan, kept_settings), first
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        last = history.read(path)
        assert (last["outcome"], last["plan"], last["settings"], last["check"]) == (
            "finished", kept_plan, kept_settings, None), last
    stand_in = StandIn()
    stand_in.kept_fit = note("20261011T121000")
    start_run(build_run_host(), stand_in, spec=spec)
    stopped = held.status.run
    held.request_stop()
    turn_until(app, lambda: not held.is_live())
    assert held.resume_training(stopped)
    again = history.read(tmp_path / "runs" / f"{held.status.run}.json")
    assert (again["id"] != stopped, again["plan"], again["settings"]) == (True, plan, settings), again
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


def test_what_a_history_cannot_hold_costs_the_run_nothing(tmp_path):
    """One value a history cannot hold would lose a run its whole history file, at every write. So what a page hands a
    run for its history is made plain at the run's start, in its plan as in its settings, and reads back so at the first
    write and the last: a path as its text, a tuple or a set as a list, an array or an array's number as plain numbers,
    a time as its text, a key as its text, anything else in words. Plain values stay as they are, None among them, and
    a second making plain changes nothing. The page's own dicts are not the run's: what the page does to its plan or its
    settings during the run, at any depth, reaches no write. And nothing a page can hand fails the start: a value that
    cannot say what it is, an array that cannot be read, a dict or a list that holds itself, a whole number too long to
    write, which is said in words where the longest that can be written stays a number, as a bool stays a bool and an
    array's whole number becomes a plain one."""
    import sys
    import numpy
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text = RunText(held)

    def run_of(spec):
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=spec)
        return stand_in, tmp_path / "runs" / f"{held.status.run}.json"

    def end(stand_in):
        stand_in.release()
        turn_until(app, lambda: not held.is_live())

    settings = {"bounds": Path("Models/nadrowski/bounds/master.txt"), "pair": (1, 2), "batches": numpy.int64(3),
                "rate": numpy.float32(0.5), "on": numpy.bool_(True), "limits": numpy.arange(3.0), "kinds": {"chi"},
                (1, 2): "a key", "at": _at(8, 19, 2).replace(tzinfo=None), "dtype": numpy.dtype("float32"),
                "frozen": frozenset({"chi"}), "array of paths": numpy.array([Path("a")], dtype=object)}
    plain = {"bounds": str(Path("Models/nadrowski/bounds/master.txt")), "pair": [1, 2], "batches": 3, "rate": 0.5,
             "on": True, "limits": [0.0, 1.0, 2.0], "kinds": ["chi"], "(1, 2)": "a key", "at": "2026-10-08T19:02:00",
             "dtype": "float32", "frozen": ["chi"], "array of paths": [str(Path("a"))]}
    stand_in, path = run_of(_training(plan={"path": Path("Models/nadrowski/plans/retrain.txt")}, settings=settings))
    first = history.read(path)
    assert (first["plan"], first["settings"]) == (
        {"path": str(Path("Models/nadrowski/plans/retrain.txt"))}, plain), first
    end(stand_in)
    last = history.read(path)
    assert (last["outcome"], last["plan"], last["settings"]) == (
        "finished", {"path": str(Path("Models/nadrowski/plans/retrain.txt"))}, plain), last
    assert (history.plain(None), history.plain(plain)) == (None, plain)

    pages_own, plan_own = {"rows": [{"value": 1e-9}], "name": "retrain_3"}, {"name": "retrain"}
    stand_in, path = run_of(_training(plan=plan_own, settings=pages_own))
    pages_own["rows"][0]["value"] = "changed inside by the page during the run"
    pages_own["rows"].append("put in by the page during the run")
    pages_own["name"] = "changed by the page during the run"
    plan_own["name"] = "changed by the page during the run"
    end(stand_in)
    kept = history.read(path)
    assert (kept["plan"], kept["settings"]) == (
        {"name": "retrain"}, {"rows": [{"value": 1e-9}], "name": "retrain_3"}), kept

    class Mute:
        """A value that cannot say what it is."""

        def __str__(self):
            raise RuntimeError("no words")

    class Lost:
        """An array whose numbers cannot be read: one on a card that has gone."""

        def __str__(self):
            return "an array on a lost card"

        def tolist(self):
            raise RuntimeError("the card is lost")

    loop, ring = {}, []
    loop["itself"] = loop
    ring.append(ring)
    stand_in, path = run_of(_training(plan={"mute": Mute()},
                                      settings={"lost": Lost(), Mute(): 1, "loop": loop, "ring": ring}))
    written = history.read(path)
    end(stand_in)
    assert written["plan"] == {"mute": "a Mute"}, written
    assert (written["settings"]["lost"], written["settings"]["a Mute"]) == ("an array on a lost card", 1), written
    deep, through = written["settings"]["loop"], 0
    while isinstance(deep, dict):
        deep, through = deep["itself"], through + 1
    assert (isinstance(deep, str), through) == (True, history.PLAIN_DEPTH - 1), written
    deep, through = written["settings"]["ring"], 0
    while isinstance(deep, list):
        deep, through = deep[0], through + 1
    assert (isinstance(deep, str), through) == (True, history.PLAIN_DEPTH - 1), written

    limit = sys.get_int_max_str_digits()
    too_long, longest, words = 10 ** limit, 10 ** (limit - 1), "a whole number too long to write"
    stand_in, path = run_of(_training(settings={
        "too long": too_long, "too long below nought": -too_long, "longest": longest, "on": True, "off": False,
        "whole": 12, "array's whole": numpy.int64(2 ** 62), "array": numpy.array([too_long, 7], dtype=object),
        too_long: "a key"}))
    written = history.read(path)
    end(stand_in)
    assert written["settings"] == {"too long": words, "too long below nought": words, "longest": longest, "on": True,
                                   "off": False, "whole": 12, "array's whole": 2 ** 62, "array": [words, 7],
                                   words: "a key"}
    assert [type(written["settings"][name]) for name in ("on", "off", "whole", "array's whole", "longest")] == [
        bool, bool, int, int, int]
    assert [line for line in text.texts() if "history" in line] == []


def test_the_history_names_the_limit_its_source_and_this_computer(tmp_path, monkeypatch):
    """A run's history names the memory limit in force at its start, where it was set and the computer it ran on: the
    setting alone is "setting"; a number in the variable wins over the setting and is "environment", at 0 too, where
    the planner reads no limit; a variable that is blank or no number leaves the setting in force; with neither there
    is no limit and no source. The health table's number stays a number, and the source stands beside it. The training
    its page resumes reads all three again at its own start, and at no write after it. A computer that cannot say its
    name, or says one that cannot be read, costs the run nothing."""
    import socket
    from core import config
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, note, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    for variable, setting, limit, source in (
            (None, 6.0, 6.0, "setting"), ("2.5", 6.0, 2.5, "environment"), ("abc", 6.0, 6.0, "setting"),
            ("  ", 6.0, 6.0, "setting"), ("0", 6.0, None, "environment"), (None, 0.0, None, "none"),
            ("abc", 0.0, None, "none")):
        if variable is None:
            monkeypatch.delenv("PRISM_VRAM_CEILING_GIB", raising=False)
        else:
            monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", variable)
        monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", setting)
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=_training())
        run = history.read(tmp_path / "runs" / f"{held.status.run}.json")
        assert run["memory_limit"] == {"gib": limit, "source": source, "computer": "LAB-PC"}, (variable, setting)
        assert (held.model.spec.facts["memory_limit"], held.model.spec.facts["memory_source"]) == (limit, source)
        stand_in.release()
        turn_until(app, lambda: not held.is_live())

    stand_in = StandIn()
    stand_in.kept_fit = note("20261011T121000")
    start_run(build_run_host(), stand_in, spec=_training())
    stopped = held.status.run
    held.request_stop()
    turn_until(app, lambda: not held.is_live())
    monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", "2.5")
    monkeypatch.setattr(socket, "gethostname", lambda: "OTHER-PC")
    assert held.resume_training(stopped)
    resumed = held.status.run
    assert history.read(tmp_path / "runs" / f"{resumed}.json")["memory_limit"] == {
        "gib": 2.5, "source": "environment", "computer": "OTHER-PC"}
    monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", "1.5")
    monkeypatch.setattr(socket, "gethostname", lambda: "THIRD-PC")
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert history.read(tmp_path / "runs" / f"{resumed}.json")["memory_limit"] == {
        "gib": 2.5, "source": "environment", "computer": "OTHER-PC"}, "read once, at the start"
    monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", "2.5")

    def no_name():
        raise OSError("this computer has no name")

    monkeypatch.setattr(socket, "gethostname", no_name)
    stand_in = StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    run = held.status.run
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert history.read(tmp_path / "runs" / f"{run}.json")["memory_limit"] == {
        "gib": 2.5, "source": "environment", "computer": ""}, "a computer with no name cost the run its history"

    def odd_name():
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "this computer's name is no text")

    monkeypatch.setattr(socket, "gethostname", odd_name)
    stand_in = StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    run = held.status.run
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert history.read(tmp_path / "runs" / f"{run}.json")["memory_limit"]["computer"] == ""


def test_the_health_of_a_run_is_written_whole(tmp_path):
    """A run's history holds its whole health once any part of it is known: the failed and the simulated counts, the
    largest memory peak its lines said (not the last, not what was reserved, not the card's size), the batches split,
    each once however often it was halved and by either way of halving (the line of a batch that failed after both
    splits is no split), whether it ended for lack of memory, and the comparison with the audit (None for a run that
    said no total of unusable driven recordings). A run that said none of it holds none; a run that said
    some of it holds that, the rest None, nought or False. A run that ran out of memory and was tried again did not end
    for lack of memory unless it ended so: finishing, stopped or failing otherwise afterwards, it holds no such end;
    ended by "Stop trying", it does; and its file says no such thing during the pause. What its tries met stays: a try's
    peak and its splits outlive it. A write while the run is live holds what is known by then."""
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, say, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held = _controller_on(tmp_path, clock)
    text = RunText(held)
    other_rows = _LINES["oom_split_rows"].replace("6151", "6152")
    other_simulation = _LINES["oom_split_simulation"].replace("6151", "6153")
    nothing = {"failed": None, "simulated": None, "memory_peak": None, "batches_split": 0, "out_of_memory": False,
               "comparison": None}

    def health(*lines, ending=None):
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=_training())
        run = held.status.run
        if lines:
            say(app, stand_in, text, *lines)
        if ending is None:
            stand_in.release()
        else:
            stand_in.fail(ending)
        turn_until(app, lambda: not held.is_live())
        return history.read(tmp_path / "runs" / f"{run}.json")["health"]

    lack = RuntimeError("CUDA error: out of memory")
    assert health(_memory_line(3.25), _memory_line(5.4), _memory_line(4.75), _LINES["oom_split_simulation"],
                  _LINES["oom_split_rows"], _LINES["batch_failed"], other_rows, other_simulation, _LINES["patho_total"],
                  ending=lack) == {
        "failed": 30_720, "simulated": 20_480_000, "memory_peak": 5.4, "batches_split": 3, "out_of_memory": True,
        "comparison": None}
    assert health() is None
    assert health(ending=ValueError("a failure of another kind")) is None
    assert health(_memory_line(5.4), ending=ValueError("a failure of another kind")) == {
        **nothing, "memory_peak": 5.4}
    assert health(other_rows) == {**nothing, "batches_split": 1}
    assert health(other_simulation) == {**nothing, "batches_split": 1}
    assert health(_LINES["patho_total"]) == {**nothing, "failed": 30_720, "simulated": 20_480_000}
    assert health(ending=RuntimeError("CUDA error: out of memory")) == {**nothing, "out_of_memory": True}

    def tried_again(*tried, end, said=()):
        """A training that ran out of memory, and how it ended: at its pause, or tried again first."""
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=_training(retries=True))
        run = held.status.run
        if said:
            say(app, stand_in, text, *said)
        stand_in.fail(RuntimeError("CUDA error: out of memory"))
        turn_until(app, lambda: held.status.state == "retrying")
        paused = history.read(tmp_path / "runs" / f"{run}.json")["health"]
        assert not (paused or {}).get("out_of_memory"), "the file during the pause says how the run ended"
        if tried:
            clock.advance(60)
            held.tick()
            turn_until(app, lambda: len(stand_in.calls) == 2)
        end(stand_in)
        turn_until(app, lambda: not held.is_live())
        return history.read(tmp_path / "runs" / f"{run}.json")["health"]

    assert tried_again(1, end=lambda stand_in: stand_in.release()) is None, "a run that finished ended well"
    assert tried_again(1, end=lambda _stand_in: held.request_stop()) is None, "a stop is no lack of memory"
    assert tried_again(end=lambda _stand_in: held.stop_trying()) == {**nothing, "out_of_memory": True}
    assert tried_again(1, end=lambda stand_in: stand_in.release(), said=(_memory_line(5.4), other_rows)) == {
        **nothing, "memory_peak": 5.4, "batches_split": 1}, "a try that recovered keeps what the run met"
    assert tried_again(1, end=lambda stand_in: stand_in.fail(ValueError("a failure of another kind"))) is None

    stand_in = StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    run = held.status.run
    say(app, stand_in, text, _memory_line(5.4), _epoch(1))
    assert history.read(tmp_path / "runs" / f"{run}.json")["health"]["memory_peak"] == 5.4, "a live write holds it"
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


def test_the_fits_wall_time_and_a_failed_save_come_from_the_note(tmp_path):
    """The note of a kept training says how long it has trained and the last save that failed: the history's fit holds
    each in its own field, after a stop as after a failure, and during the pause after a failure that is tried again. A
    note that says neither, and a fit with no note, leave both None."""
    from dataclasses import replace
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, note, say, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text = RunText(held)
    told = replace(note("20261011T121000"), wall_seconds=120.0, save_error="disk full")

    def fit(kept, end):
        stand_in = StandIn()
        stand_in.kept_fit = kept
        start_run(build_run_host(), stand_in, spec=_training())
        run = held.status.run
        say(app, stand_in, text, _epoch(1))
        end(stand_in)
        turn_until(app, lambda: not held.is_live())
        record = history.read(tmp_path / "runs" / f"{run}.json")["fit"]
        return record["wall_seconds"], record["save_error"]

    def stop(_stand_in):
        held.request_stop()

    def fail(stand_in):
        stand_in.fail(ValueError("a failure of another kind"))

    assert fit(told, stop) == (120.0, "disk full")
    assert fit(told, fail) == (120.0, "disk full")
    assert fit(note("20261011T121000"), stop) == (None, None)
    assert fit(None, lambda stand_in: stand_in.release()) == (None, None)

    stand_in = StandIn()
    stand_in.kept_fit = told
    start_run(build_run_host(), stand_in, spec=_training(retries=True))
    run = held.status.run
    say(app, stand_in, text, _epoch(1))
    stand_in.fail(RuntimeError("CUDA error: out of memory"))
    turn_until(app, lambda: held.status.state == "retrying")
    record = history.read(tmp_path / "runs" / f"{run}.json")["fit"]
    assert (record["wall_seconds"], record["save_error"]) == (120.0, "disk full")
    held.stop_trying()
    turn_until(app, lambda: not held.is_live())


def test_the_expected_epochs_are_the_typed_number_else_the_last_trainings(tmp_path, monkeypatch):
    """The epochs a fit is expected to run are the number typed on its page, with the words that say so, and the store
    is not read for it; else those of the newest finished training of its kind, with the words that name it; else there
    are none. A run of no kind reads no store, and a typed number needs no kind. A run's start asks the very same
    question: what the public call answers is what its model and its axis hold."""
    import json
    from core.artifacts import use_store
    from core.artifacts.store import MANIFEST, Summary
    from core.gui.run.controller import RunController
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    root = tmp_path / "Artifacts"
    path = root / "posteriors" / "retrain_aug__x"
    path.mkdir(parents=True)
    (path / MANIFEST).write_text(json.dumps({"config": {"model": "NADROWSKI"}, "body": {
        "mode": "chi", "training": {"epochs_trained": 90}}}), encoding="utf-8")
    newest = Summary("posterior", "retrain_aug", "retrain_aug", _at(5, 10, 0).isoformat(), "", path, True, None,
                     mode="chi", amortized=True)
    listed, calls = [newest], []
    store = SimpleNamespace(root=root, list=lambda kind: (calls.append(kind), listed if kind == "posterior" else [])[1])
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    typed = (130, "about 130 epochs: the number given on the Training page")
    last = (90, "about 90 epochs: the last training of this kind, retrain_aug, ran 90")

    def started_with(spec):
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=spec)
        stand_in.say(_LINES["budget"])
        stand_in.say(_epoch(1, took=60.0))
        turn_until(app, lambda: held.model.stage == "Fitting")
        said = held.model.expected_epochs(), held.model.axis().follows
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        return said

    with use_store(store):
        assert (held.expected_epochs(_training(expected_epochs=130)), calls) == (typed, [])
        assert held.expected_epochs(RunSpec("Prior", ("inference", "prior"), expected_epochs=130)) == typed
        assert (held.expected_epochs(RunSpec("Prior", ("inference", "prior"))), calls) == (None, [])
        assert (held.expected_epochs(_training()), calls) == (last, ["posterior"])
        listed.clear()
        assert held.expected_epochs(_training()) is None
        listed.append(newest)
        calls.clear()
        assert started_with(_training(expected_epochs=130)) == (
            130, "About 130 epochs: the number given on the Training page.")
        assert [kind for kind in calls if kind == "posterior"] == [], "a typed number read the store"
        assert started_with(_training()) == (
            90, "About 90 epochs: the last training of this kind, retrain_aug, ran 90.")
        monkeypatch.setattr(RunController, "expected_epochs", lambda _held, _spec: (77, "about 77 epochs: one rule"))
        assert started_with(_training()) == (77, "About 77 epochs: one rule."), "a run's start has a rule of its own"


def test_a_resume_that_passes_no_name_still_says_when_the_kept_name_was_taken(tmp_path):
    """A resume's call hands no name: its page puts the kept training's name in the run's own, and that is the name the
    run was asked to have. Saved without it, because another record took it while the run was going, the end says so and
    the history keeps the name asked; saved with it, nothing more is said. A call's own name wins, and a run that is no
    resume asks for no name but its call's."""
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    taken = "It was saved without its name: 'retrain_3' was taken while the run was going."

    def saved_as(saved, **call):
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=_training(), **call)
        run = held.status.run
        stand_in.release(SimpleNamespace(kind="posterior", id="q1", name=saved))
        turn_until(app, lambda: not held.is_live())
        assert stand_in.calls == [((), call)], stand_in.calls
        return held.status.sentence, history.read(tmp_path / "runs" / f"{run}.json")["result"]

    for saved in ("", "another_name"):
        said, result = saved_as(saved, resume_fit="20261011T121000")
        assert taken in said, said
        assert result == {"kind": "posterior", "id": "q1", "name": saved, "asked": "retrain_3"}
    said, result = saved_as("retrain_3", resume_fit="20261011T121000")
    assert ("without its name" not in said, result["asked"]) == (True, "retrain_3"), said
    said, result = saved_as("", resume_fit="20261011T121000", name="again")
    assert ("It was saved without its name: 'again' was taken" in said, result["asked"]) == (True, "again"), said
    said, result = saved_as("")
    assert ("without its name" not in said, result["asked"]) == (True, ""), said


def test_the_controllers_look_hands_the_model_the_solvers_count_and_the_time(tmp_path):
    """Each second the controller looks at a live run and hands its model the solver's count and the time. A
    solver that stepped is a sign of life, so a run that prints nothing while its solver steps is not silent; a
    run that does neither is, and is said to be from its first minute."""
    from core.progress import SOLVER
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held, stand_in = _controller_on(tmp_path, clock), StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    held.tick()
    clock.advance(60)
    before = SOLVER.steps
    stand_in.solver(5)
    turn_until(app, lambda: SOLVER.steps != before)
    held.tick()
    assert held.model.messages() == (), held.model.messages()
    clock.advance(60)
    held.tick()
    assert [(message.kind, message.sentence) for message in held.model.messages()] == [
        ("warn", "No output for 1 minute.")], held.model.messages()
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


def test_an_end_acknowledged_is_written_and_a_runs_place_is_found_by_its_id(tmp_path):
    """Someone has seen how a run ended: acknowledged by its id, the run the controller holds leaves the
    controller idle and its history file says so, and an older run's file, acknowledged by its id, says so too.
    A run's place is found by its id: the held run's from its spec, an older run's from its file, and none for an
    id no run has."""
    from core.gui.run import history
    from core.gui.run.model import IDLE
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    folder, older, run = tmp_path / "runs", "20261001T090000-measurement", "20261008T190211-training"
    history.write(folder, {"id": older, "word": "Measurement", "started": _at(1, 9, 0), "ended": _at(1, 9, 30),
                           "outcome": "finished", "place": ["temperature", "one_cell"]})
    held, stand_in = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), StandIn()
    start_run(build_run_host(), stand_in, spec=_training())
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert (held.status.unacknowledged_end, held.status.run) == (True, run), held.status
    assert (held.where(run), held.where(older), held.where("20261002T090000-video")) == (
        ("inference", "training"), ("temperature", "one_cell"), None)
    held.acknowledge(run)
    assert held.status == IDLE, held.status
    assert history.read(folder / f"{run}.json")["acknowledged"] is True, "the end acknowledged is not in its file"
    held.acknowledge(older)
    assert history.read(folder / f"{older}.json")["acknowledged"] is True, "the older run's file says nothing"


@pytest.mark.parametrize("fails", ["at the start", "during the run", "at the end", "every time"])
def test_a_history_file_that_cannot_be_written_is_said_once_and_tried_again(fails, tmp_path, monkeypatch):
    """A write of the run's history file that fails stops nothing: the run goes on and ends as it ends, and no
    panel stays locked. The failure is said once, in the window's words, in the run's full text and in its text
    file, after the file's head, wherever the write failed, the run's first moment among them; the full text
    holds the file's lines in the file's order. The history is tried again at the run's next moment that writes
    it: a write that failed once leaves the run's end in its history, and the end's own failure is mended when
    the end is acknowledged; a file that can never be written is said once all the same."""
    from core.gui.run import history
    from core.gui.run.controller import HISTORY_BROKEN_TEXT
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    real, calls = history.write, []
    error = OSError(13, "Permission denied")
    failing = {"at the start": (1,), "during the run": (2,), "at the end": (3,), "every time": None}[fails]

    def write(folder, record):
        calls.append(record.get("outcome"))
        if failing is None or len(calls) in failing:
            raise error
        return real(folder, record)

    monkeypatch.setattr(history, "write", write)
    folder, run = tmp_path / "runs", "20261008T190211-training"
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, stand_in, host = RunText(held), StandIn(), build_run_host()
    start_run(host, stand_in, spec=_training())
    stand_in.say(_LINES["rotation_begins"])
    turn_until(app, lambda: held.status.stage == "Rotation")
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    said = ("window", HISTORY_BROKEN_TEXT.format(f"{type(error).__name__}: {error}"))
    assert (held.status.state, held.status.outcome, len(text.ended)) == ("ended", "finished", 1), held.status
    assert host.controls.isEnabled(), "a broken history left the panels locked"
    assert calls == ["running", "running", "finished"], calls
    written = _entries(folder / f"{run}.txt")
    assert (text.lines.count(said), written.count(said)) == (1, 1), (text.lines, written)
    assert written == text.lines, (written, text.lines)
    kept = history.read(folder / f"{run}.json") or {}
    assert kept.get("outcome") == {"at the end": "running", "every time": None}.get(fails, "finished"), kept
    held.acknowledge(run)
    kept = history.read(folder / f"{run}.json") or {}
    assert (kept.get("outcome"), kept.get("acknowledged")) == (
        (None, None) if fails == "every time" else ("finished", True)), kept


def test_a_history_that_cannot_be_written_once_its_end_is_seen_is_said_once_and_keeps_what_its_end_wrote(
        tmp_path, monkeypatch):
    """The run's end is written whole; the write that says its end has been seen fails. That failure is said once,
    in the window's words, in the run's full text and on its page, though no earlier write of the run failed;
    nothing more goes into its text file, which its end closed; and the history file keeps what its end wrote, its
    end not seen, so that the next launch says it."""
    from core.gui.run import history
    from core.gui.run.controller import HISTORY_LEFT_TEXT
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    real, error = history.write, OSError(13, "Permission denied")

    def write(folder, record):
        if record.get("acknowledged"):
            raise error
        return real(folder, record)

    monkeypatch.setattr(history, "write", write)
    folder, run = tmp_path / "runs", "20261008T190211-training"
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, stand_in, host = RunText(held), StandIn(), build_run_host()
    start_run(host, stand_in, spec=_training())
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    ended, written = (folder / f"{run}.json").read_bytes(), _entries(folder / f"{run}.txt")
    held.acknowledge(run)
    said = HISTORY_LEFT_TEXT.format(f"{type(error).__name__}: {error}")
    assert (text.lines.count(("window", said)), host.run_view.full_text.lines().count(said)) == (1, 1), text.lines
    assert _entries(folder / f"{run}.txt") == written, "a line went into the text file the run's end closed"
    assert (folder / f"{run}.json").read_bytes() == ended, "the history file lost what the run's end wrote"
    kept = history.read(folder / f"{run}.json")
    assert (kept["outcome"], kept["acknowledged"]) == ("finished", False), kept


def test_a_stop_over_a_failure_and_a_stop_too_late_leave_the_full_text_in_the_files_order(tmp_path):
    """What the worker says itself once the run's function has ended -- the failure a stop may have replaced,
    with its traceback, and a stop that came too late to stop anything -- reaches the run's full text where the
    run's text file holds it: before how the run ended. The full text holds the file's lines in the file's
    order."""
    from core.gui.streams import WorkerCancelled
    from core.gui.worker import CANCEL_TOO_LATE_TEXT, IN_FLIGHT_TEXT
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, WindowsStop, start_run, turn_until
    app = qt_app()
    held, stop = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), WindowsStop()

    def stopped_over_a_failure():
        try:
            raise RuntimeError("a failure the run may already have dealt with")
        except RuntimeError:
            raise WorkerCancelled()

    def finished_with_a_stop_too_late():
        try:
            raise RuntimeError("something the run recovered from")
        except RuntimeError:
            stop()                                    # inside a handler: deferred, and nothing checks again
            print("the last thing the run writes")
        return "the payload"

    for fn, outcome, note in ((stopped_over_a_failure, "stopped", IN_FLIGHT_TEXT),
                              (finished_with_a_stop_too_late, "finished", CANCEL_TOO_LATE_TEXT)):
        text = RunText(held)
        start_run(build_run_host(), fn, spec=_training())
        turn_until(app, lambda: not held.is_live())
        written = _entries(tmp_path / "runs" / f"{held.status.run}.txt")
        assert held.status.outcome == outcome, held.status
        assert ("warning", note) in written[:-1], written
        assert written == text.lines, (written, text.lines)


def test_a_start_that_fails_before_its_worker_is_queued_leaves_nothing_locked_and_no_file(tmp_path, monkeypatch):
    """A start that raises once every panel is locked and before its worker is queued -- here its worker cannot be
    made -- raises to the page as it came, and is taken back: no run is live, the status is published idle again,
    every panel is free, the page's results are given back from the run's page, and the run's two files are removed.
    A load taken back so, which never took the column, leaves a stopped run's page where it was."""
    from core.gui.panels.run_host import RunHost
    from core.gui.run.model import IDLE
    from tests._fixtures import build_run_host, choose, qt_app
    from tests._runs import Clock, RunText, StandIn, a_worker_that_cannot_be_made, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, host, other = RunText(held), build_run_host(), build_run_host()
    with pytest.raises(TypeError), a_worker_that_cannot_be_made():
        start_run(host, StandIn(), spec=_training())
    assert (held.is_live(), held.status) == (False, IDLE), held.status
    assert [status.state for status in text.statuses] == ["starting", "idle"], text.statuses
    assert all(panel.controls.isEnabled() for panel in RunHost._instances) and other.controls.isEnabled()
    assert (host.results.currentWidget() is host.figures, host.run_view.isAncestorOf(host.figure_stack)) == (
        True, False), "the run's page kept the page's results for a run that never started"
    assert list((tmp_path / "runs").iterdir()) == [], "a start taken back left a file"
    start_run(host, StandIn(), spec=_training())
    choose(monkeypatch, words="Stop training")
    host.run_view.stop_button.click()
    turn_until(app, lambda: not held.is_live())
    with pytest.raises(TypeError), a_worker_that_cannot_be_made():
        start_run(host, StandIn(word="Prior load"), spec=_load())
    assert (host.results.currentWidget() is host.run_view, host.run_view.mode, host.run_view.sentence.text()) == (
        True, "ended", "Training was stopped on Thu 8 Oct, 19:02, as it started. Nothing was simulated."), (
        "a load taken back lost the stopped run's page")


@pytest.mark.parametrize("where", ["at its end", "as it is handed the run", "at its first drawing"])
def test_a_run_page_that_cannot_be_drawn_holds_up_neither_the_runs_start_nor_its_end(where, tmp_path,
                                                                                    monkeypatch):
    """The run's page is drawn inside the run's own sequence and never in its way. A page that cannot be drawn
    as its run ends leaves that end whole -- every panel free, the status published, the end said once, the run's
    payload let go -- and the failure goes to the program's last-resort error. One that cannot be drawn as its run
    starts, as it is handed the run or at its first drawing, fails the start, which is taken back like any other:
    no run live, the status published idle, every panel free, the page's results given back, no file kept."""
    from core.gui.panels.run_host import RunHost
    from core.gui.run.model import IDLE
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    text, host, other = RunText(held), build_run_host(), build_run_host()
    view, hooked = host.run_view, []
    monkeypatch.setattr("sys.excepthook", lambda kind, error, trace: hooked.append(str(error)))
    drawn = view.show_status

    def broken(*_args, **_kwargs):
        raise RuntimeError("the run's page cannot be drawn")

    if where == "at its end":
        monkeypatch.setattr(view, "show_status",
                            lambda status, model: drawn(status, model) if status.live else broken())
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training())
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        app.processEvents()
        run = held._run
        assert ([status.state for status in text.statuses], [status.outcome for status in text.ended]) == (
            ["starting", "ended"], ["finished"]), "a page that could not be drawn held up the run's end"
        assert (run.worker, run.token, held.status.state) == (None, None, "ended"), "the run's payload was kept"
        assert hooked == ["the run's page cannot be drawn"], hooked
    else:
        monkeypatch.setattr(view, "begin" if where == "as it is handed the run" else "show_status", broken)
        with pytest.raises(RuntimeError, match="the run's page cannot be drawn"):
            start_run(host, StandIn(), spec=_training())
        assert (held.is_live(), held.status) == (False, IDLE), held.status
        assert [status.state for status in text.statuses][-1:] == ["idle"], text.statuses
        assert host.results.currentWidget() is host.figures, "the run's page kept the page's results"
        assert list((tmp_path / "runs").glob("*")) == [], "a start taken back left a file"
    assert all(panel.controls.isEnabled() for panel in RunHost._instances) and other.controls.isEnabled()


# ── this computer: kept awake while a run is live, and the reason Windows is given not to end the session ──
# What the calls to Windows are named, which no file under core/ but the one that makes them names.
_WINDOWS_CALLS = ("SetThreadExecutionState", "ShutdownBlockReason", ".alert(")
# The reason a training gives at each stage, and one whose fit is not saved as it goes.
_RUNNING = ("Training retrain_3 is running. Shutting down stops it. Nothing has been simulated yet. The rotation will "
            "be computed again next time.")
_SIMULATING = "Training retrain_3 is simulating. Shutting down stops it; the simulations done so far are saved first."
_FITTING = ("Training retrain_3 is fitting. Shutting down loses the epoch in progress; the epochs finished so far are "
            "kept.")
_SAVING = ("Training retrain_3 is saving its posterior. Shutting down stops it; the training is kept with its fit "
           "complete, and resuming it writes the posterior.")
_LOSES_THE_FIT = "Shutting down loses the fit: nothing of it can be saved. The simulations are kept."
# Every other kind of run: its spec, as its page hands it, and the reason it gives.
_OTHER_REASONS = (
    (RunSpec("Prior build", ("inference", "prior"), stop_button="Stop the prior build…", kinds=("prior",)),
     "Prior build is running. Shutting down stops it. Nothing of the prior is kept; it is built again from the start "
     "next time."),
    (RunSpec("Check", ("inference", "checks"), name="Calibration", stop_button="Stop the calibration…"),
     "Check Calibration is running. Shutting down stops it. A check writes its record only when it finishes, so "
     "nothing of this one is kept."),
    (RunSpec("Inference", ("inference", "infer"), stop_button="Stop the inference…"),
     "Inference is running. Shutting down stops it. The inference is not kept. An observation it has already written "
     "stays in Records."),
    (_load(), "Prior load is running. Shutting down stops it."),
)


def _guards(request):
    """tests/conftest.py as pytest holds it: tests/ is no package, so pytest holds its conftest under a name of its
    own, and imported by name the file would be loaded a second time, beside the one whose fixtures are in force."""
    here = REPO / "tests" / "conftest.py"
    return next(plugin for plugin in request.config.pluginmanager.get_plugins()
                if getattr(plugin, "__file__", None) and Path(plugin.__file__).resolve() == here)


def test_a_test_that_leaves_the_applications_font_set_fails(request):
    """No test leaves the application's font other than it found it: left set, every later test would draw in it, and the
    program's fonts registered again later would take its family for the toolkit's own, as a whole run once found. The
    session's check is driven here as the test runner drives it: a test that changes nothing passes; one that sets the
    font and puts it back passes; one that leaves it set fails, named, with the font it began with in force again."""
    from PySide6.QtGui import QFont
    from tests._fixtures import qt_app
    app = qt_app()
    began = app.font().toString()
    around_a_test = _guards(request)._application_font_put_back.__wrapped__   # the function the fixture was made from
    test = around_a_test()
    next(test)
    with pytest.raises(StopIteration):
        next(test)
    test = around_a_test()
    next(test)
    app.setFont(QFont("Courier New", 21))
    app.setFont(_font(began))
    with pytest.raises(StopIteration):
        next(test)
    test = around_a_test()
    next(test)
    app.setFont(QFont("Courier New", 21))
    with pytest.raises(pytest.fail.Exception, match="the test ended with the application's font set, now put back"):
        next(test)
    assert app.font().toString() == began, "the font the test began with is not in force again"


def test_a_test_that_began_with_no_application_is_held_to_a_new_ones_font(request):
    """A test that began before any application was built, and builds one that it leaves with a font set, fails as well:
    the font it is held to is the one the toolkit gives a new application, which is in force again after it."""
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication
    from tests._fixtures import qt_app
    app = qt_app()
    began = app.font().toString()
    around_a_test = _guards(request)._application_font_put_back.__wrapped__
    with pytest.MonkeyPatch.context() as before_the_application:
        before_the_application.setattr(QApplication, "instance", lambda: None)
        test = around_a_test()
        next(test)
    new = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).toString()
    app.setFont(QFont("Courier New", 21))
    try:
        with pytest.raises(pytest.fail.Exception, match="the test ended with the application's font set, now put back"):
            next(test)
        assert app.font().toString() == new, "the font a new application is given is not in force again"
    finally:
        app.setFont(_font(began))


def test_a_test_that_leaves_the_folder_of_plans_bound_to_another_fails(request, tmp_path):
    """A test whose body binds the window's folder of plans to another by assignment, and leaves it so, fails at its
    end, once the folder it began with is in force again."""
    from core.gui import plans
    began = plans.PLAN_FOLDER
    around_a_test = _guards(request)._streams_put_back.__wrapped__     # the function the fixture was made from
    test = around_a_test()
    next(test)
    plans.PLAN_FOLDER = tmp_path
    try:
        with pytest.raises(pytest.fail.Exception, match="the window's folder of plans bound to another, now put back"):
            next(test)
        assert plans.PLAN_FOLDER == began, "the folder the test began with is not in force again"
    finally:
        plans.PLAN_FOLDER = began


def test_a_test_that_leaves_the_streams_and_the_folder_of_plans_bound_has_both_put_back(request, tmp_path):
    """A test that leaves both the standard streams bound to a window's log and the window's folder of plans bound to
    another fails at its end with both put back, and the failure names both: the one found first does not leave the
    other bound for every later test."""
    import sys
    from core.gui import __main__ as entry
    from core.gui import plans
    began_folder, began_streams = plans.PLAN_FOLDER, (sys.stdout, sys.stderr)
    around_a_test = _guards(request)._streams_put_back.__wrapped__     # the function the fixture was made from
    test = around_a_test()
    next(test)
    entry.bind_streams(tmp_path / "window-log.txt")
    plans.PLAN_FOLDER = tmp_path / "plans"
    try:
        with pytest.raises(pytest.fail.Exception) as failed:
            next(test)
        said = str(failed.value)
        assert "standard streams bound" in said and "folder of plans bound" in said, said
        assert (sys.stdout, sys.stderr) == began_streams and plans.PLAN_FOLDER == began_folder, said
    finally:
        plans.PLAN_FOLDER = began_folder
        entry.unbind_streams()
        sys.stdout, sys.stderr = began_streams


def _font(words: str):
    """A font as its words say it."""
    from PySide6.QtGui import QFont
    font = QFont()
    font.fromString(words)
    return font


def test_a_test_that_ends_with_a_windows_request_standing_fails(request):
    """No test leaves the computer kept awake or a reason against ending the session registered, and no test that is
    not marked for the real screen reaches Windows. In every such test the session's guard stands in for the calls of
    core/gui/this_computer.py and keeps each, with what it was handed and the thread it came from; what a test's
    record leaves standing -- the computer still kept awake, a reason still registered, Windows reached -- is
    ``windows_requests_left``'s to say, and it says nothing of a record that leaves nothing. The guard's own function
    is driven here as the test runner drives it, around a test that leaves each standing and around one that leaves
    nothing: the first fail at their end, the module's record of the last request put back. The end of a test, which
    stops a run the test left live and so lets go of what the run asked, is torn down before the guard reads its
    record: it names the guard among the fixtures it needs. Under core/ no file but that module names Windows'
    calls."""
    import inspect
    from core.gui import this_computer
    guards = _guards(request)
    assert "windows_asked" in inspect.signature(guards._built_widgets_let_go.__wrapped__).parameters, (
        "the end of a test is not torn down before the guard of the requests made of Windows reads its record")
    left, window = guards.windows_requests_left, object()
    balanced = [("keep_awake", (True,), "MainThread"),
                ("block_shutdown", (window, "Training is running."), "MainThread"),
                ("block_shutdown", (window, "Training is fitting."), "MainThread"), ("flash", (window,), "MainThread"),
                ("keep_awake", (False,), "MainThread"), ("block_shutdown", (window, None), "MainThread")]
    assert (left([]), left(balanced)) == ([], [])
    assert left(balanced[:4]) == ["the computer is still kept awake",
                                  "a reason against shutting down is still registered: 'Training is fitting.'"]
    assert left(balanced + [("windows", ("kernel32.SetThreadExecutionState",), "MainThread")]) == [
        "Windows was reached by a test not marked for the real screen: kernel32.SetThreadExecutionState"]

    around_a_test = guards.windows_asked.__wrapped__       # the function the fixture was made from
    reached = "Windows was reached by a test not marked for the real screen: kernel32.SetThreadExecutionState"
    for leaves, wanted in (("nothing", None), ("awake", "the computer is still kept awake"),
                           ("reason", "a reason against shutting down is still registered: 'Training is fitting.'"),
                           ("Windows", reached)):
        run = around_a_test(request)
        calls = next(run)                                  # before the test
        assert this_computer.keep_awake(True) is True     # the test: the stand-ins, each kept
        assert this_computer.block_shutdown(window, "Training is fitting.") is True
        if leaves != "awake":
            this_computer.keep_awake(False)
        if leaves != "reason":
            this_computer.block_shutdown(window, None)
        if leaves == "Windows":
            with pytest.raises(RuntimeError):
                this_computer._windows("kernel32", "SetThreadExecutionState")
        assert all(thread == "MainThread" for _name, _args, thread in calls) and len(calls) >= 2, calls
        if wanted is None:
            with pytest.raises(StopIteration):
                next(run)                                  # after the test: nothing standing
        else:
            with pytest.raises(AssertionError, match=re.escape(wanted)):
                next(run)
        assert this_computer.state() == (False, None), "the guard did not put back the module's record"

    named = {path.relative_to(REPO).as_posix(): [call for call in _WINDOWS_CALLS
                                                 if call in path.read_text(encoding="utf-8")]
             for path in sorted((REPO / "core").rglob("*.py"))}
    assert {path: calls for path, calls in named.items() if calls} == {
        "core/gui/this_computer.py": list(_WINDOWS_CALLS)}, "a file under core/ but this_computer.py calls Windows"


def test_a_plan_written_into_the_suites_own_folder_fails_the_session(request):
    """The folder of plans the session binds for every window holds nothing at the session's end: a plan written there
    while the run went, in its model's folder of plans, fails it, by its path, once the folder bound before is in force
    again."""
    from core.gui import plans
    began = plans.PLAN_FOLDER
    around_the_run = _guards(request)._no_plans_written.__wrapped__      # the function the fixture was made from
    run = around_the_run(request.getfixturevalue("tmp_path_factory"))
    next(run)
    folder = plans.model_folder(plans.PLAN_FOLDER, "NADROWSKI")
    folder.mkdir(parents=True)
    (folder / "left.txt").write_text("# Training\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="the suites' own folder of plans was written to") as failed:
        next(run)
    assert "left.txt" in str(failed.value) and plans.PLAN_FOLDER == began, failed.value


def test_a_plan_written_into_the_real_folder_fails_the_run(request, tmp_path, monkeypatch):
    """The plans a person saves live among the program's inputs, each model's in the folder of plans of the model's own
    folder, and no test may add a path there, take one away, write over one or make a folder where there is none: a
    file left there would be read by the next launch as one of the person's own, and a plan written over cannot be
    brought back. The session's guard over the inputs keeps the listing of every model's folder and its files' bytes as
    the run begins and checks them as the run ends. Its own function is driven here as the test runner drives it, with
    the program's inputs put in a folder of this test's own: a plan made where the model had no folder of plans fails
    at the end of the run, a run that changes nothing passes, a subfolder beside the plan, and a plan rewritten under
    its own name fails, named. ``check_inputs_kept`` of tests/conftest.py, which the guard calls, is then tried on
    folders of this test's own: a folder that is not there and stays so passes, and so does one that holds a plan the
    person saved before the run, unchanged; a file added beside it, a plan rewritten, a plan taken away, the folder
    alone made where there was none, a file in it and the folder alone gone each fail the check. A failure names what
    changed: a path, a plan rewritten marked so and ahead of the paths that came or went, or the folder itself, so that
    a folder empty before or after is not read as nothing; and it says that a file saved by hand during the run fails
    the same way. The guard stands for the whole session, by itself, and so does the binding of the window's folder of
    plans to one of the session's own."""
    from core import config
    from tests import _settings_folder
    words = "the suite changed what the real inputs folder"
    monkeypatch.setattr(config, "RESOURCES_ROOT", tmp_path / "inputs")
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "inputs" / "Models")
    plans = config.plans_folder("NADROWSKI")
    plan = plans / "usual.txt"
    config.model_folder("NADROWSKI").mkdir(parents=True)
    around_the_run = _guards(request)._no_inputs_written.__wrapped__     # the function the fixture was made from
    run = around_the_run()
    next(run)                                                            # as the run begins, no folder of plans
    plans.mkdir()
    plan.write_text("the person's", encoding="utf-8")
    with pytest.raises(AssertionError, match=words):
        next(run)                                                        # as it ends, a plan in a new folder
    (plans / "older").mkdir()
    run = around_the_run()
    next(run)
    with pytest.raises(StopIteration):
        next(run)                                                        # nothing changed: the run passes
    run = around_the_run()
    next(run)
    plan.write_text("a test's", encoding="utf-8")
    with pytest.raises(AssertionError, match=words) as failed:
        next(run)
    assert repr(f"{plan} (rewritten)") in str(failed.value), f"the guard did not name {plan}: {failed.value}"

    check = _guards(request).check_inputs_kept
    folder = tmp_path / "Models"
    check(folder, _settings_folder.listing(folder), {})                  # not there, and still not there
    usual = folder / "nadrowski" / "plans" / "usual.txt"
    usual.parent.mkdir(parents=True)
    usual.write_text("the person's", encoding="utf-8")                   # a plan the person saved before the run
    held, kept = _settings_folder.listing(folder), {str(usual): usual.read_bytes()}
    check(folder, held, kept)
    added = usual.parent / "new.txt"
    added.write_text("", encoding="utf-8")
    with pytest.raises(AssertionError, match=words) as failed:
        check(folder, held, kept)
    assert repr(str(added)) in str(failed.value), f"the check did not name {added}: {failed.value}"
    assert "saved by hand while the run was going" in str(failed.value), (
        f"the check did not say a person can cause this too: {failed.value}")
    added.unlink()
    usual.write_text("a test's", encoding="utf-8")
    others = [usual.parent / f"{number}.txt" for number in range(6)]     # more than are named, sorted ahead of the plan
    for other in others:
        other.write_text("", encoding="utf-8")
    with pytest.raises(AssertionError, match=words) as failed:
        check(folder, held, kept)
    assert repr(f"{usual} (rewritten)") in str(failed.value), f"the rewritten plan was crowded out: {failed.value}"
    for other in others:
        other.unlink()
    usual.unlink()
    with pytest.raises(AssertionError, match=words) as failed:
        check(folder, held, kept)
    assert repr(str(usual)) in str(failed.value), f"the check did not name the plan: {failed.value}"
    appears = tmp_path / "appears"
    held = _settings_folder.listing(appears)
    appears.mkdir()
    with pytest.raises(AssertionError, match=words) as failed:
        check(appears, held, {})                                         # the folder alone, made where none was
    assert "['the folder itself (made)']" in str(failed.value), f"the check did not name the folder: {failed.value}"
    (appears / "made.txt").write_text("", encoding="utf-8")
    with pytest.raises(AssertionError, match=words) as failed:
        check(appears, held, {})
    assert repr(str(appears / "made.txt")) in str(failed.value), f"the check did not name the file: {failed.value}"
    (appears / "made.txt").unlink()
    held = _settings_folder.listing(appears)
    appears.rmdir()
    with pytest.raises(AssertionError, match=words) as failed:
        check(appears, held, {})                                         # the folder alone, gone
    assert "['the folder itself (gone)']" in str(failed.value), f"the check did not name the folder: {failed.value}"

    tree = ast.parse((REPO / "tests" / "conftest.py").read_text(encoding="utf-8"))
    for name in ("_no_inputs_written", "_no_plans_written"):
        guard, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
        assert [ast.unparse(one) for one in guard.decorator_list] == ["pytest.fixture(scope='session', autouse=True)"]


def test_a_file_written_into_the_real_inputs_fails_the_run(request, tmp_path, monkeypatch):
    """The program's inputs a person edits by hand, everything under the inputs' root -- every model's folder, with its
    bounds files, its cells, its units file and a model's own file, in the folder of every model's, and whatever stands
    beside that folder -- hold at the run's end what they held as it began: the same paths, and each file the same
    bytes. A file left there would be read by the next launch as one of the person's own, a model among the person's
    models, and a file written over cannot be brought back. The session's guard keeps the root's listing and its files'
    bytes as the run begins and checks them as it ends; its own function is driven here as the test runner drives it,
    with the program's inputs put in a folder of this test's own. A run that changes nothing passes, and so does one
    whose test model came and went; a file written beside the folder of every model's, where the earlier layout kept a
    model's bounds files, fails it, and so does a file added in a model's folder of bounds files, in its folder of
    cells, in its own folder and in the folder of every model's, a file rewritten under its own name, a file taken away
    and the root made where there was none, and a run that changes two models' folders, which names both. A failure
    names the root and the path, a file rewritten marked so, and says that a file saved by hand during the run fails
    the same way; it never says what a file holds. The guard stands for the whole session, by itself."""
    import shutil
    from core import config
    words = "the suite changed what the real inputs folder"
    inputs = tmp_path / "inputs"
    models = inputs / "Models"
    monkeypatch.setattr(config, "RESOURCES_ROOT", inputs)
    monkeypatch.setattr(config, "MODELS_PATH", models)
    # Written out here, not read off the guard: the folders of a model's own and the folder of every model's.
    folders = (config.bounds_folder("NADROWSKI"), config.cells_folder("NADROWSKI"), config.model_folder("NADROWSKI"),
               models)
    cell = config.cells_folder("NADROWSKI") / "own.txt"

    def the_person_s() -> None:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        cell.write_text("the person's own words", encoding="utf-8")

    the_person_s()
    around_the_run = _guards(request)._no_inputs_written.__wrapped__     # the function the fixture was made from
    run = around_the_run()
    next(run)                                                            # as the run begins
    config.bounds_folder("SBITEST").mkdir(parents=True)
    (config.bounds_folder("SBITEST") / "default.txt").write_text("a test model's bounds", encoding="utf-8")
    shutil.rmtree(config.model_folder("SBITEST"))                        # a test model that came and went
    with pytest.raises(StopIteration):
        next(run)                                                        # nothing left changed: the run passes

    def failure(change) -> str:
        """What the run says as it ends, ``change`` made while it went: it must fail."""
        run = around_the_run()
        next(run)
        change()
        with pytest.raises(AssertionError, match=words) as failed:
            next(run)
        said = str(failed.value)
        assert "saved by hand while the run was going" in said, f"the check did not say a person can cause this: {said}"
        assert "words" not in said.replace(words, ""), f"the check said what a file holds: {said}"
        return said

    earlier = inputs / "Bounds" / "nadrowski" / "left.txt"              # where the earlier layout kept a bounds file

    def written_where_the_earlier_layout_kept_it() -> None:
        earlier.parent.mkdir(parents=True)
        earlier.write_text("a test's words", encoding="utf-8")

    said = failure(written_where_the_earlier_layout_kept_it)
    assert f"{words} {inputs} holds" in said and repr(str(earlier)) in said, said
    shutil.rmtree(inputs / "Bounds")
    for folder in folders:
        added = folder / "left.txt"
        said = failure(lambda: added.write_text("a test's words", encoding="utf-8"))
        assert f"{words} {inputs} holds" in said and repr(str(added)) in said, (folder, said)
        added.unlink()
    said = failure(lambda: cell.write_text("a test's words", encoding="utf-8"))
    assert f"{words} {inputs} holds" in said and repr(f"{cell} (rewritten)") in said, said
    said = failure(cell.unlink)
    assert f"{words} {inputs} holds" in said and repr(str(cell)) in said, said
    shutil.rmtree(inputs)
    said = failure(inputs.mkdir)
    assert f"{words} {inputs} holds" in said and "['the folder itself (made)']" in said, said
    the_person_s()
    both = (config.bounds_folder("NADROWSKI") / "one.txt", config.model_folder("SHM") / "two.txt")
    config.model_folder("SHM").mkdir()
    said = failure(lambda: [path.write_text("a test's words", encoding="utf-8") for path in both])
    assert f"{words} {inputs} holds" in said and all(repr(str(path)) in said for path in both), (
        f"the failure did not name both models' folders: {said}")

    tree = ast.parse((REPO / "tests" / "conftest.py").read_text(encoding="utf-8"))
    guard, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_no_inputs_written"]
    assert [ast.unparse(one) for one in guard.decorator_list] == ["pytest.fixture(scope='session', autouse=True)"]


def test_the_test_model_is_taken_out_however_its_test_ends(tmp_path, monkeypatch):
    """The test model the suites install among the program's inputs (tests/_fixtures.py's ``install_sbitest``), so that
    the command-line tool can be driven with real input files, is taken out again however the test that installed it
    ends: a block that installs it through ``sbitest_installed`` and raises leaves none of its files and no model
    registered, as one that ends well does; and an install that fails partway, its files written and the model not yet
    loaded, takes out what it wrote before its failure goes on. An install that finds the test model's files there
    already, as a run killed partway leaves them, refuses before it writes anything, naming them, and leaves them as it
    found them, byte for byte. Tried with the program's inputs in a folder of this test's own and the record of models
    that would not load on a stand-in, so that nothing of the real inputs and nothing of the process's own record is
    touched."""
    from core import config, registry
    from tests._fixtures import install_sbitest, sbitest_installed
    inputs = tmp_path / "inputs"
    monkeypatch.setattr(config, "MODELS_PATH", inputs / "Models")
    monkeypatch.setattr(registry, "load_errors", [])
    assert registry.get("SBITEST") is None, "the test model is registered already: this test would take it out"

    def left() -> list:
        return sorted(path.relative_to(inputs).as_posix() for path in inputs.rglob("*") if path.is_file())

    class Raised(RuntimeError):
        """A failure put in here: of a test's body, or of the install."""

    with pytest.raises(Raised):
        with sbitest_installed() as (bounds, cell):
            assert Path(bounds).is_file() and Path(cell).is_file() and registry.get("SBITEST") is not None, left()
            raise Raised("the test's body failed")
    assert (left(), registry.get("SBITEST")) == ([], None), "a test that raised left the test model installed"
    with sbitest_installed():
        assert left() != []
    assert (left(), registry.get("SBITEST")) == ([], None), "a test that ended well left the test model installed"

    def unloadable():
        raise Raised("the model could not be loaded")

    monkeypatch.setattr(registry, "load_user_models", unloadable)
    with pytest.raises(Raised):
        install_sbitest()
    assert (left(), registry.get("SBITEST")) == ([], None), "an install that failed partway left what it wrote"

    own = config.model_folder("SBITEST")
    for leftover in (config.model_file("SBITEST"), config.units_file("SBITEST"),
                     config.bounds_folder("SBITEST") / "default.txt", config.cells_folder("SBITEST") / "default.txt"):
        leftover.parent.mkdir(parents=True, exist_ok=True)
        leftover.write_bytes(b"the bytes found there")
        with pytest.raises(AssertionError, match="already among the program's inputs") as refused:
            install_sbitest()
        said = str(refused.value)
        assert repr(str(leftover if leftover.parent == own else leftover.parent)) in said, said
        assert "bytes found" not in said, f"the refusal said what a file holds: {said}"
        found = (left(), leftover.read_bytes())
        assert found == ([leftover.relative_to(inputs).as_posix()], b"the bytes found there"), (
            f"the refused install wrote over what it found: {found[0]}")
        assert registry.get("SBITEST") is None, "the refused install registered the test model"
        leftover.unlink()
        if leftover.parent != own:
            leftover.parent.rmdir()


def test_the_computer_is_kept_awake_from_the_start_of_a_run_to_its_end(tmp_path, windows_asked):
    """Windows is asked to keep the computer awake as a run starts, and to let it sleep again as the run ends: once
    each, both from the window's thread, however the run ends -- finished, stopped or failed. The request stands
    through the run's stop, and the run's end lets the computer sleep before its end is published."""
    from PySide6.QtCore import QObject
    from tests import _built
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held, host = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), build_run_host()

    def awake():
        return [(args[0], thread) for name, args, thread in windows_asked if name == "keep_awake"]

    class Ends(QObject):
        """What Windows had been asked of keeping the computer awake when each run's end was published."""

        def __init__(self):
            super().__init__()
            self.asked = []
            held.run_ended.connect(self.ended)
            _built.keep(self)

        def ended(self, _status):
            self.asked.append(awake())

    ends = Ends()
    for ending in ("finished", "stopped", "failed"):
        windows_asked.clear()
        del ends.asked[:]
        text, stand_in = RunText(held), StandIn()
        start_run(host, stand_in, spec=_training())
        assert (held.status.state, awake()) == ("starting", [(True, "MainThread")]), (ending, awake())
        stand_in.say(_LINES["budget"])
        turn_until(app, lambda: _LINES["budget"] in text.texts())
        if ending == "stopped":
            held.request_stop()
            assert held.status.state == "stopping"
        assert awake() == [(True, "MainThread")], f"the request did not stand while the run was live: {awake()}"
        if ending == "finished":
            stand_in.release()
        elif ending == "failed":
            stand_in.fail(RuntimeError("the cell file could not be read"))
        turn_until(app, lambda: not held.is_live())
        assert [status.outcome for status in text.ended] == [ending]
        assert ends.asked == [awake()] == [[(True, "MainThread"), (False, "MainThread")]], (
            f"{ending}: not asked once each way from the window's thread, or let sleep after the end was published: "
            f"{ends.asked}, {awake()}")


@pytest.mark.parametrize("kind", ["a training", "a narrowing round", "an inference", "a check"])
def test_a_run_that_ends_with_no_outcome_ends_failed_and_lets_go_of_everything(kind, tmp_path, windows_asked):
    """A run's worker can end with none of the three outcomes, no result, no error and no stop, when an exception of a
    kind no clause of the run takes, or the capture's own exit, passes every handler. Such a run ends failed through
    the run's end, as any run ends: its history says it failed, with no failure of its own to try again, its full text
    and its text file that it ended without saying how; every panel is free again, the computer let sleep, the reason
    against ending the session, registered while the run was live, withdrawn, and its page ended, with no stop to
    press. A training and a narrowing round, whose failure after a lack of the card's memory the window tries again,
    end so too."""
    from core.gui.panels.run_host import RunHost
    from core.gui.run import history
    from core.gui.worker import UNSAID_TEXT
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, runs_that_end_unsaid, start_run, turn_until
    app = qt_app()
    held, host = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), build_run_host()
    text, view = RunText(held), host.run_view
    spec = {"a training": training_spec(), "a narrowing round": training_spec("Narrowing round"),
            "an inference": RunSpec("Inference", ("inference", "infer"), name="cell_b",
                                    stop_button="Stop the inference…"),
            "a check": RunSpec("Check", ("inference", "checks"), name="Calibration",
                               stop_button="Stop the calibration…")}[kind]
    with runs_that_end_unsaid():
        start_run(host, StandIn(word=spec.word), spec=spec)
        turn_until(app, lambda: not held.is_live(), 10)
    run = held.status.run
    record = history.read(tmp_path / "runs" / f"{run}.json")
    filed = (tmp_path / "runs" / f"{run}.txt").read_text(encoding="utf-8").splitlines()
    assert (held.status.state, held.status.outcome, record["outcome"], record["failure"],
            record["ended"] is not None) == ("ended", "failed", "failed", None, True), (held.status, record)
    assert (text.texts()[-1], filed[-1].endswith(f" window {UNSAID_TEXT}")) == (UNSAID_TEXT, True), (
        text.texts()[-3:], filed[-3:])
    assert all(panel.controls.isEnabled() for panel in RunHost._instances if hasattr(panel, "controls")), (
        "a panel was left locked")
    awake = [(args[0], thread) for name, args, thread in windows_asked if name == "keep_awake"]
    reasons = [args[1] for name, args, _thread in windows_asked if name == "block_shutdown"]
    assert awake == [(True, "MainThread"), (False, "MainThread")], awake
    assert (bool(reasons) and bool(reasons[0]), reasons[-1:]) == (True, [None]), (
        "the reason against ending the session was not registered while the run was live, or not withdrawn", reasons)
    assert (view.mode, view.stop_button.isVisibleTo(view), view.sentence.text()) == (
        "ended", False, f"{spec.word} {spec.name} failed."), view.sentence.text()


def test_the_reason_against_shutting_down_follows_the_runs_stage(tmp_path, windows_asked):
    """From a run's first line to its end Windows is given the reason PRISM should not be shut down, the words Windows
    lists beside PRISM: registered on the newest window built as the run is running, set again at each change of its
    stage, standing through its stop, and withdrawn as it ends, each from the window's thread; none while it starts.
    A training, and a narrowing round in its own name, says it is simulating, fitting, or saving its posterior, and
    what shutting down then loses and keeps (a fit not saved as it goes is lost whole); before its simulation, and
    every other kind of run, a live simulation's and a load's too, it says that shutting down stops it, then what its
    stop keeps, as its stop's question says it."""
    from tests._fixtures import build_run_host, build_window, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held = _controller_on(tmp_path, clock)
    build_window()                                     # an earlier window: the reason goes on the newest
    window, host = build_window(), build_run_host()

    def reasons():
        return [(args[1], args[0] is window, thread) for name, args, thread in windows_asked
                if name == "block_shutdown"]

    def said(text, stand_in, *lines):
        for line in lines:
            stand_in.say(line)
        turn_until(app, lambda: lines[-1] in text.texts())

    def given(*words):
        return [(word, True, "MainThread") for word in words]

    # a training through its stages, stopped in its simulation
    text, stand_in = RunText(held), StandIn(takes_stops=False)
    start_run(host, stand_in, spec=_training())
    held.tick()                                        # the controller's look, while the run starts
    assert (held.status.state, reasons()) == ("starting", []), "a reason was registered before the run's first line"
    said(text, stand_in, _LINES["budget"])
    assert reasons() == given(_RUNNING)
    said(text, stand_in, _LINES["rotation_begins"])
    assert reasons() == given(_RUNNING, _RUNNING), "the reason was not set again at the rotation"
    said(text, stand_in, _LINES["rotation_done"], _LINES["simulation_writing"])
    assert reasons() == given(_RUNNING, _RUNNING, _SIMULATING)
    held.request_stop()
    clock.advance(30)
    held.tick()
    assert (held.status.state, reasons()) == ("stopping", given(_RUNNING, _RUNNING, _SIMULATING)), (
        "the reason did not stand through the stop")
    stand_in.say("the line at which the stop is taken")
    turn_until(app, lambda: not held.is_live())
    assert reasons() == given(_RUNNING, _RUNNING, _SIMULATING, None), "the reason was not withdrawn at the end"

    # a training to its fit and the saving of its posterior; then one whose fit is not saved as it goes
    for saved, fitting, saving in ((True, _FITTING, _SAVING),
                                   (False, f"Training retrain_3 is fitting. {_LOSES_THE_FIT}",
                                    f"Training retrain_3 is saving its posterior. {_LOSES_THE_FIT}")):
        windows_asked.clear()
        text, stand_in = RunText(held), StandIn()
        start_run(host, stand_in, spec=_training())
        for line in (_LINES["budget"], _LINES["rotation_begins"], _LINES["rotation_done"],
                     _LINES["simulation_writing"], *(() if saved else (_LINES["fit_saving_off"],)),
                     _LINES["simulation_complete"], _epoch(1), _epoch(2, since=20)):   # 20 since the best: it ends
            said(text, stand_in, line)
        assert held.model.stage == "Saving"
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        assert reasons() == given(_RUNNING, _RUNNING, _SIMULATING, fitting, saving, None), (saved, reasons())

    # a narrowing round, carried to its fit: a training's words, in the round's own name
    windows_asked.clear()
    text, stand_in = RunText(held), StandIn(word="Narrowing round")
    start_run(host, stand_in, spec=_training(word="Narrowing round", name="round_2",
                                             facts={**_training().facts, "narrowed": True}))
    for line in (_LINES["budget"], _LINES["rotation_begins"], _LINES["rotation_done"], _LINES["simulation_writing"],
                 _LINES["simulation_complete"], _epoch(1)):
        said(text, stand_in, line)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert reasons() == given(*(words.replace("Training retrain_3", "Narrowing round round_2")
                                for words in (_RUNNING, _RUNNING, _SIMULATING, _FITTING)), None), reasons()

    # every other kind of run
    for spec, reason in _OTHER_REASONS:
        windows_asked.clear()
        text, stand_in = RunText(held), StandIn(word=spec.word)
        start_run(host, stand_in, spec=spec)
        assert reasons() == [], spec.word
        said(text, stand_in, "a line of the run")
        assert reasons() == given(reason), spec.word
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        assert reasons() == given(reason, None), spec.word


# ── a run's end, in words ──
def _ended_record(**changed) -> dict:
    """A training's history as the window writes it at the training's end: stopped on Sun 11 Oct at 12:31, in its
    fit, its 20,480,000 simulations kept and its training kept up to epoch 62; ``changed`` sets any field, and a
    field of ``fit`` or ``simulation_set`` it does not name reads None."""
    record = {"id": "20261008T190211-training", "word": "Training", "name": "retrain_3",
              "place": ["inference", "training"], "records_root": "records", "started": _at(8, 19, 2, 11),
              "ended": _at(11, 12, 31), "last_heard": None, "outcome": "stopped", "stop_reason": None,
              "stage": "Fitting", "acknowledged": False,
              "tries": [{"started": _at(8, 19, 2, 11), "ended": _at(11, 12, 31), "outcome": "stopped",
                         "failure": None, "batches_before": 0, "batches_after": 10_000, "epochs_before": None,
                         "epochs_after": 62}],
              "simulation_set": {"folder": _FOLDER, "batches": 10_000, "at_start": 0, "at_end": 10_000,
                                 "per_batch": 2_048, "seconds_per_batch": 9.7},
              "fit": {"epochs": 62, "best_epoch": 60, "ended_by": None, "simulations": 20_480_000, "kept_id": "k1",
                      "passes": 62, "expected": None, "discarded": False},
              "result": None, "failure": None}
    for field in ("fit", "simulation_set"):
        if isinstance(changed.get(field), dict):
            changed = {**changed, field: {**{name: None for name in record[field]}, **changed[field]}}
    record.update(changed)
    return record


def _ended_try(ended, outcome, batches) -> list:
    """A run's one try, begun on Thu 8 Oct at 19:02, as its history keeps it at the run's end."""
    return [{"started": _at(8, 19, 2, 11), "ended": ended, "outcome": outcome, "failure": None, "batches_before": 0,
             "batches_after": batches, "epochs_before": None, "epochs_after": None}]


_FINISHED = dict(outcome="finished", stage="Saving", started=_at(8, 19, 10), ended=_at(14, 14, 10),
                 tries=_ended_try(_at(14, 14, 10), "finished", 10_000),
                 result={"kind": "posterior", "id": "q1", "name": "retrain_3", "asked": "retrain_3"})
_SAVED = "Training finished on Wed 14 Oct, 14:10, after 5 days 19 hours. The posterior retrain_3 is saved."
_FIT_KEPT = "The 20,480,000 simulations are kept; the training is kept up to epoch 62, so you can resume it."
# How each kind of end is said: what its history holds beyond ``_ended_record``'s, the moment it is said at, whether
# a stop came too late, then its sentence and what the foot says was kept.
_ENDS = {
    "finished": (_FINISHED, _at(14, 14, 10), False, _SAVED, ""),
    "finished a week and more ago": (
        _FINISHED, _at(22, 9, 0), False,
        "Training finished on 14 Oct 2026, 14:10, after 5 days 19 hours. The posterior retrain_3 is saved.", ""),
    "finished, saved without its name": (
        {**_FINISHED, "result": {"kind": "posterior", "id": "q1", "name": "", "asked": "retrain_3"}}, _at(14, 14, 10),
        False, "Training finished on Wed 14 Oct, 14:10, after 5 days 19 hours. The posterior is saved. It was saved "
               "without its name: 'retrain_3' was taken while the run was going.", ""),
    "finished, the fit ended earlier than its estimate": (
        {**_FINISHED, "fit": {"epochs": 84, "best_epoch": 64, "ended_by": "patience", "expected": 130}},
        _at(14, 14, 10), False, f"{_SAVED} The fit ended at epoch 84, earlier than the estimate of about 130: "
                                f"validation had not improved for 20 epochs (best at epoch 64).", ""),
    "finished, the fit ended later than its estimate": (
        {**_FINISHED, "fit": {"epochs": 140, "best_epoch": 120, "ended_by": "patience", "expected": 130}},
        _at(14, 14, 10), False, f"{_SAVED} The fit ended at epoch 140: validation had not improved for 20 epochs "
                                f"(best at epoch 120).", ""),
    "finished, the fit ended with no estimate": (
        {**_FINISHED, "fit": {"epochs": 84, "best_epoch": 64, "ended_by": "patience"}}, _at(14, 14, 10), False,
        f"{_SAVED} The fit ended at epoch 84: validation had not improved for 20 epochs (best at epoch 64).", ""),
    "finished, the fit stopped at its limit": (
        {**_FINISHED, "fit": {"epochs": 51, "best_epoch": 49, "ended_by": "limit", "expected": 130}},
        _at(14, 14, 10), False, f"{_SAVED} The fit stopped at its epoch limit after 51 epochs, before it had stopped "
                                f"improving. The saved network is the last epoch's, not the best (epoch 49).", ""),
    "finished, a stop asked too late": (
        _FINISHED, _at(14, 14, 10), True, f"{_SAVED} A stop was asked for, but the run had already finished.", ""),
    "stopped during the fit": (
        {}, _at(11, 12, 31), False, f"Training was stopped on Sun 11 Oct, 12:31, during the fit. {_FIT_KEPT}",
        _FIT_KEPT),
    "stopped during the fit, its training discarded": (
        {"fit": {"epochs": 62, "best_epoch": 60, "simulations": 20_480_000, "kept_id": "k1", "passes": 62,
                 "discarded": True}}, _at(11, 12, 31), False,
        "Training was stopped on Sun 11 Oct, 12:31, during the fit. The 20,480,000 simulations are kept; the training "
        "was discarded, as you asked.",
        "The 20,480,000 simulations are kept; the training was discarded, as you asked."),
    "failed during the fit, its training discarded": (
        {"outcome": "failed", "tries": _ended_try(_at(11, 12, 31), "failed", 10_000),
         "fit": {"epochs": 62, "best_epoch": 60, "simulations": 20_480_000, "kept_id": "k1", "passes": 62,
                 "discarded": True},
         "failure": {"type": "RuntimeError", "message": "the fit's epoch 63 failed", "kind": "out of memory",
                     "reopen": True}}, _at(11, 12, 31), False,
        "Training failed on Sun 11 Oct, 12:31, during the fit: the graphics card ran out of memory. The 20,480,000 "
        "simulations are kept; the training was discarded, as you asked.",
        "The 20,480,000 simulations are kept; the training was discarded, as you asked."),
    "stopped during the simulation": (
        {"stage": "Simulation", "fit": None, "tries": _ended_try(_at(11, 12, 31), "stopped", 6_150)}, _at(11, 12, 31),
        False, "Training was stopped on Sun 11 Oct, 12:31, during simulation. The 6,150 batches simulated so far are "
               "kept; you can continue from batch 6,150.",
        "The 6,150 batches simulated so far are kept; you can continue from batch 6,150."),
    "stopped during the rotation": (
        {"stage": "Rotation", "fit": None, "simulation_set": None, "tries": _ended_try(_at(11, 12, 31), "stopped", 0)},
        _at(11, 12, 31), False, "Training was stopped on Sun 11 Oct, 12:31, during the rotation. Nothing was "
                                "simulated.", "Nothing was simulated."),
    "stopped when Windows shut down": (
        {"stop_reason": "Windows shut down"}, _at(11, 12, 31), False,
        f"Training was stopped on Sun 11 Oct, 12:31, when Windows shut down. {_FIT_KEPT}", _FIT_KEPT),
    "stopped when Windows shut down, PRISM ended before the run": (
        {"stop_reason": "Windows shut down", "last_heard": _at(11, 12, 33), "fit": {"simulations": 20_480_000},
         "tries": _ended_try(_at(11, 12, 31), "stopped", 9_950)}, _at(11, 12, 40), False,
        "Training was stopped on Sun 11 Oct, 12:31, when Windows shut down. What it had saved by then is kept.",
        "What it had saved by then is kept."),
    "stopped, in a history written before the stop's reason was kept": (
        {"stop_reason": "left out"}, _at(11, 12, 31), False,
        f"Training was stopped on Sun 11 Oct, 12:31, during the fit. {_FIT_KEPT}", _FIT_KEPT),
    "failed": (
        {"outcome": "failed", "stage": "Simulation", "fit": None, "tries": _ended_try(_at(11, 12, 31), "failed", 6_150),
         "failure": {"type": "OutOfMemoryError", "message": "CUDA out of memory.", "kind": "out of memory",
                     "reopen": False}}, _at(11, 12, 31), False,
        "Training failed on Sun 11 Oct, 12:31, during simulation: the graphics card ran out of memory. The "
        "simulations up to batch 6,150 are kept.", "The simulations up to batch 6,150 are kept."),
    "failed, its tries ended when Windows shut down": (
        {"outcome": "failed", "stop_reason": "Windows shut down", "stage": "Simulation", "fit": None,
         "tries": _ended_try(_at(11, 12, 31), "failed", 6_150),
         "failure": {"type": "OutOfMemoryError", "message": "CUDA out of memory.", "kind": "out of memory",
                     "reopen": False}}, _at(11, 12, 31), False,
        "Training failed on Sun 11 Oct, 12:31, during simulation: the graphics card ran out of memory. The "
        "simulations up to batch 6,150 are kept.", "The simulations up to batch 6,150 are kept."),
    "not seen to end": (
        {"outcome": "not seen to end", "stage": "Simulation", "ended": None, "last_heard": _at(3, 3, 12), "fit": None,
         "simulation_set": {"folder": _FOLDER, "batches": 10_000, "at_start": 0, "at_end": 6_150},
         "tries": _ended_try(None, None, 6_150)}, _at(8, 19, 2), False,
        "PRISM closed while this training was running; last heard Sat 3 Oct, 03:12, simulation, batch 6,150 of "
        "10,000.", "What it had saved by then is kept."),
    "a measurement finished": (
        {"word": "Measurement", "name": "cell_a_3oct", "place": ["temperature", "one_cell"], "outcome": "finished",
         "stage": "Driven", "started": _at(11, 11, 19), "fit": None, "simulation_set": None,
         "result": {"kind": "fdt", "id": "f1", "name": "cell_a_3oct", "asked": "cell_a_3oct"}}, _at(11, 12, 31),
        False, "Measurement finished on Sun 11 Oct, 12:31, after 1 hour 12 minutes. The record cell_a_3oct is saved.",
        ""),
    # an older PRISM's run of a page this window no longer has: its stop is said as any other run's
    "a measurement stopped": (
        {"word": "Measurement", "name": "cell_a_3oct", "place": ["temperature", "one_cell"], "stage": "Driven",
         "fit": None, "simulation_set": None}, _at(11, 12, 31), False,
        "Measurement was stopped on Sun 11 Oct, 12:31. What the run has not written yet is not kept.",
        "What the run has not written yet is not kept."),
    "a check finished, under the name asked for": (
        {"word": "Check", "name": "Calibration", "place": ["inference", "checks"], "outcome": "finished",
         "stage": None, "started": _at(11, 12, 19), "fit": None, "simulation_set": None,
         "result": {"kind": "calibration", "id": "c1", "name": "cal_oct", "asked": "cal_oct"}}, _at(11, 12, 31),
        False, "Check finished on Sun 11 Oct, 12:31, after 12 minutes. The calibration cal_oct is saved.", ""),
    "a check finished, asked for no name": (
        {"word": "Check", "name": "Calibration", "place": ["inference", "checks"], "outcome": "finished",
         "stage": None, "started": _at(11, 12, 19), "fit": None, "simulation_set": None,
         "result": {"kind": "calibration", "id": "c1", "name": "", "asked": ""}}, _at(11, 12, 31), False,
        "Check finished on Sun 11 Oct, 12:31, after 12 minutes. The calibration is saved.", ""),
    "a sweep study finished, which names no record": (
        {"word": "Sweep study", "name": "sweep_a", "place": ["temperature", "sweep"], "outcome": "finished",
         "stage": None, "started": _at(11, 9, 1), "fit": None, "simulation_set": None, "result": None},
        _at(11, 12, 31), False, "Sweep study finished on Sun 11 Oct, 12:31, after 3 hours 30 minutes.", ""),
    "stopped during the fit, no training kept": (
        {"fit": {"epochs": 3, "best_epoch": 2, "simulations": 20_480_000}}, _at(11, 12, 31), False,
        "Training was stopped on Sun 11 Oct, 12:31, during the fit. The 20,480,000 simulations are kept.",
        "The 20,480,000 simulations are kept."),
    "stopped as its fit ended, before its posterior was written": (
        {"stage": "Saving"}, _at(11, 12, 31), False,
        "Training was stopped on Sun 11 Oct, 12:31, as its fit ended. The training is kept with its fit complete; "
        "resuming it writes the posterior.", "The training is kept with its fit complete; resuming it writes the "
                                             "posterior."),
    "failed during the fit, its training kept": (
        {"outcome": "failed", "tries": _ended_try(_at(11, 12, 31), "failed", 10_000),
         "failure": {"type": "RuntimeError", "message": "the fit's epoch 63 failed", "kind": "out of memory",
                     "reopen": True}}, _at(11, 12, 31), False,
        "Training failed on Sun 11 Oct, 12:31, during the fit: the graphics card ran out of memory. The simulations "
        "and the training up to epoch 62 are kept.", "The simulations and the training up to epoch 62 are kept."),
    "failed, its message ending in a full stop": (
        {"outcome": "failed", "stage": "Simulation", "fit": None, "tries": _ended_try(_at(11, 12, 31), "failed", 6_150),
         "failure": {"type": "RuntimeError", "message": "The simulation of batch 6151 failed.\nIts second line.",
                     "kind": "other", "reopen": False}}, _at(11, 12, 31), False,
        "Training failed on Sun 11 Oct, 12:31, during simulation: The simulation of batch 6151 failed. The "
        "simulations up to batch 6,150 are kept.", "The simulations up to batch 6,150 are kept."),
    "failed, the error with no message": (
        {"outcome": "failed", "stage": "Simulation", "fit": None, "tries": _ended_try(_at(11, 12, 31), "failed", 6_150),
         "failure": {"type": "RuntimeError", "message": "", "kind": "other", "reopen": False}}, _at(11, 12, 31),
        False, "Training failed on Sun 11 Oct, 12:31, during simulation: the error gave no message. The simulations "
               "up to batch 6,150 are kept.", "The simulations up to batch 6,150 are kept."),
    "not seen to end in its fit": (
        {"outcome": "not seen to end", "ended": None, "last_heard": _at(3, 3, 12),
         "tries": _ended_try(None, None, 10_000)}, _at(8, 19, 2), False,
        "PRISM closed while this training was running; last heard Sat 3 Oct, 03:12, the fit, epoch 62.",
        "What it had saved by then is kept."),
    "not seen to end in its rotation": (
        {"outcome": "not seen to end", "stage": "Rotation", "ended": None, "last_heard": _at(3, 3, 12), "fit": None,
         "simulation_set": None, "tries": _ended_try(None, None, 0)}, _at(8, 19, 2), False,
        "PRISM closed while this training was running; last heard Sat 3 Oct, 03:12, the rotation.",
        "What it had saved by then is kept."),
    "not seen to end as its posterior was saved": (
        {"outcome": "not seen to end", "stage": "Saving", "ended": None, "last_heard": _at(3, 3, 12),
         "tries": _ended_try(None, None, 10_000)}, _at(8, 19, 2), False,
        "PRISM closed while this training was running; last heard Sat 3 Oct, 03:12, saving its posterior.",
        "What it had saved by then is kept."),
    "a measurement not seen to end": (
        {"word": "Measurement", "name": "cell_a_3oct", "place": ["temperature", "one_cell"],
         "outcome": "not seen to end", "stage": "Driven", "ended": None, "last_heard": _at(3, 3, 12), "fit": None,
         "simulation_set": None}, _at(8, 19, 2), False,
        "PRISM closed while this measurement was running; last heard Sat 3 Oct, 03:12, driven.", ""),
    "not seen to end, at a moment not known": (
        {"outcome": "not seen to end", "stage": "Simulation", "ended": None, "last_heard": None, "fit": None,
         "simulation_set": {"folder": _FOLDER, "batches": 10_000, "at_start": 0, "at_end": 6_150},
         "tries": _ended_try(None, None, 6_150)}, _at(8, 19, 2), False,
        "PRISM closed while this training was running; last heard at a moment not known, simulation, batch 6,150 of "
        "10,000.", "What it had saved by then is kept."),
    "a prior build stopped": (
        {"word": "Prior build", "name": "", "place": ["inference", "prior"], "stage": None, "fit": None,
         "simulation_set": None}, _at(11, 12, 31), False,
        "Prior build was stopped on Sun 11 Oct, 12:31. Nothing of the prior is kept; it is built again from the start "
        "next time.", "Nothing of the prior is kept; it is built again from the start next time."),
}


@pytest.mark.parametrize("case", list(_ENDS))
def test_each_end_says_how_and_when_and_never_finished_after_a_stop_or_a_failure(case):
    """How a run ended is said from its history alone, in the words its page, the foot and Home say: when it
    finished and after how long, the record it saved and that it was saved without its name, how its fit ended, a
    stop that came too late; when it was stopped and where it was, or that Windows shut down, and what the stop kept,
    a training's by its stage and any other run's as its stop's question said it; when it failed, where and why, and
    what was kept; and a run PRISM did not see end, by when it was last heard and where it was. A date within seven
    days carries its weekday. A history written before the stop's reason was kept is read as one with none. Nothing
    says "finished" after a stop or a failure, and no line of the window says a measurement finished whatever its
    end."""
    from core.gui.run import ends
    from core.gui.worker import CANCEL_TOO_LATE_TEXT
    changed, now, too_late, sentence, kept = _ENDS[case]
    record = _ended_record(**changed)
    if record["stop_reason"] == "left out":
        del record["stop_reason"]
    assert ends.words(record, now, too_late=too_late) == (sentence, kept)
    assert CANCEL_TOO_LATE_TEXT is ends.TOO_LATE_TEXT, "the run's text and its page say a late stop in two words"
    if record["outcome"] != "finished":
        assert not re.search(r"\bfinished\b", sentence), sentence
    said = [path.relative_to(REPO).as_posix() for path in (REPO / "core").rglob("*.py")
            if "FDT run finished" in path.read_text(encoding="utf-8")]
    assert said == [], f"a line of the window says a measurement finished, whatever its end: {said}"


def test_the_end_is_said_from_what_the_controller_heard_of_the_run(tmp_path, monkeypatch):
    """The end's words are said from the history the controller writes of what it heard. A training whose call was
    handed the name to save its posterior under returns the posterior it saved, after a fit that ended by its
    patience earlier than its estimate, a stop asked of it too late to stop anything: it is said finished, after how
    long, with its posterior, how its fit ended and the late stop; and its history holds the record it wrote with
    the name asked, how its fit ended, the epochs it was expected to run and its stages. A check whose call was
    handed a name returns its calibration under that name and is said with it; one handed none, as the window
    starts a check, is said saved, and never saved without its name: a run's own word for itself is no name. A
    measurement's name is the name of the record its page made at the click, which its call is handed."""
    import logging
    import threading
    from core.gui.run import controller as controller_module
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held = _controller_on(tmp_path, clock)
    monkeypatch.setattr(controller_module, "_expected", lambda store, facts: _EXPECTED)
    asked, log = threading.Event(), logging.getLogger("core.SBI.train")

    def training(*, name, **_kwargs):
        for line in (_LINES["budget"], _LINES["rotation_begins"], _LINES["rotation_done"],
                     _LINES["simulation_writing"], _LINES["simulation_complete"], _epoch(1), _epoch(2), _epoch(3, 1)):
            log.info(line)
        asked.wait(10)
        try:
            raise RuntimeError("a last pass the fit recovered from")
        except RuntimeError:
            log.info(_epoch(4, 2))          # said inside a handler, the stop is carried: the fit ends by its patience
        return SimpleNamespace(kind="posterior", id="q1", name=name)

    start_run(build_run_host(), training, spec=_training(patience=2), name="retrain_3")
    turn_until(app, lambda: len(held.model.epochs()) == 3)
    held.request_stop()
    clock.advance(4 * 3600 + 12 * 60)
    asked.set()
    turn_until(app, lambda: not held.is_live())
    record = history.read(tmp_path / "runs" / f"{held.status.run}.json")
    assert held.status.sentence == (
        "Training finished on Thu 8 Oct, 23:14, after 4 hours 12 minutes. The posterior retrain_3 is saved. The fit "
        "ended at epoch 4, earlier than the estimate of about 130: validation had not improved for 2 epochs (best at "
        "epoch 2). A stop was asked for, but the run had already finished."), held.status.sentence
    assert (record["result"], record["fit"]["ended_by"], record["fit"]["expected"], record["stages"]) == (
        {"kind": "posterior", "id": "q1", "name": "retrain_3", "asked": "retrain_3"}, "patience", 130,
        [[stage.name, list(stage.begins), stage.counts] for stage in _TRAINING]), record

    check = RunSpec("Check", ("inference", "checks"), name="Calibration", stop_button="Stop the calibration…",
                    kinds=("calibration",))                 # as the check's page names it: its word, no record's name
    measurement = RunSpec("Measurement", ("temperature", "one_cell"), name="cell_a_3oct",
                          stop_button="Stop measurement…", kinds=("fdt",))
    for spec, given, kind, returned, saved in (
            (check, {"name": "cal_oct"}, "calibration", "cal_oct", "The calibration cal_oct is saved."),
            (check, {}, "calibration", "", "The calibration is saved."),
            (measurement, {"writer": SimpleNamespace(name="cell_a_3oct", id="f1")}, "fdt", "cell_a_3oct",
             "The record cell_a_3oct is saved.")):
        start_run(build_run_host(), lambda **_kwargs: SimpleNamespace(kind=kind, id="c1", name=returned), spec=spec,
                  **given)
        turn_until(app, lambda: not held.is_live())
        record = history.read(tmp_path / "runs" / f"{held.status.run}.json")
        assert (held.status.sentence, record["result"]) == (
            f"{spec.word} finished on Thu 8 Oct, 23:14, after less than a minute. {saved}",
            {"kind": kind, "id": "c1", "name": returned, "asked": returned}), held.status.sentence


def test_an_end_waiting_to_be_seen_is_set_aside_only_by_a_run_that_leaves_an_end_of_its_own(tmp_path, monkeypatch):
    """A run started while an end waits to be seen sets that end aside, written seen in its history, only once it has
    ended with an end of its own to say: a run that keeps a history file (a training, a narrowing round, a prior's
    build, a check, an inference). A load and a run that keeps no file and does more than load, which keep no file
    and end into idle, set nothing aside, nor does a start taken back before its worker was
    queued, nor a run the stage refused before anything was spent: after each, the end that waited is the status
    again, its history still unseen."""
    from core.gui.run import history
    from core.refusals import Refusal
    from tests._fixtures import asked as box_asked, build_run_host, qt_app
    from tests._runs import Clock, StandIn, a_worker_that_cannot_be_made, start_run, turn_until
    app = qt_app()
    held, host = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), build_run_host()
    first = StandIn()
    start_run(host, first, spec=_training())
    first.release()
    turn_until(app, lambda: not held.is_live())
    waiting = held.status
    path = tmp_path / "runs" / f"{waiting.run}.json"

    def kept_waiting(what):
        assert (held.status == waiting, history.read(path)["acknowledged"]) == (True, False), (
            f"{what} set aside the end that waited to be seen", held.status)

    for spec in (_load(), RunSpec("Export", ("inference", "infer"), stop_button="Stop the export…", keeps_files=False)):
        stand_in = StandIn(word=spec.word)
        start_run(host, stand_in, spec=spec)
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        kept_waiting(spec.word)
    with pytest.raises(TypeError), a_worker_that_cannot_be_made():
        start_run(host, StandIn(), spec=_training())
    kept_waiting("a start taken back")
    refused = StandIn()
    start_run(host, refused, spec=_training())
    refused.fail(Refusal("The posterior name 'retrain_3' is taken.", field="name"))
    turn_until(app, lambda: not held.is_live())
    assert box_asked().sentence == "The posterior name 'retrain_3' is taken."
    kept_waiting("a run refused before anything was spent")
    later = StandIn()
    start_run(host, later, spec=_training())
    later.release()
    turn_until(app, lambda: not held.is_live())
    assert (held.status.run != waiting.run, held.status.unacknowledged_end, history.read(path)["acknowledged"]) == (
        True, True, True), "a run that left an end of its own did not set aside the end that waited"


def test_at_the_end_the_run_lets_go_of_everything_and_is_published_last(tmp_path, windows_asked, monkeypatch):
    """At a run's end, in this order: its history says how it ended, every panel's controls are free again, the
    computer may sleep again and the reason against ending the session is withdrawn, as the guard of the requests
    made of Windows records them; only then is the run's status published, saying how and when the run ended, then
    its end; then the taskbar flashes on the newest window built. Every step is taken on the window's thread."""
    import threading
    from PySide6.QtCore import QObject
    from core.gui.panels.inference.step_page import StepPage
    from core.gui.run import history
    from tests import _built
    from tests._fixtures import build_window, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    window = build_window()
    host = window.part("inference").posterior_panel
    order = windows_asked                             # the guard's record, with the end's other steps put in it
    write, free = history.write, StepPage.set_controls_enabled

    def written(folder, record):
        order.append(("history", (record["outcome"],), threading.current_thread().name))
        return write(folder, record)

    def controls(panel, enabled):
        order.append(("controls", (enabled,), threading.current_thread().name))
        return free(panel, enabled)

    monkeypatch.setattr(history, "write", written)
    monkeypatch.setattr(StepPage, "set_controls_enabled", controls)

    class Heard(QObject):
        """Each status and each end the run's controller publishes, put in the record as it is heard."""

        def __init__(self):
            super().__init__()
            held.status_changed.connect(self.status)
            held.run_ended.connect(self.ended)
            _built.keep(self)

        def status(self, status):
            order.append(("status", (status.state,), threading.current_thread().name))

        def ended(self, status):
            order.append(("run_ended", (status.outcome,), threading.current_thread().name))

    heard = Heard()
    text, stand_in = RunText(held), StandIn()
    start_run(host, stand_in, spec=_training())
    stand_in.say(_LINES["budget"])
    turn_until(app, lambda: _LINES["budget"] in text.texts())
    del order[:]
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    steps = []
    for name, args, thread in order:
        assert thread == "MainThread", (name, thread)
        step = (name, args[0] is window if name == "flash" else args[-1])
        if not steps or steps[-1] != step:
            steps.append(step)
    assert steps == [("history", "finished"), ("controls", True), ("keep_awake", False), ("block_shutdown", None),
                     ("status", "ended"), ("run_ended", "finished"), ("flash", True)], steps
    assert held.status.sentence == "Training finished on Thu 8 Oct, 19:02, after less than a minute.", (
        held.status.sentence)


def test_the_keep_awake_switch_off_asks_nothing_of_windows(tmp_path, windows_asked):
    """With the switch off a run asks Windows nothing, from its start to its end, and the next run after it is turned on
    again asks as a run does. Turning it while no run is live asks nothing either."""
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held, host = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), build_run_host()

    def awake():
        return [args[0] for name, args, _thread in windows_asked if name == "keep_awake"]

    held.set_keep_awake(False)
    assert held.keep_awake_wish() is False
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    assert (awake(), held.awake_since(), held.awake_refused()) == ([], None, False)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert awake() == [], "a run with the switch off asked Windows"
    held.set_keep_awake(True)
    assert awake() == [], "turning the switch asked Windows with no run live"
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    assert awake() == [True] and held.awake_since() == held.model.started
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert awake() == [True, False] and held.awake_since() is None


def test_the_keep_awake_switch_changed_during_a_run_acts_once_each_way(tmp_path, windows_asked):
    """Changed during a run the switch acts on it at once, once each way, however often it is told the same; and it
    holds for the next run. The request stands through a run's end as a run's end lets it go, once."""
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held, host = _controller_on(tmp_path, clock), build_run_host()

    def awake():
        return [args[0] for name, args, _thread in windows_asked if name == "keep_awake"]

    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    assert awake() == [True]
    held.set_keep_awake(True)
    assert awake() == [True], "told what it holds, the switch asked again"
    held.set_keep_awake(False)
    held.set_keep_awake(False)
    assert (awake(), held.awake_since()) == ([True, False], None)
    clock.advance(60)
    held.set_keep_awake(True)
    assert (awake(), held.awake_since()) == ([True, False, True], clock.now)
    held.set_keep_awake(False)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert awake() == [True, False, True, False], "the run's end asked though nothing stood"
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training())
    assert awake() == [True, False, True, False], "the next run did not hold to the switch"
    held.set_keep_awake(True)
    assert awake() == [True, False, True, False, True]
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert awake() == [True, False, True, False, True, False]


def test_the_taskbar_flashes_for_an_end_and_for_needs_you(tmp_path, windows_asked):
    """The taskbar flashes on the newest window built, from the window's thread, once a run has come to need someone,
    after the status that says so is published, and not again while it still does, a stop asked meanwhile
    included; and once at an end that is to be seen, after its status. Never at the end of a run that ends straight into idle (one that keeps no file, or only
    loads a record), nor at a refusal made before anything was spent."""
    import threading
    from PySide6.QtCore import QObject
    from core.gui.run.model import SILENCE_NEEDS_YOU_S
    from core.refusals import Refusal
    from tests import _built
    from tests._fixtures import build_run_host, build_window, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held = _controller_on(tmp_path, clock)
    window, host = build_window(), build_run_host()

    class Heard(QObject):
        """Whether each status the run's controller publishes says the run needs someone, put in the guard's record
        as it is heard."""

        def __init__(self):
            super().__init__()
            held.status_changed.connect(self.status)
            _built.keep(self)

        def status(self, status):
            windows_asked.append(("status", (bool(status.needs_you),), threading.current_thread().name))

    def said():
        return [(name, args[0] is window if name == "flash" else args[0], thread)
                for name, args, thread in windows_asked if name in ("flash", "status")]

    def flashes():
        return [step for step in said() if step[0] == "flash"]

    heard = Heard()
    text, stand_in = RunText(held), StandIn()
    start_run(host, stand_in, spec=_training())
    for line in (_LINES["budget"], _LINES["rotation_begins"], _LINES["rotation_done"], _LINES["simulation_writing"]):
        stand_in.say(line)
    turn_until(app, lambda: _LINES["simulation_writing"] in text.texts())
    windows_asked.clear()
    clock.advance(SILENCE_NEEDS_YOU_S + 1)
    held.tick()
    held.tick()
    assert held.status.needs_you, "the run does not need someone after its silence"
    assert flashes() == [("flash", True, "MainThread")], said()
    assert said().index(("status", True, "MainThread")) < said().index(("flash", True, "MainThread")), said()
    windows_asked.clear()
    held.request_stop()                               # its status changes while it still needs someone
    assert (held.status.state, bool(held.status.needs_you), flashes()) == ("stopping", True, []), said()
    turn_until(app, lambda: not held.is_live())
    assert said()[-2:] == [("status", False, "MainThread"), ("flash", True, "MainThread")], said()
    assert len(flashes()) == 1, said()
    held.acknowledge(held.status.run)                 # seen: each run below starts with no end waiting
    for spec, refused in ((RunSpec("Export", ("inference", "infer"), keeps_files=False), False), (_load(), False),
                          (_training(), True)):
        windows_asked.clear()
        stand_in = StandIn(word=spec.word)
        start_run(host, stand_in, spec=spec)
        if refused:
            stand_in.fail(Refusal("The posterior name 'retrain_3' is taken.", field="name"))
        else:
            stand_in.release()
        turn_until(app, lambda: not held.is_live())
        assert (held.status.state, flashes()) == ("idle", []), (spec.word, refused, said())


# ── the run's page: in the place of a page's results, drawn from the run's model ──
def _page_says(view) -> dict:
    """What the run's page shows, read off its parts, each only while it is in sight: its sentence, its stages as
    markers and words, the four moments of its time axis and the two sides of the line under it, the line that names
    what follows, the rows of its health table as written in their cells, and its messages, each a marker and its
    words."""
    def shown(part):
        return part.isVisibleTo(view)

    table = view.health.view.model()
    return {"sentence": view.sentence.text(), "stages": view.stage_line.words() if shown(view.stage_line) else (),
            "axis": view.axis._times if shown(view.axis) else None,
            "caption": ((view.axis_caption.started.text(), view.axis_caption.words.text())
                        if shown(view.axis_caption) else None),
            "follows": view.follows.text() if shown(view.follows) else "",
            "health": [tuple(table.index(row, column).data().strip() for column in range(3))
                       for row in range(table.rowCount())] if shown(view.health) else [],
            "messages": ([(row.kind, row.sentence.plain_text()) for row in view.message_rows()]
                         if shown(view.messages) else [])}


def _model_says(model, now, right) -> dict:
    """The same, as the run's model reads it at ``now``: the time axis's right-hand words are ``right``."""
    from core.gui.run.model import LEADS
    from core.gui.widgets.message_row import opening
    axis = model.axis()
    return {"sentence": model.sentence(), "stages": tuple((word.name, word.marker, word.word)
                                                          for word in model.stage_line()),
            "axis": None if axis is None else (axis.start, axis.now, axis.end_from, axis.end_by),
            "caption": None if axis is None else (f"Started {texts.date_text(axis.start, axis.now)}", right),
            "follows": "" if axis is None else axis.follows,
            "health": [(row.measure, row.now, row.state) for row in model.health()],
            "messages": [(message.kind, f"{opening(LEADS[message.kind], message.when, now)} {message.sentence}")
                         for message in model.messages()]}


def test_a_run_takes_the_place_of_the_pages_results_and_gives_it_back(tmp_path, monkeypatch):
    """While a page's run shows, the run's page stands in the right-hand column in the place of the page's figures,
    which it holds under its messages; the form stays at the left, in sight and locked. A run that finishes gives
    the column back, the figures in their place and "How the run went" above them, which opens the run's page again,
    ended. A run that is stopped or fails keeps its page, ended, until "Back to the form", which puts the figures
    back in their place; a failure is said on that page, never in a box. A run that only loads a record never takes
    the column nor the page that shows there: after a finish "How the run went" stays above the figures and opens
    the finished run's page, and a stopped run's page stays, its sentence and its full text with it, while a load
    runs and after. A refusal made before anything was spent gives the column back with no link. A run that is over
    is drawn again from its two files alone, past."""
    from core.refusals import Refusal
    from core.gui.run import history
    from tests._fixtures import all_asked, build_run_host, choose, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host = build_run_host()
    view, text = host.run_view, RunText(held)
    host.figure_stack.add_figure("a figure", b"")
    shown_off_screen(host, 1000, 800)

    def in_their_place():
        """Whether the figures stand in their place on the page, under "How the run went"."""
        return host.figures_layout.indexOf(host.figure_stack) == 1

    def column():
        """Which page the column shows, whether the run's page holds the figures under its messages (in sight, the
        figures its run made alone), the link above the figures, and the form's state: in sight, and free."""
        return (host.results.currentWidget().objectName(), view.isAncestorOf(host.figure_stack),
                view.how_link.isVisibleTo(host), host.controls.isVisibleTo(host), host.controls.isEnabled())

    def page():
        return (view.mode, view.stop_button.isVisibleTo(view), view.back_button.isVisibleTo(view), view.sentence.text())

    def ended(stand_in, how):
        how(stand_in)
        turn_until(app, lambda: not held.is_live())

    assert column() == ("figures", False, False, True, True)
    finished = StandIn()
    start_run(host, finished, spec=_training(stop_button="Stop training…"))
    assert column() == ("run", True, False, True, False), "the run's page did not take the column at the start"
    assert page() == ("live", True, False, "Training retrain_3 is starting.")
    assert view.stop_button.text() == "Stop training…" and not host.figures.isAncestorOf(host.figure_stack)
    ended(finished, StandIn.release)
    assert column() == ("figures", False, True, True, True), "a finished run kept the column"
    assert in_their_place(), "the figures did not go back to their place"
    loads = StandIn(word="Prior load")
    start_run(host, loads, spec=_load())
    assert column() == ("figures", False, True, True, False), "a load took the column, or hid 'How the run went'"
    ended(loads, StandIn.release)
    assert column() == ("figures", False, True, True, True), "a load's end hid 'How the run went'"
    view.how_link.click()
    assert column() == ("run", True, False, True, True)
    assert page() == ("ended", False, True, "Training finished on Thu 8 Oct, 19:02, after less than a minute.")
    view.back_button.click()
    assert column() == ("figures", False, True, True, True)

    choose(monkeypatch, words="Stop training")                # the stop's question, answered
    for how, said, load in ((lambda stand_in: view.stop_button.click(),
                             "Training was stopped on Thu 8 Oct, 19:02, as it started. Nothing was simulated.", True),
                            (lambda stand_in: stand_in.fail(RuntimeError("the run broke")),
                             "Training retrain_3 failed.", False)):
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training())
        stand_in.say(_LINES["budget"])
        turn_until(app, lambda: held.status.state == "running")
        ended(stand_in, how)
        assert column() == ("run", True, False, True, True), f"the page went before 'Back to the form': {said}"
        assert page() == ("ended", False, True, said)
        if load:                                        # a load started from the same page, the run's page in sight
            kept, loads = view.full_text.lines(), StandIn(word="Prior load")
            start_run(host, loads, spec=_load())
            during = (column(), page(), view.full_text.lines() == kept)
            ended(loads, StandIn.release)
            assert during == (("run", True, False, True, False), ("ended", False, True, said), True), (
                "a load took the stopped run's page")
            assert (column(), page(), view.full_text.lines() == kept) == (
                ("run", True, False, True, True), ("ended", False, True, said), True), (
                "a load's end lost the stopped run's page")
        host.show_run()                                 # as the foot opens it again
        view.back_button.click()
        assert column() == ("figures", False, True, True, True), said
        assert in_their_place(), f"the figures did not go back to their place: {said}"
    assert [box.title for box in all_asked()] == ["Stop training?"], "the failure was told in a box"
    assert (view.failure.isVisibleTo(view), view.failure_message.text()) == (True, "the run broke"), (
        "the failure is not said on its page")
    assert view.failure_row.sentence.plain_text() == ("On Thu 8 Oct, 19:02, before its simulation: the run broke. No "
                                                      "simulation was saved."), "the failure is said twice on its page"
    last = held.status.run
    record = history.read(tmp_path / "runs" / f"{last}.json")
    live_text = view.full_text.lines()
    view.show_past(record, tmp_path / "runs" / f"{last}.txt", clock=held.now)
    assert page() == ("past", False, True, "Training failed on Thu 8 Oct, 19:02, before its simulation: the run broke. "
                                           "No simulation was saved.")
    assert view.full_text.lines() == live_text, "the past page's full text is not its file's"

    refused = StandIn()
    start_run(host, refused, spec=_training())
    assert column()[0] == "run"
    ended(refused, lambda stand_in: stand_in.fail(Refusal("The posterior name 'retrain_3' is taken.", field="name")))
    assert column() == ("figures", False, False, True, True), "a refusal before anything was spent kept the column"
    assert [status.outcome for status in text.ended] == ["finished", "finished", "stopped", "finished", "failed", None]


def test_a_runs_page_shows_only_the_figures_that_run_made(tmp_path):
    """A page keeps every figure its runs made, as tabs, until they are closed. A run's page shows under its messages
    only the figures that run made, from its start to its end, and nothing where they stand while it has made none:
    no empty frame. The page's other figures are kept, out of sight, and "Back to the form" shows them all again, in
    the order they came, the run's newest in front; "How the run went" shows the run's own alone again, its newest in
    front though an older figure was in front. A figure window popped out from an older figure is left as it is:
    open, in sight, its title and its size the same."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host = build_run_host()
    view, stack = host.run_view, host.figure_stack
    shown_off_screen(host, 1300, 1000)
    image, data = QImage(40, 30, QImage.Format_RGB32), QByteArray()
    image.fill(0xFFFFFF)
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    picture = bytes(data)

    def tabs():
        """The titles of the figures in sight, in the order they stand, and the one in front."""
        return ([stack.tabText(index) for index in range(stack.count()) if stack.isTabVisible(index)],
                stack.tabText(stack.currentIndex()))

    def drawn():
        """The run's page drawn again from its run, as the run's controller draws it at each look."""
        held.tick()
        app.processEvents()

    earlier = StandIn()
    start_run(host, earlier, spec=_training())
    stack.add_figure("retrain_3's loss", picture)
    earlier.release()
    turn_until(app, lambda: not held.is_live())
    stack._pop_out(stack.widget(0))
    (popped,) = stack._windows
    before = (popped.isVisible(), popped.windowTitle(), popped.size())

    later = StandIn()
    start_run(host, later, spec=_training(name="retrain_6"))
    drawn()
    assert (view.isAncestorOf(stack), view.figures.isVisibleTo(view), tabs()[0]) == (True, False, []), (
        "a run's page shows a figure an earlier run made, or a frame for none", tabs())
    stack.add_figure("retrain_6's loss", picture)
    stack.add_figure("retrain_6's simulations", picture)
    drawn()
    assert (view.figures.isVisibleTo(view), tabs()) == (
        True, (["retrain_6's loss", "retrain_6's simulations"], "retrain_6's simulations")), tabs()
    later.fail(RuntimeError("the run broke"))
    turn_until(app, lambda: not held.is_live())
    stack.add_figure("opened after its end", picture)
    assert (view.mode, view.figures.isVisibleTo(view), tabs()) == (
        "ended", True, (["retrain_6's loss", "retrain_6's simulations"], "retrain_6's simulations")), (
        "the ended run's page shows a figure that came after its end", tabs())
    assert ((popped.isVisible(), popped.windowTitle(), popped.size()), popped in stack._windows) == (before, True), (
        "the window popped out from an older figure was touched")
    view.back_button.click()
    assert tabs() == (["retrain_3's loss", "retrain_6's loss", "retrain_6's simulations", "opened after its end"],
                      "retrain_6's simulations"), ("'Back to the form' does not show every figure again in its order",
                                                   tabs())
    stack.setCurrentIndex(0)                    # a person looks at the earlier run's figure, then at how the run went
    view.how_link.click()
    assert (view.figures.isVisibleTo(view), tabs()) == (
        True, (["retrain_6's loss", "retrain_6's simulations"], "retrain_6's simulations")), (
        "'How the run went' shows figures that are not the run's, or not its newest in front", tabs())
    view.back_button.click()
    assert tabs()[0] == ["retrain_3's loss", "retrain_6's loss", "retrain_6's simulations", "opened after its end"]
    assert (popped.isVisible(), popped.windowTitle(), popped.size()) == before
    popped.close()


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_every_figure_back_from_a_runs_page_can_be_reached_by_the_tab_bars_arrows(dark, tmp_path):
    """A page holds a figure of an earlier run when a run starts that makes two, in a column as wide as those two
    tabs and half the earlier one: the run's page shows its two alone, side by side. "Back to the form" brings the
    earlier figure back, and then, in either theme, every tab is laid out at its own width, the run's newest is in
    front and wholly in sight, and the tab bar's two scroll arrows are in sight, each drawn in at least ten pixels
    that stand apart from the bar's ground by four tenths of the scale of lightness or more. Pressing the left arrow
    until it greys brings the earlier figure's tab wholly into sight."""
    from collections import Counter
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QToolButton
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _settle, _the_look
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    image, data = QImage(40, 30, QImage.Format_RGB32), QByteArray()
    image.fill(0xFFFFFF)
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    picture = bytes(data)
    with _the_look(dark):
        held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
        host = build_run_host()
        view, stack = host.run_view, host.figure_stack
        shown_off_screen(host, 1300, 820)
        wide = stack.width()                        # the stack's width in the form, at the host's width
        earlier = StandIn()
        start_run(host, earlier, spec=_training())
        stack.add_figure("Training and validation loss", picture)
        earlier.release()
        turn_until(app, lambda: not held.is_live())
        later = StandIn()
        start_run(host, later, spec=_training(name="retrain_13"))
        stack.add_figure("Training and validation loss, retrain_13", picture)
        stack.add_figure("Pathological trajectories, retrain_13", picture)
        bar = stack.tabBar()
        sizes = [bar.tabSizeHint(index).width() for index in range(bar.count())]
        host.resize(1300 + sizes[1] + sizes[2] + sizes[0] // 2 - wide, 820)
        _settle()
        later.fail(RuntimeError("the run broke"))
        turn_until(app, lambda: not held.is_live())
        view.back_button.click()
        _settle()
        left, right = (bar.findChild(QToolButton, name) for name in ("ScrollLeftButton", "ScrollRightButton"))
        painted = bar.grab().toImage()

        def drawn(arrow):
            """Whether ``arrow`` is in sight and drawn: ten pixels or more over it stand apart from the ground, the
            colour painted most over it, by four tenths of the scale of lightness."""
            if not arrow.isVisible():
                return False
            pixels = [painted.pixelColor(x, y) for y in range(arrow.y(), arrow.y() + arrow.height())
                      for x in range(arrow.x(), arrow.x() + arrow.width())]
            ground = QColor(Counter(pixel.name() for pixel in pixels).most_common(1)[0][0]).lightnessF()
            return sum(abs(pixel.lightnessF() - ground) >= 0.4 for pixel in pixels) >= 10

        def whole(index):
            """Whether the tab at ``index`` is laid out at its own width and stands wholly before the arrows."""
            rect = bar.tabRect(index)
            return rect.width() == sizes[index] and rect.left() >= 0 and rect.right() < left.x()

        arrows = (drawn(left), drawn(right))
        laid = [bar.tabRect(index).width() for index in range(bar.count())]
        front = (stack.currentIndex(), whole(stack.currentIndex()))
        for _ in range(bar.count()):
            if left.isEnabled():
                left.click()
                _settle()
        reached = (left.isEnabled(), whole(0))
    seen = (arrows, laid, front, reached)
    assert seen == ((True, True), sizes, (2, True), (False, True)), (
        "a figure given back by the run's page cannot be reached: its tab is not laid out, the arrows are not shown "
        "or not drawn, the front tab is out of sight, or the left arrow does not reach the first tab", seen)


def test_a_figure_closed_on_its_runs_page_takes_its_frame_and_the_way_back_still_shows_the_figures(tmp_path,
                                                                                                  monkeypatch):
    """A run's page lays its figures out again at each figure that comes or goes: the run's one figure is in sight as
    it comes, and, closed by its own close button on the page of the finished run ("How the run went"), takes the
    figures' frame from the page with it: no empty frame stays under the messages. "Back to the form" then gives the
    column back to the figures, "How the run went" above them, with no error, though the tab that was in front as the
    run's page took the figures is gone."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QTabBar
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host, hooked = build_run_host(), []
    view, stack = host.run_view, host.figure_stack
    shown_off_screen(host, 1300, 1000)
    monkeypatch.setattr("sys.excepthook", lambda kind, error, trace: hooked.append(f"{kind.__name__}: {error}"))
    run = StandIn()
    start_run(host, run, spec=_training())
    stack.add_figure("retrain_3's loss", b"")
    arrived = view.figures.isVisibleTo(view)                  # as it comes, before the page is drawn again
    run.release()
    turn_until(app, lambda: not held.is_live())
    view.how_link.click()
    assert (host.results.currentWidget() is view, view.figures.isVisibleTo(view)) == (True, True)
    page, bar = stack.widget(0), stack.tabBar()
    (bar.tabButton(0, QTabBar.RightSide) or bar.tabButton(0, QTabBar.LeftSide)).click()
    QCoreApplication.sendPostedEvents(page, QEvent.DeferredDelete)
    assert (shiboken6.isValid(page), stack.count()) == (False, 0), "the closed tab was not deleted: nothing is tested"
    framed = view.figures.isVisibleTo(view)
    view.back_button.click()
    seen = (arrived, framed, hooked, host.results.currentWidget() is host.figures, view.how_link.isVisibleTo(host))
    assert seen == (True, False, [], True, True), (
        "a figure that came was not shown at once, a closed one left its frame, or the way back raised or kept the "
        "run's page", seen)


def test_the_run_page_hears_its_figures_tabs_only_while_it_holds_them(monkeypatch):
    """The run's page lays itself out again at each tab added or removed among the figures it holds, and once it has
    handed them back to their page it hears their tabs no more: a tab's change then lays out no run page that does not
    hold them, which nobody would see."""
    from core.gui.run.view import RunView
    from tests._fixtures import build_run_host, qt_app
    qt_app()
    arranged, real = [], RunView._arrange
    monkeypatch.setattr(RunView, "_arrange", lambda page: (arranged.append(page), real(page))[1])
    host = build_run_host()
    view, stack = host.run_view, host.figure_stack
    host.show_run()                                         # the run's page holds the figures
    del arranged[:]
    stack.tabs_changed.emit()
    held = view in arranged
    host.show_figures()                                     # and hands them back
    del arranged[:]
    stack.tabs_changed.emit()
    assert (held, view in arranged) == (True, False), (
        "the run's page did not hear the tabs of the figures it holds, or heard them once it held them no more")


def test_the_way_back_from_a_run_with_no_figure_puts_the_figure_in_front_before_it_in_front_again(tmp_path):
    """Three figures of earlier runs stand on a page, the second of them in front, when a run starts that makes none:
    hiding them for the run's page moves the front on to the third, the next in sight. However that run ends,
    failed and then "Back to the form", or finished, which gives the figures back at once, all three are in sight
    again in the order they came and the second is in front, as it was before the run: not the first tab, nor the
    one the start left in front."""
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host = build_run_host()
    view, stack = host.run_view, host.figure_stack
    shown_off_screen(host, 1300, 1000)
    for name in ("the first", "the second", "the third"):
        stack.add_figure(name, b"")
    seen = []
    for failed in (True, False):
        stack.setCurrentIndex(1)                    # a person looks at the second
        run = StandIn()
        start_run(host, run, spec=_training())
        moved = stack.tabText(stack.currentIndex())
        if failed:
            run.fail(RuntimeError("the run broke"))
            turn_until(app, lambda: not held.is_live())
            view.back_button.click()
        else:
            run.release()
            turn_until(app, lambda: not held.is_live())
        seen.append((moved, [stack.tabText(index) for index in range(stack.count()) if stack.isTabVisible(index)],
                     stack.tabText(stack.currentIndex()), host.results.currentWidget() is host.figures))
    assert seen == [("the third", ["the first", "the second", "the third"], "the second", True)] * 2, (
        "the way back from a run that made no figure did not put the figure in front before it in front again", seen)


def test_the_run_page_shows_what_the_model_says(tmp_path, monkeypatch):
    """A training's lines and rows, fed through the stand-in run with the window's clock moved by hand, are drawn
    on its page as its model reads them, at each moment: the sentence, the stages with their markers and words, the
    time axis's four moments and the line under it, the line that names what follows, the health table's rows and
    the messages, newest first, each opening with its marker's word and its date; each part read only while it is in
    sight. The health table's cells are drawn as the look draws a value and a state: a figure's number apart from
    what follows it, words alone plain, a state's marker beside its word."""
    from PySide6.QtCore import Qt
    from core.gui.widgets.rule_table import StateCell, TextCell, ValueCell
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    app = qt_app()
    monkeypatch.setenv("PRISM_VRAM_CEILING_GIB", "6")
    clock = Clock(_at(8, 19, 2, 11))
    held, host, stand_in = _controller_on(tmp_path, clock), build_run_host(), StandIn()
    view, text = host.run_view, RunText(held)
    start_run(host, stand_in, spec=_training())

    def said(line, level="info"):
        stand_in.say(line, level)
        turn_until(app, lambda: line in text.texts())

    def framed(done):
        stand_in.row(SIMULATION_ROW, done, 10_000)
        turn_until(app, lambda: held.model.batches_done() == done)

    said(_LINES["budget"])
    said(_LINES["rotation_begins"])
    clock.advance(90)
    said(_LINES["rotation_done"])
    clock.advance(9)
    said(_LINES["simulation_writing"])
    said(_LINES["mem"])
    framed(0)
    assert _page_says(view) == _model_says(held.model, clock(), "No end time yet: the first batches are being timed.")
    clock.advance(194)
    framed(20)
    said(_LINES["patho_batch"], "warning")
    clock.advance(60)
    said("a warning the window has no words of its own for", "warning")
    axis = held.model.axis()
    assert axis.end_from == axis.end_by is not None, axis
    assert _page_says(view) == _model_says(held.model, clock(),
                                           f"Expected to end by {texts.date_text(axis.end_by, axis.now)}")
    clock.advance(600)
    said(_LINES["simulation_complete"])
    for epoch in (1, 2):
        clock.advance(3780)
        said(_epoch(epoch))
    page = _page_says(view)
    assert page == _model_says(held.model, clock(), held.model.axis().unknown)
    assert [stage[1] for stage in page["stages"]] == ["done", "done", "now", "later"], page["stages"]
    assert len(page["health"]) == 3 and len(page["messages"]) == 2, page
    table = view.health.view.model()
    cells = [[table.index(row, column).data(Qt.UserRole) for column in range(3)] for row in range(table.rowCount())]
    assert cells == [                       # a number set apart from what follows it; a state's marker beside its word
        [TextCell("Failed simulations", wrap=True), ValueCell("0.15", "%"), StateCell("fine", "Fine")],
        [TextCell("Unusable driven recordings", wrap=True), ValueCell("", "Counted when simulation ends"),
         TextCell("")],
        [TextCell("Graphics-card memory", wrap=True), ValueCell("10.4", "of 15.9 GiB, limit 6 GiB, during simulation"),
         StateCell("fine", "Fine")]], cells
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


def test_the_full_text_is_hidden_until_asked_and_follows_the_end_only_while_at_the_end(tmp_path):
    """The run's full text is hidden until "Show the full text", and "Hide the full text" hides it again. It holds
    one run's lines, the run's controller handing it each line as it says it, and the newest 5,000 of them,
    headed "Earlier lines are in the file." once older lines have gone. While it stands at its end it follows the
    end, also through lines that came while it was hidden; scrolled up, a line that arrives moves nothing, and
    lines that go from the top leave the line in sight where it was, the first time, when the head comes above
    them, as later."""
    from core.gui.widgets.log_pane import LINES_KEPT
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host = build_run_host()
    shown_off_screen(host, 1000, 800)
    view, full = host.run_view, host.run_view.full_text
    bar = full.verticalScrollBar()
    first = StandIn()
    start_run(host, first, spec=_training())
    first.say("a line of the first run")
    turn_until(app, lambda: "a line of the first run" in full.lines())
    first.release()
    turn_until(app, lambda: not held.is_live())

    second = StandIn()
    start_run(host, second, spec=_training(name="retrain_4"))
    count = 0

    def lines(n):
        nonlocal count
        held.lines.emit([(f"line {count + i}", "info") for i in range(n)])
        count += n
        app.processEvents()

    lines(60)                                           # while the full text is hidden
    assert (view.text_block.isVisibleTo(view), view.text_button.text()) == (False, "Show the full text")
    view.text_button.click()
    app.processEvents()
    assert (view.text_block.isVisibleTo(view), view.text_button.text()) == (True, "Hide the full text")
    assert "a line of the first run" not in full.lines() and full.lines()[0].startswith("Training retrain_4, run ")
    assert bar.maximum() > 0 and bar.value() == bar.maximum(), "the full text was not shown at its end"
    lines(10)
    assert bar.value() == bar.maximum(), "the full text did not follow the end"
    bar.setValue(5)
    top = full.firstVisibleBlock().text()
    lines(10)
    assert (bar.value(), full.firstVisibleBlock().text()) == (5, top), "a line that arrived moved the text"
    bar.setValue(bar.maximum())
    for _ in range(49):
        lines(100)
        assert bar.value() == bar.maximum(), count
    assert not full.is_cut()
    bar.setValue(bar.maximum() // 2)                    # scrolled up when the first lines go and the head comes
    top = full.firstVisibleBlock().text()
    lines(100)
    assert (full.is_cut(), full.firstVisibleBlock().text()) == (True, top), "the head's arrival moved the text"
    bar.setValue(bar.maximum())
    for _ in range(10):
        lines(100)
        assert bar.value() == bar.maximum(), count
    shown = full.toPlainText().split("\n")
    assert (shown[0], len(full.lines()), full.lines()[0], full.lines()[-1]) == (
        "Earlier lines are in the file.", LINES_KEPT, "line 1080", "line 6079"), (shown[:2], len(shown))
    bar.setValue(bar.maximum() // 2)
    top = full.firstVisibleBlock().text()
    lines(300)
    assert full.firstVisibleBlock().text() == top and bar.value() < bar.maximum(), "lines that went moved the text"
    assert len(full.lines()) == LINES_KEPT and full.lines()[-1] == "line 6379"
    bar.setValue(bar.maximum())                         # at its end again: it follows
    view.text_button.click()
    assert (view.text_block.isVisibleTo(view), view.text_button.text()) == (False, "Show the full text")
    lines(40)                                           # while it is hidden again
    view.text_button.click()
    app.processEvents()
    assert bar.value() == bar.maximum() and full.lines()[-1] == "line 6419", "the full text came back short of its end"
    second.release()
    turn_until(app, lambda: not held.is_live())


def test_the_full_text_finds_and_opens_its_file_and_its_folder(tmp_path):
    """"Find…" opens a field that selects, at each Enter, the next place in the full text that holds its words,
    from the top again after the end, and leaves the selection where it was when no line holds them. "Open the
    file" and "Open its folder" hand the run's text file and the folder of runs to the computer, which opens
    them (the session's guard keeps them in place of opening them); no path is written anywhere on the page. A run
    that keeps no file has neither to open."""
    from PySide6.QtCore import QUrl
    from PySide6.QtWidgets import QAbstractButton, QLabel, QLineEdit
    from tests._dialogs import opened
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, running, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host, stand_in = build_run_host(), StandIn()
    view, full = host.run_view, host.run_view.full_text
    start_run(host, stand_in, spec=_training())
    for line in ("alpha one", "beta one", "alpha two"):
        stand_in.say(line)
    turn_until(app, lambda: "alpha two" in full.lines())
    view.text_button.click()
    assert not view.find_field.isVisibleTo(view)
    view.find_button.click()
    assert view.find_field.isVisibleTo(view)
    found = []

    def find(words):
        view.find_field.setText(words)
        view.find_field.returnPressed.emit()
        cursor = full.textCursor()
        found.append((cursor.selectedText(), cursor.block().text()))

    for words in ("alpha", "alpha", "alpha", "gamma"):
        find(words)
    assert found == [("alpha", "alpha one"), ("alpha", "alpha two"), ("alpha", "alpha one"), ("alpha", "alpha one")]
    view.file_button.click()
    view.folder_button.click()
    folder, run = tmp_path / "runs", "20261008T190211-training"
    files = [QUrl.fromLocalFile(str(path)).toLocalFile() for path in (folder / f"{run}.txt", folder)]
    assert opened() == files
    words = ([widget.text() for widget in view.findChildren(QLabel) + view.findChildren(QAbstractButton)
              + view.findChildren(QLineEdit)] + [full.toPlainText(), view.title.text()])
    assert not [said for said in words if str(tmp_path) in said or tmp_path.as_posix() in said], words
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    with running(host, spec=RunSpec("Run", None, keeps_files=False)):
        assert not view.file_button.isEnabled() and not view.folder_button.isEnabled()


def test_when_a_run_starts_from_the_keyboard_the_keyboard_goes_to_its_stop_button(tmp_path, monkeypatch):
    """A run started from a page's form with a key leaves the keyboard on the run page's stop button, where the
    form's lock would leave it on nothing; it is given for no key of its own, so its ring shows while the keyboard
    has the turn. A run started while the keyboard is elsewhere leaves it where it was. A load started with a key,
    whose page never takes the column, gives the keyboard to no stop button out of sight."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import given, in_front, shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host = build_run_host()
    start = QPushButton("Start the run")
    host.controls_layout.addWidget(start)
    first = StandIn()
    start.clicked.connect(lambda: start_run(host, first, spec=_training()))
    shown_off_screen(host, 1000, 700)
    focus = given(monkeypatch)
    with in_front(host):
        start.setFocus(Qt.TabFocusReason)
        QTest.keyClick(start, Qt.Key_Space)
        assert held.is_live() and not start.isEnabled()
        stop = host.run_view.stop_button
        assert (QApplication.focusWidget(), focus[-1]) == (stop, (stop, Qt.OtherFocusReason)), (
            "the keyboard did not go to the run's stop button")
        first.release()
        turn_until(app, lambda: not held.is_live())
        elsewhere = build_run_host()
        field = QLineEdit()
        elsewhere.figures_layout.addWidget(field)          # beside its figures: no run locks it
        shown_off_screen(elsewhere)
        with in_front(elsewhere):
            field.setFocus(Qt.TabFocusReason)
            given_before, second = len(focus), StandIn()
            start_run(host, second, spec=_training())
            assert QApplication.focusWidget() is field and focus[given_before:] == [], focus[given_before:]
            second.release()
            turn_until(app, lambda: not held.is_live())
    loads, load, third = build_run_host(), QPushButton("Load the record"), StandIn(word="Prior load")
    loads.controls_layout.addWidget(load)
    load.clicked.connect(lambda: start_run(loads, third, spec=_load()))
    shown_off_screen(loads, 1000, 700)
    with in_front(loads):
        load.setFocus(Qt.TabFocusReason)
        given_before = len(focus)
        QTest.keyClick(load, Qt.Key_Space)
        assert held.is_live() and loads.results.currentWidget() is loads.figures
        assert focus[given_before:] == [], "a load's start gave the keyboard to a stop button out of sight"
        third.release()
        turn_until(app, lambda: not held.is_live())


def test_at_a_runs_end_the_keyboard_its_page_held_goes_to_a_named_place(tmp_path, monkeypatch):
    """At a run's end a keyboard its page held goes to a named place, given for no key of its own so that its ring
    shows while the keyboard has the turn: "How the run went" after a finish, which gives the column back to the
    figures, and "Back to the form" after a failure, whose page stays. A keyboard the page did not hold stays where
    it was."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import given, in_front, shown_off_screen
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
    host, start, runs = build_run_host(), QPushButton("Start the run"), [StandIn(), StandIn()]
    host.controls_layout.addWidget(start)
    start.clicked.connect(lambda: start_run(host, runs[0], spec=_training()))
    shown_off_screen(host, 1000, 700)
    view = host.run_view
    focus = given(monkeypatch)
    with in_front(host):
        for end, place in ((StandIn.release, view.how_link),
                           (lambda run: run.fail(RuntimeError("the run broke")), view.back_button)):
            start.setFocus(Qt.TabFocusReason)
            QTest.keyClick(start, Qt.Key_Space)
            assert QApplication.focusWidget() is view.stop_button
            end(runs.pop(0))
            turn_until(app, lambda: not held.is_live())
            assert (QApplication.focusWidget(), focus[-1]) == (place, (place, Qt.OtherFocusReason)), (
                f"at the run's end the keyboard did not go to '{place.text()}'")
        view.back_button.click()
        elsewhere, field = build_run_host(), QLineEdit()
        elsewhere.figures_layout.addWidget(field)          # beside its figures: no run locks it
        shown_off_screen(elsewhere)
        with in_front(elsewhere):
            field.setFocus(Qt.TabFocusReason)
            given_before, third = len(focus), StandIn()
            start_run(host, third, spec=_training())
            third.release()
            turn_until(app, lambda: not held.is_live())
            assert QApplication.focusWidget() is field and focus[given_before:] == [], focus[given_before:]


def test_the_run_page_draws_with_the_looks_devices_at_every_scaling(tmp_path):
    """The run's page draws with the look's devices, in both themes and at the four display scalings: its health
    table between three rules, each a whole number of device pixels (2, 1, 2 at 100 % and 125 %, 3, 1, 3 at 150 %,
    4, 2, 4 at 200 %); no pixel in the accent but in the marker of the stage in hand and on the time axis, the two
    places the look gives the present; the sentence in the lettering face at the heading's size and at weight 400,
    read from its font; the full text in the fixed-width face. Drawn as the look's suite draws, the page shown
    where no screen sees it and rendered into a picture at each scaling; no assertion reads the pixels of
    lettering. Laid out: the head's title at its left takes the room its buttons leave, each button at its own
    width and the stop button at the right; the stages stand on one line, two to a line when the page is too
    narrow for them, and on one line again when it is wide."""
    import array
    import math
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtGui import QFont
    from core.gui import design, fonts
    from core.gui.widgets.marker import Marker
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _screen_of, _settle, _the_look
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held, host, stand_in = _controller_on(tmp_path, clock), build_run_host(), StandIn()
    view, text = host.run_view, RunText(held)
    start_run(host, stand_in, spec=_training())
    for line, level in ((_LINES["budget"], "info"), (_LINES["rotation_begins"], "info"),
                        (_LINES["rotation_done"], "info"), (_LINES["simulation_writing"], "info"),
                        (_LINES["mem"], "info"), (_LINES["patho_batch"], "warning")):
        stand_in.say(line, level)
    stand_in.row(SIMULATION_ROW, 20, 10_000)
    turn_until(app, lambda: held.model.batches_done() == 20 and _LINES["patho_batch"] in text.texts())
    shown_off_screen(host, 1300, 1000)
    _settle()
    now_marker, = [shown for shown in view.stage_line.findChildren(Marker) if shown.kind == "now"]
    rules = {1.0: [2, 1, 2], 1.25: [2, 1, 2], 1.5: [3, 1, 3], 2.0: [4, 2, 4]}
    for dark in (False, True):
        with _the_look(dark):
            _settle()
            font = view.sentence.font()
            assert (font.family(), font.pixelSize(), font.weight()) == (
                design.LETTERING, design.scaled(design.TYPE["head"][0]), QFont.Weight(400)), font.toString()
            assert view.full_text.font().families() == fonts.fixed().families()
            for ratio, want in rules.items():
                image = _screen_of(view, ratio)
                table = view.health.mapTo(view, QPoint(0, 0))
                x = round((table.x() + 3) * ratio)
                rows = range(math.floor(table.y() * ratio), math.ceil((table.y() + view.health.height()) * ratio))
                column = [image.pixelColor(x, y).rgb() == design.colour("rule").rgb() for y in rows]
                runs = [len(run) for run in "".join("1" if on else "0" for on in column).split("0") if run]
                assert runs == want, (dark, ratio, runs)
                allowed = [QRect(widget.mapTo(view, QPoint(0, 0)), widget.size()) for widget in (now_marker, view.axis)]
                pixels = array.array("I")
                pixels.frombytes(bytes(image.constBits()))
                across, accent = image.bytesPerLine() // 4, design.colour("accent").rgba()
                stray = [(at % across, at // across) for at, pixel in enumerate(pixels) if pixel == accent
                         and not any(box.contains(QPoint(int((at % across) / ratio), int((at // across) / ratio)))
                                     for box in allowed)]
                assert stray == [], (dark, ratio, stray[:5])
            title, show, stop = view.title.geometry(), view.text_button.geometry(), view.stop_button.geometry()
            gap = design.scaled(design.GAP["head_buttons"])
            assert (title.left(), title.right() + 1 + gap, show.right() + 1 + gap, stop.right() + 1, show.width(),
                    stop.width()) == (0, show.left(), stop.left(), view.head.width(),
                                      view.text_button.sizeHint().width(), view.stop_button.sizeHint().width()), (
                dark, title, show, stop, view.head.width())

    def places():
        grid = view.stage_line._grid
        return [grid.getItemPosition(grid.indexOf(holder))[:2] for holder, *_parts in view.stage_line._items]

    with _the_look(False):
        _settle()
        assert places() == [(0, 0), (0, 1), (0, 2), (0, 3)], places()
        host.resize(480, 1000)                          # too narrow for the four stages on one line
        _settle()
        assert places() == [(0, 0), (0, 1), (1, 0), (1, 1)], places()
        host.resize(1300, 1000)
        _settle()
        assert places() == [(0, 0), (0, 1), (0, 2), (0, 3)], places()
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


def test_the_run_page_shows_the_loss_curve_during_the_fit_and_after_it(tmp_path):
    """The fit's loss by epoch stands on the run's page under the training's health from the fit's first record on:
    not before the fit, nor in the fit before its first record. Each record is drawn as its line arrives, the best
    epoch marked as the model counts it, and the caption names the run's patience. It stays when the run has ended,
    and on the page drawn again from the run's two files, where the patience is not known and the caption leaves out
    when the fit ends. It stands between the health table and the messages, the look's gap between blocks before it
    and after it; with no curve the messages stand that gap under the health table. The page's next run starts with
    no curve."""
    from PySide6.QtCore import QPoint
    from core.gui import design
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _settle
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held, host, stand_in = _controller_on(tmp_path, clock), build_run_host(), StandIn()
    view, text = host.run_view, RunText(held)
    start_run(host, stand_in, spec=_training())
    shown_off_screen(host, 1300, 1000)

    def said(line, level="info"):
        stand_in.say(line, level)
        turn_until(app, lambda: line in text.texts())

    def curve():
        """Whether the curve is in the page, the epochs it draws, and what its accessible description says."""
        return view.loss.isVisibleTo(view), view.loss.drawn()["epochs"], view.loss.accessibleDescription()

    def spans():
        """Where the health table, the curve and the messages' head stand down the page: each one's top and bottom."""
        _settle()
        return [(part.mapTo(view, QPoint(0, 0)).y(), part.mapTo(view, QPoint(0, part.height())).y())
                for part in (view.health, view.loss, view.messages_head)]

    assert curve() == (False, [], ""), "the curve stood at the start"
    said(_LINES["budget"])
    said(_LINES["simulation_complete"])
    said(_LINES["patho_batch"], "warning")                    # a message, so that the messages stand under the curve
    assert (held.model.stage, curve()) == ("Fitting", (False, [], "")), "the curve stood before the fit's first record"
    block = design.scaled(design.GAP["block"])
    health, _hidden, head = spans()
    assert head[0] - health[1] == block, ("with no curve the messages do not stand a block's gap under the health "
                                          "table", health, head)
    for epoch, since, validation in ((1, 0, -3.0), (2, 0, -3.4), (3, 1, -3.2)):
        clock.advance(3780)
        said(_epoch(epoch, since=since, validation=validation))
        assert curve()[:2] == (True, list(range(1, epoch + 1))), epoch
    assert held.model.best_epoch() == 2 and curve()[2] == "epochs 1 to 3; best so far: epoch 2"
    health, fit, head = spans()
    assert view.messages_head.isVisibleTo(view) and (fit[0] - health[1], head[0] - fit[1]) == (block, block), (
        health, fit, head)
    assert view.loss.caption.plain_text().endswith("Fitting ends when validation has not improved for 20 epochs.")
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    view.how_link.click()
    assert (view.mode, curve()) == ("ended", (True, [1, 2, 3], "epochs 1 to 3; best so far: epoch 2"))
    run = held.status.run
    view.show_past(history.read(tmp_path / "runs" / f"{run}.json"), tmp_path / "runs" / f"{run}.txt")
    assert (view.mode, curve()) == ("past", (True, [1, 2, 3], "epochs 1 to 3; best so far: epoch 2"))
    assert view.loss.caption.plain_text() == "Loss by epoch. Loss is the negative log-probability; lower is better."
    view.begin(_training())                                  # a new run of the page, before it is first drawn
    assert curve() == (False, [], ""), "a new run of the page kept the last run's curve"
    second = StandIn()
    start_run(host, second, spec=_training())
    assert (view.mode, curve()) == ("live", (False, [], "")), "the page's next run kept the last run's curve"
    second.release()
    turn_until(app, lambda: not held.is_live())


def test_a_run_page_with_no_health_keeps_no_room_for_it(tmp_path):
    """The health stands on a training's page alone, its head, its table and the look's gaps after each together: on
    the page of any other run all four are gone, and its messages stand at the top of the page's scrolling column,
    where a page with no health table would put them."""
    from PySide6.QtCore import QPoint
    from core.gui import design
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _settle
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    held, host, stand_in = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11))), build_run_host(), StandIn()
    view, text = host.run_view, RunText(held)
    start_run(host, stand_in, spec=RunSpec("Check", ("inference", "checks"), name="Calibration",
                                           stop_button="Stop the calibration…"))
    shown_off_screen(host, 1300, 1000)
    stand_in.say("the coverage of 12 rows could not be computed", "warning")
    turn_until(app, lambda: "the coverage of 12 rows could not be computed" in text.texts())
    _settle()
    assert (view.health_head.isVisibleTo(view), view.messages_head.isVisibleTo(view),
            view.messages_head.mapTo(view.body.widget(), QPoint(0, 0)).y()) == (
        False, True, design.scaled(design.GAP["status_to_body"])), (
        "the messages stand under the room of a health table the page does not show")
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


def test_the_loss_curve_never_widens_the_run_pages_column(tmp_path):
    """At the window's least size the run's page is 326 px wide. The curve does not widen the page's scrolling column:
    before the fit's first record and after three, the column is as wide as the room it scrolls in, and the health
    table, the messages and the curve end inside it; the plot, at its least width or wider, ends inside it too."""
    from PySide6.QtCore import QPoint
    from core.gui import design
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _settle
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    clock = Clock(_at(8, 19, 2, 11))
    held, host, stand_in = _controller_on(tmp_path, clock), build_run_host(), StandIn()
    view, text = host.run_view, RunText(held)
    start_run(host, stand_in, spec=_training())
    view.setFixedWidth(326)                                   # the run's page at the window's least size
    shown_off_screen(host, 1300, 1000)
    for line, level in ((_LINES["budget"], "info"), (_LINES["simulation_complete"], "info"),
                        (_LINES["patho_batch"], "warning")):
        stand_in.say(line, level)
    turn_until(app, lambda: _LINES["patho_batch"] in text.texts())

    def widths():
        """The room the column scrolls in, the column's width, and where the health table, the messages and the
        curve end across it, each while in sight."""
        _settle()
        column = view.body.widget()
        ends = [part.mapTo(column, QPoint(part.width(), 0)).x() if part.isVisibleTo(view) else None
                for part in (view.health, view.messages, view.loss)]
        return view.body.viewport().width(), column.width(), ends

    room, wide, (health, messages, curve) = widths()
    assert (wide, curve) == (room, None) and None not in (health, messages), (room, wide, health, messages, curve)
    assert max(health, messages) <= room, (room, health, messages)
    for epoch in (1, 2, 3):
        clock.advance(3780)
        stand_in.say(_epoch(epoch, validation=-3.1 - epoch / 10))
    turn_until(app, lambda: len(held.model.epochs()) == 3)
    room, wide, (health, messages, curve) = widths()
    assert wide == room, ("the loss curve widened the run page's column", room, wide)
    assert None not in (health, messages, curve), (health, messages, curve)
    assert max(health, messages, curve) <= room, (room, health, messages, curve)
    least, plot = design.scaled(design.FIGURE["loss"]["min_w"]), view.loss.plot
    ends = plot.mapTo(view.body.widget(), QPoint(plot.width(), 0)).x()
    assert least <= plot.width() and ends <= room, ("the plot is cut at its right", least, plot.width(), ends, room)
    stand_in.release()
    turn_until(app, lambda: not held.is_live())


# a training's name as long as a person may give it, and a bounds file a person keeps in a folder of a long name, as
# the command that resumes a narrowing round names it
_LONG_NAME = "retrain_of_the_october_box_with_its_twin_cell_and_a_wider_prior"
_LONG_BOUNDS = (r"C:\Users\J\OneDrive - Hair Bundle Lab\PRISM inputs\Bounds\nadrowski"
                r"\master_tier1_spontaneous_and_driven_wide_box_october_retrain.txt")


def _in_its_column(view, column, why, *, whole=True) -> None:
    """The run's page as its column holds it: it asks for no more width than the column; every part of it in sight
    begins at or right of the column's left edge and ends at or left of its right edge, and every label in sight that
    keeps its words on one line, its name but, is as wide as its words; every button and every field of it in sight is
    at least its own size hint wide; its name is not cut to nothing, is whole when ``whole``, and has the whole name as
    its tooltip while it is cut and none while it is whole; the line under the time axis stands under the axis; the
    failure's row, and every other label in sight that wraps its words, is as tall as its lines need; the health
    table's first column holds each word of it whole, a word broken only after a hyphen, and its "Now" column holds as
    ``_health_holds`` says. What the page let go of when its run began, deleted at the event loop's next turn, is
    deleted first."""
    import re
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QFontMetricsF
    from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QLineEdit, QWidget
    from core.gui.widgets import rule_table
    from tests._look_helpers import _settle
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    _settle()
    wide = column.width()
    asked = max(view.minimumSizeHint().width(), view.minimumWidth())
    assert asked <= wide, (why, "the page asks for more width than its column", asked, wide)
    out = [(type(part).__name__, part.mapTo(column, QPoint(0, 0)).x(), part.width())
           for part in [view] + view.findChildren(QWidget) if part.isVisibleTo(view) or part is view]
    out = [(name, x, x + width) for name, x, width in out if x < 0 or x + width > wide]
    assert out == [], (why, "parts of the page stand outside its column", wide, out[:8])
    cut = [(label.text(), label.width(), label.sizeHint().width()) for label in view.findChildren(QLabel)
           if label.isVisibleTo(view) and label is not view.title and not label.hasHeightForWidth()
           and label.width() < label.sizeHint().width()]
    assert cut == [], (why, "labels of the page cut short", cut)
    squeezed = [(type(part).__name__, part.text(), part.width(), part.sizeHint().width())
                for part in view.findChildren(QAbstractButton) + view.findChildren(QLineEdit)
                if part.isVisibleTo(view) and part.width() < part.sizeHint().width()]
    assert squeezed == [], (why, "buttons or fields of the page narrower than they ask", squeezed)
    name, shown = view.title.text(), view.title.shown()
    assert view.title.isVisibleTo(view) and view.title.width() > 0, (why, "the run's name is cut to nothing")
    assert shown == name or not whole, (why, "a short name is cut", name, shown)
    assert view.title.toolTip() == ("" if shown == name else name), (why, "the name's tooltip", view.title.toolTip())
    if view.axis_caption.isVisibleTo(view):
        under = view.axis.mapTo(column, QPoint(0, view.axis.height())).y()
        assert view.axis_caption.mapTo(column, QPoint(0, 0)).y() >= under, (why, "the caption runs into the axis")
    sentence = view.failure_row.sentence
    if sentence.isVisibleTo(view):
        lines = sentence.heightForWidth(sentence.width())
        assert sentence.height() >= lines, (why, "the failure's row is lower than its lines", sentence.height(), lines)
    low = [(label.text()[:40], label.height(), label.heightForWidth(label.width()))
           for label in view.findChildren(QLabel) if label.isVisibleTo(view) and label.hasHeightForWidth()
           and label.height() < label.heightForWidth(label.width())]
    assert low == [], (why, "labels of the page lower than their lines", low)
    if view.health.isVisibleTo(view):
        table = view.health.view.model()
        metrics, (lead, gap) = QFontMetricsF(rule_table._face("text")), rule_table._pads(0, 3)
        words = [word for row in range(table.rowCount())
                 for word in re.split(r"(?<=-)|\s+", table.index(row, 0).data())]
        needs = max(metrics.horizontalAdvance(word) for word in words if word) + lead + gap
        assert view.health.view.columnWidth(0) >= needs, (why, "the health's first column is squeezed",
                                                          view.health.view.columnWidth(0), needs)
        _health_holds(view, why)


def _health_holds(view, why) -> None:
    """The health table's "Now" column as wide as its widest word, and each row of the table as tall as its "Now"
    value's lines at that column's width, and the space above and below them: the value laid out here as its cell sets
    it, its figure semibold and its unit plain after one space, broken between words and inside a word only where the
    word is wider than the line."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFontMetricsF, QTextCharFormat, QTextLayout, QTextOption
    from core.gui import design
    from core.gui.widgets import rule_table
    table, rows = view.health.view, view.health.view.model()
    figure, unit = rule_table._face("figure"), rule_table._face("unit")
    lead, gap = rule_table._pads(1, 3)
    room = table.columnWidth(1) - lead - gap
    line, pad = design.scaled(design.TYPE["body"][1]), design.scaled(design.SIZE["table_pad"])
    words = []
    for row in range(rows.rowCount()):
        cell = rows.index(row, 1).data(Qt.UserRole)
        laid = QTextLayout(" ".join(part for part in (cell.figure, cell.unit) if part), unit)
        if cell.figure:
            bold = QTextLayout.FormatRange()
            bold.start, bold.length = 0, len(cell.figure)
            face = QTextCharFormat()
            face.setFont(figure)
            bold.format = face
            laid.setFormats([bold])
        option = QTextOption(Qt.AlignRight)
        option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        laid.setTextOption(option)
        laid.beginLayout()
        count = 0
        while True:
            made = laid.createLine()
            if not made.isValid():
                break
            made.setLineWidth(room)
            count += 1
        laid.endLayout()
        needs = count * line + (design.scaled(design.TYPE["small"][1]) if cell.second else 0) + 2 * pad
        assert table.rowHeight(row) >= needs, (why, "a health row is lower than its value's lines", cell.figure,
                                               cell.unit, count, table.rowHeight(row), needs)
        words += [(figure, cell.figure)] + [(unit, word) for word in cell.unit.split()]
    widest = max(QFontMetricsF(face).horizontalAdvance(word) for face, word in words if word) + lead + gap
    assert table.columnWidth(1) >= widest, (why, "the health's \"Now\" column is narrower than its widest word",
                                            table.columnWidth(1), widest)


def _written(table, monkeypatch) -> list:
    """Every text a ruled table writes when it is drawn: each run of words its painter writes, and each text it lays
    out and draws."""
    from PySide6.QtGui import QPainter, QTextLayout
    written, kept_words, kept_layout = [], QPainter.drawText, QTextLayout.draw

    def write(painter, *told):
        written.append(told[-1])
        return kept_words(painter, *told)

    def draw(layout, *told):
        written.append(layout.text())
        return kept_layout(layout, *told)

    with monkeypatch.context() as patch:
        patch.setattr(QPainter, "drawText", write)
        patch.setattr(QTextLayout, "draw", draw)
        table.grab()
    return written


def _painted_name(title, monkeypatch) -> list:
    """The words the run's name hands its style to write when it is drawn."""
    written, style = [], title.style()

    class Writer:
        def drawItemText(self, painter, *told):
            written.append(told[-2])
            return style.drawItemText(painter, *told)

    with monkeypatch.context() as patch:
        patch.setattr(title, "style", Writer)
        title.grab()
    return written


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_the_run_page_fits_its_column_at_the_windows_least_size(factor, tmp_path, monkeypatch, store):
    """At the window's least size, 900 x 600 grown with the text, a training's page fits the column it stands in, at the
    ordinary text size and at one and a half times it, in each state where it holds the most: starting; simulating, its
    end firm; in its fit, with the fit's range named after a training of a long name, the health and the loss curve;
    stopping, with three buttons on one row at the ordinary text size; asking whether to keep the training its stop
    kept; failed in its fit, its own name longer than the head's row, cut at its end with "…" and drawn so, then with
    the error's kind and traceback shown; a narrowing round failed so that only reopening PRISM can help, made from a
    bounds file of a long path, which names no command; waiting to try again, with "Stop trying"; saving its posterior while the window waits to close,
    with "Keep PRISM open"; and finished, its page brought back. A short name is whole in each. With the full text shown
    and its find field opened at the least size, each of its tools is at least as wide as it asks and stands inside the
    column, at once and after the window was made larger, where the field and its buttons stand on one row again, and
    least again. At the opening size the page in the fit is as wide as in the simulation, the line under its time axis
    stands beside the start while it fits there, and its health table writes every word of its figures whole, a failed
    save's among them; there too, in each state seen there, the page asks for no more width than the window's least size
    gives it, and the health's rows are as tall as their figures' lines. What a run's end leaves to say is in sight when
    it comes on a page scrolled to its end: a kept stop's question, with the keyboard on Keep, and a failure; a page
    whose end was in sight already is not scrolled again when Keep is answered; and with the full text shown at the
    least size, the Keep the keyboard goes to is brought into sight. Before the page's first run, out of sight, it asks
    for no width of its own; back at the form after its last run it asks for none again. The window is the whole program's, in the
    look, on a screen as large as this computer's, its form and the run's page sharing the room as they do there."""
    import torch
    from collections import Counter
    from types import SimpleNamespace
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from core.gui import design
    from core.gui.run import controller as controller_module
    from core.SBI.fit_state import KeptNote
    from tests._fixtures import build_fit_record, build_window, choose, qt_app
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import Clock, RunText, StandIn, turn_until
    from tests._window_helpers import in_front, shown_off_screen
    app = qt_app()
    expected = (130, f"about 130 epochs: the last training of this kind, {_LONG_NAME}, ran 130")
    monkeypatch.setattr(controller_module, "_expected", lambda store, facts: expected)
    choose(monkeypatch, words="Stop training")                # the stop's question, answered
    with text_size(factor), _the_look(False):
        clock = Clock(_at(9, 18, 0))
        held = _controller_on(tmp_path, clock)
        text = RunText(held)
        window = build_window()
        design.set_room((3400, 1380))                          # what this computer's screen offers the window
        window.setMinimumSize(1, 1)
        opening, least = (design.scaled(1300), design.scaled(820)), (design.scaled(900), design.scaled(600))
        shown_off_screen(window, *opening)
        window.resize(*least)
        _settle()
        window.go_to("inference", "training")
        host = window.part("inference").posterior_panel
        view, column = host.run_view, host.results
        _settle()
        assert view.minimumWidth() == 0, ("the run's page, out of sight before its first run, asks for a width",
                                          view.minimumWidth())
        room = column.width()                                  # what the window's least size gives the run's page
        window.resize(*opening)

        def begin(stand_in, *args, run_name="retrain_3", retries=False, word="Training", **kwargs):
            host.run_spec = lambda fn, *a, **k: _training(word, name=run_name, stop_button="Stop training…",
                                                           retries=retries)
            try:
                assert host.dispatch(stand_in, *args, **kwargs), "the stand-in run was not started"
            finally:
                del host.run_spec

        def said(stand_in, *lines, level="info"):
            before = text.texts().count(lines[-1])
            for line in lines:
                stand_in.say(line, level)
            turn_until(app, lambda: text.texts().count(lines[-1]) > before, 20)

        def framed(stand_in, done):
            stand_in.row(SIMULATION_ROW, done, 10_000)
            turn_until(app, lambda: held.model.batches_done() == done, 20)

        def fitted(stand_in, epochs):
            said(stand_in, _LINES["budget"], _LINES["rotation_begins"], _LINES["rotation_done"],
                 _LINES["simulation_writing"], _LINES["simulation_complete"])
            for epoch in range(1, epochs + 1):
                clock.advance(3780)
                said(stand_in, _epoch(epoch), f"[fit] saved after pass {epoch}.")

        def at(size, why, whole=True):
            window.resize(*size)
            _settle()
            if size == least:
                _in_its_column(view, column, f"{why} at {factor}", whole=whole)
                return
            asked = view.minimumSizeHint().width()             # wide, it still asks for no more than the least gives
            assert asked <= room, (f"{why} at {factor}", "the page asks for more width than the "
                                                 "window's least size gives it", asked)
            if view.health.isVisibleTo(view):
                _health_holds(view, f"{why} at {factor}")

        def kept(passes):
            return KeptNote(build_fit_record(store, passes=passes), passes, False, True, 1)

        def to_the_end():
            """The middle scrolled to its end, as a person who watches the loss curve leaves it."""
            _settle()
            bar = view.body.verticalScrollBar()
            bar.setValue(bar.maximum())
            _settle()
            assert bar.value() == bar.maximum() > 0, ("the middle does not scroll here", bar.maximum())

        def in_sight(*parts):
            """Whether every part lies inside the middle's viewport, and where each one's top and bottom are in it."""
            port = view.body.viewport()
            spans = [(part.mapTo(port, QPoint(0, 0)).y(), part.mapTo(port, QPoint(0, part.height())).y())
                     for part in parts]
            return all(0 <= top and bottom <= port.height() for top, bottom in spans), spans, port.height()

        main = StandIn(takes_stops=False)
        main.kept_fit = kept(12)
        begin(main)
        assert held.status.state == "starting", held.status.state
        at(least, "starting")
        said(main, _LINES["budget"], _LINES["rotation_begins"])
        clock.advance(99)
        said(main, _LINES["rotation_done"], _LINES["simulation_writing"], _LINES["mem"])
        framed(main, 0)
        clock.advance(194)
        framed(main, 20)
        clock.advance(5930 * 9.7)
        framed(main, 5950)
        clock.advance(200 * 9.7)
        framed(main, 6150)
        said(main, _LINES["patho_batch"], _LINES["chi_batch"], level="warning")
        at(opening, "simulating")
        caption = view.axis_caption
        assert caption.words.mapTo(caption, QPoint(0, 0)).y() == caption.started.mapTo(caption, QPoint(0, 0)).y(), (
            "the line under the time axis stands under its start where it fits beside it",
            caption.started.geometry(), caption.words.mapTo(caption, QPoint(0, 0)), caption.width())
        simulating = view.width()
        at(least, "simulating")
        clock.advance(3850 * 9.7)
        framed(main, 10_000)
        said(main, _LINES["simulation_complete"], _LINES["chi_total"], _LINES["patho_total"])
        for epoch in range(1, 34):
            clock.advance(3780)
            validation = -0.6 - 2.8 * min(epoch, 14) / 14 + 0.006 * max(0, epoch - 14)
            said(main, _epoch(epoch, since=max(0, epoch - 14), training=validation - 0.1, validation=validation),
                 f"[fit] saved after pass {epoch}.")
        said(main, _LINES["fit_save_failed"], level="warning")
        view.loss.set_recent(True)
        at(opening, "in the fit")
        assert view.width() == simulating, ("the fit's page is wider than the simulation's", view.width(), simulating)
        cut = [words for words in _written(view.health, monkeypatch) if chr(0x2026) in words]
        assert cut == [], ("the health table cuts its words", cut)
        at(least, "in the fit")
        with in_front(window):
            view.stop_button.setFocus(Qt.TabFocusReason)
            QTest.keyClick(view.stop_button, Qt.Key_Space)    # the stop asked with the keyboard
            turn_until(app, lambda: held.status.state == "stopping")
            assert QApplication.focusWidget() is view.withdraw_button, QApplication.focusWidget()
            at(least, "stopping")
            rows = Counter(button.mapTo(view.head, QPoint(0, 0)).y() for button in
                           (view.text_button, view.stop_button, view.withdraw_button) if button.isVisibleTo(view))
            # the step page gives the run's page the column whole: at the ordinary text size the three stand on one row
            assert factor != 1.0 or [rows[top] for top in sorted(rows)] == [3], (
                "stopping's three buttons do not stand on one row", sorted(rows.items()))
            at(opening, "stopping")
            to_the_end()
            clock.advance(3780)
            main.say(_epoch(34, since=20))                    # the line at which the stop is taken
            turn_until(app, lambda: not held.is_live(), 20)
            _settle()
            seen = in_sight(view.end, view.keep_button)
            assert (QApplication.focusWidget() is view.keep_button, seen[0]) == (True, True), (
                "a kept stop's question came out of sight, or the keyboard did not go to Keep", seen,
                QApplication.focusWidget())
        assert view.keep_block.isVisibleTo(view)
        at(least, "asking whether to keep the training")
        at(opening, "asking whether to keep the training")
        cut = [words for words in _written(view.health, monkeypatch) if chr(0x2026) in words]
        assert cut == [], ("the health table cuts its words", cut)
        to_the_end()
        view.keep_button.click()                              # answered: the offer to resume stays in sight
        _settle()
        bar = view.body.verticalScrollBar()
        assert view.offers.isVisibleTo(view) and bar.value() == bar.maximum() > 0, (
            "a page whose end was in sight already was scrolled again", bar.value(), bar.maximum())
        view.back_button.click()

        failing = StandIn()
        failing.kept_fit = kept(5)
        begin(failing, run_name=_LONG_NAME)
        fitted(failing, 5)
        window.resize(*opening)
        to_the_end()
        clock.advance(1800)
        failing.fail(TypeError("unsupported operand type(s) for +: 'int' and 'NoneType'"))
        turn_until(app, lambda: not held.is_live(), 20)
        _settle()
        seen = in_sight(view.end)
        assert seen[0], ("a failure's end came out of sight", seen)
        at(least, "failed in the fit, a long name", whole=False)
        shown = view.title.shown()
        assert shown.endswith(chr(0x2026)) and view.title.text().startswith(shown[:-1]), (
            "a name longer than its row is not cut at its end", shown)
        painted = _painted_name(view.title, monkeypatch)
        assert painted == [shown], ("the name is not drawn as it is cut", painted, shown)
        view.full_error_button.click()
        assert view.full_error.isVisibleTo(view)
        at(least, "failed in the fit, its error's kind and traceback shown", whole=False)
        view.back_button.click()

        reopening = StandIn(word="Narrowing round")
        reopening.kept_fit = kept(2)
        cfg = SimpleNamespace(sources={"bounds": _LONG_BOUNDS}, chi_mode=True,
                              hw=SimpleNamespace(device=SimpleNamespace(type="cuda")))
        prior = SimpleNamespace(kind="prior", id="20261001T150211", name="retrain_prior")
        parent = SimpleNamespace(kind="posterior", id="20261002T120000", name="retrain",
                                 posterior=SimpleNamespace(truncation=None))
        observation = SimpleNamespace(kind="observation", id="20261002T130000", name="cell_a")
        begin(reopening, cfg, parent, prior, observation, name="retrain_11", word="Narrowing round")
        fitted(reopening, 2)
        clock.advance(900)
        reopening.fail(torch.AcceleratorError("CUDA error: an illegal memory access was encountered\nCUDA kernel "
                                              "errors might be asynchronously reported at some other API call."))
        turn_until(app, lambda: not held.is_live(), 20)
        assert "Narrowing round step will offer 'Resume'" in view.failure_row.sentence.plain_text()
        at(least, "only reopening can help")
        view.back_button.click()

        trying = StandIn()
        begin(trying, retries=True)
        said(trying, _LINES["budget"], _LINES["rotation_begins"], _LINES["rotation_done"],
             _LINES["simulation_writing"])
        framed(trying, 236)
        try:
            raise RuntimeError("CUDA error: out of memory")
        except RuntimeError as card:
            try:
                raise RuntimeError("the simulation of batch 237 failed") from card
            except RuntimeError as raised:
                trying.fail(raised)                           # the graphics card's lack of memory
        turn_until(app, lambda: held.status.state == "retrying", 20)
        assert view.stop_trying_button.isVisibleTo(view)
        at(least, "waiting to try again")
        view.stop_trying_button.click()
        turn_until(app, lambda: not held.is_live(), 20)
        view.back_button.click()

        saving = StandIn()
        begin(saving)
        fitted(saving, 1)
        clock.advance(3780)
        said(saving, _epoch(2, since=20))                    # the fit ends, and the posterior is saved
        turn_until(app, lambda: held.model.stage == "Saving", 20)
        held.request_stop(closing=True)                      # the window's close, which waits for the save
        turn_until(app, lambda: view.keep_open_button.isVisibleTo(view), 20)
        at(least, "saving while the window waits to close")
        view.keep_open_button.click()
        saving.release(SimpleNamespace(kind="posterior", id="20261011T091800", name="retrain_3"))
        turn_until(app, lambda: not held.is_live(), 20)
        assert held.status.outcome == "finished", held.status.outcome
        view.how_link.click()
        _settle()
        assert view.isVisibleTo(window) and view.mode == "ended", (view.isVisibleTo(window), view.mode)
        at(least, "finished")
        view.back_button.click()

        reading = StandIn(takes_stops=False)
        reading.kept_fit = kept(3)
        begin(reading)
        fitted(reading, 3)

        def tools_hold(when):
            asked = view.minimumSizeHint().width()
            tools = [(part.mapTo(column, QPoint(0, 0)).x(), part.width(), part.sizeHint().width())
                     for part in (view.find_field, view.find_button, view.file_button, view.folder_button)]
            assert asked <= room and all(left >= 0 and left + wide <= column.width() and wide >= asks
                                                       for left, wide, asks in tools), (
                f"the full text's tools at {factor}, {when}", "the page asks for more width than the window's least "
                "size gives it, or a tool is narrower than it asks, or stands outside the column", asked,
                column.width(), tools)

        window.resize(*least)
        _settle()
        view.text_button.click()
        _settle()
        view.find_button.click()                             # opened at the least size: no resize follows it
        _settle()
        tools_hold("opened at the least size")
        window.resize(*opening)
        _settle()
        spans = [(part.mapTo(column, QPoint(0, 0)).y(), part.height())
                 for part in (view.find_field, view.find_button, view.file_button, view.folder_button)]
        middle = spans[0][0] + spans[0][1] / 2
        assert all(top <= middle <= top + high for top, high in spans[1:]), (
            f"the full text's tools at {factor}", "made wider, the field and its buttons do not stand on one row again",
            spans)
        window.resize(*least)
        _settle()
        tools_hold("the window made larger and least again")
        with in_front(window):
            view.stop_button.setFocus(Qt.TabFocusReason)
            QTest.keyClick(view.stop_button, Qt.Key_Space)
            turn_until(app, lambda: held.status.state == "stopping")
            clock.advance(3780)
            reading.say(_epoch(4, since=20))                  # the line at which the stop is taken
            turn_until(app, lambda: not held.is_live(), 20)
            _settle()
            seen = in_sight(view.keep_button)
            assert (QApplication.focusWidget() is view.keep_button, seen[0]) == (True, True), (
                "with the full text shown, the keyboard went to a Keep out of sight", seen, QApplication.focusWidget())
        view.back_button.click()
        _settle()
        assert view.minimumWidth() == 0, ("back at the form, the run's page still holds its width",
                                          view.minimumWidth())
        window.hide()


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_with_no_message_the_figures_stand_where_they_stand_after_the_messages(factor, tmp_path):
    """The figures the page holds stand right after what precedes them: a block's gap under the loss curve when no
    message shows, and right under the messages' last row when one does, the messages a block's gap under the curve;
    the gap after the messages' head comes and goes with the head. At the ordinary text size and at one and a half
    times it."""
    from PySide6.QtCore import QPoint
    from core.gui import design
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _settle, text_size
    from tests._runs import Clock, RunText, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    with text_size(factor):
        clock = Clock(_at(8, 19, 2, 11))
        held, host, stand_in = _controller_on(tmp_path, clock), build_run_host(), StandIn()
        view, text = host.run_view, RunText(held)
        start_run(host, stand_in, spec=_training())
        host.figure_stack.add_figure("a figure", b"")                # the run's own
        shown_off_screen(host, design.scaled(1300), design.scaled(1000))

        def said(line, level="info"):
            stand_in.say(line, level)
            turn_until(app, lambda: line in text.texts())

        def top(part):
            return part.mapTo(view.body.widget(), QPoint(0, 0)).y()

        def bottom(part):
            return top(part) + part.height()

        said(_LINES["budget"])
        said(_LINES["simulation_complete"])
        for epoch in (1, 2, 3):
            clock.advance(3780)
            said(_epoch(epoch))
        _settle()
        block = design.scaled(design.GAP["block"])
        assert (view.loss.isVisibleTo(view), view.messages.isVisibleTo(view), view.figures.isVisibleTo(view)) == (
            True, False, True), "the page does not hold the curve and the figures with no message"
        assert top(view.figures) - bottom(view.loss) == block, (
            "with no message the figures stand lower than a block's gap under the curve",
            top(view.figures) - bottom(view.loss), block)
        said(_LINES["patho_batch"], "warning")
        _settle()
        assert view.messages.isVisibleTo(view) and top(view.messages_head) - bottom(view.loss) == block
        assert top(view.figures) == bottom(view.messages), (top(view.figures), bottom(view.messages))
        stand_in.release()
        turn_until(app, lambda: not held.is_live())


# What this computer's screen offers the window, and what a screen of 1280 x 720 offers it: at one and a half times the
# ordinary text size, a window on such a screen is narrower than the table's least size, and the two still share it.
_LARGE_SCREEN, _SMALL_SCREEN = (3400, 1380), (1240, 660)
# A window's width is tried every few pixels over this many pixels above its least size, and at wider steps from there
# to its opening width.
_WHERE_THEY_MEET = 60
# The narrowing round's place, where a run's page is measured after a move to another screen.
_ROUND = ("inference", "narrowing")


def _the_two_share_the_width(window, host, why) -> None:
    """What a person sees of the run's page wherever its page stands it, else of what the column shows, in the window's
    own coordinates: it ends inside the window, an edge read from the window, for a splitter's own numbers say it fits
    where it does not. Then the toolkit is asked what stands at the last pixel of each edge, at the top, the middle and
    the foot of the page: an edge that reads right says nothing of a neighbour drawn over it or of a parent that cuts
    it."""
    from PySide6.QtCore import QPoint
    shown = host.results.currentWidget()
    # A page that stands the run's page inside what the column shows has it measured there, unless it is hidden; a past
    # view over those figures hides it from sight and from nothing else, so that what the column shows is what is read.
    page = host.run_view if shown.isAncestorOf(host.run_view) and not host.run_view.isHidden() else shown
    assert page.isVisible(), (why, "nothing stands to be measured")
    left, top = page.mapTo(window, QPoint(0, 0)).x(), page.mapTo(window, QPoint(0, 0)).y()
    right = left + page.width()
    assert right <= window.width(), (why, "the run's page is cut at the window's edge", right, window.width())
    edges = [(page, left), (page, right - 1)]
    for height in (2, page.height() // 2, page.height() - 3):
        for widget, x in edges:
            found = window.childAt(QPoint(x, top + height))
            assert found is widget or (found is not None and widget.isAncestorOf(found)), (
                why, "something else stands at an edge of", type(widget).__name__, x, top + height, found)


def _in_the_look_at(room, tmp_path, place):
    """A whole window at the text factor in force, on a screen that offers ``room``, shown off the screen at its opening
    size at ``place``, and what the window holds there: (window, panel, opening, least)."""
    from core.gui import design
    from tests._fixtures import build_window
    from tests._runs import Clock
    from tests._window_helpers import shown_off_screen
    _controller_on(tmp_path, Clock(_at(9, 18, 0)))
    window = build_window()
    design.set_room(room)                                  # the window sets it from the screen it is built on
    window.setMinimumSize(1, 1)
    opening, least = design.window_sizes(room)
    shown_off_screen(window, *opening)
    window.go_to(*place)
    host = next(panel for panel, at in window._places.items() if at == place)
    return window, host, opening, least


@pytest.mark.parametrize("step", ["the stand-in", "Prior", "Training", "a list beside its detail",
                                  "a list with its detail in its place", "the Checks list beside a check",
                                  "the Checks list with a check in its place", "the Narrowing round", "Inference"])
@pytest.mark.parametrize("factor, room", [(1.0, _LARGE_SCREEN), (1.5, _LARGE_SCREEN), (1.5, _SMALL_SCREEN)],
                         ids=["text 1.0", "text 1.5", "text 1.5 on a small screen"])
def test_nothing_of_the_run_page_is_cut_on_a_step_page_at_any_width(factor, room, step, tmp_path):
    """A rebuilt page holds no form beside its run's page: the run's page takes the place of everything under the heading.
    At every width a window of the text size at hand can have, the run's page and then a past run's stand whole inside
    the window with nothing over them, what stands hidden behind them in the page's stack not widening it, with the
    longest main button a page has and a block for the run beside the form: on a stand-in page, and on the Prior page,
    the Training page and the Narrowing round, each with its fold open and a name typed; on Inference in its longest
    form, your own recordings of a frequency response, twelve driven recordings, one in error, its fold open and its
    names typed; and on a list with a detail open, beside it at the
    opening width or in its place at the least, which the run's page hides as it stood; and on the Checks list with the
    page of its check of the most rows open, its fold open and a row in error, beside it or in its place the same way.
    The window is made as narrow as it can be and as
    wide as the screen, then narrow again. Back at the list after the run, its detail stands as the width says, the page
    no wider than what shows it."""
    from core.gui import design
    from core.gui.run import history
    from core.gui.run.controller import controller
    from tests._fixtures import build_step_page, build_window, qt_app, stand_in_list_page, the_most_rows_in_error
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    checks = step.startswith("the Checks list")
    listed = step.startswith("a list") or checks
    in_its_place = step in ("a list with its detail in its place", "the Checks list with a check in its place")
    place = ("inference", "prior") if step == "Prior" else ("inference", "checks") if listed else (
        _ROUND if step == "the Narrowing round" else ("inference", "infer") if step == "Inference" else (
            "inference", "training"))
    word = "Prior build" if step == "Prior" else "Check" if checks else (
        "Narrowing round" if step == "the Narrowing round" else "Inference" if step == "Inference" else "Training")
    past = f"20261001T090000-{place[1]}"
    with text_size(factor), _the_look(False):
        _controller_on(tmp_path, Clock(_at(9, 18, 0)))
        history.write(tmp_path / "runs", {"id": past, "word": word, "started": _at(1, 9, 0), "ended": _at(1, 9, 30),
                                          "outcome": "finished", "place": list(place)})
        window = build_window()
        design.set_room(room)
        window.setMinimumSize(1, 1)
        opening, least = design.window_sizes(room)
        if step == "the stand-in":
            host = build_step_page(window=window)
        elif checks:
            host = window.part("inference").validate_panel
        elif listed:
            host = build_step_page(stand_in_list_page(), window=window, step="checks")
        elif step == "Prior":
            host = window.part("inference").prior_panel
            host.show_view("build")
            host.form.fold.set_open(True)
            host.names.name.setText("retrain_prior")
        elif step == "the Narrowing round":
            host = window.part("inference").tsnpe_panel
            host.form.fold.set_open(True)
            host.names.name.setText("retrain_round1")
        elif step == "Inference":
            from tests.test_pages import _twelve_driven_recordings_one_in_error
            host = window.part("inference").infer_panel
            _twelve_driven_recordings_one_in_error(host)
            host.form.fold.set_open(True)
            host.names.name.setText("retrain_inf")
        else:
            host = window.part("inference").posterior_panel
            host.form.fold.set_open(True)
            host.names.name.setText("retrain_3")
        shown_off_screen(window, *(least if in_its_place else opening))
        window.go_to(*place)
        split = getattr(host, "list_detail", None)

        def as_the_width_says(why):
            """The detail beside the list exactly where the width the body hands holds it."""
            assert split._width is not None and split.beside() == (split._width >= split.beside_width), (
                why, factor, split._width)

        if checks:
            _settle()
            the_most_rows_in_error(host, fold_open=True)
            _settle()
            as_the_width_says("opened")
        elif listed:
            _settle()
            host.open_detail()
            host.detail.form.fold.set_open(True)
            _settle()
            as_the_width_says("opened")
        widths = sorted({*range(least[0], least[0] + _WHERE_THEY_MEET, 3), *range(least[0], opening[0], 40), opening[0],
                         room[0]})

        def across(why):
            for width in widths + widths[::-1]:
                window.resize(width, least[1])
                _settle()
                assert window.width() == width, ("the window did not take the width", window.width(), width)
                _the_two_share_the_width(window, host, (why, factor, width))
                assert host.results.currentWidget().width() >= design.scaled(326), (why, width)

        controller().show_past(past, host)
        _settle()
        assert host.results.currentWidget() is host.past_view
        across("the past view")
        host.past_view.back_button.click()
        _settle()
        if listed:
            window.resize(*(least if in_its_place else opening))
            _settle()
            as_the_width_says("before the run")
            assert split.beside() == (not in_its_place and room == _LARGE_SCREEN), (
                "the leg measures another arrangement than its name", factor, room)
        stand_in = StandIn(word=word)
        start_run(host, stand_in, spec=_training(word, stop_button="Stop the run…", place=place))
        _settle()
        assert host.results.currentWidget() is host.run_view
        across("the run's page")
        _in_its_column(host.run_view, host.results, factor)
        stand_in.release()
        turn_until(app, lambda: not controller().is_live())
        if listed:
            for size in (least, opening):
                window.resize(*size)
                _settle()
                as_the_width_says(("after the run", size))
                assert host.scroller.widget().width() <= host.scroller.viewport().width(), (factor, size)


@pytest.mark.parametrize("factor, room", [(1.0, _LARGE_SCREEN), (1.5, _LARGE_SCREEN), (1.5, _SMALL_SCREEN)],
                         ids=["text 1.0", "text 1.5", "text 1.5 on a small screen"])
def test_nothing_of_the_training_page_is_cut_while_a_posterior_loads_at_any_width(factor, room, tmp_path, monkeypatch):
    """A load takes no run's page: while a posterior loads, the Training page's load view stands in its column whole,
    its form greyed and its foot saying a run is live, inside the window with nothing over it, at every width a window
    of the text size at hand can have, made as narrow as it can be and as wide as the screen, then narrow again."""
    from core import cli, config
    from core.artifacts import ArtifactStore, use_store
    from core.gui import design
    from core.gui.run.controller import controller
    from core.gui.session import SbiSession
    from core.SBI import set_records
    from tests._fixtures import (_prior_artifact, build_window, install_draft, qt_app, set_posterior_record,
                                 sets_draft, typed_cfg)
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import Clock, StandIn, turn_until
    from tests._window_helpers import shown_off_screen
    app = qt_app()
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    with text_size(factor), _the_look(False), use_store(ArtifactStore(tmp_path / "Artifacts")) as store:
        _controller_on(tmp_path, Clock(_at(9, 18, 0)))
        cfg = typed_cfg()
        made = _prior_artifact(store, set_records.twin_config(cfg), name="tier1_prior").id
        prior = set_records.load_training_prior(store, cfg, made)
        ref = set_posterior_record(store, cfg, prior=made, name="retrain_narrowing_round_of_the_second_of_november").id
        window = build_window()
        design.set_room(room)
        window.setMinimumSize(1, 1)
        opening, least = design.window_sizes(room)
        screen = window.part("inference")
        install_draft(screen, sets_draft())
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior)
        screen.refresh_gates()
        host = screen.posterior_panel
        shown_off_screen(window, *opening)
        window.go_to("inference", "training")
        host.show_view("load")
        host.read_facts()
        host.post_picker.restore_key(ref)
        host.read_facts()
        stand_in = StandIn(word="Posterior load")
        monkeypatch.setattr(set_records, "load_set_posterior", stand_in)
        host._main_clicked()
        assert stand_in.started.wait(5) and controller().is_live()
        _settle()
        assert host.results.currentWidget() is host.figures and not host.form.isEnabled()
        widths = sorted({*range(least[0], least[0] + _WHERE_THEY_MEET, 3), *range(least[0], opening[0], 40), opening[0],
                         room[0]})
        for width in widths + widths[::-1]:
            window.resize(width, least[1])
            _settle()
            assert window.width() == width, ("the window did not take the width", window.width(), width)
            _the_two_share_the_width(window, host, ("a load", factor, width))
            button = host.foot.main_button
            right = button.mapTo(window, button.rect().topRight()).x()
            assert right < window.width(), ("the main button is cut", factor, width, right)
        stand_in.release(None)
        turn_until(app, lambda: not controller().is_live())


@pytest.mark.parametrize("factor, room", [(1.0, _LARGE_SCREEN), (1.5, _LARGE_SCREEN), (1.5, _SMALL_SCREEN)],
                         ids=["text 1.0", "text 1.5", "text 1.5 on a small screen"])
def test_nothing_of_a_trainings_run_page_is_cut_on_the_training_page_at_any_width(factor, room, tmp_path, monkeypatch):
    """The Training page's run page carries more than a build's: in its fit, the loss curve over the epochs said, the
    fit's lines and a figure; stopped in its fit, the question of keeping the training kept, with Keep, Discard and
    "Resume the training"; failed in its fit, its failure with "Continue from batch N" or "Resume the training". At every
    width a window of the text size at hand can have, each stands whole inside the window with nothing over it, the page
    built with its fold open and a name typed, the window made as narrow as it can be and as wide as the screen, then
    narrow again."""
    from core.gui import design
    from core.gui.run.controller import controller
    from tests._dialogs import choose
    from tests._fixtures import build_fit_record, build_window, qt_app
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import Clock, RunText, StandIn, note, start_run, to_the_fit, turn_until
    from tests._window_helpers import shown_off_screen
    from core.artifacts import ArtifactStore, use_store
    app = qt_app()
    place = ("inference", "training")
    with text_size(factor), _the_look(False), use_store(ArtifactStore(tmp_path / "Artifacts")) as store:
        clock = Clock(_at(9, 18, 0))
        held = _controller_on(tmp_path, clock)
        window = build_window()
        design.set_room(room)
        window.setMinimumSize(1, 1)
        opening, least = design.window_sizes(room)
        host = window.part("inference").posterior_panel
        host.form.fold.set_open(True)
        host.names.name.setText("retrain_3")
        shown_off_screen(window, *opening)
        window.go_to(*place)
        widths = sorted({*range(least[0], least[0] + _WHERE_THEY_MEET, 3), *range(least[0], opening[0], 40), opening[0],
                         room[0]})
        text = RunText(held)

        def across(why):
            _settle()
            assert host.results.currentWidget() is host.run_view, why
            for width in widths + widths[::-1]:
                window.resize(width, least[1])
                _settle()
                assert window.width() == width, ("the window did not take the width", window.width(), width)
                _the_two_share_the_width(window, host, (why, factor, width))
            _in_its_column(host.run_view, host.results, (why, factor))

        choose(monkeypatch, words="Stop training")
        kept = build_fit_record(store, passes=3)
        stand_in = StandIn()
        stand_in.kept_fit = note(kept, passes=3)
        start_run(host, stand_in, spec=_training(stop_button="Stop training…", place=place), provide_fig_sink=True)
        to_the_fit(app, stand_in, text, clock, tmp_path / "set", ((1, 0), (2, 1), (3, 2)))
        stand_in.figure("Training loss")
        turn_until(app, lambda: host.figure_stack.count() == 1)
        across("in the fit")
        host.run_view.stop_button.click()
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert host.run_view.keep_block.isVisibleTo(host.run_view) and host.run_view.resume_button.isVisibleTo(
            host.run_view)
        across("stopped in the fit, the training kept")
        host.run_view.keep_button.click()
        host.run_view.back_button.click()
        failed = StandIn()
        failed.kept_fit = note(build_fit_record(store, passes=3), passes=3)
        start_run(host, failed, spec=_training(stop_button="Stop training…", place=place), provide_fig_sink=True)
        to_the_fit(app, failed, text, clock, tmp_path / "set", ((1, 0), (2, 1)))
        failed.fail(RuntimeError("the fit failed for a reason of its own"))
        turn_until(app, lambda: not controller().is_live(), 10.0)
        assert host.run_view.resume_button.isVisibleTo(host.run_view)
        across("failed in the fit")


def test_a_page_hands_its_run_plain_settings(tmp_path, monkeypatch):
    """What the Training page hands its run for the run's history is plain: names, numbers, truth values and lists of
    them, which the history's own writer takes as they are, each setting with the value the form holds. Read off the
    page's spec as the press makes it."""
    import json
    from core.gui import set_readings
    from core.gui.run.controller import RunController
    from tests._fixtures import TYPED_MODEL, training_of_the_typed_model
    with training_of_the_typed_model(tmp_path, monkeypatch) as (screen, page, _cfg, prior):
        page.names.name.setText("retrain")
        page.names.note.setText("a note")
        page.form.rows["max_passes"].widget.setText("1234")
        page.read_facts()
        seen = []
        monkeypatch.setattr(RunController, "dispatch", lambda held, fn, *args, **kwargs: seen.append(kwargs["spec"]))
        page._main_clicked()
        spec, = seen
        entry = page.settings_entry()
        assert spec.settings == entry and json.loads(json.dumps(entry)) == entry
        assert (entry["model"], entry["experiment"], entry["prior"], entry["name"], entry["note"], entry["seed"]) == (
            TYPED_MODEL, "development", prior.id, "retrain", "a note", None)
        rows = {row["name"]: row for row in entry["rows"]}
        assert rows["max_passes"] == {"step": "training", "name": "max_passes", "label": "Most passes", "value": 1234,
                                      "origin": "changed from the usual", "plan": None,
                                      "usual": set_readings.MAX_PASSES}
        assert (rows["trainings"]["value"], rows["wall_s"]["value"]) == (3, set_readings.WALL_S)
        assert set(rows) == {"trainings", "wall_s", "pass_rows", "validation_rows", "max_passes"}
        assert spec.plan is None


def test_a_start_taken_back_gives_the_pages_column_back(tmp_path):
    """A start that fails after its page has taken the column gives the column back: the round's figures stand there
    again."""
    from core.gui.run.controller import controller
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import StandIn, a_worker_that_cannot_be_made, start_run
    with text_size(1.0), _the_look(False):
        _window, host, _opening, _least = _in_the_look_at(_LARGE_SCREEN, tmp_path, _ROUND)
        with pytest.raises(TypeError), a_worker_that_cannot_be_made():
            start_run(host, StandIn(), spec=_training(stop_button="Stop the run…", place=_ROUND))
        _settle()
        assert not controller().is_live()
        assert host.results.currentWidget() is host.figures


def test_a_page_of_the_look_draws_a_past_run_and_gives_its_column_back(tmp_path):
    """A page of the look that hosts runs on the mixin draws a run that is over beside its run's page, and "Back to the
    form" and a saved record's figures each give its column back, as on a panel: nothing it must declare."""
    from core.gui.run import history
    from tests._fixtures import build_step_page, qt_app
    from tests._look_helpers import _settle
    from tests._runs import Clock
    qt_app()
    held = _controller_on(tmp_path, Clock(_at(9, 18, 0)))
    host = build_step_page()
    run = "20261001T090000-narrowing-round"
    history.write(tmp_path / "runs", {"id": run, "word": "Narrowing round", "started": _at(1, 9, 0),
                                      "ended": _at(1, 9, 30), "outcome": "finished", "place": list(_ROUND)})
    assert held.show_past(run, host), "the past view was not shown"
    _settle()
    assert host.results.currentWidget() is host.past_view
    host.past_view.back_button.click()
    _settle()
    assert host.results.currentWidget() is host.figures
    assert held.show_past(run, host)
    _settle()
    host._to_the_figures()
    _settle()
    assert host.results.currentWidget() is host.figures


def test_a_page_of_the_look_hosts_a_run_through_the_same_mixin(tmp_path):
    """What hosts a run is a mixin that stands first in a page's bases, declares no signal and has no constructor, so a
    page that is no panel takes it as a panel does: a page of the look, its column a stack it hands the page, joins the
    set of pages every run locks, is locked and given back by a real run with the figures going and coming through its
    own two seams, says its own lines, and leaves the set as it goes."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, Signal
    from PySide6.QtWidgets import QWidget
    from core.gui.panels.inference.step_page import StepPage
    from core.gui.panels.run_host import RunHost
    from core.gui.run.controller import LIVE_TEXT
    from core.gui.widgets.page import Page
    from tests._fixtures import build_step_page, page_lines, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    assert StepPage.__mro__[:2] == (StepPage, RunHost)
    assert "__init__" not in vars(RunHost) and RunHost.__bases__ == (object,)
    assert not any(isinstance(value, Signal) for value in vars(RunHost).values())
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(9, 18, 0)))
    host = build_step_page()
    assert host in RunHost._instances
    told = []
    host.results.set_small = told.append
    host.set_small(True)
    host.set_small(False)
    assert told == [True, False], "the stack handed to the page was not told its form"
    assert host.page.box.stretch(host.page.box.indexOf(host.results)) == 1, "the stack does not take the room"
    low, later = Page(), QWidget()
    low.set_small(True)
    later.set_small = told.append
    low.add_stack(later)
    assert told[-1] is True, "a stack handed to a low page was not told at once"
    low.deleteLater()
    said, gates, kept = page_lines(host), [], host.refresh_local_gates
    host.refresh_local_gates = lambda: (gates.append(1), kept())[1]
    stand_in = StandIn()
    start_run(host, stand_in, spec=RunSpec("Run", None, stop_button="Stop the run…", keeps_files=False))
    assert (host.results.currentWidget() is host.run_view, host.controls.isEnabled(),
            host.run_view.isAncestorOf(host.figure_stack)) == (True, False, True)
    assert host.is_running() and host.dispatch(StandIn()) is False
    assert said.lines == [("warning", LIVE_TEXT)], said.lines
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert (host.results.currentWidget() is host.figures, host.controls.isEnabled(),
            host.scroller.isAncestorOf(host.figure_stack)) == (True, True, True)
    assert gates == [1]
    for asked in (lambda: RunHost.own_line(host, "a line"), lambda: RunHost._figures_leaving(host),
                  lambda: RunHost._figures_back(host, host.figure_stack)):
        with pytest.raises(NotImplementedError):
            asked()
    host.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not shiboken6.isValid(host) and all(shiboken6.isValid(panel) for panel in RunHost._instances)


# The child of the test below: a fresh interpreter, for the scaling must be in force before the application exists. It
# dresses the application as the program does, and prints as one line of JSON what the parent asserts. Its first
# argument is a folder of its own.
_AT_A_DISPLAY_SCALING = r'''
import json, os, sys
from pathlib import Path
folder = Path(sys.argv[1])
import matplotlib
matplotlib.use("Agg")
from PySide6.QtCore import QPoint, QThreadPool
from PySide6.QtWidgets import QApplication
from core.gui import design, fonts, settings, style, theming
settings.use_ini_file(str(folder / "prism.ini"))
app = QApplication(["scaled"])
design.set_dark(False)
style.install(app)
fonts.load_app_font(app)
appearance = theming.Appearance(app)
appearance.set_mode("light")
from core.gui.run.controller import controller
from core.gui.run.model import RunSpec
from tests._fixtures import build_step_page, build_window, stand_in_list_page
from tests._runs import StandIn, turn_until
from tests._window_helpers import shown_off_screen

held = controller()
held.use_folder(folder / "runs")
window = build_window()
design.set_room((3400, 1380))
window.setMinimumSize(1, 1)
shown_off_screen(window, 1300, 820)
narrowing = window.part("inference").tsnpe_panel
checks = window.part("inference").validate_panel
inference = window.part("inference").infer_panel
rebuilt = build_step_page(window=window)


def settle():
    for _ in range(4):
        QApplication.sendPostedEvents()
        QApplication.processEvents()


def on(widget, x, y):
    found = window.childAt(QPoint(x, y))
    return found is widget or (found is not None and widget.isAncestorOf(found))


def measured(host):
    rows = []
    for width in (900, 901, 910, 920, 930, 934, 940, 1000, 1300):
        window.resize(width, 600)
        settle()
        page = host.results.currentWidget()
        at = page.mapTo(window, QPoint(0, page.height() // 2))
        left, right = at.x(), at.x() + page.width()
        rows.append({"width": width, "window": window.width(), "left": left, "right": right, "wide": page.width(),
                     "page_on_top": on(page, left, at.y()) and on(page, right - 1, at.y())})
    return rows


report = {"ratio": window.devicePixelRatioF()}
for name, host in (("rebuilt", rebuilt), ("checks", checks), ("listed", None), ("inference", inference),
                   ("narrowing", narrowing)):
    if host is rebuilt:
        window.go_to("inference", "training")
    if host is narrowing:
        window.resize(1300, 820)
        window.go_to("inference", "narrowing")
        settle()
        host.form.fold.set_open(True)
        host.form.rows["n_directions"].widget.setText("0")
        host.redraw()
        settle()
    if host is inference:
        window.resize(1300, 820)
        window.go_to("inference", "infer")
        settle()
        host.form.fold.set_open(True)
        host.form.rows["t_obs"].widget.setText("0")
        host.redraw()
        settle()
    if name in ("checks", "listed"):
        if name == "listed":
            host = build_step_page(stand_in_list_page(), window=window, step="checks")
        window.resize(1300, 820)
        window.go_to("inference", "checks")
        settle()
        if name == "checks":
            host.open_check("card_test")
            host.form.fold.set_open(True)
            host.form.rows["t_obs"].widget.setText("")
            host.redraw()
        else:
            host.open_detail()
        settle()
        report[f"{name}_beside"] = host.list_detail.beside()
    stand_in = StandIn()
    spec = RunSpec("Run", None, stop_button="Stop the run…", keeps_files=False)
    host.run_spec = lambda fn, *a, **k: spec
    assert host.dispatch(stand_in), "the run was not started"
    del host.run_spec
    turn_until(app, stand_in.started.is_set, 30)
    report[name] = measured(host)
    stand_in.release()
    turn_until(app, lambda: not held.is_live(), 30)
    if name in ("checks", "listed"):
        report[f"{name}_after"] = []
        for width in (900, 1300):
            window.resize(width, 600)
            settle()
            report[f"{name}_after"].append([width, host.list_detail.beside(), host.scroller.widget().width(),
                                            host.scroller.viewport().width()])
print(json.dumps(report), file=sys.__stdout__, flush=True)
QThreadPool.globalInstance().waitForDone(10000)
'''


def test_nothing_of_the_run_page_is_hidden_at_150_percent_display_scaling(tmp_path):
    """The same measure at one and a half times the display's scaling, in a process of its own, for a process has one
    scaling, set before its application exists: on a page whose stack takes the form's place, on a list whose detail
    stood beside it as the run began, the Checks list with the calibration's page open and the stand-in list, on
    Inference with its fold open and a field in error, and last on the Narrowing round, the same. The window is told the
    width in its own pixels, which the scaling does not change."""
    import json
    import os
    import subprocess
    import sys
    environment = {**os.environ, "QT_SCALE_FACTOR": "1.5", "QT_QPA_PLATFORM": "offscreen", "CUDA_VISIBLE_DEVICES": "-1",
                   "KMP_DUPLICATE_LIB_OK": "TRUE", "PRISM_ARTIFACTS": str(tmp_path / "Artifacts")}
    environment.pop("PRISM_VRAM_CEILING_GIB", None)
    (tmp_path / "Artifacts").mkdir()
    child = subprocess.run([sys.executable, "-c", _AT_A_DISPLAY_SCALING, str(tmp_path)], cwd=REPO, env=environment,
                           capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert child.returncode == 0, child.stderr[-2000:]
    report = json.loads(child.stdout.splitlines()[-1])
    assert report["ratio"] == 1.5, "the scaling was not in force"
    assert len(report["rebuilt"]) == len(report["checks"]) == len(report["listed"]) == len(report["inference"]) == len(
        report["narrowing"]) == 9, "a leg measured nothing"
    for name in ("checks", "listed"):
        assert report[f"{name}_beside"], (name, "the list's detail did not stand beside it as the run began")
        after = report[f"{name}_after"]
        assert [beside for _width, beside, _wide, _shows in after] == [False, True], (
            name, "after the run the detail did not stand in the list's place, then beside it", after)
        for width, _beside, wide, shows in after:
            assert wide <= shows, (name, "after the run the list's page is wider than what shows it", width, wide, shows)
    for name in ("rebuilt", "checks", "listed", "inference", "narrowing"):
        for row in report[name]:
            assert row["window"] == row["width"], (name, row)
            assert row["right"] <= row["window"], (name, "the run's page is cut", row)
            assert row["page_on_top"], (name, "something else stands at an edge", row)


@pytest.mark.parametrize("factor, screen", [(1.0, (1000, 700)), (1.0, (853, 480)), (1.5, (1280, 720))],
                         ids=["a screen that holds the table's size", "a screen smaller than it", "text 1.5"])
def test_nothing_of_the_run_page_is_hidden_after_a_move_to_another_screen(factor, screen, tmp_path):
    """Moved to another screen with a run live and made as small as that screen lets it, the window still has the run's
    page of the Narrowing round whole inside it with nothing drawn over it: the least size follows the screen, and that
    rule holds at the least size, wherever the window stands."""
    from PySide6.QtCore import QRect
    from core.gui import design
    from core.gui.run.controller import controller
    from tests._fixtures import qt_app
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import StandIn, start_run, turn_until
    app = qt_app()
    with text_size(factor), _the_look(False):
        window, host, _opening, _least = _in_the_look_at(_LARGE_SCREEN, tmp_path, _ROUND)
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training(stop_button="Stop the run…", place=_ROUND))
        window._screen_moved(SimpleNamespace(availableGeometry=lambda: QRect(0, 0, *screen)))
        least = window.minimumWidth(), window.minimumHeight()
        assert least == design.window_sizes((screen[0] - 40, screen[1] - 60))[1], least
        window.resize(*least)
        _settle()
        assert (window.width(), window.height()) == least
        _the_two_share_the_width(window, host, (factor, screen))
        stand_in.release()
        turn_until(app, lambda: not controller().is_live())


# ══ a chain of loads ══
def _a_load(host, stand_in, said=None, n=0, on_result=None):
    """A link of a chain of loads: the stand-in run started through ``host``'s own ``dispatch`` as a load, which keeps
    no file, leaves nothing to acknowledge and stops without asking; the link answers what the dispatch answers. With
    ``said``, the link notes as it starts which link it is and whether a run is live then."""
    from core.gui.run.controller import controller
    spec = RunSpec("Prior load", None, stop_button="Stop loading", loads_only=True, keeps_files=False, stop_asks=False)

    def link() -> bool:
        if said is not None:
            said.append(("link", n, controller().is_live()))
        host.run_spec = lambda fn, *args, **kwargs: spec
        try:
            return host.dispatch(stand_in, on_result=on_result)
        finally:
            del host.run_spec
    return link


def _heard(chain) -> list:
    """What a chain says as it ends, in order: "finished", or why it stopped."""
    heard = []
    chain.finished.connect(lambda: heard.append("finished"))
    chain.stopped.connect(heard.append)
    return heard


def _turns(app, rounds=3) -> None:
    """A few rounds of the event loop's zero-time timers."""
    from PySide6.QtCore import QTimer
    from tests._runs import turn_until
    for _ in range(rounds):
        done = []
        QTimer.singleShot(0, lambda: done.append(True))
        turn_until(app, lambda: bool(done))


def test_a_chain_goes_on_only_when_its_load_has_finished(tmp_path):
    """Three loads, each started only once the run of the one before has ended having returned its record: a turn of
    the event loop after that end has been said and its page has heard it, never inside it, with no run live as it
    starts. The chain says it finished, once, a turn after the last end, and hears no run after it: a load started
    afterwards on the same page starts no link."""
    from core.gui.load_chain import LoadChain
    from core.gui.run.controller import controller
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    host = build_run_host()
    said, loaded = [], []
    over = host._run_over
    host._run_over = lambda status: (said.append(("page", status.outcome)), over(status))[1]

    def ended(status) -> None:
        said.append(("ended", status.outcome, held.is_live()))

    from PySide6.QtCore import SIGNAL
    hearing = held.receivers(SIGNAL("run_ended(PyObject)"))
    held.run_ended.connect(ended)
    try:
        stand_ins = [StandIn(word="Prior load") for _ in range(3)]
        for n, stand_in in enumerate(stand_ins):
            stand_in.release(f"record {n}")
        chain = LoadChain(host)
        heard = _heard(chain)
        chain.start([_a_load(host, stand_in, said, n, loaded.append) for n, stand_in in enumerate(stand_ins)])
        assert said == [("link", 0, False)] and chain.is_going() and heard == []
        turn_until(app, lambda: not chain.is_going())
        assert heard == [], "the chain said its end before a turn had passed"
        _turns(app)
        assert said == [("link", 0, False), ("ended", "finished", False), ("page", "finished"),
                        ("link", 1, False), ("ended", "finished", False), ("page", "finished"),
                        ("link", 2, False), ("ended", "finished", False), ("page", "finished")], said
        assert (heard, loaded, chain.why) == (["finished"], ["record 0", "record 1", "record 2"], ""), heard
        assert held.receivers(SIGNAL("run_ended(PyObject)")) == hearing + 1, "a chain that ended still hears the runs"
        again = StandIn(word="Prior load")
        again.release()
        start_run(host, again, spec=RunSpec("Prior load", None, loads_only=True, keeps_files=False, stop_asks=False))
        turn_until(app, lambda: not controller().is_live())
        _turns(app)
        assert len(said) == 11 and heard == ["finished"], "a chain that had ended heard another run"
        with pytest.raises(RuntimeError):
            chain.start([])
    finally:
        held.run_ended.disconnect(ended)


@pytest.mark.parametrize("ending", ["refused", "failed", "stopped", "not started"])
def test_a_chain_ends_at_a_refusal_a_failure_or_a_stop_and_keeps_what_it_loaded(ending, tmp_path):
    """The second of three loads refused before it began, failed, stopped, or starting no run: the chain stops there and
    says why, the third link never runs, what the first returned stays where its page put it, and no panel is left
    locked."""
    from core.gui.load_chain import LoadChain
    from core.gui.panels.run_host import RunHost
    from core.refusals import Refusal
    from tests._dialogs import forget_asked
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    host = build_run_host()
    first, second, third = (StandIn(word="Prior load") for _ in range(3))
    first.release("record 0")
    said, loaded = [], []
    links = [_a_load(host, first, said, 0, loaded.append), _a_load(host, second, said, 1, loaded.append),
             _a_load(host, third, said, 2, loaded.append)]
    if ending == "not started":
        links[1] = lambda: (said.append(("link", 1, held.is_live())), False)[1]
    forget_asked()
    chain = LoadChain(host)
    heard = _heard(chain)
    chain.start(links)
    if ending != "not started":
        turn_until(app, second.started.is_set)
        if ending == "refused":
            second.fail(Refusal("The prior cannot be loaded here.", field="prior"))
        elif ending == "failed":
            second.fail(OSError("prior.pt cannot be read"))
        else:
            held.request_stop()
    turn_until(app, lambda: not chain.is_going() and not held.is_live())
    _turns(app)
    assert heard == [ending], heard
    assert [entry[1] for entry in said] == [0, 1] and third.calls == [] and loaded == ["record 0"], said
    assert all(panel.controls.isEnabled() for panel in RunHost._instances if hasattr(panel, "controls")), (
        "a panel was left locked")


def test_a_chain_pressed_while_a_run_is_live_says_so(tmp_path):
    """A chain whose first load would start while a run is live starts nothing: the page says a run is live, the chain
    says its link did not start, and the live run goes on."""
    from core.gui.load_chain import NOT_STARTED, LoadChain
    from core.gui.step_facts import LIVE_TEXT
    from tests._fixtures import build_run_host, page_lines, qt_app
    from tests._runs import Clock, StandIn, running
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    host = build_run_host()
    lines = page_lines(host)
    load = StandIn(word="Prior load")
    with running(build_run_host()) as live:
        chain = LoadChain(host)
        heard = _heard(chain)
        chain.start([_a_load(host, load)])
        _turns(app)
        assert (heard, load.calls, held.is_live()) == ([NOT_STARTED], [], True), heard
        assert lines.lines == [("warning", LIVE_TEXT)], lines.lines
        assert not live.stopped.is_set()


def test_a_chain_under_an_end_waiting_to_be_seen_goes_through(tmp_path):
    """An end nobody has seen stands as the chain starts: every load still goes, the chain finishes, and the same end
    waits to be seen after it."""
    from core.gui.load_chain import LoadChain
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    host = build_run_host()
    check = StandIn(word="Check")
    check.release()
    start_run(build_run_host(), check, spec=RunSpec("Check", ("inference", "checks"), stop_button="Stop…"))
    turn_until(app, lambda: not held.is_live())
    waiting = held.status
    assert waiting.unacknowledged_end and waiting.run is not None
    stand_ins = [StandIn(word="Prior load") for _ in range(3)]
    for stand_in in stand_ins:
        stand_in.release()
    chain = LoadChain(host)
    heard = _heard(chain)
    chain.start([_a_load(host, stand_in) for stand_in in stand_ins])
    turn_until(app, lambda: not chain.is_going())
    _turns(app)
    assert heard == ["finished"] and all(len(stand_in.calls) == 1 for stand_in in stand_ins)
    assert held.status.unacknowledged_end and held.status.run == waiting.run, held.status
    held.acknowledge(waiting.run)


def test_a_chain_says_its_end_while_a_refusals_box_stands_open(tmp_path, monkeypatch):
    """A load refused before it began: its page tells the refusal in a box after the run's end has been said, and the
    chain says it stopped while that box stands open, its loop turning, so that nothing waits on the box's answer."""
    from PySide6.QtWidgets import QApplication
    from core.gui.load_chain import REFUSED, LoadChain
    from core.refusals import Refusal
    from tests._dialogs import hold_open
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    host = build_run_host()
    seen, under_the_box = [], []
    hold_open(monkeypatch, seen)
    load = StandIn(word="Prior load")
    load.fail(Refusal("The prior cannot be loaded here.", field="prior"))
    chain = LoadChain(host)
    chain.stopped.connect(lambda why: under_the_box.append((why, QApplication.activeModalWidget() is not None)))
    chain.start([_a_load(host, load)])
    turn_until(app, lambda: bool(seen) and not held.is_live())
    assert under_the_box == [(REFUSED, True)], under_the_box


def test_a_chain_stopped_in_the_turn_it_ended_says_the_stop_and_never_that_it_finished(tmp_path):
    """A chain that has ended, its end not yet said, stopped in that very turn, as a close or Windows' end of a session
    stops it: it says the stop and never that it finished, so that nothing its end would start starts."""
    from core.gui.load_chain import CLOSED, LoadChain
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock
    app = qt_app()
    _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    chain = LoadChain(build_run_host())
    heard = _heard(chain)
    chain.start([])                                      # no link: ended at once, its end said a turn later
    assert (chain.is_going(), chain.why) == (False, "")
    chain.stop()
    _turns(app)
    assert (heard, chain.why) == ([CLOSED], CLOSED), heard


def test_a_chain_whose_first_link_raises_ends_and_raises(tmp_path):
    """A link that raises as it starts ends the chain, which says so a turn later, and the error goes on to its caller,
    where every error goes: no chain is left going and no run is live."""
    from core.gui.load_chain import RAISED, LoadChain
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 4)))
    chain = LoadChain(build_run_host())
    heard = _heard(chain)

    def raises() -> bool:
        raise RuntimeError("the page could not be read")

    with pytest.raises(RuntimeError, match="the page could not be read"):
        chain.start([raises, lambda: True])
    _turns(app)
    assert (heard, chain.is_going(), held.is_live()) == ([RAISED], False, False), heard


def _kept_many(store, count=12):
    """``count`` kept trainings in ``store``, each that can be resumed (its set whole, its code, constants and libraries
    this process's, its prior in Records): the first named with a name of more than sixty characters, each made from a
    bounds file of a long path. Their ids."""
    from types import SimpleNamespace
    from core.artifacts import write_fit_manifest
    from core.SBI import fit_state
    from tests._fixtures import _fit_body, _nad_cfg, _prior_artifact, write_simulation_set
    prior, made = _prior_artifact(store, _nad_cfg(), name="retrain_prior").id, []
    for at in range(count):
        folder = write_simulation_set(store.kind_dir("simulation"), {"kept": at}, 4, complete=True)
        identity = {"simulation": {"kept": at}, "batches": 4, "settings": {}, "code": fit_state.loaded_code(),
                    "constants": fit_state.constants(), "libraries": fit_state.libraries(), "network": "0" * 16}
        body = {**_fit_body(passes=at + 1, posterior_name=_LONG_NAME if at == 0 else f"retrain_{at}",
                            identity=identity), "region": None}
        cfg = SimpleNamespace(model="NADROWSKI", sources={"bounds": _LONG_BOUNDS})
        path = store.new_fit_dir()
        path.mkdir(parents=True)
        made.append(write_fit_manifest(path, body=body, cfg=cfg, config={"model": "NADROWSKI", "chi_mode": True},
                                       parents={"prior": prior, "simulation": folder.name,
                                                "parent_posterior": "20261002T120000",
                                                "observation": "20261002T130000"}).id)
    return made


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_the_list_of_kept_trainings_fits_its_column_at_the_windows_least_size(factor, tmp_path, monkeypatch, store):
    """The Training step listing twelve kept trainings, one named with more than sixty characters, at the window's least
    size, at the ordinary text size and at one and a half times it: no row or sentence is wider than the step's column, each wrapping inside a long name or path
    where it must, and each as tall as its lines; the step asks for no more width than without the list; the Tab key,
    from the heading's last button, reaches each "Resume" and "Delete", and each comes whole into the body's view, the
    last row's among them; and with a run live from that page, the run's page fits its column as it does on every
    page."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget
    from core.gui import design
    from tests._fixtures import build_window, qt_app
    from tests._look_helpers import _settle, _the_look, text_size
    from tests._runs import Clock, StandIn, start_run, turn_until
    from tests._window_helpers import in_front, shown_off_screen
    app = qt_app()
    with text_size(factor), _the_look(False):
        held = _controller_on(tmp_path, Clock(_at(9, 18, 0)))
        window = build_window()
        design.set_room((3400, 1380))                          # what this computer's screen offers the window
        window.setMinimumSize(1, 1)
        opening, least = (design.scaled(1300), design.scaled(820)), (design.scaled(900), design.scaled(600))
        shown_off_screen(window, *opening)
        window.go_to("inference", "training")
        host = window.part("inference").posterior_panel
        window.resize(*least)
        _settle()
        without = host.minimumSizeHint().width()
        # At the ordinary text size the step's own body stands wider than its column at this size (its form asks for
        # more), so the list is held to the column, or to what stands above it where that is wider, both read BEFORE
        # the list is drawn: a list that widened the body would widen what stands above it too.
        column, body = host.results, host.scroller.widget()
        wide = max(column.width(), host.in_use.mapTo(column, QPoint(host.in_use.width(), 0)).x())
        body_without = body.width()
        ids = _kept_many(store)
        host.foot.check_again.click()
        _settle()
        rows = host._kept_rows
        assert [offer.kept for offer, _parts in rows] and set(ids) == {offer.kept for offer, _parts in rows}
        out = [(type(part).__name__, part.mapTo(column, QPoint(0, 0)).x(), part.width())
               for part in [host.kept_block] + host.kept_block.findChildren(QWidget) if part.isVisibleTo(host)]
        out = [(name, x, x + width) for name, x, width in out if x < 0 or x + width > wide]
        assert out == [], ("parts of the list stand outside the step's column", wide, out[:8])
        assert body.width() <= body_without, ("the list widens the step's body", body_without, body.width())
        low = [(label.text()[:40], label.height(), label.heightForWidth(label.width()))
               for label in host.kept_block.findChildren(QLabel) if label.isVisibleTo(host)
               and label.hasHeightForWidth() and label.height() < label.heightForWidth(label.width())]
        assert low == [], ("lines of the list lower than their words", low)
        assert host.minimumSizeHint().width() <= without, ("the list widens the step", without,
                                                          host.minimumSizeHint().width())
        buttons = [part for _offer, parts in rows for part in (parts["resume"], parts["delete"])
                   if part.isVisibleTo(host)]
        assert rows[-1][1]["delete"] in buttons
        view, seen = host.scroller.viewport(), []
        with in_front(window):
            host.head.findChildren(QPushButton)[-1].setFocus(Qt.TabFocusReason)
            for _ in range(200):
                QTest.keyClick(QApplication.focusWidget(), Qt.Key_Tab)
                _settle()
                now = QApplication.focusWidget()
                if now in buttons and now not in seen:
                    seen.append(now)
                    top = now.mapTo(view, QPoint(0, 0)).y()
                    assert 0 <= top and top + now.height() <= view.height(), (
                        "a button the Tab key reached is not whole in view", now.text(), top, view.height())
                if len(seen) == len(buttons):
                    break
        assert seen == buttons, ("the Tab key does not reach each Resume and Delete in order", len(seen), len(buttons))
        stand_in = StandIn()
        start_run(host, stand_in, spec=_training(stop_button="Stop training…"))
        _settle()
        _in_its_column(host.run_view, column, "a training's run started from the step that lists the kept trainings")
        stand_in.release()
        turn_until(app, lambda: not held.is_live())



@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_the_ring_on_a_runs_failure_message_stands_clear_of_its_words(dark, factor, tmp_path):
    """The failure's message quoted on a run's page takes the keyboard, and the ring, which takes the colour of the
    words, stands round it: the words stand inside its edge by the room the ring keeps outside it, on every side, so the
    ring never touches them, in both themes and at both text sizes, and so does the same block drawn alone."""
    from PySide6.QtGui import QColor
    from core.gui import design
    from tests._fixtures import build_run_host, qt_app
    from tests._look_helpers import _gone, _the_look, text_size
    from tests._runs import Clock, StandIn, start_run, turn_until
    room = design.SIZE["focus_ring"] + design.SIZE["focus_gap"]
    app = qt_app()
    with text_size(factor), _the_look(dark):
        held = _controller_on(tmp_path, Clock(_at(8, 19, 2, 11)))
        host, stand_in = build_run_host(), StandIn()
        view = host.run_view
        start_run(host, stand_in, spec=_training())
        stand_in.fail(RuntimeError("CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be "
                                   "asynchronously reported at some other API call"))
        turn_until(app, lambda: not held.is_live())
        message = view.failure_message
        assert message.isVisibleTo(view) and message.text().startswith("CUDA error"), message.text()
        quoted = type(message)()
        quoted.setText(message.text())
        for block in (message, quoted):
            margins = block.contentsMargins()
            assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (room,) * 4, block
        paper = design.hex_colour("paper").upper()
        for block in (quoted,):                             # drawn alone, as the run's page draws its own
            block.setFont(message.font())
            block.resize(design.scaled(600), block.heightForWidth(design.scaled(600)))
            image = block.grab().toImage()
            inked = [(x, y) for y in range(image.height()) for x in range(image.width())
                     if QColor(image.pixel(x, y)).name().upper() != paper]
            assert inked, "nothing of the words was drawn"
            assert (min(x for x, _ in inked) >= room and min(y for _, y in inked) >= room
                    and max(y for _, y in inked) < image.height() - room + 1), (
                "the words stand where the ring is drawn", min(x for x, _ in inked), min(y for _, y in inked))
            _gone(block)


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_a_selectable_block_asks_the_height_of_its_words_and_their_room(factor):
    """A selectable block of lines asks as much width as its widest line with the ring's room at both sides, and so,
    for its least height, the height of its words at that width with the room above and below: a message that stands
    on one line asks one line, not two."""
    from core.gui import design, fonts
    from core.gui.run.view import _Lines
    from tests._fixtures import qt_app
    from tests._look_helpers import _gone, text_size
    qt_app()
    with text_size(factor):
        block = _Lines()
        block.setFont(fonts.fixed())
        block.setText("CUDA error: an illegal memory access was encountered")
        margins = block.contentsMargins()
        one = block.heightForWidth(design.scaled(4000))
        assert one < 2 * block.fontMetrics().lineSpacing() + margins.top() + margins.bottom(), one
        assert (block.minimumSizeHint().height(), block.sizeHint().height()) == (one, one), (
            block.minimumSizeHint().height(), one, block.sizeHint().width())
        _gone(block)


# ── the comparison of a training's unusable driven recordings with the audit ──
#: The audit a training is handed as it starts, as its page hands it: the record's id, its share and its batches.
_AUDIT = {"id": "20261002T081500", "fraction": 0.379, "batches": 100}


def _compared(word="Training", *, audit=_AUDIT, cadence=50, simulation_set=True) -> RunSpec:
    """A training, or a narrowing round, handed the audit ``audit`` and its prior, its simulation set kept every
    ``cadence`` batches (0: not kept)."""
    return _training(word, simulation_set=simulation_set,
                     facts={"model": "NADROWSKI", "observation": "chi", "narrowed": word != "Training",
                            "network": (256, 10), "memory_limit": 6.0, "cadence": cadence, "audit": audit,
                            "prior": "20261001T222935", "prior_words": "the prior retrain_prior"})


def _row_and_messages(run) -> tuple:
    """The health table's row of the unusable driven recordings, and every message, as their words."""
    row = next(row for row in run.health() if row.measure == "Unusable driven recordings")
    return (row.now, row.state), [(message.kind, message.sentence) for message in run.messages()]


def test_the_run_keeps_the_first_masked_record_with_its_scope():
    """A training keeps the first total of unusable driven recordings it says, its counts, its batches and its scope
    read whole, a scope that holds a semicolon of its own among them; a later total changes nothing. A round's first
    that counted none is nought of nought over nought batches."""
    from core.gui.run.model import Masked
    from tests._runs import SCOPE_PROCESS, SCOPE_WHOLE, masked_line, masked_none, scope_part
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_compared(), clock=clock)
    assert (run.masked(), run.comparison()) == (None, None)
    _feed(run, masked_line(1201, 3000, 3, scope_part(90)), masked_line(5, 3000, 3, SCOPE_WHOLE))
    assert run.masked() == Masked(1201, 3000, 3, scope_part(90), 31.2, 48.9, 40.0), run.masked()
    assert ";" in run.masked().scope and run.comparison().state == "Not compared"
    assert (run.masked().low, run.masked().high, run.masked().median) == (31.2, 48.9, 40.0), "the share by batch"
    round_ = RunModel(_compared("Narrowing round"), clock=clock)
    _feed(round_, masked_none(SCOPE_PROCESS), masked_line(1201, 3000, 3, SCOPE_WHOLE))
    assert round_.masked() == Masked(0, 0, 0, SCOPE_PROCESS)


def test_the_comparison_is_made_only_for_a_training_or_a_round(tmp_path):
    """STANDING. Only a training or a narrowing round keeps a total of unusable driven recordings, compares it with the
    audit and draws a "Training health" table: a check's lines, a calibration's counted by the row that counts a
    training's simulation among them, make none, and its run's page shows no such table."""
    from core.gui.panels.inference import check_forms
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import CALIBRATION_LINES, SCOPE_WHOLE, Clock, StandIn, masked_line, start_run, turn_until
    clock = _Clock(_at(8, 19, 2, 11))
    line = masked_line(1201, 3000, 3, SCOPE_WHOLE)
    for spec in (check_forms.check_spec("calibration", sizes={}), check_forms.check_spec("timing", sizes={}),
                 check_forms.check_spec("card_test", sizes={}), RunSpec("Inference", ("inference", "infer"))):
        run = RunModel(spec, clock=clock)
        run.rows([_frame(3, 10)])
        _feed(run, line)
        assert (run.masked(), run.comparison(), run.health(), run.needs_you()) == (None, None, (), None), spec.name
    for word in ("Training", "Narrowing round"):
        run = RunModel(_compared(word), clock=clock)
        _feed(run, line)
        assert run.masked() is not None and run.health(), word
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 0)))
    host, stand_in = build_run_host(), StandIn(word="Check")
    start_run(host, stand_in, spec=check_forms.check_spec("calibration", sizes={}))
    assert stand_in.started.wait(5)
    stand_in.row(SIMULATION_ROW, 3, 10)
    for said in (*CALIBRATION_LINES[1:], line):
        stand_in.say(said)
    turn_until(app, lambda: held.model.stage == "Saving")
    assert held.model.health() == () and host.run_view.health_head.isHidden() and host.run_view.health.isHidden()
    stand_in.release(None)
    turn_until(app, lambda: not held.is_live(), 10.0)


#: Each band of the comparison, at the audit's 37.9 %: the unusable of 1,000 driven recordings counted over 3 batches,
#: and the scope; the row's words and its state; and the one message, as its kind and its words.
_BANDS = {
    "within 3 points": (401, "every committed batch of the simulation cache", _AUDIT,
                        ("40.1 %. The audit read 37.9 %; within 3 points is fine.", "Fine"), []),
    "above 3, at most 5": (417, "every committed batch of the simulation cache", _AUDIT,
                           ("41.7 %. The audit read 37.9 %; they differ by 3.8 points; up to 5 is a reason to look "
                            "closer.", "Look closer"),
                           [("warn", "The simulation set and the audit differ by 3.8 points. Look closer before leaving "
                                     "the fit to run: step 4, Checks, shows the per-batch figures of both.")]),
    "above 5": (450, "every committed batch of the simulation cache", _AUDIT,
                ("45.0 %. The audit read 37.9 %; they differ by 7.1 points; beyond 5 the advice is to stop.", "Failed"),
                [("warn", "The advice is to stop the fit and find out why. The fit is saved after every epoch, so a "
                          "stop keeps it and loses at most the epoch in progress; the training can be resumed later.")]),
    "no audit": (401, "every committed batch of the simulation cache", None,
                 ("There is no audit of the prior retrain_prior to compare with. The simulation set holds 40.1 % unusable "
                  "driven recordings. Run the audit in step 4, Checks, when this run has ended.",
                  "Waiting for the audit"),
                 [("warn", "There is no audit of the prior retrain_prior to compare with. The simulation set holds 40.1 % "
                           "unusable driven recordings. Run the audit in step 4, Checks, when this run has ended.")]),
    "part of the set": (401, "only the batches this process generated; the cache's first 90 batches were committed "
                             "without per-batch counts", _AUDIT,
                        ("Not compared: the count covers 3 batches, not the whole simulation set; the first 90 were "
                         "saved without their counts.", "Not compared"),
                        [("warn", "Not compared: the count covers 3 batches, not the whole simulation set; the first "
                                  "90 were saved without their counts.")]),
}


@pytest.mark.parametrize("band", list(_BANDS))
def test_the_health_row_reads_the_checks_word_in_each_band(band):
    """The row of the unusable driven recordings reads as the comparison with the audit does in each band: its
    sentence beside the measure, "Fine" where the check reads "Passed" and the check's own word elsewhere, and one
    "Attention" message in the comparison's words in every band but the first, saying no count of its own. Only the
    band beyond 5 points asks for someone."""
    from tests._runs import masked_line
    unusable, scope, audit, row, messages = _BANDS[band]
    run = RunModel(_compared(audit=audit), clock=_Clock(_at(8, 19, 2, 11)))
    _feed(run, masked_line(unusable, 1000, 3, scope))
    assert _row_and_messages(run) == (row, messages), _row_and_messages(run)
    assert all(message.count_said for message in run.messages())
    assert run.needs_you() == ("The comparison with the audit needs an answer." if band == "above 5" else None)


def test_the_advice_to_stop_says_what_a_stop_keeps():
    """Beyond 5 points the advice to stop says what a stop keeps: the fit, saved after every epoch, when the simulation
    set is kept; the simulations and the fit lost when it is not."""
    from core.gui.check_readings import STOP_KEPT_MESSAGE, STOP_NOT_KEPT_MESSAGE
    from tests._runs import SCOPE_PROCESS, SCOPE_WHOLE, masked_line
    for cadence, scope, said in ((50, SCOPE_WHOLE, STOP_KEPT_MESSAGE), (0, SCOPE_PROCESS, STOP_NOT_KEPT_MESSAGE)):
        run = RunModel(_compared(cadence=cadence), clock=_Clock(_at(8, 19, 2, 11)))
        _feed(run, masked_line(450, 1000, 3, scope))
        assert [message.sentence for message in run.messages()] == [said], cadence
    assert STOP_NOT_KEPT_MESSAGE.endswith("so a stop loses its simulations and its fit.")


def test_a_continued_training_that_simulates_nothing_is_still_compared():
    """A training continued on a set already complete simulates nothing and still says its total, of the whole set:
    it is compared, and its row reads as the comparison does."""
    from tests._runs import SCOPE_WHOLE, masked_line
    clock = _Clock(_at(8, 19, 2, 11))
    run = RunModel(_compared(), clock=clock)
    folder = r"C:\Users\J\PRISM\Artifacts\simulations\eda5c2a1e468"
    _feed(run, _LINES["budget"], f"[checkpoint] resuming at batch 10000/10000 from {folder} (rotation stored)",
          f"[checkpoint] complete: 10000 batches in {folder}. Safe to delete once the posterior is saved; keeping it "
          f"lets you retrain the flow without re-simulating.", masked_line(8_212_345, 20_480_000, 10000, SCOPE_WHOLE))
    assert run.batches_done() == 10000 and run.comparison().state == "Passed", run.comparison()
    assert _row_and_messages(run)[0] == ("40.1 %. The audit read 37.9 %; within 3 points is fine.", "Fine")


def test_the_comparison_reads_the_audit_that_counted_when_the_run_started(tmp_path, monkeypatch):
    """The comparison is made against the audit the run was handed as it started, the audit that counted then for the
    prior in use, as the Narrowing round page hands it: an audit written while the run is live is not read, and nothing
    of the store, the run history or a record is read while the run is live."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.check_lineage import CheckRow, RecordRead, counted_audit
    from tests._fixtures import _nad_cfg, build_run_host, build_window, check_results, qt_app, readings_of_a_run
    from tests._fixtures import write_diagnostic
    from tests._runs import SCOPE_WHOLE, Clock, StandIn, masked_line, start_run, turn_until
    from core import orchestrator
    record = RecordRead("f", {"id": "20261002T081500", "kind": "diagnostic",
                              "body": {"settings": {"num_runs": 100}, "results": {"masked_fraction": 0.379}}})
    rows = (CheckRow("audit", "Passed", "", None, record, (), ""),)
    assert counted_audit(rows) == _AUDIT and counted_audit((CheckRow("audit", "Not run yet", "", None, None, (), ""),)) \
        is None
    app = qt_app()
    window = build_window()
    page = window.part("inference").tsnpe_panel
    monkeypatch.setattr(page, "_pre_run_rows", lambda: rows)
    cfg = SimpleNamespace(model="NADROWSKI", observation_mode="chi", reparam_rotate=True)
    prior = SimpleNamespace(kind="prior", id="20261001T222935", name="retrain_prior")
    spec = page.run_spec(orchestrator.tsnpe_round, cfg, None, prior, None)
    assert (spec.facts["audit"], spec.facts["prior"], spec.facts["prior_words"]) == (
        _AUDIT, "20261001T222935", "the prior retrain_prior"), spec.facts
    store = ArtifactStore(tmp_path / "Artifacts")
    with use_store(store):
        held = _controller_on(tmp_path, Clock(_at(8, 12, 0)))
        stand_in = StandIn()
        start_run(build_run_host(), stand_in, spec=spec)
        assert stand_in.started.wait(5)
        # an audit written while the run is live, before the readings of a run are counted from
        write_diagnostic(store, _nad_cfg(chi_mode=True), diagnostic="probes", variant="mask",
                         parents={"prior": prior.id}, **check_results("audit", masked_fraction=0.45))
        calls = readings_of_a_run(monkeypatch)
        stand_in.say(masked_line(401, 1000, 3, SCOPE_WHOLE))
        turn_until(app, lambda: held.model.comparison() is not None)
        assert held.model.comparison().state == "Passed" and calls == [], calls
        stand_in.release()
        turn_until(app, lambda: not held.is_live(), 10.0)


@pytest.mark.parametrize("band", list(_BANDS))
def test_the_window_never_stops_a_fit_on_the_comparison(band, tmp_path, monkeypatch):
    """STANDING. In no band does the window stop a fit itself: no stop is asked of the run, and the run goes on to the
    end its own lines give it."""
    from core.gui.run.controller import RunController
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, masked_line, start_run, turn_until
    asked = []
    real = RunController.request_stop
    monkeypatch.setattr(RunController, "request_stop", lambda held, **kwargs: (asked.append(kwargs),
                                                                               real(held, **kwargs))[1])
    app = qt_app()
    unusable, scope, audit, _row, _messages = _BANDS[band]
    held = _controller_on(tmp_path, Clock(_at(8, 12, 0)))
    stand_in = StandIn()
    start_run(build_run_host(), stand_in, spec=_compared(audit=audit))
    assert stand_in.started.wait(5)
    stand_in.say(masked_line(unusable, 1000, 3, scope))
    turn_until(app, lambda: held.model.comparison() is not None)
    for _ in range(5):
        app.processEvents()
    assert held.is_live() and not held.status.stop_requested and asked == [], (band, asked)
    stand_in.release()
    turn_until(app, lambda: not held.is_live(), 10.0)
    assert held.status.outcome == "finished"


def test_above_five_points_the_run_needs_you_until_one_answer_is_chosen(tmp_path, windows_asked):
    """Beyond 5 points the run needs someone until one answer is chosen: under the health table its own stop, in its
    stop button's words, and "Keep training"; its status says why, the taskbar is flashed once, and "Keep training"
    lifts it, hides the two and is kept in its history with its moment. Within the other bands neither shows."""
    from dataclasses import replace
    from core.gui.run import history
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import SCOPE_WHOLE, Clock, StandIn, masked_line, start_run, turn_until
    app = qt_app()
    clock = Clock(_at(8, 12, 0))
    held = _controller_on(tmp_path, clock)
    host, stand_in = build_run_host(), StandIn()
    start_run(host, stand_in, spec=_compared())
    assert stand_in.started.wait(5)
    view = host.run_view
    stand_in.say(masked_line(401, 1000, 3, SCOPE_WHOLE))
    turn_until(app, lambda: held.model.comparison() is not None)
    assert held.status.needs_you is None and view.answers.isHidden()
    stand_in.release()
    turn_until(app, lambda: not held.is_live(), 10.0)
    windows_asked.clear()
    stand_in = StandIn()
    start_run(host, stand_in, spec=replace(_compared(), stop_button="Stop training…"))
    assert stand_in.started.wait(5)
    run = held.status.run
    stand_in.say(masked_line(450, 1000, 3, SCOPE_WHOLE))
    turn_until(app, lambda: held.status.needs_you is not None)
    assert held.status.needs_you == "The comparison with the audit needs an answer."
    assert not view.answers.isHidden() and [view.comparison_stop_button.text(), view.keep_training_button.text()] == [
        "Stop training…", "Keep training"]
    for _ in range(5):
        app.processEvents()
    assert [name for name, _args, _thread in windows_asked].count("flash") == 1, windows_asked
    clock.advance(60)
    view.keep_training_button.click()
    turn_until(app, lambda: held.status.needs_you is None)
    assert view.answers.isHidden() and held.is_live(), "the answer stopped the fit"
    entry = history.read(tmp_path / "runs" / f"{run}.json")["health"]["comparison"]
    assert entry["kept_training"] == _at(8, 12, 1).isoformat() and entry["accepted"] is None, entry
    assert (entry["state"], entry["audit"], entry["audit_fraction"], entry["unusable"], entry["total"]) == (
        "Failed", _AUDIT["id"], _AUDIT["fraction"], 450, 1000), entry
    assert (entry["batch_median"], entry["batch_low"], entry["batch_high"]) == (40.0, 31.2, 48.9), entry
    assert tuple(entry) == history.COMPARISON_FIELDS
    stand_in.release()
    turn_until(app, lambda: not held.is_live(), 10.0)


def test_the_comparison_asks_for_no_one_while_its_run_stops(tmp_path):
    """With the comparison beyond its last band unanswered, a stop asked lifts what the run asks of someone while it
    stops: the status, which the rail's foot and Home read, says no "needs you", and the two answers under the health
    table go."""
    from dataclasses import replace
    from core.gui.run import ends
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import SCOPE_WHOLE, Clock, StandIn, masked_line, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 0)))
    host, stand_in = build_run_host(), StandIn(takes_stops=False)
    start_run(host, stand_in, spec=replace(_compared(), stop_button="Stop training…"))
    assert stand_in.started.wait(5)
    stand_in.say(masked_line(450, 1000, 3, SCOPE_WHOLE))
    turn_until(app, lambda: held.status.needs_you is not None)
    assert "needs you" in ends.foot(held.status, held.now())[1]
    held.request_stop()
    turn_until(app, lambda: held.status.state == "stopping")
    assert held.status.needs_you is None and "needs you" not in ends.foot(held.status, held.now())[1]
    assert host.run_view.answers.isHidden()
    stand_in.release()
    turn_until(app, lambda: not held.is_live(), 10.0)


def test_a_check_that_keeps_nothing_says_nothing_of_a_saved_network(tmp_path):
    """The end of a timing's fit, which its epoch limit ends, says the epochs it ran and nothing of a saved network: a
    check that keeps nothing kept none."""
    from core.gui.panels.inference import check_forms
    from tests._fixtures import build_run_host, qt_app
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    held = _controller_on(tmp_path, Clock(_at(8, 12, 0)))
    spec = check_forms.check_spec("timing", sizes={"num_runs": 20, "epochs": 10, "run_size_cap": 0,
                                                   "network": [[256, 10]]}, facts={"network": (256, 10)})
    stand_in = StandIn(word="Check")
    start_run(build_run_host(), stand_in, spec=spec)
    assert stand_in.started.wait(5)
    for epoch in range(1, 11):
        stand_in.say(_epoch(epoch, took=7.4))
    turn_until(app, lambda: len(held.model.epochs()) == 10)
    assert held.model.fit_ended_by() == "limit"
    stand_in.release(None)
    turn_until(app, lambda: not held.is_live(), 10.0)
    said = held.status.sentence
    assert said.endswith("The fit ran 10 epochs.") and "saved network" not in said, said


def _past(tmp_path, run, line, **record) -> RunModel:
    """The past view's model of the run ``run``, its history ``record`` and its text the one ``line``."""
    from tests._fixtures import build_run_host, write_history
    from tests._runs import Clock
    held = _controller_on(tmp_path, Clock(_at(8, 12, 0)))
    folder = tmp_path / "runs"
    write_history(folder, id=run, started=_at(2, 8, 10), ended=_at(2, 9, 0), outcome="finished", **record)
    (folder / f"{run}.txt").write_text(f"2026-10-02 09:10:00 info {line}\n", encoding="utf-8")
    host = build_run_host()
    assert held.show_past(run, host)
    return host.past_view._model


def test_the_past_view_reads_the_comparison_and_what_is_kept_from_the_history(tmp_path):
    """A run drawn again from its two files reads what its history kept: a check that keeps nothing says nothing of a
    training not kept; a training whose history kept no comparison with the audit, written before runs kept one, says
    its total not compared, as it did, and asks for no audit; and one whose history keeps an accepted difference reads
    it accepted, as Checks reads it."""
    from core.gui.panels.inference import check_forms
    from tests._runs import SCOPE_WHOLE, masked_line
    stages = [[stage.name, list(stage.begins), stage.counts] for stage in _TRAINING]
    timing = _past(tmp_path, "20261002T081000-check", _LINES["fit_not_kept"], word="Check",
                   stages=[[stage.name, list(stage.begins), stage.counts] for stage in check_forms.TIMING_STAGES],
                   check={"key": "timing", "sizes": {}, "seconds": 90.0, "stages": {}, "result": {}})
    assert timing.messages() == ()
    older = _past(tmp_path, "20261002T081000-training", masked_line(401, 1000, 3, SCOPE_WHOLE), word="Training",
                  stages=stages, health={"failed": 0, "simulated": 1000})
    assert _row_and_messages(older) == (("40.1 %", "Not compared"), [])
    compared = {"unusable": 417, "total": 1000, "scope": SCOPE_WHOLE, "batches": 3, "audit": _AUDIT["id"],
                "audit_fraction": _AUDIT["fraction"], "difference": 3.8, "state": "Look closer",
                "accepted": {"at": "2026-10-03T09:14:00-07:00", "audit": _AUDIT["id"], "difference": 3.8},
                "kept_training": None}
    accepted = _past(tmp_path, "20261002T091000-training", masked_line(417, 1000, 3, SCOPE_WHOLE), word="Training",
                     stages=stages, simulation_set={"folder": "eda5c2a1e468"},
                     health={"failed": 0, "simulated": 1000, "comparison": compared})
    (now, state), messages = _row_and_messages(accepted)
    assert state == "Fine" and "A difference of 3.8 points was accepted on" in now and messages == [], (now, state)


# ── an averaged training on sets of recordings ──
def _sets(members=3, **changed) -> RunSpec:
    """An averaged training of ``members`` trainings as the Training step hands it to its run: its page's own spec,
    each training up to six hours and a thousand passes."""
    from core.gui.panels.inference.base import set_training_spec
    return set_training_spec("Training", ("inference", "training"), "dev_avg", "Stop training…", trainings=members,
                             wall_s=21_600.0, max_passes=1000, **changed)


# The window's own sentence for each line of a training on sets of recordings, as the samples above say them.
_SET_SENTENCES = {
    "sets_training": "The training began: 32,768 rows a pass, 4,096 validation rows, at most 1,000 passes, seed 1.",
    "sets_training_resumed": "The kept training 20261209T101500 resumed: 32,768 rows a pass, 4,096 validation rows, at "
                             "most 1,000 passes, seed 2.",
    "sets_pass": "Pass 41 ended; the best so far is pass 39.",
    "sets_cap": "The training reached its time limit after 292 passes, before its patience ran out: it is cut short.",
    "sets_stopped": "The training ended at its time limit after 292 passes and 6 hours; its best validation loss is "
                    "-3.4127.",
    "sets_resuming": "The kept training 20261209T101500 resumes after pass 40 (best validation loss -3.412, 2 passes "
                     "since the best).",
    "sets_nothing_kept": "The training stopped before its first pass was saved, so no kept training was made.",
    "sets_member": "Training 2 of 3 began, from seed 2.",
    "sets_averaging": "The 3 trainings are being averaged into 'dev_avg'.",
    "sets_averaging_unnamed": "The 3 trainings are being averaged; the average has no name.",
    "sets_average_written": "The average is written: every recording a check reads is read by all 3 trainings' "
                            "encoders.",
}


@pytest.mark.parametrize("name", sorted(_SET_SENTENCES))
def test_each_sets_line_reads_as_its_sentence(name):
    """Each line of a training on sets of recordings is read by its own row and said in the window's own words, as a
    message of its run's page (the cap a warning, the rest information), a pass's with the best pass its model reads;
    and a line of the set path that no row reads is plain text: no message, and no row."""
    reading = readings.read(_LINES[name], "info")
    given = {"best_pass": 39} if name == "sets_pass" else None
    assert (reading.name, readings.sentence(reading, given=given)) == (name, _SET_SENTENCES[name])
    row = next(row for row in readings.ROWS if row.name == name)
    assert row.message == ("warning" if name == "sets_cap" else "information"), row.message
    run = RunModel(_sets(), clock=_Clock(_at(8, 13, 0)))
    _feed(run, _LINES[name], level="warning" if name == "sets_cap" else "info")
    said = [message.sentence for message in run.messages()]
    assert len(said) == 1 and (name == "sets_pass" or said == [_SET_SENTENCES[name]]), said
    plain = ("[sets] a training batch holds at most 4,096 frames of the recordings' longest, 2 recordings of a set "
             "and 12 sets.")
    assert readings.read(plain, "info") is None
    quiet = RunModel(_sets(), clock=_Clock(_at(8, 13, 0)))
    _feed(quiet, plain)
    assert quiet.messages() == (), "a line of the set path no row reads was said as a message"


def test_a_pass_line_is_a_pass_never_an_epoch():
    """A pass of a training on sets of recordings is read as a pass, never as an epoch of today's fit: no epoch record
    comes of it, in an averaged training's run or in a training of today's, its line matches the pass's row alone, and
    nothing the page says of the training (its sentence, its stage line, the foot's words, its message, the stop's
    question) says "epoch"."""
    from core.gui.run import questions
    line = _runs.set_pass(3, validation=-3.2)
    assert [row.name for row in readings.ROWS if row.pattern.fullmatch(line)] == ["sets_pass"]
    for spec in (_sets(), _training()):
        run = RunModel(spec, clock=_Clock(_at(8, 13, 0)))
        _feed(run, _runs.set_member(1, 3), *_runs.set_passes(3))
        assert run.epochs() == (), "a pass was read as an epoch"
    run = RunModel(_sets(), clock=_Clock(_at(8, 13, 0)))
    _feed(run, _runs.set_member(1, 3), *_runs.set_passes(3))
    assert ([record.number for record in run.passes()], run.best_pass(), run.saved_pass()) == ([1, 2, 3], 3, 3)
    status = SimpleNamespace(word="Training", name="dev_avg", state="running", stop_requested=False)
    said = [run.sentence(), run.doing(), *(word.word for word in run.stage_line()),
            *(message.sentence for message in run.messages()), questions.stop_question(status, run).sentence,
            questions.stop_question(status, run).beneath]
    assert not [words for words in said if "epoch" in words.lower()], said
    assert run.messages()[0].sentence == "Pass 3 ended; the best so far is pass 3."


def _two_trainings(run, clock, done=300, now=41):
    """Training 1 of 3 brought to its end at its time limit after ``done`` passes (its best 20 passes before its
    last), and training 2 to its pass ``now`` ended, each pass taking ``PASS_S`` seconds of the run's clock."""
    _feed(run, _runs.set_member(1, 3))
    for line in _runs.set_passes(done, best_at=done - 20):
        _feed(run, line)
    _feed(run, _runs.set_stopped(done, best=-3.0 - 0.01 * (done - 20)))
    clock.now += timedelta(minutes=5)
    _feed(run, _runs.set_member(2, 3))
    _feed(run, *_runs.set_passes(now, best_at=now - 2, low=-3.5))


def test_an_averaged_training_reads_a_strip_per_training_and_the_averaging_last():
    """An averaged training of three is read as a strip per training and the averaging last: training 1, which ended
    at its time limit, done with its 300 passes; training 2 now, its 41 passes ended, its pass in progress, how long it
    has run and its pace said, and when it should end; training 3 to come, up to its time limit from its own seed,
    beginning when training 2 ends; the averaging to come, a few minutes, and when the average should be saved. Above
    them a line says the moment, how long the run has run and where it is. The page's strips show them, in that order,
    the averaging last."""
    from core.gui.widgets.member_strips import MemberStrips
    from tests._fixtures import qt_app
    clock = _Clock(_at(8, 13, 0))
    run = RunModel(_sets(), clock=clock)
    _two_trainings(run, clock)
    strips = run.members()
    assert [(strip.number, strip.word, strip.passes) for strip in strips] == [
        (1, "Done", 300), (2, "Now", 41), (3, "To come", None)], strips
    assert [strip.words for strip in strips] == [
        "300 passes; stopped at its time limit", "pass 42, 50 minutes in, about 74 seconds a pass",
        "up to 6 hours, from its own seed"], [strip.words for strip in strips]
    assert (strips[0].stopped_on, strips[1].stopped_on, strips[1].seconds_a_pass is not None,
            round(strips[1].seconds_a_pass)) == ("its time limit", None, True, 74)
    now = clock()
    assert strips[1].due == (f"should end between {texts.date_text(strips[1].due_from, now)} and "
                             f"{texts.date_text(strips[1].due_by, now)}"), strips[1].due
    assert strips[2].due == (f"when training 2 ends, about {texts.date_text(strips[1].due_by, now)}; should end by "
                             f"about {texts.date_text(strips[2].due_by, now)}"), strips[2].due
    assert strips[1].due_from <= strips[1].due_by <= strips[2].due_by, strips
    saved = strips[2].due_by + timedelta(seconds=model.AVERAGING_S)
    assert run.averaging() == ("To come", "a few minutes", "The 3 trainings are averaged into one posterior, saved by "
                               f"about {texts.date_text(saved, now)}."), run.averaging()
    assert run.now_line() == f"Now: {texts.date_text(now, now)}, running 5 minutes; training 2 of 3, pass 42"
    qt_app()
    shown = MemberStrips()
    shown.show_strips(strips, run.averaging(), now=now, now_line=run.now_line())
    assert [(name, word) for name, word, _words, _due in shown.read()] == [
        ("Training 1", "Done"), ("Training 2", "Now"), ("Training 3", "To come"), ("Averaging", "To come")]
    assert (shown.read()[-1][2:], shown.now_line.text()) == (run.averaging()[1:], run.now_line())
    alone = RunModel(_sets(1), clock=clock)
    _feed(alone, _runs.SETS_START, *_runs.set_passes(5))
    assert ([(strip.number, strip.word, strip.passes) for strip in alone.members()], alone.averaging()) == (
        [(1, "Now", 5)], None), "one training is not read as one strip with no averaging"
    shown.show_strips(alone.members(), alone.averaging(), now=now)
    assert [name for name, *_rest in shown.read()] == ["Training"]


def test_the_sentence_and_the_stage_line_say_which_training_of_how_many_and_its_pass():
    """While an averaged training runs, its sentence names the training of how many and the pass in progress, and when
    the training stops; its stage line holds each training and the averaging last, the one in progress with its pass
    and its pace; the foot names the training and the pass. Its axis spans the run, from its start to the average's
    due time. A training of its own is "the training"; before its first pass a training says it has begun; during the
    averaging the run says so; a stop asked for says when it lands, as the pass in progress ends."""
    clock = _Clock(_at(8, 13, 0))
    run = RunModel(_sets(), clock=clock)
    _two_trainings(run, clock, now=40)
    assert run.sentence() == ("Training 2 of 3 is in its pass 41; it stops at its time limit or when 20 passes bring "
                              "no improvement.")
    assert [(word.name, word.marker, word.word) for word in run.stage_line()] == [
        ("Training 1", "done", "Done, 300 passes"), ("Training 2", "now", "Now, pass 41, about 74 seconds a pass"),
        ("Training 3", "later", "To come"), ("Averaging", "later", "To come")]
    assert run.doing() == "Training 2 of 3, pass 41"
    axis = run.axis()
    assert (axis.start, axis.end_by) == (run.started, run.members()[2].due_by + timedelta(seconds=model.AVERAGING_S))
    run.stopping(True)
    assert run.sentence() == "Stopping: takes effect when this pass ends, up to about 74 seconds."
    run.stopping(False)
    _feed(run, _runs.set_member(3, 3))
    assert (run.sentence(), run.doing()) == ("Training 3 of 3 has begun; its pass 1 has not ended.",
                                             "Training 3 of 3, pass 1")
    _feed(run, _runs.set_averaged(3))
    assert (run.sentence(), run.doing(), run.averaging()[0]) == (
        "The 3 trainings are being averaged into one posterior.", "Averaging the trainings", "Now")
    alone = RunModel(_sets(1), clock=clock)
    _feed(alone, _runs.SETS_START, *_runs.set_passes(40))
    assert (alone.sentence(), alone.doing(), [word.name for word in alone.stage_line()]) == (
        "The training is in its pass 41; it stops at its time limit or when 20 passes bring no improvement.",
        "Training, pass 41", ["Training"])
