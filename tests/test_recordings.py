"""The recordings path's helpers (core/SBI/recordings.py): the card's one preparation and the channels' scales and
offsets; and where the drives of an experiment are reached.

ON THE CARD
    * The card's one preparation builds the kernel on the corrected step, unless a variable's noise names that
      variable, and on the entry asked for.

ON THE PROCESSOR
    * Each channel takes its row's scale and offset from the box: the column the scale names, 1 for a channel without
      one, and the column the offset names or the number it is.

AND ELSEWHERE
    * Only the recordings path reaches the drives of an experiment: under core/, only core/SBI/recordings.py, the set
      simulation call that reuses its helpers (core/SBI/set_simulation.py), the keys of a training's passes
      (core/SBI/training_rows.py), the design draws and the fused simulator they run, and the set trainer and its
      records (core/SBI/set_training.py, core/SBI/set_records.py) import core.drives, directly or through each other;
      only the set simulation call, the set trainer and the inference import core.SBI.recordings, and only the set
      trainer, the calibration and the predictive check import the keys.
    * No module of the trainer's path (the recordings path's helpers, the keys, the set simulation call, what they hand
      back, the network, the trainers, the set trainer's kept fits and records, and the fused simulator), nor the fused
      simulator's reference, the plain stepping, reads another module's private name.

Nothing here writes a file. The models of one's own are registered from their files, as the window registers them, and
the model written here is registered in memory; each is taken out again. The test that builds the card's kernel is
marked for the card.
"""
import ast
import contextlib
from pathlib import Path

import pytest
import torch

from core import registry
from core.experiments import Channel
from core.Helpers import model_store
from core.SBI import recordings
from core.Solvers import fused

REPO = Path(__file__).resolve().parents[1]
_NAME = "HAIRBUNDLEGATINGSPRING3D"


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """Every model of one's own registered from its file, the typed 3D model among them, and the two small test models
    written under a folder of the module's own and registered beside them, as the window and the command line register
    a model of one's own; that folder. The models this registered are taken out again when the module ends."""
    from tests._fixtures import small_models_registered
    root = tmp_path_factory.mktemp("small")
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        with small_models_registered(root) as small:
            assert {_NAME, *small} <= set(registry.user_model_names()), registry.load_errors
            yield root
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


@pytest.fixture
def typed(models):
    """The typed 3D model's registry entry."""
    return registry.get(_NAME)


@contextlib.contextmanager
def _model_of_one_s_own(name: str, variables: list[dict]):
    """A model of one's own written here, ``variables`` its variables' texts, registered in memory under ``name`` and
    taken out again as the block ends."""
    compiled = model_store.compile_model({"variables": variables})
    registry.register(registry.ModelSpec(name, list(compiled.param_names), state_dep_drift=compiled.state_dep_noise,
                                         is_user_model=True, n_vars=len(variables), variables=variables,
                                         compiled=compiled))
    try:
        yield registry.get(name)
    finally:
        registry.unregister(name)


# ── the card's one preparation ────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_the_card_s_kernel_takes_the_corrected_step_unless_a_noise_names_its_own_variable(typed, monkeypatch):
    """The card's one preparation builds its kernel on the corrected step, unless some variable's noise names that
    variable, where averaging the noise over a step would integrate another equation than the one typed; and on the
    entry asked for. A spy on the card's build, which builds nothing, sees the typed 3D model's kernel asked for on the
    corrected step and the mixed-clock entry, and the kernel of a model whose noise strength is its own variable's
    square, D = x^2, on the plain step and the one-stride entry."""
    built = []

    class Built(Exception):
        """The spy's stop: no failure of the card's kernel, so the preparation lets it through."""

    def build(compiled, channels, *, corrected, mixed=False, **kwargs):
        built.append((corrected, mixed))
        raise Built

    monkeypatch.setattr(fused, "build", build)
    with pytest.raises(Built):
        recordings.card_kernel(typed.compiled, _NAME, [("x", "x")], torch.zeros(1), "cuda", mixed=True)
    with _model_of_one_s_own("UMTESTOWNNOISE", [{"name": "x", "drift": "-x", "D": "x^2", "init": 0.5}]) as spec:
        assert spec.compiled.self_dependent_noise and not typed.compiled.self_dependent_noise
        with pytest.raises(Built):
            recordings.card_kernel(spec.compiled, spec.name, [("x", "x")], torch.zeros(1), "cuda")
    assert built == [(True, True), (False, False)], built


# ── the channels ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_each_channel_takes_its_rows_scale_and_offset_from_the_box():
    """Each channel is recorded at its own row's scale and offset, both read from the box: "scaled", x at x_scale offset
    by t_scale, two columns of the box, and "raw", x as it is offset by 1.5, a number. Three rows at x_scales of 62.14,
    50 and 30 nm and time scales of 2, 3.73 and 20 ms give each row its own, in the box's dtype, ``(rows, channels)``
    each, where a column taken from another row, or the other column, would be off."""
    rescale = torch.tensor([[62.14, 2.0], [50.0, 3.73], [30.0, 20.0]], dtype=torch.float64)
    channels = (Channel("scaled", "x", "x_scale", "t_scale"), Channel("raw", "x", None, 1.5))
    scale, offset = recordings.channel_columns(channels, rescale, {"x_scale": 0, "t_scale": 1})
    assert scale.dtype == offset.dtype == torch.float64 and scale.shape == offset.shape == (3, 2)
    assert scale.tolist() == [[62.14, 1.0], [50.0, 1.0], [30.0, 1.0]]
    assert offset.tolist() == [[2.0, 1.5], [3.73, 1.5], [20.0, 1.5]]


# ── where the drives are reached ──────────────────────────────────────────────────────────────────────────────────────
def _is_module(dotted: str) -> bool:
    """Whether ``dotted`` names a module of the repository: a file of that name, or a package's folder."""
    where = REPO.joinpath(*dotted.split("."))
    return where.with_suffix(".py").is_file() or (where / "__init__.py").is_file()


def _imported(path: Path) -> set:
    """Every module a file imports, by its full dotted name, however the import is written: ``import a.b``; ``from a
    import b``, kept as ``a.b`` when ``b`` is a module of the repository and as ``a`` when it is a name in ``a``, so
    that a module taken from a package names that module and not every other its package imports; a relative import,
    read from the file's own package; and a name handed to ``importlib.import_module``."""
    package = path.relative_to(REPO).with_suffix("").parts[:-1]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            for alias in node.names:
                taken = f"{module}.{alias.name}"
                names.add(taken if _is_module(taken) else module)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            called = getattr(node.func, "attr", getattr(node.func, "id", None))
            if called == "import_module" and isinstance(node.args[0].value, str):
                names.add(node.args[0].value)
    return names


def _module(name: str) -> str:
    """The dotted name of the module a file under the repository is, ``core/SBI/clock.py`` as ``core.SBI.clock`` and a
    package's ``__init__.py`` as the package."""
    parts = name.removesuffix(".py").split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def test_only_the_recordings_path_reaches_the_drives_of_an_experiment():
    """An entry point's step and exponential start at their onset and take no offset (core/drives.py), and the fused
    simulator packs a condition's drive by the same rules, so the promise that nothing else the window or the command
    line runs computes anything different rests on core.drives being reached only through core.SBI.recordings, the set
    simulation call that reuses its helpers, the keys of a training's passes, which import the fused simulator, the
    fused simulator they run, the design draws, which give a drawn design's components as a drive's and
    simulate nothing, the set trainer, which runs the set simulation call, its records, which read the simulator's
    version, the inference from sets of recordings, which reads a bench recording's drive at its frames by the
    recordings path's helpers (``drive_at_frames``), the calibration of a set posterior at a design, which runs the set
    simulation call, the readable predictive check, which runs it too, the step check and the use of each part of the
    input, which run it too, the pass rule, which runs the calibration and the predictive check, the narrowing round,
    which runs the set trainer, the average of set posteriors, which reads their records, the prior of a model of
    one's own screened on its own kernel, which runs the fused simulator with no drive, and the local map of the
    identifiability report, which runs the set simulation call at one design and reads a set posterior's encoder as the
    calibration does; and, of the front ends, through the command
    line's family of sets of recordings, which runs the set trainer, the average, the inference, the calibration, the
    predictive check, the pass rule, the step check, the input use and the narrowing round, its family of the
    identifiability report, which runs the local map, and the window's steps that run the set path where a press runs or
    read a design or a plan by its rules. Under core/, the files that import core.drives, directly or through other
    files that do, are core/SBI/recordings.py, the keys core/SBI/training_rows.py, the set simulation call
    core/SBI/set_simulation.py, the design draws core/SBI/design_draws.py, the set trainer core/SBI/set_training.py, its
    records core/SBI/set_records.py, the average core/SBI/set_average.py, the inference core/SBI/set_inference.py, the
    calibration core/SBI/set_calibration.py, the predictive check core/SBI/set_predictive.py, the pass rule
    core/SBI/set_pass_rule.py, the step check and the input use core/SBI/set_checks.py, the narrowing round
    core/SBI/set_rounds.py, the prior on the model's own kernel core/SBI/set_prior.py, the local map
    core/SBI/local_map.py, the trained identifiability report core/SBI/set_report.py, the fused simulator's two modules,
    core/Solvers/fused.py and core/Solvers/cpu_kernel.py, and the command line's families core/tool/sets.py and
    core/tool/identifiability.py and its prior, core/tool/prior.py, which builds the prior on the model's own kernel,
    with, through them, the tool's package core/tool/__init__.py, which registers them, and the tool's entry
    core/__main__.py, which takes the tool's entry from the package. Of the window's files, ten enter the drives'
    path, each where a press runs, and two of the steps, the plans and the Inference step's table of recordings where
    they read a file: the card test of sets of
    recordings, through core/tool/sets.py, the command line's own run of it, which it runs in a scratch store; the Prior
    step, through core/SBI/set_prior.py, as its build of a typed model's prior on the model's own kernel runs, which
    drives nothing, and core/SBI/set_records.py, as its load of the prior a training on sets of recordings draws from
    runs, which reads no drive; the Inference step, through core/SBI/set_inference.py, which its inference on
    recordings, of a bench experiment's drives, or on a simulated cell at a design runs, core/SBI/set_predictive.py,
    which the predictive check of the observation it made runs, and core/SBI/set_pass_rule.py, which reads the designs a
    cell can be simulated at, with a set posterior in use, as its checks read them; that step's table of recordings,
    through core/SBI/set_inference.py, which counts each file's frames by the reading an inference makes of it and
    reads no drive there; the Training step, through
    core/SBI/set_average.py, which its averaged training and its average of saved trainings run,
    core/SBI/set_records.py, which its load of a set posterior runs, and core/SBI/set_rounds.py, which the Continue of a
    narrowing round's unfinished average runs; and the reading of what a reopened window offers, and the help each
    step's Continue of an average takes from it, through core/SBI/set_average.py, which lists the averages begun and not
    finished and simulates nothing, and core/SBI/set_records.py with core/SBI/set_inference.py, which read, in the run,
    the posterior a round narrows and the observation it narrows around as either step's Continue of a round of an
    average and the Narrowing round step's Resume of a kept round begin; the Checks step, through
    core/SBI/set_pass_rule.py, which its designs' presses run and which reads each design for the posterior in use,
    core/SBI/set_checks.py, which the step check's and the use of each part of the input's run,
    core/SBI/set_training.py, which the timing of a short fit runs, and, for the identifiability report's page,
    core/SBI/set_report.py, which its report runs, core/SBI/local_map.py, which its map runs, and
    core/SBI/set_records.py, as its load of a posterior that confirms a claim runs; step 1, through
    core/SBI/local_map.py, which its rough report runs; the window's plans, through
    core/SBI/set_training.py, whose words refuse a plan that names a set of pairs of variables for an experiment of one
    variable, and which simulates nothing there; and the Narrowing round step, through core/SBI/set_rounds.py, which its
    round and its kept rounds' Resume and Continue run, and core/SBI/set_inference.py, which its load of the observation
    a round narrows around runs. The page a model is typed on enters it beside those, with the rows of its tables and the
    module that reads and saves what is typed, core/Helpers/model_draft.py: they ask core.drives in what unit a run reads
    a drive (``given_in``), to say it and to keep an experiment's amplitudes in it, and hand it no drive to simulate. The
    list of the models a training trains, core/SBI/set_models.py, asks it whether an experiment drives a model in one
    unit (``one_unit``) and in what unit each drive is given, for the Inference step's table (``given_in``), and simulates
    nothing either: whatever lists the models, or asks whether one of them has a parameter to infer, enters it there
    too, step 1, the Prior and the Training step, the steps' own page, what is remembered and what the rail and Home
    read of the models PRISM holds among them, as do an import of a model's folder
    and the draft of an experiment, core/Helpers/experiment_draft.py, through which the page an experiment is typed on
    enters it; what that page and the model's share enters it through core/Helpers/model_draft.py. The
    rest of the window reaches it through those. A module taken from a package names
    that
    module alone, so the tool's other modules, which
    take their siblings from the package, are not counted through it, and one that imported the drives' path itself
    would be. The set simulation call, the set trainer, which reads a family's settling as it does, and the inference
    are the files that import core.SBI.recordings, and the set trainer, the calibration, the predictive check and the
    local map, which draw their keys from it, are the four files that import the keys, however the import is
    written."""
    files = sorted((REPO / "core").rglob("*.py"))
    assert len(files) >= 100, len(files)
    imported = {path.relative_to(REPO).as_posix(): _imported(path) for path in files}
    assert _imported(REPO / "core" / "SBI" / "recordings.py") >= {"core.drives", "core.SBI.clock", "core.SBI.memory"}
    reach = {"core.drives"}
    while True:
        more = {_module(name) for name, modules in imported.items() if modules & reach} - reach
        if not more:
            break
        reach |= more
    reach_the_drives = sorted(name for name in imported if _module(name) in reach - {"core.drives"})
    window = [name for name in reach_the_drives if name.startswith("core/gui/")]
    entered = {name: sorted(module for module in imported[name] & reach if not module.startswith("core.gui"))
               for name in window}
    entered = {name: modules for name, modules in entered.items() if modules}
    assert entered == {
        "core/gui/check_scratch.py": ["core.tool.sets"],
        "core/gui/outdated.py": ["core.SBI.set_models"],
        "core/gui/panels/inference/config_tab.py": ["core.Helpers.experiment_draft", "core.SBI.local_map",
                                                    "core.SBI.set_models"],
        "core/gui/panels/inference/prior_tab.py": ["core.SBI.set_models", "core.SBI.set_prior",
                                                   "core.SBI.set_records"],
        "core/gui/panels/inference/step_page.py": ["core.SBI.set_models"],
        "core/gui/plans.py": ["core.SBI.set_training"],
        "core/gui/remembered.py": ["core.SBI.set_models"],
        "core/gui/screens/model_builder_screen.py": ["core.Helpers.model_draft", "core.Helpers.model_import",
                                                     "core.drives"],
        "core/gui/screens/model_rows.py": ["core.Helpers.model_draft"],
        "core/gui/screens/experiment_screen.py": ["core.Helpers.experiment_draft", "core.Helpers.model_draft"],
        "core/gui/screens/typed_page.py": ["core.Helpers.model_draft"],
        "core/gui/screens/models_screen.py": ["core.Helpers.model_import", "core.SBI.set_models"],
        "core/gui/panels/inference/infer_tab.py": ["core.SBI.set_inference", "core.SBI.set_models",
                                                   "core.SBI.set_pass_rule", "core.SBI.set_predictive"],
        "core/gui/panels/inference/posterior_tab.py": ["core.SBI.set_average", "core.SBI.set_models",
                                                       "core.SBI.set_records"],
        "core/gui/panels/inference/resume.py": ["core.SBI.set_average", "core.SBI.set_inference",
                                                "core.SBI.set_records"],
        "core/gui/panels/inference/tsnpe_tab.py": ["core.SBI.set_inference", "core.SBI.set_rounds"],
        "core/gui/panels/inference/validate_tab.py": ["core.SBI.local_map", "core.SBI.set_checks",
                                                      "core.SBI.set_pass_rule", "core.SBI.set_records",
                                                      "core.SBI.set_report", "core.SBI.set_training"],
        "core/gui/widgets/recording_groups.py": ["core.SBI.set_inference"]}, (window, entered)
    reach_the_drives = [name for name in reach_the_drives if not name.startswith("core/gui/")]
    reach_the_path = sorted(name for name, modules in imported.items() if "core.SBI.recordings" in modules)
    reach_the_keys = sorted(name for name, modules in imported.items() if "core.SBI.training_rows" in modules)
    want = ["core/Helpers/experiment_draft.py", "core/Helpers/model_draft.py", "core/Helpers/model_import.py",
            "core/SBI/design_draws.py", "core/SBI/local_map.py", "core/SBI/recordings.py", "core/SBI/set_average.py",
            "core/SBI/set_calibration.py", "core/SBI/set_checks.py", "core/SBI/set_inference.py",
            "core/SBI/set_models.py", "core/SBI/set_pass_rule.py", "core/SBI/set_predictive.py", "core/SBI/set_prior.py",
            "core/SBI/set_records.py", "core/SBI/set_report.py",
            "core/SBI/set_rounds.py",
            "core/SBI/set_simulation.py", "core/SBI/set_training.py", "core/SBI/training_rows.py",
            "core/Solvers/cpu_kernel.py", "core/Solvers/fused.py", "core/__main__.py", "core/tool/__init__.py",
            "core/tool/identifiability.py", "core/tool/prior.py", "core/tool/sets.py"]
    calls = ["core/SBI/set_inference.py", "core/SBI/set_simulation.py", "core/SBI/set_training.py"]
    keys = ["core/SBI/local_map.py", "core/SBI/set_calibration.py", "core/SBI/set_predictive.py",
            "core/SBI/set_training.py"]
    assert (reach_the_drives, reach_the_path, reach_the_keys) == (want, calls, keys), (
        reach_the_drives, reach_the_path, reach_the_keys)


# The modules that read no other module's private name, by their paths under the repository. A module of the path that
# trains a posterior on recordings simulated on the card joins the list as it lands; so does the fused simulator's
# reference, the plain stepping of a typed model.
_KEEP_TO_PUBLIC_NAMES = ("core/SBI/reduced.py", "core/SBI/training_rows.py", "core/SBI/hybrid.py",
                         "core/SBI/hybrid_training.py", "core/SBI/recordings.py", "core/Solvers/fused.py",
                         "core/SBI/generic_set.py", "core/SBI/between_set.py", "core/SBI/statistic_sets.py",
                         "core/SBI/statistics_graphs.py",
                         "core/SBI/design_draws.py", "core/SBI/set_simulation.py", "core/SBI/set_encoder.py",
                         "core/SBI/set_training.py", "core/SBI/set_fit_state.py", "core/SBI/set_records.py",
                         "core/SBI/set_inference.py", "core/SBI/set_calibration.py", "core/SBI/set_predictive.py",
                         "core/SBI/set_checks.py", "core/SBI/set_rounds.py", "core/SBI/set_average.py",
                         "core/SBI/set_pass_rule.py", "core/SBI/set_models.py", "core/SBI/memory.py",
                         "core/SBI/set_prior.py", "core/SBI/local_map.py", "core/SBI/identifiability.py",
                         "core/SBI/set_report.py",
                         "core/tool/prior.py", "core/tool/sets.py", "core/tool/identifiability.py",
                         "core/Models/stepping.py")


def _private(name: str) -> bool:
    """Whether ``name`` is private: one leading underscore, not a dunder."""
    return name.startswith("_") and not name.startswith("__")


def _dotted(node, bound: dict) -> str | None:
    """The full dotted name of ``node``, a name or a chain of attributes from one, read through ``bound`` (each name a
    file binds by an import, to what it imports); None for anything else."""
    if isinstance(node, ast.Name):
        return bound.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _dotted(node.value, bound)
        return None if owner is None else f"{owner}.{node.attr}"
    return None


def _private_reads(source: str, package: tuple) -> set:
    """Every private name a file's ``source``, of the package ``package``, reads from a module under core/, each by its
    full dotted name, however the import is written (``import a.b``, ``import a.b as c``, ``from a import b``, a
    relative import read from the package, an import inside a function): an attribute of a name it imports from core/
    (``fused._x``, ``recordings.Class._y``, ``core.SBI.memory._z``), and a private name it imports by name."""
    tree = ast.parse(source)
    bound, found = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                bound[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{module}.{alias.name}"
                if _private(alias.name) and module.split(".")[0] == "core":
                    found.add(f"{module}.{alias.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _private(node.attr):
            owner = _dotted(node.value, bound)
            if owner is not None and owner.split(".")[0] == "core":
                found.add(f"{owner}.{node.attr}")
    return found


def test_no_module_reads_another_modules_private_name():
    """A module's private names are its own: none of the modules listed reads another module's private name, however it
    imports it. The scan is not blind: in a file written for it, it finds a read of each kind it looks for, and nothing
    else."""
    seen = _private_reads("import core.SBI.memory\n"
                          "import torch\n"
                          "from core.Solvers import fused as f\n"
                          "from . import clock\n"
                          "from core.drives import _scale\n"
                          "def read(self):\n"
                          "    from core.SBI import recordings\n"
                          "    return (recordings._why, recordings.Peak._kept, f._x, clock._BELOW_ONE, self._own,\n"
                          "            core.SBI.memory._budget_cap, torch._C, recordings.__name__)\n", ("core", "SBI"))
    assert seen == {"core.SBI.memory._budget_cap", "core.Solvers.fused._x", "core.SBI.clock._BELOW_ONE",
                    "core.drives._scale", "core.SBI.recordings._why", "core.SBI.recordings.Peak._kept"}, seen
    missing = [name for name in _KEEP_TO_PUBLIC_NAMES if not (REPO / name).is_file()]
    strays = {}
    for name in _KEEP_TO_PUBLIC_NAMES:
        if name not in missing:
            path = REPO / name
            read = _private_reads(path.read_text(encoding="utf-8"), path.relative_to(REPO).parts[:-1])
            if read:
                strays[name] = sorted(read)
    assert (strays, missing) == ({}, []), (strays, missing)
