"""Step 2, Prior: the prior a training draws its parameters from, loaded from a saved record or built anew, with the
bounds file whose limits it is cut from.

The step holds a configuration and its prior, always together: a configuration is built from the draft step 1 holds and
a bounds file, and a prior belongs to the box that file declares. Neither is held until a run returns its prior. The
page builds the configuration a press would hand the run, the candidate, as it reads its facts; a load or a build hands
that very object to the run, and only the run's prior, when it comes back, puts both in use, with what depends on the
prior in use let go then and not before. A run refused, failed, stopped or withdrawn changes nothing that is held.

Two views, each with its one main button: "Use a saved prior" lists the saved priors and loads one; "Build a new
prior" names the record and holds the seven settings the build reads, and the limits typed by hand. The bounds file
stands in both. The two lists keep what is selected while they are read again, and the bounds file and the prior that
came into use last are put back as choices at the next launch.

Nothing is read while a run is live: a prior that comes back while its run is live is put in use, and the lists, the
record's facts and the candidate are read again once the run has ended.

A plan's bounds file is selected by its fill when the model on step 1's form is the one applied; else it waits, and the
model step 1 applies next has it selected by name in that model's folder.

The list stands in the model's own folder of bounds files. A TYPED MODEL (``core.SBI.set_models.is_typed``), a model of
one's own with a parameter to infer, has its prior screened on its own simulation kernel, each parameter under its own
name whatever the file's order: a build runs ``core.SBI.set_prior.build_set_prior`` on the box of the file selected,
and the prior it makes, like a saved one, comes into use read as the model's set training takes it
(``set_records.load_training_prior``), which refuses a prior made by an earlier PRISM; a saved prior of the model that
an earlier PRISM made is said to be one, and not loaded. The set path is imported only as such a build or load runs.
A model step 1 holds that is not among the models listed (one deleted since it was applied): the step says so, and
builds and loads nothing for it. The bounds file and the prior that came into use are remembered.
"""
import math
import sys
from datetime import datetime
from functools import partial
from pathlib import Path, PurePath
from types import SimpleNamespace

from PySide6.QtWidgets import QCheckBox, QPushButton, QWidget

from core import config, registry
from core.artifacts import default_store
from core.artifacts.earlier import is_earlier, refused_as_earlier
from core.artifacts.provenance import file_ref
from core.Helpers import file_manager, input_files
from core.Helpers.input_files import limit_problems, two_limits
from core.refusals import Refusal, default_clause, require_at_least, require_file, require_positive
from core.experiments import ExperimentRefusal
from core.SBI import frame_steps, set_models

from ... import plans, record_words, settings, style, texts
from ...chain import model_label
from ...outdated import none_to_infer
from ...reported import reported
from ...remembered import SETS_BOUNDS_KEY, SETS_MODEL_KEY, SETS_PRIOR_KEY
from ...run import history
from ...run.controller import controller
from ...run.model import RunSpec
from ...step_facts import (BOUNDS_BLOCKS, EXPERIMENT_UNREAD_BLOCKS, EXPERIMENT_UNREAD_TEXT, LOAD_WORDS,
                           NO_BOUNDS_BLOCKS, NO_BOUNDS_TEXT, NO_PRIOR_BLOCKS, NO_PRIOR_TEXT, SLOW_BLOCKS,
                           NONE_SAVED_BLOCKS, NONE_SAVED_TEXT, PRIOR_BLOCKS,
                           NOT_HELD, NOTHING_HELD_TEXT, NOTHING_HELD_YET_TEXT, TYPED_BY_HAND, Fact, SelectionRow,
                           bounds_words, build_words, held_value, prior_facts, prior_in_use, saved_prior_words)
from ...widgets.artifact_picker import ArtifactPicker, StorePicker
from ...widgets.ask import ask
from ...widgets.form import NameAndNote, TickedField
from ...widgets.labeled_inputs import FloatField, IntField
from ...widgets.param_grid import BoundsGrid
from .help_text import HELP
from .step_page import StepPage, opening_model

TITLE = "Prior"
SENTENCE = ("The prior is the range of parameter values training draws from: the bounds file's limits, cut down to the "
            "values for which the model is stable.")
TO_BUILD = "Build a new prior instead…"
TO_SAVED = "Use a saved prior instead…"
CHOOSE_BOUNDS = "Choose a bounds file"
CHOOSE_PRIOR = "Choose a saved prior"
TYPED_LABEL = "Edit the limits by hand"
TYPED_NOTE = "Typed limits are not saved as a file. Records made from them name no bounds file."
TYPED_BLOCKS = "the limits typed cannot be used"
FILE_UNUSABLE = "The bounds file cannot be used. {}"
NO_PARAMETERS = "It names no parameter of the model."
SETTING_BLOCKS = "a setting cannot be used"
NEW_PRIOR = "The new prior"
GONE_TEXT = "The bounds file used last time, {}, is no longer in the folder."
#: Under the list while a plan's bounds file waits for step 1 to apply the model it belongs to.
WAITING_TEXT = "{} is selected when step 1, Model and options, is applied."
#: Under the list when a plan's bounds file is not in the model's folder as it would be selected: removed since the
#: plan was filled.
PLAN_GONE_TEXT = "The plan's bounds file, {}, is not in this model's bounds folder."
#: How the bounds file in use is named when the file has been written since its configuration was built on it.
EDITED_IN_USE = "{}, as it was before it was edited"
GO_TO_TRAINING = "Go to Training"
KEPT = "kept from last time"
UNITS = "model time units"
SAVED_WITHOUT_NAME = "It was saved without its name: '{}' was taken while the run was going."
#: After a build for a model trained on sets of recordings whose prior its training cannot take, the record saved.
NOT_TAKEN_TEXT = "The prior was saved, but a training on sets of recordings of this model cannot take it: {}"
#: Of a scale that drives alone are divided by, while the experiment step 1 holds draws none of them: what a posterior
#: trained for it reads, and what follows.
READS_NO_DRIVE = "spontaneous recordings only, where no drive acts"
READS_NOT_THIS_DRIVE = "no recording driven by {}"
_FORCE_SCALE_WHY = ("reads {reads}: {scale} cannot change what is observed, so its estimate will be the prior's. Choose a "
                    "bounds file that does not list it, or an experiment that draws {drives}.")
FORCE_SCALE_TEXT = "This bounds file lists {scale}, but a posterior trained on it " + _FORCE_SCALE_WHY
#: The same, said of what the configuration in use was built on where the list does not show it: limits typed by hand,
#: or a bounds file the list does not select, by its path.
FORCE_SCALE_TYPED_TEXT = "The limits typed by hand list {scale}, but a posterior trained on them " + _FORCE_SCALE_WHY
FORCE_SCALE_FILE_TEXT = "The bounds file in use, {file}, lists {scale}, but a posterior trained on it " + _FORCE_SCALE_WHY
KEEP_POSTERIOR = "Keep the posterior"
LOAD_TITLE, LOAD_RELEASE = "Load this prior?", "Load and release the posterior"
BUILD_TITLE, BUILD_RELEASE = "Build a new prior?", "Build and release the posterior"
RELEASE_TEXT = ("This session holds {}. {} to the prior in use, so another prior releases {} once it {}. {} in Records "
                "and can be loaded again.")

# THE SEVEN SETTINGS OF A BUILD, in the order the build checks them: the field key, which is also the build's keyword
# but for the three ``_KERNEL_KEYWORDS`` names, and the rule's floor, an int for require_at_least, None for
# require_positive. ONE table, read by the line under each field as it is typed and at the press, so the two can never
# name different limits.
_KNOB_RULES = (
    ("num_iterations", 1),
    ("sweep_batch", 0),                      # a TYPED 0 = follow the hardware batch, as "Automatic" does
    ("max_sets", 1),
    ("walk_step", None),
    ("stability_units", None),
    ("min_cluster_size", 2),
    ("min_samples", 1),
)
#: The rows only a build reads: the seven settings and the limits typed by hand.
_BUILD_ROWS = ("bounds_typed", *(key for key, _ in _KNOB_RULES))
#: The keywords of the build on a typed model's own kernel (``set_prior.build_set_prior``) that name three of the
#: settings otherwise than their field keys do: the sweep's candidates a round, the sets that stop the walk, its step.
_KERNEL_KEYWORDS = {"sweep_batch": "global_batch_size", "max_sets": "n_max", "walk_step": "step"}

# Where the window shows this step's runs: Parameter inference, its step Prior.
_PLACE = ("inference", "prior")


def _check_knob(key: str, value, minimum):
    """Run one setting's rule: require_at_least with its floor, or require_positive when the floor is None. Returns the
    value; raises Refusal(field=key) on a blank or an out-of-rule value."""
    return require_positive(key, value) if minimum is None else require_at_least(key, value, minimum)


def _rule_words(minimum) -> str:
    """The rule as the line under a field says it: the words the refusal's own message uses after "must be"."""
    return "greater than 0" if minimum is None else f"at least {minimum}"


def bounds_folder_of(model) -> Path:
    """The folder of bounds files the list stands in for ``model`` and a configuration of it is built from: its own."""
    return config.bounds_folder(model)


def _limits_trouble(cfg) -> str:
    """What is wrong with the limits a bounds file gives a configuration, by the rule the limits typed by hand are held
    to. "" for none."""
    try:
        limits = [(name, *two_limits(bounds)) for section in ("params_dict", "rescale_params", "force_params_dict")
                  for name, (_value, bounds) in (getattr(cfg, section, None) or {}).items()]
        if not getattr(cfg, "params_dict", None):
            return NO_PARAMETERS
        return next(iter(limit_problems(limits)), "")
    except Exception as error:               # noqa: BLE001 -- a configuration no rule can be read on
        return f"{type(error).__name__}: {error}"


def _cannot_read(error: Exception) -> str:
    """Why a bounds file cannot be read, in a sentence: a refusal's own, which names the file and the place in it, and
    any other error's after the page's opening."""
    if isinstance(error, Refusal):
        return error.message
    return f"The bounds file cannot be read: {type(error).__name__}: {error}"


def _read_as_it_stands(path) -> tuple:
    """The three parts of the bounds file at ``path``, read as it stands, and what is wrong with it in a sentence, ""
    for nothing: the parts are None for a file that cannot be read. The limits it gives are held to the rule of the
    limits typed by hand. Where its own reader refuses it by its place, that is the sentence said when it says more than
    the rule: for a file from which no parameter could be read, for a text file with a line that is not a name with
    brackets, and for JSON, whose names at fault are kept with no limits whatever their fault is."""
    try:
        require_file("bounds", path, "bounds")   # one that has gone, in the words the builder refuses it with
        parts = file_manager.parse_bounds_file(path, strict=False)[:3]
    except Exception as error:               # noqa: BLE001 -- said, not raised
        return None, _cannot_read(error)
    params, rescale, forcing = parts
    trouble = _limits_trouble(SimpleNamespace(params_dict=params, rescale_params=rescale, force_params_dict=forcing))
    if trouble and (not params or input_files.is_json(path) or file_manager.has_line_of_another_shape(path)):
        try:
            file_manager.parse_bounds_file(path)
        except Refusal as refused:
            return parts, refused.message
    return parts, FILE_UNUSABLE.format(trouble) if trouble else ""


def configuration_on(draft, **source) -> tuple:
    """The configuration of ``draft`` on the bounds given (``bounds_path``, a file, or ``bounds_dicts``, typed ones; and
    ``hw`` as ``ConfigDraft.make_config`` takes it), at the frames of its experiment, with ""; or None, and what is wrong
    with them in a sentence. This step and step 1's rough report make theirs so."""
    return _configuration_on(draft, **source)[:2]


def _configuration_on(draft, **source) -> tuple:
    """``configuration_on``'s two, and the words beside the button when there is no configuration: which of the bounds, the
    experiment and the two together is at fault."""
    if "bounds_path" in source:
        # The file's limits held to the page's own rule first, the file read as it stands: a parameter with limits no
        # rule allows is said in the page's words, and the builder's reader refuses a line it cannot read.
        _parts, trouble = _read_as_it_stands(source["bounds_path"])
        if trouble:
            return None, trouble, BOUNDS_BLOCKS
    try:
        made = draft.make_config(**source)
    except ExperimentRefusal as refused:
        return None, EXPERIMENT_UNREAD_TEXT.format(draft.experiment, refused.message), EXPERIMENT_UNREAD_BLOCKS
    except Exception as error:               # noqa: BLE001 -- a file the builder cannot read is its trouble, said
        return None, _cannot_read(error), SLOW_BLOCKS if isinstance(error, frame_steps.TooSlow) else BOUNDS_BLOCKS
    trouble = _limits_trouble(made)
    return (None, FILE_UNUSABLE.format(trouble), BOUNDS_BLOCKS) if trouble else (made, "", "")


def _written(path) -> "int | None":
    """When the file at ``path`` was written last; None for one that is not there."""
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return None


def _experiment_written(draft) -> "int | None":
    """When the file of the experiment ``draft`` trains for was written last."""
    path = getattr(draft, "experiment_path", None)
    return None if path is None else _written(path())


def bounds_in_use(cfg) -> "str | None":
    """The bounds file a configuration was built on, as the list names it: its path under the folder of bounds files the
    model's configuration is built from (``bounds_folder_of``); "" for limits typed by hand; None for no
    configuration."""
    if cfg is None:
        return None
    path = (getattr(cfg, "sources", None) or {}).get("bounds")
    if not path:
        return ""
    folder = bounds_folder_of(getattr(cfg, "model", ""))
    try:
        return str(PurePath(Path(path).resolve().relative_to(folder.resolve())))
    except (ValueError, OSError):
        return str(path)


def _named(key: str) -> str:
    """A bounds file's key as a person reads it: with forward slashes."""
    return key.replace("\\", "/")


def recorded_file(bounds) -> "str | None":
    """The bounds file a record's inputs name, as the list names it: its path under its model's folder of bounds files,
    the record's path read where its file is now (``config.resolve_recorded``), a record's from before the inputs moved
    into each model's own folder too; a file in no model's folder of bounds files as the record names it; None for
    limits typed by hand."""
    path = bounds.get("path") if isinstance(bounds, dict) else None
    if not path:
        return None
    where = config.resolve_recorded(str(path))
    for folder in where.parents:
        if folder == config.bounds_folder(folder.parent.name):
            return where.relative_to(folder).as_posix()
    return str(path)


def _limits(cfg) -> tuple:
    """The parameters of a configuration and their limits, in its order, as plain values to compare."""
    out = []
    for section in ("params_dict", "rescale_params", "force_params_dict"):
        for name, (_value, (lo, hi)) in (getattr(cfg, section, None) or {}).items():
            out.append((section, name, float(lo), float(hi)))
    return tuple(out)


def _close(a: float, b: float) -> bool:
    """Equal as the engine's own check of a prior's box judges two limits."""
    return abs(a - b) <= 1e-8 + 1e-5 * abs(b)


def _read_back_prior(cfg, into: dict, built) -> None:
    """The prior ``built`` read back as the model's set training of ``cfg`` takes it, on the build's run's own thread,
    into ``into`` by its id: the prior read, or the sentence that says why it cannot be taken. Never raises: the prior
    is saved whatever the reading says."""
    from core.SBI import set_records
    ident = getattr(built, "id", "")
    try:
        into[ident] = set_records.load_training_prior(default_store(), cfg, ident)
    except Exception as error:               # noqa: BLE001 -- said when the run ends, never raised
        into[ident] = str(error) if isinstance(error, Refusal) else f"{type(error).__name__}: {error}"


class _BoundsField:
    """The bounds file as a plan holds it, over the bounds row: the file selected by its name with forward slashes, the
    limits typed by hand while the build reads them, or None. Set from a plan, it selects that file, or holds it until
    step 1 applies the model on its form."""

    key = "bounds"

    def __init__(self, page) -> None:
        self._page, self._row = page, page.form.rows["bounds"]

    @property
    def kept(self) -> bool:
        return self._row.kept

    @kept.setter
    def kept(self, on: bool) -> None:
        self._row.kept = on

    def value(self):
        if self._page._pending is not None:
            return self._page._pending
        return self._page.bounds_built()

    def set_value(self, value) -> None:
        self._page.take_plans_bounds(value)

    def usual(self):
        return None

    def label_text(self) -> str:
        return self._row.label_text()

    def set_origin(self, text: str) -> None:
        self._row.set_origin(text)

    def in_error(self) -> bool:
        return self._row.in_error()

    @staticmethod
    def words_of(value) -> str:
        return plans.TYPED_WORDS if value is plans.TYPED else plans.NONE_WORDS if value is None else str(value)


def _same_box(gmm, cfg) -> bool:
    """Whether a saved prior's parameters and their limits are a configuration's: the model's parameters, in their
    order, and the box over them."""
    try:
        keys = list(gmm["param_keys"])
        lows, highs = gmm["box"]["nd_lows"], gmm["box"]["nd_highs"]
        wanted = list(cfg.params_dict.values())
        return (keys == list(cfg.params_dict) and len(lows) == len(highs) == len(wanted)
                and all(_close(float(lo), float(w[1][0])) and _close(float(hi), float(w[1][1]))
                        for lo, hi, w in zip(lows, highs, wanted)))
    except Exception:                        # noqa: BLE001 -- a record no comparison can be made with
        return False


def _shown(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _made(created) -> str:
    """When a record was made, as the window writes a moment: in local time; the record's own words when they are no
    moment."""
    try:
        return texts.date_text(datetime.fromisoformat(created).astimezone())
    except (TypeError, ValueError, OverflowError, OSError):
        return str(created)


class PriorPanel(StepPage):
    """Step 2. ``bounds_picker`` and ``prior_picker`` list the bounds files of the model applied and the saved priors;
    ``typed_tick`` and ``bounds_grid`` are the limits typed by hand; ``view`` is "saved" or "build". A build empties the
    page's figures only once its prior has come back."""

    figures_until_returned = True

    def __init__(self, screen, parent=None):
        super().__init__(screen, TITLE, SENTENCE, step="prior", parent=parent)
        self.view = "build"
        self._view_chosen = False                # the view is chosen as the page first comes into sight
        self._candidate, self._candidate_key, self._candidate_error = None, None, ""
        self._candidate_blocks = ""           # the words beside the button when there is no candidate
        # A configuration a caller hands a load (a kept training's, rebuilt from its record), while that load reads its
        # facts: it stands for the bounds, which the list may not hold (limits typed by hand, a file of another folder).
        self._standing = None
        self._read: dict = {}                    # what the last reading found
        self._took = None                        # the run history's last build, as the last reading found it
        self._took_of = None                     # and of which model it is, as ``build_words`` takes it
        self._experiment = None                  # the experiment step 1 holds, as the last reading read it
        self._dispatched = None                  # the candidate handed to the run in hand
        self._dispatched_key = None              # what that candidate was built from: a file by when it was written
        self._held_at = (None, None)             # the configuration in use and when its bounds file was written then
        self._made = None                        # the prior a run of this page returned, until the run has ended
        self._for_a_set_training = False         # the run in hand builds a typed model's prior for its set training
        self._not_taken = ""                     # why the prior that run made cannot be taken, until the run has ended
        self._read_back: dict = {}               # the prior that build made, read back on its run's thread, by its id:
                                                 # the prior read, or why it cannot be taken
        self._bounds_pick = ("", "")             # the model and the bounds file that came into use last
        self._kept_pick = None                   # the same, as the settings file gave it, until a model is applied
        self._grid_from = None                   # the bounds file the limits typed by hand were loaded from
        self._grid_trouble = ""                  # why the file selected gave the limits typed by hand none
        self._grid_model = None                  # the model whose limits those are
        self._lists_wait = False                 # the reading after the typing stops reads neither list
        self._pending = None                     # a plan's bounds file, waiting for step 1 to apply a model
        self._pending_model = None               # the model on step 1's form that file was filled for
        self.switch_button = QPushButton()
        self.switch_button.clicked.connect(self._switch)
        self.head.add_action(self.switch_button)
        opening = opening_model()
        self.bounds_picker = ArtifactPicker(bounds_folder_of(opening), parent=self, keeps_selection=True,
                                            hint=CHOOSE_BOUNDS)
        self.prior_picker = StorePicker("prior", parent=self, keeps_selection=True, hint=CHOOSE_PRIOR)
        self.typed_tick = QCheckBox()
        self.bounds_grid = BoundsGrid()
        form = self.form
        # Heard before their rows hear them: the limits typed by hand stand, from the file selected, before the page
        # judges them.
        self.bounds_picker.combo.currentIndexChanged.connect(self._bounds_chosen)
        self.typed_tick.toggled.connect(self._typed_toggled)
        form.add("bounds", self.bounds_picker.combo, help_text=HELP["bounds_source"])
        self.gone_line = form.add_sentence("", under="bounds")
        self.gone_line.setVisible(False)
        self.waiting_line = form.add_sentence("", under="bounds")
        self.waiting_line.setVisible(False)
        self.file_line = form.add_sentence("", under="bounds")
        self.file_line.setVisible(False)
        form.add("prior", self.prior_picker.combo, help_text=HELP["prior"])
        self.prior_line = form.add_sentence("", under="prior")
        self.prior_line.setVisible(False)
        typed = form.add("bounds_typed", self.typed_tick, usual=False, folded=True, label=TYPED_LABEL)
        typed.add_under(self.bounds_grid)
        typed.hear(self.bounds_grid)
        self.typed_note = form.add_sentence(TYPED_NOTE, under="bounds_typed")
        form.add("num_iterations", IntField(config.PRIOR_SWEEP_ITERATIONS, grouped=True),
                 usual=config.PRIOR_SWEEP_ITERATIONS, folded=True, help_text=HELP["sweep_iters"])
        form.add("sweep_batch", TickedField(IntField(config.PRIOR_SWEEP_BATCH, grouped=True), "Automatic", 0),
                 usual=0, folded=True, help_text=HELP["sweep_batch"])
        form.add("max_sets", IntField(config.PRIOR_SWEEP_MAX_SETS, grouped=True), usual=config.PRIOR_SWEEP_MAX_SETS,
                 folded=True, help_text=HELP["sweep_max_sets"])
        form.add("walk_step", FloatField(config.PRIOR_SWEEP_STEP), usual=config.PRIOR_SWEEP_STEP, folded=True,
                 help_text=HELP["sweep_step"])
        form.add("stability_units", FloatField(config.STABILITY_SWEEP_ND_UNITS), UNITS,
                 usual=float(config.STABILITY_SWEEP_ND_UNITS), folded=True, help_text=HELP["sweep_units"])
        form.add("min_cluster_size", IntField(config.PRIOR_CLUSTER_MIN_SIZE, grouped=True),
                 usual=config.PRIOR_CLUSTER_MIN_SIZE, folded=True, help_text=HELP["cluster_size"])
        form.add("min_samples", IntField(config.PRIOR_CLUSTER_MIN_SAMPLES, grouped=True),
                 usual=config.PRIOR_CLUSTER_MIN_SAMPLES, folded=True, help_text=HELP["cluster_samples"])
        self._bounds_field = _BoundsField(self)
        form.set_side_heading(NEW_PRIOR)
        self._names = NameAndNote("prior", required=True)
        self.use_names(self._names)
        self.restore_settings(settings.settings())
        self._apply_view("build")
        self.refresh_local_gates()

    # ── what the step holds ──
    def _draft(self):
        return getattr(getattr(self._screen, "session", None), "draft", None)

    def _on_its_kernel(self) -> bool:
        """Whether the model applied is typed (``set_models.is_typed``): its prior screened on its own kernel and read
        as its set training takes it. False for a model the registry does not hold, and with nothing applied."""
        return set_models.is_typed(getattr(self._draft(), "model", None))

    def _unlisted_model(self) -> str:
        """The model applied, as a sentence names it, when it is not a typed model the registry holds, so that the step
        builds and loads nothing for it; "" for a typed model and with nothing applied."""
        draft = self._draft()
        return "" if draft is None or self._on_its_kernel() else model_label(getattr(draft, "model", ""))

    def _held(self) -> tuple:
        """The configuration and the prior the step holds, or ``(None, None)``: the one is held only with the other."""
        session = getattr(self._screen, "session", None)
        prior = getattr(session, "inf_prior", None)
        return (getattr(session, "cfg", None), prior) if prior is not None else (None, None)

    def _typed(self) -> bool:
        """Whether the build reads the limits typed by hand: a choice of the build alone."""
        return self.view == "build" and self.typed_tick.isChecked()

    def _bounds_chosen_value(self) -> tuple:
        """What the bounds row shows now: the file selected, with when it was written as the last reading found it, or
        the limits typed by hand. The moment is compared only with a moment the step holds. With no file selected while
        the step holds bounds the list cannot select (limits typed by hand, a file of another folder), nothing on the
        form says otherwise: what is held."""
        if self._typed():
            return "typed", self._grid_limits()
        key, held = self.bounds_picker.key(), self._bounds_held_value()
        if not key and held is not NOT_HELD and (held[0] == "typed" or Path(held[1]).is_absolute()):
            return held
        if held is NOT_HELD or held[0] != "file" or held[2] is None:
            return "file", key, None
        built = self._candidate_key
        written = built[3] if built and built[0] == "file" and built[2] == self.bounds_picker.selected_path() else None
        return "file", key, written if written is not None else held[2]

    def _bounds_held_value(self):
        """What the step holds of the bounds row: the file its configuration was built on, with when the file was
        written as that configuration was built when the page built it, else None; or the limits typed by hand;
        ``NOT_HELD`` while it holds no prior."""
        cfg, prior = self._held()
        if prior is None or held_value(cfg, "sources") is NOT_HELD:
            return NOT_HELD
        try:
            key = bounds_in_use(cfg)
            if key:
                return "file", key, self._held_at[1] if self._held_at[0] is cfg else None
            return NOT_HELD if held_value(cfg, "params_dict") is NOT_HELD else ("typed", _limits(cfg))
        except Exception:                    # noqa: BLE001 -- what a session holds may be anything
            return NOT_HELD

    def _grid_limits(self) -> tuple:
        """The limits typed by hand, as plain values to compare; None where a field reads as no number."""
        try:
            params, rescale, forcing = self.bounds_grid.to_dicts()
        except Exception:                    # noqa: BLE001 -- a grid with a field that reads as nothing
            return ()
        return tuple((section, name, lo, hi) for section, held in (("params_dict", params), ("rescale_params", rescale),
                                                                    ("force_params_dict", forcing))
                     for name, (_value, (lo, hi)) in held.items())

    def _bounds_words(self, value) -> str:
        """The bounds held, as the line under the row names them: the file, said as it was before it was edited when
        the file selected is the same and was written since."""
        if value[0] != "file":
            return TYPED_BY_HAND
        chosen = self._bounds_chosen_value()
        edited = chosen[0] == "file" and chosen[1] == value[1] and chosen[2] != value[2]
        return EDITED_IN_USE.format(_named(value[1])) if edited else _named(value[1])

    def _prior_words(self, value) -> str:
        found = self.prior_picker.combo.findData(value)
        if found >= 0:
            return self.prior_picker.combo.itemText(found)
        return record_words.label_of(self._held()[1]) or str(value)

    # ── what a page answers ──
    def main_words(self) -> str:
        return LOAD_WORDS if self.view == "saved" else build_words(
            self._took, self._took_of, getattr(self._draft(), "model", None))

    def nothing_to_apply(self) -> bool:
        """The saved view holds the prior selected, built on the file selected: a load would change nothing."""
        return (self.view == "saved" and self._held()[1] is not None
                and not any(row.changed() for row in self.selection_rows()))

    def selection_rows(self) -> tuple:
        """The bounds file, or the limits typed by hand, said under the row that chooses them, the list or the tick; and
        in the saved view the prior selected."""
        rows = [SelectionRow(self._candidate_row(), self._bounds_held_value, self._bounds_chosen_value,
                             self._bounds_words)]
        if self.view == "saved":
            prior = self._held()[1]
            rows.append(SelectionRow("prior", lambda: held_value(prior, "id"), self.prior_picker.key,
                                     self._prior_words))
        return tuple(rows)

    def plan_fields(self) -> dict:
        return {"bounds": self._bounds_field, **{key: self.form.rows[key] for key, _ in _KNOB_RULES}}

    def plan_read(self, applied: bool) -> dict:
        """What a run reads of this step: the bounds of the configuration in use; or the bounds the build reads, and in
        the build view the seven settings, which a load does not read. While a plan's file waits for another model
        than the one whose folder the list stands in, the file the build reads is named with its model's folder: it is
        then no plan's file, whatever its name. Standing in the plan's own model's folder, it is compared by its
        name."""
        if applied:
            cfg, prior = self._held()
            if prior is None:
                return {}
            key = bounds_in_use(cfg)
            return {"bounds": plans.TYPED if key == "" else _named(key) if key else None}
        fields_ = self.plan_fields()
        keys = (key for key, _ in _KNOB_RULES) if self.view == "build" else ()
        built = self.bounds_built()
        if self._pending is not None and isinstance(built, str) and not self._on_the_plans_folder():
            # The model's folder holds the folder of its bounds files the list stands in.
            built = plans.FileIn(built, Path(self.bounds_picker.base_path).parent.name)
        return {"bounds": built, **{key: fields_[key].value() for key in keys}}

    def _on_the_plans_folder(self) -> bool:
        """Whether the list stands in the folder of the model a plan's file that waits was filled for, else of the model
        on step 1's form: with nothing applied the list stands in the folder of the model step 1 opens on."""
        shown = getattr(getattr(self._screen, "config_panel", None), "model_combo", None)
        model = self._pending_model or (shown.currentText() if shown is not None else None)
        return model is not None and Path(self.bounds_picker.base_path) == bounds_folder_of(model)

    def bounds_built(self):
        """The bounds a build reads now: the limits typed by hand, the file the list selects by its name with forward
        slashes, or None; never a plan's file that waits, which the build does not read until step 1 applies its
        model."""
        if self._typed():
            return plans.TYPED
        key = self.bounds_picker.key()
        return _named(key) if key else None

    def in_use_words(self) -> tuple:
        cfg, prior = self._held()
        if prior is None:
            return "", NOTHING_HELD_YET_TEXT if self._draft() is None else NOTHING_HELD_TEXT
        manifest = getattr(prior, "manifest", None)
        inputs, made_for = getattr(manifest, "inputs", None), getattr(manifest, "config", None)
        built_on = recorded_file(inputs.get("bounds") if isinstance(inputs, dict) else None)
        keys = made_for.get("param_keys") if isinstance(made_for, dict) else None
        if not isinstance(keys, (list, tuple)):
            keys = [*(getattr(cfg, "params_dict", None) or {}), *(getattr(cfg, "rescale_params", None) or {})]
        return prior_in_use(record_words.label_of(prior), built_on, len(keys))

    def problems(self) -> dict:
        """Every rule of the build the form breaks now, by field key in the order a press reads them: the line under the
        field, built from its row's label, and what the press says, the same with the value it found and the usual one.
        A load reads none of the seven settings, so the saved view breaks none of them."""
        found = {}
        if self.view != "build":
            return found
        rows = self.form.rows
        for key, minimum in _KNOB_RULES:
            row = rows[key]
            said = row.reading()
            if said is not None:
                found[key] = (said, f"{said[:-1]}{default_clause(key)}." if said.endswith(" is blank.") else said)
                continue
            value = row.value()
            if value is None:
                continue
            if isinstance(value, float) and not math.isfinite(value):
                line = f"{row.label_text()} must be a finite number."
            else:
                try:
                    _check_knob(key, value, minimum)
                    continue
                except Refusal:
                    line = f"{row.label_text()} must be {_rule_words(minimum)}."
            found[key] = (line, f"{line[:-1]}; got {_shown(value)}{default_clause(key)}.")
        if self._typed():
            trouble = self.bounds_grid.problems()
            if trouble:
                said = trouble[0] if self.bounds_grid.is_loaded() else self._grid_trouble or trouble[0]
                found["bounds_typed"] = (said, said)
        return found

    def facts_from_form(self) -> tuple:
        """The facts of the step as the form, the session and the last reading stand: the rules under their fields; the
        candidate's trouble beside the list; the bounds file and the saved prior, as the last reading read them; what a
        build costs and takes; the configuration in use's attention lines; step 1's changes not applied; the name and
        the note."""
        found = self.problems()
        for key, row in self.form.rows.items():
            if row.widget is None or key in ("name", "note"):
                continue
            if key in found:
                row.set_line("err", found[key][0])
            elif key == self._candidate_row():
                row.set_line("err" if self._candidate_error else "", self._candidate_error)
            else:
                row.set_line("", "")
            row.set_origin(KEPT if row.kept else "")
        read, build = self._read, self.view == "build"
        field_facts = [Fact("err", line, TYPED_BLOCKS if key == "bounds_typed" else SETTING_BLOCKS)
                       for key, (line, _said) in found.items()]
        names = [] if not build or self.names is None else [fact for fact in (self.names.name_fact(),
                                                                                self.names.note_fact()) if fact]
        bounds_error, bounds_blocks = self._bounds_trouble()
        prior_error, prior_blocks = "", PRIOR_BLOCKS
        if not build and self.prior_picker.key():
            prior_error = read.get("prior_error", "")
        elif not build:
            prior_error, prior_blocks = ((NO_PRIOR_TEXT, NO_PRIOR_BLOCKS) if self.prior_picker.has_entries()
                                         else (NONE_SAVED_TEXT, NONE_SAVED_BLOCKS))
        candidate = self._candidate
        batch = self.form.rows["sweep_batch"].value() or getattr(getattr(candidate, "hw", None), "batch_size", None)
        values = {key: self.form.rows[key].value() for key in ("num_iterations", "max_sets", "stability_units")}
        steps = None
        if candidate is not None and build and isinstance(values["stability_units"], (int, float)):
            try:
                steps = int(values["stability_units"] / candidate.dt_nd_min)
            except Exception:                # noqa: BLE001 -- a configuration that cannot say its step
                steps = None
        cost_ok = build and not found.keys() & {"num_iterations", "sweep_batch", "max_sets", "stability_units"}
        return prior_facts(
            view=self.view, needs=self._draft() is None, bounds_error=bounds_error, bounds_blocks=bounds_blocks,
            prior_error=prior_error, prior_blocks=prior_blocks, record_model=read.get("record_model"),
            model=getattr(self._draft(), "model", None), own_screen=self._on_its_kernel(),
            unlisted=self._unlisted_model(),
            built_on=read.get("built_on"),
            selected=_named(self.bounds_picker.key()),
            edited=read.get("edited", False),
            same_box=read.get("same_box", True),
            rounds=values["num_iterations"] if cost_ok else None, batch=batch if cost_ok else None,
            stable=values["max_sets"] if cost_ok else None, steps=steps, took=self._took, took_of=self._took_of,
            attention=self._attention(),
            others_pending=self._others_pending(), name_facts=names, field_facts=field_facts,
            plan_lines=self.plan_lines())

    def _candidate_row(self) -> str:
        return "bounds_typed" if self._typed() else "bounds"

    def _bounds_trouble(self) -> tuple:
        """Why the bounds chosen cannot be used, and the words beside the button; ``("", "")`` when they can, while a
        configuration handed to a load stands for them (the page's own is not the one that load hands the run), and
        while the saved view shows what is in use with nothing to apply, whatever the list of bounds files shows: after
        a Resume of limits typed by hand or of a file of another folder it selects no file, and no load is to be
        made."""
        if self._draft() is None or self._standing is not None or self.nothing_to_apply() or self._model_gone():
            return "", ""                        # with its model gone, the step says that alone
        if not self._typed() and not self.bounds_picker.key():
            return NO_BOUNDS_TEXT, NO_BOUNDS_BLOCKS
        if self._candidate_error:
            return self._candidate_error, (TYPED_BLOCKS if self._typed() and self._candidate_blocks == BOUNDS_BLOCKS
                                           else self._candidate_blocks)
        return "", ""

    def _attention(self) -> list:
        """What a person should know, before a press or after it: a prior screened at other frames than the experiment's
        (``_screened_elsewhere``); a frame that is a coarse step for the model; then, of the configuration in use, its units
        declared against the pipeline's own, and each scale of a drive the experiment never draws, said of what the
        configuration was built on: the file the list selects, else the limits typed by hand or the file by its path, as a
        Resume's configuration may hold. Never raises."""
        return [*self._screened_elsewhere(), *self._coarse(), *self._attention_in_use()]

    def _coarse(self) -> list:
        """That one frame of the experiment is a coarse step for the model, over the limits chosen, or those in use while
        none are."""
        now = self._candidate if self._candidate is not None else self._held()[0]
        try:
            said = frame_steps.coarse_step(now.frame_interval, now.frame_interval * now.t_scale_bounds[1] / now.dt_exp)
        except Exception:                    # noqa: BLE001 -- what a session holds may be anything
            return []
        return [said] if said else []

    def _screened_elsewhere(self) -> list:
        """The prior in use, and the saved one selected where it is another, when it was screened at another frame interval
        than the experiment step 1 holds records at, each with both."""
        cfg, prior = self._held()
        now = self._candidate if self._candidate is not None else cfg
        if now is None:
            return []
        said, selected = [], self._read.get("screened_at") if self.view == "saved" else None
        try:
            if getattr(prior, "manifest", None) is not None:
                said.append(frame_steps.other_interval(frame_steps.screened_at(prior.manifest), now.frame_interval,
                                                       "The prior in use"))
            if selected is not None and self.prior_picker.key() != getattr(prior, "id", None):
                said.append(frame_steps.other_interval(selected, now.frame_interval, "The saved prior selected"))
        except Exception:                    # noqa: BLE001 -- what a session holds may be anything
            pass
        return [sentence for sentence in said if sentence]

    def _attention_in_use(self) -> list:
        cfg, _prior = self._held()
        if cfg is None:
            return []
        try:
            said = [str(line) for line in cfg.check_unit_consistency()]
        except Exception:                    # noqa: BLE001 -- what a session holds may be anything
            said = []
        try:
            unread = ({} if self._experiment is None
                      else set_models.never_read(self._experiment, cfg.model, cfg.rescale_params))
            built, quiet = bounds_in_use(cfg), self._experiment is None or not self._experiment.family.driven
            text = (FORCE_SCALE_TYPED_TEXT if not built else
                    FORCE_SCALE_TEXT if not self._typed() and _named(self.bounds_picker.key()) == _named(built)
                    else FORCE_SCALE_FILE_TEXT)
            for scale, drives in unread.items():
                said.append(text.format(
                    scale=scale, file=_named(built) if built else "",
                    reads=READS_NO_DRIVE if quiet else READS_NOT_THIS_DRIVE.format(" or ".join(drives)),
                    drives="drives" if quiet else "that drive" if len(drives) == 1 else "those drives"))
        except Exception:                    # noqa: BLE001
            pass
        return said

    # ── the reading of the disk and the card ──
    def read_disk(self) -> None:
        """The two lists read again, but at the reading after the typing stops; the candidate the press would hand the
        run, built once for each bounds file as it stands and each draft; what it is; the experiment step 1 holds; and, for
        the view shown, the saved prior's record, or how long the last build took, and of which model it was."""
        self._read = {}
        self._read_the_experiment()
        if not self._lists_wait:
            self._read_the_lists()
        self._build_candidate()
        self._say_the_file()
        if self.view == "saved":
            self._read_the_record()
        else:
            self._read_the_last_build()

    def _read_the_experiment(self) -> None:
        """The experiment step 1 holds; None with nothing applied, and for one that cannot be read, which the candidate's
        own trouble says."""
        read = getattr(self._draft(), "read_experiment", None)
        try:
            self._experiment = None if read is None else read()
        except Refusal:
            self._experiment = None

    def _read_the_last_build(self) -> None:
        """How long the newest build of the model step 1 holds took; with none, the newest build of any, and its model."""
        folder, model = controller().folder(), getattr(self._draft(), "model", None)
        last, of = history.duration(folder, "Prior build"), history.model_of_last(folder, "Prior build")
        mine = history.duration(folder, "Prior build", model=model) if model else None
        self._took, self._took_of = (last, of) if mine is None else (mine, None if of == model else model)

    def list_models(self) -> None:
        """The models were read again: so are the bounds files of the one applied, whose folder may have come back."""
        self.bounds_picker.refresh()

    def moved_by_itself(self, selection) -> bool:
        """The bounds file, while the model applied is gone and its folder of them with it."""
        model = getattr(self._draft(), "model", None)
        return selection.key == "bounds" and not self.bounds_picker.key() and registry.get(model) is None

    def _read_the_lists(self) -> None:
        """The bounds files of the model's folder and the saved priors, listed again: a file or a record written by
        another program comes in. Each list keeps its selection and says it only when it moved."""
        self.bounds_picker.refresh()
        self.prior_picker.refresh()

    def _timer_fired(self) -> None:
        """The reading after the typing stops reads what the typing changed and neither list: a person typing adds no
        file, and the saved list takes longer to read the more priors are saved. Every other reading reads both."""
        self._lists_wait = True
        try:
            super()._timer_fired()
        finally:
            self._lists_wait = False

    def _build_candidate(self) -> None:
        """The configuration of the draft held and the bounds chosen, built again only when either changed, a file by
        its path and the moment it was written, the experiment's file among them; its trouble in a sentence when it
        cannot be built, with the words beside the button."""
        draft = self._draft()
        if draft is None or self._model_gone():
            self._candidate, self._candidate_key, self._candidate_error = None, None, ""
            return
        if self._typed():
            if self._grid_trouble:
                self._load_the_grid()                # the file may have been mended since
            if self.bounds_grid.problems():
                self._candidate, self._candidate_key, self._candidate_error = None, None, ""
                return
            source = {"bounds_dicts": self.bounds_grid.to_dicts()}
            key = ("typed", draft, repr(source["bounds_dicts"]), _experiment_written(draft))
        else:
            path = self.bounds_picker.selected_path()
            if not path:
                self._candidate, self._candidate_key, self._candidate_error = None, None, ""
                return
            source = {"bounds_path": path}
            key = ("file", draft, path, _written(path), _experiment_written(draft))
        if key == self._candidate_key:
            return
        self._candidate_key = key
        self._candidate, self._candidate_error, self._candidate_blocks = _configuration_on(draft, **source)

    def _say_the_file(self) -> None:
        """What the bounds file is, under its list, from the candidate built on it: never what a posterior trained on it
        reads, for the draft trains for an experiment, which records it."""
        cfg = self._candidate
        words = ""
        if cfg is not None and not self._typed():
            try:
                forcing = True if cfg.has_forcing else None if set_models.is_typed(cfg.model) else False
                words = bounds_words(list(cfg.params_dict), list(cfg.rescale_params), forcing, None)
            except Exception:                # noqa: BLE001 -- a configuration that cannot say what it is
                words = ""
        self.file_line.set_text(words)
        self.file_line.setVisible(bool(words))

    def _read_the_record(self) -> None:
        """The saved prior selected, as its record says it: its model, and the bounds file it was built on against the
        one selected."""
        key = self.prior_picker.key()
        self.prior_line.set_text("")
        self.prior_line.setVisible(False)
        if not key:
            return
        try:
            manifest = default_store().get("prior", key)
            gmm = manifest.body["gmm"]
        except Exception as error:           # noqa: BLE001 -- a record that cannot be read is said, not raised
            self._read["prior_error"] = f"The prior cannot be read: {type(error).__name__}: {error}"
            return
        if self._on_its_kernel() and is_earlier(manifest):
            self._read["prior_error"] = str(refused_as_earlier("prior", manifest.name or manifest.id))
            return
        recorded = (manifest.inputs or {}).get("bounds")
        self._read["record_model"] = (manifest.config or {}).get("model")
        self._read["built_on"] = recorded_file(recorded)
        self._read["screened_at"] = frame_steps.screened_at(manifest)
        path = self.bounds_picker.selected_path()
        if path and isinstance(recorded, dict) and self._read["built_on"] is not None:
            try:
                # The same file when both paths name one place now: a record's path from before the inputs moved
                # into each model's own folder names the file where it stood then.
                selected = file_ref(path, relative_to=config.RESOURCES_ROOT)
                self._read["edited"] = (config.resolve_recorded(selected["path"])
                                        == config.resolve_recorded(str(recorded["path"]))
                                        and selected["sha256"] != recorded.get("sha256"))
            except Exception:                # noqa: BLE001 -- a file gone since it was listed
                self._read["edited"] = False
        against = self._candidate if self._standing is None else self._standing
        self._read["same_box"] = against is not None and _same_box(gmm, against)
        keys = (manifest.config or {}).get("param_keys") or []
        self.prior_line.set_text(saved_prior_words(_made(manifest.created), self._read["record_model"] or "", len(keys),
                                                   self._read["built_on"]))
        self.prior_line.setVisible(True)

    # ── the views ──
    def show_view(self, view: str) -> None:
        """Show "saved", a saved prior to load, or "build", a new prior to build: each its rows and its main button, its
        facts read once the typing has stopped."""
        self._view_chosen = True
        self._apply_view(view)
        self._edited()

    def _apply_view(self, view: str) -> None:
        if view not in ("saved", "build"):
            raise ValueError(f"no such view of the Prior step: {view!r}")
        self.view = view
        build = view == "build"
        self.switch_button.setText(style.access_key(TO_SAVED if build else TO_BUILD))
        rows = self.form.rows
        rows["prior"].set_shown(not build)
        for key in _BUILD_ROWS:
            rows[key].set_shown(build)
        for row in self._names.rows.values():
            row.set_shown(build)
        self.form.side.setVisible(build)
        self.names = self._names if build else None
        self._typed_shown()

    def _switch(self) -> None:
        self.show_view("saved" if self.view == "build" else "build")

    @reported(QWidget.showEvent)
    def showEvent(self, event):
        """The first time the page comes into sight it opens on a saved prior to load when one is saved, else on a new
        one to build: the list of saved priors is read for it, which a run does not forbid. Each time it comes into
        sight with no run live, the two lists are read again, by the reading when the page has one to make, else on
        their own and drawn: a list that gained its first record moves no selection, and says nothing itself."""
        if not self._view_chosen:
            self._view_chosen = True
            self.prior_picker.refresh()
            self._apply_view("saved" if self.prior_picker.has_entries() else "build")
            self.redraw()
            self._tell_the_rail()
        reads = self.stale
        super().showEvent(event)
        if not reads and not controller().is_live():
            self._read_the_lists()
            self.redraw()

    # ── the choices ──
    def _bounds_chosen(self, _index: int = 0) -> None:
        """Another bounds file selected: what was said of the last one goes, a plan's file that waited is no longer
        wanted, and the limits typed by hand follow it, unless it is the one they were loaded from, back in its folder: no
        file holds what was typed since."""
        self.gone_line.setVisible(False)
        self.file_line.setVisible(False)
        self._stop_waiting()
        if self.typed_tick.isChecked() and self._grid_from != self.bounds_picker.selected_path():
            self._load_the_grid()

    def _typed_toggled(self, _on: bool = False) -> None:
        """The limits typed by hand, under the tick: loaded from the file selected the first time, and kept after; a
        plan's file that waited is no longer wanted."""
        if self.typed_tick.isChecked():
            self._stop_waiting()
        if self.typed_tick.isChecked() and self._grid_from != self.bounds_picker.selected_path():
            self._load_the_grid()
        self._typed_shown()

    def _typed_shown(self) -> None:
        on = self.typed_tick.isChecked()
        self.bounds_grid.setVisible(on)
        self.typed_note.setVisible(on)

    def _load_the_grid(self) -> None:
        """Fill the limits typed by hand from the file selected, read as it stands, so that a broken one can be mended
        here: a name whose limits cannot be read stands blank. A file that cannot be read, or that gives no parameter,
        empties them, since those of the file before it are not its own, and why is said under the tick
        (``problems``)."""
        path = self.bounds_picker.selected_path()
        self._grid_trouble = ""
        if not path:
            return
        parts, trouble = _read_as_it_stands(path)
        if parts is None or not parts[0]:
            self._grid_trouble, self._grid_from, parts = trouble, None, ({}, {}, {})
        else:
            self._grid_from, self._grid_model = path, getattr(self._draft(), "model", None)
        if parts[0] or self.bounds_grid.is_loaded():     # empty already, they are left alone: a load asks for a reading
            self.bounds_grid.load(*parts)
            self._a_stop_joined()

    def on_draft_set(self, draft) -> None:
        """Step 1 applied: the list of bounds files points at the folder a configuration of the model is built from, its
        own, its selection kept where that folder holds it, else the file that came into use last for this model, which
        is said when it has gone; a plan's bounds file that waits, which waits only for the model it was filled for, is
        selected
        by its name in that folder before either, and said in the plan's words when it is not there; for another model
        it is let go, unsaid; the limits typed by hand follow, and those of another model go, though no file of this one
        takes their place."""
        model = getattr(draft, "model", None)
        folder = bounds_folder_of(model if model else opening_model())
        pending = self._pending if self._pending_model == model else None
        self._stop_waiting()
        key = self.bounds_picker.key() if Path(folder) == Path(self.bounds_picker.base_path) else ""
        if not key and self._bounds_pick[0] == model:
            key = self._bounds_pick[1]
        self.bounds_picker.repoint(folder, key)
        if pending is not None:
            found = self.entry_named(pending)
            self.bounds_picker.restore_key(found)
            said, kept = ("" if found else PLAN_GONE_TEXT.format(pending)), False
        else:
            gone = bool(key) and self.bounds_picker.key() != key
            said = GONE_TEXT.format(_named(key)) if gone else ""
            kept = not gone and bool(key) and self._kept_pick == (model, key)
        self.gone_line.set_text(said)
        self.gone_line.setVisible(bool(said))
        self.form.rows["bounds"].kept = kept
        if self._kept_pick is not None and self._kept_pick[0] == model:
            self._kept_pick = None               # given back to its model: kept from last time until touched
        self._grid_from = None
        if self.bounds_grid.is_loaded() and self._grid_model != model:
            self.bounds_grid.load({}, {}, {})
            self._grid_model = None
            self._a_stop_joined()
        if self.typed_tick.isChecked():
            self._load_the_grid()
        self._edited()

    # ── a plan's bounds file ──
    def entry_named(self, name: str) -> str:
        """The list's entry whose name is ``name``, both read with forward slashes, whichever way ``name`` is spelled
        (a kept training's record gives a Resume forward slashes; a run's history and the key remembered from last time
        give the computer's own separator); "" when it lists none."""
        combo, wanted = self.bounds_picker.combo, _named(str(name))
        return next((combo.itemData(at) for at in range(combo.count())
                     if isinstance(combo.itemData(at), str) and _named(combo.itemData(at)) == wanted), "")

    def take_plans_bounds(self, name: str) -> None:
        """A plan's bounds file, filled: the limits typed by hand no longer read, and the file selected now when the
        model on step 1's form is the one applied, else held for the model it was filled for until step 1 applies it,
        and let go when step 1 is applied with another model."""
        self.typed_tick.setChecked(False)
        screen = self._screen
        shown = getattr(getattr(screen, "config_panel", None), "model_combo", None)
        applied = getattr(self._draft(), "model", None)
        if self._draft() is not None and shown is not None and applied == shown.currentText():
            self._stop_waiting()
            self.bounds_picker.refresh()
            entry = self.entry_named(name)
            self.bounds_picker.restore_key(entry)
            self.gone_line.set_text("" if entry else PLAN_GONE_TEXT.format(name))
            self.gone_line.setVisible(not entry)
        else:
            self.pending_bounds(name, shown.currentText() if shown is not None else None)
        self.form.rows["bounds"].kept = False

    def pending_bounds(self, name: str, model: "str | None" = None) -> None:
        """Hold a plan's bounds file, by its name with forward slashes, until step 1 applies ``model``, the model on its
        form the plan was filled for (that model when none is named): it is then selected in that model's folder, and
        only then. Said under the list while it waits; a file chosen in the list, limits typed by hand, step 1 applied
        with another model, or the plan in use gone or replaced by another model's take its place."""
        if model is None:
            shown = getattr(getattr(self._screen, "config_panel", None), "model_combo", None)
            model = shown.currentText() if shown is not None else None
        self._pending, self._pending_model = name, model
        self.waiting_line.set_text(WAITING_TEXT.format(name))
        self.waiting_line.setVisible(True)
        self.redraw()

    def waiting_file(self) -> "str | None":
        """The plan's bounds file that waits for step 1 to apply its model, by its name; None while none waits."""
        return self._pending

    def waiting_model(self) -> "str | None":
        """The model the plan's bounds file that waits was filled for; None while none waits."""
        return self._pending_model if self._pending is not None else None

    def let_the_plans_file_go(self) -> None:
        """The plan in use let go, or replaced by another model's: its bounds file that waits goes with it, for the
        model applied next has its own file."""
        self._stop_waiting()

    def _stop_waiting(self) -> None:
        """No plan's bounds file waits any longer."""
        self._pending, self._pending_model = None, None
        line = getattr(self, "waiting_line", None)
        if line is not None:
            line.setVisible(False)

    # ── the press ──
    def _read_knobs(self) -> dict:
        """The seven settings, read through the rules: the first broken is refused, and nothing changes."""
        for key, (_line, said) in self.problems().items():
            raise Refusal(said, field=key)
        return {key: self.form.rows[key].value() for key, _ in _KNOB_RULES}

    def _release_asked(self, build: bool) -> bool:
        """With a posterior held, ask before another prior lets it go, and the observation with it; True to go on."""
        session = self.session
        posterior, observation = getattr(session, "posterior", None), getattr(session, "observation", None)
        if posterior is None:
            return True
        held = [record_words.phrase_of("posterior", posterior)]
        if observation is not None:
            held.append(record_words.phrase_of("observation", observation))
        several = len(held) > 1
        sentence = RELEASE_TEXT.format(" and ".join(held), "They belong" if several else "It belongs",
                                       "them" if several else "it", "is built" if build else "has loaded",
                                       "Each stays" if several else "It stays")
        return ask(self, BUILD_TITLE if build else LOAD_TITLE, sentence, KEEP_POSTERIOR,
                   BUILD_RELEASE if build else LOAD_RELEASE)

    def main_pressed(self) -> None:
        """Load the saved prior selected, or build a new one, on the candidate the press's reading holds: asked first
        when a posterior is held. Nothing is held until the run returns its prior."""
        candidate = self._candidate
        if candidate is None or self._draft() is None or not self._on_its_kernel():
            return                               # the facts say why, and the button is greyed with them
        build = self.view == "build"
        if build:
            try:
                knobs = self._read_knobs()
            except Refusal as refused:
                self._refusal(refused)
                return
            kwargs = dict(name=self._names.name_value(), note=self._names.note_value(), if_name_taken="unnamed", **knobs)
        else:
            key = self.prior_picker.key()
            if not key:
                return
        if not self._release_asked(build):
            return
        self._dispatched, self._dispatched_key = candidate, self._candidate_key
        if build:
            self._dispatch_build(candidate, kwargs)
        else:
            self._dispatch_load(candidate, key)

    def _dispatch_build(self, cfg, kwargs: dict) -> bool:
        """The build on ``cfg``, on the typed model's own kernel (``set_prior.build_set_prior``), its prior read back as
        the model's set training takes it once it is built, on the run's own thread (``_read_back_prior``). True when its
        run was started."""
        from core.SBI import set_prior
        self._for_a_set_training = True
        self._read_back = {}
        kwargs = {_KERNEL_KEYWORDS.get(key, key): value for key, value in kwargs.items()}
        return self.dispatch(set_prior.build_set_prior, cfg, provide_fig_sink=True, on_result=self._on_prior,
                             then=partial(_read_back_prior, cfg, self._read_back), **kwargs)

    def _dispatch_load(self, cfg, ref: str) -> bool:
        """The load of the saved prior ``ref`` with ``cfg``, as the typed model's set training takes it. True when its
        run was started."""
        from core.SBI import set_records
        self._for_a_set_training = False
        return self.dispatch(set_records.load_training_prior, default_store(), cfg, ref, on_result=self._on_prior)

    def load_record(self, ref: str, candidate=None) -> bool:
        """Load the saved prior ``ref`` as "Load this prior" does, with the bounds file selected, for a caller that
        asked its own question first: the saved view shown and read, so that the list holds a record saved since by
        another program, ``ref`` selected, the facts read, and the load started unless they block it. ``candidate`` is
        the configuration the caller holds for it (a kept training's, rebuilt from its record), handed the load in place
        of the page's own and put in use with the prior: it stands for the bounds while the load reads its facts, so
        that limits typed by hand, or a file the list does not hold, need no file chosen. True when its run was started.
        While a run is live it changes nothing: neither the view, nor the list, nor what is held."""
        if controller().is_live():
            return False
        self._by_keyboard = False                # no key pressed this load
        self._standing = candidate              # what the load reads stands for the bounds, every other check kept
        try:
            self.show_view("saved")
            self.read_facts()
            self.prior_picker.restore_key(ref)
            self.read_facts()
            cfg = self._candidate if candidate is None else candidate
            if self.prior_picker.key() != ref or not self.foot.main_button.isEnabled() or cfg is None:
                return False
            self._dispatched, self._dispatched_key = cfg, self._candidate_key if candidate is None else None
            return self._dispatch_load(cfg, ref)
        finally:
            self._standing = None

    def run_spec(self, fn, *args, **kwargs) -> RunSpec:
        """The prior's build on a typed model's own kernel, which writes a prior; or the load a set training's prior is
        read by, which writes nothing, keeps no file and stops without a question."""
        held = sys.modules.get("core.SBI.set_records")
        if held is not None and fn is getattr(held, "load_training_prior", None):
            return RunSpec("Prior load", _PLACE, stop_button="Stop loading", loads_only=True, keeps_files=False,
                           stop_asks=False)
        kernel = sys.modules.get("core.SBI.set_prior")
        if kernel is not None and fn is getattr(kernel, "build_set_prior", None):
            return RunSpec("Prior build", _PLACE, name=kwargs.get("name", ""), stop_button="Stop the prior build…",
                           kinds=("prior",), settings={"model": getattr(self._draft(), "model", None)})
        return super().run_spec(fn, *args, **kwargs)

    def _on_prior(self, payload) -> None:
        """The run returned its prior, while it is still live: the prior and the candidate it was made on come into
        use, and nothing is read here. A build for a typed model returns the prior it made on the model's own kernel,
        which comes into use as the run read it back on its own thread, as the model's set training takes it; one that
        training cannot take, refused or failing any other way as it was read, stays saved, not in use, and why is said
        when the run has ended."""
        if self._for_a_set_training:
            read = self._read_back.pop(getattr(payload, "id", ""), None)
            if isinstance(read, str):
                self._not_taken = read
                return
            if read is not None:
                payload = read
        self._made = payload
        self._screen.take_prior(self._dispatched, payload)

    def _run_ended(self, status) -> None:
        """A run has ended. One of this page's that returned its prior: the saved list read again and moved to it, its
        bounds file remembered as the last in use, and after a build the name and the note emptied, with a word when
        the record came back under another name. Then the reading."""
        made, self._made = self._made, None
        not_taken, self._not_taken, self._for_a_set_training = self._not_taken, "", False
        if not_taken:
            self.in_use.say(Fact("warn", NOT_TAKEN_TEXT.format(not_taken)))
        if made is not None:
            cfg, built = self._dispatched, self._dispatched_key
            self._held_at = (cfg, built[3] if built and built[0] == "file" else None)
            key = bounds_in_use(cfg)
            if key:
                self._bounds_pick, self._kept_pick = (getattr(cfg, "model", ""), key), None
            self.prior_picker.refresh()
            self.prior_picker.restore_key(getattr(made, "id", "") or "")
            if self.view == "build":
                typed = self._names.name_value()
                self._names.clear()
                got = getattr(made, "name", "")
                if typed and got != typed:
                    self.in_use.say(Fact("warn", SAVED_WITHOUT_NAME.format(typed)))
        self._dispatched = self._dispatched_key = None
        super()._run_ended(status)

    def refresh_local_gates(self) -> None:
        """What the step holds and what follows from it, and the way on to Training once a prior is in use."""
        super().refresh_local_gates()
        self.switch_button.setVisible(not none_to_infer())    # with no model there is no prior to load or to build
        held = self._held()[1] is not None
        self.set_next(GO_TO_TRAINING if held else "", "training" if held else None)

    def set_controls_enabled(self, enabled: bool) -> None:
        """A run locks the form, the foot's two buttons, and the way between the two views."""
        self.switch_button.setEnabled(enabled)
        super().set_controls_enabled(enabled)

    # ── what is remembered ──
    def restore_settings(self, qs) -> None:
        """The bounds file and the prior that came into use last with a draft of the new design, put back as choices,
        never applied, and marked kept from last time until they are touched. The bounds file waits for step 1 to apply
        the model applied last, whose folder of bounds files holds it; a file no longer there is said. What the earlier
        design remembered, as an older PRISM wrote it, is read by nothing."""
        model = settings.get_str(qs, SETS_MODEL_KEY, "")
        self._bounds_pick = self._kept_pick = (model, settings.get_str(qs, SETS_BOUNDS_KEY, ""))
        prior = settings.get_str(qs, SETS_PRIOR_KEY, "")
        self.prior_picker.restore_key(prior)
        self.form.rows["prior"].kept = bool(prior) and self.prior_picker.key() == prior
