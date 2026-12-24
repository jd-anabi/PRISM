"""Parameter inference: its six steps over ONE shared SbiSession, each step a page of its own.

    Model and options -> Prior -> Training -> Checks -> Inference -> Narrowing round

The first step records the MODEL-level choices (the model, the experiment its posterior is trained for, the statistic
sets and the learned part, the units) as a ConfigDraft. The Prior step picks the BOUNDS file and turns that draft into
the SimConfig, because the bounds file is what declares which parameters are inferred, in what order and over what
range -- a SimConfig cannot exist without it.

The screen owns the session (the single source of truth); the steps read it through their ``_screen``
back-reference and never cache it. No step is ever disabled: one that cannot start yet still opens and can be
read, its buttons greyed by its own gate. ``refresh_gates`` runs every step's own gate after every run of a
step, then works out where each of the six steps stands, which the rail and Home show, and says so through
``states_changed``.

The screen also keeps the plan in use: where the forms of the steps were last filled from, which outlives the session
that step 1 replaces as it is applied, and what the steps' last reading found of that plan's file.

And it runs a chain of loads: step 1 applied with a model and its options, then each later step's own "Load this …" of
a saved record, one after the other, each once the one before has returned its record; Home's "Continue with these"
is one.
"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from core import config

from .. import chain, check_lineage, continuing, keys, outdated, record_words, remembered, set_readings
from .. import plans as window_plans
from ..load_chain import LoadChain
from ..panels.inference import resume as resuming
from ..panels.inference.prior_tab import bounds_in_use
from ..panels.inference_tabs import (ConfigPanel, InferPanel, PosteriorPanel, PriorPanel,
                                     TSNPEPanel, ValidatePanel)
from ..run.controller import controller
from ..session import SbiSession
from ..widgets.adaptive_stack import AdaptiveStack

#: A plan's setting of step 1 by its name in a draft, where the two differ.
_DRAFT_NAMES = {"units": "units_override"}
RESUME_WORDS = "Resume"
#: The name a kept narrowing round's Resume asks for.
ROUND_NAME_TITLE = "Name this narrowing round"
ROUND_NAME_TAKEN_TEXT = ("Its name, {}, has been taken by another posterior since it was kept. The posterior it makes "
                         "needs another.")
ROUND_NAME_TEXT = "This kept narrowing round has no name yet. A posterior needs one."
CONTINUE_WITH_WORDS = "Continue with these"
#: The question "Continue with these" asks when it would set what was chosen on the forms and not applied.
CONTINUE_WITH_TITLE = "Continue with these?"
CONTINUE_WITH_TEXT = ("This applies and loads what was in use last time. It sets these, which were chosen on the forms "
                      "and not applied:")
KEEP_WHAT_IS_THERE = "Keep what is there"
REPLACED_TEXT = "{}: {} becomes {}"
NO_PLAN_WORDS = "No plan"
#: Said under the heading of the page a press opened, when its chain of loads stopped before its end.
CHAIN_STOPPED_TEXT = "{} stopped at {}: {} was not {}. {} says why."
#: Said so when step 1 cannot take the model the chain names, which the step never shows, and so cannot say why itself.
CHAIN_CANNOT_TAKE_TEXT = "{} stopped at {}: {}."


@dataclass(frozen=True)
class ChecksHeld:
    """The screen's last reading of what the checks need: every check record read, the run history of the records
    folder in use, oldest first, the experiments of the model's folder by their digests, which tell what a record of an
    earlier build was read at, and when they were read; and what was in use then as the checks of a set posterior read
    it, their rows and their summary, which the Checks step, the chain of steps and Home show."""
    records: tuple
    histories: tuple
    files: dict
    read_at: datetime
    set_held: check_lineage.SetHeld
    set_rows: tuple
    set_summary: check_lineage.ChecksSummary


def _ident(record) -> "str | None":
    """A record's id, or None for none or a record that holds none."""
    ident = getattr(record, "id", None)
    return ident if isinstance(ident, str) and ident else None


def _a_set_fit(store, ident: str) -> str:
    """What the kept training ``ident`` is, by the design its identity names and the region it holds: "round" for a
    kept narrowing round on sets of recordings, "training" for another kept training on sets of recordings, "" for one
    of the earlier design; the store's own sentence for one that cannot be read, raised as it raises."""
    from core.SBI import set_fit_state
    body = store.get("fit", ident).body
    identity = body.get("identity")
    if not (isinstance(identity, dict) and identity.get("design") == set_fit_state.DESIGN):
        return ""
    return "round" if body.get("region") is not None else "training"


def _name_trouble(store, typed: str) -> "str | None":
    """Why the store would refuse ``typed`` as a posterior's name, in the window's words; None when it is free, or when
    the store cannot be read now (the training stage reads it again at its entry)."""
    from ..widgets.form import name_trouble
    return name_trouble("posterior", typed.strip(), store=store)


class InferenceScreen(QWidget):
    """Parameter inference: its six steps as pages over one shared SbiSession.

    Drives the workflow from a model to a narrowing round and owns its gating: ``refresh_gates`` runs every
    step's own gate after every run of a step, then the steps' states. Remembers the model and the experiment for
    training when the first step is applied with them; every other step remembers its own picks as each comes into
    use, and nothing is written at closing. ``states_changed`` carries the six steps' states each time they are worked out again.
    ``pages`` holds the six steps in their order, its height following the step shown; ``show_step`` shows one
    (``show_page`` is the same) and ``current_step`` (or ``current_page``) names the one shown.
    """
    states_changed = Signal(object)
    # A page asks the window to go somewhere: a part, and a page of it or None.
    navigate = Signal(str, object)
    # A page's "Go to the run" was pressed.
    go_to_run = Signal()
    # Step 1 asks for the page of an experiment: its model, and its name, "" for a new one.
    experiment_wanted = Signal(str, str)
    # Step 1 asks for a model where there is none, by the window's word for how: typed, or imported.
    model_wanted = Signal(str)

    def __init__(self, parent=None, *, plans: "Path | None" = None):
        super().__init__(parent)
        self.session = SbiSession()
        self._states = ()
        self.pending_shown = frozenset()         # the steps the states last worked out read as changed and not applied
        # The folder of the plans, one folder for each model under it; a test hands its own.
        self.plans_folder = Path(plans) if plans is not None else Path(window_plans.PLAN_FOLDER)
        self.plan_source = None                  # where the forms were last filled from: a plan, a record or a run
        self.plan_model = None                   # the model on step 1's form as the forms were filled from it
        self.plan_file = window_plans.UNREAD     # the plan file in use as the last reading found it: its hash, or None
        self._plan_hashes: dict = {}             # each plan file's hash, kept until the file is written again
        self.loads = None                        # the last chain of loads started, going or ended
        # A sentence said under the heading of one place, "home" or a step's key, until the next press or run: where a
        # chain of loads stopped, or why a press could not start one.
        self._notice = ("", "")
        # What the run history and the kept trainings offer, as last read: none before the first reading, and the last
        # kept while a run is live.
        self._offers: tuple = ()
        # The last reading of what the checks need (``read_checks``): none before the first, the last kept while a run
        # is live; the configuration the checks' words of it were last worked out for, with them; and the checks' rows
        # last worked out, with what was in use for them.
        self.checks_held: ChecksHeld | None = None
        self._set_rows_for: tuple = (None, None)
        self._recorded: tuple = (None, 0, "")   # what step 1 held at the last reading, its experiment's variables and digest
        # What was held as the models were last asked after it, and what of it can no longer be gone on from.
        self._told_otherwise: tuple = ((None,) * 4, {})

        self.config_panel = ConfigPanel(self)
        self.prior_panel = PriorPanel(self)
        self.posterior_panel = PosteriorPanel(self)
        self.validate_panel = ValidatePanel(self)
        self.infer_panel = InferPanel(self)
        # The narrowing round sits AFTER Infer, and the order is the workflow: a round needs an observation,
        # and the Infer step is what records one (an amortized posterior has none at save time).
        self.tsnpe_panel = TSNPEPanel(self)
        # The six steps as pages, in their order and with no tab bar: the rail is the way between them. The
        # stack's height follows the step shown, because the six pages differ widely in height, and a stack
        # sized to the largest left the short pages a large dead gap.
        self.pages = AdaptiveStack()
        for panel in self.panels():
            self.pages.addWidget(panel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pages, 1)

        controller().status_changed.connect(self._status_changed)
        controller().run_ended.connect(self._run_ended)
        self.refresh_gates()

    def panels(self):
        return [self.config_panel, self.prior_panel, self.posterior_panel,
                self.validate_panel, self.infer_panel, self.tsnpe_panel]

    def step_pages(self) -> tuple:
        """The steps a plan fills, in their order: all six, Checks by the calibration's form; while the screen is being
        built, those built so far."""
        return tuple(getattr(self, name) for name in ("config_panel", "prior_panel", "posterior_panel",
                                                      "validate_panel", "infer_panel", "tsnpe_panel")
                     if hasattr(self, name))

    def set_small(self, on: bool) -> None:
        """The low window, or the ordinary one again: told to every step that offers it."""
        for panel in self.panels():
            told = getattr(panel, "set_small", None)
            if callable(told):
                told(on)

    def first_focus(self):
        """The control the step shown names for the keyboard to start at; None when it names none, and the keyboard
        then starts at its first setting."""
        first = getattr(self.pages.currentWidget(), "first_focus", None)
        return first() if callable(first) else None

    def stale_store(self) -> None:
        """The store changed: each step that reads it reads again now when it is shown, else at its next show; and what
        the checks need is read again now, by a step in sight that reads the checks, else by the screen."""
        for panel in self.panels():
            told = getattr(panel, "stale_store", None)
            if callable(told):
                told()
        self._read_checks_unless_shown()

    def _run_ended(self, _status) -> None:
        """A run has ended: what the checks need is read again, by a step in sight that reads the checks at a run's end,
        else by the screen."""
        self._read_checks_unless_shown()

    def _read_checks_unless_shown(self) -> None:
        if not any(getattr(panel, "reads_the_checks", False) and panel.isVisible() for panel in self.panels()):
            self.read_checks()

    # ── what the checks need ──
    def read_checks(self) -> None:
        """The one reading of what the checks need, held as ``checks_held``: every check record's manifest, the run
        history of the records folder in use and, with a set posterior in use, its model's experiments; then the steps'
        states worked out again. Nothing while a run is live, the last reading standing."""
        if controller().is_live():
            return
        from core.artifacts import default_store
        from ..run import history
        store = default_store()
        records = check_lineage.read_records(store)
        histories = tuple(history.runs_of(controller().folder(), records_root=str(store.root)))
        set_held = self.set_in_use()
        model = self._model_of_the_posterior() if set_held.posterior is not None else ""
        files = set_readings.files_of(config.experiments_folder(model)) if model else {}
        set_rows = check_lineage.set_rows(set_held, records, histories, files)
        self.checks_held = ChecksHeld(records=records, histories=histories, files=files, read_at=controller().now(),
                                      set_held=set_held, set_rows=set_rows,
                                      set_summary=check_lineage.set_summary(set_rows, held=set_held))
        self._set_rows_for = (set_held, set_rows)
        self.recompute_states()

    def _model_of_the_posterior(self) -> str:
        """The model of the posterior in use, as its record says it, else of the configuration held; "" for none."""
        manifest = getattr(self.session.posterior, "manifest", None)
        said = (getattr(manifest, "config", None) or {}).get("model") or getattr(self.session.cfg, "model", None)
        return said if isinstance(said, str) else ""

    def read_the_experiment(self) -> None:
        """How many variables the experiment step 1 holds records, and the digest a record would name it by, from its file,
        kept with what step 1 holds: 0 and "" while it holds none, and for one that cannot be read. The Checks step alone
        says either, so its reading asks for them, and no other reads the file for them."""
        from core.refusals import Refusal
        draft = getattr(self.session, "draft", None)
        try:
            experiment = draft.read_experiment() if getattr(draft, "experiment", "") else None
        except Refusal:
            experiment = None
        self._recorded = (draft, 0, "") if experiment is None else (draft, len(experiment.channels),
                                                                     set_readings.digest_of(experiment))

    def set_in_use(self) -> check_lineage.SetHeld:
        """What is in use, as the checks of a set posterior read it: the prior and the posterior held, the posterior only
        when it was trained on sets of recordings, whether it was narrowed, how many trainings it averages, the
        experiment step 1 holds, whether it records several variables and its digest, as last read, whether the largest set
        of the experiment the posterior was trained for holds a drive, the drives it was trained on that none of its three
        sets holds, and the recordings each design of the pass rule holds for it now. Reads nothing."""
        session = self.session
        prior, posterior = getattr(session, "inf_prior", None), getattr(session, "posterior", None)
        manifest = getattr(posterior, "manifest", None)
        sets = posterior is not None and set_readings.is_sets(manifest)
        narrowed = sets and set_readings.is_narrowed(manifest)
        experiment = getattr(getattr(session, "draft", None), "experiment", "")
        trained = getattr(posterior, "experiment", None) if sets and not narrowed else None
        read_for, variables, digest = self._recorded
        now = read_for is getattr(session, "draft", None)
        several = variables > 1 and now
        return check_lineage.SetHeld(prior=_ident(prior), posterior=_ident(posterior) if sets else None, several=several,
                                     narrowed=narrowed, sets=set_readings.sets_of(trained),
                                     members=set_readings.members_of(manifest) if sets else 0,
                                     experiment=experiment if isinstance(experiment, str) else "",
                                     driven=not sets or set_readings.draws_a_drive(posterior),
                                     never_driven=set_readings.never_driven(trained), digest=digest if now else "")

    def check_rows(self) -> "tuple | None":
        """Each check's row of a set posterior, from the last reading with what the session holds now, reading nothing.
        None before the first reading."""
        if self.checks_held is None:
            return None
        held = self.set_in_use()
        kept_for, kept = self._set_rows_for
        if kept_for != held:
            kept = check_lineage.set_rows(held, self.checks_held.records, self.checks_held.histories,
                                          self.checks_held.files)
            self._set_rows_for = (held, kept)
        return kept

    def checks_summary(self) -> "check_lineage.ChecksSummary | None":
        """The checks' summary the chain of steps and Home read, worked out from the last reading with what the session
        holds now, reading nothing: the designs of the pass rule passed. None before the first reading."""
        found = self.check_rows()
        return None if found is None else check_lineage.set_summary(found, held=self.set_in_use(),
                                                                    goes_on=self.goes_on_from("checks"))

    def pending(self) -> frozenset[str]:
        """The steps whose page shows a choice other than what the step holds, which a person made: each page that has rows
        that pick what its step holds is asked, and a row that moved by itself (``StepPage.moved_by_itself``) is none."""
        return frozenset(panel.step for panel in self.panels() if any(
            row.changed() and not panel.moved_by_itself(row) for row in getattr(panel, "selection_rows", tuple)()))

    def show_step(self, name: str) -> None:
        """Show the step whose key is ``name``, whether or not it can start; KeyError, naming it, for a key that
        is no step's."""
        self.pages.setCurrentIndex(keys.step_number(name) - 1)

    show_page = show_step

    def open_with(self, step: str, carries) -> None:
        """A next step of a result was pressed: the step ``step`` opens, then its page takes what the next step
        ``carries``, on a page that takes anything. KeyError, naming it, for a key
        that is no step's, before anything moves."""
        page = self.panels()[keys.step_number(step) - 1]
        self.navigate.emit("inference", step)
        take = getattr(page, "take_carried", None)
        if callable(take):
            take(carries)

    def current_step(self) -> str:
        """The key of the step shown: the first, Model and options, until another is shown."""
        return keys.STEPS[self.pages.currentIndex()].key

    current_page = current_step

    def session_contents(self) -> list[str]:
        """Plain phrases for the records the session holds -- the prior, the posterior and the observation -- in the
        steps' order, each by its label; empty when a ``new_draft`` would let go of nothing.

        THE DRAFT IS DELIBERATELY NOT IN THE LIST. ``new_draft`` replaces the draft, and replacing it is the point of
        applying the first step: a list that named it would make every deliberate change of model look like a loss.
        Nor is the configuration built from it, which is never held without its prior.

        NOTHING HERE MAY RAISE: each record is read as its label reads it, which a bare ``object()`` passes. The phrases
        carry no code's names and name no control, since the first step's question quotes them."""
        s = self.session
        held = [(word, getattr(s, slot, None)) for word, slot in
                (("prior", "inf_prior"), ("posterior", "posterior"), ("observation", "observation"))]
        return [record_words.phrase_of(word, record) for word, record in held if record is not None]

    def new_draft(self, draft):
        """Config applied: replace the WHOLE session (a different model or unit system invalidates
        every artifact) and repoint the Prior step's bounds picker at the new model's folder.

        THE DESTRUCTIVE ONE OF THE SCREEN'S TWO ENTRY POINTS, AND THE CONFIRMATION IS NOW THE GUARD.
        The first step asks before it calls here whenever ``session_contents()`` is non-empty,
        defaulting to keeping the session, so a mis-aimed Apply can no longer drop a prior, a
        posterior and a recorded observation in silence -- which is the half of mixing up replacing
        the session's configuration and installing into it that an operator could not defend
        against.

        Nothing is deleted either way: every stage writes its artifact at completion, so what this
        drops is the session's HANDLES, and the artifacts stay on disk to be selected again. A
        configuration comes into use in place only with its prior, through ``take_prior``.

        The model and the experiment for training applied are remembered here, in one write, as they come into use:
        the next launch puts them back as choices. A draft of the earlier design, which no press of the window applies
        any more and only a test holds, names no experiment and writes neither. A value the settings file could not give
        back as it was written, from a draft that is not the window's own, is not written. The sentence a press left
        goes: step 1 applied is the next press, and a chain that applies it says where it stops after that.
        """
        self._notice = ("", "")                  # drawn with the gates, worked out again below
        self.session = SbiSession(draft=draft)
        model, experiment = getattr(draft, "model", None), getattr(draft, "experiment", None)
        if self.plan_source is not None and model != self.plan_model:
            # Applied with another model than the one the forms were filled for: the plan in use goes. A model only
            # shown on the form lets nothing go. A plan's bounds file that waits is selected for its own model alone.
            self.plan_source, self.plan_model, self.plan_file = None, None, window_plans.UNREAD
        self.prior_panel.on_draft_set(draft)
        new = isinstance(model, str) and bool(model) and isinstance(experiment, str) and bool(experiment)
        picks = [(remembered.SETS_MODEL_KEY, model), (remembered.EXPERIMENT_KEY, experiment)] if new else []
        picks += self.last_used(model)
        if picks:
            remembered.put_many(picks)
        self.refresh_gates()

    def _fan_out(self, cfg) -> None:
        """Hold ``cfg``: the steps whose rows depend on it read it from the session as they draw."""
        self.session.cfg = cfg

    def take_prior(self, cfg, loaded) -> None:
        """A prior has come back from its run, made on ``cfg``, the very configuration the Prior step handed the run:
        what depended on the prior held is let go, the two come into use together, the bounds file and the prior are
        remembered as the picks last in use of the new design, a draft that trains for an experiment (a draft of the
        earlier design, which only a test holds now, remembers neither, as it remembers no model), and the gates and the
        states are worked out once. Called while the run is still live, so it writes the session and nothing else reads:
        the Prior step reads its lists again when the run has ended."""
        session = self.session
        session.reset_downstream("prior")
        session.inf_prior = loaded
        self._fan_out(cfg)
        draft = getattr(session, "draft", None)
        experiment = getattr(draft, "experiment", None)
        picks = []
        if isinstance(experiment, str) and experiment:
            key = bounds_in_use(cfg)
            picks = [(remembered.SETS_PRIOR_KEY, getattr(loaded, "id", None))]
            if key:
                picks[:0] = [(remembered.SETS_BOUNDS_KEY, key)]
        remembered.put_many([(name, value) for name, value in picks if isinstance(value, str) and value]
                            + self.last_used(getattr(draft, "model", None)))
        self.refresh_gates()

    def take_posterior(self, loaded) -> None:
        """A posterior has come back from its run, a training's, a load's or a narrowing round's, made with the
        configuration and the prior held: what depended on the posterior held is let go, the new one comes into use, it
        is remembered as the posterior last in use when it is one of sets of recordings (one of the earlier design
        is remembered under no key), so that a posterior trained and never checked is put back at the next launch, and
        the gates and the states are worked out once. Called while the run is still live, so it writes the session and
        nothing else reads: the Training step reads, and moves its list to the posterior, when the run has ended. The
        posterior held before stays in use through the run."""
        session = self.session
        session.reset_downstream("posterior")
        session.posterior = loaded
        ident = getattr(loaded, "id", None)
        sets = set_readings.is_sets(getattr(loaded, "manifest", None))
        picks = [(remembered.SETS_POSTERIOR_KEY, ident)] if sets and isinstance(ident, str) and ident else []
        remembered.put_many(picks + self.last_used(getattr(getattr(session, "draft", None), "model", None)))
        self.refresh_gates()

    def take_observation(self, observation) -> None:
        """An observation has come back from an inference's run or a load: it comes into use, it is remembered as the
        observation last in use when it is one of sets of recordings (one of the earlier design is remembered under
        no key), and the gates and the states are worked out once. Called while the run is still live, so it writes the
        session and nothing else reads."""
        self.session.observation = observation
        ident = getattr(observation, "id", None)
        body = getattr(getattr(observation, "manifest", None), "body", None)
        sets = isinstance(body, dict) and body.get("mode") == "sets"
        picks = [(remembered.SETS_OBSERVATION_KEY, ident)] if sets and isinstance(ident, str) and ident else []
        remembered.put_many(picks + self.last_used(getattr(getattr(self.session, "draft", None), "model", None)))
        self.refresh_gates()

    # ── a sentence a press leaves ──
    def notice_on(self, where: str) -> str:
        """The sentence said under the heading of ``where`` ("home", or a step's key): where the last chain of loads
        stopped, or why a press could not start one; "" for none."""
        return self._notice[1] if self._notice[0] == where else ""

    def set_notice(self, where: str, sentence: str) -> None:
        """Say ``sentence`` under the heading of ``where`` until the next press or run; the steps and Home drawn
        again."""
        self._notice = (where, sentence)
        self.refresh_gates()

    def clear_notice(self) -> None:
        """The next press or run: the sentence goes."""
        if self._notice[1]:
            self._notice = ("", "")
            self.refresh_gates()

    def _status_changed(self, status) -> None:
        """A run has begun: the sentence a press left goes."""
        if getattr(status, "live", False):
            self.clear_notice()

    # ── a model that is not what it was ──
    def _rests_on(self) -> tuple:
        """What the session holds that its model may no longer go with: the draft, the configuration, the prior and the
        posterior."""
        held = self.session
        return tuple(getattr(held, slot, None) for slot in ("draft", "cfg", "inf_prior", "posterior"))

    def read_the_model(self) -> None:
        """Whether what is in use can still be gone on from, read again (``core.gui.outdated.read``): the steps, the rail and
        Home drawn again where that changed. Nothing while a run is live."""
        if controller().is_live():
            return
        was, told = self.outdated(), outdated.read(self.session)
        self._told_otherwise = (self._rests_on(), told)
        if told != was:
            self.refresh_gates()

    def outdated(self) -> dict:
        """What the session holds that can no longer be gone on from, by the step that holds it, as last read: nothing of
        what came into use since."""
        (draft, cfg, prior, posterior), told = self._told_otherwise
        now = self._rests_on()
        same = {"model": draft is now[0] and cfg is now[1], "prior": prior is now[2], "training": posterior is now[3]}
        return {step: why for step, why in told.items() if draft is now[0] and same[step]}

    def held_off(self, step: str) -> tuple:
        """What "Before you start" of ``step`` says of a model that is not what it was, or of there being none, and whether
        it is all the step says there (``core.gui.outdated.facts_for``)."""
        return outdated.facts_for(step, self.outdated(), applied=getattr(self.session, "draft", None) is not None,
                                  none_held=outdated.no_model())

    def goes_on_from(self, step: str) -> bool:
        """Whether what the steps up to ``step`` hold can be gone on from."""
        return not any(keys.step_number(held) <= keys.step_number(step) for held in self.outdated())

    # ── what a reopened window offers ──
    def offers(self) -> tuple:
        """What the run history and the kept trainings offer, newest first, as last read (``read_offers``)."""
        return self._offers

    def seed_offers(self, offers) -> None:
        """What the run history and the kept trainings offered at the window's last reading, held as the screen's own
        until it reads again, and the steps' states worked out with it. Nothing is read."""
        self._offers = tuple(offers or ())
        self.recompute_states()

    def read_offers(self) -> None:
        """Read whether what is in use can still be gone on from, and what the run history and the kept trainings offer, and
        work out the steps' states again; the Training step draws its list of kept trainings from it. While a run is live
        nothing is read and the last reading stands."""
        if controller().is_live():
            return
        from core.artifacts import default_store
        self.read_the_model()
        self._offers = resuming.read_offers(default_store(), controller().folder())
        self.recompute_states()
        self.posterior_panel.redraw()
        self.tsnpe_panel.redraw()

    def resume_kept(self, ident: str) -> None:
        """"Resume" for the kept training ``ident``, from Home, the Training step's list or a past view. A kept training
        on sets of recordings is resumed in what steps 1 and 2 hold (``resume_set``), a kept narrowing round on sets of
        recordings on the Narrowing round step (``resume_round``). Nothing offers to resume a kept training of the
        earlier design (no step lists it: Records lists it and deletes it), and nothing starts for one. The step's form
        is in sight once it is shown, not the page of a run that is over. The press is the next press: what an earlier
        press left under a heading goes first."""
        from core.artifacts import default_store
        if controller().is_live():
            return None
        self.clear_notice()
        if self.posterior_panel._past_view is not None:
            self.posterior_panel.past_view.say("")       # what a press on a past view left there goes too
        store = default_store()
        try:
            held = _a_set_fit(store, ident)
        except Exception as error:           # noqa: BLE001 -- gone or torn since the list was read
            self._said_on_training(ident, str(getattr(error, "message", None) or error))
            return None
        if held == "round":
            self.resume_round(ident)
        elif held:
            self.resume_set(store, ident)
        return None

    def resume_set(self, store, ident: str) -> bool:
        """"Resume" for the kept training on sets of recordings ``ident``: its record read again; what stops it said on
        its row before anything starts (its own reason, and what steps 1 and 2 hold that is not what it was trained
        with); a name asked for when it is a training of its own whose record holds none, or whose name another
        posterior has taken since ("Cancel" starts nothing); then the averaged training resumed on its own record, its
        place in an average and its settings handed as its record holds them. A kept narrowing round of a posterior on
        sets of recordings never comes here: it is resumed on the Narrowing round step (``resume_round``). Nothing held
        is let go: it is resumed in what the session holds. True when its run was started."""
        from core.SBI import set_fit_state
        from ..widgets.ask import ask_text
        try:
            kept = set_fit_state.kept_set_fit(store, ident)
        except Exception as error:           # noqa: BLE001 -- gone or torn since the list was read
            self._said_on_training(ident, str(getattr(error, "message", None) or error))
            return False
        session = self.session
        problems = (continuing.as_sentence(kept.why_not),) if not kept.can_resume else resuming.set_resume_problems(
            kept, draft=getattr(session, "draft", None), prior=getattr(session, "inf_prior", None), store=store,
            cfg=getattr(session, "cfg", None))
        if problems:
            self._said_on_training(ident, " ".join(problems))
            return False
        self.navigate.emit("inference", "training")
        self.posterior_panel.to_the_form()
        name = ""
        alone = not isinstance((kept.config or {}).get("averaging"), dict)
        taken = bool(kept.posterior_name) and _name_trouble(store, kept.posterior_name) is not None
        if alone and (not kept.posterior_name or taken):
            from ..panels.inference.posterior_tab import NAME_TAKEN_TEXT, NAME_TEXT, NAME_TITLE
            from ..widgets.form import NAME_ID_TEXT, NAME_SHAPE_TEXT
            sentence = NAME_TAKEN_TEXT.format(kept.posterior_name) if taken else NAME_TEXT
            name = ask_text(self, NAME_TITLE, sentence, "Name", RESUME_WORDS,
                            check=lambda typed: _name_trouble(store, typed),
                            room=(NAME_SHAPE_TEXT, NAME_ID_TEXT)) or ""
            if not name:
                return False
        return self.posterior_panel.resume_set(kept, name)

    def _said_on_training(self, ident: str, sentence: str) -> None:
        """What stops a kept training's Resume, said on its row of the Training step, the step shown with its form."""
        self.navigate.emit("inference", "training")
        self.posterior_panel.to_the_form()
        self.posterior_panel.say_on_row(ident, sentence)

    def resume_round(self, kept) -> bool:
        """"Resume" for the kept narrowing round on sets of recordings ``kept`` (its id, or the record), from Home, the
        round step's list or a past view: its record read again; what stops it said on its row of the Narrowing round
        step before anything is read (its own reason; a record its Resume loads gone, alone; else step 1's model and
        step 2's prior against its own); a name asked for when it is a round of one training whose record holds
        none, or whose name another posterior has taken since ("Cancel" starts nothing); then the round resumed in what
        the session holds, in the region its rows were drawn in (``TSNPEPanel.resume_set``). The step's form is in
        sight once it is shown. Nothing held is let go. True when its run was started."""
        from core.artifacts import default_store
        from core.SBI import set_fit_state
        from ..widgets.ask import ask_text
        if controller().is_live():
            return False
        self.clear_notice()
        ident = getattr(kept, "id", kept)
        store = default_store()
        try:
            kept = set_fit_state.kept_set_fit(store, ident)
        except Exception as error:           # noqa: BLE001 -- gone or torn since the list was read
            self._said_on_the_round(ident, str(getattr(error, "message", None) or error))
            return False
        session = self.session
        # A record its Resume loads gone, or its model changed, is said alone, in the words its row says before any
        # press: nothing held in steps 1 and 2 would let it be resumed.
        problems = ((continuing.as_sentence(kept.why_not),) if not kept.can_resume
                    else resuming.cannot_be_resumed(kept, store.get) or resuming.set_round_problems(
                        kept, draft=getattr(session, "draft", None), prior=getattr(session, "inf_prior", None),
                        store=store, cfg=getattr(session, "cfg", None)))
        if problems:
            self._said_on_the_round(ident, " ".join(problems))
            return False
        self.navigate.emit("inference", "narrowing")
        self.tsnpe_panel.to_the_form()
        name = ""
        alone = not isinstance((kept.config or {}).get("averaging"), dict)
        taken = bool(kept.posterior_name) and _name_trouble(store, kept.posterior_name) is not None
        if alone and (not kept.posterior_name or taken):
            from ..widgets.form import NAME_ID_TEXT, NAME_SHAPE_TEXT
            sentence = ROUND_NAME_TAKEN_TEXT.format(kept.posterior_name) if taken else ROUND_NAME_TEXT
            name = ask_text(self, ROUND_NAME_TITLE, sentence, "Name", RESUME_WORDS,
                            check=lambda typed: _name_trouble(store, typed),
                            room=(NAME_SHAPE_TEXT, NAME_ID_TEXT)) or ""
            if not name:
                return False
        return self.tsnpe_panel.resume_set(kept, name)

    def _said_on_the_round(self, ident: str, sentence: str) -> None:
        """What stops a kept round's Resume, said on its row of the round's page, the page shown with its form."""
        self.navigate.emit("inference", "narrowing")
        self.tsnpe_panel.to_the_form()
        self.tsnpe_panel.say_on_row(ident, sentence)

    # ── a chain of loads ──
    def load_chain(self, model, options, bounds_file, prior, posterior=None, observation=None, *, fill=None,
                   press: str = "", where: str = ""):
        """Step 1 applied with ``model`` and ``options``, asking nothing (``ConfigPanel.apply_quietly``, which calls
        ``fill`` once the model stands on the form), ``bounds_file`` then selected in step 2's list when one is named,
        and the saved ``prior`` loaded by step 2's own "Load this prior", then, once it has returned its record, the
        saved ``posterior`` by step 3's, then, once that has returned its record, the saved ``observation`` by the
        narrowing round's load: a chain of loads, started and handed back. A load that does not start or does not finish
        ends the chain, and what came before it stays. A step 1 that cannot be applied, or a chain asked for while
        another goes, starts nothing, and the chain stops at once. With ``press``, the words of the button that asked
        for the chain, a chain
        that stops before its end says so under the heading of ``where``, the place the press opened ("home", or a
        step's key), naming the step it stopped at and what was not loaded, until the next press or run; and for a model
        step 1 cannot take, which its page never shows, why."""
        loads = LoadChain(self)
        going = self.loads is not None and self.loads.is_going()
        if not going:
            self.loads = loads
            self.clear_notice()
            if press:
                cannot = self.config_panel.cannot_take(model)
                loads.at = ("model", f"the model {chain.model_label(model)}", "applied")
                loads.stopped.connect(lambda why: self._chain_stopped(loads, press, where, why, cannot))
        applied = not going and self.config_panel.apply_quietly(model, options, fill=fill)
        if applied and bounds_file:
            # The file is named with forward slashes, the list's entries with the computer's own separator: one in a
            # subfolder is found by its name.
            self.prior_panel.bounds_picker.restore_key(self.prior_panel.entry_named(bounds_file))
        links = [] if applied else [lambda: False]

        def at(step, kind, ref, call):
            def link() -> bool:
                loads.at = (step, self._record_named(kind, ref), "loaded")
                return call()
            return link

        if applied and prior:
            links.append(at("prior", "prior", prior, lambda: self.prior_panel.load_record(prior)))
            if posterior:
                links.append(at("training", "posterior", posterior,
                                lambda: self.posterior_panel.load_record(posterior)))
                if observation:
                    links.append(at("narrowing", "observation", observation,
                                    lambda: self.tsnpe_panel.load_observation(observation)))
        loads.start(links)
        return loads

    def _record_named(self, kind: str, ref) -> str:
        """A saved prior, posterior or observation as a sentence names it, by its label in its step's list: "the prior
        retrain_prior"; "the prior" alone when the list does not hold it."""
        picker = {"prior": self.prior_panel.prior_picker, "posterior": self.posterior_panel.post_picker,
                  "observation": self.tsnpe_panel.obs_picker}[kind]
        found = picker.combo.findData(ref)
        label = picker.combo.itemText(found) if found >= 0 else ""
        return f"the {kind} {label}".rstrip() if label else f"the {kind}"

    def _chain_stopped(self, loads, press: str, where: str, why: str, cannot: str = "") -> None:
        """A chain of loads a press asked for stopped before its end: the step it stopped at, and what was not loaded,
        said under the heading of the page the press opened; at step 1, for a model it ``cannot`` take, why. A chain
        stopped because the window closed says nothing."""
        if why == "closed" or getattr(loads, "at", None) is None:
            return
        step, what, done = loads.at
        name = keys.step(step).name
        if step == "model" and cannot:
            self.set_notice(where, CHAIN_CANNOT_TAKE_TEXT.format(press, name, cannot))
            return
        self.set_notice(where, CHAIN_STOPPED_TEXT.format(press, name, what, done, name))

    def continue_with(self, picks):
        """What was in use last time, applied and loaded as one press of Home's "Continue with these" asks: the plan
        last used, read and checked again now, filled into the forms once the model stands, keeping the values put back
        from last time and asking nothing, the press being the person's own; step 1 applied with the model, the
        experiment remembered and the plan's other settings of that step, every other at its usual value; then the
        bounds file selected and the prior, the posterior and the observation loaded, each by its own step's load. A
        plan gone, or with problems, since Home read it is left out, and the rest goes on. The chain of loads is handed
        back. While a run is live it reads nothing, neither the plan nor its folder, changes nothing, and hands back a
        chain that stops at once. When it would set a choice made on the forms and not applied (step 1's model,
        experiment, statistic sets, units or plan shown, and each setting the plan fills on the other steps), it asks
        first, "Keep what is there" preselected, as the plan's own fill does; kept, nothing is read further and None is
        handed back."""
        if controller().is_live():
            return self.load_chain(picks.model, {}, None, None)
        plan = remembered.last_plan(picks.model, picks.plan, plans_folder=self.plans_folder) if picks.plan else None
        options, fill, source = {}, None, None
        if plan is not None:
            source = window_plans.source_of(plan, controller().now())
            options = {_DRAFT_NAMES.get(name, name): value for (heading, name), value in source.values.items()
                       if heading == window_plans.HEADING_OF["model"]}

            def fill() -> None:
                self.config_panel.fill_with(source, keep_remembered=True)

        if getattr(picks, "experiment", None):
            options["experiment"] = picks.experiment
        if options.get("units_override") is not None:
            options["units_override"] = tuple(str(options["units_override"]).split())
        replaced = self._continuing_replaces(picks.model, options, source)
        if replaced:
            from ..widgets.ask import ask
            if not ask(self, CONTINUE_WITH_TITLE, CONTINUE_WITH_TEXT, KEEP_WHAT_IS_THERE, CONTINUE_WITH_WORDS,
                       items=replaced):
                return None
        return self.load_chain(picks.model, options, picks.bounds, picks.prior, picks.posterior,
                               getattr(picks, "observation", None), fill=fill, press=CONTINUE_WITH_WORDS, where="home")

    def _continuing_replaces(self, model, options: dict, source) -> tuple:
        """What "Continue with these" would set that a person chose on the forms and did not apply, or that was put
        back and is not what the press puts in use: the model on step 1's form, each of step 1's settings, the plan
        shown in its list, and, with a plan, each setting of steps 2 and 3 the plan fills over what was typed, as
        "Batches: 9,500 becomes 10,000". A value at its usual one, or put back from last time and kept by the press, is
        no choice of a person's. With no plan last used, a value filled from the plan in use and not applied is one: the
        press sets step 1 whatever that plan holds, and the plan stays in use."""
        page = self.config_panel
        found = []
        row, shown = page.form.rows["model"], page.model_combo.currentText()
        if shown != model and not row.at_usual() and not row.kept:
            found.append(REPLACED_TEXT.format(row.label_text(), chain.model_label(shown), chain.model_label(model)))
        listed = page.plan_choice.currentData()
        after = source.name if source is not None else (listed if shown == model else None)
        if listed is not None and listed != after:
            found.append(REPLACED_TEXT.format(page.form.rows["plan"].label_text(), listed, after or NO_PLAN_WORDS))
        heading = window_plans.HEADING_OF["model"]
        values = {(heading, name): options.get(name) for name in ("experiment", "sets", "learned")
                  if options.get(name) is not None}
        units = options.get("units_override")
        values[(heading, "units")] = " ".join(str(unit) for unit in units) if isinstance(units, (tuple, list)) else None
        if source is not None:
            values = {**source.values, **values}
        found += window_plans.would_replace(self, values, steps=None if source is not None else ("model",),
                                            keep_remembered=True, source_kept=source is not None)
        return tuple(found)

    # ── the plan in use ──
    def take_plan(self, source) -> None:
        """The forms were filled from ``source``, or returned to their usual values (None): it is the plan in use, and
        every step is drawn again, its origins and its plan line with it. A plan's bounds file that waits for another
        model than this source's, or with no source in use, goes with the plan it came from. Nothing is applied and
        nothing is read."""
        self.plan_source = source
        self.plan_model = None if source is None else self.config_panel.model_combo.currentText()
        self.plan_file = source.sha256 if source is not None and source.kind == "plan" else window_plans.UNREAD
        waiting = self.prior_panel.waiting_model()
        if waiting is not None and (source is None or waiting != self.plan_model):
            self.prior_panel.let_the_plans_file_go()
        self.refresh_gates()

    def read_plan_file(self) -> None:
        """What the plan file in use holds now, read at each step's reading: its hash, read again only when the file has
        been written since, or None when it is no longer there. Nothing while a run is live."""
        source = self.plan_source
        if source is not None and source.kind == "plan" and source.path is not None and not controller().is_live():
            self.plan_file = window_plans.file_sha(source.path, self._plan_hashes)

    def last_used(self, model) -> list:
        """The two remembered keys of the plan last used with ``model``: its name and when, or both blank when no plan
        is in use, which takes the hint away. Written with what comes into use or starts, never as a plan is filled;
        nothing for no model."""
        if not isinstance(model, str) or not model:
            return []
        source = self.plan_source
        used = source is not None and source.kind == "plan"
        return [(remembered.LAST_USED_KEY.format(model.lower()), source.name if used else ""),
                (remembered.LAST_USED_AT_KEY.format(model.lower()), controller().now().isoformat() if used else "")]

    def plan_entry(self) -> "dict | None":
        """The plan in use, as a run's history keeps it, read as the run starts: none; for a plan, its name, its file
        and that file's hash now, the hash and the moment of the fill, and whether the file has changed since,
        "missing" when it is no longer there, which stops nothing; for a record or a run, its kind, id and name. Names
        and numbers only."""
        source = self.plan_source
        if source is None:
            return None
        if source.kind != "plan":
            return {"kind": source.kind, "id": source.ident, "name": source.name}
        now = window_plans.file_ref(source.path, relative_to=config.RESOURCES_ROOT, missing_ok=True)
        changed = "missing" if now["sha256"] is None else now["sha256"] != source.sha256
        return {"kind": "plan", "name": source.name, "path": now["path"], "sha256": now["sha256"],
                "filled_sha256": source.sha256, "filled_at": source.at.isoformat() if source.at is not None else None,
                "changed": changed}

    def refresh_gates(self):
        """Run every step's own gate, which greys the buttons of a step that cannot start yet (no step is ever
        disabled as a whole), then work out the six steps' states again. The states come after the gates; the narrowing
        round's list of observations, which its state reads, is listed by the round's own reading, never by a gate."""
        for panel in self.panels():
            panel.refresh_local_gates()
        self.recompute_states()

    def recompute_states(self) -> None:
        """Work out again where each of the six steps stands, from the session, the step the live run is in
        (its place, as the run's status gives it) and whether it is stopping or waits to be tried again, what the run
        history and the kept trainings offer step 3 as last read, the checks' summary from their last reading, and
        whether the narrowing round has an observation to choose, and say so through ``states_changed``. No panel's
        gate is run: ``refresh_gates`` runs them first. Nothing is read."""
        held = controller()
        status = held.status
        place = status.place if status.live else None
        live = place[1] if place is not None and place[0] == "inference" else None
        self.pending_shown = self.pending()
        self._states = chain.step_states(self.session, live=live, stopping=status.state == "stopping",
                                         pending=self.pending_shown, checks=self.checks_summary(),
                                         observation_on_offer=self.tsnpe_panel.observation_on_offer(),
                                         label=record_words.label_of, retrying=status.state == "retrying",
                                         kept=continuing.for_the_steps(self._offers),
                                         kept_round=continuing.for_the_round(self._offers),
                                         no_model=outdated.no_model(), outdated=self.outdated())
        self.states_changed.emit(self._states)

    def step_states(self) -> tuple:
        """The six steps' states as last worked out, in the steps' order."""
        return self._states
