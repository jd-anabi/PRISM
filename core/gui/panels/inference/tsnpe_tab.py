"""Step 6, Narrowing round: the posterior in use trained again inside the region it gives one observation, for a
sharper answer that holds only near it. The round draws its region along the posterior's principal axes at the level
typed, around the observation chosen, and trains as many trainings as the posterior in use averages, each on recordings
simulated afresh inside that region at every pass.

The step holds nothing of its own: a round's posterior comes into use in step 3, through the screen's one way in, once
its run returns it, and the posterior it came from stays in Records. The form holds the observation the round is drawn
around (the observations on sets of recordings), the region's level and how many directions it narrows, the trainings
it trains, the posterior in use's own count, shown and never typed, the time for each training and, folded, the rows of
a pass and of the validation, the most passes and the seed (blank: drawn and recorded): each passed to the round as an
argument, under the rules a training's own rows are held to. A level under 0.99 is a warning that never stops the round.

With a posterior in use that was narrowed around one observation, the observations it cannot be used on are listed
greyed. An observation an inference makes is chosen in the list once that run has ended, the line under it saying what
it replaced. Nothing is read while a run is live: the observations' records and the kept rounds are read by the page's
reading alone. The observation chosen and the time for each training are remembered once a round has started with them.

The kept narrowing rounds are listed under what is in use, as the screen last read what is offered: each kept round on
sets of recordings, with which training of how many of its round it is, with Resume and Delete; Resume trains on in the
region its rows were drawn in, from the record's own settings, and the region is never drawn again. Each round of an
average begun and not finished stands there too, with its Continue, as on the Training step.
"""
import json
import random
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core import rng
from core.artifacts import default_store
from core.artifacts.store import MANIFEST
from core.refusals import Refusal, default_clause, default_text, require_at_least, require_between
from core.SBI import truncate

from ... import design, fonts, plans, record_words, set_readings, settings, style
from ...continuing import KEPT_HEADS
from ...memory_limit import limit_words, memory_limit_in_force
from ...remembered import ROUND_OBSERVATION_KEY, ROUND_WALL_S_KEY, put_many
from ...run import questions
from ...run.controller import controller
from ...run.model import RunSpec
from ...run.view import WrappedWords
from ...step_facts import (CANNOT_BE_USED_BLOCKS, CANNOT_BE_USED_TEXT, CARRIED_TEXT, CHANGED_TO_TEXT,
                           CHECK_THIS_WORDS, DIRECTIONS_TEXT, NO_OBSERVATION_WORDS, REGION_TEXT, REGION_WARN_BELOW,
                           ROUND_CAME_FROM_TEXT, ROUND_IN_USE_TEXT, ROUND_RESUME_TEXT, ROUND_START_WORDS,
                           ROUND_TRAININGS_TEXT, ROUND_TRUTH_INSIDE_TEXT, ROUND_TRUTH_OUTSIDE_TEXT,
                           SAME_OBSERVATION_WORDS, Fact, narrows_around, pressed_reading, round_facts, round_uses,
                           set_row_problem, set_total_words)
from ...widgets.artifact_picker import StorePicker
from ...widgets.ask import ask
from ...widgets.form import HoursAndMinutes, NameAndNote
from ...widgets.labeled_inputs import FloatField, IntField
from ...widgets.result_region import NextStep
from ...worker import ReadInTheRun, as_read
from .base import set_training_spec
from . import resume
from .help_text import HELP
from .posterior_tab import PATIENCE_TEXT, SEED_TEXT, _time_words
from .step_page import StepPage

TITLE = "Narrowing round"
SENTENCE = ("Trains again inside the region the posterior gives one observation, for a sharper answer that holds only "
            "near it.")
CHOOSE_OBSERVATION = "Choose an observation"
STOP_WORDS = "Stop the narrowing round…"
#: The run of an observation's load, a link of a chain of loads.
LOAD_WORD = "Observation load"
STOP_LOADING = "Stop loading"
#: The words beside the main button while a field breaks its rule.
SETTING_BLOCKS = "a setting cannot be used"
#: The sizes of each of the round's trainings, in the order the stage checks them, as a training's own.
_SIZES = ("wall_s", "pass_rows", "validation_rows", "max_passes")
#: The rows a plan fills, in the form's order.
PLAN_ROWS = ("hpd_level", "n_directions", *_SIZES)
#: The list of kept narrowing rounds: its heading and its buttons. Delete's question is the run's table's.
KEPT_HEAD = KEPT_HEADS["narrowing"]
RESUME_WORDS = "Resume"
DELETE_WORDS = "Delete"
RUNNING_TEXT = "Running: a run of this window is training it."
# Where the window shows this step's runs: Parameter inference, its step Narrowing round.
_PLACE = ("inference", "narrowing")
# A list's row as it can be chosen, and the role under which the list's items keep their flags.
_CHOOSABLE = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
_FLAGS_ROLE = Qt.ItemDataRole.UserRole - 1


def observation_digests(store) -> dict:
    """Each observation's id and the digest its record holds, its manifest read once by its folder: a counted reading,
    made by the page's reading alone. An observation whose record cannot be read is left out."""
    found = {}
    try:
        listed = store.list("observation")
    except Exception:                        # noqa: BLE001 -- a store that cannot be read gives nothing
        return found
    for summary in listed:
        try:
            manifest = json.loads((Path(summary.path) / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        body = manifest.get("body") if isinstance(manifest, dict) else None
        digest = body.get("x_obs_digest") if isinstance(body, dict) else None
        if isinstance(digest, str) and digest:
            found[str(summary.id)] = digest
    return found


def _plain(value):
    """``value`` as a run's history holds it: a name, a number, a truth value or nothing as it is; a list of them as a
    list; anything else by its words."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    return str(value)


def _engine(name: str):
    """The module ``name`` of the set path when this process has loaded it, else None: a run's call is recognised by
    its function without the page loading the set path to compare it."""
    return sys.modules.get(f"core.SBI.{name}")


def _of_sets(summary) -> bool:
    """Whether the observation ``summary`` is one on sets of recordings: only those can be narrowed around."""
    return getattr(summary, "mode", None) == "sets"


class TSNPEPanel(StepPage):
    """Step 6. The form's rows are read by their field keys; ``obs_picker`` lists the observations on sets of
    recordings. The page reads what the checks need at its own readings, as the Training page does, so the screen does
    not read them again while it is in sight."""

    #: Whether the page's reading reads what the checks need, which the screen then leaves to it while it is in sight.
    reads_the_checks = True

    def __init__(self, screen, parent=None):
        super().__init__(screen, TITLE, SENTENCE, step="narrowing", parent=parent)
        self._digests: dict = {}             # each observation's digest, as the last reading read them
        self._digests_read = False           # whether the last reading read them (a narrowed posterior in use)
        self._trained_with = ""              # the label of the prior the posterior in use was trained with
        self._followed = None                # the observation in use the list last moved to, by its id
        self._carried = None                 # an observation a next step carried, chosen at the next reading
        self._changed = ""                   # what the line under the list says of an observation it was moved to
        self._remembered = ""                # the observation the last round started with
        self._made = None                    # the posterior a round of this page returned, until its run has ended
        self._handed = None                  # the parent posterior and the observation the last round was handed
        self._names_handed = ("", "")        # the name and the note the last round was handed
        self._bodies: dict = {}              # the body of the observation chosen at the last reading, by its id
        self._resuming = None                # the kept round a Resume is starting, until its run is dispatched
        self._last_resumed = None            # the id of the kept round or the average this page last took up
        self._said_on_row: dict = {}         # what stops a kept round's Resume, by its id, until the page next reads
                                             # what is offered
        self._lists_wait = False             # the reading after the typing stops reads neither what is offered nor
                                             # what the checks need
        self.obs_picker = StorePicker("observation", parent=self, keeps_selection=True, hint=CHOOSE_OBSERVATION,
                                      row_filter=self._listed)
        self.obs_picker.combo.currentIndexChanged.connect(self._picked)
        form = self.form
        form.add("observation", self.obs_picker.combo, help_text=HELP["tsnpe_obs"])
        form.add("hpd_level", FloatField(truncate.DEFAULT_HPD), usual=truncate.DEFAULT_HPD, help_text=HELP["tsnpe_hpd"])
        form.add("n_directions", IntField(truncate.DEFAULT_N_DIRECTIONS, grouped=True),
                 usual=truncate.DEFAULT_N_DIRECTIONS, help_text=HELP["tsnpe_dirs"])
        self._directions_typed = False       # whether the directions stand at a number a person set, or a plan
        form.rows["n_directions"].widget.textChanged.connect(self._directions_changed)
        self.directions_line = form.add_sentence("", under="n_directions")
        self.directions_line.setVisible(False)
        self.trainings_row = form.add_text("trainings", "", "")
        form.add("wall_s", HoursAndMinutes(6, 0), usual=set_readings.WALL_S)
        # a plan's question and its facts say the time as the boxes show it, never in the seconds the file holds
        form.rows["wall_s"].words_of = _time_words
        form.add_sentence(PATIENCE_TEXT.format(set_readings.STOP_AFTER), under="wall_s")
        form.add("pass_rows", IntField(set_readings.PASS_ROWS, grouped=True), usual=set_readings.PASS_ROWS,
                 folded=True)
        form.add("validation_rows", IntField(set_readings.VALIDATION_ROWS, grouped=True),
                 usual=set_readings.VALIDATION_ROWS, folded=True)
        form.add("max_passes", IntField(set_readings.MAX_PASSES, grouped=True), usual=set_readings.MAX_PASSES,
                 folded=True)
        form.add("seed", IntField(None), usual=None, folded=True)
        form.add_sentence(SEED_TEXT, under="seed")
        self._kept_rows: list = []           # the list's rows as drawn: (offer, its widgets)
        self.kept_block = QWidget()
        self._kept_lines = QVBoxLayout(self.kept_block)
        self._kept_lines.setContentsMargins(0, 0, 0, 0)
        self._kept_lines.setSpacing(design.scaled(design.GAP["head_table"]))
        self.kept_head = style.set_class(QLabel(KEPT_HEAD), cls="head")
        self.kept_head.setFont(fonts.inter("head"))
        self._kept_lines.addWidget(self.kept_head)
        self._rows_box = QVBoxLayout()
        self._rows_box.setContentsMargins(0, 0, 0, 0)
        self._rows_box.setSpacing(design.scaled(design.GAP["head_table"]))
        self._kept_lines.addLayout(self._rows_box)
        self.kept_hint = style.set_class(WrappedWords(), cls="quiet")
        self.kept_hint.setText(ROUND_RESUME_TEXT)
        self._kept_lines.addWidget(self.kept_hint)
        self.kept_block.setVisible(False)
        self._body.insertWidget(self._body.indexOf(self.in_use) + 1, self.kept_block)
        self._names = NameAndNote("posterior", required=True)
        self.use_names(self._names)
        self.restore_settings(settings.settings())
        self.refresh_local_gates()

    # ── what is in use ──
    def _held(self) -> tuple:
        """The configuration, the prior and the posterior on sets of recordings in use, each None when none is held: a
        posterior of the earlier design is not narrowed by the window."""
        session = getattr(self._screen, "session", None)
        posterior = getattr(session, "posterior", None)
        if posterior is not None and not set_readings.is_sets(getattr(posterior, "manifest", None)):
            posterior = None
        return getattr(session, "cfg", None), getattr(session, "inf_prior", None), posterior

    def _draft(self):
        return getattr(getattr(self._screen, "session", None), "draft", None)

    def _listed(self, summary) -> bool:
        """Whether the list offers the observation ``summary``: one on sets of recordings, of the model the configuration
        in use is of, case aside (``resume.same_model``), an observation of another model being of no use to the round;
        of any model while no configuration names one."""
        if not _of_sets(summary):
            return False
        model = getattr(getattr(getattr(self, "_screen", None), "session", None), "cfg", None)
        model = getattr(model, "model", None)
        return not isinstance(model, str) or not model or resume.same_model(getattr(summary, "model", None), model)

    def _trainings(self) -> "int | None":
        """The trainings the round trains: as many as the posterior in use averages, 1 for one of its own; None with no
        posterior in use."""
        posterior = self._held()[2]
        if posterior is None:
            return None
        return len(getattr(posterior, "members", None) or ()) or 1

    def _usable(self, ident: str) -> bool:
        """Whether the observation ``ident`` can be used by the posterior in use: any, unless it was narrowed around
        one, and then only that one, by its digest, as the last reading read the digests (``narrows_around``, the rule
        an inference's result offers its next step by)."""
        return not self._digests_read or narrows_around(self._held()[2], self._digests.get(ident))

    def _narrowed_digest(self) -> "str | None":
        """The digest of the observation the posterior in use was narrowed around; None for one that was not."""
        return getattr(getattr(self._held()[2], "region", None), "observation_digest", None)

    def _grey(self) -> None:
        """The observations the posterior in use cannot be used on, greyed in the list with why. Each row is told
        through the list's own data, its flags under the role its items keep them in, and no item of the list is held:
        the list deletes its items as it lists the store again, and a handle kept on one would outlive it."""
        combo = self.obs_picker.combo
        for at in range(combo.count()):
            ident = combo.itemData(at)
            if ident is None:
                continue
            usable = self._usable(str(ident))
            combo.setItemData(at, (_CHOOSABLE if usable else Qt.ItemFlag.NoItemFlags).value, _FLAGS_ROLE)
            if not usable:
                combo.setItemData(at, CANNOT_BE_USED_TEXT + ".", Qt.ItemDataRole.ToolTipRole)

    def observation_on_offer(self) -> bool:
        """Whether the list holds an observation the round can be drawn around, as the last reading found them."""
        combo = self.obs_picker.combo
        return any(combo.itemData(at) is not None and self._usable(str(combo.itemData(at)))
                   for at in range(combo.count()))

    def _follow_the_observation(self) -> None:
        """The list moved to the observation in use when it is not the one it last moved to: an observation an inference
        made, or one loaded, chosen; a choice it replaces is said on the line under the list. Never while a run is live:
        the page's reading and a run's end call this."""
        observation = getattr(getattr(self._screen, "session", None), "observation", None)
        ident = getattr(observation, "id", None)
        if not ident or ident == self._followed:
            return
        before = self.obs_picker.key()
        self.obs_picker.refresh()
        if self.obs_picker.combo.findData(ident) < 0:
            return
        before_words = self.obs_picker.combo.itemText(self.obs_picker.combo.findData(before)) if before else ""
        self.obs_picker.restore_key(ident)
        self._followed = ident
        self._changed = (CHANGED_TO_TEXT.format(record_words.label_of(observation), before_words)
                         if before and before != ident else "")
        self.form.rows["observation"].kept = False

    def _picked(self, _index) -> None:
        """The list's choice moved: the line of a pick the window made goes once another observation is chosen."""
        if self._changed and self.obs_picker.key() != self._followed:
            self._changed = ""

    def take_carried(self, carries) -> None:
        """What a next step carries here: the observation it names, chosen in the list. Nothing is asked: the round
        holds nothing of its own to let go. One the list does not hold is looked for in the store at once, unless a run
        is live; one not found then is held, said under the list, and chosen at the step's next reading of its list."""
        ident = carries.get("observation") if hasattr(carries, "get") else None
        if not ident:
            return
        if self.obs_picker.combo.findData(ident) < 0 and not controller().is_live():
            self.obs_picker.refresh()
            self._grey()
        if self.obs_picker.combo.findData(ident) >= 0:
            self.obs_picker.restore_key(ident)
            self._changed, self._carried = "", None
        else:
            self._carried = str(ident)
        self.redraw()

    # ── what a plan fills ──
    def plan_fields(self) -> dict:
        """The rows a plan fills, in the form's order: the region's level and its directions, then the time and the
        sizes of each training. The observation is a pick, and no plan holds it; the trainings are the posterior's."""
        return {key: self.form.rows[key] for key in PLAN_ROWS}

    def plan_read(self, applied: bool) -> dict:
        """What a narrowing round reads of this step: its form as it holds it; the step holds nothing a later run
        reads."""
        return {} if applied else {key: row.value() for key, row in self.plan_fields().items()}

    # ── the kept narrowing rounds ──
    def kept_offers(self) -> tuple:
        """The kept narrowing rounds, and the rounds of an average begun and not finished, the list shows, as the screen
        last read them, newest first."""
        return tuple(offer for offer in (getattr(self._screen, "offers", tuple)() or ())
                     if (offer.kind == "round" and offer.step == "narrowing")
                     or (offer.kind == "average" and offer.continued_as == "round"))

    def redraw(self) -> None:
        """What every page draws, then the list of kept narrowing rounds as last read. Reads nothing."""
        super().redraw()
        self._draw_the_kept()

    def _draw_the_kept(self) -> None:
        """One row for each kept narrowing round or round of an average to continue: its headline, what it says, why it
        cannot be taken up, then its button ("Resume" or "Continue") and "Delete" for a kept round; one a live run of
        this window trains reads "running" and offers nothing. Reads nothing; rows made again only when the list's
        offers change, and the Tab key's order then with them."""
        offers, live = self.kept_offers(), controller().is_live()
        kwargs = (getattr(getattr(controller().model, "spec", None), "kwargs", None) or {}) if live else {}
        training = {kwargs.get("resume_fit"), kwargs.get("continue_after")} - {None}
        if [offer for offer, _parts in self._kept_rows] != list(offers):
            for _offer, parts in self._kept_rows:
                # Hidden and taken out of the list, never set loose: a row set loose stands in no window.
                parts["row"].hide()
                self._rows_box.removeWidget(parts["row"])
                parts["row"].deleteLater()
            self._kept_rows = [(offer, self._kept_row(offer)) for offer in offers]
            for _offer, parts in self._kept_rows:
                self._rows_box.addWidget(parts["row"])
            self._a_stop_joined()
        for offer, parts in self._kept_rows:
            running = offer.kept in training
            said = self._said_on_row.get(offer.kept, "")
            parts["why"].setText(RUNNING_TEXT if running else said or offer.why_not)
            parts["why"].setVisible(running or bool(said or offer.why_not))
            parts["resume"].setVisible(bool(offer.button) and not running and not said)
            parts["resume"].setEnabled(not live)
            parts["delete"].setVisible(offer.kind == "round" and not running)
            parts["delete"].setEnabled(not live)
        self.kept_hint.setVisible(any(offer.kind == "round" for offer, _parts in self._kept_rows))
        self.kept_block.setVisible(bool(self._kept_rows))

    def _kept_row(self, offer) -> dict:
        """The widgets of one row of the list, each line wrapping within the column."""
        row = QWidget()
        lines = QVBoxLayout(row)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["field_message"]))
        label, sentence = WrappedWords(), WrappedWords()
        why = style.set_class(WrappedWords(), cls="quiet")
        label.setText(offer.headline)
        sentence.setText(offer.sentence)
        parts = {"row": row, "label": label, "sentence": sentence, "why": why}
        for part in (label, sentence, why):
            lines.addWidget(part)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        parts["resume"] = QPushButton(offer.button or RESUME_WORDS)
        press = self.continue_pressed if offer.kind == "average" else self.resume_pressed
        parts["resume"].clicked.connect(lambda _checked=False, ident=offer.kept: press(ident))
        parts["delete"] = QPushButton(DELETE_WORDS)
        parts["delete"].clicked.connect(lambda _checked=False, ident=offer.kept: self.delete_pressed(ident))
        buttons.addWidget(parts["resume"])
        buttons.addWidget(parts["delete"])
        buttons.addStretch(1)
        lines.addLayout(buttons)
        return parts

    def region_stops(self) -> list:
        """The list's own stops, in its order: each row's two buttons."""
        stops = []
        for _offer, parts in self._kept_rows:
            stops += [parts["resume"], parts["delete"]]
        return stops

    def resume_pressed(self, ident: str) -> None:
        """"Resume" on a kept round's row: the screen's Resume of a round, the same as Home's and a past view's."""
        self._screen.resume_round(ident)

    def delete_pressed(self, ident: str) -> None:
        """"Delete" on a kept round's row: asked first, "Keep it" preselected; deleted from Records and the list read
        again, the keyboard on the row now in its place, else the step's heading. A Delete the store refuses is said on
        the row. Nothing while a run is live."""
        if controller().is_live():
            return
        offer = next((offer for offer in self.kept_offers() if offer.kept == ident), None)
        question = questions.delete_kept_question(getattr(offer, "epoch", None), round_=True)
        if not ask(self, question.title, question.sentence, question.safe, question.other,
                   loses_work=question.loses_work):
            return
        at = next((index for index, (row, _parts) in enumerate(self._kept_rows) if row.kept == ident), 0)
        self._said_on_row.pop(ident, None)
        try:
            default_store().delete("fit", ident)
        except Exception as error:           # noqa: BLE001 -- said on the row, as any refusal of the store is
            self._said_on_row[ident] = str(getattr(error, "message", None) or error)
        self._screen.read_offers()
        if ident not in self._said_on_row:
            QTimer.singleShot(0, self, lambda: self._keyboard_after_delete(at))

    def _keyboard_after_delete(self, at: int) -> None:
        for index in (at, at - 1):
            if 0 <= index < len(self._kept_rows):
                parts = self._kept_rows[index][1]
                for button in (parts["resume"], parts["delete"]):
                    if not button.isHidden() and button.isEnabled():
                        button.setFocus(Qt.OtherFocusReason)
                        return
        self.help_button.setFocus(Qt.OtherFocusReason)

    def show_kept(self, kept_id: str) -> None:
        """The kept round ``kept_id``'s row in sight, the keyboard on its Resume, or on its Delete where it offers no
        Resume; nothing is resumed. A round the list does not hold changes nothing."""
        self.to_the_form()
        self._draw_the_kept()
        parts = next((parts for offer, parts in self._kept_rows if offer.kept == kept_id), None)
        if parts is None:
            return
        target = parts["resume"] if not parts["resume"].isHidden() else parts["delete"]
        target.setFocus(Qt.OtherFocusReason)
        self.scroller.bring_into_view(parts["row"])

    def say_on_row(self, ident: str, sentence: str) -> None:
        """Say ``sentence`` on the kept round's row, in place of its button, until the page's next reading of what is
        offered: a reading after the typing stops reads none."""
        self._said_on_row[ident] = sentence
        self.redraw()

    def said_on_row(self, ident: str) -> str:
        """What the kept round's row says in place of its button; "" for nothing."""
        return self._said_on_row.get(ident, "")

    def resume_set(self, kept, name: str = "") -> bool:
        """Resume the kept set narrowing round ``kept`` with the configuration and the prior steps 1 and 2 hold: the
        posterior it narrows and the observation it trains around handed by the ids its record names and read in the run
        (``resume.round_records``, which asks first when that posterior was narrowed itself), and the round handed the
        level and the directions of the region its rows were drawn in, its own seed and the sizes its record holds, and
        a name only when one was asked for. A record no longer there is said on its row at the press, and one that
        cannot be read, in the run, is said there too. True when its run was started."""
        cfg, prior, _posterior = self._held()
        if cfg is None or prior is None or controller().is_live():
            return False
        from core.SBI import set_rounds
        store = default_store()
        parents = getattr(kept, "parents", None) or {}
        try:
            records = resume.round_records(self, store, cfg, parents["parent_posterior"], parents["observation"],
                                           field="resume_fit")
        except Exception as error:           # noqa: BLE001 -- a record not there is said on the row
            self.say_on_row(kept.id, str(getattr(error, "message", None) or error))
            return False
        if records is None:
            return False
        parent, observation = records
        call = resume.set_round_resume_call(kept)
        if name:
            call["name"] = name
        self._resuming, self._last_resumed = kept, kept.id
        try:
            started = self.dispatch(set_rounds.round_sets, cfg, parent, prior, observation, device="cuda",
                                    if_name_taken="unnamed", on_result=self._on_round, **call)
        finally:
            self._resuming = None
        if started:
            self._handed = (parent, observation)
        return started

    def continue_pressed(self, ident: str) -> bool:
        """"Continue" on a round of an average begun and not finished: its last finished training's record read again;
        what stops it (step 1's model, step 2's prior) said on its row; then the round continued after it, handed the
        posterior it narrows and the observation its record names, each read in the run, and the level, the directions
        and the sizes it was trained with, the same press as the Training step's Continue
        (``resume.continue_an_average``), its run standing on this page. True when its run was started."""
        from core.SBI import set_rounds
        cfg, prior, _posterior = self._held()

        def round_with(parent, observation, call) -> bool:
            started = self.dispatch(set_rounds.round_sets, cfg, parent, prior, observation, on_result=self._on_round,
                                    **call)
            if started:
                self._handed = (parent, observation)
            return started

        return resume.continue_an_average(self, ident, cfg=cfg, prior=prior, round_with=round_with)

    # ── what a page answers ──
    def main_words(self) -> str:
        """"Start the narrowing round"."""
        return ROUND_START_WORDS

    def in_use_words(self) -> tuple:
        """What the round would be drawn from: the posterior in use, by its label."""
        posterior = self._held()[2]
        if posterior is None:
            return "", "Load or train a posterior in step 3 to narrow it."
        return record_words.label_of(posterior), "A narrowing round draws its region from this posterior."

    def problems(self) -> dict:
        """Every rule the form breaks now, by field key in the order a press reads them: the line under the field and
        what the press says, the stage's own sentence. The region's level inside (0, 1) and the directions at least 1
        and at most the model's parameters; the time and the sizes of each training by a training's own rules; a blank
        seed is a choice."""
        rows, found = self.form.rows, {}
        level = rows["hpd_level"]
        said, value = level.reading(), level.value()
        if said is None and value is not None:
            try:
                require_between("hpd_level", value, 0.0, 1.0, open_lo=True, open_hi=True)
            except Refusal as refused:
                found["hpd_level"] = (f"{level.label_text()} must be greater than 0 and less than 1.", refused.message)
        elif said is not None:
            found["hpd_level"] = (said, pressed_reading("hpd_level", said))
        directions = rows["n_directions"]
        said, value, count = directions.reading(), directions.value(), self._parameters()
        if said is None and value is not None:
            try:
                require_at_least("n_directions", value, 1)
                if count is not None and value > count:
                    found["n_directions"] = (DIRECTIONS_TEXT.format(count),) * 2
            except Refusal as refused:
                pressed = refused.message.replace(default_clause("n_directions"), default_text(str(directions.usual())))
                found["n_directions"] = (f"{directions.label_text()} must be at least 1.", pressed)
        elif said is not None:
            found["n_directions"] = (said, pressed_reading("n_directions", said, directions.usual()))
        for key in (*_SIZES, "seed"):
            problem = self._row_problem(key)
            if problem is not None:
                found[key] = problem
        return found

    def _row_problem(self, key: str) -> "tuple[str, str] | None":
        """The rule the row ``key`` of a training's sizes breaks now, as ``problems`` gives it; None for none."""
        row = self.form.rows[key]
        if key == "wall_s":
            reading = row.reading()
            return None if reading is None else (reading, reading)
        if key == "seed":
            if not row.widget.text().strip():
                return None
            reading = row.reading()
            if reading is not None:
                return reading, reading
            try:
                rng.require_seed(row.value())
            except Refusal:
                line = f"{row.label_text()} must be a whole number from 0 to {rng.SEED_MAX:,}."
                return line, f"{line[:-1]}; got {row.widget.text().strip()}."
            return None
        return set_row_problem(key, row.value(), label=row.label_text(), reading=row.reading())

    def _parameters(self) -> "int | None":
        """How many parameters the model in use has: the most directions a region can narrow."""
        cfg = self._held()[0]
        try:
            return len(cfg.params_dict) + len(cfg.rescale_params)
        except Exception:                    # noqa: BLE001 -- a configuration that cannot say counts nothing
            return None

    def _directions_changed(self, _text: str) -> None:
        row = self.form.rows["n_directions"]
        self._directions_typed = not row.at_usual()

    def _open_directions(self) -> None:
        """The directions narrowed at their usual number, the default or as many as the model in use has parameters when
        that is fewer, and usual there; a number a person set, or a plan, stays."""
        row, usual = self.form.rows["n_directions"], truncate.usual_directions(self._parameters())
        if usual == row.usual():
            return
        row.set_usual(usual)
        if not self._directions_typed:
            row.set_value(usual)

    def facts_from_form(self) -> tuple:
        """The facts of the step as the form, the session and the last reading stand. Reads nothing."""
        _cfg, prior, posterior = self._held()
        rows, found = self.form.rows, self.problems()
        for key, row in rows.items():
            if row.widget is None or key in ("name", "note", "observation"):
                continue
            row.set_line("err" if key in found else "", found[key][0] if key in found else "")
        level = rows["hpd_level"].value()
        tight = "hpd_level" not in found and isinstance(level, (int, float)) and level < REGION_WARN_BELOW
        if tight:
            rows["hpd_level"].set_line("warn", REGION_TEXT.format(REGION_WARN_BELOW))
        count = self._parameters()
        self.directions_line.set_text(DIRECTIONS_TEXT.format(count) if count else "")
        self.directions_line.setVisible(bool(count) and "n_directions" not in found)
        key = self.obs_picker.key()
        observation_facts = []
        if key and not self._usable(key):
            rows["observation"].set_line("err", CANNOT_BE_USED_TEXT + ".")
            observation_facts.append(Fact("err", CANNOT_BE_USED_TEXT + ".", CANNOT_BE_USED_BLOCKS))
        elif self._carried:
            rows["observation"].set_line("info", CARRIED_TEXT.format(self._carried))
        else:
            rows["observation"].set_line("warn" if self._changed else "", self._changed)
        needs = [name for name, held in (("posterior", posterior), ("prior", prior), ("observation", key)) if not held]
        uses = prior_own = ""
        if posterior is not None and prior is not None and key:
            uses = round_uses(record_words.label_of(posterior), record_words.label_of(prior),
                              self.obs_picker.selection_text(), self._bodies.get(key))
        if posterior is not None and prior is not None:
            parents = getattr(getattr(posterior, "manifest", None), "parents", None)
            trained_with = parents.get("prior") if isinstance(parents, dict) else None
            in_use = record_words.label_of(prior)
            # the prior it was trained with by its label, "" once it is no longer in Records
            prior_own = in_use if not trained_with or trained_with == getattr(prior, "id", None) else (
                self._trained_with, in_use)
        total = "" if found.keys() & {"wall_s"} else set_total_words(self._trainings(), rows["wall_s"].value())
        names = [fact for fact in (self._names.name_fact(), self._names.note_fact()) if fact]
        field_facts = [*observation_facts, *(Fact("err", line, SETTING_BLOCKS) for line, _said in found.values())]
        return round_facts(needs=needs, uses=uses, prior_own=prior_own or None, total=total, tight=tight,
                           memory=limit_words(memory_limit_in_force()),
                           others_pending=self._others_pending(), name_facts=names, field_facts=field_facts,
                           plan_lines=self.plan_lines())

    def refresh_local_gates(self) -> None:
        """What the step holds and what follows from it: the directions it opens at, and the trainings the round would
        train, the posterior in use's own count."""
        self._open_directions()
        count = self._trainings()
        self.trainings_row.set_value(ROUND_TRAININGS_TEXT.format(count) if count else "")
        self.trainings_row.set_shown(count is not None)
        super().refresh_local_gates()

    # ── the reading of the disk ──
    def read_disk(self) -> None:
        """What the checks need and what is offered, read by the screen, the sentences said on the kept rounds' rows
        taken back with it; the observations listed again and, with a posterior narrowed around one in use, each one's
        digest; the list moved to the observation in use; and the label of the prior the posterior was trained with. The
        reading after the typing stops reads neither what is offered nor what the checks need: typing makes no record."""
        screen = self._screen
        if not self._lists_wait and screen is not None and hasattr(screen, "read_checks"):
            screen.read_checks()
        _cfg, prior, posterior = self._held()
        store = default_store()
        if not self._lists_wait and screen is not None and hasattr(screen, "read_offers"):
            self._said_on_row = {}
            screen.read_offers()             # the kept rounds the list shows, read once at each reading
        self.obs_picker.refresh()
        self._digests_read = self._narrowed_digest() is not None
        self._digests = observation_digests(store) if self._digests_read else {}
        if not self.obs_picker.key():
            ident = getattr(getattr(getattr(screen, "session", None), "observation", None), "id", None)
            self.obs_picker.restore_key(ident or self._remembered)
            self.form.rows["observation"].kept = not ident and bool(self.obs_picker.key())
        self._follow_the_observation()
        carried, self._carried = self._carried, None
        if carried and self.obs_picker.combo.findData(carried) >= 0:
            self.obs_picker.restore_key(carried)
            self._changed = ""
        self._grey()
        key, self._bodies = self.obs_picker.key(), {}
        if key:
            try:
                self._bodies[key] = store.get("observation", key).body
            except Exception:                # noqa: BLE001 -- an observation that cannot be read is named alone
                pass
        parents = getattr(getattr(posterior, "manifest", None), "parents", None)
        ref = parents.get("prior") if isinstance(parents, dict) else None
        self._trained_with = ""
        if ref and ref != getattr(prior, "id", None):
            try:
                self._trained_with = record_words.label_of(_Record(store.get("prior", ref)))
            except Exception:                # noqa: BLE001 -- a prior no longer in Records is said so
                self._trained_with = ""

    def _timer_fired(self) -> None:
        """The reading after the typing stops reads no kept round and nothing the checks need: typing makes none."""
        self._lists_wait = True
        try:
            super()._timer_fired()
        finally:
            self._lists_wait = False

    def _run_ended(self, status) -> None:
        """A run has ended. One of this page's that returned its posterior: its result said, and the name and the note
        each emptied while it still holds what the round was handed. Then the reading, which lists the observations
        again and moves the list to the observation in use, which the controller's order makes safe: no run is live by
        now."""
        made, self._made = self._made, None
        handed, self._handed = self._handed, None
        if made is not None:
            self._say_the_result(made, handed)
        super()._run_ended(status)

    # ── the press ──
    def _read_knobs(self) -> dict:
        """The settings the round is handed, read through the rules: the first broken is refused, and nothing changes.
        The seed only when one is typed."""
        for key, (_line, said) in self.problems().items():
            raise Refusal(said, field=key)
        rows = self.form.rows
        knobs = {key: rows[key].value() for key in ("hpd_level", "n_directions", *_SIZES)}
        seed = rows["seed"].value()
        if seed is not None:
            knobs["seed"] = seed
        return knobs

    def main_pressed(self) -> None:
        """Start the narrowing round on the configuration, the posterior and the prior in use, around the observation
        chosen, handed by its id and read by the set path's reader in the run, as it begins, never on the window's
        thread: a refusal of the reading is said as any refusal made before anything is spent is, a fault as the run's
        fault. Nothing starts while one of them is missing: the facts say so beside the button."""
        cfg, prior, posterior = self._held()
        key = self.obs_picker.key()
        if posterior is None or prior is None or not key:
            return
        try:
            knobs = self._read_knobs()
        except Refusal as refused:
            self._refusal(refused)
            return
        from functools import partial
        from core.SBI import set_inference
        observation = ReadInTheRun("observation", key, partial(set_inference.load_set_observation, default_store(), cfg,
                                                                key))
        self._start(cfg, posterior, prior, observation, knobs)

    def _start(self, cfg, posterior, prior, observation, knobs: dict) -> bool:
        """Dispatch the round with ``knobs``, its seed drawn when none is typed, so that its record names the seed it
        ran with; once it has started, the observation chosen and the time for each training are remembered. True when
        its run was started."""
        from core.SBI import set_rounds
        call = dict(knobs)
        if call.get("seed") is None:
            call["seed"] = random.randrange(2 ** 31)
        handed = (self._names.name_value(), self._names.note_value())
        started = self.dispatch(set_rounds.round_sets, cfg, posterior, prior, observation, device="cuda",
                                name=handed[0], note=handed[1], if_name_taken="unnamed", on_result=self._on_round,
                                **call)
        if started:
            self._handed, self._names_handed = (posterior, observation), handed
            model = getattr(self._draft(), "model", None)
            put_many([(ROUND_OBSERVATION_KEY, self.obs_picker.key()),
                      (ROUND_WALL_S_KEY, repr(float(knobs["wall_s"])))] + self._screen.last_used(model))
        return started

    def _refusal(self, exc) -> None:
        """A refusal, as every page tells one; but one of a Resume or a Continue of a kept round, for that kept round or
        for its name, is said on the row that was pressed alone, the list read again first."""
        field = getattr(exc, "field", None)
        row, self._last_resumed = self._last_resumed, None
        if row and field in ("resume_fit", "continue_after", "name") and not controller().is_live():
            said = str(getattr(exc, "message", None) or exc)
            self._screen.read_offers()
            if any(offer.kept == row for offer in self.kept_offers()):
                self.say_on_row(row, said)
                if self.isVisible():
                    self.show_kept(row)
                return
        super()._refusal(exc)

    def load_observation(self, ident: str) -> bool:
        """Load the saved observation on sets of recordings ``ident`` on the configuration in use, as a chain's link: a
        run that only loads, keeping no history and no file, its record put in use as it returns. True when its run was
        started; nothing while a run is live or with no configuration in use."""
        cfg = self._held()[0]
        if cfg is None or not ident or controller().is_live():
            return False
        from core.SBI import set_inference
        return self.dispatch(set_inference.load_set_observation, default_store(), cfg, ident,
                             on_result=self._observation_loaded)

    def _observation_loaded(self, observation) -> None:
        """The observation's load returned its record, while its run is still live: it comes into use through the
        screen's one way in; the list moves to it at the reading after the run's end."""
        self._screen.take_observation(observation)

    def run_spec(self, fn, *args, **kwargs):
        """A narrowing round, started, resumed or continued: a training of its own in the region, as many trainings as
        the posterior it narrows averages, each writing its posterior and keeping its fit after every pass, its history
        keeping what it was started with; never tried again by the window, its run page offering its Resume. An
        observation's load only loads."""
        rounds, inference = _engine("set_rounds"), _engine("set_inference")
        if inference is not None and fn is getattr(inference, "load_set_observation", None):
            return RunSpec(LOAD_WORD, _PLACE, stop_button=STOP_LOADING, loads_only=True, keeps_files=False,
                           stop_asks=False)
        if rounds is None or fn is not getattr(rounds, "round_sets", None):
            return super().run_spec(fn, *args, **kwargs)
        kept = self._resuming
        record = (getattr(kept, "config", None) or {}) if kept is not None else {}
        fresh = kept is None and "continue_after" not in kwargs
        parent = args[1] if len(args) > 1 else None
        members = (len(getattr(parent, "members", None) or ())
                   or set_readings.members_of(getattr(parent, "manifest", None)) or 1)
        return set_training_spec("Narrowing round", _PLACE,
                                 kwargs.get("name") or getattr(kept, "posterior_name", "") or "", STOP_WORDS,
                                 trainings=members,
                                 wall_s=kwargs.get("wall_s") or record.get("wall_s") or set_readings.WALL_S,
                                 max_passes=kwargs.get("max_passes") or record.get("max_passes")
                                 or set_readings.MAX_PASSES,
                                 plan=(self._screen.plan_entry() if hasattr(self._screen, "plan_entry") else None)
                                 if fresh else None,
                                 settings=self.settings_entry(kwargs) if fresh else self._kept_settings(args, kwargs))

    def _kept_settings(self, args: tuple, kwargs: dict) -> dict:
        """What a Resume or a Continue is started with, as its run's history keeps it: what its call names, never the
        forms: the model step 1 holds, the prior, the posterior it narrows and the observation by their ids, the kept
        round or the training it continues after, the region's level and its directions, and the sizes it is handed."""
        prior = args[2] if len(args) > 2 else None
        return {"model": _plain(getattr(self._draft(), "model", None)), "prior": _plain(getattr(prior, "id", None)),
                "parent_posterior": _plain(getattr(args[1], "id", None) if len(args) > 1 else None),
                "observation": _plain(getattr(args[3], "id", None) if len(args) > 3 else None),
                "level": _plain(kwargs.get("hpd_level")), "directions": _plain(kwargs.get("n_directions")),
                "name": _plain(kwargs.get("name", "")), "resume_fit": _plain(kwargs.get("resume_fit")),
                "continue_after": _plain(kwargs.get("continue_after")),
                "rows": [{"step": self.step, "name": key, "value": _plain(kwargs[key]), "origin": "kept training"}
                         for key in _SIZES if key in kwargs]}

    def settings_entry(self, kwargs: "dict | None" = None) -> dict:
        """What this round is started with, as its run's history keeps it: names and numbers only. The model and the
        experiment step 1 holds, the prior, the posterior it is drawn from and the observation by their ids, the
        region's level and its directions, the trainings, the name, the note and the seed, and one row for each size
        the round reads, with its label, its value, where the value came from, the value the source in use holds for it
        and its usual one."""
        draft = self._draft()
        _cfg, prior, posterior = self._held()
        source, heading = getattr(self._screen, "plan_source", None), plans.HEADING_OF[self.step]
        rows = [{"step": self.step, "name": key, "label": row.label_text(), "value": _plain(row.value()),
                 "origin": plans.origin(row, source, kept=row.kept, heading=heading),
                 "plan": _plain(plans.plan_value(source, heading, key)), "usual": _plain(row.usual())}
                for key, row in ((key, self.form.rows[key]) for key in PLAN_ROWS)]
        return {"model": _plain(getattr(draft, "model", None)), "experiment": _plain(getattr(draft, "experiment", None)),
                "prior": _plain(getattr(prior, "id", None)), "parent_posterior": _plain(getattr(posterior, "id", None)),
                "observation": self.obs_picker.key() or None,
                "level": _plain(self.form.rows["hpd_level"].value()),
                "directions": _plain(self.form.rows["n_directions"].value()), "trainings": self._trainings(),
                "name": self._names.name_value(), "note": self._names.note_value(),
                "seed": _plain((kwargs or {}).get("seed")), "rows": rows}

    def _on_round(self, payload) -> None:
        """The round returned its posterior, while its run is still live: it comes into use through the screen's one way
        in, which remembers it as the posterior last in use; nothing is read until the run has ended."""
        self._made = payload
        self._screen.take_posterior(payload)

    def _say_the_result(self, made, handed) -> None:
        """The round's result, once its run has ended: the posterior in use from step 3 on and the observation it was
        narrowed around; the posterior it came from, which stays in Records; where the truth of a simulated observation
        lies in the region (``truth_facts``); and the next steps."""
        parent, observation = (as_read(one) for one in handed) if handed else (None, None)
        said = ROUND_IN_USE_TEXT.format(record_words.label_of(made),
                                        record_words.label_of(observation) if observation else NO_OBSERVATION_WORDS)
        facts = [Fact("info", said)]
        if parent is not None:
            facts.append(Fact("info", ROUND_CAME_FROM_TEXT.format(record_words.label_of(parent))))
        facts.extend(truth_facts(made))
        self.result.set_sentences(facts)
        self.result.set_next_steps((NextStep(CHECK_THIS_WORDS, "checks"), NextStep(SAME_OBSERVATION_WORDS, "infer")))
        name, note = self._names_handed
        self._names_handed = ("", "")
        if name and self._names.name_value() == name:
            self._names.name.clear()
        if note and self._names.note_value() == note:
            self._names.note.clear()

    # ── what is remembered ──
    def restore_settings(self, qs) -> None:
        """The observation the last round started with, put back as the list's choice while the session holds none, and
        the time for each training, in its boxes; each marked kept from last time until it is touched. A time that is
        no positive number of seconds is passed over; the region's level and directions and the sizes open at their
        usual values. The keys an older build kept of the earlier design's narrowing round are read by nothing."""
        self._remembered = settings.get_str(qs, ROUND_OBSERVATION_KEY, "")
        self.obs_picker.restore_key(self._remembered)
        self.form.rows["observation"].kept = bool(self._remembered) and self.obs_picker.key() == self._remembered
        raw = settings.get_str(qs, ROUND_WALL_S_KEY, "").strip()
        try:
            seconds = float(raw)
        except ValueError:
            seconds = None
        if seconds is not None and 60 <= seconds < float("inf"):
            row = self.form.rows["wall_s"]
            row.set_value(seconds)
            row.kept = True


def truth_facts(made) -> tuple:
    """Whether the truth a simulated observation was made from lies inside the region of the narrowed posterior ``made``
    along every direction narrowed, as its record holds it, naming those it lies outside; nothing for an observation of
    recordings, whose truth nobody knows, and for a record that does not say."""
    held = getattr(getattr(made, "manifest", None), "body", None)
    for key in ("training", "round", "truth"):
        held = held.get(key) if isinstance(held, dict) else None
    if not isinstance(held, (list, tuple)) or not held or not all(isinstance(one, dict) for one in held):
        return ()
    outside = [str(one.get("direction")) for one in held if one.get("inside") is not True]
    if outside:
        return (Fact("warn", ROUND_TRUTH_OUTSIDE_TEXT.format(len(outside), len(held), ", ".join(outside))),)
    return (Fact("fine", ROUND_TRUTH_INSIDE_TEXT.format(len(held))),)


class _Record:
    """A manifest as a record's label reads it: its kind, its name and its manifest."""

    def __init__(self, manifest):
        self.kind, self.name, self.manifest = manifest.kind, manifest.name, manifest
