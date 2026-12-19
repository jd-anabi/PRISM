"""The page of the rough report, in the place of step 1's form: before any training, what the recordings of the experiment
shown would tell of each parameter near a few points of a box of limits, read from their numbers alone.

It asks for the bounds file whose box the points stand in, the variables to read among those the experiment records,
the points and the draws. It reads no prior, whatever prior is in use, so the draws are of the box, each parameter
between its limits, evenly, or evenly in the logarithm for a parameter the model reads so, and the page says so; and it
reads the usual statistic sets, whatever is ticked on step 1's form, which the page says too. The bounds file opens on
the one step 2 remembers for the model, and a choice here moves nothing there; every other row opens at its usual value
at every launch, and nothing is remembered.

The page reads nothing and starts nothing: step 1 hands it what it offers (``RoughOffered``) at its readings, and hears
the press. A choice a person made is not put back, nor left out for good, without a word on the page: for another
experiment the variables are ticked anew, and a point the box chosen no longer takes is named. Its points' rows and
their rules are the report's page's own.
"""
from dataclasses import dataclass, replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ... import design
from ...check_catalogue import RUN_ROUGH_WORDS
from ...widgets.artifact_picker import ArtifactPicker
from ...widgets.form import Form
from ...widgets.identifiability_view import IdentifiabilityView
from ...widgets.message_row import MessageRow
from ...widgets.page import Sentence
from ...widgets.tick_list import TickList
from .report_page import (GONE_TEXT, NO_CELL_HINT, POINTS_HINT, add_points, mark_row, offer_points, page_button,
                          page_title, points_arguments, points_problems, say_problems)

TITLE_OF = "The rough report of '{}'"
LEAD = ("Before any training: what the recordings of this experiment would tell of each parameter near a few points, read "
        "from their numbers alone. It reads the usual statistic sets, whatever is ticked on the form. A trained "
        "posterior's own report stands in step 4, Checks.")
VARIABLES_LABEL, POINTS_LABEL, DRAWS_LABEL = "Variables", "Points to read", "Draws from the box"
CHOOSE_BOUNDS = "Choose a bounds file"
NO_FILE_TEXT = "There is no bounds file in this model's folder: write one for step 2, Prior, first."
BOX_HINT = ("No prior is read, whatever prior is in use: these are drawn between the limits of the bounds file, evenly, or "
            "evenly in the logarithm for a parameter the model reads so.")
NO_BOX_HINT = "The model's cells are listed once a bounds file that can be read is chosen."
#: What a press is refused with that no stage says.
NO_BOUNDS_TEXT = "No bounds file is chosen, and the points stand inside its limits."
NO_VARIABLE_TEXT = "Tick at least one variable."
#: What the page says of a choice it put back.
PUT_BACK_TEXT = "The experiment is now '{}', so every variable it records is ticked again."


@dataclass(frozen=True)
class RoughOffered:
    """What the page stands on, as step 1 read it: the ``experiment`` shown, by its name, the ``variables`` it records;
    the ``cells`` the box chosen takes, None with no box that can be read; and why the bounds file chosen cannot be
    used (``trouble``, "" for one that can, or for none chosen)."""
    experiment: str
    variables: tuple
    cells: "tuple | None" = None
    trouble: str = ""


class RoughPage(QWidget):
    """The page: ``title`` and ``lead``; ``notice``, what it put back or could not keep; ``form`` with ``run_button``; and
    ``view``, the latest rough report of what it stands at. ``pressed`` says its button was, ``bounds_changed`` that
    another bounds file was chosen, whose box nothing read yet, and ``joined`` that a stop of the Tab key came or
    went."""

    pressed = Signal()
    bounds_changed = Signal()
    joined = Signal()

    def __init__(self, folder, parent=None) -> None:
        super().__init__(parent)
        self._offered: "RoughOffered | None" = None
        self._offering = self._locked = False
        self._followed = ""                      # the bounds file it opened on, until a person chooses here
        self._gone_file = ""                     # the one that was to stand chosen and is no longer in the folder
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["block"]))
        self.title = page_title(self)
        self.notice = MessageRow("warn", "")
        for part in (self.title, Sentence(LEAD), self.notice):
            box.addWidget(part)
        self.notice.setVisible(False)
        self.form = form = Form()
        self.picker = ArtifactPicker(folder, parent=self, keeps_selection=True, hint=CHOOSE_BOUNDS)
        self.picker.setVisible(False)            # its list stands in the form, and the rest of it nowhere
        form.add("bounds", self.picker.combo)
        self.no_file = form.add_sentence(NO_FILE_TEXT, under="bounds")
        self.variables = TickList()
        form.add("variables", self.variables, usual=(), label=VARIABLES_LABEL)
        self.points_said = add_points(form, label=POINTS_LABEL, draws_label=DRAWS_LABEL)
        form.add_sentence(BOX_HINT, under="prior_draws")
        self.run_button = page_button(RUN_ROUGH_WORDS, self)
        self.run_button.clicked.connect(lambda: self.pressed.emit())
        box.addWidget(form)
        box.addWidget(self.run_button, 0, Qt.AlignLeft)
        self.view = IdentifiabilityView(self)
        self.view.joined.connect(self.joined)
        box.addWidget(self.view)
        self.picker.combo.currentIndexChanged.connect(self._bounds_chosen)
        form.edited.connect(self._edited)
        for ticks in (self.variables, form.rows["cell"].widget):
            ticks.joined.connect(self.joined)

    # ── the bounds file ──
    def list_bounds(self, folder, remembered: str) -> None:
        """The bounds files of ``folder``, the model's, listed again: the one chosen here stands while it is there, and
        the one ``remembered`` is chosen until a person chooses another here. Of another model's folder nothing chosen
        stands."""
        key = self.picker.key()
        if str(folder) != str(self.picker.base_path) or key == self._followed:
            key = self._followed = remembered
        self._offering = True
        try:
            self.picker.repoint(folder, key)     # a file no longer there is chosen no longer
        finally:
            self._offering = False
        self._gone_file = key if key and self.picker.key() != key else ""
        self.form.rows["bounds"].set_usual(self._followed or None)
        self.no_file.setVisible(not self.picker.has_entries())

    def bounds_path(self) -> "str | None":
        """The bounds file chosen, by its path; None for none."""
        return self.picker.selected_path()

    def _bounds_chosen(self, _index: int) -> None:
        """Another file chosen: what was wrong with the last one is not its own."""
        if not self._offering:
            if self._offered is not None:
                self._offered = replace(self._offered, trouble="")
            self._say()
            self.bounds_changed.emit()

    # ── what it offers ──
    def stands_on(self) -> "str | None":
        """The experiment its rows are about, by its name; None before the first reading."""
        return None if self._offered is None else self._offered.experiment

    def offer(self, offered: RoughOffered) -> bool:
        """Stand on ``offered``. For the same experiment every choice stays; for another its variables are ticked anew.
        With no box to read the points stand as they were. True when a choice a person had made was put back or could
        not be kept, which ``notice`` then says."""
        last, self._offered = self._offered, offered
        self._offering = True
        try:
            again = last is None or last.experiment != offered.experiment
            altered = last is not None and again and not self.variables.none_unticked()
            every = again or self.variables.none_unticked()
            gone = self.variables.offer([(name, name) for name in offered.variables], fresh=None if every else (),
                                        again=every)
            if again:                            # the points shown stand as they are, whatever the experiment
                self.form.rows["cell"].widget.forget()
            self.form.rows["variables"].set_usual(offered.variables)
            if offered.cells is not None:
                gone += offer_points(self.form, offered.cells, again=False)
            gone += (self._gone_file,) if self._gone_file else ()
        finally:
            self._offering = False
        self.title.setText(TITLE_OF.format(offered.experiment))
        self.form.rows["variables"].set_shown(len(offered.variables) > 1)
        self.points_said.set_text(POINTS_HINT if self.form.rows["cell"].widget.boxes else
                                  NO_BOX_HINT if offered.cells is None else NO_CELL_HINT)
        self._say()
        if altered:
            self.say(PUT_BACK_TEXT.format(offered.experiment))
        elif gone:
            self.say(GONE_TEXT.format(", ".join(f"'{words}'" for words in gone)))
        elif again:
            self.say("")
        return bool(altered or gone)

    def say(self, sentence: str) -> None:
        """Say ``sentence`` over the form as a warning, until a choice is made; "" for nothing."""
        self.notice.set_sentence(sentence)
        self.notice.setVisible(bool(sentence))

    def _edited(self) -> None:
        if self._offering:
            return
        self.say("")
        self._say()

    # ── what its choices break ──
    def problems(self) -> dict:
        """What the page's rows break, by their keys, in their order."""
        found = {}
        if self.bounds_path() is None:
            found["bounds"] = NO_BOUNDS_TEXT
        elif self._offered is not None and self._offered.trouble:
            found["bounds"] = self._offered.trouble
        if self.variables.boxes and not self.variables.value_or_none():
            found["variables"] = NO_VARIABLE_TEXT
        return {**found, **points_problems(self.form)}

    def _say(self) -> None:
        """Under each row what it breaks. A bounds file nobody has chosen yet breaks nothing until a press asks for it."""
        say_problems(self.form, {key: said for key, said in self.problems().items() if said != NO_BOUNDS_TEXT})

    def arguments(self) -> dict:
        """What the rows hand the stage beside the box and the experiment: the points and the draws, and the variables
        once one is unticked; with every one ticked the stage reads every one itself."""
        given = points_arguments(self.form)
        if not self.variables.every_ticked():
            given["variables"] = self.variables.value_or_none()
        return given

    # ── the page ──
    def mark(self, key: "str | None", sentence: str) -> "QWidget | None":
        """Stand ``sentence`` under the row ``key`` as a refusal, until the row is edited; the row's control that takes
        the keyboard, or None where the page shows no such row."""
        return mark_row(self.form, key, sentence)

    def lock(self, locked: bool) -> None:
        """A run locks the form and its button; what is shown stays."""
        self._locked = locked
        self.form.setEnabled(not locked)
        self.run_button.setEnabled(not locked)

    def fit(self, width: int) -> None:
        self.form.fit(width)

    def stops(self) -> list:
        """What the Tab key stops at, in the page's order."""
        return [*self.form.stops(), self.run_button, *self.view.stops()]
