"""Your own models: the list of the models you typed or imported, and the builder that makes and edits one.

Two pages in one part. The list names each model over what it holds and how many records used it, with the buttons that
open it in the builder, open its folder and delete it, and each file that failed to load with the reason and the button
that opens its folder. Its two actions type a model, which opens the builder on a blank form, and import one from a
folder. The builder's "Back to your models" returns to the list and keeps what the form holds; before another model takes
the form, the list asks where something was typed there and not saved. The part opens on the list in every launch and shows
the page last shown after that; the page is never stored.
"""
import logging
from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from core import config, registry
from core.artifacts import used
from core.Helpers import model_import, model_store

from .. import design, fonts, plans, recycle_bin, style
from ..file_chooser import choose_folder
from ..reported import reported
from ..run.controller import controller
from ..run.questions import DELETE_IT, KEEP_IT
from ..run.view import WordsAndButtons, WrappedWords
from ..widgets.ask import ask
from ..widgets.message_row import MessageRow
from ..widgets.page import Page, PageHead, Sentence, _may_wrap
from ..widgets.ruled import Ruled
from .model_builder_screen import ModelBuilderScreen

log = logging.getLogger(__name__)

# the keys of the two pages, the list's first: the window refuses any other page by them, before the part is built
PAGES = ("list", "builder")

TITLE = "Your own models"
SENTENCE = ("The models you typed or imported. Each has a folder of its own, which holds its bounds, cells, plans and "
            "experiments.")
TYPE_WORDS, IMPORT_WORDS = "Type a model", "Import a model…"
OPEN_WORDS, FOLDER_WORDS, DELETE_WORDS = "Open", "Open the folder", "Delete"
NOT_SAVED_TITLE, GO_ON = "Not saved yet", "Go on with it"
NOT_SAVED_TEXT = "The page holds what you typed for {}, which is not saved and goes if you leave it."
LEAVE_AND_TYPE, LEAVE_AND_OPEN = "Leave it and type a new one", "Leave it and open {}"
NONE_TEXT = "No model yet. Type one, or import a model's folder."
CHOOSER_TITLE = "Import a model's folder"
BUSY_TITLE, BUSY_TEXT = "A task is running", "Wait for the running task to finish before {} a model."
OK_TEXT = "OK"


def used_words(uses) -> str:
    """The records ``uses`` (``used.Use``) counted in words: the trainings, finished or kept partway, the averages of
    trainings, then the priors; "" for none."""
    counts = Counter("average" if use.average else "prior" if use.kind == "prior" else "training" for use in uses)
    return model_import.listed(model_import.counted(counts[words], words) for words in ("training", "average", "prior")
                               if counts[words])


class ModelRow(Ruled):
    """One model of the list: its name over a line of what it holds and what used it, its three buttons at the right, or
    under them on a narrow page, and a light rule under it all. The words wrap, a long name inside itself, so that the
    buttons stand whole at every width."""

    def __init__(self, name: str, *, opens, opens_folder, deletes) -> None:
        room = design.scaled(design.GAP["side_block"])
        super().__init__(bottom=design.SIZE["hair"], colour="rule_light", gap_top=room, gap_bottom=room)
        words, buttons = QWidget(), []
        lines = QVBoxLayout(words)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["head_lead"]))
        self.name = WrappedWords()
        self.name.setFont(fonts.inter("strong"))         # given at build: one given after a sheet dressed it is dropped
        self.name.setText(name)
        self.line = style.set_class(WrappedWords(), cls="quiet")
        lines.addWidget(self.name)
        lines.addWidget(self.line)
        for text, does, says in ((OPEN_WORDS, opens, "Open {}"), (FOLDER_WORDS, opens_folder, "Open the folder of {}"),
                                 (DELETE_WORDS, deletes, "Delete {}")):
            button = QPushButton(text)
            button.setAccessibleName(says.format(name))  # each row has the same three: a reader hears whose they are
            button.clicked.connect(lambda _checked=False, does=does: does(name))
            buttons.append(button)
        self.box.addWidget(WordsAndButtons(words, buttons))

    def say(self, uses) -> None:
        """Say what the model holds, as it is registered, and what used it: ``uses``, its records, None when they could
        not be read, of which nothing is said."""
        spec, said = registry.get(self.name.text()), []
        if spec is not None and spec.compiled is not None:
            said.append(", ".join(model_import.counted(len(held), words) for held, words in (
                (spec.compiled.var_names, "variable"), (spec.compiled.param_names, "parameter"),
                (spec.compiled.entry_points, "drive"))) + ".")
        if uses:
            said.append(f"Used by {used_words(uses)}.")
        self.line.setText(" ".join(said))
        self.line.setVisible(bool(said))


class _FailedRow(Ruled):
    """A model's file that did not load: which and why, and the one button that helps, which opens the folder it stands
    in, where it can be mended or taken away. There is no model here to open or to delete."""

    def __init__(self, path, problem: str, *, opens_folder) -> None:
        room = design.scaled(design.GAP["side_block"])
        super().__init__(bottom=design.SIZE["hair"], colour="rule_light", gap_top=room, gap_bottom=room)
        message = MessageRow("err", _may_wrap(f"Failed to load {path.name}: {problem}"))
        self.sentence = message.sentence
        button = QPushButton(FOLDER_WORDS)
        button.setAccessibleName(f"Open the folder of {path.stem}")
        button.clicked.connect(lambda _checked=False: opens_folder(path.parent))
        self.box.addWidget(WordsAndButtons(message, [button]))


class ModelsScreen(QWidget):
    """The list of your own models over the builder, one page at a time."""

    def __init__(self, on_saved, parent=None):
        """``on_saved(name)`` is called after a model was saved or imported (its name) or deleted (""), and when an
        import that was refused found another model there (""), once the list names what is now there."""
        super().__init__(parent)
        self._on_saved = on_saved
        self.builder = ModelBuilderScreen(on_saved=self._saved, on_back=lambda: self._turn_to("list"))

        self.page = Page()
        head = PageHead(TITLE, SENTENCE)
        self.type_button = style.set_class(QPushButton(style.access_key(TYPE_WORDS)), cls="primary")
        self.type_button.clicked.connect(self._open_builder)
        self.import_button = QPushButton(IMPORT_WORDS)
        self.import_button.clicked.connect(self._import_pressed)
        head.add_action(self.type_button)
        head.add_action(self.import_button)
        self.page.add_fixed(head)
        self.page.add_gap(design.scaled(design.GAP["head_to_body"]), design.scaled(design.GAP["head_to_body_small"]))
        body = QWidget()
        lines = QVBoxLayout(body)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["block"]))
        self._notice_box = QWidget()               # what the last import brought in; hidden while there is nothing to say
        self._notice_lines = QVBoxLayout(self._notice_box)
        self._notice_lines.setContentsMargins(0, 0, 0, 0)
        self._notice_lines.setSpacing(0)
        self._notices: list = []                   # its rows, kept to take away again
        self._notice_box.setVisible(False)
        lines.addWidget(self._notice_box)
        self._models_list = QVBoxLayout()          # rebuilt by refresh_models()
        self._models_list.setSpacing(0)
        self._model_rows: list = []                # what the list holds, each a row of it, kept to take away again
        lines.addLayout(self._models_list)
        self.scroller = self.page.add_scrolling(body)
        self.refresh_models()

        self._pages = QStackedWidget()
        self._pages.addWidget(self.page)
        self._pages.addWidget(self.builder)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._pages)

    def set_small(self, on: bool) -> None:
        """The form of the low window, or the usual one, for both pages."""
        self.page.set_small(on)
        self.builder.set_small(on)

    @reported()
    def showEvent(self, event):
        """The part comes into sight: what used each model is read again, since a training may have ended meanwhile."""
        super().showEvent(event)
        self._say_uses()

    # ── the two pages ──
    def show_page(self, name: str) -> None:
        """Show the list ("list") or the builder ("builder"); KeyError for any other name, before anything
        moves."""
        if name not in PAGES:
            raise KeyError(f"not a page of Your own models: {name!r}")
        self._pages.setCurrentIndex(PAGES.index(name))

    def current_page(self) -> str:
        """The key of the page shown: the list's until another is shown."""
        return PAGES[self._pages.currentIndex()]

    def first_focus(self) -> QWidget:
        """Where the keyboard starts: on the builder where that page says, the model's name unless it opened closed; on
        the list, which has no setting, the button that opens the builder, which starts no run."""
        return self.builder.first_focus() if self.current_page() == "builder" else self.type_button

    def _turn_to(self, name: str) -> None:
        """Show a page from a button of this part, and give its first stop the keyboard, as a move does."""
        self.show_page(name)
        self.first_focus().setFocus(Qt.OtherFocusReason)

    def _lets_go(self, leaves: str) -> bool:
        """Whether the builder may show another model: at once while nothing typed on it is unsaved, else once the question
        is answered with its other answer, ``leaves``. The safe one goes on with what is there."""
        held = self.builder.unsaved()
        if not held or ask(self, NOT_SAVED_TITLE, _may_wrap(NOT_SAVED_TEXT.format(held)), GO_ON, leaves, loses_work=True):
            return True
        self._turn_to("builder")
        return False

    def _open_builder(self) -> None:
        """"Type a model": the builder on a blank form."""
        if not self._lets_go(LEAVE_AND_TYPE):
            return
        self._say_imported(None)
        self.builder.reset()
        self._turn_to("builder")

    def _saved(self, name: str) -> None:
        """The builder saved ``name``: the list names it, then the window hears it."""
        self.refresh_models()
        self._on_saved(name)

    # ── the actions ──
    def _tell(self, title: str, text: str, marker: str) -> None:
        """Tell ``text`` with an OK button, in the one dialog the window asks and tells through."""
        ask(self, title, text, OK_TEXT, marker=marker)

    def _held_off(self, doing: str) -> bool:
        """Whether a live run holds an action off, said in ``doing``'s words when it does: the run may be reading the
        models."""
        live = controller().is_live()
        if live:
            self._tell(BUSY_TITLE, BUSY_TEXT.format(doing), "info")
        return live

    def _edit_user_model(self, name: str):
        """"Open": the builder on the model ``name``, or why its file will not open."""
        if not self._lets_go(LEAVE_AND_OPEN.format(name)):
            return
        try:
            self.builder.load_existing(name)
        except Exception as e:                       # noqa: BLE001 -- a corrupt file must not crash
            self._tell("Cannot open model", f"Could not load '{name}':\n{e}", "warn")
            return
        self._say_imported(None)
        self._turn_to("builder")

    def _open_folder(self, name: str) -> None:
        """"Open the folder" of a model: its own, in Windows' file window."""
        plans.open_folder(config.model_folder(name))

    def _import_pressed(self) -> None:
        """"Import a model…": a folder is asked for, read, and copied in; the list and the window then name its model,
        and the page says what came in and what did not. A folder that cannot come in is told with the reason, and
        nothing of it is there; the models are read again all the same, since one put there by hand while PRISM is open
        may be what the reason speaks of."""
        if self._held_off("importing"):
            return
        folder = choose_folder(self, CHOOSER_TITLE)
        if not folder or self._held_off("importing"):        # a run may have started while the folder was chosen
            return
        self._say_imported(None)
        listed, found, problem = registry.user_model_names(), None, ""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            found = model_import.read_folder(folder)
            model_import.import_folder(found)
        except Exception as e:                       # noqa: BLE001 -- told, as every refusal of a page is
            problem = str(e) or type(e).__name__
        finally:
            registry.load_user_models()
            QApplication.restoreOverrideCursor()
        self.refresh_models()
        if problem:
            if registry.user_model_names() != listed:
                self._on_saved("")
            self._tell("Model not imported", problem, "err")
            return
        self._say_imported(found)
        self._on_saved(found.name)

    def _delete_user_model(self, name: str):
        """"Delete": asked first, in words that say what goes, where to, and what stays; then the whole folder is moved
        to the Recycle Bin. While any of it still stands the model stays on the list, and the page says what became of
        it; so it does of a folder that is gone and may not be in the Recycle Bin, which the question promised."""
        if self._held_off("deleting"):
            return
        if not ask(self, "Delete model", f"Delete the model {name}?", KEEP_IT, DELETE_IT, loses_work=True,
                   beneath=self._what_a_delete_takes(name)):
            return
        if self._held_off("deleting"):               # a run may have started while the question stood open
            return
        self._say_imported(None)
        try:
            said = model_store.delete_user_model(name, recycle=recycle_bin.move_to_recycle_bin)
        except Exception as e:                       # noqa: BLE001
            self._tell("Delete failed", str(e), "warn")
            return
        registry.unregister(name)
        self.refresh_models()
        # The row whose Delete was pressed is gone with the keyboard it held: the list's first stop takes it, as
        # after a move of this part, rather than whatever the toolkit finds next.
        self.first_focus().setFocus(Qt.OtherFocusReason)
        self._on_saved("")
        if said:
            self._tell("Model deleted", said, "warn")

    def _what_a_delete_takes(self, name: str) -> str:
        """What a delete of the model ``name`` does to its folder and to the records that used it, as things stand."""
        folder = config.model_folder(name)
        held = model_import.contents(model_store.folder_files(folder), name)
        if held:
            said = f"Its whole folder goes to the Recycle Bin, with {held}."
        elif folder.exists():
            said = "Its folder, which holds no file, goes to the Recycle Bin."
        else:
            said = "Its folder is not there any more, so this only takes it off the list."
        uses = self._uses()
        if uses is None:
            return f"{said} Records could not be read, so whether anything used it is not known."
        mine = uses.get(name.upper(), ())
        if not mine:
            return said
        stay, need = ("stays", "needs") if len(mine) == 1 else ("stay", "need")
        return (f"{said} Records holds {used_words(mine)} of it, which {stay} but {need} a model of this name to be "
                f"used.")

    # ── what the list says ──
    def _uses(self) -> "dict | None":
        """The records that used each model, by its name; None when they could not be read, which the log says why of:
        the list of models stands without them."""
        try:
            return used.records_by_model()
        except Exception as e:                       # noqa: BLE001 -- a store of any state at all may stand there
            log.warning("What used each model could not be read from Records: %s", e)
            return None

    def _say_uses(self) -> None:
        """Each row's line said again, with what used its model read now."""
        uses = self._uses()
        for row in self._model_rows:
            if isinstance(row, ModelRow):
                row.say(None if uses is None else uses.get(row.name.text().upper(), ()))

    def _say_imported(self, found) -> None:
        """Say what the import ``found`` brought in, and each thing it left out with why; None says nothing. The list
        goes to its top, where it is said."""
        for row in self._notices:
            self._notice_lines.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._notices = []
        if found is not None:
            came = f"{found.name} came in with {model_import.contents(found.files, found.name)}."
            if found.left_out:
                came += " What was left out follows, each with why."
            self._notices = [MessageRow("fine", _may_wrap(came), lead="Imported"),
                             *(MessageRow("warn", _may_wrap(why), lead=_may_wrap(name)) for name, why in found.left_out)]
            for row in self._notices:
                self._notice_lines.addWidget(row)
            self.scroller.verticalScrollBar().setValue(0)
        self._notice_box.setVisible(bool(self._notices))

    def refresh_models(self) -> None:
        """Rebuild the user-model list (one row per registered model + any startup load failures). The rows it held are
        taken away by name, never through the layout's items: the wrapper of an item stays registered after its
        layout has let the item go."""
        for w in self._model_rows:
            self._models_list.removeWidget(w)
            w.setParent(None)
            w.deleteLater()
        names = registry.user_model_names()
        self._model_rows = [ModelRow(name, opens=self._edit_user_model, opens_folder=self._open_folder,
                                     deletes=self._delete_user_model) for name in names]
        self._model_rows += [_FailedRow(path, msg, opens_folder=plans.open_folder) for path, msg in registry.load_errors]
        if not self._model_rows:
            self._model_rows = [Sentence(NONE_TEXT)]
        for row in self._model_rows:
            self._models_list.addWidget(row)
        self._say_uses()
