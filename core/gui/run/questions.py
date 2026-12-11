"""What a stop and a close ask, and what a page says while its run stops: the question the stop button asks for each
kind of run and each stage, the question the window asks when it is closed during a run, the question of keeping a
training a stop kept, the line that says when a stop asked for is taken, and the reason Windows is given not to end
the session while a run is live. Words only: no toolkit, no engine and none of the engine's settings are imported
here, so the words are read and tested with no window.

Each question's first answer is the safe one: it changes nothing, it is the default, and Enter and Escape mean it.
The other answer is drawn as losing work where taking it loses what cannot be had again. A run whose stop loses
nothing (a run that only loads a record) is stopped with no question.
"""
from dataclasses import dataclass

from ..texts import date_text, duration_text, number_text

#: The page's button that withdraws a stop asked for, and the close that waits for it.
WITHDRAW_TEXT = "Don't stop after all"
#: The page's line while the window waits for its run to end before it closes.
CLOSING_TEXT = "PRISM closes when the run has stopped."
#: How the run ended, for each end at which a close that waited for it is carried out: at any other (a failure, or a
#: refusal made before anything was spent) the window stays open, and the run's page says so.
CLOSES_AT = ("stopped", "finished")
STAYED_OPEN_TEXT = "PRISM stayed open: the run failed."
#: The page's line while the window waits for a training to save its posterior, which no stop interrupts, before
#: it closes; the page's button that withdraws that close, no stop having been asked; and what it leaves said.
CLOSING_SAVED_TEXT = "PRISM closes when the posterior is saved."
KEEP_OPEN_TEXT = "Keep PRISM open"
KEPT_OPEN_TEXT = "PRISM stays open."
#: Said on the page when a stop is withdrawn in time, filled with the run's word.
WITHDRAWN_TEXT = "The stop was withdrawn. The {} goes on."
#: Said on the page when a stop is withdrawn too late, the run having begun to stop.
BEGUN_TO_STOP_TEXT = "Too late: the run had already begun to stop."
#: Said on the page when a stop is asked for after the run has ended.
ALREADY_FINISHED_TEXT = "Too late: the run had already finished."
#: Said on the page when a stop is asked for once the training has begun to save its posterior.
SAVING_TEXT = "Too late: the posterior was already being saved, which cannot be stopped."
#: Said under the ended sentence of a training stopped before its fit kept anything.
NOT_KEPT_TEXT = "No training was kept: the fit had not begun."
#: The leads of what a stop of a training on sets of recordings keeps and what it loses, as its question and the
#: page's "If you stop now" say them.
KEPT_LEAD = "Kept."
LOST_LEAD = "Lost."
#: The question of keeping a training a stop kept, its two answers, and what Discard leaves said.
KEEP_QUESTION = "Keep this training so you can resume it later?"
KEEP_TEXT = "Keep"
DISCARD_TEXT = "Discard"
DISCARDED_TEXT = "The training was discarded."
#: What Discard leaves said of a training the records no longer hold, and of one whose run's history cannot be read.
GONE_TEXT = "The training was already gone."
UNFOUND_TEXT = "Nothing was discarded: the run's history that names the training cannot be read."
#: The question asked before a kept training is deleted where nothing has asked about it yet: by "Delete" on the
#: Training step's list of kept trainings and on the Narrowing round step's list of kept rounds, and by "Discard" on
#: the past view of a run whose kept training is offered. Its titles, a training's and a narrowing round's; its
#: sentence of the epochs deleted (one, or none counted), or of the passes, which a training on sets of recordings
#: counts; and its two answers, the safe one first.
DELETE_KEPT_TITLE = "Delete this kept training?"
DELETE_ROUND_TITLE = "Delete this kept narrowing round?"
DELETE_KEPT_TEXT = "The {} epochs kept are deleted; the next training starts from its first epoch."
DELETE_KEPT_ONE_TEXT = "The 1 epoch kept is deleted; the next training starts from its first epoch."
DELETE_KEPT_UNCOUNTED_TEXT = "The epochs kept are deleted; the next training starts from its first epoch."
DELETE_SET_TEXT = "The {} passes kept are deleted; the next {} starts from its first pass."
DELETE_SET_ONE_TEXT = "The 1 pass kept is deleted; the next {} starts from its first pass."
DELETE_SET_UNCOUNTED_TEXT = "The passes kept are deleted; the next {} starts from its first pass."
KEEP_IT, DELETE_IT = "Keep it", "Delete it"
#: The words of the close question.
CLOSE_TITLE = "Close PRISM?"
KEEP_RUNNING = "Keep running"
STOP_AND_CLOSE = "Stop the run and close"
WAIT = "Wait"
CLOSE_WHEN_STOPPED = "Close when it has stopped"
CLOSE_WHEN_SAVED = "Close when it is saved"
#: A training and a narrowing round, which simulate and fit: their stop keeps what each stage leaves.
TRAINING_WORDS = ("Training", "Narrowing round")
#: Why a run is stopped when Windows ends the session ("shut down anyway"), as its history keeps it; and what its text
#: says then, filled with that reason: a stop asked for, or, for a training saving its posterior, the save going on.
SHUT_DOWN_REASON = "Windows shut down"
STOP_REASON_TEXT = "A stop was asked for: {}."
SAVE_GOES_ON_TEXT = "{}: the posterior is still being saved, which no stop interrupts."

# The question of each other kind of run, by its word: title, what its stop keeps, the safe answer, the other.
_OTHERS = {
    "Prior build": ("Stop the prior build?",
                    "Nothing of the prior is kept; it is built again from the start next time.",
                    "Keep building", "Stop the build"),
    "Check": ("Stop this check?", "A check writes its record only when it finishes, so nothing of this one is "
              "kept.", "Keep it running", "Stop and discard it"),
    "Inference": ("Stop the inference?", "The inference is not kept. An observation it has already written stays in "
                  "Records.", "Keep it running", "Stop the inference"),
}
# A run the window has no words of its own for (a test's bare run): its stop keeps nothing it has not written.
_ANY = ("Stop the run?", "What the run has not written yet is not kept.", "Keep it running", "Stop the run")


@dataclass(frozen=True)
class Question:
    """One question: its title, its sentence and the words beneath it ("" for none), the safe answer and the other,
    and whether the other loses work."""
    title: str
    sentence: str
    beneath: str
    safe: str
    other: str
    loses_work: bool


def stop_question(status, model) -> "Question | None":
    """The question the stop button asks, for the run and the stage the run is in now; None when the stop asks
    nothing: a run whose stop loses nothing, and a training saving its posterior, whose stop button is greyed."""
    spec = model.spec
    if not spec.stop_asks:
        return None
    if spec.members:
        return _set_question(model)
    if spec.word in TRAINING_WORDS:
        return _training_question(spec, model)
    if spec.word == "Check":
        return check_stop_question(spec)
    title, _kept_words, safe, other = _OTHERS.get(spec.word, _ANY)
    return Question(title, _stop_kept(spec), "", safe, other, True)


def check_stop_question(spec) -> Question:
    """The question a check's stop button asks: its title the button's own words asked ("Stop the audit?"), what its
    stop keeps (that a check writes its record only when it finishes, unless its page handed its run its own words),
    "Keep it running" the safe answer and the other, the page's own words where it handed some, drawn as losing
    work."""
    _title, _kept_words, safe, other = _OTHERS["Check"]
    words = spec.stop_button.rstrip().removesuffix("\u2026").rstrip()
    return Question(f"{words}?" if words else _title, _stop_kept(spec), "", safe,
                    spec.facts.get("stop_answer") or other, True)


def close_question(status, model) -> Question:
    """The question the window asks when it is closed during a run: whether to stop the run and close once it has
    stopped; with a stop asked for already, whether to close once it has stopped; for a training saving its
    posterior, which no stop interrupts, whether to close once it is saved; and, while the run waits to be tried
    again, whether to end its tries and close: what it kept stays kept, so nothing is lost. The second answer is
    drawn as losing work where the stop's own is."""
    who = f"{status.word} {status.name}".strip()
    if status.state == "retrying":
        from .retry import failure_words           # here, not at the top: that module reads this one's words
        return Question(CLOSE_TITLE, f"{who} is waiting to try again.", failure_words(status, model, None)[0],
                        KEEP_RUNNING, STOP_AND_CLOSE, False)
    if status.stop_requested:
        return Question(CLOSE_TITLE, f"{who} is stopping.", stopping_line(status, model), WAIT, CLOSE_WHEN_STOPPED,
                        False)
    beneath = [f"It has been running for {duration_text((model.now() - model.started).total_seconds())}"
               f"{_where(model)}."]
    if model.spec.word in TRAINING_WORDS and model.stage_kind() == "saving":
        return Question(CLOSE_TITLE, f"{who} is running.", beneath[0], KEEP_RUNNING, CLOSE_WHEN_SAVED, False)
    stop = stop_question(status, model)
    loses = False
    if stop is not None:
        spec = model.spec
        kept = stop.sentence if spec.word in TRAINING_WORDS else _stop_kept(spec)
        beneath += [kept] + ([stop.beneath] if stop.beneath else [])
        loses = stop.loses_work
    return Question(CLOSE_TITLE, f"{who} is running.", " ".join(beneath), KEEP_RUNNING, STOP_AND_CLOSE, loses)


def keep_question(note, unit: str = "epoch") -> tuple[str, str]:
    """The question of keeping the training a stop kept, read from its note (``passes``, ``resumed``, ``saved_here``,
    ``processes``), never from the records the window saw: the question, and what stands beneath it. ``unit`` is what
    a saved pass of the training is called: an epoch of today's fit, a pass of a training on sets of recordings."""
    epochs, sessions = _counted(note.passes, unit), _counted(note.processes, "session")
    if not note.resumed:
        them = "it" if note.passes == 1 else "them"
        beneath = (f"It stopped after {unit} {number_text(note.passes)}; the {epochs} "
                   f"{'is' if note.passes == 1 else 'are'} kept until you discard {them}.")
    elif not note.saved_here:
        beneath = (f"Nothing new was saved since it was resumed. Discard deletes the whole training: {epochs}, saved "
                   f"over {sessions}.")
    else:
        beneath = f"Discard deletes the whole training: {epochs}, saved over {sessions}."
    return KEEP_QUESTION, beneath


def delete_kept_question(epochs, *, sets: bool = False, round_: bool = False) -> Question:
    """The question asked before a kept training of ``epochs`` epochs is deleted (anything but a whole number above
    nought: none counted), or of ``epochs`` passes, with ``sets``, for a training on sets of recordings, a kept
    narrowing round's with ``round_`` (one on sets of recordings): "Keep it" the safe answer, the other drawn as losing
    work, since what it deletes is the training's every saved epoch or pass."""
    counted = isinstance(epochs, int) and not isinstance(epochs, bool) and epochs > 0
    if sets or round_:
        what = "narrowing round" if round_ else "training"
        sentence = (DELETE_SET_UNCOUNTED_TEXT.format(what) if not counted else
                    DELETE_SET_ONE_TEXT.format(what) if epochs == 1 else
                    DELETE_SET_TEXT.format(number_text(epochs), what))
    else:
        sentence = (DELETE_KEPT_UNCOUNTED_TEXT if not counted else
                    DELETE_KEPT_ONE_TEXT if epochs == 1 else DELETE_KEPT_TEXT.format(number_text(epochs)))
    return Question(DELETE_ROUND_TITLE if round_ else DELETE_KEPT_TITLE, sentence, "", KEEP_IT, DELETE_IT, True)


def what_a_stop_keeps(word: str, name: str) -> str:
    """What the stop of a run that is no training keeps, as its stop's question says it, its record named where the
    words name one: the run's end says it after the stop's date."""
    return _OTHERS.get(word, _ANY)[1].replace("{name}", f"{name} " if name else "")


def set_stop_words(model) -> tuple[str, str]:
    """What a stop of a training on sets of recordings keeps and what it loses, as it lands: the set trainer takes a
    stop as the pass in progress ends, before that pass is saved, so the training in progress is kept to its last saved
    pass and the pass in progress is lost (about its pace's worth of work); every training finished is kept; the
    trainings after it, and the average, are not made. During the averaging every training is kept and only the
    average is lost. Each is a sentence or two, after ``KEPT_LEAD`` and ``LOST_LEAD``; what goes on from what is kept
    is said for a training and for a narrowing round, whose run pages offer it."""
    count, member, saved = model.spec.members, model.member(), model.saved_pass()
    strips = model.members()
    done = [strip.number for strip in strips if strip.word == "Done"]
    if model.averaging() is not None and model.averaging()[0] == "Now":
        return (f"All {number_text(count)} trainings, finished. Continue writes the average.",
                "The average, which is not made.")
    one = count == 1
    kept = []
    if done:
        kept.append(f"{_trainings(done)}, finished")
    if saved:
        kept.append(f"{'the training' if one else f'training {number_text(member)}'} to pass {number_text(saved)}")
    if kept:
        said = ", and ".join(kept)
        said = said[:1].upper() + said[1:] + "."
        if model.spec.word in ("Training", "Narrowing round"):          # what goes on from there on the run's page
            said += " Resume trains on from there." if saved else " Continue trains the trainings left."
    else:
        said = f"Nothing yet: no pass of {'the training' if one else f'training {number_text(member)}'} has been saved."
    bound = model.stop_bound()
    lost = [f"The pass in progress{f', about {bound} of work' if bound else ''}."]
    later = [strip.number for strip in strips if strip.word in ("To come", "Not made")]   # once ended: not made
    unmade = ([] if saved or one else [member]) + later
    if one:
        lost.append("The posterior is not made.")
    elif unmade:
        which = _trainings(unmade)
        which = which[:1].upper() + which[1:]
        lost.append(f"{which}, and the average, are not made." if len(unmade) > 1 else
                    f"{which} and the average are not made.")
    else:
        lost.append("The average is not made.")
    return said, " ".join(lost)


def stopping_line(status, model) -> str:
    """When a stop asked for is taken, as the page, the foot and Home say it while the run stops: the run's own
    sentence while it is stopping."""
    return model.sentence()


def shutdown_reason(status, model) -> str:
    """The reason Windows is given not to end the session while the run is live, the words Windows lists beside
    PRISM when a sign-out or a shutdown is asked for: what the run is doing, and what shutting down loses and keeps.
    A training's simulation, its fit and its saving of the posterior have words of their own (a fit not saved as it
    goes is lost whole); before its simulation, and in any other run, shutting down stops it, followed by what its
    stop keeps, as its stop's question says it (nothing for a run whose stop keeps nothing it would ask about)."""
    spec = model.spec
    who = f"{spec.word} {spec.name}".strip()
    if spec.word in TRAINING_WORDS:
        kind = model.stage_kind()
        doing = {"simulation": "simulating", "fit": "fitting", "saving": "saving its posterior"}.get(kind)
        if doing is not None and kind != "simulation" and model.fit_not_saved():
            return (f"{who} is {doing}. Shutting down loses the fit: nothing of it can be saved. The simulations are "
                    f"kept.")
        if kind == "simulation":
            return f"{who} is simulating. Shutting down stops it; the simulations done so far are saved first."
        if kind == "fit":
            return f"{who} is fitting. Shutting down loses the epoch in progress; the epochs finished so far are kept."
        if kind == "saving":
            return (f"{who} is saving its posterior. Shutting down stops it; the training is kept with its fit "
                    f"complete, and resuming it writes the posterior.")
        if spec.members:
            kept, lost = set_stop_words(model)
            return f"{who} is running. Shutting down stops it. {KEPT_LEAD} {kept} {LOST_LEAD} {lost}"
        return f"{who} is running. Shutting down stops it. {_training_question(spec, model).sentence}"
    kept = _stop_kept(spec) if spec.stop_asks else ""
    return f"{who} is running. Shutting down stops it." + (f" {kept}" if kept else "")


# ── the parts ──
def _set_question(model) -> Question:
    """The stop's question of a training on sets of recordings: when the stop lands (as the pass in progress ends, up
    to its pace from now; at the averaging's next line during the averaging), and beneath it what it keeps and what it
    loses (``set_stop_words``); keeping training the safe answer, the other drawn as losing no work that cannot be had
    again."""
    title = "Stop training?" if model.spec.word == "Training" else "Stop the narrowing round?"
    averaging = model.averaging()
    if averaging is not None and averaging[0] == "Now":
        sentence = "It stops at the averaging's next line of output."
    else:
        bound = model.stop_bound()
        sentence = "It stops when the pass in progress ends" + (f", up to about {bound} from now." if bound else ".")
    kept, lost = set_stop_words(model)
    return Question(title, sentence, f"{KEPT_LEAD} {kept} {LOST_LEAD} {lost}", "Keep training", "Stop training", False)


def _trainings(numbers) -> str:
    """Trainings of an average by their numbers, as a sentence names them: "training 3", "trainings 2 and 3",
    "trainings 1 to 3"."""
    numbers = sorted(numbers)
    if len(numbers) == 1:
        return f"training {number_text(numbers[0])}"
    if len(numbers) == 2:
        return f"trainings {number_text(numbers[0])} and {number_text(numbers[1])}"
    return f"trainings {number_text(numbers[0])} to {number_text(numbers[-1])}"


def _training_question(spec, model) -> "Question | None":
    title = "Stop training?" if spec.word == "Training" else "Stop the narrowing round?"
    kind = model.stage_kind()
    if kind == "saving":
        return None
    if kind == "simulation":
        done = model.batches_done() or 0
        if done:
            batches = _counted(done, "batch")
            sentence = (f"The {batches} simulated so far {'is' if done == 1 else 'are'} kept; the batch in progress "
                        f"is not. You can continue from batch {number_text(done)}.")
        else:
            sentence = "Nothing has been simulated yet; the batch in progress is not kept."
        return Question(title, sentence, "", "Keep training", "Stop and keep the simulations", False)
    if kind == "fit":
        if model.fit_not_saved():
            return Question(title, "The simulations are kept. The fit stops when the epoch in progress ends; this "
                                   "training is not saved as it goes, so the fit so far is lost.", "", "Keep training",
                            "Stop and lose the fit", True)
        bound = model.stop_bound()
        when = f", up to about {bound} from now" if bound is not None else ""
        last = model.last_epoch_ends()
        beneath = ("" if last is None else
                   f"This epoch may be the last: if validation does not improve, the fit ends by itself at about "
                   f"{date_text(last, model.now())}.")
        return Question(title, f"The simulations are kept. The fit stops when the epoch in progress ends{when}; every "
                               f"epoch finished so far is kept.", beneath, "Keep training", "Stop training", False)
    sentence = "Nothing has been simulated yet."
    if spec.facts.get("rotated") is not False:
        sentence += " The rotation will be computed again next time."
    return Question(title, sentence, "", "Keep training", "Stop training", False)


def _kept(spec, kept: str) -> str:
    """What the stop of a run of another kind keeps, its record named where the sentence names one."""
    return kept.replace("{name}", f"{spec.name} " if spec.name else "")


def _stop_kept(spec) -> str:
    """What the stop of a run that is no training keeps: the words its page handed its run (``facts["stop_keeps"]``),
    else its kind's."""
    return spec.facts.get("stop_keeps") or _kept(spec, _OTHERS.get(spec.word, _ANY)[1])


def _where(model) -> str:
    """Where a training is, as the close question says it after how long it has run; nothing before its
    simulation, whose stop sentence says it, and nothing for another run."""
    if model.spec.word not in TRAINING_WORDS:
        return ""
    if model.spec.members:
        doing = model.doing()
        if doing == "Averaging the trainings":
            return " and is averaging its trainings"
        return "" if doing == "Running" else f" and is in {doing[:1].lower()}{doing[1:]}"
    kind = model.stage_kind()
    if kind == "simulation":
        done = model.batches_done()
        return " and is in its simulation" + ("" if not done else f", at batch {number_text(done)}")
    if kind == "fit":
        epochs = model.epochs()
        return " and is in its fit" + ("" if not epochs else f", at epoch {number_text(epochs[-1].epoch)}")
    if kind == "saving":
        return " and is saving its posterior"
    return ""


def _counted(count: int, unit: str) -> str:
    """``count`` of ``unit`` as the window writes it: "1 epoch", "62 epochs", "6,150 batches", "41 passes"."""
    plural = "es" if unit in ("batch", "pass") else "s"
    return f"{number_text(count)} {unit}{'' if count == 1 else plural}"
