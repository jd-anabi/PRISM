"""What a reopened window can offer, worked out from the run history and the kept trainings, with no toolkit, no torch
and no reading of its own: each kept training on sets of recordings, resumable or not and why, with its place in an
average when it has one, a kept narrowing round's on its own step; and each average begun and not finished whose next
training is not kept, continued after its last finished training. Every offer is said in the window's words: how it
stopped, where and when; and each names the step whose page takes it.

A training of today's design is no longer trained by the window, a narrowing round's among them: its kept training is
listed on the Training step, to be deleted, and says why it offers no Resume, and its history offers nothing to
continue.

The reading is the caller's (``core/gui/panels/inference/resume.py``'s ``read_offers``), never while a run is live.
"""
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable

from .keys import place_words
from .step_facts import stopped_words
from .texts import date_text, number_text

#: The kinds of an offer: a kept training to resume, a kept narrowing round, resumed on its own step, and an average
#: begun and not finished, to continue.
KINDS = ("resume", "round", "average")
#: The words of the run history that a training and a narrowing round are recorded under.
TRAINING = "Training"
ROUND = "Narrowing round"
#: The buttons of each offer that can be pressed.
RESUME_BUTTON = "Resume"
CONTINUE_AVERAGE_BUTTON = "Continue"
#: A kept training with no name, as Records labels one.
UNNAMED = "Unnamed unfinished training"
#: The sentences of a kept training.
READ_BACK_TEXT = "Resuming first reads the simulation set back, about four minutes at full size."
FIT_FINISHED_TEXT = "Its fit is finished; resuming writes the posterior without training again."
GONE_PRIOR = "a prior no longer in Records"
GONE_OBSERVATION = "an observation no longer in Records"
GONE_POSTERIOR = "a posterior no longer in Records"
#: What a kept narrowing round's row says its Resume loads.
LOADS_TEXT = "Resume loads {}, its {} and {}, and puts them in use."
#: The heading of each step's list of what it keeps, and where the past view of a run says a kept training, or a kept
#: narrowing round, that cannot be resumed can be deleted, after saying, against what the run kept then, that it
#: cannot be resumed now.
KEPT_HEADS = {"training": "Kept trainings", "narrowing": "Kept narrowing rounds"}
DELETED_WHERE_TEXT = "It can be deleted under '{}' in {}."
NOT_NOW_TEXT = "It cannot be resumed now."
#: Why a kept training of today's design offers no Resume.
TODAYS_DESIGN_TEXT = ("It is a training of today's design, which the window no longer trains; the command line's "
                      "training resumes it.")
#: A kept training on sets of recordings, as its row heads it: its place in an average, or its label, then how it
#: stopped and after which pass.
MEMBER_WORDS = "Training {} of {} of {}"
ROUND_MEMBER_WORDS = "Training {} of {} of the round {}"
SET_HOW = {"kept when stopped": "stopped after pass {}", "finished": "its fit ended after pass {}",
           "running": "running"}
SET_HOW_OTHER = "stopped unexpectedly after pass {}"
SET_RESUME_TEXT = "Resume makes its next pass at once, with the settings it was started with."
SET_FOLLOW_TEXT = "The trainings after it follow as planned, then their average is written."
SET_TRAINS_ON_TEXT = "It trains on {}."
SET_ROUND_ON_TEXT = "It trains around {}, narrowed from {}, on {}."
SET_REGION_TEXT = "It trains on in the region its rows were drawn in; the region is never drawn again."
#: An average begun and not finished, as its row says it.
FINISHED_WORDS = "{} finished; {} to come"
CONTINUE_TEXT = "Continue trains the trainings left from their own seeds, with its settings, then writes the average."


@dataclass(frozen=True)
class Offer:
    """One thing a reopened window can offer. ``kind`` is one of ``KINDS``; ``run`` the id of the run whose history it
    comes from, or for a kept training the newest run that kept it, None when no history names it; ``kept`` the kept
    training's id; ``batch`` the batches its simulation set holds, read from the set; ``epoch`` the epochs a kept
    training holds; ``sentence`` what Home and the Training step say of it; ``why_not`` why a kept training cannot be
    resumed now, "" when it can; ``label`` its name, or a kept training's label; ``how`` how it stopped, in words;
    ``at`` the moment it is ordered by; ``named`` whether a kept training has a name of its own; ``step`` the step whose
    page takes it, "training", or "narrowing" for a narrowing round's; ``loads`` and ``match``, of today's design, are
    "" and empty. ``sets`` marks a training on sets of recordings; ``member``, ``trainings`` and ``average`` its place in
    an average; ``continued_as`` which route continues an average begun and not finished."""
    kind: str
    run: "str | None"
    kept: "str | None"
    batch: "int | None"
    sentence: str
    why_not: str
    epoch: "int | None" = None
    label: str = ""
    how: str = ""
    at: "datetime | None" = None
    named: bool = True
    step: str = "training"
    loads: str = ""
    match: tuple = ()
    sets: bool = False
    member: "int | None" = None
    trainings: "int | None" = None
    average: str = ""
    continued_as: str = ""

    @property
    def headline(self) -> str:
        """The first line of the offer's row: a training on sets of recordings by its place and how it stopped,
        "Training 2 of 3 of 'tier1_avg', stopped after pass 41"; any other by its label and how it stopped."""
        if self.kind == "average":
            return self.label
        if self.sets:
            return f"{self.label}, {self.how}" if self.how else self.label
        return f"{self.label}: {self.how}"

    @property
    def button(self) -> str:
        """The words of the button that takes the offer, "" for one that has none."""
        if self.why_not:
            return ""
        if self.kind == "average":
            return CONTINUE_AVERAGE_BUTTON
        if self.kind in ("resume", "round"):
            return RESUME_BUTTON
        return ""


def _moment(value) -> "datetime | None":
    """A time as a record holds it, with its zone, in local time; None for anything else."""
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            moment = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
    if moment.tzinfo is None:
        return None
    try:
        return moment.astimezone()
    except (OverflowError, OSError):
        return None


def _when(moment: "datetime | None") -> str:
    """A moment as the window writes one in a sentence: local time, the year form; "" for none."""
    return "" if moment is None else date_text(moment)


def _same_folder(one, other) -> bool:
    if not isinstance(one, str) or not isinstance(other, str) or not one or not other:
        return False
    return os.path.normcase(os.path.abspath(one)) == os.path.normcase(os.path.abspath(other))


def repeat_count(ident) -> int:
    """Which of the runs started in one second a run is: its id's own count, 1 for the first, whose id has none
    (``history.run_id`` gives the second ``-2``), so that of two runs started in one second the later counts as the
    newer. The history's own order of runs reads it too."""
    stem, _dash, count = str(ident or "").rpartition("-")
    return int(count) if stem and count.isdigit() else 1


def _whole(value) -> "int | None":
    return value if type(value) is int else None


def kept_label(kept) -> str:
    """A kept training as Records labels it: its name, or "Unnamed unfinished training" and when it was made."""
    name = getattr(kept, "posterior_name", "") or ""
    if isinstance(name, str) and name:
        return name
    made = _moment(getattr(kept, "created", None))
    return f"{UNNAMED}, {_when(made)}" if made is not None else UNNAMED


def as_sentence(clause) -> str:
    """A clause as a sentence: its first letter a capital, a full stop at its end; "" for none."""
    clause = str(clause or "").strip()
    if not clause:
        return ""
    return clause[:1].upper() + clause[1:] + ("" if clause.endswith((".", "!", "?")) else ".")


def resume_sentence(kept, prior_label: "str | None" = None, *, resumable: bool = True) -> str:
    """What the step that lists it says of a kept training of today's design: how it stopped, after which epoch and when
    it was last saved, its best validation loss and how many epochs ago, the simulation set and the prior it trains on,
    and that a resume reads the set back first; for one whose fit is finished, that resuming writes the posterior
    alone. Nothing of what a resume does for one that cannot be resumed (``resumable`` False), whose row says why
    instead. ``prior_label`` is how a sentence names the prior ("the prior retrain_prior", or an unnamed one by when it
    was made), None for one no longer in Records."""
    state = getattr(kept, "state", "") or ""
    passes = _whole(getattr(kept, "passes", None))
    saved = _when(_moment(getattr(kept, "saved_at", None)))
    after = f" after epoch {number_text(passes)}" if passes is not None else ""
    last = f", last saved {saved}" if saved else ""
    if state == "kept when stopped":
        opening = f"It was kept when stopped{after}{last}."
    elif state == "finished":
        opening = f"Its fit ended{after}{last}."
    else:
        reason = getattr(kept, "stop_reason", None)
        error = (getattr(kept, "stopped_on_purpose", None) is False and isinstance(reason, str)
                 and bool(reason.strip()))
        opening = f"It stopped unexpectedly{after}{last}" + (f", after the error '{reason.strip()}'." if error
                                                             else ".")
    said = [opening]
    best, since = getattr(kept, "best_validation_loss", None), _whole(getattr(kept, "passes_since_best", None))
    if isinstance(best, (int, float)) and not isinstance(best, bool):
        ago = ("at its last epoch" if since == 0 else "1 epoch ago" if since == 1
               else f"{number_text(since)} epochs ago" if since is not None else "")
        said.append(f"Best validation loss {best:.2f}" + (f", {ago}." if ago else "."))
    parents = getattr(kept, "parents", None) or {}
    simulation = parents.get("simulation") if isinstance(parents, dict) else None
    prior = prior_label or GONE_PRIOR
    if isinstance(simulation, str) and simulation:
        said.append(f"It trains on the simulation set {simulation} and {prior}.")
    if resumable:
        said.append(FIT_FINISHED_TEXT if state == "finished" else READ_BACK_TEXT)
    return " ".join(said)


def not_resumable_words(offer) -> str:
    """What the past view of a run says of the kept training, or the kept narrowing round, ``offer`` holds that cannot
    be resumed, under the run's own sentence, which says what the run kept then: that it cannot be resumed now, why,
    and where it can be deleted; "" for one that can be."""
    why = getattr(offer, "why_not", "")
    if not why:
        return ""
    step = getattr(offer, "step", "training")
    return f"{NOT_NOW_TEXT} {why} {DELETED_WHERE_TEXT.format(KEPT_HEADS[step], place_words(step))}"


def _place(kept) -> "dict | None":
    """A kept training's place in an average, from its configuration's block: its count, its number and the average's
    name; None for one of its own."""
    block = (getattr(kept, "config", None) or {}).get("averaging")
    if not isinstance(block, dict):
        return None
    trainings, member = block.get("trainings"), block.get("member")
    if type(trainings) is not int or type(member) is not int or not 1 <= member <= trainings:
        return None
    name = block.get("average") or block.get("asked") or ""
    return {"trainings": trainings, "member": member, "average": name if isinstance(name, str) else ""}


def _average_words(name: str) -> str:
    return f"'{name}'" if name else "an unnamed average"


def set_how(state, passes) -> str:
    """How a kept training on sets of recordings stopped and after which pass, as its row says it."""
    held = _whole(passes)
    said = SET_HOW.get(state, SET_HOW_OTHER)
    if held is None:
        return said.replace(" after pass {}", "")
    return said.format(number_text(held))


def _set_kept_offer(kept, runs: dict, prior_label, gone, label_of=lambda _kind, _ident: None) -> Offer:
    """A kept training on sets of recordings as an offer: its place in an average and how it stopped, why it cannot be
    resumed where it cannot (the record's own reason, else what of the records its Resume loads is gone), and what a
    Resume does. A kept narrowing round's, which holds the region its rows were drawn in, stands on the Narrowing round
    step, with the observation it trains around and the posterior it was narrowed from (``label_of``, by their kind and
    id, as a sentence names them, None for one no longer in Records)."""
    why = (" ".join(gone(kept)) if getattr(kept, "can_resume", False)
           else as_sentence(getattr(kept, "why_not", None) or "it cannot be resumed"))
    ident = getattr(kept, "id", None)
    place = _place(kept)
    round_ = getattr(kept, "region", None) is not None
    if place is not None:
        words = ROUND_MEMBER_WORDS if round_ else MEMBER_WORDS
        label = words.format(place["member"], place["trainings"], _average_words(place["average"]))
    else:
        label = kept_label(kept)
    state = getattr(kept, "state", None)
    passes = _whole(getattr(kept, "passes", None))
    saved = _when(_moment(getattr(kept, "saved_at", None)))
    said = [f"Last saved {saved}." if saved else ""]
    best = getattr(kept, "best_validation_loss", None)
    if isinstance(best, (int, float)) and not isinstance(best, bool):
        said.append(f"Best validation loss {best:.2f}.")
    parents = getattr(kept, "parents", None) or {}
    prior = parents.get("prior") if isinstance(parents, dict) else None
    named = prior_label(prior) if isinstance(prior, str) and prior else None
    if round_:
        refs = [parents.get(key) if isinstance(parents, dict) else None for key in ("observation", "parent_posterior")]
        around, narrowed_from = (label_of(kind, ref) if isinstance(ref, str) and ref else None
                                 for kind, ref in zip(("observation", "posterior"), refs))
        said.append(SET_ROUND_ON_TEXT.format(around or GONE_OBSERVATION, narrowed_from or GONE_POSTERIOR,
                                             named or GONE_PRIOR))
    else:
        said.append(SET_TRAINS_ON_TEXT.format(named or GONE_PRIOR))
    if not why:
        said.append(SET_RESUME_TEXT)
        if round_:
            said.append(SET_REGION_TEXT)
        if place is not None and place["member"] < place["trainings"]:
            said.append(SET_FOLLOW_TEXT)
    name = getattr(kept, "posterior_name", "")
    at = _moment(getattr(kept, "saved_at", None)) or _moment(getattr(kept, "created", None))
    return Offer("round" if round_ else "resume", runs.get(ident), ident, None,
                 " ".join(part for part in said if part), why, epoch=passes, label=label, how=set_how(state, passes),
                 at=at, named=isinstance(name, str) and bool(name),
                 step="narrowing" if round_ else "training", sets=True,
                 member=None if place is None else place["member"],
                 trainings=None if place is None else place["trainings"],
                 average="" if place is None else place["average"])


def average_offer(manifest, continued_as: str) -> "Offer | None":
    """An average begun and not finished as an offer (``manifest``, the record of its newest finished training, as
    ``set_average.unfinished_averages`` lists it; ``continued_as``, "training" or "round", which continues it): "Training
    1 of 3 of 'tier1_avg' finished; 2 to come", with Continue. None for a record whose place cannot be read."""
    place = _place(manifest)
    if place is None:
        return None
    words = ROUND_MEMBER_WORDS if continued_as == "round" else MEMBER_WORDS
    head = words.format(place["member"], place["trainings"], _average_words(place["average"]))
    label = FINISHED_WORDS.format(head, place["trainings"] - place["member"])
    at = _moment(getattr(manifest, "created", None))
    made = _when(at)
    sentence = " ".join(part for part in (f"Its last finished training was saved {made}." if made else "",
                                          CONTINUE_TEXT) if part)
    return Offer("average", None, getattr(manifest, "id", None), None, sentence, "", label=label, at=at,
                 step="training", sets=True, member=place["member"], trainings=place["trainings"],
                 average=place["average"], continued_as=continued_as)


def _kept_offer(kept, runs: dict, prior_label) -> Offer:
    """A kept training of today's design as an offer, a narrowing round's among them: the window trains it no more, so
    it says so, offers no Resume, and stands on the Training step with Delete alone."""
    ident = getattr(kept, "id", None)
    parents = getattr(kept, "parents", None) or {}
    ref = parents.get("prior") if isinstance(parents, dict) else None
    prior = prior_label(ref) if isinstance(ref, str) and ref else None
    how = stopped_words(getattr(kept, "state", None), getattr(kept, "stopped_on_purpose", None),
                        getattr(kept, "stop_reason", None))
    at = _moment(getattr(kept, "saved_at", None)) or _moment(getattr(kept, "created", None))
    name = getattr(kept, "posterior_name", "")
    return Offer("resume", runs.get(ident), ident, None, resume_sentence(kept, prior, resumable=False),
                 TODAYS_DESIGN_TEXT, epoch=_whole(getattr(kept, "passes", None)), label=kept_label(kept), how=how,
                 at=at, named=isinstance(name, str) and bool(name), step="training")


def offers(histories: Iterable[dict], kept_rows: Iterable, *, records_root: str,
           prior_label: Callable[[str], "str | None"] = lambda _ident: None,
           label: Callable[[str, str], "str | None"] = lambda _kind, _ident: None,
           gone: Callable[[object], Iterable[str]] = lambda _kept: (),
           set_rows: Iterable = (), averages: Iterable = ()) -> tuple[Offer, ...]:
    """Every offer, newest first: each kept training on sets of recordings (``set_rows``, read by their attributes as
    ``KeptFit`` holds them), resumable or not, a kept narrowing round's on its own step; each average begun and not
    finished (``averages``, each its newest finished training's record and which continues it, ``(manifest, "training"
    or "round")``); and each kept training of today's design (``kept_rows``), which offers no Resume. A kept training's
    run, the run of the history of the records folder ``records_root`` (``histories``, as ``history.read`` gives them,
    of any records folder and any order) that kept it last, is named with it. ``prior_label`` names a kept training's
    prior by its id, as a sentence names it, None for one no longer in Records; ``label`` names a kept narrowing round's
    observation and parent posterior by their kind and id, the same way; ``gone`` says, in sentences, what of the
    records a kept training's Resume loads is no longer in Records, and a kept training it says any of offers no
    Resume. No history offers anything to continue: a training on sets of recordings keeps no simulation set."""
    records = [record for record in histories if isinstance(record, dict)]
    runs = {}
    for word in (TRAINING, ROUND):
        ran = sorted(((moment, record) for record in records
                      if record.get("word") == word and _same_folder(record.get("records_root"), records_root)
                      and (moment := _moment(record.get("started"))) is not None),
                     key=lambda pair: (pair[0], repeat_count(pair[1].get("id"))))
        for _moment_at, record in ran:
            fit = record.get("fit") if isinstance(record.get("fit"), dict) else {}
            if isinstance(fit.get("kept_id"), str) and isinstance(record.get("id"), str):
                runs[fit["kept_id"]] = record["id"]
    found = [_kept_offer(row, runs, prior_label) for row in kept_rows]
    found += [_set_kept_offer(row, runs, prior_label, gone, label) for row in set_rows]
    found += [offer for offer in (average_offer(manifest, how) for manifest, how in averages) if offer is not None]
    oldest = datetime.min.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return tuple(sorted(found, key=lambda offer: offer.at or oldest, reverse=True))


def for_home(found: Iterable[Offer]) -> "Offer | None":
    """The offer Home's next step names: the newest kept training or kept narrowing round that can be resumed; an
    average to continue is the Training step's list's to take."""
    return next((offer for offer in found if not offer.why_not and offer.kind in ("resume", "round")), None)


def for_the_steps(found: Iterable[Offer]) -> "Offer | None":
    """The offer the Training step's state says: the newest kept training on sets of recordings that can be resumed;
    an average to continue and a kept narrowing round change no step of it."""
    return next((offer for offer in found if not offer.why_not and offer.step == "training" and offer.kind == "resume"),
                None)


def for_the_round(found: Iterable[Offer]) -> "Offer | None":
    """The offer the Narrowing round step's state says: the newest kept narrowing round that can be resumed; None for
    none."""
    return next((offer for offer in found if not offer.why_not and offer.step == "narrowing" and offer.kind == "round"),
                None)
