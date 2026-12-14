"""What a record is called on screen: one word for each kind of record, and one label for each record, the
same in every list, table and sentence that names it.

A named record is called by its name. An unnamed one is called by its kind and the moment it was made, in local
time, as the window writes a date ("Unnamed calibration, 3 Oct 2026, 14:02"). Imports no torch and nothing of
the engine: the date's words are the look's.
"""
from datetime import datetime

from .design import date_text

# one word for one record of each kind the store keeps
KIND_WORDS: dict[str, str] = {
    "prior": "prior",
    "posterior": "posterior",
    "observation": "observation",
    "calibration": "calibration",
    "inference": "inference result",
    "diagnostic": "check",
    "fit": "unfinished training",
}


def kind_word(kind: str) -> str:
    """The word for one record of ``kind``; "record" for a kind the store does not keep."""
    return KIND_WORDS.get(kind, "record") if isinstance(kind, str) else "record"


def record_label(kind: str, name: str, created: datetime | None) -> str:
    """A record's label: its name when it has one; a record with none is "Unnamed <kind word>" and the moment it
    was made, written as handed in (a moment of None leaves the date out)."""
    if name:
        return name
    words = f"Unnamed {kind_word(kind)}"
    return f"{words}, {date_text(created)}" if created is not None else words


def phrase_of(word: str, record) -> str:
    """How a sentence names one record held: "the prior retrain_prior" by its label, or, for one with no name, "the
    unnamed prior, 1 Oct 2026, 22:29". Never raises: a stand-in that says neither is "the unnamed record"."""
    label = label_of(record)
    name = getattr(record, "name", None)
    if isinstance(name, str) and name:
        return f"the {word} {label}"
    return "the " + label[:1].lower() + label[1:]


def label_of(loaded) -> str:
    """The label of a record the session holds (a loaded prior, posterior, observation or the like): its kind,
    its name and the moment its manifest says it was made, turned into local time. Never raises: a field that
    is missing or not what a record holds is read as absent."""
    kind = getattr(loaded, "kind", None)
    name = getattr(loaded, "name", None)
    created = None
    try:
        created = datetime.fromisoformat(getattr(getattr(loaded, "manifest", None), "created", None)).astimezone()
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return record_label(kind if isinstance(kind, str) else "", name if isinstance(name, str) else "", created)
