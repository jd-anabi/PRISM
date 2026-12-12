"""Records made by an earlier PRISM: the one sentence every refusal of such a record gives, and the predicate that tells
one by its marks.

THE SENTENCE (``EARLIER_PRISM``, ``refused_as_earlier``). A record this PRISM cannot read is refused in one sentence,
the record named by its kind and its name or id, under the field that names it, never with a traceback: "The prior
'p' was made by an earlier PRISM, which this one cannot read."

THE MARKS (``todays_design``). A record is told by what it holds, never by the model it was made for. A prior is of
this PRISM when its body's ``stability`` marks the screen its model's own kernel ran (``"screen": "kernel"``, which
``core.SBI.set_prior`` writes); a prior without that mark was screened by today's design's simulator, the built-in
models' screens and the stability screen a model of one's own borrowed from a built-in model among them, and is of an
earlier PRISM. A record of any kind is of an earlier PRISM when one of the parents it is handed is. The other kinds'
own marks are not read here yet.

It imports nothing but the refusal, so that any front end and any stage may ask it.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from core.refusals import Refusal

#: How every refusal of a record this PRISM cannot read ends.
EARLIER_PRISM = "made by an earlier PRISM, which this one cannot read"

#: The mark of a prior screened on its model's own kernel: its body's ``stability``'s ``screen``.
KERNEL_SCREEN = "kernel"


def _as_mapping(manifest) -> Mapping:
    """A record's manifest as a mapping: a mapping as it is, a manifest object by its fields."""
    if isinstance(manifest, Mapping):
        return manifest
    to_dict = getattr(manifest, "to_dict", None)
    return to_dict() if callable(to_dict) else {}


def todays_design(manifest, parents: Iterable = ()) -> bool:
    """Whether the record ``manifest`` (a manifest or its mapping) was made by an earlier PRISM, told by its marks: a
    prior whose body's ``stability`` does not mark its model's own kernel (``KERNEL_SCREEN``) is; so is a record of any
    kind one of whose ``parents``, manifests or mappings, is."""
    held = _as_mapping(manifest)
    if held.get("kind") == "prior":
        stability = (held.get("body") or {}).get("stability")
        if not isinstance(stability, Mapping) or stability.get("screen") != KERNEL_SCREEN:
            return True
    return any(todays_design(parent) for parent in parents)


def refused_as_earlier(kind: str, label: str, *, field: "str | None" = None) -> Refusal:
    """The refusal of the record ``label`` (its name or id) of the kind ``kind``, made by an earlier PRISM, under
    ``field``: raise it, or say its words."""
    return Refusal(f"The {kind} '{label}' was {EARLIER_PRISM}.", field=field)
