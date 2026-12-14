"""Records made by an earlier PRISM: the one sentence every refusal of such a record gives, and the predicate that tells
one by its marks.

THE SENTENCE (``EARLIER_PRISM``, ``refused_as_earlier``). A record this PRISM cannot read is refused in one sentence,
the record named by its kind and its name or id, under the field that names it, never with a traceback: "The prior
'p' was made by an earlier PRISM, which this one cannot read."

THE MARKS (``is_earlier``). A record is told by what it holds, never by the model it was made for. Each kind this PRISM
writes carries a mark of the design on sets of recordings:

* a prior, the screen its model's own kernel ran, its body's ``stability``'s ``"screen": "kernel"``
  (``KERNEL_SCREEN``, which ``core.SBI.set_prior`` writes); a prior without it was screened by the design before sets
  of recordings, on its simulator, the built-in models' screens and the stability screen a model of one's own borrowed
  from a built-in model among them;
* a posterior and an observation, the mode ``"sets"`` (``SETS_MODE``) in their body, which ``core.SBI.set_records``,
  ``core.SBI.set_average`` and ``core.SBI.set_inference`` write; the design before held a kind of observation there
  (``"spontaneous"``, ``"forced"`` or ``"chi"``). Any mode but ``"sets"`` is an earlier PRISM's, not those three
  alone: the rule fails closed, for an observation as for a posterior, so a record whose mode was edited by hand is
  told it was made by an earlier PRISM;
* a calibration and a diagnostic, the same mode in their body's ``results``, which every check on sets of recordings
  writes (``core.SBI.set_calibration``, ``set_predictive``, ``set_checks``, ``set_pass_rule``, ``set_training``'s
  timing);
* an inference and a kept training keep no mark of their own: they are told by their parents alone.

A record whose kind carries a mark and that lacks it is of an earlier PRISM; so is a record one of whose ``parents`` is.
The store (``ArtifactStore.made_earlier``) hands each record its parents, read from the store, and their parents in
turn.

It imports nothing but the refusal, so that any front end and any stage may ask it.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from core.refusals import Refusal

#: How every refusal of a record this PRISM cannot read ends.
EARLIER_PRISM = "made by an earlier PRISM, which this one cannot read"

#: The mark of a prior screened on its model's own kernel: its body's ``stability``'s ``screen``.
KERNEL_SCREEN = "kernel"

#: The mark of a posterior, an observation, a calibration and a diagnostic of the design on sets of recordings: the
#: mode its body (a posterior's, an observation's) or its body's results (a calibration's, a diagnostic's) holds.
SETS_MODE = "sets"


def _as_mapping(manifest) -> Mapping:
    """A record's manifest as a mapping: a mapping as it is, a manifest object by its fields; a TypeError for anything
    else, so that a record handed in by mistake is never read as one of this PRISM."""
    if isinstance(manifest, Mapping):
        return manifest
    to_dict = getattr(manifest, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"a record's manifest is a mapping or has to_dict(); got {type(manifest).__name__}")


def carries_its_mark(manifest) -> "bool | None":
    """Whether the record ``manifest`` (a manifest or its mapping) carries the mark of this PRISM its kind carries (the
    module's account): True or False for a prior, a posterior, an observation, a calibration and a diagnostic; None for
    a kind that carries none, which its parents alone tell."""
    held = _as_mapping(manifest)
    kind = held.get("kind")
    body = held.get("body")
    body = body if isinstance(body, Mapping) else {}
    if kind == "prior":
        stability = body.get("stability")
        return isinstance(stability, Mapping) and stability.get("screen") == KERNEL_SCREEN
    if kind in ("posterior", "observation"):
        return body.get("mode") == SETS_MODE
    if kind in ("calibration", "diagnostic"):
        results = body.get("results")
        return isinstance(results, Mapping) and results.get("mode") == SETS_MODE
    return None


def is_earlier(manifest, parents: Iterable = ()) -> bool:
    """Whether the record ``manifest`` (a manifest or its mapping) was made by an earlier PRISM, told by its marks: one
    whose kind carries a mark and that lacks it is (``carries_its_mark``); so is a record of any kind one of whose
    ``parents``, manifests or mappings, is, each told by its own marks."""
    if carries_its_mark(manifest) is False:
        return True
    return any(is_earlier(parent) for parent in parents)


def refused_as_earlier(kind: str, label: str, *, field: "str | None" = None) -> Refusal:
    """The refusal of the record ``label`` (its name or id) of the kind ``kind``, made by an earlier PRISM, under
    ``field``: raise it, or say its words."""
    return Refusal(f"The {kind} '{label}' was {EARLIER_PRISM}.", field=field)
