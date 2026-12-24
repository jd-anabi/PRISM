"""What used a model: the priors, the posteriors and the kept trainings whose record names it. And what used an experiment:
the posteriors and the kept trainings that hold it.

A record names its model by its name, so a model that goes leaves its records behind, each needing a model of that
name to be used again: a page that offers to delete a model says so of one that was used. A record an earlier PRISM made
is no use of a model, since nothing can use it.

A record keeps a copy of its model's file too, and one made with other equations than the model has now, or in other units
than its own units file gave then, is told apart (``Use.otherwise``): it cannot be used with the model as it is, and holds the one it was made with, so that it
is no reason against changing the model (``records_of_model``). One that keeps no copy, or whose copy cannot be compared,
counts by the model's name.

An experiment is told by what it holds and never by its file's name (``records_of_experiment``): a posterior keeps the text of
the one it was trained for, and a file renamed since is still that one, while one edited since is not. An average keeps no
text, and its trainings, which its record names, each keep theirs. A kept training's record holds what a training reads of
its experiment, its ranges above all, and no text: it is told by those, and so is an average none of whose trainings can be
read, each such use saying so (``Use.by_ranges``), since another experiment of the same ranges is told no differently.

It reads manifests, each kind's once for the whole answer, however many records there are, and a posterior's copy of its
experiment: a page asks it as it comes into sight.
"""
import hashlib
import json
from dataclasses import dataclass, replace

from core import config, experiments, registry
from core.Helpers import file_manager, model_store

from . import copies
from . import provenance as prov
from .store import ArtifactStore, resolve_store

#: The kinds of record that use a model. An observation, a check and an inference are made from one of these.
KINDS = ("posterior", "fit", "prior")
#: Those that are trained, each on the sets of recordings of an experiment.
TRAINED = ("posterior", "fit")
#: The file a posterior keeps its experiment in, as the set path writes it (core/SBI/set_records.py).
EXPERIMENT_FILE = "experiment.json"
#: What of an experiment a training reads: a kept training's record holds it, and so does a posterior's.
_TRAINED_ON = ("frame_interval", "channels", "family")


@dataclass(frozen=True)
class Use:
    """A record that used a model: its ``kind`` as the store names it, its ``id``, and its ``label``, its name (a kept
    training's, that of the posterior it is to make) or, with none, the words the store has for a record without one.
    ``average`` tells the average of several trainings, a posterior too, from the trainings, whose own records stand
    beside it. ``by_ranges`` tells one that is known to hold an experiment's ranges and no more: it may have been made for
    another experiment of the same ranges. ``otherwise`` tells one made with another model of the same name: with other
    "equations", or in other "units"; "" for one made with what the model is now."""
    kind: str
    id: str
    label: str
    average: bool = False
    by_ranges: bool = False
    otherwise: str = ""


class _ReadOnce(ArtifactStore):
    """A store at the root of another, which reads the manifests of a kind once and answers from them ever after: whether
    a record was made earlier is asked of its parents, and theirs, so asking it of every record would read every
    manifest again for each."""

    def __init__(self, store) -> None:
        super().__init__(store.root)
        self._read: dict = {}
        self._models: dict = {}

    def _entries(self, kind: str) -> list:
        if kind not in self._read:
            self._read[kind] = super()._entries(kind)
        return self._read[kind]

    def uses(self) -> list:
        """Every record that uses a model, as (when it was made, the model's name, the ``Use``), in no order."""
        found = []
        for kind in KINDS:
            held = {m.id: (folder, m) for folder, m, _why in self._entries(kind) if m is not None}
            found += [(row.created, row.model,
                       Use(kind, row.id, row.name or row.fit_for or row.label, average=row.members is not None,
                           otherwise=self._otherwise(*held[row.id])))
                      for row in self.list(kind)
                      if row.complete and row.model and not self.made_earlier(held[row.id][1])]
        return found

    def _model_now(self, name: str) -> "tuple[bytes, tuple] | None":
        """The model ``name`` as it is now: its file and the words of its units file, () where those cannot be read; None
        for one no file declares."""
        if name not in self._models:
            spec = registry.get(name)
            if spec is None or spec.source is None:
                self._models[name] = None
            else:
                try:
                    words = file_manager.parse_units_file(str(config.units_file(name)))
                except (OSError, ValueError):       # a refusal is a ValueError too
                    words = ()
                self._models[name] = (spec.source, words)
        return self._models[name]

    def _otherwise(self, folder, m) -> str:
        """``Use.otherwise`` of the record of manifest ``m`` in ``folder``. Its units count where they were read from its
        model's own units file, whose copy it then keeps, and not where another file was chosen for the run, or they were
        typed for it: those are no units of the model's."""
        entry, now = m.inputs.get(prov.MODEL_FILE), self._model_now(str(m.config.get("model")).upper())
        name = entry.get("copy") if isinstance(entry, dict) else None
        if now is None or not name:
            return ""
        source, words = now
        units = m.inputs.get("units")
        theirs = isinstance(units, dict) and units.get("copy") and copies.models_own_units(units, m.config.get("model"))
        held = tuple(m.config.get("units") or ()) if theirs else ()
        try:
            data = (folder / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                return ""
            return model_store.told_apart((source, words), (data, held))
        except (OSError, ValueError):
            return ""

    def _record(self, kind: str, ref: str) -> tuple:
        """The folder and the manifest of the record ``ref``; (None, None) where none can be read."""
        return next(((folder, m) for folder, m, _why in self._entries(kind) if m is not None and m.id == ref), (None, None))

    def _copy(self, ref: str) -> "str | None":
        """The text of the experiment the posterior ``ref`` was trained for, from the copy it keeps; None where there is no
        copy that can be read."""
        folder, _manifest = self._record("posterior", ref)
        try:
            return None if folder is None else (folder / EXPERIMENT_FILE).read_text(encoding="utf-8")
        except (OSError, ValueError):
            return None

    def holding(self, use: Use, text: str) -> "Use | None":
        """The record ``use``, of a trained kind, where it holds the experiment whose file's text is ``text``, else None: a
        posterior by the copy it keeps, an average by those of its trainings; and by what the training reads of it, the use
        then saying that it is known ``by_ranges``, a kept training and an average none of whose trainings can be read."""
        _folder, manifest = self._record(use.kind, use.id)
        if use.kind == "posterior":
            members = manifest.body["training"]["averaged"]["members"] if use.average else [{"id": use.id}]
            texts = [self._copy(one.get("id")) for one in members if isinstance(one, dict)]
            if text in texts:
                return use
            if not use.average or any(one is not None for one in texts):
                return None
        block, key = ("identity", "family") if use.kind == "fit" else ("conditioning", "experiment")
        held, document = (manifest.body.get(block) or {}).get(key) or {}, json.loads(text)
        return replace(use, by_ranges=True) if all(held.get(part) == document[part] for part in _TRAINED_ON) else None


def records_by_model(*, store=None) -> dict[str, tuple[Use, ...]]:
    """The uses of every model that has one, by its name in capitals, each model's the newest first, those made with
    another model of its name among them (``Use.otherwise``)."""
    held: dict = {}
    for _created, model, use in sorted(_ReadOnce(resolve_store(store)).uses(), key=lambda one: one[0], reverse=True):
        held.setdefault(model.upper(), []).append(use)
    return {model: tuple(uses) for model, uses in held.items()}


def records_of_model(model, *, store=None) -> tuple[Use, ...]:
    """The uses of ``model`` as it is now, its name read without regard to case, the newest first; () for one nothing used.
    A record made with other equations, or in other units, is none of them."""
    return tuple(use for use in records_by_model(store=store).get(str(model).upper(), ()) if not use.otherwise)


def same_ranges(one, other) -> bool:
    """Whether a training reads the experiments ``one`` and ``other`` as one, so that a record that keeps no text cannot
    tell which of the two it was made for."""
    held, theirs = (json.loads(experiments.experiment_text(experiment)) for experiment in (one, other))
    return all(held[part] == theirs[part] for part in _TRAINED_ON)


def records_of_experiment(model, experiment, *, store=None) -> list[Use]:
    """The posteriors and the kept trainings of ``model`` that hold ``experiment``, the newest first; [] for one nothing
    was trained for. An experiment is the same one when its file's text is, whatever the file is called; a record that keeps
    no text is told by the ranges, and says so (``Use.by_ranges``)."""
    held = _ReadOnce(resolve_store(store))
    text = experiments.experiment_text(experiment)
    made = [(created, held.holding(use, text)) for created, name, use in held.uses()
            if use.kind in TRAINED and name.upper() == str(model).upper()]
    return [use for _created, use in sorted((one for one in made if one[1] is not None), key=lambda one: one[0],
                                            reverse=True)]
