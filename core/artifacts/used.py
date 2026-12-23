"""What used a model: the priors, the posteriors and the kept trainings whose record names it. And what used an experiment:
the posteriors and the kept trainings that hold it.

A record names its model by its name alone, so a model that goes leaves its records behind, each needing a model of that
name to be used again: a page that offers to delete a model says so of one that was used. A record an earlier PRISM made
is no use of a model, since nothing can use it.

An experiment is told by what it holds and never by its file's name (``records_of_experiment``): a posterior keeps the text of
the one it was trained for, and a file renamed since is still that one, while one edited since is not.

It reads manifests, each kind's once for the whole answer, however many records there are, and a posterior's copy of its
experiment: a page asks it as it comes into sight.
"""
import json
from dataclasses import dataclass

from core import experiments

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
    beside it."""
    kind: str
    id: str
    label: str
    average: bool = False


class _ReadOnce(ArtifactStore):
    """A store at the root of another, which reads the manifests of a kind once and answers from them ever after: whether
    a record was made earlier is asked of its parents, and theirs, so asking it of every record would read every
    manifest again for each."""

    def __init__(self, store) -> None:
        super().__init__(store.root)
        self._read: dict = {}

    def _entries(self, kind: str) -> list:
        if kind not in self._read:
            self._read[kind] = super()._entries(kind)
        return self._read[kind]

    def uses(self) -> list:
        """Every record that uses a model, as (when it was made, the model's name, the ``Use``), in no order."""
        found = []
        for kind in KINDS:
            manifests = {m.id: m for _folder, m, _why in self._entries(kind) if m is not None}
            found += [(row.created, row.model, Use(kind, row.id, row.name or row.fit_for or row.label,
                                                   average=row.members is not None))
                      for row in self.list(kind)
                      if row.complete and row.model and not self.made_earlier(manifests[row.id])]
        return found

    def holds(self, use: Use, text: str) -> bool:
        """Whether the record ``use``, of a trained kind, holds the experiment whose file's text is ``text``: by the copy it
        keeps; and for a record without one, a kept training or an average, whose copies stand with its trainings, by what
        the training reads of it."""
        folder, manifest = next((folder, m) for folder, m, _why in self._entries(use.kind)
                                if m is not None and m.id == use.id)
        try:
            return (folder / EXPERIMENT_FILE).read_text(encoding="utf-8") == text
        except (OSError, ValueError):
            pass
        block, key = ("identity", "family") if use.kind == "fit" else ("conditioning", "experiment")
        held = (manifest.body.get(block) or {}).get(key) or {}
        document = json.loads(text)
        return all(held.get(part) == document[part] for part in _TRAINED_ON)


def records_by_model(*, store=None) -> dict[str, tuple[Use, ...]]:
    """The uses of every model that has one, by its name in capitals, each model's the newest first."""
    held: dict = {}
    for _created, model, use in sorted(_ReadOnce(resolve_store(store)).uses(), key=lambda one: one[0], reverse=True):
        held.setdefault(model.upper(), []).append(use)
    return {model: tuple(uses) for model, uses in held.items()}


def records_of_model(model, *, store=None) -> tuple[Use, ...]:
    """The uses of ``model``, its name read without regard to case, the newest first; () for one nothing used."""
    return records_by_model(store=store).get(str(model).upper(), ())


def records_of_experiment(model, experiment, *, store=None) -> list[Use]:
    """The posteriors and the kept trainings of ``model`` that hold ``experiment``, the newest first; [] for one nothing
    was trained for. An experiment is the same one when its file's text is, whatever the file is called."""
    held = _ReadOnce(resolve_store(store))
    text = experiments.experiment_text(experiment)
    made = [(created, use) for created, name, use in held.uses()
            if use.kind in TRAINED and name.upper() == str(model).upper() and held.holds(use, text)]
    return [use for _created, use in sorted(made, key=lambda one: one[0], reverse=True)]
