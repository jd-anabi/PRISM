"""What used a model: the priors, the posteriors and the kept trainings whose record names it.

A record names its model by its name alone, so a model that goes leaves its records behind, each needing a model of that
name to be used again: a page that offers to delete a model says so of one that was used. A record an earlier PRISM made
is no use of a model, since nothing can use it.

It reads manifests alone, each kind's once for the whole answer, however many records there are: a page asks it as it
comes into sight.
"""
from dataclasses import dataclass

from .store import ArtifactStore, resolve_store

#: The kinds of record that use a model. An observation, a check and an inference are made from one of these.
KINDS = ("posterior", "fit", "prior")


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


def records_by_model(*, store=None) -> dict[str, tuple[Use, ...]]:
    """The uses of every model that has one, by its name in capitals, each model's the newest first."""
    held: dict = {}
    for _created, model, use in sorted(_ReadOnce(resolve_store(store)).uses(), key=lambda one: one[0], reverse=True):
        held.setdefault(model.upper(), []).append(use)
    return {model: tuple(uses) for model, uses in held.items()}


def records_of_model(model, *, store=None) -> tuple[Use, ...]:
    """The uses of ``model``, its name read without regard to case, the newest first; () for one nothing used."""
    return records_by_model(store=store).get(str(model).upper(), ())
