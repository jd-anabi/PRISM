"""An averaged set posterior: several set trainings of one design (core/SBI/set_records.py) read as one posterior, each
draw from one member chosen at random with equal chance, its density the members' densities averaged.

WHY. A single trained network of this kind tends to come out over-sure in its tails, its intervals a little too narrow;
averaging several trainings of the same design, each from its own seed, is the usual remedy. Each draw comes from one
member chosen with equal chance, and not from a member picked by its fit, so that when every member is a correct
posterior the average is one too, and its ranks are spread evenly.

THE RECORD (``average_sets``). A record of the store's kind ``posterior``, its body's ``mode`` ``"sets"``, as a set
posterior of one training is. Its ``conditioning`` is the members', which are all equal; its ``transform`` is the first
member's, whose mean and spread are the coordinates the average draws in; it is amortized, with no truncation. Its
``training`` holds, under ``averaged``, the members in the order given, each its id, its name, the sha256 of its file
of states (``set_records.PAYLOAD``) and the mean and spread it z-scores by; and the sizes the checks read their
batches by (``SIZES``), each the least of the members' divided by their count, floored, since every recording a check
reads is read by every member's encoder. Its parents are the prior and the members, ``member_1`` to ``member_K`` in
their order, so that the store refuses to delete a member while an average names it; its fingerprints are the first
member's. It holds no file of its own: the members' networks are read from their own records.

THE REFUSALS, each under the posterior, before anything is written. Fewer than ``MIN_MEMBERS`` members or more than
``MAX_MEMBERS``, before any record is read. Then each member's record, before any of its files is read: one that is not
there, one named twice (by its name and its id, say), a narrowed one (its rows drawn inside a region around one
observation, so it is no training of the design), and an average. Then each member is read through the set posterior
loader, which refuses one of another model, box, simulator version, record clock, step divisor or statistic set version
than this configuration's, or one whose files changed. Then the members are held to one another: one prior, the same
conditioning (the experiment, the statistic sets, the learned part, the encoder's and the flow's shapes, the simulator
and its clock, the grid of lengths and the width), and the same box (the parameters, their ends and the log box); the
first that differs is named.

THE READING (``read_averaged``, which the set posterior loader hands an averaged record to). Each member is read by its
id through the set posterior loader, with every check that loader makes; a member that is no longer in the store, whose
file of states is not the one averaged, or whose record no longer agrees, is refused under the posterior, naming it.
The averaged posterior holds its members (``LoadedSetPosterior.members``), and reads as one: its encoder
(``AveragedEncoder``) reads every recording through each member's own encoder and joins their representations, in the
members' order; its flow (``AveragedFlow``) takes that joined representation, each member its own slice of it. Its
family, statistic sets, experiment, scaling and z-scoring are the first member's; its element spread is the first
member's when every member holds one, else none. A recording read with it lies outside what it was trained on when any
member's reading says so (``set_inference.in_distribution``).

THE DRAWS AND THE DENSITY (``AveragedFlow``). Each member draws as many as are asked for given its slice; a member's
draws other than the first's are put in the first member's coordinates, ``(z_k * std_k + mean_k - mean_1) / std_1``,
in float64, and back to the draws' type; the first member's are its own, bit for bit. Then one index a draw and an
observation, from ``torch.randint`` on the default generator of the condition's device, after the members' draws,
picks each draw's member: the generator a check seeds decides the choice, and the same seed gives the same draws. The
density at a point of the first member's coordinates is the members' densities there averaged, each member's taken at
the point put in its own coordinates, with the change of coordinates' factor:
``log p = logsumexp_k(log p_k(z_k) + sum(log(std_1 / std_k))) - log K``, ``z_k = (z * std_1 + mean_1 - mean_k) /
std_k``, combined in float64.

WHAT AN AVERAGE IS NOT READ BY. A narrowing round from an average, and the use of each part of an average's input, are
refused (core/SBI/set_rounds.py, core/SBI/set_checks.py): a round trains one network from one parent's draws, and the
input use measures what one network reads; each member's own input use stands.

Every knob is an argument; the store's record is the only file written. The command line's ``sets average``
(core/tool/sets.py) reaches this module; the window does not yet.
"""
from __future__ import annotations

import copy
import logging
import math
from collections.abc import Sequence

import torch
from torch import nn

from core.artifacts.store import StoreError, check_if_name_taken, resolve_store
from core.refusals import Refusal
from core.runs import public_entry
from core.SBI import set_records
from core.SBI.set_records import LoadedSetPosterior

log = logging.getLogger(__name__)

#: The fewest and the most members an average holds: every recording it reads is read by every member's encoder.
MIN_MEMBERS = 2
MAX_MEMBERS = 8
#: The sizes of a member's ``training`` the checks read their batches and their simulation calls by.
SIZES = ("batch_frames", "call_frames")
#: The parts of the conditioning the members are held to, in the order a difference is looked for, each said in words.
_CONDITIONING = (("prior", "the prior it was trained from"),
                 ("experiment", "the experiment it was trained on (its frame interval, channels or family)"),
                 ("sets", "the statistic sets it reads"),
                 ("learned", "whether it reads the learned part"),
                 ("encoder", "the encoder's shape"),
                 ("flow", "the flow's shape"),
                 ("simulator_version", "the simulator's version"),
                 ("record_clock", "the record clock"),
                 ("step_divisor", "the step divisor"),
                 ("length_grid", "the grid of lengths it drew from"),
                 ("width", "the representation's width"))


def _label(manifest) -> str:
    return manifest.name or manifest.id


def averaged_members(manifest) -> "list | None":
    """The members' entries an averaged record holds, in their order; None for a record of one training."""
    training = manifest.body.get("training")
    if isinstance(training, dict) and "averaged" in training:
        return training["averaged"]["members"]
    return None


# ── the networks ─────────────────────────────────────────────────────────────────────────────────────────────────────
class AveragedEncoder(nn.Module):
    """The members' set encoders read as one: each reads the batch as it is, and their representations are joined in
    the members' order. ``learned`` and ``element_width`` are the members' (all equal); ``widths`` each member's
    representation's width and ``width`` their sum. No part of the input is replaced (``forward``)."""

    def __init__(self, members: Sequence[nn.Module]):
        super().__init__()
        members = list(members)
        if not members:
            raise ValueError("An averaged encoder reads one member or more; got none.")
        learned = {bool(member.learned) for member in members}
        element = {int(member.element_width) for member in members}
        if len(learned) != 1 or len(element) != 1:
            raise ValueError(f"An averaged encoder's members read alike: got the learned part read {sorted(learned)} "
                             f"and element widths {sorted(element)}.")
        self.encoders = nn.ModuleList(members)
        self.learned = members[0].learned
        self.element_width = members[0].element_width
        self.widths = tuple(int(member.width) for member in members)
        self.width = sum(self.widths)

    def forward(self, batch, tags: torch.Tensor, *, replaced=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Each member's representation of ``batch`` (a ``SetBatch``, its tags ``tags``), joined in the members' order,
        ``(rows, width)``, and the first member's finite mask, ``(rows,)``. ``replaced`` is a ValueError: an average's
        input is read as it is, and the use of each part of it is measured on each member."""
        if replaced is not None:
            raise ValueError("An averaged posterior's encoder reads its input as it is: no part of it is replaced. The "
                             "use of each part of the input is measured on each member.")
        read = [encoder(batch, tags) for encoder in self.encoders]
        return torch.cat([representation for representation, _finite in read], dim=1), read[0][1]


class AveragedFlow(nn.Module):
    """The members' flows read as one, in the first member's coordinates (the module's account): ``estimators``, the
    flows; ``widths``, each one's slice of the joined representation, in order; ``theta_means`` and ``theta_stds``, the
    mean and spread each member z-scores by."""

    def __init__(self, estimators: Sequence[nn.Module], widths: Sequence[int], theta_means, theta_stds):
        super().__init__()
        estimators = list(estimators)
        if not estimators or not len(estimators) == len(widths) == len(theta_means) == len(theta_stds):
            raise ValueError(f"An averaged flow takes one width, one mean and one spread a member; got "
                             f"{len(estimators)} flows, {len(widths)} widths, {len(theta_means)} means and "
                             f"{len(theta_stds)} spreads.")
        self.estimators = nn.ModuleList(estimators)
        self.widths = tuple(int(width) for width in widths)
        self.theta_means = tuple(torch.as_tensor(mean).detach().to("cpu", torch.float64) for mean in theta_means)
        self.theta_stds = tuple(torch.as_tensor(std).detach().to("cpu", torch.float64) for std in theta_stds)

    def _slices(self, condition: torch.Tensor) -> list[torch.Tensor]:
        """Each member's slice of ``condition``, along its last dimension, in order."""
        out, start = [], 0
        for width in self.widths:
            out.append(condition[..., start:start + width])
            start += width
        return out

    def _first(self, k: int, device) -> tuple:
        """The first member's mean and spread and the ``k``-th member's, float64 on ``device``."""
        return tuple(value.to(device) for value in (self.theta_means[0], self.theta_stds[0], self.theta_means[k],
                                                     self.theta_stds[k]))

    @torch.no_grad()
    def sample(self, sample_shape, condition: torch.Tensor) -> torch.Tensor:
        """``sample_shape`` draws given each row of ``condition``, ``(*sample_shape, rows, parameters)`` in the first
        member's coordinates, each draw one member's, chosen with equal chance (the module's account)."""
        shape = tuple(torch.Size(sample_shape))
        rows = int(condition.shape[0])
        drawn = []
        for k, (estimator, given) in enumerate(zip(self.estimators, self._slices(condition))):
            one = estimator.sample(shape, given)
            if k:
                mean_1, std_1, mean_k, std_k = self._first(k, one.device)
                one = ((one.to(torch.float64) * std_k + mean_k - mean_1) / std_1).to(one.dtype)
            drawn.append(one)
        choice = torch.randint(len(drawn), (*shape, rows), device=condition.device)
        stacked = torch.stack(drawn)
        index = choice.to(stacked.device)[None, ..., None].expand(1, *shape, rows, int(stacked.shape[-1]))
        return torch.gather(stacked, 0, index)[0]

    def log_prob(self, input: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """The log density of ``input`` (points of the first member's coordinates, as each member's flow takes them)
        given ``condition``, in each member's flow's shape: the members' densities averaged (the module's account)."""
        terms = []
        for k, (estimator, given) in enumerate(zip(self.estimators, self._slices(condition))):
            if k == 0:
                terms.append(estimator.log_prob(input, given))
                continue
            mean_1, std_1, mean_k, std_k = self._first(k, input.device)
            z = ((input.to(torch.float64) * std_1 + mean_1 - mean_k) / std_k).to(input.dtype)
            terms.append(estimator.log_prob(z, given).to(torch.float64) + torch.log(std_1 / std_k).sum())
        held = terms[0].dtype
        joined = torch.stack([term.to(torch.float64) for term in terms])
        return (torch.logsumexp(joined, dim=0) - math.log(len(terms))).to(held)

    def loss(self, input: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """The negative log density of each row of ``input`` given its row of ``condition``, ``(rows,)``."""
        return -self.log_prob(input.unsqueeze(0), condition)[0]


# ── the record ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _member_record(store, ref: str, before: list):
    """The record of the member ``ref``, refused before any of its files is read, as the module says."""
    try:
        m = store.get("posterior", ref)
    except StoreError as error:
        raise StoreError(str(error), field="posterior") from None
    label = _label(m)
    for other in before:
        if other.id == m.id:
            raise Refusal(f"The posterior '{label}' is named twice among the posteriors to average (as {ref!r} and "
                          f"before): an average holds each training once.", field="posterior")
    body = m.body
    if body.get("mode") != "sets":
        raise Refusal(f"The posterior '{label}' was trained in {str(body.get('mode')).upper()} mode, not on sets of "
                      f"recordings: an average is made of set posteriors.", field="posterior")
    if body.get("truncation") is not None:
        raise Refusal(f"The posterior '{label}' is narrowed: a round trained it inside a region drawn around one "
                      f"observation, so it is no training of the design, and an average is made of trainings of one "
                      f"design alone.", field="posterior")
    if averaged_members(m) is not None:
        raise Refusal(f"The posterior '{label}' is itself an average: average its members with the others instead.",
                      field="posterior")
    return m


def _refuse_disagreeing(manifests: list) -> None:
    """Refuse, under the posterior, members that are not trainings of one design, naming the first that differs from
    the first member and what differs."""
    first = manifests[0]
    held, transform = first.body["conditioning"], first.body["transform"]

    def box(t: dict) -> dict:
        return {key: value for key, value in t.items() if key not in ("theta_mean", "theta_std")}

    for m in manifests[1:]:
        said = (f"The posteriors averaged are trainings of one design, and '{_label(m)}' differs from "
                f"'{_label(first)}' in")
        if m.parents.get("prior") != first.parents.get("prior"):
            raise Refusal(f"{said} the prior it was trained from: {m.parents.get('prior')}, and "
                          f"{first.parents.get('prior')}.", field="posterior")
        conditioning = m.body["conditioning"]
        for key, what in _CONDITIONING:
            if conditioning.get(key) != held.get(key):
                raise Refusal(f"{said} {what}.", field="posterior")
        others = sorted(set(conditioning) ^ set(held))
        if others or conditioning != held:
            raise Refusal(f"{said} what its record says it was trained on ({', '.join(others) or 'its conditioning'}).",
                          field="posterior")
        if box(m.body["transform"]) != box(transform):
            raise Refusal(f"{said} its box (the inferred parameters, their ends or the log box).", field="posterior")


def _sizes(manifests: list) -> dict:
    """Each of ``SIZES`` that every member's training holds as a whole number: the least of the members' divided by
    their count, floored."""
    out = {}
    for key in SIZES:
        held = [m.body["training"].get(key) for m in manifests]
        if all(isinstance(value, int) and not isinstance(value, bool) for value in held):
            out[key] = min(held) // len(manifests)
    return out


@public_entry
def average_sets(cfg, posteriors: Sequence[str], *, name: str = "", note: str = "", if_name_taken: str = "refuse",
                 store=None) -> LoadedSetPosterior:
    """The set posteriors ``posteriors`` (each a name or an id, in order; the first's coordinates the average's) of the
    configuration ``cfg``, averaged and written to ``store`` (the process's store when None) as a posterior of its
    own under ``name``, with ``note`` (``if_name_taken`` says what is done with a name another posterior takes
    meanwhile), and read back (the module's account). Every refusal is under the posterior, before anything is
    written, as the module says."""
    store = resolve_store(store)
    refs = [posteriors] if isinstance(posteriors, str) else list(posteriors)
    if len(refs) < MIN_MEMBERS:
        raise Refusal(f"An average reads two set posteriors or more, each a training of the same design; got "
                      f"{len(refs)}.", field="posterior")
    if len(refs) > MAX_MEMBERS:
        raise Refusal(f"An average reads at most {MAX_MEMBERS} set posteriors, since every recording it reads is read "
                      f"by every member's encoder; got {len(refs)}.", field="posterior")
    store.assert_name_free("posterior", name)
    check_if_name_taken(if_name_taken)
    manifests = []
    for ref in refs:
        manifests.append(_member_record(store, str(ref), manifests))
    log.info(f"[sets] an average of {len(manifests)} set posteriors, "
             f"{', '.join(repr(_label(m)) for m in manifests)}, drawn from in turn, in the coordinates of the first.")
    members = [set_records.load_set_posterior(store, cfg, m.id) for m in manifests]
    _refuse_disagreeing(manifests)
    first = manifests[0]
    sizes = _sizes(manifests)
    entries = [{"id": m.id, "name": m.name, set_records.PAYLOAD: m.payloads.get(set_records.PAYLOAD),
                "theta_mean": [float(v) for v in member.theta_mean.tolist()],
                "theta_std": [float(v) for v in member.theta_std.tolist()]}
               for m, member in zip(manifests, members)]
    body = {"mode": "sets", "conditioning": copy.deepcopy(first.body["conditioning"]),
            "transform": copy.deepcopy(first.body["transform"]), "amortized": True, "truncation": None,
            "training": {"averaged": {"members": entries}, **sizes}}
    with store.create("posterior", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        w.parents = {"prior": first.parents.get("prior"),
                     **{f"member_{number}": m.id for number, m in enumerate(manifests, start=1)}}
        w.fingerprints = dict(first.fingerprints)
        w.body = body
    if sizes:
        log.info(f"[sets] every recording a check reads is read by all {len(manifests)} members' encoders: its sizes "
                 f"are the members' least over {len(manifests)}, "
                 + ", ".join(f"{key} {value:,}" for key, value in sizes.items()) + ".")
    return set_records.load_set_posterior(store, cfg, w.id)


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def read_averaged(store, cfg, manifest, refuse) -> LoadedSetPosterior:
    """The averaged posterior of the record ``manifest`` read back for ``cfg`` from ``store`` (the module's account),
    past its mode and its model, which the set posterior loader checked; ``refuse`` refuses under the posterior,
    naming the average."""
    try:
        entries = list(averaged_members(manifest))
        ids = [str(entry["id"]) for entry in entries]
        digests = [entry[set_records.PAYLOAD] for entry in entries]
        names = [entry.get("name") or entry["id"] for entry in entries]
    except (AttributeError, KeyError, TypeError) as error:
        refuse(f"averages posteriors whose list cannot be read from its record ({error!r}): it was changed since it "
               f"was written.")
    if not MIN_MEMBERS <= len(ids) <= MAX_MEMBERS:
        refuse(f"averages {len(ids)} posteriors, and an average holds {MIN_MEMBERS} to {MAX_MEMBERS}: it was changed "
               f"since it was written.")
    members = []
    for number, (member_id, digest, said) in enumerate(zip(ids, digests, names), start=1):
        named = f"the posterior '{said}' ({member_id})"
        parent = manifest.parents.get(f"member_{number}")
        if parent != member_id:
            refuse(f"lists {named} as its member {number}, and its parents name {parent} there: it was changed since "
                   f"it was written.")
        try:
            held = store.get("posterior", member_id)
        except StoreError:
            held = None
        if held is None:
            refuse(f"averages {named}, which is no longer in the store: it was deleted since the average was written. "
                   f"Average the trainings again.")
        if held.payloads.get(set_records.PAYLOAD) != digest:
            refuse(f"averages {named}, whose file of states is not the one averaged: it was changed or replaced since "
                   f"the average was written. Average the trainings again.")
        if held.body.get("conditioning") != manifest.body.get("conditioning"):
            refuse(f"averages {named}, whose record no longer says what the average's does it was trained on: it was "
                   f"changed since the average was written.")
        try:
            member = set_records.load_set_posterior(store, cfg, member_id)
        except Refusal as error:
            failed = str(error)
        else:
            members.append(member)
            continue
        refuse(f"averages {named}, which cannot be read: {failed}")
    first = members[0]
    encoder = AveragedEncoder([member.encoder for member in members]).eval()
    estimator = AveragedFlow([member.estimator for member in members], [member.encoder.width for member in members],
                             [member.theta_mean for member in members], [member.theta_std for member in members]).eval()
    spread = first.spread if all(member.spread is not None for member in members) else None
    return LoadedSetPosterior("posterior", manifest.id, manifest.name, manifest, store.path("posterior", manifest.id),
                              encoder=encoder, estimator=estimator, scaling=first.scaling, theta_mean=first.theta_mean,
                              theta_std=first.theta_std, family=first.family, sets=first.sets, spread=spread,
                              experiment=first.experiment, members=tuple(members))
