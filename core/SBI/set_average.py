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

A NARROWED AVERAGE. The trainings of one narrowing round of an average (core/SBI/set_rounds.py), each narrowed in the
round's one region around its one observation, are averaged as any members are, into a narrowed average: not amortized,
its truncation the first member's (the region's record, which every member holds), its parents beside the prior and
the members the parent posterior and the observation, its fingerprints the first member's (the observation's digest
among them), and its training, beside the members and the sizes, the first member's round and the consents its parent
was read under. The trainings are averaged only with the consent to read a narrowed posterior, the caller's (a round's
own for the trainings it trained), never one the average grants itself, and the members' entry names it as
``accepted``, as every reading under a consent records it. It is read back as a narrowed posterior of one training is,
only with that consent, holding its region; its members are read with it, and its checks draw their truths inside the
region at its round's design.

THE REFUSALS, each under the posterior but one, before anything is written or said. Fewer than ``MIN_MEMBERS`` members
or more than ``MAX_MEMBERS``, before any record is read. Then each member's record, before any of its files is read:
one that is not there, one named twice (by its name and its id, say, both named), one an earlier PRISM made (told by
its marks and its parents', ``ArtifactStore.made_earlier``), in that one sentence, and an average; and then, from the
records, a narrowed member beside amortized ones or an amortized one beside narrowed ones, a member narrowed in another
region than the first, or around another observation record than the first, even one of the same recordings
(``refuse_another_observation``, which a round continued or resumed makes before any training, since the average's
record names one observation among its parents, every member's own), and one whose region cannot be read; and narrowed
members without the consent to read a narrowed posterior, under that consent, naming the observation. Then each member
is read through the set posterior loader, which refuses one of another model, box, simulator version, record clock,
step divisor or statistic set version than this configuration's, or one whose files changed. Then the members are held
to one another: one prior, the same conditioning (the experiment, the statistic sets, the learned part, the encoder's
and the flow's shapes, the simulator and its clock, the grid of lengths and the width), and the same box (the
parameters, their ends and the log box); the first that differs is named, each part by its own words.

THE READING (``read_averaged``, which the set posterior loader hands an averaged record to). Each member is read by its
id through the set posterior loader, with every check that loader makes; a member that is no longer in the store, whose
file of states is not the one averaged, whose record no longer says what the average's says it was trained on, or
which is narrowed in another region than the average's (or narrowed where the average is amortized, or amortized where
it is narrowed), is refused under the posterior, naming it.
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

WHAT AN AVERAGE IS READ BY MEMBER. The use of each part of an average's input (core/SBI/set_checks.py) measures what
one network reads, so it is read on each member in turn, on the same rows. A narrowing round of an average draws its
region from the average's draws and trains a narrowed training for each member (core/SBI/set_rounds.py).

THE AVERAGED TRAINING (``train_averaged_sets``). One training is the set trainer's own (``set_training.train_sets``),
handed every argument as given, its seed drawn when none is given (a resumed training's own when it resumes one).
Several, from two to ``MAX_MEMBERS``, are trained in turn, each by the trainer's training with every check the trainer
makes (``set_training.trained_posterior``) and handed its place in the average (``set_training.Averaging``), which its
kept training's record and its posterior's hold; then they are averaged (``average_sets``), in their order, with the
call's note. Their seeds are the seed given and those after it, each a seed, or as many drawn distinct below 2^31 when
none is given; the trainings are named after the average, its name followed by ``_`` and the training's number, and are
unnamed when it is (``fresh_turn``, which a round of an average shares). Every name is checked before the first
training, the average's first: a name taken is refused, or, asked to, left out and said, the training or the average
written unnamed, and a name that is no name is refused either way. Every training's place records every training's
name and the average's as the run named them, and the name asked for. A line before each training says its number,
the count, the average and its seed, and one before the average how many it averages (``train_in_turn``, the loop a
round of several trainings shares).

A STOP AND A RESUME. A stop or a failure carries the ids of the trainings finished, as ``finished``, beside the kept
training the trainer's exception carries as ``kept_fit``. A stop during a training that has saved a pass leaves it kept,
its place in its record: resumed (``resume_fit``) with its count of trainings or with the count left as it is, one,
which takes the count its place holds, the seed given its own or none and the name given the one its average was asked
for or none, the training is resumed from its kept pass in its place, the trainings after it trained and the average
written, the same seeds, names and order as a run that never stopped: the names its place records, each checked again
before the first training as a new run's are, a name left out then left out again (``resumed_turn``, which a round of
an average shares). Refused before anything is trained: a kept training of an average resumed with another count than
its own and one, under the count; with another seed, under the seed; with another name, under the name; and, under
the kept training, a kept training of its own resumed as one of several, a kept training of a
narrowing round of an average (resumed as a round, core/SBI/set_rounds.py), a place its record holds that cannot be
read, a training finished before it that is no longer in the store or no longer reads, and one trained on another
experiment than the one given (its name, and its file by the digest the record holds of it). A stop between two
trainings keeps no training: the average is continued after its last finished training (``continue_after``, a
posterior's name or id, never beside ``resume_fit``), the trainings after it trained from the average's seeds and under
its names, given the settings the trainings were trained with, the count left at one or the average's, the seed none or
the next training's and the name none or the one asked for; with every training finished, a failure while averaging
among them, the average alone is written (``continued_record`` and ``continued_turn``, which a round of an average
continued after its last finished training shares). Refused under the training to continue after: a posterior that is
not there, one of its own, a training of a narrowing round of an average (continued as a round), one whose average is
written, one that no longer reads, read through the set posterior loader before anything is trained (under the
round's own consent for a round's training), one whose earlier training is gone or no longer reads, one a later
training of whose average is finished
(continue after that one), one whose next training is kept (resume that one), and settings other than those its record
says it was trained with: the prior, the experiment (its name, and its file by the digest the record holds of it), the
statistic sets, the learned part, the rows of a pass and of the validation, the most passes and the wall-clock budget,
each read where the trainer's record holds it, the frames being measured for each. The averages begun and not written
are listed by their newest finished training (``unfinished_averages``), a narrowing round's among them, and
``continued_as`` says of each which continues it: ``"training"``, ``train_averaged_sets``, or ``"round"``,
``set_rounds.round_sets`` given the parent posterior and the observation its record names.

Every knob is an argument; the store's records are the only files written. The command line's ``sets average`` and
``sets train`` (core/tool/sets.py) reach this module, and so does the window: its Training step starts an averaged
training, continues an average begun and averages saved trainings, and its lists of kept trainings read the averages
begun and not written.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import numbers
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from core import experiments, rng
from core.artifacts import earlier
from core.artifacts.store import Accept, StoreError, check_if_name_taken, resolve_store
from core.config import named_device
from core.refusals import FEWEST_AVERAGED, MOST_TRAININGS, Refusal
from core.runs import public_entry
from core.SBI import frame_steps, set_fit_state, set_models, set_records, set_training
from core.SBI.set_records import LoadedSetPosterior

log = logging.getLogger(__name__)

#: The fewest and the most members an average holds: every recording it reads is read by every member's encoder. Kept
#: in ``core.refusals``, which the window and a run plan read them from without torch.
MIN_MEMBERS = FEWEST_AVERAGED
MAX_MEMBERS = MOST_TRAININGS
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
    """The record of the member ``ref``, refused before any of its files is read, as the module says; ``before`` holds
    each member named before it, its reference and its record."""
    try:
        m = store.get("posterior", ref)
    except StoreError as error:
        raise StoreError(str(error), field="posterior") from None
    label = _label(m)
    for named, other in before:
        if other.id == m.id:
            raise Refusal(f"The posterior '{label}' is named twice among the posteriors to average, as {named!r} and "
                          f"as {ref!r}: an average holds each training once.", field="posterior")
    if store.made_earlier(m):
        raise earlier.refused_as_earlier("posterior", label, field="posterior")
    if averaged_members(m) is not None:
        raise Refusal(f"The posterior '{label}' is itself an average: average its members with the others instead.",
                      field="posterior")
    return m


def _region_digest(m) -> "str | None":
    """The digest of the region the member of the record ``m`` was narrowed in (``set_rounds.SetRegion.digest``), None
    for an amortized member; one whose region cannot be read from its record refused under the posterior."""
    held = m.body.get("truncation")
    if held is None:
        return None
    from core.SBI import set_rounds  # the round's module imports this one; read here, at its use
    try:
        return set_rounds.SetRegion.from_body(held).digest()
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise Refusal(f"The posterior '{_label(m)}' is narrowed, and the region its round drew its rows inside cannot "
                      f"be read from its record ({error}): it was changed since it was written.",
                      field="posterior") from None


def _refuse_other_regions(manifests: list) -> bool:
    """Whether the members are narrowed: every one amortized, or every one narrowed in one region around one
    observation, the trainings of one narrowing round; refused under the posterior otherwise, from their records alone,
    naming the first that differs from the first member (the module's account)."""
    first = manifests[0]
    held = _region_digest(first)
    alike = ("an average holds trainings of one design, every one amortized, or the trainings of one narrowing round, "
             "every one narrowed in its one region")
    for m in manifests[1:]:
        digest = _region_digest(m)
        if (digest is None) != (held is None):
            what = "narrowed" if held is None else "amortized"
            raise Refusal(f"The posterior '{_label(m)}' is {what}, where '{_label(first)}' is "
                          f"{'amortized' if held is None else 'narrowed'}: {alike}.", field="posterior")
        if digest != held:
            raise Refusal(f"The posterior '{_label(m)}' was narrowed in another region than '{_label(first)}' (the "
                          f"region {digest}, and {held}): {alike}.", field="posterior")
        if held is not None:
            refuse_another_observation(m, first.parents.get("observation"), f"'{_label(first)}'", field="posterior")
    return held is not None


def refuse_another_observation(m, observation: "str | None", than: str, *, field: str) -> None:
    """Refuse, under ``field``, the narrowed training of the record ``m`` when the observation it was narrowed around is
    another record than ``observation`` (an observation's id), which ``than`` names as narrowed or going on around it:
    a narrowed average's record names one observation among its parents, its members' own, so its members are the
    trainings of one round around one record, not around two records of the same recordings, whose digests, which
    their region holds, agree. The one comparison an average makes of its members' observation, and a round of an
    average continued or resumed makes of its finished trainings', before any training."""
    held = m.parents.get("observation")
    if held != observation:
        raise Refusal(f"The posterior '{_label(m)}' was narrowed in its region around the observation {held}, and "
                      f"{than} around {observation}: a narrowed average names one observation among its parents, "
                      f"so its trainings are those of one narrowing round, every one narrowed around one observation "
                      f"record, not around two records of the same recordings.", field=field)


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
                 store=None, accept: "Accept | None" = None) -> LoadedSetPosterior:
    """The set posteriors ``posteriors`` (each a name or an id, in order; the first's coordinates the average's) of the
    configuration ``cfg``, averaged and written to ``store`` (the process's store when None) as a posterior of its
    own under ``name``, with ``note`` (``if_name_taken`` says what is done with a name another posterior takes
    meanwhile), and read back (the module's account); ``accept`` (an ``Accept``), the consents the trainings of a
    narrowing round are read under, and the average read back. Every refusal is under the posterior, before anything
    is written, as the module says, but narrowed members without the consent to read a narrowed posterior, refused
    under that consent."""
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
    named = []
    for ref in refs:
        named.append((str(ref), _member_record(store, str(ref), named)))
    manifests = [m for _ref, m in named]
    narrowed = _refuse_other_regions(manifests)
    if narrowed and (accept is None or not accept.truncated):
        raise Refusal(f"The posteriors to average, '{_label(manifests[0])}' among them, are the trainings of a "
                      f"narrowing round, each narrowed inside a region drawn around the observation of digest "
                      f"{manifests[0].body['truncation'].get('observation_digest')}: they are not amortized, and their "
                      f"samples hold for that observation's recordings alone. They are averaged only with the consent "
                      f"to read a narrowed posterior.", field="accept_truncated")
    members = [set_records.load_set_posterior(store, cfg, m.id, accept=accept if narrowed else None)
               for m in manifests]
    _refuse_disagreeing(manifests)
    log.info(f"[sets] an average of {len(manifests)} set posteriors, "
             f"{', '.join(repr(_label(m)) for m in manifests)}, drawn from in turn, in the coordinates of the first"
             + (", each narrowed in one region." if narrowed else "."))
    first = manifests[0]
    # The record's clock is the trainings' own, as each member's record holds it, whatever experiment ``cfg`` is of.
    cfg = cfg.at_frame_interval(first.body["conditioning"]["experiment"]["frame_interval"])
    sizes = _sizes(manifests)
    entries = [{"id": m.id, "name": m.name, set_records.PAYLOAD: m.payloads.get(set_records.PAYLOAD),
                "theta_mean": [float(v) for v in member.theta_mean.tolist()],
                "theta_std": [float(v) for v in member.theta_std.tolist()]}
               for m, member in zip(manifests, members)]
    training = {"averaged": {"members": entries, **({"accepted": ["truncated"]} if narrowed else {})}, **sizes}
    if narrowed:
        held = first.body["training"]
        training.update(round=copy.deepcopy(held.get("round")), accepted=copy.deepcopy(held.get("accepted")))
    body = {"mode": "sets", "conditioning": copy.deepcopy(first.body["conditioning"]),
            "transform": copy.deepcopy(first.body["transform"]), "amortized": not narrowed,
            "truncation": copy.deepcopy(first.body["truncation"]) if narrowed else None, "training": training}
    with store.create("posterior", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        w.parents = {"prior": first.parents.get("prior"),
                     **{f"member_{number}": m.id for number, m in enumerate(manifests, start=1)},
                     **({key: first.parents.get(key) for key in ("parent_posterior", "observation")}
                        if narrowed else {})}
        w.fingerprints = dict(first.fingerprints)
        w.body = body
    if sizes:
        log.info(f"[sets] every recording a check reads is read by all {len(manifests)} members' encoders: its sizes "
                 f"are the members' least over {len(manifests)}, "
                 + ", ".join(f"{key} {value:,}" for key, value in sizes.items()) + ".")
    return set_records.load_set_posterior(store, cfg, w.id, accept=accept)


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def read_averaged(store, cfg, manifest, refuse, *, accept=None) -> LoadedSetPosterior:
    """The averaged posterior of the record ``manifest`` read back for ``cfg`` from ``store`` (the module's account),
    past its mode and its model, and for a narrowed average past its region and the consent to read it, which the set
    posterior loader checked; ``refuse`` refuses under the posterior, naming the average; ``accept`` (an ``Accept``),
    the consents a narrowed average is read under, its members read under them too."""
    mine = manifest.body.get("truncation")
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
            refuse(f"averages {named}, whose record no longer says what the average's says it was trained on: it was "
                   f"changed since the average was written.")
        theirs = held.body.get("truncation")
        if theirs != mine:
            what = ("narrowed in another region than the average's" if mine is not None and theirs is not None
                    else "narrowed, where the average is amortized" if theirs is not None
                    else "amortized, where the average is narrowed")
            refuse(f"averages {named}, {what}: it was changed since the average was written.")
        try:
            member = set_records.load_set_posterior(store, cfg, member_id, accept=None if mine is None else accept)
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


# ── the averaged training ────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class InTurn:
    """The trainings of an average left to train, as ``train_in_turn`` trains them: ``average``, ``asked`` and
    ``planned``, the average's name, the name asked for and every training's name as every place records them
    (``set_training.Averaging``); ``written_as``, the name the average is written under, checked before the first
    training; ``seeds``, every training's, in their order; ``names``, the name each training left is written under,
    each checked before the first training (those finished already, ""); ``finished``, the ids of the posteriors of the
    trainings finished already; and ``resume_fit``, the kept training the next one resumes, None for a training started
    afresh."""
    average: str
    asked: str
    planned: tuple
    written_as: str
    seeds: tuple
    names: tuple
    finished: tuple = ()
    resume_fit: "str | None" = None


def _whose(name: str) -> str:
    return f"the average '{name}'" if name else "an unnamed average"


def train_in_turn(cfg, train: Callable, turn: InTurn, *, note: str, store, if_name_taken: str,
                  accept: "Accept | None" = None) -> LoadedSetPosterior:
    """Each training of ``turn`` left after those finished, in turn, by ``train`` (called with ``seed``, ``name``,
    ``averaging``, its place, and ``resume_fit``, the turn's for the first trained and None after it), each said in a
    line before it; then the trainings averaged (``average_sets``) under the turn's name, with ``note``, in their order,
    said in a line before, and read under ``accept`` when it is given (a round's own consent to read the narrowed
    trainings it trained). A stop or a failure, while the trainings are averaged too, carries the ids of the trainings
    finished, those before the turn's first among them, as ``finished``, beside the kept training the trainer's
    exception carries."""
    trainings, done = len(turn.seeds), list(turn.finished)
    whose = _whose(turn.written_as)
    try:
        for member in range(len(turn.finished) + 1, trainings + 1):
            seed = turn.seeds[member - 1]
            log.info(f"[sets] training {member} of {trainings} for {whose}, seed {seed}.")
            place = set_training.Averaging(turn.average, trainings, member, turn.seeds, tuple(done), turn.planned,
                                           turn.asked)
            made = train(seed=seed, name=turn.names[member - 1], averaging=place,
                         resume_fit=turn.resume_fit if member == len(turn.finished) + 1 else None)
            done.append(made.id)
        log.info(f"[sets] the {trainings} trainings are averaged into '{turn.written_as}'." if turn.written_as else
                 f"[sets] the {trainings} trainings are averaged, the average unnamed.")
        return average_sets(cfg, done, name=turn.written_as, note=note, store=store, if_name_taken=if_name_taken,
                            **({} if accept is None else {"accept": accept}))
    except BaseException as error:
        error.finished = tuple(done)
        raise


def _free(store, name: str, if_name_taken: str, what: str) -> str:
    """``name`` when no posterior holds it; "" when another does and ``if_name_taken`` is "unnamed", ``what`` (the
    training or the average) said to be written without a name; refused under the name otherwise, and a name that is no
    name whatever is chosen."""
    if name and if_name_taken == "unnamed":
        try:
            holder = store.get("posterior", name)
        except StoreError:
            holder = None
        if holder is not None and holder.name == name:
            store.assert_name_free("posterior", name, allow=holder.id)
            log.warning(f"[sets] a posterior named '{name}' already exists, so {what} is written without a name, "
                        f"under its id.")
            return ""
    store.assert_name_free("posterior", name)
    return name


def _named(store, base: str, trainings: int, members, if_name_taken: str) -> tuple[str, list]:
    """The name the average is written under and each of ``members``' names (``base``, then ``_`` and the training's
    number, or none when ``base`` is blank), the average's checked first, as ``_free`` checks one."""
    written_as = _free(store, base, if_name_taken, "the average")
    names = [_free(store, f"{base}_{member}", if_name_taken, f"the training {member} of {trainings}") if base else ""
             for member in members]
    return written_as, names


def _left(store, place, members, if_name_taken: str) -> tuple[str, list]:
    """The name the average of ``place`` (a ``set_training.Averaging``) is written under and each of ``members``'
    names, those its place records, each checked again as ``_free`` checks one, the average's first: a name the run
    left out is left out again."""
    written_as = _free(store, place.average, if_name_taken, "the average") if place.average else ""
    names = [_free(store, place.names[member - 1], if_name_taken, f"the training {member} of {place.trainings}")
             if place.names[member - 1] else "" for member in members]
    return written_as, names


def _asked_otherwise(place, name: str, said: str, doing: str) -> None:
    """Refuse, under the name, a ``name`` given other than the one the average of ``place`` was asked for."""
    if name and name != place.asked:
        asked = f"asked to be named '{place.asked}'" if place.asked else "asked for no name"
        raise Refusal(f"{said}, its average {asked}: {doing} it under {'that name' if place.asked else 'none'}"
                      f"{' or none' if place.asked else ''}, not '{name}'.", field="name")


def _finished_member(store, cfg, ref: str, said: str, field: str, accept: "Accept | None"):
    """The record of a training of an average finished before the one ``said`` names, refused under ``field`` when it
    is no longer in the store or no longer reads, read under ``accept`` (a round's own consent to read the narrowed
    trainings it trained, None for an averaged training's)."""
    try:
        m = store.get("posterior", ref)
    except StoreError:
        raise Refusal(f"{said}, and the training {ref} finished before it is no longer in the store: the average "
                      f"cannot be written. Train the average again.", field=field) from None
    try:
        set_records.load_set_posterior(store, cfg, ref, accept=accept)
    except Refusal as error:
        raise Refusal(f"{said}, and the training {ref} finished before it cannot be read: {error}",
                      field=field) from None
    return m


def fresh_turn(store, *, trainings: int, seed, name: str, if_name_taken: str) -> InTurn:
    """The turn of ``trainings`` trainings of an average started afresh (the module's account): their seeds ``seed``
    and those after it, each a seed, or as many drawn distinct below 2^31 when it is None; their names after the
    average's ``name``, each checked before the first training, the average's first, as ``if_name_taken`` says."""
    first = rng.require_seed(seed) if seed is not None else None
    seeds = (tuple(random.sample(range(2 ** 31), trainings)) if first is None
             else tuple(rng.require_seed(first + offset) for offset in range(trainings)))
    written_as, names = _named(store, name, trainings, range(1, trainings + 1), if_name_taken)
    return InTurn(written_as, name, tuple(names), written_as, seeds, tuple(names))


def resumed_turn(store, cfg, kept, *, trainings: int, seed, name: str, if_name_taken: str, experiment,
                 accept: "Accept | None" = None) -> InTurn:
    """The turn a kept training of an average (``kept``, a kept fit whose configuration holds its place) resumes, the
    trainings of ``experiment`` (the module's account), refused as it says, the trainings finished before it read
    under ``accept`` (``_finished_member``)."""
    place = set_training.Averaging.from_config(kept.config["averaging"], field="resume_fit",
                                               of=f"the kept training {kept.id}")
    said = f"The kept training {kept.id} is {place.said()}"
    if trainings != 1 and trainings != place.trainings:
        raise Refusal(f"{said}: resume it with {place.trainings} trainings, or with the count left as it is, not "
                      f"{trainings!r}.", field="trainings")
    own = place.seeds[place.member - 1]
    if seed is not None and seed != own:
        raise Refusal(f"{said}, trained from the seed {own}: resume it with that seed or none, not {seed!r}.",
                      field="seed")
    _asked_otherwise(place, name, said, "resume")
    for ref in place.finished:
        differs = _experiment_differs(_finished_member(store, cfg, ref, said, "resume_fit", accept), experiment)
        if differs is not None:
            raise Refusal(f"{said}, and the training {ref} finished before it was trained on {differs}: an average "
                          f"holds the trainings of one experiment, so resume it with the experiment as its file was "
                          f"then.", field="resume_fit")
    written_as, later = _left(store, place, range(place.member + 1, place.trainings + 1), if_name_taken)
    current = _free(store, kept.posterior_name, if_name_taken, f"the training {place.member} of {place.trainings}")
    return InTurn(place.average, place.asked, place.names, written_as, place.seeds,
                  (*[""] * (place.member - 1), current, *later), place.finished, kept.id)


#: The knobs a training continued after another of its average is held to, each with the keys its posterior's training
#: block holds it under (the trainer's ``training_block``: the budget in its recipe alone) and said in words; the frames
#: are measured for each training, as the trainings of an average may hold different ones.
_HELD_KNOBS = (("pass_rows", ("pass_rows",), "the rows of a pass"),
               ("validation_rows", ("validation_rows",), "the rows of the validation"),
               ("max_passes", ("max_passes",), "the most passes"),
               ("wall_s", ("recipe", "wall_s"), "the wall-clock budget in seconds"))


def _held(block, keys):
    """The value ``block`` holds under the keys ``keys`` in turn, None where one is missing."""
    for key in keys:
        block = block.get(key) if isinstance(block, dict) else None
    return block


def _experiment_differs(m, experiment) -> "str | None":
    """The experiment the record ``m`` says its training was trained on, beside ``experiment``, in words, when the two
    differ: in the name ("the experiment 'a', and 'b' is given"), or, the name the same, in the file, by the digest the
    record holds of the file kept beside it and by the frame interval, the channels and the family its conditioning
    holds ("the experiment 'a' as its file was then, and its file has changed since"); None when they do not."""
    held = (m.body.get("conditioning") or {}).get("experiment") or {}
    text = experiments.experiment_text(experiment)
    document = json.loads(text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if held.get("name") != experiment.name:
        return f"the experiment '{held.get('name')}', and '{experiment.name}' is given"
    if (m.payloads.get(set_records.EXPERIMENT_FILE) != digest
            or any(held.get(key) != document.get(key) for key in ("frame_interval", "channels", "family"))):
        return f"the experiment '{held.get('name')}' as its file was then, and its file has changed since"
    return None


def _held_to(m, cfg, prior, experiment, *, sets, learned, knobs: dict, said: str) -> None:
    """Refuse, under the finished training to continue after, settings other than those its record ``m`` says it was
    trained with: the prior, the experiment (``_experiment_differs``), the statistic sets, the learned part, and the
    knobs a training is held to (``_HELD_KNOBS``), resolved as the trainer resolves them and read where its training
    block holds them."""
    conditioning = m.body.get("conditioning") or {}
    chosen = [{"name": one.set.name, "version": one.set.version, "numbers": list(one.names)}
              for one in set_training.chosen_sets(sets, variables=len(experiment.channels))]
    differ = []
    if (conditioning.get("prior") or {}).get("id") != prior.id:
        differ.append(f"the prior {(conditioning.get('prior') or {}).get('id')}, and {prior.id} is given")
    differs = _experiment_differs(m, experiment)
    if differs is not None:
        differ.append(differs)
    if conditioning.get("sets") != chosen:
        differ.append(f"the statistic sets {[one['name'] for one in conditioning.get('sets') or []]}, and "
                      f"{[one['name'] for one in chosen]} are given")
    if conditioning.get("learned") != bool(learned):
        differ.append(f"the learned part {'read' if conditioning.get('learned') else 'not read'}, and "
                      f"{'read' if learned else 'not read'} is given")
    training = m.body.get("training") or {}
    for key, keys, what in _HELD_KNOBS:
        if _held(training, keys) != knobs[key]:
            differ.append(f"{what} {_held(training, keys)!r}, and {knobs[key]!r} is given")
    if differ:
        raise Refusal(f"{said}, trained with {'; '.join(differ)}: continue it with the settings it was trained "
                      f"with.", field="continue_after")


def _averaged_ids(store) -> set:
    """The ids every average in ``store`` names among its members."""
    return {ref for row in store.list("posterior") if row.complete
            for key, ref in row.parents.items() if key.startswith("member_")}


def _places(store) -> list:
    """Every finished training of an average in ``store``, a narrowing round's among them, as its record and its
    place, newest first; a record whose place cannot be read left out."""
    out = []
    for row in store.list("posterior"):
        if not row.complete:
            continue
        m = store.get("posterior", row.id)
        block = m.config.get("averaging")
        if block is None:
            continue
        try:
            out.append((m, set_training.Averaging.from_config(block)))
        except Refusal:
            continue
    return out


def _group(m, place) -> str:
    """The id an average's trainings share: its first training's."""
    return place.finished[0] if place.finished else m.id


def _next_kept(store, m, place) -> "str | None":
    """The id of a kept training of the training after ``m`` in its average, None when none is kept."""
    after = (*place.finished, m.id)
    for kept in set_fit_state.kept_set_fits(store):
        block = kept.config.get("averaging")
        if isinstance(block, dict) and tuple(block.get("finished") or ()) == after:
            return kept.id
    return None


def continued_as(m) -> str:
    """Which continues after the finished training of an average of the record ``m`` (an entry of
    ``unfinished_averages``): ``"round"`` for a training of a narrowing round of an average, its record narrowed,
    continued by ``set_rounds.round_sets`` (``continue_after``) given the parent posterior and the observation its
    record's parents name (``parent_posterior`` and ``observation``); ``"training"`` for a training of an averaged
    training, continued by ``train_averaged_sets`` (``continue_after``). ``continued_record`` refuses the other."""
    return "training" if m.body.get("truncation") is None else "round"


def refuse_resume_beside_continuation(resume_fit, continue_after) -> None:
    """Refuse, under the training to continue after, a finished training to continue after given beside a kept
    training to resume."""
    if resume_fit is not None and continue_after is not None:
        raise Refusal("A training is continued after a finished training of its average, or a kept training is "
                      "resumed, not both: give one, the kept training to resume it.", field="continue_after")


def continued_record(store, continue_after: str, *, narrowed: bool) -> tuple:
    """The record of the finished training ``continue_after`` (a posterior's name or id), its place in its average and
    the words that name it there, for a continuation of an averaged training, or of a narrowing round of an average when
    ``narrowed``; refused under the training to continue after when it is not there, when it is a training of its own,
    and when it is a training of a round continued as a training, or of an averaged training continued as a round."""
    try:
        m = store.get("posterior", continue_after)
    except StoreError:
        raise Refusal(f"No posterior named or id'd '{continue_after}' is in the store to continue after.",
                      field="continue_after") from None
    label = _label(m)
    block = m.config.get("averaging")
    if block is None:
        raise Refusal(f"The posterior '{label}' is a training of its own, not one of an average: there is nothing to "
                      f"continue after it.", field="continue_after")
    if continued_as(m) == "round" and not narrowed:
        raise Refusal(f"The posterior '{label}' is a training of a narrowing round of an average: it is continued as a "
                      f"round, from the average the round narrowed and its observation, not as a training.",
                      field="continue_after")
    if continued_as(m) == "training" and narrowed:
        raise Refusal(f"The posterior '{label}' is a training of an average, not of a narrowing round: it is continued "
                      f"as a training, not as a round.", field="continue_after")
    place = set_training.Averaging.from_config(block, field="continue_after", of=f"the posterior '{label}'")
    return m, place, f"The posterior '{label}' is {place.said()}"


def continued_turn(store, cfg, m, place, said: str, prior, experiment, *, trainings: int, seed, name: str, sets,
                   learned, knobs: dict, if_name_taken: str, accept: "Accept | None" = None) -> InTurn:
    """The turn a continuation after the finished training of the record ``m`` (its place ``place``, named by ``said``,
    as ``continued_record`` gives them) trains (the module's account), refused as it says, that training and those
    finished before it read through the set posterior loader under ``accept`` (``_finished_member``), before anything
    is trained."""
    group, places = _group(m, place), _places(store)
    known = {*place.finished, m.id}
    averaged = known & _averaged_ids(store)
    if averaged:
        raise Refusal(f"{said}, and its average is written already, averaging {sorted(averaged)}.",
                      field="continue_after")
    try:
        set_records.load_set_posterior(store, cfg, m.id, accept=accept)
    except Refusal as error:
        raise Refusal(f"{said}, and it cannot be read: {error}", field="continue_after") from None
    for ref in place.finished:
        _finished_member(store, cfg, ref, said, "continue_after", accept)
    later = [other for other, where in places if _group(other, where) == group and where.member > place.member]
    if later:
        raise Refusal(f"{said}, and a later training of its average, '{_label(later[0])}', is finished already: "
                      f"continue after that one.", field="continue_after")
    kept = _next_kept(store, m, place)
    if kept is not None:
        raise Refusal(f"{said}, and the training after it is kept as {kept}: resume that kept training instead.",
                      field="continue_after")
    if trainings != 1 and trainings != place.trainings:
        raise Refusal(f"{said}: continue it with {place.trainings} trainings, or with the count left as it is, not "
                      f"{trainings!r}.", field="trainings")
    if seed is not None:
        if place.member == place.trainings:
            raise Refusal(f"{said}, its last: every training of its average is finished, so no seed is used; give "
                          f"none.", field="seed")
        if seed != place.seeds[place.member]:
            raise Refusal(f"{said}, and the training after it is trained from the seed {place.seeds[place.member]}: "
                          f"give that seed or none, not {seed!r}.", field="seed")
    _asked_otherwise(place, name, said, "continue")
    _held_to(m, cfg, prior, experiment, sets=sets, learned=learned, knobs=knobs, said=said)
    written_as, names = _left(store, place, range(place.member + 1, place.trainings + 1), if_name_taken)
    return InTurn(place.average, place.asked, place.names, written_as, place.seeds, (*[""] * place.member, *names),
                  (*place.finished, m.id))


@public_entry
def train_averaged_sets(cfg, prior, experiment, *, trainings: int = 1, sets=None, learned: bool = True,
                        seed: "int | None" = None, wall_s: "float | None" = None, pass_rows: "int | None" = None,
                        validation_rows: "int | None" = None, batch_frames: "int | None" = None,
                        call_frames: "int | None" = None, max_passes: "int | None" = None, device: str = "cuda",
                        name: str = "", note: str = "", store=None, resume_fit: "str | None" = None,
                        continue_after: "str | None" = None,
                        if_name_taken: str = "refuse") -> LoadedSetPosterior:
    """``trainings`` set trainings of ``cfg``'s model from ``prior`` on ``experiment``'s family, trained in turn and
    then averaged (the module's account); one training is the set trainer's own (``set_training.train_sets``), handed
    every other argument as given, its seed drawn when None. Every argument but the count, the kept training to resume,
    ``resume_fit``, and the finished training to continue after, ``continue_after``, is the trainer's, as it says.
    Returns the average read back, or the one training's posterior.

    Refused before anything is read: a count of trainings that is not a whole number from 1 to ``MAX_MEMBERS``, under
    the count; a model's file that is not the one that was read, under the model (``set_models.refuse_a_file_changed``);
    and an experiment whose drives are given in several units, under the experiment
    (``set_models.refuse_mixed_units``). Refused before the first training: a seed out of its range, a name taken or no
    name, a resume beside a continuation, and a resume or a continuation that cannot be made, as the module says; and
    everything the trainer refuses, before the first training spends anything. A stop or a failure carries the ids of
    the trainings finished as ``finished``, beside the kept training the trainer's carries as ``kept_fit``."""
    if (isinstance(trainings, bool) or not isinstance(trainings, numbers.Integral)
            or not 1 <= trainings <= MAX_MEMBERS):
        raise Refusal(f"The count of trainings is a whole number from 1 to {MAX_MEMBERS}; got {trainings!r}.",
                      field="trainings")
    trainings = int(trainings)
    set_models.refuse_a_file_changed(cfg.model)
    named_device(device)                        # before the experiment is read; what the device has to be is the trainer's
    cfg = cfg.at_frame_interval(experiment.frame_interval)
    set_models.refuse_mixed_units(cfg.model, experiment)
    check_if_name_taken(if_name_taken)
    refuse_resume_beside_continuation(resume_fit, continue_after)
    store = resolve_store(store)
    given = dict(sets=sets, learned=learned, wall_s=wall_s, pass_rows=pass_rows, validation_rows=validation_rows,
                 batch_frames=batch_frames, call_frames=call_frames, max_passes=max_passes, device=device)
    kept = None if resume_fit is None else set_fit_state.kept_set_fit(store, resume_fit)
    screened = getattr(prior, "manifest", None)
    elsewhere = "" if screened is None else frame_steps.other_interval(frame_steps.screened_at(screened),
                                                                       experiment.frame_interval)
    if elsewhere:
        log.warning(f"[sets] {elsewhere}")
    coarse = frame_steps.coarse_step(experiment.frame_interval,
                                     cfg.t_scale_bounds[1] / cfg.get_unit_conversion_factor("s"))
    if coarse:
        log.warning(f"[sets] {coarse}")
    if continue_after is None and (kept is None or kept.config.get("averaging") is None):
        if trainings == 1:
            if seed is None:
                held = None if kept is None else (kept.identity.get("settings") or {}).get("seed")
                seed = random.randrange(2 ** 31) if held is None else held
            return set_training.train_sets(cfg, prior, experiment, seed=seed, name=name, note=note, store=store,
                                           resume_fit=resume_fit, if_name_taken=if_name_taken, **given)
        if kept is not None:
            raise Refusal(f"The kept training {kept.id} is a training of its own, not one of an average: resume it "
                          f"with one training, not {trainings}.", field="resume_fit")
        turn = fresh_turn(store, trainings=trainings, seed=seed, name=name, if_name_taken=if_name_taken)
    elif kept is not None:
        if kept.region is not None:
            raise Refusal(f"The kept training {kept.id} is a training of a narrowing round of an average: it is "
                          f"resumed as a round, from the average the round narrowed and its observation, not as a "
                          f"training.", field="resume_fit")
        turn = resumed_turn(store, cfg, kept, trainings=trainings, seed=seed, name=name, if_name_taken=if_name_taken,
                            experiment=experiment)
    else:
        knobs = set_training.resolved_knobs(wall_s=wall_s, pass_rows=pass_rows, validation_rows=validation_rows,
                                            batch_frames=batch_frames, call_frames=call_frames, max_passes=max_passes)
        m, place, said = continued_record(store, continue_after, narrowed=False)
        turn = continued_turn(store, cfg, m, place, said, prior, experiment, trainings=trainings, seed=seed,
                              name=name, sets=sets, learned=learned, knobs=knobs, if_name_taken=if_name_taken)

    def train(*, seed: int, name: str, averaging, resume_fit):
        return set_training.trained_posterior(cfg, prior, experiment, seed=seed, name=name, note=note, store=store,
                                              resume_fit=resume_fit, if_name_taken=if_name_taken, averaging=averaging,
                                              **given)

    return train_in_turn(cfg, train, turn, note=note, store=store, if_name_taken=if_name_taken)


def unfinished_averages(store) -> list:
    """The averages of ``store`` begun and not written, each by the record of its newest finished training (a
    ``Manifest``), newest first: one a training of an average no average names, none of whose earlier trainings is gone
    and whose next training is not kept (a kept one is resumed instead). A training continued after (``continue_after``
    of ``train_averaged_sets``, or of ``set_rounds.round_sets`` for a training of a narrowing round of an average) goes
    on to the average as a run that never stopped would. A round's training is listed as any is, its record showing it
    a round's: its truncation the region its rows were drawn in, its parents naming its parent posterior, the average
    the round narrowed, and its observation. ``continued_as`` says of each entry which continues it."""
    averaged, newest = _averaged_ids(store), {}
    present = {row.id for row in store.list("posterior") if row.complete}
    for m, place in _places(store):
        group = _group(m, place)
        if group not in newest or place.member > newest[group][1].member:
            newest[group] = (m, place)
    out = []
    for m, place in newest.values():
        if {*place.finished, m.id} & averaged or not set(place.finished) <= present:
            continue
        if _next_kept(store, m, place) is None:
            out.append(m)
    return sorted(out, key=lambda m: m.created, reverse=True)
