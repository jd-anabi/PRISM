"""Inference from sets of recordings: bench recordings, each made under one of an experiment's conditions or under none,
read with a set posterior (core/SBI/set_records.py), and the posterior drawn from given them; the observation and the
inference written as records.

THE CHECKS (``checked``), made before anything is reduced, each refusal at one recording naming it by its place among
those given, from 1, and its file as given. First the model, one of one's own, compiled from its model file, under the
model. Then the experiment, under the experiment: of the configuration's model, of one channel, that channel recorded as
the posterior's training recorded it (its name, its expression, its scale and its offset; its measurement noise is the
training's own and is not compared), at the posterior's frame interval. Then the recordings: at least one, under the
recordings; each given a frame interval, a finite number of seconds above 0 within ``INTERVAL_TOLERANCE`` of the
experiment's, under the frame interval; each recorded under one of the experiment's conditions or under none, and each
condition one the family the posterior was trained on could draw (its count of components, and each component's kind,
entry point and settings), under the condition; the counts the family draws in a set, the recordings in all, the
spontaneous ones, the conditions and the recordings a condition, each from its fewest to its most, under the
recordings; and each file there and read as one trace (a ``.npy`` of one dimension, or a ``.csv``'s last column) of
finite frames, under the recording, of 4 frames or more, of 513 or more when the posterior reads the learned part, and
as long as the family's recordings, its two ends widened by the same ``INTERVAL_TOLERANCE``, under the length.
``check_described`` makes the same checks, in the same order and under the same keys, of recordings described rather
than recorded, a design's own (core/SBI/set_calibration.py), their files left out.

THE REDUCTION (``observed_batch``). An observation's recordings are reduced together, as a group of their own, and
nothing else is reduced beside them: one design of one row, a slot a recording in the order given
(``design_draws.designs_of`` under the posterior's family), and its tags (``design_draws.tag_features``); a group of each
length, the longest first, as the set simulation call groups a batch's recordings (core/SBI/set_simulation.py), its
recordings in the order given. Each recording is reduced by ``set_simulation.reduce_group``, as a training's are, at
its own frame interval in the cell's time unit, with its drive, its condition's at each of the family's entry points
over the entry point's reference amplitude (``set_simulation.reference_amplitudes``) at its own frame times
(``recordings.drive_at_frames``, in the experiment's physical units, as the experiment gives an amplitude), and its
tones, in hertz divided by the seconds' worth of the cell's time unit, so in cycles per unit of the cell's time, as
the set simulation call converts a design's. Recordings of one length at different frame intervals are reduced one
interval at a time and joined. The chosen sets' numbers are ``statistic_sets.compute``'s, which the set simulation
call's graphed statistics give bit for bit. The generic set's numbers of a recording are its own whatever the
recordings reduced beside it; today's features, computed as today's code computes them, are not: they depend on the
recordings reduced beside them, here the observation's own of its length and frame interval, and in their
ill-conditioned numbers a recording's can move far past their last bits when those change. The encoder places a
recording's length by its frames at the experiment's frame interval, as a training's recordings are recorded, so a
recording at a frame interval within the tolerance of it is placed within the tolerance of its own length.

THE READING (``read``, ``draws``). The encoder reads the batch into one representation. A recording that reduces to
numbers that are not all finite (one holding a single value throughout does) is refused under the recording, since the
encoder would read the set without it. Each recording is then read against what the posterior was trained on
(``in_distribution``), in three parts: its element's squared distance from the validation set's elements and its
numbers' excursion past the scaling's range, each against the 99.9th percentile of the validation set's, which the
element spread the training fitted holds (``hybrid.distances``, ``hybrid.excursions``); and each of its numbers, its
offset and its log scale against the full range the training read (``SetEncoder.widen``), raw, a number whose flag is
0 not read, past it by any amount. A recording that any part flags is warned about, by its number and its file, naming
each part, and the numbers past the range with their values and the range; the inference still runs. A posterior whose
training fitted no element spread checks the range alone, and says so. Nothing read moves the range. The flow is drawn
from given the representation, its draws put back from the z-scored coordinates the training drew in and through the
box's bijection, built with the posterior's own log box, into the physical parameters.

THE RECORDS. The observation (kind ``observation``, unnamed), its body's ``mode`` ``"sets"``, so that today's
observation loader refuses it by its mode; its ``conditioning`` the experiment's name, its frame interval, its channel
and the representation's width; ``x_obs_digest`` (``recordings_digest``) over the recordings in their order;
``n_obs`` the number of recordings; and ``source`` each recording's file (resolved) and its hash, its condition (None
for a spontaneous recording; else its name, and its components with their settings), its channel, its frame interval,
its frames and its length; the recordings themselves, float64, in ``recordings.pt``. The inference (kind ``inference``),
its parents the posterior and the observation: the samples, in ``samples.pt``, and ``results``, each parameter's 5 %, 50
% and 95 % quantiles, the number of samples, each recording's in-distribution reading (its distance and excursion with
their thresholds, each number past the range the training read with its set, its value and the range, and whether it
lies outside) and whether the recordings were read against an element spread (``in_distribution_checked``);
``results.json`` is a copy of them to read.

THE OBSERVATION READ BACK (``load_set_observation``). An observation of sets is read back with its recordings, each
with its condition rebuilt from its record, its frame interval, its frames, its length and its file as the inference
read it; refused, under the observation, for one that is not there, of another mode or another model, whose record lacks
a part it reads, whose file of recordings cannot be read or does not hold the recordings its record describes, or whose
recordings do not give its digest again (``recordings_digest``). Its channel is compared with a posterior's where one
reads it, as an inference compares an experiment's (core/SBI/set_predictive.py).

Every knob is an argument; the store's records are the only files written. The command line's ``sets infer``
(core/tool/sets.py) reaches this module, ``sets sbc`` through the calibration's checks of a design and its reading of
the observations it simulates, and ``sets ppc`` through those and the observation read back; the window does not yet.
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from core import drives, experiments, registry
from core.artifacts import provenance
from core.artifacts.store import Loaded, StoreError, check_if_name_taken, resolve_store
from core.Helpers import file_manager, units
from core.refusals import Refusal, require_at_least
from core.runs import public_entry
from core.SBI import design_draws, hybrid, recordings, reparam, set_records, set_simulation, statistic_sets
from core.SBI.set_encoder import FEWEST_LEARNED_FRAMES
from core.SBI.set_simulation import SetBatch, SetGroup
from core.SBI.set_training import FEWEST_READ_FRAMES

log = logging.getLogger(__name__)

#: The samples drawn when no number is given.
N_SAMPLES = 1000
#: How far, relatively, a recording's frame interval may lie from the experiment's, and the ends of the family's
#: lengths widened by as much.
INTERVAL_TOLERANCE = 0.01
#: The observation's file of recordings.
RECORDINGS_FILE = "recordings.pt"
#: The quantiles each parameter's summary reads.
_QUANTILES = (0.05, 0.5, 0.95)


@dataclass(frozen=True)
class GivenRecording:
    """A bench recording an inference is given: ``path``, its file, a ``.npy`` of one dimension or a ``.csv`` whose
    last column is read, in the channel's units as the experiment records it; ``condition``, the name of the
    experiment's condition it was recorded under, None for a spontaneous recording; and ``frame_interval``, the seconds
    between its frames, None when none was given, which the checks refuse."""
    path: str
    condition: "str | None"
    frame_interval: "float | None"


@dataclass(frozen=True, eq=False)
class Observed:
    """A recording checked (``checked``): ``given``, as it was given; ``label``, how a sentence names it, its place
    among those given, from 1, and its file as given; ``trace``, its frames, (frames,) float64 on the processor;
    ``condition``, the experiment's condition it was recorded under (an ``experiments.Condition``), None for a
    spontaneous recording; ``frames`` and ``length``, its frames and its length in seconds at its own frame interval;
    and ``file``, its file resolved and its hash (``provenance.file_ref``)."""
    given: GivenRecording
    label: str
    trace: torch.Tensor
    condition: "experiments.Condition | None"
    frames: int
    length: float
    file: dict


# ── the checks ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _label(number: int, given: GivenRecording) -> str:
    return f"Recording {number} ('{given.path}')"


def _posterior_label(posterior) -> str:
    return posterior.name or posterior.id


def _refuse_another_experiment(cfg, posterior, experiment) -> None:
    """Refuse, under the experiment, an experiment that records otherwise than the posterior's training did."""
    trained = posterior.experiment
    label = _posterior_label(posterior)
    if str(experiment.model).lower() != str(cfg.model).lower():
        raise Refusal(f"The experiment '{experiment.name}' is of the model {experiment.model}, and this box is of "
                      f"{cfg.model}.", field="experiment")
    if len(experiment.channels) != 1:
        raise Refusal(f"The experiment '{experiment.name}' records {len(experiment.channels)} channels, and a set "
                      f"posterior reads one.", field="experiment")
    (channel,), (held,) = experiment.channels, trained.channels
    if (channel.name, channel.expr, channel.scale, channel.offset) != (held.name, held.expr, held.scale, held.offset):
        raise Refusal(f"The experiment '{experiment.name}' records the channel {channel.name} as {channel.expr!r} "
                      f"(scale {channel.scale}, offset {channel.offset}), and the posterior '{label}' was trained on "
                      f"the channel {held.name} recorded as {held.expr!r} (scale {held.scale}, offset {held.offset}): "
                      f"a recording is read as the training's recordings were recorded.", field="experiment")
    if abs(experiment.frame_interval - trained.frame_interval) > experiments.FRAME_TOLERANCE * trained.frame_interval:
        raise Refusal(f"The experiment '{experiment.name}' records at a frame interval of "
                      f"{experiment.frame_interval:g} s, and the posterior '{label}' was trained at a frame interval "
                      f"of {trained.frame_interval:g} s.", field="experiment")


def _refuse_an_interval(label: str, interval, experiment) -> None:
    """Refuse, under the frame interval, a recording's ``interval`` that is not one, or lies too far from the
    experiment's."""
    if interval is None:
        raise Refusal(f"{label} was given no frame interval; the experiment '{experiment.name}' records at frames of "
                      f"{experiment.frame_interval:g} s.", field="recording_interval")
    if (isinstance(interval, bool) or not isinstance(interval, numbers.Real) or not math.isfinite(interval)
            or interval <= 0):
        raise Refusal(f"{label} was given a frame interval of {interval!r}; a frame interval is a finite number of "
                      f"seconds above 0.", field="recording_interval")
    off = abs(float(interval) - experiment.frame_interval) / experiment.frame_interval
    if off > INTERVAL_TOLERANCE:
        raise Refusal(f"{label} was recorded at frames of {float(interval):g} s, {100 * off:.3g} % from the "
                      f"experiment's {experiment.frame_interval:g} s; a recording is read at frames within "
                      f"{100 * INTERVAL_TOLERANCE:g} % of the experiment's.", field="recording_interval")


def _refuse_a_shared_interval(interval, experiment) -> None:
    """Refuse, under its own key, the frame interval ``interval`` given for the recordings that give none of their own,
    checked as a recording's is."""
    said = "The frame interval given for the recordings that give none of their own"
    if (isinstance(interval, bool) or not isinstance(interval, numbers.Real) or not math.isfinite(interval)
            or interval <= 0):
        raise Refusal(f"{said} is {interval!r}; a frame interval is a finite number of seconds above 0.",
                      field="frame_interval")
    off = abs(float(interval) - experiment.frame_interval) / experiment.frame_interval
    if off > INTERVAL_TOLERANCE:
        raise Refusal(f"{said} is {float(interval):g} s, {100 * off:.3g} % from the experiment's "
                      f"{experiment.frame_interval:g} s; a recording is read at frames within "
                      f"{100 * INTERVAL_TOLERANCE:g} % of the experiment's.", field="frame_interval")


def _refuse_outside_the_family(label: str, condition, posterior, experiment) -> None:
    """Refuse, under the condition, a recording's ``condition`` the posterior's family could not draw."""
    family, plabel = posterior.family, _posterior_label(posterior)
    if family.conditions[1] == 0:
        raise Refusal(f"{label} was recorded under the condition {condition.name!r}, and the family the posterior "
                      f"'{plabel}' was trained on draws spontaneous recordings alone.", field="recording_condition")
    count, (fewest, most) = len(condition.components), family.components
    if not fewest <= count <= most:
        raise Refusal(f"{label} was recorded under the condition {condition.name!r}, of {count} components, and the "
                      f"family the posterior '{plabel}' was trained on draws conditions of {fewest} to {most}.",
                      field="recording_condition")
    try:
        designs = design_draws.designs_of(replace(experiment, family=family), [(condition.name, FEWEST_READ_FRAMES)])
        design_draws.tag_features(designs, family)
    except ValueError as error:
        raise Refusal(f"{label} was recorded under the condition {condition.name!r}, which lies outside the family the "
                      f"posterior '{plabel}' was trained on: {error}", field="recording_condition") from None


def _refuse_the_counts(labels: list[str], given: Sequence[GivenRecording], posterior) -> None:
    """Refuse, under the recordings, a set of recordings whose counts lie outside the family's, naming the first
    recording past a most."""
    family, plabel = posterior.family, _posterior_label(posterior)
    drawn = f"the family the posterior '{plabel}' was trained on draws"
    fewest, most = family.recordings
    if len(given) > most:
        raise Refusal(f"{labels[most]} makes {most + 1} recordings, and {drawn} at most {most} in a set.",
                      field="recordings")
    spontaneous, named, repeats = 0, [], {}
    for label, one in zip(labels, given):
        if one.condition is None:
            spontaneous += 1
            if spontaneous > family.spontaneous[1]:
                raise Refusal(f"{label} makes {spontaneous} spontaneous recordings, and {drawn} at most "
                              f"{family.spontaneous[1]} in a set.", field="recordings")
            continue
        if one.condition not in repeats:
            named.append(one.condition)
            repeats[one.condition] = 0
            if len(named) > family.conditions[1]:
                raise Refusal(f"{label} makes {len(named)} conditions, and {drawn} at most {family.conditions[1]} in "
                              f"a set.", field="recordings")
        repeats[one.condition] += 1
        if repeats[one.condition] > family.repeats[1]:
            raise Refusal(f"{label} makes {repeats[one.condition]} recordings under the condition {one.condition!r}, "
                          f"and {drawn} at most {family.repeats[1]} a condition.", field="recordings")
    if len(given) < max(fewest, 1):
        raise Refusal(f"The recordings given are {len(given)}, and {drawn} at least {max(fewest, 1)} in a set.",
                      field="recordings")
    if spontaneous < family.spontaneous[0]:
        raise Refusal(f"The recordings given hold {spontaneous} spontaneous ones, and {drawn} at least "
                      f"{family.spontaneous[0]} in a set.", field="recordings")
    if len(named) < family.conditions[0]:
        raise Refusal(f"The recordings given are under {len(named)} conditions, and {drawn} at least "
                      f"{family.conditions[0]} in a set.", field="recordings")
    for name in named:
        if repeats[name] < family.repeats[0]:
            raise Refusal(f"The recordings given hold {repeats[name]} under the condition {name!r}, and {drawn} at "
                          f"least {family.repeats[0]} a condition.", field="recordings")


def _read_one(label: str, given: GivenRecording) -> tuple[torch.Tensor, dict]:
    """The frames of the recording ``given`` (float64 on the processor) and its file's reference; refused, under the
    recording, for a file that is not there, that cannot be read as one trace, or that holds a frame that is not a
    finite number."""
    path = Path(given.path)
    if not path.is_file():
        raise Refusal(f"{label} was not found: no file is there.", field="recording")
    try:
        trace = file_manager.load_experimental_data(str(path), torch.float64)
    except (OSError, ValueError, TypeError, RuntimeError, EOFError) as error:
        raise Refusal(f"{label} could not be read as one trace: {str(error).rstrip('.')}.",
                      field="recording") from None
    trace = trace.reshape(-1)
    finite = torch.isfinite(trace)
    if not bool(finite.all()):
        first = int(torch.nonzero(~finite)[0, 0])
        raise Refusal(f"{label} holds frames that are not finite numbers, the first at frame {first:,} of "
                      f"{trace.numel():,}.", field="recording")
    return trace, provenance.file_ref(path)


def _refuse_a_length(label: str, frames: int, interval: float, posterior) -> float:
    """The recording's length in seconds; refused, under the length, for one the posterior cannot read or its family
    does not draw."""
    plabel = _posterior_label(posterior)
    if frames < FEWEST_READ_FRAMES:
        raise Refusal(f"{label} holds {frames:,} frames, and a recording is read at {FEWEST_READ_FRAMES} frames or "
                      f"more.", field="recording_length")
    if posterior.encoder.learned and frames < FEWEST_LEARNED_FRAMES:
        raise Refusal(f"{label} holds {frames:,} frames, and the posterior '{plabel}' reads the learned part, whose "
                      f"spectrogram reads recordings of {FEWEST_LEARNED_FRAMES} frames or more.",
                      field="recording_length")
    length, box = frames * float(interval), posterior.family.length
    lo, hi = (box.lo, box.hi) if isinstance(box, experiments.Box) else (box.value, box.value)
    if not lo * (1 - INTERVAL_TOLERANCE) <= length <= hi * (1 + INTERVAL_TOLERANCE):
        drawn = f"{lo:g} to {hi:g} s" if hi > lo else f"{lo:g} s alone"
        raise Refusal(f"{label} is {length:.6g} s long ({frames:,} frames of {float(interval):g} s), outside the "
                      f"lengths the family the posterior '{plabel}' was trained on draws, {drawn}.",
                      field="recording_length")
    return length


def _refuse_a_model_not_ones_own(cfg) -> None:
    """Refuse, under the model, a configuration whose model is not one of one's own, compiled from its model file."""
    spec = registry.get(cfg.model)
    if spec is None or not spec.is_user_model or spec.compiled is None:
        raise Refusal(f"A set posterior reads recordings of a model of one's own, compiled from its model file; "
                      f"{cfg.model!r} is not one.", field="model")


def _refuse_the_conditions(labels: list[str], given: Sequence[GivenRecording], posterior, experiment) -> dict:
    """Refuse, in the order given, a recording's frame interval or condition, and then the counts, as the module's
    account says; the experiment's conditions by their names."""
    conditions = {condition.name: condition for condition in experiment.conditions}
    judged = set()
    for label, one in zip(labels, given):
        _refuse_an_interval(label, one.frame_interval, experiment)
        if one.condition is None:
            continue
        if one.condition not in conditions:
            held = ", ".join(repr(name) for name in conditions) or "none"
            raise Refusal(f"{label} was recorded under the condition {one.condition!r}, which the experiment "
                          f"'{experiment.name}' does not hold: its conditions are {held}, and a spontaneous recording "
                          f"is under none.", field="recording_condition")
        if one.condition not in judged:
            _refuse_outside_the_family(label, conditions[one.condition], posterior, experiment)
            judged.add(one.condition)
    _refuse_the_counts(labels, given, posterior)
    return conditions


def check_described(cfg, posterior, experiment, given: Sequence[GivenRecording], labels: Sequence[str],
                    frames: Sequence[int]) -> list[float]:
    """The recordings ``given``, named by ``labels``, of ``frames`` frames each, checked for the set posterior
    ``posterior`` and the experiment ``experiment`` as ``checked`` checks the recordings it is given, in its order and
    under its keys, but for their files, which are not read: recordings described, not recorded, as a design's are
    (core/SBI/set_calibration.py). Each one's length in seconds, in the order given."""
    _refuse_a_model_not_ones_own(cfg)
    _refuse_another_experiment(cfg, posterior, experiment)
    given, labels = list(given), list(labels)
    if not given:
        raise Refusal("A check of recordings reads at least one recording; none was given.", field="recordings")
    _refuse_the_conditions(labels, given, posterior, experiment)
    return [_refuse_a_length(label, int(count), one.frame_interval, posterior)
            for label, one, count in zip(labels, given, frames)]


def checked(cfg, posterior, experiment, given: Sequence[GivenRecording], *,
            frame_interval: "float | None" = None) -> list[Observed]:
    """The recordings ``given`` checked for the set posterior ``posterior`` (a ``LoadedSetPosterior``) and the
    experiment ``experiment`` they were recorded under, and read (the module's account): each an ``Observed``, in the
    order given, a recording that gives no frame interval of its own given ``frame_interval`` (when not None). Every
    refusal is made before anything is reduced."""
    _refuse_a_model_not_ones_own(cfg)
    _refuse_another_experiment(cfg, posterior, experiment)
    given = list(given)
    if frame_interval is not None:
        _refuse_a_shared_interval(frame_interval, experiment)
        given = [one if one.frame_interval is not None else replace(one, frame_interval=float(frame_interval))
                 for one in given]
    if not given:
        raise Refusal("An inference reads at least one recording; none was given.", field="recordings")
    labels = [_label(number, one) for number, one in enumerate(given, start=1)]
    conditions = _refuse_the_conditions(labels, given, posterior, experiment)
    observed = []
    for label, one in zip(labels, given):
        trace, file = _read_one(label, one)
        frames = int(trace.numel())
        length = _refuse_a_length(label, frames, one.frame_interval, posterior)
        observed.append(Observed(given=one, label=label, trace=trace,
                                 condition=None if one.condition is None else conditions[one.condition],
                                 frames=frames, length=length, file=file))
    return observed


# ── the reduction ────────────────────────────────────────────────────────────────────────────────────────────────────
def _joined(parts: list[SetGroup]) -> SetGroup:
    """Groups of one length joined into one, its recordings in their slots' order."""
    if len(parts) == 1:
        return parts[0]
    slot = torch.cat([part.slot for part in parts])
    order = torch.argsort(slot)
    fields = {name: torch.cat([getattr(part, name) for part in parts])[order]
              for name in ("row", "traces", "drive", "statistics", "offset", "log_scale", "finite")}
    return SetGroup(frames=parts[0].frames, slot=slot[order], **fields)


@torch.no_grad()
def observed_batch(cfg, posterior, experiment, observed: Sequence[Observed]) -> tuple[SetBatch, torch.Tensor]:
    """The recordings ``observed`` (``checked``'s) reduced together, as the module's account says, on the encoder's
    device: their batch, of one row, and its tags (``design_draws.tag_features``), on the processor."""
    family = posterior.family
    designs = design_draws.designs_of(replace(experiment, family=family),
                                      [(None if one.condition is None else one.condition.name, one.frames)
                                       for one in observed])
    tags = design_draws.tag_features(designs, family)
    device = hybrid.device_of(posterior.encoder)
    s_to_cell = units.to_cell(1.0, "s", cfg.units_dict)
    tones = designs.tones()[0]
    tones[:, :, 0] = tones[:, :, 0] / s_to_cell
    compiled = registry.get(cfg.model).compiled
    at = [compiled.entry_names.index(name) for name in family.entry_points]
    reference = set_simulation.reference_amplitudes(family)
    statistics = functools.partial(statistic_sets.compute, posterior.sets)
    tracks = []
    for one in observed:
        components = [] if one.condition is None else drives.condition_components(one.condition)
        drive = recordings.drive_at_frames(compiled, components, 1, one.frames, float(one.given.frame_interval),
                                           torch.float64, "cpu")[0, at, :]
        tracks.append((drive / reference[:, None]).to(torch.float32))
    by_length: dict[int, dict[float, list[int]]] = {}
    for slot, one in enumerate(observed):
        by_length.setdefault(one.frames, {}).setdefault(float(one.given.frame_interval), []).append(slot)
    groups = []
    for frames in sorted(by_length, reverse=True):
        parts = []
        for interval, slots in by_length[frames].items():
            traces = torch.stack([observed[slot].trace for slot in slots]).to(device=device, dtype=torch.float32)
            parts.append(set_simulation.reduce_group(
                traces, torch.stack([tracks[slot] for slot in slots]).to(device), tones[slots].to(device),
                rows=torch.zeros(len(slots), dtype=torch.int64, device=device),
                slots=torch.tensor(slots, dtype=torch.int64, device=device), frame_interval=interval * s_to_cell,
                statistics=statistics))
        groups.append(_joined(parts))
    return SetBatch(groups=tuple(groups), designs=designs, rows=1), tags


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
#: The most numbers past the range the training read that a warning names; the reading holds every one.
_NAMED_PAST = 5


def _finite_or_none(value) -> "float | None":
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class PastRange:
    """A recording's number past the range its posterior's training read (``SetEncoder.widen``): ``name``, the
    number's, ``offset`` or ``log_scale``; ``set``, the name of the statistic set it is of, None for the offset and the
    log scale; ``value``, the recording's; and ``lo`` and ``hi``, the least and the largest the training read, both None
    where it read none."""
    name: str
    set: "str | None"
    value: float
    lo: "float | None"
    hi: "float | None"


@dataclass(frozen=True)
class Reading:
    """A recording's in-distribution reading (``in_distribution``): its ``row`` and ``slot`` in its batch; whether it
    is ``finite``; its element's squared ``distance`` and its numbers' ``excursion`` past the scaling's range, with the
    element spread's thresholds, None for a posterior that holds no element spread; ``past_range``, each of its numbers
    past the range the training read, by any amount, in the order the encoder reads them; and whether it lies
    ``outside``: past either threshold or past the range. A recording that is not finite is read as nothing: None, no
    number past the range, and not outside."""
    row: int
    slot: int
    finite: bool
    distance: "float | None"
    distance_threshold: "float | None"
    excursion: "float | None"
    excursion_threshold: "float | None"
    past_range: tuple
    outside: bool


@torch.no_grad()
def in_distribution(posterior, batch: SetBatch, tags: torch.Tensor) -> "list[Reading]":
    """Each recording of ``batch`` (a ``SetBatch``, its designs' tags ``tags``) read against what the posterior
    ``posterior`` was trained on, in the batch's order, its groups' recordings in theirs: a ``Reading`` of three parts,
    its element's squared distance and its numbers' excursion past the scaling's range, each against the element
    spread's threshold (``hybrid.distances``, ``hybrid.excursions``; neither for a posterior that holds no element
    spread), and each of its numbers, its offset and its log scale past the range the training read, by any amount,
    raw, as the scaling's clip reads them (``SetEncoder.range_read``: a number whose flag is 0 is not read). Reads the
    posterior and moves nothing it holds."""
    encoder, spread = posterior.encoder, posterior.spread
    names = [(name, chosen.set.name) for chosen in posterior.sets for name in chosen.names]
    names += [("offset", None), ("log_scale", None)]
    groups = tuple(batch.groups)
    count = sum(int(group.finite.shape[0]) for group in groups)
    if spread is not None and count:
        rows = set_records.element_rows(encoder, batch, tags)
        reader = set_records.ElementReader(spread.scaling, encoder.element_width)
        distance = hybrid.distances(reader, rows, spread).tolist()
        excursion = hybrid.excursions(rows, spread.scaling).tolist()
        thresholds = (float(spread.distance_threshold), float(spread.excursion_threshold))
    else:
        distance = excursion = [None] * count
        thresholds = (None, None)
    lo, hi = encoder.seen_lo, encoder.seen_hi
    ends = list(zip(lo.tolist(), hi.tolist()))
    readings, at = [], 0
    for group in groups:
        inputs, read = encoder.range_read(group)
        past = (read & ((inputs < lo) | (inputs > hi))).to("cpu")
        inputs = inputs.to("cpu")
        for i, (row, slot, finite) in enumerate(zip(group.row.tolist(), group.slot.tolist(), group.finite.tolist())):
            if not finite:
                readings.append(Reading(row=row, slot=slot, finite=False, distance=None, distance_threshold=None,
                                        excursion=None, excursion_threshold=None, past_range=(), outside=False))
                at += 1
                continue
            past_range = tuple(PastRange(name=names[column][0], set=names[column][1],
                                         value=float(inputs[i, column]), lo=_finite_or_none(ends[column][0]),
                                         hi=_finite_or_none(ends[column][1]))
                               for column in torch.nonzero(past[i]).flatten().tolist())
            d, e = distance[at], excursion[at]
            beyond = spread is not None and (d > thresholds[0] or e > thresholds[1])
            readings.append(Reading(row=row, slot=slot, finite=True, distance=d, distance_threshold=thresholds[0],
                                    excursion=e, excursion_threshold=thresholds[1], past_range=past_range,
                                    outside=bool(beyond or past_range)))
            at += 1
    return readings


def _past_said(past: PastRange) -> str:
    what = f"the {past.name.replace('_', ' ')}" if past.set is None else f"{past.name} ({past.set})"
    if past.lo is None or past.hi is None:
        return f"{what} is {past.value:.9g}, which the training never read"
    return f"{what} is {past.value:.9g}, where the training read {past.lo:.9g} to {past.hi:.9g}"


def _outside_said(one: Observed, label: str, reading: Reading) -> str:
    """The warning of a recording that lies outside, naming each part that flags it."""
    clauses = []
    if reading.distance_threshold is not None and (reading.distance > reading.distance_threshold
                                                   or reading.excursion > reading.excursion_threshold):
        clauses.append(f"its element lies at a squared distance of {reading.distance:.4g} from theirs (the threshold, "
                       f"their 99.9th percentile, is {reading.distance_threshold:.4g}), and its numbers lie up to "
                       f"{reading.excursion:.4g} times their range's width beyond it (the threshold is "
                       f"{reading.excursion_threshold:.4g})")
    if reading.past_range:
        n, shown = len(reading.past_range), reading.past_range[:_NAMED_PAST]
        more = n - len(shown)
        clauses.append(f"{n} of its numbers {'lies' if n == 1 else 'lie'} past the full range the training read, by "
                       f"any amount: {'; '.join(_past_said(past) for past in shown)}"
                       + (f"; and {more} more, each named in the inference's results" if more else ""))
    return (f"[sets] {one.label} lies outside the recordings the posterior '{label}' was trained on: "
            + "; and ".join(clauses) + ". The inference runs all the same; its samples given this recording are an "
            "extrapolation.")


def _reading(number: int, one: Observed, reading: Reading) -> dict:
    def finite_or_none(value):
        return None if value is None else _finite_or_none(value)
    return {"recording": number, "path": str(one.given.path),
            "condition": None if one.condition is None else one.condition.name,
            "distance": finite_or_none(reading.distance),
            "distance_threshold": finite_or_none(reading.distance_threshold),
            "excursion": finite_or_none(reading.excursion),
            "excursion_threshold": finite_or_none(reading.excursion_threshold),
            "past_range": [{"name": past.name, "set": past.set, "value": past.value, "lo": past.lo, "hi": past.hi}
                           for past in reading.past_range],
            "outside": reading.outside}


@torch.no_grad()
def read(posterior, batch: SetBatch, tags: torch.Tensor, observed: Sequence[Observed]) -> tuple[torch.Tensor, list]:
    """The representation of ``batch`` (``observed_batch``'s, its tags ``tags``) by the posterior's encoder, (1,
    width) on its device, and each recording's in-distribution reading (``in_distribution``), in the order given: its
    number and file as given, its condition's name, its element's squared distance and its numbers' excursion with the
    element spread's thresholds (None for a posterior that holds no spread), each of its numbers past the range the
    training read, and whether it lies outside. Refused, under the recording, for a recording that reduces to numbers
    that are not all finite; a recording outside is warned about, naming each part that flags it, and a posterior that
    holds no element spread is warned about once."""
    finite = [True] * len(observed)
    for group in batch.groups:
        for slot, ok in zip(group.slot.tolist(), group.finite.tolist()):
            finite[slot] = bool(ok)
    for one, ok in zip(observed, finite):
        if not ok:
            raise Refusal(f"{one.label} reduces to numbers that are not all finite (a recording that holds one value "
                          f"throughout does), so the posterior cannot read it.", field="recording")
    encoder, spread, label = posterior.encoder, posterior.spread, _posterior_label(posterior)
    representation, _held = encoder(batch, tags)
    if spread is None:
        log.warning(f"[sets] the posterior '{label}' holds no element spread, since its training could not fit one: "
                    f"no recording's element is checked against the recordings it was trained on, and its numbers are "
                    f"held to the range its training read alone.")
    by_slot = {reading.slot: reading for reading in in_distribution(posterior, batch, tags)}
    readings = []
    for number, one in enumerate(observed, start=1):
        reading = by_slot[number - 1]
        if reading.outside:
            log.warning(_outside_said(one, label, reading))
        readings.append(_reading(number, one, reading))
    if not any(reading["outside"] for reading in readings):
        log.info(f"[sets] every recording lies inside the recordings the posterior '{label}' was trained on"
                 + ("." if spread is not None else ", as far as the range its training read tells."))
    return representation, readings


@torch.no_grad()
def draws(cfg, posterior, representation: torch.Tensor, n: int) -> torch.Tensor:
    """``n`` draws of the posterior given ``representation`` (``read``'s), in the physical parameters: (n, the box's
    non-dimensional parameters then its dimensional ones) in the configuration's dtype on the processor."""
    drawn = posterior.estimator.sample((int(n),), representation)[:, 0, :]
    latent = drawn.to("cpu", torch.float64) * posterior.theta_std + posterior.theta_mean
    transform = reparam.build_inferred_bijection(cfg, log_params=list(posterior.manifest.body["transform"]["log_params"]))
    physical = transform(latent.to(device=reparam.transform_device(transform), dtype=cfg.hw.dtype))
    return physical.detach().to("cpu")


# ── the records ──────────────────────────────────────────────────────────────────────────────────────────────────────
def recordings_digest(traces: Sequence[torch.Tensor]) -> str:
    """The digest of an observation's recordings, in their order: 16 hexadecimal digits of the sha256 over each
    recording's number of frames, eight bytes little-endian, then its frames' float64 bytes."""
    digest = hashlib.sha256()
    for trace in traces:
        frames = trace.detach().to("cpu", torch.float64).contiguous().reshape(-1)
        digest.update(int(frames.numel()).to_bytes(8, "little"))
        digest.update(frames.numpy().tobytes())
    return digest.hexdigest()[:16]


def _condition_record(condition) -> "dict | None":
    if condition is None:
        return None
    return {"name": condition.name,
            "components": [{"kind": component.kind, "entry_point": component.entry_point,
                            "settings": {key: float(value) for key, value in component.settings.items()},
                            "sign": int(component.sign)} for component in condition.components]}


def _summary(samples: torch.Tensor, keys: list[str], assumed) -> list[dict]:
    """Each parameter's 5 %, 50 % and 95 % quantiles over ``samples`` (None for one that is not finite), and whether
    the parameter is an assumed input, in the box's order."""
    q = torch.quantile(samples.to("cpu", torch.float64), torch.tensor(_QUANTILES, dtype=torch.float64), dim=0)
    return [{"name": key, "q05": _finite_or_none(q[0, i]), "median": _finite_or_none(q[1, i]),
             "q95": _finite_or_none(q[2, i]), "assumed": key in assumed} for i, key in enumerate(keys)]


def _described(summary: list[dict]) -> str:
    def shown(value):
        return "-" if value is None else f"{value:.4g}"
    names = [entry["name"] + (" (assumed input)" if entry["assumed"] else "") for entry in summary]
    width = max((len(name) for name in names), default=0)
    rows = [f"  {name:<{width}s}  {shown(entry['q05'])} / {shown(entry['median'])} / {shown(entry['q95'])}"
            for name, entry in zip(names, summary)]
    return "\n".join(["[sets] posterior summary (5 % / median / 95 %):", *rows])


@public_entry
def infer_sets(cfg, posterior, experiment, recordings: Sequence[GivenRecording], *,
               frame_interval: "float | None" = None, n_samples: "int | None" = None, name: str = "", note: str = "",
               store=None, if_name_taken: str = "refuse"):
    """The posterior ``posterior`` (a ``LoadedSetPosterior``) drawn from given the bench ``recordings`` (each a
    ``GivenRecording``) made under ``experiment``'s conditions (the module's account), each that gives no frame
    interval of its own at ``frame_interval`` seconds (when not None): ``n_samples`` samples (``N_SAMPLES`` when None).
    The observation is written to ``store`` (the process's store when None), unnamed, and then the inference under
    ``name``, with ``note`` (``if_name_taken`` says what is done with a name another inference takes meanwhile), each
    record only once it is whole, so a stop between the two leaves the observation; returns the inference read back.

    Refused before anything is reduced: a number of samples below 1, under the number of samples; a name that is
    taken; a ``frame_interval`` that is not a finite number of seconds above 0 within ``INTERVAL_TOLERANCE`` of the
    experiment's, under the frame interval; and everything ``checked`` refuses. Refused once reduced, before anything
    is drawn or written: a recording that reduces to numbers that are not all finite, under the recording."""
    store = resolve_store(store)
    n = require_at_least("n_samples", N_SAMPLES if n_samples is None else n_samples, 1)
    store.assert_name_free("inference", name)
    check_if_name_taken(if_name_taken)
    observed = checked(cfg, posterior, experiment, recordings, frame_interval=frame_interval)
    log.info(f"[sets] {len(observed)} recording{'' if len(observed) == 1 else 's'} read with the posterior "
             f"'{_posterior_label(posterior)}', {n:,} samples to draw.")
    for one in observed:
        under = "spontaneous" if one.condition is None else f"under the condition {one.condition.name!r}"
        log.info(f"[sets] {one.label}: {under}, {one.frames:,} frames of {float(one.given.frame_interval):g} s "
                 f"({one.length:.6g} s).")
    batch, tags = observed_batch(cfg, posterior, experiment, observed)
    representation, readings = read(posterior, batch, tags, observed)
    samples = draws(cfg, posterior, representation, n)
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    summary = _summary(samples, keys, cfg.assumed_params)
    log.info(_described(summary))
    traces = [one.trace for one in observed]
    digest = recordings_digest(traces)
    (channel,) = experiment.channels
    with store.create("observation", cfg) as w:
        file_manager.atomic_torch_save({"recordings": traces}, w.payload(RECORDINGS_FILE))
        w.fingerprints["x_obs"] = digest
        w.body = {
            "mode": "sets",
            "conditioning": {"experiment": experiment.name, "frame_interval": experiment.frame_interval,
                             "channel": {"name": channel.name, "expr": channel.expr, "scale": channel.scale,
                                         "offset": channel.offset, "noise": channel.noise},
                             "width": posterior.encoder.width},
            "x_obs_digest": digest,
            "T_obs_cell": None,
            "n_obs": len(observed),
            "forcing_vals": None,
            "chi_obs_freqs": None,
            "source": {"kind": "experimental", "experiment": experiment.name,
                       "recordings": [{"path": one.file["path"], "sha256": one.file["sha256"],
                                       "condition": _condition_record(one.condition), "channel": channel.name,
                                       "frame_interval": float(one.given.frame_interval), "frames": one.frames,
                                       "length": one.length} for one in observed]},
        }
    observation = w.id
    results = {"posterior_summary": summary, "n_samples": n, "recordings": readings,
               "in_distribution_checked": posterior.spread is not None}
    with store.create("inference", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_torch_save(samples, w.payload("samples.pt"))
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = {"posterior": posterior.id, "observation": observation}
        w.fingerprints["x_obs"] = digest
        w.config.update({"n_samples": n})
        w.body = {"results": results}
    return store.load_inference(w.id)


# ── the observation read back ────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class SetRecording:
    """One recording of an observation of sets read back: ``trace``, its frames, (frames,) float64 on the processor;
    ``condition``, the condition it was recorded under (an ``experiments.Condition``), None for a spontaneous recording;
    ``frame_interval``, the seconds between its frames; ``frames`` and ``length``, its frames and its length in
    seconds; and ``path`` and ``sha256``, its file as the inference read it and the file's hash."""
    trace: torch.Tensor
    condition: "experiments.Condition | None"
    frame_interval: float
    frames: int
    length: float
    path: str
    sha256: str


@dataclass
class LoadedSetObservation(Loaded):
    """An observation of sets read back (``load_set_observation``): ``experiment``, the name of the experiment its
    recordings were recorded under; ``frame_interval``, that experiment's, in seconds; ``channel``, the channel recorded
    (an ``experiments.Channel``); ``recordings``, each a ``SetRecording``, in their order; and ``digest``, the digest
    over them (``recordings_digest``)."""
    experiment: str = ""
    frame_interval: float = 0.0
    channel: object = None
    recordings: tuple = ()
    digest: str = ""


def _condition_of(record) -> "experiments.Condition | None":
    """The condition a recording's record holds (``_condition_record``'s), its settings in the order its kind lists
    them; None for a spontaneous recording."""
    if record is None:
        return None
    components = []
    for one in record["components"]:
        settings = {key: float(one["settings"][key]) for key in experiments.SETTINGS[one["kind"]]}
        components.append(experiments.ComponentSpec(kind=one["kind"], entry_point=one["entry_point"], settings=settings,
                                                    sign=int(one["sign"])))
    return experiments.Condition(name=record["name"], components=tuple(components))


def load_set_observation(store, cfg, ref: str) -> LoadedSetObservation:
    """The observation of sets ``ref`` (a name or an id) of ``store``, read back for the configuration ``cfg`` (the
    module's account): refused under the observation for one that is not there, of another mode or another model, whose
    record lacks a part it reads, whose file of recordings cannot be read or does not hold the recordings its record
    describes, or whose recordings do not give its digest again."""
    try:
        m = store.get("observation", ref)
        sub = store.path("observation", ref)
    except StoreError as error:
        raise StoreError(str(error), field="observation") from None
    label = m.name or m.id

    def refuse(said: str):
        raise Refusal(f"Observation '{label}' {said}", field="observation")

    body = m.body
    if body.get("mode") != "sets":
        refuse(f"is a {str(body.get('mode')).upper()}-mode observation, not one of sets of recordings: it is read by "
               f"today's observation loader.")
    if m.config.get("model") != cfg.model:
        refuse(f"was recorded for the model {m.config.get('model')}, and this configuration is of {cfg.model}.")
    try:
        held, described = body["conditioning"], body["source"]["recordings"]
        channel = held["channel"]
        channel = experiments.Channel(name=channel["name"], expr=channel["expr"], scale=channel["scale"],
                                      offset=channel["offset"], noise=float(channel["noise"]))
        experiment, frame_interval, digest = held["experiment"], float(held["frame_interval"]), body["x_obs_digest"]
        records = [(one["path"], one["sha256"], _condition_of(one["condition"]), float(one["frame_interval"]),
                    int(one["frames"]), float(one["length"])) for one in described]
    except KeyError as missing:
        raise Refusal(f"Observation '{label}' has a record that lacks {missing.args[0]!r}, which every observation of "
                      f"sets holds: it was changed since it was written.", field="observation") from None
    try:
        traces = torch.load(str(sub / RECORDINGS_FILE), map_location="cpu", weights_only=True)["recordings"]
    except (OSError, RuntimeError, KeyError, TypeError, EOFError, ValueError) as error:
        raise Refusal(f"Observation '{label}' has a file of recordings, {RECORDINGS_FILE}, that cannot be read: "
                      f"{str(error).rstrip('.')}.", field="observation") from None
    frames = [int(trace.numel()) for trace in traces]
    if frames != [record[4] for record in records]:
        refuse(f"has a file of recordings, {RECORDINGS_FILE}, holding recordings of {frames} frames, and its record "
               f"describes recordings of {[record[4] for record in records]}: it was changed since it was written.")
    if recordings_digest(traces) != digest:
        refuse(f"has recordings that do not give its digest {digest} again: its file of recordings, {RECORDINGS_FILE}, "
               f"was changed since it was written.")
    recordings = tuple(SetRecording(trace=trace.detach().to("cpu", torch.float64).reshape(-1), condition=condition,
                                    frame_interval=interval, frames=count, length=length, path=path, sha256=sha256)
                       for trace, (path, sha256, condition, interval, count, length) in zip(traces, records))
    return LoadedSetObservation("observation", m.id, m.name, m, sub, experiment=experiment,
                                frame_interval=frame_interval, channel=channel, recordings=recordings, digest=digest)
