"""Inference from sets of recordings: bench recordings, each made under one of an experiment's conditions or under none,
read with a set posterior (core/SBI/set_records.py), and the posterior drawn from given them; the observation and the
inference written as records.

THE CHECKS (``checked``), made before anything is reduced, each refusal at one recording naming it by its place among
those given, from 1, and its file as given. First the model, one of one's own, compiled from its model file, under the
model. Then the experiment, under the experiment: of the configuration's model, its channels the posterior's training's,
as many and in their order, each recorded as the training recorded it (its name, its expression, its scale and its
offset; its measurement noise is the training's own and is not compared), at the posterior's frame interval. Then the
variables the recordings record (``refuse_subset``): every channel unless some are named, each named one a variable the
posterior was trained on, under the variables, and the subset one its training drew (``experiments.drawn_subsets``:
every variable its family keeps in every design among them), under the variables drawn. Then the recordings: at least
one, under the recordings; each given a frame interval, a finite number of seconds above 0 within
``INTERVAL_TOLERANCE`` of the posterior's training's, under the frame interval; each recorded under one of the experiment's
conditions or under none, and each condition one the family the posterior was trained on could draw (its count of
components, and each component's kind, entry point and settings), under the condition; the counts the family draws in a
set, the recordings in all, the spontaneous ones, the conditions and the recordings a condition, each from its fewest
to its most, under the recordings; and each file there, read as a trace of finite frames, under the recording, of a
column a variable recorded, in the experiment's order, under the columns (a ``.npy`` of one dimension, or a ``.csv``'s
last column, for one variable; a ``.npy`` of two, frames by variables, or a ``.csv``'s last columns, for several), of 4
frames or more, of 513 or more when the posterior reads the learned part, and as long as the family's recordings, its
two ends widened by the same ``INTERVAL_TOLERANCE``, under the length. ``check_described`` makes the same checks, in the
same order and under the same keys, of recordings described rather than recorded, a design's own
(core/SBI/set_calibration.py), their files left out. ``recording_read`` counts the frames of one file, and the columns
of a ``.csv`` beside them, by the same reading (``_trace_of``), for a front end that lists the files before any
inference is made of them. The run's line of a ``.csv`` says how many columns it holds and which were read as which
variable, since the last are read whatever the others hold.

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
call's graphed statistics give bit for bit. For a posterior of several variables a recording lies on the variables
axis of all its experiment's channels, each recorded variable's column at its channel's place and a variable not
recorded hidden by its design (its trace 0, and its numbers, offset and log scale 0 once reduced, as a training hides
one), its numbers laid out in the columns of the posterior's variables (``statistic_sets.columns_of``); a recording of a
posterior of one variable is reduced as it always was. The generic set's numbers of a recording are its own whatever the
recordings reduced beside it; the hand-made features, computed by their own code, are not: they depend on the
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
each part, and the numbers past the range with their values and the range, each, for a posterior of several
variables, with the variable or the pair of them it is of; the inference still runs. A posterior whose
training fitted no element spread checks the range alone, and says so. Nothing read moves the range. An averaged
posterior (core/SBI/set_average.py) reads each recording through every member, and a recording lies outside when any
member's reading says so. The flow is drawn
from given the representation, its draws put back from the z-scored coordinates the training drew in and through the
box's bijection, built with the posterior's own log box, into the physical parameters.

THE RECORDS. The observation (kind ``observation``, under the name given for it, else unnamed), its body's ``mode`` ``"sets"``, the mark of an
observation of this PRISM (core/artifacts/earlier.py); its ``conditioning`` the experiment's name, its frame interval, its
channels (``channels``, each a record), the variables its recordings record (``variables``, the same for each, in the
channels' order) and the representation's width; ``x_obs_digest`` (``recordings_digest``) over the recordings in their
order; ``n_obs`` the number of recordings; and ``source`` each recording's file (resolved) and its hash, its condition
(None for a spontaneous recording; else its name, and its components with their settings), its variables, its frame
interval, its frames and its length, and for a ``.csv`` the columns it held (``columns``), of which the last were read,
a key a record made before they were recorded does not hold; the recordings themselves, float64, in ``recordings.pt``,
each (frames,) for one variable and (frames, variables) for several, as their files hold them. The inference (kind
``inference``),
its parents the posterior and the observation: the samples, in ``samples.pt``, and ``results``, each parameter's 5 %, 50
% and 95 % quantiles, the number of samples, each recording's in-distribution reading (its distance and excursion with
their thresholds, each number past the range the training read with its set, its value and the range, and for a
posterior of several variables its variable, and whether it lies outside) and whether the recordings were read against
an element spread (``in_distribution_checked``);
``results.json`` is a copy of them to read.

THE OBSERVATION READ BACK (``load_set_observation``). An observation of sets is read back with its recordings, each
with its condition rebuilt from its record, its frame interval, its frames, its length and its file as the inference
read it; refused, under the observation, for one that is not there, of another mode or another model, whose record lacks
a part it reads, whose file of recordings cannot be read or does not hold the recordings its record describes, or whose
recordings do not give its digest again (``recordings_digest``). A record written before an observation held several
variables, its one channel under ``channel``, is read as recording that channel. Its channels are compared with a
posterior's where one reads it, as an inference compares an experiment's, and its variables as an inference's
(``recorded``, which checks it as an inference checks its recordings). An observation simulated from a known truth (``write_set_observation`` given it) holds that truth in its
source, of kind ``"simulated"``, its non-dimensional parameters under ``params`` and its dimensional ones under
``rescale``; a bench observation's source is of kind ``"experimental"``.

A CELL SIMULATED AT A DESIGN (``infer_cell_sets``). A cell file's values, read by ``cli.load_and_validate_gt``
and checked against the box, under the cell, are one truth, simulated once at the
recordings a design gives (``set_calibration.design_of``, every refusal of it under the design), on the card, as one
observation of a given truth (``set_calibration.simulated_truth``, its time scale held to the fine-step guard under the
cell, its keys and its starts drawn from the generator of the check ``CELL_CHECK`` at the seed given or drawn and
recorded), its design keeping the variables named (every channel unless some are; for a narrowed posterior its
round's). Its recordings, each of the
variables kept put back in its channel's units (``set_calibration.channel_recordings``), are recordings as an inference
is given them, at the design's frame interval, each named by its file in the observation's record,
``recording-<k>.npy`` (``recording_file_name``), the file an inference reads (``recording_file``): a recording that is
not finite is refused under the cell. They are then read and drawn from as an inference reads and draws from its
recordings, a recording that reduces to numbers not all finite refused under the cell, and written as an inference
writes them: the observation's record holds each recording's file beside its recordings, its source of kind
``"simulated"`` holds the truth (``params``, ``rescale``), the cell's file and its hash (``cell``), the design's name,
its text and the hash of it (``design``) and the seed (``seed``); the inference's results hold each parameter's truth
(``truth``) beside its quantiles. A narrowed posterior reads it as it reads recordings, its design under the design.
The observation's recordings are the inference's own, so an inference given its files reads what this one read.

A NARROWED POSTERIOR'S READING (``narrowed_reading``). A posterior a narrowing round trained (core/SBI/set_rounds.py)
was trained inside a region drawn around one observation, at that observation's design and, for a posterior of several
variables, with the variables that observation's recordings record in every row (``round_variables``). Recordings of
another design (another count of recordings, or a recording under another condition, its components set otherwise among
them, or of other frames, in their order) are refused whatever is accepted, naming the first recording that differs or
the count, and so are recordings of other variables than the round's, naming both (``refuse_another_design``);
recordings of the same design and variables whose digest is not the region's observation's are refused
under the consent to read another observation, naming both digests, and with that consent read, warned about, and the
consent recorded. The inference's results then hold, under ``accepted``, the consents the posterior was read under and
that one after them; an amortized posterior's results hold no ``accepted``.

Every knob is an argument; the store's records are the only files written. The command line's ``sets infer``
(core/tool/sets.py) reaches this module, its recordings and its cell at a design, ``sets sbc`` through the
calibration's checks of a design and its reading of the observations it simulates, and ``sets ppc`` through those and
the observation read back. The window's Inference step reaches it likewise, its recordings, its cell at a design and
the observation read back, its Checks step through the checks, and its Narrowing round step reading back the
observation a round is drawn around.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import logging
import math
import numbers
import pickle
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from core import drives, experiments, registry, rng
from core.artifacts import earlier, provenance
from core.artifacts.store import Loaded, StoreError, check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager, units
from core.refusals import Refusal, require_at_least
from core.runs import public_entry
from core.SBI import (design_draws, hybrid, recordings, reparam, set_fit_state, set_records, set_simulation,
                      statistic_sets)
from core.SBI.set_encoder import FEWEST_LEARNED_FRAMES
from core.SBI.set_simulation import SetBatch, SetGroup
from core.SBI.set_training import FEWEST_READ_FRAMES

log = logging.getLogger(__name__)

#: The samples drawn when no number is given.
N_SAMPLES = 1000
#: How far, relatively, a recording's frame interval may lie from the experiment's, and the ends of the family's
#: lengths widened by as much.
INTERVAL_TOLERANCE = experiments.INTERVAL_TOLERANCE
#: The observation's file of recordings.
RECORDINGS_FILE = "recordings.pt"
#: The check a cell simulated at a design draws its keys and its starts as (``set_calibration.check_seed``).
CELL_CHECK = "simulated cell"
#: The quantiles each parameter's summary reads.
_QUANTILES = (0.05, 0.5, 0.95)


@dataclass(frozen=True)
class GivenRecording:
    """A bench recording an inference is given: ``path``, its file, in each channel's units as the experiment records
    it, a column a variable recorded, in the experiment's order (for one variable a ``.npy`` of one dimension or a
    ``.csv`` whose last column is read; for several a ``.npy`` of frames by variables or a ``.csv`` whose last columns
    are read); ``condition``, the name of the
    experiment's condition it was recorded under, None for a spontaneous recording; and ``frame_interval``, the seconds
    between its frames, None when none was given, which the checks refuse."""
    path: str
    condition: "str | None"
    frame_interval: "float | None"


@dataclass(frozen=True, eq=False)
class Observed:
    """A recording checked (``checked``): ``given``, as it was given; ``label``, how a sentence names it, its place
    among those given, from 1, and its file as given; ``trace``, its frames, float64 on the processor, (frames,) for
    an observation of one variable and (frames, variables) for one of several, its variables in the experiment's order;
    ``condition``, the experiment's condition it was recorded under (an ``experiments.Condition``), None for a
    spontaneous recording; ``frames`` and ``length``, its frames and its length in seconds at its own frame interval;
    ``file``, its file resolved and its hash (``provenance.file_ref``); and ``columns``, the columns its ``.csv`` holds,
    of which the last were read, None for any other."""
    given: GivenRecording
    label: str
    trace: torch.Tensor
    condition: "experiments.Condition | None"
    frames: int
    length: float
    file: dict
    columns: "int | None" = None


# ── the checks ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _label(number: int, given: GivenRecording) -> str:
    return f"Recording {number} ('{given.path}')"


def _posterior_label(posterior) -> str:
    return posterior.name or posterior.id


def _counted(count: int, what: str) -> str:
    return f"{count:,} {what}" + ("" if count == 1 else "s")


def _names(channels) -> str:
    return ", ".join(channel.name for channel in channels)


def _refuse_another_experiment(cfg, posterior, experiment) -> None:
    """Refuse, under the experiment, an experiment that records otherwise than the posterior's training did: another
    model, another count of channels, a channel, in its order, recorded otherwise (``experiments.recorded_as``), or
    another frame interval (``experiments.same_interval``)."""
    trained = posterior.experiment
    label = _posterior_label(posterior)
    if str(experiment.model).lower() != str(cfg.model).lower():
        raise Refusal(f"The experiment '{experiment.name}' is of the model {experiment.model}, and this box is of "
                      f"{cfg.model}.", field="experiment")
    if len(experiment.channels) != len(trained.channels):
        raise Refusal(f"The experiment '{experiment.name}' records {_counted(len(experiment.channels), 'channel')} "
                      f"({_names(experiment.channels)}), and the posterior '{label}' was trained on "
                      f"{_counted(len(trained.channels), 'channel')} ({_names(trained.channels)}): a recording is read "
                      f"as the training's recordings were recorded.", field="experiment")
    for channel, held in zip(experiment.channels, trained.channels):
        if experiments.recorded_as(channel) != experiments.recorded_as(held):
            raise Refusal(f"The experiment '{experiment.name}' records the channel {channel.name} as "
                          f"{channel.expr!r} (scale {channel.scale}, offset {channel.offset}), and the posterior "
                          f"'{label}' was trained on the channel {held.name} recorded as {held.expr!r} (scale "
                          f"{held.scale}, offset {held.offset}): a recording is read as the training's recordings were "
                          f"recorded.", field="experiment")
    if not experiments.same_interval(experiment.frame_interval, trained.frame_interval):
        raise Refusal(f"The experiment '{experiment.name}' records at a frame interval of "
                      f"{experiment.frame_interval:g} s, and the posterior '{label}' was trained at a frame interval "
                      f"of {trained.frame_interval:g} s.", field="experiment")


def refuse_subset(posterior, experiment, variables) -> tuple[str, ...]:
    """The variables ``variables`` names, of ``experiment``'s channels, in the channels' order whatever the order given,
    every channel's for None (``experiments.subset_of``), checked for the set posterior ``posterior``: refused under
    the variables for a name that is no variable the posterior was trained on, naming it, a name given twice, none
    given, and the names given as one text; under the variables drawn for a subset its training never drew
    (``experiments.drawn_subsets`` of its family), naming the variable its family keeps in every design that the
    subset leaves out; and under the experiment for an experiment whose channels stand in another order than the
    posterior's, whose subsets are then read in an order its training never read them in. It is called once the
    experiment is checked against the posterior's (``check_described`` checks it first), which refuses such an
    experiment itself."""
    label = _posterior_label(posterior)
    trained = tuple(channel.name for channel in posterior.experiment.channels)
    if variables is not None and not isinstance(variables, str):
        for name in variables:
            if name not in trained:
                raise Refusal(f"The variable {name!r} is not one the posterior '{label}' was trained on: its "
                              f"variables are {', '.join(trained)}.", field="variables")
    try:
        subset = experiments.subset_of(experiment, variables)
    except ValueError as error:
        raise Refusal(str(error), field="variables") from None
    if subset not in experiments.drawn_subsets(replace(posterior.experiment, family=posterior.family)):
        # every subset that holds each variable kept at 1, in the channels' order, is drawn, so one that is not either
        # leaves out such a variable or is read from channels in another order than the posterior's
        keep = posterior.family.keep
        left_out = [name for name in trained if keep[name] >= 1.0 and name not in subset]
        if not left_out:
            raise Refusal(f"The experiment '{experiment.name}' records its variables in the order "
                          f"{_names(experiment.channels)}, and the posterior '{label}' was trained on them in the order "
                          f"{', '.join(trained)}: a recording is read as the training's recordings were recorded.",
                          field="experiment")
        left_out = left_out[0]
        raise Refusal(f"The variables {', '.join(subset)} leave out {left_out!r}, which the family the posterior "
                      f"'{label}' was trained on keeps in every design: its training never read a recording without "
                      f"it.", field="variables_drawn")
    return subset


def _refuse_an_interval(label: str, interval, posterior) -> None:
    """Refuse, under the frame interval, a recording's ``interval`` that is not one, or lies too far from that of the
    experiment the posterior was trained for."""
    if interval is None:
        raise Refusal(f"{label} was given no frame interval; the posterior '{_posterior_label(posterior)}' was trained at "
                      f"frames of {posterior.experiment.frame_interval:g} s.", field="recording_interval")
    if (isinstance(interval, bool) or not isinstance(interval, numbers.Real) or not math.isfinite(interval)
            or interval <= 0):
        raise Refusal(f"{label} was given a frame interval of {interval!r}; a frame interval is a finite number of "
                      f"seconds above 0.", field="recording_interval")
    off, trained = _off_the_trainings(interval, posterior)
    if off > INTERVAL_TOLERANCE:
        raise Refusal(f"{label} was recorded at frames of {float(interval):g} s, {100 * off:.3g} % from {trained}",
                      field="recording_interval")


def _off_the_trainings(interval, posterior) -> tuple[float, str]:
    """How far, relatively, the frame interval ``interval`` lies from that of the experiment the posterior was trained for,
    and that interval as a refusal of one too far ends. An experiment may itself lie within the tolerance of the
    training's, so a recording held to the experiment's could be read at frames twice as far from the training's."""
    trained = posterior.experiment.frame_interval
    return abs(float(interval) - trained) / trained, (
        f"the {trained:g} s the posterior '{_posterior_label(posterior)}' was trained at; a recording is read at frames "
        f"within {100 * INTERVAL_TOLERANCE:g} % of the training's.")


def _refuse_a_shared_interval(interval, posterior) -> None:
    """Refuse, under its own key, the frame interval ``interval`` given for the recordings that give none of their own,
    checked as a recording's is."""
    said = "The frame interval given for the recordings that give none of their own"
    if (isinstance(interval, bool) or not isinstance(interval, numbers.Real) or not math.isfinite(interval)
            or interval <= 0):
        raise Refusal(f"{said} is {interval!r}; a frame interval is a finite number of seconds above 0.",
                      field="frame_interval")
    off, trained = _off_the_trainings(interval, posterior)
    if off > INTERVAL_TOLERANCE:
        raise Refusal(f"{said} is {float(interval):g} s, {100 * off:.3g} % from {trained}", field="frame_interval")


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


def _columns_said(label: str, columns: int, count: int, names: Sequence[str]) -> Refusal:
    """The refusal, under the columns of a recording, of a file of ``columns`` columns for ``count`` variables, named
    when ``names`` gives them."""
    named = f" ({', '.join(names)})" if names else ""
    return Refusal(f"{label} holds {_counted(columns, 'column')}, and the observation records "
                   f"{_counted(count, 'variable')}{named}: a recording's file holds a column a "
                   f"variable, in the experiment's order (a .csv its last columns).", field="recording_columns")


def _first_line(path: Path) -> "str | None":
    """The first line of the ``.csv`` ``path`` that holds more than spaces and a remark, which ``#`` begins, the remark
    left out; None for a file that holds no such line."""
    with open(path, "rb") as file:
        for line in file:
            held = line.decode("utf-8-sig", errors="replace").split("#", 1)[0].strip()
            if held:
                return held
    return None


def _is_numbers(line: str) -> bool:
    """Whether every column of ``line``, a comma between two, is a number."""
    try:
        return bool([float(part) for part in line.split(",")])
    except ValueError:
        return False


def _columns_of_a_csv(path: Path, label: str) -> np.ndarray:
    """The columns the ``.csv`` ``path`` holds, (frames, columns). Refused, under the recording, for one that holds no
    line of numbers; a ValueError for one that cannot be read, which says that ``#`` begins a header line where its
    first line is no numbers."""
    first = _first_line(path)
    if first is None:
        raise Refusal(f"{label} is empty: it holds no line of numbers.", field="recording")
    try:
        return np.loadtxt(str(path), delimiter=",", ndmin=2)
    except ValueError as error:
        if _is_numbers(first):
            raise
        raise ValueError(f"{str(error).rstrip('.')}. Its first line is not numbers: a header line begins with "
                         f"#") from None


def _frames_of(path: Path, label: str, count: int, names: Sequence[str]) -> "tuple[np.ndarray, int | None]":
    """The frames the file ``path`` holds for ``count`` variables: for one variable a ``.npy`` of one dimension (its
    lengths of 1 squeezed out) or a ``.csv``'s last column, (frames,); for several a ``.npy`` of two, (frames,
    variables), or a ``.csv``'s last columns, as many as the variables. Beside them the columns a ``.csv`` holds, the
    ones before the last passed over included; None for a ``.npy``, which holds the variables' and no other. A
    ValueError for a file that cannot be read as a trace; the refusal under the recording for an empty ``.csv``
    (``_columns_of_a_csv``), and under the columns for a file of another count of columns (``_columns_said``)."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        held = np.load(str(path))
        if held.ndim != 1:
            held = held.squeeze()
        columns = 1 if held.ndim == 1 else int(held.shape[1]) if held.ndim == 2 else None
        if columns is None:
            raise ValueError(f"Expected 1D array in {path}, got shape {held.shape}" if count == 1 else
                             f"Expected an array of frames by variables in {path}, got shape {held.shape}")
        if columns != count:
            raise _columns_said(label, columns, count, names)
        return held, None
    if suffix == ".csv":
        held = _columns_of_a_csv(path, label)
        columns = int(held.shape[1])
        if columns < count:
            raise _columns_said(label, columns, count, names)
        return (held[:, -1] if count == 1 else held[:, -count:]), columns
    raise ValueError(f"Unsupported file extension '{suffix}'. Use .npy or .csv.")


def _trace_of(path: Path, label: str, count: int, names: Sequence[str] = ()) -> "tuple[torch.Tensor, int | None]":
    """The trace the file ``path`` holds for ``count`` variables, float64 on the processor, (frames,) for one variable
    and (frames, variables) for several, and the columns a ``.csv`` holds, None for a ``.npy`` (``_frames_of``): the one
    reading of a recording's file. Refused, under the recording, for a file that is not there or cannot be read as a
    trace, and under the columns for one of another count of columns, ``label`` naming it and ``names`` the variables,
    when they are given."""
    if not path.is_file():
        raise Refusal(f"{label} was not found: no file is there.", field="recording")
    what = "one trace" if count == 1 else f"a trace of {count} columns"
    try:
        frames, columns = _frames_of(path, label, count, names)
        trace = torch.tensor(frames, dtype=torch.float64)
    except Refusal:
        raise
    except Exception as error:               # noqa: BLE001 -- what a file that is no trace raises is said in its words
        raise Refusal(f"{label} could not be read as {what}: {str(error).rstrip('.')}.", field="recording") from None
    return (trace.reshape(-1) if count == 1 else trace), columns


def recording_read(path, variables: int) -> "tuple[int, int | None]":
    """What one reading of the recording's file ``path`` gives, read as an inference reads it for an observation of
    ``variables`` variables (``_trace_of``): its frames and, for a ``.csv``, the columns it holds, of which the last
    were read, as many as the variables; None for a ``.npy``, which holds no column but the variables'. Refused in the
    same words, the file named as given and the variables by their count. It counts alone: whether every frame is a
    finite number is the inference's to check."""
    trace, columns = _trace_of(Path(path), f"'{path}'", int(variables))
    return int(trace.shape[0]), columns


def _read_one(label: str, given: GivenRecording, subset: Sequence[str]) -> "tuple[torch.Tensor, dict, int | None]":
    """The frames of the recording ``given`` of the variables ``subset`` (``_trace_of``, which refuses a file that is
    not there, that cannot be read as a trace, or of a count of columns that is not its variables'), its file's
    reference, and the columns a ``.csv`` holds (None for a ``.npy``); refused, under the recording, for one that holds
    a frame that is not a finite number."""
    path = Path(given.path)
    trace, columns = _trace_of(path, label, len(subset), subset)
    finite = torch.isfinite(trace)
    if not bool(finite.all()):
        first = int(torch.nonzero(~finite)[0, 0])
        raise Refusal(f"{label} holds frames that are not finite numbers, the first at frame {first:,} of "
                      f"{int(trace.shape[0]):,}.", field="recording")
    return trace, provenance.file_ref(path), columns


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
        _refuse_an_interval(label, one.frame_interval, posterior)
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
                    frames: Sequence[int], *, variables=None) -> list[float]:
    """The recordings ``given``, named by ``labels``, of ``frames`` frames each, recording the variables ``variables``
    names (every channel of ``experiment``'s for None), checked for the set posterior ``posterior`` and the experiment
    ``experiment`` as ``checked`` checks the recordings it is given, in its order and under its keys, but for their
    files, which are not read: recordings described, not recorded, as a design's are (core/SBI/set_calibration.py).
    Each one's length in seconds, in the order given."""
    _refuse_a_model_not_ones_own(cfg)
    _refuse_another_experiment(cfg, posterior, experiment)
    refuse_subset(posterior, experiment, variables)
    given, labels = list(given), list(labels)
    if not given:
        raise Refusal("A check of recordings reads at least one recording; none was given.", field="recordings")
    _refuse_the_conditions(labels, given, posterior, experiment)
    return [_refuse_a_length(label, int(count), one.frame_interval, posterior)
            for label, one, count in zip(labels, given, frames)]


def checked(cfg, posterior, experiment, given: Sequence[GivenRecording], *,
            frame_interval: "float | None" = None, variables=None) -> list[Observed]:
    """The recordings ``given`` checked for the set posterior ``posterior`` (a ``LoadedSetPosterior``) and the
    experiment ``experiment`` they were recorded under, each recording the variables ``variables`` names (every channel
    for None), and read (the module's account): each an ``Observed``, in the order given, a recording that gives no
    frame interval of its own given ``frame_interval`` (when not None). Every refusal is made before anything is
    reduced."""
    _refuse_a_model_not_ones_own(cfg)
    _refuse_another_experiment(cfg, posterior, experiment)
    subset = refuse_subset(posterior, experiment, variables)
    given = list(given)
    if frame_interval is not None:
        _refuse_a_shared_interval(frame_interval, posterior)
        given = [one if one.frame_interval is not None else replace(one, frame_interval=float(frame_interval))
                 for one in given]
    if not given:
        raise Refusal("An inference reads at least one recording; none was given.", field="recordings")
    labels = [_label(number, one) for number, one in enumerate(given, start=1)]
    conditions = _refuse_the_conditions(labels, given, posterior, experiment)
    observed = []
    for label, one in zip(labels, given):
        trace, file, columns = _read_one(label, one, subset)
        frames = int(trace.shape[0])
        length = _refuse_a_length(label, frames, one.frame_interval, posterior)
        observed.append(Observed(given=one, label=label, trace=trace,
                                 condition=None if one.condition is None else conditions[one.condition],
                                 frames=frames, length=length, file=file, columns=columns))
    return observed


# ── the reduction ────────────────────────────────────────────────────────────────────────────────────────────────────
def _joined(parts: list[SetGroup]) -> SetGroup:
    """Groups of one length joined into one, its recordings in their slots' order."""
    if len(parts) == 1:
        return parts[0]
    slot = torch.cat([part.slot for part in parts])
    order = torch.argsort(slot)
    fields = {name: torch.cat([getattr(part, name) for part in parts])[order]
              for name in set_simulation.GROUP_FIELDS if name != "slot"}
    return SetGroup(frames=parts[0].frames, slot=slot[order], **fields)


@torch.no_grad()
def observed_batch(cfg, posterior, experiment, observed: Sequence[Observed], *,
                   variables=None) -> tuple[SetBatch, torch.Tensor]:
    """The recordings ``observed`` (``checked``'s, of the variables ``variables`` names, every channel for None)
    reduced together, as the module's account says, on the encoder's device: their batch, of one row, and its tags
    (``design_draws.tag_features``), on the processor."""
    family = posterior.family
    subset = refuse_subset(posterior, experiment, variables)
    names = tuple(channel.name for channel in experiment.channels)
    designs = design_draws.designs_of(replace(experiment, family=family),
                                      [(None if one.condition is None else one.condition.name, one.frames)
                                       for one in observed], variables=subset)
    tags = design_draws.tag_features(designs, family)
    device = hybrid.device_of(posterior.encoder)
    s_to_cell = units.to_cell(1.0, "s", cfg.units_dict)
    tones = designs.tones()[0]
    tones[:, :, 0] = tones[:, :, 0] / s_to_cell
    compiled = registry.get(cfg.model).compiled
    at = [compiled.entry_names.index(name) for name in family.entry_points]
    reference = set_simulation.reference_amplitudes(family)
    if len(names) == 1:
        columns, statistics = None, functools.partial(statistic_sets.compute, posterior.sets)
    else:
        columns = statistic_sets.columns_of(posterior.sets, names)
        statistics = functools.partial(statistic_sets.compute, columns.chosen)
    places = [names.index(name) for name in subset]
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
            if columns is None:
                # Each recording's trace on the variables axis, its one variable, which its design keeps.
                traces = torch.stack([observed[slot].trace for slot in slots]).to(device=device, dtype=torch.float32)
                traces = traces[:, None, :]
            else:
                # Each recording's columns at their channels' places on the variables axis, a variable it does not
                # record 0, which its design hides.
                traces = torch.zeros((len(slots), len(names), frames), dtype=torch.float32, device=device)
                for i, slot in enumerate(slots):
                    held = observed[slot].trace.reshape(frames, len(subset))
                    traces[i, places] = held.T.to(device=device, dtype=torch.float32)
            parts.append(set_simulation.reduce_group(
                traces, torch.stack([tracks[slot] for slot in slots]).to(device), tones[slots].to(device),
                kept=designs.kept[[0] * len(slots)].to(device),
                rows=torch.zeros(len(slots), dtype=torch.int64, device=device),
                slots=torch.tensor(slots, dtype=torch.int64, device=device), frame_interval=interval * s_to_cell,
                statistics=statistics, columns=columns))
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
    number's, ``offset`` or ``log_scale`` (or ``presence``, a variable's presence flag); ``set``, the name of the
    statistic set it is of, None for the offset, the log scale and the presence flag; ``value``, the recording's;
    ``lo`` and ``hi``, the least and the largest the training read, both None where it read none; and ``variable``,
    for a posterior of several variables, the variable it is of, or the pair (``<first>-<second>``) a number of a set
    of pairs is of, None for a posterior of one."""
    name: str
    set: "str | None"
    value: float
    lo: "float | None"
    hi: "float | None"
    variable: "str | None" = None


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


def _inputs_named(posterior) -> list[tuple]:
    """Each input the posterior's encoder reads, in its order, by its name, its statistic set (None for the offset, the
    log scale and a presence flag) and the variable or the pair it is of (None for a posterior of one variable): the
    numbers, then each variable's offset, then each one's log scale."""
    experiment = getattr(posterior, "experiment", None)
    variables = () if experiment is None else tuple(channel.name for channel in experiment.channels)
    if len(variables) <= 1:
        names = [(name, chosen.set.name, None) for chosen in posterior.sets for name in chosen.names]
        return names + [("offset", None, None), ("log_scale", None, None)]
    columns = statistic_sets.columns_of(posterior.sets, variables)
    names = [(name, chosen.set.name, variable)
             for variable in variables for chosen in columns.chosen for name in chosen.names]
    names += [(name, chosen.set.name, f"{variables[first]}-{variables[second]}")
              for first, second in statistic_sets.pairs_of(variables) for chosen in columns.pairs
              for name in chosen.names]
    names += [("presence", None, variable) for variable in variables]
    return (names + [("offset", None, variable) for variable in variables]
            + [("log_scale", None, variable) for variable in variables])


@torch.no_grad()
def in_distribution(posterior, batch: SetBatch, tags: torch.Tensor) -> "list[Reading]":
    """Each recording of ``batch`` (a ``SetBatch``, its designs' tags ``tags``) read against what the posterior
    ``posterior`` was trained on, in the batch's order, its groups' recordings in theirs: a ``Reading`` of three parts,
    its element's squared distance and its numbers' excursion past the scaling's range, each against the element
    spread's threshold (``hybrid.distances``, ``hybrid.excursions``; neither for a posterior that holds no element
    spread), and each of its numbers, its offset and its log scale past the range the training read, by any amount,
    raw, as the scaling's clip reads them (``SetEncoder.range_read``: a number whose flag is 0 is not read). Reads the
    posterior and moves nothing it holds. An averaged posterior (core/SBI/set_average.py) is read member by member,
    and each recording keeps the first member's reading that lies outside, else the first member's: it lies outside
    when any member's reading says so."""
    members = getattr(posterior, "members", ())
    if members:
        each = [in_distribution(member, batch, tags) for member in members]
        return [next((reading for reading in readings if reading.outside), readings[0]) for readings in zip(*each)]
    encoder, spread = posterior.encoder, posterior.spread
    names = _inputs_named(posterior)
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
                                         hi=_finite_or_none(ends[column][1]), variable=names[column][2])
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
    if past.variable is not None:
        what += f" of {past.variable}"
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
            # the variable a number is of, for a posterior of several variables alone
            "past_range": [{"name": past.name, "set": past.set, "value": past.value, "lo": past.lo, "hi": past.hi,
                            **({} if past.variable is None else {"variable": past.variable})}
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
    recording's number of frames, eight bytes little-endian, then, for a recording of several variables, (frames,
    variables), its number of variables, eight bytes too, then its frames' float64 bytes, a frame's variables
    together."""
    digest = hashlib.sha256()
    for trace in traces:
        held = trace.detach().to("cpu", torch.float64).contiguous()
        if held.dim() == 2:
            digest.update(int(held.shape[0]).to_bytes(8, "little"))
            digest.update(int(held.shape[1]).to_bytes(8, "little"))
            digest.update(held.numpy().tobytes())
            continue
        frames = held.reshape(-1)
        digest.update(int(frames.numel()).to_bytes(8, "little"))
        digest.update(frames.numpy().tobytes())
    return digest.hexdigest()[:16]


def condition_record(condition) -> "dict | None":
    """The record of a recording's ``condition`` (an ``experiments.Condition``), as an observation's record and a
    narrowed posterior's region hold it: its name and its components, each with its kind, its entry point, its settings
    and its sign; None for a spontaneous recording."""
    if condition is None:
        return None
    return {"name": condition.name,
            "components": [{"kind": component.kind, "entry_point": component.entry_point,
                            "settings": {key: float(value) for key, value in component.settings.items()},
                            "sign": int(component.sign)} for component in condition.components]}


def recording_file_name(number: int) -> str:
    """The name of the file of a simulated cell's recording ``number``, from 1, in its observation's record."""
    return f"recording-{int(number)}.npy"


def recording_file(trace: torch.Tensor) -> bytes:
    """The recording ``trace`` as the file an inference reads, float64, each variable in its channel's units: a ``.npy``
    of one dimension for a recording of one variable, and of (frames, variables) for one of several, (frames,
    variables)."""
    held = io.BytesIO()
    frames = trace.detach().to("cpu", torch.float64)
    np.save(held, (frames.contiguous() if frames.dim() == 2 else frames.reshape(-1)).numpy())
    return held.getvalue()


def _channel_record(channel) -> dict:
    return {"name": channel.name, "expr": channel.expr, "scale": channel.scale, "offset": channel.offset,
            "noise": channel.noise}


def write_set_observation(store, cfg, experiment, observed: Sequence[Observed], *, width: int, variables=None,
                          truth: "torch.Tensor | None" = None, name: str = "",
                          if_name_taken: str = "refuse", own_files: bool = False, cell: "dict | None" = None,
                          design: "dict | None" = None, seed: "int | None" = None) -> str:
    """Write the observation of the recordings ``observed`` (``checked``'s, or recordings simulated as they would be),
    made under ``experiment``, each recording the variables ``variables`` names (every channel for None,
    ``experiments.subset_of``), read into a representation of ``width``, to ``store`` (the module's account), under
    ``name`` (unnamed when blank; ``if_name_taken`` says what is done with a name another observation holds); with
    ``truth``, the parameters they were simulated from in the box's order, its source is ``"simulated"`` and holds
    them, its non-dimensional parameters under ``params`` and its dimensional ones under ``rescale``, by name. With
    ``own_files``, each recording is a file of the record too, ``recording_file_name``'s, holding ``recording_file``'s
    bytes, and its source names that file and its hash; ``cell``, ``design`` and ``seed``, what a cell simulated at a
    design was simulated from (the cell's file and its hash, the design's name, its text and the hash of it, the seed),
    are held in the source under those keys when given. Returns its id. A ValueError, a caller's mistake, before
    anything is written, for a recording whose trace is not of its variables' columns: (frames,) for one variable,
    (frames, variables) for several."""
    subset = list(experiments.subset_of(experiment, variables))
    for one in observed:
        trace = one.trace
        if not (trace.dim() == 1 if len(subset) == 1 else trace.dim() == 2 and int(trace.shape[1]) == len(subset)):
            raise ValueError(f"{one.label} is a trace of {tuple(trace.shape)}, and the observation records "
                             f"{_counted(len(subset), 'variable')} ({', '.join(subset)}): a recording of one variable "
                             f"is (frames,), one of several (frames, variables), in the experiment's order.")
    traces = [one.trace for one in observed]
    digest = recordings_digest(traces)
    files = ([(recording_file_name(number), recording_file(one.trace)) for number, one in enumerate(observed, start=1)]
             if own_files else [])
    references = ([{"path": file_name, "sha256": hashlib.sha256(data).hexdigest()} for file_name, data in files]
                  if own_files else [one.file for one in observed])
    source = {"kind": "experimental" if truth is None else "simulated", "experiment": experiment.name,
              "recordings": [{"path": reference["path"], "sha256": reference["sha256"],
                              "condition": condition_record(one.condition), "variables": list(subset),
                              "frame_interval": float(one.given.frame_interval), "frames": one.frames,
                              "length": one.length, **({} if one.columns is None else {"columns": int(one.columns)})}
                             for one, reference in zip(observed, references)]}
    if truth is not None:
        values = [float(value) for value in truth.detach().to("cpu", torch.float64).reshape(-1).tolist()]
        names = list(cfg.params_dict)
        source["params"] = dict(zip(names, values[:len(names)]))
        source["rescale"] = dict(zip(list(cfg.rescale_params), values[len(names):]))
    for key, value in (("cell", cell), ("design", design), ("seed", None if seed is None else int(seed))):
        if value is not None:
            source[key] = value
    with store.create("observation", cfg, name=name, if_name_taken=if_name_taken) as w:
        file_manager.atomic_torch_save({"recordings": traces}, w.payload(RECORDINGS_FILE))
        # Each file is a payload of the record, which is whole only once its manifest, written last, is there.
        for file_name, data in files:
            w.payload(file_name).write_bytes(data)
        w.fingerprints["x_obs"] = digest
        w.body = {
            "mode": "sets",
            "conditioning": {"experiment": experiment.name, "frame_interval": experiment.frame_interval,
                             "channels": [_channel_record(channel) for channel in experiment.channels],
                             "variables": subset, "width": int(width)},
            "x_obs_digest": digest,
            "T_obs_cell": None,
            "n_obs": len(observed),
            "forcing_vals": None,
            "chi_obs_freqs": None,
            "source": source,
        }
    return w.id


# ── a narrowed posterior's reading ───────────────────────────────────────────────────────────────────────────────────
def narrowed_region(posterior):
    """The region a narrowed set posterior's round drew its rows inside (``set_rounds.SetRegion``), None for an
    amortized posterior."""
    return getattr(posterior, "region", None)


def round_variables(posterior) -> "tuple[str, ...] | None":
    """The variables the recordings a narrowed set posterior's round was trained on record, in its experiment's order:
    those its region names, or every one of the posterior's for a region that names none, as one of a posterior of one
    variable names none. None for an amortized posterior, whose training drew its variables design by design."""
    region = narrowed_region(posterior)
    if region is None:
        return None
    return (tuple(getattr(region, "variables", None) or ())
            or tuple(channel.name for channel in posterior.experiment.channels))


def subsets_read(posterior) -> tuple[tuple[str, ...], ...]:
    """Every subset of its variables the set posterior ``posterior`` reads recordings of: each its family draws, the
    whole set first (``experiments.drawn_subsets``); for a narrowed posterior its round's alone
    (``round_variables``)."""
    held = round_variables(posterior)
    if held is not None:
        return (held,)
    return experiments.drawn_subsets(replace(posterior.experiment, family=posterior.family))


def variables_asked(posterior, variables) -> "Sequence[str] | None":
    """The variables a check simulated for the set posterior ``posterior`` keeps, given those named, ``variables``: as
    named; and with none named (None), its round's for a narrowed posterior of several variables, since its rows held no
    others, else None, every variable's."""
    if variables is not None:
        return variables
    held = round_variables(posterior)
    return None if held is None or len(posterior.experiment.channels) == 1 else held


def variables_said(names: Sequence[str]) -> str:
    """What recordings record, in words: "x alone", "x and p", "x, p and q"."""
    names = [str(name) for name in names]
    return f"{names[0]} alone" if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def slots_of(observed: Sequence) -> list[dict]:
    """The design of the recordings ``observed`` (each with its ``condition`` and its ``frames``), in their order, as a
    narrowed posterior's region holds its round's: each recording's condition record (``condition_record``) and its
    frames."""
    return [{"condition": condition_record(one.condition), "frames": int(one.frames)} for one in observed]


def _slot_said(slot: dict, other: "dict | None" = None) -> str:
    held = slot["condition"]
    if held is None:
        what = "spontaneous"
    else:
        what = f"under the condition {held['name']!r}"
        if other is not None and other["condition"] is not None and other["condition"]["name"] == held["name"] \
                and other["condition"] != held:
            what += " as its components are set there"
    return f"{what}, of {int(slot['frames']):,} frames"


def refuse_other_variables(posterior, variables: Sequence[str], *, field: str) -> None:
    """Refuse, under ``field``, recordings of the variables ``variables`` (in the experiment's order) for a narrowed
    posterior whose round was trained on recordings of others (``round_variables``), naming both. Nothing for an
    amortized posterior, nor for one of one variable, whose recordings can record no other."""
    held = round_variables(posterior)
    if held is None or len(posterior.experiment.channels) == 1 or tuple(variables) == held:
        return
    raise Refusal(f"The posterior '{_posterior_label(posterior)}' was narrowed around an observation that records "
                  f"{variables_said(held)}, and the recordings given record {variables_said(variables)}: a narrowed "
                  f"posterior reads recordings of the variables its round was trained on alone.", field=field)


def refuse_another_design(posterior, slots: Sequence[dict], labels: Sequence[str], *, field: str,
                          variables: Sequence[str], variables_field: "str | None" = None) -> None:
    """Refuse, under ``field``, recordings of another design (``slots``, ``slots_of``'s, each named by ``labels``) than
    the one the narrowed posterior ``posterior``'s round was trained at: another count of recordings, or a recording,
    the first that differs, under another condition (its components set otherwise among them) or of other frames, in
    their order; or of other variables than its round's, ``variables`` those they record
    (``refuse_other_variables``), under ``variables_field`` where a caller names them apart from the design, ``field``
    for None. Nothing for an amortized posterior."""
    region = narrowed_region(posterior)
    if region is None:
        return
    held, slots, label = list(region.design), list(slots), _posterior_label(posterior)
    alone = "a narrowed posterior reads recordings of the design its round was trained at alone"
    if len(slots) != len(held):
        given = f"{len(slots)} recording{'' if len(slots) == 1 else 's'} {'is' if len(slots) == 1 else 'are'} given"
        raise Refusal(f"The posterior '{label}' was narrowed around an observation of {len(held)} recording"
                      f"{'' if len(held) == 1 else 's'}, and {given}: {alone}, each recording in its place.",
                      field=field)
    for number, (text, slot, kept) in enumerate(zip(labels, slots, held), start=1):
        if slot != kept:
            raise Refusal(f"{text} is {_slot_said(slot, kept)}, and the posterior '{label}' was narrowed at a design "
                          f"whose recording {number} is {_slot_said(kept, slot)}: {alone}, each recording under its "
                          f"condition and of its frames, in its order.", field=field)
    refuse_other_variables(posterior, variables, field=variables_field or field)


def accepted_of(posterior) -> list:
    """The consents the set posterior ``posterior`` was read under (``set_records.load_set_posterior``): none for an
    amortized posterior, the consent to read a narrowed one for a narrowed one."""
    return list(getattr(posterior, "accepted", None) or [])


def narrowed_reading(posterior, slots: Sequence[dict], labels: Sequence[str], digest: str, accept, *,
                     design_field: str, variables: Sequence[str],
                     variables_field: "str | None" = None) -> "list | None":
    """The consents a narrowed posterior's reading of recordings (``slots``, named by ``labels``, of the digest
    ``digest``, recording ``variables``) records, None for an amortized posterior: recordings of another design refused
    under ``design_field``, and of other variables than its round's under ``variables_field``, or ``design_field`` for
    None, whatever is accepted (``refuse_another_design``); recordings of another digest than the observation the region was
    drawn around refused under the consent to read another observation, unless ``accept`` (an ``Accept``) gives it, and
    then read, warned about and that consent recorded after the posterior's own."""
    region = narrowed_region(posterior)
    if region is None:
        return None
    refuse_another_design(posterior, slots, labels, field=design_field, variables=variables,
                          variables_field=variables_field)
    accepted = accepted_of(posterior)
    if digest == region.observation_digest:
        return accepted
    label = _posterior_label(posterior)
    if accept is None or not accept.other_observation:
        raise Refusal(f"The posterior '{label}' was narrowed around the observation of digest "
                      f"{region.observation_digest}, and the recordings given have the digest {digest}: its round was "
                      f"trained inside the region drawn around that observation alone, and it reads another only with "
                      f"the consent to read another observation.", field="accept_other_observation")
    log.warning(f"[sets] the posterior '{label}' was narrowed around the observation of digest "
                f"{region.observation_digest}, and reads recordings of the digest {digest} with the consent to read "
                f"another observation: its samples hold only as far as these recordings' posterior lies inside the "
                f"region drawn around the other.")
    return accepted + ["other_observation"]


def recorded(cfg, posterior, observation) -> tuple:
    """The recorded ``observation`` (a ``LoadedSetObservation``) checked against the set posterior as an inference
    checks its recordings (``check_described``), its channels and the variables it records among them: the experiment
    it stands for and its recordings as ``Observed``. Every refusal under the observation, a model that is not one of
    one's own under the model."""
    label = observation.name or observation.id
    conditions = {}
    for one in observation.recordings:
        if one.condition is not None:
            conditions.setdefault(one.condition.name, one.condition)
    channels = tuple(observation.channels) or (observation.channel,)
    experiment = replace(posterior.experiment, name=observation.experiment, frame_interval=observation.frame_interval,
                         channels=channels, conditions=tuple(conditions.values()),
                         recordings=tuple(experiments.Recording(None if one.condition is None else one.condition.name,
                                                                one.length) for one in observation.recordings))
    given = [GivenRecording(one.path, None if one.condition is None else one.condition.name, one.frame_interval)
             for one in observation.recordings]
    labels = [f"Recording {number} ('{one.path}')" for number, one in enumerate(given, start=1)]
    try:
        check_described(cfg, posterior, experiment, given, labels, [one.frames for one in observation.recordings],
                        variables=list(observation.variables) or None)
    except Refusal as error:
        if error.field == "model":
            raise
        raise Refusal(f"The observation '{label}' cannot be checked with this posterior: {error}",
                      field="observation") from None
    observed = [Observed(given=one, label=text, trace=recording.trace, condition=recording.condition,
                         frames=recording.frames, length=recording.length,
                         file={"path": recording.path, "sha256": recording.sha256})
                for one, text, recording in zip(given, labels, observation.recordings)]
    return experiment, observed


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
            + (f"  (truth {shown(entry['truth'])})" if "truth" in entry else "")
            for name, entry in zip(names, summary)]
    return "\n".join(["[sets] posterior summary (5 % / median / 95 %):", *rows])


def _drawn(cfg, posterior, experiment, observed: Sequence[Observed], n: int,
           truth: "torch.Tensor | None" = None, *, variables=None) -> tuple:
    """The recordings ``observed``, of the variables ``variables`` names, reduced (``observed_batch``), read (``read``)
    and drawn from ``n`` times (``draws``): the samples, each parameter's summary, its truth beside it when ``truth`` is
    given, logged, and each recording's in-distribution reading."""
    batch, tags = observed_batch(cfg, posterior, experiment, observed, variables=variables)
    representation, readings = read(posterior, batch, tags, observed)
    samples = draws(cfg, posterior, representation, n)
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    summary = _summary(samples, keys, cfg.assumed_params)
    if truth is not None:
        for entry, value in zip(summary, truth.detach().to("cpu", torch.float64).reshape(-1).tolist()):
            entry["truth"] = float(value)
    log.info(_described(summary))
    return samples, summary, readings


def _inference_written(store, cfg, posterior, experiment, observed: Sequence[Observed], drawn: tuple, n: int,
                       accepted, *, name: str, note: str, observation_name: str, if_name_taken: str,
                       **observation) -> object:
    """The observation of the recordings ``observed`` written (``write_set_observation``, given ``observation``'s
    keywords), a name taken meanwhile under the observation's name, and then the inference of ``drawn`` (``_drawn``'s)
    written, each record only once it is whole; the inference read back."""
    samples, summary, readings = drawn
    digest = recordings_digest([one.trace for one in observed])
    try:
        written = write_set_observation(store, cfg, experiment, observed, width=posterior.encoder.width,
                                        name=observation_name, if_name_taken=if_name_taken, **observation)
    except Refusal as error:
        if error.field != "name":
            raise
        raise Refusal(str(error), field="observation_name") from None
    results = {"posterior_summary": summary, "n_samples": n, "recordings": readings,
               "in_distribution_checked": posterior.spread is not None}
    if accepted is not None:
        results["accepted"] = accepted
    with store.create("inference", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_torch_save(samples, w.payload("samples.pt"))
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = {"posterior": posterior.id, "observation": written}
        w.fingerprints["x_obs"] = digest
        w.config.update({"n_samples": n})
        w.body = {"results": results}
    return store.load_inference(w.id)


def _free_names(store, name: str, observation_name: str, if_name_taken: str) -> None:
    """Refuse the inference's name taken, under the name; the observation's taken or no name, under the observation's
    name; and an ``if_name_taken`` that is neither answer."""
    store.assert_name_free("inference", name)
    try:
        store.assert_name_free("observation", observation_name)
    except Refusal as error:
        raise Refusal(str(error), field="observation_name") from None
    check_if_name_taken(if_name_taken)


@public_entry
def infer_sets(cfg, posterior, experiment, recordings: Sequence[GivenRecording], *, variables=None,
               frame_interval: "float | None" = None, n_samples: "int | None" = None, name: str = "", note: str = "",
               observation_name: str = "", store=None, if_name_taken: str = "refuse", accept=None):
    """The posterior ``posterior`` (a ``LoadedSetPosterior``) drawn from given the bench ``recordings`` (each a
    ``GivenRecording``) made under ``experiment``'s conditions (the module's account), each recording the variables
    ``variables`` names (every channel of the experiment's for None; ``refuse_subset``), each that gives no frame
    interval of its own at ``frame_interval`` seconds (when not None): ``n_samples`` samples (``N_SAMPLES`` when None).
    The observation is written to ``store`` (the process's store when None) under ``observation_name`` (unnamed when
    blank), and then the inference under ``name``, with ``note`` (``if_name_taken`` says what is done with a name
    another observation or inference takes meanwhile: refused, or the record written unnamed), each record only once
    it is whole, so a stop between the two leaves the observation; returns the inference read back.
    A narrowed posterior's reading records, in its results' ``accepted``, the consents it was read under, the one
    ``accept`` (an ``Accept``) gives to read another observation after them when it is used (``narrowed_reading``).

    Refused before anything is reduced: a number of samples below 1, under the number of samples; a name that is
    taken; an observation's name that is taken or no name, under the observation's name, before any recording is read;
    a ``frame_interval`` that is not a finite number of seconds above 0 within ``INTERVAL_TOLERANCE`` of the
    training's, under the frame interval; everything ``checked`` refuses; and, for a narrowed posterior, recordings
    of another design or of other variables than its round's, under the recordings, and of another digest than its
    region's observation
    without the consent to read another observation, under that consent. Refused once reduced, before anything is
    drawn or written: a recording that reduces to numbers that are not all finite, under the recording."""
    store = resolve_store(store)
    n = require_at_least("n_samples", N_SAMPLES if n_samples is None else n_samples, 1)
    _free_names(store, name, observation_name, if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    observed = checked(cfg, posterior, experiment, recordings, frame_interval=frame_interval, variables=variables)
    subset = experiments.subset_of(experiment, variables)
    accepted = narrowed_reading(posterior, slots_of(observed), [one.label for one in observed],
                                recordings_digest([one.trace for one in observed]), accept, design_field="recordings",
                                variables=subset, variables_field="variables")
    log.info(f"[sets] {len(observed)} recording{'' if len(observed) == 1 else 's'} read with the posterior "
             f"'{_posterior_label(posterior)}'" + (f", of {', '.join(subset)}" if len(experiment.channels) > 1 else "")
             + f", {n:,} samples to draw.")
    _say_recordings(observed, subset)
    drawn = _drawn(cfg, posterior, experiment, observed, n, variables=subset)
    return _inference_written(store, cfg, posterior, experiment, observed, drawn, n, accepted, name=name, note=note,
                              observation_name=observation_name, if_name_taken=if_name_taken, variables=subset)


def _columns_read(columns: "int | None", variables: Sequence[str]) -> str:
    """Which of the ``columns`` a ``.csv`` holds were read as which of ``variables``, as the end of a recording's line;
    nothing for a file that is no ``.csv`` (None)."""
    if columns is None:
        return ""
    count = len(variables)
    if count == 1:
        read = "its one column" if columns == 1 else f"the last of its {columns} columns"
        return f", {read} read as {variables[0]}"
    read = f"its {columns} columns" if columns == count else f"the last {count} of its {columns} columns"
    return f", {read} read as {', '.join(variables[:-1])} and {variables[-1]}, in that order"


def _say_recordings(observed: Sequence[Observed], variables: Sequence[str]) -> None:
    """A line of the log for each recording, read of the variables ``variables``: what it was recorded under, its frames
    and its length and, for a ``.csv``, the columns read."""
    for one in observed:
        under = "spontaneous" if one.condition is None else f"under the condition {one.condition.name!r}"
        log.info(f"[sets] {one.label}: {under}, {one.frames:,} frames of {float(one.given.frame_interval):g} s "
                 f"({one.length:.6g} s){_columns_read(one.columns, variables)}.")


def _cell_truth(cfg, cell) -> tuple:
    """The values of the cell file ``cell`` for the box's parameters, in its order, float64, read into ``cfg`` by
    ``cli.load_and_validate_gt``, and the file's reference; refused under the cell for
    a file that is not there or cannot be read, and for values that miss a parameter of the box or lie off it. A value
    the box does not declare is warned about and left out."""
    from core import cli
    try:
        ignored = cli.load_and_validate_gt(cfg, cell)
    except Refusal:
        raise
    except (OSError, ValueError, UnicodeError) as error:
        raise Refusal(f"The cell file '{cell}' could not be read: {str(error).rstrip('.')}.", field="cell") from None
    if ignored:
        log.warning(f"[sets] the bounds file does not declare {', '.join(ignored)}; those values of the cell were left "
                    f"out.")
    return (torch.tensor(cfg.ground_truth, dtype=torch.float64),
            provenance.inputs_from_cfg(cfg, missing_ok=True)["cell"])


def _cell_recordings(design, recorded: Sequence, cell) -> list[Observed]:
    """The recordings of a cell simulated at ``design`` (``set_calibration.channel_recordings``' of its observation),
    each as an inference is given it, at the design's frame interval and named by its file in the observation's record,
    in the design's order; refused under the cell for one that is not finite."""
    conditions = {condition.name: condition for condition in design.conditions}
    interval = float(design.frame_interval)
    observed = []
    for number, (recording, (trace, finite)) in enumerate(zip(design.recordings, recorded), start=1):
        given = GivenRecording(recording_file_name(number), recording.condition, interval)
        label = _label(number, given)
        if not finite:
            raise Refusal(f"{label} of the cell '{cell}' simulated at the design '{design.name}' is not finite: the "
                          f"simulation of the cell's values left the finite numbers, so no posterior can read it.",
                          field="cell")
        frames = int(trace.shape[0])
        observed.append(Observed(given=given, label=label, trace=trace,
                                 condition=None if recording.condition is None else conditions[recording.condition],
                                 frames=frames, length=frames * interval,
                                 file={"path": given.path, "sha256": hashlib.sha256(recording_file(trace)).hexdigest()}))
    return observed


@public_entry
def infer_cell_sets(cfg, posterior, design, cell, *, variables=None, seed: "int | None" = None,
                    n_samples: "int | None" = None, observation_name: str = "", name: str = "", note: str = "",
                    device="cuda", store=None, if_name_taken: str = "refuse", accept=None):
    """The posterior ``posterior`` (a ``LoadedSetPosterior``) drawn from given the cell file ``cell``'s values simulated
    at the design the experiment ``design`` gives, its recordings recording the variables ``variables`` names (for None
    every channel of the design's, or a narrowed posterior's round's; ``refuse_subset``, its refusals under their own
    keys), on the card ``device`` (the
    module's account of a cell simulated at a design), from the seed ``seed`` (one drawn and recorded when None):
    ``n_samples`` samples (``N_SAMPLES`` when
    None). The observation, its truth, its cell, its design and its seed in its source and its recordings files of its
    record, is written to ``store`` (the process's store when None) under ``observation_name`` (unnamed when blank),
    and then the inference under ``name``, with ``note``, each holding each parameter's truth beside its quantiles, as
    ``infer_sets`` writes them; returns the inference read back. A narrowed posterior's reading as ``infer_sets``'
    (``narrowed_reading``), its design under the design and ``accept`` the consent to read another observation.

    Refused before anything is simulated: a number of samples below 1, under the number of samples; a device that is not
    a card, under the device; a seed out of its range; a name that is taken; an observation's name that is taken or no
    name, under the observation's name; a cell file that is not there or cannot be read, whose values miss a parameter
    of the box or lie off it, under the cell; a design the posterior cannot read (``set_calibration.design_of``), or
    that cannot be written as its file, under the design, and a model that is not one of one's own, under the model; a
    cell whose time scale takes the design's longest recording past the fine-step guard, under the cell; and no card
    available, under the device. Refused once simulated, before anything is read or written: a recording that is not
    finite, under the cell; and, for a narrowed posterior, recordings of another digest than its region's observation
    without the consent to read another observation, under that consent. Refused once reduced, before anything is
    drawn or written: a recording that reduces to numbers that are not all finite, under the cell."""
    from core.SBI import set_calibration        # which imports this module
    store = resolve_store(store)
    n = require_at_least("n_samples", N_SAMPLES if n_samples is None else n_samples, 1)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"A cell is simulated at a design on the card alone; got the device {device!r}.", field="device")
    drawn_seed = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn_seed else seed)
    _free_names(store, name, observation_name, if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    truth, cell_file = _cell_truth(cfg, cell)
    variables = variables_asked(posterior, variables)
    designs = set_calibration.design_of(cfg, posterior, design, variables=variables)
    subset = experiments.subset_of(design, variables)
    held_design = set_calibration.design_record(design)
    set_calibration.truth_rows(cfg, posterior, designs, truth)
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and a cell is simulated at a design on the card.",
                      field="device")
    log.info(f"[sets] the cell '{Path(cell).name}' simulated at the design '{design.name}', seed {seed}"
             + (" (drawn)" if drawn_seed else "") + f", and read with the posterior '{_posterior_label(posterior)}', "
             f"{n:,} samples to draw.")
    simulated = set_calibration.simulated_truth(cfg, posterior, designs, truth, name=CELL_CHECK, seed=seed,
                                                device=card)
    observed = _cell_recordings(design, set_calibration.channel_recordings(simulated.batch), cell)
    del simulated
    accepted = narrowed_reading(posterior, slots_of(observed), [one.label for one in observed],
                                recordings_digest([one.trace for one in observed]), accept, design_field="design",
                                variables=subset, variables_field="variables")
    _say_recordings(observed, subset)
    try:
        drawn = _drawn(cfg, posterior, design, observed, n, truth=truth, variables=subset)
    except Refusal as error:
        if error.field != "recording":
            raise
        raise Refusal(f"The cell '{cell}' simulated at the design '{design.name}' gives a recording the posterior "
                      f"cannot read: {error}", field="cell") from None
    return _inference_written(store, cfg, posterior, design, observed, drawn, n, accepted, name=name, note=note,
                              observation_name=observation_name, if_name_taken=if_name_taken, truth=truth,
                              own_files=True, cell=cell_file, design=held_design, seed=seed, variables=subset)


# ── the observation read back ────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class SetRecording:
    """One recording of an observation of sets read back: ``trace``, its frames, float64 on the processor, (frames,) for
    an observation of one variable and (frames, variables) for one of several;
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
    recordings were recorded under; ``frame_interval``, that experiment's, in seconds; ``channel``, the channel of the
    first variable recorded (an ``experiments.Channel``); ``recordings``, each a ``SetRecording``, in their order;
    ``digest``, the digest over them (``recordings_digest``); ``channels``, the experiment's channels, in their order;
    and ``variables``, the names of those its recordings record, in the channels' order."""
    experiment: str = ""
    frame_interval: float = 0.0
    channel: object = None
    recordings: tuple = ()
    digest: str = ""
    channels: tuple = ()
    variables: tuple = ()


def condition_of(record) -> "experiments.Condition | None":
    """The condition a recording's record holds (``condition_record``'s), its settings in the order its kind lists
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
    module's account): refused under the observation for one that is not there, in its one sentence for one an earlier
    PRISM made (``ArtifactStore.made_earlier``: one of another mode among them), and for one of another model, whose
    record lacks a part it reads or holds one of another shape, whose file of recordings cannot be read (garbage, cut
    short, or of another shape) or does not hold the recordings its record describes, or whose recordings do not give
    its digest again."""
    try:
        m = store.get("observation", ref)
        sub = store.path("observation", ref)
    except StoreError as error:
        raise StoreError(str(error), field="observation") from None
    label = m.name or m.id

    def refuse(said: str):
        raise Refusal(f"Observation '{label}' {said}", field="observation")

    body = m.body
    if store.made_earlier(m):
        raise earlier.refused_as_earlier("observation", label, field="observation")
    if m.config.get("model") != cfg.model:
        refuse(f"was recorded for the model {m.config.get('model')}, and this configuration is of {cfg.model}.")
    try:
        held, described = body["conditioning"], body["source"]["recordings"]
        if "channels" not in held and "channel" in held:
            # written before an observation held several variables: its one channel, recorded
            kept, variables = [held["channel"]], [held["channel"]["name"]]
        else:
            kept, variables = held["channels"], held["variables"]
        channels = tuple(experiments.Channel(name=one["name"], expr=one["expr"], scale=one["scale"],
                                             offset=one["offset"], noise=float(one["noise"])) for one in kept)
        variables = tuple(str(name) for name in variables)
        experiment, frame_interval, digest = held["experiment"], float(held["frame_interval"]), body["x_obs_digest"]
        records = [(one["path"], one["sha256"], condition_of(one["condition"]), float(one["frame_interval"]),
                    int(one["frames"]), float(one["length"])) for one in described]
    except KeyError as missing:
        raise Refusal(f"Observation '{label}' has a record that lacks {missing.args[0]!r}, which every observation of "
                      f"sets holds: it was changed since it was written.", field="observation") from None
    except (TypeError, ValueError, AttributeError, IndexError) as error:
        raise Refusal(f"Observation '{label}' has a record that cannot be read ({str(error).rstrip('.')}): it was "
                      f"changed since it was written.", field="observation") from None
    names = [channel.name for channel in channels]
    if (isinstance(held.get("variables"), str) or not variables or len(set(variables)) != len(variables)
            or list(variables) != [name for name in names if name in variables]):
        refuse(f"has a record whose variables {list(variables)} are not among its channels {names}, each once and in "
               f"their order: it was changed since it was written.")
    count = len(variables)
    try:
        traces = torch.load(str(sub / RECORDINGS_FILE), map_location="cpu", weights_only=True)["recordings"]
        if not isinstance(traces, (list, tuple)) or not all(isinstance(trace, torch.Tensor) for trace in traces):
            raise TypeError("it does not hold a list of recordings")
    except (OSError, RuntimeError, KeyError, TypeError, EOFError, ValueError, IndexError, AttributeError,
            pickle.UnpicklingError) as error:
        # the weights-only reader's own message is about how else to read a file, which is no help here
        said = str(error).rstrip(".") if str(error) and not isinstance(error, pickle.UnpicklingError) else (
            "it is not a file of recordings")
        raise Refusal(f"Observation '{label}' has a file of recordings, {RECORDINGS_FILE}, that cannot be read: "
                      f"{said}.", field="observation") from None
    if count > 1 and not all(trace.dim() == 2 and int(trace.shape[1]) == count for trace in traces):
        refuse(f"has a file of recordings, {RECORDINGS_FILE}, holding recordings of the shapes "
               f"{[list(trace.shape) for trace in traces]}, and its record describes recordings of {count} variables, "
               f"a column each: it was changed since it was written.")
    frames = [int(trace.numel()) if count == 1 else int(trace.shape[0]) for trace in traces]
    if frames != [record[4] for record in records]:
        refuse(f"has a file of recordings, {RECORDINGS_FILE}, holding recordings of {frames} frames, and its record "
               f"describes recordings of {[record[4] for record in records]}: it was changed since it was written.")
    if recordings_digest(traces) != digest:
        refuse(f"has recordings that do not give its digest {digest} again: its file of recordings, {RECORDINGS_FILE}, "
               f"was changed since it was written.")
    recordings = tuple(SetRecording(trace=(trace.detach().to("cpu", torch.float64).reshape(-1) if count == 1
                                           else trace.detach().to("cpu", torch.float64)),
                                    condition=condition, frame_interval=interval, frames=frames_, length=length,
                                    path=path, sha256=sha256)
                       for trace, (path, sha256, condition, interval, frames_, length) in zip(traces, records))
    return LoadedSetObservation("observation", m.id, m.name, m, sub, experiment=experiment,
                                frame_interval=frame_interval, channel=channels[names.index(variables[0])],
                                recordings=recordings, digest=digest, channels=channels, variables=variables)


# A narrowing round's training rebuilds its design's conditions here: a kept set training holds this code as loaded.
set_fit_state.remember_loaded(__name__)
