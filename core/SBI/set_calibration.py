"""Checks of a set posterior (core/SBI/set_records.py) at a fixed design: observations simulated at an experiment's own
recordings, from truths drawn as the set trainer draws its rows, and the calibration of the posterior there, with the
floor of its spread, written as a record of kind ``calibration``.

THE CHECKS' GENERATORS (``check_seed``, ``check_generator``). Each check draws from a seed of its own, 16 hexadecimal
digits of the sha256 of its name and the seed it is given, joined by a colon, modulo 2**63: never the seed itself,
which a training of that seed draws its parameters and its passes' keys from, nor the seed a fixed set's generator is
salted to (``training_rows.fixed_generator``), which a training's validation draws from, so that a check shares no
stream with a training or its validation, and no two checks share one. A check's truths are drawn from torch's
generators seeded from it (``core.rng.seeded``), its keys and its starts from a processor generator seeded from it
(``check_generator``). The calibration's posterior draws are a check of their own, ``DRAWS``, so that they never
replay the normals its truths were drawn from.

THE DESIGN (``design_of``). An experiment's own recordings, each its condition (or none) and its length, at its frame
interval, are checked against the posterior's family as an inference from sets of recordings checks the recordings it
is given (``set_inference.check_described``): the experiment's model, its channel, recorded as the posterior's
training recorded it, and its frame interval, the posterior's; each condition one the family could draw; the counts in
the family's ranges; and each length one the posterior reads and the family draws. Each refusal is made under the
design, naming the design and the recording at fault by its place, from 1; a configuration whose model is not one of
one's own stays under the model. The experiment's own family block is not read. The design is one row of designs of
the posterior's family (``design_draws.designs_of``), each recording's frames its length over the frame interval. A
narrowed posterior (core/SBI/set_rounds.py) is checked at the design its round was trained at alone, with the variables
its round's recordings record: a design of
another count of recordings, or whose recording, the first that differs, is under another condition (its components
set otherwise among them) or of other frames, in their order, is refused under the design, naming the recording or the
count, and so are other variables named, naming both (``set_inference.refuse_another_design``).

THE OBSERVATIONS (``simulated_observations``). The truths are the set trainer's rows (``set_training.RowDraws``) for the
posterior: drawn from the prior it was trained from, at the clock the set simulation call reads for its experiment, on
its grid of lengths, through its log box, z-scored by its own mean and spread, a chunk of ``set_training.CHUNK_ROWS``
rows at a time, each time scale that would take the design's longest recording past the fine-step guard drawn again
and counted; but at the design given, so that the check's generator is read for no design. Then the rows are cut into
calls as the posterior's training cut its validation (``set_training.split_calls``, at the frames of a call and of a
batch its record holds), a pair of keys drawn for each call (``training_rows.pass_keys``) and then the seed of the
starts' generator, all from the check's generator, as the trainer draws its validation's; each call simulated on the
card by the set simulation call built for the posterior's experiment and sets, the card's cached memory let go first,
and its recordings copied into the processor's room for the whole batch, a length at a time, the longest first, before
the next is simulated. An observation is readable when one of its recordings is finite. The drawing
(``drawn_observations``) and the simulation (``simulated_at``) are apart, so that a check can simulate the same truths,
keys and starts at another step: a step divisor given to the simulation divides every fine step
(``SetSimulator.simulate``), and one given to the drawing reads the fine-step guard the time scales are drawn inside at
that divided step (``row_draws``), so that truths drawn once run inside it at both steps. A narrowed posterior's
truths are drawn as its round drew its rows: from the prior restricted to its region, at its round's design, a row past
the guard drawn again whole (``set_training.RowDraws``), so that every check that draws as this module draws, the
calibration's, the predictive check's, the step check's at both steps and the input use's, draws inside the region.
Each such check's record names what it drew again for what was drawn (``redrawn_key``): ``time_scales_redrawn`` for an
amortized posterior, ``rows_redrawn`` for a narrowed one. A region its truths cannot be drawn inside, which keeps none
of the prior or too little inside the guard, is refused under the posterior (``drawn_inside``): it is the posterior's
own, and a check takes no level that would draw another, so the set trainer's reason is kept and its advice to the
round (``set_training.RegionRefusal``) left out. A narrowed average, the trainings of one round averaged, is drawn
inside its round's region as a narrowed posterior of one training is.

ONE OBSERVATION OF A GIVEN TRUTH (``truth_rows``, ``simulated_truth``). A cell simulated at a design
(core/SBI/set_inference.py) is one observation of a truth given rather than drawn: the truth, in the box's order and
the physical parameters, is one row at the design given, its simulator's parameters and its coordinates z-scored by
the posterior's own mean and spread as the trainer puts a row. Its time scale is held to the fine-step guard the set
trainer holds its rows to (``set_training.RowDraws.past_the_guard``), at the clock the set simulation call reads for
the posterior's experiment on the box, and a truth past it is refused under the cell, naming its time scale, before
anything is simulated: a given truth is not drawn again. The row is cut into calls as the posterior's training cut its
validation, a pair of keys drawn for each call and then the seed of the starts' generator, all from the check's
generator, as ``drawn_observations`` draws them, and simulated at the step as ``simulated_at`` simulates, torch's
generators seeded from the check's seed for the simulation and left as they were. ``channel_recordings`` puts a
simulated observation's recordings back in their channels' units, each variable a recording keeps its trace times its
scale plus its offset, as the files an inference reads hold them, a column a variable for several.

THE CALIBRATION (``calibrate_sets``). The observations are read by the posterior's encoder once each, in batches of the
frames of a training batch its record holds (``read_observations``), each batch copied to the encoder's device and let
go once read; each recording is read against what the posterior was trained on (``set_inference.in_distribution``), and
the share of the finite recordings each part flags is recorded. An observation none of whose recordings is finite is
left out of the observations read, and counted. For each readable observation, ``n_samples`` draws of the flow given
its representation (``ranked``), in the coordinates the flow was trained in: each parameter's map into the physical
parameters is monotone, so a draw's rank there is its rank among the physical draws. A draw any of whose numbers is
not finite is left out of its observation's ranks and spread, in every parameter, which are read over its finite draws
alone, and counted; while every draw is finite they are read as they always were, bit for bit. The draws are drawn in
batches
sized by the room the memory limit leaves on the card (``DRAW_SHARE`` of it, a batch's memory measured on a small one
times ``set_training.MARGIN``) and by ``CARD_DRAWS`` draws at most, as many observations a batch as hold all their
draws, a power of two, or one observation's draws a power of two at a time; on the processor ``PROCESSOR_DRAWS`` draws
a batch. The same seed gives
the same truths and observations, bit for bit, and the same draws where the batches are the same.

THE RESULTS (``calibration_results``). For each parameter, in the box's order: its rank, the number of draws below its
truth, for each observation read; its coverage at each of ``LEVELS``, the share of the observations read whose rank
lies in the central interval of that mass (``central``, both ends included); the line under the level,
``level - 4 * sqrt(level * (1 - level) / n)``, ``n`` the observations read (``coverage_line``), which a coverage holds
at or above, coverage above the level allowed; whether every level holds; the rank histogram, ``BINS`` bins over the
ranks 0 to ``n_samples``; the mean coverage error, the mean of the distances of the four coverages from their levels;
and the narrowing, the standard deviation of its draws in the flow's coordinates averaged over the observations read,
the spread of the rows the posterior was trained on being 1 there (the prior's, or a narrowed posterior's region's). The
line is taken under the lesser of the level and a calibrated posterior's expected coverage over the draws
(``expected_coverage``), which lies under the level at some levels for few draws (47/51 at 0.95 for 50), so that a
calibrated posterior read on few draws is not failed for their count; at 1,000 draws, as at 40, the expected coverage
is at or above every level and the line is the level's. An observation whose draws are not all finite is read among
its own finite draws, its central interval and its histogram's bins its own, one with none left out of every reading,
and the draws left out are counted (``non_finite_draws``: the draws, the observations they were drawn for, and those
left unranked). The floor's reading is the narrowing averaged over the box's parameters but its temperatures, those the
model works a scale out from (``SimConfig.assumed_params``: the hair bundle's ``T``), whose own narrowing, averaged when
there are several, is reported apart (None for a box without one). The design passes when every parameter holds.

THE HALF STEP (``calibrate_sets``' ``half_step``). Whether the step is fine enough for what the posterior is read for:
the observations are simulated at half the step and calibrated as above, beside a control at the step. The truths,
their calls, their keys and their starts are drawn once (``drawn_observations``), each time scale inside the fine-step
guard read at half the step (a step divisor of ``HALF_STEP``), so that every truth runs at both steps; they are
simulated at half the step and read, the processor's copy of that batch let go, then simulated at the step and read:
the control. An observation is read when it is readable at both steps; one unreadable at either step, or at both, is
left out of both readings, and counted. Each reading is ranked as the calibration ranks, from the same seed, and judged
against the same lines; each reading's in-distribution shares count the recordings finite at both steps alone, so
that the two readings compare like with like. The control is read because the guard at half the step is narrower than
the training prior's, the guard at the step: it draws again more of the shortest time scales the training drew, so the
truths are not quite the rows trained on, and a miss at half the step that the control does not share is the step's,
where one it shares is not. The results are the reading at half the
step's, which decides whether the design passes, with its ``step_divisor``, ``HALF_STEP``, and the time scales drawn
again past the guard at half the step (``time_scales_redrawn``) beside those of them the guard at the step would have
drawn again too (``time_scales_redrawn_at_the_step``; for a narrowed posterior the rows, ``rows_redrawn`` and
``rows_redrawn_at_the_step``); and under ``control`` its step divisor, 1, and the control's parameters, verdict,
floor, draws that were not finite and in-distribution shares. The control is read in the same call and written in the
same record; the log names half the step in its first line and gives the control's table after the reading's.
Without ``half_step`` a calibration is as it always was, bit for bit.

THE RECORD. Kind ``calibration``, its parents the posterior and the prior it was trained from; its body holds its
results alone, as every calibration's does (core/artifacts/manifest.py): ``mode`` ``"sets"`` and ``check``
``"calibration"``, the design's name, its file's text as the software writes it (``experiments.experiment_text``) and
that text's sha256 (``design_record``), the seed, the number of draws, the observations simulated, read and left out
with the time scales drawn again (for a narrowed posterior, the rows), each parameter's, whether the design passes, the
floor, the flow's draws that were not finite, and the in-distribution check's shares; a narrowed posterior's results
hold, under ``accepted``, the consents it was read under, and a calibration at half the step's its step divisor and its
control. Its configuration holds the observations, the draws and the seed, and, for a calibration at half the step,
``half_step`` true. ``results.json`` is a copy of the results to read. A seed of None draws one and records it.

Every knob is an argument; the store's record is the only file written. The command line's ``sets sbc``
(core/tool/sets.py) reaches this module, ``sets pass-rule`` through the rule, ``sets ppc``, ``sets step`` and
``sets input-use`` through the checks that draw as it draws (core/SBI/set_predictive.py, core/SBI/set_checks.py), and
``sets infer`` through its cell at a design; the window's Checks step reaches it through the pass rule and those
checks, and its Inference step through a cell at a design and its predictive check.
"""
from __future__ import annotations

import fractions
import hashlib
import json
import logging
import math
import random
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
import torch

from core import experiments, registry, rng
from core.artifacts.store import check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager, units
from core.refusals import Refusal, require_at_least
from core.runs import public_entry
from core.SBI import (design_draws, hybrid, memory, reparam, set_inference, set_records, set_rounds, set_training,
                      training_rows)
from core.SBI.design_draws import Designs
from core.SBI.set_simulation import GROUP_FIELDS, SetBatch, SetGroup, SetSimulator
from core.SBI.set_training import Rows, RowDraws

log = logging.getLogger(__name__)

#: The observations simulated and the draws of each when no number is given.
OBSERVATIONS = 1000
N_SAMPLES = 1000
#: The calibration's name as a check, and its posterior draws'.
CHECK = "calibration"
DRAWS = "calibration draws"
#: The levels each parameter's coverage is read at, and the rank histogram's bins.
LEVELS = (0.5, 0.8, 0.9, 0.95)
BINS = 20
#: The binomial errors under a level its line lies at.
ERRORS_UNDER = 4
#: The step divisor a calibration at half the step simulates its observations at beside its control at the step, and
#: the step check its own (core/SBI/set_checks.py): half the step.
HALF_STEP = 2
#: The share of the room the memory limit leaves on the card that a batch of draws may take; and the draws a batch
#: takes on the processor, where no memory is measured. A batch's memory is measured on draws of a probe of
#: ``_PROBE_OBSERVATIONS`` observations by ``_PROBE_DRAWS`` draws.
DRAW_SHARE = 0.5
PROCESSOR_DRAWS = 2 ** 16
#: The most draws a batch takes on the card, whatever room there is: from 2^19 on, one triangular solve inside the flow
#: goes from under a millisecond to seconds, and 1,000 observations of 1,000 draws from about a second to minutes.
CARD_DRAWS = 2 ** 19 - 1
_PROBE_OBSERVATIONS, _PROBE_DRAWS = 8, 64


# ── the check's generators ───────────────────────────────────────────────────────────────────────────────────────────
def check_seed(name: str, seed: int) -> int:
    """The seed the check ``name`` draws from at the seed ``seed``: 16 hexadecimal digits of the sha256 of the name and
    the seed, joined by a colon, modulo 2**63 (the module's account)."""
    digest = hashlib.sha256(f"{name}:{int(seed)}".encode("utf-8")).hexdigest()[:16]
    return int(digest, 16) % 2 ** 63


def check_generator(name: str, seed: int) -> torch.Generator:
    """The processor generator the check ``name`` at the seed ``seed`` draws its keys and its starts from, seeded from
    ``check_seed``."""
    return torch.Generator().manual_seed(check_seed(name, seed))


# ── the design ───────────────────────────────────────────────────────────────────────────────────────────────────────
def design_of(cfg, posterior, experiment, *, variables=None) -> Designs:
    """The design ``experiment`` gives, its own recordings in its order, checked against the set posterior
    ``posterior``'s family as the module says, as one row of designs of that family, keeping the variables
    ``variables`` names (every channel for None); for a narrowed posterior, the design its round was trained at alone,
    keeping its round's variables alone, which None then names (``set_inference.variables_asked``).
    Refused under the design, naming the recording at fault, the count, or the round's variables and those named; a
    configuration whose model is not one of one's own under the model, and the variables as an inference refuses them
    (``set_inference.refuse_subset``), under their own keys."""
    variables = set_inference.variables_asked(posterior, variables)
    name, interval = experiment.name, experiment.frame_interval
    if not experiment.recordings:
        raise Refusal(f"The design '{name}' gives no recording; a design is the recordings an experiment gives.",
                      field="design")
    labels = [f"Recording {number} of the design '{name}'" for number in range(1, len(experiment.recordings) + 1)]
    given = [set_inference.GivenRecording("", recording.condition, interval) for recording in experiment.recordings]
    frames = [round(recording.length / interval) for recording in experiment.recordings]
    try:
        set_inference.check_described(cfg, posterior, experiment, given, labels, frames, variables=variables)
    except Refusal as error:
        if error.field in ("model", "variables", "variables_drawn"):
            raise
        raise Refusal(str(error), field="design") from None
    if set_inference.narrowed_region(posterior) is not None:
        conditions = {condition.name: condition for condition in experiment.conditions}
        held = [{"condition": (None if recording.condition is None
                               else set_inference.condition_record(conditions[recording.condition])),
                 "frames": int(count)} for recording, count in zip(experiment.recordings, frames)]
        set_inference.refuse_another_design(posterior, held, labels, field="design",
                                            variables=experiments.subset_of(experiment, variables),
                                            variables_field="variables")
    slots = [(recording.condition, count) for recording, count in zip(experiment.recordings, frames)]
    return design_draws.designs_of(replace(experiment, family=posterior.family), slots, variables=variables)


def design_record(experiment, name: str = "") -> dict:
    """What a record keeps of the design ``experiment``: its name (``name``, the one it was asked for by, when given),
    its file's whole text as the software writes it (``text``, ``experiments.experiment_text``), so that the record says
    what was simulated whatever becomes of the file, and that text's sha256. A design that cannot be written as its file
    is refused under the design."""
    try:
        text = experiments.experiment_text(experiment)
    except experiments.ExperimentRefusal as error:
        raise Refusal(str(error), field="design") from None
    return {"name": name or experiment.name, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text": text}


def design_digest(experiment) -> str:
    """The sha256 of the design's file's text, as a record names it (``design_record``)."""
    return design_record(experiment)["sha256"]


# ── the observations ─────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class Simulated:
    """Observations simulated at a design (``simulated_observations``): ``rows``, their truths (``theta``, z-scored as
    the posterior's training z-scored its rows, and the simulator's parameters) and their designs; ``physical``, each
    truth in the physical parameters, (rows, the box's parameters in its order) float32; ``batch``, their recordings,
    a ``SetBatch`` on the processor; ``tags``, its designs' (``design_draws.tag_features``); ``readable``, (rows,)
    bool, whether an observation holds a finite recording; and ``redrawn``, the time scales drawn again."""
    rows: Rows
    physical: torch.Tensor
    batch: SetBatch
    tags: torch.Tensor
    readable: torch.Tensor
    redrawn: int


class _GuardAtDivisor(RowDraws):
    """The set trainer's draws, the fine-step guard read at a step divisor (``step_divisor``): at it a recording's fine
    steps after its first frame are its stride times the divisor times its frames less one, so a row is past the guard
    exactly when its longest recording, of that many frames less one times the divisor, more one, is past it at the
    step. Every row past the guard at the step is past it at the divisor too; ``past_at_the_step`` counts, of the rows
    found past it at the divisor and so drawn again, those the guard at the step would have drawn again as well."""
    step_divisor = 1
    past_at_the_step = 0

    def past_the_guard(self, t_scales: torch.Tensor, longest: torch.Tensor) -> torch.Tensor:
        gaps = longest.to("cpu", torch.int64) - 1
        past = super().past_the_guard(t_scales, gaps * self.step_divisor + 1)
        self.past_at_the_step += int((super().past_the_guard(t_scales, longest) & past).sum())
        return past


def row_draws(cfg, posterior, prior, *, step_divisor: int = 1) -> RowDraws:
    """The set trainer's draws of rows for the set posterior ``posterior``, from ``prior`` (a ``LoadedPrior``, the one
    it was trained from): at the clock the set simulation call reads for its experiment, on its grid of lengths,
    through its log box, z-scored by its own mean and spread; the fine-step guard read at the step divided by
    ``step_divisor``, so that rows simulated there too are drawn inside it (the trainer's own guard at 1); for a
    narrowed posterior, inside its region at its round's design. A ValueError for a divisor that is not a whole number
    from 1."""
    if isinstance(step_divisor, bool) or not isinstance(step_divisor, int) or step_divisor < 1:
        raise ValueError(f"The step divisor is a whole number, 1 or more; got {step_divisor!r}.")
    body = posterior.manifest.body
    kind = RowDraws if step_divisor == 1 else _GuardAtDivisor
    region = set_inference.narrowed_region(posterior)
    draws = kind.for_experiment(cfg, prior, posterior.experiment, body["conditioning"]["length_grid"],
                                log_params=list(body["transform"]["log_params"]),
                                model_names=registry.get(cfg.model).compiled.param_names, region=region,
                                designs=None if region is None else set_rounds.designs_at(region, posterior))
    if step_divisor != 1:
        draws.step_divisor = step_divisor
    draws.theta_mean, draws.theta_std = posterior.theta_mean, posterior.theta_std
    return draws


def redrawn_key(posterior) -> str:
    """The name a check's record gives what its draws drew again past the fine-step guard: a time scale alone for an
    amortized posterior (``time_scales_redrawn``), a whole row inside the region for a narrowed one (``rows_redrawn``),
    as the set trainer names them."""
    return "time_scales_redrawn" if set_inference.narrowed_region(posterior) is None else "rows_redrawn"


@contextmanager
def drawn_inside(posterior):
    """The block's draws of a narrowed posterior's region: a refusal of the region they make under the level
    (``set_training.RegionRefusal``), which no check takes, made again under the posterior, whose region it is, its
    reason kept and its advice to the round left out, with what draws a region that keeps more."""
    try:
        yield
    except Refusal as error:
        if error.field != "hpd_level" or not isinstance(error, set_training.RegionRefusal):
            raise
        said = error.reason
        raise Refusal(f"{said} The region is the one the posterior '{posterior.name or posterior.id}' was narrowed in: "
                      f"a round at a higher level, or along fewer directions, draws one that keeps more.",
                      field="posterior") from None


def drawn_truths(draws: RowDraws, designs: Designs, generator: torch.Generator, *, count: int, name: str, seed: int,
                 device) -> Rows:
    """``count`` truths of the check ``name`` at the seed ``seed``, drawn by ``draws`` a chunk of
    ``set_training.CHUNK_ROWS`` rows at a time at the design ``designs`` (one row, or one a row), from torch's
    generators seeded from ``check_seed`` on ``device`` and the processor, which are left as they were; ``generator``,
    which a chunk draws designs from, is read for none."""
    parts, left = [], int(count)
    with rng.seeded(check_seed(name, seed), torch.device(device)):
        while left > 0:
            take = min(set_training.CHUNK_ROWS, left)
            chunk = designs if int(designs.frames.shape[0]) == 1 else _taken(designs, count - left, take)
            parts.append(draws.chunk(generator, rows=take, designs=chunk))
            left -= take
    return parts[0] if len(parts) == 1 else Rows.joined(parts)


def _taken(designs: Designs, start: int, count: int) -> Designs:
    """The ``count`` rows of ``designs`` from ``start``, every field of theirs with them."""
    return replace(designs, **{name: getattr(designs, name)[start:start + count]
                               for name in design_draws.DESIGN_FIELDS})


def physical_of(cfg, rows: Rows) -> torch.Tensor:
    """The truths of ``rows`` in the physical parameters, in the box's order: its non-dimensional parameters, read from
    the simulator's, then its dimensional ones."""
    model_names = list(registry.get(cfg.model).compiled.param_names)
    nd = rows.nd[:, [model_names.index(name) for name in cfg.params_dict]]
    return torch.cat([nd, rows.rescale], dim=1)


def readable_rows(batch: SetBatch) -> torch.Tensor:
    """Whether each row of ``batch`` holds a finite recording, (rows,) bool on the processor."""
    readable = torch.zeros(int(batch.rows), dtype=torch.bool)
    for group in batch.groups:
        readable[group.row[group.finite].to("cpu")] = True
    return readable


def _room(rows: Rows, width: int, entries: int) -> dict:
    """The processor's room for every recording of ``rows``, for each length, the longest first, with the place the
    next copy goes to: each field of a group (``GROUP_FIELDS``), a recording's trace, offset, log scale and kept
    variables on the axis of its designs' variables."""
    frames = rows.designs.frames[rows.designs.present]
    variables = len(rows.designs.variables)
    lengths, counts = torch.unique(frames, return_counts=True)
    room = {}
    for length, count in sorted(zip(lengths.tolist(), counts.tolist()), reverse=True):
        room[int(length)] = {"at": 0, "row": torch.empty(count, dtype=torch.int64),
                             "slot": torch.empty(count, dtype=torch.int64),
                             "traces": torch.empty((count, variables, length), dtype=torch.float32),
                             "drive": torch.empty((count, entries, length), dtype=torch.float32),
                             "statistics": torch.empty((count, width), dtype=torch.float32),
                             "offset": torch.empty((count, variables), dtype=torch.float32),
                             "log_scale": torch.empty((count, variables), dtype=torch.float32),
                             "kept": torch.empty((count, variables), dtype=torch.bool),
                             "finite": torch.empty(count, dtype=torch.bool)}
    return room


def _kept(room: dict, call: SetBatch, start: int) -> None:
    """Copy the recordings of the simulated call ``call``, whose first row is the batch's ``start``, into ``room``."""
    for group in call.groups:
        held = room[int(group.frames)]
        at, count = held["at"], int(group.row.shape[0])
        held["row"][at:at + count].copy_(group.row.to("cpu") + start)
        for name in GROUP_FIELDS[1:]:
            held[name][at:at + count].copy_(getattr(group, name))
        held["at"] = at + count


@dataclass(frozen=True, eq=False)
class Drawn:
    """Observations drawn at a design and not yet simulated (``drawn_observations``): ``rows``, their truths and their
    designs; ``calls``, the rows cut into calls; ``keys``, each call's pair of keys; ``word``, the seed of the starts'
    generator; ``redrawn``, the time scales drawn again (for a narrowed posterior, the rows) past the guard at the
    step divisor they were drawn at; and ``past_at_the_step``, of those, the ones the guard at the step would have
    drawn again too (all of them at a divisor of 1)."""
    rows: Rows
    calls: tuple
    keys: tuple
    word: int
    redrawn: int
    past_at_the_step: int


@torch.no_grad()
def drawn_observations(cfg, posterior, prior, designs: Designs, *, count: int, name: str, seed: int, device,
                       step_divisor: int = 1) -> Drawn:
    """``count`` observations of the check ``name`` at the seed ``seed`` for the set posterior ``posterior``, trained
    from ``prior`` (a ``LoadedPrior``), drawn at ``designs`` (``design_of``'s), torch's generators seeded on the card
    ``device`` (the module's account): their truths, the guard read at the step divided by ``step_divisor``
    (``row_draws``), the calls they are cut into, each call's keys and the seed of the starts' generator, with what
    was drawn again past the guard there and how much of it the guard at the step would have drawn again too. A
    narrowed posterior's region its truths cannot be drawn inside is refused under the posterior (``drawn_inside``)."""
    card = named_device(device)
    draws = row_draws(cfg, posterior, prior, step_divisor=step_divisor)
    generator = check_generator(name, seed)
    with drawn_inside(posterior):
        rows = drawn_truths(draws, designs, generator, count=count, name=name, seed=seed, device=card)
    training = posterior.manifest.body["training"]
    calls = set_training.split_calls(rows, int(training["call_frames"]), int(training["batch_frames"]))
    keys = [training_rows.pass_keys(generator) for _call in calls]
    word = int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64))
    return Drawn(rows=rows, calls=tuple(calls), keys=tuple(keys), word=word, redrawn=draws.redrawn,
                 past_at_the_step=draws.redrawn if step_divisor == 1 else draws.past_at_the_step)


@torch.no_grad()
def simulated_at(cfg, posterior, drawn: Drawn, *, device, step_divisor: int = 1) -> Simulated:
    """The observations ``drawn`` (``drawn_observations``') for the set posterior ``posterior`` simulated on the card
    ``device`` at the step divided by ``step_divisor`` (the module's account): their truths, their recordings on the
    processor, their tags and which are readable. The same draws simulated again give the same bits."""
    card = named_device(device)
    rows = drawn.rows
    starts = np.random.RandomState(drawn.word)
    simulator = SetSimulator(registry.get(cfg.model), posterior.experiment, rescale_idx=cfg.rescale_idx,
                             tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], chosen=posterior.sets,
                             device=card)
    # As wide as the simulator writes a recording's numbers: the columns of every variable the posterior reads, which
    # for one variable are its chosen sets' numbers alone.
    room = _room(rows, simulator.columns.width, len(posterior.family.entry_points))
    try:
        start = 0
        for call, (key, noise_key) in zip(drawn.calls, drawn.keys):
            torch.cuda.empty_cache()
            # Read in a call of its own, so that no name holds the call's recordings on the card once copied.
            _kept(room, simulator.simulate(call.nd, call.rescale, call.designs, key=key, noise_key=noise_key,
                                           rng=starts, step_divisor=step_divisor), start)
            start += call.count
    finally:
        simulator.statistics.drop()
    assert all(held["at"] == int(held["row"].shape[0]) for held in room.values()), "a length's room was not filled"
    groups = tuple(SetGroup(frames=length, **{field: held[field] for field in GROUP_FIELDS})
                   for length, held in room.items())
    batch = SetBatch(groups=groups, designs=rows.designs, rows=rows.count)
    return Simulated(rows=rows, physical=physical_of(cfg, rows), batch=batch,
                     tags=design_draws.tag_features(rows.designs, posterior.family), readable=readable_rows(batch),
                     redrawn=drawn.redrawn)


@torch.no_grad()
def simulated_observations(cfg, posterior, prior, designs: Designs, *, count: int, name: str, seed: int,
                           device) -> Simulated:
    """``count`` observations of the check ``name`` at the seed ``seed`` for the set posterior ``posterior``, trained
    from ``prior`` (a ``LoadedPrior``), simulated at ``designs`` (``design_of``'s) on the card ``device`` (the module's
    account): drawn (``drawn_observations``) and simulated at the step (``simulated_at``)."""
    drawn = drawn_observations(cfg, posterior, prior, designs, count=count, name=name, seed=seed, device=device)
    return simulated_at(cfg, posterior, drawn, device=device)


# ── one observation of a given truth ─────────────────────────────────────────────────────────────────────────────────
class GuardAtTheClock(RowDraws):
    """The set trainer's fine-step guard alone (``RowDraws.past_the_guard``), at the clock the trainer's draws read
    (``RowDraws.for_experiment``, which hands it the frame interval in the cell's time unit and the fine step the set
    simulation call reads for an experiment on a box). It draws no row, so it holds no prior and builds nothing else of
    the trainer's draws: only the guard is read of it."""

    def __init__(self, cfg, prior, family, grid, *, dt_exp: float, dt_nd_min: float, **_draws):
        self.dt_exp, self.dt_nd_min = float(dt_exp), float(dt_nd_min)


def truth_rows(cfg, posterior, designs: Designs, truth: torch.Tensor) -> Rows:
    """The truth ``truth`` (the box's parameters in its order, physical) as one row for the set posterior ``posterior``
    at ``designs`` (``design_of``'s, one row): its simulator's parameters (``set_training.to_typed``) and its
    coordinates, through the posterior's log box, z-scored by its own mean and spread. Refused under the cell when its
    time scale would take the design's longest recording past the fine-step guard (the module's account)."""
    physical = torch.as_tensor(truth).detach().to("cpu", torch.float64).reshape(1, -1)
    names = list(cfg.params_dict)
    nd, rescale = set_training.to_typed(physical, names, registry.get(cfg.model).compiled.param_names)
    column = int(cfg.rescale_idx["t_scale"])
    longest = designs.frames.max(dim=1).values
    guard = GuardAtTheClock.for_experiment(cfg, None, posterior.experiment, (), log_params=(), model_names=())
    if bool(guard.past_the_guard(rescale[:, column], longest).any()):
        t_scale = float(physical[0, len(names) + column])
        raise Refusal(f"The cell's time scale, t_scale = {t_scale:g} {units.cell_unit('s', cfg.units_dict)}, would take "
                      f"the design's longest recording, of {int(longest.max()):,} frames, past the simulator's "
                      f"fine-step guard, which the set trainer holds every row to: at this frame interval a recording "
                      f"that long runs inside it only at a longer time scale. Shorten the design's recordings.",
                      field="cell")
    transform = reparam.build_inferred_bijection(cfg, log_params=list(posterior.manifest.body["transform"]["log_params"]))
    moved = physical.to(device=reparam.transform_device(transform), dtype=cfg.hw.dtype)
    latent = transform.inv(moved).detach().to("cpu", torch.float64)
    theta = ((latent - posterior.theta_mean) / posterior.theta_std).to(torch.float32)
    return Rows(theta=theta, nd=nd, rescale=rescale, designs=designs)


@torch.no_grad()
def simulated_truth(cfg, posterior, designs: Designs, truth: torch.Tensor, *, name: str, seed: int,
                    device) -> Simulated:
    """One observation of the truth ``truth`` (the box's parameters in its order, physical) for the set posterior
    ``posterior``, simulated at ``designs`` (``design_of``'s) on the card ``device`` (the module's account of one
    observation of a given truth): its row (``truth_rows``, which refuses a truth past the fine-step guard under the
    cell before anything is simulated), its calls' keys and the seed of its starts' generator drawn from the check
    ``name``'s generator at the seed ``seed``, simulated with torch's generators seeded from the check's seed and left as
    they were. The same truth, check and seed simulated again give the same bits."""
    rows = truth_rows(cfg, posterior, designs, truth)
    generator = check_generator(name, seed)
    training = posterior.manifest.body["training"]
    calls = set_training.split_calls(rows, int(training["call_frames"]), int(training["batch_frames"]))
    keys = [training_rows.pass_keys(generator) for _call in calls]
    word = int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64))
    drawn = Drawn(rows=rows, calls=tuple(calls), keys=tuple(keys), word=word, redrawn=0, past_at_the_step=0)
    with rng.seeded(check_seed(name, seed), torch.device(device)):
        return simulated_at(cfg, posterior, drawn, device=device)


def channel_recordings(batch: SetBatch, row: int = 0) -> list:
    """The recordings of the row ``row`` of the simulated ``batch``, in its slots' order, each variable it keeps put
    back in its channel's units (its trace times its scale plus its offset), float64 on the processor, as an
    inference's file holds them: (frames,) for a recording that keeps one variable, (frames, variables) for one that
    keeps several, its variables in the channels' order; each with whether it is finite: the simulation's reduction
    found it so and every frame is a finite number."""
    held = {}
    for group in batch.groups:
        if int(group.traces.shape[1]) == 1:
            raw = (group.traces[:, 0].double() * torch.exp(group.log_scale[:, 0].double())[:, None]
                   + group.offset[:, 0].double()[:, None])
        else:
            # each variable put back as the one variable's is, a recording's variables on its first axis
            raw = (group.traces.double() * torch.exp(group.log_scale.double())[:, :, None]
                   + group.offset.double()[:, :, None])
        raw, kept = raw.to("cpu"), group.kept.to("cpu")
        for i, (at, slot, finite) in enumerate(zip(group.row.tolist(), group.slot.tolist(), group.finite.tolist())):
            if at != row:
                continue
            trace = raw[i]
            if trace.dim() == 2:
                trace = trace[kept[i]].T.contiguous()
                trace = trace.reshape(-1) if int(trace.shape[1]) == 1 else trace
            held[slot] = (trace, bool(finite) and bool(torch.isfinite(trace).all()))
    return [held[slot] for slot in sorted(held)]


# ── the reading and the draws ────────────────────────────────────────────────────────────────────────────────────────
def _on(batch: SetBatch, device) -> SetBatch:
    groups = tuple(SetGroup(frames=group.frames, **{name: getattr(group, name).to(device) for name in GROUP_FIELDS})
                   for group in batch.groups)
    return SetBatch(groups=groups, designs=batch.designs, rows=batch.rows)


@torch.no_grad()
def read_observations(posterior, simulated: Simulated, *, batch_frames: int) -> tuple[torch.Tensor, list]:
    """The representation of each observation of ``simulated`` by the posterior's encoder, (rows, width) on its device,
    read once, and each recording's in-distribution reading (``set_inference.in_distribution``), in the batch's order,
    its row the observation's among all of ``simulated``'s whatever batch it was read in: read in batches of at most
    ``batch_frames`` frames, a row at least (``set_training.split_batches``), each copied to the encoder's device and
    let go once read."""
    encoder = posterior.encoder
    device = hybrid.device_of(encoder)
    parts = set_training.split_batches(simulated.rows, batch_frames)
    representation, readings, start = [], [], 0
    for part, batch in zip(parts, set_training.cut_call(simulated.batch, parts)):
        tags = simulated.tags[start:start + part.count].to(device)
        held = _on(batch, device)
        read, _readable = encoder(held, tags)
        representation.append(read)
        readings.extend(replace(reading, row=reading.row + start)
                        for reading in set_inference.in_distribution(posterior, held, tags))
        del held, batch
        start += part.count
    return torch.cat(representation), readings


def _draw_batch(estimator, condition: torch.Tensor, n_samples: int) -> tuple[int, int]:
    """How many observations a batch of draws takes, and how many draws of each (the module's account)."""
    rows, device = int(condition.shape[0]), condition.device
    if device.type != "cuda":
        fit = PROCESSOR_DRAWS
    else:
        observations, draws = min(rows, _PROBE_OBSERVATIONS), min(n_samples, _PROBE_DRAWS)
        with torch.random.fork_rng(devices=[device]):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            estimator.sample((draws,), condition[:observations])
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device) - before
        each = max(1.0, set_training.MARGIN * peak / (observations * draws))
        room = DRAW_SHARE * 4 * memory.sim_memory_budget_elements(device, torch.float32)
        fit = min(CARD_DRAWS, max(1, int(room // each)))
    if fit >= n_samples:
        return min(rows, 2 ** int(math.log2(fit // n_samples))), n_samples
    return 1, 2 ** int(math.log2(fit))


@torch.no_grad()
def ranked(estimator, condition: torch.Tensor, truths: torch.Tensor, n_samples: int, *,
           each=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each observation's rank of its truth among ``n_samples`` draws of the flow ``estimator`` given its
    representation (``condition``, a row an observation), for each parameter, the draws' standard deviation, in the
    flow's coordinates (``truths``, a row an observation), and how many of its draws were finite: (rows, parameters)
    int64 and float64, and (rows,) int64, on the processor, a rank the number of finite draws below the truth. Drawn
    from torch's generators, in batches as the module says; the deviation is the finite draws' own, with one degree of
    freedom taken, NaN for one finite draw or none. A draw any of whose numbers is not finite is left out of its
    observation's rank and deviation, in every parameter, and counted; while every draw is finite the ranks and the
    deviations are read as they always were, bit for bit. ``each``, when given, is shown every batch of draws as it
    is drawn, before it is ranked, and changes nothing ranked: called with the first observation of the batch's rows,
    the draws (draws, observations, parameters) and which of them are finite (draws, observations, 1), both the flow's
    own, on its device."""
    rows, params = int(truths.shape[0]), int(truths.shape[1])
    if rows == 0:
        return (torch.zeros((0, params), dtype=torch.int64), torch.zeros((0, params), dtype=torch.float64),
                torch.zeros(0, dtype=torch.int64))
    device = condition.device
    truths = truths.to(device=device, dtype=torch.float32)
    observations, draws = _draw_batch(estimator, condition, n_samples)
    ranks, spreads, finite_draws = [], [], []
    for first in range(0, rows, observations):
        given, truth = condition[first:first + observations], truths[first:first + observations]
        below = torch.zeros(truth.shape, dtype=torch.int64, device=device)
        mean = torch.zeros(truth.shape, dtype=torch.float64, device=device)
        squares = torch.zeros_like(mean)
        seen = 0
        # Each observation's finite draws so far, (observations, 1) float64, once a draw is not finite; None before.
        counted = None
        while seen < n_samples:
            take = min(draws, n_samples - seen)
            drawn = estimator.sample((take,), given)
            finite = torch.isfinite(drawn).all(dim=-1, keepdim=True)
            if each is not None:
                each(first, drawn, finite)
            if counted is None and bool(finite.all()):
                below += (drawn < truth).sum(dim=0)
                values = drawn.to(torch.float64)
                part = values.mean(dim=0)
                # The batch's spread joined to the draws before it, each kept about its own mean.
                total = seen + take
                delta = part - mean
                squares += ((values - part) ** 2).sum(dim=0) + delta ** 2 * (seen * take / total)
                mean += delta * (take / total)
                seen = total
            else:
                # As above, each observation over its own finite draws.
                if counted is None:
                    counted = torch.full((int(truth.shape[0]), 1), float(seen), dtype=torch.float64, device=device)
                below += ((drawn < truth) & finite).sum(dim=0)
                values = torch.where(finite, drawn.to(torch.float64), torch.zeros((), dtype=torch.float64,
                                                                                  device=device))
                got = finite.sum(dim=0).to(torch.float64)
                part = values.sum(dim=0) / got.clamp(min=1.0)
                total = counted + got
                delta = part - mean
                moved = torch.where(finite, values - part, torch.zeros((), dtype=torch.float64, device=device))
                squares += (moved ** 2).sum(dim=0) + delta ** 2 * (counted * got / total.clamp(min=1.0))
                mean += delta * (got / total.clamp(min=1.0))
                counted = total
                seen += take
            del drawn, values
        ranks.append(below.to("cpu"))
        if counted is None:
            finite_draws.append(torch.full((int(truth.shape[0]),), n_samples, dtype=torch.int64))
            spreads.append((squares / (n_samples - 1)).sqrt().to("cpu") if n_samples > 1
                           else torch.full(truth.shape, math.nan, dtype=torch.float64))
        else:
            finite_draws.append(counted[:, 0].round().to("cpu", torch.int64))
            spread = (squares / (counted - 1.0).clamp(min=1.0)).sqrt()
            spreads.append(torch.where(counted > 1.0, spread, torch.full_like(spread, math.nan)).to("cpu"))
    return torch.cat(ranks), torch.cat(spreads), torch.cat(finite_draws)


# ── the results ──────────────────────────────────────────────────────────────────────────────────────────────────────
def central(n_samples: int, level: float) -> tuple[int, int]:
    """The ranks, among ``n_samples`` draws, of a truth inside the central interval of mass ``level``: from the least
    whole number at or above ``n_samples * (1 - level) / 2`` to the largest at or below ``n_samples * (1 + level) / 2``,
    both included, the level read exactly as the decimal it is written as."""
    exact = fractions.Fraction(str(level))
    return math.ceil(n_samples * (1 - exact) / 2), math.floor(n_samples * (1 + exact) / 2)


def coverage_line(level: float, n: int) -> float:
    """The line under ``level`` a coverage over ``n`` observations holds at or above: ``ERRORS_UNDER`` binomial errors
    under it, ``level - 4 * sqrt(level * (1 - level) / n)``."""
    return level - ERRORS_UNDER * math.sqrt(level * (1 - level) / n)


def expected_coverage(n_samples: int, level: float) -> float:
    """The coverage at ``level`` a calibrated posterior gives in expectation over ``n_samples`` draws: its truth's rank
    is uniform over 0 to ``n_samples``, so it is the share of those ranks the central interval holds (``central``),
    ``(hi - lo + 1) / (n_samples + 1)``. At or above the level for 1,000 draws and for 40 at every one of ``LEVELS``;
    under it at some for fewer draws, 47/51 at 0.95 for 50."""
    lo, hi = central(n_samples, level)
    return max(0, hi - lo + 1) / (n_samples + 1)


def _finite_or_none(value) -> "float | None":
    value = float(value)
    return value if math.isfinite(value) else None


def calibration_results(names: Sequence[str], ranks: torch.Tensor, spreads: torch.Tensor, *, n_samples: int,
                        simulated: int, redrawn: int, finite: "torch.Tensor | None" = None,
                        redrawn_as: str = "time_scales_redrawn", temperatures: Sequence[str] = ()) -> dict:
    """The results of a calibration (the module's account) from each read observation's ``ranks`` among ``n_samples``
    draws and its draws' ``spreads``, (read, parameters) each, the parameters ``names`` in the box's order, of
    ``simulated`` observations simulated, ``redrawn`` time scales drawn again, or rows (``redrawn_as`` names which,
    ``redrawn_key``'s): all but the in-distribution shares. ``temperatures`` are the parameters the floor leaves out and
    reports apart, the box's (``SimConfig.assumed_params``), which no spontaneous recording informs.
    ``finite`` holds each observation's finite draws (``ranked``'s; every draw when None): an observation's rank is
    read among its own, one with none is left out of every reading, and the draws left out are counted."""
    read = int(ranks.shape[0])
    counts = None
    if finite is not None:
        finite = torch.as_tensor(finite).to("cpu", torch.int64).reshape(-1)
        if not bool((finite == int(n_samples)).all()):
            counts = finite
    if counts is None:
        each, kept, n_ranked = None, None, read
        lost = {"draws": 0, "observations": 0, "unranked": 0}
    else:
        kept = counts > 0
        each, n_ranked = counts[kept], int(kept.sum())
        lost = {"draws": int((int(n_samples) - counts).sum()), "observations": int((counts < int(n_samples)).sum()),
                "unranked": read - n_ranked}
    parameters = []
    for k, name in enumerate(names):
        rank = ranks[:, k].to("cpu", torch.int64)
        if each is not None:
            rank = rank[kept]
        coverage = []
        for level in LEVELS:
            if each is None:
                lo, hi = central(n_samples, level)
                expected = expected_coverage(n_samples, level)
            else:
                ends = {n: central(n, level) for n in torch.unique(each).tolist()}
                lo = torch.tensor([ends[n][0] for n in each.tolist()], dtype=torch.int64)
                hi = torch.tensor([ends[n][1] for n in each.tolist()], dtype=torch.int64)
                expected = (sum(expected_coverage(n, level) for n in each.tolist()) / n_ranked if n_ranked
                            else level)
            if n_ranked:
                share = int(((rank >= lo) & (rank <= hi)).sum()) / n_ranked
                line = coverage_line(min(level, expected), n_ranked)
                coverage.append({"level": level, "coverage": share, "line": line, "holds": bool(share >= line)})
            else:
                coverage.append({"level": level, "coverage": None, "line": None, "holds": False})
        if each is None:
            histogram = torch.bincount((rank * BINS) // (n_samples + 1), minlength=BINS).tolist()
            narrowed = _finite_or_none(spreads[:, k].mean()) if read else None
        else:
            histogram = torch.bincount((rank * BINS) // (each + 1), minlength=BINS).tolist()
            column = spreads[:, k].to("cpu", torch.float64)[kept]
            column = column[torch.isfinite(column)]
            narrowed = _finite_or_none(column.mean()) if column.numel() else None
        errors = [abs(entry["coverage"] - entry["level"]) for entry in coverage if entry["coverage"] is not None]
        parameters.append({"name": name, "coverage": coverage, "holds": all(entry["holds"] for entry in coverage),
                           "rank_histogram": [int(count) for count in histogram],
                           "mean_coverage_error": sum(errors) / len(errors) if errors else None,
                           "narrowing": narrowed})
    narrowing = {entry["name"]: entry["narrowing"] for entry in parameters}
    floor = [name for name in names if name not in temperatures]
    spread = [narrowing[name] for name in floor]
    warm = [narrowing[name] for name in names if name in temperatures]
    return {"n_samples": int(n_samples),
            "observations": {"simulated": int(simulated), "read": read, "left_out": int(simulated) - read,
                             redrawn_as: int(redrawn)},
            "parameters": parameters,
            "passes": bool(read) and all(entry["holds"] for entry in parameters),
            "floor": {"parameters": floor,
                      "spread": sum(spread) / len(spread) if spread and None not in spread else None,
                      "temperature": sum(warm) / len(warm) if warm and None not in warm else None},
            "non_finite_draws": lost}


def in_distribution_shares(readings: Sequence, element_spread: bool) -> dict:
    """The share of the finite recordings of ``readings`` (``set_inference.in_distribution``'s) each part flags: past
    the element's distance threshold, past the numbers' excursion threshold (both None without an ``element_spread``),
    past the range the training read, and any of them."""
    finite = [reading for reading in readings if reading.finite]
    count = len(finite)

    def share(flags) -> "float | None":
        return sum(1 for flag in flags if flag) / count if count else None

    def past(value, threshold) -> bool:
        return value is not None and threshold is not None and value > threshold

    return {"recordings": count,
            "distance": share(past(r.distance, r.distance_threshold) for r in finite) if element_spread else None,
            "excursion": share(past(r.excursion, r.excursion_threshold) for r in finite) if element_spread else None,
            "range": share(bool(r.past_range) for r in finite), "any": share(r.outside for r in finite),
            "element_spread": bool(element_spread)}


def _described(results: dict, design: str, at: str = "") -> str:
    """The results as lines to read: each parameter's coverage at each level, its narrowing and whether it holds; the
    floor; and the verdict. ``at``, put after the design's name, says the step they were read at (" at half the
    step"); it is empty for a calibration at the step alone."""
    def shown(value, spec: str = ".3f") -> str:
        return "-" if value is None else format(value, spec)
    parameters = results["parameters"]
    width = max((len(entry["name"]) for entry in parameters), default=0)
    head = "  ".join(f"{level:g}".rjust(5) for level in LEVELS)
    lines = [f"[sets] coverage at the design '{design}'{at} (levels {head}), narrowing:"]
    for entry in parameters:
        cells = "  ".join(shown(level["coverage"]).rjust(5) for level in entry["coverage"])
        lines.append(f"  {entry['name']:<{width}s}  {cells}  {shown(entry['narrowing'])}"
                     + ("" if entry["holds"] else "  under the line"))
    floor = results["floor"]
    lines.append(f"[sets] the floor's reading{at}, the narrowing over {len(floor['parameters'])} parameters: "
                 f"{shown(floor['spread'])}" + ("" if floor["temperature"] is None else
                                               f"; the temperature's, apart: {shown(floor['temperature'])}"))
    lines.append(f"[sets] the design '{design}'{at} " + ("passes: no parameter's coverage lies under its line."
                                                         if results["passes"] else "does not pass."))
    return "\n".join(lines)


def ranked_results(posterior, representation: torch.Tensor, readable: torch.Tensor, theta: torch.Tensor, *,
                   n_samples: int, seed: int, names: Sequence[str], simulated: int, redrawn: int, redrawn_as: str,
                   temperatures: Sequence[str], each=None) -> dict:
    """The calibration's results (``calibration_results``) of the observations ``readable`` marks among those whose
    representations are ``representation`` and whose truths are ``theta``: ``n_samples`` draws of each ranked
    (``ranked``) from torch's generators seeded from the calibration draws' own seed (``check_seed(DRAWS, seed)``).
    ``each``, when given, is handed to the ranking, which shows it every batch of draws, the observations counted
    among the readable ones alone; None shows it nothing, and the ranks are read as they always were. ``temperatures``
    are the results'."""
    condition = representation[readable.to(representation.device)]
    with rng.seeded(check_seed(DRAWS, seed), condition.device):
        ranks, spreads, finite = ranked(posterior.estimator, condition, theta[readable], n_samples, each=each)
    return calibration_results(names, ranks, spreads, n_samples=n_samples, simulated=simulated, redrawn=redrawn,
                               finite=finite, redrawn_as=redrawn_as, temperatures=temperatures)


def say_lost(lost: dict, reading: str = "") -> None:
    """Warn of the flow's draws that were not finite (``non_finite_draws``), when there were any; ``reading`` names the
    reading they were drawn for, nothing for a calibration at the step alone. The identifiability report warns of each
    of its readings by it."""
    if lost["draws"]:
        log.warning(f"[sets] {lost['draws']:,} of the flow's draws{reading}, at {lost['observations']:,} observations, "
                    f"were not finite: each is left out of its observation's ranks and spread, which are read over its "
                    f"finite draws alone" + (f"; {lost['unranked']:,} observations had none, and are left out of "
                                             f"every reading." if lost["unranked"] else "."))


# ── the calibration ──────────────────────────────────────────────────────────────────────────────────────────────────
@public_entry
def calibrate_sets(cfg, posterior, design, *, variables=None, observations: int = OBSERVATIONS,
                   n_samples: int = N_SAMPLES, seed: "int | None" = None, half_step: bool = False, device="cuda",
                   name: str = "", note: str = "", store=None, if_name_taken: str = "refuse"):
    """The set posterior ``posterior`` (a ``LoadedSetPosterior``) calibrated at the design the experiment ``design``
    gives (the module's account), each of its recordings keeping the variables ``variables`` names, for None every
    variable the posterior was trained on, or a narrowed posterior's round's
    (``set_inference.variables_asked``), and hiding the others, as a training hides a variable its design does not keep:
    ``observations`` observations simulated on the card ``device`` from the seed ``seed`` (one drawn and recorded when
    None), ``n_samples`` draws of each; with ``half_step``, simulated at half the step and read beside a control at the
    step, both in the one record (the module's account of the half step). The record's configuration holds the
    variables read, in the channels' order.
    The record is written to ``store`` (the process's store when None) under ``name``, with ``note``
    (``if_name_taken`` says what is done with a name another calibration takes meanwhile), and read back.

    Refused before anything is simulated: a number of observations or of draws below 1, each under its own key; a
    device that is not a card, under the device; a seed out of its range; a name that is taken; a design the posterior
    cannot be calibrated at (``design_of``), or that cannot be written as its file, under the design, and a model that
    is not one of one's own, under the model; the variables as an inference refuses them, under the variables and the
    variables drawn; a prior the posterior was trained from that cannot be read, under the posterior; and no card
    available, under the device."""
    store = resolve_store(store)
    count = require_at_least("observations", observations, 1)
    n = require_at_least("n_samples", n_samples, 1)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"A calibration of a set posterior simulates its observations on the card alone; got the device "
                      f"{device!r}.", field="device")
    drawn = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn else seed)
    store.assert_name_free("calibration", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    variables = set_inference.variables_asked(posterior, variables)
    designs = design_of(cfg, posterior, design, variables=variables)
    subset = experiments.subset_of(design, variables)
    held_design = design_record(design)
    label = posterior.name or posterior.id
    reference = posterior.manifest.parents.get("prior")
    try:
        prior = set_records.load_training_prior(store, cfg, reference)
    except Refusal as error:
        raise Refusal(f"The posterior '{label}' was trained from the prior {reference!r}, which cannot be read: "
                      f"{str(error).rstrip('.')}.", field="posterior") from None
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and a calibration of a set posterior simulates its "
                      "observations on the card.", field="device")
    at_half = bool(half_step)
    log.info(f"[sets] calibrating the posterior '{label}' at the design '{design.name}'"
             + (" at half the step" if at_half else "")
             + (f", reading {', '.join(subset)}" if len(design.channels) > 1 else "")
             + f": {count:,} observations simulated"
             + (" at half the step and again at the step, its control" if at_half else "")
             + f", {n:,} draws each, seed {seed}" + (" (drawn)." if drawn else "."))
    batch_frames = int(posterior.manifest.body["training"]["batch_frames"])
    if at_half:
        observed, read = _read_at_both_steps(cfg, posterior, prior, designs, count=count, seed=seed, device=card,
                                             batch_frames=batch_frames)
        readable = read[HALF_STEP][2] & read[1][2]
        rows, redrawn = observed.rows, observed.redrawn
        # Each reading's in-distribution shares count the recordings finite at both steps alone, like with like.
        finite = [{(one.row, one.slot) for one in readings if one.finite} for _read, readings, _at in read.values()]
        both = finite[0] & finite[1]
        read = {divisor: (representation, [one for one in readings if (one.row, one.slot) in both], at)
                for divisor, (representation, readings, at) in read.items()}
    else:
        simulated = simulated_observations(cfg, posterior, prior, designs, count=count, name=CHECK, seed=seed,
                                           device=card)
        representation, readings = read_observations(posterior, simulated, batch_frames=batch_frames)
        read = {1: (representation, readings, simulated.readable)}
        readable = simulated.readable
        rows, redrawn = simulated.rows, simulated.redrawn
    left_out = count - int(readable.sum())
    log.info(f"[sets] {count - left_out:,} of the {count:,} observations read" + (" at both steps" if at_half else "")
             + (f"; {left_out:,} left out, none of their recordings finite"
                + (" at one step or both." if at_half else ".") if left_out else "."))
    names = list(cfg.params_dict) + list(cfg.rescale_params)
    redrawn_as = redrawn_key(posterior)
    # Each step's reading, the one at half the step first: its ranks and its in-distribution shares.
    readings_at = {divisor: {**ranked_results(posterior, representation, readable, rows.theta, n_samples=n,
                                              seed=seed, names=names, simulated=rows.count, redrawn=redrawn,
                                              redrawn_as=redrawn_as, temperatures=cfg.assumed_params),
                             "in_distribution": in_distribution_shares(readings, posterior.spread is not None)}
                   for divisor, (representation, readings, _readable) in read.items()}
    results = {"mode": "sets", "check": CHECK, "design": held_design, "seed": seed}
    if at_half:
        # The reading at half the step decides; its control at the step is kept beside it.
        results["step_divisor"] = HALF_STEP
        results.update(readings_at[HALF_STEP])
        results["observations"][f"{redrawn_as}_at_the_step"] = int(observed.past_at_the_step)
        control = readings_at[1]
        results["control"] = {"step_divisor": 1, **{key: control[key] for key in ("parameters", "passes", "floor",
                                                                                  "non_finite_draws",
                                                                                  "in_distribution")}}
        say_lost(results["non_finite_draws"], " at half the step")
        say_lost(results["control"]["non_finite_draws"], " in the control at the step")
    else:
        results.update(readings_at[1])
        say_lost(results["non_finite_draws"])
    if any(expected_coverage(n, level) < level for level in LEVELS):
        log.info(f"[sets] at {n:,} draws a calibrated posterior's expected coverage lies under some levels (at 0.95, "
                 f"{expected_coverage(n, 0.95):.4f}): each line there is taken under that expected coverage instead.")
    if set_inference.narrowed_region(posterior) is not None:
        results["accepted"] = set_inference.accepted_of(posterior)
    log.info(_described(results, design.name, " at half the step" if at_half else ""))
    if at_half:
        log.info("[sets] the control: the same truths, keys and starts simulated at the step, and read as above.")
        log.info(_described(results["control"], design.name, " at the step"))
    with store.create("calibration", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = {"posterior": posterior.id, "prior": prior.id}
        w.config.update({"observations": count, "n_samples": n, "seed": seed, "variables": list(subset)})
        if at_half:
            w.config["half_step"] = True
        w.body = {"results": results}
    return store.load_calibration(w.id)


def _read_at_both_steps(cfg, posterior, prior, designs: Designs, *, count: int, seed: int, device,
                        batch_frames: int) -> tuple[Drawn, dict]:
    """A calibration at half the step's observations (the module's account of the half step): ``count`` drawn once at
    the calibration's name and the seed ``seed``, the guard read at half the step, then simulated at half the step on
    the card ``device`` and read, and at the step and read, in batches of at most ``batch_frames`` frames, the
    processor's copy of each step's recordings let go before the next is simulated. The draws, and for each step
    divisor, ``HALF_STEP`` first, the representations, the in-distribution readings and which observations are
    readable."""
    observed = drawn_observations(cfg, posterior, prior, designs, count=count, name=CHECK, seed=seed, device=device,
                                  step_divisor=HALF_STEP)
    read = {}
    for divisor in (HALF_STEP, 1):
        simulated = simulated_at(cfg, posterior, observed, device=device, step_divisor=divisor)
        representation, readings = read_observations(posterior, simulated, batch_frames=batch_frames)
        read[divisor] = (representation, readings, simulated.readable)
        del simulated
    return observed, read
