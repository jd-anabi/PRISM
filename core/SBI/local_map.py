"""The local map and the rough report: what a set posterior's representation (the map), or the statistic sets alone (the
rough report), can learn of each parameter near a few points, read from how it moves as the parameters move against
how much it varies between replicate simulations at each point (``identifiability``, the arithmetic).

ONE POINT'S REPLICATES (``Common``, ``common_numbers``, ``Replicates``). A point's replicates are rows of one set
simulation call at one design repeated, a row a replicate, every row one parameter set. Every call of a point's
neighbours is made under the same random numbers: the same dynamics key and measurement-noise key, and the starts drawn
from a generator made anew at the same word for each call, so that replicate r reads the same normals and the same
start at every neighbour (the point's own call is made under numbers of its own, ``derivatives``). That holds because
the calls' order of recordings is the same in each: the set simulation call orders a call's recordings by their
length, then by their stride (the fine steps a frame of their row's time scale takes), then by row and slot, and draws
each recording's normals and its start by its place in that order. With every row at one parameter set every row has
one stride, and replicate r stands at the same place in every call. Rows at different parameter sets could have
different strides, and one row whose stride changed would move every row on one side of it to another place, so that
replicates would trade their numbers between calls unseen; such a call is refused. Even so, a time scale that changes
the stride from one call to the next changes the fine steps a frame takes, so that the normals fall at other times of
the recording: each point's record says the stride its own call ran at and which parameters' steps changed it. The
keys and the word are drawn from a generator as a calibration draws its observations' (``common_numbers``): the keys
first, then the word.

THE READERS (``RepresentationReader``, ``StatisticsReader``). Each reads a batch into one row of numbers a replicate,
float64 on the processor, and says which rows it can use: under both, a row usable only when every one of its
recordings is finite, so that no replicate is read over fewer recordings at one end of a difference than at the other,
a jump its caller could not see. The representation reader gives what a set posterior's encoder makes of each row, read
as a calibration reads its observations (``set_calibration.read_observations``). The statistics reader lays out each
slot in the design's order: the recording's numbers (the chosen sets' columns), then its offset for each variable,
then its log scale for each variable, a slot the design leaves empty all zeros.

THE POINTS (``Point``, ``points_of``, ``BoxDraws``). A map is read at a few points: with no cell named, every cell file
of the model's folder of cells that holds every parameter of the box, in the files' order, a cell whose values another's
repeat read once and named by both (a file that does not parse is left out, warned of); then ``PRIOR_DRAWS`` draws of
the prior, each numbered from 1. A point is kept when every step about it stays inside the box (each coordinate's
farthest step by the route read: a difference's step, or a cloud's ``CLOUD_TRUNCATION`` spreads, inside its ends), and
when every time scale it simulates keeps the design's longest recording inside the simulator's fine-step guard, as the
set trainer holds its rows (``set_calibration.GuardAtTheClock``): a cell the box reads that is not is left out, saying
why; a cell named that is not is refused under the cell, naming the cell and the parameter; and a draw that is not is
drawn again from the same stream, counted, and refused under the draws after ``POINT_REDRAWS`` rounds.
The draws are a set posterior's own prior's for the map, inside its region for a narrowed one
(``set_calibration.row_draws``); for the rough report a prior's when one is given, else the box drawn uniformly as its
bijection places it, log-uniform for the parameters in a log box and uniform for the rest (``BoxDraws``), a time scale
past the guard at the design drawn again.

THE COORDINATES. Each parameter is read in its log where the box's low end is above 0 and as it is where the box
reaches 0 (``identifiability.logged``), over its spread: the standard deviation of its coordinate over
``SPREAD_DRAWS`` draws of the points' own prior, so that a step of 1 is one prior standard deviation. The step of a
difference (``STEP``) and the spread of a cloud's offsets (``CLOUD_SPREAD``) are in these units.

THE DERIVATIVES AT A POINT (``derivatives``). The point's replicates are simulated, by differences, at each
parameter's coordinate stepped by +h and by -h, or, by a cloud, at ``CLOUD_CALLS`` offsets, each normal of spread
``CLOUD_SPREAD``, cut at ``CLOUD_TRUNCATION`` spreads (``cloud_offsets``), all under the point's common numbers, drawn
first; and at the point itself, in a call of its own under common numbers of its own, drawn after them. Every reader
reads every call; a replicate is read only where every reader can use it in every call, so that each reader's
difference or line is taken over the same replicates, and one left out of any is left out of all. Each reader's
numbers are whitened by their spread over the replicates of the point's own call. That call is apart from the steps
because a whitening made from the steps' own random numbers would share their noise: where a parameter moves that noise
(a time scale, a scale, a temperature), its differences move along the very replicates the whitening was made from,
the noise taken off its information is read as the inverse-Wishart factor times itself, and the rest is counted as
information. From a call of its own the whitening is independent of the differences and of their spread, and the
factor makes both unbiased (``identifiability``'s account). Each point's record says so. A number that repeats others
(those kept before it explain all but ``identifiability.UNEXPLAINED_FLOOR`` of its variance) is left out of the
whitening, and the record counts it. A point whose whitening keeps no number (every one varying at most
``identifiability.FLOOR_VARIANCE`` over the replicates) is not read, as one whose replicates left too few: its record
says why, and the points after it are read. Each reading is taken again over each half of the
replicates read, under the point's one whitening: the principal angles between the two halves' weakest directions are
the point's noise angles, how far those directions turn by the replicates' noise alone, which say whether an angle
between two points is a turning or noise; each half holds half the replicates, so the noise angles read wider than the
whole point's own noise. Differences are the default route of both: a cloud reads the same slopes, but the curvature
of the reader's response, which every replicate of a call shares, falls into its residuals as a spread of their slopes
squared, so that a cloud overstates what is learned of the parameters that are weakly learned.

THE MAP AND THE ROUGH REPORT (``map_sets``, ``rough_sets``). Each is a record of kind diagnostic, of the sets of
recordings, its variant "local map" or "rough report": each point's values, its replicates left out, the stride its
call ran at and the parameters whose step changed it (by a cloud, the calls that ran at another), the call its
whitening was made from (``WHITENING_CALL``), and each reading's width, the numbers dropped and those left out for
repeating others, the shrinkage, the whitening's factor and its relative error, each parameter's information (the
Fisher matrix's diagonal entry) and its standard error (by differences; a cloud gives none), its parts from the mean
and from the scatter, the freedoms of the halves' whitenings the scatter was read under, or why it was not read, each
parameter's noise taken off, the Fisher matrix, its two parts, and its eigenvalues, weakest directions and noise
angles; the map of an average one reading a member and their mean beside them (the members' means of the mean's part
alone where any member's scatter is not read); and the principal angles between the weakest directions of each pair
of points. By differences the information is a normal reader's, what moves the mean of the reader's numbers and what
moves their covariance, the numbers' higher moments not counted; by a cloud, and under a whitening with no halves,
it is the mean's alone, and the record's limits say so (``CLOUD_LIMIT``, ``NO_HALVES_LIMIT``; ``identifiability``'s
account). A record's keys are written sorted, so the record names the box's parameters in its order beside every
matrix in it. Both run on the card alone: the set simulation call has no processor's copy.

Nothing here reads a configuration constant: the replicates, the points, the route, the step and the cloud's sizes are
arguments of the two stages, the values below their defaults.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import numbers
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import provenance
from core.artifacts.store import check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager, input_files
from core.refusals import Refusal, default_clause, require_at_least
from core.runs import public_entry
from core.SBI import (clock, design_draws, identifiability, set_calibration, set_inference, set_models, set_records,
                      set_training, training_rows)
from core.SBI.design_draws import Designs
from core.SBI.set_simulation import SetBatch, SetSimulator

log = logging.getLogger(__name__)

#: The replicates read at a point, a row of one call each.
REPLICATES: int = 1024
#: The fewest replicates a point is read with.
FEWEST_REPLICATES: int = 8
#: The step of a central difference, in the coordinates over the prior's spread.
STEP: float = 0.03
#: The calls of a cloud, each its replicates at offsets of their own about the point.
CLOUD_CALLS: int = 32
#: The spread of a cloud's offsets, in the coordinates over the prior's spread.
CLOUD_SPREAD: float = 0.05
#: A cloud's offsets are normal, cut at this many spreads.
CLOUD_TRUNCATION: float = 3.0
#: The two ways the derivatives are read: by central differences and by a cloud of offsets.
ROUTES: tuple[str, ...] = ("differences", "cloud")
#: The route the map and the rough report read by when none is given: differences, since a cloud overstates what is
#: learned of the weakly learned parameters (the module's account).
MAP_ROUTE: str = "differences"
ROUGH_ROUTE: str = "differences"
#: The points drawn from the prior beside the cells.
PRIOR_DRAWS: int = 8
#: The times a draw too near the box's edge or the guard is drawn again before the draws are refused.
POINT_REDRAWS: int = 100
#: The draws of the prior each coordinate's spread is read from.
SPREAD_DRAWS: int = 65_536
#: The variants of the two records.
VARIANT_MAP: str = "local map"
VARIANT_ROUGH: str = "rough report"
#: What every reading of the map and of the rough report holds to, said at the end of each one's limit.
READING_LIMIT: str = ("Each parameter's information is a normal reader's, what moves the mean of the reader's numbers "
                      "and what moves their covariance, read with the covariance measured: what the numbers carry "
                      "beyond those two is not counted, so that it is a lower bound on what the reader carries where "
                      "their higher moments move. A direction among eigenvalues within noise of one another is not "
                      "determined: an angle between two points no wider than their noise angles is noise, not a "
                      "turning.")
#: What a record read by a cloud holds to besides, its own line among its limits.
CLOUD_LIMIT: str = ("Read by a cloud, each parameter's information is what moves the reader's mean alone, a lower "
                    "bound on what the reader carries: a cloud reads no information from the reader's scatter, so that "
                    "a parameter that moves only the spread of its numbers reads 0.")
#: What a record by differences holds to besides where a reading's whitening had no halves, its own line among its
#: limits.
NO_HALVES_LIMIT: str = ("Where a reading's whitening has no halves (each half of the point's replicates outnumbering "
                        "the numbers kept by fewer than five, or its covariance shrunk), its information is what moves "
                        "the reader's mean alone, with the mean's error: a lower bound on what the reader carries "
                        "where the covariance was taken as it is, and biased by a factor no reading knows where it was "
                        "shrunk. The scatter is read under the whitenings of the two halves, made apart, and one "
                        "whitening serving both would square its own noise into the reading with no honest error. Each "
                        "such reading says why.")
#: Why a reading by a cloud reads no scatter, as its record says it.
CLOUD_UNREAD: str = "a cloud reads the information in the reader's mean alone"
#: What each record holds to, in its own words.
MAP_LIMIT: str = ("The map holds at its points alone, for the representation learned, at the design and variables "
                  "read; a direction weak at every point tested may be strong elsewhere. " + READING_LIMIT)
ROUGH_LIMIT: str = ("This report sees only what the generic set's and the between set's numbers, and each variable's "
                    "offset and scale, see of the recordings: a trained posterior's representation may see more or "
                    "less, and nothing here gates a training. " + READING_LIMIT)
#: What each point's record says of the call its whitening was made from (the module's account).
WHITENING_CALL: str = "the point's own call, under random numbers of its own, apart from its steps'"
#: The names the points, the spread and the replicates' numbers are drawn from at a seed (``set_calibration``'s
#: generators).
POINTS: str = "identifiability points"
SPREAD: str = "identifiability spread"
REPLICATE_NUMBERS: str = "identifiability replicates"


# ── one point's replicates ───────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Common:
    """The random numbers every call of a point and its neighbours is made under: the dynamics ``key`` and the
    measurement-noise ``noise_key``, two 32-bit words each, and the ``word`` the starts' generator is made at."""
    key: tuple[int, int]
    noise_key: tuple[int, int]
    word: int


def common_numbers(generator: torch.Generator) -> Common:
    """The common random numbers drawn from ``generator``: its keys as a pass draws them (``training_rows.pass_keys``),
    then the starts' word as a calibration draws its observations' after them."""
    key, noise_key = training_rows.pass_keys(generator)
    word = int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64, device=generator.device))
    return Common(key=(int(key[0]), int(key[1])), noise_key=(int(noise_key[0]), int(noise_key[1])), word=word)


def _repeated(designs: Designs, rows: int) -> Designs:
    """The one design of ``designs`` repeated for ``rows`` rows, every field of it."""
    return replace(designs, **{name: getattr(designs, name).expand(rows, *getattr(designs, name).shape[1:]).clone()
                               for name in design_draws.DESIGN_FIELDS})


class Replicates:
    """One point's replicates (the module's account): the box of ``cfg`` (its non-dimensional parameters, then its
    dimensional ones, in its order) simulated by ``simulator`` (a ``set_simulation.SetSimulator``, or what simulates as
    it does) at the one design of ``designs``, under ``common``. A ValueError for designs of other than one row."""

    def __init__(self, cfg, simulator, designs: Designs, *, common: Common):
        if int(designs.present.shape[0]) != 1:
            raise ValueError(f"A point's replicates are simulated at one design; got {int(designs.present.shape[0])} "
                             f"rows of designs.")
        if not bool(designs.present.any()):
            raise ValueError("The design holds no recording: a point's replicates simulate one at least.")
        self.names = list(cfg.params_dict) + list(cfg.rescale_params)
        self.nd_names = list(cfg.params_dict)
        self.model_names = list(registry.get(cfg.model).compiled.param_names)
        self.simulator, self.designs, self.common = simulator, designs, common

    def simulate(self, physical: np.ndarray) -> SetBatch:
        """The batch of ``physical`` (rows, the box's parameters in its order, physical), one call of that many rows,
        a row a replicate, each at the one design, its parameters the simulator's (``set_training.to_typed``), under
        the common keys and with its starts drawn from a generator made anew at the common word. A ValueError for
        values that are not (rows, the box's parameters), finite, one row at least, and for rows that are not one
        parameter set: the set simulation call orders a call's recordings by their stride, which each row's time scale
        sets, before their row, so rows at different parameter sets could move replicates between places and the
        common numbers would be lost unseen (the module's account)."""
        values = np.asarray(physical, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(self.names):
            raise ValueError(f"The parameter sets are (rows, {len(self.names)}), a row a replicate and the box's "
                             f"parameters in its order, {', '.join(self.names)}; got {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError("Every parameter of every replicate is a finite number.")
        if not (values == values[0]).all():
            raise ValueError("A call's replicates are one parameter set, every row the same: the simulation orders a "
                             "call's recordings by the fine steps each row's time scale takes a frame before it orders "
                             "them by row, and draws each recording's random numbers by its place, so rows at "
                             "different parameter sets could trade their numbers between calls.")
        nd, rescale = set_training.to_typed(torch.from_numpy(values), self.nd_names, self.model_names)
        rows = int(values.shape[0])
        return self.simulator.simulate(nd, rescale, _repeated(self.designs, rows), key=self.common.key,
                                       noise_key=self.common.noise_key,
                                       rng=np.random.RandomState(self.common.word))


# ── the readers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _numbers(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to("cpu", torch.float64).numpy()


def _every_recording_finite(batch: SetBatch) -> np.ndarray:
    """Whether each row of ``batch`` holds a recording and every one of its recordings is finite, (rows,) bool."""
    rows = int(batch.rows)
    held = np.zeros(rows, dtype=np.int64)
    finite = np.ones(rows, dtype=bool)
    for group in batch.groups:
        row = group.row.detach().to("cpu").numpy()
        np.add.at(held, row, 1)
        finite[row[~group.finite.detach().to("cpu").numpy()]] = False
    return finite & (held > 0)


class RepresentationReader:
    """The representation a set posterior's encoder makes of each row of a batch (the module's account): ``posterior``,
    a set posterior; ``batch_frames``, the frames read at once at most, a row at least."""

    def __init__(self, posterior, *, batch_frames: int):
        if (not isinstance(batch_frames, numbers.Integral) or isinstance(batch_frames, (bool, np.bool_))
                or batch_frames < 1):
            raise ValueError(f"The frames read at once are a whole number, 1 or more; got {batch_frames!r}.")
        self.posterior, self.batch_frames = posterior, int(batch_frames)

    def __call__(self, batch: SetBatch) -> tuple[np.ndarray, np.ndarray]:
        """``(values, usable)``: the encoder's output for each row of ``batch``, (rows, width) float64 on the
        processor, and whether every recording of each row is finite, (rows,) bool. A row with a recording that is not
        finite is still read, as the encoder reads it, over its finite recordings; it is not usable."""
        rows = int(batch.rows)
        nothing = torch.zeros((rows, 0))
        readable = set_calibration.readable_rows(batch)
        simulated = set_calibration.Simulated(
            rows=set_training.Rows(theta=nothing, nd=nothing, rescale=nothing, designs=batch.designs),
            physical=nothing, batch=batch, tags=design_draws.tag_features(batch.designs, self.posterior.family),
            readable=readable, redrawn=0)
        with torch.no_grad():
            representation, _readings = set_calibration.read_observations(self.posterior, simulated,
                                                                          batch_frames=self.batch_frames)
        return _numbers(representation), _every_recording_finite(batch)


class StatisticsReader:
    """The rough statistics of each row of a batch, laid out slot by slot in the design's order (the module's
    account)."""

    def __call__(self, batch: SetBatch) -> tuple[np.ndarray, np.ndarray]:
        """``(values, usable)``: each row's slots, each its numbers, then its offset for each variable, then its log
        scale for each variable, a slot the design leaves empty all zeros, (rows, slots times the numbers' width and two
        a variable) float64 on the processor; and whether every recording of each row is finite, (rows,) bool. A
        ValueError for a batch that holds no recording."""
        if not batch.groups:
            raise ValueError("The batch holds no recording: a reader reads one at least.")
        rows, slots = int(batch.rows), int(batch.designs.present.shape[1])
        width = int(batch.groups[0].statistics.shape[1])
        variables = int(batch.groups[0].offset.shape[1])
        block = width + 2 * variables
        values = np.zeros((rows, slots, block), dtype=np.float64)
        for group in batch.groups:
            row = group.row.detach().to("cpu").numpy()
            slot = group.slot.detach().to("cpu").numpy()
            values[row, slot, :width] = _numbers(group.statistics)
            values[row, slot, width:width + variables] = _numbers(group.offset)
            values[row, slot, width + variables:] = _numbers(group.log_scale)
        return values.reshape(rows, slots * block), _every_recording_finite(batch)


# ── the points ───────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class Point:
    """A point a map is read at: its ``source``, "cell" or "prior"; the ``cells`` whose values it is, by their names,
    none for a draw; the ``draw``, numbered from 1, None for a cell; ``physical``, the box's parameters in its order,
    float64; ``redrawn``, the draws made again before it was kept; and ``files``, its cells' files, each its path and its
    bytes as they were read."""
    source: str
    cells: tuple[str, ...]
    draw: int | None
    physical: np.ndarray
    redrawn: int
    files: tuple[tuple[str, bytes], ...] = ()

    @property
    def label(self) -> str:
        """What the point is called in a record: its cells' names, or its draw's number."""
        return ", ".join(self.cells) if self.cells else f"draw {self.draw}"


def _names(cfg) -> list[str]:
    return list(cfg.params_dict) + list(cfg.rescale_params)


def _limits(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Each parameter's box, its low and its high end, physical, in the box's order."""
    boxes = [limits for _value, limits in list(cfg.params_dict.values()) + list(cfg.rescale_params.values())]
    return (np.array([float(lo) for lo, _hi in boxes], dtype=np.float64),
            np.array([float(hi) for _lo, hi in boxes], dtype=np.float64))


class BoxDraws:
    """The box of ``cfg`` drawn uniformly as its bijection places it (the module's account): each parameter
    log-uniform where ``set_training.log_params_of`` puts it in a log box, uniform where not, drawn from torch's
    generator on the processor; a time scale that takes the design's longest recording past the fine-step guard, at the
    clock the set simulation call reads for ``experiment``, drawn again, counted in ``redrawn``."""

    def __init__(self, cfg, experiment):
        self.names, self.all = list(cfg.params_dict), _names(cfg)
        self.model_names = list(registry.get(cfg.model).compiled.param_names)
        logs = set(set_training.log_params_of(cfg))
        lo, hi = _limits(cfg)
        self.logged = torch.tensor([name in logs for name in self.all], dtype=torch.bool)
        self.low = torch.from_numpy(np.where(self.logged.numpy(), np.log(np.where(self.logged.numpy(), lo, 1.0)), lo))
        self.high = torch.from_numpy(np.where(self.logged.numpy(), np.log(np.where(self.logged.numpy(), hi, 1.0)),
                                              hi))
        self.t_index = len(self.names) + int(cfg.rescale_idx["t_scale"])
        self.guard = set_calibration.GuardAtTheClock.for_experiment(cfg, None, experiment, (), log_params=(),
                                                                    model_names=())
        self.redrawn = 0

    def _placed(self, columns) -> torch.Tensor:
        """A draw of each of ``columns``' parameters for each row of a uniform (rows, len(columns)) of torch's."""
        u = torch.rand((int(columns[0]), len(columns[1])), dtype=torch.float64)
        index = torch.as_tensor(columns[1], dtype=torch.int64)
        coords = self.low[index] + u * (self.high[index] - self.low[index])
        return torch.where(self.logged[index], torch.exp(coords), coords)

    def chunk(self, generator: torch.Generator, rows: int = set_training.CHUNK_ROWS,
              designs: "Designs | None" = None) -> set_training.Rows:
        """``rows`` rows at ``designs`` (one design repeated for every row, or one a row; ``generator`` is read for
        nothing, since no design is drawn): their parameters drawn, then each time scale past the guard drawn again
        until none is, each counted. A refusal under the experiment when ``set_training.REDRAW_ROUNDS`` rounds leave
        one past it; a ValueError for no designs."""
        if designs is None:
            raise ValueError("The box is drawn at a design given: it draws none.")
        if int(designs.frames.shape[0]) == 1:
            designs = _repeated(designs, rows)
        physical = self._placed((rows, list(range(len(self.all)))))
        longest = designs.frames.max(dim=1).values
        past = self.guard.past_the_guard(physical[:, self.t_index], longest)
        rounds = 0
        while bool(past.any()):
            rounds += 1
            if rounds > set_training.REDRAW_ROUNDS:
                raise Refusal(f"Time scales drawn {set_training.REDRAW_ROUNDS:,} times over from the box still take a "
                              f"recording past the simulator's fine-step guard: the experiment's recordings are too "
                              f"long for the box's time scales at this frame interval. Shorten its recordings, or "
                              f"narrow the box's time scales.", field="experiment")
            count = int(past.sum())
            physical[past, self.t_index] = self._placed((count, [self.t_index]))[:, 0]
            self.redrawn += count
            past = self.guard.past_the_guard(physical[:, self.t_index], longest)
        nd, rescale = set_training.to_typed(physical, self.names, self.model_names)
        return set_training.Rows(theta=physical.to(torch.float32), nd=nd, rescale=rescale, designs=designs)


def _cell_path(cfg, name) -> Path:
    """The file of the cell ``name`` in the model's folder of cells, in either format, refused under the cell for a name
    that is not one file's name there, and for one that stands in both formats."""
    folder = config.cells_folder(cfg.model)
    text = str(name) if isinstance(name, str) else ""
    if not text or text in (".", "..") or Path(text).name != text or "\\" in text:
        raise Refusal(f"A cell is named by its file's name in the model's folder of cells, without its ending; got "
                      f"{name!r}.", field="cell")
    path = input_files.named(folder, text, "cell")
    if path is None:
        held = sorted(found.stem for found in input_files.listed(folder))
        raise Refusal(f"The model {cfg.model} has no cell named '{text}': its cells are "
                      f"{', '.join(held) if held else 'none'}.", field="cell")
    return path


def _cell_values(cfg, path: Path, data: bytes) -> np.ndarray:
    """The values of the cell file ``path``, whose bytes are ``data``, the box's parameters in its order, read into a copy
    of ``cfg`` as a cell is read (refused under the cell for one the box cannot take)."""
    held = cfg.copy_for_run()
    cli.load_and_validate_gt(held, str(path), data=data)
    return np.array([held.params_dict[name][0] for name in held.params_dict]
                    + [held.rescale_params[name][0] for name in held.rescale_params], dtype=np.float64)


def _read_as_a_cell(cfg, path: Path) -> "bytes | None":
    """The bytes of the cell file ``path`` where it gives a value to every parameter of the box; None where it does not,
    and for one that does not parse, warned of, naming the file."""
    try:
        data = file_manager.read_bytes(str(path))
        _inits, params, rescale, _forcing = file_manager.parse_values_file(str(path), data=data)
    except Refusal as refused:           # it names the file and what is wrong with it
        log.warning(f"[identifiability] a cell file is left out. {refused.message}")
        return None
    except Exception as error:           # noqa: BLE001 -- a file of the folder the box cannot read is no cell of it
        log.warning(f"[identifiability] the cell file '{path.name}' is left out: it does not parse "
                    f"({str(error).rstrip('.')}).")
        return None
    return data if set(_names(cfg)) <= set(params) | set(rescale) else None


def points_of(cfg, sampler, experiment, designs: Designs, *, cells, prior_draws: int, seed: int,
              margin) -> list[Point]:
    """The points the box of ``cfg`` is read at (the module's account): the cells ``cells`` names, each by its file's
    name in the model's folder of cells, in the order given, or for None every cell there that holds every parameter of
    the box, in the files' order; cells of the same values one point, named by each; then ``prior_draws`` draws of
    ``sampler`` (``chunk(generator, rows=1, designs=designs)``), from torch's generators seeded from
    ``set_calibration.check_seed`` at the points' name and ``seed`` on the configuration's device and from its
    generator, which are left as they were. ``margin`` is the farthest a step goes from a point in each coordinate
    (one number, or one a parameter): a point is kept when every coordinate stays inside the box that far either way
    and every time scale that far either way keeps the design's longest recording (``designs``, one design) inside the
    fine-step guard at ``experiment``'s clock. A cell named that is not kept is refused under the cell, naming it and
    why; a cell of the folder that is not is left out, saying why; a draw that is not is drawn again, counted, and the
    draws are refused under their count after ``POINT_REDRAWS`` draws again. No point at all is refused under the
    cell. Each cell's file is read once, and its point holds what was read (``Point.files``)."""
    names = _names(cfg)
    logged = identifiability.logged(cfg)
    lo, hi = _limits(cfg)
    flags = np.asarray(logged, dtype=bool)
    lo_u = np.where(flags, np.log(np.where(flags, lo, 1.0)), lo)
    hi_u = np.where(flags, np.log(np.where(flags, hi, 1.0)), hi)
    wide = np.broadcast_to(np.asarray(margin, dtype=np.float64), (len(names),)).copy()
    guard = set_calibration.GuardAtTheClock.for_experiment(cfg, None, experiment, (), log_params=(), model_names=())
    longest = designs.frames.max(dim=1).values[:1]
    t_index = len(cfg.params_dict) + int(cfg.rescale_idx["t_scale"])

    def fault(physical: np.ndarray) -> "str | None":
        if not np.isfinite(physical).all():
            return "a value is not a finite number"
        at = identifiability.coordinates(physical[None], logged)[0]
        for j, name in enumerate(names):
            if at[j] - wide[j] < lo_u[j]:
                return (f"{name} = {physical[j]:g} lies within {wide[j]:.3g} of its box's low end, {lo[j]:g}, in its "
                        f"coordinate")
            if at[j] + wide[j] > hi_u[j]:
                return (f"{name} = {physical[j]:g} lies within {wide[j]:.3g} of its box's high end, {hi[j]:g}, in its "
                        f"coordinate")
        moved = np.repeat(at[None], 3, axis=0)
        moved[:, t_index] += np.array([-wide[t_index], 0.0, wide[t_index]])
        t_scales = torch.from_numpy(identifiability.physical_from(moved, logged)[:, t_index])
        if bool(guard.past_the_guard(t_scales, longest.expand(3)).any()):
            return (f"its time scale, t_scale = {physical[t_index]:g}, or one a step from it, would take the design's "
                    f"longest recording, of {int(longest[0]):,} frames, past the simulator's fine-step guard")
        return None

    found: dict[tuple, dict[str, tuple[str, bytes]]] = {}
    if cells is None:
        for path in input_files.listed(config.cells_folder(cfg.model)):
            data = _read_as_a_cell(cfg, path)
            if data is None:
                continue
            try:
                values = _cell_values(cfg, path, data)
            except Refusal as error:
                log.warning(f"[identifiability] the cell '{path.stem}' is left out: {str(error).rstrip('.')}.")
                continue
            why = fault(values)
            if why is not None:
                log.warning(f"[identifiability] the cell '{path.stem}' is left out: {why}, and the steps about a point "
                            f"stay inside the box and the guard.")
                continue
            found.setdefault(tuple(values.tolist()), {})[path.stem] = (str(path), data)
    else:
        for name in cells:
            path = _cell_path(cfg, name)
            data = file_manager.read_bytes(str(path))
            file_manager.parse_values_file(str(path), data=data)      # one that cannot be read names the file itself
            try:
                values = _cell_values(cfg, path, data)
            except Refusal as error:
                raise Refusal(f"The cell '{name}' cannot be read: {str(error).rstrip('.')}.", field="cell") from None
            why = fault(values)
            if why is not None:
                raise Refusal(f"The cell '{name}' cannot be read where it stands: {why}, and the steps about a point "
                              f"stay inside the box and the guard. Choose a cell further inside them.", field="cell")
            found.setdefault(tuple(values.tolist()), {}).setdefault(name, (str(path), data))
    points = [Point(source="cell", cells=tuple(held), draw=None, physical=np.array(values, dtype=np.float64),
                    redrawn=0, files=tuple(held.values())) for values, held in found.items()]
    generator = set_calibration.check_generator(POINTS, seed)
    with rng.seeded(set_calibration.check_seed(POINTS, seed), torch.device(cfg.hw.device)):
        for draw in range(1, int(prior_draws) + 1):
            redrawn = 0
            while True:
                rows = sampler.chunk(generator, rows=1, designs=designs)
                physical = set_calibration.physical_of(cfg, rows)[0].detach().to("cpu", torch.float64).numpy()
                why = fault(physical)
                if why is None:
                    break
                redrawn += 1
                if redrawn > POINT_REDRAWS:
                    raise Refusal(f"The prior's draw {draw} was drawn {POINT_REDRAWS:,} times again and is still too "
                                  f"near the box's edge or the guard: {why}. Draw fewer points from the prior, or read "
                                  f"the cells alone.", field="prior_draws")
            points.append(Point(source="prior", cells=(), draw=draw, physical=physical, redrawn=redrawn))
    if not points:
        raise Refusal("No point to read: no cell of the model's folder that holds every parameter of the box lies "
                      "inside it and the guard, none was named, and no draw of the prior was asked for.", field="cell")
    return points


def coordinate_spread(cfg, sampler, designs: Designs, *, seed: int) -> np.ndarray:
    """Each coordinate's spread over ``SPREAD_DRAWS`` draws of ``sampler`` at ``designs``: the standard deviation of the
    coordinates (``identifiability.coordinates``) of their values, one degree of freedom taken, (parameters,), drawn
    from torch's generators seeded from ``set_calibration.check_seed`` at the spread's name and ``seed``."""
    with rng.seeded(set_calibration.check_seed(SPREAD, seed), torch.device(cfg.hw.device)):
        rows = sampler.chunk(set_calibration.check_generator(SPREAD, seed), rows=SPREAD_DRAWS, designs=designs)
    values = set_calibration.physical_of(cfg, rows).detach().to("cpu", torch.float64).numpy()
    return identifiability.coordinates(values, identifiability.logged(cfg)).std(axis=0, ddof=1)


# ── the derivatives at a point ───────────────────────────────────────────────────────────────────────────────────────
class NotRead(ValueError):
    """A point no reading can be taken at: its replicates left too few, or a reader's whitening could not be made or
    kept no number. ``left_out`` of the replicates were not usable; ``reader``, the place of the reader whose numbers
    were not whitened, None where the replicates left too few."""

    def __init__(self, message: str, *, left_out: int, reader: "int | None" = None):
        super().__init__(message)
        self.left_out = int(left_out)
        self.reader = reader


@dataclass(frozen=True, eq=False)
class Derivatives:
    """What ``derivatives`` reads at a point: ``readings``, one a reader, each an ``identifiability.DifferenceReading``
    or ``CloudReading``; ``whitenings``, the whitening each was read under, made from the point's own call;
    ``left_out``, the replicates not read; ``stride``, the stride the point's own call ran at; ``strides``, each
    call's, the point's first; ``offsets``, a cloud's (calls, parameters) in the coordinates over the spread, None by
    differences; and ``halves``, one a reader, its reading taken again over each half of the replicates read under the
    same whitening, a pair, None where fewer than four replicates were read."""
    readings: list
    whitenings: list
    left_out: int
    stride: int
    strides: list
    offsets: "np.ndarray | None"
    halves: list


def cloud_offsets(generator: torch.Generator, calls: int, parameters: int, spread: float) -> np.ndarray:
    """A cloud's offsets, (calls, parameters), in the coordinates over the spread: each normal of spread ``spread``,
    drawn from ``generator``, one past ``CLOUD_TRUNCATION`` spreads drawn again."""
    z = torch.randn((int(calls), int(parameters)), generator=generator, dtype=torch.float64)
    while True:
        past = z.abs() > CLOUD_TRUNCATION
        many = int(past.sum())
        if many == 0:
            break
        z[past] = torch.randn(many, generator=generator, dtype=torch.float64)
    return (z * float(spread)).numpy()


def derivatives(replicates_of: Callable[[Common], Replicates], readers: Sequence, point: Point, logged, spread, *,
                route: str, replicates: int, step: float, cloud_calls: int, cloud_spread: float,
                generator: torch.Generator, stride_of: Callable[[np.ndarray], int]) -> Derivatives:
    """The derivatives at ``point`` (the module's account): the steps' common numbers drawn from ``generator``, then,
    by a cloud, its offsets (``cloud_offsets``), then the point's own call's common numbers; ``replicates`` replicates
    of each call simulated by ``replicates_of`` (made at the numbers of each): the point, under its own numbers, then,
    under the steps', by ``route`` "differences" each parameter's coordinate (``logged`` says which are logs) stepped by
    +``step`` and by -``step`` spreads (``spread``, one a parameter), or by "cloud" the point moved by each of
    ``cloud_calls`` offsets of ``cloud_spread`` spreads. Every reader of ``readers`` reads every call; a replicate any
    reader cannot use in any call, or whose numbers are not finite, is left out of every reading. Each reader's numbers
    are whitened over the replicates read in the point's own call, and each reading is taken again over each half of
    those replicates, under the same whitening. ``stride_of`` gives the stride a parameter set's call runs at. A
    ``NotRead`` when fewer than two replicates are left, and when a reader's whitening cannot be made or keeps no
    number, naming the reader's place."""
    common = common_numbers(generator)
    parameters = len(point.physical)
    spread = np.asarray(spread, dtype=np.float64)
    offsets = cloud_offsets(generator, cloud_calls, parameters, cloud_spread) if route == "cloud" else None
    own = common_numbers(generator)
    simulated, at_the_point = replicates_of(common), replicates_of(own)
    at = identifiability.coordinates(np.asarray(point.physical, dtype=np.float64)[None], logged)[0]
    moved = []
    if route == "cloud":
        moved = [at + offsets[k] * spread for k in range(int(cloud_calls))]
    else:
        for j in range(parameters):
            for sign in (1.0, -1.0):
                u = at.copy()
                u[j] += sign * step * spread[j]
                moved.append(u)
    calls = ([(at_the_point, np.asarray(point.physical, dtype=np.float64))]
             + [(simulated, identifiability.physical_from(u[None], logged)[0]) for u in moved])
    values = [[] for _ in readers]
    usable = np.ones(int(replicates), dtype=bool)
    strides = []
    for made, physical in calls:
        batch = made.simulate(np.repeat(physical[None], int(replicates), axis=0))
        strides.append(int(stride_of(physical)))
        for held, read in zip(values, readers):
            got, ok = read(batch)
            got = np.asarray(got, dtype=np.float64)
            usable &= np.asarray(ok, dtype=bool) & np.isfinite(got).all(axis=1)
            held.append(got)
        del batch
    kept = int(usable.sum())
    left_out = int(replicates) - kept
    if kept < 2:
        raise NotRead(f"{kept} of the {int(replicates):,} replicates could be read in every call by every reader, "
                      f"and a reading takes two at least.", left_out=left_out)
    def reading(each: list, white, rows) -> object:
        """The reading of the calls ``each`` over the replicates ``rows`` (a slice of those read), whitened by
        ``white``."""
        if route == "cloud":
            count = len(range(*rows.indices(kept)))
            shared = np.broadcast_to(offsets[:, None, :], (int(cloud_calls), count, parameters)).copy()
            return identifiability.cloud_reading(np.stack([one[rows] for one in each[1:]]), shared, white)
        return identifiability.difference_reading(np.stack([one[rows] for one in each[1::2]]),
                                                  np.stack([one[rows] for one in each[2::2]]), step, white)

    half = kept // 2
    readings, whitenings, halves = [], [], []
    for index, held in enumerate(values):
        each = [one[usable] for one in held]
        try:
            white = identifiability.whitening(each[0])
        except ValueError as error:
            raise NotRead(str(error), left_out=left_out, reader=index) from None
        if white.columns.shape[0] == 0:
            raise NotRead(f"Every one of the reader's {white.width:,} numbers varies by at most "
                          f"{identifiability.FLOOR_VARIANCE:g} over the point's replicates, so that none is kept and "
                          f"nothing is read.", left_out=left_out, reader=index)
        readings.append(reading(each, white, slice(None)))
        whitenings.append(white)
        halves.append(None if half < 2 else (reading(each, white, slice(0, half)),
                                             reading(each, white, slice(half, 2 * half))))
    return Derivatives(readings=readings, whitenings=whitenings, left_out=left_out, stride=strides[0],
                       strides=strides, offsets=offsets, halves=halves)


# ── the map and the rough report ─────────────────────────────────────────────────────────────────────────────────────
def _real(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _whole(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def _settled(cfg, what: str, *, replicates, route, prior_draws, step, cloud_calls, cloud_spread, device):
    """The stage's numbers checked before anything is drawn: the replicates, 8 at least, under their key; the route,
    one of ``ROUTES``, and its step, a cloud's spread and its calls (one more than the box's parameters at least, so
    that its offsets span them), under the route; the prior's draws, 0 at least, under theirs; and the device, a
    card, under the device. ``(replicates, prior draws, card)``."""
    count = require_at_least("replicates", replicates, FEWEST_REPLICATES)
    if route not in ROUTES:
        raise Refusal(f"The route the derivatives are read by is one of {', '.join(ROUTES)}; got {route!r}"
                      f"{default_clause('route')}.", field="route")
    if not (_real(step) and math.isfinite(step) and step > 0):
        raise Refusal(f"The step of a difference is a finite number above 0, in spreads of the prior; got {step!r}.",
                      field="route")
    if not (_real(cloud_spread) and math.isfinite(cloud_spread) and cloud_spread > 0):
        raise Refusal(f"The spread of a cloud's offsets is a finite number above 0, in spreads of the prior; got "
                      f"{cloud_spread!r}.", field="route")
    fewest = len(_names(cfg)) + 1
    if not _whole(cloud_calls) or cloud_calls < fewest:
        raise Refusal(f"A cloud's calls are a whole number, {fewest} at least, one more than the box's parameters, so "
                      f"that its offsets span them; got {cloud_calls!r}.", field="route")
    draws = require_at_least("prior_draws", prior_draws, 0)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"The {what} simulates its replicates on the card alone; got the device {device!r}.",
                      field="device")
    return count, draws, card


def _farthest(route: str, step: float, cloud_spread: float) -> float:
    """The farthest a call of ``route`` goes from a point, in spreads of the prior: a difference's step, or a cloud's
    offsets' ``CLOUD_TRUNCATION`` spreads."""
    return float(step) if route == "differences" else CLOUD_TRUNCATION * float(cloud_spread)


def _no_card(what: str) -> None:
    if not torch.cuda.is_available():
        raise Refusal(f"No card is available to this process, and the {what} simulates its replicates on the card.",
                      field="device")


def _number(value: float) -> "float | None":
    """``value`` as a record carries it: a float, None where it is not finite."""
    return float(value) if math.isfinite(float(value)) else None


def _reading_record(reading, white, halves, names: list[str], spread: np.ndarray) -> dict:
    """One reading's part of a point's record: its whitening's width, the numbers it dropped and those it left out for
    repeating others, its shrinkage, its factor and its relative error (None where none is bounded); each parameter's
    information, its Fisher matrix's diagonal entry, that entry's standard error (by differences; None by a cloud, and
    where it has no bound), and its parts from the mean and from the scatter (by a cloud, and under a whitening with no
    halves, the mean's alone, the scatter's None and ``scatter_unread`` saying why); the freedoms of the halves' two
    whitenings the scatter was read under (None for none); each parameter's noise taken off, the mean's and the
    scatter's together (by a cloud, what the slopes' spread adds to ``J^T J``'s diagonal, and the residuals' variance
    beside it); and its Fisher matrix, its two parts, its eigenvalues, weakest directions and noise angles, between the
    weakest directions of the readings ``halves`` (None for none)."""
    information = np.diag(reading.fisher)
    if isinstance(reading, identifiability.CloudReading):
        noise = np.diag(reading.jacobian.T @ reading.jacobian - reading.fisher)
        error = [None] * len(names)
        extra = {"residual": float(reading.residual)}
        mean_part, scatter_part, unread = reading.fisher, None, CLOUD_UNREAD
    else:
        noise = reading.noise if reading.scatter is None else reading.noise + reading.scatter_noise
        extra = {}
        error = [_number(value) for value in reading.error]
        mean_part, scatter_part, unread = reading.fisher_mean, reading.scatter, reading.scatter_unread
    relative = white.relative_error
    return {"width": int(white.width), "columns_dropped": int(white.dropped),
            "columns_repeated": int(white.repeated), "shrinkage": float(white.shrinkage),
            "whitening_factor": float(white.factor),
            "whitening_error": None if relative is None else _number(relative),
            "halves_freedom": [int(half.freedom) for half in white.halves] if scatter_part is not None else None,
            "information": {name: float(value) for name, value in zip(names, information)},
            "error": dict(zip(names, error)),
            **_parts(mean_part, scatter_part, names), "scatter_unread": unread,
            "noise_taken_off": {name: float(value) for name, value in zip(names, noise)},
            **extra, **_matrix_record(reading.fisher, names, spread,
                                      None if halves is None else (halves[0].fisher, halves[1].fisher))}


def _parts(mean_part: np.ndarray, scatter_part: "np.ndarray | None", names: list[str]) -> dict:
    """The information's two parts, each parameter's and the matrix: the mean's, and the scatter's (None for none)."""
    return {"information_mean": {name: float(value) for name, value in zip(names, np.diag(mean_part))},
            "information_scatter": (None if scatter_part is None
                                    else {name: float(value) for name, value in zip(names, np.diag(scatter_part))}),
            "fisher_mean": np.asarray(mean_part).tolist(),
            "fisher_scatter": None if scatter_part is None else np.asarray(scatter_part).tolist()}


def _matrix_record(fisher: np.ndarray, names: list[str], spread: np.ndarray, halves) -> dict:
    """A Fisher matrix's eigenvalues, weakest directions and itself, and its noise angles: between the weakest
    directions of the pair of Fisher matrices ``halves``, each read over half the replicates (None for none)."""
    return {"eigenvalues": identifiability.eigenvalues(fisher),
            "weakest": identifiability.directions(fisher, names, spread), "fisher": np.asarray(fisher).tolist(),
            "noise_angles": None if halves is None else identifiability.weakest_angles(*halves)}


def _angles(read: list[tuple[str, np.ndarray]]) -> dict:
    """For each pair of points read, ``"a / b"``, the largest principal angle, in degrees, between the spans of their
    weakest one, two and three directions (as many as there are parameters, at most three)."""
    return {f"{a} / {b}": identifiability.weakest_angles(first, second)
            for (a, first), (b, second) in itertools.combinations(read, 2)}


def _said(point: Point, record: dict, labels: list[str], names: list[str]) -> None:
    """The lines a point's reading says: its replicates read, the stride its call ran at and what changed it, and
    for each reading the reader's numbers read and left out, each parameter's information with its standard error, or
    that it is unbounded (a cloud gives none, and none is said), and its parts from the mean and from the scatter, each
    parameter's noise taken off, and its weakest direction with its noise angle."""
    if "unread" in record:
        log.warning(f"[identifiability] {point.label}: not read, {record['unread']}")
        return
    if "stride_changed" in record:
        changed = record["stride_changed"]
        moved = (f"; the step of {', '.join(changed)} ran at another stride" if changed
                 else "; no parameter's step changed it")
    else:
        moved = f"; {record['calls_at_another_stride']} of the cloud's calls ran at another"
    log.info(f"[identifiability] {point.label}: {record['replicates_left_out']:,} replicates left out; its call ran "
             f"at a stride of {record['stride']} fine steps a frame{moved}.")
    unbounded = " +/- unbounded" if "stride_changed" in record else ""
    readings = record.get("members") or [record]
    for label, reading in zip(labels, readings):
        told = ", ".join(f"{name} {reading['information'][name]:.3g}"
                         + (unbounded if reading["error"][name] is None else f" +/- {reading['error'][name]:.2g}")
                         for name in names)
        taken = ", ".join(f"{name} {reading['noise_taken_off'][name]:.3g}" for name in names)
        weakest = reading["weakest"][0]
        powers = ", ".join(f"{loading['name']} {loading['power']:+.2f}" for loading in weakest["loadings"][:4])
        noise = ("" if reading["noise_angles"] is None
                 else f" (the two halves' apart by {reading['noise_angles'][0]:.3g} degrees)")
        dropped, repeated = reading["columns_dropped"], reading["columns_repeated"]
        log.info(f"[identifiability]   {label}{reading['width'] - dropped - repeated:,} of the reader's "
                 f"{reading['width']:,} numbers read; {dropped:,} left out for varying by at most "
                 f"{identifiability.FLOOR_VARIANCE:g} over the replicates, {repeated:,} for repeating others.")
        log.info(f"[identifiability]   {label}information {told}.")
        if reading["information_scatter"] is None:
            log.info(f"[identifiability]   {label}from the mean alone, as the record's limits say; the "
                     f"scatter is not read: {reading['scatter_unread']}.")
        else:
            parts = ", ".join(f"{name} {reading['information_mean'][name]:.3g} + "
                              f"{reading['information_scatter'][name]:.3g}" for name in names)
            log.info(f"[identifiability]   {label}from the mean + from the scatter: {parts}.")
        log.info(f"[identifiability]   {label}noise taken off {taken}.")
        log.info(f"[identifiability]   {label}the weakest direction, eigenvalue {weakest['eigenvalue']:.3g}: "
                 f"{powers}{noise}.")


def _read(cfg, *, what: str, simulator, readers: list[tuple[str, object]], points: list[Point], designs: Designs,
          experiment, spread: np.ndarray, seed: int, route: str, replicates: int, step: float, cloud_calls: int,
          cloud_spread: float) -> tuple[list[dict], dict]:
    """Each point's record, read by every reader of ``readers`` (each its member's id, or None, and the reader), and
    the angles between the points' weakest directions: for one reader flat, for several one mapping a member and one
    for their mean."""
    names = _names(cfg)
    logged = identifiability.logged(cfg)
    guard = set_calibration.GuardAtTheClock.for_experiment(cfg, None, experiment, (), log_params=(), model_names=())
    t_index = len(cfg.params_dict) + int(cfg.rescale_idx["t_scale"])

    def stride_of(physical: np.ndarray) -> int:
        t = torch.as_tensor(np.asarray(physical, dtype=np.float64)[None, t_index]).to(torch.float32).double()
        return int(clock.strides_for((guard.dt_exp / t) / guard.dt_nd_min)[0])

    generator = set_calibration.check_generator(REPLICATE_NUMBERS, seed)
    several = len(readers) > 1
    records, fishers = [], {key: [] for key, _reader in readers}
    fishers["mean"] = []
    for point in points:
        record = {"source": point.source, "cells": list(point.cells), "draw": point.draw,
                  "values": {name: float(value) for name, value in zip(names, point.physical)},
                  "redrawn": int(point.redrawn)}
        try:
            got = derivatives(lambda common: Replicates(cfg, simulator, designs, common=common),
                              [reader for _key, reader in readers], point, logged, spread, route=route,
                              replicates=replicates, step=step, cloud_calls=cloud_calls, cloud_spread=cloud_spread,
                              generator=generator, stride_of=stride_of)
        except NotRead as error:
            whose = ("" if error.reader is None or not several
                     else f"the member {readers[error.reader][0]}'s numbers: ")
            record.update({"replicates_left_out": error.left_out, "stride": stride_of(point.physical),
                           "unread": whose + str(error)})
            records.append(record)
            _said(point, record, [], names)
            continue
        record.update({"replicates_left_out": got.left_out, "stride": got.stride, "whitening_call": WHITENING_CALL})
        if route == "cloud":
            record["calls_at_another_stride"] = sum(1 for one in got.strides[1:] if one != got.stride)
        else:
            record["stride_changed"] = [name for j, name in enumerate(names)
                                        if got.strides[1 + 2 * j] != got.stride or got.strides[2 + 2 * j] != got.stride]
        entries = [_reading_record(reading, white, halves, names, spread)
                   for reading, white, halves in zip(got.readings, got.whitenings, got.halves)]
        if what == VARIANT_MAP:
            record["members"] = [{"member": key, **entry} for (key, _reader), entry in zip(readers, entries)]
            if several:
                unread = (CLOUD_UNREAD if route == "cloud"
                          else next((f"for the member {key}, {entry['scatter_unread']}"
                                     for (key, _reader), entry in zip(readers, entries)
                                     if entry["scatter_unread"] is not None), None))

                def part(one) -> np.ndarray:
                    """The Fisher matrix a member's reading gives the mean: the mean's part alone wherever a member's
                    scatter is not read, so that no mean adds one member's scatter to another's mean alone."""
                    return one.fisher if unread is None or route == "cloud" else one.fisher_mean

                mean = np.stack([part(reading) for reading in got.readings]).mean(axis=0)
                halves = (None if any(one is None for one in got.halves)
                          else tuple(np.stack([part(one[side]) for one in got.halves]).mean(axis=0)
                                     for side in (0, 1)))
                parts = (_parts(mean, None, names) if unread is not None
                         else _parts(np.stack([reading.fisher_mean for reading in got.readings]).mean(axis=0),
                                     np.stack([reading.scatter for reading in got.readings]).mean(axis=0), names))
                record["mean"] = {**parts, "scatter_unread": unread, **_matrix_record(mean, names, spread, halves)}
                fishers["mean"].append((point.label, mean))
        else:
            record.update(entries[0])
        for (key, _reader), reading in zip(readers, got.readings):
            fishers[key].append((point.label, reading.fisher))
        records.append(record)
        _said(point, record, [f"{key}: " if several else "" for key, _reader in readers], names)
    if several:
        angles = {key: _angles(read) for key, read in fishers.items()}
    else:
        ((_key, _reader),) = readers
        angles = _angles(fishers[_key])
    return records, angles


def _results(cfg, *, what: str, design: dict, subset, route: str, step: float, cloud_calls: int,
             cloud_spread: float, replicates: int, seed: int, spread: np.ndarray, points: list, angles: dict,
             limit: str) -> dict:
    names = _names(cfg)
    flags = identifiability.logged(cfg)
    read_by = ({"step": float(step)} if route == "differences"
               else {"cloud": {"calls": int(cloud_calls), "spread": float(cloud_spread)}})
    return {"mode": "sets", "what": what, "design": design, "variables": list(subset), "parameters": names,
            "route": route, **read_by, "replicates": int(replicates), "seed": int(seed),
            "coordinates": {"logged": [name for name, flag in zip(names, flags) if flag],
                            "linear": [name for name, flag in zip(names, flags) if not flag],
                            "spread": {name: float(value) for name, value in zip(names, spread)}},
            "points": points, "angles": angles,
            "limits": [limit] + ([CLOUD_LIMIT] if route == "cloud" else [])
            + ([NO_HALVES_LIMIT] if route == "differences" and _unhalved(points) else [])}


def _unhalved(points: list[dict]) -> bool:
    """Whether a reading of any point read, a member's or a mean's, reads no scatter."""
    return any(reading.get("scatter_unread") is not None
               for point in points if "unread" not in point
               for reading in (point["members"] + ([point["mean"]] if "mean" in point else [])
                               if "members" in point else [point]))


def _written(store, cfg, *, variant: str, points: list[Point], parents: dict, settings: dict, results: dict, name: str,
             note: str, if_name_taken: str):
    """The record of kind diagnostic of the sets of recordings, its variant ``variant``, read back: it holds each cell's
    file among its ``points``, as it was read."""
    cfg = cfg.keeping_cells([file for point in points for file in point.files])
    with store.create("diagnostic", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = dict(parents)
        w.config.update(settings)
        w.body = {"diagnostic": "sets", "variant": variant, "settings": settings, "results": results}
    return store.load_diagnostic(w.id)


def _started(what: str, of: str, points: list[Point], *, replicates: int, route: str, seed: int, drawn: bool) -> None:
    cells = sum(1 for point in points if point.source == "cell")
    log.info(f"[identifiability] the {what} {of}: {len(points)} point{'s' if len(points) != 1 else ''} ({cells} from "
             f"cells, {len(points) - cells} drawn from the prior), {replicates:,} replicates each, read by {route}, "
             f"seed {seed}" + (" (drawn)." if drawn else "."))


@torch.no_grad()
@public_entry
def map_sets(cfg, posterior, design, *, variables=None, cells=None, prior_draws: int = PRIOR_DRAWS,
             seed: "int | None" = None, replicates: int = REPLICATES, route: str = MAP_ROUTE, step: float = STEP,
             cloud_calls: int = CLOUD_CALLS, cloud_spread: float = CLOUD_SPREAD, device="cuda", name: str = "",
             note: str = "", store=None, if_name_taken: str = "refuse"):
    """The local map of the set posterior ``posterior`` (a ``LoadedSetPosterior``) at the design the experiment
    ``design`` gives (the module's account), each recording keeping the variables ``variables`` names (for None every
    variable the posterior was trained on, or a narrowed posterior's round's): at the cells ``cells`` names and
    ``prior_draws`` draws of its own prior (inside its region for a narrowed one), ``replicates`` replicates a call
    simulated on the card ``device`` from the seed ``seed`` (one drawn and recorded when None), read by ``route`` at
    ``step``, or by ``cloud_calls`` offsets of ``cloud_spread``, by the representation of each member of an average
    (each with its own frames read at once), else of the posterior. The record is written to ``store`` (the process's
    store when None) under ``name``, with ``note``, and read back.

    Refused before anything is simulated: replicates below 8; a route of neither kind, a step, a cloud's spread or a
    cloud's calls it cannot read by, under the route; prior draws below 0; a device that is not a card; a seed out of
    its range; a name that is taken; a design the posterior cannot be read at, and the variables as an inference
    refuses them (``set_calibration.design_of``); a prior the posterior was trained from that cannot be read, under the
    posterior; no card available; a cell that cannot be read or stands too near the box's edge or the guard, and no
    point at all, under the cell; and draws of the prior that stay too near them, under the draws."""
    store = resolve_store(store)
    count, draws, card = _settled(cfg, "local map", replicates=replicates, route=route, prior_draws=prior_draws,
                                  step=step, cloud_calls=cloud_calls, cloud_spread=cloud_spread, device=device)
    drawn = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn else seed)
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    variables = set_inference.variables_asked(posterior, variables)
    designs = set_calibration.design_of(cfg, posterior, design, variables=variables)
    subset = experiments.subset_of(design, variables)
    held_design = set_calibration.design_record(design)
    label = posterior.name or posterior.id
    reference = posterior.manifest.parents.get("prior")
    try:
        prior = set_records.load_training_prior(store, cfg, reference)
    except Refusal as error:
        raise Refusal(f"The posterior '{label}' was trained from the prior {reference!r}, which cannot be read: "
                      f"{str(error).rstrip('.')}.", field="posterior") from None
    _no_card("local map")
    members = tuple(posterior.members) or (posterior,)
    readers = [(member.id, RepresentationReader(member,
                                                batch_frames=int(member.manifest.body["training"]["batch_frames"])))
               for member in members]
    with set_calibration.drawn_inside(posterior):
        sampler = set_calibration.row_draws(cfg, posterior, prior)
        spread = coordinate_spread(cfg, sampler, designs, seed=seed)
        points = points_of(cfg, sampler, posterior.experiment, designs, cells=cells, prior_draws=draws, seed=seed,
                           margin=_farthest(route, step, cloud_spread) * spread)
    _started("local map", f"of the posterior '{label}' at the design '{design.name}'", points, replicates=count,
             route=route, seed=seed, drawn=drawn)
    simulator = SetSimulator(registry.get(cfg.model), posterior.experiment, rescale_idx=cfg.rescale_idx,
                             tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], chosen=posterior.sets,
                             device=card)
    try:
        records, angles = _read(cfg, what=VARIANT_MAP, simulator=simulator, readers=readers, points=points,
                                designs=designs, experiment=posterior.experiment, spread=spread, seed=seed,
                                route=route, replicates=count, step=step, cloud_calls=cloud_calls,
                                cloud_spread=cloud_spread)
    finally:
        simulator.statistics.drop()
    results = _results(cfg, what=VARIANT_MAP, design=held_design, subset=subset,
                       route=route, step=step, cloud_calls=cloud_calls, cloud_spread=cloud_spread, replicates=count,
                       seed=seed, spread=spread, points=records, angles=angles, limit=MAP_LIMIT)
    settings = {"posterior": posterior.id, "design": design.name, "variables": list(subset),
                "cells": None if cells is None else [str(one) for one in cells], "prior_draws": draws, "seed": seed,
                "replicates": count, "route": route, "step": float(step), "cloud_calls": int(cloud_calls),
                "cloud_spread": float(cloud_spread), "device": str(card)}
    return _written(store, cfg, variant=VARIANT_MAP, points=points,
                    parents={"posterior": posterior.id, "prior": prior.id}, settings=settings, results=results,
                    name=name, note=note, if_name_taken=if_name_taken)


@torch.no_grad()
@public_entry
def rough_sets(cfg, experiment, *, prior=None, variables=None, cells=None, prior_draws: int = PRIOR_DRAWS,
               seed: "int | None" = None, replicates: int = REPLICATES, route: str = ROUGH_ROUTE, step: float = STEP,
               cloud_calls: int = CLOUD_CALLS, cloud_spread: float = CLOUD_SPREAD, device="cuda", name: str = "",
               note: str = "", store=None, if_name_taken: str = "refuse"):
    """The rough report of the box of ``cfg`` at the experiment ``experiment``'s own recordings (the module's account),
    each keeping the variables ``variables`` names (every variable it records for None), read by the generic set's
    and, for several variables, the between set's numbers with each variable's offset and scale: at the cells
    ``cells`` names and ``prior_draws`` draws of ``prior`` (a ``LoadedPrior`` of the box, as a training draws it), or
    of the box drawn uniformly as its bijection places it when None; ``replicates`` replicates a call simulated on the
    card ``device`` from the seed ``seed`` (one drawn and recorded when None), read by ``route`` at ``step``, or by
    ``cloud_calls`` offsets of ``cloud_spread``. The record names the bounds file and the experiment, each with its
    sha256, in its settings, since neither is a record; it is written to ``store`` (the process's store when None)
    under ``name``, with ``note``, and read back.

    Refused before anything is simulated: replicates below 8; a route of neither kind, a step, a cloud's spread or a
    cloud's calls it cannot read by, under the route; prior draws below 0; a device that is not a card; a seed out of
    its range; a name that is taken; a model that is not one of one's own, under the model; an experiment of another
    model, of no recording, or whose drives are given in several units, under the experiment; variables the experiment
    does not record, under the variables; a
    prior over other parameters than the box's, under the prior; no card available; a cell that cannot be read or
    stands too near the box's edge or the guard, and no point at all, under the cell; and draws that stay too near
    them, under the draws."""
    store = resolve_store(store)
    count, draws, card = _settled(cfg, "rough report", replicates=replicates, route=route, prior_draws=prior_draws,
                                  step=step, cloud_calls=cloud_calls, cloud_spread=cloud_spread, device=device)
    drawn = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn else seed)
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(experiment.frame_interval)
    spec = registry.get(cfg.model)
    if spec is None or not spec.is_user_model or spec.compiled is None:
        raise Refusal(f"The rough report simulates a model of one's own, compiled from its model file; {cfg.model!r} "
                      f"is not one.", field="model")
    if str(experiment.model).lower() != str(cfg.model).lower():
        raise Refusal(f"The experiment '{experiment.name}' is of the model {experiment.model}, and this box is of "
                      f"{cfg.model}.", field="experiment")
    set_models.refuse_mixed_units(cfg.model, experiment)
    try:
        subset = experiments.subset_of(experiment, variables)
    except ValueError as error:
        raise Refusal(str(error), field="variables") from None
    try:
        designs = design_draws.designs_of(experiment, variables=subset)
    except ValueError as error:
        raise Refusal(f"The experiment '{experiment.name}' gives no design to read: {str(error).rstrip('.')}.",
                      field="experiment") from None
    held_design = set_calibration.design_record(experiment)
    bounds_file = provenance.inputs_from_cfg(cfg)["bounds"]
    model_names = list(spec.compiled.param_names)
    if prior is not None:
        gmm = prior.manifest.body.get("gmm") if isinstance(prior.manifest.body.get("gmm"), dict) else {}
        if gmm.get("param_keys") is not None and list(gmm["param_keys"]) != list(cfg.params_dict):
            raise Refusal(f"The prior '{prior.name or prior.id}' is over the parameters {list(gmm['param_keys'])}, and "
                          f"this box infers {list(cfg.params_dict)}.", field="prior")
    _no_card("rough report")
    if prior is None:
        sampler = BoxDraws(cfg, experiment)
    else:
        grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
        sampler = set_training.RowDraws.for_experiment(cfg, prior, experiment, grid,
                                                       log_params=set_training.log_params_of(cfg),
                                                       model_names=model_names)
        width = len(cfg.params_dict) + len(cfg.rescale_params)
        sampler.theta_mean = torch.zeros(width, dtype=torch.float64)
        sampler.theta_std = torch.ones(width, dtype=torch.float64)
    spread = coordinate_spread(cfg, sampler, designs, seed=seed)
    points = points_of(cfg, sampler, experiment, designs, cells=cells, prior_draws=draws, seed=seed,
                       margin=_farthest(route, step, cloud_spread) * spread)
    source = "the box drawn uniformly" if prior is None else f"the prior '{prior.name or prior.id}'"
    _started("rough report", f"of {source} at the experiment '{experiment.name}'", points, replicates=count,
             route=route, seed=seed, drawn=drawn)
    simulator = SetSimulator(spec, experiment, rescale_idx=cfg.rescale_idx, tokens=cfg.units_dict,
                             t_scale_hi=cfg.t_scale_bounds[1],
                             chosen=set_training.chosen_sets(None, variables=len(experiment.channels)), device=card)
    try:
        records, angles = _read(cfg, what=VARIANT_ROUGH, simulator=simulator, readers=[(None, StatisticsReader())],
                                points=points, designs=designs, experiment=experiment, spread=spread, seed=seed,
                                route=route, replicates=count, step=step, cloud_calls=cloud_calls,
                                cloud_spread=cloud_spread)
    finally:
        simulator.statistics.drop()
    named = {key: held_design[key] for key in ("name", "sha256")}        # the results hold the text beside them
    results = _results(cfg, what=VARIANT_ROUGH, design=held_design, subset=subset, route=route, step=step,
                       cloud_calls=cloud_calls, cloud_spread=cloud_spread, replicates=count, seed=seed, spread=spread,
                       points=records, angles=angles, limit=ROUGH_LIMIT)
    settings = {"experiment": named, "bounds": bounds_file, "prior": None if prior is None else prior.id,
                "variables": list(subset), "cells": None if cells is None else [str(one) for one in cells],
                "prior_draws": draws, "seed": seed, "replicates": count, "route": route, "step": float(step),
                "cloud_calls": int(cloud_calls), "cloud_spread": float(cloud_spread), "device": str(card)}
    return _written(store, cfg, variant=VARIANT_ROUGH, points=points,
                    parents={} if prior is None else {"prior": prior.id}, settings=settings, results=results,
                    name=name, note=note, if_name_taken=if_name_taken)
