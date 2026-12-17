"""The local map's blocks: one point's replicates simulated under common random numbers, and the two readers of a
simulated batch whose motion the identifiability report reads (``identifiability``).

ONE POINT'S REPLICATES (``Common``, ``common_numbers``, ``Replicates``). A point's replicates are rows of one set
simulation call at one design repeated, a row a replicate. Every call of a point and its neighbours is made under the
same random numbers: the same dynamics key and measurement-noise key, and the starts drawn from a generator made anew
at the same word for each call, so that replicate r reads the same normals and the same start at the point and at a
neighbour, as far as the call's order of recordings is the same in both. The set simulation call orders recordings by
their length, then by their stride (the fine steps a frame of their row's time scale takes), then by row and slot, and
draws each recording's normals by its place in that order: at a neighbour whose time scale leaves every stride as it
was, replicate r keeps its normals; a step in the time scale that changes a stride does not. The keys and the word are
drawn from a generator as a calibration draws its observations' (``common_numbers``): the keys first, then the word.

THE READERS (``RepresentationReader``, ``StatisticsReader``). Each reads a batch into one row of numbers a replicate,
float64 on the processor, and says which rows it can use. The representation reader gives what a set posterior's
encoder makes of each row, read as a calibration reads its observations (``set_calibration.read_observations``), a row
usable while it holds a finite recording, as the encoder reads one. The statistics reader lays out each slot in the
design's order: the recording's numbers (the chosen sets' columns), then its offset for each variable, then its log
scale for each variable, a slot the design leaves empty all zeros; a row usable only when every one of its recordings
is finite, so that no replicate is read over fewer recordings than another.

Nothing here writes a file or reads a configuration constant: the replicates' count, the step and the cloud's sizes a
measurement uses are arguments of what calls these, the values below their defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from core import registry
from core.SBI import design_draws, set_calibration, set_training, training_rows
from core.SBI.design_draws import Designs
from core.SBI.set_simulation import SetBatch

#: The replicates read at a point, a row of one call each.
REPLICATES: int = 256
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
        values that are not (rows, the box's parameters), finite, one row at least."""
        values = np.asarray(physical, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != len(self.names):
            raise ValueError(f"The parameter sets are (rows, {len(self.names)}), a row a replicate and the box's "
                             f"parameters in its order, {', '.join(self.names)}; got {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError("Every parameter of every replicate is a finite number.")
        nd, rescale = set_training.to_typed(torch.from_numpy(values), self.nd_names, self.model_names)
        rows = int(values.shape[0])
        return self.simulator.simulate(nd, rescale, _repeated(self.designs, rows), key=self.common.key,
                                       noise_key=self.common.noise_key,
                                       rng=np.random.RandomState(self.common.word))


# ── the readers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _numbers(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to("cpu", torch.float64).numpy()


class RepresentationReader:
    """The representation a set posterior's encoder makes of each row of a batch (the module's account): ``posterior``,
    a set posterior; ``batch_frames``, the frames read at once at most, a row at least."""

    def __init__(self, posterior, *, batch_frames: int):
        if isinstance(batch_frames, bool) or not isinstance(batch_frames, int) or batch_frames < 1:
            raise ValueError(f"The frames read at once are a whole number, 1 or more; got {batch_frames!r}.")
        self.posterior, self.batch_frames = posterior, batch_frames

    def __call__(self, batch: SetBatch) -> tuple[np.ndarray, np.ndarray]:
        """``(values, usable)``: the encoder's output for each row of ``batch``, (rows, width) float64 on the
        processor, and whether each row holds a finite recording, (rows,) bool."""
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
        return _numbers(representation), readable.numpy().astype(bool)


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
        held = np.zeros(rows, dtype=np.int64)
        finite = np.ones(rows, dtype=bool)
        for group in batch.groups:
            row = group.row.detach().to("cpu").numpy()
            slot = group.slot.detach().to("cpu").numpy()
            values[row, slot, :width] = _numbers(group.statistics)
            values[row, slot, width:width + variables] = _numbers(group.offset)
            values[row, slot, width + variables:] = _numbers(group.log_scale)
            np.add.at(held, row, 1)
            finite[row[~group.finite.detach().to("cpu").numpy()]] = False
        return values.reshape(rows, slots * block), finite & (held > 0)
