"""The generic set computed on the card a sub-batch at a time, each shape's computation captured once as CUDA graphs and
replayed (``GraphedStatistics``): the chosen numbers are the direct computation's (``statistic_sets.compute``), bit for
bit.

WHY. The generic set's numbers take some hundreds of torch's operations a batch, each launched on its own; on the card,
for a batch of a few hundred recordings, launching them costs more than computing them. A CUDA graph launches a captured
sequence of them as one.

SUB-BATCHES. A batch is cut into sub-batches of as many recordings as ``budget`` frames hold (``sub_batch_rows``: by
default 5,120,000 frames, 5,120 recordings of 1,000 frames or 512 of 10,000; at least one), the last filled up with
recordings of zeros, whose numbers are dropped. Every row's numbers are its own, whatever the rows beside it
(core/SBI/generic_set.py), so the zeros change no other row's bits, and every sub-batch of a length has one shape: a
batch smaller than a sub-batch is computed as a whole one.

TWO PARTS A SUB-BATCH. The peak's width is read at a ladder of smoothings cut by the batch's highest peak bin, a number
only a read of the card gives. So each shape has two graphs. The first computes every number but the width
(``generic_set.before_the_width``), the driven numbers when the choice holds them, and the sub-batch's highest peak bin;
that one value is read back, the processor waiting on an event, a sub-batch's only wait; the second reads the width
at the highest bin rounded up to a power of two (``widest_bucket``, a graph for each power met), whose ladder reads the
same bits as the exact bin's (``generic_set.with_the_width``). A shape is a sub-batch's rows and frames, with, when the
choice holds the driven numbers, the drive's entry points and precision and whether tones are given, and the frame
interval the tones are read at; a choice without the driven numbers does not compute them, and ignores the drive.

MEMORY. The graphs of an instance share one pool of the card's memory, which holds their temporaries, and one buffer,
which holds the sub-batch's recordings (and its drive and tones), what the first part hands the second (P, the other 46
numbers, the peak's bin, whether each recording is finite, the highest bin and the driven numbers) and the numbers; each
graph reads and writes its own views of it. Nothing a graph leaves in the pool outlives its replay, so every graph's
temporaries may lie where any other's did: the pool holds at least what one sub-batch's computation holds at its peak,
and more as shapes of other lengths ask for blocks of sizes it does not hold. At the default budget the graphs of 512
recordings of 10,000 frames hold about 0.6 GiB of the card with the buffer (their computation, made directly, 0.35 at
its peak), and those of the 16 lengths log-spaced from 1,000 to 10,000 frames, driven and spontaneous, 1.1 to 1.2 GiB;
at twice the budget they held 2.25 to 2.43 GiB, and were at most 6 % faster at 10,000 frames and no faster at 1,000.
The buffer takes about 9 bytes a frame of a sub-batch (14 with a drive of one entry point), an eighth of it room to
grow. Replays are never concurrent, and each sub-batch's numbers are copied out of the buffer before the next
sub-batch is filled in. The buffer grows when a shape needs more, every graph then dropped and captured again.
``drop`` lets the graphs, their pool and the buffer go.

WHAT THE GRAPHS READ THAT IS NOT THEIRS. Each part runs once before it is captured, on a stream of its own: that run
makes what the computation makes once a process (the card's kernels, the constants that generic_set and statistic_sets
keep) and cuFFT's plans, kept in torch's plan cache. A graph replays the plans it captured, and a plan the cache
lets go (cleared, as an out-of-memory recovery clears it, or evicted while the cache is full) would be replayed onto
freed memory. So each call first runs a marker FFT that nothing else in PRISM asks for, a two-dimensional one (torch
makes it one plan of its own, and every other transform PRISM makes is one-dimensional): if the cache had let the
marker's plan go, or its capacity changed, every graph is captured again; while the cache has room for fewer plans than
a call could add, the numbers are computed directly, with one warning record, and the graphs are dropped. A replay does
not refresh a plan's place in the cache, so a cache that evicts plans has first filled up, and the next call sees it
full. A cache shrunk and grown back to its capacity between two calls, its marker kept, is not seen: nothing in PRISM
resizes it.

Each graph is captured in thread-local mode, so that another thread's work on the card neither fails a capture nor is
failed by it. A capture that fails raises, as the direct computation would.

ON THE PROCESSOR, for float64 recordings, for a batch of no recordings or of fewer than 4 frames, and for a choice
without the generic set, the call is the direct computation, ``statistic_sets.compute``. Sets other than the generic one
(the hand-made features) are computed directly over the whole batch, as ``compute`` computes them, and joined in the
order chosen.
"""
from __future__ import annotations

import logging
import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from core.SBI import generic_set
from core.SBI import statistic_sets

log = logging.getLogger(__name__)

FRAMES_PER_SUB_BATCH = 5_120_000
_ALIGN = 256                 # bytes: where each of the buffer's views begins
_MARKER = (1, 3, 5)          # the marker FFT's input, one image of 3 by 5: torch plans its two-dimensional transform as
                             # one plan; of a 3 by 5 tensor it would make two one-dimensional ones, the first asked for
                             # by the driven numbers of 3 recordings of 5 frames
_PLAN_ROOM = 8               # the plans a call may add to cuFFT's cache, with room: the marker's, and up to four a
                             # shape's, made once, when its first part runs before its capture (a capture makes none)
_GENERIC = len(generic_set.GENERIC_NAMES)
_DRIVEN = len(generic_set.DRIVEN_NAMES)


def _at_least_one(value, what: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{what} must be a whole number; got {value!r}")
    try:
        whole = operator.index(value)
    except TypeError:
        raise TypeError(f"{what} must be a whole number; got {value!r}") from None
    if whole < 1:
        raise ValueError(f"{what} must be at least 1; got {whole}")
    return whole


def sub_batch_rows(frames: int, budget: int = FRAMES_PER_SUB_BATCH) -> int:
    """As many recordings of ``frames`` as ``budget`` frames hold, at least one; a ValueError for a length or a budget
    below one frame."""
    frames = _at_least_one(frames, "a recording's frames")
    budget = _at_least_one(budget, "the frames a sub-batch holds")
    return max(1, budget // frames)


def widest_bucket(widest: int) -> int:
    """The power of two at or above ``widest``, at least 1: the bin the peak's width is read up to, for a sub-batch
    whose highest peak bin is ``widest``."""
    widest = operator.index(widest)
    return 1 if widest <= 1 else 1 << (widest - 1).bit_length()


# ── cuFFT's plan cache ──────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class _Plans:
    """A card's marker for its plan cache: the marker FFT's input, the capacity last seen, and the epoch, raised each
    time the cache is seen to have let plans go."""
    marker: torch.Tensor
    capacity: int
    epoch: int = 0


_PLANS: dict[int, _Plans] = {}


def _plan_epoch(device: torch.device) -> int | None:
    """The epoch of the card's plan cache, raised when the cache has let the marker's plan go or changed its capacity
    since the last look (any graph captured before then is captured again); None while the cache has room for fewer
    than ``_PLAN_ROOM`` plans, so that a capture could evict a plan a graph replays."""
    cache = torch.backends.cuda.cufft_plan_cache[device.index]
    plans = _PLANS.get(device.index)
    if plans is None:
        plans = _PLANS[device.index] = _Plans(torch.zeros(_MARKER, dtype=torch.float64, device=device), cache.max_size)
    if cache.max_size != plans.capacity:
        plans.capacity = cache.max_size
        plans.epoch += 1
    if cache.max_size - cache.size < _PLAN_ROOM:
        return None
    before = cache.size
    torch.fft.rfft2(plans.marker)
    if cache.size != before:
        plans.epoch += 1
    return plans.epoch


# ── a shape's graphs ────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class _Shape:
    """What a sub-batch's graphs are captured for: its rows and frames, and, when the choice holds the driven numbers,
    the drive's entry points (0 without a drive) and precision, whether tones are given, and the frame interval the
    tones are read at (None without them)."""
    rows: int
    frames: int
    entries: int
    drive: torch.dtype | None
    tones: bool
    interval: float | None


@dataclass
class _Views:
    """A shape's views of the buffer: what a sub-batch is given, what the first part hands the second, the numbers."""
    traces: torch.Tensor
    drive: torch.Tensor | None
    tones: torch.Tensor | None
    power: torch.Tensor
    numbers: torch.Tensor
    peak: torch.Tensor
    finite: torch.Tensor
    highest: torch.Tensor
    driven: torch.Tensor | None
    out: torch.Tensor


@dataclass
class _Record:
    """A shape's views, the set input its graphs read (made of the views), its first part's graph and its second
    part's, one for each power of two met."""
    views: _Views
    inputs: statistic_sets.SetInput
    first: torch.cuda.CUDAGraph | None = None
    rest: dict[int, torch.cuda.CUDAGraph] = field(default_factory=dict)


class GraphedStatistics:
    """The chosen sets' numbers of a batch (``statistic_sets.compute``'s, bit for bit), the generic set's computed on
    the card a sub-batch at a time by graphs captured once for each shape and replayed (the module's account). Called
    as ``(inputs: SetInput) -> Tensor``, ``(rows, sum of the chosen widths)`` float32 on ``device``; ``budget`` is the
    frames a sub-batch holds. ``captures`` counts the graphs captured, ``shapes`` the (rows, frames) of the shapes
    held; ``drop`` lets every graph, its memory and the buffer go."""

    def __init__(self, chosen: Sequence[statistic_sets.Chosen] | statistic_sets.Chosen, *, device,
                 budget: int = FRAMES_PER_SUB_BATCH):
        if isinstance(chosen, statistic_sets.Chosen):
            chosen = (chosen,)
        try:
            chosen = tuple(chosen)
        except TypeError:
            raise TypeError(f"the statistics are a choice of sets (statistic_sets.choose); got "
                            f"{type(chosen).__name__}") from None
        if not all(isinstance(part, statistic_sets.Chosen) for part in chosen):
            raise TypeError(f"the statistics are a choice of sets (statistic_sets.choose); got "
                            f"{[type(part).__name__ for part in chosen]}")
        self._chosen = chosen
        self._budget = _at_least_one(budget, "the frames a sub-batch holds")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._device = device
        generic = [part for part in chosen if part.set is statistic_sets.GENERIC]
        self._graphed = bool(generic) and device.type == "cuda"
        self._driven = any(column >= _GENERIC for part in generic for column in part.columns)
        self._width = _GENERIC + (_DRIVEN if self._driven else 0)
        for part in chosen:   # each choice's columns copied to the device now, not while a graph is captured
            statistic_sets.places(part.columns, device)
        self._records: dict[_Shape, _Record] = {}
        self._buffer: torch.Tensor | None = None
        self._pool = None
        self._epoch: int | None = None
        self._captures = 0
        self._short_said = False
        if self._graphed:
            self._host = torch.empty((), dtype=torch.int64, pin_memory=True)
            self._event = torch.cuda.Event()
            self._side = torch.cuda.Stream(device)

    @property
    def captures(self) -> int:
        """How many graphs this instance has captured."""
        return self._captures

    @property
    def shapes(self) -> tuple[tuple[int, int], ...]:
        """The (rows, frames) of every shape whose graphs are held, in the order first captured."""
        held: list[tuple[int, int]] = []
        for shape, record in self._records.items():
            if record.first is not None and (shape.rows, shape.frames) not in held:
                held.append((shape.rows, shape.frames))
        return tuple(held)

    def drop(self) -> None:
        """Let every graph, the pool their memory lies in and the buffer go; the next call captures what it needs
        again."""
        self._forget()
        self._buffer = None

    @torch.no_grad()
    def __call__(self, inputs: statistic_sets.SetInput) -> torch.Tensor:
        if not isinstance(inputs, statistic_sets.SetInput):
            raise TypeError(f"the sets are computed from a SetInput; got {type(inputs).__name__}")
        x = inputs.traces
        if x.device != self._device:
            raise ValueError(f"these statistics are computed on their device, {self._device}; the recordings are on "
                             f"{x.device}")
        rows, frames = x.shape
        generic = None
        if self._graphed and x.dtype == torch.float32 and rows > 0 and frames >= 4:
            with torch.cuda.device(self._device):
                generic = self._generic(inputs)
        if generic is None:
            return statistic_sets.compute(self._chosen, inputs)
        computed = {id(statistic_sets.GENERIC): generic}
        parts = []
        for part in self._chosen:
            if id(part.set) not in computed:
                computed[id(part.set)] = part.set.compute(inputs)
            parts.append(computed[id(part.set)].index_select(1, statistic_sets.places(part.columns, self._device)))
        return torch.cat(parts, dim=1)

    # ── the generic set, a sub-batch at a time ──────────────────────────────────────────────────────────────────────
    def _generic(self, inputs: statistic_sets.SetInput) -> torch.Tensor | None:
        """The generic set's numbers, version 2's and, when chosen, the driven ones, ``(rows, width)`` float32; None
        while the plan cache is short of room."""
        epoch = _plan_epoch(self._device)
        if epoch is None:
            self._forget()
            if not self._short_said:
                log.warning("torch's cuFFT plan cache on %s has room for fewer than %d plans, so the generic set is "
                            "computed without its graphs until it has room", self._device, _PLAN_ROOM)
                self._short_said = True
            return None
        self._short_said = False
        if epoch != self._epoch:
            self._forget()
            self._epoch = epoch
        rows, frames = inputs.traces.shape
        size = sub_batch_rows(frames, self._budget)
        record = self._record(inputs, size)
        views = record.views
        out = torch.empty((rows, self._width), dtype=torch.float32, device=self._device)
        for start in range(0, rows, size):
            stop = min(start + size, rows)
            self._fill(views, inputs, start, stop)
            if record.first is None:
                record.first = self._capture(lambda: self._first(record))
            record.first.replay()
            bucket = widest_bucket(self._highest(views.highest))
            graph = record.rest.get(bucket)
            if graph is None:
                graph = record.rest[bucket] = self._capture(lambda: self._rest(record, bucket))
            graph.replay()
            out[start:stop].copy_(views.out[:stop - start])
        return out

    @staticmethod
    def _first(record: _Record) -> None:
        """The first part: every number but the width, the driven numbers when chosen, the highest peak bin."""
        views = record.views
        at = generic_set.before_the_width(views.traces)
        views.power.copy_(at.power)
        views.numbers.copy_(at.numbers)
        views.peak.copy_(at.peak)
        views.finite.copy_(at.finite)
        views.highest.copy_(at.peak.max())
        del at
        if views.driven is not None:
            views.driven.copy_(generic_set.driven_numbers(record.inputs))

    @staticmethod
    def _rest(record: _Record, bucket: int) -> None:
        """The second part: the width read at the ladder ``bucket`` gives, and the numbers joined."""
        views = record.views
        numbers = generic_set.with_the_width(
            generic_set.AtThePeak(views.numbers, views.power, views.peak, views.finite), bucket)
        if views.driven is not None:
            numbers = torch.cat([numbers, views.driven], dim=1)
        views.out.copy_(numbers)

    def _capture(self, work: Callable[[], None]) -> torch.cuda.CUDAGraph:
        """``work`` run once on a stream of its own (what it makes once, it makes there), then captured into the
        instance's pool."""
        current = torch.cuda.current_stream(self._device)
        self._side.wait_stream(current)
        with torch.cuda.stream(self._side):
            work()
        current.wait_stream(self._side)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, capture_error_mode="thread_local"):
            work()
        self._captures += 1
        return graph

    def _highest(self, highest: torch.Tensor) -> int:
        """The sub-batch's highest peak bin, read through pinned memory once the card has written it."""
        self._host.copy_(highest, non_blocking=True)
        self._event.record(torch.cuda.current_stream(self._device))
        self._event.synchronize()
        return int(self._host)

    @staticmethod
    def _fill(views: _Views, inputs: statistic_sets.SetInput, start: int, stop: int) -> None:
        """Recordings ``start`` to ``stop`` into the sub-batch's views, the rows past them zeros."""
        count = stop - start
        pairs = [(views.traces, inputs.traces)]
        if views.drive is not None:
            pairs.append((views.drive, inputs.drive))
        if views.tones is not None:
            pairs.append((views.tones, inputs.tones))
        for view, given in pairs:
            view[:count].copy_(given[start:stop])
            if count < view.shape[0]:
                view[count:].zero_()

    # ── shapes and the buffer ───────────────────────────────────────────────────────────────────────────────────────
    def _shape(self, inputs: statistic_sets.SetInput, rows: int) -> _Shape:
        frames = inputs.traces.shape[1]
        drive, tones = inputs.drive, inputs.tones
        if not self._driven or drive is None:
            return _Shape(rows, frames, 0, None, False, None)
        return _Shape(rows, frames, drive.shape[1], drive.dtype, tones is not None,
                      inputs.frame_interval if tones is not None else None)

    def _record(self, inputs: statistic_sets.SetInput, rows: int) -> _Record:
        """The shape's record, made with its views of the buffer (grown, every graph dropped, when it holds too
        little)."""
        shape = self._shape(inputs, rows)
        record = self._records.get(shape)
        if record is not None:
            return record
        regions, need = self._layout(shape)
        if self._buffer is None or self._buffer.numel() < need:
            self._forget()
            self._buffer = None
            self._buffer = torch.empty(need + need // 8, dtype=torch.uint8, device=self._device)
        made = {}
        for name, (offset, dtype, size) in regions.items():
            nbytes = math.prod(size) * dtype.itemsize
            made[name] = self._buffer[offset:offset + nbytes].view(dtype).view(size)
        views = _Views(**{name: made.get(name) for name in _Views.__dataclass_fields__})
        given = statistic_sets.SetInput(views.traces, inputs.frame_interval, drive=views.drive, tones=views.tones)
        record = self._records[shape] = _Record(views, given)
        return record

    def _layout(self, shape: _Shape) -> tuple[dict[str, tuple[int, torch.dtype, tuple[int, ...]]], int]:
        """Each view's place in the buffer, ``(offset in bytes, dtype, size)``, and the bytes they take."""
        rows, frames = shape.rows, shape.frames
        wanted = [("traces", torch.float32, (rows, frames))]
        if shape.entries:
            wanted.append(("drive", shape.drive, (rows, shape.entries, frames)))
        if shape.tones:
            wanted.append(("tones", torch.float64, (rows, 2, 2)))
        wanted += [("power", torch.float32, (rows, frames + 1)), ("numbers", torch.float64, (rows, _GENERIC)),
                   ("peak", torch.int64, (rows,)), ("finite", torch.bool, (rows,)), ("highest", torch.int64, ())]
        if self._driven:
            wanted.append(("driven", torch.float32, (rows, _DRIVEN)))
        wanted.append(("out", torch.float32, (rows, self._width)))
        regions, offset = {}, 0
        for name, dtype, size in wanted:
            regions[name] = (offset, dtype, size)
            offset += -(-math.prod(size) * dtype.itemsize // _ALIGN) * _ALIGN
        return regions, offset

    def _forget(self) -> None:
        """Every graph dropped, and its pool with it."""
        self._records = {}
        self._pool = None
