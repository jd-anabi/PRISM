"""The readable predictive check of a set posterior (core/SBI/set_records.py): an observation judged against the
posterior's draws given it, each draw simulated at the observation's own design, by three statistics a person can read
off a recording; at a design, on observations simulated there as a calibration simulates its own
(core/SBI/set_calibration.py), or on one recorded observation; written as a record of kind ``calibration``.

THE READABLE STATISTICS (``readable``). Each recording is read as recorded, in its channel's units: its frames less
their mean over their standard deviation (``set_simulation.normalised``, as a training normalises its recordings), its
log scale put back where a level is read. Three statistics, each a vector:

* ``spectrum``: the log of the recording's one-sided power spectral density, in its units squared a hertz, from the
  periodogram of its full length (its mean removed), ``2 dt |X_j|^2 / n`` at the bins ``j`` above 0 and below the
  Nyquist frequency, averaged over runs of ``SPECTRUM_RUN`` adjacent bins, a short last run left out: 499 numbers for
  a recording of 10,000 frames of 1 ms, a run a hertz wide from 0.1 Hz;
* ``amplitude``: the shares of its frames in ``AMPLITUDE_BINS`` equal bins over ``SPAN`` standard deviations each side
  of its mean, the two end bins open beyond;
* ``increments``: for each lag of ``LAGS`` frames, the shares of the increments over that lag, standardised by their
  own mean and spread, in ``INCREMENT_BINS`` equal bins over ``SPAN`` standard deviations each side, the ends open; a
  lag the recording is too short for reads as numbers that are not finite.

A recording that is constant, or holds a frame that is not finite, reads as numbers that are not finite throughout. The
bins, the runs and the lags are the same for an observation and its draws. Every sum over a row is taken in an order
its length alone fixes, and the logs in double precision, so on the processor, whose transform is numpy's and takes
each row on its own, a recording's statistics are its own whatever recordings are read beside it, bit for bit, as the
tests hold them. On the card the transform is cuFFT's, which promises no such sameness across the counts of rows it
transforms together: there a recording's statistics are its own to rounding, and no test holds them to the bit. A
batch of a simulation's recordings, normalised as the set simulation call holds them, reads as
the same recordings read as recorded (``batch_readable``), in batches of at most ``READ_FRAMES`` frames. A recording
of several variables is read variable by variable, each variable it keeps a recording of its own in its channel's
units, and a variable it hides is read by no test: what a test reads is one variable of one recording.

THE P-VALUE (``discrepancy``, ``p_value``, ``judged``). One statistic of one recording is one test. Its reference is
the mean and the population spread of each of its numbers over the observed and its draws together, N + 1 recordings,
each sum taken over the values in order of size, so that the reference is the same, bit for bit, whichever of the N +
1 is the observed; a number whose spread is 0 is left out. Each recording's discrepancy is the mean of its squared
standardised differences, and the p-value is ``(1 + #{draws at or above the observed}) / (1 + N)``, a tie counted
against the observed. Since the observed is judged by the same reference as its draws, an observation exchangeable
with its draws, drawn as they are and apart from them, is one of N + 1 exchangeable recordings, and its p-value is at
or above uniform, exactly. A correct posterior's own observation is not exchangeable with its draws, which are drawn
given it: its p-value is a posterior predictive p-value (Meng, 1994), conservative in typical cases, lying nearer the
middle or 1 the more the statistics inform the parameters, and at worst under a level about twice as often as the
level. That bound is Meng's for a discrepancy fixed before the draws; here each discrepancy's reference is pooled over
the observation's own draws, so the bound is read as an approximation, not a guarantee. A draw any of whose numbers is
not finite is left out of the reference and the p-value, and counted (and made up, as THE DRAWS says): a test counts
as left out the draws not finite among those it went through to read its full count, not one drawn after them, which
it never read; an observed statistic that is not finite is judged by no p-value.

THE CORRECTION (``count_tests``, ``flagged``). An observation is judged by three tests a recording and variable it
keeps (three a recording for a posterior of one variable), and flagged when its
smallest p-value times its tests lies under ``LEVEL`` (Bonferroni's correction: an observation exchangeable with its
draws is flagged at most one time in a hundred; a correct posterior's own observation at worst about twice that, on
the approximation THE P-VALUE names, and in typical cases less, its flagged share falling toward 0 as the statistics
inform the parameters). The smallest p-value is one over the draws and one, so the draws are at least
``DRAWS_A_TEST`` times the tests, a corrected 1 % reachable; fewer are refused. A test that reads fewer draws than
that, its lost draws not all made up, may not reach it (at 600 draws and 6 tests, one draw lost leaves one over 600
times 6, which is 1 % and not under it): whether each test can still flag (``reachable``, read by the flagged rule
itself) is recorded, and each that cannot is warned of, naming the observation, the recording (and, of several
variables, the variable) and the statistic. A
design passes when at most ``PASS_SHARE`` of the observations read are flagged: 4 of 100, which a correct posterior
passes in typical cases at least as easily as a share of 1 % an observation would. Of 100 observations read, a
posterior flagging 1 % of them fails a design 0.34 % of the time (five flagged or more, by the binomial count), and
at the worst case of 2 %, 5.1 %; how often the check flags a moderately wrong posterior is what the references
measure.

THE DRAWS (``Draws``). For each observation, its representation read by the posterior's encoder, the flow is drawn from
given it, each draw put back from the z-scored coordinates the training drew in and through the box's bijection into the
simulator's parameters, as an inference puts its draws back; a draw whose time scale takes the design's longest
recording past the fine-step guard is drawn again whole from the flow, up to ``set_training.REDRAW_ROUNDS`` rounds,
the redraws counted, and the rest left out and counted. A draw a test loses, left out past the guard or its statistic
not finite, is made up (``topped_up``): after the observation's main draws, in rounds, each of as many draws as the test
lacking most lacks, drawn, simulated and read as the main draws are, from the same generators, at the same design,
until every test whose observed statistic is finite reads the check's full count of finite draws (its ``draws``) or
``TOP_UP_ROUNDS`` rounds were drawn; each test then reads its first full count of finite draws in the order drawn. A
check that loses no draw asks for its main draws alone and judges exactly what it judged before the rounds were made,
bit for bit; one that loses draws draws its next observation's from where its rounds left the generators. The
references' observations are topped up alike. The draws are simulated at the observation's own design, by the set
simulation call built for the posterior's experiment reading no statistic set, in calls cut as the posterior's
training cut its own (``set_training.split_calls``), each call under a pair of keys from the draws' own generator
(``set_calibration.check_generator`` of ``DRAWS``), the starts from a numpy generator seeded from it, the card's
cached memory let go before each call; each call's recordings are read by the readable statistics on the card before
the next is simulated. The flow is drawn from under torch's generators seeded from the draws' own seed
(``set_calibration.check_seed``), on the encoder's device. The time spent drawing from the flow, simulating and reading
the statistics is logged once the check is done.

AT A DESIGN. ``observations`` observations simulated at the design as a calibration simulates its own
(``set_calibration.simulated_observations``, under the check's own name, ``CHECK``), each recording keeping the
variables ``variables`` names (every variable the posterior was trained on for None) and hiding the others, as a
calibration at that subset keeps them, and its draws simulated at the same rows; read by the encoder
(``set_calibration.read_observations``); one none of whose recordings is finite is left out and counted. With
``references``, three references are judged as observations are, reported and not judged: white noise, Gaussian at each
recording's mean and spread, and a pure tone at the design's first tone frequency (``reference_tone``'s, a fixed share
of the highest frequency the frames show, for a design with none), at each recording's mean and spread, each variable
kept at its own, each for the first
``REFERENCE_OBSERVATIONS`` observations read, their
recordings reduced as an inference reduces a recorded observation's (``set_inference.observed_batch``); and the
parameters outside the box, each parameter in turn ``OUTSIDE`` of its width past its high end (in the log on a log box)
and the others at the box's middle, simulated at the design, one past the guard left out and counted. Each reference's
flagged share is the share of its observations read that are flagged. The references draw from a generator of their
own (``REFERENCES``). A narrowed posterior (core/SBI/set_rounds.py) is checked at the design its round was trained
at alone, with its round's variables, its observations' truths drawn inside its region as the calibration draws them, a
row past the guard drawn again whole and counted as ``rows_redrawn`` (an amortized posterior's time scales as
``time_scales_redrawn``). Its draws given each observation, at a design or at a recorded observation, are the flow's
own, as THE DRAWS says, not cut to the region: the flow was trained on rows inside it, and a draw it makes outside is
simulated and judged as drawn.

AT A RECORDED OBSERVATION. One observation an inference from sets of recordings wrote
(``set_inference.load_set_observation``), its recordings checked against the posterior as an inference checks its own
(``set_inference.check_described``) and reduced and read as an inference reads them, its own variables kept and the
others hidden, no other variables to be named; each refusal there is made under
the observation, a model that is not one of one's own staying under the model. Its draws are simulated at its own
design, at the posterior's frame interval, and each is read at that interval, the observation at its own. There is no
verdict of a design. A narrowed posterior reads a recorded observation as an inference reads recordings
(``set_inference.narrowed_reading``): one of another design or of other variables than its round's is refused under the
observation whatever is accepted, and one of another digest than its region's observation only with the consent to read
another observation (``accept``).

THE RECORD. Kind ``calibration``, its parents the posterior, the prior it was trained from and, at a recorded
observation, the observation; its body holds its results alone, as every calibration's does: ``mode`` ``"sets"`` and
``check`` ``"predictive"``, the design's name, its file's text as the software writes it and that text's sha256, or the
observation's id; the seed, the draws and the tests; for a posterior of several variables, the variables read; the
statistics' settings; the observations simulated, read and left out; for each observation read, its p-values by
recording and statistic (recording by recording, each recording's variables in their order, for several variables),
the draws each test read and left out
and whether it can still flag (None for a test not judged), the draws simulated, drawn again and left out past the
guard, the draws drawn again in place of those lost (``drawn_again``), its smallest p-value, that times its tests and
whether it is flagged; the flagged count, the count of observations holding a test that cannot flag
(``unreachable``), and whether the design passes; each reference's observations, those read, flagged and holding a
test that cannot flag, and their share; and which observations the figures show. The figures, PNG files of the
record, show the draws' 5 to 95 % band and their median against the observed, a figure a statistic and a panel a
recording (a recording and variable, for several), for the first observation read and the most flagged, the one of smallest corrected p-value; a recording's
band is read over the draws its tests read, its first full count of finite draws, not a draw drawn after them. A
narrowed posterior's results hold, under ``accepted``, the consents it was read under, and the consent to read another
observation after them when it was used. Its configuration holds the observations, the draws, the seed, whether the
references were judged and the variables read, in the channels' order.
``results.json`` is a copy of the results to read. A seed of None draws one and records it.

Every knob is an argument; the store's record is the only file written. The command line's ``sets ppc``
(core/tool/sets.py) reaches this module, and ``sets pass-rule`` through the rule; the window's Checks step reaches it
through the pass rule, and its Inference step, which checks an observation it inferred.
"""
from __future__ import annotations

import json
import logging
import math
import random
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from core import experiments, registry, rng
from core.artifacts.store import check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager
from core.refusals import Refusal, default_clause, default_text, require_at_least
from core.runs import public_entry
from core.SBI import (design_draws, generic_set, hybrid, reparam, set_calibration, set_inference, set_records,
                      set_simulation, set_training, training_rows)
from core.SBI.set_simulation import SetBatch, SetSimulator
from core.SBI.set_training import Rows

log = logging.getLogger(__name__)

#: The readable statistics, in the order each recording's are judged.
STATISTICS = ("spectrum", "amplitude", "increments")
#: The adjacent bins of the periodogram a number of the spectrum averages.
SPECTRUM_RUN = 10
#: The histograms' bins, over ``SPAN`` standard deviations each side of the mean, and the increments' lags, in frames.
AMPLITUDE_BINS = 20
INCREMENT_BINS = 16
SPAN = 4.0
LAGS = (1, 10, 100)
#: An observation is flagged when its smallest p-value times its tests lies under this.
LEVEL = 0.01
#: The draws an observation takes, at least, for each of its tests.
DRAWS_A_TEST = 100
#: The rounds of draws an observation takes, at most, after its main draws, in place of the draws its tests lost.
TOP_UP_ROUNDS = 5
#: The observations simulated at a design when no number is given, and the share of those read a design passes with
#: flagged.
OBSERVATIONS = 100
PASS_SHARE = 0.04
#: The observations of the white noise and of the pure tone each; and the pure tone's frequency, in hertz, at a design
#: with no tone of its own and a frame every ``TONE_INTERVAL_S`` seconds, from which ``reference_tone`` follows the frames.
REFERENCE_OBSERVATIONS = 5
TONE, TONE_INTERVAL_S = 31.64, 0.001
#: How far past its high end each parameter is put outside the box, as a share of the box's width.
OUTSIDE = 0.25
#: The most frames a batch of the readable statistics reads.
READ_FRAMES = 2 ** 23
#: The check's name, and its posterior draws' and its references' names as checks of their own.
CHECK = "predictive"
DRAWS = "predictive draws"
REFERENCES = "predictive references"
#: The band the figures show the draws' statistics in, and the most numbers a quantile reads at once.
_BAND = (0.05, 0.5, 0.95)
_QUANTILE_ELEMENTS = 2 ** 23


# ── the readable statistics ──────────────────────────────────────────────────────────────────────────────────────────
def count_tests(recordings: int, variables: int = 1) -> int:
    """The tests an observation of ``recordings`` recordings, each keeping ``variables`` variables, is judged by: one a
    readable statistic of each variable of each."""
    return len(STATISTICS) * int(recordings) * int(variables)


def widths(frames: int) -> dict:
    """How many numbers each readable statistic of a recording of ``frames`` frames holds."""
    return {"spectrum": ((int(frames) - 1) // 2) // SPECTRUM_RUN, "amplitude": AMPLITUDE_BINS,
            "increments": len(LAGS) * INCREMENT_BINS}


def _transform(z: torch.Tensor) -> torch.Tensor:
    """Each row's real transform: numpy's on the processor, whose transform of a row is its own whatever the rows beside
    it; cuFFT's on the card."""
    if z.device.type == "cpu":
        return torch.from_numpy(np.fft.rfft(z.numpy(), axis=-1))
    return torch.fft.rfft(z, dim=-1)


def _histogram(values: torch.Tensor, bins: int) -> torch.Tensor:
    """Each row's shares of its values in ``bins`` equal bins over ``SPAN`` each side of 0, the ends open."""
    rows, count = values.shape
    edges = torch.linspace(-SPAN, SPAN, bins + 1, dtype=torch.float64)[1:-1].to(values.device, values.dtype)
    index = torch.bucketize(values, edges)
    index += (torch.arange(rows, device=values.device) * bins)[:, None]
    held = torch.bincount(index.reshape(-1), minlength=rows * bins).reshape(rows, bins)
    return held.to(torch.float32) / count


@torch.no_grad()
def _read(z: torch.Tensor, log_scale: torch.Tensor, frame_interval: float) -> dict:
    """The readable statistics of recordings held normalised: ``z`` (n, frames) float32, each recording less its mean
    over its deviation, and ``log_scale`` (n,), the log of its deviation; NaN throughout for a recording whose log scale
    is not finite."""
    rows, frames = z.shape
    shape = widths(frames)
    runs = shape["spectrum"]
    if runs:
        transform = _transform(z)
        power = transform.real.square() + transform.imag.square()
        del transform
        parts = power[:, 1:1 + runs * SPECTRUM_RUN].reshape(rows, runs, SPECTRUM_RUN)
        summed = parts[..., 0].clone()
        for k in range(1, SPECTRUM_RUN):
            summed += parts[..., k]
        del power, parts
        density = summed.double() * (2.0 * float(frame_interval) / (SPECTRUM_RUN * frames))
        spectrum = (torch.log(density) + 2.0 * log_scale.double()[:, None]).to(torch.float32)
    else:
        spectrum = torch.zeros((rows, 0), dtype=torch.float32, device=z.device)
    amplitude = _histogram(z, AMPLITUDE_BINS)
    parts = []
    for lag in LAGS:
        if lag + 1 < frames:
            standard, _offset, spread = set_simulation.normalised(z[:, lag:] - z[:, :-lag])
            held = _histogram(standard, INCREMENT_BINS)
            held[~torch.isfinite(spread)] = math.nan
        else:
            held = torch.full((rows, INCREMENT_BINS), math.nan, dtype=torch.float32, device=z.device)
        parts.append(held)
    increments = torch.cat(parts, dim=1)
    bad = ~torch.isfinite(log_scale)
    read = {"spectrum": spectrum, "amplitude": amplitude, "increments": increments}
    for values in read.values():
        values[bad] = math.nan
    return read


@torch.no_grad()
def readable(traces: torch.Tensor, frame_interval: float) -> dict:
    """The readable statistics (the module's account) of each recording of ``traces``, (n, frames) as recorded, in its
    channel's units, ``frame_interval`` seconds between its frames: ``{"spectrum", "amplitude", "increments"}``, each
    (n, its width) float32 on the recordings' device."""
    z, _offset, log_scale = set_simulation.normalised(traces)
    return _read(z, log_scale, frame_interval)


def _slot_frames(designs) -> list:
    """Each slot's frames, one length a slot over every row; a ValueError for a slot of two lengths."""
    frames = designs.frames
    if not bool((frames == frames[:1]).all()):
        raise ValueError("A batch read by the readable statistics holds one length a slot over all its rows.")
    return [int(value) for value in frames[0].tolist()]


def _empty(rows: int, frames: list, device) -> list:
    return [{kind: torch.full((rows, width), math.nan, dtype=torch.float32, device=device)
             for kind, width in widths(length).items()} for length in frames]


def kept_places(designs) -> list:
    """The places on the variables axis of the variables the rows of ``designs`` keep, in the channels' order, one set
    of variables over every row; a ValueError for rows that keep other variables than each other."""
    kept = designs.kept
    if not bool((kept == kept[:1]).all()):
        raise ValueError("A batch read by the readable statistics keeps one set of variables over all its rows; its "
                         "rows keep other variables than each other.")
    return [place for place, keeps in enumerate(kept[0].tolist()) if keeps]


def unit_frames(designs) -> list:
    """Each recording's frames, one length a slot over every row, once for each variable its rows keep: the frames
    of what each test reads, recording by recording and, within each, variable by variable."""
    count = len(kept_places(designs))
    return [length for length in _slot_frames(designs) for _variable in range(count)]


@torch.no_grad()
def _read_into(out: list, batch: SetBatch, frame_interval: float, *, start: int, device, batch_frames: int) -> None:
    """Read each recording of ``batch``, whose first row is ``start`` of ``out``'s, into ``out`` at its row, its slot
    and each variable its rows keep (``kept_places``), recording by recording and, within each, variable by variable,
    a batch of at most ``batch_frames`` frames at a time, on ``device``: each kept variable's trace and log scale, a
    variable a recording hides read by none."""
    places = kept_places(batch.designs)
    kept = len(places)
    for group in batch.groups:
        frames, count = int(group.frames), int(group.row.shape[0])
        step = max(1, int(batch_frames) // max(frames, 1))
        for first in range(0, count, step):
            last = min(first + step, count)
            rows = group.row[first:last].to(device) + int(start)
            slots = group.slot[first:last].to(device)
            for j, place in enumerate(places):
                # the variable's traces as one block of their own, not a view striding over the other variables
                trace = group.traces[first:last, place].to(device).contiguous()
                read = _read(trace, group.log_scale[first:last, place].to(device), frame_interval)
                for slot in torch.unique(slots).tolist():
                    mine = slots == slot
                    for kind in STATISTICS:
                        out[slot * kept + j][kind][rows[mine]] = read[kind][mine]


@torch.no_grad()
def batch_readable(batch: SetBatch, frame_interval: float, *, slots: int, device, batch_frames: int = READ_FRAMES):
    """The readable statistics of every recording of ``batch``, as the set simulation call or an observation's
    reduction holds them, normalised, each slot one length over the rows and one set of variables kept over them: for
    each of its ``slots`` slots and, within each, each variable its rows keep, in the channels' order, ``{kind:
    (rows, width)}`` float32 on the processor, NaN for a recording the batch does not hold; read on ``device`` in
    batches of at most ``batch_frames`` frames."""
    frames = unit_frames(batch.designs)[:int(slots) * len(kept_places(batch.designs))]
    out = _empty(int(batch.rows), frames, device)
    _read_into(out, batch, frame_interval, start=0, device=device, batch_frames=batch_frames)
    return [{kind: values.to("cpu") for kind, values in one.items()} for one in out]


# ── the p-value ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _sums(values: torch.Tensor) -> torch.Tensor:
    """Each column's sum over its values in order of size, float64: the same whichever row holds which value."""
    return generic_set.row_sums(torch.sort(values, dim=0).values.T.contiguous())


@torch.no_grad()
def discrepancy(observed: torch.Tensor, drawn: torch.Tensor) -> tuple[float, torch.Tensor]:
    """The observed's discrepancy and each draw's (the module's account), ``observed`` (k,) and ``drawn`` (N, k), all
    finite: a float and (N,) float64 on their device."""
    rows = torch.cat([observed.reshape(1, -1), drawn], dim=0).to(torch.float64)
    count = int(rows.shape[0])
    mean = _sums(rows) / count
    centred = rows - mean
    spread = torch.sqrt(_sums(centred * centred) / count)
    kept = spread > 0
    if not bool(kept.any()):
        each = torch.zeros(count, dtype=torch.float64, device=rows.device)
    else:
        z = centred[:, kept] / spread[kept]
        each = generic_set.row_sums(z * z) / int(kept.sum())
    return float(each[0]), each[1:]


def p_value(d_observed: float, d_drawn: torch.Tensor) -> float:
    """``(1 + #{draws at or above the observed}) / (1 + N)``, a tie counted against the observed."""
    return (1 + int((d_drawn >= d_observed).sum())) / (1 + int(d_drawn.shape[0]))


@dataclass(frozen=True)
class Judged:
    """A test's verdict: its p-value, None for an observed statistic that is not finite or no draw read; the draws
    read; and those left out, any of whose numbers is not finite."""
    p: "float | None"
    read: int
    left_out: int


@torch.no_grad()
def judged(observed: torch.Tensor, drawn: torch.Tensor, most: "int | None" = None) -> Judged:
    """One test of ``observed`` (k,) against ``drawn`` (N, k), a draw not finite left out and counted (the module's
    account); given ``most``, the first ``most`` finite draws alone are read, in their order, and the draws left out are
    those not finite among the draws gone through to read them (``_reach``), not one after them."""
    finite = torch.isfinite(drawn).all(dim=1)
    span = _reach(finite, most)
    kept = drawn[finite][:span.finite]
    read, left_out = int(kept.shape[0]), int((~finite[:span.drawn]).sum())
    if read == 0 or not bool(torch.isfinite(observed).all()):
        return Judged(p=None, read=read, left_out=left_out)
    d_observed, d_drawn = discrepancy(observed.to(kept.device), kept)
    return Judged(p=p_value(d_observed, d_drawn), read=read, left_out=left_out)


@dataclass(frozen=True)
class _Span:
    """How far a test reads into its draws: ``drawn``, the draws it goes through, in their order, and ``finite``, the
    finite draws among them it reads."""
    drawn: int
    finite: int


def _reach(finite: torch.Tensor, most: "int | None") -> _Span:
    """How far a test reading at most ``most`` of the finite draws ``finite`` (N,) marks goes, in their order: through
    every draw when ``most`` is None or fewer are finite, else through the ``most``-th finite one; none when ``most``
    is 0 or fewer."""
    total, count = int(finite.shape[0]), int(finite.sum())
    if most is None or count < int(most):
        return _Span(drawn=total, finite=count)
    if int(most) <= 0:
        return _Span(drawn=0, finite=0)
    last = int(torch.nonzero(finite).flatten()[int(most) - 1])
    return _Span(drawn=last + 1, finite=int(most))


def flagged(p_values, tests: int) -> bool:
    """Whether the smallest of ``p_values`` (None for a test not judged) times ``tests`` lies under ``LEVEL``."""
    values = [p for p in p_values if p is not None]
    return bool(values) and min(values) * int(tests) < LEVEL


def reachable(read: int, tests: int) -> bool:
    """Whether a test that read ``read`` draws can still flag its observation, judged by ``tests`` tests: whether its
    least p-value, one over the draws read and one, would be flagged by ``flagged``'s rule."""
    return flagged([1 / (1 + int(read))], tests)


# ── the draws ────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class Drawn:
    """An observation's draws read: ``statistics``, for each slot, ``{kind: (draws, width)}`` on the card; ``draws``,
    those simulated; ``redrawn``, the draws drawn again past the guard; ``past``, those left out past it; ``again``,
    the draws asked for again, after the main draws, in place of those its tests lost; and ``rounds``, the rounds that
    took."""
    statistics: list
    draws: int
    redrawn: int
    past: int
    again: int = 0
    rounds: int = 0


class Draws:
    """The posterior's draws given an observation, each simulated at ``designs`` (one row) and read by the readable
    statistics, each variable the row keeps (the module's account): ``count`` a call of ``statistics``, for the set
    posterior ``posterior`` trained
    from ``prior``, simulated on the card ``device`` from the draws' own generator at ``seed``. ``spent`` holds the
    seconds spent drawing from the flow, simulating and reading; ``close`` lets the simulation's statistics go."""

    def __init__(self, cfg, posterior, prior, designs, *, count: int, seed: int, device):
        self.cfg, self.posterior, self.count = cfg, posterior, int(count)
        self.card = named_device(device)
        self.rows = set_calibration.row_draws(cfg, posterior, prior)
        self.frames = unit_frames(designs)
        self.longest = max(self.frames)
        self.interval = float(posterior.experiment.frame_interval)
        held = torch.zeros((1, 0))
        self.repeated = Rows.joined([Rows(theta=held, nd=held, rescale=held, designs=designs)] * self.count)
        training = posterior.manifest.body["training"]
        self.call_frames, self.batch_frames = int(training["call_frames"]), int(training["batch_frames"])
        self.generator = set_calibration.check_generator(DRAWS, seed)
        self.starts = np.random.RandomState(int(torch.randint(0, 2 ** 32, (1,), generator=self.generator,
                                                              dtype=torch.int64)))
        self.simulator = SetSimulator(registry.get(cfg.model), posterior.experiment, rescale_idx=cfg.rescale_idx,
                                      tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], chosen=(),
                                      device=self.card)
        self.spent = {"flow": 0.0, "simulation": 0.0, "statistics": 0.0}

    def _physical(self, drawn: torch.Tensor) -> torch.Tensor:
        latent = drawn.to("cpu", torch.float64) * self.posterior.theta_std + self.posterior.theta_mean
        transform = self.rows.T
        moved = latent.to(device=reparam.transform_device(transform), dtype=self.cfg.hw.dtype)
        return transform(moved).detach().to("cpu", torch.float64)

    def _past(self, physical: torch.Tensor) -> torch.Tensor:
        _nd, rescale = set_training.to_typed(physical, self.rows.names, self.rows.model_names)
        longest = torch.full((int(physical.shape[0]),), self.longest, dtype=torch.int64)
        return self.rows.past_the_guard(rescale[:, self.rows.t_column], longest)

    def _drawn(self, representation: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        estimator = self.posterior.estimator
        drawn = estimator.sample((count,), representation)[:, 0, :]
        physical = self._physical(drawn)
        past = self._past(physical)
        redrawn = rounds = 0
        while bool(past.any()) and rounds < set_training.REDRAW_ROUNDS:
            rounds += 1
            again = int(past.sum())
            redrawn += again
            fresh = estimator.sample((again,), representation)[:, 0, :]
            drawn[past.to(drawn.device)] = fresh
            physical[past] = self._physical(fresh)
            past = self._past(physical)
        kept = ~past
        return drawn[kept.to(drawn.device)], physical[kept], redrawn, int(past.sum())

    def _sync(self) -> float:
        if self.card.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.card)
        return time.monotonic()

    @torch.no_grad()
    def statistics(self, representation: torch.Tensor, count: "int | None" = None) -> Drawn:
        """``count`` draws given ``representation`` (1, width), the drawer's ``count`` when None, simulated and read:
        a ``Drawn``."""
        began = self._sync()
        drawn, physical, redrawn, past = self._drawn(representation, self.count if count is None else int(count))
        kept = int(physical.shape[0])
        out = _empty(kept, self.frames, self.card)
        self.spent["flow"] += self._sync() - began
        if kept:
            nd, rescale = set_training.to_typed(physical, self.rows.names, self.rows.model_names)
            rows = replace(self.repeated.taken(0, kept), theta=drawn.to("cpu", torch.float32), nd=nd, rescale=rescale)
            start = 0
            for call in set_training.split_calls(rows, self.call_frames, self.batch_frames):
                key, noise_key = training_rows.pass_keys(self.generator)
                began = self._sync()
                torch.cuda.empty_cache()
                batch = self.simulator.simulate(call.nd, call.rescale, call.designs, key=key, noise_key=noise_key,
                                                rng=self.starts)
                read = self._sync()
                _read_into(out, batch, self.interval, start=start, device=self.card, batch_frames=READ_FRAMES)
                del batch
                done = self._sync()
                self.spent["simulation"] += read - began
                self.spent["statistics"] += done - read
                start += call.count
        return Drawn(statistics=out, draws=kept, redrawn=redrawn, past=past)

    def close(self) -> None:
        self.simulator.statistics.drop()


# ── the observations ─────────────────────────────────────────────────────────────────────────────────────────────────
def _observations(observations) -> int:
    """The observations simulated at a design, refused below 1 with this check's own default."""
    try:
        return require_at_least("observations", observations, 1)
    except Refusal as error:
        said, clause = str(error), default_clause("observations")
        if clause and said.endswith(clause + "."):
            said = said[:-len(clause) - 1] + default_text(str(OBSERVATIONS)) + "."
        raise Refusal(said, field="observations") from None


def _draws(draws, tests: int, recordings: int, variables: int = 1) -> int:
    """The draws an observation takes: ``DRAWS_A_TEST`` times its tests when None; fewer refused under the draws."""
    least = DRAWS_A_TEST * int(tests)
    if draws is None:
        return least
    n = require_at_least("draws", draws, 1)
    if n < least:
        plural = "" if recordings == 1 else "s"
        each = "a recording" if variables == 1 else f"a recording and variable, of {variables} variables"
        raise Refusal(f"An observation of {recordings:,} recording{plural} is judged by {tests:,} tests, three "
                      f"{each}, and its smallest p-value, one over the draws and one at the least, falls under "
                      f"{LEVEL:g} once multiplied by its tests only with {least:,} draws or more, a hundred a test; "
                      f"got {n:,}{default_clause('draws')}.", field="draws")
    return n


def _prior(store, cfg, posterior):
    label = posterior.name or posterior.id
    reference = posterior.manifest.parents.get("prior")
    try:
        return set_records.load_training_prior(store, cfg, reference)
    except Refusal as error:
        raise Refusal(f"The posterior '{label}' was trained from the prior {reference!r}, which cannot be read: "
                      f"{str(error).rstrip('.')}.", field="posterior") from None


def _band(drawn: torch.Tensor, most: "int | None" = None) -> torch.Tensor:
    """The draws' 5 %, 50 % and 95 % quantiles of each number, over the draws all of whose numbers are finite, the first
    ``most`` of them in their order when it is given (those a test reads), (3, k) float32 on the processor; NaN with
    none."""
    finite = torch.isfinite(drawn).all(dim=1)
    kept = drawn[finite][:_reach(finite, most).finite]
    width = int(drawn.shape[1])
    if kept.shape[0] == 0 or width == 0:
        return torch.full((3, width), math.nan, dtype=torch.float32)
    q = torch.tensor(_BAND, dtype=kept.dtype, device=kept.device)
    step = max(1, _QUANTILE_ELEMENTS // int(kept.shape[0]))
    return torch.cat([torch.quantile(kept[:, first:first + step], q, dim=0) for first in range(0, width, step)],
                     dim=1).to("cpu", torch.float32)


def _shown(observed: list, drawn: Drawn, count: "int | None" = None) -> dict:
    """What a figure of an observation shows: each slot's observed statistics and its draws' band, over the draws its
    tests read (the first ``count`` finite draws, when it is given), on the processor."""
    return {"observed": [{kind: one[kind].to("cpu") for kind in STATISTICS} for one in observed],
            "band": [{kind: _band(theirs[kind], count) for kind in STATISTICS} for theirs in drawn.statistics]}


def _short(observed: list, drawn: Drawn, count: int) -> int:
    """The most draws any test of the observation ``observed`` lacks of ``count``: its draws all of whose numbers are
    finite fewer than that, for a test whose observed statistic is finite (one that is not is judged by none)."""
    most = 0
    for mine, theirs in zip(observed, drawn.statistics):
        for kind in STATISTICS:
            if bool(torch.isfinite(mine[kind]).all()):
                most = max(most, int(count) - int(torch.isfinite(theirs[kind]).all(dim=1).sum()))
    return most


def _joined(drawn: Drawn, more: Drawn, asked: int) -> Drawn:
    """``drawn`` with the draws ``more``, ``asked`` for again, after them."""
    statistics = [{kind: torch.cat([mine[kind], theirs[kind]]) for kind in STATISTICS}
                  for mine, theirs in zip(drawn.statistics, more.statistics)]
    return Drawn(statistics=statistics, draws=drawn.draws + more.draws, redrawn=drawn.redrawn + more.redrawn,
                 past=drawn.past + more.past, again=drawn.again + int(asked), rounds=drawn.rounds + 1)


def topped_up(drawer, observed: list, representation: torch.Tensor) -> Drawn:
    """The observation ``observed``'s draws given ``representation``, from ``drawer`` (a ``Draws``), topped up (the
    module's account): its main draws, ``drawer.count`` of them, and then, while a test whose observed statistic is
    finite reads fewer finite draws than that and fewer than ``TOP_UP_ROUNDS`` rounds were drawn, a round of as many
    draws as the test lacking most lacks, each round after the last. A check that loses no draw asks for the main draws
    alone."""
    count = int(drawer.count)
    drawn = drawer.statistics(representation)
    while drawn.rounds < TOP_UP_ROUNDS:
        need = _short(observed, drawn, count)
        if need <= 0:
            break
        drawn = _joined(drawn, drawer.statistics(representation, need), need)
    return drawn


def _judge(number: int, observed: list, drawn: Drawn, tests: int, count: int, label: str = "observation",
           units: "list | None" = None) -> dict:
    """The entry of observation ``number``: each of its tests judged on its first ``count`` finite draws, whether each
    can still flag, and its verdict; a warning for each test that cannot, naming the observation as ``label`` says it
    and what the test reads as ``units`` names each, the recording by its place when None."""
    p_values, left_out, read, can = [], [], [], []
    for slot, (mine, theirs) in enumerate(zip(observed, drawn.statistics), start=1):
        unit = f"recording {slot}" if units is None else units[slot - 1]
        verdicts = [judged(mine[kind], theirs[kind], most=count) for kind in STATISTICS]
        p_values.append([verdict.p for verdict in verdicts])
        left_out.append([verdict.left_out for verdict in verdicts])
        read.append([verdict.read for verdict in verdicts])
        judgeable = [bool(torch.isfinite(mine[kind]).all()) for kind in STATISTICS]
        can.append([reachable(verdict.read, tests) if seen else None for verdict, seen in zip(verdicts, judgeable)])
        for kind, verdict, flag in zip(STATISTICS, verdicts, can[-1]):
            if flag is False:
                log.warning(f"[sets] {label} {number}, {unit}: its {kind} test read {verdict.read:,} of its "
                            f"{count:,} draws, {drawn.rounds} rounds of drawing again after its main draws, and "
                            f"cannot flag it: one over the draws read and one, times its {tests} tests, is not under "
                            f"{LEVEL:g}.")
    values = [p for one in p_values for p in one if p is not None]
    smallest = min(values) if values else None
    return {"observation": int(number), "p_values": p_values, "left_out": left_out, "read": read, "reachable": can,
            "draws": int(drawn.draws), "redrawn": int(drawn.redrawn), "past_the_guard": int(drawn.past),
            "drawn_again": int(drawn.again), "smallest": smallest,
            "corrected": None if smallest is None else smallest * int(tests), "flagged": flagged(values, tests)}


def _unreachable(entry: dict) -> bool:
    """Whether an observation holds a test that cannot flag it."""
    return any(flag is False for one in entry["reachable"] for flag in one)


class _Judging:
    """The observations judged one by one, in their order, keeping what the figures of the first and of the most
    flagged show."""

    def __init__(self, drawer: Draws, tests: int, units: "list | None" = None):
        self.drawer, self.tests, self.units = drawer, int(tests), units
        self.entries, self.shown = [], {}
        self.most = None

    def judged(self, number: int, observed: list, representation: torch.Tensor,
               label: str = "observation") -> tuple[dict, Drawn]:
        """Observation ``number``'s entry and its draws, topped up (``topped_up``), its figures not kept."""
        drawn = topped_up(self.drawer, observed, representation)
        return _judge(number, observed, drawn, self.tests, int(self.drawer.count), label, self.units), drawn

    def one(self, number: int, observed: list, representation: torch.Tensor) -> dict:
        entry, drawn = self.judged(number, observed, representation)
        if not self.entries:
            self.shown[number] = _shown(observed, drawn, int(self.drawer.count))
            self.most = entry
        elif entry["corrected"] is not None and (self.most["corrected"] is None
                                                 or entry["corrected"] < self.most["corrected"]):
            if self.most["observation"] != self.entries[0]["observation"]:
                self.shown.pop(self.most["observation"], None)
            self.shown[number] = _shown(observed, drawn, int(self.drawer.count))
            self.most = entry
        self.entries.append(entry)
        del drawn
        return entry


def _said(entry: dict, total: int, label: str = "observation") -> str:
    corrected = entry["corrected"]
    reading = ("no test judged" if corrected is None
               else f"smallest p-value {entry['smallest']:.4g}, times its tests {corrected:.4g}")
    again = entry["drawn_again"]
    return (f"[sets] {label} {entry['observation']} of {total}: {reading}, "
            + ("flagged" if entry["flagged"] else "not flagged") + f"; {entry['draws']:,} draws"
            + (f", {again:,} of them drawn again in place of those lost." if again else "."))


# ── the references ───────────────────────────────────────────────────────────────────────────────────────────────────
def reference_tone(frame_interval: float) -> float:
    """The pure tone's frequency, in hertz, at a design with no tone of its own whose frames are ``frame_interval`` seconds
    apart: 0.0633 of half the frame rate, the highest frequency the frames show, which is ``TONE`` at 1 ms."""
    return TONE * (TONE_INTERVAL_S / float(frame_interval))


def _first_tone(designs) -> "float | None":
    tones = designs.tones()[0, :, :, 0].reshape(-1)
    tones = tones[torch.isfinite(tones)]
    return float(tones[0]) if tones.numel() else None


def _levels(simulated, slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each simulated recording's mean and deviation, of each variable its rows keep (``kept_places``), (rows, slots
    times the variables kept) float64, recording by recording and, within each, variable by variable, NaN where there
    is none."""
    places = kept_places(simulated.batch.designs)
    kept = len(places)
    rows = int(simulated.batch.rows)
    mean = torch.full((rows, slots * kept), math.nan, dtype=torch.float64)
    deviation = torch.full((rows, slots * kept), math.nan, dtype=torch.float64)
    for group in simulated.batch.groups:
        row, slot = group.row.to("cpu"), group.slot.to("cpu")
        for j, place in enumerate(places):
            mean[row, slot * kept + j] = group.offset[:, place].to("cpu", torch.float64)
            deviation[row, slot * kept + j] = torch.exp(group.log_scale[:, place].to("cpu", torch.float64))
    return mean, deviation


def _made(cfg, posterior, design, traces: list, device, variables) -> tuple:
    """Recordings made up at the design read as an inference reads an observation's: ``traces``, recording by recording
    and, within each, each of the variables ``variables`` names in the channels' order; its representation (1, width)
    and whether the encoder could read it."""
    conditions = {condition.name: condition for condition in design.conditions}
    kept = len(variables)
    if kept > 1:
        traces = [torch.stack(traces[slot * kept:(slot + 1) * kept], dim=1) for slot in range(len(traces) // kept)]
    observed = []
    for number, (recording, trace) in enumerate(zip(design.recordings, traces), start=1):
        given = set_inference.GivenRecording(f"reference recording {number}", recording.condition,
                                             design.frame_interval)
        frames = int(trace.shape[0])
        observed.append(set_inference.Observed(
            given=given, label=f"Recording {number}", trace=trace,
            condition=None if recording.condition is None else conditions[recording.condition], frames=frames,
            length=frames * design.frame_interval, file={}))
    batch, tags = set_inference.observed_batch(cfg, posterior, design, observed, variables=variables)
    representation, held = posterior.encoder(batch, tags.to(device))
    return representation, bool(held.reshape(-1)[0])


def _outside(cfg, posterior) -> torch.Tensor:
    """Each parameter in turn ``OUTSIDE`` of its width past its high end, the others at the box's middle, in the log on
    a log box: (parameters, parameters) float64, the box's non-dimensional parameters then its dimensional ones."""
    bounds = [b for _, b in cfg.params_dict.values()] + [b for _, b in cfg.rescale_params.values()]
    names = list(cfg.params_dict) + list(cfg.rescale_params)
    logs = set(posterior.manifest.body["transform"]["log_params"])
    middle, past = [], []
    for name, (lo, hi) in zip(names, bounds):
        lo, hi = float(lo), float(hi)
        if name in logs and lo > 0:
            middle.append(math.sqrt(lo * hi))
            past.append(hi * (hi / lo) ** OUTSIDE)
        else:
            middle.append(0.5 * (lo + hi))
            past.append(hi + OUTSIDE * (hi - lo))
    rows = torch.tensor([middle] * len(names), dtype=torch.float64)
    rows[range(len(names)), range(len(names))] = torch.tensor(past, dtype=torch.float64)
    return rows


@torch.no_grad()
def _references(cfg, posterior, prior, design, designs, simulated, judging: _Judging, *, seed: int, card, device,
                variables) -> dict:
    """The three references at the design (the module's account), each recording keeping the variables ``variables``
    names, each judged as an observation is: their counts, the flagged and their share."""
    generator = set_calibration.check_generator(REFERENCES, seed)
    slots = len(design.recordings)
    frames = [int(value) for value in designs.frames[0].tolist()]
    interval = float(design.frame_interval)
    kept = len(variables)
    mean, deviation = _levels(simulated, slots)
    chosen = torch.nonzero(simulated.readable).flatten().tolist()[:REFERENCE_OBSERVATIONS]
    frequency = _first_tone(designs)
    frequency = reference_tone(interval) if frequency is None else frequency
    made = {"white_noise": [], "pure_tone": []}
    for row in chosen:
        noise, tone = [], []
        for slot, count in enumerate(frames):
            for unit in range(slot * kept, (slot + 1) * kept):
                level, spread = float(mean[row, unit]), float(deviation[row, unit])
                noise.append(level + spread * torch.randn(count, generator=generator, dtype=torch.float64))
                phase = 2 * math.pi * float(torch.rand((), generator=generator, dtype=torch.float64))
                t = torch.arange(count, dtype=torch.float64) * interval
                tone.append(level + math.sqrt(2.0) * spread * torch.sin(2 * math.pi * frequency * t + phase))
        made["white_noise"].append(noise)
        made["pure_tone"].append(tone)
    results = {}
    for name, observations in made.items():
        entries, read = [], 0
        for number, traces in enumerate(observations, start=1):
            representation, held = _made(cfg, posterior, design, traces, device, variables)
            if not held:
                continue
            read += 1
            observed = [{kind: values[0] for kind, values in readable(trace[None].to(device), interval).items()}
                        for trace in traces]
            entry, _drawn = judging.judged(number, observed, representation,
                                           label=f"the reference {name.replace('_', ' ')}'s observation")
            entries.append(entry)
        hit = sum(entry["flagged"] for entry in entries)
        results[name] = {"observations": len(observations), "read": read, "flagged": hit,
                         "unreachable": sum(_unreachable(entry) for entry in entries),
                         "share": hit / read if read else None}
    results["pure_tone"]["frequency"] = frequency
    # the parameters outside the box, simulated at the design
    physical = _outside(cfg, posterior)
    draws = judging.drawer.rows
    nd, rescale = set_training.to_typed(physical, draws.names, draws.model_names)
    longest = torch.full((int(physical.shape[0]),), max(frames), dtype=torch.int64)
    inside = ~draws.past_the_guard(rescale[:, draws.t_column], longest)
    count = int(inside.sum())
    hit = read = unreachable = 0
    if count:
        held = torch.zeros((1, 0))
        rows = replace(Rows.joined([Rows(theta=held, nd=held, rescale=held, designs=designs)] * count),
                       theta=torch.zeros((count, 0)), nd=nd[inside], rescale=rescale[inside])
        key, noise_key = training_rows.pass_keys(generator)
        starts = np.random.RandomState(int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64)))
        simulator = SetSimulator(registry.get(cfg.model), posterior.experiment, rescale_idx=cfg.rescale_idx,
                                 tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], chosen=posterior.sets,
                                 device=card)
        try:
            torch.cuda.empty_cache()
            batch = simulator.simulate(rows.nd, rows.rescale, rows.designs, key=key, noise_key=noise_key, rng=starts)
        finally:
            simulator.statistics.drop()
        outside = set_calibration.Simulated(rows=rows, physical=physical[inside].to(torch.float32), batch=batch,
                                            tags=design_draws.tag_features(rows.designs, posterior.family),
                                            readable=set_calibration.readable_rows(batch), redrawn=0)
        training = posterior.manifest.body["training"]
        representation, _readings = set_calibration.read_observations(posterior, outside,
                                                                      batch_frames=int(training["batch_frames"]))
        statistics = batch_readable(batch, interval, slots=slots, device=device)
        del batch
        for row in torch.nonzero(outside.readable).flatten().tolist():
            read += 1
            observed = [{kind: one[kind][row] for kind in STATISTICS} for one in statistics]
            entry, _drawn = judging.judged(row + 1, observed, representation[row:row + 1],
                                           label="the reference outside the box's observation")
            hit += int(entry["flagged"])
            unreachable += int(_unreachable(entry))
    results["outside_the_box"] = {"observations": int(physical.shape[0]), "past_the_guard": int(physical.shape[0])
                                  - count, "read": read, "flagged": hit, "unreachable": unreachable,
                                  "share": hit / read if read else None}
    return results


# ── the figures ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _abscissa(kind: str, frames: int, frame_interval: float) -> tuple[np.ndarray, str]:
    if kind == "spectrum":
        runs = widths(frames)["spectrum"]
        centre = 1 + SPECTRUM_RUN * np.arange(runs) + (SPECTRUM_RUN - 1) / 2
        return centre / (frames * frame_interval), "frequency (Hz)"
    if kind == "amplitude":
        step = 2 * SPAN / AMPLITUDE_BINS
        return -SPAN + step * (np.arange(AMPLITUDE_BINS) + 0.5), "frame less the mean, in deviations"
    return np.arange(len(LAGS) * INCREMENT_BINS), "increment's bin, at lags of " + ", ".join(map(str, LAGS)) + " frames"


def _figure(title: str, kind: str, shown: dict, frames: list, frame_interval: float, labels: list):
    from matplotlib import pyplot as plt
    slots = len(frames)
    columns = min(4, slots)
    lines = math.ceil(slots / columns)
    fig, axes = plt.subplots(lines, columns, figsize=(3.4 * columns, 2.5 * lines), squeeze=False)
    for slot in range(lines * columns):
        ax = axes[slot // columns][slot % columns]
        if slot >= slots:
            ax.axis("off")
            continue
        x, label = _abscissa(kind, frames[slot], frame_interval)
        lo, middle, hi = (values.numpy() for values in shown["band"][slot][kind])
        ax.fill_between(x, lo, hi, color="tab:blue", alpha=0.3, linewidth=0, label="draws, 5 to 95 %")
        ax.plot(x, middle, color="tab:blue", linewidth=1, label="draws' median")
        ax.plot(x, shown["observed"][slot][kind].numpy(), color="black", linewidth=1, label="observed")
        if kind == "spectrum":
            ax.set_xscale("log")
        ax.set_title(labels[slot], fontsize=8)
        ax.set_xlabel(label, fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0][0].legend(fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


# ── the check ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _columns(trace: torch.Tensor, kept: int) -> list:
    """A recorded recording's trace, (frames,) for one variable or (frames, variables), as each of its ``kept``
    variables' own, in their order."""
    if kept == 1 and trace.dim() == 1:
        return [trace]
    held = trace.reshape(int(trace.shape[0]), kept)
    return [held[:, j] for j in range(kept)]


@public_entry
def predictive_check_sets(cfg, posterior, *, design=None, observation=None, variables=None,
                          observations: int = OBSERVATIONS, draws: "int | None" = None, references: bool = True,
                          seed: "int | None" = None, device="cuda", name: str = "", note: str = "", store=None,
                          if_name_taken: str = "refuse", accept=None):
    """The readable predictive check of the set posterior ``posterior`` (a ``LoadedSetPosterior``), at the design the
    experiment ``design`` gives or on the recorded ``observation`` (a ``set_inference.LoadedSetObservation``), one of
    the two (the module's account): at a design, ``observations`` observations simulated on the card ``device``, each
    recording keeping the variables ``variables`` names (for None every variable the posterior was trained on, or a
    narrowed posterior's round's), with the ``references`` judged beside them; at a recorded observation, the variables
    it records; ``draws`` draws of each observation (``DRAWS_A_TEST`` times its tests when None), from the seed ``seed``
    (one drawn and recorded when None). The record is written to ``store`` (the process's store when None) under
    ``name``, with ``note`` (``if_name_taken`` says what is done with a name another calibration takes meanwhile), and
    read back.

    Refused before anything is simulated: neither a design nor an observation, under the design, or both, under the
    observation; variables named beside a recorded observation, whose variables are its own, under the variables; a
    number of observations below 1, under the observations; a device that is not a card, under the
    device; a seed out of its range; a name that is taken; a design the posterior cannot be checked at, or that cannot
    be written as its file, under the design; the variables as an inference refuses them, under the variables and the
    variables drawn; a recorded observation the posterior cannot read, under the observation,
    and for a narrowed posterior one of another design or of other variables than its round's, under the observation, or
    of another digest
    than its region's without the consent to read another observation ``accept`` gives, under that consent;
    a model that is not one of one's own, under the model; fewer draws than a hundred a test, under the draws; a prior
    the posterior was trained from that cannot be read, under the posterior; and no card available, under the device.
    A recorded recording that reduces to numbers that are not all finite is refused under the observation once
    reduced, before anything is drawn."""
    store = resolve_store(store)
    if design is None and observation is None:
        raise Refusal("A predictive check of a set posterior reads a design, the recordings an experiment gives, or "
                      "one recorded observation; neither was given.", field="design")
    if design is not None and observation is not None:
        raise Refusal("A predictive check of a set posterior reads a design or one recorded observation, not both; "
                      "both were given.", field="observation")
    if observation is not None and variables is not None:
        named = ", ".join(map(str, variables)) if isinstance(variables, (list, tuple)) else repr(variables)
        raise Refusal(f"A predictive check at a recorded observation reads the variables the observation records, its "
                      f"own; got the variables {named} named beside it.", field="variables")
    at_design = design is not None
    count = _observations(observations) if at_design else 1
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"A predictive check of a set posterior simulates its draws on the card alone; got the device "
                      f"{device!r}.", field="device")
    drawn_seed = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn_seed else seed)
    store.assert_name_free("calibration", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    if at_design:
        variables = set_inference.variables_asked(posterior, variables)
        designs = set_calibration.design_of(cfg, posterior, design, variables=variables)
        subset = experiments.subset_of(design, variables)
        channels = len(design.channels)
        held_design = set_calibration.design_record(design)
        recordings = len(design.recordings)
        accepted = (None if set_inference.narrowed_region(posterior) is None
                    else set_inference.accepted_of(posterior))
    else:
        experiment, observed = set_inference.recorded(cfg, posterior, observation)
        subset = experiments.subset_of(experiment, list(observation.variables) or None)
        accepted = set_inference.narrowed_reading(posterior, set_inference.slots_of(observed),
                                                  [one.label for one in observed], observation.digest, accept,
                                                  design_field="observation", variables=subset)
        channels = len(experiment.channels)
        recordings = len(observed)
    kept = len(subset)
    tests = count_tests(recordings, kept)
    n = _draws(draws, tests, recordings, kept)
    units = [f"recording {slot}" + (f", {variable}" if channels > 1 else "") for slot in range(1, recordings + 1)
             for variable in subset]
    prior = _prior(store, cfg, posterior)
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and a predictive check of a set posterior simulates its "
                      "draws on the card.", field="device")
    label = posterior.name or posterior.id
    device_read = hybrid.device_of(posterior.encoder)
    where = f"the design '{design.name}'" if at_design else f"the observation '{observation.name or observation.id}'"
    log.info(f"[sets] the predictive check of the posterior '{label}' at {where}"
             + (f", reading {', '.join(subset)}" if channels > 1 else "") + ": "
             + (f"{count:,} observations simulated, " if at_design else "")
             + f"{n:,} draws each, {tests} tests an observation, seed {seed}" + (" (drawn)." if drawn_seed else "."))
    training = posterior.manifest.body["training"]
    if at_design:
        simulated = set_calibration.simulated_observations(cfg, posterior, prior, designs, count=count, name=CHECK,
                                                           seed=seed, device=card)
        representation, _readings = set_calibration.read_observations(posterior, simulated,
                                                                      batch_frames=int(training["batch_frames"]))
        statistics = batch_readable(simulated.batch, design.frame_interval, slots=recordings, device=device_read)
        numbers = [row + 1 for row in torch.nonzero(simulated.readable).flatten().tolist()]
        left_out = count - len(numbers)
        log.info(f"[sets] {len(numbers):,} of the {count:,} observations read"
                 + (f"; {left_out:,} left out, none of their recordings finite." if left_out else "."))
        frame_interval = float(design.frame_interval)
    else:
        batch, tags = set_inference.observed_batch(cfg, posterior, experiment, observed, variables=subset)
        try:
            representation, _readings = set_inference.read(posterior, batch, tags, observed)
        except Refusal as error:
            raise Refusal(str(error), field="observation") from None
        designs = batch.designs
        numbers = [1]
        frame_interval = float(observation.frame_interval)
    drawer = Draws(cfg, posterior, prior, designs, count=n, seed=seed, device=card)
    judging = _Judging(drawer, tests, units)
    try:
        with rng.seeded(set_calibration.check_seed(DRAWS, seed), representation.device):
            for number in numbers:
                if at_design:
                    mine = [{kind: one[kind][number - 1] for kind in STATISTICS} for one in statistics]
                else:
                    mine = [{kind: values[0] for kind, values in
                             readable(trace[None].to(device_read), float(one.given.frame_interval)).items()}
                            for one in observed for trace in _columns(one.trace, kept)]
                entry = judging.one(number, mine, representation[number - 1:number])
                log.info(_said(entry, count))
            reference = (_references(cfg, posterior, prior, design, designs, simulated, judging, seed=seed, card=card,
                                     device=device_read, variables=subset) if at_design and references else None)
    finally:
        drawer.close()
    spent = drawer.spent
    log.info(f"[sets] the draws took {spent['flow']:.1f} s drawing from the flow, {spent['simulation']:.1f} s "
             f"simulating and {spent['statistics']:.1f} s reading their statistics.")
    entries = judging.entries
    hit = sum(int(entry["flagged"]) for entry in entries)
    unreachable = sum(int(_unreachable(entry)) for entry in entries)
    read = len(entries)
    if unreachable:
        log.warning(f"[sets] {unreachable:,} of the {read:,} observations read hold a test that cannot flag them, its "
                    f"draws short after {TOP_UP_ROUNDS} rounds of drawing again.")
    passes = (bool(read) and hit <= PASS_SHARE * read) if at_design else None
    first = entries[0]["observation"] if entries else None
    most = judging.most["observation"] if judging.most is not None else None
    results = {"mode": "sets", "check": CHECK,
               "design": held_design if at_design else None,
               "observation": None if at_design else observation.id, "seed": seed, "draws": n, "tests": tests,
               **({"variables": list(subset)} if channels > 1 else {}), "level": LEVEL,
               "statistics": {"names": list(STATISTICS), "spectrum_run": SPECTRUM_RUN, "amplitude_bins": AMPLITUDE_BINS,
                              "increment_bins": INCREMENT_BINS, "span": SPAN, "lags": list(LAGS)},
               "observations": ({"simulated": count, "read": read, "left_out": count - read,
                                 set_calibration.redrawn_key(posterior): int(simulated.redrawn)} if at_design
                                else {"recorded": 1, "read": read, "left_out": 1 - read}),
               "per_observation": entries, "flagged": hit, "unreachable": unreachable, "passes": passes,
               "references": reference,
               "figures": {"first": first, "most_flagged": most}}
    if accepted is not None:
        results["accepted"] = accepted
    if at_design:
        log.info(f"[sets] {hit:,} of the {read:,} observations read flagged; the design '{design.name}' "
                 + ("passes." if passes else f"does not pass: it passes with at most {PASS_SHARE:.0%} flagged."))
        for which, held in (reference or {}).items():
            share = "-" if held["share"] is None else f"{held['share']:.0%}"
            log.info(f"[sets] the reference {which.replace('_', ' ')}: {held['flagged']} of {held['read']} read "
                     f"flagged ({share}).")
    frames = [int(value) for value in designs.frames[0].tolist() for _variable in subset]
    labels = [unit[0].upper() + unit[1:] for unit in units]
    each = "each recording" + (" and variable" if channels > 1 else "")
    with store.create("calibration", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        sink = w.fig_sink()
        for number in dict.fromkeys(x for x in (first, most) if x is not None):
            for kind in STATISTICS:
                sink(f"Observation {number}, {kind}",
                     _figure(f"Observation {number}: the {kind} of {each}, the draws against the observed",
                             kind, judging.shown[number], frames, frame_interval, labels))
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = {"posterior": posterior.id, "prior": prior.id,
                     **({} if at_design else {"observation": observation.id})}
        w.config.update({"observations": count, "draws": n, "seed": seed, "references": bool(references and at_design),
                         "variables": list(subset)})
        w.body = {"results": results}
    return store.load_calibration(w.id)
