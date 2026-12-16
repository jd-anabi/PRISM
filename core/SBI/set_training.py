"""The set trainer: a posterior trained on rows each a set of recordings, drawn fresh every batch from an experiment's
family (core/experiments.py), simulated and reduced on the card by the set simulation call (core/SBI/set_simulation.py),
read by the set encoder (core/SBI/set_encoder.py) and learnt by a flow conditioned on the encoder's representation; its
fit kept after every pass (core/SBI/set_fit_state.py) and its posterior written as a record of its own
(core/SBI/set_records.py).

A ROW. Its parameters are drawn from the prior's latent product, the coordinates its mixture lives in for the
non-dimensional parameters and the latent box coordinates of the dimensional ones (``latent_prior_and_transform``), and
put through the box's bijection into the simulator's parameters (``to_typed``): the model's own in its order, and the
dimensional ones at their columns. The coordinates the flow learns are the latent ones z-scored by the mean and the
standard deviation of 65,536 draws made from the seed when the training begins (``RowDraws.z_score``). Its design is
drawn from the family (``design_draws.draw_designs``), each recording at a length of the family's grid; a check of a
posterior at a fixed design gives its rows that design instead, and none is drawn (core/SBI/set_calibration.py). A time
scale at which the row's longest recording would pass the kernel's fine-step guard (or whose frame would hold 2^63
certified steps or more) is drawn again from its own marginal until none does, the rest of the row kept, and the count
of time scales drawn again recorded. A family is refused before anything is spent when, at the share of the box's time
scales that let its longest recording run inside the guard (``RowDraws.inside_share``), some row of a pass or of the
validation would run through ``REDRAW_ROUNDS`` rounds with none inside with a chance above ``GUARD_SHARE_RISK``;
otherwise the share outside, by which the drawing again cuts the prior a row of that longest recording is drawn from, is
said once, as the training is prepared. The drives are scaled at each entry point by the box's own dimensional
parameters (``recordings.entry_scales``); the prior record's forcing part is never read.

A NARROWING ROUND'S ROWS (core/SBI/set_rounds.py hands the trainer a ``Narrowing``). The parameters are drawn from the
prior restricted to the round's region (``RegionPrior``): the prior's log density inside, minus infinity outside,
nothing reweighted, drawn by rejection in rounds sized by the share of the prior the region keeps, measured once from a
fixed seed, so that a draw depends on torch's generators alone and a resumed round draws what the one that never
stopped drew. Every row is at the design of the observation the region was drawn around, and none is drawn. A row
whose time scale would take the design's longest recording past the guard is drawn again whole from the restricted
prior, never its time scale alone, which would carry it out of the region along any direction the time scale loads on;
the rows drawn again are counted in its place. The z-scoring is over the restricted prior's draws. The family's check
of the guard is replaced by the round's (``RowDraws.region_shares``): a region that keeps none of the prior, or whose
draws so seldom let the design's longest recording run inside the guard that a row would be drawn ``REDRAW_ROUNDS``
times over with a chance above ``GUARD_SHARE_RISK``, is refused under the level before anything is spent. The round's
region is held in its kept training's identity by its digest and whole in the kept record, and its posterior is
written narrowed (core/SBI/set_records.py).

THE CALLS AND THE BATCHES. A pass's rows are drawn in chunks of ``CHUNK_ROWS`` (each chunk's parameters, then its
designs, then any time scale drawn again) into a queue. A simulation call takes rows from the queue's front while their
frames stay within ``call_frames``, the rows of a training batch at least (``call_length``), and is simulated once,
under one pair of keys (``training_rows.pass_keys``); its rows are then trained on in their order, in training batches
of rows whose frames stay within ``batch_frames``, a row at least (``split_batches``), each batch its own rows'
recordings of the call (``cut_call``) and one step of the optimiser. A pass ends at its rows, the queue's rest dropped
(``pass_calls``). The designs and the keys come from the training's own generator,
``torch.Generator().manual_seed(seed)``, the recordings' starts from a ``numpy`` generator seeded alike, and the
parameters from torch's generators, seeded from the seed for the call (``core.rng.seeded``). A call costs its launches
once for all its batches, so a call of many batches spends far less a row than a call of one. Before each call is
simulated, every call before it is let go, its batches with it, and then the card's cached memory
(``_Training.simulated``).

THE FRAMES. ``batch_frames`` and ``call_frames``, when not given, are measured once (``measured_frames``), in the room
the memory limit (``memory.sim_memory_budget_elements``) leaves beside what the set call holds beside its parts, the
statistics' graphs and a sub-batch's reduction (``set_simulation.beside_bytes``). A training batch's step is the
encoder's and the flow's forward and backward, measured on synthetic recordings of the family's shortest length, where a
recording's own part weighs most on each frame, read beside one padded as far as the encoder pads any recording of the
family's lengths, in whole frames (``set_encoder.most_padded``), so that the padding of a run of lengths read in one
launch is counted at its most, at two sizes after a first call, which give a fixed part and a share a frame, as the
reduction's working memory is measured, times 1.25; and the batch's copy of its recordings out of its call. A call's
results are each frame's trace and drive and each recording's numbers and place, counted at the same length. The batch
is the largest power of two of frames whose step fits ``BATCH_SHARE`` of the room (the share at which a row costs
least, measured), and the call as many whole batches as the rest of the room holds of a call's results, one at least: a
call's results are held beside each step of its batches, while its launches, which the set call cuts into parts against
the memory limit less the results it holds, run with no step held. A row longer than a batch is a batch of its own, so
the rest is counted beside a batch of the family's longest row (``longest_row``) when that is the longer; and a room
that cannot hold a batch of that row, its step, its copy and its call's results, is refused under the device. Both are
recorded in the fit's settings and the posterior, and a resume reuses them, whatever the card's memory reads then.

THE VALIDATION. ``validation_rows`` rows drawn once, their designs, keys and the seed of their starts from a generator
of their own (``training_rows.fixed_generator``), cut into calls, and each call into batches, as a pass's are, and
simulated again every pass from the same keys and starts: the same rows in the same calls, read in the same batches, so
the same bits every pass, whatever set is read.

THE SCALING. Fitted on the first pass's finite recordings (``set_encoder.fit_set_scaling``): the first pass's calls are
simulated once for their numbers, every generator put back as it was, and then again to train on, the same rows in the
same calls, so the same bits.

THE VARIABLES. An experiment records one variable or several, its channels, each recording of a row keeping those its
design keeps (``Designs.kept``). The statistic sets read are those chosen, laid out in the columns of the experiment's
variables (``columns_read``); none chosen reads the generic set whole, and for several variables the between set whole
beside it, on each pair; a set of pairs chosen for one variable is refused, under the sets. The networks are built for
the experiment's variables (core/SBI/set_encoder.py), a training of one variable as it always was.

THE TRAINING. The flow (``hybrid_training.FLOW``) is built on the representation with no standardisation of it
(``set_records.build_networks``); the encoder is applied outside the flow, and both are trained through the flow's loss,
by Adam over every parameter of both (the scaling is no parameter). A recording that is not finite is out of its row's
pool and counted; a row with no finite recording is left out of the loss and counted, every pass's and the
validation's. The recipe is the hybrid representation's (``SetRecipe``): a learning rate of 1e-3, gradients clipped to a
norm of 5, the rate halved after 5 passes without an improvement of more than 1e-4 in the validation loss since the last
improvement or halving (a halving counted once a pass has run at it), a stop after 20 passes without one, after
``max_passes`` passes, or at the wall-clock cap, counted over every process that trained the fit from each one's start,
its preparation included, and read after each pass. Each training batch widens the encoder's range of what the training
read (``SetEncoder.widen``) before its step, the scaling's pass, the validation and the element spread's reading
leaving it as it is. The best state is put back at the end, with the range of every pass, not the best pass's alone:
every recording the training read is one the posterior was trained on. The training runs with cuDNN's deterministic
algorithms, so that a training resumed from a pass repeats the one that never stopped, bit for bit, its range with it;
the settings are put back after it.

THE KEPT FIT. After every pass the fit is saved (``set_fit_state.SetFitSession``): the encoder, the flow, the optimiser,
the best state, the histories and the counters, and the state of every generator the next pass draws from: the training
generator, the starts' generator, and torch's processor and card generators the prior samples with. A resume is refused
before anything is built when its prior, family, sets, simulator, clock or settings differ from the kept ones, or when
the code or the libraries have changed; once the networks are built, a network of another shape marks the kept
training as one that cannot be resumed, and once the simulation call is built, so does a kernel of another source or one
compiled by another NVRTC (``kernel_identity``, which a new training records); a card's driver other than the one it
was kept under is warned about. A training of an average of several trainings run in turn (core/SBI/set_average.py) is
handed its place there (``Averaging``): the average's name, how many are averaged, its number among them, every one's
seed, the ids of those finished before it, every training's name and the name the average was asked for, which its
kept fit's record and its posterior's hold under ``averaging``, so that a stop between two trainings, or a resume, can
go on to the average; a kept training is resumed only in the place it was kept in, and one kept in none only as a
training of its own. A narrowing round of an average (core/SBI/set_rounds.py) trains each of its trainings so, each
handed the round's one region.

THE END. The element spread is fitted on the validation set's element vectors (``set_records.fit_element_spread``),
the posterior's record written, and the kept fit removed.

THE TIMING OF A SHORT FIT (``time_sets``). The training a set of arguments describes is prepared as it would be, and
one pass and its validation are run, each part timed once the card has finished what it was given: the preparation, the
scaling's simulation within it, the pass and the validation. Nothing is kept and no posterior is written. The
training's length is estimated as the training reads its cap (``timing_estimate``): the passes it would run are the
fewest whose time, the preparation's and the scaling's and then each pass's with its validation, is past the
wall-clock cap, one at least, and no more than the most passes; the save after each pass, the validation set simulated
once more at the end for the element spread and the posterior's write are left out, and a training whose patience
runs out stops sooner. The pass timed is a first pass, which pays once what later passes do not, so the estimate runs
long by that much. The record is a diagnostic of the variant ``timing``: what each part took, the frames a batch and a call held,
what the pass and the validation read, left out and drew again, their losses (a loss that is not finite recorded as
none, and said), and the estimate, with the rows an hour a pass with its validation trains on.

Every knob is an argument; the store's records are the only files written. The command line's ``sets timing``
(core/tool/sets.py) reaches this module, ``sets train`` through the averaged training (core/SBI/set_average.py) and
``sets round`` through the narrowing round, and the window does too: its Checks step times a short fit, and its
Training and Narrowing round steps train through the averaged training and the round.
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import logging
import math
import numbers
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from core import experiments, registry, rng
from core.artifacts import manifest as mf
from core.artifacts import provenance
from core.artifacts.store import check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager, units
from core.refusals import Refusal
from core.runs import public_entry
from core.SBI import (clock, design_draws, fit_state, hybrid_training, memory, recordings, reparam, set_fit_state,
                      set_records, statistic_sets, training_rows)
from core.SBI.design_draws import Designs
from core.SBI.set_encoder import FEWEST_LEARNED_FRAMES, fit_set_scaling, most_padded
from core.SBI.set_simulation import GROUP_FIELDS, SetBatch, SetGroup, SetSimulator, beside_bytes
from core.Solvers import fused, nvrtc

log = logging.getLogger(__name__)

_PRODUCT_PRIOR = importlib.import_module("core.SBI.Priors.Product Prior.product_prior").ProductPrior

#: The rows of a pass, of the validation, and the most passes, when not given: the development training passed its
#: bar at a pass of 32,768 rows and a validation of 4,096, under a cap of six hours (``SetRecipe.wall_s``).
PASS_ROWS = 32_768
VALIDATION_ROWS = 4_096
MAX_PASSES = 1000
#: The rows drawn at a time into a pass's queue.
CHUNK_ROWS = 64
#: The draws the parameters' coordinates are z-scored over.
Z_SCORING_DRAWS = 65_536
#: The fewest frames a recording holds that the generic set reads.
FEWEST_READ_FRAMES = 4
#: The element vector's width.
ELEMENT_WIDTH = 64
#: What the measured working memory is multiplied by: the order in which torch lets temporaries go is not counted.
MARGIN = 1.25
#: The share of the room the memory limit leaves that a training batch's step may take, the rest the call's results.
#: A step costs about the same whatever its size (0.16 to 0.21 s from 60 to 240 rows of the development family), and a
#: call's launches about the same whatever its rows (0.5 to 1 s), so a row costs least where the two, each paid once
#: for the rows it serves, are paid least often together in the room they share: at a step of about seven tenths of it.
#: Measured under a limit of 6 GiB on the development family, the encoder reading several lengths a launch
#: (``set_encoder.READ_WASTE``): the batch of 2^23 frames this gives, 21 to a call, trains on about 1.73 million rows an
#: hour, 1.59 million with the validation. The other batches were measured when the encoder read one length a launch,
#: with the validation: 0.94 million rows an hour at 2^22 (82 to a call) and 0.56 million at 2^24 (one to a call),
#: against 1.38 million at 2^23 (28 to a call).
BATCH_SHARE = 0.7
#: The most rounds a chunk's time scales are drawn again before the family is refused.
REDRAW_ROUNDS = 1000
#: The time scales drawn to count the share of the box's that let the family's longest recording run inside the
#: fine-step guard (``RowDraws.inside_share``); and the most chance, at that share, that some row of a pass or of the
#: validation runs through ``REDRAW_ROUNDS`` rounds with none inside, past which the family is refused.
GUARD_SHARE_DRAWS = 65_536
GUARD_SHARE_RISK = 1e-6
#: The measurement's sizes, in recordings of the family's shortest length: as many as hold about ``_PROBE_FRAMES``
#: frames, at most ``_PROBE_MOST`` and one at least, and ``_PROBE_TIMES`` times as many.
_PROBE_FRAMES, _PROBE_MOST, _PROBE_TIMES = 2 ** 19, 256, 4
#: A narrowing round's draws from the prior restricted to its region (``RegionPrior``): each round of the rejection
#: draws the rows still wanted over the share of the prior the region keeps, times ``REGION_OVERDRAW``, and at most
#: ``REGION_MOST_DRAWN`` at a time.
REGION_OVERDRAW = 1.25
REGION_MOST_DRAWN = 2 ** 20
#: What a refusal of a narrowing round's region advises the round (``RegionRefusal``), read when it is made; a check of
#: a narrowed posterior, which draws no region of its own, leaves it out.
REGION_ADVICE = "Raise the level, or narrow fewer directions."


@dataclass(frozen=True)
class SetRecipe:
    """The training's recipe (the module's account): the learning rate, the norm gradients are clipped to, the passes
    without an improvement after which the rate is halved and after which the training stops, the least improvement,
    and the wall-clock cap in seconds."""
    lr: float = 1e-3
    clip: float = 5.0
    halve_after: int = 5
    stop_after: int = 20
    min_delta: float = 1e-4
    wall_s: float = 21_600.0


# ── a row ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def log_params_of(cfg) -> list[str]:
    """The inferred parameters the configuration's box places in a log box: those its model of one's own asks for
    (``registry.ModelSpec.log_params``) whose low end is above 0."""
    spec = registry.get(cfg.model)
    return list(reparam.resolved_log_params(cfg, log_params=list(spec.log_params) if spec is not None else None))


def latent_prior_and_transform(cfg, prior, log_params) -> tuple:
    """The prior ``prior`` (a ``LoadedPrior``) in the coordinates the training draws in, and the box's bijection from
    them to the physical parameters: the product of the prior's mixture, in the coordinates it was fitted in, and the
    dimensional parameters' prior pulled back through their part of the box (``log_params`` in a log box); and
    ``reparam.build_inferred_bijection`` of the same box."""
    inferred = prior.prior
    rescale = reparam.build_rescale_bijection(cfg, log_params=log_params)
    latent = _PRODUCT_PRIOR(distributions=[inferred.distributions[0].base_dist,
                                           torch.distributions.TransformedDistribution(
                                               inferred.distributions[1], reparam.kept_inverse(rescale))],
                            dims=[len(cfg.params_dict), len(cfg.rescale_params)])
    return latent, reparam.build_inferred_bijection(cfg, log_params=log_params)


def to_typed(physical: torch.Tensor, names, model_names) -> tuple[torch.Tensor, torch.Tensor]:
    """The simulator's parameters of each row of ``physical`` (rows, the box's non-dimensional parameters ``names`` then
    its dimensional ones, in the box's order): the model's own, ``model_names``, in its order, and the dimensional ones
    at their columns, each float32 on the processor."""
    physical = physical.detach().to("cpu", torch.float32)
    names = list(names)
    nd = physical[:, [names.index(name) for name in model_names]].contiguous()
    return nd, physical[:, len(names):].contiguous()


@dataclass(frozen=True, eq=False)
class Rows:
    """Rows of a training, on the processor, a row a design: ``theta`` (rows, inferred parameters) float32, the latent
    coordinates z-scored; ``nd`` and ``rescale``, the simulator's parameters (``to_typed``); and ``designs``."""
    theta: torch.Tensor
    nd: torch.Tensor
    rescale: torch.Tensor
    designs: Designs

    @property
    def count(self) -> int:
        return int(self.theta.shape[0])

    def frames(self) -> torch.Tensor:
        """Each row's frames, its recordings' summed, int64."""
        return self.designs.frames.sum(dim=1)

    def taken(self, start: int, stop: int) -> "Rows":
        """The rows from ``start`` to ``stop``, every field of their designs with them."""
        d = self.designs
        designs = replace(d, **{name: getattr(d, name)[start:stop] for name in design_draws.DESIGN_FIELDS})
        return Rows(theta=self.theta[start:stop], nd=self.nd[start:stop], rescale=self.rescale[start:stop],
                    designs=designs)

    @staticmethod
    def joined(parts) -> "Rows":
        """Rows joined in their order, their designs drawn from one family, every field of the designs joined."""
        first = parts[0].designs
        designs = replace(first, **{name: torch.cat([getattr(part.designs, name) for part in parts])
                                    for name in design_draws.DESIGN_FIELDS})
        return Rows(theta=torch.cat([part.theta for part in parts]), nd=torch.cat([part.nd for part in parts]),
                    rescale=torch.cat([part.rescale for part in parts]), designs=designs)


def inside_region(region, latent: torch.Tensor) -> torch.Tensor:
    """Whether each row of ``latent`` (rows, the latent coordinates) lies inside a narrowing round's ``region``
    (``set_rounds.SetRegion``): put in the coordinates the region was measured in, the parent's z-scoring
    (``region.theta_mean``, ``region.theta_std``) and then its principal axes (``region.axes``' columns), its place along
    each of the first ``len(region.lo)`` axes within ``region.lo`` to ``region.hi``, both ends included, in double
    precision; along the rest the region is the whole line. A row that is not finite is never inside. (rows,) bool on
    the processor."""
    point = latent.detach().to("cpu", torch.float64).reshape(-1, int(region.axes.shape[0]))
    k = int(region.lo.shape[0])
    along = ((point - region.theta_mean) / region.theta_std) @ region.axes[:, :k]
    within = ((along >= region.lo) & (along <= region.hi)).all(dim=1)
    return torch.isfinite(point).all(dim=1) & within


class RegionRefusal(Refusal):
    """A refusal of a narrowing round's region, under ``field`` (the level unless said): its ``reason``, why the
    region's rows cannot be drawn, kept apart from its ``advice`` to the round, so that a check of a narrowed posterior,
    which draws no region and takes no advice to draw another, re-files the reason alone; its message is the reason
    and then the advice. A copy of it, or one unpickled, is built again from its reason and its advice, the rest of
    what it holds put back after."""

    def __init__(self, reason: str, advice: str, *, field: str = "hpd_level"):
        super().__init__(f"{reason} {advice}", field=field)
        self.reason, self.advice = reason, advice

    def __reduce__(self):
        return type(self), (self.reason, self.advice), self.__dict__


class RegionPrior:
    """The latent prior ``base`` restricted to a narrowing round's ``region``, nothing reweighted (the module's
    account): ``log_prob`` is the base's log density inside the region and minus infinity outside, off by the constant
    of the share the region keeps, which no training on it reads; ``sample`` draws by rejection, each round of draws
    sized by ``kept``, the share of the prior the region keeps, measured once from a fixed seed (``RowDraws``), so that
    what it draws depends on torch's generators alone and never on what it drew before: a training resumed from a pass
    draws what the one that never stopped drew. A refusal under the level when the region keeps none of the prior, or
    when ``REDRAW_ROUNDS`` rounds leave rows wanted."""

    def __init__(self, base, region, kept: float):
        self.base, self.region, self.kept = base, region, float(kept)

    def log_prob(self, latent: torch.Tensor) -> torch.Tensor:
        density = self.base.log_prob(latent)
        inside = inside_region(self.region, latent).reshape(density.shape).to(density.device)
        return torch.where(inside, density, torch.full_like(density, -math.inf))

    def sample(self, shape) -> torch.Tensor:
        (n,) = tuple(shape)
        if not self.kept > 0.0:
            raise RegionRefusal(f"None of {GUARD_SHARE_DRAWS:,} draws of the prior lies inside the narrowing round's "
                                f"region: its rows cannot be drawn.", REGION_ADVICE)
        parts, have, rounds = [], 0, 0
        while have < n:
            rounds += 1
            if rounds > REDRAW_ROUNDS:
                raise RegionRefusal(f"Draws of the prior made {REDRAW_ROUNDS:,} times over leave rows of the narrowing "
                                    f"round outside its region: the region keeps too little of the prior.",
                                    REGION_ADVICE)
            wanted = n - have
            drawn = self.base.sample((min(REGION_MOST_DRAWN,
                                          max(wanted, math.ceil(wanted / self.kept * REGION_OVERDRAW))),))
            kept = drawn[inside_region(self.region, drawn).to(drawn.device)][:wanted]
            parts.append(kept)
            have += int(kept.shape[0])
        return parts[0] if len(parts) == 1 else torch.cat(parts)


def _repeated(designs: Designs, rows: int) -> Designs:
    """``designs`` for ``rows`` rows: one design repeated for every row, or one a row as given. A ValueError for designs
    of another count of rows than one or ``rows``."""
    given = int(designs.frames.shape[0])
    if given not in (1, rows):
        raise ValueError(f"Designs of {given} rows were given for {rows} rows: one design repeated, or one a row.")
    if given == rows:
        return designs
    held = {name: getattr(designs, name) for name in design_draws.DESIGN_FIELDS}
    return replace(designs, **{name: value.expand(rows, *value.shape[1:]).clone() for name, value in held.items()})


class RowDraws:
    """The rows a training draws (the module's account), for the configuration ``cfg`` and the prior ``prior`` (a
    ``LoadedPrior``), their designs from ``family`` at the lengths ``grid``: the frame interval ``dt_exp`` and the fine
    step ``dt_nd_min``, in the cell's time unit, read the fine-step guard; ``log_params`` places the box; and
    ``model_names`` orders the simulator's non-dimensional parameters. ``latent`` is the prior the parameters are drawn
    from and ``T`` the box's bijection; ``theta_mean`` and ``theta_std``, float64, are set by ``z_score``; ``redrawn``
    counts the time scales drawn again, or a narrowing round's rows. Given a narrowing round's ``region``
    (``set_rounds.SetRegion``), the parameters are drawn from the prior restricted to it, ``inside`` (a
    ``RegionPrior``, the share of the prior it keeps measured from a fixed seed, as ``region_shares`` measures it), and
    a row past the guard is drawn again whole; given ``designs``, one design, every row is at it unless a chunk is
    given its own, and none is drawn."""

    def __init__(self, cfg, prior, family, grid, *, dt_exp: float, dt_nd_min: float, log_params, model_names,
                 region=None, designs: "Designs | None" = None):
        self.latent, self.T = latent_prior_and_transform(cfg, prior, log_params)
        self.family, self.grid = family, tuple(int(frames) for frames in grid)
        self.dt_exp, self.dt_nd_min = float(dt_exp), float(dt_nd_min)
        self.names, self.model_names = list(cfg.params_dict), list(model_names)
        self.t_column = int(cfg.rescale_idx["t_scale"])
        self.theta_mean = self.theta_std = None
        self.redrawn = 0
        self.region, self.designs = region, designs
        self.inside = None
        if region is not None:
            _latent, inside = self._seeded_inside(cfg.hw.device, GUARD_SHARE_DRAWS)
            self.inside = RegionPrior(self.latent, region, kept=float(inside.double().mean()))

    def _seeded_inside(self, device, draws: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``draws`` rows of the latent prior drawn from torch's generators seeded alike every time on the processor and
        on ``device`` (``core.rng.seeded``, which leaves them as they were), and whether each lies inside the region."""
        with rng.seeded(0, torch.device(device)):
            latent = self.latent.sample((int(draws),))
        return latent, inside_region(self.region, latent)

    def region_shares(self, device, draws: int = GUARD_SHARE_DRAWS) -> tuple[float, float]:
        """A narrowing round's two shares, measured on ``draws`` rows of the latent prior drawn from a fixed seed, as
        ``inside_share`` draws them: the share of the prior the region keeps, and the share of the rows inside it whose
        time scale lets the longest recording of the round's design (of the family, without one) run inside the
        fine-step guard; 0 for the second when the region keeps none."""
        latent, inside = self._seeded_inside(device, draws)
        kept = float(inside.double().mean())
        if not bool(inside.any()):
            return kept, 0.0
        held = latent[inside.to(latent.device)]
        _nd, rescale = to_typed(self.T(held), self.names, self.model_names)
        longest = self.grid[-1] if self.designs is None else int(self.designs.frames.max())
        frames = torch.full((int(held.shape[0]),), longest, dtype=torch.int64)
        return kept, float((~self.past_the_guard(rescale[:, self.t_column], frames)).double().mean())

    def z_score(self) -> None:
        """Draw ``Z_SCORING_DRAWS`` rows of the latent prior (restricted to a narrowing round's region, given one) from
        torch's generators and keep their mean and their standard deviation, in double precision, as what the
        coordinates are z-scored by."""
        source = self.latent if self.inside is None else self.inside
        drawn = source.sample((Z_SCORING_DRAWS,)).to("cpu", torch.float64)
        self.theta_mean, self.theta_std = drawn.mean(dim=0), drawn.std(dim=0)

    def past_the_guard(self, t_scales: torch.Tensor, longest: torch.Tensor) -> torch.Tensor:
        """Whether each row, at its time scale ``t_scales`` (in the cell's time unit, read in single precision as the
        simulator reads it), would take its longest recording, ``longest`` frames, past the fine-step guard, as the set
        simulation call refuses one: a time scale that is not a finite number above 0, a frame of 2^63 certified steps
        or more, or a stride that reaches the guard over the recording's frames less one."""
        t = t_scales.detach().to("cpu", torch.float32).double()
        ratios = (self.dt_exp / t) / self.dt_nd_min
        past = ~(torch.isfinite(t) & (t > 0) & torch.isfinite(ratios) & (ratios < clock.STRIDES_BELOW))
        strides = clock.strides_for(torch.where(past, torch.ones_like(ratios), ratios))
        gaps = longest.to("cpu", torch.int64) - 1
        reach = (fused.MAX_FINE_STEPS + gaps - 1) // gaps.clamp(min=1)
        return past | ((gaps > 0) & (strides >= reach))

    def inside_share(self, device, draws: int = GUARD_SHARE_DRAWS) -> float:
        """The share of ``draws`` rows' time scales, drawn from the latent prior as a chunk draws them, at which the
        family's longest recording runs inside the fine-step guard (``past_the_guard``): drawn from torch's generators
        on the processor and on ``device``, where the prior draws, seeded alike every time, so that the share is the
        box's and the family's alone, and left as they were (``core.rng.seeded``)."""
        with rng.seeded(0, torch.device(device)):
            latent = self.latent.sample((int(draws),))
        _nd, rescale = to_typed(self.T(latent), self.names, self.model_names)
        longest = torch.full((int(draws),), self.grid[-1], dtype=torch.int64)
        return float((~self.past_the_guard(rescale[:, self.t_column], longest)).double().mean())

    @classmethod
    def for_experiment(cls, cfg, prior, experiment, grid, *, log_params, model_names, region=None,
                       designs: "Designs | None" = None) -> "RowDraws":
        """The rows a training of ``experiment``'s family draws, the guard read at the clock the set simulation call
        reads for ``experiment`` on ``cfg``'s box (its frame interval in the cell's time unit and its fine step); a
        narrowing round's inside its ``region`` at its ``designs``."""
        dt_exp, dt_nd_min, _steady = _clock_of(cfg, experiment)
        return cls(cfg, prior, experiment.family, grid, dt_exp=dt_exp, dt_nd_min=dt_nd_min, log_params=log_params,
                   model_names=model_names, region=region, designs=designs)

    def chunk(self, generator: torch.Generator, rows: int = CHUNK_ROWS, designs: "Designs | None" = None) -> Rows:
        """``rows`` rows: their latent parameters drawn from torch's generators, their designs from ``generator``, then
        each time scale past the guard drawn again from its own marginal until none is, each counted. Given
        ``designs``, one design repeated for every row or one a row, the rows' designs are those and none is drawn,
        ``generator`` left as it was; nothing else changes. A refusal under the experiment when ``REDRAW_ROUNDS``
        rounds leave one past it; a ValueError for designs of another count of rows than one or ``rows``. A narrowing
        round's rows are drawn by ``_chunk_inside``."""
        if self.inside is not None:
            return self._chunk_inside(generator, rows, designs)
        latent = self.latent.sample((rows,))
        if designs is None:
            designs = design_draws.draw_designs(self.family, rows, generator, self.grid)
        else:
            designs = _repeated(designs, rows)
        longest = designs.frames.max(dim=1).values
        nd, rescale = to_typed(self.T(latent), self.names, self.model_names)
        past = self.past_the_guard(rescale[:, self.t_column], longest)
        rounds = 0
        while bool(past.any()):
            rounds += 1
            if rounds > REDRAW_ROUNDS:
                raise Refusal(f"Time scales drawn {REDRAW_ROUNDS:,} times over for rows of this family still take a "
                              f"recording past the simulator's fine-step guard: its recordings are too long for the "
                              f"box's time scales at this frame interval. Shorten the family's recordings, or narrow "
                              f"the box's time scales.", field="experiment")
            count = int(past.sum())
            drawn = self.latent.distributions[1].sample((count,))[:, self.t_column]
            latent = latent.clone()
            latent[past.to(latent.device), len(self.names) + self.t_column] = drawn.to(latent.dtype)
            self.redrawn += count
            nd, rescale = to_typed(self.T(latent), self.names, self.model_names)
            past = self.past_the_guard(rescale[:, self.t_column], longest)
        theta = ((latent.detach().to("cpu", torch.float64) - self.theta_mean) / self.theta_std).to(torch.float32)
        return Rows(theta=theta, nd=nd, rescale=rescale, designs=designs)

    def _chunk_inside(self, generator: torch.Generator, rows: int, designs: "Designs | None") -> Rows:
        """A narrowing round's ``rows`` rows: their latent parameters drawn from the prior restricted to the region
        (``inside``), at ``designs`` when given, else at the round's design, else drawn from ``generator``; then each
        row whose time scale would take its longest recording past the guard drawn again whole from the restricted
        prior until none is, each counted: a row whose time scale alone was drawn again would leave the region along
        any direction the time scale loads on. A refusal under the level when ``REDRAW_ROUNDS`` rounds leave one past
        it."""
        latent = self.inside.sample((rows,))
        if designs is None:
            designs = self.designs
        if designs is None:
            designs = design_draws.draw_designs(self.family, rows, generator, self.grid)
        else:
            designs = _repeated(designs, rows)
        longest = designs.frames.max(dim=1).values
        nd, rescale = to_typed(self.T(latent), self.names, self.model_names)
        past = self.past_the_guard(rescale[:, self.t_column], longest)
        rounds = 0
        while bool(past.any()):
            rounds += 1
            if rounds > REDRAW_ROUNDS:
                raise RegionRefusal(f"Rows of the narrowing round drawn {REDRAW_ROUNDS:,} times over still take a "
                                    f"recording past the simulator's fine-step guard: too few of the region's time "
                                    f"scales let its design's longest recording run inside it.", REGION_ADVICE)
            count = int(past.sum())
            latent = latent.clone()
            latent[past.to(latent.device)] = self.inside.sample((count,)).to(latent.dtype)
            self.redrawn += count
            nd, rescale = to_typed(self.T(latent), self.names, self.model_names)
            past = self.past_the_guard(rescale[:, self.t_column], longest)
        theta = ((latent.detach().to("cpu", torch.float64) - self.theta_mean) / self.theta_std).to(torch.float32)
        return Rows(theta=theta, nd=nd, rescale=rescale, designs=designs)


# ── the calls and the batches ────────────────────────────────────────────────────────────────────────────────────────
def batch_length(frames: torch.Tensor, budget: int, most: int) -> int:
    """How many of the rows whose frames are ``frames``, from the first, a batch takes: as many as stay within
    ``budget`` frames, a row at least, and no more than ``most``."""
    within = int((torch.cumsum(frames.to(torch.int64), 0) <= int(budget)).sum())
    return max(1, min(within, int(most)))


def call_length(frames: torch.Tensor, call_frames: int, batch_frames: int, most: int) -> int:
    """How many of the rows whose frames are ``frames``, from the first, a call takes: as many as stay within
    ``call_frames`` frames, the rows of a training batch at least (``batch_length``), and no more than ``most``."""
    return max(batch_length(frames, call_frames, most), batch_length(frames, batch_frames, most))


def pass_calls(draw: Callable[[], Rows], pass_rows: int, call_frames: int, batch_frames: int) -> Iterator[Rows]:
    """A pass's calls, ``pass_rows`` rows in all: rows drawn a chunk at a time (``draw``) into a queue, while the queue
    holds fewer rows than the pass still takes and no more frames than a call or a batch holds; each call the rows from
    the queue's front a call takes (``call_length``). The queue's rest is dropped when the pass ends."""
    queue, left = None, int(pass_rows)
    most = max(int(call_frames), int(batch_frames))
    while left > 0:
        parts = [] if queue is None else [queue]
        count = 0 if queue is None else queue.count
        held = 0 if queue is None else int(queue.frames().sum())
        while not parts or (count < left and held <= most):
            chunk = draw()
            parts.append(chunk)
            count, held = count + chunk.count, held + int(chunk.frames().sum())
        # Joined once a call, not a chunk at a time: a call of thousands of rows is a hundred chunks.
        queue = parts[0] if len(parts) == 1 else Rows.joined(parts)
        take = call_length(queue.frames(), call_frames, batch_frames, left)
        call, queue = queue.taken(0, take), queue.taken(take, queue.count)
        left -= take
        yield call


def split_batches(rows: Rows, batch_frames: int) -> list[Rows]:
    """``rows`` cut, in their order, into training batches as a call's are."""
    out, start, frames = [], 0, rows.frames()
    while start < rows.count:
        take = batch_length(frames[start:], batch_frames, rows.count - start)
        out.append(rows.taken(start, start + take))
        start += take
    return out


def split_calls(rows: Rows, call_frames: int, batch_frames: int) -> list[Rows]:
    """``rows`` cut, in their order, into calls as a pass's are."""
    out, start, frames = [], 0, rows.frames()
    while start < rows.count:
        take = call_length(frames[start:], call_frames, batch_frames, rows.count - start)
        out.append(rows.taken(start, start + take))
        start += take
    return out


def cut_call(call: SetBatch, parts) -> Iterator[SetBatch]:
    """The simulated call ``call`` cut into the training batches of ``parts``, its rows cut in their order
    (``split_batches``): each batch the recordings of its own rows of each length, in the call's order, their rows
    counted from the batch's first, a length none of them holds left out, with its rows' designs; the call itself when
    it is one batch. Each batch is a copy of its recordings, made when it is reached."""
    if len(parts) == 1:
        yield call
        return
    rows = [group.row.cpu() for group in call.groups]
    start = 0
    for part in parts:
        stop = start + part.count
        groups = []
        for group, row in zip(call.groups, rows):
            at = ((row >= start) & (row < stop)).nonzero().flatten()
            if at.numel():
                at = at.to(group.row.device)
                groups.append(SetGroup(frames=group.frames, row=group.row.index_select(0, at) - start,
                                       **{name: getattr(group, name).index_select(0, at)
                                          for name in GROUP_FIELDS if name != "row"}))
        yield SetBatch(groups=tuple(groups), designs=part.designs, rows=part.count)
        start = stop


# ── the networks and the memory ──────────────────────────────────────────────────────────────────────────────────────
def columns_read(experiment, chosen) -> statistic_sets.Columns:
    """The columns a training of ``experiment`` reads of the statistic sets ``chosen``, on its channels, its variables,
    in their order (``statistic_sets.columns_of``)."""
    return statistic_sets.columns_of(chosen, [channel.name for channel in experiment.channels])


def encoder_shape(experiment, chosen, *, learned: bool, n_params: int, element_width: int = ELEMENT_WIDTH) -> dict:
    """The shape of the networks a training of ``experiment``'s family builds (``set_records.build_networks``), reading
    the statistic sets ``chosen`` on its variables (``columns_read``) and, when ``learned``, the learned part, for
    ``n_params`` inferred parameters: as the posterior's record holds it, the count of variables and their names for
    several alone, so that the shape of one variable is what it always was."""
    family, length = experiment.family, experiment.family.length
    ends = (length.lo, length.hi) if isinstance(length, experiments.Box) else (length.value, length.value)
    grid = design_draws.length_grid(length, experiment.frame_interval)
    n_tag = int(design_draws.tag_features(design_draws.draw_designs(family, 1, torch.Generator(), grid),
                                          family).shape[-1])
    least = 2 * int(n_params)
    names = [channel.name for channel in experiment.channels]
    several = {} if len(names) == 1 else {"n_variables": len(names), "variables": names}
    return {"n_numbers": columns_read(experiment, chosen).width, "n_entries": len(family.entry_points),
            "n_tag": n_tag, "n_params": int(n_params), "length_box": [float(ends[0]), float(ends[1])],
            "frame_interval": float(experiment.frame_interval), "learned": bool(learned),
            "element_width": int(element_width), "width": 8 * math.ceil(least / 8), **several}


def _peak(encoder, estimator, family, frames: int, count: int, n_params: int, card: torch.device,
          beside: int | None = None) -> int:
    """The bytes the encoder's and the flow's forward and backward allocate on the card at their peak, by torch's own
    count, for ``count`` synthetic recordings of ``frames`` frames, a row each, and, when ``beside`` is given, one more
    of ``beside`` frames in a row of its own, which the encoder reads in one run with them when their lengths share one
    (``set_encoder.read_buckets``), padding them to its length: tones in white noise from a generator of the
    measurement's own, every variable of the encoder's kept, each a tone of its own for several, no drive, numbers of 0.
    The gradients are let go after."""
    noise = torch.Generator(device=card).manual_seed(0)
    count_of = encoder.n_variables

    def group(length: int, first: int, n: int) -> SetGroup:
        cycles = torch.linspace(0.002, 0.2, n, device=card)[:, None]
        traces = torch.sin((2 * math.pi) * cycles * torch.arange(length, dtype=torch.float32, device=card))
        if count_of == 1:
            traces = (traces + 0.5 * torch.randn((n, length), generator=noise, device=card))[:, None, :]
        else:
            traces = traces[:, None, :] + 0.5 * torch.randn((n, count_of, length), generator=noise, device=card)
        zeros = torch.zeros((n, count_of), device=card)
        return SetGroup(frames=length, row=torch.arange(first, first + n, device=card),
                        slot=torch.zeros(n, dtype=torch.int64, device=card), traces=traces,
                        drive=torch.zeros((n, encoder.n_entries, length), device=card),
                        statistics=torch.zeros((n, encoder.n_numbers), device=card), offset=zeros, log_scale=zeros,
                        kept=torch.ones((n, count_of), dtype=torch.bool, device=card),
                        finite=torch.ones(n, dtype=torch.bool, device=card))

    groups = (group(frames, 0, count),)
    if beside is not None:
        groups = (group(beside, count, 1),) + groups
    rows = count + len(groups) - 1
    designs = design_draws.draw_designs(family, rows, torch.Generator().manual_seed(0), (frames,))
    batch = SetBatch(groups=groups, designs=designs, rows=rows)
    tags = design_draws.tag_features(designs, family)
    theta = torch.zeros((rows, n_params), device=card)
    torch.cuda.synchronize(card)
    torch.cuda.reset_peak_memory_stats(card)
    before = torch.cuda.memory_allocated(card)
    representation, _readable = encoder(batch, tags)
    estimator.loss(theta, representation).mean().backward()
    torch.cuda.synchronize(card)
    peak = torch.cuda.max_memory_allocated(card) - before
    for parameter in itertools.chain(encoder.parameters(), estimator.parameters()):
        parameter.grad = None
    return int(peak)


def longest_row(family, grid) -> int:
    """The most frames a row of ``family`` holds, each recording one of the lengths ``grid``: the most recordings a
    design of the family holds, each of the grid's longest length. With a count of conditions, a row's recordings in
    all run over every whole number from the fewest spontaneous and fewest recordings a condition to the most of each,
    and a design holds the most of them that lie within the family's range of recordings in all."""
    least, most = max(family.recordings[0], 1), family.recordings[1]
    (spontaneous_lo, spontaneous_hi), (repeats_lo, repeats_hi) = family.spontaneous, family.repeats
    held = [min(most, spontaneous_hi + count * repeats_hi)
            for count in range(family.conditions[0], family.conditions[1] + 1)
            if spontaneous_lo + count * repeats_lo <= most and spontaneous_hi + count * repeats_hi >= least]
    return max(held, default=most) * int(grid[-1])


def measured_frames(encoder, estimator, family, grid, *, n_params: int, card,
                    batch_frames: int | None = None) -> tuple[int, int]:
    """The frames a training batch and a simulation call hold (the module's account), in the room the memory limit
    leaves beside what the set call holds beside its parts (``set_simulation.beside_bytes``). A batch's step is its
    encoder's and flow's forward and backward, multiplied by ``MARGIN``, and its copy of its recordings; the batch, when
    ``batch_frames`` is not given, is the largest power of two of frames whose step fits ``BATCH_SHARE`` of the room, 1
    when none does. The call is as many whole batches as the rest of the room holds of a call's results, one at least,
    the rest counted beside a batch of the family's longest row (``longest_row``) when that is longer than the batch,
    since a row longer than a batch is a batch of its own. The forward and backward are measured (``_peak``) on
    synthetic recordings of the family's shortest length, where a recording's own part of them (its element, its tags,
    its row of the flow) weighs most on each frame, read, with the learned part, beside one recording padded as far as
    the encoder pads any recording of ``grid`` (``set_encoder.most_padded``, the shortest length times the most padded
    recording's padded length over its own, in whole frames), in one run with it, so that they are padded as far as a
    run pads, and a batch of any lengths is counted at most: once to let go what a first call takes for good, then at
    two sizes, the share of a frame of their own the second's peak less the first's over the frames between them, and
    the fixed part what the first took beyond its share. A call's results, and a batch's copy of its own, are each
    frame's traces, one a variable, and drive, and each recording's numbers and place, counted at the same length: its
    numbers, its row and its slot, whether it is finite, and each variable's offset, log scale and whether it is kept.
    What the set call holds beside its parts is counted for the encoder's variables. Torch's generators are left as
    they were.

    Refused under the device, before any row is drawn to train on: a room that cannot hold a training batch of the
    family's longest row, its step, its copy of its recordings and its call's results, the message saying the room and
    what the row needs."""
    card = torch.device(card)
    shortest = int(grid[0])
    # In whole frames: the ratio as a float can fall a hair short of a whole number and floor to the one below it.
    own, padded_to = most_padded(grid)
    padded = shortest * padded_to // own if encoder.learned else shortest
    beside = padded if padded > shortest else None
    few = max(1, min(_PROBE_MOST, _PROBE_FRAMES // shortest))
    sizes = (few, _PROBE_TIMES * few)
    with torch.random.fork_rng(devices=[card] if card.type == "cuda" else []):
        _peak(encoder, estimator, family, shortest, few, n_params, card, beside=beside)
        peaks = [_peak(encoder, estimator, family, shortest, count, n_params, card, beside=beside) for count in sizes]
    share = max(0.0, (peaks[1] - peaks[0]) / ((sizes[1] - sizes[0]) * shortest))
    fixed = max(0.0, peaks[0] - share * sizes[0] * shortest)
    count_of = encoder.n_variables
    room = (4 * memory.sim_memory_budget_elements(card, torch.float32)
            - beside_bytes(len(family.entry_points), count_of))
    # A recording's own beside its numbers: its row and slot (8 bytes each) and finiteness (1), and each variable's
    # offset and log scale (4 each) and, for several variables, whether it is kept (1); for one variable 25 bytes, its
    # kept variable not counted, as it never was.
    own = 25 if count_of == 1 else 17 + 9 * count_of
    results = 4 * (count_of + len(family.entry_points)) + (4 * encoder.n_numbers + own) / shortest
    each = MARGIN * share + results
    longest = longest_row(family, grid)
    need = MARGIN * fixed + (each + results) * longest
    if need > room:
        raise Refusal(f"The card's room cannot hold a training batch of the family's longest row, {longest:,} frames: "
                      f"the encoder's and the flow's forward and backward over it, times {MARGIN:g}, its copy of its "
                      f"recordings and its call's results need {need / 2 ** 20:,.1f} MiB, and the memory limit leaves "
                      f"{max(room, 0) / 2 ** 20:,.1f} MiB beside what the simulation call holds beside its launches. "
                      f"Raise the memory limit, or shorten the family's longest recordings or lower the most "
                      f"recordings its rows hold.", field="device")
    given = batch_frames is not None
    if not given:
        within = BATCH_SHARE * room - MARGIN * fixed
        batch_frames = 1 if within < each else 2 ** int(math.floor(math.log2(within / each)))
    batch_frames = int(batch_frames)
    batches = max(1, int((room - MARGIN * fixed - each * max(batch_frames, longest)) // (results * batch_frames)))
    call_frames = batches * batch_frames
    log.info(f"[sets] a training batch holds at most {batch_frames:,} frames"
             + (", as given," if given else "") + f" and a simulation call {call_frames:,}, "
             + ("1 batch" if batches == 1 else f"{batches:,} batches") + ": the "
             f"encoder and the flow take {fixed / 2 ** 20:.0f} MiB and {share:.0f} bytes a frame of recordings of "
             f"{shortest:,} frames"
             + (f" read padded to {beside:,}, as far as the encoder pads a recording" if beside else "")
             + f", times {MARGIN:g}, and a call's results, and a batch's copy of its own, "
             f"{results:.0f} bytes a frame, in the {room / 2 ** 30:.2f} GiB the memory limit leaves beside what the "
             f"simulation call holds beside its launches"
             + ("." if given else f", the batch's step at most {BATCH_SHARE:g} of it."))
    return batch_frames, call_frames


# ── the identity ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _whole(value, what: str, least: int = 1, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
        raise Refusal(f"{what} is a whole number from {least}; got {value!r}.", field=field)
    return int(value)


def resolved_knobs(*, wall_s, pass_rows, validation_rows, batch_frames, call_frames, max_passes) -> dict:
    """The training's knobs, each resolved to its default when None, the frames left None until measured; one that is
    not a number of its kind refused under its own key."""
    if wall_s is None:
        wall_s = SetRecipe().wall_s
    elif (isinstance(wall_s, bool) or not isinstance(wall_s, numbers.Real) or not math.isfinite(wall_s)
          or wall_s <= 0):
        raise Refusal(f"The wall-clock budget is a finite number of seconds above 0; got {wall_s!r}.", field="wall_s")
    return {"wall_s": float(wall_s),
            "pass_rows": _whole(PASS_ROWS if pass_rows is None else pass_rows, "A pass's rows", field="pass_rows"),
            "validation_rows": _whole(VALIDATION_ROWS if validation_rows is None else validation_rows,
                                      "The validation's rows", field="validation_rows"),
            "batch_frames": (None if batch_frames is None
                             else _whole(batch_frames, "A training batch's frames", field="batch_frames")),
            "call_frames": (None if call_frames is None
                            else _whole(call_frames, "A simulation call's frames", field="call_frames")),
            "max_passes": _whole(MAX_PASSES if max_passes is None else max_passes, "The most passes",
                                 field="max_passes")}


def chosen_sets(sets, *, variables: int = 1) -> tuple:
    """The statistic sets ``sets`` names, each a set's name and the numbers or groups chosen from it (None for the whole
    set), as ``statistic_sets.choose`` takes them, for recordings of ``variables`` variables; None names the generic
    set, whole, and for several variables the between set, whole, beside it. A set or a number it does not know, or an
    empty choice of one, refused under the sets, as it says; so is a set of pairs of variables chosen for recordings of
    one variable, which hold no pair."""
    if sets is None:
        sets = (("generic", None),) + ((("between", None),) if variables > 1 else ())
    try:
        chosen = tuple(statistic_sets.choose(name, None if only is None else tuple(only)) for name, only in sets)
    except ValueError as error:
        raise Refusal(f"The statistic sets chosen cannot be read: {str(error).rstrip('.')}.", field="sets") from None
    paired = [one.set.name for one in chosen if one.set.pairs]
    if paired and variables == 1:
        raise Refusal(f"The {paired[0]} set reads a pair of variables, and the experiment's recordings record one "
                      f"variable, which makes no pair: choose it for an experiment of several.", field="sets")
    return chosen


def _clock_of(cfg, experiment) -> tuple[float, float, int]:
    """The frame interval in the cell's time unit, the fine step and the settling's steps, as the set simulation call
    reads them for ``experiment`` on ``cfg``'s box."""
    tokens = cfg.units_dict
    dt_exp = experiment.frame_interval * units.to_cell(1.0, "s", tokens)
    dt_nd_min, steady_idx = recordings.settling(dt_exp, cfg.t_scale_bounds[1], experiment.frame_interval,
                                                units.cell_unit("s", tokens))
    return dt_exp, dt_nd_min, steady_idx


@dataclass(frozen=True, eq=False)
class Narrowing:
    """What a narrowing round (core/SBI/set_rounds.py) hands the trainer: its ``region`` (``set_rounds.SetRegion``),
    the rows drawn inside it; ``designs``, the one design of the observation it was drawn around, every row at it;
    ``observation``, that observation's id; ``record``, what the posterior's record holds of the round beside its
    training; and ``accepted``, the consents its parent posterior was read under."""
    region: object
    designs: Designs
    observation: str
    record: dict
    accepted: tuple = ()


@dataclass(frozen=True)
class Averaging:
    """A training's place in an average of several trainings of one design trained in turn (core/SBI/set_average.py),
    which its kept training's record and its posterior's hold under ``averaging``: ``average``, the name the average is
    to be written under ("" for none); ``trainings``, how many are averaged; ``member``, this training's number among
    them, from 1; ``seeds``, every training's seed, in their order, this one's the ``member``-th; ``finished``, the ids
    of the posteriors of the trainings before it, in their order; ``names``, every training's name, in their order, as
    the run named them before its first training ("" for one written unnamed); and ``asked``, the name the average was
    asked for, which the trainings' names are made from, though a name taken left it unnamed ("" for none). The same
    names, seeds and average in every training's place let the trainings left after a stop be named, seeded and
    averaged as a run that never stopped would."""
    average: str
    trainings: int
    member: int
    seeds: tuple
    finished: tuple
    names: tuple
    asked: str
    #: The keys of the place as its records hold it (``as_config``), in their order.
    KEYS = ("average", "trainings", "member", "seeds", "finished", "names", "asked")

    def __post_init__(self):
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "finished", tuple(self.finished))
        object.__setattr__(self, "names", tuple(self.names))

    def as_config(self) -> dict:
        """The place as a record's configuration holds it: plain values, the seeds, the finished ids and the names as
        lists."""
        return {"average": self.average, "trainings": self.trainings, "member": self.member,
                "seeds": list(self.seeds), "finished": list(self.finished), "names": list(self.names),
                "asked": self.asked}

    def said(self) -> str:
        """The place in words: "the training 2 of 3 for the average 'avg'", or "for an unnamed average"."""
        whose = f"the average '{self.average}'" if self.average else "an unnamed average"
        return f"the training {self.member} of {self.trainings} for {whose}"

    @classmethod
    def from_config(cls, value, *, field: str = "resume_fit", of: str = "the kept training") -> "Averaging":
        """The place a record's ``averaging`` block holds; one that cannot be read as one (other keys, a count of
        trainings not a whole number from 2, a number outside them, seeds not one a training and each a seed, finished
        ids not one a training before it, names not one a training, or a name asked for that is no text) refused under
        ``field``, ``of`` naming the record."""
        def refused(why: str):
            return Refusal(f"The place in an average {of} records cannot be read: {why}.", field=field)

        if not isinstance(value, dict) or sorted(value) != sorted(cls.KEYS):
            raise refused(f"it holds {sorted(value) if isinstance(value, dict) else type(value).__name__}, not the "
                          f"keys {list(cls.KEYS)}")
        average, trainings, member = value["average"], value["trainings"], value["member"]
        seeds, finished, names, asked = value["seeds"], value["finished"], value["names"], value["asked"]

        def whole(number) -> bool:
            return isinstance(number, numbers.Integral) and not isinstance(number, bool)

        if not isinstance(average, str):
            raise refused(f"the average's name is {average!r}")
        if not whole(trainings) or trainings < 2:
            raise refused(f"the count of trainings is {trainings!r}, not a whole number from 2")
        if not whole(member) or not 1 <= member <= trainings:
            raise refused(f"the training's number is {member!r}, not one from 1 to {trainings}")
        if (not isinstance(seeds, list) or len(seeds) != trainings
                or not all(whole(seed) and 0 <= seed <= rng.SEED_MAX for seed in seeds)):
            raise refused(f"the seeds are {seeds!r}, not {trainings} seeds")
        if (not isinstance(finished, list) or len(finished) != member - 1
                or not all(isinstance(one, str) and one for one in finished)):
            raise refused(f"the trainings finished before it are {finished!r}, not {member - 1} ids")
        if not isinstance(names, list) or len(names) != trainings or not all(isinstance(one, str) for one in names):
            raise refused(f"the trainings' names are {names!r}, not {trainings} names")
        if not isinstance(asked, str):
            raise refused(f"the name the average was asked for is {asked!r}")
        return cls(average, int(trainings), int(member), tuple(int(seed) for seed in seeds), tuple(finished),
                   tuple(names), asked)


def fit_identity(cfg, prior, experiment, *, sets=None, learned: bool = True, seed: int,
                 wall_s=None, pass_rows=None, validation_rows=None, batch_frames=None, call_frames=None,
                 max_passes=None, region=None) -> dict:
    """A set training's identity (``set_fit_state.IDENTITY_PARTS``) but its network's shape and its kernels, as its kept
    fit records it: the design; the prior, by its id, its fingerprint and the model it was made for, the configuration's
    own (``set_records.load_training_prior``), with the box's parameters, ends and log box; the
    experiment's frame interval, channels and family, and each kind of component with its settings in the order the
    design draws read them (``experiments.SETTINGS``, held by value, a constant having no source of its own to digest);
    the statistic sets, each with its version and its numbers (``chosen_sets``, for the experiment's variables); the
    simulator, by its version, the model and the file it was read from, the units file, the box's longest time scale
    and the clock's steps; the record clock and the step divisor; the settings, the knobs resolved as ``train_sets``
    resolves them (``batch_frames`` and ``call_frames`` as given, None until measured), and a narrowing round's
    ``region`` by its digest (``SetRegion.digest``); the code; and the libraries."""
    knobs = resolved_knobs(wall_s=wall_s, pass_rows=pass_rows, validation_rows=validation_rows,
                           batch_frames=batch_frames, call_frames=call_frames, max_passes=max_passes)
    chosen = chosen_sets(sets, variables=len(experiment.channels))
    spec = registry.get(cfg.model)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    dt_exp, dt_nd_min, steady_idx = _clock_of(cfg, experiment)
    document = json.loads(experiments.experiment_text(experiment))
    inputs = provenance.inputs_from_cfg(cfg, missing_ok=True)
    held_units = inputs.get("units")
    recipe = SetRecipe(wall_s=knobs["wall_s"])
    identity = {
        "design": set_fit_state.DESIGN,
        "prior": {"id": prior.id, "fingerprint": prior.fingerprint, "model": prior.manifest.config.get("model"),
                  "param_keys": list(cfg.params_dict) + list(cfg.rescale_params),
                  "nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
                  "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
                  "rescale_lows": [float(b[0]) for _, b in cfg.rescale_params.values()],
                  "rescale_highs": [float(b[1]) for _, b in cfg.rescale_params.values()],
                  "log_params": log_params_of(cfg)},
        "family": {"frame_interval": document["frame_interval"], "channels": document["channels"],
                   "family": document["family"],
                   "component_settings": [[kind, list(names)] for kind, names in experiments.SETTINGS.items()]},
        "sets": [[one.set.name, one.set.version, list(one.names)] for one in chosen],
        "simulator": {"version": fused.SIMULATOR_VERSION, "model": cfg.model,
                      "model_file": (provenance.sha256_file(spec.spec_path)
                                     if spec is not None and spec.spec_path is not None else None),
                      "units": held_units.get("sha256") if isinstance(held_units, dict) else None,
                      "t_scale_hi": float(cfg.t_scale_bounds[1]), "dt_exp": float(dt_exp),
                      "dt_nd_min": float(dt_nd_min), "steady_idx": int(steady_idx),
                      "rescale_idx": dict(cfg.rescale_idx)},
        "clock": {"record_clock": clock.RECORD_CLOCK, "step_divisor": set_records.STEP_DIVISOR},
        "settings": {"learned": bool(learned), "seed": int(seed), "pass_rows": knobs["pass_rows"],
                     "validation_rows": knobs["validation_rows"], "max_passes": knobs["max_passes"],
                     "batch_frames": knobs["batch_frames"], "call_frames": knobs["call_frames"],
                     "recipe": {"lr": recipe.lr, "clip": recipe.clip, "halve_after": recipe.halve_after,
                                "stop_after": recipe.stop_after, "min_delta": recipe.min_delta,
                                "wall_s": recipe.wall_s},
                     "flow": dict(hybrid_training.FLOW), "element_width": ELEMENT_WIDTH, "chunk_rows": CHUNK_ROWS,
                     "z_scoring_draws": Z_SCORING_DRAWS, "length_grid": list(grid)},
        "code": set_fit_state.present_code(),
        "libraries": fit_state.loaded_libraries(),
    }
    if region is not None:
        identity["settings"]["region"] = region.digest()
    return json.loads(json.dumps(identity))


# ── the checks made before anything is spent ─────────────────────────────────────────────────────────────────────────
def _refuse_what_cannot_train(cfg, prior, experiment, learned: bool, spec, *, rows: int,
                              narrowing: "Narrowing | None" = None) -> tuple:
    """Refuse, before anything is spent, what the training cannot take: a model that is not one of one's own, an
    experiment of another model, a family whose shortest recording the readers chosen cannot read, an experiment that
    cannot be written as its file, a clock past the fine-step guard even at the box's longest time scale, a box whose
    non-dimensional parameters are not the model's, a prior of other parameters, and a family whose longest recording
    so few of the box's time scales let run inside the guard (``RowDraws.inside_share``) that one of ``rows`` rows, a
    pass's and the validation's, would run through ``REDRAW_ROUNDS`` rounds of time scales drawn again with none inside
    with a chance above ``GUARD_SHARE_RISK``. Past them, says the share of the box's time scales
    that would take the family's longest recording past the guard, by which a row of that recording's redraw cuts the
    prior. For a narrowing round (``narrowing``) the last check is the round's, under the level: a region that keeps
    none of the prior; one that keeps so little (``RowDraws.region_shares``) that ``REDRAW_ROUNDS`` rounds of
    ``REGION_MOST_DRAWN`` draws, the most the rejection makes (``RegionPrior``), are expected to hold fewer than the
    ``Z_SCORING_DRAWS`` rows it draws first, so that it would refuse only after those draws were spent; or one that keeps
    so little inside the guard at the round's design that a row would run through ``REDRAW_ROUNDS`` rounds drawn again
    whole with a chance above ``GUARD_SHARE_RISK``; past it, says both shares. Returns the grid of lengths and the
    clock's three numbers."""
    if spec is None or not spec.is_user_model or spec.compiled is None:
        raise Refusal(f"The set trainer simulates a model of one's own, compiled from its model file; {cfg.model!r} "
                      f"is not one.", field="model")
    if str(experiment.model).lower() != str(cfg.model).lower():
        raise Refusal(f"The experiment '{experiment.name}' is of the model {experiment.model}, and this box is of "
                      f"{cfg.model}.", field="experiment")
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    fewest = FEWEST_LEARNED_FRAMES if learned else FEWEST_READ_FRAMES
    if grid[0] < fewest:
        reader = ("the learned part's spectrogram reads recordings of 513 frames or more, its windows of 1,024 frames "
                  "padded at each end by half a window reflected from the recording" if learned else
                  "the generic set reads recordings of 4 frames or more")
        raise Refusal(f"The family's shortest recording holds {grid[0]:,} frames, and {reader}: lengthen the family's "
                      f"shortest recording to {fewest} frames or more.", field="experiment")
    experiments.experiment_text(experiment)
    dt_exp, dt_nd_min, steady_idx = _clock_of(cfg, experiment)
    longest_t = float(torch.tensor(float(cfg.t_scale_bounds[1]), dtype=torch.float32))
    fused.refuse_past_the_guard(clock.frame_clock(dt_exp, longest_t, grid[-1], dt_nd_min, steady_idx))
    names = list(cfg.params_dict)
    model_names = list(spec.compiled.param_names)
    if sorted(names) != sorted(model_names):
        raise Refusal(f"The box infers the non-dimensional parameters {names}, and the model {cfg.model} takes "
                      f"{model_names}: the set trainer simulates every parameter of the model, each inferred.",
                      field="bounds")
    gmm = prior.manifest.body.get("gmm") if isinstance(prior.manifest.body.get("gmm"), dict) else {}
    if gmm.get("param_keys") is not None and list(gmm["param_keys"]) != names:
        raise Refusal(f"The prior '{prior.name or prior.id}' is over the parameters {list(gmm['param_keys'])}, and "
                      f"this box infers {names}.", field="prior")
    if narrowing is not None:
        draws = RowDraws(cfg, prior, experiment.family, grid, dt_exp=dt_exp, dt_nd_min=dt_nd_min,
                         log_params=log_params_of(cfg), model_names=model_names, region=narrowing.region,
                         designs=narrowing.designs)
        kept, inside = draws.region_shares(cfg.hw.device)
        longest = int(narrowing.designs.frames.max())
        if not kept > 0.0:
            raise RegionRefusal(f"None of {GUARD_SHARE_DRAWS:,} draws of the prior lies inside the narrowing round's "
                                f"region: its rows cannot be drawn.", REGION_ADVICE)
        if kept * REGION_MOST_DRAWN * REDRAW_ROUNDS < Z_SCORING_DRAWS:
            raise RegionRefusal(f"Of {GUARD_SHARE_DRAWS:,} draws of the prior, {kept:.4%} lie inside the narrowing "
                                f"round's region: at that share, {REDRAW_ROUNDS:,} rounds of {REGION_MOST_DRAWN:,} "
                                f"draws of the prior are expected to hold fewer than the {Z_SCORING_DRAWS:,} rows the "
                                f"round z-scores its coordinates over, and its rows could not be drawn.", REGION_ADVICE)
        if rows * (1.0 - inside) ** REDRAW_ROUNDS > GUARD_SHARE_RISK:
            raise RegionRefusal(f"Of the draws of the prior inside the narrowing round's region, {inside:.2%} let the "
                                f"longest recording of its design, {longest:,} frames, run inside the simulator's "
                                f"fine-step guard: at that share, the chance that one of the {rows:,} rows of a pass "
                                f"and of the validation is drawn {REDRAW_ROUNDS:,} times over with none inside is "
                                f"above one in a million.", REGION_ADVICE)
        log.info(f"[sets] the narrowing round's region keeps {kept:.2%} of the prior; {1.0 - inside:.2%} of the draws "
                 f"inside it would take the design's longest recording, {longest:,} frames, past the simulator's "
                 f"fine-step guard, and a row of them is drawn again whole, so the prior the round draws from is cut "
                 f"by that share too.")
        return grid, dt_exp, dt_nd_min, steady_idx
    draws = RowDraws(cfg, prior, experiment.family, grid, dt_exp=dt_exp, dt_nd_min=dt_nd_min,
                     log_params=log_params_of(cfg), model_names=model_names)
    share = draws.inside_share(cfg.hw.device)
    if rows * (1.0 - share) ** REDRAW_ROUNDS > GUARD_SHARE_RISK:
        raise Refusal(f"Of {GUARD_SHARE_DRAWS:,} time scales drawn from the box, {share:.2%} let the family's longest "
                      f"recording, {grid[-1]:,} frames, run inside the simulator's fine-step guard at this frame "
                      f"interval: at that share, the chance that one of the {rows:,} rows of a pass and of the "
                      f"validation draws its time scale {REDRAW_ROUNDS:,} times over with none inside is above one in "
                      f"a million. Shorten the family's longest recordings, or raise the box's shortest time scale.",
                      field="experiment")
    log.info(f"[sets] {1.0 - share:.2%} of the time scales drawn from the box would take the family's longest "
             f"recording, {grid[-1]:,} frames, past the simulator's fine-step guard: a row whose longest recording is "
             f"that long draws its time scale again, so the prior the training draws from is cut by up to that share.")
    return grid, dt_exp, dt_nd_min, steady_idx


def _refuse_a_changed_identity(kept, identity: dict) -> None:
    """Refuse, naming the kept training, a resume whose identity differs from the kept one's in a part a resume holds
    to (every part but the code and the libraries, which the list reads, and the network's shape and the kernels, known
    once built)."""
    parts = ("design", "prior", "family", "sets", "simulator", "clock", "settings")
    difference = fit_state.first_difference(kept.identity, identity, parts=parts)
    if difference is None:
        return
    said = {"design": "it was kept by a training of another design",
            "prior": f"it was trained from another prior ({difference.name})",
            "family": f"it was trained on another family of experiments ({difference.name})",
            "sets": "it was trained on other statistic sets, or other numbers of them",
            "simulator": f"it was trained on another simulator ({difference.name})",
            "clock": f"it was trained on another record clock ({difference.name})",
            "settings": (f"its setting {difference.name} was {difference.kept!r} when it was kept, and is "
                         f"{difference.now!r} now")}[difference.part]
    raise Refusal(f"The kept training {kept.id} cannot be resumed: {said}.", field="resume_fit")


def kernel_identity(simulator: SetSimulator) -> dict:
    """The kernels a set training simulates with, as its kept fit records them: a digest of the source of each kernel
    its set simulation call built (``SetSimulator.kernel_sources``: the mixed-clock kernel's spontaneous layout, then
    each driven one in order of its components), NVRTC's version, which compiled them all, and the card's driver's,
    which compiled their PTX for the card (``nvrtc.driver_version``, None when it cannot be read)."""
    return {"sources": [hashlib.sha256(source.encode("utf-8")).hexdigest() for source in simulator.kernel_sources()],
            "nvrtc": nvrtc.version(), "driver": nvrtc.driver_version()}


def _layout(components: int) -> str:
    return ("its simulation kernel for spontaneous recordings" if components == 0 else
            f"its simulation kernel for recordings of {components} component{'' if components == 1 else 's'} at an "
            f"entry point")


def _hold_to_the_kept_kernels(kept: "dict | None", now: dict) -> None:
    """Hold a resumed training's kernels (``kernel_identity``) to the ones it was kept with, ``kept``, as its networks'
    shape is held: a record that holds no list of them, another count of kernels, a kernel of another source, or
    kernels compiled by another NVRTC make it a training that cannot be resumed (``fit_state.FitMismatch``, naming what
    changed or that the record is missing); another driver is warned about, and the training goes on, its kernels' PTX
    compiled for the card by this one."""
    kept = kept if isinstance(kept, dict) else {}
    held, sources = kept.get("sources"), now["sources"]
    if not isinstance(held, list):
        raise fit_state.FitMismatch("it was kept without a record of the simulation kernels it was trained with")
    if len(held) != len(sources):
        count = len(held)
        raise fit_state.FitMismatch(f"it was trained with {count} simulation kernel{'' if count == 1 else 's'} when "
                                    f"it was kept, and {len(sources)} now")
    changed = next((k for k, (old, new) in enumerate(zip(held, sources)) if old != new), None)
    if changed is not None:
        raise fit_state.FitMismatch(f"{_layout(changed)} is not the one it was kept with")
    if kept.get("nvrtc") != now["nvrtc"]:
        raise fit_state.FitMismatch(f"its simulation kernels were compiled by NVRTC {kept.get('nvrtc')} when it was "
                                    f"kept, and NVRTC is {now['nvrtc']} now")
    if kept.get("driver") != now["driver"]:
        log.warning(f"[sets] the kept training was trained under the card's driver {kept.get('driver')}, and resumes "
                    f"under {now['driver']}, which compiles its kernels for the card: a resume under another driver "
                    f"is not held to the same bits.")


# ── one training ─────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class Validation:
    """The validation set (the module's account): its rows, its calls, each call's training batches and pair of keys,
    and the seed of its starts' generator, drawn once; and the time scales its draws drew again."""
    rows: Rows
    calls: tuple
    batches: tuple
    keys: tuple
    word: int
    redrawn: int

    @classmethod
    def drawn(cls, draws: RowDraws, generator: torch.Generator, count: int, call_frames: int,
              batch_frames: int) -> "Validation":
        before = draws.redrawn
        rows = draws.chunk(generator, rows=count)
        calls = tuple(split_calls(rows, call_frames, batch_frames))
        batches = tuple(tuple(split_batches(call, batch_frames)) for call in calls)
        keys = tuple(training_rows.pass_keys(generator) for _call in calls)
        word = int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64))
        return cls(rows=rows, calls=calls, batches=batches, keys=keys, word=word, redrawn=draws.redrawn - before)

    def starts(self) -> np.random.RandomState:
        """The starts' generator, as it is at the validation's first call."""
        return np.random.RandomState(self.word)


def _state_of(module: nn.Module) -> dict:
    return {name: value.detach().to("cpu", copy=True) for name, value in module.state_dict().items()}


class _Training:
    """One set training in this process: its draws, its networks, its simulation call, its validation set, its
    generators, its histories and its counters (the module's account)."""

    def __init__(self, *, cfg, prior, experiment, chosen, learned, seed, knobs, grid, clock_of, spec, card,
                 narrowing: "Narrowing | None" = None):
        self.family, self.experiment, self.chosen, self.learned = experiment.family, experiment, chosen, learned
        self.columns = columns_read(experiment, chosen)
        self.seed, self.card, self.spec, self.cfg = seed, card, spec, cfg
        self.pass_rows, self.validation_rows = knobs["pass_rows"], knobs["validation_rows"]
        self.max_passes, self.batch_frames, self.call_frames = (knobs["max_passes"], knobs["batch_frames"],
                                                                knobs["call_frames"])
        self.recipe = SetRecipe(wall_s=knobs["wall_s"])
        self.grid = grid
        dt_exp, dt_nd_min, _steady = clock_of
        self.draws = RowDraws(cfg, prior, experiment.family, grid, dt_exp=dt_exp, dt_nd_min=dt_nd_min,
                              log_params=log_params_of(cfg), model_names=spec.compiled.param_names,
                              region=None if narrowing is None else narrowing.region,
                              designs=None if narrowing is None else narrowing.designs)
        # what a row past the guard draws again: its time scale, or a narrowing round's whole row
        self.redrawn_what = "time scales" if narrowing is None else "rows"
        self.simulator = self.kernels = None
        self.passes, self.best, self.best_state, self.stop = 0, math.inf, None, None
        self.since_best = self.since_change = self.halvings = 0
        self.halved = False
        # ``calls`` holds, for each pass, the training batches each of its calls was cut into.
        self.history = {name: [] for name in ("training_loss", "validation_loss", "epoch_durations_sec",
                                              "learning_rate", "rows_dropped", "recordings_dropped", "batches",
                                              "calls", "time_scales_redrawn")}
        self.validation_dropped = {"recordings": 0, "rows": 0}
        self.wall_before, self.started, self.started_at = 0.0, time.monotonic(), time.time()

    # ── preparation ──
    def prepare(self, settings: dict, resumed: "tuple[dict, dict] | None", kept_kernels: "dict | None" = None) -> None:
        """Everything before the first pass, in a fixed order of draws from torch's generators, the same in a new
        training and a resumed one: the z-scoring, the networks, then (a resumed one's networks checked against the
        kept shape) the simulation call, its kernels recorded (``kernel_identity``; a resumed one's held to
        ``kept_kernels``, the ones it was kept with), the frames a training batch and a call hold and the validation
        set; then the scaling of a new training, or a resumed one's state put back."""
        self.draws.z_score()
        shape = encoder_shape(self.experiment, self.chosen, learned=self.learned, n_params=len(self.draws.theta_mean))
        self.encoder, self.estimator = set_records.build_networks(shape, self.columns.flags, self.card,
                                                                  sets=self.columns.parts)
        self.network = fit_state.network_digest(nn.ModuleDict({"encoder": self.encoder, "estimator": self.estimator}))
        if resumed is not None and resumed[0].get("network") != self.network:
            raise fit_state.FitMismatch("its networks are not of the shape it was kept with")
        self.params = [p for p in itertools.chain(self.encoder.parameters(), self.estimator.parameters())
                       if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=self.recipe.lr)
        self.simulator = SetSimulator(self.spec, self.experiment, rescale_idx=self.cfg.rescale_idx,
                                      tokens=self.cfg.units_dict, t_scale_hi=self.cfg.t_scale_bounds[1],
                                      chosen=self.chosen, device=self.card)
        self.kernels = kernel_identity(self.simulator)
        if resumed is not None:
            _hold_to_the_kept_kernels(kept_kernels, self.kernels)
        if self.batch_frames is None or self.call_frames is None:
            batch_frames, call_frames = measured_frames(self.encoder, self.estimator, self.family, self.grid,
                                                        n_params=len(self.draws.theta_mean), card=self.card,
                                                        batch_frames=self.batch_frames)
            self.batch_frames = batch_frames
            self.call_frames = call_frames if self.call_frames is None else self.call_frames
        self.settings = {**settings, "batch_frames": self.batch_frames, "call_frames": self.call_frames}
        self.validation = Validation.drawn(self.draws, training_rows.fixed_generator(self.seed), self.validation_rows,
                                           self.call_frames, self.batch_frames)
        self.generator = torch.Generator().manual_seed(self.seed)
        self.starts = np.random.RandomState(self.seed % 2 ** 32)
        if resumed is None:
            self.fit_scaling()
        else:
            self.restore(resumed[1])

    def generators(self) -> dict:
        """The state of every generator a pass draws from."""
        devices = {self.card} | ({self.cfg.hw.device} if torch.device(self.cfg.hw.device).type == "cuda" else set())
        return {"training": self.generator.get_state(), "starts": self.starts.get_state(),
                "torch": torch.get_rng_state(),
                "cards": {str(device): torch.cuda.get_rng_state(device) for device in devices}}

    def put_generators(self, held: dict) -> None:
        self.generator.set_state(held["training"])
        self.starts.set_state(held["starts"])
        torch.set_rng_state(held["torch"])
        for device, state in held["cards"].items():
            torch.cuda.set_rng_state(state, device)

    def simulated(self, rows: Rows, keys, starts) -> SetBatch:
        """The call of ``rows``, simulated under ``keys`` from ``starts``, the card's cached memory let go first. Every
        call before it is let go by then, its batches with it; what torch's allocator keeps cached of them, cut into
        blocks by the batches' steps, is not found whole by this call's results and launches, which would take more of
        the card beside it, past the memory limit: a call of thousands of rows under a limit of 6 GiB reserved 9.6 GiB,
        and 5.6 with the cache let go before each call."""
        torch.cuda.empty_cache()
        key, noise_key = keys
        return self.simulator.simulate(rows.nd, rows.rescale, rows.designs, key=key, noise_key=noise_key, rng=starts)

    def calls(self) -> Iterator[tuple[Rows, SetBatch]]:
        """A pass's calls, each simulated under the next pair of keys of the training's generator."""
        for rows in pass_calls(lambda: self.draws.chunk(self.generator), self.pass_rows, self.call_frames,
                               self.batch_frames):
            yield rows, self.simulated(rows, training_rows.pass_keys(self.generator), self.starts)

    def cut(self, rows: Rows, call: SetBatch) -> Iterator[tuple[Rows, SetBatch]]:
        """The call's training batches, its rows cut in their order (``split_batches``), each with its own rows'
        recordings of the call (``cut_call``)."""
        parts = split_batches(rows, self.batch_frames)
        yield from zip(parts, cut_call(call, parts))

    def fit_scaling(self) -> None:
        """Fit the encoder's scaling on the first pass's finite recordings, the pass's calls simulated for their
        numbers and every generator then put back as it was."""
        held, redrawn = self.generators(), self.draws.redrawn
        groups = []
        for _rows, call in self.calls():
            # Read in an expression of its own, so that no name is left holding a group of the call once it is let go.
            groups.extend(SimpleNamespace(statistics=group.statistics[group.finite].cpu(),
                                          offset=group.offset[group.finite].cpu(),
                                          log_scale=group.log_scale[group.finite].cpu(),
                                          kept=group.kept[group.finite].cpu(),
                                          finite=torch.ones(int(group.finite.sum()), dtype=torch.bool))
                          for group in call.groups)
            del call
        scaling = fit_set_scaling(SimpleNamespace(groups=groups), self.columns.flags, sets=self.columns.parts,
                                  variables=self.columns.variables)
        self.put_generators(held)
        self.draws.redrawn = redrawn
        for name in ("lo", "hi", "mean", "std"):
            getattr(self.encoder, name).copy_(getattr(scaling, name).to(self.card))

    def restore(self, state: dict) -> None:
        """Put back a kept pass: the networks, the optimiser, the best state, the histories, the counters and the
        generators."""
        self.encoder.load_state_dict(state["encoder"])
        self.estimator.load_state_dict(state["estimator"])
        self.optimizer.load_state_dict(state["optimizer"])
        best = state["best"]
        self.best, self.best_state = (math.inf, None) if best is None else (float(best["loss"]), best["state"])
        counters = state["counters"]
        self.since_best, self.since_change = counters["since_best"], counters["since_change"]
        self.halvings, self.halved, self.stop = counters["halvings"], counters["halved"], counters["stop"]
        self.passes = int(state["passes"])
        self.history = {name: list(values) for name, values in state["summary"].items()}
        self.validation_dropped = dict(state["validation_dropped"])
        self.wall_before = float(state.get("wall_seconds") or 0.0)
        self.put_generators(state["generators"])

    # ── the passes ──
    def run(self, session) -> None:
        """Train until a stop, each pass saved."""
        while self.stop is None:
            began = time.monotonic()
            self.one_pass()
            self.history["validation_loss"].append(self.validation_loss())
            self.history["epoch_durations_sec"].append(time.monotonic() - began)
            self.decide()
            session.save_pass(self.take)

    def one_pass(self) -> None:
        # a halving counts once a pass runs at the rate it set: one made after the last pass is never used
        self.halvings, self.halved = self.halvings + int(self.halved), False
        self.encoder.train()
        self.estimator.train()
        total, read_rows, lost_rows, lost_recordings, cuts = 0.0, 0, 0, 0, []
        redrawn = self.draws.redrawn
        for rows, call in self.calls():
            lost_recordings += sum(int((~group.finite).sum()) for group in call.groups)
            batches = 0
            for part, batch in self.cut(rows, call):
                tags = design_draws.tag_features(part.designs, self.family)
                self.encoder.widen(batch)
                representation, some = self.encoder(batch, tags)
                read = int(some.sum())
                lost_rows += part.count - read
                if read:
                    loss = self.estimator.loss(part.theta.to(self.card)[some], representation[some]).mean()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.params, self.recipe.clip)
                    self.optimizer.step()
                    total += float(loss.detach().double()) * read
                    read_rows += read
                batches += 1
                del batch, representation, some
            cuts.append(batches)
            # Let go before the next call is simulated, which allocates its own results first.
            del call
        self.history["training_loss"].append(total / read_rows if read_rows else math.nan)
        self.history["learning_rate"].append(float(self.optimizer.param_groups[0]["lr"]))
        self.history["rows_dropped"].append(lost_rows)
        self.history["recordings_dropped"].append(lost_recordings)
        self.history["batches"].append(sum(cuts))
        self.history["calls"].append(cuts)
        self.history["time_scales_redrawn"].append(self.draws.redrawn - redrawn)

    def validated(self) -> Iterator[tuple[Rows, SetBatch]]:
        """The validation's training batches, its calls simulated from their own keys and starts, each call let go
        before the next is simulated."""
        starts = self.validation.starts()
        for rows, parts, keys in zip(self.validation.calls, self.validation.batches, self.validation.keys):
            call = self.simulated(rows, keys, starts)
            yield from zip(parts, cut_call(call, parts))
            del call

    @torch.no_grad()
    def validation_loss(self) -> float:
        """The mean loss over the validation's rows that hold a finite recording; infinite when none does."""
        self.encoder.eval()
        self.estimator.eval()
        total, read_rows, lost_rows, lost_recordings = 0.0, 0, 0, 0
        for rows, batch in self.validated():
            representation, some = self.encoder(batch, design_draws.tag_features(rows.designs, self.family))
            lost_recordings += sum(int((~group.finite).sum()) for group in batch.groups)
            read = int(some.sum())
            lost_rows += rows.count - read
            if read:
                loss = self.estimator.loss(rows.theta.to(self.card)[some], representation[some])
                total += float(loss.double().sum())
                read_rows += read
            del batch, representation, some
        self.validation_dropped = {"recordings": lost_recordings, "rows": lost_rows}
        return total / read_rows if read_rows else math.inf

    def elapsed(self) -> float:
        """The fit's time in every process that trained it, this one's counted from its start."""
        return self.wall_before + (time.monotonic() - self.started)

    def decide(self) -> None:
        """After a pass: the best state kept on an improvement, the rate halved, and the stop decided; the pass's line
        said."""
        loss = self.history["validation_loss"][-1]
        self.passes += 1
        if loss < self.best - self.recipe.min_delta:
            self.best, self.since_best, self.since_change = loss, 0, 0
            self.best_state = {"encoder": _state_of(self.encoder), "estimator": _state_of(self.estimator)}
        else:
            self.since_best, self.since_change = self.since_best + 1, self.since_change + 1
        elapsed = self.elapsed()
        history = self.history
        log.info(f"[sets] pass {self.passes}: training loss {history['training_loss'][-1]:.4f}, validation loss "
                 f"{loss:.4f}, the best {self.best:.4f}; learning rate {history['learning_rate'][-1]:.3g}; "
                 f"{len(history['calls'][-1]):,} calls of {history['batches'][-1]:,} batches, "
                 f"{history['rows_dropped'][-1]:,} rows and "
                 f"{history['recordings_dropped'][-1]:,} recordings left out, "
                 f"{history['time_scales_redrawn'][-1]:,} {self.redrawn_what} drawn again; {elapsed / 60:.1f} minutes "
                 f"in.")
        if self.since_best >= self.recipe.stop_after:
            self.stop = "patience"
        elif self.since_change >= self.recipe.halve_after:
            for group in self.optimizer.param_groups:
                group["lr"] *= 0.5
            self.halved, self.since_change = True, 0
        if self.stop is None and elapsed > self.recipe.wall_s:
            self.stop = "wall_clock"
            log.warning(f"[sets] the training stopped at its wall-clock cap of {self.recipe.wall_s:g} s, after "
                        f"{self.passes} passes and {elapsed / 60:.1f} minutes, before its patience ran out: it is cut "
                        f"short.")
        if self.stop is None and self.passes >= self.max_passes:
            self.stop = "max_passes"

    def take(self) -> tuple[dict, dict]:
        """The pass just ended, as its kept fit saves it, and the fit's start; says nothing."""
        best = None if self.best_state is None else {"loss": self.best, "state": self.best_state}
        snapshot = {"passes": self.passes, "summary": {name: list(values) for name, values in self.history.items()},
                    "encoder": _state_of(self.encoder), "estimator": _state_of(self.estimator),
                    "optimizer": self.optimizer.state_dict(), "best": best,
                    "counters": {"since_best": self.since_best, "since_change": self.since_change,
                                 "halvings": self.halvings, "halved": self.halved, "stop": self.stop},
                    "generators": self.generators(), "validation_dropped": dict(self.validation_dropped)}
        return snapshot, {"settings": self.settings, "network": self.network, "started": self.started_at}

    # ── the end ──
    def finish(self):
        """The best state put back, the range the training read kept as every pass widened it, and the element spread
        fitted on the validation set's element vectors (None, with a warning record, when it cannot be)."""
        if self.best_state is None:
            log.warning("[sets] no validation loss of the training was finite, so its last state is kept.")
        else:
            seen = self.encoder.seen_lo.clone(), self.encoder.seen_hi.clone()
            self.encoder.load_state_dict(self.best_state["encoder"])
            self.estimator.load_state_dict(self.best_state["estimator"])
            # Every recording the training read is one the posterior was trained on, the passes after the best one's
            # among them.
            self.encoder.seen_lo.copy_(seen[0])
            self.encoder.seen_hi.copy_(seen[1])
        self.encoder.eval()
        self.estimator.eval()
        parts = []
        with torch.no_grad():
            for rows, batch in self.validated():
                parts.append(set_records.element_rows(self.encoder, batch,
                                                      design_draws.tag_features(rows.designs, self.family)))
                # Let go before the next call is simulated.
                del batch
        try:
            return set_records.fit_element_spread(set_records.joined_rows(parts), self.encoder)
        except ValueError as error:
            log.warning(f"[sets] the element spread could not be fitted on the validation set's recordings ({error}); "
                        f"the posterior is written without it, and no recording is read against it.")
            return None

    def training_block(self, session, spread) -> dict:
        """How the training went, as the posterior's record holds it."""
        history, recipe = self.history, self.recipe
        return {"recipe": {"lr": recipe.lr, "clip": recipe.clip, "halve_after": recipe.halve_after,
                           "stop_after": recipe.stop_after, "min_delta": recipe.min_delta, "wall_s": recipe.wall_s},
                "seed": self.seed, "learned": self.learned, "passes": self.passes, "best_validation_loss": self.best,
                "stop": self.stop, "minutes": self.elapsed() / 60, "batch_frames": self.batch_frames,
                "call_frames": self.call_frames, "pass_rows": self.pass_rows, "validation_rows": self.validation_rows,
                "max_passes": self.max_passes, "batches": list(history["batches"]),
                "calls": [list(cut) for cut in history["calls"]],
                "dropped": {"recordings": list(history["recordings_dropped"]), "rows": list(history["rows_dropped"]),
                            "validation_recordings": self.validation_dropped["recordings"],
                            "validation_rows": self.validation_dropped["rows"]},
                ("time_scales_redrawn" if self.redrawn_what == "time scales" else "rows_redrawn"): {
                    "training": list(history["time_scales_redrawn"]), "validation": self.validation.redrawn},
                "losses": {"training": list(history["training_loss"]),
                           "validation": list(history["validation_loss"])},
                "pass_seconds": list(history["epoch_durations_sec"]),
                "lr_halvings": self.halvings, "trainable_parameters": sum(p.numel() for p in self.params),
                "spread": None if spread is None else {"distance_threshold": spread.distance_threshold,
                                                       "excursion_threshold": spread.excursion_threshold},
                "fit_id": session.id, "resumed_fit": bool(session.resumed), "fit_processes": session.processes}

    def release(self) -> None:
        if self.simulator is not None:
            self.simulator.statistics.drop()


@public_entry
def train_sets(cfg, prior, experiment, *, sets=None, learned: bool = True, seed: int,
               wall_s: "float | None" = None, pass_rows: "int | None" = None, validation_rows: "int | None" = None,
               batch_frames: "int | None" = None, call_frames: "int | None" = None, max_passes: "int | None" = None,
               device: str = "cuda", name: str = "", note: str = "", store=None, resume_fit: "str | None" = None,
               if_name_taken: str = "refuse") -> set_records.LoadedSetPosterior:
    """A set posterior of ``cfg``'s model on its box, trained from ``prior`` (a ``LoadedPrior``) on rows drawn from
    ``experiment``'s family (the module's account), reading the statistic sets ``sets`` (each a set's name and the
    numbers or groups chosen from it, None for the whole set; None for the generic set, and for an experiment of several
    variables the between set beside it, ``chosen_sets``) and, when ``learned``, the learned part; from ``seed``, on
    the card ``device``; a pass of ``pass_rows`` rows (32,768 when None), a validation of ``validation_rows`` (4,096),
    at most ``max_passes`` passes (1,000) and the wall-clock cap ``wall_s`` (21,600 s, six hours); a training batch of
    at most ``batch_frames`` frames and a simulation call of at most ``call_frames``, each measured when None, and a
    resume's read from its kept training. ``resume_fit`` names a kept set training to resume instead of starting one.
    The posterior is written to ``store`` (the process's store when None) under ``name``, with ``note``
    (``if_name_taken`` says what is done with a name another posterior takes meanwhile), and read back.

    Refused before anything is spent: a device that is not a card, under the device; a seed out of its range; a knob
    that is not a number of its kind, under its own key; a statistic set or a number of one this version does not know,
    or an empty choice of one, or a set of pairs chosen for an experiment of one variable, under the sets, and a choice
    with nothing to read, under the learned part; a model that is not one of one's own, under the model; an experiment
    of another model, a family too short for its readers or past the fine-step guard, one whose longest recording too
    few of the box's time scales let run inside the guard, and an experiment that cannot be written as its file, under
    the experiment; a box of other parameters than the model's, under the bounds; a prior of other parameters, under the
    prior; a name that is taken; and a kept training that is not there, cannot be resumed or was trained otherwise,
    under the kept training. Refused when the frames are measured, before any row is drawn to train on: a room the
    memory limit leaves that cannot hold a training batch of the family's longest row, under the device. A stop or a
    failure once a pass is kept leaves the kept training, which the exception carries as ``kept_fit``."""
    return trained_posterior(cfg, prior, experiment, sets=sets, learned=learned, seed=seed, wall_s=wall_s,
                             pass_rows=pass_rows, validation_rows=validation_rows, batch_frames=batch_frames,
                             call_frames=call_frames, max_passes=max_passes, device=device, name=name, note=note,
                             store=store, resume_fit=resume_fit, if_name_taken=if_name_taken)


def trained_posterior(cfg, prior, experiment, *, sets, learned: bool, seed: int, wall_s, pass_rows, validation_rows,
                      batch_frames, call_frames, max_passes, device: str, name: str, note: str, store,
                      resume_fit: "str | None", if_name_taken: str,
                      narrowing: "Narrowing | None" = None,
                      averaging: "Averaging | None" = None) -> set_records.LoadedSetPosterior:
    """``train_sets``' training, its checks, refusals and record as it says; given a narrowing round's ``narrowing``
    (core/SBI/set_rounds.py, which checks the round before it hands it here), the round's: its rows drawn from the
    prior restricted to the round's region at its design (``RowDraws``), its region's checks made in place of the
    family's (``_refuse_what_cannot_train``), its region in its kept training's identity by its digest and in the kept
    record whole, with the parent posterior and the observation among the kept record's parents, and its posterior
    written narrowed (``set_records.write_set_posterior``), its record holding the round's, the share of the prior the
    region keeps and the share of that inside the fine-step guard at its design. A kept narrowing round is resumed
    only as a round, and a kept training only as a training, each refused under the kept training otherwise. Given its
    place in an average, ``averaging`` (an ``Averaging``, core/SBI/set_average.py), the place's block is held under
    ``averaging`` in its kept training's record and in its posterior's; a kept training is resumed only in the place
    it was kept in, or in none when it was kept in none, refused under the kept training otherwise."""
    store = resolve_store(store)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"The set trainer simulates its rows and trains on the card alone; got the device {device!r}.",
                      field="device")
    seed = rng.require_seed(seed)
    knobs = resolved_knobs(wall_s=wall_s, pass_rows=pass_rows, validation_rows=validation_rows,
                           batch_frames=batch_frames, call_frames=call_frames, max_passes=max_passes)
    chosen = chosen_sets(sets, variables=len(experiment.channels))
    if not learned and not any(one.columns for one in chosen):
        raise Refusal("A choice with nothing to read: neither the learned part nor any statistic set's numbers.",
                      field="learned")
    spec = registry.get(cfg.model)
    grid, *clock_of = _refuse_what_cannot_train(cfg, prior, experiment, learned, spec,
                                                rows=knobs["pass_rows"] + knobs["validation_rows"],
                                                **({} if narrowing is None else {"narrowing": narrowing}))
    store.assert_name_free("posterior", name)
    check_if_name_taken(if_name_taken)
    region = None if narrowing is None else narrowing.region
    given = dict(sets=sets, learned=learned, seed=seed, wall_s=knobs["wall_s"], pass_rows=knobs["pass_rows"],
                 validation_rows=knobs["validation_rows"], max_passes=knobs["max_passes"],
                 **({} if region is None else {"region": region}))
    identity = fit_identity(cfg, prior, experiment, batch_frames=knobs["batch_frames"],
                            call_frames=knobs["call_frames"], **given)
    kept = None
    if resume_fit is not None:
        kept = set_fit_state.kept_set_fit(store, resume_fit)
        if (kept.region is None) != (region is None):
            said = ("it is a narrowing round's training, resumed as a round" if region is None else
                    "it is a training of the family, not a narrowing round's, resumed as a training")
            raise Refusal(f"The kept training {kept.id} cannot be resumed so: {said}.", field="resume_fit")
        if not kept.can_resume:
            raise Refusal(f"The kept training {kept.id} cannot be resumed: {kept.why_not}.", field="resume_fit")
        # A kept training of an average is resumed in its place alone, and one of its own as one of its own.
        held, placed = kept.config.get("averaging"), None if averaging is None else averaging.as_config()
        if held != placed:
            was = "a training of its own" if held is None else Averaging.from_config(held).said()
            now = "a training of its own" if averaging is None else averaging.said()
            raise Refusal(f"The kept training {kept.id} cannot be resumed so: it was kept as {was}, and is resumed as "
                          f"{now}.", field="resume_fit")
        # The frames it was trained in, measured or given, whatever the card's memory reads now.
        held = kept.identity.get("settings") or {}
        for knob in ("batch_frames", "call_frames"):
            if knobs[knob] is None and held.get(knob) is not None:
                knobs[knob] = int(held[knob])
        identity = fit_identity(cfg, prior, experiment, batch_frames=knobs["batch_frames"],
                                call_frames=knobs["call_frames"], **given)
        _refuse_a_changed_identity(kept, identity)
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and the set trainer simulates its rows on the card.",
                      field="device")
    if region is None:
        log.info(f"[sets] training a posterior of {cfg.model} on sets of recordings drawn from the family of the "
                 f"experiment '{experiment.name}': {knobs['pass_rows']:,} rows a pass, {knobs['validation_rows']:,} "
                 f"validation rows, at most {knobs['max_passes']:,} passes, seed {seed}"
                 + (f"; resuming the kept training {kept.id}." if kept is not None else "."))
    else:
        log.info(f"[sets] a narrowing round of the posterior {region.parent}: rows drawn inside its region, along "
                 f"{region.n_directions} of its principal axes at the level {region.level:g}, at the design of the "
                 f"observation {narrowing.observation}; {knobs['pass_rows']:,} rows a pass, "
                 f"{knobs['validation_rows']:,} validation rows, at most {knobs['max_passes']:,} passes and "
                 f"{knobs['wall_s'] / 60:g} minutes, seed {seed}"
                 + (f"; resuming the kept round {kept.id}." if kept is not None else "."))
    session = training = loaded = None
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    narrowed = {} if region is None else {"hpd_level": region.level, "n_directions": region.n_directions}
    placed = {} if averaging is None else {"averaging": averaging.as_config()}
    try:
        if kept is not None:
            session = set_fit_state.SetFitSession.reopen(store, kept, cfg=cfg)
            session.posterior_name = name
        else:
            config = {**mf.config_from_cfg(cfg), **{key: value for key, value in knobs.items()}, "seed": seed,
                      "learned": bool(learned), **narrowed, **placed}
            parents = {"prior": prior.id}
            fingerprints = {"gmm": prior.fingerprint}
            if narrowing is not None:
                parents.update(parent_posterior=region.parent, observation=narrowing.observation)
                fingerprints["x_obs"] = region.observation_digest
            session = set_fit_state.SetFitSession(
                store, identity={part: value for part, value in identity.items() if part != "settings"},
                region=None if region is None else region.as_body(), posterior_name=name, note=note, cfg=cfg,
                config=config, parents=parents, fingerprints=fingerprints)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        with rng.seeded(seed, card):
            training = _Training(cfg=cfg, prior=prior, experiment=experiment, chosen=chosen, learned=learned,
                                 seed=seed, knobs=knobs, grid=grid, clock_of=clock_of, spec=spec, card=card,
                                 **({} if narrowing is None else {"narrowing": narrowing}))
            training.prepare(identity["settings"], session.resume_pair if kept is not None else None,
                             session.identity.get("kernel") if kept is not None else None)
            if kept is None:
                # The kernels are known once the simulation call is built: recorded with the rest of the identity, which
                # the first pass's save writes.
                session.identity = {**session.identity, "kernel": training.kernels}
            training.run(session)
            spread = training.finish()
        session.finished()
        log.info(f"[sets] the training stopped ({training.stop}) after {training.passes} passes and "
                 f"{training.elapsed() / 60:.1f} minutes, its best validation loss {training.best:.4f}.")
        written = {}
        if narrowing is not None:
            kept_share, inside_guard = training.draws.region_shares(cfg.hw.device)
            written["narrowing"] = replace(narrowing, record={**narrowing.record, "prior_kept": kept_share,
                                                              "inside_guard": inside_guard})
        loaded = set_records.write_set_posterior(
            store, cfg, prior=prior, experiment=experiment, chosen=chosen, learned=learned, grid=grid,
            encoder=training.encoder, estimator=training.estimator, theta_mean=training.draws.theta_mean,
            theta_std=training.draws.theta_std, spread=spread, training=training.training_block(session, spread),
            name=name, note=note, if_name_taken=if_name_taken, log_prefix=session.log_before if session.resumed else "",
            config={**{key: value for key, value in training.settings.items() if key in knobs}, "seed": seed,
                    "learned": bool(learned), **narrowed, **placed}, **written)
    except fit_state.FitMismatch as error:
        reason = str(error).rstrip(".")
        session.mark_unresumable(reason)
        raise Refusal(f"The kept training {kept.id} cannot be resumed: {reason}.", field="resume_fit") from None
    except BaseException as error:
        if session is not None:
            session.stopped(error)
            note_kept = session.kept_note()
            if note_kept is not None:
                error.kept_fit = note_kept
        raise
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
        if training is not None:
            training.release()
    session.done(loaded.name or loaded.id)
    return loaded


# ── the timing of a short fit ────────────────────────────────────────────────────────────────────────────────────────
class _TimedTraining(_Training):
    """A set training timed and not trained on (``time_sets``): its preparation, the scaling's simulation within it,
    one pass and that pass's validation, each read off the clock once the card has finished what it was given."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.clock_started, self.scaling_seconds = time.perf_counter(), 0.0

    def _clock(self) -> float:
        torch.cuda.synchronize(self.card)
        return time.perf_counter()

    def fit_scaling(self) -> None:
        began = self._clock()
        super().fit_scaling()
        self.scaling_seconds = self._clock() - began

    def timed(self, settings: dict) -> dict:
        """The training prepared on ``settings``, then one pass and its validation run: what each took, in seconds, the
        preparation without the scaling's simulation; the frames a batch and a call held; what the pass and the
        validation read, left out and drew again; and their losses, as they came."""
        self.prepare(settings, None)
        prepared = self._clock()
        self.one_pass()
        passed = self._clock()
        validation = self.validation_loss()
        validated = self._clock()
        history = self.history
        return {"seconds": {"preparation": prepared - self.clock_started - self.scaling_seconds,
                            "scaling": self.scaling_seconds, "pass": passed - prepared,
                            "validation": validated - passed},
                "frames": {"batch": int(self.batch_frames), "call": int(self.call_frames)},
                "pass": {"rows": self.pass_rows, "calls": len(history["calls"][-1]), "batches": history["batches"][-1],
                         "rows_left_out": history["rows_dropped"][-1],
                         "recordings_left_out": history["recordings_dropped"][-1],
                         "time_scales_redrawn": history["time_scales_redrawn"][-1]},
                "validation": {"rows": self.validation_rows, "rows_left_out": self.validation_dropped["rows"],
                               "recordings_left_out": self.validation_dropped["recordings"],
                               "time_scales_redrawn": self.validation.redrawn},
                "losses": {"training": history["training_loss"][-1], "validation": validation}}


def timing_estimate(seconds: dict, losses: dict, *, wall_s: float, max_passes: int,
                    pass_rows: int) -> tuple[dict, dict]:
    """The length of the training a timing timed (``time_sets``), estimated from its ``seconds`` (``_TimedTraining``'s)
    up to its cap, and its ``losses`` as its record holds them. The training reads its clock after each pass, its
    preparation and the scaling's simulation counted, and stops once it is past ``wall_s``: the cap allows the passes
    up to the first that ends past it, and one at least. The training runs those or ``max_passes``, the fewer, and on a
    tie stops at the cap, which it reads first. ``minutes`` is the preparation, the scaling's simulation and each pass
    with its validation; ``rows_an_hour`` is ``pass_rows`` over a pass with its validation. A loss that is not finite,
    as when no row the pass read held a finite recording, is recorded as None, with a warning record."""
    base, per = seconds["preparation"] + seconds["scaling"], seconds["pass"] + seconds["validation"]
    allowed = 1 if base + per > wall_s else math.floor((wall_s - base) / per) + 1
    passes = min(max_passes, allowed)
    stop = "wall_clock" if allowed <= max_passes else "max_passes"
    recorded = {}
    for which, loss in losses.items():
        if math.isfinite(loss):
            recorded[which] = float(loss)
        else:
            recorded[which] = None
            log.warning(f"[sets] the timed pass's {which} loss is not finite, since no row it read held a finite "
                        f"recording: it is recorded as none.")
    estimate = {"wall_s": wall_s, "max_passes": max_passes, "passes_the_cap_allows": int(allowed),
                "passes": int(passes), "stop": stop, "minutes": (base + passes * per) / 60,
                "rows_an_hour": pass_rows * 3600 / per}
    return estimate, recorded


@public_entry
def time_sets(cfg, prior, experiment, *, sets=None, learned: bool = True, seed: int,
              wall_s: "float | None" = None, pass_rows: "int | None" = None, validation_rows: "int | None" = None,
              batch_frames: "int | None" = None, call_frames: "int | None" = None, max_passes: "int | None" = None,
              device: str = "cuda", name: str = "", note: str = "", store=None, if_name_taken: str = "refuse"):
    """The timing of a short set training (the module's account): the training ``train_sets`` would run on the same
    arguments prepared, the scaling's simulation within it, one pass and that pass's validation, each timed on the card
    ``device``, and the training's length estimated from them up to its cap (``timing_estimate``): the passes the
    wall-clock cap ``wall_s`` lets run, each read after a pass as the training reads it, and no more than
    ``max_passes``. No kept training and no posterior are written: the timing's record, of kind diagnostic, is written
    to ``store`` (the process's store when None) under ``name``, with ``note`` (``if_name_taken`` says what is done
    with a name another diagnostic takes meanwhile), and read back.

    The timed pass is the training's first, so its time holds what a first pass pays once (the card's first launches
    of each kind of work, and the memory it first takes), and an estimate built on it runs long by that much. Its
    minutes hold the preparation, the scaling's simulation and each pass with its validation; they leave out the save
    after each pass, the validation set simulated once more at the end for the element spread, and the posterior's
    write. A training whose patience runs out stops sooner.

    Refused before anything is spent, each under its own key, for what ``train_sets`` refuses before its spend but a
    kept training, which the timing takes none of, and for a name another diagnostic takes; and, as ``train_sets``
    refuses it, when the frames are measured: a room the memory limit leaves that cannot hold a training batch of the
    family's longest row, under the device."""
    store = resolve_store(store)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"The timing of a set training simulates its rows and trains on the card alone; got the device "
                      f"{device!r}.", field="device")
    seed = rng.require_seed(seed)
    knobs = resolved_knobs(wall_s=wall_s, pass_rows=pass_rows, validation_rows=validation_rows,
                           batch_frames=batch_frames, call_frames=call_frames, max_passes=max_passes)
    chosen = chosen_sets(sets, variables=len(experiment.channels))
    if not learned and not any(one.columns for one in chosen):
        raise Refusal("A choice with nothing to read: neither the learned part nor any statistic set's numbers.",
                      field="learned")
    spec = registry.get(cfg.model)
    grid, *clock_of = _refuse_what_cannot_train(cfg, prior, experiment, learned, spec,
                                                rows=knobs["pass_rows"] + knobs["validation_rows"])
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and the timing of a set training simulates its rows on "
                      "the card.", field="device")
    log.info(f"[sets] timing a training of {cfg.model} on sets of recordings drawn from the family of the experiment "
             f"'{experiment.name}': its preparation, one pass of {knobs['pass_rows']:,} rows and its validation of "
             f"{knobs['validation_rows']:,}, seed {seed}; nothing is kept but the timing's record.")
    settings = {"experiment": experiment.name, "sets": [[one.set.name, one.set.version, list(one.names)]
                                                        for one in chosen],
                "learned": bool(learned), "seed": seed, "wall_s": knobs["wall_s"], "pass_rows": knobs["pass_rows"],
                "validation_rows": knobs["validation_rows"], "max_passes": knobs["max_passes"]}
    training = None
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        with rng.seeded(seed, card):
            training = _TimedTraining(cfg=cfg, prior=prior, experiment=experiment, chosen=chosen, learned=learned,
                                      seed=seed, knobs=knobs, grid=grid, clock_of=clock_of, spec=spec, card=card)
            measured = training.timed(settings)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
        if training is not None:
            training.release()
    seconds = measured["seconds"]
    estimate, losses = timing_estimate(seconds, measured["losses"], wall_s=knobs["wall_s"],
                                       max_passes=knobs["max_passes"], pass_rows=knobs["pass_rows"])
    allowed, passes, stop = estimate["passes_the_cap_allows"], estimate["passes"], estimate["stop"]
    log.info(f"[sets] the preparation took {seconds['preparation']:.1f} s and the scaling's simulation "
             f"{seconds['scaling']:.1f} s; one pass {seconds['pass']:.1f} s and its validation "
             f"{seconds['validation']:.1f} s, {estimate['rows_an_hour']:,.0f} rows an hour; batches of "
             f"{measured['frames']['batch']:,} frames, calls of {measured['frames']['call']:,}.")
    log.info(f"[sets] the training would run {passes:,} passes, about {estimate['minutes']:.1f} minutes, and stop at "
             + ("its wall-clock cap" if stop == "wall_clock" else "its most passes")
             + f" ({allowed:,} passes the cap of {knobs['wall_s']:g} s allows, {knobs['max_passes']:,} the most); "
               f"sooner if its patience runs out, and later by the save after each pass, the validation set simulated "
               f"once more for the element spread and the posterior's write.")
    results = {"mode": "sets", "what": "set timing",
               "experiment": {"name": experiment.name,
                              "sha256": hashlib.sha256(experiments.experiment_text(experiment).encode("utf-8"))
                              .hexdigest()},
               "seed": seed, "seconds": dict(seconds), "frames": dict(measured["frames"]),
               "pass": dict(measured["pass"]), "validation": dict(measured["validation"]), "losses": losses,
               "estimate": estimate}
    settings = {**settings, "batch_frames": measured["frames"]["batch"], "call_frames": measured["frames"]["call"]}
    with store.create("diagnostic", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = {"prior": prior.id}
        w.config.update(settings)
        w.body = {"diagnostic": "sets", "variant": "timing", "settings": settings, "results": results}
    return store.load_diagnostic(w.id)


set_fit_state.remember_loaded(__name__)
