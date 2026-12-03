"""The hybrid representation's trainer: a posterior's flow, the hybrid network (core/SBI/hybrid.py) its embedding,
trained on a training's rows by a fixed recipe; its evaluation on held-out rows; and the step check.

THE FLOW AND ITS COORDINATES. sbi's neural spline flow (``FLOW``: 128 hidden features, 8 transforms, 10 bins), built by
``posterior_nn`` with the network as its embedding and no standardisation of its own, on the processor from the first
512 finite rows of the first pass, then moved to the device. It is trained on the parameters' coordinates as the caller
hands them (``Rows.theta``: the latent box coordinates, z-scored by constants the caller fixes), so that its log density
is a density in those coordinates; ``log_densities`` takes the z-scoring's log spread off, giving the density in the
coordinates before the z-scoring.

THE RECIPE (``Recipe``). Adam at a learning rate of 1e-3 over every parameter of the flow and the network (the network's
scaling is no parameter, and never moves). Each pass reads its rows in an order drawn anew, in batches of 2,048 rows,
each batch's gradients clipped to a norm of 5; after each pass, the mean loss over the validation's finite rows (a fixed
set). An improvement is a validation loss below the best one by more than ``min_delta`` (1e-4), and its state is kept.
After ``halve_after`` (5) passes without an improvement since the last improvement or the last halving, the learning
rate is halved, a halving counted once a pass has run at its rate (one made after the last pass is not); after
``stop_after`` (20) passes without one the training stops on its patience. It stops too after ``max_epochs`` (1,000)
passes, or on its wall-clock cap, ``wall_s`` (3,300 s), counted from the call's start, the making of fresh rows
included, and read after each pass, so that a training ends within a pass of it: a stop on the cap is said in a warning
record, a training cut short. At the end the best state is put back.

FRESH ROWS. A training's rows are a fixed set (``Rows``), read each pass in a new order, or a call that makes a pass's
rows, called once a pass with the pass's place, from 0 (a caller that fitted its scaling on the first pass's rows may
hand them back for place 0): a pass trains on its own rows alone, and the last pass's rows are let go before the next
pass's are asked for. A row that is not finite (a frame, its offset, its log scale, a number, or a coordinate) is
dropped from its pass and from the validation, and counted, a fixed set's once and fresh rows' every pass; a pass or
a validation with no finite row is refused.

SEEDS. Torch's and numpy's generators are seeded from the seed for the call (``core.rng.seeded``) and put back as they
were after it, and each pass's order is drawn from a generator of the training's own, seeded alike. A training repeats
itself from its seed, bit for bit on the processor, when its network was built alike: the network's own first weights
are drawn when it is built, by the caller. On the card a training does not repeat bit for bit.

THE EVALUATION (``evaluate``), on a test's finite rows: each row's held-out log density, less the z-scoring's log
spread; their mean, their median, and the mean's standard error over the test's batches (each batch's mean, the batch
being the unit of independence: its rows share a time scale); and, on every fifth finite row, the posterior's draws
(500 by default): each parameter's coverage at the levels 0.5, 0.8, 0.9 and 0.95, the share of rows whose truth lies
within the central interval of that mass (the share of draws below the truth within half the level of 0.5), the mean
of their distances from the levels, the least coverage at 0.9, and each parameter's narrowing, the draws' standard
deviation averaged over the rows (the z-scored coordinates' spread over the training rows being 1).

THE STEP CHECK (``step_check``). The same parameter rows simulated at the clock's step and at half of it, each read by
the trained network: a classifier two-sample test, a small network told to tell the two sets apart, trained on one half
of the rows and scored on the other, both ways, passes when its accuracy is within three binomial errors of chance
(0.5). Beside it, the mean log density of the same rows at each step.

Every knob is an argument; nothing here writes a file. Of the front ends, only the command line's ``sets`` family
(core/tool/sets.py) reaches this module, through the set trainer and the set records, which build their flow here; the
window does not yet.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from sbi.neural_nets import posterior_nn
from torch import nn

from core import rng
from core.SBI import hybrid
from core.SBI.reduced import Reduced

log = logging.getLogger(__name__)

#: The posterior's flow: sbi's neural spline flow, as ``posterior_nn`` takes it.
FLOW = dict(model="nsf", hidden_features=128, num_transforms=8, num_bins=10)
#: The masses whose central intervals the evaluation's coverage reads.
LEVELS = (0.5, 0.8, 0.9, 0.95)
# The training rows the flow is built on, of the first pass's finite rows.
_BUILD_ROWS = 512
# How the training's last record says each stop.
_STOPPED = {"patience": "stopped on its patience", "wall_clock": "stopped at its wall-clock cap",
            "max_epochs": "ran its most epochs"}
# The rows whose log densities are computed at once, and the calibration rows whose draws are.
_CHUNK = 1024
_DRAWN_ROWS = 50
# The step check's classifier: how it is trained.
_CLASSIFIER_HIDDEN = 64
_CLASSIFIER_EPOCHS = 200
_CLASSIFIER_BATCH = 256
_CLASSIFIER_LR = 1e-3


@dataclass(frozen=True)
class Recipe:
    """The training's recipe (the module's account): the learning rate, the batch's rows, the norm gradients are
    clipped to, the passes without an improvement after which the learning rate is halved and after which the training
    stops, the least improvement, the wall-clock cap in seconds, and the most passes."""
    lr: float = 1e-3
    batch: int = 2048
    clip: float = 5.0
    halve_after: int = 5
    stop_after: int = 20
    min_delta: float = 1e-4
    wall_s: float = 3300.0
    max_epochs: int = 1000


@dataclass(frozen=True, eq=False)
class Rows:
    """Rows the trainer reads: ``theta`` (rows, parameters) float32, each row's coordinates, z-scored by the caller, and
    ``reduced``, its recording (a ``Reduced``, core/SBI/reduced.py), in the same order. A ValueError for coordinates
    that are not one row for each recording."""
    theta: torch.Tensor
    reduced: Reduced

    def __post_init__(self):
        rows = self.reduced.traces.shape[0]
        if self.theta.dim() != 2 or self.theta.shape[0] != rows:
            raise ValueError(f"The coordinates are one row for each of the {rows:,} recordings, (rows, parameters); "
                             f"got {tuple(self.theta.shape)}.")


@dataclass(frozen=True, eq=False)
class Trained:
    """A trained posterior: ``estimator``, sbi's flow, its best state put back; ``embedding``, the network, the flow's
    own; and ``info``, how the training went: ``epochs``, the passes run; ``best_val``, the best validation loss
    (infinite when none was finite); ``minutes``, the call's time; ``stop``, ``"patience"``, ``"wall_clock"`` or
    ``"max_epochs"``; ``trainable_params``; ``lr_halvings``, the halvings of the learning rate a pass then ran at;
    ``dropped``, the rows that were not finite, every pass's and the validation's; and ``passes``, the passes of fresh
    rows made (0 for a fixed set)."""
    estimator: nn.Module
    embedding: nn.Module
    info: dict


def _finite(rows: Rows) -> torch.Tensor:
    """Whether each row is read: its recording finite, and its coordinates."""
    return rows.reduced.finite.to("cpu") & torch.isfinite(rows.theta).all(dim=1).to("cpu")


def _read(rows: Rows) -> torch.Tensor:
    """The places of the rows read."""
    return torch.nonzero(_finite(rows)).squeeze(1)


def _readable(rows: Rows, what: str) -> tuple[torch.Tensor, int]:
    """The places of the rows read, and how many were dropped; a ValueError, saying ``what``, when none is read."""
    read = _read(rows)
    if read.numel() == 0:
        raise ValueError(f"{what} holds no finite row among its {rows.theta.shape[0]:,}: nothing to read.")
    return read, rows.theta.shape[0] - read.numel()


def build_flow(embedding: nn.Module, theta: torch.Tensor, x: torch.Tensor, flow: dict, device) -> nn.Module:
    """The flow ``flow`` (as ``posterior_nn`` takes it), ``embedding`` its embedding and no standardisation of its own,
    built on the processor from the coordinates ``theta`` (rows, parameters) and the flat inputs ``x`` the embedding
    reads, one row for each, and moved to ``device``; the embedding is moved to the processor first."""
    embedding.cpu()
    build = posterior_nn(z_score_theta="none", z_score_x="none", embedding_net=embedding, **flow)
    return build(theta.to("cpu", torch.float32), x.to("cpu", torch.float32)).to(device)


def _one_pass(estimator: nn.Module, optimizer: torch.optim.Optimizer, rows: Rows, read: torch.Tensor, recipe: Recipe,
              generator: torch.Generator, device: torch.device) -> None:
    """One pass over the rows ``read`` of ``rows``, in an order drawn from ``generator``, a batch of the recipe's rows
    at a time, each batch's gradients clipped."""
    estimator.train()
    order = read[torch.randperm(read.numel(), generator=generator)]
    params = [p for group in optimizer.param_groups for p in group["params"]]
    for first in range(0, order.numel(), recipe.batch):
        index = order[first:first + recipe.batch]
        loss = estimator.loss(rows.theta[index].to(device, torch.float32),
                              hybrid.pack(rows.reduced, index, device)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, recipe.clip)
        optimizer.step()


@torch.no_grad()
def _validation_loss(estimator: nn.Module, rows: Rows, read: torch.Tensor, batch: int, device: torch.device) -> float:
    """The mean loss over the rows ``read`` of ``rows``, ``batch`` rows at a time."""
    estimator.eval()
    total = 0.0
    for first in range(0, read.numel(), batch):
        index = read[first:first + batch]
        loss = estimator.loss(rows.theta[index].to(device, torch.float32), hybrid.pack(rows.reduced, index, device))
        total += float(loss.double().sum())
    return total / read.numel()


def train(embedding: nn.Module, training: Rows | Callable[[int], Rows], validation: Rows, *, recipe: Recipe = Recipe(),
          seed: int, flow: dict = FLOW, device="cuda") -> Trained:
    """A posterior trained on ``training`` (a fixed set, or a call that makes each pass's rows), its validation loss
    read on ``validation``, by ``recipe``, from ``seed``, its flow ``flow`` with ``embedding`` its embedding, on
    ``device`` (the module's account). Returns the trained flow, its best state put back, the network, moved to
    ``device`` with it, and how the training went, ``info["dropped"]`` counting a fixed set's rows that are not finite
    once and fresh rows' every pass, beside the validation's. A ValueError for a training that is neither rows nor a
    call, and for a pass or a validation with no finite row."""
    started = time.perf_counter()
    device = torch.device(device)
    fresh = not isinstance(training, Rows)
    if fresh and not callable(training):
        raise ValueError(f"The training's rows are rows, or a call that makes a pass's rows from its place; got "
                         f"{type(training).__name__}.")
    held_out, dropped = _readable(validation, "The validation")
    with rng.seeded(seed, device):
        order = torch.Generator().manual_seed(int(seed))
        rows = training(0) if fresh else training
        read, lost = _readable(rows, "The first pass's rows" if fresh else "The training's rows")
        dropped += lost
        build_rows = read[:_BUILD_ROWS]
        estimator = build_flow(embedding, rows.theta[build_rows], hybrid.pack(rows.reduced, build_rows, "cpu"), flow,
                               device)
        params = [p for p in estimator.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=recipe.lr)
        best, best_state, stop = math.inf, None, "max_epochs"
        epochs, passes, since_best, since_change, halvings, halved = 0, int(fresh), 0, 0, 0, False
        while epochs < recipe.max_epochs:
            if fresh and epochs:
                # the last pass's rows let go first: the two passes would sit in pinned memory together
                rows = read = None
                rows = training(epochs)
                passes += 1
                read, lost = _readable(rows, f"Pass {epochs}'s rows")
                dropped += lost
            # a halving counts once a pass runs at the rate it set: one made after the last pass is never used
            halvings, halved = halvings + int(halved), False
            _one_pass(estimator, optimizer, rows, read, recipe, order, device)
            epochs += 1
            loss = _validation_loss(estimator, validation, held_out, recipe.batch, device)
            if loss < best - recipe.min_delta:
                best, since_best, since_change = loss, 0, 0
                best_state = {name: value.detach().clone() for name, value in estimator.state_dict().items()}
            else:
                since_best, since_change = since_best + 1, since_change + 1
            elapsed = time.perf_counter() - started
            log.info(f"Epoch {epochs}: validation loss {loss:.4f}, the best {best:.4f}; learning rate "
                     f"{optimizer.param_groups[0]['lr']:.3g}; {elapsed / 60:.1f} minutes in.")
            if since_best >= recipe.stop_after:
                stop = "patience"
                break
            if since_change >= recipe.halve_after:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                halved, since_change = True, 0
            if elapsed > recipe.wall_s:
                stop = "wall_clock"
                log.warning(f"The training stopped at its wall-clock cap of {recipe.wall_s:g} s, after {epochs} "
                            f"epochs and {elapsed / 60:.1f} minutes, before its patience ran out: it is cut short.")
                break
    if best_state is None:
        log.warning("No validation loss of the training was finite, so its last state is kept.")
    else:
        estimator.load_state_dict(best_state)
    estimator.eval()
    info = dict(epochs=epochs, best_val=best, minutes=(time.perf_counter() - started) / 60, stop=stop,
                trainable_params=sum(p.numel() for p in params), lr_halvings=halvings, dropped=dropped, passes=passes)
    log.info(f"The training {_STOPPED[stop]} after {epochs} epochs and {info['minutes']:.1f} minutes, its best "
             f"validation loss {best:.4f}.")
    return Trained(estimator=estimator, embedding=embedding, info=info)


# ── the evaluation ────────────────────────────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def log_densities(trained: Trained, rows: Rows, log_sd_sum: float) -> torch.Tensor:
    """Each row's log density under the trained flow, of its coordinates given its recording, less ``log_sd_sum``, the
    z-scoring's log spread (the sum of the logs of the standard deviations the coordinates were divided by):
    ``(rows,)`` float64 on the processor, in the rows' order, NaN for a row that is not read (not finite)."""
    estimator = trained.estimator
    device = hybrid.device_of(estimator)
    estimator.eval()
    read = _read(rows)
    out = torch.full((rows.theta.shape[0],), math.nan, dtype=torch.float64)
    for first in range(0, read.numel(), _CHUNK):
        index = read[first:first + _CHUNK]
        density = estimator.log_prob(rows.theta[index].to(device, torch.float32).unsqueeze(0),
                                     hybrid.pack(rows.reduced, index, device))[0]
        out[index] = density.to("cpu", torch.float64) - float(log_sd_sum)
    return out


@torch.no_grad()
def _draws(estimator: nn.Module, rows: Rows, index: torch.Tensor, n_samples: int, device: torch.device):
    """For each row of ``index``, ``n_samples`` draws of the posterior given its recording: the share of draws below the
    row's truth, and the draws' standard deviation, each (rows, parameters) float64 on the processor."""
    below, spread = [], []
    for first in range(0, index.numel(), _DRAWN_ROWS):
        chunk = index[first:first + _DRAWN_ROWS]
        drawn = estimator.sample((n_samples,), hybrid.pack(rows.reduced, chunk, device))     # (draws, rows, parameters)
        truth = rows.theta[chunk].to(device, torch.float32)
        below.append((drawn < truth.unsqueeze(0)).double().mean(dim=0).cpu())
        spread.append(drawn.std(dim=0).to("cpu", torch.float64))
    return torch.cat(below), torch.cat(spread)


def evaluate(trained: Trained, test: Rows, *, batch_ids, log_sd_sum: float, names: Sequence[str], cal_stride: int = 5,
             n_samples: int = 500, seed: int) -> dict:
    """The trained posterior judged on ``test``'s finite rows (the module's account): ``batch_ids`` (rows,) is each
    test row's batch, ``log_sd_sum`` the z-scoring's log spread, ``names`` the parameters', every ``cal_stride``-th
    finite row is calibrated from ``n_samples`` draws, drawn from ``seed``. Returns ``logp_mean``, ``logp_se_batches``,
    ``logp_median`` (torch's: the lower of two middle values), ``n_test`` (the finite rows), ``coverage`` (each level, as
    text, to each parameter's coverage), ``coverage_abs_error_mean``, ``coverage90_min``, ``narrowing`` (each
    parameter's) and ``log_densities``, every test row's held-out log density in the rows' order, NaN for a row not
    read. A ValueError for names or batch ids that do not fit the rows, and for a test with no finite row."""
    rows, dims = test.theta.shape
    names = list(names)
    if len(names) != dims:
        raise ValueError(f"The test's coordinates hold {dims} parameters; {len(names)} names were given: {names}.")
    batch_ids = torch.as_tensor(batch_ids).to("cpu")
    if tuple(batch_ids.shape) != (rows,):
        raise ValueError(f"The batch ids are one for each of the {rows:,} test rows; got {tuple(batch_ids.shape)}.")
    read, _lost = _readable(test, "The test")
    per_row = log_densities(trained, test, log_sd_sum)
    density = per_row[read]
    inverse = torch.unique(batch_ids[read], return_inverse=True)[1]
    batches = int(inverse.max()) + 1
    means = (torch.zeros(batches, dtype=torch.float64).index_add_(0, inverse, density)
             / torch.bincount(inverse, minlength=batches))
    error = float(means.std() / math.sqrt(batches)) if batches > 1 else math.nan
    device = hybrid.device_of(trained.estimator)
    with rng.seeded(seed, device):
        below, spread = _draws(trained.estimator, test, read[::cal_stride], n_samples, device)
    cover = {level: ((below - 0.5).abs() <= level / 2).double().mean(dim=0) for level in LEVELS}
    return {
        "logp_mean": float(density.mean()),
        "logp_se_batches": error,
        "logp_median": float(density.median()),
        "n_test": int(read.numel()),
        "coverage": {str(level): dict(zip(names, map(float, values))) for level, values in cover.items()},
        "coverage_abs_error_mean": float(torch.stack([(values - level).abs() for level, values in cover.items()]).mean()),
        "coverage90_min": float(cover[0.9].min()),
        "narrowing": dict(zip(names, map(float, spread.mean(dim=0)))),
        "log_densities": per_row,
    }


# ── the step check ────────────────────────────────────────────────────────────────────────────────────────────────────
def _told_apart(step: torch.Tensor, half: torch.Tensor, fit: torch.Tensor, scored: torch.Tensor,
                generator: torch.Generator) -> int:
    """How many representations of the rows ``scored``, at the step and at half of it, a classifier trained on the rows
    ``fit`` tells right: Linear(width, 64), ReLU, Linear(64, 64), ReLU, Linear(64, 1), on representations standardised
    by the fitted rows' mean and standard deviation, trained by Adam on the logistic loss for a fixed number of passes,
    in batches drawn from ``generator``; a representation is said to be at half the step when its logit is above 0."""
    x = torch.cat([step[fit], half[fit]])
    said_half = torch.cat([torch.zeros(fit.numel()), torch.ones(fit.numel())])
    mean, std = x.mean(dim=0), x.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x = (x - mean) / std
    width = x.shape[1]
    classifier = nn.Sequential(nn.Linear(width, _CLASSIFIER_HIDDEN), nn.ReLU(),
                               nn.Linear(_CLASSIFIER_HIDDEN, _CLASSIFIER_HIDDEN), nn.ReLU(),
                               nn.Linear(_CLASSIFIER_HIDDEN, 1))
    optimizer = torch.optim.Adam(classifier.parameters(), lr=_CLASSIFIER_LR)
    for _ in range(_CLASSIFIER_EPOCHS):
        order = torch.randperm(x.shape[0], generator=generator)
        for first in range(0, order.numel(), _CLASSIFIER_BATCH):
            index = order[first:first + _CLASSIFIER_BATCH]
            loss = F.binary_cross_entropy_with_logits(classifier(x[index])[:, 0], said_half[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        logits = classifier((torch.cat([step[scored], half[scored]]) - mean) / std)[:, 0]
    truth = torch.cat([torch.zeros(scored.numel(), dtype=torch.bool), torch.ones(scored.numel(), dtype=torch.bool)])
    return int(((logits > 0) == truth).sum())


def step_check(trained: Trained, at_step: Rows, at_half: Rows, *, seed: int) -> dict:
    """The step check (the module's account) of the same parameter rows simulated at the clock's step, ``at_step``, and
    at half of it, ``at_half``, paired by place, on the rows finite in both, each read by the trained network: the rows
    split in two halves at random, a classifier trained on each half and scored on the other, from ``seed``, on the
    processor. Returns ``accuracy``, the share of the ``n`` scored representations told right (each row's at each
    step, scored once); ``se``, the binomial error at chance, ``sqrt(0.25 / n)``; ``passed``, whether the accuracy is
    at most 0.5 + 3 ``se``; and ``logp_at_step`` and ``logp_at_half``, the mean log density of the rows' coordinates at
    each step, in the trainer's coordinates (the z-scoring's log spread, common to both, not taken off). A ValueError
    for sets of different sizes, or with fewer than two rows finite in both."""
    rows = at_step.theta.shape[0]
    if at_half.theta.shape[0] != rows:
        raise ValueError(f"The step check reads the same parameter rows at both steps; got {rows:,} rows at the step "
                         f"and {at_half.theta.shape[0]:,} at half of it.")
    paired = torch.nonzero(_finite(at_step) & _finite(at_half)).squeeze(1)
    if paired.numel() < 2:
        raise ValueError(f"The step check needs at least two rows finite at both steps; {paired.numel()} are.")
    step = hybrid.representations(trained.embedding, at_step.reduced, paired).float()
    half = hybrid.representations(trained.embedding, at_half.reduced, paired).float()
    processor = torch.device("cpu")
    with rng.seeded(seed, processor):
        generator = torch.Generator().manual_seed(int(seed))
        order = torch.randperm(paired.numel(), generator=generator)
        first, second = order[:paired.numel() // 2], order[paired.numel() // 2:]
        right = _told_apart(step, half, first, second, generator) + _told_apart(step, half, second, first, generator)
    n = 2 * paired.numel()
    accuracy, se = right / n, math.sqrt(0.25 / n)
    return {"accuracy": accuracy, "n": n, "se": se, "passed": accuracy <= 0.5 + 3 * se,
            "logp_at_step": float(log_densities(trained, at_step, 0.0)[paired].mean()),
            "logp_at_half": float(log_densities(trained, at_half, 0.0)[paired].mean())}
