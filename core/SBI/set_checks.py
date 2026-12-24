"""Two checks of a set posterior (core/SBI/set_records.py), each written as a record of kind ``diagnostic``: the step
check, whether the posterior reads observations simulated at half the step as it reads them at the step; and the use of
each part of the input, how far the posterior's loss rises when each part its encoder reads is replaced by its mean.

THE STEP CHECK (``step_check_sets``). Observations are drawn at a design as the calibration draws its own
(``set_calibration.drawn_observations``, the check's name ``"step"``), each recording keeping the variables named, every
variable the posterior was trained on when none is (a narrowed posterior's round's), and hiding the others: the same
truths, the same design, the same keys and the same starts for both steps, each time scale drawn inside the simulator's
fine-step guard at half the step, so that every truth runs at both; the record counts the time scales drawn again past
the guard at half the step (``time_scales_redrawn``) and, beside them, how many of those the guard at the step would
have drawn again too (``time_scales_redrawn_at_the_step``), the rest drawn again for half the step alone. They are
simulated at half the step (a step divisor of ``set_calibration.HALF_STEP``) and then at the step
(``set_calibration.simulated_at``), each read by the posterior's encoder (``set_calibration.read_observations``) and let
go before the next. An observation none of whose recordings is finite at one step or both is left out of both readings,
and counted. Two readings follow, over the observations read:
    * a classifier of its own (``told_apart``) on the two representations of each observation: is it told which step
      a representation was simulated at? A pair whose representations are not all finite is left out of it and
      counted; with fewer than ``FEWEST_PAIRS`` pairs it is not trained, and the record says None;
    * each observation's log density of its truth given its representation, at half the step less at the step, each
      observation its own truth and time scale (``paired_difference``): the mean of the differences and its standard
      error, and whether the mean lies beyond ``ERRORS`` of them. A difference whose log densities are not both finite
      is left out of it and counted.
Neither is a verdict of the posterior: the record says what each found.

THE CLASSIFIER (``told_apart``). The pairs are split in two halves at random; a classifier is trained on each half and
scored on the other, both ways, so that every pair is scored once and the scored representations are twice the pairs.
On its half, a tenth of the pairs (``HELD_OUT``, one at least) is held out and the rest fitted: Linear(width, 64), ReLU,
Linear(64, 64), ReLU, Linear(64, 1), on the representations standardised by the fitted ones' mean and standard
deviation (a deviation of 0 read as 1), trained by Adam at ``LEARNING_RATE`` on the logistic loss in batches of
``BATCH`` drawn afresh each epoch, its held-out loss read after each epoch: it stops when that loss has not improved for
``PATIENCE`` epochs, or after ``MOST_EPOCHS``, and the weights of its best epoch are kept. A representation is said to
be at half the step when its logit is above 0. Its accuracy, the share of the scored representations told right, is past
chance when it exceeds ``0.5 + ERRORS * sqrt(0.25 / scored)``. It runs on the processor, its draws and its first
weights from its own seed (``set_calibration.check_seed`` of ``"step classifier"``), torch's processor generator left
as it was.

THE USE OF EACH PART (``input_use_sets``). Two draws of rows of the posterior's family, each drawn as the trainer draws
its validation (``set_training.Validation.drawn``: its rows, its calls, each call's keys and the seed of its starts'
generator) from the check's generator (the check's name ``"input use"``), torch's generators seeded from the check's
seed: the held-out rows, then the rows standing in for the training's, each row keeping the variables its draw keeps
as a training's rows keep them, so that no subset of the variables is named. Each is simulated call by call as the trainer
simulates its validation, the card's cached memory let go before each call, and read a training batch at a time. Each
part the encoder reads (``parts_read``, of ``SetEncoder.parts``: the learned part's response, drive and spectrogram,
each chosen set's numbers, the offset and the log scale, the tag and the length; for a posterior of several variables,
each variable's whole, ``variable:<name>``, beside the parts of its own and each pair's) has its mean taken over every
recording of the stand-in rows that reads it (``SetEncoder.part_sums``), spontaneous recordings among them, a column no
recording reads held at 0. Then each held-out row is read as it is and with each part in turn replaced by its mean,
where it is read (``SetEncoder.forward``'s ``replaced``); its loss, the negative log density of its truth given its
representation, is read each time. For each part: the rise of the held-out loss, the mean over the rows of the loss with
the part replaced less the loss as it is, and its standard error over the rows (``paired_difference``), a row either of
whose losses is not finite left out and counted. A row none of whose recordings is finite is left out of every reading,
and counted. The rises are reported, not judged. An averaged posterior (core/SBI/set_average.py) is read member by
member, since the input use measures what one network reads: the rows are drawn and simulated once, and each batch is
read by each member in turn, its means its own sums over the stand-in rows, the held-out rows' truths put in its own
coordinates (z-scored by its own mean and spread, as its flow was trained; the first member's are the average's own),
and its loss and its rises read on its own losses. The record of one training holds its loss and its parts' rises; an
average's holds, under ``members``, each member's place (from 1), its id, its loss and its parts' rises, in the
average's order, and no loss of its own; the rows read are those the first member's encoder reads. The step check
reads an average as it reads any set posterior.

THE RECORDS. Kind ``diagnostic``, its parents the posterior and the prior it was trained from. The store fixes a
diagnostic's body (core/artifacts/manifest.py): ``diagnostic`` is ``"sets"``, ``variant`` ``"step"`` or
``"input use"``, ``settings`` the settings it ran with (copied into the record's configuration), and ``results`` what
it found, ``mode`` ``"sets"`` and ``what`` ``"set step"`` or ``"set input use"`` among them; ``results.json`` is a copy
of the results. A number that is not finite is recorded as None. A seed of None draws one and records it.

A NARROWED POSTERIOR (core/SBI/set_rounds.py). Both checks draw as the calibration draws, so a narrowed posterior's
truths and rows are drawn inside its region at its round's design and with its round's variables
(``set_calibration.row_draws``): the step check's at both steps, at the design its round was trained at alone, another
refused under the design; the input use's held-out and stand-in rows at its round's design, none drawn, the parts of a
variable its round hid in every row left out of those whose use is read. Their results hold, under ``accepted``, the
consents it was read under, and count the rows drawn again whole past the guard as ``rows_redrawn`` (the step check's
beside them as ``rows_redrawn_at_the_step``) where an amortized posterior's count its time scales drawn again as
``time_scales_redrawn`` (``set_calibration.redrawn_key``). A region its truths or rows cannot be
drawn inside is refused under the posterior (``set_calibration.drawn_inside``).

Every knob is an argument; the store's records are the only files written. The command line's ``sets step`` and
``sets input-use`` (core/tool/sets.py) reach this module, and so does the window's Checks step.
"""
from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from core import experiments, registry, rng
from core.artifacts.store import check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager
from core.refusals import Refusal, default_clause, default_text, require_at_least
from core.runs import public_entry
from core.SBI import design_draws, hybrid, set_calibration, set_inference, set_records, set_training
from core.SBI.set_simulation import GROUP_FIELDS, SetBatch, SetGroup, SetSimulator

log = logging.getLogger(__name__)

#: The observations a step check simulates, and the rows each draw of an input use holds, when no number is given.
OBSERVATIONS = 2000
ROWS = 8192
#: The checks' names, which their generators are drawn from (``set_calibration.check_seed``); the step check's
#: classifier draws from a name of its own.
STEP = "step"
INPUT_USE = "input use"
CLASSIFIER = "step classifier"
#: The errors past which the classifier is past chance and a paired difference is beyond its error.
ERRORS = 3
#: The classifier: its hidden width, the representations a step of it reads, its learning rate, the epochs its held-out
#: loss may go without improving before it stops, its most epochs, and the share of its half held out.
HIDDEN = 64
BATCH = 256
LEARNING_RATE = 1e-3
PATIENCE = 5
MOST_EPOCHS = 200
HELD_OUT = 0.1
#: The fewest pairs the classifier reads: two a half, one of each held out and one fitted.
FEWEST_PAIRS = 4
#: The fewest rows an input use reads: a standard error is taken over two at least.
FEWEST_ROWS = 2
#: The rows whose log densities are read at once.
_DENSITY_ROWS = 4096


# ── the classifier ───────────────────────────────────────────────────────────────────────────────────────────────────
def _one_way(step: torch.Tensor, half: torch.Tensor, fit: torch.Tensor, scored: torch.Tensor,
             generator: torch.Generator) -> dict:
    """The classifier trained on the pairs ``fit`` of ``step`` and ``half``, a tenth of them held out, and scored on
    the pairs ``scored`` (the module's account): how it went and how many scored representations it told right."""
    held = max(1, round(HELD_OUT * int(fit.numel())))
    shuffled = fit[torch.randperm(int(fit.numel()), generator=generator)]
    held_out, fitted = shuffled[:held], shuffled[held:]
    x = torch.cat([step[fitted], half[fitted]])
    said_half = torch.cat([torch.zeros(int(fitted.numel())), torch.ones(int(fitted.numel()))])
    mean, std = x.mean(dim=0), x.std(dim=0)
    std = torch.where(std > 0, std, torch.ones_like(std))
    x = (x - mean) / std
    x_held = (torch.cat([step[held_out], half[held_out]]) - mean) / std
    held_half = torch.cat([torch.zeros(held), torch.ones(held)])
    classifier = nn.Sequential(nn.Linear(int(x.shape[1]), HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                               nn.Linear(HIDDEN, 1))
    optimizer = torch.optim.Adam(classifier.parameters(), lr=LEARNING_RATE)
    best, best_state, best_epoch, since, stopped, epoch = math.inf, None, 0, 0, "most epochs", 0
    for epoch in range(1, MOST_EPOCHS + 1):
        order = torch.randperm(int(x.shape[0]), generator=generator)
        for first in range(0, int(order.numel()), BATCH):
            index = order[first:first + BATCH]
            loss = F.binary_cross_entropy_with_logits(classifier(x[index])[:, 0], said_half[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            held_loss = float(F.binary_cross_entropy_with_logits(classifier(x_held)[:, 0], held_half))
        if held_loss < best:
            best, best_epoch, since = held_loss, epoch, 0
            best_state = {key: value.detach().clone() for key, value in classifier.state_dict().items()}
        else:
            since += 1
            if since >= PATIENCE:
                stopped = "patience"
                break
    if best_state is not None:
        classifier.load_state_dict(best_state)
    with torch.no_grad():
        logits = classifier((torch.cat([step[scored], half[scored]]) - mean) / std)[:, 0]
    truth = torch.cat([torch.zeros(int(scored.numel()), dtype=torch.bool),
                       torch.ones(int(scored.numel()), dtype=torch.bool)])
    return {"fitted": int(fitted.numel()), "held_out": held, "scored": 2 * int(scored.numel()),
            "right": int(((logits > 0) == truth).sum()), "epochs": epoch, "best_epoch": best_epoch,
            "held_out_loss": best if math.isfinite(best) else None, "stopped": stopped}


def told_apart(step: torch.Tensor, half: torch.Tensor, *, seed: int) -> dict:
    """The classifier's reading of ``step`` and ``half``, (pairs, width) each, the representations of the same
    observations at the step and at half of it, a pair a row (the module's account), from the seed ``seed``: the pairs
    read and those left out, a representation not finite; the scored representations, those told right and their
    share, the accuracy; the line it is past chance above, and whether it is; and each way, its pairs fitted and held
    out, its representations scored and told right, its epochs, its best epoch and held-out loss and how it stopped. A
    ValueError for representations of two shapes, or fewer than ``FEWEST_PAIRS`` pairs finite."""
    step = step.detach().to("cpu", torch.float32)
    half = half.detach().to("cpu", torch.float32)
    if step.dim() != 2 or step.shape != half.shape:
        raise ValueError(f"The classifier reads two sets of representations of one shape, (pairs, width); got "
                         f"{tuple(step.shape)} and {tuple(half.shape)}.")
    kept = torch.isfinite(step).all(dim=1) & torch.isfinite(half).all(dim=1)
    pairs = int(kept.sum())
    if pairs < FEWEST_PAIRS:
        raise ValueError(f"The classifier reads {FEWEST_PAIRS} pairs at least, two a half; {pairs} are finite.")
    step, half = step[kept], half[kept]
    processor = torch.device("cpu")
    with rng.seeded(int(seed), processor):
        generator = torch.Generator().manual_seed(int(seed))
        order = torch.randperm(pairs, generator=generator)
        first, second = order[:pairs // 2], order[pairs // 2:]
        ways = [_one_way(step, half, first, second, generator), _one_way(step, half, second, first, generator)]
    scored = 2 * pairs
    right = sum(way["right"] for way in ways)
    accuracy = right / scored
    line = 0.5 + ERRORS * math.sqrt(0.25 / scored)
    return {"pairs": pairs, "left_out": int((~kept).sum()), "scored": scored, "right": right, "accuracy": accuracy,
            "line": line, "past_chance": bool(accuracy > line), "ways": ways}


# ── the paired difference ────────────────────────────────────────────────────────────────────────────────────────────
def paired_difference(first: torch.Tensor, second: torch.Tensor) -> dict:
    """``second`` less ``first``, a reading of each observation (the module's account), over the observations both of
    whose readings are finite: their count and the count left out; the differences' mean; its standard error, their
    standard deviation over the square root of their count (None for fewer than two); the mean in those errors (None
    for an error of 0 or none); and whether the mean lies beyond ``ERRORS`` of them (None with no error). A ValueError
    for readings of two counts."""
    first = torch.as_tensor(first).detach().to("cpu", torch.float64).reshape(-1)
    second = torch.as_tensor(second).detach().to("cpu", torch.float64).reshape(-1)
    if first.shape != second.shape:
        raise ValueError(f"A paired difference reads one reading of each observation twice; got {first.numel()} and "
                         f"{second.numel()}.")
    finite = torch.isfinite(first) & torch.isfinite(second)
    differences = (second - first)[finite]
    n = int(differences.numel())
    mean = float(differences.mean()) if n else None
    error = float(differences.std() / math.sqrt(n)) if n >= 2 else None
    return {"observations": n, "left_out": int((~finite).sum()), "mean": mean, "standard_error": error,
            "errors": mean / error if error else None,
            "beyond": None if error is None else bool(abs(mean) > ERRORS * error)}


# ── what both checks share ───────────────────────────────────────────────────────────────────────────────────────────
def _at_least(key: str, value, minimum: int, default: int) -> int:
    """``value`` refused under ``key`` below ``minimum`` as ``require_at_least`` refuses it, with this check's own
    default."""
    try:
        return require_at_least(key, value, minimum)
    except Refusal as error:
        said, clause = str(error), default_clause(key)
        if clause and said.endswith(clause + "."):
            said = said[:-len(clause) - 1] + default_text(str(default)) + "."
        raise Refusal(said, field=key) from None


def _card(device, check: str) -> torch.device:
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"{check} of a set posterior simulates on the card alone; got the device {device!r}.",
                      field="device")
    return card


def _prior(store, cfg, posterior):
    """The prior the posterior was trained from; one that cannot be read refused under the posterior."""
    label = posterior.name or posterior.id
    reference = posterior.manifest.parents.get("prior")
    try:
        return set_records.load_training_prior(store, cfg, reference)
    except Refusal as error:
        raise Refusal(f"The posterior '{label}' was trained from the prior {reference!r}, which cannot be read: "
                      f"{str(error).rstrip('.')}.", field="posterior") from None


def _card_there(check: str) -> None:
    if not torch.cuda.is_available():
        raise Refusal(f"No card is available to this process, and {check} of a set posterior simulates on the card.",
                      field="device")


def _plain(value):
    """``value`` with every number that is not finite read as None, as a record carries it."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _written(store, cfg, posterior, prior, *, variant: str, settings: dict, results: dict, name: str, note: str,
             if_name_taken: str):
    """The record of kind diagnostic (the module's account), read back."""
    with store.create("diagnostic", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = {"posterior": posterior.id, "prior": prior.id}
        w.config.update(settings)
        w.body = {"diagnostic": "sets", "variant": variant, "settings": settings, "results": results}
    return store.load_diagnostic(w.id)


@torch.no_grad()
def _log_densities(posterior, theta: torch.Tensor, representation: torch.Tensor) -> torch.Tensor:
    """Each row's log density of its truth ``theta`` given its ``representation`` under the posterior's flow, in the
    coordinates it was trained in: (rows,) float64 on the processor."""
    estimator = posterior.estimator
    theta = theta.to(representation.device, torch.float32)
    parts = [-estimator.loss(theta[first:first + _DENSITY_ROWS], representation[first:first + _DENSITY_ROWS])
             for first in range(0, int(theta.shape[0]), _DENSITY_ROWS)]
    return torch.cat(parts).to("cpu", torch.float64) if parts else torch.empty(0, dtype=torch.float64)


def _moved(batch: SetBatch, device) -> SetBatch:
    groups = tuple(SetGroup(frames=group.frames, **{name: getattr(group, name).to(device) for name in GROUP_FIELDS})
                   for group in batch.groups)
    return SetBatch(groups=groups, designs=batch.designs, rows=batch.rows)


def _not_finite(batch: SetBatch) -> int:
    return sum(int((~group.finite).sum()) for group in batch.groups)


# ── the step check ───────────────────────────────────────────────────────────────────────────────────────────────────
@public_entry
def step_check_sets(cfg, posterior, design, *, variables=None, observations: int = OBSERVATIONS,
                    seed: "int | None" = None, device="cuda", name: str = "", note: str = "", store=None,
                    if_name_taken: str = "refuse"):
    """The step check of the set posterior ``posterior`` (a ``LoadedSetPosterior``) at the design the experiment
    ``design`` gives (the module's account), each recording keeping the variables ``variables`` names (for None every
    variable the posterior was trained on, or a narrowed posterior's round's) and hiding the others, as a calibration
    at that subset keeps them:
    ``observations`` observations simulated on the card ``device`` at half the step and at the step from the seed
    ``seed`` (one drawn and recorded when None). The record is written to ``store`` (the process's store when None)
    under ``name``, with ``note`` (``if_name_taken`` says what is done with a name another diagnostic takes meanwhile),
    and read back; its settings hold the variables read, in the channels' order.

    Refused before anything is drawn: fewer than ``FEWEST_PAIRS`` observations, under the observations; a device that
    is not a card, under the device; a seed out of its range; a name that is taken; a design the posterior cannot be
    checked at, or that cannot be written as its file, under the design, and a model that is not one of one's own,
    under the model; the variables as an inference refuses them, under the variables and the variables drawn; a prior
    the posterior was trained from that cannot be read, under the posterior; and no card available, under the
    device."""
    store = resolve_store(store)
    count = _at_least("observations", observations, FEWEST_PAIRS, OBSERVATIONS)
    card = _card(device, "A step check")
    drawn_seed = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn_seed else seed)
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    variables = set_inference.variables_asked(posterior, variables)
    designs = set_calibration.design_of(cfg, posterior, design, variables=variables)
    subset = experiments.subset_of(design, variables)
    held_design = set_calibration.design_record(design)
    prior = _prior(store, cfg, posterior)
    _card_there("a step check")
    label = posterior.name or posterior.id
    log.info(f"[sets] the step check of the posterior '{label}' at the design '{design.name}'"
             + (f", reading {', '.join(subset)}" if len(design.channels) > 1 else "") + f": {count:,} observations "
             f"simulated at half the step and at the step, seed {seed}" + (" (drawn)." if drawn_seed else "."))
    training = posterior.manifest.body["training"]
    drawn = set_calibration.drawn_observations(cfg, posterior, prior, designs, count=count, name=STEP, seed=seed,
                                               device=card, step_divisor=set_calibration.HALF_STEP)
    read = {}
    for divisor in (set_calibration.HALF_STEP, 1):
        simulated = set_calibration.simulated_at(cfg, posterior, drawn, device=card, step_divisor=divisor)
        representation, _readings = set_calibration.read_observations(posterior, simulated,
                                                                      batch_frames=int(training["batch_frames"]))
        read[divisor] = (representation.detach().to("cpu", torch.float32),
                         _log_densities(posterior, simulated.rows.theta, representation),
                         simulated.readable.clone(), _not_finite(simulated.batch))
        del simulated, representation
    half, half_density, half_readable, half_lost = read[set_calibration.HALF_STEP]
    step, step_density, step_readable, step_lost = read[1]
    both = step_readable & half_readable
    n_read = int(both.sum())
    log.info(f"[sets] {n_read:,} of the {count:,} observations read at both steps"
             + (f"; {count - n_read:,} left out, none of their recordings finite at one step or both."
                if count > n_read else "."))
    finite_pairs = int((torch.isfinite(step[both]).all(dim=1) & torch.isfinite(half[both]).all(dim=1)).sum())
    told = None
    if finite_pairs >= FEWEST_PAIRS:
        told = told_apart(step[both], half[both], seed=set_calibration.check_seed(CLASSIFIER, seed))
        log.info(f"[sets] the classifier told {told['right']:,} of {told['scored']:,} representations right "
                 f"({told['accuracy']:.3f}); past chance above {told['line']:.3f}: "
                 + ("past chance." if told["past_chance"] else "at chance."))
    else:
        log.warning(f"[sets] the classifier reads {FEWEST_PAIRS} observations at least whose representations are "
                    f"finite at both steps; {finite_pairs} are, and it was not trained.")
    difference = paired_difference(step_density[both], half_density[both])
    if difference["mean"] is not None:
        error = "-" if difference["standard_error"] is None else f"{difference['standard_error']:.4f}"
        log.info(f"[sets] the log density of each truth at half the step less at the step: "
                 f"{difference['mean']:+.4f} (standard error {error}) over {difference['observations']:,} "
                 f"observations" + ("; beyond three standard errors." if difference["beyond"] else "."))
    settings = {"design": design.name, "observations": count, "seed": seed, "variables": list(subset)}
    redrawn = set_calibration.redrawn_key(posterior)
    results = _plain({"mode": "sets", "what": "set step", "design": held_design,
                      "seed": seed, "step_divisor": set_calibration.HALF_STEP,
                      "observations": {"simulated": count, "read": n_read, "left_out": count - n_read,
                                       redrawn: int(drawn.redrawn),
                                       f"{redrawn}_at_the_step": int(drawn.past_at_the_step)},
                      "recordings_not_finite": {"step": step_lost, "half": half_lost},
                      "classifier": told, "log_density": difference})
    if set_inference.narrowed_region(posterior) is not None:
        results["accepted"] = set_inference.accepted_of(posterior)
    return _written(store, cfg, posterior, prior, variant="step", settings=settings, results=results, name=name,
                    note=note, if_name_taken=if_name_taken)


# ── the use of each part ─────────────────────────────────────────────────────────────────────────────────────────────
def _batches(simulator: SetSimulator, validation):
    """The training batches of ``validation`` (a ``set_training.Validation``), its calls simulated from their own keys
    and starts, as the trainer simulates its validation: the card's cached memory let go before each call, and each
    call let go before the next."""
    starts = validation.starts()
    for rows, parts, (key, noise_key) in zip(validation.calls, validation.batches, validation.keys):
        torch.cuda.empty_cache()
        call = simulator.simulate(rows.nd, rows.rescale, rows.designs, key=key, noise_key=noise_key, rng=starts)
        yield from zip(parts, set_training.cut_call(call, parts))
        del call


@dataclass(frozen=True)
class _Reader:
    """One network that reads the rows of an input use: its encoder and its flow, its place in an average (0 for one
    training), and its mean and spread, the coordinates its flow takes truths in; ``own`` puts truths of the posterior's
    coordinates in its own (the first member's, and one training's, are the posterior's own, left as they are)."""
    encoder: object
    estimator: object
    place: int
    theta_mean: "torch.Tensor | None" = None
    theta_std: "torch.Tensor | None" = None
    posterior_mean: "torch.Tensor | None" = None
    posterior_std: "torch.Tensor | None" = None

    def own(self, theta: torch.Tensor) -> torch.Tensor:
        if self.place == 0:
            return theta
        device = theta.device
        mean_1, std_1 = (torch.as_tensor(v, dtype=torch.float64).to(device) for v in (self.posterior_mean,
                                                                                     self.posterior_std))
        mean_k, std_k = (torch.as_tensor(v, dtype=torch.float64).to(device) for v in (self.theta_mean, self.theta_std))
        return ((theta.to(torch.float64) * std_1 + mean_1 - mean_k) / std_k).to(theta.dtype)


def _readers(posterior) -> list:
    """The networks that read an input use's rows: one training's, or each member's of an average, in its order."""
    members = getattr(posterior, "members", ())
    if not members:
        return [_Reader(posterior.encoder, posterior.estimator, 0)]
    return [_Reader(member.encoder, member.estimator, k, member.theta_mean, member.theta_std, posterior.theta_mean,
                    posterior.theta_std) for k, member in enumerate(members)]


class _OnDevice:
    """A batch and its tags moved once to each device a reader reads on, and read from there by every reader."""

    def __init__(self, batch: SetBatch, part_rows, family):
        self.batch, self.part_rows, self.family, self.held = batch, part_rows, family, {}

    def on(self, device) -> tuple:
        key = str(device)
        if key not in self.held:
            self.held[key] = (_moved(self.batch, device),
                              design_draws.tag_features(self.part_rows.designs, self.family).to(device))
        return self.held[key]


def _rises(as_read: torch.Tensor, joined: dict, parts: list, said: str) -> tuple:
    """The loss as read, over its finite rows, and each part's rise over ``as_read``, logged with ``said`` before each
    part's name."""
    finite = torch.isfinite(as_read)
    loss = float(as_read[finite].mean()) if bool(finite.any()) else None
    entries = []
    for part in parts:
        rise = paired_difference(as_read, joined[part])
        entries.append({"part": part, "rise": rise["mean"], "standard_error": rise["standard_error"],
                        "rows": rise["observations"], "left_out": rise["left_out"]})
        if rise["mean"] is not None:
            error = "-" if rise["standard_error"] is None else f"{rise['standard_error']:.4f}"
            log.info(f"[sets] {said}{part}: the held-out loss rises by {rise['mean']:+.4f} (standard error {error}) "
                     f"with it replaced by its mean.")
    return loss, entries


def _of_a_hidden(part: str, hidden) -> bool:
    """Whether the encoder's part ``part`` (``SetEncoder.parts``) is of one of the variables ``hidden``: its whole, its
    response or its spectrogram, named after it, or numbers or an offset and scale at it or at a pair that holds
    it."""
    _kind, _at, own = part.partition("@")
    if own:
        return any(name in hidden for name in own.split("-"))
    kind, _colon, own = part.partition(":")
    return kind in ("variable", "response", "spectrogram") and own in hidden


def parts_read(encoder, family, hidden=()) -> list:
    """The parts of the input whose use is read, in the order the encoder ``encoder`` joins them: every one but the drive
    of a ``family`` that drives nothing, whatever drives it names, which no recording it draws holds, and those of the
    variables ``hidden`` in every row, as a narrowed posterior's round hides a variable its observation does not
    record, so that putting its mean there could change no loss."""
    return [part for part in encoder.parts if (part != "drive" or family.driven) and not _of_a_hidden(part, hidden)]


@public_entry
def input_use_sets(cfg, posterior, *, rows: int = ROWS, seed: "int | None" = None, device="cuda", name: str = "",
                   note: str = "", store=None, if_name_taken: str = "refuse"):
    """The use of each part of the input by the set posterior ``posterior`` (a ``LoadedSetPosterior``) (the module's
    account), by each member of an average in turn: ``rows`` held-out rows of its family and ``rows`` more standing in
    for the training's, simulated on the card ``device`` from the seed ``seed`` (one drawn and recorded when None). The
    record is written to ``store`` (the process's store when None) under ``name``, with ``note`` (``if_name_taken``
    says what is done with a name another diagnostic takes meanwhile), and read back.

    Refused before anything is drawn: fewer than ``FEWEST_ROWS`` rows, under the rows; a device that is not a card,
    under the device; a seed out of its range; a name that is taken; a prior the posterior was trained from that cannot
    be read, under the posterior; and no card available, under the device."""
    store = resolve_store(store)
    count = _at_least("rows", rows, FEWEST_ROWS, ROWS)
    card = _card(device, "An input use")
    drawn_seed = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn_seed else seed)
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    prior = _prior(store, cfg, posterior)
    _card_there("an input use")
    label = posterior.name or posterior.id
    readers = _readers(posterior)
    averaged = bool(getattr(posterior, "members", ()))
    kept = set_inference.round_variables(posterior)
    hidden = () if kept is None else tuple(channel.name for channel in posterior.experiment.channels
                                           if channel.name not in kept)
    parts = [parts_read(reader.encoder, posterior.family, hidden) for reader in readers]
    log.info(f"[sets] the use of each part of the input by the posterior '{label}'"
             + (f", by each of its {len(readers)} members" if averaged else "")
             + f": {count:,} held-out rows, each of {len(parts[0])} parts replaced by its mean over {count:,} rows "
             f"more, seed {seed}" + (" (drawn)." if drawn_seed else "."))
    training = posterior.manifest.body["training"]
    call_frames, batch_frames = int(training["call_frames"]), int(training["batch_frames"])
    draws = set_calibration.row_draws(cfg, posterior, prior)
    generator = set_calibration.check_generator(INPUT_USE, seed)
    with rng.seeded(set_calibration.check_seed(INPUT_USE, seed), card), set_calibration.drawn_inside(posterior):
        held_out = set_training.Validation.drawn(draws, generator, count, call_frames, batch_frames)
        stand_in = set_training.Validation.drawn(draws, generator, count, call_frames, batch_frames)
    simulator = SetSimulator(registry.get(cfg.model), posterior.experiment, rescale_idx=cfg.rescale_idx,
                             tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], chosen=posterior.sets,
                             device=card)
    devices = [hybrid.device_of(reader.encoder) for reader in readers]
    losses = [{part: [] for part in ["as read"] + mine} for mine in parts]
    lost = {"held_out": 0, "stand_in": 0}
    try:
        with torch.no_grad():
            sums = [None] * len(readers)
            for part_rows, batch in _batches(simulator, stand_in):
                moved = _OnDevice(batch, part_rows, posterior.family)
                for k, (reader, device_read) in enumerate(zip(readers, devices)):
                    got = reader.encoder.part_sums(*moved.on(device_read))
                    sums[k] = got if sums[k] is None else {part: (sums[k][part][0] + total, sums[k][part][1] + counted)
                                                           for part, (total, counted) in got.items()}
                lost["stand_in"] += _not_finite(batch)
                del batch, moved
            means = [{part: torch.where(counted > 0, total / counted.clamp(min=1), 0.0).to(torch.float32)
                      for part, (total, counted) in (summed or {}).items()} for summed in sums]
            for part_rows, batch in _batches(simulator, held_out):
                moved = _OnDevice(batch, part_rows, posterior.family)
                for k, (reader, device_read) in enumerate(zip(readers, devices)):
                    on, tags = moved.on(device_read)
                    representation, some = reader.encoder(on, tags)
                    if int(some.sum()):
                        theta = reader.own(part_rows.theta.to(device_read)[some])
                        losses[k]["as read"].append(reader.estimator.loss(theta, representation[some])
                                                    .to("cpu", torch.float64))
                        for part in parts[k]:
                            replaced, _some = reader.encoder(on, tags, replaced={part: means[k][part]})
                            losses[k][part].append(reader.estimator.loss(theta, replaced[some])
                                                   .to("cpu", torch.float64))
                    del representation
                lost["held_out"] += _not_finite(batch)
                del batch, moved
    finally:
        simulator.statistics.drop()
    read = []
    for k, (reader, mine) in enumerate(zip(readers, losses)):
        joined = {part: torch.cat(held) if held else torch.empty(0, dtype=torch.float64) for part, held in mine.items()}
        said = f"member {k + 1}, " if averaged else ""
        loss, entries = _rises(joined["as read"], joined, parts[k], said)
        read.append((int(joined["as read"].numel()), loss, entries))
    n_read, loss, _entries = read[0]
    log.info(f"[sets] {n_read:,} of the {count:,} held-out rows read"
             + (f"; {count - n_read:,} left out, none of their recordings finite." if count > n_read else "")
             + ("" if averaged or loss is None else f"; their loss as read {loss:.4f}."))
    if averaged:
        for k, (_n, member_loss, _entries) in enumerate(read):
            if member_loss is not None:
                log.info(f"[sets] member {k + 1}: the held-out loss as read {member_loss:.4f}.")
    settings = {"rows": count, "seed": seed}
    results = {"mode": "sets", "what": "set input use", "seed": seed,
               "rows": {"drawn": count, "read": n_read, "left_out": count - n_read,
                        set_calibration.redrawn_key(posterior): {"held_out": int(held_out.redrawn),
                                                                 "stand_in": int(stand_in.redrawn)}},
               "recordings_not_finite": lost}
    if averaged:
        results["members"] = [{"member": k + 1, "posterior": member.id, "loss": member_loss, "parts": entries}
                              for k, (member, (_n, member_loss, entries)) in enumerate(zip(posterior.members, read))]
    else:
        results.update(loss=loss, parts=read[0][2])
    results = _plain(results)
    if set_inference.narrowed_region(posterior) is not None:
        results["accepted"] = set_inference.accepted_of(posterior)
    return _written(store, cfg, posterior, prior, variant="input use", settings=settings, results=results, name=name,
                    note=note, if_name_taken=if_name_taken)
