"""The identifiability report of a set posterior (core/SBI/set_records.py), trained: what it learned of each parameter
at a few designs, with each subset of its variables its training drew, and which variable it needs for which
parameter, written as a record of kind ``diagnostic``.

THE READING (``report_sets``). At each design named, an experiment's own recordings (the pass rule's three by default,
a narrowed posterior's round's alone), and with each subset of the posterior's variables, the whole set first, then
fewer, each in the channels' order, the posterior is read as its calibration reads it there
(core/SBI/set_calibration.py): the same check's name, seed and sizes, so the same observations, truths and draws, each
parameter's narrowing (the mean spread of its draws over the prior's, in the flow's coordinates) and coverage the
calibration's own, and the flow's draws that are not finite warned of as the calibration warns of them. A subset its
training never drew (``experiments.drawn_subsets``; a narrowed posterior's round drew the whole set alone) is listed as
not readable and nothing is simulated for it. The narrowing is read against the spread the flow's coordinates were
scaled by at training, the prior's with no time scale drawn again; the principal directions and the log ratio below
are read against the truths as a check draws them, a time scale that takes the design's longest recording past the
fine-step guard drawn again: at a design whose guard cuts the time scales, the time scale's narrowing reads below 1
with nothing learned, and its directions do not. Beside the calibration's numbers, each subset read gives:

* its principal directions (``identifiability.generalised_directions``): each observation's finite draws are read, as
  the ranking draws them, in the coordinates of the identifiability report (the flow's coordinates put back by the
  posterior's mean and spread, through its box's bijection, each parameter in its log where its box's low end is above
  0), their covariance averaged over the observations read, against the covariance of ``PRIOR_COVARIANCE_DRAWS``
  truths drawn as the observations are, under a check of their own; each direction is a combination of the
  coordinates, a product of powers of the parameters, whose spread the posterior narrows the most, then less. The
  record's coordinates hold each one's ``spread``, its standard deviation over those truths at the first design read,
  as a map's record holds its points' prior's (core/SBI/local_map.py), so that a power can be weighed by it; a design
  whose truths are spread otherwise, its time scales drawn again past its own guard, holds its own beside its digest;
* its log ratio (``log_ratio``): at each observation's truth, the posterior's log density there, in the latent
  coordinates, less the prior's (``prior_log_density``), their mean over the observations read and its standard
  error. Its mean bounds from below the information the design gives of the parameters, in nats: tightly only when
  the posterior is exact, and in expectation over observations, not for each one. A difference that is not finite
  is left out and counted, and the mean, over the finite ones alone, then overstates the bound, as the line said of
  the subset says;
* how often its training drew such a design (``drawn_share``): the share of ``DESIGN_SHARE_DRAWS`` designs of the
  posterior's family, drawn once a report from a generator of the report's own, that hold as many recordings in all
  and keep the same variables, and whether that is below ``RARELY``, where a design is read less reliably; recorded as
  the family's (``drawn_share_of``). A narrowed posterior's round drew its one design every time: its share is 1,
  recorded as the round's, not measured.

THE PRIOR'S DENSITY (``prior_log_density``). The truths of a check are drawn as the set trainer draws its rows: from
the latent prior, a narrowed posterior's inside its region, and a time scale that takes the design's longest
recording past the simulator's fine-step guard drawn again, for a narrowed posterior the whole row. Their density is
the latent prior's, less the log of the share of the prior the region keeps, less the log of the share of the prior
(inside the region) whose time scale keeps that recording inside the guard, both shares measured on
``PRIOR_COVARIANCE_DRAWS`` draws from a fixed seed.

THE CLAIMS (``needed_claims``, ``confirmations``). Given a threshold t, a pair is a design and a subset read there. A
variable Y is needed for a parameter q when some pair holding Y narrows q to t or below and no pair lacking Y does,
over every design read: the claim names the pairs that reach t, each saying whether its design was drawn rarely in
training. A pair whose narrowing of q is not a number, as where every draw of its observations was not finite, or
none of whose observations was read, reads nothing of q: lacking Y, it decides nothing for q, and the claim names it
among the pairs lacking Y that read nothing of q; with no pair lacking Y that reads q, no claim on q is made, and q is
listed as not judged for Y. A variable no readable pair leaves out, none lacking it reading any parameter, cannot be
judged, and is listed so, never claimed. A narrowed posterior is read with its whole set alone, so that no pair leaves
a variable out: it makes no claim, every variable listed as not judged, and no posterior confirms one. A claim is
unconfirmed until a posterior trained without Y, from the same prior, on the same experiment with Y alone taken out,
is read at every design: confirmed when it narrows q to above t at every design, not confirmed when it narrows it to t
or below at any, and unconfirmed while a design it could not read leaves the question open.

``LIMITS`` are written into every record of the report, word for word.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import numbers
import random
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch

from core import experiments, rng
from core.artifacts.store import CONFIRMING, check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager
from core.refusals import Refusal, require_at_least
from core.runs import public_entry
from core.SBI import (design_draws, identifiability, reparam, set_calibration, set_inference, set_pass_rule,
                      set_records, set_training)
from core.SBI.design_draws import Designs
from core.SBI.set_training import RowDraws

log = logging.getLogger(__name__)

VARIANT = "identifiability report"
#: The designs of the posterior's family drawn to read how often its training drew a design, in chunks of
#: ``DESIGN_SHARE_CHUNK``.
DESIGN_SHARE_DRAWS = 100_000
DESIGN_SHARE_CHUNK = 10_000
#: Below this share of the designs drawn, a design was drawn rarely in training.
RARELY = 0.01
#: The truths drawn for the prior's covariance, and the draws of the prior the shares of its density are measured on.
PRIOR_COVARIANCE_DRAWS = 65_536
#: The checks' names the report draws from, beside the calibration's own: the designs whose share is read, and the
#: truths of the prior's covariance.
DESIGN_CHECK = "identifiability designs"
PRIOR_CHECK = "identifiability prior"
#: The rows of the posterior's log density read at once.
DENSITY_ROWS = 4096
#: What every claim of the report rests on, written into each of its records.
LIMITS = (
    "A design drawn rarely in training is read less reliably.",
    "Calibration is checked at each design on its own.",
    "The family's caps (the most recordings, conditions and lengths a design may hold) are fixed at training.",
    "Every claim holds for the representation learned, at the points and lengths tested, against the designs tested.",
    "The log ratio bounds the design's expected information gain from below, tightly only when the posterior is "
    "exact, and holds in expectation, not for each observation.")
#: Why a variable cannot be judged, and why a parameter cannot be judged for a variable.
NOT_JUDGED = "no readable pair leaves it out"
NOT_JUDGED_PARAMETER = "no readable pair that leaves the variable out reads a narrowing of it"
#: What a subset's share of designs drawn is of: the posterior's family, measured, or a narrowed posterior's round,
#: whose one design was drawn every time.
SHARE_OF_FAMILY = "family"
SHARE_OF_ROUND = "round"


# ── how often a design was drawn ─────────────────────────────────────────────────────────────────────────────────────
def _hits(designs: Designs, *, recordings: int, kept: Sequence[bool]) -> int:
    """How many rows of ``designs`` hold ``recordings`` recordings in all and keep the variables ``kept`` marks."""
    held = designs.present.to(torch.int64).sum(dim=1) == int(recordings)
    alike = (designs.kept.to(torch.bool) == torch.tensor([bool(one) for one in kept], dtype=torch.bool)).all(dim=1)
    return int((held & alike).sum())


def share_of(designs: Designs, *, recordings: int, kept: Sequence[bool]) -> float:
    """The share of the rows of ``designs`` that hold ``recordings`` recordings in all and keep exactly the variables
    ``kept`` marks, one a variable in the designs' order."""
    rows = int(designs.present.shape[0])
    return _hits(designs, recordings=recordings, kept=kept) / rows if rows else 0.0


def _drawn(posterior, *, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The recordings in all, (``DESIGN_SHARE_DRAWS``,) int64, and the variables kept, (``DESIGN_SHARE_DRAWS``,
    variables) bool, of the designs ``drawn_share`` draws of the family of the set posterior ``posterior``, on its grid
    of lengths, in chunks of ``DESIGN_SHARE_CHUNK``, from the generator of the check ``DESIGN_CHECK`` at ``seed``."""
    generator = set_calibration.check_generator(DESIGN_CHECK, seed)
    grid = tuple(int(frames) for frames in posterior.manifest.body["conditioning"]["length_grid"])
    recordings, kept = [], []
    for _chunk in range(DESIGN_SHARE_DRAWS // DESIGN_SHARE_CHUNK):
        drawn = design_draws.draw_designs(posterior.family, DESIGN_SHARE_CHUNK, generator, grid)
        recordings.append(drawn.present.to(torch.int64).sum(dim=1))
        kept.append(drawn.kept.to(torch.bool))
    return torch.cat(recordings), torch.cat(kept)


def _share_among(drawn: tuple[torch.Tensor, torch.Tensor], designs: Designs) -> float:
    """The share of the designs ``drawn`` (``_drawn``'s) that hold as many recordings in all as ``designs``' first
    row and keep the same variables."""
    recordings, kept = drawn
    want = torch.tensor([bool(one) for one in designs.kept[0].tolist()], dtype=torch.bool)
    hits = int(((recordings == int(designs.present[0].sum())) & (kept == want).all(dim=1)).sum())
    return hits / int(recordings.shape[0])


def drawn_share(posterior, designs: Designs, *, seed: int) -> float:
    """How often the training of the set posterior ``posterior`` drew a design like ``designs``' first row: the share
    of ``DESIGN_SHARE_DRAWS`` designs of its family, on its grid of lengths, drawn in chunks of ``DESIGN_SHARE_CHUNK``
    from the generator of the check ``DESIGN_CHECK`` at ``seed``, that hold as many recordings in all and keep the
    same variables. The report draws those designs once and reads every subset's share among them."""
    return _share_among(_drawn(posterior, seed=seed), designs)


# ── the log ratio ────────────────────────────────────────────────────────────────────────────────────────────────────
def log_ratio(posterior_log_density: np.ndarray, prior_log_density: np.ndarray) -> dict:
    """The log ratio of posterior to prior at the truths: the mean of the differences of ``posterior_log_density``
    and ``prior_log_density``, one an observation, those that are not finite left out and counted; its standard error,
    their sample standard deviation over the square root of their count, None for fewer than two; the mean None for
    none."""
    differences = (np.asarray(posterior_log_density, dtype=np.float64)
                   - np.asarray(prior_log_density, dtype=np.float64)).reshape(-1)
    finite = differences[np.isfinite(differences)]
    count = int(finite.size)
    mean = float(finite.mean()) if count else None
    error = float(finite.std(ddof=1) / math.sqrt(count)) if count > 1 else None
    return {"mean": mean, "standard_error": error, "observations": count,
            "left_out": int(differences.size) - count}


def _log(share: float) -> float:
    return math.log(share) if share > 0.0 else -math.inf


@torch.no_grad()
def prior_log_density(draws: RowDraws, designs: Designs, latent: torch.Tensor, *, device) -> torch.Tensor:
    """The log density of the truths a check draws by ``draws`` at the design ``designs`` (one row), at ``latent``
    (rows, parameters) in the latent coordinates, (rows,) float64 on the processor: the latent prior's, a narrowed
    posterior's inside its region and minus infinity outside, less the log of the share of the prior the region keeps,
    less the log of the share of the prior (inside the region) whose time scale keeps the design's longest recording
    inside the fine-step guard. Both shares are measured on ``PRIOR_COVARIANCE_DRAWS`` draws of the latent prior from
    torch's generators seeded alike every time on the processor and on ``device``, where the prior draws, as the set
    trainer measures its own, and left as they were: each group of the latent prior (its mixture, then its dimensional
    parameters' part) drawn in turn and joined on the first's device, as the prior draws itself, and each group's
    density read on the device its own draws come out on, since the dimensional parameters' part keeps its box on the
    processor whatever device the mixture is on."""
    groups = draws.latent.distributions
    with rng.seeded(0, torch.device(device)):
        drawn = [group.sample((PRIOR_COVARIANCE_DRAWS,)) for group in groups]
    devices = [one.device for one in drawn]
    sample = torch.cat([one.to(devices[0]) for one in drawn], dim=-1)
    kept = 1.0
    if draws.inside is not None:
        inside = set_training.inside_region(draws.region, sample).to(sample.device)
        kept = float(inside.double().mean())
        sample = sample[inside]
    share = 0.0
    if int(sample.shape[0]):
        _nd, rescale = set_training.to_typed(draws.T(sample), draws.names, draws.model_names)
        longest = torch.full((int(sample.shape[0]),), int(designs.frames.max()), dtype=torch.int64)
        share = float((~draws.past_the_guard(rescale[:, draws.t_column], longest)).double().mean())
    value = latent.to(devices[0], sample.dtype)
    density, at = torch.zeros(int(value.shape[0]), dtype=torch.float64), 0
    for group, width, place in zip(groups, draws.latent.dims, devices):
        density = density + group.log_prob(value[:, at:at + width].to(place)).to("cpu", torch.float64)
        at += width
    if draws.inside is not None:
        inside = set_training.inside_region(draws.region, value).reshape(-1).to("cpu")
        density = torch.where(inside, density, torch.full_like(density, -math.inf))
    return density - _log(kept) - _log(share)


@torch.no_grad()
def _posterior_log_density(posterior, theta: torch.Tensor, representation: torch.Tensor) -> torch.Tensor:
    """Each row's log density of its truth ``theta`` (the flow's coordinates) given its ``representation`` under the
    posterior's flow, put into the latent coordinates by the log of the posterior's spread: (rows,) float64 on the
    processor, read ``DENSITY_ROWS`` rows at a time."""
    estimator = posterior.estimator
    theta = theta.to(representation.device, torch.float32)
    parts = [-estimator.loss(theta[first:first + DENSITY_ROWS], representation[first:first + DENSITY_ROWS])
             for first in range(0, int(theta.shape[0]), DENSITY_ROWS)]
    density = torch.cat(parts).to("cpu", torch.float64) if parts else torch.empty(0, dtype=torch.float64)
    return density - float(torch.log(posterior.theta_std.to("cpu", torch.float64)).sum())


# ── the draws' moments ───────────────────────────────────────────────────────────────────────────────────────────────
class Moments:
    """Each of ``rows`` observations' draws' count, mean and scatter in the coordinates of the identifiability report,
    gathered batch by batch as the ranking shows them (``each``, handed to ``set_calibration.ranked``): the flow's
    coordinates put back by the posterior ``posterior``'s mean and spread, through its box's bijection, each parameter
    of the box of ``cfg`` in its log where its low end is above 0 (``identifiability.logged``), in double precision on
    the bijection's device. A draw that is not finite, or whose coordinates are not, is left out of its observation's;
    the batches are joined as the ranking joins its spreads, each kept about its own mean."""

    def __init__(self, cfg, posterior, rows: int):
        self.transform = reparam.build_inferred_bijection(
            cfg, log_params=list(posterior.manifest.body["transform"]["log_params"]))
        device = reparam.transform_device(self.transform)
        self.logged = torch.tensor(identifiability.logged(cfg), dtype=torch.bool, device=device)
        self.theta_mean = posterior.theta_mean.to(device, torch.float64)
        self.theta_std = posterior.theta_std.to(device, torch.float64)
        size = int(self.logged.shape[0])
        self._count = torch.zeros(int(rows), dtype=torch.float64, device=device)
        self._mean = torch.zeros((int(rows), size), dtype=torch.float64, device=device)
        self._scatter = torch.zeros((int(rows), size, size), dtype=torch.float64, device=device)

    @torch.no_grad()
    def each(self, first: int, drawn: torch.Tensor, finite: torch.Tensor) -> None:
        """The batch ``drawn`` (draws, observations, parameters) of the observations from ``first``, ``finite`` which
        draws are finite (draws, observations, 1), joined to the draws before it."""
        device = self._mean.device
        take, observations, size = (int(one) for one in drawn.shape)
        latent = drawn.to(device, torch.float64) * self.theta_std + self.theta_mean
        kept = finite[..., 0].to(device)
        latent = torch.where(kept[..., None], latent, self.theta_mean.expand_as(latent))
        physical = self.transform(latent.reshape(-1, size)).reshape(take, observations, size)
        coordinates = torch.where(self.logged, torch.log(physical), physical)
        kept = kept & torch.isfinite(coordinates).all(dim=-1)
        weight = kept.to(torch.float64)
        coordinates = torch.where(kept[..., None], coordinates, torch.zeros((), dtype=torch.float64, device=device))
        got = weight.sum(dim=0)
        part = coordinates.sum(dim=0) / got.clamp(min=1.0)[:, None]
        moved = (coordinates - part) * weight[..., None]
        rows = slice(int(first), int(first) + observations)
        before = self._count[rows]
        total = before + got
        delta = part - self._mean[rows]
        self._scatter[rows] += (torch.einsum("toi,toj->oij", moved, moved)
                                + delta[:, :, None] * delta[:, None, :]
                                * (before * got / total.clamp(min=1.0))[:, None, None])
        self._mean[rows] += delta * (got / total.clamp(min=1.0))[:, None]
        self._count[rows] = total

    @property
    def count(self) -> torch.Tensor:
        """Each observation's draws read, (rows,) int64 on the processor."""
        return self._count.round().to("cpu", torch.int64)

    def covariance(self) -> "np.ndarray | None":
        """The mean over the observations of two draws read or more of their draws' covariance, one degree of freedom
        taken; None when no observation has two."""
        enough = self._count >= 2.0
        if not bool(enough.any()):
            return None
        each = self._scatter[enough] / (self._count[enough] - 1.0)[:, None, None]
        return each.mean(dim=0).to("cpu").numpy()


def _prior_covariance(cfg, draws: RowDraws, designs: Designs, *, seed: int) -> np.ndarray:
    """The covariance of ``PRIOR_COVARIANCE_DRAWS`` truths drawn by ``draws`` at the design ``designs`` as a check's
    observations are, under the check ``PRIOR_CHECK`` at ``seed``, in the coordinates of the identifiability report."""
    rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator(PRIOR_CHECK, seed),
                                        count=PRIOR_COVARIANCE_DRAWS, name=PRIOR_CHECK, seed=seed,
                                        device=cfg.hw.device)
    physical = set_calibration.physical_of(cfg, rows).to("cpu", torch.float64).numpy()
    return np.cov(identifiability.coordinates(physical, identifiability.logged(cfg)), rowvar=False, ddof=1)


def _spreads(prior_cov: np.ndarray, names: Sequence[str]) -> dict:
    """Each parameter's spread under the prior covariance ``prior_cov`` (``_prior_covariance``'s), the standard deviation
    of its coordinate."""
    return {name: math.sqrt(prior_cov[at, at]) for at, name in enumerate(names)}


# ── the claims ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _read(value) -> bool:
    return value is not None and math.isfinite(value)


def _reached(value, threshold: float) -> bool:
    return _read(value) and value <= threshold


def needed_claims(narrowing: dict, variables: Sequence[str], parameters: Sequence[str], threshold: float, *,
                  rarely=None) -> tuple[list[dict], list[dict]]:
    """The claims that a variable is needed for a parameter, and what cannot be judged, from ``narrowing``,
    ``{(design, subset): {parameter: narrowing} or None}``, each pair read, None for one none of whose observations
    was read, and ``rarely``, the pairs whose design was drawn rarely in training (none for None): for each of
    ``variables`` in its order, then each of ``parameters`` in its order, a claim ``{"variable", "parameter", "status":
    "unconfirmed", "by": [{"design", "variables", "narrowing", "rarely_drawn"}, ...], "unread": [{"design",
    "variables"}, ...]}`` when some pair holding the variable narrows the parameter to ``threshold`` or below (each
    such pair, in ``narrowing``'s order) and no pair lacking it does, ``unread`` the pairs lacking it that read nothing
    of the parameter; ``{"variable", "reason"}`` for a variable no readable pair leaves out; and ``{"variable",
    "parameter", "reason"}`` for a parameter no pair lacking the variable reads, where those pairs read another. A pair
    reads a parameter when its narrowing of it is a finite number: one lacking the variable that reads no narrowing of
    the parameter (None or not finite, as where every draw of its observations was not finite) decides nothing for it,
    and with no pair lacking the variable that reads it, no claim on it is made."""
    rarely = set() if rarely is None else set(rarely)
    claims, not_judged = [], []
    for variable in variables:
        holding = [(pair, values) for pair, values in narrowing.items() if variable in pair[1] and values is not None]
        lacking = [(pair, values or {}) for pair, values in narrowing.items() if variable not in pair[1]]
        unjudged = []
        for parameter in parameters:
            compared = [values[parameter] for _pair, values in lacking if _read(values.get(parameter))]
            if not compared:
                unjudged.append(parameter)
                continue
            if any(value <= threshold for value in compared):
                continue
            by = [{"design": design, "variables": list(subset), "narrowing": values[parameter],
                   "rarely_drawn": (design, subset) in rarely}
                  for (design, subset), values in holding if _reached(values.get(parameter), threshold)]
            if by:
                unread = [{"design": design, "variables": list(subset)}
                          for (design, subset), values in lacking if not _read(values.get(parameter))]
                claims.append({"variable": variable, "parameter": parameter, "status": "unconfirmed", "by": by,
                               "unread": unread})
        if len(unjudged) == len(parameters):
            not_judged.append({"variable": variable, "reason": NOT_JUDGED})
        else:
            not_judged.extend({"variable": variable, "parameter": parameter, "reason": NOT_JUDGED_PARAMETER}
                              for parameter in unjudged)
    return claims, not_judged


def confirmations(claims: Sequence[dict], confirming: dict, threshold: float) -> list[dict]:
    """The claims ``claims`` with each one's status read from ``confirming``, ``{variable: {design: {parameter:
    narrowing} or None}}``, a posterior trained without the variable read at each design, None where it cannot be:
    "confirmed" when it narrows the parameter to above ``threshold`` at every design, "not confirmed" when it narrows
    it to ``threshold`` or below at any, and "unconfirmed" with no confirming posterior or while a design it could not
    read leaves the question open. The claims handed in are left as they were."""
    out = []
    for claim in claims:
        read = confirming.get(claim["variable"]) or {}
        values = [None if at is None else at.get(claim["parameter"]) for at in read.values()]
        if any(_reached(value, threshold) for value in values):
            status = "not confirmed"
        elif values and all(value is not None and math.isfinite(value) for value in values):
            status = "confirmed"
        else:
            status = "unconfirmed"
        out.append({**claim, "by": [dict(one) for one in claim.get("by", [])],
                    **({"unread": [dict(one) for one in claim["unread"]]} if "unread" in claim else {}),
                    "status": status})
    return out


def _claim_said(claim: dict, threshold: float, confirming: dict) -> str:
    """The line said of the claim ``claim`` at ``threshold``, its status read from ``confirming`` as
    ``confirmations`` reads it: the designs where a posterior trained without the variable reaches the threshold
    named when it is not confirmed; the pairs lacking the variable that read nothing of the parameter, and those
    holding it whose design was drawn rarely, counted where there are any."""
    variable, parameter, status = claim["variable"], claim["parameter"], claim["status"]
    line = (f"[identifiability] the claim that {variable} is needed for {parameter} (only pairs holding it reach "
            f"{threshold:g}): {status}")
    if status == "not confirmed":
        at = [repr(design) for design, values in (confirming.get(variable) or {}).items()
              if values is not None and _reached(values.get(parameter), threshold)]
        line += f" (a posterior trained without {variable} reaches it at {', '.join(at)})"
    unread, rarely = len(claim.get("unread", [])), sum(1 for one in claim["by"] if one.get("rarely_drawn"))
    notes = ([f"{unread} pair{'' if unread == 1 else 's'} lacking it read nothing of it"] if unread else []) + (
        [f"{rarely} pair{'' if rarely == 1 else 's'} holding it drawn rarely in training"] if rarely else [])
    return line + (f"; {'; '.join(notes)}." if notes else ".")


# ── the checks before anything is spent ──────────────────────────────────────────────────────────────────────────────
def _threshold(threshold) -> "float | None":
    """The threshold a claim's narrowing reaches, a number above 0 and at most 1, as a float; None for none. Refused
    under the threshold otherwise."""
    if threshold is None:
        return None
    if (isinstance(threshold, bool) or not isinstance(threshold, numbers.Real) or not math.isfinite(float(threshold))
            or not 0.0 < float(threshold) <= 1.0):
        raise Refusal(f"The threshold a claim's narrowing reaches is a number above 0 and at most 1, the posterior's "
                      f"spread over the prior's; got {threshold!r}.", field="threshold")
    return float(threshold)


def _named(cfg, posterior, designs) -> list:
    """The designs the report reads, each as ``(name, experiment)``: a narrowed posterior's round's alone, any name
    refused; for an amortized one, the pass rule's designs for None, else the names ``designs`` gives, in their order,
    each read from its file as the pass rule reads its own (``set_pass_rule.read_design``). Refused under the design: a
    text for a list, no name, a name given twice, and a bench experiment's name."""
    label = posterior.name or posterior.id
    if set_inference.narrowed_region(posterior) is not None:
        if designs is not None:
            raise Refusal(f"The posterior '{label}' is narrowed, and a narrowed posterior is read at the design its "
                          f"round was trained at alone, read from its region; got the designs {designs!r}.",
                          field="design")
        return [(set_pass_rule.ROUND, set_pass_rule.round_design(posterior))]
    if designs is None:
        names = list(set_pass_rule.DESIGNS)
    else:
        if isinstance(designs, str):
            raise Refusal(f"The designs are a list of experiments' names; got the text {designs!r}.", field="design")
        names = list(designs)
        if not names:
            raise Refusal("The designs name at least one experiment.", field="design")
        for one in names:
            if not isinstance(one, str) or not one:
                raise Refusal(f"A design is an experiment's name; got {one!r}.", field="design")
            if "/" in one or "\\" in one:
                raise Refusal(f"The design {one!r} is a bench experiment's, the recordings of one observation; the "
                              f"report reads a design of the model's experiments, simulated many times over.",
                              field="design")
        twice = sorted({one for one in names if names.count(one) > 1})
        if twice:
            raise Refusal(f"Each design is named once; got {', '.join(repr(one) for one in twice)} more than once.",
                          field="design")
    return [(one, set_pass_rule.read_design(cfg, posterior, one)) for one in names]


def _subsets(posterior) -> tuple[list, set]:
    """Every subset of the posterior's variables, the whole set first, then fewer, each in the channels' order, and
    those its training drew: every subset its family's keep draws (``experiments.drawn_subsets``), a narrowed
    posterior's the whole set alone, its round keeping every variable."""
    names = tuple(channel.name for channel in posterior.experiment.channels)
    every = [subset for count in range(len(names), 0, -1) for subset in itertools.combinations(names, count)]
    if set_inference.narrowed_region(posterior) is not None:
        return every, {names}
    return every, set(experiments.drawn_subsets(replace(posterior.experiment, family=posterior.family)))


def _recordings(experiment) -> list:
    """Each recording of ``experiment``, in its order, as its condition's record and its frames."""
    conditions = {condition.name: condition for condition in experiment.conditions}
    interval = float(experiment.frame_interval)
    return [(None if recording.condition is None
             else set_inference.condition_record(conditions[recording.condition]),
             round(recording.length / interval)) for recording in experiment.recordings]


def _left_out(posterior, other) -> "str | None":
    """The variable the experiment of ``other`` takes out of the posterior's: None unless its channels are the
    posterior's, recorded alike in their order, with exactly one taken out, at the same frame interval, of the same
    model, its family the same but for that variable's keep."""
    mine, theirs = posterior.experiment, other.experiment
    names = [channel.name for channel in mine.channels]
    for variable in names:
        rest = tuple(channel for channel in mine.channels if channel.name != variable)
        if not set_inference.recorded_alike(theirs.channels, rest):
            continue
        family = replace(posterior.family, keep={key: share for key, share in posterior.family.keep.items()
                                                 if key != variable})
        if (theirs.model == mine.model and float(theirs.frame_interval) == float(mine.frame_interval)
                and other.family == family):
            return variable
    return None


def _confirming(cfg, posterior, confirming, chosen: list) -> list:
    """Each confirming posterior, in its order, as ``(variable, posterior, [(name, experiment, designs, sha256)])``:
    the variable it was trained without and the design of each name in ``chosen`` it reads, every variable of its own.
    Refused under the confirming posterior: a narrowed posterior read, or a narrowed one given; one from another prior;
    one whose experiment is not the posterior's with exactly one variable taken out; a second for one variable; a
    design it cannot read, or reads with other recordings than the posterior's, in their conditions or lengths."""
    if confirming and set_inference.narrowed_region(posterior) is not None:
        raise Refusal(f"The posterior '{posterior.name or posterior.id}' is narrowed: it is read at its round's design "
                      f"with the whole set of its variables alone, so that no pair leaves a variable out, and it makes "
                      f"no claim to confirm.", field="confirm")
    prior = posterior.manifest.parents.get("prior")
    held, taken = [], {}
    for other in confirming:
        label = other.name or other.id
        if set_inference.narrowed_region(other) is not None:
            raise Refusal(f"The confirming posterior '{label}' is narrowed; a claim is confirmed by an amortized "
                          f"posterior alone.", field="confirm")
        if other.manifest.parents.get("prior") != prior:
            raise Refusal(f"The confirming posterior '{label}' was trained from the prior "
                          f"{other.manifest.parents.get('prior')!r}, and the posterior from {prior!r}: a claim is "
                          f"confirmed by a posterior from the same prior.", field="confirm")
        variable = _left_out(posterior, other)
        if variable is None:
            variables = ", ".join(channel.name for channel in posterior.experiment.channels)
            raise Refusal(f"The confirming posterior '{label}' was not trained on the posterior's experiment with one "
                          f"variable taken out: its variables, each recorded as the posterior's are, at the same frame "
                          f"interval, its family the same but for that variable's keep, the posterior's being "
                          f"{variables}.", field="confirm")
        if variable in taken:
            raise Refusal(f"The confirming posteriors '{taken[variable]}' and '{label}' are both trained without "
                          f"{variable}; give one a variable.", field="confirm")
        taken[variable] = label
        at = []
        for name, experiment in chosen:
            try:
                theirs = set_pass_rule.read_design(cfg, other, name)
            except Refusal as error:
                raise Refusal(f"The confirming posterior '{label}' cannot read the design '{name}': "
                              f"{str(error).rstrip('.')}.", field="confirm") from None
            mine, read = _recordings(experiment), _recordings(theirs)
            if len(mine) != len(read):
                raise Refusal(f"The confirming posterior '{label}' reads the design '{name}' as {len(read)} "
                              f"recordings, where the posterior reads {len(mine)}: a claim is confirmed at the same "
                              f"recordings.", field="confirm")
            for number, (one, two) in enumerate(zip(mine, read), start=1):
                if one != two:
                    raise Refusal(f"Recording {number} of the design '{name}' as the confirming posterior '{label}' "
                                  f"reads it is not the posterior's, in its condition or its length: a claim is "
                                  f"confirmed at the same recordings.", field="confirm")
            try:
                rows = set_calibration.design_of(cfg, other, theirs)
            except Refusal as error:
                if error.field != "design":
                    raise
                raise Refusal(f"The confirming posterior '{label}' cannot read the design '{name}': "
                              f"{str(error).rstrip('.')}.", field="confirm") from None
            at.append((name, theirs, rows, set_calibration.design_digest(theirs)))
        held.append((variable, other, at))
    return held


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _simulated_read(cfg, posterior, prior, designs: Designs, *, count: int, n: int, seed: int, card, names,
                    each_of=None):
    """The observations of the calibration's check at ``seed`` simulated at ``designs`` and read as a calibration
    reads them (``set_calibration.ranked_results``), with ``each_of``, given the count of observations read, making
    the hook the ranking shows its draws: the simulated observations, the representations and the results."""
    simulated = set_calibration.simulated_observations(cfg, posterior, prior, designs, count=count,
                                                       name=set_calibration.CHECK, seed=seed, device=card)
    representation, _readings = set_calibration.read_observations(
        posterior, simulated, batch_frames=int(posterior.manifest.body["training"]["batch_frames"]))
    hook = None if each_of is None else each_of(int(simulated.readable.sum()))
    results = set_calibration.ranked_results(posterior, representation, simulated.readable, simulated.rows.theta,
                                             n_samples=n, seed=seed, names=names, simulated=simulated.rows.count,
                                             redrawn=simulated.redrawn,
                                             redrawn_as=set_calibration.redrawn_key(posterior),
                                             temperatures=cfg.assumed_params,
                                             each=None if hook is None else hook.each)
    return simulated, representation, results, hook


def _subset_read(cfg, posterior, prior, draws: RowDraws, designs: Designs, prior_cov: np.ndarray, *, subset,
                 count: int, n: int, seed: int, card, names, drawn) -> dict:
    """One subset's reading at a design (the module's account), its share of designs drawn read among ``drawn``
    (``_drawn``'s), the family's designs, or, for a narrowed posterior (``drawn`` None), its round's, 1."""
    simulated, representation, results, moments = _simulated_read(
        cfg, posterior, prior, designs, count=count, n=n, seed=seed, card=card, names=names,
        each_of=lambda rows: Moments(cfg, posterior, rows))
    readable = simulated.readable
    theta = simulated.rows.theta[readable]
    condition = representation[readable.to(representation.device)]
    posterior_density = _posterior_log_density(posterior, theta, condition)
    latent = (theta.to(torch.float64) * posterior.theta_std.to("cpu", torch.float64)
              + posterior.theta_mean.to("cpu", torch.float64))
    prior_density = prior_log_density(draws, designs, latent, device=cfg.hw.device)
    del simulated, representation, condition
    covariance = moments.covariance()
    directions = []
    if covariance is not None and np.isfinite(covariance).all() and np.isfinite(prior_cov).all():
        directions = identifiability.generalised_directions(covariance, prior_cov, names)
    share = 1.0 if drawn is None else _share_among(drawn, designs)
    return {"variables": list(subset), "readable": True, "drawn_share": share,
            "drawn_share_of": SHARE_OF_ROUND if drawn is None else SHARE_OF_FAMILY,
            "rarely_drawn": bool(share < RARELY),
            "parameters": [{key: entry[key] for key in ("name", "narrowing", "coverage", "holds")}
                           for entry in results["parameters"]],
            "directions": directions,
            "log_ratio": log_ratio(posterior_density.numpy(), prior_density.numpy()),
            "observations": results["observations"], "non_finite_draws": results["non_finite_draws"]}


def _said(name: str, read: dict) -> str:
    """One line of a subset's reading at the design ``name``: where some of its log ratio's differences were not
    finite and left out, how many, and that the mean, over the finite ones alone, overstates the bound."""
    ratio, mean = read["log_ratio"], read["log_ratio"]["mean"]
    shown = "none" if mean is None else (f"{mean:.3g}" + ("" if ratio["standard_error"] is None
                                                         else f" +/- {ratio['standard_error']:.2g}"))
    left = int(ratio.get("left_out") or 0)
    note = (f" ({left:,} of its {left + int(ratio['observations']):,} differences not finite, left out: the mean, "
            f"over the finite ones alone, overstates the bound)" if left else "")
    return (f"[identifiability] the design '{name}', reading {', '.join(read['variables'])}: "
            f"{read['observations']['read']:,} observations read, a log ratio of {shown} nats{note}, drawn in "
            f"training {read['drawn_share']:.2%} of the time" + (", rarely." if read["rarely_drawn"] else "."))


def _plain(value):
    """``value`` with every number that is not finite read as None, as a record carries it."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@torch.no_grad()
@public_entry
def report_sets(cfg, posterior, *, designs=None, threshold=None, confirming=(),
                observations: int = set_calibration.OBSERVATIONS, n_samples: int = set_calibration.N_SAMPLES,
                seed: "int | None" = None, device="cuda", name: str = "", note: str = "", store=None,
                if_name_taken: str = "refuse"):
    """The identifiability report of the set posterior ``posterior`` (a ``LoadedSetPosterior``), the module's account:
    read at the designs ``designs`` names (experiments' names; the pass rule's three for None, a narrowed posterior's
    round's alone) with each subset of its variables, ``observations`` observations simulated on the card ``device``
    from the seed ``seed`` (one drawn and recorded when None), ``n_samples`` draws of each; given ``threshold``, the
    claims that a variable is needed for a parameter, each read again with the posteriors ``confirming``
    (``LoadedSetPosterior`` each), trained without one variable each. The record is written to ``store`` (the
    process's store when None) under ``name``, with ``note`` (``if_name_taken`` says what is done with a name another
    diagnostic takes meanwhile), and read back.

    Refused before anything is simulated: a number of observations or of draws below 1, each under its own key; a
    device that is not a card, under the device; a threshold that is not a number above 0 and at most 1, and a
    confirming posterior with no threshold, under the threshold; a seed out of its range; a name that is taken; a text,
    no name, a name given twice or a bench experiment's for the designs, and a name for a narrowed posterior's, under
    the design, and a design the posterior cannot be read at as a calibration refuses it; a confirming posterior that
    cannot confirm (``_confirming``), under the confirming posterior; a prior the posterior was trained from that
    cannot be read, under the posterior; and no card available, under the device."""
    store = resolve_store(store)
    count = require_at_least("observations", observations, 1)
    n = require_at_least("n_samples", n_samples, 1)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"The identifiability report of a set posterior simulates its observations on the card alone; "
                      f"got the device {device!r}.", field="device")
    threshold = _threshold(threshold)
    confirming = tuple(confirming or ())
    if confirming and threshold is None:
        raise Refusal("A confirming posterior confirms the claims a threshold makes; with no threshold there is no "
                      "claim to confirm.", field="threshold")
    drawn = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn else seed)
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    every, drawn_sets = _subsets(posterior)
    chosen = _named(cfg, posterior, designs)
    planned = []
    for design_name, experiment in chosen:
        digest = set_calibration.design_digest(experiment)
        rows = [(subset, set_calibration.design_of(cfg, posterior, experiment, variables=subset)
                 if subset in drawn_sets else None) for subset in every]
        planned.append((design_name, experiment, digest, rows))
    confirmed = _confirming(cfg, posterior, confirming, chosen)
    label = posterior.name or posterior.id
    reference = posterior.manifest.parents.get("prior")
    try:
        prior = set_records.load_training_prior(store, cfg, reference)
    except Refusal as error:
        raise Refusal(f"The posterior '{label}' was trained from the prior {reference!r}, which cannot be read: "
                      f"{str(error).rstrip('.')}.", field="posterior") from None
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and the identifiability report of a set posterior "
                      "simulates its observations on the card.", field="device")
    names = list(cfg.params_dict) + list(cfg.rescale_params)
    log.info(f"[identifiability] the report of the posterior '{label}' at the designs "
             f"{', '.join(repr(one) for one, _e in chosen)}: {count:,} observations simulated at each design and "
             f"subset of its variables its training drew, {n:,} draws each, seed {seed}"
             + (" (drawn)." if drawn else "."))
    read_designs, narrowing, rarely, spread = [], {}, set(), None
    narrowed = set_inference.narrowed_region(posterior) is not None
    drawn = None
    with set_calibration.drawn_inside(posterior):
        draws = set_calibration.row_draws(cfg, posterior, prior)
        for design_name, experiment, digest, rows in planned:
            prior_cov = None
            subsets = []
            for subset, designs_rows in rows:
                if designs_rows is None:
                    subsets.append({"variables": list(subset), "readable": False})
                    continue
                if prior_cov is None:
                    prior_cov = _prior_covariance(cfg, draws, designs_rows, seed=seed)
                if drawn is None and not narrowed:
                    drawn = _drawn(posterior, seed=seed)
                read = _subset_read(cfg, posterior, prior, draws, designs_rows, prior_cov, subset=subset, count=count,
                                    n=n, seed=seed, card=card, names=names, drawn=drawn)
                log.info(_said(design_name, read))
                set_calibration.say_lost(read["non_finite_draws"],
                                         f" at the design '{design_name}', reading {', '.join(subset)}")
                subsets.append(read)
                narrowing[(design_name, subset)] = (
                    None if not read["observations"]["read"]
                    else {entry["name"]: entry["narrowing"] for entry in read["parameters"]})
                if read["rarely_drawn"]:
                    rarely.add((design_name, subset))
            own = _spreads(prior_cov, names)         # every design reads the posterior's whole set at least
            spread = own if spread is None else spread
            read_designs.append({"name": design_name, "sha256": digest, "subsets": subsets,
                                 **({} if own == spread else {"spread": own})})
    variables = [channel.name for channel in posterior.experiment.channels]
    claims, not_judged = (([], []) if threshold is None
                          else needed_claims(narrowing, variables, names, threshold, rarely=rarely))
    confirming_read, by_variable = [], {}
    for variable, other, at in confirmed:
        label_of = other.name or other.id
        log.info(f"[identifiability] confirming the claims on {variable} with the posterior '{label_of}', trained "
                 f"without it.")
        entries, held = [], {}
        for design_name, _experiment, designs_rows, digest in at:
            _simulated, _representation, results, _hook = _simulated_read(cfg, other, prior, designs_rows, count=count,
                                                                         n=n, seed=seed, card=card, names=names)
            del _simulated, _representation
            set_calibration.say_lost(results["non_finite_draws"],
                                     f" of the posterior '{label_of}', trained without {variable}, at the design "
                                     f"'{design_name}'")
            parameters = [{"name": entry["name"], "narrowing": entry["narrowing"]} for entry in results["parameters"]]
            entries.append({"name": design_name, "sha256": digest, "parameters": parameters})
            held[design_name] = (None if not results["observations"]["read"]
                                 else {entry["name"]: entry["narrowing"] for entry in parameters})
        confirming_read.append({"variable": variable, "posterior": other.id, "designs": entries})
        by_variable[variable] = held
    if threshold is not None:
        claims = confirmations(claims, by_variable, threshold)
        for claim in claims:
            log.info(_claim_said(claim, threshold, by_variable))
        for entry in not_judged:
            log.info(f"[identifiability] {entry['variable']} cannot be judged"
                     + (f" for {entry['parameter']}" if "parameter" in entry else "") + f": {entry['reason']}.")
    flags = identifiability.logged(cfg)
    results = {"mode": "sets", "what": VARIANT, "seed": seed, "observations": count, "n_samples": n,
               "threshold": threshold,
               "coordinates": {"logged": [one for one, flag in zip(names, flags) if flag],
                               "linear": [one for one, flag in zip(names, flags) if not flag], "spread": spread},
               "designs": read_designs, "claims": claims, "not_judged": not_judged, "confirming": confirming_read,
               "limits": list(LIMITS)}
    if set_inference.narrowed_region(posterior) is not None:
        results["accepted"] = set_inference.accepted_of(posterior)
    results = _plain(results)
    settings = {"posterior": posterior.id, "designs": [one for one, _e in chosen], "threshold": threshold,
                "confirming": [other.id for _v, other, _at in confirmed], "observations": count, "n_samples": n,
                "seed": seed, "device": str(card)}
    parents = {"posterior": posterior.id, "prior": prior.id,
               **{f"{CONFIRMING}{variable}": other.id for variable, other, _at in confirmed}}
    with store.create("diagnostic", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = parents
        w.config.update(settings)
        w.body = {"diagnostic": "sets", "variant": VARIANT, "settings": settings, "results": results}
    return store.load_diagnostic(w.id)
