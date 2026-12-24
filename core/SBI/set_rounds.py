"""Narrowing rounds of a set posterior (core/SBI/set_records.py): a region drawn along the posterior's own principal axes
from its draws at one observation, and a posterior trained on rows drawn from the prior restricted to that region, at
the observation's design with the variables the observation records, written as a narrowed posterior of its own.

THE REGION (``SetRegion``, ``region_of``). The parent posterior reads the observation's recordings as an inference
reads them (``set_inference.recorded``, ``set_inference.observed_batch``, ``set_inference.read``) and is drawn from
``N_SAMPLES`` times given them, unweighted, in the coordinates its flow was trained in: its latent coordinates z-scored
by its own mean and spread. The draws come from torch's generators seeded from the observation's digest, the level,
the count of directions and the number of draws (``drawn_at``), which are left as they were: the same observation gives
the same region, bit for bit, and another another. A draw that is not finite is left out and counted. The region's axes
are the remaining draws' principal axes, the eigenvectors of their covariance, in ascending variance, each column's
largest entry made positive, so that the first is the direction the observation constrains best; the region is the box,
along the first ``n_directions`` of them, from the draws' quantile at half of one less the level to the one at one less
that: the central interval of the level's mass along each. Along the rest it is the whole line. A point that is not
finite is never inside. There is no rotation of the box's parameters: the axes are the parent's own, in its own
coordinates, and the region holds that basis whole (the axes, the parent's mean and spread, and the parent by its id),
so that it is enforced only in the basis it was measured in (``SetRegion.check_basis``). It holds too the level, the
count of directions, the observation's digest, its design (each recording's condition record and frames, in their
order), for a parent of several variables the variables the observation's recordings record, in the experiment's
order (a parent of one variable's region names none), the fingerprint of the prior the parent was trained from, and
the draws made and left out. Its record
(``SetRegion.as_body``) is what the narrowed posterior's record and its kept training hold, its digest
(``SetRegion.digest``) the sha256 of that record's text, in its keys' order, cut to 16 hexadecimal digits.

THE ROUND (``round_sets``). The rows are drawn from the prior the parent was trained from, restricted to the region,
nothing reweighted, every row at the observation's design and keeping exactly the variables its recordings record, a
variable they leave out hidden in every row as a training hides one, and trained on as a set training trains
(``set_training.trained_posterior``, which says how a round's rows are drawn and checked). Before anything is drawn or
trained, a round refuses: a level outside (0, 1), under the level; a count of directions that is not a whole number
from 1 to the box's parameters, under the directions; a device that is none, under the device; a model's file that is
not the one that was read, under the model (``set_models.refuse_a_file_changed``); a device that is not a card, under
the device; a parent or an observation of another model, each under its own key; a prior that is not the one the
parent was trained from, under the prior; and a narrowed parent drawn around another observation, or at another
design or with other variables, under the observation, which no consent reads. The observation is checked against the
parent as the region is drawn, one that records variables the parent's training never drew together among what is
refused, under the observation. A level below ``WARN_BELOW`` is warned about. A round resumed from its kept training
resumes in the region its rows were drawn in, read from its kept record, at its design and its variables, and is
refused a parent of another basis, under the posterior, another level or count of directions, each under its own key,
or another observation or one of other variables, under the observation. The round's training is then the set
trainer's, a seed out of its range, a taken name and the rest of its refusals among it.

A ROUND OF AN AVERAGE. An averaged parent (core/SBI/set_average.py), K trainings of one design read as one, is narrowed
as one posterior: its region is drawn once, from the average's own draws, in its coordinates, the first member's, the
average its parent; then K trainings are trained in that region, in turn, each a narrowing round's training as above
handed its place in an average (``set_average.train_in_turn``, which a set training's average shares), their seeds the
seed given and those after it, or K drawn distinct when none is given, and their names the round's followed by ``_``
and the training's number, each checked before the region is drawn; and they are averaged under the round's name into
a narrowed average, the trainings read under the round's own consent to read the narrowed trainings it trained, which
the average's record names; it is read back as a narrowed posterior is, only with the consent to read one. The count K
is the parent's, never given. A stop or a failure carries the trainings finished as ``finished`` beside the kept
training. A kept training of a round of an average is resumed in the region its kept record holds, never drawn again,
the trainings after it trained there and the average written, refused under the kept training, before anything is
trained, beside the refusals of a resumed average's training (another seed or name, a training finished before it gone
or unreadable, or trained on an experiment that differs from the parent's): a kept round of one training, and a
training finished before it narrowed in another region; and, under the observation, a training finished before it
narrowed around another observation record than the one given, even one of the same recordings
(``set_average.refuse_another_observation``, the one comparison the average makes, since its record names one
observation among its parents, every training's own). A stop between two trainings keeps no training: the round is
continued after its last finished training (``continue_after``, a posterior's name or id, never beside
``resume_fit``), in the region that training's record holds, never drawn again, the trainings after it trained there
from the round's seeds and under its names and the average written, as a round never stopped would. Refused before
anything is trained, as a continued averaged training is (``set_average.continued_turn``: its average written, the
training to continue after or one finished before it gone or unreadable, each read through the set posterior loader
under the round's own consent, a later one finished, the next one kept, another seed or name, or settings other than
those it was trained with), and, under the training to continue after, beside a kept training to resume, for a parent
of one training, a training of an average that is no round's, one whose record holds no region that can be read, and
one a training finished before which was narrowed in another region; and, as a resumed round is, a parent of another
basis, under the posterior, and another level, count of directions or observation than the region's, or a training
finished narrowed around another observation record than the one given, each under its own key.

THE TRUTH. On an observation simulated from a known truth (``set_inference.write_set_observation`` given it), the
truth is put in the parent's coordinates through the box's bijection built with the parent's own log box, and the
round records, for each direction narrowed, the region's box along it, the truth's place along it and whether it lies
inside (``SetRegion.containment``); a direction it lies outside is warned about, and the round goes on. A bench
observation has no truth, and none is recorded.

THE RECORD. The narrowed posterior's record (``set_records.write_set_posterior``) is not amortized and holds the
region's record as its truncation; its parents are the prior, the parent posterior and the observation, and its
fingerprints the observation's digest beside the prior's; its training holds the round's record (the truth, the share
of the prior the region keeps and the share of that inside the fine-step guard at the design) and the consents the
parent was read under. It is read back only with the consent to read a narrowed posterior, and then reads only
recordings of its round's design and its round's variables, another observation's only with the consent to read one
(``set_inference.narrowed_reading``); its checks draw their truths inside its region at its design and with its
variables (core/SBI/set_calibration.py).

Every knob is an argument; the store's records are the only files written. The command line's ``sets round``
(core/tool/sets.py) reaches this module, and so does the window: its Narrowing round step starts a round, resumes a
kept one and continues one whose average was begun, and its Training step continues the round of an average begun.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, replace

import torch

from core import rng
from core.artifacts.store import Accept, check_if_name_taken, resolve_store
from core.config import named_device
from core.refusals import Refusal, require_at_least, require_between
from core.runs import public_entry
from core.SBI import (design_draws, reparam, set_average, set_fit_state, set_inference, set_models, set_training,
                      truncate)

log = logging.getLogger(__name__)

#: The draws of the parent at the observation the region is measured on.
N_SAMPLES = 20_000
#: The level below which a round is warned about: a region of a lower level leaves more of the posterior's mass out.
WARN_BELOW = 0.99


# ── the region ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _tensor(value) -> torch.Tensor:
    return torch.as_tensor(value).detach().to("cpu", torch.float64).clone()


@dataclass(frozen=True, eq=False)
class SetRegion:
    """A narrowing round's region (the module's account): ``axes``, (parameters, parameters) float64, the parent's
    principal axes as columns, in ascending variance, in its z-scored coordinates; ``lo`` and ``hi``, (n_directions,),
    the box along the first ``n_directions`` of them; ``theta_mean`` and ``theta_std``, the parent's z-scoring;
    ``level``; ``parent``, the parent's id; ``observation_digest`` and ``design``, the observation's digest and its
    design (each recording's ``{"condition": its record or None, "frames": its frames}``, in order);
    ``prior_fingerprint``, that of the prior the parent was trained from; ``left_out`` and ``drawn``, the draws
    left out as not finite and the draws made; and ``variables``, the variables the observation's recordings record,
    in the experiment's order, for a parent of several variables, empty for one of one."""
    axes: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    theta_mean: torch.Tensor
    theta_std: torch.Tensor
    level: float
    n_directions: int
    parent: str
    observation_digest: str
    design: tuple
    prior_fingerprint: "str | None" = None
    left_out: int = 0
    drawn: int = 0
    variables: tuple = ()

    def __post_init__(self):
        for name in ("axes", "lo", "hi", "theta_mean", "theta_std"):
            object.__setattr__(self, name, _tensor(getattr(self, name)))
        object.__setattr__(self, "design", tuple({"condition": slot["condition"], "frames": int(slot["frames"])}
                                                 for slot in self.design))
        object.__setattr__(self, "level", float(self.level))
        object.__setattr__(self, "n_directions", int(self.n_directions))
        object.__setattr__(self, "variables", tuple(self.variables))

    def contains(self, latent: torch.Tensor) -> torch.Tensor:
        """Whether each row of ``latent`` (rows, the latent coordinates, unscored) lies inside the region
        (``set_training.inside_region``): (rows,) bool on the processor."""
        return set_training.inside_region(self, latent)

    def containment(self, latent: torch.Tensor) -> list[dict]:
        """Where the point ``latent`` (the latent coordinates, unscored) lies along each direction narrowed: its
        ``direction``, from 0, the best constrained; the region's ``lo`` and ``hi`` along it; the point's ``value``
        there, None when it is not finite; and whether it lies ``inside``, both ends included, None with no value."""
        point = latent.detach().to("cpu", torch.float64).reshape(-1)
        along = (((point - self.theta_mean) / self.theta_std)[None] @ self.axes)[0, :int(self.lo.shape[0])]
        entries = []
        for direction, (value, lo, hi) in enumerate(zip(along.tolist(), self.lo.tolist(), self.hi.tolist())):
            finite = math.isfinite(value)
            entries.append({"direction": direction, "lo": lo, "hi": hi, "value": value if finite else None,
                            "inside": (lo <= value <= hi) if finite else None})
        return entries

    def check_basis(self, posterior) -> None:
        """Refuse, under the posterior, a ``posterior`` that is not the region's parent in the basis it was measured
        in: another posterior, or the same one z-scoring its coordinates otherwise, bit for bit."""
        label = posterior.name or posterior.id
        if posterior.id != self.parent:
            raise Refusal(f"The region was drawn from the posterior {self.parent}, and the posterior given is "
                          f"'{label}': a region is enforced only in the coordinates of the posterior it was measured "
                          f"in.", field="posterior")
        if not (torch.equal(_tensor(posterior.theta_mean), self.theta_mean)
                and torch.equal(_tensor(posterior.theta_std), self.theta_std)):
            raise Refusal(f"The posterior '{label}' z-scores its parameters otherwise than when the region was drawn "
                          f"from it: a region is enforced only in the coordinates it was measured in.",
                          field="posterior")

    def as_body(self) -> dict:
        """The region's record, as the narrowed posterior's record and its kept training hold it; its ``variables``
        only when it names some."""
        return {"basis": "principal axes", "orientation": "columns",
                "axes": self.axes.tolist(), "lo": self.lo.tolist(), "hi": self.hi.tolist(),
                "theta_mean": self.theta_mean.tolist(), "theta_std": self.theta_std.tolist(),
                "level": self.level, "n_directions": self.n_directions, "parent": self.parent,
                "observation_digest": self.observation_digest, "design": [dict(slot) for slot in self.design],
                "prior_fingerprint": self.prior_fingerprint, "left_out": int(self.left_out),
                "drawn": int(self.drawn), **({"variables": list(self.variables)} if self.variables else {})}

    def digest(self) -> str:
        """16 hexadecimal digits of the sha256 of the region's record's text, its keys in order."""
        text = json.dumps(self.as_body(), sort_keys=True, allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_body(cls, body: dict) -> "SetRegion":
        """The region a record holds (``as_body``'s). A KeyError, a TypeError or a ValueError for a record that is not
        one: a part missing, parts of shapes that do not fit together, or variables that are not a list of names, each
        once."""
        if body.get("basis") != "principal axes" or body.get("orientation") != "columns":
            raise ValueError("the record is not a region along principal axes held as columns")
        axes, lo, hi = (torch.tensor(body[key], dtype=torch.float64) for key in ("axes", "lo", "hi"))
        mean, std = (torch.tensor(body[key], dtype=torch.float64) for key in ("theta_mean", "theta_std"))
        p, k = int(mean.shape[0]) if mean.dim() == 1 else -1, int(body["n_directions"])
        if (mean.dim() != 1 or tuple(std.shape) != (p,) or tuple(axes.shape) != (p, p) or not 1 <= k <= p
                or tuple(lo.shape) != (k,) or tuple(hi.shape) != (k,)):
            raise ValueError("the region's parts are not of shapes that fit together")
        design = tuple({"condition": slot["condition"], "frames": int(slot["frames"])} for slot in body["design"])
        variables = body.get("variables", [])
        if "variables" in body and (not isinstance(variables, list) or not variables
                                    or not all(isinstance(name, str) for name in variables)
                                    or len(set(variables)) != len(variables)):
            raise ValueError("the region's variables are not a list of names, each once")
        return cls(axes=axes, lo=lo, hi=hi, theta_mean=mean, theta_std=std, level=float(body["level"]),
                   n_directions=k, parent=str(body["parent"]), observation_digest=str(body["observation_digest"]),
                   design=design, prior_fingerprint=body["prior_fingerprint"], left_out=int(body["left_out"]),
                   drawn=int(body["drawn"]), variables=tuple(variables))


def designs_at(region: SetRegion, posterior) -> design_draws.Designs:
    """The one design of the observation ``region`` was drawn around, as a row of designs of ``posterior``'s family
    (``design_draws.designs_of``), each recording's condition rebuilt from its record (``set_inference.condition_of``)
    and its frames, in their order; it keeps the variables the region names, every one of the posterior's experiment
    for a region that names none, as one of a posterior of one variable names none."""
    conditions = {}
    for slot in region.design:
        if slot["condition"] is not None:
            conditions.setdefault(slot["condition"]["name"], set_inference.condition_of(slot["condition"]))
    experiment = replace(posterior.experiment, family=posterior.family, conditions=tuple(conditions.values()))
    return design_draws.designs_of(experiment, [(None if slot["condition"] is None else slot["condition"]["name"],
                                                 int(slot["frames"])) for slot in region.design],
                                   variables=region.variables or None)


def _draw_seed(digest: str, level: float, n_directions: int, n_samples: int) -> int:
    text = f"{digest}|{float(level)!r}|{int(n_directions)}|{int(n_samples)}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16) % 2 ** 63


@torch.no_grad()
def drawn_at(estimator, representation: torch.Tensor, digest: str, *, level: float, n_directions: int,
             n_samples: int = N_SAMPLES) -> torch.Tensor:
    """``n_samples`` draws of the flow ``estimator`` given ``representation`` (1, width), in the coordinates it was
    trained in, from torch's generators on the representation's device and the processor seeded from the observation's
    ``digest``, the ``level``, the count of directions and the number of draws, and left as they were: (n_samples,
    parameters) float64 on the processor."""
    with rng.seeded(_draw_seed(digest, level, n_directions, n_samples), representation.device):
        drawn = estimator.sample((int(n_samples),), representation)[:, 0, :]
    return drawn.detach().to("cpu", torch.float64)


def principal_region(drawn: torch.Tensor, *, level: float, n_directions: int, theta_mean, theta_std, parent: str,
                     observation_digest: str, design, prior_fingerprint, variables=()) -> SetRegion:
    """The region of the draws ``drawn`` (draws, parameters), in the parent's z-scored coordinates (the module's
    account): a draw that is not finite left out and counted; the rest's principal axes in ascending variance, each
    column's largest entry positive; and the central interval of the ``level``'s mass along the first
    ``n_directions``. ``variables`` are those the region names (``SetRegion``). Refused under the observation when fewer
    than two draws are finite."""
    drawn = drawn.detach().to("cpu", torch.float64)
    finite = torch.isfinite(drawn).all(dim=1)
    kept = drawn[finite]
    if int(kept.shape[0]) < 2:
        raise Refusal(f"Of {int(drawn.shape[0]):,} draws of the posterior at the observation, {int(kept.shape[0])} "
                      f"{'is' if int(kept.shape[0]) == 1 else 'are'} finite: no region can be measured on them.",
                      field="observation")
    _values, vectors = torch.linalg.eigh(torch.cov(kept.T))
    largest = vectors.gather(0, vectors.abs().argmax(dim=0, keepdim=True))
    axes = vectors * torch.where(largest < 0, -1.0, 1.0).to(vectors.dtype)
    k = int(n_directions)
    tail = (1.0 - float(level)) / 2.0
    q = torch.quantile((kept @ axes)[:, :k], torch.tensor([tail, 1.0 - tail], dtype=torch.float64), dim=0)
    return SetRegion(axes=axes, lo=q[0], hi=q[1], theta_mean=theta_mean, theta_std=theta_std, level=float(level),
                     n_directions=k, parent=parent, observation_digest=observation_digest, design=tuple(design),
                     prior_fingerprint=prior_fingerprint, left_out=int((~finite).sum()), drawn=int(drawn.shape[0]),
                     variables=tuple(variables))


def _recorded_by(parent, observation) -> tuple:
    """The variables a region of ``parent`` around ``observation`` names: those the observation's recordings record, in
    the experiment's order, for a parent of several variables; none for one of one."""
    if len(parent.experiment.channels) == 1:
        return ()
    return tuple(observation.variables)


def region_of(cfg, parent, observation, *, level: float = truncate.DEFAULT_HPD,
              n_directions: int = truncate.DEFAULT_N_DIRECTIONS, n_samples: int = N_SAMPLES) -> SetRegion:
    """The region of the set posterior ``parent`` at the recorded ``observation`` (a
    ``set_inference.LoadedSetObservation``), at ``level`` along ``n_directions`` of its principal axes, measured on
    ``n_samples`` draws (the module's account), naming the variables the observation records for a parent of several.
    The observation is checked against the parent as an inference checks its recordings, each refusal under the
    observation, a model that is not one of one's own under the model."""
    experiment, observed = set_inference.recorded(cfg, parent, observation)
    batch, tags = set_inference.observed_batch(cfg, parent, experiment, observed,
                                               variables=list(getattr(observation, "variables", ())) or None)
    try:
        representation, _readings = set_inference.read(parent, batch, tags, observed)
    except Refusal as error:
        raise Refusal(str(error), field="observation") from None
    drawn = drawn_at(parent.estimator, representation, observation.digest, level=level, n_directions=n_directions,
                     n_samples=n_samples)
    return principal_region(drawn, level=level, n_directions=n_directions, theta_mean=parent.theta_mean,
                            theta_std=parent.theta_std, parent=parent.id, observation_digest=observation.digest,
                            design=set_inference.slots_of(observed),
                            prior_fingerprint=parent.manifest.fingerprints.get("gmm"),
                            variables=_recorded_by(parent, observation))


# ── the round ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _truth_of(cfg, observation) -> "torch.Tensor | None":
    """The truth a simulated observation was simulated from, in the box's order, float64; None for a bench one."""
    source = observation.manifest.body.get("source") or {}
    if source.get("kind") != "simulated":
        return None
    try:
        values = ([float(source["params"][key]) for key in cfg.params_dict]
                  + [float(source["rescale"][key]) for key in cfg.rescale_params])
    except (KeyError, TypeError, ValueError):
        label = observation.name or observation.id
        raise Refusal(f"The observation '{label}' was simulated, and its record does not hold the truth it was "
                      f"simulated from for every parameter of this box.", field="observation") from None
    return torch.tensor(values, dtype=torch.float64)


def _truth_record(cfg, parent, observation, region: SetRegion) -> "list | None":
    """Where a simulated observation's truth lies along each direction narrowed (``SetRegion.containment``), a
    direction it lies outside warned about; None for a bench observation."""
    truth = _truth_of(cfg, observation)
    if truth is None:
        return None
    transform = reparam.build_inferred_bijection(cfg, log_params=list(parent.manifest.body["transform"]["log_params"]))
    moved = truth.to(device=reparam.transform_device(transform), dtype=cfg.hw.dtype)[None]
    latent = transform.inv(moved).detach().to("cpu", torch.float64)
    entries = region.containment(latent)
    outside = [entry for entry in entries if entry["inside"] is not True]
    if outside:
        said = "; ".join(f"direction {entry['direction']}: "
                         + ("not a finite number" if entry["value"] is None else
                            f"{entry['value']:.4g}, the region {entry['lo']:.4g} to {entry['hi']:.4g}")
                         for entry in outside)
        log.warning(f"[sets] the truth the observation '{observation.name or observation.id}' was simulated from lies "
                    f"outside the region along {len(outside)} of its {len(entries)} directions (counted from 0, the "
                    f"best constrained): {said}. The round goes on; a posterior trained inside the region cannot "
                    f"place mass on that truth.")
    return entries


@public_entry
def round_sets(cfg, parent, prior, observation, *, hpd_level: float = truncate.DEFAULT_HPD,
               n_directions: int = truncate.DEFAULT_N_DIRECTIONS, seed: "int | None", wall_s: "float | None" = None,
               pass_rows: "int | None" = None, validation_rows: "int | None" = None, batch_frames: "int | None" = None,
               call_frames: "int | None" = None, max_passes: "int | None" = None, device: str = "cuda",
               name: str = "", note: str = "", store=None, resume_fit: "str | None" = None,
               continue_after: "str | None" = None, if_name_taken: str = "refuse"):
    """A narrowing round of the set posterior ``parent`` (a ``LoadedSetPosterior``, trained from ``prior``, a
    ``LoadedPrior``) at the recorded ``observation`` (a ``set_inference.LoadedSetObservation``), the module's account:
    its region at ``hpd_level`` along ``n_directions`` of the parent's principal axes, and a posterior trained on rows
    drawn inside it at the observation's design, each keeping the variables the observation records, from ``seed``, on
    the card ``device``, with the set trainer's knobs
    (``set_training.train_sets``: ``wall_s``, ``pass_rows``, ``validation_rows``, ``batch_frames``, ``call_frames``,
    ``max_passes``), written to ``store`` (the process's store when None) under ``name``, with ``note``
    (``if_name_taken`` says what is done with a name another posterior takes meanwhile), and read back narrowed.
    ``resume_fit`` names a kept round to resume, in the region its rows were drawn in. An averaged parent is narrowed
    into as many trainings as it has members, averaged under ``name`` (the module's account of a round of an average),
    ``seed`` the first training's, or None for seeds drawn, or for a resumed or continued training's own;
    ``continue_after`` names the last finished training of such a round stopped between two of its trainings, after
    which it is continued in the region that training's record holds.

    Refused before the region is drawn or anything trained, as the module says; a stop or a failure once a pass is kept
    leaves the kept round, which the exception carries as ``kept_fit``, and a round of an average carries the trainings
    finished as ``finished``."""
    store = resolve_store(store)
    level = require_between("hpd_level", hpd_level, 0.0, 1.0, open_lo=True, open_hi=True)
    p = len(cfg.params_dict) + len(cfg.rescale_params)
    k = require_at_least("n_directions", n_directions, 1)
    if k > p:
        raise Refusal(f"The directions to narrow are at most the box's {p} parameters; got {k}.",
                      field="n_directions")
    if level < WARN_BELOW:
        log.warning(f"[sets] a region at the level {level:g}, below {WARN_BELOW:g}, leaves out more of the posterior's "
                    f"mass along each direction narrowed than the {truncate.DEFAULT_HPD:g} a round is drawn at by "
                    f"default: a truth may fall outside it more often.")
    named = named_device(device)
    set_models.refuse_a_file_changed(cfg.model)
    if named.type != "cuda":
        raise Refusal(f"A narrowing round simulates its rows and trains on the card alone; got the device {device!r}.",
                      field="device")
    cfg = cfg.at_frame_interval(parent.experiment.frame_interval)
    parent_label = parent.name or parent.id
    trainings = len(tuple(getattr(parent, "members", None) or ()))
    observation_label = observation.name or observation.id
    if parent.manifest.config.get("model") != cfg.model:
        raise Refusal(f"The posterior '{parent_label}' was trained for the model {parent.manifest.config.get('model')},"
                      f" and this configuration is of {cfg.model}.", field="posterior")
    if observation.manifest.config.get("model") != cfg.model:
        raise Refusal(f"The observation '{observation_label}' was recorded for the model "
                      f"{observation.manifest.config.get('model')}, and this configuration is of {cfg.model}.",
                      field="observation")
    if parent.manifest.parents.get("prior") != prior.id:
        raise Refusal(f"The posterior '{parent_label}' was trained from the prior "
                      f"{parent.manifest.parents.get('prior')}, and the prior given is {prior.name or prior.id}: a "
                      f"round draws its rows from the prior its parent was trained from.", field="prior")
    held = set_inference.narrowed_region(parent)
    if held is not None:
        if held.observation_digest != observation.digest:
            raise Refusal(f"The posterior '{parent_label}' was narrowed around the observation of digest "
                          f"{held.observation_digest}, and the observation '{observation_label}' has the digest "
                          f"{observation.digest}: a further round narrows around the observation its parent was "
                          f"narrowed around alone.", field="observation")
        observed = [one for one in observation.recordings]
        set_inference.refuse_another_design(parent, set_inference.slots_of(observed),
                                            [f"Recording {number} of the observation '{observation_label}'"
                                             for number in range(1, len(observed) + 1)], field="observation",
                                            variables=observation.variables)
    set_average.refuse_resume_beside_continuation(resume_fit, continue_after)
    if continue_after is not None and not trainings:
        raise Refusal(f"The posterior '{parent_label}' is a training of its own: its round is one training, and no "
                      f"training of it is continued after.", field="continue_after")
    turn = None
    if trainings:
        check_if_name_taken(if_name_taken)
    else:
        seed = rng.require_seed(seed)
        store.assert_name_free("posterior", name)
        check_if_name_taken(if_name_taken)
    given = dict(sets=tuple((one.set.name, tuple(one.names)) for one in parent.sets),
                 learned=bool(parent.encoder.learned), wall_s=wall_s, pass_rows=pass_rows,
                 validation_rows=validation_rows, batch_frames=batch_frames, call_frames=call_frames,
                 max_passes=max_passes, device=device, note=note, store=store, if_name_taken=if_name_taken)
    # the round's own consent to read the narrowed trainings it trains, which its average's record names
    accept = Accept(truncated=True)
    if resume_fit is not None:
        kept = set_fit_state.kept_set_fit(store, resume_fit)
        try:
            region = SetRegion.from_body(kept.region)
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            raise Refusal(f"The kept training {kept.id} cannot be resumed as a narrowing round: it holds no region "
                          f"its rows were drawn in that can be read.", field="resume_fit") from None
        _held_in(region, parent, observation, level=level, k=k, who=f"The kept round {kept.id}", goes="resumes")
        if trainings:
            turn = _resumed_turn(cfg, parent, kept, region, observation, trainings=trainings, seed=seed, name=name,
                                 store=store, if_name_taken=if_name_taken, accept=accept)
        log.info(f"[sets] resuming the kept round {kept.id} in the region its rows were drawn in, {region.digest()}.")
    elif continue_after is not None:
        m, place, said = set_average.continued_record(store, continue_after, narrowed=True)
        try:
            region = SetRegion.from_body(m.body["truncation"])
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as error:
            raise Refusal(f"{said}, and the region its round drew its rows in cannot be read from its record "
                          f"({error!r}): it was changed since it was written.", field="continue_after") from None
        _held_in(region, parent, observation, level=level, k=k, who=f"The posterior '{m.name or m.id}'",
                 goes="is continued")
        knobs = set_training.resolved_knobs(**{key: given[key] for key in ("wall_s", "pass_rows", "validation_rows",
                                                                           "batch_frames", "call_frames",
                                                                           "max_passes")})
        turn = set_average.continued_turn(store, cfg, m, place, said, prior, parent.experiment, trainings=trainings,
                                          seed=seed, name=name, sets=given["sets"], learned=given["learned"],
                                          knobs=knobs, if_name_taken=if_name_taken, accept=accept)
        _refuse_another_round(store, turn.finished, region, observation,
                              f"The round continued after the posterior '{m.name or m.id}' goes on")
        log.info(f"[sets] continuing the round of the average '{parent_label}' after its training "
                 f"'{m.name or m.id}', in the region its rows were drawn in, {region.digest()}.")
    else:
        if trainings:
            turn = set_average.fresh_turn(store, trainings=trainings, seed=seed, name=name, if_name_taken=if_name_taken)
        region = region_of(cfg, parent, observation, level=level, n_directions=k)
        log.info(f"[sets] the region of the posterior '{parent_label}' at the observation '{observation_label}': "
                 f"{k} of its {p} principal axes at the level {level:g}, measured on {region.drawn - region.left_out:,} "
                 f"of {region.drawn:,} draws" + (f" ({region.left_out:,} left out, not finite)."
                                                  if region.left_out else "."))
    if region.variables:
        recorded = set_inference.variables_said(region.variables)
        log.info(f"[sets] the observation '{observation_label}' records {recorded}, and so does every recording the round "
                 f"trains on.")
    designs = designs_at(region, parent)
    record = {"truth": _truth_record(cfg, parent, observation, region)}
    narrowing = set_training.Narrowing(region=region, designs=designs, observation=observation.id, record=record,
                                       accepted=tuple(set_inference.accepted_of(parent)))

    def train(*, seed: int, name: str, resume_fit, **place):
        """The round's training, from ``seed`` under ``name``, resuming ``resume_fit``, ``place`` its place in an
        average when it has one."""
        return set_training.trained_posterior(cfg, prior, parent.experiment, seed=seed, name=name,
                                              resume_fit=resume_fit, narrowing=narrowing, **given, **place)

    if turn is None:
        return train(seed=seed, name=name, resume_fit=resume_fit)
    return set_average.train_in_turn(cfg, train, turn, note=note, store=store, if_name_taken=if_name_taken,
                                     accept=accept)


def _held_in(region: SetRegion, parent, observation, *, level: float, k: int, who: str, goes: str) -> None:
    """Refuse a round that goes on in ``region``, the one ``who`` (a kept round, or a finished training of a round)
    drew its rows inside, with ``parent`` at ``observation`` at the ``level`` along ``k`` directions given, when the
    parent is not the region's in its basis, under the posterior, or the level, the count of directions or the
    observation is not the region's, each under its own key, an observation that records other variables than the
    region names among them, since a recording's digest says nothing of the variable its numbers are of: a round
    ``goes`` (resumes, or is continued) in the region it was drawn in."""
    region.check_basis(parent)
    if region.level != level:
        raise Refusal(f"{who} drew its rows inside a region at the level {region.level:g}, and the level given is "
                      f"{level:g}: a round {goes} in the region it was drawn in.", field="hpd_level")
    if region.n_directions != k:
        raise Refusal(f"{who} drew its rows inside a region along {region.n_directions} directions, and {k} are given: "
                      f"a round {goes} in the region it was drawn in.", field="n_directions")
    if region.observation_digest != observation.digest:
        raise Refusal(f"{who} drew its rows inside a region around the observation of digest "
                      f"{region.observation_digest}, and the observation '{observation.name or observation.id}' has "
                      f"the digest {observation.digest}: a round {goes} in the region it was drawn in.",
                      field="observation")
    if region.variables != _recorded_by(parent, observation):
        held = region.variables or tuple(channel.name for channel in parent.experiment.channels)
        raise Refusal(f"{who} drew its rows inside a region around an observation that records "
                      f"{set_inference.variables_said(held)}, and the observation "
                      f"'{observation.name or observation.id}' records "
                      f"{set_inference.variables_said(observation.variables)}: a round {goes} in the region it was "
                      f"drawn in.", field="observation")


def _refuse_another_round(store, finished, region: SetRegion, observation, opening: str, *,
                          field: str = "continue_after") -> None:
    """Refuse a training of ``finished`` (the ids of a round's trainings finished) not narrowed in ``region``, the one
    the round goes on in, under ``field``, or narrowed around another record than ``observation``, the one it goes on
    around, under the observation (``set_average.refuse_another_observation``, the comparison its average makes), each
    before any training; ``opening`` the words that say which round goes on."""
    for ref in finished:
        m = store.get("posterior", ref)
        try:
            digest = SetRegion.from_body(m.body.get("truncation")).digest()
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            digest = None
        if digest != region.digest():
            raise Refusal(f"{opening} in the region its rows were drawn in, {region.digest()}, and the training {ref} "
                          f"finished before it was narrowed in another region: the average of a round holds the "
                          f"trainings of its one region. Run the round again.", field=field)
        set_average.refuse_another_observation(m, observation.id, f"{opening[0].lower()}{opening[1:]}",
                                               field="observation")


def _resumed_turn(cfg, parent, kept, region: SetRegion, observation, *, trainings: int, seed, name: str, store,
                  if_name_taken: str, accept: Accept):
    """The turn a kept round of an average resumes (``set_average.resumed_turn``, its trainings those of the parent's
    experiment, those finished read under ``accept``), refused under the kept training as well when it holds no place
    in an average or when a training finished before it was narrowed in another region than ``region``, the one its
    rows were drawn in, and under the observation when one was narrowed around another record than ``observation``."""
    if kept.config.get("averaging") is None:
        raise Refusal(f"The kept round {kept.id} is a round of a posterior of one training, and the posterior "
                      f"'{parent.name or parent.id}' is an average of {trainings}: resume it with the posterior it was "
                      f"drawn from.", field="resume_fit")
    turn = set_average.resumed_turn(store, cfg, kept, trainings=trainings, seed=seed, name=name,
                                    if_name_taken=if_name_taken, experiment=parent.experiment, accept=accept)
    _refuse_another_round(store, turn.finished, region, observation, f"The kept round {kept.id} resumes",
                          field="resume_fit")
    return turn


# A narrowing round's training draws its rows at the design built here: a kept set training holds this code as loaded.
set_fit_state.remember_loaded(__name__)
