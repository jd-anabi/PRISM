"""A set posterior's record: what the set trainer (core/SBI/set_training.py) writes when its training ends, and how it is
read back; the prior a set training draws from; and the element spread's reading of a batch.

THE RECORD. A record of the store's kind ``posterior`` (``write_set_posterior``), its body's ``mode`` ``"sets"``, so that
today's posterior loader, which reads a posterior of today's modes alone, refuses it by its mode. Its ``conditioning``
holds what the posterior reads and was trained on: the experiment's name, frame interval, channels and family, as the
experiment's file holds them; the statistic sets, each with its version and the numbers chosen from it; whether the
learned part is read; the encoder's shape and the flow's; the simulator's version, the record clock and the step divisor
(1: the clock's own step); the grid of lengths the training drew from; and the representation's width. Its
``transform`` holds the box: the inferred parameters, those in a log box, each one's ends, no rotation, and the mean and
spread the parameters' coordinates were z-scored by. It is amortized, with no truncation; ``training`` says how the
training went. Its parent is the prior, and its ``conditioning`` names, under ``prior``, the prior's id and the model the
prior was made for. Beside the manifest, two files: ``set_posterior.pt``, of format ``FORMAT``, the encoder's and the
flow's states (the encoder's holding its scaling and the range of what its training read), the z-scoring and the element
spread, and ``experiment.json``, the experiment's file.

A NARROWED POSTERIOR, one a narrowing round trained (core/SBI/set_rounds.py), is written as any other but that it is not
amortized: its ``truncation`` holds its region's record (``SetRegion.as_body``: the parent's principal axes, the box
along the first of them, the parent's z-scoring, the level, the count of directions, the parent, the observation's
digest and design, the prior's fingerprint and the draws made and left out); its parents are the prior, the parent
posterior (``parent_posterior``) and the observation, and its fingerprints hold the observation's digest (``x_obs``)
beside the prior's; and its ``training`` holds, under ``round``, the round's record (where the truth of a simulated
observation lies along each direction, the share of the prior the region keeps and the share of that inside the
fine-step guard at the design), and under ``accepted`` the consents the parent was read under.

THE READING (``load_set_posterior``). Refused, under the posterior, before any file but the manifest is read: another
mode, another model, another set of inferred parameters or another order of them, another box, another simulator
version, record clock or step divisor, and a statistic set this version does not know or computes under another version;
a record that lacks a part the reading reads is refused under the posterior too, naming the part. Then each file is
checked against the digest the manifest holds and the experiment is read back from its file; a file of states of
another format than ``FORMAT`` is refused under the posterior, naming its format, before any network is built; and the
encoder and the flow are built in their recorded shapes, on the configuration's device, and their states loaded. A
narrowed posterior's region is read from its record first, refused under the posterior when it cannot be or when its
parent is not the record's parent posterior; then the posterior is refused, under the consent to read a narrowed
posterior, without that consent (an ``Accept``'s ``truncated``), naming the observation its region was drawn around, and
with it read back holding its region, the consent among those it was read under (``accepted``). An amortized posterior
is read as it always was, whatever is accepted, holding no region and no consent. An averaged posterior, one whose
``training`` holds ``averaged`` (core/SBI/set_average.py), is handed, past its mode and its model, to that module's
reading, which reads each of its members by its id through this loader and holds them (``members``); a narrowed
average, the trainings of one narrowing round averaged, has its region read and the consent asked first, as a narrowed
posterior of one training has, and holds them as it holds them.

THE PRIOR A SET TRAINING DRAWS FROM (``load_training_prior``). The prior stage screens a box's parameters with today's
simulator, which drives no entry point, so it makes no prior for a model whose drives enter at its entry points: a set
training of such a model takes the prior it made for another model over the same box, as the typed 3D model takes the
one made for the built-in model whose parameters it shares. A prior made for the configuration's model is loaded by
today's loader. One made for another is loaded by the same loader against a configuration of its own model over this
box, which refuses it when its non-dimensional parameters, their order, their ends or its log mask are not this box's,
and is then refused unless its record's parameters, in their order, its dimensional parameters' ends and its log box
(the parameters placed in a geometric box, by its model's rule) are this configuration's. Every refusal is under the
prior and names what differs; a reference that names no prior is refused under the prior too. Today's loader, every
other caller's, still refuses a prior of another model.

THE ELEMENT SPREAD. The in-distribution check the hybrid representation fits (``hybrid.fit_spread``), on each
recording's element vector: ``element_rows`` lays a batch's recordings out as rows the check reads, each row's trace its
element vector and its numbers, offset and log scale those the encoder read (a number its flag marks as unmeasured read
at the scaling's mean, inside its range), and ``ElementReader`` is the network that reads the element vector back.

THE MODELS A SET TRAINING TRAINS (``trainable_models``, ``twin_of``). A model of one's own that runs at its entry points
(at least one non-dimensional parameter), shares its parameters with a built-in model (``TWINS``: the prior is screened
by that model's stability screen, as the prior above says) and holds at least one experiment file at the top of its
folder of experiments. Neither reads more than the registry and that folder's listing.

Nothing here touches the card but what the configuration's device asks for; of the front ends, the command line's
``sets`` family (core/tool/sets.py) reaches this module, and the window's first step lists the models it trains.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import torch
from torch import nn

from core import cli, config, experiments, registry
from core.artifacts import Accept, provenance
from core.artifacts.store import Loaded, StoreError
from core.Helpers import file_manager
from core.refusals import Refusal
from core.SBI import clock, hybrid, hybrid_training, reparam, statistic_sets
from core.SBI.hybrid import Scaling, Spread
from core.SBI.reduced import Reduced
from core.SBI.set_encoder import SetEncoder, flags_of
from core.Solvers import fused

#: The built-in model each model of one's own a set training trains shares its parameters with, by engine name: its prior
#: is the one made for that model over the same box (``load_training_prior``).
TWINS = {"HAIRBUNDLEGATINGSPRING3D": "NADROWSKI"}


def twin_of(model) -> "str | None":
    """The built-in model ``model`` shares its parameters with (``TWINS``), or None for a model that has none."""
    return TWINS.get(str(model).upper()) if isinstance(model, str) else None


def trainable_models() -> tuple[str, ...]:
    """The models a set training trains, in the registry's order: each registered model of one's own that runs at its
    entry points (compiled, with at least one non-dimensional parameter), has a twin (``twin_of``) and holds at least one
    experiment file at the top of its folder of experiments (``config.experiments_folder``). Reads the registry and the
    folders' listings, nothing else."""
    found = []
    for name in registry.user_model_names():
        spec = registry.get(name)
        compiled = getattr(spec, "compiled", None)
        if compiled is None or len(getattr(compiled, "param_names", ())) < 1 or twin_of(name) is None:
            continue
        folder = config.experiments_folder(name)
        try:
            held = folder.is_dir() and any(path.is_file() and path.suffix == ".json" for path in folder.iterdir())
        except OSError:                      # a folder that cannot be listed holds no experiment to train for
            held = False
        if held:
            found.append(name)
    return tuple(found)


#: The record's file of states, and its file of the experiment.
PAYLOAD = "set_posterior.pt"
EXPERIMENT_FILE = "experiment.json"
#: The format of the file of states: 2 since the encoder's state holds the range of what its training read
#: (``SetEncoder.widen``), which 1 lacked.
FORMAT = 2
#: The step divisor the rows were simulated at: the clock's own step.
STEP_DIVISOR = 1


@dataclass
class LoadedSetPosterior(Loaded):
    """A set posterior read back: ``encoder``, the set encoder (core/SBI/set_encoder.py) holding its scaling;
    ``estimator``, the flow, conditioned on the encoder's representation; ``scaling``, the encoder's; ``theta_mean`` and
    ``theta_std``, float64, the mean and spread the parameters' latent coordinates were z-scored by; ``family``, the
    experiment's family it was trained on; ``sets``, the statistic sets read, each a ``statistic_sets.Chosen``;
    ``spread``, the element spread (``hybrid.Spread``), or None when the training could not fit one;
    ``experiment``, the experiment read back from the record; ``region``, a narrowed posterior's region
    (``set_rounds.SetRegion``), None for an amortized one; ``accepted``, the consents it was read under; and
    ``members``, an averaged posterior's members (core/SBI/set_average.py), each a ``LoadedSetPosterior``, in their
    order, empty for a posterior of one training."""
    encoder: object = None
    estimator: object = None
    scaling: object = None
    theta_mean: object = None
    theta_std: object = None
    family: object = None
    sets: tuple = ()
    spread: object = None
    experiment: object = None
    region: object = None
    accepted: list = field(default_factory=list)
    members: tuple = ()


# ── the networks ─────────────────────────────────────────────────────────────────────────────────────────────────────
def build_networks(shape: dict, flags, device, *, sets=()) -> tuple[SetEncoder, nn.Module]:
    """The set encoder and the flow in the shape ``shape`` (the record's ``conditioning["encoder"]``: the numbers, the
    entry points, the tag's width, the inferred parameters, the box of lengths, the frame interval, whether the learned
    part is read, and the element's and the representation's widths), the numbers' flags ``flags``
    (``set_encoder.flags_of``), on ``device``; ``sets``, each chosen set's name and its count of numbers, names each
    choice's numbers as a part of the encoder (a set chosen again by its turn), which changes nothing it reads. The
    encoder holds a scaling of no range
    until one is fitted or loaded; the flow (``hybrid_training.FLOW``) is built on the representation with no
    standardisation of it, its first weights drawn from torch's processor generator, the encoder first."""
    columns = int(shape["n_numbers"]) + 2
    unfitted = Scaling(lo=torch.zeros(columns), hi=torch.zeros(columns), mean=torch.zeros(columns),
                       std=torch.ones(columns))
    encoder = SetEncoder(n_numbers=int(shape["n_numbers"]), scaling=unfitted, flags=tuple(flags),
                         n_entries=int(shape["n_entries"]), n_tag=int(shape["n_tag"]), n_params=int(shape["n_params"]),
                         length_box=tuple(shape["length_box"]), frame_interval=float(shape["frame_interval"]),
                         learned=bool(shape["learned"]), element_width=int(shape["element_width"]),
                         width=int(shape["width"]), sets=tuple(sets))
    estimator = hybrid_training.build_flow(nn.Identity(), torch.zeros((2, int(shape["n_params"]))),
                                           torch.zeros((2, encoder.width)), hybrid_training.FLOW, device)
    return encoder.to(device), estimator


def _encoder_block(encoder: SetEncoder, n_params: int) -> dict:
    return {"n_numbers": encoder.n_numbers, "n_entries": encoder.n_entries, "n_tag": encoder.n_tag,
            "n_params": int(n_params), "length_box": list(encoder.length_box), "frame_interval": encoder.frame_interval,
            "learned": encoder.learned, "element_width": encoder.element_width, "width": encoder.width}


def _plain_state(module: nn.Module) -> dict:
    return {name: value.detach().to("cpu").clone() for name, value in module.state_dict().items()}


def _finite_or_none(value):
    """``value`` with every number that is not finite read as None, as a record carries it."""
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ── the record ───────────────────────────────────────────────────────────────────────────────────────────────────────
def write_set_posterior(store, cfg, *, prior, experiment, chosen, learned: bool, grid, encoder: SetEncoder,
                        estimator: nn.Module, theta_mean: torch.Tensor, theta_std: torch.Tensor, spread: "Spread | None",
                        training: dict, name: str = "", note: str = "", if_name_taken: str = "refuse",
                        log_prefix: str = "", config: "dict | None" = None, narrowing=None) -> LoadedSetPosterior:
    """Write the set posterior's record (the module's account) to ``store``, for the configuration ``cfg``, trained from
    ``prior`` (a ``LoadedPrior``) on ``experiment``'s family, reading the statistic sets ``chosen`` (each a
    ``statistic_sets.Chosen``) and, when ``learned``, the learned part, its rows drawn at the lengths ``grid``; the
    trained ``encoder`` and ``estimator``, the z-scoring ``theta_mean`` and ``theta_std``, the element ``spread`` (or
    None), and ``training``, how the training went (a number that is not finite recorded as None). ``log_prefix``
    begins the record's log (a resumed training's earlier processes' records); ``config`` is added to the record's
    configuration block. Given a narrowing round's ``narrowing`` (``set_training.Narrowing``), the posterior is written
    narrowed, as the module says. Returns the record read back through ``load_set_posterior``, a narrowed one with the
    consent to read it."""
    text = experiments.experiment_text(experiment)
    document = json.loads(text)
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    spec = registry.get(cfg.model)
    log_params = list(reparam.resolved_log_params(cfg, log_params=list(spec.log_params) if spec is not None else None))
    kept_spread = None if spread is None else {
        "mean": spread.mean.detach().to("cpu", torch.float64), "precision": spread.precision.detach().to("cpu",
                                                                                                         torch.float64),
        "distance_threshold": float(spread.distance_threshold), "excursion_threshold": float(spread.excursion_threshold)}
    payload = {"format": FORMAT, "encoder": _plain_state(encoder), "estimator": _plain_state(estimator),
               "theta_mean": theta_mean.detach().to("cpu", torch.float64),
               "theta_std": theta_std.detach().to("cpu", torch.float64), "spread": kept_spread}
    with store.create("posterior", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        w.log_prefix = log_prefix
        file_manager.atomic_torch_save(payload, w.payload(PAYLOAD))
        w.payload(EXPERIMENT_FILE).write_text(text, encoding="utf-8", newline="\n")
        w.parents = {"prior": prior.id}
        w.fingerprints = {"gmm": prior.fingerprint}
        if narrowing is not None:
            w.parents.update(parent_posterior=narrowing.region.parent, observation=narrowing.observation)
            w.fingerprints["x_obs"] = narrowing.region.observation_digest
        w.config.update(dict(config or {}))
        w.body = {
            "mode": "sets",
            "conditioning": {
                # the model the prior was made for, which may be another over this box (``load_training_prior``)
                "prior": {"id": prior.id, "model": prior.manifest.config.get("model")},
                "experiment": {"name": experiment.name, "frame_interval": document["frame_interval"],
                               "channels": document["channels"], "family": document["family"]},
                "sets": [{"name": one.set.name, "version": one.set.version, "numbers": list(one.names)}
                         for one in chosen],
                "learned": bool(learned),
                "encoder": _encoder_block(encoder, len(keys)),
                "flow": dict(hybrid_training.FLOW),
                "simulator_version": fused.SIMULATOR_VERSION,
                "record_clock": clock.RECORD_CLOCK,
                "step_divisor": STEP_DIVISOR,
                "length_grid": [int(frames) for frames in grid],
                "width": encoder.width,
            },
            "transform": {"param_keys": keys, "log_params": log_params,
                          "nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
                          "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
                          "rescale_lows": [float(b[0]) for _, b in cfg.rescale_params.values()],
                          "rescale_highs": [float(b[1]) for _, b in cfg.rescale_params.values()],
                          "V": None, "V_orientation": "columns", "fisher_eigenvalues": None, "V_digest": None,
                          "theta_mean": [float(v) for v in theta_mean.tolist()],
                          "theta_std": [float(v) for v in theta_std.tolist()]},
            "amortized": narrowing is None,
            "truncation": None if narrowing is None else narrowing.region.as_body(),
            "training": _finite_or_none(json.loads(json.dumps(
                training if narrowing is None else {**training, "round": narrowing.record,
                                                    "accepted": list(narrowing.accepted)}, default=float))),
        }
    return load_set_posterior(store, cfg, w.id, **({} if narrowing is None else {"accept": Accept(truncated=True)}))


def load_set_posterior(store, cfg, ref: str, *, accept=None) -> LoadedSetPosterior:
    """The set posterior ``ref`` (a name or an id) of ``store``, read back for the configuration ``cfg`` (the module's
    account): refused under the posterior for another mode, model, set or order of inferred parameters, box, simulator
    version, record clock, step divisor or set version, for a file that is not the one written, and for a record that
    lacks a part it reads, naming the part (one that lacks its conditioning or its transform the store itself refuses,
    as an incomplete record). A narrowed posterior is refused, under the posterior, for a region that cannot be read or
    whose parent is not its record's, and then, before any file but the manifest is read, without the consent to read
    a narrowed posterior that ``accept`` (an ``Accept``) gives, under that consent; with it, it is read back with its
    region and the consent among those it was read under. An average (core/SBI/set_average.py) is read by its own
    reader after these checks: a narrowed average, the trainings of one narrowing round averaged, is so read only with
    that consent, and its members with it."""
    try:
        m = store.get("posterior", ref)
        sub = store.path("posterior", ref)
    except StoreError as error:
        raise StoreError(str(error), field="posterior") from None
    label = m.name or m.id
    body = m.body

    def refuse(said: str):
        raise Refusal(f"Posterior '{label}' {said}", field="posterior")

    if body.get("mode") != "sets":
        refuse(f"was trained in {str(body.get('mode')).upper()} mode, not on sets of recordings: it is read by "
               f"today's posterior loader, not as a set posterior.")
    if m.config.get("model") != cfg.model:
        refuse(f"was trained for the model {m.config.get('model')}, and this configuration is of {cfg.model}.")
    region = None
    if body.get("truncation") is not None:
        from core.SBI import set_rounds  # the round's module imports this one's readers; read here, at its use
        try:
            region = set_rounds.SetRegion.from_body(body["truncation"])
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as error:
            refuse(f"is narrowed, and the region its round drew its rows inside cannot be read from its record "
                   f"({error}): it was changed since it was written.")
        if region.parent != m.parents.get("parent_posterior"):
            refuse(f"is narrowed inside a region drawn from the posterior {region.parent}, and its record names the "
                   f"parent posterior {m.parents.get('parent_posterior')}: it was changed since it was written.")
        if accept is None or not accept.truncated:
            raise Refusal(f"Posterior '{label}' is narrowed: a round trained it inside a region drawn around the "
                          f"observation of digest {region.observation_digest}, so it is not amortized, and its samples "
                          f"hold for that observation's recordings alone. It is read only with the consent to read a "
                          f"narrowed posterior.", field="accept_truncated")
    training = body.get("training")
    if isinstance(training, dict) and "averaged" in training:
        from core.SBI import set_average  # the average's module reads this one's loader; read here, at its use
        loaded = set_average.read_averaged(store, cfg, m, refuse, accept=accept)
    else:
        try:
            loaded = _read_back(m, sub, cfg, refuse)
        except KeyError as missing:
            raise Refusal(f"Posterior '{label}' has a record that lacks {missing.args[0]!r}, which every set "
                          f"posterior's record holds: it was changed since it was written.", field="posterior") from None
    if region is not None:
        loaded.region, loaded.accepted = region, ["truncated"]
    return loaded


def _read_back(m, sub, cfg, refuse) -> LoadedSetPosterior:
    """The set posterior of the manifest ``m`` and the folder ``sub`` read back for ``cfg``, past its mode and its model
    (``load_set_posterior``), ``refuse`` refusing under the posterior; a KeyError for a part its record lacks."""
    body = m.body
    held, transform = body["conditioning"], body["transform"]
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    if list(transform["param_keys"]) != keys:
        refuse(f"was trained over the inferred parameters {list(transform['param_keys'])}, in that order, and this "
               f"configuration infers {keys}: pick the bounds file it was trained with.")
    lows = [float(b[0]) for _, b in cfg.params_dict.values()] + [float(b[0]) for _, b in cfg.rescale_params.values()]
    highs = [float(b[1]) for _, b in cfg.params_dict.values()] + [float(b[1]) for _, b in cfg.rescale_params.values()]
    got_lows = list(transform["nd_lows"]) + list(transform["rescale_lows"])
    got_highs = list(transform["nd_highs"]) + list(transform["rescale_highs"])
    if not (torch.allclose(torch.tensor(got_lows, dtype=torch.float64), torch.tensor(lows, dtype=torch.float64))
            and torch.allclose(torch.tensor(got_highs, dtype=torch.float64), torch.tensor(highs, dtype=torch.float64))):
        differ = [f"{key}: ({lo:g}, {hi:g}) in the posterior, ({want_lo:g}, {want_hi:g}) here"
                  for key, lo, hi, want_lo, want_hi in zip(keys, got_lows, got_highs, lows, highs)
                  if (lo, hi) != (want_lo, want_hi)]
        refuse(f"was trained in another box than this configuration's: {'; '.join(differ)}. Pick the bounds file it "
               f"was trained with.")
    if held.get("simulator_version") != fused.SIMULATOR_VERSION:
        refuse(f"was trained on rows of the simulator {held.get('simulator_version')!r}, and this version simulates "
               f"with {fused.SIMULATOR_VERSION!r}: retrain it on rows of this version.")
    if held.get("record_clock") != clock.RECORD_CLOCK:
        refuse(f"was trained on rows simulated on the record clock {held.get('record_clock')!r}, and this version "
               f"simulates on {clock.RECORD_CLOCK!r}: retrain it on rows of this version.")
    if held.get("step_divisor") != STEP_DIVISOR:
        refuse(f"was trained on rows at a step divisor of {held.get('step_divisor')!r}; this version reads rows at the "
               f"clock's own step.")
    chosen = []
    for one in held["sets"]:
        known = statistic_sets.SETS.get(one["name"])
        if known is None:
            refuse(f"reads the statistic set {one['name']!r}, which this version does not know.")
        if one["version"] != known.version:
            refuse(f"reads the statistic set {one['name']!r} at version {one['version']}, and this version computes it "
                   f"at version {known.version}: retrain it.")
        picked = statistic_sets.choose(one["name"], list(one["numbers"]))
        if list(picked.names) != list(one["numbers"]):
            refuse(f"reads the numbers {list(one['numbers'])} of the statistic set {one['name']!r}, which this version "
                   f"does not choose as they were chosen.")
        chosen.append(picked)
    for file in (PAYLOAD, EXPERIMENT_FILE):
        if file not in m.payloads or provenance.sha256_file(sub / file) != m.payloads[file]:
            refuse(f"has a file, {file}, that is not the one written with it: it was changed or replaced since.")
    experiment = replace(experiments.read_experiment(sub / EXPERIMENT_FILE), name=held["experiment"]["name"])
    device = cfg.hw.device
    payload = torch.load(sub / PAYLOAD, map_location="cpu", weights_only=False)
    held_format = payload.get("format") if isinstance(payload, dict) else None
    if held_format != FORMAT:
        said = "no format" if held_format is None else f"format {held_format}"
        refuse(f"has a file of states of {said}, and this version reads format {FORMAT}, whose encoder holds the range "
               f"of what its training read, which an inference holds each recording to: retrain it.")
    with torch.random.fork_rng(devices=[]):
        encoder, estimator = build_networks(held["encoder"], flags_of(tuple(chosen)), device,
                                            sets=[(one.set.name, len(one.names)) for one in chosen])
    encoder.load_state_dict(payload["encoder"])
    estimator.load_state_dict(payload["estimator"])
    encoder.eval()
    estimator.eval()
    kept = payload["spread"]
    spread = None if kept is None else Spread(
        mean=kept["mean"], precision=kept["precision"], distance_threshold=float(kept["distance_threshold"]),
        scaling=encoder.scaling, excursion_threshold=float(kept["excursion_threshold"]))
    return LoadedSetPosterior("posterior", m.id, m.name, m, sub, encoder=encoder, estimator=estimator,
                              scaling=encoder.scaling, theta_mean=payload["theta_mean"], theta_std=payload["theta_std"],
                              family=experiment.family, sets=tuple(chosen), spread=spread, experiment=experiment)


# ── the prior a set training draws from ──────────────────────────────────────────────────────────────────────────────
def load_training_prior(store, cfg, ref: str):
    """The prior ``ref`` (a name or an id) of ``store`` that a set training of the configuration ``cfg`` draws from, a
    ``LoadedPrior`` (the module's account): one made for ``cfg``'s model as today's loader loads it, and one made for
    another model when it is over this box."""
    try:
        m = store.get("prior", ref)
    except StoreError as error:
        raise StoreError(str(error), field="prior") from None
    made_for = m.config.get("model")
    if made_for == cfg.model:
        return store.load_prior(cfg, ref)
    label = m.name or m.id
    spec = registry.get(made_for) if isinstance(made_for, str) else None
    if spec is None:
        raise Refusal(f"Prior '{label}' was made for the model {made_for!r}, which is not a model PRISM has, and this "
                      f"configuration is of {cfg.model}.", field="prior")
    # The prior's own model over this box: today's loader then checks the prior against the box as it checks a prior of
    # the configuration's model, in its own coordinates.
    own = cli.make_sim_config(made_for, list(spec.labels), spec.state_dep_drift,
                              bounds_dicts=(cfg.params_dict, cfg.rescale_params, cfg.force_params_dict),
                              units_override=tuple(cfg.units_dict), chi_mode=False, hw=cfg.hw)
    prior = store.load_prior(own, ref)

    def differs(what: str, got, want):
        raise Refusal(f"Prior '{label}' was made for the model {made_for}, and a set training of {cfg.model} takes a "
                      f"prior made for another model over this box alone: {what}.\n  prior:  {got}\n  config: {want}",
                      field="prior")

    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    if list(m.config.get("param_keys") or []) != keys:
        differs("its parameters or their order differ", m.config.get("param_keys"), keys)
    lows = [float(b[0]) for _, b in cfg.rescale_params.values()]
    highs = [float(b[1]) for _, b in cfg.rescale_params.values()]
    got_lows, got_highs = list(m.config.get("rescale_lows") or []), list(m.config.get("rescale_highs") or [])
    if len(got_lows) != len(lows) or len(got_highs) != len(highs) or not (
            torch.allclose(torch.tensor(got_lows, dtype=torch.float64), torch.tensor(lows, dtype=torch.float64))
            and torch.allclose(torch.tensor(got_highs, dtype=torch.float64), torch.tensor(highs, dtype=torch.float64))):
        differs("its dimensional parameters' ends differ", list(zip(got_lows, got_highs)), list(zip(lows, highs)))
    held = registry.get(cfg.model)
    log_params = list(reparam.resolved_log_params(cfg, log_params=list(held.log_params) if held is not None else None))
    if list(m.config.get("log_params") or []) != log_params:
        differs("its log box differs (the parameters placed in a geometric box)", m.config.get("log_params"), log_params)
    return prior


# ── the element spread's reading ─────────────────────────────────────────────────────────────────────────────────────
class ElementReader(nn.Module):
    """The network the element spread reads rows through (``hybrid.fit_spread``, ``hybrid.distances``): each row's
    trace is its element vector, ``width`` wide, read back as it is; ``scaling`` is the encoder's, whose range an
    excursion is measured against."""

    def __init__(self, scaling: Scaling, width: int):
        super().__init__()
        self.scaling = scaling
        self.width = int(width)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        return packed[:, :self.width]


@torch.no_grad()
def element_rows(encoder: SetEncoder, batch, tags: torch.Tensor) -> Reduced:
    """``batch``'s recordings (a ``SetBatch``, its designs' tags ``tags``) as the rows the element spread reads, on the
    processor, a recording a row, its groups in their order: each row's trace its element vector (``encoder.elements``,
    NaN for a recording that is not finite), its numbers, offset and log scale as the encoder read them, a number whose
    flag marks it unmeasured read at the scaling's mean, and whether it is finite."""
    traces, inputs, finite = [], [], []
    for group, element in zip(batch.groups, encoder.elements(batch, tags)):
        read = torch.cat([group.statistics, group.offset[:, None], group.log_scale[:, None]], dim=1)
        read = read.to(device=encoder.mean.device, dtype=torch.float32)
        unmeasured = encoder.flagged & (read.index_select(1, encoder.flag_index) == 0)
        read = torch.where(unmeasured, encoder.mean, read)
        traces.append(element.to("cpu", torch.float32))
        inputs.append(read.to("cpu"))
        finite.append(group.finite.to("cpu"))
    width, n = encoder.element_width, encoder.n_numbers
    traces = torch.cat(traces) if traces else torch.empty((0, width))
    inputs = torch.cat(inputs) if inputs else torch.empty((0, n + 2))
    finite = torch.cat(finite) if finite else torch.empty((0,), dtype=torch.bool)
    return Reduced(traces=traces, offset=inputs[:, n].contiguous(), log_scale=inputs[:, n + 1].contiguous(),
                   statistics=inputs[:, :n].contiguous(), finite=finite, final=torch.empty((traces.shape[0], 0)))


def joined_rows(parts: "list[Reduced]") -> Reduced:
    """Rows of the element spread joined, in their order."""
    return Reduced(**{name: torch.cat([getattr(part, name) for part in parts])
                      for name in ("traces", "offset", "log_scale", "statistics", "finite", "final")})


def fit_element_spread(rows: Reduced, encoder: SetEncoder) -> Spread:
    """The element spread of ``rows`` (``element_rows``'), the validation set's recordings: their element vectors' mean
    and the inverse of their covariance, and each score's 99.9th percentile, over the same rows (``hybrid.fit_spread``).
    A ValueError as that function gives one."""
    reader = ElementReader(encoder.scaling, encoder.element_width)
    return hybrid.fit_spread(reader, rows, rows)
