"""The prior's loading parts: what a saved prior is put back together from, and what identifies it.

A saved prior is its fitted mixture over the box of the inferred parameters; loading it puts beside that the prior of the
cell's rescaling parameters (``build_rescale_prior``) and the prior of the drive's parameters (``build_forcing_prior``),
in one ``ProductPrior``. ``gmm_fingerprint`` identifies which mixture a record holds (``find_nd_gmm`` finds it inside
any of the wrappers a prior travels in), ``log_params_for`` says which inferred parameters a model's box takes in log
space, and ``expected_forcing_dim`` is the width of the drive's block of a row of conditioning.

This module imports nothing of the code that trains, so that the store loads a prior without it.
"""
import hashlib
import importlib

import torch
from torch.distributions import Distribution

from core.config import SimConfig

# The folders of these three modules have spaces in their names, so they are imported by name.
ScalingPrior = importlib.import_module("core.SBI.Priors.Scaling Priors.scaling_prior").ScalingPrior
ForcingPrior = importlib.import_module("core.SBI.Priors.Forcing Priors.forcing_prior").ForcingPrior
ProductPrior = importlib.import_module("core.SBI.Priors.Product Prior.product_prior").ProductPrior


def build_rescale_prior(cfg: SimConfig) -> Distribution:
    """
    Construct the rescaling-parameter prior from cell file bounds.

    Scale parameters (names containing 'scale') use log-uniform — they're positive
    and span orders of magnitude, so uniform would over-weight the high end.
    Offset parameters use uniform — they can be negative or zero.
    """
    bounds = [row[1] for row in cfg.rescale_params.values()]
    types = tuple(
        "log-uni" if "scale" in name else "uniform"
        for name in cfg.rescale_params.keys()
    )
    scaling = ScalingPrior(cfg.hw.dtype, cfg.hw.device)
    return scaling.construct_prior(bounds, types)


def build_forcing_prior(cfg: SimConfig) -> Distribution:
    """
    Construct the forcing-parameter prior from the bounds file's Forcing section (cfg.force_params_dict).

    'freq' uses log-uniform — hair bundle resonances span decades of Hz, and uniform
    over-weights the high end. All other forcing params (amp, phase, offset) use
    uniform — amp bound can include 0 (log-uniform would fail), phase is a bounded
    angle, offset can be negative.
    """
    if not cfg.has_forcing:
        return None                                   # no drive -> no forcing prior (spontaneous model)
    bounds = [row[1] for row in cfg.force_params_dict.values()]
    types = tuple(
        "log-uni" if name == "freq" else "uniform"
        for name in cfg.force_params_dict.keys()
    )
    forcing = ForcingPrior(cfg.hw.dtype, cfg.hw.device)
    return forcing.construct_prior(bounds, types)


def expected_forcing_dim(cfg: SimConfig) -> int:
    """Width of the conditioning vector's forcing block for this config: one place for each of the drive's parameters
    the bounds file declares."""
    return len(cfg.force_params_dict)


def find_nd_gmm(obj, _depth: int = 0):
    """The latent ND MixtureSameFamily inside any of the prior wrappers, or None.

    The same GMM is reachable by several paths depending on how it was built -- ProductPrior ->
    TransformedDistribution -> base_dist (the PHYSICAL prior), or a wrapper around it (a posterior's stored
    TRAINING prior) -- so walk the known containers rather than hard-coding one route that silently returns
    None for the others.
    """
    if isinstance(obj, torch.distributions.MixtureSameFamily):
        return obj
    if obj is None or _depth > 5:
        return None
    for attr in ("gen_dist", "base_dist", "base"):
        found = find_nd_gmm(getattr(obj, attr, None), _depth + 1)
        if found is not None:
            return found
    for seq in ("distributions", "transforms"):
        for item in (getattr(obj, seq, None) or []):
            found = find_nd_gmm(item, _depth + 1)
            if found is not None:
                return found
    return None


def gmm_fingerprint(obj) -> str | None:
    """Stable digest of an ND prior's GMM (component means + weights), or None if not found.

    Identifies WHICH prior an artifact was built from. Component count alone is not enough -- two
    runs over the same box produce different fits -- and the means are latent, so they cannot be
    eyeballed. The digest is over float64 bytes, so it is exact rather than tolerance-based: this
    answers "is this the same prior object", not "are these priors similar".
    """
    gmm = find_nd_gmm(obj)
    if gmm is None:
        return None
    means = gmm.component_distribution.loc.detach().cpu().to(torch.float64).contiguous()
    weights = gmm.mixture_distribution.probs.detach().cpu().to(torch.float64).contiguous()
    h = hashlib.sha256()
    h.update(means.numpy().tobytes())
    h.update(weights.numpy().tobytes())
    return h.hexdigest()[:16]


def log_params_for(cfg: SimConfig):
    """Which ND parameter names go in a LOG box, for this config's model.

    A model carries its own choice per parameter (model_store's ``"box"`` field, surfaced as
    ``registry.ModelSpec.log_params``). A model the registry does not hold has none, and gets None:
    the "no override" sentinel every reparam entry point understands (``_resolve_log_params``), which
    follows the global ``config.REPARAM_LOG_PARAMS``.

    ONE resolver, called at every site that decides a box coordinate: the set prior's mask
    (core/SBI/set_prior.py), the store's guard on a loaded prior's mask (core/artifacts/store.py) and
    the log params a record names (core/artifacts/manifest.py). If two of those disagreed, a prior that
    is in fact correct would be refused for its mask -- or, worse, the flow would be trained in a
    different coordinate than the prior was fitted in.
    """
    from core import registry                       # lazy, so that importing this module imports no registry
    spec = registry.get(cfg.model)
    return None if spec is None else list(spec.log_params)
