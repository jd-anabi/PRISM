"""Run guards: checks that stop a run before the spend.

A posterior run against a prior it was not trained with, and a model of one's own whose bounds file no longer
lists its parameters in the order its definition does. The prior's identity and its model's log box are
``core.SBI.prior_parts``' own.
"""
from core.config import SimConfig
from core.refusals import Refusal
from core.SBI.prior_parts import gmm_fingerprint as _gmm_fingerprint


def assert_prior_used_matches_posterior(posterior, inferred_prior, what: str) -> None:
    """Refuse to run a posterior against a prior it was not trained with.

    SBC draws theta* from the TRAINING prior; run against a different one it is not a calibration
    measurement of this posterior at all, just a plot. The posterior carries its own training prior
    (sbi stores it on the DirectPosterior), so this needs no sidecar and works for a posterior that
    was trained moments ago and never saved. Unverifiable on either side => silence, not a false
    alarm: legacy posteriors and hand-built stand-in priors both land there.
    """
    latent = getattr(posterior, "latent", posterior)
    trained = _gmm_fingerprint(getattr(latent, "prior", None))
    supplied = _gmm_fingerprint(inferred_prior)
    if trained is None or supplied is None or trained == supplied:
        return
    raise Refusal(
        f"{what}: the prior supplied is not the one this posterior was trained with "
        f"(prior {supplied} vs posterior's {trained}). Load the prior that belongs to this "
        f"posterior -- results computed against a different prior describe neither.",
        field="prior")


def _assert_user_model_in_sync(cfg: SimConfig) -> None:
    """Refuse a user model whose bounds file no longer lists its ND parameters in the order its
    definition does.

    The simulators bind parameter columns by position (``torch.unbind``), so a hand-edited definition
    over a stale bounds file would simulate every row with its values in the wrong places, silently.
    A built-in model passes. Run before anything is simulated by every stage that simulates from a
    prior: the prior stage, whether it builds the prior or loads it, and the probe checks' mask audit.

    :raises Refusal: (field None) naming both orders. The fix is a re-save in the model builder, which
        no inference control or flag names.
    """
    from core import registry                       # lazy, as in prior_parts.log_params_for
    if not registry.is_user_model(cfg.model):
        return
    expected = list(registry.get(cfg.model).compiled.param_names)
    actual = list(cfg.params_dict.keys())
    if actual != expected:
        raise Refusal(
            f"Model '{cfg.model}' is out of sync with its bounds file: definition uses {expected}, "
            f"bounds file lists {actual}. Re-save the model from the Settings model builder.")
