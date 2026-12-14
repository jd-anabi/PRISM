"""
Reparameterization layer for bounded posterior inference.

CONVENTION:
  - T.__call__(z):     latent z ∈ ℝ^d  ->  physical θ ∈ Π_i (lo_i, hi_i)
  - T.inv.__call__(θ): physical θ      ->  latent z
  - Names "*_prior" refer to PHYSICAL-space priors unless prefixed with "latent_".
  - Flow internals operate on latent z exclusively.
  - The trained posterior's samples are mapped forward through T; a training row's theta is taken back
    through T.inv.
"""
import torch

from torch.distributions import constraints
from torch.distributions.transforms import (
    AffineTransform, SigmoidTransform, ComposeTransform, Transform,
)

class UnitToBoxTransform(Transform):
    """
    Elementwise map from the unit interval (the SigmoidTransform output s ∈ (0,1)) into the
    per-parameter box (lo_i, hi_i). Replaces the plain AffineTransform so individual params can
    be placed in LOG (geometric) coordinates:

        linear param:  θ_i = lo_i + s_i (hi_i - lo_i)
        log param:     θ_i = exp(log lo_i + s_i (log hi_i - log lo_i)) = lo_i (hi_i/lo_i)^{s_i}

    Putting the multiplicative params (kappa·x_scale amplitude, lambda·t_scale timescale) in log
    space turns those *product* degeneracies into *additive* ones in the flow's coordinate, so a
    single global Fisher rotation can decorrelate them across the whole prior, not just at GT.
    Log dims require lo_i > 0. log_mask all-False reproduces the legacy linear box exactly.

    Elementwise (event_dim 0): log_abs_det_jacobian returns a tensor shaped like the input;
    callers reduce over the last dim for a per-sample scalar (matches the old AffineTransform).
    """
    domain = constraints.real
    codomain = constraints.real
    bijective = True

    def __init__(self, lows: torch.Tensor, highs: torch.Tensor, log_mask: torch.Tensor, cache_size: int = 0):
        super().__init__(cache_size=cache_size)
        self.lows = lows
        self.highs = highs
        self.log_mask = log_mask
        tiny = torch.finfo(lows.dtype).tiny
        # log-bounds are only used on masked (lo>0) dims; zero elsewhere keeps the unused branch finite.
        self.loglo = torch.where(log_mask, torch.log(lows.clamp_min(tiny)), torch.zeros_like(lows))
        self.loghi = torch.where(log_mask, torch.log(highs.clamp_min(tiny)), torch.zeros_like(highs))

    def __eq__(self, other):
        return (isinstance(other, UnitToBoxTransform)
                and torch.equal(self.lows, other.lows) and torch.equal(self.highs, other.highs)
                and torch.equal(self.log_mask, other.log_mask))

    def _call(self, s):                                     # s ∈ (0,1) -> θ ∈ (lo,hi)
        lin = self.lows + s * (self.highs - self.lows)
        log = torch.exp(self.loglo + s * (self.loghi - self.loglo))
        return torch.where(self.log_mask, log, lin)

    def _inverse(self, theta):                              # θ -> s ∈ (0,1)
        tiny = torch.finfo(self.lows.dtype).tiny
        lin = (theta - self.lows) / (self.highs - self.lows)
        log = (torch.log(theta.clamp_min(tiny)) - self.loglo) / (self.loghi - self.loglo)
        return torch.where(self.log_mask, log, lin)

    def log_abs_det_jacobian(self, s, theta):               # |dθ/ds|: linear (hi-lo); log θ·(loghi-loglo)
        span_lin = (self.highs - self.lows)
        span_log = (self.loghi - self.loglo)
        jac = torch.where(self.log_mask, theta.abs() * span_log, span_lin.expand_as(theta))
        return torch.log(jac)


def build_box_bijection(lows: torch.Tensor, highs: torch.Tensor,
                        log_mask: torch.Tensor | None = None) -> ComposeTransform:
    """
    Per-parameter box bijection from ℝ^d to prod_i (lo_i, hi_i), elementwise.
      linear dims: z_i -> lo_i + sigmoid(z_i) (hi_i - lo_i)
      log dims (log_mask True, lo_i > 0): z_i -> lo_i (hi_i/lo_i)^{sigmoid(z_i)}  (geometric)

    log_mask=None (or all-False) reproduces the legacy linear box exactly. Both log_abs_det terms
    (sigmoid + box) are elementwise; callers reduce over the last dim for a per-sample scalar.
    """
    if lows.shape != highs.shape:
        raise ValueError(f"lows and highs must share shape, got {lows.shape} vs {highs.shape}")
    if (highs <= lows).any():
        raise ValueError("highs must be strictly > lows per-element")
    if log_mask is None:
        log_mask = torch.zeros_like(lows, dtype=torch.bool)
    if bool((log_mask & (lows <= 0)).any()):
        raise ValueError("log-space box requires strictly positive lower bounds on log dims")
    return ComposeTransform([
        SigmoidTransform(),                                 # ℝ -> (0, 1)
        UnitToBoxTransform(lows, highs, log_mask),          # (0, 1) -> (lo, hi), per-dim linear/log
    ])


def clamp_to_box(theta: torch.Tensor, transform, eps: float = 1e-6) -> torch.Tensor:
    """
    Clamp physical parameters into the OPEN interior of ``transform``'s box, IN PLACE.

    Why this exists. The latent prior is an unbounded GMM, and in float32 ``sigmoid(z)`` rounds to
    exactly 1.0 once z >~ 16.6 -- so T(z) can land exactly ON a box bound and T.inv() of it is
    +-inf. A single such row NaNs the NPE loss for a whole training run, and it survives the
    finiteness filter in train_nn because that filter only ever inspected the DATA (see the
    thetas-side filter added alongside this). A value written back into a CLOSED interval (the
    Sobol t_scale override) can also land marginally OUTSIDE the box, where the log branch takes
    log() of a negative and yields NaN rather than inf. Both are covered here.

    IN PLACE is load-bearing, not an optimisation: callers hold VIEWS into ``theta``
    (gen_training_data slices it into _nd/_rescale and writes t_scale through the rescale view).
    Rebinding to a fresh tensor would leave those views addressing the UNCLAMPED storage, so the
    simulator would run different parameters than the latent target recorded for them -- finite,
    in range, and completely silent.

    ``eps`` and the clamp shape match Priors/prior.py, which clamps before the same inverse for the
    same reason; that call site now delegates here so the two cannot drift apart.

    :param theta:     (..., d) physical parameters, modified in place.
    :param transform: the bijection whose box to clamp into; one without a UnitToBoxTransform part
                      (or a non-composed transform) is a no-op.
    :return: ``theta``, for convenience.
    """
    box = next((p for p in getattr(transform, "parts", ()) if isinstance(p, UnitToBoxTransform)), None)
    if box is None:
        return theta
    span = box.highs - box.lows
    return theta.clamp_(min=box.lows + eps * span, max=box.highs - eps * span)


def _resolve_log_params(log_params) -> set:
    """The set of param NAMES to place in log space: the explicit override, or config default."""
    if log_params is None:
        from core.config import REPARAM_LOG_PARAMS
        log_params = REPARAM_LOG_PARAMS
    return set(log_params or [])


def _log_mask(names: list[str], lows: torch.Tensor, log_params) -> torch.Tensor:
    """
    Bool mask (len == #params) True where a param is requested log-space AND has lo > 0.
    Requesting log on a non-positive-lower-bound param is downgraded to linear with a warning.
    """
    want = _resolve_log_params(log_params)
    requested = torch.tensor([n in want for n in names], dtype=torch.bool, device=lows.device)
    valid = lows > 0
    if bool((requested & ~valid).any()):
        import warnings
        bad = [n for n, r, v in zip(names, requested.tolist(), valid.tolist()) if r and not v]
        warnings.warn(f"log-space requested for non-positive-lower-bound params {bad}; using linear there.")
    return requested & valid


def resolved_log_params(cfg, log_params=None) -> list[str]:
    """The param names that build_inferred_bijection will actually place in log space (lo>0)."""
    want = _resolve_log_params(log_params)
    out = []
    for d in (cfg.params_dict, cfg.rescale_params):
        for n, (_, b) in d.items():
            if n in want and b[0] > 0:
                out.append(n)
    return out


def nd_log_mask(cfg, log_params=None) -> torch.Tensor:
    """Per-ND-param log mask (on cfg.hw.device), aligned with cfg.params_dict order. For gen_prior."""
    names = list(cfg.params_dict.keys())
    lows = torch.tensor([b[0] for _, b in cfg.params_dict.values()], dtype=cfg.hw.dtype, device=cfg.hw.device)
    return _log_mask(names, lows, log_params)


def build_rescale_bijection(cfg, log_params=None) -> ComposeTransform:
    """Bijection for the rescale params only (used to build the latent rescale prior)."""
    names = list(cfg.rescale_params.keys())
    lows  = torch.tensor([b[0] for _, b in cfg.rescale_params.values()],
                         dtype=cfg.hw.dtype, device="cpu")
    highs = torch.tensor([b[1] for _, b in cfg.rescale_params.values()],
                         dtype=cfg.hw.dtype, device="cpu")
    return build_box_bijection(lows, highs, _log_mask(names, lows, log_params))


class KeptInverse(Transform):
    """The inverse of ``base``, kept whole when pickled.

    torch's own inverse (``t.inv``) holds the transform it inverts in an attribute that torch clears
    whenever a transform is pickled, so a prior built on ``t.inv`` and saved inside a posterior came
    back unable to draw a single point. This holds it in an attribute of its own and otherwise does
    what torch's inverse does, call for call, so it computes the very same numbers.
    """

    def __init__(self, base: Transform) -> None:
        super().__init__(cache_size=base._cache_size)
        self.base = base

    @constraints.dependent_property(is_discrete=False)
    def domain(self):
        return self.base.codomain

    @constraints.dependent_property(is_discrete=False)
    def codomain(self):
        return self.base.domain

    @property
    def bijective(self) -> bool:
        return self.base.bijective

    @property
    def sign(self) -> int:
        return self.base.sign

    @property
    def inv(self) -> Transform:
        return self.base

    def with_cache(self, cache_size=1):
        return KeptInverse(self.base.with_cache(cache_size))

    def __eq__(self, other):
        return isinstance(other, KeptInverse) and self.base == other.base

    def __repr__(self):
        return f"{self.__class__.__name__}({self.base!r})"

    def __call__(self, x):
        return self.base._inv_call(x)

    def log_abs_det_jacobian(self, x, y):
        return -self.base.log_abs_det_jacobian(y, x)

    def forward_shape(self, shape):
        return self.base.inverse_shape(shape)

    def inverse_shape(self, shape):
        return self.base.forward_shape(shape)


def kept_inverse(t: Transform) -> Transform:
    """``t.inv`` that survives pickling: a composition is inverted part by part, in reverse order, as
    torch's own ``ComposeTransform.inv`` does, and any other transform is wrapped whole."""
    if isinstance(t, ComposeTransform):
        return ComposeTransform([kept_inverse(p) for p in reversed(t.parts)])
    return KeptInverse(t)


def build_inferred_bijection(cfg, log_params=None) -> ComposeTransform:
    """
    Bijection for the full inferred parameter space (ND + rescale), in the same order
    ProductPrior stacks them: [nd_params, rescale_params]. Used inside gen_training_data
    and to wrap the trained DirectPosterior. log_params=None => config REPARAM_LOG_PARAMS;
    pass an explicit list (e.g. the value saved beside a posterior) to reproduce a past box.
    """
    names = list(cfg.params_dict.keys()) + list(cfg.rescale_params.keys())
    nd_lows  = torch.tensor([b[0] for _, b in cfg.params_dict.values()],
                            dtype=cfg.hw.dtype, device=cfg.hw.device)
    nd_highs = torch.tensor([b[1] for _, b in cfg.params_dict.values()],
                            dtype=cfg.hw.dtype, device=cfg.hw.device)
    rs_lows  = torch.tensor([b[0] for _, b in cfg.rescale_params.values()],
                            dtype=cfg.hw.dtype, device=cfg.hw.device)
    rs_highs = torch.tensor([b[1] for _, b in cfg.rescale_params.values()],
                            dtype=cfg.hw.dtype, device=cfg.hw.device)
    lows = torch.cat([nd_lows, rs_lows])
    return build_box_bijection(lows, torch.cat([nd_highs, rs_highs]), _log_mask(names, lows, log_params))


def transform_device(transform: ComposeTransform) -> torch.device:
    """Extract the device the transform's tensors live on by peeking at the box's bound tensors."""
    for t in transform.parts:
        if isinstance(t, UnitToBoxTransform):
            return t.lows.device
        if isinstance(t, AffineTransform):
            return t.loc.device
    return torch.device("cpu")
