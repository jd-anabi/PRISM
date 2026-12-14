"""The informativeness programme: the summary block's validity flags, tier-1 consistency, TSNPE.

Pure torch, no simulation, no Qt -- seconds. Deliberately a separate suite: the invariants here are
the kind whose violation is INVISIBLE. A contaminated
standardiser trains perfectly happily and produces a posterior nobody can explain (that is exactly
what `posterior_08232026`, since deleted, was), and a TSNPE round that proposes from the posterior
instead of the truncated prior contracts its credible intervals with no new information and passes
SBC while doing it. Neither shows up as a crash.

Every test below was checked to FAIL against the pre-change code.

Run:  pytest tests/test_conditioning_repair.py
"""
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from core.SBI import derived, reparam, statistics, training_checkpoint, truncate
from core.refusals import Refusal

_SENT = float(torch.log(torch.tensor(1e-12, dtype=torch.float32)))


# ── valid flags ──────────────────────────────────────────────────────────────────────────────────
def test_valid_flags_fire_on_the_sentinel_and_only_on_it():
    n = len(statistics.FEATURE_LABELS)
    feats = torch.randn(3, n)
    feats[1, statistics.FEATURE_LABELS.index("B1_log_Q")] = _SENT
    feats[2, statistics.FEATURE_LABELS.index("C7_log_slowenv_relvar")] = _SENT
    fl = statistics.derive_valid_flags(feats, 1.0)
    assert fl.shape == (3, len(statistics.VALID_FLAG_LABELS))
    b1 = statistics.VALID_FLAG_LABELS.index("V_B1_Q")
    c7 = statistics.VALID_FLAG_LABELS.index("V_C7_slowenv")
    assert float(fl[1, b1]) == 0.0 and float(fl[0, b1]) == 1.0
    assert float(fl[2, c7]) == 0.0 and float(fl[0, c7]) == 1.0


def test_the_B7_pair_shares_one_flag():
    """freq==0 and height==0 are written together by `has_sec`, and over 10.24M cached rows the XOR
    fired ZERO times -- which is what licenses one flag for two columns."""
    n = len(statistics.FEATURE_LABELS)
    feats = torch.randn(2, n)
    feats[1, statistics.FEATURE_LABELS.index("B7_log_sec_freq_ratio")] = 0.0
    feats[1, statistics.FEATURE_LABELS.index("B7_sec_height_ratio")] = 0.0
    fl = statistics.derive_valid_flags(feats, 1.0)
    j = statistics.VALID_FLAG_LABELS.index("V_B7_secondary")
    assert float(fl[0, j]) == 1.0 and float(fl[1, j]) == 0.0


def test_the_tau_slow_flag_follows_dt():
    """E1_log_tau_slow's sentinel is log(1e6 * dt), so a wrong dt would flag every row valid. That is
    why derive_valid_flags takes dt as a REQUIRED argument rather than defaulting it."""
    n = len(statistics.FEATURE_LABELS)
    j = statistics.FEATURE_LABELS.index("E1_log_tau_slow")
    k = statistics.VALID_FLAG_LABELS.index("V_E1_tau_slow")
    feats = torch.zeros(1, n)
    feats[0, j] = math.log(1e6 * 4.0)
    assert float(statistics.derive_valid_flags(feats, 4.0)[0, k]) == 0.0, "sentinel not detected at dt=4"
    assert float(statistics.derive_valid_flags(feats, 1.0)[0, k]) == 1.0, "dt was ignored"


def test_the_summary_block_splits_where_it_claims():
    s = torch.randn(4, statistics.SUMMARY_WIDTH)
    feats, flags = statistics.split_summary_block(s)
    assert feats.shape[-1] == len(statistics.FEATURE_LABELS)
    assert flags.shape[-1] == len(statistics.VALID_FLAG_LABELS)
    assert torch.equal(torch.cat([feats, flags], dim=-1), s)


# ── tier 1: the derived force scale ──────────────────────────────────────────────────────────────
def test_derived_f_scale_round_trips_through_the_implied_temperature():
    nd_idx = {"n": 0, "beta": 1}
    r_idx = {"x_scale": 0, "t_scale": 1, "T": 2}
    k_b = 1.380649e-2
    nd = torch.tensor([[50.0, 14.1], [300.0, 100.0]])
    resc = torch.tensor([[62.14, 3.73, 300.0], [10.0, 2.0, 300.0]])
    sim = derived.to_sim_rescale(nd, resc, r_idx, nd_idx, k_b)
    assert not torch.equal(sim[:, 2], resc[:, 2]), "T was not replaced by the derived f_scale"
    back = derived.implied_temperature(nd, sim, derived.sim_rescale_idx(r_idx), nd_idx, k_b)
    assert torch.allclose(back, resc[:, 2], rtol=1e-4), f"round trip gave {back}, expected 300 K"


def test_a_box_declaring_f_scale_is_untouched_and_the_same_object():
    r_idx = {"x_scale": 0, "t_scale": 1, "f_scale": 2}
    resc = torch.randn(4, 3)
    out = derived.to_sim_rescale(torch.randn(4, 2), resc, r_idx)
    assert out is resc, "the pre-tier-1 path copied the tensor instead of passing it through"
    assert derived.sim_rescale_idx(r_idx) == r_idx


def test_tier1_without_its_inputs_refuses_rather_than_guessing():
    r_idx = {"x_scale": 0, "t_scale": 1, "T": 2}
    try:
        derived.to_sim_rescale(torch.randn(2, 2), torch.randn(2, 3), r_idx)
    except ValueError as e:
        assert "nd_idx" in str(e) and "k_b_cell" in str(e)
        return
    raise AssertionError("a tier-1 box simulated with a TEMPERATURE in f_scale's column")


# ── TSNPE ────────────────────────────────────────────────────────────────────────────────────────
class _Gaussian:
    """A prior/posterior stand-in with an exact density, so the pinning test has a known answer."""

    def __init__(self, mu, sd, dim=1):
        self.mu, self.sd, self.dim = float(mu), float(sd), dim

    def sample(self, shape=torch.Size()):
        n = int(torch.Size(shape).numel()) if len(torch.Size(shape)) else 1
        z = torch.randn(n, self.dim) * self.sd + self.mu
        return z if len(torch.Size(shape)) else z[0]

    def log_prob(self, theta):
        t = theta.reshape(-1, self.dim)
        return (-0.5 * ((t - self.mu) / self.sd) ** 2 - math.log(self.sd * math.sqrt(2 * math.pi))
                ).sum(-1)


def test_the_proposal_is_the_TRUNCATED_PRIOR_and_not_the_posterior():
    """⚠ THE TEST SBC CANNOT DO, and the one thing TSNPE must not get wrong.

    Proposing from a fitted posterior instead of the prior-restricted-to-A gives p_L ∝ L^(L+1) q --
    tempering. For a Gaussian the round-1 width then contracts by exactly 1/sqrt(2) with NO new
    information entering, and SBC comes out flat anyway because it validates the flow against the
    proposal it was trained on.

    So: build a wide prior and a narrow posterior, take the region from the posterior, and assert the
    proposal's width is the PRIOR's width over that region -- NOT the posterior's, and NOT the
    posterior's over sqrt(2).
    """
    torch.manual_seed(7)
    prior = _Gaussian(0.0, 10.0)
    post = _Gaussian(0.0, 1.0)
    region = truncate.TruncationRegion([0], [-2.0], [2.0], level=0.95, n_latent=1)
    tp = truncate.TruncatedLatentPrior(prior, region)
    draws = tp.sample((40000,)).reshape(-1)

    assert float(draws.min()) >= -2.0 and float(draws.max()) <= 2.0, "a draw escaped the region"
    # A near-flat prior restricted to [-2, 2] is nearly UNIFORM there: sd -> 4/sqrt(12) = 1.155.
    got = float(draws.std())
    assert abs(got - 4.0 / math.sqrt(12.0)) < 0.05, \
        f"proposal sd {got:.4f}; the prior restricted to [-2,2] is ~{4/math.sqrt(12):.4f}"
    # The two failure modes this exists to catch, stated as numbers:
    tempered = 1.0 / math.sqrt(2.0)
    assert abs(got - 1.0) > 0.1, "the proposal has the POSTERIOR's width -- it is sampling the posterior"
    assert abs(got - tempered) > 0.1, "the proposal contracted by 1/sqrt(2) -- this is TEMPERING"


def test_the_region_is_built_over_the_leading_fisher_directions_only():
    """The eigenbasis rule: the region is cut in the rotation's leading directions, and flat ones are
    left full width. The trailing directions sit at or near the prior, so cutting every axis would
    delete support on noise -- and deleted support is a one-way ratchet."""
    torch.manual_seed(8)

    class _P:
        def sample(self, shape, x=None):
            n = int(torch.Size(shape).numel())
            return torch.randn(n, 13) * torch.tensor([0.1] * 5 + [5.0] * 8)

    region = truncate.region_from_posterior(_P(), torch.zeros(1, 4), n_directions=5, n_samples=8000)
    assert region.dims == [0, 1, 2, 3, 4], region.dims
    assert region.n_latent == 13
    # the untruncated directions must be unconstrained, whatever value they take
    z = torch.randn(50, 13) * 1000.0
    z[:, :5] = 0.0
    assert bool(region.contains(z).all()), "an untruncated direction was constrained anyway"


def test_the_rejection_sampler_does_not_over_draw_before_it_has_measured_anything():
    """The blind first pass used to seed its acceptance estimate at 1e-3, asking for (n / 1e-3) * 1.3
    draws before any evidence -- 2.66 MILLION rows for a 2048-row batch, out of a 13-D GMM, on the
    very first call. It must probe modestly and then size the rest from the MEASURED rate."""
    torch.manual_seed(12)
    prior = _Gaussian(0.0, 1.0)
    seen = []

    class _Counting:
        def sample(self, shape):
            seen.append(int(torch.Size(shape).numel()))
            return prior.sample(shape)

    tp = truncate.TruncatedLatentPrior(
        _Counting(), truncate.TruncationRegion([0], [-1.0], [1.0]))
    tp.sample((2048,))
    assert seen, "the sampler never drew"
    assert seen[0] <= 2048 * 8, f"first blind draw was {seen[0]:,} rows for 2048 wanted"
    assert max(seen) <= truncate._MAX_DRAW, "a single draw exceeded the allocation cap"


def test_a_region_that_the_prior_almost_never_reaches_says_so():
    torch.manual_seed(9)
    tp = truncate.TruncatedLatentPrior(_Gaussian(0.0, 1.0),
                                       truncate.TruncationRegion([0], [50.0], [51.0]), max_tries=3)
    try:
        tp.sample((100,))
    except RuntimeError as e:
        assert "acceptance" in str(e)
        return
    raise AssertionError("an unreachable truncation region sampled without complaint")


def test_the_truncated_prior_is_the_base_density_inside_and_minus_inf_outside():
    prior = _Gaussian(0.0, 1.0)
    tp = truncate.TruncatedLatentPrior(prior, truncate.TruncationRegion([0], [-1.0], [1.0]))
    inside, outside = torch.tensor([[0.5]]), torch.tensor([[3.0]])
    assert torch.allclose(tp.log_prob(inside), prior.log_prob(inside)), \
        "the truncated prior REWEIGHTED inside the region; truncation is a restriction"
    assert float(tp.log_prob(outside)) == float("-inf")


def test_the_region_survives_a_sidecar_round_trip():
    r = truncate.TruncationRegion([0, 3], [-1.5, 0.25], [2.5, 4.0], level=0.999, n_latent=13)
    back = truncate.TruncationRegion.from_dict(r.to_dict())
    assert back.dims == r.dims and back.level == r.level and back.n_latent == r.n_latent
    assert torch.equal(back.lo, r.lo) and torch.equal(back.hi, r.hi)


# ── TSNPE: the region carries its basis ──────────────────────────────────────────────────────────
class _Wide:
    """A posterior stand-in whose latent has five tight and eight wide directions (13-D)."""

    def sample(self, shape, x=None):
        n = int(torch.Size(shape).numel())
        return torch.randn(n, 13) * torch.tensor([0.1] * 5 + [5.0] * 8)


def _orthogonal(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    return q


def _rotated_box(Q: torch.Tensor, width: float = 10.0):
    p = Q.shape[0]
    box = reparam.build_box_bijection(torch.zeros(p), width * torch.ones(p))
    return box, reparam.build_rotated_bijection(box, Q)


def test_the_region_carries_its_basis_through_a_sidecar_round_trip():
    """A box over 'directions 0..K-1' is meaningless without the V those directions are columns of,
    and V is not reproducible across processes. So the region records the parent's V and the probe
    of its whole training bijection, and both survive the stored dict (the posterior manifest's
    truncation block is built from it); a dict written before they existed loads with None rather
    than failing."""
    P = 13
    Q = _orthogonal(P, 3)
    _, T_train = _rotated_box(Q)
    probe = training_checkpoint.bijection_probe(T_train, P)
    r = truncate.TruncationRegion([0, 3], [-1.5, 0.25], [2.5, 4.0], level=0.999, n_latent=P,
                                  V=Q, probe=probe, x_obs_digest="0123456789abcdef")
    d = r.to_dict()
    assert d["V_digest"] == truncate.rotation_digest(Q) and len(d["V_digest"]) == 16
    back = truncate.TruncationRegion.from_dict(d)
    assert torch.equal(back.V, Q) and torch.equal(back.probe, probe)
    assert back.dims == r.dims and torch.equal(back.lo, r.lo) and torch.equal(back.hi, r.hi)
    assert back.x_obs_digest == "0123456789abcdef"
    assert "V:" + d["V_digest"][:8] in repr(back)
    assert back.identity_fields() == r.identity_fields()
    assert r.identity_fields()["V_digest"] == d["V_digest"] and r.identity_fields()["lo"] == [-1.5, 0.25]
    # the region is a measurement, not an alias of the transform it was measured from
    assert r.V.data_ptr() != T_train.parts[0].M.data_ptr()

    legacy = truncate.TruncationRegion.from_dict({"dims": [0], "lo": [-1.0], "hi": [1.0]})
    assert legacy.V is None and legacy.probe is None and "unrotated" in repr(legacy)
    assert legacy.x_obs_digest is None and legacy.identity_fields()["V_digest"] is None
    assert truncate.rotation_digest(None) is None

    # region_from_posterior forwards both onto the region it measures
    torch.manual_seed(4)
    region = truncate.region_from_posterior(_Wide(), torch.zeros(1, 4), n_directions=5,
                                            n_samples=2000, V=Q, probe=probe)
    assert torch.equal(region.V, Q) and torch.equal(region.probe, probe) and region.n_latent == P

    for bad in ({"V": torch.eye(12)}, {"V": torch.ones(13)}, {"probe": torch.zeros(7, 12)}):
        try:
            truncate.TruncationRegion([0], [-1.0], [1.0], n_latent=P, **bad)
            raise AssertionError(f"a mis-sized basis was accepted: {bad}")
        except ValueError:
            pass
    try:
        truncate.region_from_posterior(_Wide(), torch.zeros(1, 4), n_samples=200, V=torch.eye(12))
        raise AssertionError("a V of the wrong size was accepted by region_from_posterior")
    except ValueError:
        pass


def test_a_region_measured_in_one_basis_is_refused_in_a_sign_flipped_one():
    """⚠ THE REGRESSION TEST FOR THE 2026-09-02 ROUND.

    That round drew its box in the parent posterior's V and enforced it under a freshly computed
    V' -- different signs, different column ORDER, different mixing -- so the truncated prior kept
    0.01% of the parent posterior and excluded the ground truth. check_basis must refuse every such
    mismatch: a sign flip on a truncated column, a flip on an UNTRUNCATED one (the box's dims still
    index other directions), a column swap (which a probe alone cannot see -- the probe grid's rows
    have all coordinates equal, so a permutation of V's columns leaves it unchanged), an unrelated
    rotation, and a changed box under the same rotation. A region with no probe is refused outright.
    """
    P = 13
    Q = _orthogonal(P, 5)
    box, T_train = _rotated_box(Q)
    probe = training_checkpoint.bijection_probe(T_train, P)
    torch.manual_seed(6)
    region = truncate.region_from_posterior(_Wide(), torch.zeros(1, 4), n_directions=5,
                                            n_samples=2000, V=Q, probe=probe)
    region.check_basis(T_train, dim=P)                       # the parent's own basis passes

    flip2, flip9 = torch.ones(P), torch.ones(P)
    flip2[2], flip9[9] = -1.0, -1.0
    swapped = Q[:, [1, 0] + list(range(2, P))]
    for tag, V2 in (("a sign flip on truncated column 2", Q @ torch.diag(flip2)),
                    ("a sign flip on UNTRUNCATED column 9", Q @ torch.diag(flip9)),
                    ("a swap of columns 0 and 1", swapped),
                    ("an unrelated rotation", _orthogonal(P, 8))):
        try:
            region.check_basis(reparam.build_rotated_bijection(box, V2), dim=P)
            raise AssertionError(f"{tag} was accepted as the region's basis")
        except Refusal as e:
            assert "DIFFERENT V" in str(e), f"{tag}: {e}"
            assert e.field is None, e.field
    # the same V over a different box: the rotation matches, the probe does not
    other_box, _ = _rotated_box(Q, width=20.0)
    try:
        region.check_basis(reparam.build_rotated_bijection(other_box, Q), dim=P)
        raise AssertionError("a changed box under the same rotation was accepted")
    except Refusal as e:
        assert "BOX" in str(e)
    # an unrotated bijection against a rotated region, and the mirror image
    try:
        region.check_basis(box, dim=P)
        raise AssertionError("an unrotated bijection was accepted for a rotated region")
    except Refusal as e:
        assert "measured WITH a Fisher rotation, but the training bijection has none" in str(e), e
    plain = truncate.TruncationRegion([0], [-1.0], [1.0], n_latent=P, V=None,
                                      probe=training_checkpoint.bijection_probe(box, P))
    plain.check_basis(box, dim=P)
    try:
        plain.check_basis(T_train, dim=P)
        raise AssertionError("a rotated bijection was accepted for an unrotated region")
    except Refusal as e:
        assert "measured WITHOUT a Fisher rotation, but the training bijection has one" in str(e), e
    # a probe-less region
    bare = truncate.TruncationRegion([0], [-1.0], [1.0], n_latent=P, V=Q)
    try:
        bare.check_basis(T_train, dim=P)
        raise AssertionError("a region without a probe was accepted")
    except Refusal as e:
        assert "probe" in str(e) and e.field is None


def test_a_t_scale_loaded_direction_is_excluded_from_the_region(caplog):
    """⚠ A DIRECTION LOADED ON t_scale WOULD TURN THE RESTRICTION INTO A REWEIGHTING.

    gen_training_data overwrites t_scale per batch AFTER the proposal draw and recomputes the latent
    target, so a box along a direction that loads on t_scale never reaches the simulator as a
    restriction: the proposal becomes the prior tilted by P(A | theta_-t) (a no-op when the direction
    IS the t_scale axis), and NPE converges to p(theta|x)*P(A|theta_-t). Such directions are skipped,
    the box takes the next eligible ones, and the region records what was skipped and why. Without
    t_scale's index the old behaviour (the leading k directions) is untouched. A skipped direction is
    a WARNING record (the box is not the one asked for); the t_scale fraction inside the kept
    subspace is an INFORMATION record."""
    P, i_t = 13, 11
    # a 30-degree rotation in the (1, 11) plane: |V[t_scale, 1]| = sin(30) = 0.5 > 1/sqrt(13)
    V = torch.eye(P)
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    V[1, 1], V[1, i_t], V[i_t, 1], V[i_t, i_t] = c, -s, s, c
    x = torch.zeros(1, 4)

    def _region(**kw):
        torch.manual_seed(21)
        caplog.clear()
        r = truncate.region_from_posterior(_Wide(), x, n_directions=5, n_samples=4000, **kw)
        return r, [(rec.levelname, rec.getMessage()) for rec in caplog.records if rec.name == "core.SBI.truncate"]

    region, out = _region(V=V, t_scale_idx=i_t)
    assert region.dims == [0, 2, 3, 4, 5], region.dims
    assert region.excluded == [1] and region.t_scale_idx == i_t
    assert any(lv == "WARNING" and "direction 1 NOT truncated" in m and "= 0.500 >" in m for lv, m in out), out
    assert any(lv == "INFO" and "fraction of the t_scale axis" in m for lv, m in out), out
    assert abs(truncate.t_scale_loading_max(P) - 1 / math.sqrt(13)) < 1e-12
    back = truncate.TruncationRegion.from_dict(region.to_dict())
    assert back.excluded == [1] and back.t_scale_idx == i_t
    # the legacy call (no index) keeps the leading directions
    assert _region(V=V)[0].dims == [0, 1, 2, 3, 4]
    # an unrotated latent: the only loaded direction is t_scale's own axis, and the line says so
    r, out = _region(V=None, t_scale_idx=2)
    assert r.dims == [0, 1, 3, 4, 5] and r.excluded == [2], (r.dims, r.excluded)
    assert any(lv == "WARNING" and "unrotated latent" in m for lv, m in out), out
    # the threshold is a parameter: with it above 0.5 direction 1 stays
    assert _region(V=V, t_scale_idx=i_t, max_loading=0.6)[0].dims == [0, 1, 2, 3, 4]
    # FEWER eligible than requested: the box takes what there is, and EVERY skipped direction is
    # named and recorded -- not only those below the last kept one
    V2 = torch.eye(P)
    V2[i_t, 2:] = 0.5                                    # directions 2..12 all load on t_scale
    r, out = _region(V=V2, t_scale_idx=i_t)
    assert r.dims == [0, 1] and r.excluded == list(range(2, P)), (r.dims, r.excluded)
    assert any(lv == "WARNING" and "only 2 of the requested 5" in m for lv, m in out), out
    assert any(lv == "WARNING" and "direction 12 NOT truncated" in m for lv, m in out), out
    # nothing eligible at all is refused rather than silently truncating nothing
    try:
        _region(V=torch.eye(P), t_scale_idx=i_t, max_loading=-1.0)
        raise AssertionError("a region with no eligible direction was built")
    except ValueError as e:
        assert "every direction loads on t_scale" in str(e), e
    # a fixed prior's recorded containment starts unknown and accumulates
    tp = truncate.TruncatedLatentPrior(_Wide(), region)
    assert tp.recorded_containment is None
    tp.note_recorded(3, 12)
    tp.note_recorded(1, 4)
    assert abs(tp.recorded_containment - 0.25) < 1e-12


def test_reparam_is_the_only_reader_of_the_rotation_matrix():
    """The transpose convention (parts[0].M == Vᵀ) is decoded in exactly one place, reparam.rotation_of.
    A second reader is how the GUI came to write every stored rotation transposed; a source scan over
    CODE_ROOTS -- every top-level directory that holds code, which is core/ alone -- and the
    top-level CODE_FILES keeps the count at one. The forbidden spelling is assembled so this file
    does not match itself."""
    import io as _io
    import tokenize
    from pathlib import Path as _P

    from tests._fixtures import CODE_FILES, CODE_ROOTS
    needle = "parts[0]" + ".M"
    skip = {tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
            tokenize.DEDENT, tokenize.ENCODING}
    skip |= {getattr(tokenize, n) for n in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END") if hasattr(tokenize, n)}

    def _code_only(path):
        # CODE tokens only: the comments and messages explaining the transposed rotation necessarily
        # spell the needle
        toks = tokenize.generate_tokens(_io.StringIO(path.read_text(encoding="utf-8")).readline)
        return "".join(t.string for t in toks if t.type not in skip)

    repo = _P(__file__).resolve().parents[1]
    files = [p for sub in CODE_ROOTS for p in (repo / sub).rglob("*.py")] + [repo / n for n in CODE_FILES]
    scanned = {str(p.relative_to(repo)).replace("\\", "/") for p in files}
    assert set(CODE_FILES) <= scanned, f"the scan skipped the top-level CODE_FILES {CODE_FILES}"
    readers = sorted(str(p.relative_to(repo)).replace("\\", "/") for p in files if needle in _code_only(p))
    assert readers == ["core/SBI/reparam.py"], f"parts[0].M is read outside reparam: {readers}"


def test_a_resumed_checkpoint_with_another_rotation_is_refused():
    """A checkpoint's rows are latent targets in the V stored beside them. A truncated round may
    resume onto them only if that V IS the region's; anything else mixes coordinates."""
    P = 13
    Q = _orthogonal(P, 7)
    _, T_train = _rotated_box(Q)
    region = truncate.TruncationRegion([0], [-1.0], [1.0], n_latent=P, V=Q,
                                       probe=training_checkpoint.bijection_probe(T_train, P))
    region.check_checkpoint_V(Q.clone())                     # the same rotation, another copy
    region.check_checkpoint_V(Q.to(torch.float64))           # dtype is not identity
    flip = torch.ones(P)
    flip[0] = -1.0
    for bad in (Q @ torch.diag(flip), _orthogonal(P, 9), None):
        try:
            region.check_checkpoint_V(bad)
            raise AssertionError(f"a checkpoint rotation that is not the region's was accepted: {bad}")
        except ValueError:
            pass
    plain = truncate.TruncationRegion([0], [-1.0], [1.0], n_latent=P)
    plain.check_checkpoint_V(None)
    try:
        plain.check_checkpoint_V(Q)
        raise AssertionError("an unrotated region accepted a rotated checkpoint")
    except ValueError:
        pass


# ── the prior sweep's device and its knobs ───────────────────────────────────────────────────────
def test_the_local_sweep_falls_back_to_the_cpu_without_an_accelerator():
    """The flood-fill now runs on the accelerator (measured 6.32 s per inner-loop iteration on the
    CPU against 0.357 s on CUDA, 17.7x, and it is the dominant cost of a prior build). It must
    DEGRADE on a machine with no CUDA rather than raise halfway through a sweep."""
    from core.SBI.Priors import prior as prior_mod

    assert prior_mod.resolve_sweep_device(torch.device("cpu")).type == "cpu"
    real = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        got = prior_mod.resolve_sweep_device(torch.device("cuda"))
    finally:
        torch.cuda.is_available = real
    assert got.type == "cpu", f"a cuda device with no CUDA resolved to {got}, not the CPU"
    if real():
        assert prior_mod.resolve_sweep_device(torch.device("cuda")).type == "cuda", \
            "the sweep refused the accelerator that IS present"


def test_the_local_sweep_is_no_longer_a_staticmethod_pinned_to_the_cpu():
    """The regression this guards is the original defect: every _local_map was a @staticmethod, so
    none of them could see self.device, so all four silently simulated on the CPU while the global
    sweep used the accelerator."""
    import ast
    import inspect
    import textwrap
    from core.SBI.Priors import bp_prior, hopf_prior, nadrowski_prior, user_prior

    for mod, cls in ((nadrowski_prior, "NadrowskiPrior"), (bp_prior, "BPPrior"),
                     (hopf_prior, "HopfPrior"), (user_prior, "UserPrior")):
        fn = getattr(getattr(mod, cls), "_local_map")
        params = list(inspect.signature(fn).parameters)
        assert params and params[0] == "self", f"{cls}._local_map is not an instance method"
        # ast.unparse, not the raw source: the comment that DOCUMENTS this fix necessarily contains
        # the string it forbids, so a naive text search flags the explanation instead of the code.
        # Same false positive the TSNPE runner check hit -- see the docstring of
        # tests/_fixtures.code_only.
        code = ast.unparse(ast.parse(textwrap.dedent(inspect.getsource(fn))))
        assert "torch.device('cpu')" not in code and 'torch.device("cpu")' not in code, \
            f"{cls}._local_map still hardcodes the CPU"
        assert "self.sweep_device" in code, f"{cls}._local_map does not use self.sweep_device"

    # The walk every class hands its simulation to holds the stepped tensors and the accept loop: it
    # must build them on the sweep device, and must not sync per row -- that would hand back most of
    # the device move.
    from core.SBI.Priors import prior as prior_mod
    walk = ast.unparse(ast.parse(textwrap.dedent(inspect.getsource(prior_mod.Prior._walk))))
    assert "self.sweep_device" in walk, "Prior._walk does not use self.sweep_device"
    assert "torch.device('cpu')" not in walk and 'torch.device("cpu")' not in walk, \
        "Prior._walk hardcodes the CPU"
    assert "for i in range(batch_size)" not in walk, \
        "Prior._walk walks rows one at a time (a device-to-host sync per row)"


# ── a truncation region's containment ────────────────────────────────────────────────────────────
def test_a_region_reports_containment_per_truncated_direction():
    """For one latent point: each truncated direction's bounds, the coordinate, and whether it lies in the
    closed interval. A coordinate that is not a finite number is recorded as None and never inside."""
    r = truncate.TruncationRegion([0, 2], [-1.0, 0.0], [1.0, 2.0], n_latent=4)
    assert r.containment(torch.tensor([0.5, 9.0, 3.0, -9.0])) == [
        {"direction": 0, "lo": -1.0, "hi": 1.0, "value": 0.5, "inside": True},
        {"direction": 2, "lo": 0.0, "hi": 2.0, "value": 3.0, "inside": False}]
    got = r.containment(torch.tensor([[float("nan"), 0.0, 2.0, 0.0]]))
    assert got[0]["value"] is None and got[0]["inside"] is False and got[1]["inside"] is True

