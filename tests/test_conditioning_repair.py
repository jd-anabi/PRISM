"""The informativeness programme: the summary block's validity flags, tier-1 consistency, the prior's sweep.

Pure torch, no simulation, no Qt -- seconds. Deliberately a separate suite: the invariants here are
the kind whose violation is INVISIBLE. A contaminated
standardiser trains perfectly happily and produces a posterior nobody can explain (that is exactly
what `posterior_08232026`, since deleted, was). It does not show up as a crash.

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

from core.SBI import derived, statistics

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


