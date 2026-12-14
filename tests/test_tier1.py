"""The tier-1 path: the box on which temperature is inferred and the force scale is derived from it.

``master_tier1.txt`` declares ``T`` in the rescale block where other boxes declare ``f_scale``. The
network is trained on T, and every simulation runs at the force scale T implies,

    f_scale = n * beta * k_B * T / x_scale,

which is 46.99 pN at the tier-1 cell (n=50, beta=14.1, x_scale=62.14 nm, T=300 K, with k_B in
pN*nm/K). The inferred index names ``T`` and no ``f_scale``, and a drive builder handed it raises
``RuntimeError`` rather than build a drive; a Hopf-style index, which names neither, still falls back
to ``x_scale / t_scale`` -- 16.66 at the same cell -- so a drive recorded without a declared force scale
means a caller handed a builder neither name. Pinned here: how the box parses, the derivation of
the force scale for a simulation, loading a prior built on the master box, the assumed parameter in the
reports, and what the records say about it (the relation and the assumed parameters in every record's
config).
"""
import pytest
import torch

from core import cli, config, registry
from core.sim_config import SimConfig
from tests._fixtures import TYPED_MODEL, _master_cfg, _prior_artifact, models_of_your_own

TIER1_BOX = config.bounds_folder(TYPED_MODEL) / "master_tier1.txt"
TIER1_CELL = config.cells_folder(TYPED_MODEL) / "master_spont_tier1.txt"


def tier1_cfg(*, hw=None) -> SimConfig:
    """A real SimConfig of the typed model off its tier-1 box, bounds only (no cell), on the CPU unless ``hw``
    names another device, made while the typed model is registered, with its labels. Forced mode: the box has a
    Forcing section."""
    with models_of_your_own():
        labels = list(registry.get(TYPED_MODEL).labels)
        return cli.make_sim_config(TYPED_MODEL, labels, registry.state_dep_drift(TYPED_MODEL), str(TIER1_BOX),
                                   hw=hw or config.cpu_device())


def with_truth(cfg, *, amp: float = 3.0, freq: float = 0.05) -> SimConfig:
    """``cfg`` with the tier-1 cell's truth and inits loaded, and a real drive in place of the cell's
    all-zero one: a forced run needs a drive for the force scale to reach the trace at all. ``amp`` is
    in pN and ``freq`` in kHz, both inside the box's forcing bounds. Returns ``cfg``."""
    cli.load_and_validate_gt(cfg, str(TIER1_CELL))
    for name, value in (("amp", amp), ("freq", freq)):
        cfg.force_params_dict[name] = (value, cfg.force_params_dict[name][1])
    return cfg


def derived_force_scale(cfg) -> float:
    """The force scale the tier-1 relation gives at ``cfg``'s loaded truth, n * beta * k_B * T /
    x_scale in cell force units, read by name. 46.99 at the tier-1 cell."""
    nd, rescale = cfg.params_dict, cfg.rescale_params
    return nd["n"][0] * nd["beta"][0] * cfg.k_b_cell * rescale["T"][0] / rescale["x_scale"][0]


def _res(c):
    """``c``'s truth rescale block, (n_rescale,), in the box's own order."""
    return torch.tensor([v for v, _ in c.rescale_params.values()], dtype=c.hw.dtype)


def test_the_tier1_box_parses_to_temperature_in_place_of_the_force_scale():
    """The tier-1 box declares T where other boxes declare f_scale, which switches the derivation on;
    the simulator's index renames T's column to f_scale, and the config carries what the relation
    needs (the ND index, for n and beta by name, and k_B in cell units). The master box has none of it."""
    from core.SBI import derived
    cfg = tier1_cfg()
    assert list(cfg.rescale_params) == ["x_scale", "t_scale", "T"]
    assert derived.uses_derived_f_scale(cfg.rescale_idx)
    assert cfg.sim_rescale_idx == {"x_scale": 0, "t_scale": 1, "f_scale": 2}
    nd_idx, k_b = cfg.tier1_args
    assert nd_idx == cfg.nd_idx and {"n", "beta"} <= set(nd_idx)
    assert k_b == pytest.approx(1.380649e-2, rel=1e-9)
    assert cfg.observation_mode == "forced"
    assert derived_force_scale(with_truth(tier1_cfg())) == pytest.approx(46.99, abs=0.01)
    master = _master_cfg()
    assert master.tier1_args == (None, None) and master.sim_rescale_idx == master.rescale_idx


def test_a_prior_built_on_the_master_box_loads_under_the_tier1_box(store):
    """The two boxes share their ND block, so a prior fitted on the master box loads under the tier-1
    box by design, and its rescale draws then follow the tier-1 box: temperature inside (280, 310). The prior is
    marked as screened on its model's kernel, as this PRISM writes one: one without the mark is refused first."""
    cfg = tier1_cfg()
    lp = store.load_prior(cfg, _prior_artifact(store, _master_cfg(), name="master_prior", screen="kernel").id)
    draws = lp.prior.sample((64,))
    t_col = draws[:, len(cfg.params_dict) + cfg.rescale_idx["T"]]
    assert tuple(draws.shape) == (64, 13) and bool(((t_col >= 280.0) & (t_col <= 310.0)).all())


def test_the_simulators_block_derives_the_force_scale_on_a_tier1_box_and_passes_every_other_box_through():
    """On the tier-1 box the simulator's block carries the derived force scale in T's column, under an
    index that names it f_scale, and the inferred block it came from is left as it was. On the master
    box both come back as they went in."""
    from core.SBI import derived
    cfg = with_truth(tier1_cfg())
    res = _res(cfg).unsqueeze(0)
    sim, idx = derived.to_sim_rescale(cfg.params_tensor, res, cfg.rescale_idx, *cfg.tier1_args), cfg.sim_rescale_idx
    assert idx == {"x_scale": 0, "t_scale": 1, "f_scale": 2}
    assert float(sim[0, 2]) == pytest.approx(derived_force_scale(cfg), rel=1e-5)
    assert torch.equal(sim[:, :2], res[:, :2]) and float(res[0, 2]) == 300.0   # the input is not written
    master = _master_cfg()
    cli.load_and_validate_gt(master, str(config.cells_folder(TYPED_MODEL) / "master_weak.txt"))
    res_m = _res(master).unsqueeze(0)
    sim_m, idx_m = (derived.to_sim_rescale(master.params_tensor, res_m, master.rescale_idx, *master.tier1_args),
                    master.sim_rescale_idx)
    assert sim_m is res_m and idx_m == master.rescale_idx


def test_temperature_is_the_one_assumed_parameter_and_reports_carry_its_unit_and_mark():
    """On the tier-1 box temperature is the one assumed input, named by its key, and the labels the
    reports print carry its unit and the mark; every other label is the plotting label unchanged. The
    master box assumes nothing, so its report labels are its plotting labels."""
    cfg = tier1_cfg()
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    i_T = keys.index("T")
    assert cfg.assumed_params == ("T",) and len(cfg.report_labels) == len(keys) == 13
    assert cfg.report_labels[i_T] == cfg.inferred_labels[i_T] + " (assumed input, K)" == "$T$ (assumed input, K)"
    assert [lab for i, lab in enumerate(cfg.report_labels) if i != i_T] == \
           [lab for i, lab in enumerate(cfg.inferred_labels) if i != i_T]
    master = _master_cfg()
    assert master.assumed_params == () and master.report_labels == master.inferred_labels


def test_a_tier1_record_carries_the_constraint_and_the_assumed_parameters(store):
    """Every record written from a tier-1 config states the relation that derives the force scale, k_B in
    the cell's units, the temperature range and the assumed parameters; a record without tier 1 has none."""
    from core.artifacts import manifest as mf
    cfg = tier1_cfg()
    block = mf.config_from_cfg(cfg)
    assert block["tier1"] == {"relation": "f_scale = N * beta * k_B * T / x_scale",
                              "k_b_cell": cfg.k_b_cell, "T_range": [280.0, 310.0]}
    assert block["assumed_params"] == ["T"]
    m = store.get("prior", _prior_artifact(store, cfg, name="t1").id)
    assert m.config["tier1"] == block["tier1"] and m.config["assumed_params"] == ["T"]
    plain = mf.config_from_cfg(_master_cfg())
    assert "tier1" not in plain and "assumed_params" not in plain

