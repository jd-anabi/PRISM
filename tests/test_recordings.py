"""The memory planner's count of a long settling.

WHAT THESE LOCK DOWN
    * The memory planner counts the settling as the one segment it is: a run's settling is integrated in one segment of
      steady_idx + 1 rows however long it is, and its recorded part in segments of at most CHUNK_LEN steps, so the
      largest segment the solver holds is whichever of the two is the larger. A settling of 200,000 steps is counted as
      200,001 rows. Every shipped box but those of the two test models, SHM and SHM2, settles in far fewer steps than
      CHUNK_LEN, so each is planned exactly as it was, at its shortest and at its longest recording.

Nothing here writes a file. The models of one's own are registered from their files, as the window registers them, and
taken out again.
"""
import inspect
import re

import pytest

from core import cli, config, forcing, registry
from core.Helpers import file_manager
from core.SBI import clock, pipeline

# The two test models of one's own, whose boxes have time scales in seconds and so a settling of 200,000 steps.
_TEST_MODELS = ("shm", "shm2")


@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model and the test models SHM and SHM2 among
    them, as the window and the command line register them. The models this registered are taken out again when the
    module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert {"HAIRBUNDLEGATINGSPRING3D", "SHM", "SHM2"} <= set(registry.user_model_names()), registry.load_errors
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _planned_as_before(batch: int, n_fine: int, steady_idx: int, n_vars: int, n_ch: int, n_out: int) -> int:
    """The planner's peak as it was counted before the settling was counted whole: the solver's largest segment taken as
    at most CHUNK_LEN rows, however long the settling."""
    seg = min(n_fine, config.CHUNK_LEN)
    return (n_vars * n_fine + n_ch * n_fine + max(n_vars * seg, n_out * max(0, n_fine - steady_idx))) * batch


def test_the_settling_counts_as_one_segment(models):
    """The solver integrates a run's settling in one segment of steady_idx + 1 rows, however long it is, and its
    recorded part in segments of at most CHUNK_LEN steps, so the largest segment is whichever is the larger. At a
    settling of 200,000 steps the planner counts that segment as 200,001 rows of every variable, for one variable kept
    or every one, where it counted CHUNK_LEN.

    Every shipped box but those of the test models SHM and SHM2, whose time scales are in seconds, settles in 4,000
    steps, so each is planned exactly as it was, at its shortest recording (the shortest length at its longest time
    scale) and at its longest (the longest length at its shortest time scale), the earlier count written out here; the
    test models' boxes are planned larger. The boxes of the built-in BP model declare no time scale, so no record clock
    is ever planned on them. And each of the three places the planner counts the largest segment counts it so."""
    n_fine, steady, n_vars, n_ch = 260_000, 200_000, 2, 2
    assert pipeline.largest_segment(n_fine, steady) == steady + 1
    for n_out in (1, n_vars):
        want = n_vars * n_fine + n_ch * n_fine + max(n_vars * (steady + 1), n_out * (n_fine - steady))
        assert pipeline.peak_sim_elements(1, n_fine, steady, n_vars, n_ch, n_out) == want
        assert pipeline.peak_sim_elements(64, n_fine, steady, n_vars, n_ch, n_out) == 64 * want
        assert want > _planned_as_before(1, n_fine, steady, n_vars, n_ch, n_out)
    assert pipeline.largest_segment(5_000, 4_000) == 5_000                     # a run shorter than a segment
    assert pipeline.largest_segment(2_404_000, 4_000) == config.CHUNK_LEN       # a recorded segment, the larger

    paths = sorted(config.MODELS_PATH.glob("*/bounds/*.txt"))
    timeless = [p for p in paths if "t_scale" not in file_manager.parse_bounds_file(str(p))[1]]
    assert {p.parent.parent.name for p in timeless} == {"bp"}, timeless
    planned = [p for p in paths if p not in timeless]
    assert {p.parent.parent.name for p in planned} == {"hairbundlegatingspring3d", "hopf", "nadrowski", *_TEST_MODELS}
    for path in planned:
        model = path.parent.parent.name.upper()
        cfg = cli.make_sim_config(model, config.VALID_LABELS[config.VALID_MODELS.index(model)],
                                  registry.state_dep_drift(model), str(path), hw=config.cpu_device())
        lo, hi = cfg.t_scale_bounds
        n_vars = registry.get(model).n_vars
        n_ch = forcing.n_force_channels(model, cfg.forcing_idx, n_vars)
        for t_scale, length in ((hi, cfg.t_min_exp), (lo, cfg.t_max_exp)):
            clk = clock.frame_clock(cfg.dt_exp, t_scale, round(length / cfg.dt_exp), cfg.dt_nd_min, cfg.steady_idx,
                                    config.CHUNK_LEN)
            for n_out in (1, n_vars):
                now = pipeline.peak_sim_elements(2048, clk.n_fine, cfg.steady_idx, n_vars, n_ch, n_out)
                before = _planned_as_before(2048, clk.n_fine, cfg.steady_idx, n_vars, n_ch, n_out)
                where = (path.parent.parent.name, path.name, t_scale, length, n_out)
                if path.parent.parent.name in _TEST_MODELS:
                    assert cfg.steady_idx == 200_000 and now >= before, where
                    if t_scale == hi:                              # the settling is the largest segment there
                        assert now > before, where
                else:
                    assert cfg.steady_idx == 4_000 and now == before, where

    # The other two places: the charge an out-of-memory teaches the learned cap, and a training batch's cost per row.
    held = re.findall(r"min\([^()]*,\s*CHUNK_LEN\)", inspect.getsource(pipeline))
    assert held == ["min(n_fine, CHUNK_LEN)"], held
    for place in (pipeline._gen_obs_retry, pipeline.gen_training_data):
        assert "largest_segment(" in inspect.getsource(place), place.__name__
