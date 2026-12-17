"""The local map's blocks (core/SBI/local_map.py): one point's replicates simulated under common random numbers, and the
two readers of a simulated batch, the representation a set posterior's encoder gives and the rough statistics.

WHAT THESE LOCK DOWN, for the typed 3D model on its tier-1 box at its spontaneous cell master_spont_tier1, its two
variables (the position x and the open probability p) recorded at the design of the bench experiment of two variables
cut to its first two recordings, both spontaneous, at 500 frames of 1 ms, eight replicates a call:
    * on the processor, through the processor's copy of the fused simulator's kernel standing in for the set simulation
      call (which runs on the card alone): one parameter set simulated twice under one common draw is the same bits in
      every field of every group, each call handed a starts' generator made anew at the common draw's word;
    * a call's rows are one parameter set, each its parameters where the simulator reads them: rows at two parameter
      sets are refused before anything is simulated, since the set simulation call orders a call's recordings by their
      stride and would move replicates between places;
    * replicates differ, and a step of 1e-5 in any parameter's coordinate, which leaves every recording's stride as it
      was, moves each replicate's statistics, but far less than one replicate differs from the next (the move is linear
      in the step, about 230 times the step for k, lam and the time scale and up to 800 for f_max against replicates
      some 6 apart, so a step of 1e-3 would move some 4 % of that); the temperature alone moves nothing, since it
      enters only the scale of a drive at the force's entry point and these recordings are spontaneous;
    * the statistics reader lays out each slot in the design's order, its numbers, then its offsets and its log scales,
      and reads a row only when every one of its recordings is finite;
    * the representation reader is the posterior's encoder's output through the calibration's reading, to the bit, a
      tiny posterior of two variables with its networks fresh; and neither reader reads a row one of whose recordings
      is not finite, so that no replicate is read over fewer recordings at one end of a difference than at the other;
    * on the card, through the set simulation call itself: one parameter set simulated twice under one common draw is
      the same bits.

The tiny posterior is written to a store of the suite's own in a temporary folder; the models are registered from
their files and taken out again.
"""
import functools
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, registry
from core.artifacts import ArtifactStore
from core.experiments import read_experiment
from core.Helpers import units
from core.SBI import (clock, design_draws, identifiability, local_map, recordings, set_calibration, set_simulation,
                      set_training, statistic_sets, training_rows)
from core.SBI.Priors.user_prior import drawn_inits
from core.SBI.set_simulation import GROUP_FIELDS, SetBatch, SetGroup
from core.Solvers import cpu_kernel
from tests._fixtures import _prior_artifact, made_up_set_batch, two_variable_set_posterior

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_REPLICATES = 8
_FRAMES = 500
_SEED = 20261216
#: The small step of the common numbers' check, in the coordinates.
_SMALL = 1e-5


# ── the model, its box, the design ───────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model among them; the models this registered are
    taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert _NAME in set(registry.user_model_names()), registry.load_errors
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


@pytest.fixture(scope="module")
def cfg(models):
    """The typed 3D model's tier-1 box with its spontaneous cell master_spont_tier1 put in, on the processor."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=8)
    made = cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master_tier1.txt"), hw=hw)
    cli.load_and_validate_gt(made, str(config.cells_folder(_NAME) / "master_spont_tier1.txt"))
    return made


@pytest.fixture(scope="module")
def experiment(models):
    """The bench experiment of two variables cut to its first two recordings, both spontaneous, each of 500 frames."""
    whole = read_experiment(config.experiments_folder(_NAME) / "bench-two.json")
    cut = tuple(replace(recording, length=0.5) for recording in whole.recordings[:2])
    assert all(recording.condition is None for recording in cut)
    return replace(whole, recordings=cut)


@pytest.fixture(scope="module")
def designs(experiment):
    """The experiment's own design, one row of two recordings of 500 frames keeping both variables."""
    made = design_draws.designs_of(experiment)
    assert made.frames.tolist() == [[_FRAMES, _FRAMES]] and made.kept.tolist() == [[True, True]]
    return made


def _names(cfg) -> list:
    return list(cfg.params_dict) + list(cfg.rescale_params)


def _cell(cfg) -> np.ndarray:
    """The cell's values, the box's parameters in its order, physical."""
    return np.array([cfg.params_dict[name][0] for name in cfg.params_dict]
                    + [cfg.rescale_params[name][0] for name in cfg.rescale_params], dtype=np.float64)


def _replicated(point: np.ndarray, rows: int = _REPLICATES) -> np.ndarray:
    return np.repeat(np.asarray(point, dtype=np.float64)[None], rows, axis=0)


def _common() -> local_map.Common:
    return local_map.common_numbers(torch.Generator().manual_seed(_SEED))


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """A tensor's bits, so that equal means bit for bit, a NaN equal to the same NaN; a tensor of whole numbers or
    marks as it is."""
    if tensor.dtype == torch.float32:
        return tensor.contiguous().view(torch.int32)
    if tensor.dtype == torch.float64:
        return tensor.contiguous().view(torch.int64)
    return tensor


def _same_bits(got: SetBatch, want: SetBatch) -> None:
    assert [group.frames for group in got.groups] == [group.frames for group in want.groups]
    for mine, theirs in zip(got.groups, want.groups):
        for name in GROUP_FIELDS:
            a, b = getattr(mine, name), getattr(theirs, name)
            assert a.shape == b.shape and torch.equal(_bits(a), _bits(b)), (mine.frames, name)


# ── the processor's stand-in for the set simulation call ─────────────────────────────────────────────────────────────
class _ProcessorCall:
    """The set simulation call's batch made on the processor, for designs of spontaneous recordings of one length at
    rows that share one stride, as this suite's are: the processor's copy of the fused simulator's kernel
    (core/Solvers/cpu_kernel.py), its one-stride entry, which draws each recording's normals by its global index and the
    keys, as the card's mixed-clock entry does; each recording at its place in the call's order, row then slot, which
    is the set simulation call's order for recordings of one length and one stride; the starts drawn from the generator
    handed in, one a recording in that order; each channel at its row's scale and offset with its own measurement noise;
    and each recording reduced as the set simulation call reduces its own (``set_simulation.reduce_group``), the
    statistics computed on the processor (``statistic_sets.compute``). Each call's starts' generator is kept, as it was
    handed in, in ``handed``."""

    def __init__(self, cfg, experiment, chosen):
        self.spec = registry.get(cfg.model)
        compiled = self.spec.compiled
        self.experiment, self.rescale_idx = experiment, dict(cfg.rescale_idx)
        self.variables = tuple(channel.name for channel in experiment.channels)
        self.columns = statistic_sets.columns_of(chosen, self.variables)
        self.kernel = cpu_kernel.build(compiled, [(channel.name, channel.expr) for channel in experiment.channels],
                                       corrected=not compiled.self_dependent_noise)
        self.noise = torch.tensor([float(channel.noise) for channel in experiment.channels], dtype=torch.float32)
        self.dt_exp = experiment.frame_interval * units.to_cell(1.0, "s", cfg.units_dict)
        self.dt_nd_min, self.steady = recordings.settling(self.dt_exp, cfg.t_scale_bounds[1],
                                                          experiment.frame_interval,
                                                          units.cell_unit("s", cfg.units_dict))
        self.handed = []

    def simulate(self, nd, rescale, designs, *, key, noise_key, rng, step_divisor=1):
        self.handed.append(rng.get_state())
        assert step_divisor == 1 and bool(designs.present.all()) and bool((designs.kind < 0).all())
        lengths = torch.unique(designs.frames)
        assert lengths.numel() == 1, "the stand-in simulates recordings of one length"
        t_scales = rescale[:, self.rescale_idx["t_scale"]].double()
        delta = self.dt_exp / t_scales
        strides = clock.strides_for(delta / self.dt_nd_min)
        assert torch.unique(strides).numel() == 1, "the stand-in simulates rows of one stride"
        stride = int(strides[0])
        row, slot = designs.present.nonzero(as_tuple=True)
        count, frames = int(row.numel()), int(lengths[0])
        starts = drawn_inits(self.spec, count, rng)
        scale, offset = recordings.channel_columns(self.experiment.channels, rescale, self.rescale_idx)
        clk = clock.FrameClock(stride=stride, step=delta[row] / stride, t_scale=t_scales[row],
                               n_transient=self.steady, transient_step=self.dt_nd_min, n_points=frames,
                               dt_exp=self.dt_exp)
        result = cpu_kernel.simulate(self.kernel, params=nd[row], inits=starts, clk=clk, recordings_per_row=1,
                                     drive=None, channel_scale=scale[row], channel_offset=offset[row],
                                     measurement_noise=self.noise, key=key, noise_key=noise_key)
        entries = len(self.experiment.family.entry_points)
        group = set_simulation.reduce_group(
            result.channels.contiguous(), torch.zeros((count, entries, frames)),
            torch.full((count, 2, 2), math.nan, dtype=torch.float64), kept=designs.kept[row].clone(), rows=row,
            slots=slot, frame_interval=self.dt_exp,
            statistics=functools.partial(statistic_sets.compute, self.columns.chosen), columns=self.columns)
        return SetBatch(groups=(group,), designs=designs, rows=int(nd.shape[0]))


@pytest.fixture(scope="module")
def processor_call(cfg, experiment):
    """The stand-in, reading the generic set on each variable and the between set on the pair."""
    return _ProcessorCall(cfg, experiment, set_training.chosen_sets(None, variables=2))


def _strides(cfg, physical: np.ndarray) -> torch.Tensor:
    """Each row's stride, the fine steps a frame of its time scale takes, as the set simulation call reads it."""
    _nd, rescale = set_training.to_typed(torch.as_tensor(np.atleast_2d(physical)), list(cfg.params_dict),
                                         registry.get(cfg.model).compiled.param_names)
    return clock.strides_for((cfg.dt_exp / rescale[:, cfg.rescale_idx["t_scale"]].double()) / cfg.dt_nd_min)


# ── one point's replicates ───────────────────────────────────────────────────────────────────────────────────────────
def test_a_call_whose_rows_are_not_one_parameter_set_is_refused_and_one_that_is_reaches_the_simulator_whole(cfg,
                                                                                                         designs):
    """Four rows, one of them a percent apart in one parameter: refused, saying why, before the simulator is called.
    Four equal rows: one call, each row's non-dimensional parameters in the model's order and its dimensional ones in
    the box's, each the cell's value in single precision, at the one design repeated, under the common keys."""
    handed = []
    stand_in = SimpleNamespace(simulate=lambda *given, **named: handed.append((given, named)) or "a batch")
    common = _common()
    replicates = local_map.Replicates(cfg, stand_in, designs, common=common)
    cell = _cell(cfg)
    apart = _replicated(cell, 4)
    apart[2, 0] *= 1.01
    with pytest.raises(ValueError, match="one parameter set"):
        replicates.simulate(apart)
    assert handed == []
    assert replicates.simulate(_replicated(cell, 4)) == "a batch" and len(handed) == 1
    (nd, rescale, repeated), named = handed[0]
    names, model_names = _names(cfg), list(registry.get(_NAME).compiled.param_names)
    want_nd = [float(np.float32(cell[names.index(name)])) for name in model_names]
    want_rescale = [float(np.float32(cell[names.index(name)])) for name in cfg.rescale_params]
    assert nd.dtype == torch.float32 and nd.tolist() == [want_nd] * 4
    assert rescale.dtype == torch.float32 and rescale.tolist() == [want_rescale] * 4
    assert repeated.frames.tolist() == [[_FRAMES, _FRAMES]] * 4 and repeated.kept.tolist() == [[True, True]] * 4
    assert (named["key"], named["noise_key"]) == (common.key, common.noise_key)


def test_one_parameter_set_simulated_twice_under_one_common_draw_is_the_same_bits(cfg, designs, processor_call):
    """The cell's values, repeated for eight replicates, simulated twice by one point's replicates under one common
    draw: every field of every group the same bits; each call handed a starts' generator made anew at the draw's word,
    and the common draw's keys and word those the generator gives, keys first."""
    common = _common()
    generator = torch.Generator().manual_seed(_SEED)
    key, noise_key = training_rows.pass_keys(generator)
    word = int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64))
    assert (common.key, common.noise_key, common.word) == (key, noise_key, word)
    replicates = local_map.Replicates(cfg, processor_call, designs, common=common)
    processor_call.handed.clear()
    first = replicates.simulate(_replicated(_cell(cfg)))
    again = replicates.simulate(_replicated(_cell(cfg)))
    assert first.rows == _REPLICATES and first.designs.frames.shape == (_REPLICATES, 2)
    _same_bits(again, first)
    fresh = np.random.RandomState(common.word).get_state()
    assert len(processor_call.handed) == 2
    for state in processor_call.handed:
        assert state[0] == fresh[0] and np.array_equal(state[1], fresh[1]) and state[2:] == fresh[2:]


def test_replicates_differ_and_a_small_step_moves_each_replicate_far_less_than_replicates_differ(cfg, designs,
                                                                                                  processor_call):
    """At the cell, replicates differ; and for each parameter, its coordinate stepped by 1e-5 (which leaves every
    recording's stride as it was, asserted first), the median over the replicates of how far each moves is above 0 and
    under 1 % of the median of how far one replicate lies from the next, read by the statistics reader; the temperature
    alone moves nothing, entering only the scale of a drive these spontaneous recordings do not have."""
    reader = local_map.StatisticsReader()
    replicates = local_map.Replicates(cfg, processor_call, designs, common=_common())
    flags = identifiability.logged(cfg)
    cell = _cell(cfg)
    at = identifiability.coordinates(cell[None], flags)[0]
    base, usable = reader(replicates.simulate(_replicated(cell)))
    assert usable.all()
    apart = float(np.median(np.linalg.norm(base[1:] - base[:-1], axis=1)))
    assert apart > 0.0
    for j, name in enumerate(_names(cfg)):
        moved_to = at.copy()
        moved_to[j] += _SMALL
        point = identifiability.physical_from(moved_to[None], flags)[0]
        assert torch.equal(_strides(cfg, point), _strides(cfg, cell)), name
        values, usable = reader(replicates.simulate(_replicated(point)))
        assert usable.all(), name
        moved = float(np.median(np.linalg.norm(values - base, axis=1)))
        assert moved < 0.01 * apart, (name, moved, apart)
        assert (moved == 0.0) if name == "T" else (moved > 0.0), (name, moved)


# ── the readers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _group(frames: int, places, *, width: int, variables: int) -> SetGroup:
    """A group of a batch made by hand, its recordings at ``places`` (row, slot), each number telling its place: the
    statistics ``1000 row + 100 slot + column``, each offset ``-(1000 row + 100 slot + variable)`` and each log scale
    ``0.5`` past it."""
    row = torch.tensor([at[0] for at in places], dtype=torch.int64)
    slot = torch.tensor([at[1] for at in places], dtype=torch.int64)
    tag = (1000 * row + 100 * slot).to(torch.float32)
    n = len(places)
    statistics = tag[:, None] + torch.arange(width, dtype=torch.float32)
    offset = -(tag[:, None] + torch.arange(variables, dtype=torch.float32))
    return SetGroup(frames=frames, row=row, slot=slot, traces=torch.zeros((n, variables, frames)),
                    drive=torch.zeros((n, 1, frames)), statistics=statistics, offset=offset, log_scale=offset + 0.5,
                    kept=torch.ones((n, variables), dtype=torch.bool), finite=torch.ones(n, dtype=torch.bool))


def test_the_statistics_reader_lays_out_each_slot_then_its_offsets_and_log_scales(designs):
    """A batch of two rows of two slots, their recordings in two groups in another order than the design's: each row
    laid out slot by slot in the design's order, each slot its numbers, then its offset for each variable, then its log
    scale for each variable; the width the slots times the columns' width and two numbers a variable; float64, every
    row usable."""
    width, variables = 3, 2
    # the batch's designs: the suite's own, repeated for two rows
    two = replace(designs, **{name: getattr(designs, name).expand(2, *getattr(designs, name).shape[1:]).clone()
                              for name in design_draws.DESIGN_FIELDS})
    batch = SetBatch(groups=(_group(7, [(1, 0), (0, 1)], width=width, variables=variables),
                             _group(5, [(0, 0), (1, 1)], width=width, variables=variables)), designs=two, rows=2)
    values, usable = local_map.StatisticsReader()(batch)
    block = width + 2 * variables
    assert values.dtype == np.float64 and values.shape == (2, 2 * block)
    assert usable.dtype == np.bool_ and usable.tolist() == [True, True]
    for row in range(2):
        for slot in range(2):
            tag = 1000 * row + 100 * slot
            laid = values[row, slot * block:(slot + 1) * block]
            assert laid.tolist() == ([tag + c for c in range(width)] + [-(tag + v) for v in range(variables)]
                                     + [-(tag + v) + 0.5 for v in range(variables)]), (row, slot)


@pytest.fixture(scope="module")
def tiny(cfg, tmp_path_factory):
    """A set posterior of the development family of two variables, x kept in every design and p in half of them, cut
    to recordings of 1 to 2 s, reading the generic set on each variable and the between set on the pair, its networks
    fresh, written with its prior in a store of its own; and its experiment's own design, four recordings of 1 s,
    repeated for eight rows, with a batch of them made up on the processor."""
    store = ArtifactStore(tmp_path_factory.mktemp("local-map"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior, experiment = two_variable_set_posterior(store, cfg, prior, lo=1.0, hi=2.0)
    one = design_draws.designs_of(experiment)
    designs = replace(one, **{name: getattr(one, name).expand(_REPLICATES, *getattr(one, name).shape[1:]).clone()
                              for name in design_draws.DESIGN_FIELDS})
    return SimpleNamespace(posterior=posterior, experiment=experiment, designs=designs)


def _made_up(tiny, seed: int) -> SetBatch:
    return made_up_set_batch(tiny.posterior, tiny.designs, torch.Generator().manual_seed(seed))


def _spoil(batch: SetBatch, row: int, slots) -> None:
    """Mark the recordings of ``row`` at ``slots`` not finite, as the set simulation call marks one that blew up, and
    put a NaN in its numbers."""
    for group in batch.groups:
        for i, (at, slot) in enumerate(zip(group.row.tolist(), group.slot.tolist())):
            if at == row and slot in slots:
                group.finite[i] = False
                group.statistics[i, 0] = math.nan


def test_a_row_with_a_recording_not_finite_is_not_usable_by_either_reader(tiny):
    """A row none of whose recordings is finite, and a row with one recording not finite among finite ones, are read by
    neither reader: a replicate read over fewer recordings at one end of a difference than at the other would be a
    jump the caller cannot see. Every other row is read by both."""
    batch = _made_up(tiny, 11)
    _spoil(batch, 1, {0, 1, 2, 3})
    _spoil(batch, 2, {3})
    _values, by_statistics = local_map.StatisticsReader()(batch)
    _read, by_representation = local_map.RepresentationReader(tiny.posterior, batch_frames=2 ** 17)(batch)
    want = [True, False, False] + [True] * (_REPLICATES - 3)
    assert by_statistics.tolist() == want and by_representation.tolist() == want


def test_the_representation_reader_is_the_encoders_output_for_each_replicate(tiny):
    """The representation reader's values are the posterior's encoder's output through the calibration's reading of the
    same batch, to the bit, read in batches of the frames given (three rows a batch here; numpy's whole number taken
    for it), as float64 on the processor; each row usable only when every one of its recordings is finite."""
    batch = _made_up(tiny, 12)
    _spoil(batch, 2, {0})
    _spoil(batch, 5, {0, 1, 2, 3})
    frames = int(tiny.designs.frames[0].sum()) * 3
    values, usable = local_map.RepresentationReader(tiny.posterior, batch_frames=np.int64(frames))(batch)
    rows = set_training.Rows(theta=torch.zeros((_REPLICATES, 0)), nd=torch.zeros((_REPLICATES, 0)),
                             rescale=torch.zeros((_REPLICATES, 0)), designs=tiny.designs)
    readable = set_calibration.readable_rows(batch)
    simulated = set_calibration.Simulated(rows=rows, physical=torch.zeros((_REPLICATES, 0)), batch=batch,
                                          tags=design_draws.tag_features(tiny.designs, tiny.posterior.family),
                                          readable=readable, redrawn=0)
    want, _readings = set_calibration.read_observations(tiny.posterior, simulated, batch_frames=frames)
    assert values.dtype == np.float64 and values.shape == tuple(want.shape)
    assert np.array_equal(values, want.detach().to("cpu", torch.float64).numpy())
    assert usable.dtype == np.bool_ and readable.tolist() == [True] * 5 + [False] + [True] * 2
    assert usable.tolist() == [True, True, False, True, True, False, True, True]


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_on_the_card_one_parameter_set_simulated_twice_under_one_common_draw_is_the_same_bits(cfg, experiment,
                                                                                               designs):
    """The set simulation call itself on the card: the cell's values, repeated for eight replicates, simulated twice by
    one point's replicates under one common draw, every field of every group the same bits, on the card."""
    simulator = set_simulation.SetSimulator(registry.get(_NAME), experiment, rescale_idx=cfg.rescale_idx,
                                            tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1],
                                            chosen=set_training.chosen_sets(None, variables=2), device="cuda")
    try:
        replicates = local_map.Replicates(cfg, simulator, designs, common=_common())
        first = replicates.simulate(_replicated(_cell(cfg)))
        again = replicates.simulate(_replicated(_cell(cfg)))
        assert all(group.statistics.device.type == "cuda" for group in first.groups)
        assert first.rows == _REPLICATES and bool(torch.cat([group.finite for group in first.groups]).all())
        _same_bits(again, first)
    finally:
        simulator.statistics.drop()
