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
    * the points: with no cell named, every cell of the model's folder that holds every parameter of the box, cells of
      the same values counted once with every name, then the prior's draws; a named cell too near the box's edge
      refused under the cell, naming it and the parameter; a draw too near the edge, or whose time scale takes the
      design's longest recording past the fine-step guard, drawn again and counted, and refused after a hundred;
    * the derivatives at a point: a replicate one reader cannot use at one call, or whose numbers are not finite, left
      out of every set of its point for every reader, by differences and by a cloud; the whitening made from the
      point's own call, under random numbers apart from its steps', so that a parameter that moves only the replicates'
      noise reads no information;
    * the map and the rough report: records of the sets' diagnostics, listed with their variant and their design, each
      point's readings with each parameter's noise and the stride its call ran at; the map of an average one entry a
      member, each the member's own map, and their mean; each one's limit in its own words; and every refusal before
      anything is simulated. On the processor the set simulation call is replaced by the suite's stand-in, and the
      card said to be there, since the stages run on the card alone;
    * on the card, through the set simulation call itself: one parameter set simulated twice under one common draw is
      the same bits; and a tiny map and rough report are written.

The tiny posterior is written to a store of the suite's own in a temporary folder; the models are registered from
their files and taken out again.
"""
import functools
import hashlib
import logging
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, registry
from core.artifacts import ArtifactStore, earlier
from core.experiments import read_experiment
from core.Helpers import units
from core.refusals import Refusal
from core.SBI import (clock, design_draws, identifiability, local_map, recordings, set_average, set_calibration,
                      set_simulation, set_training, statistic_sets, training_rows)
from core.SBI.Priors.user_prior import drawn_inits
from core.SBI.set_simulation import GROUP_FIELDS, SetBatch, SetGroup
from core.Solvers import cpu_kernel
from tests._fixtures import (_prior_artifact, inputs_of_your_own, made_up_set_batch, two_variable_set_posterior,
                             write_diagnostic)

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
def bench(models):
    """The bench experiment of two variables cut to its first two recordings, both spontaneous, each of 1 s, the
    shortest its family draws, and so to no condition: an experiment whose file can be written, as a record names the
    experiment it read by its file's sha256."""
    whole = read_experiment(config.experiments_folder(_NAME) / "bench-two.json")
    cut = tuple(replace(recording, length=1.0) for recording in whole.recordings[:2])
    assert all(recording.condition is None for recording in cut)
    return replace(whole, recordings=cut, conditions=())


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
    handed in, in ``handed``, and the stride its rows ran at in ``strides``."""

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
        self.handed, self.strides = [], []
        # what a stage lets go of when it is done with the set simulation call, its statistics' kernels on the card
        self.statistics = SimpleNamespace(drop=lambda: None)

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
        self.strides.append(stride)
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
    repeated for eight rows, with a batch of them made up on the processor; its store and its prior beside them."""
    store = ArtifactStore(tmp_path_factory.mktemp("local-map"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior, experiment = two_variable_set_posterior(store, cfg, prior, lo=1.0, hi=2.0)
    one = design_draws.designs_of(experiment)
    designs = replace(one, **{name: getattr(one, name).expand(_REPLICATES, *getattr(one, name).shape[1:]).clone()
                              for name in design_draws.DESIGN_FIELDS})
    return SimpleNamespace(posterior=posterior, experiment=experiment, designs=designs, store=store, prior=prior)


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


# ── the points ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _box(name: str):
    """The typed 3D model's box of the bounds file ``name``, on the processor, no cell put in."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=8)
    return cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / name), hw=hw)


def _cell_values(box, name: str) -> np.ndarray:
    """The values of the model's cell ``name``, the box's parameters in its order, read into a copy of ``box``."""
    held = box.copy_for_run()
    cli.load_and_validate_gt(held, str(config.cells_folder(_NAME) / f"{name}.txt"))
    return _cell(held)


def test_the_default_points_are_the_cells_the_box_reads_counted_once_then_the_prior_draws(models, experiment, designs):
    """With no cell named, the points are every cell of the model's folder that holds every parameter of the box, in
    the files' order, a cell whose values another's repeat counted once with both names, then the prior's draws, each
    numbered from 1: on the tier-1 box (which reads the temperature) master_spont_tier1 alone, then eight draws; on the
    box that reads the force scale, one point whose cells are master_entrained, master_spont and master_weak, which
    differ only in their drives, then eight draws. The same seed draws the same points; the box handed is not changed."""
    for bounds, cells in (("master_tier1.txt", ("master_spont_tier1",)),
                          ("master.txt", ("master_entrained", "master_spont", "master_weak"))):
        box = _box(bounds)
        found = [local_map.points_of(box, local_map.BoxDraws(box, experiment), experiment, designs, cells=None,
                                     prior_draws=local_map.PRIOR_DRAWS, seed=_SEED, margin=0.01) for _ in range(2)]
        points = found[0]
        assert [point.source for point in points] == ["cell"] + ["prior"] * 8, bounds
        assert (points[0].cells, points[0].draw, points[0].redrawn) == (cells, None, 0), bounds
        assert np.array_equal(points[0].physical, _cell_values(box, cells[0])), bounds
        assert [point.draw for point in points[1:]] == list(range(1, 9)), bounds
        assert all(point.cells == () for point in points[1:]), bounds
        assert len({tuple(point.physical.tolist()) for point in points}) == 9, bounds
        assert all(np.array_equal(one.physical, two.physical) for one, two in zip(*found)), bounds
        assert box.sources.get("cell") is None and all(value is None for value, _limits in box.params_dict.values())


def test_a_cell_too_near_the_box_edge_is_refused_under_the_cell_naming_the_parameter(models, experiment, designs,
                                                                                     monkeypatch, tmp_path):
    """A cell named, in a copy of the model's folder, whose k sits at its box's low end: refused under the cell, the
    message naming the cell and k, before anything is drawn; a cell named that is no file of the folder, or a name
    with a folder in it, is refused under the cell too."""
    inputs_of_your_own(monkeypatch, tmp_path)
    box = _box("master_tier1.txt")
    low = box.params_dict["k"][1][0]
    folder = config.cells_folder(_NAME)
    text = (folder / "master_spont_tier1.txt").read_text(encoding="utf-8")
    assert "\nk = 0.8\n" in text
    (folder / "edge.txt").write_text(text.replace("\nk = 0.8\n", f"\nk = {low}\n"), encoding="utf-8")
    sampler = local_map.BoxDraws(box, experiment)
    for cells in (("edge",), ("master_spont_tier1", "edge")):
        with pytest.raises(Refusal) as refused:
            local_map.points_of(box, sampler, experiment, designs, cells=cells, prior_draws=1, seed=_SEED,
                                margin=0.01)
        assert refused.value.field == "cell" and "'edge'" in str(refused.value), refused.value
        assert "k = " in str(refused.value), refused.value
    for name in ("nosuch", "../edge", ""):
        with pytest.raises(Refusal) as refused:
            local_map.points_of(box, sampler, experiment, designs, cells=(name,), prior_draws=0, seed=_SEED,
                                margin=0.01)
        assert refused.value.field == "cell", (name, refused.value)
    points = local_map.points_of(box, sampler, experiment, designs, cells=("master_spont_tier1",), prior_draws=0,
                                 seed=_SEED, margin=0.01)
    assert [(point.source, point.cells) for point in points] == [("cell", ("master_spont_tier1",))]


class _FirstAt:
    """A sampler standing in for ``inner``, its first draw's non-dimensional parameter at ``index`` (the simulator's
    order) put at ``value``, every other draw as ``inner`` makes it; ``calls`` counts its draws."""

    def __init__(self, inner, index: int, value: float):
        self.inner, self.index, self.value, self.calls = inner, index, value, 0

    def chunk(self, generator, rows, designs=None):
        drawn = self.inner.chunk(generator, rows=rows, designs=designs)
        self.calls += 1
        if self.calls == 1:
            nd = drawn.nd.clone()
            nd[:, self.index] = self.value
            drawn = replace(drawn, nd=nd)
        return drawn


class _Always:
    """A sampler that draws the one parameter set ``physical`` (the box's parameters in its order) every time;
    ``calls`` counts its draws."""

    def __init__(self, cfg, physical: np.ndarray):
        self.nd, self.rescale = set_training.to_typed(torch.as_tensor(physical[None]), list(cfg.params_dict),
                                                      registry.get(cfg.model).compiled.param_names)
        self.calls = 0

    def chunk(self, generator, rows, designs=None):
        self.calls += 1
        return set_training.Rows(theta=torch.zeros((rows, self.nd.shape[1] + self.rescale.shape[1])),
                                 nd=self.nd.expand(rows, -1), rescale=self.rescale.expand(rows, -1),
                                 designs=local_map._repeated(designs, rows))


def test_a_prior_draw_too_near_the_edge_or_the_guard_is_drawn_again_and_counted(cfg, experiment, designs):
    """A draw whose k sits at its box's low end is drawn again from the same stream, counted in its point's
    ``redrawn``: the first point is the stream's second draw, and the next is the stream's third point, whatever it
    drew again on its way, counted alike (at this seed one of its draws is drawn again). A draw whose time scale takes
    the design's longest recording past the simulator's fine-step guard (here every draw, at a design of 2^25 frames)
    is drawn again too, and after a hundred draws again the draws are refused under their count."""
    index = list(registry.get(_NAME).compiled.param_names).index("k")
    plain = local_map.points_of(cfg, local_map.BoxDraws(cfg, experiment), experiment, designs, cells=(),
                                prior_draws=3, seed=_SEED, margin=0.01)
    assert [point.redrawn for point in plain] == [0, 0, 1]
    sampler = _FirstAt(local_map.BoxDraws(cfg, experiment), index, cfg.params_dict["k"][1][0])
    points = local_map.points_of(cfg, sampler, experiment, designs, cells=(), prior_draws=2, seed=_SEED, margin=0.01)
    assert [(point.source, point.draw, point.redrawn) for point in points] == [("prior", 1, 1), ("prior", 2, 1)]
    assert sampler.calls == 4
    assert np.array_equal(points[0].physical, plain[1].physical)
    assert np.array_equal(points[1].physical, plain[2].physical)
    far = replace(designs, frames=torch.full_like(designs.frames, 2 ** 25))
    always = _Always(cfg, _cell(cfg))
    with pytest.raises(Refusal) as refused:
        local_map.points_of(cfg, always, experiment, far, cells=(), prior_draws=1, seed=_SEED, margin=0.01)
    assert refused.value.field == "prior_draws" and always.calls == 1 + local_map.POINT_REDRAWS, refused.value


# ── the derivatives at a point ───────────────────────────────────────────────────────────────────────────────────────
def test_a_replicate_not_usable_in_any_set_is_left_out_of_every_set_of_its_point():
    """A point of three parameters read by two readers of a stand-in simulation, linear in the parameters with a noise
    of each replicate's own: replicate 5, not usable by the first reader at one end of one difference, and replicate 9,
    whose numbers the second reader gives as not finite at the point itself, are left out of every set's reading by
    both readers, by differences and by a cloud. Each reading is then the arithmetic's own over the ten replicates
    kept, the whitening from the point's call; the calls are the point, under common numbers of its own, then each
    parameter stepped by +h and -h in its coordinate over its spread (or the cloud's offsets), under the steps' common
    numbers, each one parameter set repeated for every replicate; from the one generator, the steps' numbers are drawn
    first, then the cloud's offsets, then the point's own numbers."""
    rng = np.random.default_rng(7)
    parameters, width, replicates, h = 3, 4, 12, 0.03
    a = rng.normal(size=(width, parameters))
    noise = rng.normal(size=(replicates, width))
    point = local_map.Point(source="cell", cells=("c",), draw=None, physical=np.array([0.5, 2.0, 1.5]), redrawn=0)
    logged, spread = (False, True, True), np.array([0.2, 0.5, 1.0])
    for route in local_map.ROUTES:
        calls, handed, under = [], [], []

        class _Simulated:
            def __init__(self, common):
                handed.append(common)
                self.common = common

            def simulate(self, physical):
                calls.append(np.array(physical, dtype=np.float64))
                under.append(self.common)
                return len(calls) - 1

        def first(call):
            usable = np.ones(replicates, dtype=bool)
            usable[5] = call != 4
            return noise + calls[call] @ a.T, usable

        def second(call):
            values = 2.0 * noise + calls[call] @ a.T
            if call == 0:
                values[9, 1] = math.nan
            return values, np.ones(replicates, dtype=bool)

        got = local_map.derivatives(_Simulated, [first, second], point, logged, spread, route=route,
                                    replicates=replicates, step=h, cloud_calls=6, cloud_spread=0.05,
                                    generator=torch.Generator().manual_seed(3), stride_of=lambda physical: 7)
        drawn = torch.Generator().manual_seed(3)
        steps = local_map.common_numbers(drawn)
        offsets = local_map.cloud_offsets(drawn, 6, parameters, 0.05) if route == "cloud" else None
        own = local_map.common_numbers(drawn)
        assert handed == [steps, own] and own != steps, route
        assert len(calls) == (1 + 2 * parameters if route == "differences" else 1 + 6), route
        assert under == [own] + [steps] * (len(calls) - 1), route
        assert all((call == call[0]).all() and call.shape == (replicates, parameters) for call in calls)
        assert got.left_out == 2 and got.stride == 7 and got.strides == [7] * len(calls), route
        keep = np.ones(replicates, dtype=bool)
        keep[[5, 9]] = False
        at = identifiability.coordinates(point.physical[None], logged)[0]
        assert np.array_equal(calls[0][0], point.physical)
        for k, (read, reading, white) in enumerate(zip((first, second), got.readings, got.whitenings)):
            each = [read(call)[0][keep] for call in range(len(calls))]
            want_white = identifiability.whitening(each[0])
            assert white.factor == want_white.factor and np.array_equal(white.matrix, want_white.matrix)
            if route == "differences":
                for j in range(parameters):
                    for sign, call in ((1, 1 + 2 * j), (-1, 2 + 2 * j)):
                        moved = at.copy()
                        moved[j] += sign * h * spread[j]
                        assert np.array_equal(calls[call][0], identifiability.physical_from(moved[None], logged)[0])
                want = identifiability.difference_reading(np.stack(each[1::2]), np.stack(each[2::2]), h, want_white)
                assert np.array_equal(reading.noise, want.noise), (route, k)
            else:
                assert np.array_equal(got.offsets, offsets)
                for call in range(6):
                    assert np.array_equal(calls[1 + call][0], identifiability.physical_from(
                        (at + offsets[call] * spread)[None], logged)[0])
                shared = np.broadcast_to(offsets[:, None, :], (6, 10, parameters)).copy()
                want = identifiability.cloud_reading(np.stack(each[1:]), shared, want_white)
            assert np.array_equal(reading.fisher, want.fisher), (route, k)


def test_the_whitening_comes_from_a_call_of_its_own_so_a_parameter_that_moves_only_the_noise_reads_none():
    """A stand-in reader of 40 numbers, linear in two parameters at the point 0, read over 64 replicates whose noise
    is drawn from the random numbers each call is made under: the first parameter scales the replicates' own noise and
    moves nothing else, so the reader learns nothing of it and its Fisher information is 0; the second moves the mean
    along a fixed direction ``v`` and nothing else, its information ``g^2 v^T Sigma^-1 v``. Over 60 seeded points, each
    parameter's mean Fisher information lies within four standard errors of its truth. Were the whitening made from
    the steps' own random numbers, the first parameter's differences would move along the very replicates the whitening
    was made from, so that the noise taken off its information would be read as ``c`` times itself, ``c`` the
    inverse-Wishart factor (64 - 40 - 2) / 63, and its information would read ``(1 - c) 40 / 64``, about 0.41, more
    than ten standard errors above 0 (0.416 at a standard error of 0.029, measured so): the whitening is made from a
    call of its own, under random numbers drawn apart."""
    width, replicates, trials, h = 40, 64, 60, 0.03
    rng = np.random.default_rng(17)
    a = 0.5 * rng.normal(size=(width, width)) / math.sqrt(width) + np.eye(width)
    v = rng.normal(size=width)
    gains = np.array([0.0, 0.5])
    truth = np.array([0.0, gains[1] ** 2 * float(v @ np.linalg.solve(a @ a.T, v))])
    point = local_map.Point(source="cell", cells=("c",), draw=None, physical=np.zeros(2), redrawn=0)

    class _Simulated:
        """The replicates' noise ``A eps_r``, ``eps_r`` drawn from the common numbers a call is made under."""

        def __init__(self, common):
            words = [common.word % 2 ** 32, common.key[0] % 2 ** 32, common.key[1] % 2 ** 32]
            self.noise = np.random.default_rng(words).normal(size=(replicates, width)) @ a.T

        def simulate(self, physical):
            return self.noise, np.asarray(physical, dtype=np.float64)[0]

    def read(call):
        noise, u = call
        return float(u @ gains) * v[None, :] + math.exp(u[0]) * noise, np.ones(replicates, dtype=bool)

    fishers = np.array([np.diag(local_map.derivatives(
        _Simulated, [read], point, (False, False), np.ones(2), route="differences", replicates=replicates, step=h,
        cloud_calls=3, cloud_spread=0.05, generator=torch.Generator().manual_seed(1000 + trial),
        stride_of=lambda physical: 1).readings[0].fisher) for trial in range(trials)])
    mean, error = fishers.mean(axis=0), fishers.std(axis=0, ddof=1) / math.sqrt(trials)
    assert (np.abs(mean - truth) < 4 * error).all(), (mean, truth, error)


# ── the map and the rough report ─────────────────────────────────────────────────────────────────────────────────────
def _on_the_processor(mp, cfg, made=None):
    """The set simulation call replaced, through ``mp``, by the processor's stand-in, made for the experiment and the
    statistic sets each stage hands it (each kept in ``made`` when given), and the card said to be there: the stages
    run on a card alone, and the stand-in is the suite's own, not a hook of theirs."""
    def simulator(spec, experiment, *, chosen, **_settings):
        call = _ProcessorCall(cfg, experiment, chosen)
        if made is not None:
            made.append(call)
        return call

    mp.setattr(local_map, "SetSimulator", simulator)
    mp.setattr(local_map.torch.cuda, "is_available", lambda: True)


def _spontaneous(tiny):
    """The tiny posterior's own experiment kept to its spontaneous recordings, two of 1 s, and so to no condition: a
    design it is read at that the processor's stand-in simulates."""
    kept = tuple(recording for recording in tiny.experiment.recordings if recording.condition is None)
    assert len(kept) == 2
    return replace(tiny.experiment, recordings=kept, conditions=())


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def records(cfg, tiny, bench):
    """On the processor's stand-in, eight replicates a call, from one seed: the map of the tiny posterior at its
    spontaneous design, at the cell the box reads and no draw of the prior (at the prior's draws this tiny posterior's
    fresh encoder gives one representation to every replicate, so that every number is dropped and the map reads
    nothing there); the rough report of the cut bench experiment at its cells, the box alone; and the rough report of
    it drawn from the tiny prior at one draw. Each with the stand-in it ran."""
    made = []
    with pytest.MonkeyPatch.context() as mp:
        _on_the_processor(mp, cfg, made)
        design = _spontaneous(tiny)
        small = {"seed": _SEED, "replicates": _REPLICATES, "store": tiny.store}
        mapped = local_map.map_sets(cfg, tiny.posterior, design, prior_draws=0, name="map", **small)
        rough = local_map.rough_sets(cfg, bench, prior_draws=0, name="rough", **small)
        drawn = local_map.rough_sets(cfg, bench, prior=tiny.prior, cells=(), prior_draws=1, name="rough-p", **small)
    return SimpleNamespace(map=mapped, rough=rough, rough_with_prior=drawn, design=design, made=made)


def _changed(names, strides) -> list:
    """The parameters whose call at +h or at -h ran at another stride than the point's, ``strides`` a call each in
    the order of a reading by differences."""
    return [name for j, name in enumerate(names) if strides[1 + 2 * j] != strides[0] or strides[2 + 2 * j] != strides[0]]


def test_the_map_and_rough_records_are_sets_diagnostics_listed_with_their_variant_and_design(cfg, tiny, records,
                                                                                             bench):
    """The map is a diagnostic of the sets of recordings, variant "local map", its parents the posterior and its prior;
    the rough report of the box alone has no parent, its bounds file named and hashed in its configuration, and drawn
    from a prior it names that prior. The store's listing shows each one's variant as its check and its design's name.
    The record names the box's parameters in its order, the order of every matrix in it (a record's keys are written
    sorted, so a mapping by name keeps no order). Each point holds its values, its source and cells, the replicates
    left out, the stride the point's call ran at and the parameters whose step changed it (the stand-in's own
    strides), the call its whitening was made from, and each reading its width, the numbers dropped, the shrinkage,
    the whitening's factor, each parameter's noise, the Fisher matrix and its eigenvalues and weakest directions: for
    the map, one entry a member, for the rough report at the point itself."""
    loaded, rough, drawn = records.map, records.rough, records.rough_with_prior
    m = loaded.manifest.to_dict()
    assert m["body"]["diagnostic"] == "sets" and m["body"]["variant"] == "local map"
    assert m["body"]["results"]["mode"] == "sets" and earlier.is_earlier(m) is False
    assert loaded.manifest.parents == {"posterior": tiny.posterior.id, "prior": tiny.prior.id}
    assert rough.manifest.parents == {} and rough.manifest.config["bounds"]["sha256"] == _sha256(cfg.sources["bounds"])
    assert drawn.manifest.parents == {"prior": tiny.prior.id}
    rows = {row.name: row for row in tiny.store.list("diagnostic")}
    assert (rows["map"].check, rows["map"].design) == ("local map", records.design.name)
    assert (rows["rough"].check, rows["rough"].design) == ("rough report", bench.name)
    assert (rows["rough-p"].check, rows["rough-p"].design) == ("rough report", bench.name)
    names = _names(cfg)
    results = loaded.results
    assert (results["what"], results["route"], results["step"]) == ("local map", "differences", local_map.STEP)
    assert (results["replicates"], results["seed"], results["variables"]) == (_REPLICATES, _SEED, ["x", "p"])
    assert results["design"] == {"name": records.design.name, "sha256": set_calibration.design_digest(records.design)}
    assert results["parameters"] == names and set(results["coordinates"]["spread"]) == set(names)
    assert results["coordinates"]["linear"] == ["s", "delta_E"]
    assert results["coordinates"]["logged"] == [name for name in names if name not in ("s", "delta_E")]
    (point,) = results["points"]
    assert ((point["source"], point["cells"], point["draw"], point["redrawn"], point["replicates_left_out"])
            == ("cell", ["master_spont_tier1"], None, 0, 0))
    assert point["values"] == dict(zip(names, _cell(cfg).tolist()))
    strides = records.made[0].strides
    assert len(strides) == 1 + 2 * len(names)
    assert (point["stride"], point["stride_changed"]) == (strides[0], _changed(names, strides))
    (entry,) = point["members"]
    assert entry["member"] == tiny.posterior.id and entry["width"] == 32
    for reading in (entry, rough.results["points"][0], drawn.results["points"][0]):
        fisher = np.array(reading["fisher"])
        assert fisher.shape == (len(names), len(names)) and np.array_equal(fisher, fisher.T)
        assert reading["eigenvalues"] == identifiability.eigenvalues(fisher) and len(reading["weakest"]) == 3
        assert set(reading["noise"]) == set(names) and all(value >= 0.0 for value in reading["noise"].values())
        assert reading["shrinkage"] > 0.0 and reading["whitening_factor"] == 1.0, "eight replicates are shrunk"
        assert 0 <= reading["columns_dropped"] < reading["width"]
    assert results["angles"] == {}
    (cell,) = rough.results["points"]
    assert (cell["source"], cell["cells"], cell["draw"], cell["redrawn"]) == ("cell", ["master_spont_tier1"], None, 0)
    assert "members" not in cell and cell["values"] == dict(zip(names, _cell(cfg).tolist()))
    assert (cell["stride"], cell["stride_changed"]) == (records.made[1].strides[0],
                                                        _changed(names, records.made[1].strides))
    for one in (point, cell, drawn.results["points"][0]):
        assert one["whitening_call"] == local_map.WHITENING_CALL
    settings = rough.manifest.body["settings"]
    assert settings["experiment"] == {"name": bench.name, "sha256": set_calibration.design_digest(bench)}
    assert settings["prior"] is None and drawn.manifest.body["settings"]["prior"] == tiny.prior.id
    assert rough.results["design"] == settings["experiment"]
    assert (drawn.results["points"][0]["source"], drawn.results["points"][0]["draw"]) == ("prior", 1)


def test_the_rough_report_says_it_sees_only_its_statistics(records):
    """The rough report's one limit is that it sees only its statistics, and the map's that it holds at its points
    alone, each in its own words."""
    assert local_map.ROUGH_LIMIT == (
        "This report sees only what the generic set's and the between set's numbers, and each variable's offset and "
        "scale, see of the recordings: a trained posterior's representation may see more or less, and nothing here "
        "gates a training.")
    assert local_map.MAP_LIMIT == (
        "The map holds at its points alone, for the representation learned, at the design and variables read; a "
        "direction weak at every point tested may be strong elsewhere.")
    assert records.rough.results["limits"] == [local_map.ROUGH_LIMIT]
    assert records.rough_with_prior.results["limits"] == [local_map.ROUGH_LIMIT]
    assert records.map.results["limits"] == [local_map.MAP_LIMIT]


@pytest.fixture(scope="module")
def averaged(cfg, tiny):
    """A second tiny member, its networks fresh from another seed, and the average of it and the tiny posterior."""
    second, _experiment = two_variable_set_posterior(tiny.store, cfg, tiny.prior, lo=1.0, hi=2.0, name="two-b",
                                                     seed=6)
    average = set_average.average_sets(cfg, [tiny.posterior.id, second.id], name="avg", store=tiny.store)
    return SimpleNamespace(second=second, average=average)


def test_the_map_of_an_average_is_each_members_map_and_their_mean(cfg, tiny, averaged, monkeypatch, caplog):
    """The map of an average of two tiny members, on the processor, at the cell the box reads from one seed: one entry
    a member, in the average's order, each of the member's width of 32 and equal to the member's own map from the same
    seed; the mean's Fisher matrix their mean, its eigenvalues its own; the angles kept for each member and for the
    mean. The lines the stage says name each parameter's noise and the stride."""
    _on_the_processor(monkeypatch, cfg)
    design = _spontaneous(tiny)
    small = {"prior_draws": 0, "seed": _SEED, "replicates": _REPLICATES, "store": tiny.store}
    caplog.set_level(logging.INFO, logger="core")
    whole = local_map.map_sets(cfg, averaged.average, design, **small)
    said = "\n".join(record.getMessage() for record in caplog.records if record.name == local_map.__name__)
    alone = [local_map.map_sets(cfg, member, design, **small) for member in (tiny.posterior, averaged.second)]
    (point,) = whole.results["points"]
    assert [entry["member"] for entry in point["members"]] == [tiny.posterior.id, averaged.second.id]
    for entry, single in zip(point["members"], alone):
        assert entry["width"] == 32 and entry == single.results["points"][0]["members"][0]
    fishers = np.stack([np.array(entry["fisher"]) for entry in point["members"]])
    mean = np.array(point["mean"]["fisher"])
    assert np.array_equal(mean, fishers.mean(axis=0)) and not np.array_equal(fishers[0], fishers[1])
    assert point["mean"]["eigenvalues"] == identifiability.eigenvalues(mean) and len(point["mean"]["weakest"]) == 3
    assert whole.results["angles"] == {tiny.posterior.id: {}, averaged.second.id: {}, "mean": {}}
    assert "noise" in said and "stride" in said and "k " in said, said


def test_the_map_and_rough_report_refuse_before_simulating(cfg, tiny, bench, monkeypatch):
    """Each refusal before anything is simulated, under its key, for the map and the rough report alike, the set
    simulation call standing in to fail if it is ever made: replicates below 8; a route of neither kind; prior draws
    below 0; no point at all; a step, a cloud's spread or a cloud too small to span the parameters; a taken name; a
    seed out of range; a variable the design does not record; a device that is not the card; a cell that is not
    there; and, last, no card available."""
    def never(*_given, **_named):
        raise AssertionError("the set simulation call was made")

    monkeypatch.setattr(local_map, "SetSimulator", never)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    write_diagnostic(tiny.store, cfg, diagnostic="sets", variant="local map", name="taken")
    design = _spontaneous(tiny)
    small = {"seed": _SEED, "replicates": _REPLICATES, "store": tiny.store}

    def mapped(**given):
        return local_map.map_sets(cfg, tiny.posterior, design, **{**small, **given})

    def rough(**given):
        return local_map.rough_sets(cfg, bench, **{**small, **given})

    cases = [({"replicates": 7}, "replicates"), ({"route": "slope"}, "route"), ({"prior_draws": -1}, "prior_draws"),
             ({"cells": (), "prior_draws": 0}, "cell"), ({"step": 0.0}, "route"), ({"step": math.nan}, "route"),
             ({"route": "cloud", "cloud_spread": -0.1}, "route"), ({"cloud_calls": len(_names(cfg))}, "route"),
             ({"name": "taken"}, "name"), ({"seed": -1}, "seed"), ({"variables": ("q",)}, "variables"),
             ({"device": "cpu"}, "device"), ({"cells": ("nosuch",)}, "cell")]
    for stage in (mapped, rough):
        for given, key in cases:
            with pytest.raises(Refusal) as refused:
                stage(**given)
            assert refused.value.field == key, (stage.__name__, given, refused.value)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: False)
    for stage in (mapped, rough):
        with pytest.raises(Refusal) as refused:
            stage()
        assert refused.value.field == "device", (stage.__name__, refused.value)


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


@pytest.mark.gpu
def test_a_tiny_map_and_rough_report_on_the_card(cfg, tiny, bench):
    """The map of the tiny posterior at its own design, both drives and spontaneous recordings, at the cell the box
    reads and one prior draw, and the rough report of the cut bench experiment at its cell, eight replicates a call
    through the set simulation call itself on the card: each record written, each reading's Fisher matrix finite and
    of the box's parameters, each parameter's noise beside it, the stride its point ran at recorded."""
    names = _names(cfg)
    mapped = local_map.map_sets(cfg, tiny.posterior, tiny.experiment, prior_draws=1, seed=_SEED,
                                replicates=_REPLICATES, store=tiny.store, name="card-map")
    rough = local_map.rough_sets(cfg, bench, prior_draws=0, seed=_SEED, replicates=_REPLICATES, store=tiny.store,
                                 name="card-rough")
    mapped_point, _drawn = mapped.results["points"]
    (rough_point,) = rough.results["points"]
    assert set(mapped.results["angles"]) == {"master_spont_tier1 / draw 1"}
    for point, reading in ((mapped_point, mapped_point["members"][0]), (rough_point, rough_point)):
        fisher = np.array(reading["fisher"])
        assert fisher.shape == (len(names), len(names)) and np.isfinite(fisher).all()
        assert set(reading["noise"]) == set(names) and point["stride"] >= 1
        assert point["replicates_left_out"] < _REPLICATES
