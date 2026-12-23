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

from core import cli, config, registry, rng
from core.artifacts import ArtifactStore, earlier
from core.experiments import experiment_text, read_experiment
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
    differ only in their drives, then eight draws. The same seed draws the same points; the box handed is not
    changed."""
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


def test_each_cell_read_as_a_point_is_read_once_and_kept_with_the_record(cfg, tiny, bench, monkeypatch, tmp_path):
    """The cells a map or a rough report reads as points are files it was made from: each is read once, and the record
    holds each as it was read, under its own name, in place of a cell the configuration was handed with. One read at
    draws of the prior alone holds that one, as any record does; a cell left out of the points is not among them."""
    inputs_of_your_own(monkeypatch, tmp_path)
    folder = config.cells_folder(_NAME)
    text = (folder / "master_spont_tier1.txt").read_text(encoding="utf-8")
    (folder / "softer.txt").write_text(text.replace("\nk = 0.8\n", "\nk = 0.7\n"), encoding="utf-8")
    (folder / "broken.txt").write_bytes(b"# Non-dimensional Parameters\nk = \xff\n")
    read, whole = [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: (read.append(path), whole(path))[1])
    _on_the_processor(monkeypatch, cfg, [])
    small = {"seed": _SEED, "replicates": _REPLICATES, "store": tiny.store}

    def kept(loaded) -> dict:
        inputs = {key: entry for key, entry in loaded.manifest.inputs.items() if key.startswith("cell")}
        for entry in inputs.values():
            assert _sha256(loaded.path / entry["copy"]) == entry["sha256"] == loaded.manifest.payloads[entry["copy"]]
        return {key: entry["copy"] for key, entry in inputs.items()}

    rough = local_map.rough_sets(cfg, bench, prior_draws=0, **small)
    assert [path.name for path in read if path.parent == folder].count("softer.txt") == 1
    assert sorted(kept(rough).values()) == ["master_spont_tier1.txt", "softer.txt"] and set(kept(rough)) == {
        "cell", "cell_2"}
    mapped = local_map.map_sets(cfg, tiny.posterior, _spontaneous(tiny), cells=("softer",), prior_draws=0, **small)
    assert kept(mapped) == {"cell": "softer.txt"}
    drawn = local_map.rough_sets(cfg, bench, cells=(), prior_draws=1, **small)
    assert kept(drawn) == {"cell": "master_spont_tier1.txt"}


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
    kept, the whitening from the point's call, and taken again over the first five and the last five under that same
    whitening, the point's two halves; the calls are the point, under common numbers of its own, then each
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
            for side, rows in zip(got.halves[k], (slice(0, 5), slice(5, 10))):
                if route == "differences":
                    half = identifiability.difference_reading(np.stack([one[rows] for one in each[1::2]]),
                                                              np.stack([one[rows] for one in each[2::2]]), h,
                                                              want_white)
                else:
                    half = identifiability.cloud_reading(np.stack([one[rows] for one in each[1:]]), shared[:, rows],
                                                         want_white)
                assert np.array_equal(side.fisher, half.fisher), (route, k, rows)


def test_the_whitening_comes_from_a_call_of_its_own_and_a_parameter_that_moves_only_the_noise_reads_its_scatter():
    """A stand-in reader of 40 numbers, linear in two parameters at the point 0, read over 128 replicates whose noise
    is drawn from the random numbers each call is made under: the first parameter scales the replicates' own noise and
    moves nothing else, so the reader's mean does not move with it, the information in that mean is 0, and the
    information in its scatter is a normal reader's for a scale of the noise, ``2W``, 80 on 40 numbers (times
    ``(sinh(2h) / 2h)^2`` for the step's own curvature); the second moves the mean along a fixed direction ``v`` and
    nothing else, its information ``g^2 v^T Sigma^-1 v`` and its scatter's 0. Over 60 seeded points, each parameter's
    mean Fisher information, and each of its two parts, lies within four standard errors of its truth. Were the
    whitening made from the steps' own random numbers, the first parameter's differences would move along the very
    replicates the whitening was made from, so that the noise taken off its mean's information would be read as ``c``
    times itself, ``c`` the inverse-Wishart factor, and that information would read ``(1 - c) 40 / 128`` above 0:
    the whitening is made from a call of its own, under random numbers drawn apart, and its mean part reads 0."""
    width, replicates, trials, h = 40, 128, 60, 0.03
    rng = np.random.default_rng(17)
    a = 0.5 * rng.normal(size=(width, width)) / math.sqrt(width) + np.eye(width)
    v = rng.normal(size=width)
    gains = np.array([0.0, 0.5])
    means = np.array([0.0, gains[1] ** 2 * float(v @ np.linalg.solve(a @ a.T, v))])
    scatters = np.array([2 * width * (math.sinh(2 * h) / (2 * h)) ** 2, 0.0])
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

    readings = [local_map.derivatives(
        _Simulated, [read], point, (False, False), np.ones(2), route="differences", replicates=replicates, step=h,
        cloud_calls=3, cloud_spread=0.05, generator=torch.Generator().manual_seed(1000 + trial),
        stride_of=lambda physical: 1).readings[0] for trial in range(trials)]
    assert scatters[0] == pytest.approx(2 * width, rel=2e-3)
    for field, truth in (("fisher", means + scatters), ("fisher_mean", means), ("scatter", scatters)):
        values = np.array([np.diag(getattr(reading, field)) for reading in readings])
        mean, error = values.mean(axis=0), values.std(axis=0, ddof=1) / math.sqrt(trials)
        assert (np.abs(mean - truth) <= 4 * error + 1e-12).all(), (field, mean, truth, error)


def test_a_reader_whose_numbers_keep_none_leaves_its_point_unread_and_one_that_repeats_a_number_is_read_without_it():
    """Twelve replicates read by two readers: where the second's fourth number repeats its first, the point is read,
    that number left out of its whitening and counted, and the second's reading is that of its first three numbers
    alone (the mean's part alone in both, twelve replicates leaving the whitening no halves, the same reason given in
    both); where the
    first's numbers do not vary over the replicates, so that none is kept, the point is not read,
    saying why and naming the reader's place, its replicates all usable; no reading of numbers whitened by nothing is
    taken as one that learns nothing."""
    point = local_map.Point(source="cell", cells=("c",), draw=None, physical=np.array([0.5, 2.0]), redrawn=0)
    replicates = 12
    rng = np.random.default_rng(41)

    class _Simulated:
        def __init__(self, common):
            self.common = common

        def simulate(self, physical):
            return np.asarray(physical, dtype=np.float64)[0]

    def fine(u):
        return rng.normal(size=(replicates, 3)) + float(u.sum()), np.ones(replicates, dtype=bool)

    def repeated(u):
        values = rng.normal(size=(replicates, 3)) + float(u.sum())
        return np.concatenate([values, values[:, :1]], axis=1), np.ones(replicates, dtype=bool)

    def still(_u):
        return np.full((replicates, 3), 2.5), np.ones(replicates, dtype=bool)

    def three(u):
        return repeated(u)[0][:, :3], np.ones(replicates, dtype=bool)

    def at(readers, seed):
        rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        return local_map.derivatives(_Simulated, readers, point, (False, False), np.ones(2), route="differences",
                                     replicates=replicates, step=0.03, cloud_calls=3, cloud_spread=0.05,
                                     generator=torch.Generator().manual_seed(1), stride_of=lambda physical: 1)

    got, alone = at([fine, repeated], 41), at([fine, three], 41)
    assert (got.whitenings[1].repeated, got.whitenings[1].width) == (1, 4) and got.left_out == 0
    assert got.whitenings[1].columns.tolist() == [0, 1, 2] and alone.whitenings[1].repeated == 0
    for field in ("fisher", "fisher_mean", "error"):
        assert np.allclose(getattr(got.readings[1], field), getattr(alone.readings[1], field), rtol=1e-9,
                           atol=1e-12), field
    assert got.readings[1].scatter is None and got.readings[1].scatter_unread == alone.readings[1].scatter_unread
    with pytest.raises(local_map.NotRead) as unread:
        at([still, fine], 41)
    assert unread.value.reader == 0 and unread.value.left_out == 0, unread.value
    assert "nothing is read" in str(unread.value), str(unread.value)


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
    fresh encoder gives one representation to every replicate, so that every number is dropped and the point is not
    read); the rough report of the cut bench experiment at its cells and one draw of the box, the box alone; and the
    rough report of it drawn from the tiny prior at one draw. Each with the stand-in it ran."""
    made = []
    with pytest.MonkeyPatch.context() as mp:
        _on_the_processor(mp, cfg, made)
        design = _spontaneous(tiny)
        small = {"seed": _SEED, "replicates": _REPLICATES, "store": tiny.store}
        mapped = local_map.map_sets(cfg, tiny.posterior, design, prior_draws=0, name="map", **small)
        rough = local_map.rough_sets(cfg, bench, prior_draws=1, name="rough", **small)
        drawn = local_map.rough_sets(cfg, bench, prior=tiny.prior, cells=(), prior_draws=1, name="rough-p", **small)
    return SimpleNamespace(map=mapped, rough=rough, rough_with_prior=drawn, design=design, made=made)


def _changed(names, strides) -> list:
    """The parameters whose call at +h or at -h ran at another stride than the point's, ``strides`` a call each in
    the order of a reading by differences."""
    return [name for j, name in enumerate(names)
            if strides[1 + 2 * j] != strides[0] or strides[2 + 2 * j] != strides[0]]


def test_the_map_and_rough_records_are_sets_diagnostics_listed_with_their_variant_and_design(cfg, tiny, records,
                                                                                             bench):
    """The map is a diagnostic of the sets of recordings, variant "local map", its parents the posterior and its prior;
    the rough report of the box alone has no parent, its bounds file named and hashed in its configuration, and drawn
    from a prior it names that prior. The store's listing shows each one's variant as its check and its design's name.
    The record names the box's parameters in its order, the order of every matrix in it (a record's keys are written
    sorted, so a mapping by name keeps no order). Each point holds its values, its source and cells, the replicates
    left out, the stride the point's call ran at and the parameters whose step changed it (the stand-in's own
    strides), the call its whitening was made from, and each reading its width, the numbers dropped and those left out
    for repeating others, the shrinkage, the whitening's factor and its relative error (none, for a covariance shrunk),
    each parameter's information (the Fisher matrix's diagonal) beside its standard error and its part from the mean,
    its noise taken off, the Fisher matrix, and its eigenvalues, weakest directions and noise angles: for the map, one
    entry a member, for the rough report at the point itself. Eight replicates shrink every covariance, so that no
    reading has halves to read the scatter under: each is the mean's part alone, its scatter's part and the halves'
    freedoms none, and it says why."""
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
    assert results["design"] == {"name": records.design.name, "sha256": set_calibration.design_digest(records.design),
                                 "text": experiment_text(records.design)}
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
    for reading in (entry, *rough.results["points"], drawn.results["points"][0]):
        fisher = np.array(reading["fisher"])
        assert fisher.shape == (len(names), len(names)) and np.array_equal(fisher, fisher.T)
        assert reading["eigenvalues"] == identifiability.eigenvalues(fisher) and len(reading["weakest"]) == 3
        assert reading["information"] == dict(zip(names, np.diag(fisher).tolist()))
        assert set(reading["error"]) == set(names) and all(value >= 0.0 for value in reading["error"].values())
        assert set(reading["noise_taken_off"]) == set(names)
        assert all(value >= 0.0 for value in reading["noise_taken_off"].values())
        assert reading["shrinkage"] > 0.0 and reading["whitening_factor"] == 1.0, "eight replicates are shrunk"
        assert reading["whitening_error"] is None, "a shrunk covariance's whitening counts no error"
        assert len(reading["noise_angles"]) == 3 and all(0.0 <= angle <= 90.0 for angle in reading["noise_angles"])
        assert 0 <= reading["columns_dropped"] < reading["width"] and reading["columns_repeated"] >= 0
        assert reading["columns_dropped"] + reading["columns_repeated"] < reading["width"]
        assert reading["fisher_mean"] == reading["fisher"] and reading["information_mean"] == reading["information"]
        assert reading["fisher_scatter"] is None and reading["information_scatter"] is None
        assert reading["halves_freedom"] is None
        assert reading["scatter_unread"].startswith("the whitening's covariance was shrunk, its 8 replicates too few "
                                                    "for its "), reading["scatter_unread"]
    assert results["angles"] == {}
    cell, _drawn = rough.results["points"]
    assert (cell["source"], cell["cells"], cell["draw"], cell["redrawn"]) == ("cell", ["master_spont_tier1"], None, 0)
    assert "members" not in cell and cell["values"] == dict(zip(names, _cell(cfg).tolist()))
    assert (cell["stride"], cell["stride_changed"]) == (records.made[1].strides[0],
                                                        _changed(names, records.made[1].strides))
    for one in (point, cell, drawn.results["points"][0]):
        assert one["whitening_call"] == local_map.WHITENING_CALL
    settings = rough.manifest.body["settings"]
    assert settings["experiment"] == {"name": bench.name, "sha256": set_calibration.design_digest(bench)}
    assert settings["prior"] is None and drawn.manifest.body["settings"]["prior"] == tiny.prior.id
    assert rough.results["design"] == {**settings["experiment"], "text": experiment_text(bench)}
    assert (drawn.results["points"][0]["source"], drawn.results["points"][0]["draw"]) == ("prior", 1)


def test_the_rough_report_says_it_sees_only_its_statistics(records):
    """The rough report's one limit is that it sees only its statistics, and the map's that it holds at its points
    alone, each in its own words; and each says that the information it reads is a normal reader's, of the mean and
    the covariance of the reader's numbers, a lower bound where their higher moments move, and that a direction among
    eigenvalues within noise of one another is not determined, an angle no wider than the noise angles being noise.
    A record with a reading whose whitening had no halves, as each of these at eight replicates, carries a line of its
    own besides, that such a reading is the mean's alone, word for word; a record read by a cloud carries the cloud's
    line instead (its test is the cloud's)."""
    reading = ("Each parameter's information is a normal reader's, what moves the mean of the reader's numbers and "
               "what moves their covariance, read with the covariance measured: what the numbers carry beyond those "
               "two is not counted, so that it is a lower bound on what the reader carries where their higher moments "
               "move. A direction among eigenvalues within noise of one another is not determined: an angle between "
               "two points no wider than their noise angles is noise, not a turning.")
    assert local_map.ROUGH_LIMIT == (
        "This report sees only what the generic set's and the between set's numbers, and each variable's offset and "
        "scale, see of the recordings: a trained posterior's representation may see more or less, and nothing here "
        "gates a training. " + reading)
    assert local_map.MAP_LIMIT == (
        "The map holds at its points alone, for the representation learned, at the design and variables read; a "
        "direction weak at every point tested may be strong elsewhere. " + reading)
    assert local_map.NO_HALVES_LIMIT == (
        "Where a reading's whitening has no halves (each half of the point's replicates outnumbering the numbers kept "
        "by fewer than five, or its covariance shrunk), its information is what moves the reader's mean alone, with "
        "the mean's error: a lower bound on what the reader carries where the covariance was taken as it is, and "
        "biased by a factor no reading knows where it was shrunk. The scatter is read under the whitenings of the two "
        "halves, made apart, and one whitening serving both would square its own noise into the reading with no "
        "honest error. Each such reading says why.")
    assert records.rough.results["limits"] == [local_map.ROUGH_LIMIT, local_map.NO_HALVES_LIMIT]
    assert records.rough_with_prior.results["limits"] == [local_map.ROUGH_LIMIT, local_map.NO_HALVES_LIMIT]
    assert records.map.results["limits"] == [local_map.MAP_LIMIT, local_map.NO_HALVES_LIMIT]


def test_the_angles_between_two_points_are_read_from_their_fisher_matrices(records):
    """The rough report of the cell and one draw of the box: its one pair of points, "master_spont_tier1 / draw 1",
    holds the largest principal angles between the spans of their weakest one, two and three directions, each between
    0 and 90 degrees and each the angle recomputed here from the two points' recorded Fisher matrices; each point holds
    its noise angles, three, between 0 and 90 degrees."""
    results = records.rough.results
    first, second = results["points"]
    assert (first["source"], second["source"], second["draw"]) == ("cell", "prior", 1)
    assert list(results["angles"]) == ["master_spont_tier1 / draw 1"]
    one = np.linalg.eigh(np.array(first["fisher"]))[1]
    two = np.linalg.eigh(np.array(second["fisher"]))[1]
    want = [float(np.max(identifiability.angles(one[:, :k], two[:, :k]))) for k in (1, 2, 3)]
    got = results["angles"]["master_spont_tier1 / draw 1"]
    assert got == pytest.approx(want, rel=0, abs=1e-9) and all(0.0 <= angle <= 90.0 for angle in got), (got, want)
    for point in (first, second):
        assert len(point["noise_angles"]) == 3 and all(0.0 <= angle <= 90.0 for angle in point["noise_angles"])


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
    seed; the mean's Fisher matrix their mean, its eigenvalues and its noise angles its own; the angles kept for each
    member and for the mean. Eight replicates leave each member's whitening no halves: the mean is the members' mean
    parts' mean, its scatter's part none and its reason the first member's. The lines the stage says name the reader's
    numbers read and left out, each parameter's information beside its standard error, that it is the mean's alone and
    why, its noise taken off, the weakest direction beside its noise angle, and the stride."""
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
    assert len(point["mean"]["noise_angles"]) == 3
    members = np.stack([np.array(entry["fisher_mean"]) for entry in point["members"]])
    assert np.array_equal(np.array(point["mean"]["fisher_mean"]), members.mean(axis=0))
    assert point["mean"]["fisher_scatter"] is None and point["mean"]["information_scatter"] is None
    first = point["members"][0]["scatter_unread"]
    assert point["mean"]["scatter_unread"] == f"for the member {tiny.posterior.id}, {first}" and "shrunk" in first
    assert whole.results["angles"] == {tiny.posterior.id: {}, averaged.second.id: {}, "mean": {}}
    assert whole.results["limits"] == [local_map.MAP_LIMIT, local_map.NO_HALVES_LIMIT]
    for words in ("information k ", " +/- ", "noise taken off k ", "the two halves' apart by", "stride",
                  " of the reader's 32 numbers read; ", " for repeating others.",
                  "from the mean alone, as the record's limits say; the scatter is not read: the "
                  "whitening's covariance was shrunk, its 8 replicates too few for its "):
        assert words in said, (words, said)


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


def test_the_rough_report_by_a_cloud_records_its_calls_its_noise_and_no_error(cfg, tiny, bench, monkeypatch, caplog):
    """The rough report of the cut bench experiment at its cell read by a cloud of one call more than the parameters,
    on the processor's stand-in: its route and its cloud's calls and spread recorded, no step; its point's stride the
    stand-in's first and the calls that ran at another stride counted, no parameter's step named; its reading's
    information the Fisher matrix's diagonal, all of it the mean's and none the scatter's, no standard error for any
    parameter, the noise taken off and the residuals' variance finite and not below 0, its noise angles three; its
    limits the rough report's and the cloud's own line, that a cloud reads the mean's information alone, and its
    reading saying so, no halves' freedoms recorded; and the lines it says count the calls and say the information is
    the mean's alone and why."""
    made = []
    _on_the_processor(monkeypatch, cfg, made)
    caplog.set_level(logging.INFO, logger="core")
    names = _names(cfg)
    calls = len(names) + 1
    rough = local_map.rough_sets(cfg, bench, prior_draws=0, route="cloud", cloud_calls=calls, seed=_SEED,
                                 replicates=_REPLICATES, store=tiny.store, name="rough-cloud")
    results = rough.results
    assert results["route"] == "cloud" and "step" not in results
    assert results["cloud"] == {"calls": calls, "spread": local_map.CLOUD_SPREAD}
    (point,) = results["points"]
    strides = made[0].strides
    assert len(strides) == 1 + calls and point["stride"] == strides[0] and "stride_changed" not in point
    assert point["calls_at_another_stride"] == sum(1 for one in strides[1:] if one != strides[0])
    fisher = np.array(point["fisher"])
    assert point["information"] == dict(zip(names, np.diag(fisher).tolist()))
    assert point["error"] == dict.fromkeys(names)
    assert point["information_mean"] == point["information"] and point["fisher_mean"] == point["fisher"]
    assert point["information_scatter"] is None and point["fisher_scatter"] is None
    assert point["scatter_unread"] == local_map.CLOUD_UNREAD and point["halves_freedom"] is None
    assert all(math.isfinite(value) and value >= 0.0 for value in point["noise_taken_off"].values())
    assert math.isfinite(point["residual"]) and point["residual"] >= 0.0
    assert len(point["noise_angles"]) == 3
    assert results["limits"] == [local_map.ROUGH_LIMIT, local_map.CLOUD_LIMIT]
    assert local_map.CLOUD_LIMIT == (
        "Read by a cloud, each parameter's information is what moves the reader's mean alone, a lower bound on what "
        "the reader carries: a cloud reads no information from the reader's scatter, so that a parameter that moves "
        "only the spread of its numbers reads 0.")
    said = "\n".join(record.getMessage() for record in caplog.records if record.name == local_map.__name__)
    assert "of the cloud's calls ran at another" in said, said
    assert ("from the mean alone, as the record's limits say; the scatter is not read: a cloud reads "
            "the information in the reader's mean alone." in said), said
    (information,) = [line for line in said.splitlines() if "  information k " in line]
    assert "+/-" not in information and "unbounded" not in information, information


class _Unsimulated:
    """A set simulation call that simulates nothing: each call's batch is its count of rows alone, which the suite's
    readers read as they are told."""

    def __init__(self, *_given, **_named):
        self.statistics = SimpleNamespace(drop=lambda: None)

    def simulate(self, nd, rescale, designs, *, key, noise_key, rng):
        return SimpleNamespace(rows=int(nd.shape[0]))


class _Told:
    """A reader whose numbers and usable rows at each call are ``tell(point, call, rows)``'s: ``point`` the place of
    the point the call is of, ``call`` its place among the point's ``calls`` calls; ``made`` counts its calls."""

    def __init__(self, tell, calls: int):
        self.tell, self.calls, self.made = tell, calls, 0

    def __call__(self, batch):
        point, call = divmod(self.made, self.calls)
        self.made += 1
        return self.tell(point, call, batch.rows)


def test_points_whose_numbers_keep_none_or_whose_replicates_are_unusable_are_recorded_unread(
        cfg, tiny, bench, monkeypatch, caplog):
    """The rough report at the cell and two draws of the box, its simulation standing in and its reader told: the cell
    read, its fourth number repeating its first and so left out, the record counting it and the line it says naming
    it; at the first draw no number varying, so that none is kept; at the second every replicate unusable. Each of the
    two is recorded not read, saying why, with its replicates left out and its stride and no reading, warned of; the
    run goes on to the end and writes its record, every point in it, no angle between points with one point read."""
    names = _names(cfg)
    calls = 1 + 2 * len(names)

    def tell(point, call, rows):
        values = np.random.default_rng(1000 * point + call).normal(size=(rows, 4))
        if point == 0:
            values[:, 3] = values[:, 0]
        if point == 1:
            values[:] = 2.5
        return values, np.full(rows, point != 2)

    reader = _Told(tell, calls)
    monkeypatch.setattr(local_map, "SetSimulator", _Unsimulated)
    monkeypatch.setattr(local_map, "StatisticsReader", lambda: reader)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    caplog.set_level(logging.INFO, logger="core")
    rough = local_map.rough_sets(cfg, bench, prior_draws=2, seed=_SEED, replicates=_REPLICATES, store=tiny.store,
                                 name="rough-unread")
    read, still, unusable = rough.results["points"]
    assert reader.made == 3 * calls
    assert "unread" not in read and read["replicates_left_out"] == 0 and len(read["fisher"]) == len(names)
    assert (read["width"], read["columns_dropped"], read["columns_repeated"]) == (4, 0, 1), read
    assert "nothing is read" in still["unread"] and still["replicates_left_out"] == 0, still
    assert "replicates" in unusable["unread"] and unusable["replicates_left_out"] == _REPLICATES, unusable
    for point in (still, unusable):
        assert not {"fisher", "information", "whitening_call", "stride_changed"} & set(point), point
        assert point["stride"] >= 1
    assert rough.results["angles"] == {}
    said = [record.getMessage() for record in caplog.records if record.name == local_map.__name__]
    assert any("3 of the reader's 4 numbers read; 0 left out for varying by at most 1e-12 over the replicates, 1 "
               "for repeating others." in one for one in said), said
    warned = [record.getMessage() for record in caplog.records
              if record.levelno == logging.WARNING and record.name == local_map.__name__]
    assert any("draw 1: not read" in one and "nothing is read" in one for one in warned), warned
    assert any("draw 2: not read" in one for one in warned), warned


def test_a_reading_whose_whitening_has_halves_records_its_scatter_and_one_without_records_why(
        cfg, tiny, bench, monkeypatch, caplog):
    """The rough report at the cell and one draw of the box over 32 replicates, its simulation standing in and its
    reader told: at the cell four numbers, each half of the point's replicates, sixteen, whitening them at a freedom of
    11, and the reading records its scatter: the halves' freedoms, no reason, its two parts and their sum, and the line
    it says names both parts; at the draw twelve numbers, a freedom of 3 in each half, and the reading records the
    mean's part alone, the scatter's none and no halves' freedoms, its errors finite, and says why, in the record and
    in its line. Each point's record is the reading taken here from the same numbers under the whitening of the
    point's own call, and the record's limits carry the line for a reading with no halves."""
    names = _names(cfg)
    calls = 1 + 2 * len(names)
    widths = (4, 12)

    def told(point, call, rows):
        return np.random.default_rng(100 * point + call).normal(size=(rows, widths[point]))

    reader = _Told(lambda point, call, rows: (told(point, call, rows), np.ones(rows, dtype=bool)), calls)
    monkeypatch.setattr(local_map, "SetSimulator", _Unsimulated)
    monkeypatch.setattr(local_map, "StatisticsReader", lambda: reader)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    caplog.set_level(logging.INFO, logger="core")
    rough = local_map.rough_sets(cfg, bench, prior_draws=1, seed=_SEED, replicates=32, store=tiny.store,
                                 name="rough-halves")
    halved, unhalved = rough.results["points"]
    assert reader.made == 2 * calls and (halved["source"], unhalved["draw"]) == ("cell", 1)
    for place, point in enumerate((halved, unhalved)):
        white = identifiability.whitening(told(place, 0, 32))
        want = identifiability.difference_reading(np.stack([told(place, call, 32) for call in range(1, calls, 2)]),
                                                  np.stack([told(place, call, 32) for call in range(2, calls, 2)]),
                                                  local_map.STEP, white)
        assert np.array_equal(np.array(point["fisher"]), want.fisher), place
        assert np.array_equal(np.array(point["fisher_mean"]), want.fisher_mean), place
        assert point["error"] == {name: float(value) for name, value in zip(names, want.error)}, place
        assert all(math.isfinite(value) for value in point["error"].values()), place
    assert halved["halves_freedom"] == [11, 11] and halved["scatter_unread"] is None
    scatter = np.array(halved["fisher_scatter"])
    assert np.array_equal(np.array(halved["fisher_mean"]) + scatter, np.array(halved["fisher"]))
    assert halved["information_scatter"] == dict(zip(names, np.diag(scatter).tolist()))
    assert unhalved["halves_freedom"] is None and unhalved["fisher_scatter"] is None
    assert unhalved["information_scatter"] is None and unhalved["fisher_mean"] == unhalved["fisher"]
    reason = ("the halves of the whitening's 32 replicates leave freedoms of 3 and 3 over the 12 numbers kept, and "
              "the scatter's whitening takes 4 at least in each")
    assert unhalved["scatter_unread"] == reason
    assert rough.results["limits"] == [local_map.ROUGH_LIMIT, local_map.NO_HALVES_LIMIT]
    said = "\n".join(record.getMessage() for record in caplog.records if record.name == local_map.__name__)
    assert "from the mean + from the scatter: " in said, said
    assert ("from the mean alone, as the record's limits say; the scatter is not read: " + reason
            + ".") in said, said


def test_an_unbounded_error_prints_unbounded(cfg, tiny, bench, monkeypatch, caplog):
    """The rough report at the cell over eight replicates, its simulation standing in, its reader told and the engine's
    own reading handed on with no bound for the first parameter's error: the record holds none for it, and the line
    says its information "+/- unbounded" beside the others' errors as numbers. The eight replicates are too few for the
    twelve numbers, so the covariance is shrunk, and the lines say the reading is the mean's alone and why."""
    names = _names(cfg)
    calls = 1 + 2 * len(names)
    reader = _Told(lambda point, call, rows: (np.random.default_rng(call).normal(size=(rows, 12)),
                                              np.ones(rows, dtype=bool)), calls)
    read = identifiability.difference_reading

    def unbounded(*given, **named):
        reading = read(*given, **named)
        error = np.array(reading.error, dtype=np.float64)
        error[0] = np.inf
        return replace(reading, error=error)

    monkeypatch.setattr(local_map, "SetSimulator", _Unsimulated)
    monkeypatch.setattr(local_map, "StatisticsReader", lambda: reader)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(identifiability, "difference_reading", unbounded)
    caplog.set_level(logging.INFO, logger="core")
    rough = local_map.rough_sets(cfg, bench, prior_draws=0, seed=_SEED, replicates=_REPLICATES, store=tiny.store,
                                 name="rough-unbounded")
    (point,) = rough.results["points"]
    assert point["error"][names[0]] is None and point["error"][names[1]] is not None
    said = [record.getMessage() for record in caplog.records if record.name == local_map.__name__]
    (line,) = [one for one in said if f"  information {names[0]} " in one]
    first, second = line.partition("  information ")[2].split(", ")[:2]
    assert first == f"{names[0]} {point['information'][names[0]]:.3g} +/- unbounded", line
    assert second == (f"{names[1]} {point['information'][names[1]]:.3g} "
                      f"+/- {point['error'][names[1]]:.2g}"), line
    assert line.count("unbounded") == 1, line
    assert any("from the mean alone, as the record's limits say; the scatter is not read: the whitening's covariance "
               "was shrunk, its 8 replicates too few for its " in one for one in said), said


def test_the_map_of_an_average_names_the_member_whose_numbers_keep_none(cfg, tiny, averaged, monkeypatch):
    """The map of the average at the cell, its simulation standing in and each member's reader told, none of the
    second member's numbers varying over the replicates: the point is not read, its reason naming that member."""
    names = _names(cfg)

    def reader(member, *, batch_frames):
        def tell(point, call, rows):
            values = np.random.default_rng(call).normal(size=(rows, 4))
            if member.id == averaged.second.id:
                values[:] = 2.5
            return values, np.ones(rows, dtype=bool)
        return _Told(tell, 1 + 2 * len(names))

    monkeypatch.setattr(local_map, "SetSimulator", _Unsimulated)
    monkeypatch.setattr(local_map, "RepresentationReader", reader)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    mapped = local_map.map_sets(cfg, averaged.average, _spontaneous(tiny), prior_draws=0, seed=_SEED,
                                replicates=_REPLICATES, store=tiny.store)
    (point,) = mapped.results["points"]
    assert point["unread"].startswith(f"the member {averaged.second.id}'s numbers: "), point["unread"]
    assert "nothing is read" in point["unread"] and "members" not in point


def test_a_step_that_changes_the_stride_is_named_in_the_record(cfg, tiny, bench, monkeypatch, tmp_path):
    """A cell, in a copy of the model's folder, whose time scale puts a frame's fine steps just past a whole number, so
    that its step up takes them under it: the rough report there, its simulation standing in, records the stride its
    call ran at, the whole number above, and names the time scale alone as the parameter whose step changed it."""
    inputs_of_your_own(monkeypatch, tmp_path)
    guard = set_calibration.GuardAtTheClock.for_experiment(cfg, None, bench, (), log_params=(), model_names=())
    ratio = float(guard.dt_exp / guard.dt_nd_min)
    whole = math.floor(ratio / 3.73)
    t_scale = ratio / (whole + 1e-3)
    assert whole >= 1 and 2.0 < t_scale < 20.0, (ratio, whole, t_scale)
    folder = config.cells_folder(_NAME)
    text = (folder / "master_spont_tier1.txt").read_text(encoding="utf-8")
    assert "\nt_scale = 3.73\n" in text
    (folder / "boundary.txt").write_text(text.replace("\nt_scale = 3.73\n", f"\nt_scale = {t_scale!r}\n"),
                                         encoding="utf-8")
    reader = _Told(lambda point, call, rows: (np.random.default_rng(call).normal(size=(rows, 4)), np.ones(rows, bool)),
                   1 + 2 * len(_names(cfg)))
    monkeypatch.setattr(local_map, "SetSimulator", _Unsimulated)
    monkeypatch.setattr(local_map, "StatisticsReader", lambda: reader)
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    rough = local_map.rough_sets(cfg, bench, cells=("boundary",), prior_draws=0, seed=_SEED, replicates=_REPLICATES,
                                 store=tiny.store, name="rough-boundary")
    (point,) = rough.results["points"]
    assert (point["stride"], point["stride_changed"]) == (whole + 1, ["t_scale"]), point


def test_the_margin_from_the_boxs_edge_is_the_farthest_step_of_the_route_read(cfg, tiny, bench, monkeypatch):
    """The margin the points are kept inside the box by, for the map and the rough report alike, each coordinate's
    spread standing in at 2: by differences a step, 0.03 of a spread; by a cloud its offsets' three spreads of 0.05;
    whatever the other route's setting."""
    class _Stop(Exception):
        pass

    margins = []

    def points_of(*_given, margin, **_named):
        margins.append(np.asarray(margin, dtype=np.float64))
        raise _Stop

    monkeypatch.setattr(local_map, "points_of", points_of)
    monkeypatch.setattr(local_map, "coordinate_spread", lambda *_given, **_named: np.full(len(_names(cfg)), 2.0))
    monkeypatch.setattr(local_map.torch.cuda, "is_available", lambda: True)
    design = _spontaneous(tiny)
    farthest = {"differences": local_map.STEP, "cloud": local_map.CLOUD_TRUNCATION * local_map.CLOUD_SPREAD}
    for route, want in farthest.items():
        for stage in ("map", "rough"):
            margins.clear()
            with pytest.raises(_Stop):
                if stage == "map":
                    local_map.map_sets(cfg, tiny.posterior, design, route=route, seed=_SEED, store=tiny.store)
                else:
                    local_map.rough_sets(cfg, bench, route=route, seed=_SEED, store=tiny.store)
            assert np.allclose(margins[0], 2.0 * want, rtol=1e-12, atol=0), (route, stage, margins[0])


def test_a_cell_file_that_does_not_parse_is_left_out_and_warned_of(models, experiment, designs, monkeypatch,
                                                                    tmp_path, caplog):
    """A file of the model's folder of cells, in a copy of it, that is not text: left out of the points, warned of,
    naming the file; the cell the box reads still read."""
    inputs_of_your_own(monkeypatch, tmp_path)
    box = _box("master_tier1.txt")
    (config.cells_folder(_NAME) / "broken.txt").write_bytes(b"# Non-dimensional Parameters\nk = \xff\n")
    caplog.set_level(logging.WARNING, logger="core")
    points = local_map.points_of(box, local_map.BoxDraws(box, experiment), experiment, designs, cells=None,
                                 prior_draws=0, seed=_SEED, margin=0.01)
    assert [point.cells for point in points] == [("master_spont_tier1",)]
    warned = [record.getMessage() for record in caplog.records if record.name == local_map.__name__]
    assert any("'broken.txt'" in one and "does not parse" in one for one in warned), warned


def test_the_box_is_drawn_log_uniform_in_its_log_box_and_uniform_elsewhere(cfg, experiment, designs, monkeypatch):
    """Twenty thousand draws of the tier-1 box at the suite's design, none drawn again, as the set trainer's bijection
    places them: with the typed 3D model's own boxes (none of them a log box) and with k, tau and the time scale put in
    log boxes. Every parameter inside its box; each in a log box log-uniform, its log's mean within 1 % of the box's log
    width of the box's log midpoint and its variance within 5 % of the width squared over 12; every other uniform,
    alike in its own values."""
    assert set_training.log_params_of(cfg) == []
    boxes = [limits for _value, limits in list(cfg.params_dict.values()) + list(cfg.rescale_params.values())]
    for logs in (set(), {"k", "tau", "t_scale"}):
        monkeypatch.setattr(local_map.set_training, "log_params_of", lambda _cfg, logs=logs: sorted(logs))
        sampler = local_map.BoxDraws(cfg, experiment)
        with rng.seeded(7, torch.device("cpu")):
            rows = sampler.chunk(None, rows=20_000, designs=designs)
        assert sampler.redrawn == 0, logs
        drawn = rows.theta.to(torch.float64).numpy()
        for j, (name, (lo, hi)) in enumerate(zip(_names(cfg), boxes)):
            lo, hi = float(lo), float(hi)
            assert (drawn[:, j] >= lo * (1 - 1e-6)).all() and (drawn[:, j] <= hi * (1 + 1e-6)).all(), name
            values, ends = ((np.log(drawn[:, j]), (math.log(lo), math.log(hi))) if name in logs
                            else (drawn[:, j], (lo, hi)))
            width = ends[1] - ends[0]
            assert abs(values.mean() - (ends[0] + ends[1]) / 2) < 0.01 * width, (logs, name, values.mean(), ends)
            assert abs(values.var() / (width ** 2 / 12) - 1) < 0.05, (logs, name, values.var(), width)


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
    through the set simulation call itself on the card: the draw not read, the tiny posterior's fresh encoder giving
    every replicate there one representation, so that no number is kept, and no pair of points read; each record
    written, each reading's Fisher matrix finite and of the box's parameters, its parts from the mean and from the
    scatter summing to it, or the mean's part alone and why, each parameter's information, standard error and noise
    taken off beside it, the stride its
    point ran at recorded."""
    names = _names(cfg)
    mapped = local_map.map_sets(cfg, tiny.posterior, tiny.experiment, prior_draws=1, seed=_SEED,
                                replicates=_REPLICATES, store=tiny.store, name="card-map")
    rough = local_map.rough_sets(cfg, bench, prior_draws=0, seed=_SEED, replicates=_REPLICATES, store=tiny.store,
                                 name="card-rough")
    mapped_point, drawn = mapped.results["points"]
    (rough_point,) = rough.results["points"]
    assert "nothing is read" in drawn.get("unread", ""), drawn.get("unread")
    assert mapped.results["angles"] == {}, "a point not read makes no pair"
    for point, reading in ((mapped_point, mapped_point["members"][0]), (rough_point, rough_point)):
        fisher = np.array(reading["fisher"])
        assert fisher.shape == (len(names), len(names)) and np.isfinite(fisher).all()
        if reading["fisher_scatter"] is None:
            assert reading["fisher_mean"] == reading["fisher"] and reading["scatter_unread"], reading
        else:
            parts = np.array(reading["fisher_mean"]) + np.array(reading["fisher_scatter"])
            assert np.allclose(parts, fisher, rtol=0, atol=1e-9 * max(1.0, float(np.abs(fisher).max())))
        assert set(reading["information"]) == set(reading["error"]) == set(reading["noise_taken_off"]) == set(names)
        assert point["stride"] >= 1
        assert point["replicates_left_out"] < _REPLICATES
