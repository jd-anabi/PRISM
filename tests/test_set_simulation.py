"""The set simulation call (core/SBI/set_simulation.py): a batch of designs, each row's recordings at their own lengths,
on the record clock of the row's own time scale and under their own drives, simulated on the card in one launch of the
fused simulator's mixed-clock entry, and each recording reduced on the card, a length at a time.

WHAT THESE LOCK DOWN, on the card, for the typed 3D model at its entrained cell's values on its master box (time scales
from 1 to 40 ms, frames of 1 ms), recording x at x_scale with a measurement noise of 0.5 nm, its development family's
designs drawn at lengths of 240 and 480 frames:
    * A batch is the same, bit for bit, however memory cuts it: whole, and in parts of 7 recordings and of 1, reading
      the generic set and reading today's features, whose numbers depend on the recordings beside them. A part holds as
      many recordings as the memory budget holds at its first, and no more, and under the memory limit as many as the
      limit holds beside the batch's results; a part whose launch runs out of memory is
      halved, with a warning and the learned cap told, and a reduction that runs out of memory halves its sub-batch,
      with a warning, launching nothing again and leaving the cap as it was, and neither changes a number; one
      recording that does not fit, in its part or in its reduction, raises torch's out-of-memory error; and a length
      reduced in several sub-batches of the statistics is the same, bit for bit, whole and cut into parts whose ends
      fall inside its sub-batches.
    * Each recording has its own length and its row's parameters: the groups hold every recording of the designs, a
      group a length, the longest first, in the order of the recordings' global places (longest stride first, then
      row, then slot); and one row's parameters changed change that row's recordings alone.
    * An experiment of one channel lays each recording's trace, offset and log scale on a variables axis of one, its
      one variable kept, and every field holds the bytes the call gave before the axis was there (the bench design's
      digests, frozen here); designs that keep other variables than the experiment's are refused.
    * An experiment of two variables (x, then the open probability p) records each at its own scale and offset with
      its own measurement noise: x is the call of x alone, bit for bit, and the bytes that call gave before several
      variables were simulated (frozen here), and p without noise the call of p alone; a variable a design hides is
      simulated, then its trace, offset, log scale, numbers and presence flag put to 0, the recording otherwise as it
      is with the variable kept; such a call is the same, bit for bit, however memory cuts it; the memory counted for
      one variable is the integers it was (frozen here), and grows by a second variable's frames and its share of the
      reduction; and a batch of some of the variables widened into more (``widened``) holds its own at their places and
      zeros, hidden, for the variables it lacks.
    * The drive returned is the recording's condition's carriers at its frames, over the family's largest amplitude,
      every kind of component among them, an exponential at its own sign whatever its value; a spontaneous recording's
      is zero, and so are its driven numbers; a tone given in hertz is read at its frequency in the cell's time unit.
      The reference amplitude is 1 where the family draws none.
    * The same keys give the same batch, other keys another, and torch's own generator is left as it was.
    * A recording that blows up is marked not finite, and its neighbours are as they would be.
    * A batch is one launch when it fits.
    * At a step divisor of 1 a batch is the one the call gives when given none, bit for bit, its clock the same, and
      that clock is the one computed apart from the call, from the configuration's frame interval, fine step and
      settling; at 2 each recording's stride is twice its own and its step half, the settling's steps twice as many and
      its step half, and the kernel launched is the same, its printed source unchanged; a divisor that is not a whole
      number from 1 is refused before anything of the call is read.
    * An observed recording reduced alone is reduced as a simulated one, bit for bit; ``reduce_group`` refuses
      recordings, a drive, tones and kept variables that are not its inputs, and ``normalised`` writes nothing it is
      handed; a recording is finite when every variable it keeps is, a variable it hides marking nothing.
    * Every drive layout the experiment's own designs take is test-launched when the call is prepared.
    * A time scale so short that a frame's stride is past what 64-bit whole numbers hold is refused under the
      experiment as the fine-step guard refuses a recording, and a batch whose results the card cannot hold raises its
      out-of-memory error, each before anything is drawn or launched.
    * A device that is not a card is refused before the card is touched, and so is an entry point of the family's that
      the model does not declare.
    * What the model, the box or the units cannot take is refused before the card is touched: a condition on an entry
      point the model does not declare, or any condition for a model that declares none, under the experiment, naming
      the condition, the entry point and the model; a channel scaled or offset by a parameter the box does not declare,
      under the bounds, naming the channel and the parameter; a channel's expression naming an entry point; units that
      cannot express a setting; a drive whose scale the box gives neither way; and a settling too long to simulate. A
      constant the printer refuses in the channel is refused under the experiment, as the printer refuses it.
    * A card that cannot run its kernel (no card, a free memory that cannot be read, NVRTC refusing the source, the
      scan of its PTX finding double precision, a test launch that fails) refuses the call under the model, saying why,
      the processor's copy never built; an out-of-memory error in reading the card's free memory or in the test launch
      is raised as it is.
    * A box that declares t_offset or f_offset, which an experiment's drive never reads, is refused under the bounds
      for a batch that drives a recording, naming the column, before anything is drawn or launched, though a
      spontaneous recording comes first; a batch of spontaneous recordings alone simulates on that box. A recording past
      the fine-step guard is refused under the experiment before anything is drawn or launched.
    * Each recording starts at its own start, drawn one a recording in the order of the recordings' places; and a
      constant recording is marked not finite, its log scale minus infinity, its neighbours as they would be.
    * A batch, however many its parts, is one unit of work for the learned cap.

Nothing here writes a file: the models are registered from their files and taken out again.
"""
import functools
import hashlib
import logging
import math
import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, drives, registry
from core.experiments import Box, Channel, Choice, ComponentSpec, Condition, Fixed, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import clock, generic_set, memory, recordings, set_simulation, statistic_sets, statistics_graphs
from core.SBI.design_draws import DESIGN_FIELDS, designs_of, draw_designs
from core.SBI.Priors.user_prior import drawn_inits
from core.SBI.statistics_graphs import GraphedStatistics
from core.Solvers import cpu_kernel, fused, nvrtc

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_GENERIC = (statistic_sets.choose("generic"),)
# The lengths a test's designs are drawn at, in frames of 1 ms.
_GRID = (240, 480)
# A row for each time scale, in ms: on the master box a frame of 1 ms then takes 11, 4, 1, 8, 2 and 11 fine steps.
_T_SCALES = (3.73, 12.0, 40.0, 5.0, 25.0, 3.73)
_FIELDS = ("traces", "drive", "statistics", "offset", "log_scale", "kept", "finite")
_DRIVEN = slice(len(generic_set.GENERIC_NAMES), len(generic_set.GENERIC_V3_NAMES))
_PRESENT = generic_set.GENERIC_V3_NAMES.index("tone1_present_1f")


@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model among them, as the window and the command
    line register them; the models this registered are taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert _NAME in set(registry.user_model_names()), registry.load_errors
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


@pytest.fixture(scope="module")
def typed(models):
    """The typed 3D model's registry entry."""
    return registry.get(_NAME)


@pytest.fixture(scope="module")
def cfg(models):
    """The typed 3D model's master box, with its entrained cell put in, as the inference steps make one: its frame
    interval of 1 ms is 1.0 in the cell's milliseconds, its longest time scale 40 ms and its fine step 1/40."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=8)
    made = cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master.txt"), hw=hw)
    cli.load_and_validate_gt(made, str(config.cells_folder(_NAME) / "master_entrained.txt"))
    assert (made.dt_exp, made.dt_nd_min, made.t_scale_bounds[1]) == (1.0, 0.025, 40.0)
    return made


def _development(noise: float = 0.5):
    """The typed 3D model's development experiment, x recorded at x_scale with a measurement noise of ``noise`` nm."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    (channel,) = experiment.channels
    return replace(experiment, channels=(replace(channel, noise=noise),))


def _simulator(typed, cfg, experiment=None, *, chosen=_GENERIC, **given) -> set_simulation.SetSimulator:
    """The set simulation call for the typed 3D model on the box of ``cfg``, in its units and at its longest time
    scale, reading the generic set unless ``chosen`` names other sets; ``given`` handed on, over those."""
    kwargs = dict(rescale_idx=cfg.rescale_idx, tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], chosen=chosen)
    kwargs.update(given)
    return set_simulation.SetSimulator(typed, _development() if experiment is None else experiment, **kwargs)


@pytest.fixture(scope="module")
def simulator(typed, cfg):
    """The call, whole parts; its statistics' graphs let go when the module ends."""
    made = _simulator(typed, cfg)
    yield made
    made.statistics.drop()


def _rows(cfg, t_scales=_T_SCALES) -> tuple[torch.Tensor, torch.Tensor]:
    """A row for each time scale: the cell's non-dimensional parameters, and its dimensional ones with the time scale
    given."""
    n = len(t_scales)
    nd = cfg.params_tensor.to(torch.float32).expand(n, -1).clone()
    rescale = torch.tensor([[value for value, _limits in cfg.rescale_params.values()]],
                           dtype=torch.float32).expand(n, -1).clone()
    rescale[:, cfg.rescale_idx["t_scale"]] = torch.tensor(t_scales, dtype=torch.float32)
    return nd, rescale


def _designs(rows: int = len(_T_SCALES), seed: int = 7):
    """``rows`` designs drawn from the development family at the test's lengths, by a generator seeded at ``seed``."""
    return draw_designs(_development().family, rows, torch.Generator().manual_seed(seed), _GRID)


def _batch(sim, designs, nd, rescale, *, seed: int = 3, key: int = 11, noise_key: int = 12, **given):
    """A batch of ``designs`` at the rows, its starts drawn from a numpy generator seeded at ``seed``, its keys made
    from the seeds ``key`` and ``noise_key``; ``given`` handed on to the call."""
    return sim.simulate(nd, rescale, designs, key=fused.key_from_seed(key),
                        noise_key=fused.key_from_seed(noise_key), rng=np.random.RandomState(seed), **given)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """A float tensor's bits, so that equal means bit for bit, a NaN equal to the same NaN; any other as it is."""
    if tensor.dtype == torch.float32:
        return tensor.contiguous().view(torch.int32)
    if tensor.dtype == torch.float64:
        return tensor.contiguous().view(torch.int64)
    return tensor


def _same(got, want) -> None:
    """Two batches the same, bit for bit: their groups' lengths, recordings and every field."""
    assert [group.frames for group in got.groups] == [group.frames for group in want.groups]
    for mine, theirs in zip(got.groups, want.groups):
        assert torch.equal(mine.row, theirs.row) and torch.equal(mine.slot, theirs.slot), mine.frames
        for name in _FIELDS:
            a, b = getattr(mine, name), getattr(theirs, name)
            assert a.shape == b.shape and torch.equal(_bits(a), _bits(b)), (mine.frames, name)


def _strides(cfg, rescale) -> torch.Tensor:
    """Each row's stride: the fine steps a frame of its own time scale takes."""
    return clock.strides_for((cfg.dt_exp / rescale[:, cfg.rescale_idx["t_scale"]].double()) / cfg.dt_nd_min)


def _launches(monkeypatch) -> list:
    """A spy on the mixed-clock entry's calls: each call's first global place, its recordings and its clock's frames,
    kept in order, the call running as it would."""
    real, kept = fused.simulate_mixed, []

    def simulate_mixed(kernel, **kwargs):
        kept.append(SimpleNamespace(row0=kwargs["row0"], count=kwargs["params"].shape[0],
                                    frames=kwargs["clk"].frames.tolist()))
        return real(kernel, **kwargs)

    monkeypatch.setattr(fused, "simulate_mixed", simulate_mixed)
    return kept


def _never(*args, **kwargs):
    """A stand-in that fails the test: nothing may be built on the card before the refusal."""
    pytest.fail("the card was touched before the refusal")


def _held(generator: np.random.RandomState, held) -> bool:
    """Whether a numpy generator is in the state ``held``: nothing drawn from it since."""
    now = generator.get_state()
    return bool(np.array_equal(now[1], held[1])) and now[2:] == held[2:]


def _short(monkeypatch, over: int) -> list:
    """A spy on the mixed-clock entry that runs out of memory, as an allocation on the card would, in a call of more
    than ``over`` recordings, and runs every other as it would: each call's first place, its recordings and whether it
    ran, kept in order."""
    real, kept = fused.simulate_mixed, []

    def simulate_mixed(kernel, **kwargs):
        count = kwargs["params"].shape[0]
        kept.append(SimpleNamespace(row0=kwargs["row0"], count=count, ran=count <= over))
        if count > over:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB, for the test")
        return real(kernel, **kwargs)

    monkeypatch.setattr(fused, "simulate_mixed", simulate_mixed)
    return kept


def _widest(designs) -> int:
    """The most components a recording of ``designs`` has, all of them on the family's one entry point."""
    return int((designs.kind >= 0).sum(dim=2).max())


# ── the batch ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", ["generic", "features"])
@pytest.mark.gpu
def test_a_batch_is_the_same_bit_for_bit_however_memory_cuts_it(typed, cfg, simulator, monkeypatch, name):
    """A batch is simulated in parts of consecutive global places, as many as the memory holds, each at its first
    place: whole, in parts of 7 recordings and in parts of 1, it is the same, bit for bit, with measurement noise, the
    recordings of a length cut across parts joined again in their group; reading the generic set, and reading today's
    features, whose numbers depend on the recordings computed beside them: a length is reduced in the same sub-batches
    however the batch is cut."""
    chosen = (statistic_sets.choose(name),)
    designs = _designs()
    nd, rescale = _rows(cfg)
    alone = simulator if name == "generic" else _simulator(typed, cfg, chosen=chosen)
    try:
        whole = _batch(alone, designs, nd, rescale)
    finally:
        if alone is not simulator:
            alone.statistics.drop()
    assert whole.groups[0].statistics.shape[1] == len(chosen[0].columns)
    count = int(designs.present.sum())
    for part_rows in (7, 1):
        cut = _simulator(typed, cfg, chosen=chosen, part_rows=part_rows)
        launches = _launches(monkeypatch)
        try:
            _same(_batch(cut, designs, nd, rescale), whole)
        finally:
            cut.statistics.drop()
        assert [launch.row0 for launch in launches] == list(range(0, count, part_rows))
        assert sum(launch.count for launch in launches) == count
        monkeypatch.undo()


@pytest.mark.gpu
def test_a_part_holds_as_many_recordings_as_the_budget_holds_at_its_first(cfg, simulator, monkeypatch):
    """A part is as long as the memory budget holds, counted at its first, longest, recording's frames, and no longer:
    with a budget that holds exactly 9 recordings of the batch's longest, the first part is 9 recordings, and one
    element less makes it 8; every part holds as many as fit at its first recording's frames, or the batch's rest. The
    batch is the same, bit for bit, as one launch."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    whole = _batch(simulator, designs, nd, rescale)
    count, longest, widest = int(designs.present.sum()), max(_GRID), _widest(designs)
    for first, budget in ((9, simulator._counted(9, longest, widest)), (8, simulator._counted(9, longest, widest) - 1)):
        with monkeypatch.context() as tight:
            tight.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: budget)
            launches = _launches(tight)
            _same(_batch(simulator, designs, nd, rescale), whole)
        assert launches[0].count == first and launches[0].frames[0] == longest, launches[0]
        assert [launch.row0 for launch in launches] == np.cumsum([0] + [one.count for one in launches[:-1]]).tolist()
        assert sum(launch.count for launch in launches) == count
        for launch in launches:
            assert simulator._counted(launch.count, launch.frames[0], widest) <= budget, launch
        for launch in launches[:-1]:
            assert simulator._counted(launch.count + 1, launch.frames[0], widest) > budget, launch


@pytest.mark.gpu
def test_under_the_memory_limit_a_part_leaves_the_batchs_results_their_room(cfg, simulator, monkeypatch):
    """The memory limit is not read against what the card holds, so a part is as long as the limit holds once the
    batch's results, allocated before anything is drawn, are taken off it: with a limit that holds the results and
    exactly 9 recordings of the batch's longest beside them, the first part is 9 recordings, and one element less
    makes it 8, while the free memory read holds every recording. What a part is counted at beside its outputs is
    ``beside_bytes``. The batch is the same, bit for bit, as one launch."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    whole = _batch(simulator, designs, nd, rescale)
    longest, widest = max(_GRID), _widest(designs)
    entries = len(_development().family.entry_points)
    assert simulator._counted(0, longest, widest) == math.ceil(set_simulation.beside_bytes(entries) / 4)
    results = math.ceil(sum(getattr(group, name).numel() * getattr(group, name).element_size()
                            for group in whole.groups for name in ("row", "slot") + _FIELDS) / 4)
    monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: 2 ** 31)
    for first, limit in ((9, results + simulator._counted(9, longest, widest)),
                         (8, results + simulator._counted(9, longest, widest) - 1)):
        with monkeypatch.context() as tight:
            tight.setattr(memory, "vram_ceiling_gib", lambda: limit * 4 / 2 ** 30)
            launches = _launches(tight)
            _same(_batch(simulator, designs, nd, rescale), whole)
        assert launches[0].count == first and launches[0].frames[0] == longest, launches[0]


@pytest.mark.gpu
def test_a_part_whose_launch_runs_out_of_memory_is_halved_and_changes_no_number(cfg, simulator, monkeypatch, caplog):
    """An out-of-memory error in a part's launch, here in any launch of more than 10 recordings, is noted in the learned
    cap and halves the part, with a warning record each time, and the halves run again, each at its first place, the
    first half next: the batch is the same, bit for bit, as the batch made with nothing failing."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: 2 ** 31)
    want = _batch(simulator, designs, nd, rescale)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
    launches = _short(monkeypatch, over=10)
    with caplog.at_level(logging.INFO, logger="core"):
        got = _batch(simulator, designs, nd, rescale)
    _same(got, want)
    said = [record for record in caplog.records if record.name == "core.SBI.set_simulation"]
    assert said and all(record.levelno == logging.WARNING for record in said), [one.getMessage() for one in said]
    assert all("simulating them again in two parts" in record.getMessage() for record in said)
    failed = [launch for launch in launches if not launch.ran]
    assert len(said) == len(failed) >= 2 and max(launch.count for launch in launches if launch.ran) <= 10
    for launch, after in zip(launches, launches[1:]):
        if not launch.ran:
            assert (after.row0, after.count) == (launch.row0, launch.count // 2), (launch, after)
    assert memory._BUDGET_CAP_ELEMENTS is not None


def _failing_reductions(monkeypatch, failures: int) -> list:
    """A spy on ``reduce_group`` whose first ``failures`` calls run out of memory, as an allocation on the card would,
    and whose others run as they would: each call's recordings, kept in order."""
    real, calls = set_simulation.reduce_group, []

    def reduce_group(*args, **kwargs):
        calls.append(args[0].shape[0])
        if len(calls) <= failures:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB, for the test")
        return real(*args, **kwargs)

    monkeypatch.setattr(set_simulation, "reduce_group", reduce_group)
    return calls


@pytest.mark.gpu
def test_a_reduction_that_runs_out_of_memory_is_halved_and_changes_no_number(cfg, simulator, monkeypatch, caplog):
    """An out-of-memory error in a reduction, here the first, halves its sub-batch, with a warning record, and the
    halves are reduced again from the frames the part copied, with no part launched again and the learned cap, which
    sizes parts, left as it was: the batch, reading the generic set, is the same, bit for bit, as the batch made with
    nothing failing."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    want = _batch(simulator, designs, nd, rescale)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
    calls = _failing_reductions(monkeypatch, 1)
    launches = _launches(monkeypatch)
    with caplog.at_level(logging.INFO, logger="core"):
        got = _batch(simulator, designs, nd, rescale)
    _same(got, want)
    said = [record for record in caplog.records if record.name == "core.SBI.set_simulation"]
    assert len(said) == 1 and said[0].levelno == logging.WARNING, [one.getMessage() for one in said]
    assert "reducing them again in two parts" in said[0].getMessage(), said[0].getMessage()
    assert calls[1:3] == [calls[0] // 2, calls[0] - calls[0] // 2], calls
    assert len(launches) == 1 and memory._BUDGET_CAP_ELEMENTS is None


@pytest.mark.gpu
def test_one_recording_that_does_not_fit_raises_out_of_memory(cfg, simulator, monkeypatch):
    """A budget that does not hold one recording of the batch's longest raises torch's out-of-memory error, naming
    that recording's frames, before anything is launched; a part whose launch runs out of memory at every size is
    halved down to one recording, whose error is raised, saying its count was within the budget; and a reduction that
    runs out of memory at every size is halved down to one recording, whose error is raised, naming its frames."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    longest = max(_GRID)
    one = simulator._counted(1, longest, _widest(designs))
    with monkeypatch.context() as tight:
        tight.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: one - 1)
        launches = _launches(tight)
        with pytest.raises(torch.OutOfMemoryError) as caught:
            _batch(simulator, designs, nd, rescale)
    assert f"one recording of {longest:,} frames would hold {one:,} elements" in str(caught.value), str(caught.value)
    assert launches == []
    monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: 2 ** 31)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
    with monkeypatch.context() as short:
        launches = _short(short, over=0)
        with pytest.raises(torch.OutOfMemoryError) as caught:
            _batch(simulator, designs, nd, rescale)
    assert f"one recording of {longest:,} frames could not be simulated" in str(caught.value), str(caught.value)
    assert launches[-1].count == 1 and launches[-1].row0 == 0 and not any(launch.ran for launch in launches)
    calls = _failing_reductions(monkeypatch, 10 ** 6)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        _batch(simulator, designs, nd, rescale)
    assert f"one recording of {longest:,} frames could not be reduced" in str(caught.value), str(caught.value)
    assert calls[-1] == 1 and calls == sorted(calls, reverse=True), calls


@pytest.mark.gpu
def test_a_length_reduced_in_several_sub_batches_is_the_same_bit_for_bit(typed, cfg, simulator, monkeypatch):
    """Each length is copied out of a part and reduced a sub-batch of the statistics' at a time, counted from its first
    place: with sub-batches of 3 recordings, every length of a batch reduced in several, the batch is the same, bit for
    bit, as with each length in one, reading the generic set, each sub-batch reading its own recordings' frames, drive,
    factors and tones; and reading today's features, cut into parts of 7, whose ends fall inside sub-batches, it is the
    same, bit for bit, as whole, a sub-batch reduced once its last recording is simulated."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    whole = _batch(simulator, designs, nd, rescale)
    assert all(group.row.shape[0] > 6 for group in whole.groups)
    asked = []

    def three(frames, budget=statistics_graphs.FRAMES_PER_SUB_BATCH):
        asked.append(frames)
        return 3

    monkeypatch.setattr(statistics_graphs, "sub_batch_rows", three)
    _same(_batch(simulator, designs, nd, rescale), whole)
    assert set(asked) == set(_GRID)
    features = (statistic_sets.choose("features"),)
    made = [_simulator(typed, cfg, chosen=features, part_rows=part_rows) for part_rows in (None, 7)]
    try:
        _same(*(_batch(one, designs, nd, rescale) for one in made))
    finally:
        for one in made:
            one.statistics.drop()


@pytest.mark.gpu
def test_each_recording_has_its_own_length_and_its_rows_parameters(cfg, simulator):
    """The groups hold every recording of the designs, a group a length of the grid, the longest first; each its own
    length; and within a group the recordings in the order of their global places: by the stride of their row's time
    scale, the longest first, then by row, then by slot. A recording's trace, offset and log scale lie on a variables
    axis of one, its one variable kept. Every field is on the card. One row's parameters changed (its
    first non-dimensional parameter, by 5 %) change every recording of that row and none of the others, bit for bit."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    batch = _batch(simulator, designs, nd, rescale)
    assert batch.rows == len(_T_SCALES) and batch.designs is designs
    strides = _strides(cfg, rescale)
    assert strides.tolist() == [11, 4, 1, 8, 2, 11]
    present = [tuple(pair) for pair in designs.present.nonzero().tolist()]
    frames = designs.frames
    order = sorted(present, key=lambda pair: (-int(frames[pair]), -int(strides[pair[0]]), pair[0], pair[1]))
    assert [group.frames for group in batch.groups] == sorted({int(frames[pair]) for pair in present}, reverse=True)
    assert [pair for group in batch.groups for pair in zip(group.row.tolist(), group.slot.tolist())] == order
    width = len(generic_set.GENERIC_V3_NAMES)
    for group in batch.groups:
        n = group.row.shape[0]
        assert (frames[group.row.cpu(), group.slot.cpu()] == group.frames).all()
        assert group.traces.shape == (n, 1, group.frames) and group.drive.shape == (n, 1, group.frames)
        assert group.statistics.shape == (n, width) and group.offset.shape == group.log_scale.shape == (n, 1)
        assert group.kept.shape == (n, 1) and group.kept.dtype == torch.bool and bool(group.kept.all())
        assert group.finite.dtype == torch.bool and bool(group.finite.all())
        assert all(getattr(group, name).device.type == "cuda" for name in ("row", "slot") + _FIELDS)

    changed = nd.clone()
    changed[2, 0] *= 1.05
    other = _batch(simulator, designs, changed, rescale)
    for mine, theirs in zip(batch.groups, other.groups):
        moved = mine.row == 2
        assert bool((mine.traces[moved] != theirs.traces[moved]).flatten(1).any(dim=1).all()), mine.frames
        for name in _FIELDS:
            assert torch.equal(_bits(getattr(mine, name)[~moved]), _bits(getattr(theirs, name)[~moved])), name
    assert any(bool((group.row == 2).any()) for group in batch.groups)


#: The bench design's call below, its one group of 10,000 frames: each field's sha256 over its dtype's name, its element
#: count and its bytes, never its shape, as the call returned them before a recording's trace, offset and log scale
#: were laid on a variables axis.
_BENCH_DIGESTS = {
    "row": "630820a77e774bb8f14989c676ec933d4cb97987ef9013c416e785d18062b4de",
    "slot": "a31f54e41739649ca5f9421e8832ccfe60f5ae9d0426bacc664e576b38dd4504",
    "traces": "1d6fab2a4143f091842b037c309577ad006ed6b589593520b22f14d8dba97ec2",
    "drive": "e43ec55a54664c75435be2cc4ffa44ef79711c64d8000d842b62ed4df30d21cb",
    "statistics": "e201b31b9ac68107fec8d9873f98b4561ac54d205678e832ed85154391309f55",
    "offset": "4b4fe0522990d622b9f0d92cd0141556ae2dc1a8d78ca8b62dc59e08ca13ace0",
    "log_scale": "584fef2a923d0ef7c39ff0e756c5b152418cb2dde24958074945e986c8dff82e",
    "finite": "21bb2a85b6cdb18b0e7e0d90daf10fe024f5486ae247902248a673825b32a8dc",
}


def _digest(tensor: torch.Tensor) -> str:
    """A tensor's sha256 over its dtype's name, its element count and its bytes, never its shape: equal means the same
    numbers in the same order, bit for bit, however they are laid out."""
    flat = tensor.detach().to("cpu").contiguous()
    data = flat.to(torch.uint8) if flat.dtype == torch.bool else flat
    digest = hashlib.sha256(f"{flat.dtype}|{flat.numel()}|".encode("utf-8"))
    digest.update(data.numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.gpu
def test_one_variable_lays_its_recordings_on_a_variables_axis_of_one_with_the_same_bytes(typed, cfg):
    """An experiment of one channel gives the call it gave before its recordings were laid on a variables axis, bit
    for bit: the bench design (four recordings of 10 s, two spontaneous and two under its tone) for 16 rows drawn
    uniformly in the master box by a generator seeded 1, the generic set read, under the keys 1 and 2 and from starts
    drawn at seed 1. Each recording's trace is (variables, frames) and its offset and log scale one a variable, here
    one; its one variable is kept; and every field holds the bytes it held, in the same order."""
    rows = 16
    bench = read_experiment(config.experiments_folder(_NAME) / "bench.json")
    own = designs_of(bench)
    designs = replace(own, **{name: getattr(own, name).expand(rows, *getattr(own, name).shape[1:]).clone()
                              for name in DESIGN_FIELDS})
    generator = torch.Generator().manual_seed(1)

    def drawn(table) -> torch.Tensor:
        lo = torch.tensor([limits[0] for _value, limits in table.values()], dtype=torch.float64)
        hi = torch.tensor([limits[1] for _value, limits in table.values()], dtype=torch.float64)
        return (lo + torch.rand((rows, len(table)), generator=generator, dtype=torch.float64) * (hi - lo)).float()

    nd, rescale = drawn(cfg.params_dict), drawn(cfg.rescale_params)
    sim = _simulator(typed, cfg, bench)
    try:
        batch = sim.simulate(nd, rescale, designs, key=fused.key_from_seed(1), noise_key=fused.key_from_seed(2),
                             rng=np.random.RandomState(1))
    finally:
        sim.statistics.drop()
    (group,) = batch.groups
    n = 4 * rows
    assert group.frames == 10_000 and tuple(group.traces.shape) == (n, 1, 10_000)
    assert tuple(group.offset.shape) == tuple(group.log_scale.shape) == tuple(group.kept.shape) == (n, 1)
    assert group.kept.dtype == torch.bool and bool(group.kept.all()) and group.kept.device.type == "cuda"
    assert set_simulation.GROUP_FIELDS == ("row", "slot", "traces", "drive", "statistics", "offset", "log_scale",
                                           "kept", "finite")
    assert {name: _digest(getattr(group, name)) for name in _BENCH_DIGESTS} == _BENCH_DIGESTS


# ── several variables ─────────────────────────────────────────────────────────────────────────────────────────────────
#: The call of x alone at the suite's own rows (``_designs()`` at ``_rows``, its keys 11 and 12, its starts from a
#: generator seeded 3, x recorded with a measurement noise of 0.5 nm, the generic set read), each group's fields as
#: ``_digest`` digests them: the bytes the call gave before it simulated several variables.
_X_ALONE_DIGESTS = {
    480: {"row": "62b6b7cf2826c9f4dcd41f716877c005a932470cba567d49da792c2f424d2817",
          "slot": "1f3947f339dc49ec40d72e2d7d977a08a431c5e3a3488acfab16013c51aa08be",
          "traces": "f41368adab841b3dfde25ef25b5dfb1ab5842120661169172b5c8da2914e1676",
          "drive": "cef33db8dafcb5f75ed41e7f8bbe6fc98a75be83c7123c09ebf42734a3e26161",
          "statistics": "e02331cdb7bdc8b2a28972eab4c3620b9bb81fd08a9e7b140576dbbe10e94dea",
          "offset": "7d1de60f3545b6fdddf36ba0207b34213e06d0ef526d21188073c30b9bd7a551",
          "log_scale": "aa16d1c10764229ff957ac7680957585d2e2b9d4bdcdced0a7adb00a7a08497c",
          "finite": "f828120d905e6b912ebaa9f10ec39851d6eb79ba2e43ac567840c9366f9854f7"},
    240: {"row": "b64acce674f47e675025d7ef8e47351767a0f4828fe90a2b699dade72a0fc84d",
          "slot": "0a2cea702eef094d2175d402d5f3498c0817e4dd8d6c872ece2e512710e39f75",
          "traces": "61788b1fef53f3f861be055c3e537b7bc1488562bd793ffc4edfe2399afcd2d7",
          "drive": "9294c58b972618fb19c424371ad2ced76e27f075274def19e3c88797b3d18574",
          "statistics": "ce63385099f9436a345b1ab1661f84f06276466f8e11fe1034ad431b0d17d794",
          "offset": "344a4c52365bfb2eb3a555bd390a90460ff30b6756a0d8aa64846b9e5e552554",
          "log_scale": "c25950a027ec6119724f932d4faa851c341b17265b52267e0fbe915898373a43",
          "finite": "34eee477d75ba6f25fba87553e23fee4ac23d8decd1b910a7a4e14b2325d7918"},
}
#: The memory the call counted before it simulated several variables: ``beside_bytes`` for 0 to 3 entry points, in
#: bytes, and parts of the call of x alone, (recordings, its first's frames, its drive's places), in elements.
_BESIDE_BYTES = (2_569_519_104, 2_671_919_104, 2_774_319_104, 2_876_719_104)
_COUNTED = {(1, 480, 0): 667_980_742, (9, 480, 2): 667_988_641, (64, 10_000, 1): 669_260_800,
            (0, 480, 2): 667_979_776}
# Each variable's generic numbers among the columns of two, then each variable's presence flag.
_X, _P = slice(0, 73), slice(73, 146)
_PRESENT_X, _PRESENT_P = 146, 147


def _two(noise_x: float = 0.5, noise_p: float = 0.05):
    """The typed 3D model's development experiment of two variables: x at x_scale with a measurement noise of
    ``noise_x`` nm, then the open probability p at its scale of 1 and offset 0 with a noise of ``noise_p``; x kept in
    every design, p in half of them."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development-two.json")
    x, p = experiment.channels
    return replace(experiment, channels=(replace(x, noise=noise_x), replace(p, noise=noise_p)))


def _laid_on(designs, variables, kept=None):
    """``designs`` recording ``variables``: every one of them in every row, or as ``kept`` (rows, variables) says."""
    held = torch.ones((designs.kept.shape[0], len(variables)), dtype=torch.bool) if kept is None else kept
    return replace(designs, variables=tuple(variables), kept=held)


@pytest.fixture(scope="module")
def pair(typed, cfg):
    """The call of the experiment of two variables, whole parts; its statistics' graphs let go when the module ends."""
    made = _simulator(typed, cfg, _two())
    yield made
    made.statistics.drop()


def _raw(group, v: int) -> torch.Tensor:
    """Variable ``v`` of each recording of ``group`` put back in its channel's units, float64 on the processor."""
    return (group.traces[:, v].double() * torch.exp(group.log_scale[:, v].double())[:, None]
            + group.offset[:, v].double()[:, None]).cpu()


@pytest.mark.gpu
def test_a_call_of_two_variables_records_each_with_its_own_scale_offset_and_noise(typed, cfg, simulator, pair):
    """The kernel (core/Solvers/fused.py) draws a recording's dynamics from normals counted by its fine step, a block of
    four within the step, its global index and the dynamics' stream, none of them a channel; and its measurement noise
    at a frame from blocks of four normals counted by the frame, the block, its global index and the noise's stream,
    the c-th channel reading the c-th normal. So x, the first channel, reads beside p the very normals it reads recorded
    alone: x of a call of two variables is the call of x alone, bit for bit, its noise of 0.5 nm included (its trace,
    offset, log scale, numbers, drive, places and marks), and both are the bytes the call of x alone gave before several
    variables were simulated. p, recorded at its own scale of 1 and offset 0, is without noise the call of p alone, bit
    for bit; its noise of 0.05 is its own, about 0.05 from its noiseless trace and uncorrelated with x's, which is about
    0.5 nm. Every recording keeps both here, its presence flags 1."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    alone = _batch(simulator, designs, nd, rescale)
    for group in alone.groups:
        digests = _X_ALONE_DIGESTS[group.frames]
        assert {name: _digest(getattr(group, name)) for name in digests} == digests, group.frames
    both = _batch(pair, _laid_on(designs, ("x", "p")), nd, rescale)
    quiet = _simulator(typed, cfg, _two(0.0, 0.0))
    try:
        clean = _batch(quiet, _laid_on(designs, ("x", "p")), nd, rescale)
    finally:
        quiet.statistics.drop()
    two = _two(0.0, 0.0)
    p_alone = _simulator(typed, cfg, replace(two, channels=two.channels[1:], family=replace(two.family,
                                                                                          keep={"p": 1.0})))
    try:
        only_p = _batch(p_alone, _laid_on(designs, ("p",)), nd, rescale)
    finally:
        p_alone.statistics.drop()
    assert [group.frames for group in both.groups] == [group.frames for group in alone.groups] == [480, 240]
    noise_x, noise_p = [], []
    for mine, cleaned, p_own in zip(both.groups, clean.groups, only_p.groups):
        n = int(mine.row.shape[0])
        assert tuple(mine.traces.shape) == (n, 2, mine.frames) and tuple(mine.offset.shape) == (n, 2)
        assert tuple(mine.statistics.shape) == (n, 148) and bool(mine.kept.all()) and bool(mine.finite.all())
        x_part = {"row": mine.row, "slot": mine.slot, "traces": mine.traces[:, 0], "drive": mine.drive,
                  "statistics": mine.statistics[:, _X], "offset": mine.offset[:, 0],
                  "log_scale": mine.log_scale[:, 0], "finite": mine.finite}
        assert {name: _digest(value) for name, value in x_part.items()} == _X_ALONE_DIGESTS[mine.frames]
        assert bool((mine.statistics[:, _PRESENT_X:] == 1).all())
        for name, got, want in (("trace", cleaned.traces[:, 1], p_own.traces[:, 0]),
                                ("numbers", cleaned.statistics[:, _P], p_own.statistics),
                                ("offset", cleaned.offset[:, 1], p_own.offset[:, 0]),
                                ("log scale", cleaned.log_scale[:, 1], p_own.log_scale[:, 0])):
            assert torch.equal(_bits(got), _bits(want)), (mine.frames, name)
        noise_x.append((_raw(mine, 0) - _raw(cleaned, 0)).flatten())
        noise_p.append((_raw(mine, 1) - _raw(cleaned, 1)).flatten())
    noise_x, noise_p = torch.cat(noise_x), torch.cat(noise_p)
    assert abs(float(noise_x.std()) / 0.5 - 1) < 0.05 and abs(float(noise_p.std()) / 0.05 - 1) < 0.05
    assert abs(float(torch.corrcoef(torch.stack([noise_x, noise_p]))[0, 1])) < 5 / math.sqrt(noise_x.numel())


@pytest.mark.gpu
def test_a_hidden_variable_is_simulated_then_zeroed_and_its_numbers_and_flags_are_0(cfg, pair):
    """development-two's family keeps p in half of its designs: drawn at the suite's seed, rows 0, 2 and 5 hide it. A
    hidden variable is simulated as a kept one is, then zeroed: a recording that hides p reads, for x, its drive and its
    mark, what it reads with p kept, bit for bit, and its p, simulated there (a trace and numbers of its own), is here
    a trace, an offset, a log scale and numbers of 0, its flags among them, and a presence flag of 0; a recording that
    keeps p reads what it reads with every p kept, bit for bit, its presence flag 1."""
    designs = draw_designs(_two().family, len(_T_SCALES), torch.Generator().manual_seed(7), _GRID)
    assert designs.variables == ("x", "p") and designs.kept[:, 1].tolist() == [False, True, False, True, True, False]
    nd, rescale = _rows(cfg)
    masked = _batch(pair, designs, nd, rescale)
    every = _batch(pair, _laid_on(designs, ("x", "p")), nd, rescale)
    seen = 0
    for mine, theirs in zip(masked.groups, every.groups):
        hidden = ~designs.kept[mine.row.cpu(), 1].to(mine.row.device)
        assert torch.equal(mine.kept[:, 1], ~hidden) and bool(mine.kept[:, 0].all())
        seen += int(hidden.sum())
        for name, got, want in (("x's trace", mine.traces[:, 0], theirs.traces[:, 0]),
                                ("x's offset", mine.offset[:, 0], theirs.offset[:, 0]),
                                ("x's log scale", mine.log_scale[:, 0], theirs.log_scale[:, 0]),
                                ("x's numbers", mine.statistics[:, _X], theirs.statistics[:, _X]),
                                ("x's presence", mine.statistics[:, _PRESENT_X], theirs.statistics[:, _PRESENT_X]),
                                ("drive", mine.drive, theirs.drive), ("finite", mine.finite, theirs.finite)):
            assert torch.equal(_bits(got), _bits(want)), (mine.frames, name)
        for name in ("traces", "offset", "log_scale", "statistics"):
            assert torch.equal(_bits(getattr(mine, name)[~hidden]), _bits(getattr(theirs, name)[~hidden])), name
        assert not bool(mine.traces[hidden, 1].any()) and not bool(mine.offset[hidden, 1].any())
        assert not bool(mine.log_scale[hidden, 1].any()) and not bool(mine.statistics[hidden][:, _P].any())
        assert not bool(mine.statistics[hidden, _PRESENT_P].any())
        assert bool((mine.statistics[~hidden, _PRESENT_P] == 1).all())
        assert bool(theirs.traces[hidden, 1].flatten(1).any(dim=1).all())
        assert bool(theirs.statistics[hidden][:, _P].any(dim=1).all())
    assert seen > 0


@pytest.mark.gpu
def test_a_call_of_two_variables_is_the_same_bits_however_memory_cuts_it(typed, cfg, pair, monkeypatch):
    """A call of two variables, p hidden in some designs, is the same, bit for bit, whole and in parts of 7 recordings
    and of 1, each part launched at its first place: every field of every recording, both variables' traces, offsets,
    log scales, kept marks and numbers among them."""
    designs = draw_designs(_two().family, len(_T_SCALES), torch.Generator().manual_seed(7), _GRID)
    nd, rescale = _rows(cfg)
    whole = _batch(pair, designs, nd, rescale)
    count = int(designs.present.sum())
    assert not bool(designs.kept.all())
    for part_rows in (7, 1):
        cut = _simulator(typed, cfg, _two(), part_rows=part_rows)
        launches = _launches(monkeypatch)
        try:
            _same(_batch(cut, designs, nd, rescale), whole)
        finally:
            cut.statistics.drop()
        assert [launch.row0 for launch in launches] == list(range(0, count, part_rows))
        monkeypatch.undo()


@pytest.mark.gpu
def test_the_memory_counted_for_one_variable_is_the_same_integers_and_grows_with_the_variables(simulator, pair):
    """What a part is counted at beside its kernel's outputs (``beside_bytes``), for 0 to 3 entry points, and the
    elements a part of the call of x alone is counted at, are the integers they were before several variables were
    simulated. A second variable adds its frames to each recording's outputs (``fused.peak_elements`` of two
    channels) and its share of a sub-batch's reduction beside them: 24 bytes a frame of the sub-batch, times the
    margin."""
    assert tuple(set_simulation.beside_bytes(entries) for entries in range(4)) == _BESIDE_BYTES
    assert tuple(set_simulation.beside_bytes(entries, 1) for entries in range(4)) == _BESIDE_BYTES
    assert [set_simulation.beside_bytes(entries, 2) - set_simulation.beside_bytes(entries, 1)
            for entries in range(4)] == [153_600_000] * 4
    assert {part: simulator._counted(*part) for part in _COUNTED} == _COUNTED
    n_vars = pair._kernel.n_vars
    beside = math.ceil(set_simulation.beside_bytes(1, 2) / 4)
    for (count, frames, components), one in _COUNTED.items():
        two = pair._counted(count, frames, components)
        assert two == fused.peak_elements(count, 1, 2, 1, frames, n_vars, components=components) + beside
        assert two - one == count * frames + beside - math.ceil(_BESIDE_BYTES[1] / 4)


def _reduced(designs, generator: torch.Generator, sets=_GENERIC) -> set_simulation.SetBatch:
    """A batch of ``designs``' recordings made up on the processor (a random walk with noise, each variable its own)
    and reduced as an observation's are, ``sets`` read (the generic set on each variable by default), laid out in the
    columns of the designs' variables."""
    columns = statistic_sets.columns_of(sets, designs.variables)
    pairs = designs.present.nonzero()
    frames = designs.frames[pairs[:, 0], pairs[:, 1]]
    order = torch.argsort(-frames, stable=True)
    pairs, frames = pairs[order], frames[order]
    groups = []
    for length in sorted(set(frames.tolist()), reverse=True):
        mine = pairs[frames == length]
        n, variables = int(mine.shape[0]), len(designs.variables)
        walk = torch.randn((n, variables, length), generator=generator, dtype=torch.float64).cumsum(dim=2)
        traces = (walk + torch.randn((n, variables, length), generator=generator, dtype=torch.float64)).float()
        groups.append(set_simulation.reduce_group(
            traces, torch.zeros((n, 0, length)), torch.full((n, 2, 2), math.nan, dtype=torch.float64),
            kept=designs.kept[mine[:, 0]], rows=mine[:, 0], slots=mine[:, 1], frame_interval=1.0,
            statistics=functools.partial(statistic_sets.compute, columns.chosen), columns=columns))
    return set_simulation.SetBatch(groups=tuple(groups), designs=designs, rows=int(designs.present.shape[0]))


def test_a_subset_batch_widened_into_two_variables_holds_zeros_and_hidden_for_the_one_it_lacks():
    """A batch of some of the columns' variables laid out in the columns (``widened``): each variable it holds keeps,
    at its own place among the columns', its trace, offset, log scale and kept mark, and its numbers, bit for bit, its
    presence flag 1 where it is kept; a variable it lacks is hidden in every recording, its trace, offset, log scale,
    numbers and presence 0, and its designs keep it nowhere; the drive, the places, the finite marks and the designs'
    recordings are as they were. A batch of the columns' own variables is laid out as it was, bit for bit, p hidden in
    one row. A batch of a variable the columns do not hold, and one whose numbers are not laid out for its own
    variables in the columns' sets, are each a ValueError."""
    generator = torch.Generator().manual_seed(17)
    designs = draw_designs(_development().family, 3, torch.Generator().manual_seed(5), _GRID)
    columns = statistic_sets.columns_of(_GENERIC, ("x", "p"))
    for held, at in ((("x",), 0), (("p",), 1)):
        batch = _reduced(_laid_on(designs, held), generator)
        wide = set_simulation.widened(batch, columns)
        assert wide.designs.variables == ("x", "p") and wide.rows == batch.rows
        assert torch.equal(wide.designs.kept[:, at], batch.designs.kept[:, 0])
        assert not bool(wide.designs.kept[:, 1 - at].any())
        for name in DESIGN_FIELDS:
            if name != "kept":
                assert torch.equal(_bits(getattr(wide.designs, name)), _bits(getattr(designs, name))), name
        own, lacking = (_X, _P) if at == 0 else (_P, _X)
        assert len(wide.groups) == len(batch.groups)
        for mine, theirs in zip(wide.groups, batch.groups):
            n = int(theirs.row.shape[0])
            assert mine.frames == theirs.frames and tuple(mine.traces.shape) == (n, 2, mine.frames)
            for name in ("row", "slot", "drive", "finite"):
                assert torch.equal(_bits(getattr(mine, name)), _bits(getattr(theirs, name))), name
            for name in ("traces", "offset", "log_scale", "kept"):
                assert torch.equal(_bits(getattr(mine, name)[:, at]), _bits(getattr(theirs, name)[:, 0])), name
                assert not bool(getattr(mine, name)[:, 1 - at].any()), name
            assert tuple(mine.statistics.shape) == (n, 148)
            assert torch.equal(_bits(mine.statistics[:, own]), _bits(theirs.statistics))
            assert not bool(mine.statistics[:, lacking].any())
            assert torch.equal(mine.statistics[:, _PRESENT_X + at], theirs.kept[:, 0].float())
            assert not bool(mine.statistics[:, _PRESENT_P - at].any())
    both = _reduced(_laid_on(designs, ("x", "p"), torch.tensor([[True, False], [True, True], [True, True]])), generator)
    same = set_simulation.widened(both, columns)
    assert torch.equal(same.designs.kept, both.designs.kept) and same.designs.variables == ("x", "p")
    for mine, theirs in zip(same.groups, both.groups):
        for name in set_simulation.GROUP_FIELDS:
            assert torch.equal(_bits(getattr(mine, name)), _bits(getattr(theirs, name))), name
    with pytest.raises(ValueError, match="'q'"):
        set_simulation.widened(_reduced(_laid_on(designs, ("q",)), generator), columns)
    some = statistic_sets.columns_of((statistic_sets.choose("generic", ["acf_1"]),), ("x", "p"))
    with pytest.raises(ValueError, match="laid out"):
        set_simulation.widened(_reduced(_laid_on(designs, ("x",)), generator), some)


_PAIR = 19      # the between set's numbers, its flag last


def _paired() -> tuple:
    """The generic set on each variable, and the between set on each pair of variables."""
    return statistic_sets.choose("generic"), statistic_sets.choose("between")


def test_a_batch_widened_into_columns_that_read_pairs_holds_each_pair_it_records_and_0_for_every_other():
    """Columns that read the between set on each pair of variables beside the generic set on each variable (each
    variable's 73 numbers, then each pair's 19, the pair's flag last, then the presence flags). A batch of x alone
    widened into (x, p): x's numbers at x's columns, bit for bit; p's numbers, the pair's and the pair's flag 0 in every
    recording; x's presence its kept mark and p's 0. A batch of (x, p), p hidden in one row, its pair read, widened into
    (x, p, q): x's and p's numbers and the pair (x, p)'s at their places, bit for bit, the pair's flag 1 where both are
    kept and 0 where p is hidden; q's numbers and the pairs (x, q) and (p, q) 0, their flags among them; the presence
    flags after the pairs, q's 0. A batch of (x, q) and one of (p, q), widened into (x, p, q): each variable's numbers
    at its own place, the batch's one pair at its place among the columns' pairs, the second and the third, bit for
    bit, every other pair 0. A batch of the columns' own variables is returned as it is. A batch of (p, x), its
    variables in another order than the columns', is a ValueError: a pair reads its two in the columns' order."""
    generator = torch.Generator().manual_seed(19)
    designs = draw_designs(_development().family, 3, torch.Generator().manual_seed(5), _GRID)
    paired = _paired()
    two = statistic_sets.columns_of(paired, ("x", "p"))
    assert two.width == 2 * 73 + _PAIR + 2
    alone = _reduced(_laid_on(designs, ("x",)), generator)
    for mine, theirs in zip(set_simulation.widened(alone, two).groups, alone.groups):
        assert torch.equal(_bits(mine.statistics[:, :73]), _bits(theirs.statistics))
        assert not bool(mine.statistics[:, 73:146 + _PAIR].any())
        assert torch.equal(mine.statistics[:, 146 + _PAIR], theirs.kept[:, 0].float())
        assert not bool(mine.statistics[:, 147 + _PAIR].any())
    both = _reduced(_laid_on(designs, ("x", "p"), torch.tensor([[True, False], [True, True], [True, True]])),
                    generator, paired)
    assert set_simulation.widened(both, two) is both
    three = statistic_sets.columns_of(paired, ("x", "p", "q"))
    assert three.width == 3 * 73 + 3 * _PAIR + 3
    pairs, presence = 3 * 73, 3 * 73 + 3 * _PAIR
    seen = 0
    for mine, theirs in zip(set_simulation.widened(both, three).groups, both.groups):
        kept = theirs.kept.all(dim=1)
        seen += int(kept.sum()) * int((~kept).sum())
        assert tuple(mine.statistics.shape) == (int(theirs.row.shape[0]), three.width)
        assert torch.equal(_bits(mine.statistics[:, :146]), _bits(theirs.statistics[:, :146]))
        assert not bool(mine.statistics[:, 146:pairs].any())
        pair = mine.statistics[:, pairs:pairs + _PAIR]
        assert torch.equal(_bits(pair), _bits(theirs.statistics[:, 146:146 + _PAIR]))
        assert torch.equal(pair[:, -1], kept.float()) and bool(pair[kept, :-1].ne(0).any(dim=1).all())
        assert not bool(pair[~kept].any())
        assert not bool(mine.statistics[:, pairs + _PAIR:presence].any())
        assert torch.equal(mine.statistics[:, presence:presence + 2], theirs.kept.float())
        assert not bool(mine.statistics[:, presence + 2].any())
    assert seen > 0
    # A batch of (x, q) and one of (p, q): the batch's one pair, its first among its own, lands at its place among the
    # columns' pairs, the second and the third, the other two pairs 0, the variable it lacks 0.
    for held in (("x", "q"), ("p", "q")):
        at = [three.variables.index(name) for name in held]
        k, lacking = statistic_sets.pairs_of(three.variables).index(tuple(at)), ({0, 1, 2} - set(at)).pop()
        batch = _reduced(_laid_on(designs, held, torch.tensor([[True, False], [True, True], [True, True]])),
                         generator, paired)
        read = 0
        for mine, theirs in zip(set_simulation.widened(batch, three).groups, batch.groups):
            kept = theirs.kept.all(dim=1)
            read += int(kept.sum())
            for t, v in enumerate(at):
                assert torch.equal(_bits(mine.statistics[:, 73 * v:73 * (v + 1)]),
                                   _bits(theirs.statistics[:, 73 * t:73 * (t + 1)])), (held, v)
            assert not bool(mine.statistics[:, 73 * lacking:73 * (lacking + 1)].any()), held
            for j in range(3):
                block = mine.statistics[:, pairs + j * _PAIR:pairs + (j + 1) * _PAIR]
                if j != k:
                    assert not bool(block.any()), (held, j)
                    continue
                assert torch.equal(_bits(block), _bits(theirs.statistics[:, 146:146 + _PAIR])), held
                assert torch.equal(block[:, -1], kept.float()) and bool(block[kept, :-1].ne(0).any(dim=1).all())
            assert torch.equal(mine.statistics[:, [presence + v for v in at]], theirs.kept.float()), held
            assert not bool(mine.statistics[:, presence + lacking].any()), held
        assert read > 0, held
    with pytest.raises(ValueError, match="order"):
        set_simulation.widened(_reduced(_laid_on(designs, ("p", "x")), generator, paired), three)


def _every_kind():
    """The development experiment, its family drawing every kind of component on its one entry point: sines and
    triangles from the sines' boxes, steps, and exponentials growing and decaying, every amplitude from the sines' box,
    so that the largest is still 6 pN."""
    experiment = _development()
    family = experiment.family
    sine, onset = family.boxes["sin"], Box(0.0, 0.3, "linear")
    boxes = {"sin": sine, "step": {"amp": sine["amp"], "onset": onset}, "triangular": sine,
             "exponential": {"amp": sine["amp"], "onset": onset, "tau": Box(0.05, 0.5, "log"), "sign": Choice((1, -1))}}
    return replace(experiment, family=replace(family, kinds=dict.fromkeys(boxes, 1.0), boxes=boxes))


def _carriers(sim, designs, cfg, reference: float, t_scales=_T_SCALES) -> list[list[tuple[str, float]]]:
    """Each driven recording of a batch of ``designs``, a row for each of ``t_scales``, checked: its drive returned,
    times ``reference``, is the sum of its condition's components evaluated in the experiment's physical units at its
    frames' times in seconds (``drives.carrier``, in double precision), within 1e-6 of that sum's largest size. Each
    recording checked, as the kind and sign of each of its components."""
    batch = _batch(sim, designs, *_rows(cfg, t_scales))
    checked = []
    for group in batch.groups:
        times = torch.arange(group.frames, dtype=torch.float64) * 0.001
        for i, (row, slot) in enumerate(zip(group.row.tolist(), group.slot.tolist())):
            components = designs.components(row, slot)
            if not components:
                continue
            want = sum(drives.carrier(one.kind, one.settings, times, one.sign)[0] for one in components)
            got = group.drive[i, 0].double().cpu() * reference
            error, size = float((got - want).abs().max()), float(want.abs().max())
            assert error <= 1e-6 * size, (row, slot, [one.kind for one in components], error, size)
            checked.append([(one.kind, one.sign) for one in components])
    return checked


@pytest.mark.gpu
def test_the_drive_returned_is_the_conditions_carrier_at_the_frames(typed, cfg, simulator):
    """A driven recording's drive at its frames, times the family's largest amplitude (the largest limit of its sines'
    amplitude box, 6 pN, on its one entry point), is the sum of its condition's components evaluated in the
    experiment's physical units at the frames' times in seconds (``drives.carrier``, in double precision), within 1e-6
    of that sum's largest size: for the development family's sines, and for a family drawing every kind of component,
    sines, triangles, steps and exponentials growing and decaying, packed side by side in one batch."""
    family = _development().family
    reference = set_simulation.reference_amplitudes(family)
    assert reference.dtype == torch.float64 and reference.tolist() == [6e-12]
    assert len(_carriers(simulator, _designs(), cfg, 6e-12)) >= 10
    every = _every_kind()
    assert set_simulation.reference_amplitudes(every.family).tolist() == [6e-12]
    mixed = _simulator(typed, cfg, every)
    try:
        designs = draw_designs(every.family, len(_T_SCALES), torch.Generator().manual_seed(7), _GRID)
        checked = _carriers(mixed, designs, cfg, 6e-12)
    finally:
        mixed.statistics.drop()
    seen = {pair for recording in checked for pair in recording}
    assert seen == {("sin", 1.0), ("step", 1.0), ("triangular", 1.0), ("exponential", 1.0), ("exponential", -1.0)}
    assert any(len(recording) == 2 for recording in checked), checked


@pytest.mark.gpu
def test_an_exponential_is_driven_at_its_own_sign_whatever_its_value(cfg, simulator):
    """Recordings share a pack of their drive only when their components agree in kind, in entry point and in an
    exponential's sign, read by its value: two decaying exponentials of one row and one length, at the signs -1 and
    -0.5 (a design made in code: an experiment's signs are 1 and -1), are each driven at their own, the drive returned
    each one's carrier."""
    decay = Condition("decay", (ComponentSpec("exponential", "F", {"amp": 2e-12, "onset": 0.05, "tau": 0.1}, -1),))
    designs = designs_of(replace(_development(), conditions=(decay,)), [("decay", 240), ("decay", 240)])
    designs.sign[0, 1, 0] = -0.5
    checked = _carriers(simulator, designs, cfg, 6e-12, t_scales=(3.73,))
    assert sorted(recording[0][1] for recording in checked) == [-1.0, -0.5], checked


@pytest.mark.gpu
def test_every_layout_the_experiment_s_own_designs_take_is_launched_when_prepared(typed, cfg, monkeypatch):
    """The card's kernel is test-launched, when the call is prepared, for every drive layout a batch may launch: up to
    the most components a condition of the family's holds, and up to the most an experiment's own condition holds at
    one entry point, which an experiment made in code may hold past its family's (here three sines on F, where the
    family draws two at most). That condition's own designs then run, their drive its carriers."""
    real, layouts = recordings.card_kernel, []

    def card_kernel(*args, **kwargs):
        layouts.extend(0 if slots[0] is None else len(slots[0]) for slots in kwargs["conditions"])
        return real(*args, **kwargs)

    monkeypatch.setattr(recordings, "card_kernel", card_kernel)
    development = _development()
    sines = [{"amp": 2e-12, "freq": freq, "phase": 0.0, "offset": 0.0} for freq in (20.0, 45.0, 70.0)]
    chord = Condition("chord", tuple(ComponentSpec("sin", "F", one) for one in sines))
    wide = replace(development, conditions=development.conditions + (chord,))
    assert development.family.components[1] == 2
    sim = _simulator(typed, cfg, wide)
    try:
        assert layouts == [0, 1, 2, 3], layouts
        checked = _carriers(sim, designs_of(wide, [("chord", 240), (None, 240)]), cfg, 6e-12, t_scales=(3.73,))
    finally:
        sim.statistics.drop()
    assert [len(recording) for recording in checked] == [3], checked


@pytest.mark.gpu
def test_a_spontaneous_recording_has_a_zero_drive(cfg, simulator):
    """A spontaneous recording's drive is 0 at every frame, bit for bit, though it is simulated in one launch with
    driven ones, and its 26 driven numbers are 0; driven recordings read numbers of their own there (a tone too slow
    for a recording's length to hold a cycle of reads 0 too, so not every driven one does)."""
    designs = _designs()
    batch = _batch(simulator, designs, *_rows(cfg))
    spontaneous = driven = 0
    for group in batch.groups:
        alone = designs.condition[group.row.cpu(), group.slot.cpu()].to(group.row.device) == -1
        assert torch.equal(group.drive[alone], torch.zeros_like(group.drive[alone])), group.frames
        assert torch.equal(group.statistics[alone][:, _DRIVEN], torch.zeros_like(group.statistics[alone][:, _DRIVEN]))
        assert bool((group.drive[~alone] != 0).any(dim=2).all()), group.frames
        spontaneous += int(alone.sum())
        driven += int((group.statistics[~alone][:, _DRIVEN] != 0).any(dim=1).sum())
    assert spontaneous >= 5 and driven >= 5


@pytest.mark.gpu
def test_a_tone_is_read_at_its_frequency_in_the_cell_s_time_unit(cfg, simulator):
    """A design's tone is given in hertz, as the experiment gives it, and the generic set reads its tones in cycles per
    unit of the frame interval's time, the cell's millisecond: the development experiment's tone, 31.64 Hz, recorded
    for 480 frames of 1 ms, is read as present at its frequency (its first number's flag 1), where a frequency left in
    hertz, 31.64 cycles a frame, would lie past the Nyquist limit and read 0; a spontaneous recording beside it reads
    0."""
    designs = designs_of(_development(), [(None, 480), ("tone", 480)])
    nd, rescale = _rows(cfg, (3.73,))
    (group,) = _batch(simulator, designs, nd, rescale).groups
    assert group.slot.tolist() == [0, 1]
    assert group.statistics[:, _PRESENT].tolist() == [0.0, 1.0]


@pytest.mark.gpu
def test_the_same_keys_give_the_same_batch_and_others_differ(cfg, simulator):
    """The same keys and starts give the same batch, bit for bit; another dynamics key moves every recording, and so
    does another measurement-noise key; torch's own processor generator is drawn from by none of them."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    held = torch.get_rng_state()
    first = _batch(simulator, designs, nd, rescale)
    _same(_batch(simulator, designs, nd, rescale), first)
    others = (_batch(simulator, designs, nd, rescale, key=99), _batch(simulator, designs, nd, rescale, noise_key=98))
    for other in others:
        for mine, theirs in zip(other.groups, first.groups):
            assert bool((mine.traces != theirs.traces).flatten(1).any(dim=1).all()), mine.frames
    assert torch.equal(torch.get_rng_state(), held)


@pytest.mark.gpu
def test_a_recording_that_blows_up_is_marked_and_its_neighbours_kept(cfg, simulator):
    """A row whose first parameter is not a number makes every recording of it not finite from its first step: each is
    marked not finite, its offset and log scale not numbers and its trace 0; every other recording is finite and as it
    is in the batch without that row's fault, bit for bit, its drive included."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    whole = _batch(simulator, designs, nd, rescale)
    spoiled = nd.clone()
    spoiled[3, 0] = float("nan")
    got = _batch(simulator, designs, spoiled, rescale)
    marked = 0
    for mine, theirs in zip(got.groups, whole.groups):
        bad = mine.row == 3
        assert not bool(mine.finite[bad].any()) and bool(mine.finite[~bad].all())
        assert bool(torch.isnan(mine.offset[bad]).all()) and bool(torch.isnan(mine.log_scale[bad]).all())
        assert not bool(mine.traces[bad].any())
        for name in _FIELDS:
            assert torch.equal(_bits(getattr(mine, name)[~bad]), _bits(getattr(theirs, name)[~bad])), name
        marked += int(bad.sum())
    assert marked == int(designs.present[3].sum()) > 0


@pytest.mark.gpu
def test_a_batch_is_one_launch_when_it_fits(cfg, simulator, monkeypatch):
    """A batch the memory holds is one launch of the mixed-clock entry, every recording of it at its global place from
    0, its outputs over the longest recording's frames: the clock's lengths are the recordings', the longest first."""
    launches = _launches(monkeypatch)
    designs = _designs()
    _batch(simulator, designs, *_rows(cfg))
    count = int(designs.present.sum())
    (launch,) = launches
    assert (launch.row0, launch.count) == (0, count)
    assert launch.frames == sorted(launch.frames, reverse=True) and set(launch.frames) == set(_GRID)


@pytest.mark.gpu
def test_an_observed_recording_reduces_as_a_simulated_one(cfg, simulator, monkeypatch):
    """What inference does with an observation's recording, ``reduce_group`` on its raw trace and its drive (over the
    family's largest amplitude), with its tones, by statistics of its own, gives what the batch gave the same recording
    simulated, bit for bit: its trace, offset, log scale, numbers, mark and drive, for the first spontaneous and the
    first driven recording of each group."""
    handed, real = [], set_simulation.reduce_group

    def spy(traces, drive, tones, **given):
        handed.append((traces.clone(), drive.clone(), tones.clone(), given))
        return real(traces, drive, tones, **given)

    monkeypatch.setattr(set_simulation, "reduce_group", spy)
    designs = _designs()
    batch = _batch(simulator, designs, *_rows(cfg))
    monkeypatch.undo()
    assert len(handed) == len(batch.groups)
    alone = GraphedStatistics(_GENERIC, device="cuda")
    kinds = set()
    try:
        for (traces, drive, tones, given), group in zip(handed, batch.groups):
            spontaneous = torch.isnan(tones).flatten(1).all(dim=1)
            for i in {int(spontaneous.nonzero()[0, 0]), int((~spontaneous).nonzero()[0, 0])}:
                one = set_simulation.reduce_group(traces[i:i + 1], drive[i:i + 1], tones[i:i + 1],
                                                  kept=given["kept"][i:i + 1], rows=given["rows"][i:i + 1],
                                                  slots=given["slots"][i:i + 1],
                                                  frame_interval=given["frame_interval"], statistics=alone)
                assert one.frames == group.frames
                assert int(one.row) == int(group.row[i]) and int(one.slot) == int(group.slot[i])
                for name in _FIELDS:
                    assert torch.equal(_bits(getattr(one, name)), _bits(getattr(group, name)[i:i + 1])), name
                kinds.add(bool(torch.isnan(tones[i]).all()))
    finally:
        alone.drop()
    assert kinds == {True, False}


def test_reduce_group_refuses_recordings_a_drive_tones_and_kept_variables_that_are_not_its_inputs():
    """``reduce_group`` takes what the set call hands it, as inference will hand it an observation's recordings:
    recordings of (n, variables, frames) float32, of the columns' variables, and of one variable without columns; a
    drive of (n, entry points, frames) float32, tones of (n, 2, 2) float64 and kept variables of (n, variables) bool,
    each on the recordings' device. Recordings with no variables axis, of two variables without columns or with the
    columns of one, a drive of another precision or on another device, tones of another shape, precision or device, or
    none, and kept variables of another shape, type or device, or none, are each a ValueError saying what was wrong,
    before any number is computed."""
    n, frames, meta = 3, 64, torch.device("meta")
    traces = torch.zeros((n, 1, frames), dtype=torch.float32)
    drive = torch.zeros((n, 1, frames), dtype=torch.float32)
    tones = torch.full((n, 2, 2), math.nan, dtype=torch.float64)
    kept = torch.ones((n, 1), dtype=torch.bool)

    def statistics(_inputs):
        pytest.fail("a number was computed before the refusal")

    for given, said in (({"traces": traces[:, 0]}, "The recordings are one tensor of (n, variables, frames)"),
                        ({"traces": traces.expand(-1, 2, -1)}, "the recordings hold 2 variables"),
                        ({"traces": traces.expand(-1, 2, -1), "columns": statistic_sets.columns_of(_GENERIC, ("x",))},
                         "The columns lay out the variables ['x']; the recordings hold 2 variables"),
                        ({"drive": drive.double()}, "The drive is"), ({"drive": drive.to(meta)}, "The drive is"),
                        ({"tones": tones[:, :1]}, "The tones are"), ({"tones": tones.float()}, "The tones are"),
                        ({"tones": tones.to(meta)}, "The tones are"), ({"tones": None}, "The tones are"),
                        ({"kept": kept[:, :0]}, "The kept variables are"), ({"kept": kept.float()},
                                                                            "The kept variables are"),
                        ({"kept": kept.to(meta)}, "The kept variables are"), ({"kept": None}, "The kept variables are")):
        handed = {"traces": traces, "drive": drive, "tones": tones, "kept": kept, "columns": None, **given}
        with pytest.raises(ValueError) as caught:
            set_simulation.reduce_group(handed["traces"], handed["drive"], handed["tones"], kept=handed["kept"],
                                        rows=torch.arange(n), slots=torch.zeros(n, dtype=torch.int64),
                                        frame_interval=1.0, statistics=statistics, columns=handed["columns"])
        assert said in str(caught.value), (given, str(caught.value))


def test_normalised_writes_nothing_it_is_handed():
    """``normalised`` never writes the recordings it is handed: a float64 copy of float32 recordings, a constant one
    among them, is left as it was, and gives, bit for bit, what the float32 recordings give, which are left as they
    were too (the float32 path takes its float64 copy itself)."""
    x32 = torch.randn((4, 300), generator=torch.Generator().manual_seed(5), dtype=torch.float32) * 3 + 1
    x32[2] = 7.0
    x64 = x32.double()
    kept32, kept64 = x32.clone(), x64.clone()
    got32, got64 = set_simulation.normalised(x32), set_simulation.normalised(x64)
    assert torch.equal(_bits(x32), _bits(kept32)) and torch.equal(_bits(x64), _bits(kept64))
    for mine, theirs in zip(got32, got64):
        assert mine.dtype == theirs.dtype == torch.float32 and torch.equal(_bits(mine), _bits(theirs))
    assert not bool(got32[0][2].any())


def test_a_variable_a_recording_hides_marks_nothing_not_finite_and_a_kept_one_does():
    """A recording of x and p reduced (``reduce_group``) is finite when every variable it keeps is: a frame of p that is
    not a number, in a recording that hides p, leaves the recording finite, p's trace, offset, log scale, numbers and
    presence flag all 0 there; the same frame in a recording that keeps p, or a frame of x, kept in every recording,
    marks the recording not finite; a recording whose frames are all numbers is finite."""
    generator = torch.Generator().manual_seed(23)
    n, frames = 4, 600
    traces = torch.randn((n, 2, frames), generator=generator, dtype=torch.float64).cumsum(dim=2).float()
    traces[1, 1, 300] = math.nan        # p, hidden in recording 1
    traces[2, 1, 300] = math.nan        # p, kept in recording 2
    traces[3, 0, 300] = math.nan        # x, kept in every recording
    kept = torch.tensor([[True, True], [True, False], [True, True], [True, False]])
    columns = statistic_sets.columns_of(_GENERIC, ("x", "p"))
    group = set_simulation.reduce_group(traces, torch.zeros((n, 0, frames)),
                                        torch.full((n, 2, 2), math.nan, dtype=torch.float64), kept=kept,
                                        rows=torch.arange(n), slots=torch.zeros(n, dtype=torch.int64),
                                        frame_interval=1.0, statistics=None, columns=columns)
    assert group.finite.tolist() == [True, True, False, False]
    p = [place for place, name in enumerate(columns.names) if name.startswith("p:")]
    assert "p:presence" in [columns.names[place] for place in p]
    assert bool((group.traces[1, 1] == 0).all()) and float(group.offset[1, 1]) == float(group.log_scale[1, 1]) == 0.0
    assert bool((group.statistics[1, p] == 0).all())


def test_the_reference_amplitude_is_1_where_the_family_draws_no_amplitude():
    """The drive at each of the family's entry points is read over the largest amplitude the family draws, 6 pN for
    the development family; over 1 where it draws none: a family that draws no condition, and one whose every
    amplitude is 0, one 1 for each of its entry points."""
    family = _development().family
    assert set_simulation.reference_amplitudes(family).tolist() == [6e-12]
    assert set_simulation.reference_amplitudes(replace(family, conditions=(0, 0))).tolist() == [1.0]
    silent = {"sin": {**family.boxes["sin"], "amp": Fixed(0.0)}}
    assert set_simulation.reference_amplitudes(replace(family, boxes=silent)).tolist() == [1.0]
    two = replace(family, entry_points=("F", "G"), conditions=(0, 0))
    assert set_simulation.reference_amplitudes(two).tolist() == [1.0, 1.0]


# ── the step divisor ──────────────────────────────────────────────────────────────────────────────────────────────────
# A design of two lengths and two conditions beside a spontaneous recording, for two rows of their own time scales.
_SLOTS = [(None, 480), ("tone", 240), ("slow", 480), ("tone", 480)]
_TWO_T_SCALES = (3.73, 12.0)


def _two_conditions():
    """The development experiment with a second condition, a slower sine, beside its tone."""
    development = _development()
    slow = Condition("slow", (ComponentSpec("sin", "F", {"amp": 3e-12, "freq": 20.0, "phase": 0.0, "offset": 0.0}),))
    return replace(development, conditions=development.conditions + (slow,))


def _repeated(designs, rows: int):
    """One row of ``designs`` repeated for ``rows`` rows."""
    return replace(designs, **{name: getattr(designs, name).expand(rows, *getattr(designs, name).shape[1:]).clone()
                               for name in DESIGN_FIELDS})


def _clocks(monkeypatch) -> list:
    """A spy on the mixed-clock entry's calls: each call's kernel and clock, kept in order, the call running as it
    would."""
    real, kept = fused.simulate_mixed, []

    def simulate_mixed(kernel, **kwargs):
        kept.append(SimpleNamespace(kernel=kernel, clk=kwargs["clk"]))
        return real(kernel, **kwargs)

    monkeypatch.setattr(fused, "simulate_mixed", simulate_mixed)
    return kept


@pytest.mark.gpu
def test_a_divisor_of_one_is_the_set_call_given_none_bit_for_bit(cfg, simulator, monkeypatch):
    """A batch at a step divisor of 1 is the batch the call gives when given none, bit for bit, for a design of two
    lengths and two conditions beside a spontaneous recording at two time scales; its launch reads the same clock, every
    tensor of it the same bits and its settling the same. That clock is the one computed here apart from the call: each
    row's stride the ceiling of its frame's certified steps less a millionth of them (the frame interval over its time
    scale, read in single precision, over the fine step), the recordings the longest first, then the longer stride, then
    by row and slot, each one's step its frame's model time over its stride, and the settling the configuration's."""
    designs = _repeated(designs_of(_two_conditions(), _SLOTS), len(_TWO_T_SCALES))
    nd, rescale = _rows(cfg, _TWO_T_SCALES)
    launches = _clocks(monkeypatch)
    undivided = _batch(simulator, designs, nd, rescale)
    (first,) = launches
    launches.clear()
    _same(_batch(simulator, designs, nd, rescale, step_divisor=1), undivided)
    (second,) = launches
    for name in ("strides", "frames", "step", "t_scale"):
        assert torch.equal(_bits(getattr(second.clk, name)), _bits(getattr(first.clk, name))), name
    for name in ("n_transient", "transient_step", "dt_exp"):
        assert getattr(second.clk, name) == getattr(first.clk, name), name
    t_scales = [float(value) for value in rescale[:, cfg.rescale_idx["t_scale"]].double()]
    strides = [math.ceil((1 - 1e-6) * (cfg.dt_exp / t_scale / cfg.dt_nd_min)) for t_scale in t_scales]
    assert strides == [11, 4]
    lengths = [length for _condition, length in _SLOTS]
    order = sorted(((row, slot) for row in range(len(t_scales)) for slot in range(len(_SLOTS))),
                   key=lambda pair: (-lengths[pair[1]], -strides[pair[0]]))
    assert order == [(0, 0), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (0, 1), (1, 1)]
    assert first.clk.strides.tolist() == [strides[row] for row, _slot in order]
    assert first.clk.frames.tolist() == [lengths[slot] for _row, slot in order]
    expected_t = torch.tensor([t_scales[row] for row, _slot in order], dtype=torch.float64)
    expected_step = torch.tensor([cfg.dt_exp / t_scales[row] / strides[row] for row, _slot in order],
                                 dtype=torch.float64)
    assert torch.equal(_bits(first.clk.t_scale), _bits(expected_t))
    assert torch.equal(_bits(first.clk.step), _bits(expected_step))
    assert (first.clk.n_transient, first.clk.transient_step, first.clk.dt_exp) == \
        (cfg.steady_idx, cfg.dt_nd_min, cfg.dt_exp)


@pytest.mark.gpu
def test_a_divisor_of_two_doubles_each_stride_and_halves_each_step(cfg, simulator, monkeypatch):
    """At a step divisor of 2 each recording's stride is twice its stride at the step and its step the frame's model
    time over that stride, half its step at the step, bit for bit, the settling's steps twice as many and its step
    half; its frames and time scale are its own, and the recordings are the same, in the same order, each finite,
    their traces another's."""
    designs = _repeated(designs_of(_two_conditions(), _SLOTS), len(_TWO_T_SCALES))
    nd, rescale = _rows(cfg, _TWO_T_SCALES)
    launches = _clocks(monkeypatch)
    whole = _batch(simulator, designs, nd, rescale)
    halved = _batch(simulator, designs, nd, rescale, step_divisor=2)
    at_step, at_half = (launch.clk for launch in launches)
    assert torch.equal(at_half.strides, at_step.strides * 2) and torch.equal(at_half.frames, at_step.frames)
    assert sorted(set(at_step.strides.tolist())) == [4, 11]
    delta = cfg.dt_exp / at_step.t_scale
    torch.testing.assert_close(at_half.step, delta / at_half.strides.double(), rtol=1e-15, atol=0.0)
    assert torch.equal(_bits(at_half.step), _bits(at_step.step / 2))
    assert torch.equal(_bits(at_half.t_scale), _bits(at_step.t_scale)) and at_half.dt_exp == at_step.dt_exp
    assert (at_half.n_transient, at_half.transient_step) == (2 * at_step.n_transient, at_step.transient_step / 2)
    assert [(group.frames, group.row.tolist(), group.slot.tolist()) for group in halved.groups] == \
        [(group.frames, group.row.tolist(), group.slot.tolist()) for group in whole.groups]
    assert all(bool(group.finite.all()) for group in halved.groups)
    assert all(not torch.equal(mine.traces, theirs.traces) for mine, theirs in zip(halved.groups, whole.groups))


class _Untouched:
    """A call that must not be read: a divisor is refused before anything of the call is."""

    def __getattr__(self, name):
        pytest.fail(f"the call's {name} was read before the divisor was refused")


def test_a_bad_divisor_is_refused():
    """A step divisor that is not a whole number from 1 (0, True, 1.5, -2, "2") is a ValueError, a caller's mistake
    rather than a refusal, naming the divisor, before anything of the call is read."""
    for bad in (0, True, 1.5, -2, "2"):
        with pytest.raises(ValueError) as caught:
            set_simulation.SetSimulator.simulate(_Untouched(), torch.zeros((1, 1)), torch.zeros((1, 1)), None,
                                                 key=(0, 0), noise_key=(0, 0), rng=None, step_divisor=bad)
        said = str(caught.value)
        assert not isinstance(caught.value, Refusal) and "step divisor" in said and repr(bad) in said, said


@pytest.mark.gpu
def test_the_kernels_source_is_the_same_at_both_divisors(cfg, simulator, monkeypatch):
    """The step and the stride enter the kernel as numbers: a batch at the step and one at half of it launch the same
    kernel, its printed source one the call built when it was prepared, and the call's kernels' sources are what they
    were."""
    before = simulator.kernel_sources()
    designs = _repeated(designs_of(_two_conditions(), _SLOTS), len(_TWO_T_SCALES))
    nd, rescale = _rows(cfg, _TWO_T_SCALES)
    launches = _clocks(monkeypatch)
    _batch(simulator, designs, nd, rescale)
    _batch(simulator, designs, nd, rescale, step_divisor=2)
    at_step, at_half = launches
    assert at_half.kernel.source == at_step.kernel.source and at_step.kernel.source in before
    assert simulator.kernel_sources() == before


# ── what is refused ───────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_time_scale_too_short_for_its_stride_is_refused_as_the_guard_refuses(cfg, simulator, monkeypatch):
    """A row at a time scale near 1e-19 of the frame interval (1e-19 ms, against frames of 1 ms) would take about 4e20
    fine steps a frame on the master box, a stride past what 64-bit whole numbers hold: the batch is refused under the
    experiment as the fine-step guard refuses a recording past it, naming the steps after the first frame, the frames
    and the stride of that row's longest recording, before anything is drawn or launched."""
    launches = _launches(monkeypatch)
    designs = _designs(rows=2)
    nd, rescale = _rows(cfg, (3.73, 1e-19))
    t_scale = float(rescale[1, cfg.rescale_idx["t_scale"]])
    stride = clock.stride_for((cfg.dt_exp / t_scale) / cfg.dt_nd_min)
    frames = int(designs.frames[1][designs.present[1]].max())
    assert stride >= 2 ** 63
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(Refusal) as refused:
        simulator.simulate(nd, rescale, designs, key=fused.key_from_seed(11), noise_key=fused.key_from_seed(12),
                           rng=generator)
    said = f"{stride * (frames - 1):,} fine steps after its first frame ({frames:,} frames, {stride} fine steps apart)"
    assert refused.value.field == "experiment" and said in refused.value.message, refused.value.message
    assert launches == [] and _held(generator, held)


@pytest.mark.gpu
def test_a_batch_whose_results_do_not_fit_raises_before_anything_is_drawn(cfg, simulator, monkeypatch):
    """A batch's results are held on the card, allocated before its starts are drawn: a batch whose results the card
    cannot hold raises torch's out-of-memory error with nothing drawn from the generator and nothing launched."""
    launches = _launches(monkeypatch)
    real = torch.empty

    def empty(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB, for the test")
        return real(*args, **kwargs)

    generator = np.random.RandomState(3)
    held = generator.get_state()
    with monkeypatch.context() as short:
        short.setattr(torch, "empty", empty)
        with pytest.raises(torch.OutOfMemoryError):
            simulator.simulate(*_rows(cfg), _designs(), key=fused.key_from_seed(11),
                               noise_key=fused.key_from_seed(12), rng=generator)
    assert launches == [] and _held(generator, held)


@pytest.mark.gpu
def test_designs_of_other_variables_than_the_experiments_are_refused(cfg, simulator, monkeypatch):
    """A recording's trace lies on the experiment's variables, so designs that keep other variables, the two of the
    development experiment's twin of two variables, are a caller's mistake: a ValueError naming both, before anything
    is drawn or launched."""
    launches = _launches(monkeypatch)
    two = read_experiment(config.experiments_folder(_NAME) / "development-two.json").family
    designs = draw_designs(two, len(_T_SCALES), torch.Generator().manual_seed(7), _GRID)
    assert designs.variables == ("x", "p") and designs.entry_points == tuple(_development().family.entry_points)
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(ValueError, match=re.escape("The designs keep the variables ['x', 'p']")) as caught:
        simulator.simulate(*_rows(cfg), designs, key=fused.key_from_seed(11), noise_key=fused.key_from_seed(12),
                           rng=generator)
    assert "the experiment's are ['x']" in str(caught.value)
    assert launches == [] and _held(generator, held)


def test_an_entry_point_of_the_family_the_model_does_not_declare_is_refused(typed, cfg, monkeypatch, tmp_path):
    """Each of the family's entry points is a track of every recording's drive returned, so one the model does not
    declare is refused under the experiment, naming it and the model's own, whether or not the family draws a
    condition; and one named for a model that declares none (the small test model SPRINGTEST) is refused saying so.
    Before the card is touched."""
    monkeypatch.setattr(recordings, "card_kernel", _never)
    monkeypatch.setattr(fused, "build", _never)
    development = _development()
    for family in (development.family, replace(development.family, conditions=(0, 0))):
        with pytest.raises(Refusal) as refused:
            _simulator(typed, cfg, replace(development, family=replace(family, entry_points=("F", "G"))))
        said = f"'G', which the model '{_NAME}' does not declare: its entry points are 'F'."
        assert refused.value.field == "experiment" and said in refused.value.message, refused.value.message
    alone = replace(development, conditions=(), recordings=(Recording(None, 10.0),))
    from tests._fixtures import small_models_registered
    with small_models_registered(tmp_path, ("SPRINGTEST",)), pytest.raises(Refusal) as refused:
        _simulator(registry.get("SPRINGTEST"), cfg, alone)
    said = "names the entry point 'F', but the model 'SPRINGTEST' declares no entry point"
    assert refused.value.field == "experiment" and said in refused.value.message, refused.value.message


def test_the_simulator_refuses_a_processor(typed, cfg, monkeypatch):
    """The call runs on the card alone: a device that is not a card is a ValueError, a caller's mistake rather than a
    refusal, saying what was wrong, before the card is touched, for an experiment of one variable and of two."""
    monkeypatch.setattr(recordings, "card_kernel", _never)
    monkeypatch.setattr(fused, "build", _never)
    with pytest.raises(ValueError) as caught:
        _simulator(typed, cfg, _two(), device="cpu")
    assert not isinstance(caught.value, Refusal) and "on the card alone" in str(caught.value), str(caught.value)
    with pytest.raises(ValueError) as caught:
        _simulator(typed, cfg, device="cpu")
    assert not isinstance(caught.value, Refusal) and "on the card alone" in str(caught.value), str(caught.value)


def _spontaneous_box(models):
    """The typed 3D model's spontaneous box, with its cell put in, as the inference steps make one: it gives F's scale
    neither as f_scale nor through the bath temperature."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=8)
    made = cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master_spont.txt"), hw=hw)
    cli.load_and_validate_gt(made, str(config.cells_folder(_NAME) / "master_spont.txt"))
    return made


def test_what_the_model_the_box_or_the_units_cannot_take_is_refused_before_the_card_is_touched(models, typed, cfg,
                                                                                               monkeypatch, tmp_path):
    """Before the card is touched: a condition that drives F_y, an entry point the typed model does not declare, is
    refused under the experiment, naming the condition, the entry point and the model, and so is any condition for a
    model that declares no entry point (the small test model SPRINGTEST, whose drive is one channel per variable: the
    development experiment's tone, on F); a channel scaled by i_scale, or offset by i_offset, neither declared among the
    box's dimensional parameters, under the bounds, naming the channel and the parameter; a channel's expression that
    names the entry point F, under the experiment, naming the channel and F; units without a force unit, which cannot
    express the tone's amplitude in newtons, under the units, naming the force unit they lack, the newtons it is for and
    the units given; the family's drive on the spontaneous box, which gives F's scale neither as f_scale nor through the
    bath temperature, under the bounds; and a box whose longest time scale, 4000 ms at frames of 1 ms, would settle for
    more than N_ND_MAX steps, under the experiment, naming the frame interval and the time scale."""
    monkeypatch.setattr(recordings, "card_kernel", _never)
    monkeypatch.setattr(fused, "build", _never)
    development = _development()
    (x,) = development.channels
    push = Condition("push", (ComponentSpec("sin", "F_y", dict(development.conditions[0].components[0].settings)),))
    spontaneous = _spontaneous_box(models)
    cases = (
        ("experiment", ("'push'", "'F_y'", f"'{_NAME}'"), typed, cfg,
         replace(development, conditions=(push,), recordings=(Recording(None, 1.0), Recording("push", 1.0))), {}),
        ("bounds", ("'i'", "'i_scale'"), typed, cfg, replace(development, channels=(Channel("i", "x", "i_scale"),)),
         {}),
        ("bounds", ("'i'", "'i_offset'"), typed, cfg,
         replace(development, channels=(Channel("i", "x", "x_scale", "i_offset"),)), {}),
        ("experiment", ("'pull'", "'F'"), typed, cfg, replace(development, channels=(Channel("pull", "x + F"),)), {}),
        ("units", ("a force unit", "to express N", "'nm ms'"), typed, cfg, development, {"tokens": ("nm", "ms")}),
        ("bounds", ("'F'", "'f_scale'"), typed, spontaneous, development, {}),
        ("experiment", ("0.001 s", "4000 ms"), typed, cfg, development, {"t_scale_hi": 4000.0}),
    )
    for field, named, spec, box, experiment, given in cases:
        with pytest.raises(Refusal) as refused:
            _simulator(spec, box, experiment, **given)
        assert refused.value.field == field, (field, refused.value.message)
        assert all(word in refused.value.message for word in named), refused.value.message
    from tests._fixtures import small_models_registered
    with small_models_registered(tmp_path, ("SPRINGTEST",)), pytest.raises(Refusal) as refused:
        small = registry.get("SPRINGTEST")
        assert small.compiled.implicit_drive
        _simulator(small, cfg, replace(development, model="SPRINGTEST"))
    assert refused.value.field == "experiment"
    assert all(word in refused.value.message for word in ("'tone'", "'F'", "'SPRINGTEST'")), refused.value.message


@pytest.mark.parametrize("at", ["absent"] + [pytest.param(at, marks=pytest.mark.gpu)
                                             for at in ("memory", "build", "scan", "launch")])
def test_a_card_that_cannot_run_its_kernel_refuses_the_call_under_the_model(typed, cfg, monkeypatch, at):
    """A card that cannot run its kernel refuses the call under the model, saying why, with no processor's copy to fall
    back to, which is never built: with no card (torch finding no CUDA device, which any machine can stand in for); a
    card whose free memory cannot be read (``torch.cuda.mem_get_info`` failing, a stand-in here), rather than run
    against the small budget the planner keeps for a card it cannot read; NVRTC refusing every source, the kernels
    built earlier in the process set aside for the test; the scan of the PTX finding a line computing in double
    precision; and every launch failing, the test launch first."""
    monkeypatch.setattr(cpu_kernel, "build", _never)
    why = "refused for the test"
    if at == "absent":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        why = "CUDA"
    elif at == "memory":
        def unreadable(*args, **kwargs):
            raise RuntimeError(why)

        monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    elif at == "launch":
        def failing(kernel, **kwargs):
            raise RuntimeError(f"The kernel could not be launched: {why}")

        monkeypatch.setattr(fused, "simulate_mixed", failing)
    else:
        monkeypatch.setattr(fused, "_BUILT", {})
        monkeypatch.setattr(fused, "_LAYOUTS", {})
        if at == "scan":
            monkeypatch.setattr(nvrtc, "unexpected_double_precision",
                                lambda ptx: [f"add.f64 %fd3, %fd1, %fd2; // {why}"])
        else:
            def refuse(source, name, **kwargs):
                raise nvrtc.CompileError(f"NVRTC could not compile {name}:\n{why}", why)

            monkeypatch.setattr(nvrtc, "compile_ptx", refuse)
    with pytest.raises(Refusal) as refused:
        _simulator(typed, cfg)
    assert refused.value.field == "model"
    assert all(word in refused.value.message for word in ("card", _NAME, why)), refused.value.message
    assert refused.value.__cause__ is not None


@pytest.mark.gpu
def test_an_out_of_memory_error_preparing_the_card_is_raised_as_it_is(typed, cfg, monkeypatch, caplog):
    """An out-of-memory error says that the card is short of memory, not that it cannot run its kernel: one in the
    test launch, and one in reading the card's free memory (the driver's error, which torch raises as a plain
    RuntimeError, as such a reading fails on a card refusing service), is raised as it was raised, for the caller to
    simulate fewer rows: no refusal, no warning, the processor's copy never built, and, for the reading, nothing
    built."""
    monkeypatch.setattr(cpu_kernel, "build", _never)

    def short(kernel, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB, for the test")

    with monkeypatch.context() as launch, caplog.at_level(logging.INFO, logger="core"):
        launch.setattr(fused, "simulate_mixed", short)
        with pytest.raises(torch.OutOfMemoryError) as caught:
            _simulator(typed, cfg)
    assert not isinstance(caught.value, Refusal) and "for the test" in str(caught.value), repr(caught.value)
    reading = RuntimeError("CUDA error: out of memory, for the test")

    def unreadable(*args, **kwargs):
        raise reading

    monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    monkeypatch.setattr(fused, "build", _never)
    with caplog.at_level(logging.INFO, logger="core"), pytest.raises(RuntimeError) as caught:
        _simulator(typed, cfg)
    assert caught.value is reading and memory.is_oom(caught.value), repr(caught.value)
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert said == [], [record.getMessage() for record in said]


@pytest.mark.gpu
def test_a_constant_the_printer_refuses_is_refused_under_the_experiment(typed, cfg):
    """A recorded channel holding a constant single precision cannot hold, x times 1e39, is refused under the
    experiment, which holds the channel, the sentence naming the channel: the printer that writes the card's kernel
    refuses it before anything is compiled, and the refusal reaches the caller as the printer made it."""
    with pytest.raises(Refusal) as refused:
        _simulator(typed, cfg, replace(_development(), channels=(Channel("big", "x*1e39", "x_scale"),)))
    assert refused.value.field == "experiment" and "'big'" in refused.value.message, refused.value.message


@pytest.mark.gpu
@pytest.mark.parametrize("column", ["t_offset", "f_offset"])
def test_a_box_s_offsets_are_refused_for_a_driven_batch(typed, cfg, monkeypatch, column):
    """An experiment's drive reads neither a box's t_offset nor its f_offset, so on a box that declares either the
    column would be inferred and never read. The master box with the column among its dimensional parameters is refused
    under the bounds for a batch that drives a recording, the sentence naming the column, though a spontaneous
    recording comes first in the design, before anything is drawn or launched; and the same box simulates a batch of a
    spontaneous recording alone, which no drive reads."""
    rescale_idx = {**cfg.rescale_idx, column: len(cfg.rescale_idx)}
    sim = _simulator(typed, cfg, rescale_idx=rescale_idx)
    try:
        nd, rescale = _rows(cfg, (3.73,))
        rescale = torch.cat([rescale, torch.zeros((1, 1))], dim=1)
        launches = _launches(monkeypatch)
        generator = np.random.RandomState(3)
        held = generator.get_state()
        driven = designs_of(_development(), [(None, 240), ("tone", 240)])
        with pytest.raises(Refusal) as refused:
            sim.simulate(nd, rescale, driven, key=fused.key_from_seed(11), noise_key=fused.key_from_seed(12),
                         rng=generator)
        assert refused.value.field == "bounds", refused.value.message
        assert f"'{column}'" in refused.value.message and "experiment" in refused.value.message, refused.value.message
        assert launches == [] and _held(generator, held)
        got = _batch(sim, designs_of(_development(), [(None, 240)]), nd, rescale)
        (group,) = got.groups
        assert group.frames == 240 and bool(group.finite.all()) and len(launches) == 1
    finally:
        sim.statistics.drop()


@pytest.mark.gpu
def test_a_recording_past_the_fine_step_guard_is_refused_before_anything_is_drawn(cfg, simulator, monkeypatch):
    """At a time scale of 1e-4 ms on the master box, whose longest is 40 ms, a frame of 1 ms takes 400,000 fine steps,
    so a recording of 240 frames takes 95,600,000 after its first frame, past 2^24, and one of 480 frames 191,600,000:
    a batch whose row holds both is refused under the experiment, naming the steps of the first recording past the
    guard in the order of the places, the longest first, before anything is drawn or launched."""
    launches = _launches(monkeypatch)
    nd, rescale = _rows(cfg, (1e-4,))
    stride = clock.stride_for((cfg.dt_exp / float(rescale[0, cfg.rescale_idx["t_scale"]])) / cfg.dt_nd_min)
    assert stride == 400_000 and stride * 239 >= fused.MAX_FINE_STEPS
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(Refusal) as refused:
        simulator.simulate(nd, rescale, designs_of(_development(), [(None, 240), (None, 480)]),
                           key=fused.key_from_seed(11), noise_key=fused.key_from_seed(12), rng=generator)
    said = f"{stride * 479:,} fine steps after its first frame (480 frames, {stride} fine steps apart)"
    assert refused.value.field == "experiment" and said in refused.value.message, refused.value.message
    assert launches == [] and _held(generator, held)


# ── the starts and the reduction ──────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_each_recording_starts_at_its_own_drawn_in_the_order_of_its_place(typed, cfg, simulator, monkeypatch):
    """The starts are drawn once a batch, one a recording, from the numpy generator given (``user_prior.drawn_inits``),
    in the order of the recordings' places, and each recording is launched from its own: the batch's one launch is
    handed, place by place, the starts drawn alike from a generator seeded alike, which are not all one start."""
    kept, real = [], fused.simulate_mixed

    def simulate_mixed(kernel, **kwargs):
        kept.append(kwargs["inits"].detach().cpu())
        return real(kernel, **kwargs)

    monkeypatch.setattr(fused, "simulate_mixed", simulate_mixed)
    designs = _designs()
    nd, rescale = _rows(cfg)
    _batch(simulator, designs, nd, rescale, seed=3)
    count = int(designs.present.sum())
    want = drawn_inits(typed, count, np.random.RandomState(3))
    (launched,) = kept
    assert launched.shape == want.shape == (count, 3)
    assert torch.equal(launched, want.to(launched.dtype))
    assert len({tuple(row) for row in want.tolist()}) > 1


@pytest.mark.gpu
def test_a_constant_recording_is_marked_not_finite_and_its_neighbours_kept(typed, cfg):
    """With no measurement noise, a row recorded at an x_scale of 0, which leaves x's dynamics as they were and records
    0 at every frame: each of its recordings has a standard deviation of 0, whose log scale is minus infinity, so it is
    marked not finite, though its offset, 0, is finite; its trace reads 0 throughout. Every other recording is as it is
    in the batch where that row is recorded at its x_scale, bit for bit."""
    quiet = _simulator(typed, cfg, _development(noise=0.0))
    try:
        designs = _designs()
        nd, rescale = _rows(cfg)
        whole = _batch(quiet, designs, nd, rescale)
        flat = rescale.clone()
        flat[3, cfg.rescale_idx["x_scale"]] = 0.0
        got = _batch(quiet, designs, nd, flat)
    finally:
        quiet.statistics.drop()
    marked = 0
    for mine, theirs in zip(got.groups, whole.groups):
        bad = mine.row == 3
        assert not bool(mine.finite[bad].any()) and bool(mine.finite[~bad].all())
        assert bool((mine.log_scale[bad] == float("-inf")).all()) and bool((mine.offset[bad] == 0.0).all())
        assert not bool(mine.traces[bad].any())
        for name in _FIELDS:
            assert torch.equal(_bits(getattr(mine, name)[~bad]), _bits(getattr(theirs, name)[~bad])), name
        marked += int(bad.sum())
    assert marked == int(designs.present[3].sum()) > 0


@pytest.mark.gpu
def test_a_batch_is_one_unit_of_work_for_the_learned_cap_however_many_its_parts(typed, cfg, monkeypatch):
    """A batch is the set call's unit of work: a clean batch cut into parts of 7 recordings adds exactly one clean unit
    to the learned cap's count, not one a part, so that after an out-of-memory error the cap climbs back a step only
    after so many clean batches, and holds on a card whose free memory reads high; and the cap is left where it was."""
    sim = _simulator(typed, cfg, part_rows=7)
    try:
        monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", 2 ** 40)
        monkeypatch.setattr(memory, "_budget_clean_runs", 0)
        launches = _launches(monkeypatch)
        _batch(sim, _designs(), *_rows(cfg))
        assert len(launches) > 1, len(launches)
        assert (memory._budget_clean_runs, memory._BUDGET_CAP_ELEMENTS) == (1, 2 ** 40)
    finally:
        sim.statistics.drop()
