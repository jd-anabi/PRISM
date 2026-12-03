"""The set simulation call (core/SBI/set_simulation.py): a batch of designs, each row's recordings at their own lengths,
on the record clock of the row's own time scale and under their own drives, simulated on the card in one launch of the
fused simulator's mixed-clock entry, and each recording reduced on the card, a length at a time.

WHAT THESE LOCK DOWN, on the card, for the typed 3D model at its entrained cell's values on its master box (time scales
from 1 to 40 ms, frames of 1 ms), recording x at x_scale with a measurement noise of 0.5 nm, its development family's
designs drawn at lengths of 240 and 480 frames:
    * A batch is the same, bit for bit, however memory cuts it: whole, and in parts of 7 recordings and of 1.
    * Each recording has its own length and its row's parameters: the groups hold every recording of the designs, a
      group a length, the longest first, in the order of the recordings' global places (longest stride first, then
      row, then slot); and one row's parameters changed change that row's recordings alone.
    * The drive returned is the recording's condition's carriers at its frames, over the family's largest amplitude,
      every kind of component among them; a spontaneous recording's is zero, and so are its driven numbers; a tone
      given in hertz is read at its frequency in the cell's time unit.
    * The same keys give the same batch, other keys another, and torch's own generator is left as it was.
    * A recording that blows up is marked not finite, and its neighbours are as they would be.
    * A batch is one launch when it fits.
    * An observed recording reduced alone is reduced as a simulated one, bit for bit.
    * Two channels, and a device that is not a card, are refused before the card is touched.

Nothing here writes a file: the models are registered from their files and taken out again.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, drives, registry
from core.experiments import Box, Choice, read_experiment
from core.refusals import Refusal
from core.SBI import clock, generic_set, recordings, set_simulation, statistic_sets
from core.SBI.design_draws import designs_of, draw_designs
from core.SBI.statistics_graphs import GraphedStatistics
from core.Solvers import fused

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_GENERIC = (statistic_sets.choose("generic"),)
# The lengths a test's designs are drawn at, in frames of 1 ms.
_GRID = (240, 480)
# A row for each time scale, in ms: on the master box a frame of 1 ms then takes 11, 4, 1, 8, 2 and 11 fine steps.
_T_SCALES = (3.73, 12.0, 40.0, 5.0, 25.0, 3.73)
_FIELDS = ("traces", "drive", "statistics", "offset", "log_scale", "finite")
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


def _simulator(typed, cfg, experiment=None, **given) -> set_simulation.SetSimulator:
    """The set simulation call for the typed 3D model on the master box, reading the generic set."""
    return set_simulation.SetSimulator(typed, _development() if experiment is None else experiment,
                                       rescale_idx=cfg.rescale_idx, tokens=cfg.units_dict,
                                       t_scale_hi=cfg.t_scale_bounds[1], chosen=_GENERIC, **given)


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


def _batch(sim, designs, nd, rescale, *, seed: int = 3, key: int = 11, noise_key: int = 12):
    """A batch of ``designs`` at the rows, its starts drawn from a numpy generator seeded at ``seed``, its keys made from
    the seeds ``key`` and ``noise_key``."""
    return sim.simulate(nd, rescale, designs, key=fused.key_from_seed(key),
                        noise_key=fused.key_from_seed(noise_key), rng=np.random.RandomState(seed))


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


# ── the batch ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_batch_is_the_same_bit_for_bit_however_memory_cuts_it(typed, cfg, simulator, monkeypatch):
    """A batch is simulated in parts of consecutive global places, as many as the memory holds, each at its first
    place: whole, in parts of 7 recordings and in parts of 1, it is the same, bit for bit, with measurement noise, the
    recordings of a length cut across parts joined again in their group."""
    designs = _designs()
    nd, rescale = _rows(cfg)
    whole = _batch(simulator, designs, nd, rescale)
    count = int(designs.present.sum())
    for part_rows in (7, 1):
        cut = _simulator(typed, cfg, part_rows=part_rows)
        launches = _launches(monkeypatch)
        try:
            _same(_batch(cut, designs, nd, rescale), whole)
        finally:
            cut.statistics.drop()
        assert [launch.row0 for launch in launches] == list(range(0, count, part_rows))
        assert sum(launch.count for launch in launches) == count
        monkeypatch.undo()


@pytest.mark.gpu
def test_each_recording_has_its_own_length_and_its_rows_parameters(cfg, simulator):
    """The groups hold every recording of the designs, a group a length of the grid, the longest first; each its own
    length; and within a group the recordings in the order of their global places: by the stride of their row's time
    scale, the longest first, then by row, then by slot. Every field is on the card. One row's parameters changed (its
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
        assert group.traces.shape == (n, group.frames) and group.drive.shape == (n, 1, group.frames)
        assert group.statistics.shape == (n, width) and group.offset.shape == group.log_scale.shape == (n,)
        assert group.finite.dtype == torch.bool and bool(group.finite.all())
        assert all(getattr(group, name).device.type == "cuda" for name in ("row", "slot") + _FIELDS)

    changed = nd.clone()
    changed[2, 0] *= 1.05
    other = _batch(simulator, designs, changed, rescale)
    for mine, theirs in zip(batch.groups, other.groups):
        moved = mine.row == 2
        assert bool((mine.traces[moved] != theirs.traces[moved]).any(dim=1).all()), mine.frames
        for name in _FIELDS:
            assert torch.equal(_bits(getattr(mine, name)[~moved]), _bits(getattr(theirs, name)[~moved])), name
    assert any(bool((group.row == 2).any()) for group in batch.groups)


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


def _carriers(sim, designs, cfg, reference: float) -> list[list[tuple[str, float]]]:
    """Each driven recording of a batch of ``designs`` checked: its drive returned, times ``reference``, is the sum of
    its condition's components evaluated in the experiment's physical units at its frames' times in seconds
    (``drives.carrier``, in double precision), within 1e-6 of that sum's largest size. Each recording checked, as the
    kind and sign of each of its components."""
    batch = _batch(sim, designs, *_rows(cfg))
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
            assert bool((mine.traces != theirs.traces).any(dim=1).all()), mine.frames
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
                                                  rows=given["rows"][i:i + 1], slots=given["slots"][i:i + 1],
                                                  frame_interval=given["frame_interval"], statistics=alone)
                assert one.frames == group.frames
                assert int(one.row) == int(group.row[i]) and int(one.slot) == int(group.slot[i])
                for name in _FIELDS:
                    assert torch.equal(_bits(getattr(one, name)), _bits(getattr(group, name)[i:i + 1])), name
                kinds.add(bool(torch.isnan(tones[i]).all()))
    finally:
        alone.drop()
    assert kinds == {True, False}


# ── what is refused ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_simulator_refuses_two_channels_and_a_processor(typed, cfg, monkeypatch):
    """The call records one channel, on the card alone: an experiment of two channels, and a device that is not a
    card, are each a ValueError, a caller's mistake rather than a refusal, saying what was wrong, before the card is
    touched."""
    monkeypatch.setattr(recordings, "card_kernel", _never)
    monkeypatch.setattr(fused, "build", _never)
    development = _development()
    (channel,) = development.channels
    two = replace(development, channels=(channel, replace(channel, name="x2")))
    with pytest.raises(ValueError) as caught:
        _simulator(typed, cfg, two)
    assert not isinstance(caught.value, Refusal) and "one channel" in str(caught.value), str(caught.value)
    with pytest.raises(ValueError) as caught:
        _simulator(typed, cfg, device="cpu")
    assert not isinstance(caught.value, Refusal) and "on the card alone" in str(caught.value), str(caught.value)
