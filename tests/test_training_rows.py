"""The trainer's simulation call (core/SBI/training_rows.py): a training's rows simulated on the card by the fused
simulator, each on the clock of its own time scale, and each recording reduced on the card at once to what the trainer
reads.

WHAT THESE LOCK DOWN, on the card, for the typed 3D model at the master_spont cell's values on its box (time scales from
1 to 40 ms), recording x at x_scale for 1 s (the default experiment's recording, shortened), 1,000 frames of 1 ms:
    * A pass is the same, bit for bit, however memory cuts it, with measurement noise and without: whole, and in parts
      of 3 rows, the generic set and today's features computed in the same sub-batches, aligned to each stride's first
      row (their count made small); and with the sub-batches at their own size, a cut below one of them moves nothing
      but a set that is not batch-invariant might. Rows of another stride leave a stride's rows as they were.
    * Each row runs the clock it would run alone: each launch's stride and each row's step are those of the record
      clock of the row's own time scale (clock.frame_clock), its settling the configuration's, and its global place is
      its place among the rows ordered stably by stride, its stride taken with the others' in one tensor operation that
      gives each the stride it would take alone; a step divisor of 2 doubles every stride and the settling's steps at
      half their steps.
    * Passes under keys drawn from a training's own generator differ, and a training seeded alike repeats them, drawing
      nothing from torch's own generator; a fixed set is the same each time it is made, and its keys at a seed, drawn
      from a generator of its own salted from the seed, are not a training's first pass's at that seed.
    * The reduction is the kernel's own output reduced by hand: the rows run alone by the kernel at their global
      places, their recordings' standardised traces, offsets and log scales in double precision, and the chosen sets'
      numbers computed on them in the pass's sub-batches; the pass comes back in the caller's order; a pass's own
      recordings reduced by ``reduce_recordings`` give that pass, bit for bit; a pass that reads no statistic set
      gives no numbers and the rest as a pass that reads one; and a sub-batch's results are let go before the next is
      reduced.
    * A recording that blows up and a constant recording are marked not finite, their neighbours as they would be.
    * Before anything is spent: the card is prepared by the one function the recordings call prepares it by; a card
      that cannot build or test-launch its kernel, or whose free memory cannot be read, refuses the training under the
      model; an out-of-memory error in the test launch, or in reading the card's free memory, is an out-of-memory error;
      a recording past the fine-step guard is refused under the experiment, and so is a time scale so short that a
      frame's stride is past what 64-bit whole numbers hold; what the call cannot take is refused as the
      recordings call refuses it, or is a caller's mistake; and so is a pass's step divisor, time scale or rows that it
      cannot take, each saying what was wrong. A part holds no more on the card than its count; a part whose allocation
      fails is halved and changes no number, with measurement noise and without; a pass, however many its parts, is one
      unit of work for the learned cap, inside today's training batch too; one row that does not fit raises an
      out-of-memory error.

Nothing here writes a file: the models are registered from their files and taken out again. Every test but those that
need no card runs on it.
"""
import gc
import logging
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry
from core.experiments import Channel, Recording
from core.refusals import Refusal
from core.SBI import clock, pipeline, recordings, statistic_sets, training_rows
from core.SBI.Priors.user_prior import drawn_inits
from core.SBI.reduced import Reduced
from core.Solvers import fused, nvrtc

_NAME = "HAIRBUNDLEGATINGSPRING3D"
# The generic set without its driven numbers: the recordings here are spontaneous, and the numbers the set then gives
# are its first 47, those of the version before the driven numbers, bit for bit.
_SPONTANEOUS = tuple(group for group in statistic_sets.GENERIC.groups if group != "driven")
_GENERIC = (statistic_sets.choose("generic", _SPONTANEOUS),)
_BOTH = (statistic_sets.choose("generic", _SPONTANEOUS), statistic_sets.choose("features"))
_FIELDS = ("traces", "offset", "log_scale", "statistics", "finite", "final")
# Time scales, in ms, whose strides on the master box (its longest time scale 40 ms, a frame of 1 ms) are 1 fine step a
# frame (40), 2 (from 38 to 22), 4 (from 12 to 10.5) and 8 (from 5.2 to 5): fourteen rows at four strides.
_FOUR_STRIDES = (40.0, 40.0, 38.0, 30.0, 25.0, 22.0, 30.0, 12.0, 11.0, 10.5, 12.0, 5.0, 5.2, 5.1)
# Time scales of strides 8, 1, 11, 2, 5, 4, 20 and 2 in an order that interleaves them, every one its own.
_INTERLEAVED = (5.0, 40.0, 3.73, 30.0, 9.0, 12.0, 2.0, 25.0)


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
    """The typed 3D model's master_spont box, with its cell of the same name put in, as the inference steps make one:
    its frame interval of 1 ms is 1.0 in the cell's milliseconds, its fine step 1/40 and its settling 4,000 steps."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device("cpu"), dtype=torch.float32, batch_size=8)
    made = cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master_spont.txt"), hw=hw)
    cli.load_and_validate_gt(made, str(config.cells_folder(_NAME) / "master_spont.txt"))
    assert (made.dt_exp, made.dt_nd_min, made.steady_idx) == (1.0, 0.025, 4000)
    return made


def _experiment(noise: float = 0.0):
    """The typed 3D model's default experiment, x recorded at x_scale with a measurement noise of ``noise`` nm, its one
    spontaneous recording shortened to 1 s."""
    experiment = experiments.default_experiment(_NAME, "x")
    (channel,), (recording,) = experiment.channels, experiment.recordings
    return replace(experiment, channels=(replace(channel, noise=noise),),
                   recordings=(replace(recording, length=1.0),))


def _simulator(typed, cfg, chosen, experiment=None, device="cuda") -> training_rows.RowSimulator:
    """The trainer's call for the typed 3D model on the master_spont box, reading ``chosen``."""
    return training_rows.RowSimulator(typed, _experiment() if experiment is None else experiment, nd_idx=cfg.nd_idx,
                                      rescale_idx=cfg.rescale_idx, tokens=cfg.units_dict,
                                      t_scale_hi=cfg.t_scale_bounds[1], chosen=chosen, device=device)


@pytest.fixture(scope="module")
def generic(typed, cfg):
    """The call reading the generic set, with no measurement noise."""
    return _simulator(typed, cfg, _GENERIC)


@pytest.fixture(scope="module")
def both(typed, cfg):
    """The call reading the generic set and today's features, with no measurement noise."""
    return _simulator(typed, cfg, _BOTH)


@pytest.fixture(scope="module")
def noisy(typed, cfg):
    """The call reading the generic set and today's features, with a measurement noise of 0.5 nm."""
    return _simulator(typed, cfg, _BOTH, _experiment(noise=0.5))


def _rows(cfg, t_scales) -> tuple[torch.Tensor, torch.Tensor]:
    """A row for each time scale: the cell's non-dimensional parameters, and its x_scale with the time scale given."""
    n = len(t_scales)
    nd = cfg.params_tensor.to(torch.float32).expand(n, -1).clone()
    rescale = torch.tensor([[value for value, _limits in cfg.rescale_params.values()]],
                           dtype=torch.float32).expand(n, -1).clone()
    rescale[:, cfg.rescale_idx["t_scale"]] = torch.tensor(t_scales, dtype=torch.float32)
    return nd, rescale


def _pass(sim, nd, rescale, seed: int, **given) -> Reduced:
    """A pass of the rows under the fixed set's keys of ``seed``, its starts drawn from a numpy generator of that
    seed."""
    key, noise_key = training_rows.set_keys(seed)
    return sim.simulate(nd, rescale, key=key, noise_key=noise_key, rng=np.random.RandomState(seed), **given)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """A float32 tensor's bits, so that equal means bit for bit, a NaN equal to the same NaN; any other as it is."""
    return tensor.contiguous().view(torch.int32) if tensor.dtype == torch.float32 else tensor


def _same(got: Reduced, want: Reduced, rows=None, fields=_FIELDS) -> None:
    """``fields`` of ``got`` the same as ``want``'s, bit for bit, at ``rows`` of each when given."""
    for name in fields:
        a, b = getattr(got, name), getattr(want, name)
        if rows is not None:
            a, b = a[rows], b[rows]
        assert a.shape == b.shape and torch.equal(_bits(a), _bits(b)), name


def _launches(monkeypatch, error=None, over: int = 0) -> list:
    """A spy on the card's kernel's calls: each call's clock, the global place of its first row, its rows and its
    recordings (rows, frames), kept in order, the call running as it would; or, with ``error``, every call of more than
    ``over`` rows raising it instead, unrun and unkept."""
    real, kept = fused.simulate, []

    def simulate(kernel, **kwargs):
        rows = kwargs["params"].shape[0]
        if error is not None and rows > over:
            raise error
        result = real(kernel, **kwargs)
        kept.append(SimpleNamespace(clk=kwargs["clk"], row0=kwargs["row0"], rows=rows,
                                    recorded=result.channels[:, 0, :].clone()))
        return result

    monkeypatch.setattr(fused, "simulate", simulate)
    return kept


def _never(*args, **kwargs):
    """A stand-in that fails the test: nothing may be simulated or built before the refusal."""
    pytest.fail("a kernel was built or launched before the refusal")


def _alone(typed, cfg, nd, rescale, starts, key, noise_key, noise: float, frames: int):
    """Each row run alone by the card's kernel, as nothing in the call runs it: on the record clock of its own time
    scale (clock.frame_clock, with the configuration's frame interval, fine step and settling), from its start, at its
    global place, its place among the rows ordered stably by the stride their time scales need. Its recording (rows,
    frames) and its final state (rows, variables), in the caller's order, on the card; and the rows' places in that
    stable order, the caller's row at each."""
    kernel = fused.build(typed.compiled, [("x", "x")], corrected=True)
    t_scales = rescale[:, cfg.rescale_idx["t_scale"]]
    x_scale = cfg.rescale_idx["x_scale"]
    clocks = [clock.frame_clock(cfg.dt_exp, float(t), frames, cfg.dt_nd_min, cfg.steady_idx, config.CHUNK_LEN)
              for t in t_scales]
    order = sorted(range(len(clocks)), key=lambda row: clocks[row].stride)
    recorded, final = [None] * len(clocks), [None] * len(clocks)
    for place, row in enumerate(order):
        result = fused.simulate(kernel, params=nd[row:row + 1], inits=starts[row:row + 1], clk=clocks[row],
                                recordings_per_row=1, drive=None,
                                channel_scale=rescale[row:row + 1, x_scale:x_scale + 1],
                                channel_offset=torch.zeros((1, 1)), measurement_noise=torch.tensor([noise]), key=key,
                                noise_key=noise_key, row0=place)
        recorded[row], final[row] = result.channels[0, 0].clone(), result.final[0].clone()
    return torch.stack(recorded), torch.stack(final), order


# ── cuts, strides and clocks ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
@pytest.mark.parametrize("noise", ["quiet", "noisy"])
def test_a_set_is_the_same_bit_for_bit_however_it_is_cut(request, cfg, monkeypatch, noise):
    """Fourteen rows at four strides, reading the generic set and today's features, their statistics computed in
    sub-batches of 3 (the count made small), each aligned to its stride's first row, recorded without measurement
    noise and with 0.5 nm of it: a pass made whole, one launch a stride, and the same pass made in parts, the memory
    budget made to hold 3 rows' count and then 4 rows', are the same, bit for bit, every number of every row; for a
    part is whole sub-batches, so that 4 rows' budget makes parts of 3 rows too, never one that would put a stride's
    rows in other sub-batches, and today's features, which give a row other bits in another sub-batch, stay as they
    were. The parts are more launches, none of more than 3 rows, each at its rows' global place, at which its dynamics
    and its measurement noise are drawn. And with the sub-batches at their own size, of 256 recordings, parts of 3 rows
    cut a sub-batch in rows: the traces, offsets, log scales, the generic set's numbers, the marks and the final states
    stay the same, bit for bit, for they are computed row by row; only a set that is not batch-invariant may move
    there."""
    sim = request.getfixturevalue({"quiet": "both", "noisy": "noisy"}[noise])
    nd, rescale = _rows(cfg, _FOUR_STRIDES)
    generic_columns = len(_BOTH[0].columns)
    for sub_batch, held in ((3, 3), (3, 4), (training_rows.SUB_BATCH, 3)):
        with monkeypatch.context() as patched:
            patched.setattr(training_rows, "SUB_BATCH", sub_batch)
            launches = _launches(patched)
            whole = _pass(sim, nd, rescale, 3)
            whole_launches = len(launches)
            budget = sim._counted(held)
            patched.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: budget)
            launches.clear()
            parts = _pass(sim, nd, rescale, 3)
        assert (whole_launches, len(launches), max(launch.rows for launch in launches)) == (4, 6, 3), (sub_batch, held)
        assert bool(whole.finite.all())
        if sub_batch == 3:
            _same(parts, whole)
        else:
            _same(parts, whole, fields=("traces", "offset", "log_scale", "finite", "final"))
            generic_numbers = (parts.statistics[:, :generic_columns], whole.statistics[:, :generic_columns])
            assert torch.equal(*(_bits(numbers) for numbers in generic_numbers))


@pytest.mark.gpu
def test_rows_of_another_stride_leave_a_strides_rows_unchanged(both, cfg):
    """Four rows at a stride of 2 fine steps a frame, then the same four with three rows of longer strides, 8, 4 and
    14, after them: the four come first in the second pass's order too, at the same global places, from the same starts
    (drawn in the caller's order, theirs first), in the same sub-batch; their traces, offsets, log scales, numbers,
    marks and final states are the same, bit for bit."""
    first = (30.0, 25.0, 22.0, 35.0)
    alone = _pass(both, *_rows(cfg, first), 7)
    joined = _pass(both, *_rows(cfg, first + (5.0, 10.0, 3.0)), 7)
    assert joined.traces.shape[0] == 7 and bool(joined.finite.all())
    for name in _FIELDS:
        assert torch.equal(_bits(getattr(joined, name)[:4]), _bits(getattr(alone, name))), name


@pytest.mark.gpu
def test_each_row_runs_the_clock_it_would_run_alone(both, cfg, monkeypatch):
    """Eight rows at eight time scales, their strides interleaved in the caller's order: every launch runs one stride,
    and each row in it the record clock of its own time scale, as it would run alone (clock.frame_clock, the
    configuration's frame interval, fine step and settling): the launch's stride is the row's, and the row's step, its
    settling's steps and step, its frames and its frame interval are that clock's, bit for bit, so no row takes a
    step it does not need. Each row is launched once, at its global place, its place among the rows ordered stably by
    stride."""
    nd, rescale = _rows(cfg, _INTERLEAVED)
    launches = _launches(monkeypatch)
    _pass(both, nd, rescale, 5)
    t_scales = rescale[:, cfg.rescale_idx["t_scale"]].tolist()
    alone = [clock.frame_clock(cfg.dt_exp, t, both.frames, cfg.dt_nd_min, cfg.steady_idx, config.CHUNK_LEN)
             for t in t_scales]
    places = {t_scales[row]: place for place, row in enumerate(sorted(range(len(alone)),
                                                                       key=lambda row: alone[row].stride))}
    seen = {}
    for launch in launches:
        clk = launch.clk
        for j in range(launch.rows):
            t = float(clk.t_scale[j])
            own = alone[t_scales.index(t)]
            assert (clk.stride, float(clk.step[j]), clk.n_transient, clk.transient_step, clk.n_points, clk.dt_exp) == (
                own.stride, own.step, own.n_transient, own.transient_step, own.n_points, own.dt_exp), t
            seen[t] = launch.row0 + j
    assert seen == places and len(launches) == len({own.stride for own in alone}) == 7


@pytest.mark.gpu
def test_the_step_divisor_halves_every_fine_step(both, cfg, monkeypatch):
    """At a step divisor of 2, as the step check halves the fine step: every launch's stride is twice the row's own
    clock's, every row's step half its step, and the settling twice as many steps at half its step; the pass is finite,
    and on the finer steps its recordings are others than the pass at the row's own step."""
    nd, rescale = _rows(cfg, _INTERLEAVED)
    launches = _launches(monkeypatch)
    halved = _pass(both, nd, rescale, 5, step_divisor=2)
    t_scales = rescale[:, cfg.rescale_idx["t_scale"]].tolist()
    for launch in launches:
        clk = launch.clk
        for j in range(launch.rows):
            own = clock.frame_clock(cfg.dt_exp, float(clk.t_scale[j]), both.frames, cfg.dt_nd_min, cfg.steady_idx,
                                    config.CHUNK_LEN)
            assert (clk.stride, float(clk.step[j]), clk.n_transient, clk.transient_step) == (
                2 * own.stride, own.step / 2, 2 * own.n_transient, own.transient_step / 2)
    assert sum(launch.rows for launch in launches) == len(t_scales)
    assert bool(halved.finite.all())
    whole = _pass(both, nd, rescale, 5)
    assert not torch.equal(halved.traces, whole.traces)


def test_a_passes_strides_equal_stride_for_row_by_row():
    """A pass takes its rows' strides in one tensor operation over their ratios of a frame's model time to the fine
    step (``clock.strides_for``), and each is the stride ``clock.stride_for`` gives that ratio alone: at a whole ratio,
    a hair above it, a hair below the next, below one and far above it; whole numbers, one a row."""
    ratios = (1.0, 1.0 + 1e-9, 2.0 - 1e-9, 0.3, 1e3)
    got = clock.strides_for(torch.tensor(ratios, dtype=torch.float64))
    assert got.dtype == torch.int64 and got.shape == (len(ratios),)
    assert got.tolist() == [clock.stride_for(ratio) for ratio in ratios] == [1, 1, 2, 1, 1000]


# ── keys ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_passes_differ_and_a_seeded_training_repeats_itself(noisy, cfg):
    """A training draws each pass's dynamics key and measurement-noise key from a generator of its own, and its starts
    from a numpy generator of its own, both seeded by its seed: its two passes of the same rows differ at nearly every
    frame; a training of the same seed repeats both, bit for bit; another seed gives other passes; and torch's own
    processor generator is drawn from by none of them."""
    nd, rescale = _rows(cfg, _INTERLEAVED)

    def training(seed: int) -> list:
        generator, starts = torch.Generator().manual_seed(seed), np.random.RandomState(seed)
        passes = []
        for _pass_number in range(2):
            key, noise_key = training_rows.pass_keys(generator)
            assert key != noise_key
            passes.append(noisy.simulate(nd, rescale, key=key, noise_key=noise_key, rng=starts))
        return passes

    held = torch.get_rng_state()
    first, second = training(11)
    assert torch.equal(torch.get_rng_state(), held), "a training drew from torch's processor generator"
    assert bool(first.finite.all()) and bool(second.finite.all())
    assert (first.traces != second.traces).float().mean() > 0.99
    again = training(11)
    _same(again[0], first)
    _same(again[1], second)
    other, _ = training(12)
    assert (other.traces != first.traces).float().mean() > 0.99


def test_the_fixed_set_keys_differ_from_a_trainings_pass_keys_at_the_same_seed():
    """A fixed set's keys at a seed are drawn from a generator of its own (``fixed_generator``), salted from the seed,
    so that a fixed set and a training may share a seed: the set's keys are not the first pass's keys of a training
    whose own generator is seeded alike, and its recordings are not that pass's. They are the same at every making, and
    drawing them leaves torch's own generator as it was."""
    held = torch.get_rng_state()
    for seed in (0, 1, 7, 2 ** 31 - 1):
        keys = training_rows.set_keys(seed)
        assert keys != training_rows.pass_keys(torch.Generator().manual_seed(seed)), seed
        assert keys == training_rows.set_keys(seed) == training_rows.pass_keys(training_rows.fixed_generator(seed))
        assert isinstance(training_rows.fixed_generator(seed), torch.Generator)
    assert torch.equal(torch.get_rng_state(), held)


def test_a_fixed_set_s_seed_is_a_whole_number_torch_s_generators_take():
    """A fixed set's seed is a whole number from -2**63 to 2**64 - 1, as torch's generators take one: a seed past either
    end, a bool and a fraction are each a ValueError naming the seed given, as torch's generators refuse a bool and a
    float, and numpy's whole numbers are taken as Python's. Seeds that differ only above their lowest 32 bits are one
    seed to torch's processor generator, so they make one fixed set, as they make one training."""
    for seed in (2 ** 64, -2 ** 63 - 1, True, 1.5):
        with pytest.raises(ValueError, match="whole number") as refused:
            training_rows.fixed_generator(seed)
        assert f"got {seed!r}." in str(refused.value), refused.value
    for seed in (-2 ** 63, 2 ** 64 - 1, np.int64(5)):
        assert isinstance(training_rows.fixed_generator(seed), torch.Generator), seed
    assert training_rows.set_keys(np.int64(5)) == training_rows.set_keys(5)
    assert training_rows.set_keys(5) == training_rows.set_keys(5 + 2 ** 32) != training_rows.set_keys(6)
    assert (training_rows.pass_keys(torch.Generator().manual_seed(5))
            == training_rows.pass_keys(torch.Generator().manual_seed(5 + 2 ** 32)))


@pytest.mark.gpu
def test_a_fixed_set_is_the_same_each_time_it_is_made(noisy, cfg):
    """A fixed set takes its keys from its own seed: the same two keys each time, two different keys, other keys for
    another seed, torch's own generator untouched; and the set made twice, its starts drawn alike, is the same, bit for
    bit, every row and number."""
    held = torch.get_rng_state()
    keys = training_rows.set_keys(21)
    assert training_rows.set_keys(21) == keys and keys[0] != keys[1] and training_rows.set_keys(22) != keys
    assert torch.equal(torch.get_rng_state(), held)
    nd, rescale = _rows(cfg, _FOUR_STRIDES)
    one, two = (_pass(noisy, nd, rescale, 21) for _made in range(2))
    assert bool(one.finite.all())
    _same(one, two)


# ── the reduction ─────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_the_reduction_equals_the_kernels_own_output(noisy, typed, cfg):
    """Six rows at one stride, with a measurement noise of 0.5 nm, against the card's kernel's own output: each row run
    alone at its global place under the pass's keys, from the starts drawn as the pass draws them. Each recording
    reduced by hand in double precision (numpy: its mean, its population standard deviation, and the recording less the
    one over the other) gives the pass's offset, log scale and trace to single precision's rounding; the chosen sets'
    numbers computed on those recordings, at the frame interval in the cell's milliseconds, in one sub-batch as the pass
    computes them, are the pass's, bit for bit; and so are the final states. Every row is finite; the traces are pinned
    on the processor."""
    t_scales = (30.0, 25.0, 22.0, 35.0, 28.0, 24.0)
    nd, rescale = _rows(cfg, t_scales)
    seed = 31
    key, noise_key = training_rows.set_keys(seed)
    got = noisy.simulate(nd, rescale, key=key, noise_key=noise_key, rng=np.random.RandomState(seed))
    starts = drawn_inits(typed, len(t_scales), np.random.RandomState(seed))
    recorded, final, order = _alone(typed, cfg, nd, rescale, starts, key, noise_key, 0.5, noisy.frames)
    assert order == list(range(len(t_scales)))
    x = recorded.double().cpu().numpy()
    mean, std = x.mean(axis=1), x.std(axis=1)
    z = (x - mean[:, None]) / std[:, None]
    assert got.traces.is_pinned() and got.traces.device.type == "cpu" and got.traces.dtype == torch.float32
    torch.testing.assert_close(got.traces.double(), torch.from_numpy(z), rtol=2 ** -23, atol=1e-9)
    torch.testing.assert_close(got.offset.double(), torch.from_numpy(mean), rtol=2 ** -23, atol=0.0)
    torch.testing.assert_close(got.log_scale.double(), torch.from_numpy(np.log(std)), rtol=2 ** -23, atol=0.0)
    numbers = statistic_sets.compute(_BOTH, statistic_sets.SetInput(recorded, cfg.dt_exp)).cpu()
    assert torch.equal(_bits(got.statistics), _bits(numbers))
    assert torch.equal(_bits(got.final), _bits(final.cpu())) and bool(got.finite.all())
    assert got.statistics.shape == (6, len(_BOTH[0].columns) + len(_BOTH[1].columns))


@pytest.mark.gpu
def test_the_pass_comes_back_in_the_callers_order(generic, typed, cfg):
    """Eight rows whose strides the caller's order interleaves, which the call simulates in another order, stride by
    stride: each row of what comes back is the caller's row of the same place, bit for bit what that row gives run
    alone at its global place and reduced on its own (reduce_recordings), its recording, its numbers and its final
    state; read in the order the call simulated them, they would not be."""
    nd, rescale = _rows(cfg, _INTERLEAVED)
    seed = 9
    key, noise_key = training_rows.set_keys(seed)
    got = generic.simulate(nd, rescale, key=key, noise_key=noise_key, rng=np.random.RandomState(seed))
    starts = drawn_inits(typed, len(_INTERLEAVED), np.random.RandomState(seed))
    recorded, final, order = _alone(typed, cfg, nd, rescale, starts, key, noise_key, 0.0, generic.frames)
    assert order != list(range(len(order)))
    want = training_rows.reduce_recordings(recorded, cfg.dt_exp, _GENERIC)
    _same(got, want, fields=("traces", "offset", "log_scale", "statistics", "finite"))
    assert torch.equal(_bits(got.final), _bits(final.cpu()))
    assert not torch.equal(_bits(got.offset), _bits(want.offset[order]))


@pytest.mark.gpu
def test_the_pass_s_own_recordings_reduce_to_the_pass_bit_for_bit(both, generic, cfg, monkeypatch):
    """A caller that holds recordings reduces them as a pass reduces its own (reduce_recordings): the recordings the
    card's kernel made for a pass, gathered from its launches into the caller's order, give that pass's traces,
    offsets, log scales, numbers and marks bit for bit, and no final states, (rows, 0). For six rows at one stride with
    the generic set and today's features, one sub-batch in both; and for eight rows of interleaved strides with the
    generic set, which is the same in any sub-batch."""
    for sim, t_scales, seed in ((both, (30.0, 25.0, 22.0, 35.0, 28.0, 24.0), 13), (generic, _INTERLEAVED, 17)):
        nd, rescale = _rows(cfg, t_scales)
        with monkeypatch.context() as spied:
            launches = _launches(spied)
            got = _pass(sim, nd, rescale, seed)
        alone = [clock.frame_clock(cfg.dt_exp, t, sim.frames, cfg.dt_nd_min, cfg.steady_idx, config.CHUNK_LEN).stride
                 for t in rescale[:, cfg.rescale_idx["t_scale"]].tolist()]
        order = sorted(range(len(alone)), key=lambda row: alone[row])
        in_order = torch.cat([launch.recorded for launch in launches])
        recorded = torch.empty_like(in_order)
        recorded[torch.tensor(order, device=in_order.device)] = in_order
        reduced = training_rows.reduce_recordings(recorded, cfg.dt_exp, sim.chosen)
        _same(reduced, got, fields=("traces", "offset", "log_scale", "statistics", "finite"))
        assert reduced.final.shape == (len(t_scales), 0) and reduced.traces.is_pinned()


@pytest.mark.gpu
def test_a_pass_that_reads_no_statistic_set_gives_no_numbers_and_the_same_rest(generic, typed, cfg):
    """A training that reads no statistic set, its learned part alone, reads no numbers: a pass of eight rows at
    interleaved strides gives statistics of (rows, 0), every row finite, and the traces, offsets, log scales, marks
    and final states the pass of the same rows reading the generic set gives, bit for bit; and so does
    reduce_recordings with nothing chosen. A lone set chosen, not in a tuple, is read as one."""
    nothing = _simulator(typed, cfg, ())
    assert nothing.chosen == () and _simulator(typed, cfg, _GENERIC[0]).chosen == _GENERIC
    nd, rescale = _rows(cfg, _INTERLEAVED)
    bare, read = _pass(nothing, nd, rescale, 6), _pass(generic, nd, rescale, 6)
    assert bare.statistics.shape == (len(_INTERLEAVED), 0) and bool(bare.finite.all())
    _same(bare, read, fields=("traces", "offset", "log_scale", "finite", "final"))
    reduced = training_rows.reduce_recordings(torch.randn(5, 1000, generator=torch.Generator().manual_seed(1)),
                                              cfg.dt_exp, ())
    assert reduced.statistics.shape == (5, 0) and reduced.finite.tolist() == [True] * 5


def test_a_sub_batch_is_let_go_before_the_next_is_reduced(monkeypatch):
    """The reduction takes a sub-batch at a time, and lets the last one's results go before it reduces the next: in a
    pass they are on the card, and the part's count holds the reduction's working memory of one sub-batch, not that and
    the last one's results beside it. Six recordings in sub-batches of 2 (the count made small), on the processor: no
    result of a sub-batch is held when the next is reduced."""
    monkeypatch.setattr(training_rows, "SUB_BATCH", 2)
    real, held = training_rows._reduced_rows, []

    def reduced_rows(x, frame_interval, chosen):
        gc.collect()
        assert all(ref() is None for refs in held for ref in refs), "the last sub-batch's results were still held"
        out = real(x, frame_interval, chosen)
        held.append([weakref.ref(part) for part in out])
        return out

    monkeypatch.setattr(training_rows, "_reduced_rows", reduced_rows)
    recorded = torch.randn(6, 1000, generator=torch.Generator().manual_seed(2))
    reduced = training_rows.reduce_recordings(recorded, 1.0, _GENERIC, device="cpu")
    assert len(held) == 3 and bool(reduced.finite.all())


# ── what is not finite ────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_recording_that_blows_up_is_marked_not_finite(both, cfg):
    """Six rows at one stride, the third at a time constant tau of 1e-4, where the step is 250 times the gating's own
    time and the explicit step diverges: its recording is not a number at any frame. It is marked not finite: its offset
    and log scale not finite, its numbers not a number, its trace 0 throughout. Its neighbours, in its sub-batch, are
    bit for bit what they are in the pass where it does not blow up, every field; and that pass is finite throughout."""
    t_scales = (30.0, 25.0, 22.0, 35.0, 28.0, 24.0)
    nd, rescale = _rows(cfg, t_scales)
    blown_nd = nd.clone()
    blown_nd[2, cfg.nd_idx["tau"]] = 1e-4
    sane = _pass(both, nd, rescale, 41)
    blown = _pass(both, blown_nd, rescale, 41)
    assert bool(sane.finite.all())
    assert blown.finite.tolist() == [True, True, False, True, True, True]
    assert not bool(torch.isfinite(blown.offset[2])) and not bool(torch.isfinite(blown.log_scale[2]))
    assert bool(torch.isnan(blown.statistics[2]).all()) and not bool(blown.traces[2].any())
    _same(blown, sane, rows=[0, 1, 3, 4, 5])


@pytest.mark.gpu
def test_a_constant_recording_is_marked_not_finite(both, cfg):
    """Six rows at one stride, the fourth recorded at an x_scale of 0, which leaves x's dynamics as they were and
    records 0 at every frame: a standard deviation of 0, whose log scale is minus infinity, so the row is marked not
    finite, though its offset, 0, and its numbers (the sets read a constant recording's 0/0 as 0) are finite; its trace
    reads 0 throughout. Its neighbours are bit for bit what they are in the pass where it is recorded at its x_scale."""
    t_scales = (30.0, 25.0, 22.0, 35.0, 28.0, 24.0)
    nd, rescale = _rows(cfg, t_scales)
    flat = rescale.clone()
    flat[3, cfg.rescale_idx["x_scale"]] = 0.0
    sane = _pass(both, nd, rescale, 43)
    constant = _pass(both, nd, flat, 43)
    assert bool(sane.finite.all())
    assert constant.finite.tolist() == [True, True, True, False, True, True]
    assert float(constant.log_scale[3]) == float("-inf") and float(constant.offset[3]) == 0.0
    assert not bool(constant.traces[3].any()) and bool(torch.isfinite(constant.statistics[3, :47]).all())
    _same(constant, sane, rows=[0, 1, 2, 4, 5])


# ── before anything is spent ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("at", ["absent", pytest.param("memory", marks=pytest.mark.gpu),
                                pytest.param("build", marks=pytest.mark.gpu),
                                pytest.param("launch", marks=pytest.mark.gpu)])
def test_a_card_that_cannot_build_its_kernel_refuses_the_training(typed, cfg, monkeypatch, at):
    """The trainer's call has no fallback: a card that cannot run its kernel refuses the training before it starts,
    under the model, the sentence naming the card's kernel and why: with no card; with a card whose free memory cannot
    be read; with a kernel that cannot be built (NVRTC refusing it, here a stand-in for fused.build); and with a kernel
    whose test launch fails. Nothing is simulated before, and the processor's copy is never built."""
    why = "refused for the test"
    from core.Solvers import cpu_kernel
    monkeypatch.setattr(cpu_kernel, "build", _never)
    monkeypatch.setattr(fused, "simulate", _never)
    if at == "absent":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        why = "CUDA"
    elif at == "memory":
        def unreadable(*args, **kwargs):
            raise RuntimeError(f"the free memory could not be read, {why}")
        monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    elif at == "build":
        def refused(*args, **kwargs):
            raise nvrtc.CompileError(f"NVRTC could not compile prism_simulate:\n{why}", why)
        monkeypatch.setattr(fused, "build", refused)
    else:
        def fails(kernel, **kwargs):
            raise RuntimeError(f"The kernel could not be launched: {why}")
        monkeypatch.setattr(fused, "simulate", fails)
    with pytest.raises(Refusal) as refused_training:
        _simulator(typed, cfg, _GENERIC)
    assert refused_training.value.field == "model"
    assert all(word in refused_training.value.message for word in ("card", why)), refused_training.value.message


@pytest.mark.gpu
def test_an_out_of_memory_error_in_the_test_launch_is_an_out_of_memory_error(typed, cfg, monkeypatch):
    """A card short of memory is not a card that cannot run its kernel: an out-of-memory error in the kernel's test
    launch reaches the caller as an out-of-memory error, never as a refusal of the training."""
    def short(kernel, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB, for the test")

    monkeypatch.setattr(fused, "simulate", short)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        _simulator(typed, cfg, _GENERIC)
    assert not isinstance(caught.value, Refusal) and "for the test" in str(caught.value)


@pytest.mark.gpu
def test_an_out_of_memory_error_reading_the_card_s_memory_is_an_out_of_memory_error(typed, cfg, monkeypatch):
    """A reading of the card's free memory that fails for want of memory, as such a reading fails on a card refusing
    service (the driver's error, which torch raises as a plain RuntimeError), says that the card is short of memory, not
    that it cannot run its kernel: it reaches the caller as it was raised, never as a refusal of the training, and
    nothing is built."""
    short = RuntimeError("CUDA error: out of memory, for the test")

    def unreadable(*args, **kwargs):
        raise short

    monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    monkeypatch.setattr(fused, "build", _never)
    with pytest.raises(RuntimeError) as caught:
        _simulator(typed, cfg, _GENERIC)
    assert caught.value is short and pipeline._is_oom(caught.value), repr(caught.value)


@pytest.mark.gpu
def test_a_recording_past_the_fine_step_guard_is_refused_before_anything_is_spent(generic, cfg, monkeypatch):
    """A row at a time scale of 0.002 ms takes 20,000 fine steps a frame on the master box, 19,980,000 after the first
    of 1,000 frames, past 2^24; one at 0.004 ms takes 10,000, within it, and twice as many, past it, at a step divisor
    of 2. Each pass is refused under the experiment before anything is spent: nothing launched, no start drawn."""
    monkeypatch.setattr(fused, "simulate", _never)
    for t_scales, divisor, steps in (((3.73, 0.002), 1, "19,980,000"), ((3.73, 0.004), 2, "19,980,000")):
        nd, rescale = _rows(cfg, t_scales)
        generator = np.random.RandomState(3)
        held = generator.get_state()
        with pytest.raises(Refusal) as refused:
            key, noise_key = training_rows.set_keys(1)
            generic.simulate(nd, rescale, key=key, noise_key=noise_key, rng=generator, step_divisor=divisor)
        assert refused.value.field == "experiment" and steps in refused.value.message, refused.value.message
        now = generator.get_state()
        assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"


@pytest.mark.gpu
def test_a_time_scale_too_short_for_its_stride_is_refused_as_the_guard_refuses(generic, cfg, monkeypatch):
    """A row at a time scale near 1e-19 of the frame interval (1e-19 ms, against frames of 1 ms) would take about 4e20
    fine steps a frame on the master box, a stride past what 64-bit whole numbers hold: the pass is refused under the
    experiment as the fine-step guard refuses a recording past it, naming the row's steps after its first frame, its
    frames and its stride, before anything is drawn or launched; at a step divisor of 2 the stride named is twice."""
    monkeypatch.setattr(fused, "simulate", _never)
    nd, rescale = _rows(cfg, (3.73, 1e-19))
    t_scale = float(rescale[1, cfg.rescale_idx["t_scale"]])
    for divisor in (1, 2):
        stride = clock.stride_for((cfg.dt_exp / t_scale) / cfg.dt_nd_min) * divisor
        assert stride >= 2 ** 63
        generator = np.random.RandomState(3)
        held = generator.get_state()
        with pytest.raises(Refusal) as refused:
            key, noise_key = training_rows.set_keys(1)
            generic.simulate(nd, rescale, key=key, noise_key=noise_key, rng=generator, step_divisor=divisor)
        frames = generic.frames
        said = (f"{stride * (frames - 1):,} fine steps after its first frame ({frames:,} frames, {stride} fine steps "
                f"apart)")
        assert refused.value.field == "experiment" and said in refused.value.message, refused.value.message
        now = generator.get_state()
        assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"


@pytest.mark.gpu
def test_simulate_refuses_a_bad_step_divisor_time_scale_and_row_shape(generic, cfg, monkeypatch):
    """A pass's caller's mistakes are ValueErrors, no refusals, each saying what was wrong, before anything is drawn or
    launched: a step divisor that is not a whole number from 1 (0, True, 1.5); a time scale that is not a finite
    number above 0 (0, NaN); and parameters whose rows do not match."""
    monkeypatch.setattr(fused, "simulate", _never)
    nd, rescale = _rows(cfg, (30.0, 25.0))
    divisor = "The step divisor is a whole number, 1 or more; got "
    mistakes = [({"step_divisor": given}, nd, rescale, f"{divisor}{given!r}.") for given in (0, True, 1.5)]
    for bad in (0.0, float("nan")):
        spoiled = rescale.clone()
        spoiled[1, cfg.rescale_idx["t_scale"]] = bad
        mistakes.append(({}, nd, spoiled, "Each row's time scale is a finite number above 0; got "))
    mistakes.append(({}, nd[:1], rescale, "The parameters are (rows, n_nd) and (rows, n_rescale)"))
    key, noise_key = training_rows.set_keys(1)
    for given, nd_given, rescale_given, said in mistakes:
        generator = np.random.RandomState(3)
        held = generator.get_state()
        with pytest.raises(ValueError) as mistake:
            generic.simulate(nd_given, rescale_given, key=key, noise_key=noise_key, rng=generator, **given)
        assert not isinstance(mistake.value, Refusal) and said in str(mistake.value), (given, str(mistake.value))
        now = generator.get_state()
        assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the mistake was said"


def test_the_row_maker_and_the_recordings_call_prepare_the_card_by_one_function(typed, cfg, monkeypatch):
    """The card is prepared, its kernel built and test-launched, by one function (``recordings.card_kernel``), which the
    trainer's call and the recordings call both reach for the same model, channels and measurement noise: a stand-in
    for it, which says it was called and stops there, is called by each, and nothing else builds a kernel."""
    called = []

    class Prepared(Exception):
        """The stand-in's sign that it, and nothing after it, prepared the card."""

    def card_kernel(compiled, model, channels, noise, device, **rest):
        called.append((compiled, model, list(channels), noise.tolist(), torch.device(device).type))
        raise Prepared

    from core.Solvers import cpu_kernel
    for module, name in ((fused, "build"), (fused, "simulate"), (cpu_kernel, "build"), (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)
    monkeypatch.setattr(recordings, "card_kernel", card_kernel)
    nd, rescale = _rows(cfg, (30.0, 25.0))
    with pytest.raises(Prepared):
        _simulator(typed, cfg, _GENERIC)
    with pytest.raises(Prepared):
        recordings.simulate_recordings(typed, _experiment(), nd, cfg.nd_idx, rescale, cfg.rescale_idx,
                                       tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], engine="card",
                                       fallback=False)
    assert called == [(typed.compiled, _NAME, [("x", "x")], [0.0], "cuda"),
                      (typed.compiled, _NAME, [("x", "x")], [0.0], "cpu")], called


def test_what_the_call_cannot_take_is_refused_as_the_recordings_call_refuses_it(typed, cfg, monkeypatch):
    """Before the card is touched: an experiment of two recordings, of a driven recording or of two channels is a
    caller's mistake, a ValueError, the trainer's call simulating exactly one spontaneous recording of one channel; so
    are a model that is not one of one's own and a device that is not a card. And what the recordings call refuses for
    the same experiment and box is refused here as there: a channel scaled by a parameter the box does not declare,
    under the bounds."""
    monkeypatch.setattr(torch.cuda, "is_available", _never)
    monkeypatch.setattr(fused, "build", _never)
    default = _experiment()
    (channel,), (recording,) = default.channels, default.recordings
    tone = experiments.Condition("tone", (experiments.ComponentSpec("sin", "F", {"amp": 1e-12, "freq": 10.0,
                                                                                 "phase": 0.0, "offset": 0.0}),))
    for experiment in (replace(default, recordings=(recording, recording)),
                       replace(default, conditions=(tone,), recordings=(Recording("tone", 1.0),)),
                       replace(default, channels=(channel, replace(channel, name="again")))):
        with pytest.raises(ValueError) as mistake:
            _simulator(typed, cfg, _GENERIC, experiment)
        assert not isinstance(mistake.value, Refusal), experiment
    with pytest.raises(ValueError) as mistake:
        _simulator(SimpleNamespace(name="NADROWSKI", is_user_model=False, compiled=None), cfg, _GENERIC)
    assert not isinstance(mistake.value, Refusal)
    with pytest.raises(ValueError) as mistake:
        _simulator(typed, cfg, _GENERIC, device="cpu")
    assert not isinstance(mistake.value, Refusal)
    with pytest.raises(Refusal) as refused:
        _simulator(typed, cfg, _GENERIC, replace(default, channels=(Channel("x", "x", "x_unit"),)))
    assert refused.value.field == "bounds" and "'x_unit'" in refused.value.message, refused.value.message


# ── memory ────────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("noise", ["quiet", "noisy"])
@pytest.mark.parametrize("at", ["kernel", "reduction"])
@pytest.mark.gpu
def test_a_part_whose_allocation_fails_is_halved_and_changes_no_number(request, cfg, monkeypatch, caplog, at, noise):
    """Sixteen rows, four of them at the first stride, reading the generic set and today's features in sub-batches of
    3, recorded without measurement noise and with 0.5 nm of it: an allocation that fails partway through a pass, in the
    kernel's outputs for a launch of more than 3 rows or once in the reduction of the first sub-batch, halves its part
    in whole sub-batches and runs the halves again, each at its rows' global place, with one warning record for each
    halving, the learned cap told the part that did not fit. The pass is the same, bit for bit, every number of every
    row, as the pass made with nothing failing. And a pass that completes is one clean unit of work for the cap, as a
    training batch is today's: the pass that brings the count of clean units to its mark raises the cap a step."""
    both = request.getfixturevalue({"quiet": "both", "noisy": "noisy"}[noise])
    t_scales = (40.0, 40.0, 40.0, 40.0) + _FOUR_STRIDES[2:]
    nd, rescale = _rows(cfg, t_scales)
    monkeypatch.setattr(training_rows, "SUB_BATCH", 3)
    monkeypatch.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: 2 ** 31)
    want = _pass(both, nd, rescale, 23)
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", pipeline._budget_clean_runs)
    short = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB, for the test")
    with monkeypatch.context() as failing:
        if at == "kernel":
            launches = _launches(failing, short, over=3)
        else:
            real, calls = statistic_sets.compute, []

            def compute(chosen, inputs):
                calls.append(inputs.traces.shape[0])
                if len(calls) == 1:
                    raise short
                return real(chosen, inputs)

            failing.setattr(statistic_sets, "compute", compute)
        with caplog.at_level(logging.INFO, logger="core"):
            got = _pass(both, nd, rescale, 23)
    _same(got, want)
    said = [record for record in caplog.records if record.name == "core.SBI.training_rows"]
    assert said and all(record.levelno == logging.WARNING for record in said), [r.getMessage() for r in said]
    if at == "kernel":
        assert max(launch.rows for launch in launches) == 3 and len(said) == 3, (len(said), launches)
    else:
        assert len(said) == 1 and calls[0] == 3, calls
    cap = pipeline._BUDGET_CAP_ELEMENTS
    assert cap is not None
    monkeypatch.setattr(pipeline, "_budget_clean_runs", pipeline._BUDGET_RECOVER_AFTER - 1)
    _pass(both, nd, rescale, 23)
    raised = pipeline._BUDGET_CAP_ELEMENTS
    assert raised == int(cap * pipeline._BUDGET_RECOVER_STEP), (cap, raised)


@pytest.mark.gpu
def test_a_pass_is_one_unit_of_work_for_the_learned_cap_however_many_its_parts(both, cfg, monkeypatch):
    """A pass is the trainer's unit of work, as a training batch is today's: a clean pass of fourteen rows in six
    parts (the budget made to hold 3 rows' count) adds exactly one clean unit to the learned cap's count, not one a
    part, so that after an out-of-memory error the cap climbs back as slowly as today's training lets it, a step after
    so many clean passes, and holds on a card whose free memory reads high; and the cap is left where it was."""
    nd, rescale = _rows(cfg, _FOUR_STRIDES)
    three = both._counted(3)
    monkeypatch.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: three)
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", 2 ** 40)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", 0)
    launches = _launches(monkeypatch)
    _pass(both, nd, rescale, 3)
    assert len(launches) == 6, len(launches)
    assert (pipeline._budget_clean_runs, pipeline._BUDGET_CAP_ELEMENTS) == (1, 2 ** 40)


@pytest.mark.gpu
def test_a_pass_inside_a_training_batch_still_notes_its_peak(both, cfg, monkeypatch):
    """Today's training tags each of its training batches, and inside one the learned cap counts the batch alone as a
    unit of work, not the steps inside it. A pass is a unit of work of its own, as a training batch is: run while such a
    tag is set, it still adds one clean unit to the cap's count, and leaves the cap where it was."""
    nd, rescale = _rows(cfg, (30.0, 25.0, 22.0, 35.0))
    monkeypatch.setattr(pipeline, "_BATCH_TAG", "training batch 3/10, for the test")
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", 2 ** 40)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", 0)
    _pass(both, nd, rescale, 3)
    assert (pipeline._budget_clean_runs, pipeline._BUDGET_CAP_ELEMENTS) == (1, 2 ** 40)


@pytest.mark.gpu
def test_a_part_holds_no_more_on_the_card_than_its_count(both, cfg, monkeypatch):
    """A part's count is its kernel's own (its outputs, starts and final states, fused.peak_elements), its recordings
    copied out of the frame-major output, and the reduction's working memory measured at preparation, a fixed part and
    a share for each recording of its sub-batch. Nineteen rows at one stride in parts of 8 rows (the budget made to hold
    8 rows' count), reading the generic set and today's features: what the pass allocates on the card at its peak, above
    what was held before it (torch.cuda.max_memory_allocated), the pass run once before so that what its first run
    builds is built, passes the kernel's own count of a part, the reduction holding more than the kernel, and stays
    within the part's count."""
    rows, frames = 8, both.frames
    kernel_count = fused.peak_elements(rows, 1, 1, 1, frames, 3)
    count = both._counted(rows)
    assert count == kernel_count + rows * frames + both._fixed + rows * both._share
    monkeypatch.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: count)
    nd, rescale = _rows(cfg, tuple(21.0 + step for step in range(19)))
    card = torch.device("cuda", torch.cuda.current_device())
    _pass(both, nd, rescale, 4)
    torch.cuda.synchronize(card)
    torch.cuda.reset_peak_memory_stats(card)
    before = torch.cuda.memory_allocated(card)
    got = _pass(both, nd, rescale, 4)
    torch.cuda.synchronize(card)
    peak = torch.cuda.max_memory_allocated(card) - before
    assert bool(got.finite.all())
    assert 4 * kernel_count < peak <= 4 * count, (kernel_count, peak // 4, count)


@pytest.mark.gpu
def test_one_row_that_does_not_fit_raises_out_of_memory(generic, cfg, monkeypatch):
    """One row that does not fit raises an out-of-memory error, never a refusal: a budget one element short of one
    row's count (its kernel's outputs, its recording copied out of them and the statistics' working memory) raises it
    before anything is launched; and an allocation that keeps failing halves the part down to one row and raises it
    there, an out-of-memory error whatever form the card's failure took."""
    nd, rescale = _rows(cfg, (30.0, 25.0, 22.0, 35.0))
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", pipeline._budget_clean_runs)
    with monkeypatch.context() as small:
        one_row = generic._counted(1)
        small.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: one_row - 1)
        launches = _launches(small)
        with pytest.raises(torch.OutOfMemoryError) as caught:
            _pass(generic, nd, rescale, 2)
        assert launches == [] and f"{one_row:,}" in str(caught.value), str(caught.value)
    monkeypatch.setattr(training_rows, "SUB_BATCH", 2)
    _launches(monkeypatch, RuntimeError("CUDA error: out of memory, for the test"))
    with pytest.raises(torch.OutOfMemoryError) as caught:
        _pass(generic, nd, rescale, 2)
    assert not isinstance(caught.value, Refusal)
