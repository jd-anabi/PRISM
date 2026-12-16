"""The record clock (core/SBI/clock.py): how a simulated cell is put on a recording's frames. The stride and the
recorded step at every time scale, and the strides of many ratios at once within what 64-bit whole numbers hold; a
clock with a step per row, and its every fine step divided once by a step divisor;
the transient at the step the prior's screen certified; and the drive's time counted from
the first kept frame."""
import dataclasses
import inspect
import math

import numpy as np
import pytest
import torch

from core import forcing
from core.Helpers import helpers
from core.SBI import clock

# the built-in box: frames 1 ms apart, t_scale up to 40 ms, so dt_nd_min = 0.025 and the transient 4000 steps
DT_EXP, DT_MIN, STEADY = 1.0, 0.025, 4000


def _clk(t_scale, n_points=10000, **kw):
    return clock.frame_clock(DT_EXP, t_scale, n_points, DT_MIN, STEADY, **kw)


def test_the_stride_and_the_recorded_step_at_every_time_scale():
    """The stride is ceil((1 - 1e-6) r), r = Delta / dt_nd_min = 40 / t_scale: the smallest whole number of
    steps per frame whose step is no coarser than the certified one, never the nearest (which would make the step
    up to half again coarser). A 10-s record's fine steps follow: the transient's 4000 plus the stride per frame."""
    table = {3.0: (14, 0.02381, 144), 3.73: (11, 0.02437, 114), 6.0: (7, 0.02381, 74), 7.215: (6, 0.0231, 64),
             12.0: (4, 0.02083, 44), 13.9: (3, 0.02398, 34), 16.0: (3, 0.02083, 34), 22.0: (2, 0.02273, 24),
             25.0: (2, 0.02, 24), 27.0: (2, 0.01852, 24), 30.0: (2, 0.01667, 24), 37.13: (2, 0.01347, 24)}
    for ts, (s, h, k_steps) in table.items():
        c = _clk(ts)
        assert (c.stride, round(c.step, 5), c.n_fine) == (s, h, k_steps * 1000), (ts, c.stride, c.step, c.n_fine)
    for ts, s in ((1.0, 40), (2.0, 20), (5.0, 8), (40.0, 1)):       # a whole r: the certified step exactly
        c = _clk(ts)
        assert c.stride == s and c.step == DT_MIN, (ts, c.stride, c.step)
    # the factor below 1 absorbs a float32 time scale on a whole r: one float32 step below 5 ms is still 8
    assert _clk(float(np.nextafter(np.float32(5.0), np.float32(0.0)))).stride == 8


def test_the_recorded_step_is_never_coarser_than_the_certified_one():
    """Over 10,000 time scales of the box, dt_nd_min / 2 < h <= dt_nd_min (to one part in a million); above the
    box's top (r < 1, where an arm of a central difference may reach) the stride is 1 and the step is the frame
    itself, finer still."""
    g = torch.Generator().manual_seed(17)
    ts = torch.exp(torch.rand(10000, generator=g, dtype=torch.float64) * math.log(40.0))
    for t in ts.tolist():
        h = _clk(t).step
        assert DT_MIN / 2 < h <= DT_MIN * (1 + 1e-6), (t, h)
    c = _clk(40.12)
    assert c.stride == 1 and c.step == DT_EXP / 40.12 < DT_MIN


def test_the_transient_runs_at_the_certified_step_and_the_drive_starts_at_the_first_frame():
    """The transient runs steady_idx steps at exactly dt_nd_min; the step switches to
    Delta / s at the first kept frame, which is the transient's end. The drive's time is 0 exactly there, negative
    through the transient (from the transient's own step), and one frame per stride after it."""
    for ts in (3.73, 13.9, 30.0):
        c = _clk(ts, n_points=25000)
        assert (c.n_transient, c.transient_step, c.n_fine) == (STEADY, DT_MIN, STEADY + c.stride * c.n_points)
        t = c.drive_times(dtype=torch.float64)
        assert t.shape == (c.n_fine,) and float(t[STEADY]) == 0.0
        assert torch.allclose(t[1:STEADY + 1] - t[:STEADY], torch.full((STEADY,), DT_MIN * ts, dtype=torch.float64))
        assert torch.allclose(t[STEADY + 1:] - t[STEADY:-1],
                              torch.full((c.n_fine - 1 - STEADY,), DT_EXP / c.stride, dtype=torch.float64))
        frames = c.frames(t[STEADY:].unsqueeze(0))[0]
        assert torch.allclose(frames, torch.arange(c.n_points, dtype=torch.float64) * DT_EXP, rtol=0, atol=1e-9)


def test_a_clock_with_a_step_per_row_shares_one_stride():
    """A predictive-check bin's rows, or a central difference's arms, sit at their own time scales: one stride,
    from the smallest, and a step per row, all at or below the certified one; the drive's recorded part is the
    same for every row, its transient part each row's own."""
    ts = torch.tensor([3.73, 5.0, 12.0, 39.0], dtype=torch.float64)
    c = clock.rows_clock(DT_EXP, ts, 300, DT_MIN, STEADY)
    assert c.per_row and c.stride == 11
    assert torch.allclose(c.step, (DT_EXP / ts) / 11) and bool((c.step <= DT_MIN * (1 + 1e-6)).all())
    t = c.drive_times(dtype=torch.float64)
    assert t.shape == (4, c.n_fine) and bool((t[:, STEADY] == 0).all())
    assert torch.equal(t[0, STEADY:], t[3, STEADY:])
    assert torch.allclose(t[:, 0], -STEADY * DT_MIN * ts)


def test_a_divided_clock_equals_one_built_at_the_divided_step():
    """A step divisor puts every fine step of a clock with a step per row at its step over the divisor, each taken in
    one division: at 2 (the step check's halving) and at 3, the stride is the divisor times the clock's own, each row's
    step its frame's model time over that stride, bit for bit (not the clock's own step divided again, two roundings),
    and the settling the divisor times as many steps at the certified step over the divisor; the frames, the frame
    interval and the time scales are the clock's own. At 1 it is the clock as it was, bit for bit."""
    ts = torch.tensor([3.73, 5.0, 7.215, 12.0, 39.0], dtype=torch.float64)
    delta = DT_EXP / ts
    s = clock.stride_for(float(delta.max()) / DT_MIN)
    plain = clock.rows_clock(DT_EXP, ts, 300, DT_MIN, STEADY)
    assert plain.stride == s == 11 and torch.equal(plain.step, delta / s)
    for divisor in (1, 2, 3):
        c = clock.rows_clock(DT_EXP, ts, 300, DT_MIN, STEADY, step_divisor=divisor)
        assert c.stride == divisor * s and torch.equal(c.step, delta / (s * divisor)), divisor
        assert (c.n_transient, c.transient_step) == (divisor * STEADY, DT_MIN / divisor), divisor
        assert (c.n_points, c.dt_exp) == (300, DT_EXP) and torch.equal(c.t_scale, ts)
    one = clock.rows_clock(DT_EXP, ts, 300, DT_MIN, STEADY, step_divisor=1)
    assert (one.stride, one.n_transient, one.transient_step) == (plain.stride, plain.n_transient, plain.transient_step)
    assert torch.equal(one.step, plain.step)


def test_a_frame_clock_takes_no_segment_length():
    """A clock holds what its simulation reads and nothing else: neither constructor takes the most steps one recorded
    segment integrates, by position or by name, and a clock holds no such field, since the fused simulator runs a
    recording in one launch and never cuts it into segments."""
    assert "chunk_len" not in {field.name for field in dataclasses.fields(clock.FrameClock)}
    for build in (clock.frame_clock, clock.rows_clock):
        assert "chunk_len" not in inspect.signature(build).parameters, build.__name__
    with pytest.raises(TypeError):
        clock.frame_clock(DT_EXP, 3.73, 300, DT_MIN, STEADY, chunk_len=100_000)
    with pytest.raises(TypeError):
        clock.rows_clock(DT_EXP, [3.73, 12.0], 300, DT_MIN, STEADY, chunk_len=100_000)
    with pytest.raises(TypeError):
        clock.frame_clock(DT_EXP, 3.73, 300, DT_MIN, STEADY, 100_000)
    with pytest.raises(TypeError):
        clock.rows_clock(DT_EXP, [3.73, 12.0], 300, DT_MIN, STEADY, 100_000)


def test_strides_for_takes_ratios_below_two_to_the_63_and_refuses_the_rest():
    """``clock.strides_for`` takes the ratios its 64-bit whole numbers hold the strides of, those below 2^63: there
    each stride is the one ``clock.stride_for`` gives that ratio alone, a whole number, one a ratio, in one tensor
    operation: at a whole ratio, a hair above it, a hair below the next, below one and far above it, 2^62 and the
    largest double below 2^63 among them. A ratio at or past 2^63, whose stride the 64-bit cast need not hold (soon past
    it, the cast comes back with a negative number), and one that is not a finite number are a ValueError, naming the
    ratio, never a stride."""
    largest = float(np.nextafter(2.0 ** 63, 0.0))
    ratios = (2.0 ** 62, largest, 40.0, 1.0, 1.0 + 1e-9, 2.0 - 1e-9, 0.3, 1e3)
    got = clock.strides_for(torch.tensor(ratios, dtype=torch.float64))
    assert got.dtype == torch.int64 and got.shape == (len(ratios),)
    assert got.tolist() == [clock.stride_for(ratio) for ratio in ratios] and bool((got > 0).all())
    assert got.tolist()[2:] == [40, 1, 1, 2, 1, 1000]
    for bad in (2.0 ** 63, 1e300, math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError) as caught:
            clock.strides_for(torch.tensor([1.0, bad, 2.0], dtype=torch.float64))
        assert "below 2**63" in str(caught.value) and repr(bad) in str(caught.value), str(caught.value)


def test_the_drive_builder_takes_the_clocks_times():
    """Handed the times (``t_dim``), the builder adds each row's t_offset and builds exactly what it builds from
    a model-time grid scaled by the row's time scale; t_scale is still read for a Hopf-style force scale."""
    ridx = {"x_scale": 0, "t_scale": 1, "t_offset": 2, "f_scale": 3}
    resc = torch.tensor([[62.0, 3.73, 0.4, 10.0], [40.0, 12.0, 0.0, 7.0]])
    fp = torch.tensor([[1.0, 0.05, 0.3, 2.0], [2.0, 0.02, 1.1, -1.0]])
    fidx = {"amp": 0, "freq": 1, "phase": 2, "offset": 3}
    t_nd = torch.linspace(0, 30, 500)
    old = forcing.build_nondim_force_tensor(fp, t_nd, resc, fidx, ridx, kind="sin")
    t_dim = helpers.rescale(t_nd.unsqueeze(0), resc[:, 1:2], 0.0)
    new = forcing.build_nondim_force_tensor(fp, None, resc, fidx, ridx, kind="sin", t_dim=t_dim)
    assert torch.equal(old, new)
    hopf = {"x_scale": 0, "t_scale": 1}
    a = forcing.build_nondim_force_tensor(fp, t_nd, resc[:, :2], fidx, hopf)
    b = forcing.build_nondim_force_tensor(fp, None, resc[:, :2], fidx, hopf,
                                          t_dim=helpers.rescale(t_nd.unsqueeze(0), resc[:, 1:2], 0.0))
    assert torch.equal(a, b)

